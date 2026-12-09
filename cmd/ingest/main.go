// Command ingest builds the RAG knowledge base offline. It collects the
// configured web sources into the corpus, splits them into chunks, embeds them
// with the local embedding model, and upserts them into Qdrant. Run it once (and
// again to refresh the corpus) before enabling rag in config; `make run` only
// reads at query time.
//
//	go run ./cmd/ingest             # incremental: git pull + re-embed
//	go run ./cmd/ingest --rebuild   # drop the collection first, then ingest
//
// The incremental path is add/update-only: stable chunk IDs mean unchanged and
// grown content upserts cleanly, but if a source shrinks or removes a file, the
// now-orphaned points from the previous ingest are NOT deleted and can still
// surface in retrieval. Use --rebuild to fully reflect deletions/shrinks.
package main

import (
	"context"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/cloudwego/eino/components/embedding"
	"github.com/cloudwego/eino/schema"
	"github.com/google/uuid"

	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/rag"
)

// storeBatch is how many chunks are accumulated before an upsert, bounding
// memory and giving incremental progress on a large corpus.
const storeBatch = 500

// maxFileBytes skips pathologically large corpus files.
const maxFileBytes = 2 << 20 // 2 MiB

// corpusExts are the file extensions ingested from each collected root.
var corpusExts = map[string]bool{".md": true, ".markdown": true, ".txt": true}

func main() {
	configPath := flag.String("config", "config.yaml", "path to config.yaml")
	goalsPath := flag.String("goals", "goals.yaml", "path to goals.yaml")
	rebuild := flag.Bool("rebuild", false, "drop and recreate the collection before ingesting")
	flag.Parse()

	if err := run(*configPath, *goalsPath, *rebuild); err != nil {
		// Do not send raw provider errors (which may echo input or keys) to logs.
		log.Fatal("ingest failed; check configuration, sources, embedding model, and Qdrant authentication/connectivity")
	}
}

func run(configPath, goalsPath string, rebuild bool) error {
	cfg, err := config.Load(configPath, goalsPath)
	if err != nil {
		return err
	}
	if err := rag.ValidateConnection(cfg.RAG); err != nil {
		return err
	}

	r := cfg.RAG
	if len(r.Sources) == 0 {
		return fmt.Errorf("no rag.sources configured in %s", configPath)
	}
	ctx := context.Background()

	emb, err := rag.NewEmbedder(cfg.OpenAI, r)
	if err != nil {
		return err
	}
	// Verify the model's embedding width matches the collection's configured size
	// before the collection is created; a mismatch makes every upsert fail with a
	// cryptic gRPC error deep in the batch.
	if err := verifyEmbeddingDim(ctx, emb, r.EmbeddingDims); err != nil {
		return err
	}

	if rebuild {
		log.Printf("rebuild: dropping collection %q", r.CollectionName)
		if err := rag.DeleteCollection(ctx, r); err != nil {
			return fmt.Errorf("drop collection: %w", err)
		}
	}

	idx, err := rag.NewIndexer(ctx, r, emb) // creates the collection if missing
	if err != nil {
		return err
	}

	roots, err := rag.Collect(ctx, r, log.Printf)
	if err != nil {
		return err
	}

	total := 0
	batch := make([]*schema.Document, 0, storeBatch)
	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		if _, err := idx.Store(ctx, batch); err != nil {
			return fmt.Errorf("store batch: %w", err)
		}
		total += len(batch)
		log.Printf("stored %d chunks (running total %d)", len(batch), total)
		batch = batch[:0]
		return nil
	}

	for _, root := range roots {
		n, err := ingestRoot(root, r, func(d *schema.Document) error {
			batch = append(batch, d)
			if len(batch) >= storeBatch {
				return flush()
			}
			return nil
		})
		if err != nil {
			return err
		}
		log.Printf("chunked %d passages from %s", n, root.URL)
	}
	if err := flush(); err != nil {
		return err
	}
	log.Printf("ingest complete: %d chunks in collection %q", total, r.CollectionName)
	return nil
}

// ingestRoot walks one collected source root, chunks every corpus file, and
// emits a document per chunk. It returns the number of chunks emitted.
func ingestRoot(root rag.Collected, r config.RAG, emit func(*schema.Document) error) (int, error) {
	count := 0
	err := filepath.WalkDir(root.Root, func(path string, d fs.DirEntry, err error) error {
		// A single unreadable file or directory is logged and skipped rather than
		// aborting the whole ingest — matching rag.Collect's per-source resilience.
		if err != nil {
			log.Printf("skip %s: %v", path, err)
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if !corpusExts[strings.ToLower(filepath.Ext(path))] {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			log.Printf("skip %s: %v", path, err)
			return nil
		}
		if info.Size() > maxFileBytes {
			log.Printf("skip %s: %d bytes exceeds the %d-byte limit", path, info.Size(), maxFileBytes)
			return nil
		}
		// #nosec G304 G122 -- path comes from walking the operator's own corpus
		// directory (rag.corpus_dir), which this same offline command populated;
		// reading those files is the command's whole purpose.
		data, err := os.ReadFile(path)
		if err != nil {
			log.Printf("skip %s: %v", path, err)
			return nil
		}
		rel, err := filepath.Rel(root.Root, path)
		if err != nil {
			rel = path
		}
		rel = strings.ToValidUTF8(rel, "")
		// Corpus files (e.g. payload/fuzzing files) can contain invalid UTF-8;
		// Qdrant stores content in a protobuf string, which panics on invalid
		// UTF-8, so drop the offending bytes before chunking.
		content := strings.ToValidUTF8(string(data), "")
		for i, c := range rag.Chunk(content, r.ChunkSize, r.ChunkOverlap) {
			doc := &schema.Document{
				ID:      chunkID(root.URL, rel, i),
				Content: c,
				MetaData: map[string]any{
					"source_url": root.URL,
					"license":    root.License,
					"kind":       root.Kind,
					"commit":     root.Commit,
					"path":       rel,
					"chunk":      i,
				},
			}
			if err := emit(doc); err != nil {
				return err
			}
			count++
		}
		return nil
	})
	return count, err
}

// chunkID derives a stable UUIDv5 from the source, file, and chunk index so a
// re-ingest updates the same Qdrant points instead of duplicating them. Qdrant
// requires point IDs to be UUIDs, which this satisfies.
func chunkID(sourceURL, relPath string, idx int) string {
	// A NUL byte can't appear in a URL or a filesystem path, so it is an
	// unambiguous separator: no (source, path, idx) tuple can alias another's key
	// (a printable delimiter like "|" could, via a "|" inside a URL or path).
	key := sourceURL + "\x00" + relPath + "\x00" + strconv.Itoa(idx)
	return uuid.NewSHA1(uuid.NameSpaceURL, []byte(key)).String()
}

// verifyEmbeddingDim embeds a probe and checks the vector width equals the
// configured dimension, failing fast with actionable guidance on a mismatch or
// an unreachable embedding endpoint.
func verifyEmbeddingDim(ctx context.Context, emb embedding.Embedder, want int) error {
	vecs, err := emb.EmbedStrings(ctx, []string{"dimension probe"})
	if err != nil {
		return fmt.Errorf("embedding probe failed (is the embedding model loaded at openai.base_url?): %w", err)
	}
	if len(vecs) == 0 || len(vecs[0]) == 0 {
		return fmt.Errorf("embedding probe returned no vector")
	}
	if got := len(vecs[0]); got != want {
		return fmt.Errorf("embedding dimension mismatch: model returned %d but rag.embedding_dims=%d; set rag.embedding_dims to %d and re-run with --rebuild", got, want, got)
	}
	return nil
}
