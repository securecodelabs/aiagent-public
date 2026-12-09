// Package rag wires the optional retrieval-augmented knowledge base: a local
// Qdrant vector store of user-selected reference documents, embedded by the same
// OpenAI-compatible endpoint the agent already uses (e.g. LM Studio). It exposes
// thin constructors over the eino-ext qdrant indexer/retriever and openai
// embedder — the store itself needs no custom code, and the qdrant indexer
// creates the collection on first use.
//
// Ingest (cmd/ingest) and query (the search_docs tool) share these
// constructors so they always agree on collection name, embedding model, and
// vector dimension.
package rag

import (
	"context"
	"fmt"
	"net"
	"net/url"
	"strconv"
	"strings"

	embopenai "github.com/cloudwego/eino-ext/components/embedding/openai"
	idxqdrant "github.com/cloudwego/eino-ext/components/indexer/qdrant"
	retqdrant "github.com/cloudwego/eino-ext/components/retriever/qdrant"
	"github.com/cloudwego/eino/components/embedding"
	"github.com/cloudwego/eino/components/retriever"
	"github.com/cloudwego/eino/schema"
	"github.com/qdrant/go-client/qdrant"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// defaultGRPCPort is Qdrant's gRPC port, used when qdrant_url names a host with
// no explicit port.
const defaultGRPCPort = 6334

// embedBatchSize is how many chunks are embedded per call during ingest. Kept
// modest so a small local embedding server isn't handed an oversized batch.
const embedBatchSize = 32

// NewEmbedder builds an embedder against the OpenAI-compatible endpoint in the
// OpenAI config (base_url/api_key), using the RAG embedding model. It is shared
// by ingest and query so both sides produce comparable vectors.
//
// Dimensions is deliberately left unset: many local embedding models (e.g.
// nomic-embed) reject the OpenAI `dimensions` parameter, and their native output
// width is what the collection is sized for. The ingester verifies that the
// actual vector width matches rag.embedding_dims and fails loudly on a mismatch.
func NewEmbedder(oa config.OpenAI, r config.RAG) (embedding.Embedder, error) {
	emb, err := embopenai.NewEmbedder(context.Background(), &embopenai.EmbeddingConfig{
		APIKey:  oa.APIKey,
		BaseURL: oa.BaseURL,
		Model:   r.EmbeddingModel,
		Timeout: oa.Timeout,
	})
	if err != nil {
		return nil, fmt.Errorf("build embedder: %w", err)
	}
	return emb, nil
}

// NewIndexer builds the qdrant indexer used by ingest. Constructing it ensures
// the collection exists (created with vector size rag.embedding_dims and cosine
// distance if missing), so this is where an unreachable Qdrant surfaces.
func NewIndexer(ctx context.Context, r config.RAG, emb embedding.Embedder) (*idxqdrant.Indexer, error) {
	client, err := newClient(r.QdrantURL)
	if err != nil {
		return nil, err
	}
	idx, err := idxqdrant.NewIndexer(ctx, &idxqdrant.Config{
		Client:     client,
		Collection: r.CollectionName,
		VectorDim:  r.EmbeddingDims,
		Distance:   qdrant.Distance_Cosine,
		BatchSize:  embedBatchSize,
		Embedding:  emb,
	})
	if err != nil {
		_ = client.Close() // the indexer never took ownership; don't leak the gRPC client
		return nil, fmt.Errorf("build qdrant indexer: %w", err)
	}
	return idx, nil
}

// NewRetriever builds the qdrant retriever used by the search_docs tool
// at runtime. The gRPC client dials lazily, so an unreachable Qdrant surfaces on
// the first Retrieve rather than here. The result is wrapped to flatten the
// qdrant retriever's protobuf-encoded metadata into plain Go values.
func NewRetriever(ctx context.Context, r config.RAG, emb embedding.Embedder) (retriever.Retriever, error) {
	client, err := newClient(r.QdrantURL)
	if err != nil {
		return nil, err
	}
	ret, err := retqdrant.NewRetriever(ctx, &retqdrant.Config{
		Client:     client,
		Collection: r.CollectionName,
		Embedding:  emb,
		TopK:       r.TopK,
	})
	if err != nil {
		_ = client.Close() // the retriever never took ownership; don't leak the gRPC client
		return nil, fmt.Errorf("build qdrant retriever: %w", err)
	}
	return &flatteningRetriever{inner: ret}, nil
}

// metadataKey is where the qdrant retriever nests a point's stored metadata (as
// a map[string]*qdrant.Value) on the returned document.
const metadataKey = "metadata"

// flatteningRetriever wraps the qdrant retriever and rewrites each returned
// document's MetaData from the store's nested, protobuf-wrapped shape
// ({"metadata": map[string]*qdrant.Value, "_score": …}) into a flat
// map[string]any of plain Go values. Downstream code (the docs tool, provenance
// labels) then reads MetaData["source_url"] etc. directly, without knowing the
// store's payload encoding.
type flatteningRetriever struct {
	inner retriever.Retriever
}

func (f *flatteningRetriever) Retrieve(ctx context.Context, query string, opts ...retriever.Option) ([]*schema.Document, error) {
	docs, err := f.inner.Retrieve(ctx, query, opts...)
	if err != nil {
		return nil, err
	}
	for _, d := range docs {
		flattenDocMeta(d)
	}
	return docs, nil
}

// flattenDocMeta normalizes one document's MetaData in place. A document without
// the nested metadata key (e.g. from a fake retriever in tests) is left as-is.
func flattenDocMeta(d *schema.Document) {
	if d == nil || d.MetaData == nil {
		return
	}
	fields, ok := d.MetaData[metadataKey].(map[string]*qdrant.Value)
	if !ok {
		return
	}
	flat := make(map[string]any, len(fields)+1)
	for k, v := range fields {
		flat[k] = unwrapValue(v)
	}
	if score, ok := d.MetaData["_score"]; ok {
		flat["_score"] = score
	}
	d.MetaData = flat
}

// unwrapValue extracts the plain Go value from a qdrant protobuf Value.
func unwrapValue(v *qdrant.Value) any {
	switch v.GetKind().(type) {
	case *qdrant.Value_StringValue:
		return v.GetStringValue()
	case *qdrant.Value_IntegerValue:
		return v.GetIntegerValue()
	case *qdrant.Value_DoubleValue:
		return v.GetDoubleValue()
	case *qdrant.Value_BoolValue:
		return v.GetBoolValue()
	default:
		return nil
	}
}

// Preflight checks that the RAG backend is usable before the agent relies on it:
// the embedding endpoint answers (model loaded) and the Qdrant collection exists.
// It returns a descriptive error the caller can log to skip retrieval for the run
// rather than aborting it, so an un-ingested or offline backend degrades to the
// agent's normal behavior.
func Preflight(ctx context.Context, r config.RAG, emb embedding.Embedder) error {
	if _, err := emb.EmbedStrings(ctx, []string{"preflight"}); err != nil {
		return fmt.Errorf("embedding endpoint/model unavailable (is %q loaded at the base_url?): %w", r.EmbeddingModel, err)
	}
	client, err := newClient(r.QdrantURL)
	if err != nil {
		return err
	}
	defer func() { _ = client.Close() }() // throwaway client; don't leak the gRPC connection
	exists, err := client.CollectionExists(ctx, r.CollectionName)
	if err != nil {
		return fmt.Errorf("qdrant unreachable at %s: %w", r.QdrantURL, err)
	}
	if !exists {
		return fmt.Errorf("qdrant collection %q not found; run `make ingest` first", r.CollectionName)
	}
	return nil
}

// DeleteCollection drops the RAG collection if it exists, so ingest --rebuild
// can recreate it from scratch (e.g. after changing the embedding model or
// dimension). Deleting a missing collection is a no-op.
func DeleteCollection(ctx context.Context, r config.RAG) error {
	client, err := newClient(r.QdrantURL)
	if err != nil {
		return err
	}
	defer func() { _ = client.Close() }() // throwaway client; don't leak the gRPC connection
	exists, err := client.CollectionExists(ctx, r.CollectionName)
	if err != nil {
		return err
	}
	if !exists {
		return nil
	}
	return client.DeleteCollection(ctx, r.CollectionName)
}

// newClient builds a Qdrant gRPC client from a host:port (an optional http(s)://
// scheme is tolerated and stripped; a missing port defaults to Qdrant's gRPC
// port).
func newClient(qdrantURL string) (*qdrant.Client, error) {
	host, port, err := parseHostPort(qdrantURL)
	if err != nil {
		return nil, err
	}
	client, err := qdrant.NewClient(&qdrant.Config{
		Host: host,
		Port: port,
		// The eino-ext qdrant components pin an older go-client than the servers
		// users typically run; the version check only logs a noisy warning, so skip
		// it (the gRPC API is compatible across these minor versions).
		SkipCompatibilityCheck: true,
	})
	if err != nil {
		return nil, fmt.Errorf("connect to qdrant at %s:%d: %w", host, port, err)
	}
	return client, nil
}

// parseHostPort turns a qdrant_url into a host and port. It accepts a bare
// host:port, a bare host (defaulting the port), or a full URL with a scheme.
func parseHostPort(raw string) (string, int, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", 0, fmt.Errorf("empty qdrant url")
	}
	if strings.Contains(s, "://") {
		u, err := url.Parse(s)
		if err != nil {
			return "", 0, fmt.Errorf("parse qdrant url %q: %w", raw, err)
		}
		s = u.Host
	}
	host, portStr, err := net.SplitHostPort(s)
	if err != nil {
		// No explicit port — treat the whole string as the host.
		return s, defaultGRPCPort, nil
	}
	port, err := strconv.Atoi(portStr)
	if err != nil {
		return "", 0, fmt.Errorf("invalid qdrant port %q: %w", portStr, err)
	}
	return host, port, nil
}
