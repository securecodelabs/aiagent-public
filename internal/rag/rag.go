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
	client, err := newClient(r)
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
	client, err := newClient(r)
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
	client, err := newClient(r)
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
	client, err := newClient(r)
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

// ValidateConnection checks authentication and transport before ingest or retrieval.
func ValidateConnection(r config.RAG) error {
	_, err := clientConfig(r)
	return err
}

func newClient(r config.RAG) (*qdrant.Client, error) {
	cfg, err := clientConfig(r)
	if err != nil {
		return nil, err
	}
	return qdrant.NewClient(cfg)
}

func clientConfig(r config.RAG) (*qdrant.Config, error) {
	if strings.TrimSpace(r.QdrantAPIKey) == "" {
		return nil, fmt.Errorf("set QDRANT_API_KEY for Qdrant authentication")
	}
	host, port, tls, err := parseEndpoint(r.QdrantURL)
	if err != nil {
		return nil, err
	}
	ip := net.ParseIP(host)
	if !tls && host != "localhost" && (ip == nil || !ip.IsLoopback()) {
		return nil, fmt.Errorf("remote Qdrant endpoints require https://")
	}
	// The SDK joins host and port with a colon, so IPv6 hosts need brackets.
	if strings.Contains(host, ":") {
		host = "[" + host + "]"
	}
	return &qdrant.Config{Host: host, Port: port, APIKey: r.QdrantAPIKey, UseTLS: tls, SkipCompatibilityCheck: true}, nil
}

// parseEndpoint preserves TLS and rejects credentials, paths, and malformed ports.
// Errors deliberately omit the input URL because it might contain credentials.
func parseEndpoint(raw string) (string, int, bool, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", 0, false, fmt.Errorf("empty Qdrant endpoint")
	}
	if !strings.Contains(s, "://") {
		s = "http://" + s
	}
	u, err := url.Parse(s)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" ||
		u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || (u.Path != "" && u.Path != "/") || strings.HasSuffix(u.Host, ":") {
		return "", 0, false, fmt.Errorf("invalid Qdrant endpoint: use host:port or https://host:port without credentials, path, query, or fragment")
	}
	host := strings.ToLower(u.Hostname())
	if strings.Contains(host, ":") && net.ParseIP(host) == nil {
		return "", 0, false, fmt.Errorf("invalid Qdrant host")
	}
	port := defaultGRPCPort
	if u.Port() != "" {
		port, err = strconv.Atoi(u.Port())
		if err != nil || port < 1 || port > 65535 {
			return "", 0, false, fmt.Errorf("invalid Qdrant port")
		}
	}
	return host, port, u.Scheme == "https", nil
}
