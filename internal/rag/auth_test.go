package rag

import (
	"context"
	"github.com/qdrant/go-client/qdrant"
	"github.com/securecodelabs/aiagent-public/internal/config"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"net"
	"testing"
	"time"
)

type authenticatedCollections struct {
	qdrant.UnimplementedCollectionsServer
}

func (authenticatedCollections) CollectionExists(ctx context.Context, _ *qdrant.CollectionExistsRequest) (*qdrant.CollectionExistsResponse, error) {
	md, _ := metadata.FromIncomingContext(ctx)
	keys := md.Get("api-key")
	if len(keys) != 1 || keys[0] != "test-api-key" {
		return nil, status.Error(codes.Unauthenticated, "API key required")
	}
	return &qdrant.CollectionExistsResponse{Result: &qdrant.CollectionExists{Exists: true}}, nil
}

func TestClientSendsAPIKey(t *testing.T) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := grpc.NewServer()
	qdrant.RegisterCollectionsServer(server, authenticatedCollections{})
	defer server.Stop()
	go func() { _ = server.Serve(listener) }()
	for _, key := range []string{"test-api-key", "wrong-key"} {
		client, err := newClient(config.RAG{QdrantURL: listener.Addr().String(), QdrantAPIKey: key})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		exists, err := client.CollectionExists(ctx, "test")
		cancel()
		_ = client.Close()
		if key == "test-api-key" && (err != nil || !exists) {
			t.Fatalf("authenticated request failed: %v", err)
		}
		if key == "wrong-key" && status.Code(err) != codes.Unauthenticated {
			t.Fatalf("wrong key was not rejected: %v", err)
		}
	}
}
