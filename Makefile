BINARY  := bin/agent
INGEST  := bin/ingest
CONFIG  ?= config.yaml
GOALS   ?= goals.yaml

.PHONY: all build run ingest qdrant qdrant-stop test test-integration fmt-check vet tidy licenses-check check clean

all: build

build:
	go build -o $(BINARY) ./cmd/agent

run: build
	./$(BINARY) --config $(CONFIG) --goals $(GOALS)

# Build the optional RAG knowledge base (offline): collect the configured
# sources, embed them with the local embedding model, and upsert into Qdrant.
# Needs `make qdrant` running and the embedding model loaded at openai.base_url.
# Pass REBUILD=1 to drop and recreate the collection (e.g. after changing the
# embedding model or dimension).
ingest:
	go build -o $(INGEST) ./cmd/ingest
	./$(INGEST) --config $(CONFIG) --goals $(GOALS) $(if $(REBUILD),--rebuild,)

# Start a local Qdrant with a named volume so the vector store survives restarts
# (REST 6333, gRPC 6334). Starts the existing container if it is already created.
qdrant:
	docker start aiagent-qdrant 2>/dev/null || \
	docker run -d --name aiagent-qdrant -p 6333:6333 -p 6334:6334 -v ragqdrant:/qdrant/storage qdrant/qdrant

qdrant-stop:
	docker rm -f aiagent-qdrant

# -race is cheap here and guards the callback/atomic/context-cancel paths in
# the paced model and executor; the suite runs race-clean.
test:
	go test -race ./...

# Talks to the configured model backend — the local server at openai.base_url
# (e.g. LM Studio) or a hosted provider when base_url is cleared and a key is set.
# Skips gracefully when no backend is reachable (see integration_test.go).
test-integration:
	go test -tags=integration -run TestIntegration -v -timeout 10m ./internal/agent/

# Fails if any file is not gofmt-clean. `gofmt -l` lists offending files; a
# non-empty list is the failure.
fmt-check:
	@files="$$(gofmt -l .)"; \
	if [ -n "$$files" ]; then \
		echo "gofmt needed on:"; echo "$$files"; exit 1; \
	fi

vet:
	go vet ./...

licenses-check:
	python3 scripts/dependency-licenses.py --check

check: fmt-check vet test licenses-check

tidy:
	go mod tidy

clean:
	rm -rf bin
