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

# Loopback-only authenticated Qdrant; preserves the named data volume.
# On Windows: python scripts/qdrant.py start (selects wslc.exe automatically).
qdrant:
	python3 scripts/qdrant.py start

qdrant-stop:
	python3 scripts/qdrant.py stop

# -race is cheap here and guards the callback/atomic/context-cancel paths in
# the paced model and executor; the suite runs race-clean.
test:
	go test -race ./...
	python3 -m unittest discover -s scripts -p "test_*.py"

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
