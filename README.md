# aiagent

A general-purpose, goal-driven assistant in Go, built on
[Eino](https://github.com/cloudwego/eino). Goals run sequentially, with tool-output
verification, bounded retries, and optional retrieval from a reference collection.
The included example writes a short document using local text processing.

## Requirements and safety

- Linux, Bash, Make, Python 3, and Go **1.26.12** or newer on a supported Go release.
- An OpenAI-compatible model server. The default configuration uses LM Studio at
  `http://localhost:1234/v1`; load the configured model before running the example.
- Qdrant and a compatible embedding model are optional, for reference retrieval.

**The shell tool runs with the application's privileges.** A working directory
and prompt instructions are not a sandbox. Use a disposable, low-privilege
environment without credentials or sensitive files. Review each goal first.
The application logs tool arguments and sends tool output to the configured model;
do not give it secrets. Output truncation limits model context, not process memory.
These are known limitations of this experimental source snapshot.

The public examples and prompts cover documentation and local data processing.
No autonomous exploitation presets or collected third-party corpus are included.

## Build and test

```sh
make check
make build
```

`make check` runs formatting checks, `go vet`, race-enabled unit tests, and
dependency-license verification. Tests use synthetic fixtures and mocked model
responses; they do not need a model server or API key. Live-model integration
tests are opt-in through `make test-integration` and may incur provider charges.

## Run the local example

In the disposable environment, with the local model server available:

```sh
go run ./cmd/agent --config config.yaml --goals goals.yaml
```

The example creates `/tmp/aiagent/write-summary/output.md`. The application exits
zero when every goal is verified, and nonzero when a goal fails. Reusing the same
workspace replaces non-reused goal directories; choose a dedicated workspace.

`config.yaml` documents every option. An optional, gitignored `config.yaml.local`
overrides local settings. For a hosted provider, clear `openai.base_url` and set
`OPENAI_API_KEY`; never commit the key. Tool output and documents can then leave
the machine through model requests.

The main settings are:

| Section | Purpose |
|---|---|
| `openai` | Endpoint, model, optional role-specific models, token cap, timeout |
| `agent` | Workspace, attempts, steps, retry bounds, transcript limits |
| `tools` | Shell timeout/output truncation and web-search limits |
| `analysis` | Optional cumulative summaries after completed goals |
| `report` | Files printed as evidence after each goal |
| `rag` | Optional reference collection, embeddings, and source metadata |

Each `goals.yaml` entry has a unique `id`, a `description`, optional
`success_criteria`, `min_steps`, and `reuse_output`. Earlier summaries are carried
forward; the complete transcript is not. Goal output files remain available in
the workspace.

## Optional reference collection

Retrieval is disabled and `rag.sources` is empty by default. To use it, select
documentation you are entitled to process, record each source's license, and
configure matching embedding-model dimensions. The `search_docs` tool returns
passages with source attribution. Retrieved text remains untrusted data.

The ingestion command downloads configured sources and sends their text to the
configured embedding endpoint. Corpus files are ignored by Git and are not part
of this release. Changing the embedding model or dimensions requires rebuilding
the collection. `make ingest REBUILD=1` deletes and recreates that collection.

The existing `make qdrant` helper uses Docker and publishes Qdrant ports on all
interfaces without configuring authentication. **Do not use it on a shared or
exposed host.** Configure an isolated Qdrant service separately until that helper
is hardened. On Windows, use WSL Containers for local Linux development.

## CI and dependency maintenance

GitHub-hosted CI runs on pushes to `main` and pull requests. It includes local
checks, staticcheck, gosec, and govulncheck. Every external GitHub Action is pinned
to a commit SHA, and checkouts do not persist Git credentials.

Renovate runs weekly or manually using the repository's `GITHUB_TOKEN` and a pinned
action and engine version. The repository must allow GitHub Actions to create pull
requests. Pull requests created with this token do not automatically trigger
another workflow; explicitly arrange CI validation before merging them. No
automatic merge is configured. Runtime behavior of this automation can only be
confirmed after the new repository exists.

There is no automatic release or publication workflow. Preparing, testing, or
pushing source does not publish binaries or create a release.

## License

Original project code is licensed under **Apache-2.0**; see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Dependencies keep their upstream licenses. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the generated notices in
`third_party/go/`. Regenerate them after dependency updates:

```sh
python3 scripts/dependency-licenses.py
```
