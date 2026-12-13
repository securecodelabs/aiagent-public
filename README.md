# aiagent

A general-purpose, goal-driven assistant in Go, built on
[Eino](https://github.com/cloudwego/eino). Goals run sequentially, with tool-output
verification, bounded retries, and optional retrieval from a reference collection.
The included example writes a short document using local text processing.

## Requirements and safety

- Linux, Bash, Bubblewrap (`bwrap` with `--disable-userns` support), Make, Python 3,
  and Go **1.26.12** or newer on a supported Go release.
- Unprivileged user namespaces must be supported by the host security policy.
- An OpenAI-compatible model server. The default configuration uses LM Studio at
  `http://localhost:1234/v1`; load the configured model before running the example.
- Qdrant and a compatible embedding model are optional, for reference retrieval.

The shell tool requires a Bubblewrap sandbox and fails before model execution if
isolation is unavailable. It mounts only the dedicated workspace for persistent
writes, system binaries/libraries read-only, and private temporary, process, and
device filesystems. It has no host network, inherited environment credentials,
host home directory, or container-engine socket. Commands cannot select a working
directory outside the workspace. All goals share that workspace; keep it limited
to task data, without credentials, sockets, nested mounts, or unrelated files.

Output capture is bounded in memory per stream. Host-side artifact readers and
analysis writers require regular files with a single hard link. They reject
symlinks in the file path, including parent directories. Artifact reads are
capped at 1 MiB. Diagnostic callbacks log lifecycle metadata, excluding tool
arguments, results, model verdict text, and raw provider errors. Reports and model
requests deliberately contain task content: review goals and data before use.

This is an experimental assistant, not a VM or resource-quota system. Shell
commands can still consume CPU, memory, processes, and workspace disk until their
timeout. Use a disposable, low-privilege host with external resource limits.
The parent application retains network access for the model and web-search tools.

The public examples and prompts cover documentation and local data processing.
No autonomous exploitation presets or collected third-party corpus are included.

## Build and test

```sh
sudo apt-get install bubblewrap  # Debian/Ubuntu
make check
make build
```

`make check` runs formatting checks, `go vet`, race-enabled unit tests, and
dependency-license verification, and Qdrant helper tests. Sandbox tests require a
working Bubblewrap setup and do not silently skip. Tests use synthetic fixtures and mocked model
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

`make qdrant` creates a pinned Qdrant container with API-key authentication and
publishes REST 6333 and gRPC 6334 on `127.0.0.1` only. Generate a key once and save
it in your secret manager; reuse the same `QDRANT_API_KEY` for the helper, ingestion,
and agent. For example, in a Linux shell:

```sh
export QDRANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
make qdrant
make ingest
```

The helper defaults to Docker on Linux and WSL Containers on Windows:
`python scripts/qdrant.py start` (or `stop`). It passes the key through the child
environment rather than command arguments. Container administrators can inspect
container environment values. `make qdrant-stop` removes only its managed container
and preserves the `ragqdrant` data volume.

The helper checks for the writable `ragqdrant` volume at `/qdrant/storage` before
restarting or removing a container. It also refuses to restart a container with
missing authentication, different credentials, an older image, or non-loopback
ports. Inspect it and back up needed data before removing the container. Keep
the data volume. Remote Qdrant endpoints must use `https://host:6334` with a trusted
TLS certificate and an API key. Plaintext is accepted only for loopback endpoints.

On Windows, prefer WSL Containers for Linux development. If its namespace policy
prevents Bubblewrap from starting, run the sandbox tests and agent in an existing
WSL distribution that supports unprivileged user namespaces. Do not disable the
sandbox or broaden host security policy to make an unsupported container work.

## CI and dependency maintenance

GitHub-hosted CI runs on pushes to `main` and pull requests. It includes local
checks, staticcheck, gosec, and govulncheck. Every external GitHub Action is pinned
to a commit SHA, and checkouts do not persist Git credentials.

Renovate checks Go modules, GitHub Actions and pinned Go tools every Monday at
06:00 UTC. You can also run it manually from the Actions tab. The repository
must allow GitHub Actions to create pull requests with `GITHUB_TOKEN`.

Review the changes on each Renovate PR. If CI is waiting for approval, select
**Approve workflows to run** on the PR. Merge manually after required checks pass.
See [GitHub's workflow token documentation](https://docs.github.com/en/actions/concepts/security/github_token).

For an authorized release, push a new `vX.Y.Z` tag. GitHub Actions runs CI and publishes the release. Downloads are GitHub's source archives.

## License

Original project code is licensed under **Apache-2.0**; see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Dependencies keep their upstream licenses. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the generated notices in
`third_party/go/`. Regenerate them after dependency updates:

```sh
python3 scripts/dependency-licenses.py
```
