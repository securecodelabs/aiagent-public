# Public source boundary

- Import reviewed source files only; never merge private repository history.
- Keep credentials, operational logs, collected corpora, model caches, and
  generated binaries out of this repository.
- Public examples must remain benign documentation or local data-processing tasks.
- Use GitHub-hosted CI runners only.
- Preparation does not authorize creating a remote, pushing, or publishing releases.
- Use WSL Containers for Linux builds and tests on Windows, following the parent
  workspace instructions. Do not run live-model or network-target workflows as tests.
