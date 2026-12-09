# Third-party notices

Original aiagent code is licensed under Apache-2.0. That license does not replace
the terms of dependencies, development tools, model weights, or external documents.

`go.mod` and `go.sum` identify the selected Go dependencies. The generated
`third_party/go/DEPENDENCIES.json` inventories modules used by the source and unit
tests, with their versions and notice hashes. `MODULE_LICENSES.txt` reproduces
their available top-level license, copyright, and notice files, normalizing line
endings and trailing whitespace. Inventory hashes identify the original files.
The Go runtime's
license and patent notice are included separately in that same file.

Two Eino submodule archives omit the repository-root Apache license. Exact-revision
copies are stored under `third_party/go/upstream/`; their upstream URLs and matching
module versions are recorded in `scripts/dependency-license-sources.json`. Updates
to those modules require reviewing that provenance again.

Regenerate these files with `python3 scripts/dependency-licenses.py` after updating
dependencies or the Go toolchain. `--check` verifies that the committed notices
match the resolved dependencies and toolchain. No dependency source is vendored.

The optional retrieval collector has no configured sources in this snapshot.
Downloaded corpora, embeddings, Qdrant data, and model weights are not included.
Before redistributing any of those materials, review their own terms and preserve
the required attribution and notices. A source's configured license label is
metadata, not a license grant or a substitute for checking its upstream terms.

CI and development tools retain their own licenses. They are installed separately
and are not included in this source snapshot.
