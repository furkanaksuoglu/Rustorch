# PyTorch 2.9.1 Stage 2 reference inventory

The full, compressed machine-readable reference and coverage data are archived locally. [inventory-manifest.json](inventory-manifest.json) provides the exact paths, SHA-256 digests, byte lengths and record counts for all artifacts. The bounded versioned files in this directory contain the reference summary, implementation map, compatibility metrics and case-to-variant links.

| Artifact | Contents |
| --- | --- |
| symbols.jsonl.gz | One qualified reference identifier with source provenance, visibility, stability, signature evidence, alias targets and reference availability |
| variants.jsonl.gz | One identifiable Python signature, explicit overload or unresolved/noncallable placeholder per symbol; stable hashed ID from normalized signature and qualified API |
| dispatcher.jsonl.gz | Every registered ATen/JIT schema after namespace discovery, including overload name and candidate Python links |
| wheel-files.jsonl.gz | Installed wheel source/stub file hashes and lengths |
| api-coverage.jsonl.gz | One coverage record for every symbol |
| variant-coverage.jsonl.gz | One independent coverage record per Python variant |
| dispatcher-coverage.jsonl.gz | One coverage record per dispatcher overload |
| scenario-links.jsonl.gz | Explicit recorded oracle test IDs attached to mapped APIs and selected variants |

The generator parses all Python records in the 2.9 Sphinx objects inventory, all installed torch .py/.pyi files and runtime exports from loaded and documented public namespaces at depth two. Private, deprecated, experimental and public candidate symbols remain distinguishable. All documented names and the full generated record set were reconciled against coverage records. The discovered public-candidate set includes aliases, inherited methods and static declarations that need public-contract review. Dynamic exports, optional imports and unique behavioral combinations still require additional review.

The coverage builder validates the actual candidate binding and native surface, then uses reviewed aliases and real differential results. Related native functionality may map to a PyTorch API with a differing Python entry point. Only a compatible signature receives a scenario claim; other overloads retain missing or unverified coverage. The five implementation statuses apply to the whole API or variant. Each behavioral axis and backend has independent coverage; scoped test success is compatible with partial API coverage.

## Regenerate

Use the pinned virtual environment. Obtain the official 2.9 documentation Sphinx inventory from <https://docs.pytorch.org/docs/2.9/objects.inv> and verify its recorded hash. Provide fresh, unique, ignored output directories.

```sh
.venv/bin/python scripts/build_reference_inventory.py \
  path/to/objects.inv path/to/new-reference-directory

RUSTORCH_PARITY_LOG=path/to/new-parity.jsonl \
  .venv/bin/python -m pytest -vv -s --junitxml=path/to/new-pytest.xml

.venv/bin/python -m scripts.build_compatibility \
  path/to/new-reference-directory path/to/new-parity.jsonl path/to/new-pytest.xml \
  path/to/checkpoint-parity.jsonl CHECKPOINT_COMMIT_SHA path/to/new-coverage-directory
```

The generators preserve earlier runs by requiring unique output paths. The compatibility builder validates the checkpoint differential case IDs, fixtures, exact tolerances, oracle outputs and pytest outcomes. Register future native mappings and their test selectors before assigning coverage. Backend flags reflect the pinned reference build and actual hardware availability in the execution environment.

Official source: [PyTorch 2.9 reference](https://docs.pytorch.org/docs/2.9/) and the installed official PyTorch 2.9.1 BSD-3-Clause distribution.
