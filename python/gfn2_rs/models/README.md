<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Bundled NN-xTB model (wheel payload)

This directory exists so that a `pip install gfn2-rs-python` carries a trained
NN-xTB model. `maturin` copies the whole `python/gfn2_rs/` tree into the wheel,
so a file placed here lands at `site-packages/gfn2_rs/models/` and is reachable
without a checkout:

```python
import gfn2_rs
path = gfn2_rs.bundled_model_path()
```

`gfn2_rs.BUNDLED_MODEL_NAME` names the file this release ships.

## Relationship to `models/` at the repository root

The file here is **byte-identical** to the one in the root `models/` directory.
It is a second copy for a different distribution channel, not a second model:

| channel | which copy | why |
| --- | --- | --- |
| release zip | **both** | the archive must be able to rebuild every other artefact, and the wheel is built from this directory |
| sdist / crates.io | this copy | `pip install --no-binary` must be able to build a wheel that answers `bundled_model_path()`; shipping both copies pushed the crate over the 10 MiB crates.io limit |
| PyPI wheel | this copy | there is no checkout to point `--nn-weights` at |

The archive carries the same ~7 MB twice on purpose. Dropping this copy from it
looked like free de-duplication and was not: a wheel built from such an archive
has no model in it, and `bundled_model_path()` raises for everyone who installs
it.

`tests/attribution.rs::the_bundled_wheel_model_is_byte_identical_to_the_release_copy`
hashes both and fails if they drift, so a release cannot update one and forget
the other.

## What the model is

See [`models/README.md`](../../../models/README.md) in the source tree for the
training corpus, the held-out scores per subset, and the standing caveats. In
short: it is **provisional**, the NN correction is molecular-only, and the
NCI/conformer families are still worse than plain GFN2.
