<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# What a `pip install` can reach

An audit of which functionality survives each distribution channel, and what
the ones that do not survive say when a user hits them.

The question this answers: `pip install gfn2-rs-python` gives you the compiled
extension, the Python package and the three console scripts, and nothing else
from the source tree. Anything the code reaches by *path* rather than by
`include_str!` is therefore a candidate for being unreachable, and a feature
that silently degrades because a file is missing is worse than one that says so.

## The three channels

| channel | what it carries |
| --- | --- |
| PyPI wheel (`gfn2-rs-python`) | `python/gfn2_rs/` (`__init__.py`, `ase.py`, `_cli.py`, and since 0.6.1 `models/`), the compiled `_native` extension, and `dist-info/` |
| crates.io crate (`gfn2-rs`) | exactly what `Cargo.toml`'s `include` whitelist names: `src/`, `tests/`, `docs/`, `examples/`, `scripts/`, `models/README.md`, `python/gfn2_rs/` (`*.py` and the bundled model), the two compiled-in parameter files, and the licence and notice documents |
| source archive (the release zip) | the same trees plus `.gitignore` and the full `models/`; no training records, build output or scratch |

The trained model appears in that table twice under two paths, and it is one
file: `models/<name>.gfn2nn` is what a checkout and the release archive use,
`python/gfn2_rs/models/<name>.gfn2nn` is the byte-identical copy `maturin`
puts inside the wheel. Which channel carries which copy is a size decision,
recorded under "The model ships in every channel" below.

**Both lists are whitelists**, and that is a v0.6.1 change. The `exclude` list
they replaced could only ban what somebody had already thought of, and it had
not thought of enough: `cargo package` was publishing a locally built
`_native.cp314-win_amd64.pyd` (11.8 MB, one Python ABI and one OS, inside a
*source* package), its `.pdb`, three `__pycache__` entries, the root
`nnxtb_model.gfn2nn` and seven optimizer scratch files — 21.3 MB. Inverting the
list dropped exactly those 15 files and nothing else, verified by diffing
`cargo package --list` across the change. `pyproject.toml` now carries only the
two wheel-payload entries; the sdist is governed by the Cargo whitelist, which
was confirmed by building one and listing it.

Measured after the model move: **229 files, 16.7 MiB uncompressed, 9.0 MiB
compressed**. It was 228 files / 24.4 MiB / 16.4 MiB when `models/**` shipped
both trained models, which is over the 10 MiB crates.io accepts without an
exemption — so the crate could not have been published as it stood. Swapping
the two-model `models/**` entry for `models/README.md` plus the single
wheel-payload copy fixed the size and made the model reachable from a wheel in
the same change.

### Every entry of the v0.6.1 wheel

Measured, not inferred — `maturin build --release`, **10.88 MB**,
`gfn2_rs_python-0.6.1-cp314-cp314-win_amd64.whl` (uncompressed entry sizes):

| entry | size |
| --- | ---: |
| `gfn2_rs/_native.cp314-win_amd64.pyd` | 12,174,336 |
| `gfn2_rs/models/nnxtb-v0.6.1-provisional.gfn2nn` | 7,691,426 |
| `gfn2_rs/ase.py` | 35,057 |
| `gfn2_rs/__init__.py`, `gfn2_rs/_cli.py` | 6,160 |
| `gfn2_rs/models/README.md` | 1,638 |
| `dist-info/licenses/LICENSE` | 35,149 |
| `dist-info/licenses/NOTICE` | 9,871 |
| `dist-info/licenses/THIRD_PARTY_NOTICES.md` | 34,582 |
| `dist-info/licenses/THIRD_PARTY_LICENSES_RUST.md` | 629,921 |
| `dist-info/licenses/LICENSES/*.txt` | 10 files, 94,199 |
| `dist-info/METADATA` (carries `README.md`) | 28,565 |
| `dist-info/sboms/gfn2-rs.cyclonedx.json` | 100,189 |
| `dist-info/{RECORD,WHEEL,entry_points.txt}` | 2,840 |

The model is the reason the wheel went from 3.84 MB to 10.88 MB: trained
weights are dense float data and barely compress (7,691,426 bytes in, 7,336,734
in the archive), so a bundled model costs close to its full size.

**All ten licence texts ship**: Apache-2.0, BSD-3-Clause, CC-BY-4.0,
GPL-3.0-or-later, LGPL-3.0-or-later, LLVM-exception, MIT, MPL-2.0, Unicode-3.0,
Zlib. The licensing payload is 803.7 kB. `tests/test_wheel_licenses.py`
derives the required list from the repository's own `LICENSES/` directory rather
than a hand-written one, so a new licence file cannot be added and forgotten,
and it checks each entry is non-empty — an empty file satisfies a file-list
check and no licence.

Also confirmed absent from the wheel: the training records, the root
`nnxtb_model.gfn2nn`, `.pdb` debug symbols and `__pycache__`.

### `docs/` is not in the wheel, deliberately

421 kB across 14 files, none of which is a licence text. The obligations are
met by `dist-info/licenses/`; `docs/` is engineering notes, measurement records
and API guides, and a wheel is a runtime artefact. `README.md` does travel, as
the `METADATA` long description, which is what renders on the PyPI page.

What that costs, measured: exactly **three** runtime messages named a `docs/`
file. All three now say the file is in the source repository and that a wheel
does not carry it, rather than naming a path a pip user cannot open:

* the Ln-xTB "no overlay parameter file" error (`params.rs`);
* the `--ln-xtb-param` help line;
* the `nn_train` startup banner.

`test_the_wheel_does_not_pretend_to_carry_the_docs` pins the decision, so
including them later is a deliberate act rather than a widened glob.

## Compiled in, so reachable everywhere

Every physical parameter the method needs is `include_str!`-ed into the binary.
A wheel with no environment setup at all runs the full GFN2-xTB method:

| resource | constant |
| --- | --- |
| GFN2-xTB parameters | `params::BUNDLED_GFN2_PARAM_TEXT` (`data/param_gfn2-xtb.txt`) |
| spGFN2 spin constants | `params::BUNDLED_SPIN_GFN2_PARAM_TEXT` (`data/param_spin_gfn2.txt`) |
| D4 reference tables | `src/d4_reference.rs` (a Rust table, not a file) |
| EEQ-BC parameters | `src/eeqbc_params.rs`, `src/eeqbc_mctc_data.rs` |
| STO-nG expansions | `src/sto.rs` |
| every licence and notice | `src/licenses.rs`, reachable as `--licenses` / `gfn2_rs.third_party_licenses()` |

`GFN2_XTB_PARAM` still takes precedence when it is set and points at a readable
file, so a user with their own parameter set is unaffected.

## The model ships in every channel

The trained NN-xTB weights are the one runtime input that is **not**
`include_str!`-compiled: `--nn-weights` / `nn_weights=` open a path. Through
0.6.0 that meant a `pip install` could not run the NN-xTB surface at all — the
wheel carried no model, and the documented `models/...` spelling only resolves
from a checkout or an unpacked archive.

Since 0.6.1 the wheel carries one:

```python
import gfn2_rs
gfn2_rs.bundled_model_path()      # absolute path, inside site-packages
gfn2_rs.BUNDLED_MODEL_NAME        # which model this release ships
```

`--nn-weights` still takes a path and has no notion of a bundled default, so a
CLI user prints the path and passes it. The load-failure message says as much,
which is the same rule the `docs/`-naming messages follow: never name a path
the reader may not have without saying where it comes from.

**Why not `include_bytes!`, like the parameters.** It would put the model in
every channel with no packaging rules at all, but it would also add 7.3 MB to
every binary — `gfn2_rs`, `nn_train`, `nn_eval` and the extension alike — for
an opt-in experimental surface, and it would make the model unswappable, which
defeats the point of a file a user can retrain.

**Why two copies rather than one.** `maturin` builds the wheel from the
`python-source` tree, so a file reaches the wheel only from inside
`python/gfn2_rs/`. The archive, which has a root directory, uses `models/`.
Shipping both copies in the CRATE would have put it at 24.4 MiB uncompressed /
16.4 MiB compressed, over the 10 MiB crates.io accepts without an exemption —
so the crate carries only the package copy, which is the one a
`pip install --no-binary` needs in order to build a working wheel.

**The release archive carries both**, and that duplication is deliberate. The
first cut of this arrangement dropped the package copy from the zip on the
reasoning that the archive has a root directory so its readers use `models/`.
That was wrong in a way nothing checked: the wheel's payload comes from the
`python-source` tree, so a `maturin build` run inside such an archive produces
a wheel with **no model**, and `bundled_model_path()` raises for everyone who
installs it — and `cargo package` produces an sdist missing a file its own
`include` list names. The invariant is that the archive is a superset of every
other channel, so every artefact can be rebuilt from it. Neither omission from
the narrower channels is silent:
`tests/attribution.rs::the_bundled_wheel_model_is_byte_identical_to_the_release_copy`
hashes both copies and fails if a release refreshes one and forgets the other,
`the_sdist_carries_the_wheel_payload_model` pins the whitelist entry, and
`tests/test_bundled_model.py` checks the built wheel, the installed
distribution, and that the model loads and actually shifts the surface off
plain GFN2.

**What a wheel-only user still does not get:** the previous release's model.
`models/` keeps every model a release ever shipped so they can be compared; the
wheel carries only the current one, since the second is 8 MB serving a
comparison a pip user has no `nn_eval` corpus to run anyway.

## Reached by path, so not reachable from a wheel

Two, and both of them now say so rather than failing obscurely.

### 1. `nn_train` / `nn_eval` training data

Neither tool has a default dataset. Since v0.6.1 `--dataset` is **required**:
training data is supplied by the caller, none ships in any channel, and a
default would only name a path most callers do not have. It is read from disk
at run time rather than compiled in, so having none costs the shipped code no
functionality.

A run that omits the flag gets, by name:

> `--dataset` is required. Pass a `.gfn2ds` FILE or a DIRECTORY of them; repeat
> the flag to combine several sources. There is no default. The format and a
> worked training procedure are in `docs/nn-xtb.md` of the source
> repository.

The `--help` text says the same, so a user reads it before running rather than
after. Pinned by
`tests/test_console_scripts.py::test_nn_train_without_a_dataset_refuses_and_names_the_flag`.

**What this costs a wheel-only user, and what it does not.** Training on a
dataset of their own is fully supported — `--dataset` is repeatable and takes a
`.gfn2ds` file or a directory of them. What a wheel-only user does NOT get is
the FORMAT SPECIFICATION, because `docs/` is not in the wheel. A crates.io user
has it in the `src/nn/dataset.rs` rustdoc; a wheel user has neither.
`docs/nn-xtb.md` now carries the format, which fixes the source archive
and the repository but not the wheel — a compiled-in printer, the way
`--licenses` reaches a standalone binary, is the fix that would.

### 2. `--ln-xtb` parameter generation

The Ln-xTB lanthanide overlay is not bundled either, for a different reason:
its source article's publisher terms forbid redistributing the parameters
(`docs/lnxtb_licensing.md`). A user supplies the file with `--ln-xtb-param` or
`GFN2_LNXTB_PARAM`, and generates it from their own copy of the Supporting
Information with `scripts/extract_lnxtb_params.py`.

`scripts/` is in the crate and the archive but **not in the wheel**, so the help
text and the error both say the script comes from a checkout of the source
repository rather than naming a path a pip user does not have. Pinned by
`params::tests` (the error must name `--ln-xtb-param`, the environment
variable, the script and the DOI).

## Deliberately not in the wheel, and why

| left out | reason |
| --- | --- |
| superseded `models/*.gfn2nn` | the CURRENT model does ship — see "The model ships in every channel". Only the previous release's model is left out: 8 MB serving a comparison a wheel-only user has no evaluation corpus to run. This reverses the 0.6.0 decision to ship none, which made the NN-xTB surface unreachable from a wheel rather than merely inconvenient. |
| `examples/*.xyz` | inputs for the doc walkthroughs, not data the code reads |
| `tests/`, `results/`, `target/` | test sources, scratch output and build artefacts |
| `python/gfn2_rs/*.pdb`, `__pycache__/` | MSVC debug symbols and stale bytecode that `maturin develop` leaves in the source tree; 1.4 MB of dead weight in the wheel before they were excluded |

## What was checked

* Every string literal in `src/` naming a `data/`, `models/`, `examples/`,
  `scripts/` or `docs/` path. Since v0.6.1 removed the trainer's dataset
  default, none outside `#[cfg(test)]` code and the finite-difference checker
  binaries in `src/bin/` reaches for training data at all.
* Every `include_str!` target, against the file list of each channel. All of
  them are compiled in, so all of them survive every channel; the trained NN
  model was the one runtime input that is not, which is what the wheel change
  above addresses.
* The built wheel's own entry list, the crate's `cargo package --list`, and the
  release zip's, after the model move — not the packaging config's intent but
  the three artefacts.
* `pyproject.toml`'s `license-files` against `Cargo.toml`'s `exclude`, which
  `tests/attribution.rs` also pins.
* The console-script entry points (`gfn2-rs`, `gfn2-nn-train`, `gfn2-nn-eval`),
  which run the same Rust code as the cargo-built binaries.
