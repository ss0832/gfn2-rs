# Third-party notices

This project's own code is licensed as `GPL-3.0-or-later`.

## What the project's licence does and does not cover

**Bundled third-party DATA keeps its own licence and is not relicensed under
this project's GPL grant.** `Cargo.toml` declares one SPDX expression because
the format allows only one; it describes the code. The data files under `data/`
came from elsewhere, under the terms in the table below, and this project cannot
and does not sub-license them.

This distinction is not pedantry. GPL-3.0 § 5 requires the covered work to be
licensed *as a whole* under the GPL, so shipping non-relicensable material
inside it without saying so would purport to grant downstream rights that nobody
here holds. A downstream user has to be able to see which bytes are covered by
this project's grant and which arrive under someone else's terms.

| Artefact | Upstream | Upstream licence | Covered by this project's GPL grant? |
| --- | --- | --- | --- |
| all of `src/`, `python/`, `tests/`, `docs/` | this project | GPL-3.0-or-later | **yes** |
| `data/param_gfn2-xtb.txt` | grimme-lab/xtb | LGPL-3.0-or-later (dual GPL) | yes — LGPL permits it |
| `data/param_spin_gfn2.txt` | tblite | LGPL-3.0-or-later | yes — LGPL permits it |
| `src/d4_reference.rs` tables | dftd4 | LGPL-3.0-or-later | yes — LGPL permits it |
| `src/eeqbc_params.rs`, `src/eeqbc_mctc_data.rs` | multicharge, mctc-lib | Apache-2.0 | yes — Apache-2.0 is one-way compatible |
| `tests/oracle/xtb_data.rs` values | xtb test suite | LGPL-3.0-or-later | yes — LGPL permits it |
| NN-xTB training records: S22, S66, S66x8, S22x5, NBC10, HBC6 | psi4 databases | LGPL-3.0 | yes — LGPL permits it |
| NN-xTB training records: force records | BOTNet-datasets | MIT | yes — MIT is one-way compatible |
| NN-xTB training records: W4-17 geometries | peverati/ACCDB | GPL-3.0 | yes |
| NN-xTB training records: W4-11, ACONF, SCONF, `gmtkn55_more` | GMTKN55 | **CC-BY-4.0** | **no** — attribution is given below. Not GPL. |
| NN-xTB training records: MOR41 records | grimme-lab/benchmark-MOR41 | LGPL-3.0-or-later | no |
| NN-xTB training records: dipoles, frequencies | NIST CCCBDB | US-government factual data | **no** — not subject to copyright; cited as facts |
| STO-nG expansion coefficients (`src/`) | Stewart, *JCP* **52**, 431 (1970) | subscription journal, no licence | **no** — reproduced as cited numerical facts |

The NN-xTB training records are **excluded from every distribution channel**:
from the crates.io and PyPI packages by `Cargo.toml`'s `exclude` and its mirror
in `pyproject.toml`, and since v0.6.1 from the source archive as well
(`scripts/make_release_zip.py`). They are distributed in no channel, and that
is not negotiable. They are a local working artefact of the NN-xTB trainer:
`nn_train` and `nn_eval` take their data from a path the caller supplies, there
is no default source at all, and the corpus tests skip unless `GFN2_NN_DATASET`
names a directory.

## What ships where, and the notices that travel with it

Since v0.6.1 the licence obligations of the *binaries* are met explicitly.
Until then the wheel's `dist-info/licenses/` held only this project's own GPL
text, the embedded-data modules paraphrased the upstream headers instead of
retaining them, and no notice of any statically linked Rust crate shipped at
all — a gap against Apache-2.0 § 4(a)/(b) (licence copy, retained notices),
LGPL-3.0 § 4 (licence copy) and MIT (notice in every substantial portion).

| Document | Contents | Wheel (`dist-info/licenses/`) | crates.io / sdist | source zip | embedded in binaries |
| --- | --- | --- | --- | --- | --- |
| `LICENSE` | this project, GPL-3.0-or-later | yes | yes | yes | yes |
| `NOTICE` | **verbatim** upstream notices of the data compiled into the binary (xtb, tblite, dftd4, multicharge, mctc-lib) | yes | yes | yes | yes |
| `THIRD_PARTY_NOTICES.md` | this provenance record | yes | yes | yes | yes |
| `THIRD_PARTY_LICENSES_RUST.md` | generated per-crate notices of every statically linked Rust crate (next section) | yes | yes | yes | yes |
| `LICENSES/*.txt` | full texts: GPL-3.0, LGPL-3.0, Apache-2.0 (+LLVM-exception), MIT, BSD-3-Clause, MPL-2.0, Zlib, Unicode-3.0, CC-BY-4.0 | yes | yes | yes | yes |

"Embedded in binaries" means `include_str!` into the library: `gfn2_rs --licenses`
(also `nn_train --licenses`, `nn_eval --licenses`, and the pip console scripts)
prints all of them, and `gfn2_rs.third_party_licenses()` returns the same text,
so a `.pyd`/`.so`/`.exe` copied out of its package still carries its notices.
The embedded-data modules (`src/params.rs`, `src/spin.rs`, `src/d4_reference.rs`,
`src/eeqbc_params.rs`, `src/eeqbc_mctc_data.rs`, `src/eeqbc.rs`) now quote the
upstream licence header verbatim in their module documentation.
`tests/attribution.rs` and `tests/test_wheel_licenses.py` pin all of this.

## Statically linked Rust crates

Every crate resolved by `cargo metadata --features python` (83 crates across
all target platforms; ~50 of them linked into any one binary, the rest
procedural macros, build scripts or other platforms' shims) is MIT and/or
Apache-2.0, with three special cases: `target-lexicon` is
`Apache-2.0 WITH LLVM-exception`, `unicode-ident` adds `Unicode-3.0`, and
`faer` (MIT) bundles `COPYING.EIGEN.MPL2`, `COPYING.LAPACK.BSD` and
`COPYING.SUITE_SPARSE.{AMD,COLAMD}.BSD` for its Eigen-, LAPACK- and
SuiteSparse-derived kernels. Where a crate offers `MIT OR Apache-2.0` this
project takes it under MIT. All of their `LICENSE*` / `COPYING*` / `NOTICE*` /
`AUTHORS*` files are reproduced verbatim in `THIRD_PARTY_LICENSES_RUST.md`,
generated by

```bash
python scripts/collect_rust_licenses.py          # regenerate
python scripts/collect_rust_licenses.py --check  # verify it is current
```

The file records the SHA-256 of `Cargo.lock` it was generated from, and
`tests/attribution.rs::rust_crate_notices_match_the_lock_file` fails whenever
the lock file changes without a regeneration, or a locked crate has no section.
Eleven crates publish no licence file in their crates.io package
(`equator 0.2.2`, `equator-macro 0.2.1`, `faer-traits`, the `nano-gemm-*`
family, `pulp-wasm-simd-flag`); for those the declared SPDX licence (MIT),
the text in `LICENSES/MIT.txt` and the authors named in the section are the
notice.

**The Ln-xTB lanthanide parameters are no longer distributed at all**, in any
channel. They came from the Supporting Information of a subscription article
whose publisher's terms of use forbid incorporating downloaded material into a
repository, and this project is published to GitHub, crates.io and PyPI — three
repositories. Attribution cannot cure a contract term, so the numbers are simply
not redistributed; `scripts/extract_lnxtb_params.py` lets a reader of that
article generate the file from their own copy instead. The full assessment,
including the finding (read directly from Wiley's Copyright Transfer Agreement)
that copyright in Supporting Information is *excluded* from the assignment to
the publisher and stays with the author, is in `docs/lnxtb_licensing.md`.

The Slater-to-Gaussian (STO-nG) expansion uses Stewart's small-Gaussian
expansion tables: R. F. Stewart, "Small Gaussian Expansions of Slater-Type
Orbitals", *J. Chem. Phys.* **52**, 431-438 (1970). These are published
least-squares expansion coefficients, reproduced as cited numerical facts.

The native D4 reference-state interpolation tables and formulas in `src/d4_reference.rs` are derived from dftd4 project source data under LGPL-3.0-or-later. This crate is GPL-3.0-or-later, which is compatible with incorporating LGPL-3.0-or-later material.

The experimental EEQ-BC charge model (`src/eeqbc.rs`, opt-in as a D4 dispersion charge source) uses parameters and an algorithm derived from the grimme-lab `multicharge` project (Apache-2.0), commit `6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf` (tag v0.5.0). The nine element parameter arrays in `src/eeqbc_params.rs` are extracted from `multicharge` `param/eeqbc2025.f90`. Method reference: T. Froitzheim, M. Müller, A. Hansen, S. Grimme, *J. Chem. Phys.* **162**, 214109 (2025), DOI `10.1063/5.0268978`.

The auxiliary data in `src/eeqbc_mctc_data.rs` (Pauling electronegativities and pairwise van der Waals radii used by the EEQ-BC model) is derived from the grimme-lab `mctc-lib` project (Apache-2.0), commit `aa89d4bf5c0076fbf169b59eeb9e30185db0e5a5` (tag v0.5.1).

Apache-2.0 is one-way compatible with GPL-3.0-or-later: Apache-2.0-licensed material may be incorporated into this GPL-3.0-or-later crate with attribution (provided above and in the respective file headers).

## 1. Bundled GFN2-xTB parameter file (`data/param_gfn2-xtb.txt`)

`data/param_gfn2-xtb.txt` is copied verbatim from the xtb repository (<https://github.com/grimme-lab/xtb>), tag `bleed`, commit `2b5cd4829290775e575807daee21560f851ff7e1`. xtb is distributed under LGPL-3.0-or-later (dual GPL-3.0-or-later), which is compatible with this project's GPL-3.0-or-later license. Method citation: C. Bannwarth, S. Ehlert, S. Grimme, *J. Chem. Theory Comput.* **15**, 1652 (2019), DOI `10.1021/acs.jctc.8b01176`. The file is embedded in the binary via `include_str!` (`BUNDLED_GFN2_PARAM_TEXT` in `src/params.rs`) and serves as the default parameter set when neither `--param PATH` nor the `GFN2_XTB_PARAM` environment variable is given.

## 2. Ln-xTB lanthanide overlay — NOT distributed (user-generated)

**Source, and the citation to use:**

> Yang-Yang Zhang, "New Optimized Parameters of Extended Tight-binding Method
> Ln-xTB (Ln = La-Lu) to Explore Lanthanide Molecular Chemistry",
> *Journal of Computational Chemistry* **47**(4), e70321 (2026).
> DOI [`10.1002/jcc.70321`](https://doi.org/10.1002/jcc.70321). Fundamental
> Science Center of Rare Earths, Ganjiang Innovation Academy, Chinese Academy of
> Sciences, Ganzhou 341000, China.

**Please still cite the paper** if you use these parameters. The method is the
author's contribution regardless of how the numbers reach your disk.

## 3. Bundled spGFN2-xTB spin constants (`data/param_spin_gfn2.txt`)

`data/param_spin_gfn2.txt` contains the atomic spin-polarization constants
`W^A_{ll'}` for Z = 1..86 (H..Rn), all six shell pairs (ss, sp, pp, sd, pd, dd)
per element, used by the spin-polarized SCC (`--spinpol`, `spin_polarized=True`).

- **Source**: the `tblite` library, <https://github.com/tblite/tblite>, file
  `src/tblite/data/spin.f90` (module `tblite_data_spin`, parameter array
  `spin_constants(6, 86)`).
- **Pinned commit**: `66175172f1e80b899fd67f79128ee27b2be8dafa` ("Addition of GFN
  lanthanide spin constants & minor adjustments (#274)", 2025-07-22), permalink
  <https://github.com/tblite/tblite/blob/66175172f1e80b899fd67f79128ee27b2be8dafa/src/tblite/data/spin.f90>.
  Retrieved 2026-08-21.
- **License**: LGPL-3.0-or-later (the SPDX header of the source file). This
  project is GPL-3.0-or-later, which may incorporate LGPL-3.0-or-later material.
- **Citation**: `spin.f90` itself carries no in-file citation. The method these
  constants belong to is cited by the xtb documentation (which delegates
  spin-polarized xTB to tblite; `grimme-lab/xtb_docs`, `source/spgfn.rst`) as:
  H. Neugebauer, B. Bädorf, S. Ehlert, A. Hansen, S. Grimme, "High-throughput
  screening of spin states for transition metal complexes with spin-polarized
  extended tight-binding methods", *J. Comput. Chem.* **44**(27), 2120 (2023),
  DOI `10.1002/jcc.27185`. The tblite pull requests that wrote the current
  numbers record the generating procedure: atomic calculations at the
  PBE/def2-QZVPP level (PR #155, 2025-02-13, and PR #274, 2025-07-22), with a
  handful of broken-symmetry outliers replaced by interpolated values.
- **Unit conversion applied: none (factor exactly 1.0).** The values are in
  Hartree and were transcribed verbatim, digit for digit. tblite works in atomic
  units throughout: `tblite_spin::get_energy` evaluates
  `E = 1/2 Σ_A Σ_{l,l'} p_Al p_Al' W^A_{ll'}` with shell magnetizations in
  electrons, and the Fortran CLI
  (`app/driver_run.f90::get_spin_constants`) assigns
  `wll(jsh, ish, izp) = get_spin_constant(jl, il, num)` with no conversion or
  prefactor. The only multiplier in tblite is `wscale` in the C API
  (`src/tblite/api/container.f90`), documented in `include/tblite/container.h`
  as "Scaling factor for spin polarization (default: 1)" — a user knob, not a
  unit conversion. (Cross-check: `W_ss(H) = -0.0716250` Eh matches the customary
  DFTB hydrogen spin constant of about -0.072 Eh.)
- **Shell pairs absent from an element's table** are stored by tblite as
  `0.0000000` and are reproduced here as `0.0000000` rather than as "missing",
  so the bundled file reproduces tblite's behaviour for any basis.

The file is embedded via `include_str!` (`BUNDLED_SPIN_GFN2_PARAM_TEXT` in
`src/spin.rs`) and is the default when neither `--spin-param PATH` /
`spin_param_path=` nor the `GFN2_SPIN_PARAM` environment variable is given.
Full provenance is repeated in the file's own header comment block.

## 4. NN-xTB training records (not distributed, experimental)

The experimental NN-xTB module trains on a curated dataset of literature
reference values transcribed into `the corpus' `.gfn2ds` files`
(**6391 structures, 2227 reactions, 88344 atoms** after the 2026-08-24 bulk
expansion: 2234 reaction-energy items, 2150 reference-force structures plus 16
zero-force equilibria, and 720 harmonic-frequency structures — the mandated
>= 5000 items at energy : force : frequency ~ 3 : 3 : 1). Every record carries
a `provenance=` line naming its source; the loader rejects records without
one. Sources:

- **S22 non-covalent interaction energies** (22 reactions, 66 structures):
  geometries and S22B-revised CCSD(T)/CBS interaction energies transcribed
  verbatim from the psi4 distribution of the S22 database,
  `psi4/share/psi4/databases/S22.py` in <https://github.com/psi4/psi4>, commit
  `b589d3c5faac` (accessed 2026-08-21). **psi4 is LGPL-3.0** and that file
  carries the Psi4 copyright header; LGPL-3.0 material may be incorporated into
  this GPL-3.0-or-later project with attribution. Original references:
  geometries — P. Jurecka, J. Sponer, J. Cerny, P. Hobza, *Phys. Chem. Chem.
  Phys.* **8**, 1985 (2006), DOI `10.1039/B600027D`; S22B revised reference
  energies (the actual training target, psi4's `BIND_S22B`) — M. S. Marshall,
  L. A. Burns, C. D. Sherrill, *J. Chem. Phys.* **135**, 194102 (2011), DOI
  `10.1063/1.3659142`. Cross-checked against three independent distributions to
  <= 0.005 kcal/mol.
- **S66 non-covalent interaction energies** (62 reactions, 186 structures):
  geometries and estimated-CCSD(T)/CBS interaction energies transcribed
  verbatim from the psi4 distribution of the S66 database,
  `psi4/share/psi4/databases/S66.py` in <https://github.com/psi4/psi4>, commit
  `b589d3c5faac` (accessed 2026-08-21) — the same psi4 pin as the S22 records.
  **psi4 is LGPL-3.0** and that file carries the Psi4 copyright header.
  Original reference: J. Rezac, K. E. Riley, P. Hobza, "S66: A Well-balanced
  Database of Benchmark Interaction Energies Relevant to Biomolecular
  Structures", *J. Chem. Theory Comput.* **7**, 2427-2438 (2011), DOI
  `10.1021/ct2002946`. Cross-checked against GMTKN55's independent
  redistribution (`S66/.res`) to <= 0.005 kcal/mol, which is that source's
  2-decimal rounding half-width. 62 of the 66 complexes are bundled; the four
  above the dataset's 30-atom size ceiling are omitted.
- **W4-11 atomization energies** (**all 140 reactions**: 16 in
  `atomization.gfn2ds` with 6 free-atom structures, 124 in `w411_full.gfn2ds`
  with 130 further structures): reference atomization energies taken verbatim
  from the GMTKN55 distribution (branch `v1`, commit
  `8d485b37a1ca8837e395042671ca5ba4e0714691`, file `W4-11/.res`),
  <https://github.com/grimme-lab/GMTKN55>. **The GMTKN55 dataset is
  CC-BY-4.0**, which requires attribution and is satisfied by this notice, by
  the per-record `provenance=` lines and by `docs/nn-xtb.md`.
  Original reference: A. Karton, S. Daon, J. M. L. Martin, *Chem. Phys. Lett.*
  **510**, 165 (2011), DOI `10.1016/j.cplett.2011.05.007`; distribution
  citation: L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi, S. Grimme,
  *Phys. Chem. Chem. Phys.* **19**, 32184 (2017), DOI `10.1039/C7CP04913G`.
  All 140 values cross-checked against the ACCDB W4-17 values to
  <= 0.272 kcal/mol (<= 0.041 kcal/mol for the original 16).
  *(Earlier releases described this pin as "tag `v1`"; `grimme-lab/GMTKN55`
  publishes no tags — `v1` is a branch and the commit above is its head, so the
  bytes referred to are unchanged.)*
- **GMTKN55 conformer energies, ACONF + SCONF** (32 reactions, 37 structures,
  `conformers.gfn2ds`): geometries `<SUBSET>/<conformer>/struc.xyz` and
  reference energies `<SUBSET>/.res`, same GMTKN55 source, commit and
  **CC-BY-4.0** license as the W4-11 bullet. Original references: ACONF —
  D. Gruzman, A. Karton, J. M. L. Martin, *J. Phys. Chem. A* **113**, 11974
  (2009), DOI `10.1021/jp903640h` (reference level W1h-val); SCONF —
  G. I. Csonka, A. D. French, G. P. Johnson, C. A. Stortz, *J. Chem. Theory
  Comput.* **5**, 679 (2009), DOI `10.1021/ct8004479` (reference level
  DLPNO-CCSD(T) TightPNO CBS(aug-cc-pVTZ/aug-cc-pVQZ), as stated in the
  `SCONF/.res` header). Both subsets are bundled complete.
- **Equilibrium zero-force structures** (16 records: 8 in
  `equilibrium.gfn2ds`, 8 more carrying dipole targets in `dipoles.gfn2ds`):
  the **W4-11 reference geometries (CCSD(T)/cc-pV(Q+d)Z) as redistributed by
  GMTKN55 v1** (`W4-11/<name>/struc.xyz` plus the accompanying `.CHRG`/`.UHF`
  files), same source, commit and **CC-BY-4.0** license as the atomization
  bullet above. Spectroscopic `r_e` values (NIST Diatomic Spectral Database /
  Huber-Herzberg) were used only to *corroborate* that geometry level, not as
  a data source; the comparison table is in `docs/nn-xtb.md`
- **Dipole moments** (8 records): experimental gas-phase dipole magnitudes
  from the NIST Computational Chemistry Comparison and Benchmark Database
  (CCCBDB), <https://cccbdb.nist.gov/diplistx.asp> (accessed 2026-08-21), in
  single-magnitude form (the loader supports both magnitude and vector
  references). The primary experimental reference is recorded per record in the
  `provenance=` line. The geometries these targets attach to are the GMTKN55
  W4-11 structures described in the previous bullet.
- **Harmonic vibrational frequencies** (16 records — the `frequencies_cm=`
  field on the 16 `zero_force` structures): unscaled **CCSD(T)/cc-pVTZ**
  calculated harmonic frequencies from the NIST Computational Chemistry
  Comparison and Benchmark Database (CCCBDB), release 22 (May 2022), read per
  molecule from
  `https://cccbdb.nist.gov/vibs3x.asp?casno=<CAS>&method=12&basis=6`
  (accessed 2026-08-21); the exact URL is recorded in each record's
  `provenance=`. CCCBDB is NIST Standard Reference Database 101, i.e.
  US-government factual data, reproduced here as cited numerical facts with
  attribution. Degenerate modes are expanded to full multiplicity as described
  in `docs/nn-xtb.md` No experimental *fundamental*
  frequency was used anywhere: fundamentals differ from harmonic frequencies
  by 2-5% and would bias a frequency loss.
- **Non-equilibrium reference forces** (96 structures, 0 reactions,
  `forces.gfn2ds`): geometries **and** per-atom reference force vectors
  transcribed programmatically from the plain-text ASE extended-XYZ files of
  the BOTNet datasets repository, <https://github.com/davkovacs/BOTNet-datasets>,
  branch `main`, commit
  `29e6d467317e4b5967b7ea5cbee54de953fa0d45` (2022-08-30, branch head),
  accessed 2026-08-22. **The repository is MIT-licensed** ("Copyright (c) 2022
  davkovacs", `LICENSE` in the repository root); MIT is one-way compatible with
  this project's GPL-3.0-or-later, and the attribution it requires is given
  here, in `docs/nn-xtb.md`, in the header of
  `forces.gfn2ds`, and in every record's `provenance=` line. Six source files
  were used, all from the published *training* splits and never the `test_*`
  files: `dataset_ethanol/train.xyz` (24 records), 
  `dataset_ethanol/train_eth_meth.xyz` (16 methanol records),
  `dataset_acac/train_300K.xyz` (16), `dataset_acac/train_600K.xyz` (16),
  `dataset_3BPA/train_300K.xyz` (12) and `dataset_3BPA/train_mixedT.xyz` (12).
  Repository citation: I. Batatia, S. Batzner, D. P. Kovács, A. Musaelian,
  G. N. C. Simm, R. Drautz, C. Ortner, B. Kozinsky, G. Csányi, "The Design
  Space of E(3)-Equivariant Atom-Centered Interatomic Potentials",
  arXiv:`2205.06643`. Original references: acetylacetone and 3BPA —
  D. P. Kovács, C. van der Oord, J. Kucera, A. E. A. Allen, D. J. Cole,
  C. Ortner, G. Csányi, "Linear Atomic Cluster Expansion Force Fields for
  Organic Molecules: Beyond RMSE", *J. Chem. Theory Comput.* **17**, 7696
  (2021), DOI `10.1021/acs.jctc.1c00647`; ethanol — the geometries are rMD17,
  A. S. Christensen, O. A. von Lilienfeld, *Mach. Learn.: Sci. Technol.* **1**,
  045018 (2020), DOI `10.1088/2632-2153/abba6f`. **Reference levels of theory,
  recorded per record in `ref_method=`:** PBE/def2-SVP (ORCA 4.2) for ethanol
  and methanol, PBE-D3/def2-SVP (ORCA 5.0) for acetylacetone, ωB97X/6-31G(d)
  (ORCA) for 3BPA. These are **DFT**, i.e. a different and lower level than the
  CCSD(T)-quality energetics of the other bullets; the resulting irreducible
  force-loss floor is documented in `docs/nn-xtb.md`
  **Unit conversion applied:** the source publishes forces in eV/Å and this
  project stores Hartree/bohr, so every force component was multiplied by
  `0.529177210903 / 27.211386245988 = 0.019446903811488874` — the CODATA-2018
  pair matching `src/system.rs::ANGSTROM_TO_BOHR`. No other transformation was
  applied: coordinates are verbatim, and **no sign flip** was needed because
  ASE extended-XYZ `forces` arrays are already forces (`F = -dE/dR`) rather
  than gradients. The per-frame DFT total energies present in the sources were
  deliberately **not** transcribed and no `$reaction` references these
  structures.
- **MOR41 organometallic reaction energies** (8 reactions, 18 structures,
  weight 0.5): a minimal subset of the MOR41 benchmark, geometries and
  reference energies from <https://github.com/grimme-lab/benchmark-MOR41>
  (branch `main`, commit `089ca8ea4b35`, accessed 2026-08-21). Original
  reference: S. Dohm, A. Hansen, M. Steinmetz, S. Grimme, M. P. Checinski,
  *J. Chem. Theory Comput.* **14**, 2596 (2018), DOI
  `10.1021/acs.jctc.7b01183`. The MOR41 repository carries no explicit
  license declaration; the transcribed reference energies are used as cited
  numerical facts with attribution.

**2026-08-24 bulk expansion** (each file's header carries the full details;
per-record `provenance=` lines carry exact URLs):

- **GMTKN55 v1 subsets in bulk** (`gmtkn55_more.gfn2ds`, 1007 reactions, 1644
  structures): 47 further GMTKN55 subsets transcribed programmatically from
  the same **CC-BY-4.0** source, commit and citation as the W4-11 bullet
  above (per-subset original references are in the source tree's `.bib`
  files). Deliberately excluded, as documented in the file header: subsets
  already bundled (W4-11/S22/S66/ACONF/SCONF), MB16-43 (SCC-pathological
  artificial systems), structures above 40 atoms, ionization/electron- and
  proton-attachment reactions (the free electron/proton is not a species, so
  they cannot balance), species with no VALENCE electrons (bare
  alkali/alkaline-earth cations — GFN2 is a valence method), and `.UHF`
  parity inconsistencies.
- **Dissociation-curve databases from the psi4 distribution** (same
  **LGPL-3.0** psi4 pin `b589d3c5faac` as the S22/S66 bullets):
  `s66x8.gfn2ds` (S66x8 minus the 1.0-scale points already in s66.gfn2ds,
  462 reactions; Rezac/Riley/Hobza, DOI `10.1021/ct2002946`),
  `s22x5.gfn2ds` (88 reactions; Grafova et al., DOI `10.1021/ct1002253`),
  `nbc10.gfn2ds` (184 reactions; Marshall/Burns/Sherrill and refs therein)
  and `hbc6.gfn2ds` (118 reactions; Thanthiriwatte et al.). NBC10/HBC6 ship
  as Z-matrices with scan variables; they were evaluated to Cartesians by
  the transcription script (`expand_curves_w417_mor41.py`, NeRF
  construction) and every reaction re-balances through the loader.
- **W4-17 extension** (`w417_extra.gfn2ds`, 74 reactions/structures): the
  W4-17 total atomization energies whose molecules are NOT in W4-11.
  Reference values from the ACCDB transcription of W4-17; geometries from
  **`peverati/ACCDB`** (GPL-3.0, compatible with this project's
  GPL-3.0-or-later; master tarball accessed 2026-08-24),
  `Geometries/W4-17_<name>.xyz`. Original reference: A. Karton,
  N. Sylvetsky, J. M. L. Martin, *J. Comput. Chem.* **38**, 2063 (2017),
  DOI `10.1002/jcc.24854`. (ACCDB therefore graduates from a
  cross-check-only source to a bundled-data source.)
- **BOTNet force families grown to the mandated volume**
  (`forces2.gfn2ds`, 2054 further structures; totals per family:
  ethanol 516, methanol 300, acac-300K 345, acac-600K 345, 3BPA-300K 320,
  3BPA-mixedT 324): same MIT source, commit, conventions, per-family
  `ref_method` strings and eV/Å -> Eh/bohr conversion as the forces.gfn2ds
  bullet above; frames never repeat across the two files.
- **CCCBDB harmonic-frequency cohorts** (`frequencies_extra.gfn2ds`, 704
  structures): CALCULATED unscaled harmonic frequencies AND same-level
  calculated geometries from NIST CCCBDB release 22 (accessed 2026-08-24),
  in two uniform cohorts labeled per record — 292 at CCSD(T)/cc-pVTZ
  (`method=12&basis=6`) and 412 at B3LYP/6-31G* (`method=8&basis=1`).
  Because geometry and frequencies share one level, each record is
  self-consistent; species with imaginary modes, isotopologues, ions, or
  mode-count/linearity inconsistencies were dropped. US-government factual
  data, reproduced as cited numerical facts with attribution.
- **MOR41 remainder** (`organometallic2.gfn2ds`, 30 reactions, 59
  structures, weight 0.5): the same source, commit, levels and
  down-weighting as the 8-reaction bullet above; reaction equations and
  reference energies from the repository's `ref.csv`. Three reactions
  remain unbundled because a participating species exceeds the 60-atom
  organometallic cap.

Cross-check-only sources, from which **no** bundled value was taken, are listed
in `docs/nn-xtb.md` (GMTKN55 `S22/.res` and `S66/.res`;
NIST Diatomic Spectral Database). *(`peverati/ACCDB` was cross-check-only
before 2026-08-24; the W4-17 bullet above now bundles its geometries.)*

Record-count reconciliation for the whole directory (**6391 structures /
2227 reactions / 88344 atoms**): the pre-expansion base held 555 structures /
264 reactions (S22 66/22, S66 186/62, W4-11 free atoms 6 with 16 reactions in
`atomization.gfn2ds`, W4-11 remainder 130/124, ACONF+SCONF 37/32,
equilibrium 8/0, dipoles 8/0, MOR41 18/8, forces 96/0); the expansion adds
gmtkn55_more 1644/1007, s66x8 518/462, s22x5 88/88, nbc10 341/184,
hbc6 354/118, w417_extra 74/74, organometallic2 59/30, forces2 2054/0 and
frequencies_extra 704/0. Optional targets: 16 `zero_force`, **2150**
`forces_eh_bohr`, 8 `dipole_debye`, **720** `frequencies_cm`. These counts are
asserted by `src/nn/dataset.rs::tests::bundled_dataset_loads` and
`::bundled_frequency_targets`, so they cannot drift silently.

The NN-xTB method itself follows: Y. Xia, A. Thie, J. Soon, G. M. J. Barca,
"NN-xTB: density functional accuracy at semi empirical speed with neural network
extended tight binding", *Nat. Commun.* **17**:7302 (2026), DOI
`10.1038/s41467-026-73184-z` (implementation caveats are documented in
`docs/nn-xtb.md`, section "NN-xTB: paper/capsule divergence
record").

That paper's reference implementation is published as CodeOcean capsule 1479726,
<https://codeocean.com/capsule/1479726/tree/v1>, **MIT license, (c) 2025 Yufan
Xia**. No code or data from the capsule is copied into this repository; it was
consulted to confirm the architecture and to adopt two published training
settings — global gradient-norm clipping at 0.5 (`TrainConfig::gradient_clip_norm`)
and the `starting_lr = 1e-4` of `train_unified.yaml` (see
`src/nn/train.rs`, `src/cli/nn_train_cli.rs` and the "NN-xTB: paper/capsule
divergence record" section of `docs/nn-xtb.md`, which records
the full comparison). MIT is one-way compatible with
GPL-3.0-or-later, so even the ideas-plus-constants level of reuse recorded here
is unproblematic with the attribution given above.

No third-party neural-network weights are bundled;
the optional transfer/distillation tooling requires the user to obtain
published MACE checkpoints themselves under those projects' own licenses
(MACE-MP: MIT; MACE-OFF: ASL, academic use only).

## 6. tblite / xtb oracle reference energies (`tests/oracle/tblite_data.rs`)

`tests/oracle/tblite_data.rs` holds 216 GFN2-xTB total energies computed with
**tblite 0.6.0** (<https://github.com/tblite/tblite>, LGPL-3.0-or-later) and,
for the same 216 structures, with **xtb** (LGPL-3.0-or-later, dual
GPL-3.0-or-later) as an independent second opinion. Both are compatible with
this project's GPL-3.0-or-later licence; the values are reproduced with
attribution. Method citation: C. Bannwarth, S. Ehlert, S. Grimme,
*J. Chem. Theory Comput.* **15**, 1652 (2019), DOI
`10.1021/acs.jctc.8b01176`; tblite's own citation is S. Ehlert, tblite,
DOI `10.5281/zenodo.10696894`.

**The geometries in that file are NOT third-party data.**
`scripts/make_tblite_oracle.py` constructs them from textbook bond lengths and
angles written in the script itself, then displaces them with a fixed-seed
generator; no benchmark database is involved, so the structure set carries no
licence of its own. The script also drives the two reference programs and
regenerates the Rust file, so the whole set is reproducible from a checkout
plus a tblite and an xtb binary:

```bash
python scripts/make_tblite_oracle.py --out /tmp/oracle \
  --tblite tblite run --method gfn2 --charge {charge} --spin {uhf} {file} \
  --xtb xtb {file} --gfn 2 --sp --chrg {charge} --uhf {uhf} --norestart \
  --emit tests/oracle/tblite_data.rs
```

Reference-side settings are the defaults of both programs (GFN2-xTB,
electronic temperature 300 K, `--acc 1.0`). What the set measures, and the
titanium-halide defect it exposed, are recorded in `docs/measurements.md`.
This data is test-only. `tests/` ships in the crate and the source archive so
the suite can be run from either; it is not in the Python wheel, which is a
runtime artefact.

## 5. xtb oracle reference data (`tests/oracle/xtb_data.rs`)

`tests/oracle/xtb_data.rs` holds 170 numeric reference values and the 18 test
geometries they belong to, transcribed from the xtb unit-test suite
(<https://github.com/grimme-lab/xtb>, tag `bleed`, commit
`2b5cd4829290775e575807daee21560f851ff7e1`; files `test/unit/test_gfn2.f90`,
`test/unit/molstock.f90`, `test/unit/test_repulsion.f90`,
`test/unit/test_coordinationnumber.f90`, `test/unit/test_dftd4.f90`). xtb is
LGPL-3.0-or-later (dual GPL-3.0-or-later), compatible with this project's
GPL-3.0-or-later license; the values and geometries are reproduced with
attribution. The same provenance is stated in the file's own header, and the
xtb-side calculation settings needed to regenerate every number are recorded in
`tests/ORACLE_NOTES.md`. This data is test-only: it is not compiled into the
library, the CLI binaries or the Python wheel.
