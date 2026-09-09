<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# NN-xTB (experimental): training, data, distillation, cost and derivatives

Everything about the learned parameter overlay in one place. The model itself -- what it was trained on and how it scores per family -- is in [`../models/README.md`](../models/README.md); this document is the machinery around it.

## Contents

* [Training: the `.gfn2ds` format and the procedure](#training-the-gfn2ds-format-and-the-procedure)
* [What the bundled model was trained on](#what-the-bundled-model-was-trained-on)
* [Distillation to a static parameter file](#distillation-to-a-static-parameter-file)
* [Where the time goes](#where-the-time-goes)
* [Analytic third derivatives on the NN-xTB PES](#analytic-third-derivatives-on-the-nn-xtb-pes)
* [Divergence from the paper and the official capsule](#divergence-from-the-paper-and-the-official-capsule)

## Training: the `.gfn2ds` format and the procedure

*(was `docs/nn-xtb.md`)*


**EXPERIMENTAL.** Written against v0.6.1.

`nn_train` takes a dataset you supply, and only that. `--dataset` is
**required**, is repeatable, and takes a `.gfn2ds` file or a directory of them.
There is no default and no hidden fallback: nothing about the trainer is
specific to any one corpus, and no training data ships in any channel.

### The `.gfn2ds` format

A plain text file of records. A record starts with `$structure` or `$reaction`
and runs to the next `$`. Blank lines and `#` comments are ignored.

```
$structure
name= water_eq
provenance= my calculation, ORCA 6.0, wB97X-D4/def2-TZVP opt
ref_method= wB97X-D4/def2-TZVP
charge= 0
uhf= 0
unit= angstrom
O   0.00000000   0.00000000   0.00000000
H   0.95720000   0.00000000   0.00000000
H  -0.23990000   0.92660000   0.00000000
zero_force= true

$reaction
name= water_atomization
provenance= my calculation, same level
ref_method= wB97X-D4/def2-TZVP
species= water_eq 1 O_atom -1 H_atom -2
energy_kcal= -232.5
```

* **`provenance=` is mandatory on every record.** The loader REJECTS a record
  without one. That is not bureaucracy: a mixed-source training set whose rows
  cannot be traced is not auditable later, and this project has needed to trace
  rows more than once.
* `unit=` is `angstrom` or `bohr`; coordinates are converted on load and stored
  in bohr.
* `$reaction.species` names structures by their `name=`. Names live in ONE
  namespace across every `--dataset` source, so a reaction in one file may name
  species defined in another, and a name defined twice is an error.
* `energy_kcal` is `sum_i coeff_i * E(species_i)` in kcal/mol.

#### Optional per-structure targets

| key | unit | meaning |
| --- | --- | --- |
| `zero_force= true` | — | this geometry is a genuine minimum AT ITS `ref_method`; the target is `\|\|F\|\| -> 0` |
| `forces_eh_bohr= f1x f1y f1z ...` | Eh/bohr | `3N` reference forces, `F = -dE/dR`, in coordinate-line order |
| `frequencies_cm= f1 f2 ...` | cm^-1 | harmonic frequencies |
| `excitations_ev= w1 w2 ...` | eV | vertical TD-GFN2/TDA excitation energies, ascending; value `k` is the reference for root `k` counted from the lowest |
| `dipole_debye= x y z` | Debye | reference dipole |
| `weight= 1.0` | — | per-record loss weight |

`zero_force` and `forces_eh_bohr` are **mutually exclusive** — the first is the
special case of the second at a minimum, and the parser rejects both together.
So are `excitations_ev` and a non-zero `uhf`: the TD-GFN2/TDA target is
closed-shell single-reference, so an open-shell record carrying excitation
references could never be trained and is rejected at load rather than skipped
on every epoch. Excitation references are written in **eV** and stored in
hartree, converted on load exactly the way coordinates are converted to bohr.

Two traps worth stating before you generate a set:

* **`zero_force= true` asserts a minimum of the REFERENCE method, and it is a
  hard constraint on the fit.** Flagging a geometry that is not one teaches the
  model that a non-stationary point is stationary. This project deliberately
  did NOT flag 413 B3LYP/6-31G* optimized structures for exactly that reason:
  6-31G* carries a known bond-length bias, and asserting a zero GFN2+NN
  gradient there would pull the model toward it.
* **Reference forces normally come from a different level of theory than the
  GFN2 baseline**, so the force term has an irreducible floor. It cannot be
  driven to zero, and its residual is not all model error.

### The procedure

#### 1. Check the data loads before you train

```bash
nn_eval --weights <any model>.gfn2nn --dataset mydata/ --report probe.md
```

A load error is cheaper to find here than 40 minutes into an epoch. The report
also tells you what plain GFN2 already does on your set, which is the number
your trained model has to beat to be worth anything.

#### 2. Decide the split and fix the seed

```
--holdout 0.1 --split-seed <fixed> --select-by holdout --holdout-every 5
```

`--select-by holdout` makes the saved file the BEST-HOLDOUT weights, not the
last epoch's, so stopping early never costs what was already earned.

**Know what your split does and does not measure.** If several reactions share
a species — a dimer and its monomers, conformers against a common reference —
a random split at the reaction level puts the same structure energy on both
sides of it, and the held-out column is then not a clean generalization
estimate. `docs/nn-xtb.md` documents this for the corpus the shipped
model was trained on; check whether it applies to yours.

#### 3. Choose the loss terms

```
--w-energy 1 --w-force 1 --w-freq 0.1 [--w-excitation 0]
```

Each weight gates its term: `0.0` disables it, and a positive weight with no
record carrying the corresponding target is an error rather than a silent
no-op.

`--energy-normalization wtmad2` divides the reaction-energy residual by the
mean `|E_ref|` of the reaction's own family. Use it when your set mixes energy
scales: with the raw kcal/mol residual (the default, `none`), subsets whose
references are hundreds of kcal/mol take the whole gradient budget and the
small-scale families get worse than plain GFN2. That is measured, not
theoretical — it is what happened to this project's v0.6.0 model.

#### 4. Cap the expensive terms

A frequency item costs a Hessian and an excitation item re-converges the SCC
once per head-output probe. `--freq-per-epoch N` and `--excitation-per-epoch N`
visit a deterministic rotation of N items per epoch instead of all of them.
`--max-items N` caps the total per epoch with a stratified subsample that keeps
the energy:force:freq ratio and prefers items extending element coverage.

#### 5. Train

```bash
nn_train --preset small --dataset mydata/ \
         --epochs 30 --max-items 550 --freq-per-epoch 8 \
         --w-energy 1 --w-force 1 --w-freq 0.1 \
         --lr 2.5e-5 --optimizer adamw --seed <fixed> \
         --energy-normalization wtmad2 \
         --holdout 0.1 --select-by holdout --holdout-every 5 \
         --checkpoint-every 1 \
         --out mymodel.gfn2nn --log mymodel.log
```

`--init-model FILE` warm-starts from existing weights, matching tensors by name
and shape; heads that are absent or reshaped keep their fresh initialization.
`--drop-heads a,b,c` removes heads from the schema entirely — worth doing for a
head that saturates against its clamp, because a saturated head's
straight-through gradient no longer matches the true derivative.

#### 6. Read the epoch log

```
epoch  9  loss 3.346e1  (E 8.854e0  F 2.433e1  Q 2.724e-1)  lr 2.5e-5  sat 0.737  SKIPPED 4
```

* the per-term split matters more than the total — a total that jumps while
  every term you care about falls is usually the charge term, which is
  dominated by a few hard SCCs;
* **`sat`** is the fraction of head outputs sitting near their clamp. Falling
  is good; near 1.0 means the network is pinned and its gradients are not the
  true derivatives;
* **`SKIPPED`** counts items dropped this epoch, each named in the log with its
  reason. An item whose displaced SCC did not converge is skipped, never
  folded into the loss with a garbage value.

#### 7. Evaluate

```bash
nn_eval --weights mymodel.gfn2nn --dataset mydata/ \
        --split-holdout 0.1 --split-seed <same> \
        --report report.md --per-reaction rows.tsv
```

Report BOTH fallback modes: the default (`--nn-fallback on`) is what a caller
of the model gets; `off` reproduces what training measured. Quoting one alone
has misled this project before.

### What training does NOT cover

* **Periodic systems.** The NN path is molecular. `nn_train` refuses a record
  with a lattice.
* **Excitation energies**, until you have references for them:
  `--w-excitation` exists and is wired, but no excitation references exist for
  it here.
* **Spin-polarized references** on the NN path.

### Where the format spec reaches

`src/nn/dataset.rs` carries the format in rustdoc, which reaches a crates.io
user; this page reaches the repository and the source archive. A **wheel-only**
user has neither — see `docs/pip_reachability.md`.

## What the bundled model was trained on

*(was `docs/nn-xtb.md`)*


The trained model ships in `models/`. **The data it was trained on does not**,
in any channel — not the crates.io crate, not the PyPI wheel, not the source
archive. It is read from disk at run time rather than compiled in, so leaving
it out costs the shipped code no functionality.

That leaves a gap this document fills: you have a model and you cannot inspect
what shaped it. Everything below is counted from the corpus itself.

Two revisions of it exist, differing **only** in how many
structures carry a zero-force target — 16 against 505. Which model was trained
on which:

| model | dataset revision |
| --- | --- |
| `nnxtb-v0.6.0-provisional.gfn2nn` | **A** (16 zero-force) |
| `nnxtb-v0.6.1-provisional.gfn2nn` | *recorded at release; see "Revision B" below* |

### Totals

| | |
| --- | ---: |
| reaction records (`$reaction`) | 2742 |
| structure records (`$structure`) | 6391 |
| atoms | 88 344 |
| distinct elements | 48 |

Every record carries a `provenance=` line naming its source; the loader
**rejects a record without one**.

#### What signal each record carries

| target | rev. A | rev. B | what it is |
| --- | ---: | ---: | --- |
| `energy_kcal` | 2742 | 2742 | reaction energy: atomization, interaction, barrier, conformer difference |
| `forces_eh_bohr` | 2150 | 2150 | reference force vectors on distorted (non-equilibrium) geometries |
| `frequencies_cm` | 720 | 720 | harmonic frequencies |
| `zero_force` | 16 | **505** | equilibrium structures whose reference force is exactly zero |
| `dipole_debye` | 8 | 8 | dipole moments |

The 2150 force structures were added because the only force signal before them
was those 16 all-zero targets, which a model can drive to zero without learning
anything about the surface away from a minimum.

#### Revision B: a gradient constraint where the CCSD(T) energies live

**Revision A** is the dataset the v0.6.0 model was trained on. **Revision B**
adds 489 `zero_force= true` flags and changes nothing else — no new reference
data, no new structures, no new levels of theory.

The reason, measured: under revision A, of the 3407 structures referenced by a
CCSD(T)-quality reaction energy, **exactly zero carried any force target**. The
force channel was 2150 structures of *six* DFT-sampled organic molecules
(ethanol, acetylacetone, 3BPA, methanol), and the only place a gradient and an
energy were asserted at the same geometry was those 16 equilibria — 0.7% of the
force signal. So the chemistry the CCSD(T) energies govern had its gradient
determined entirely by transfer from elsewhere.

Revision B flags the structures the dataset *already* describes as equilibria of
a high-level method, which makes their reference force zero by construction:

| file | flagged | geometry |
| --- | ---: | --- |
| `w411_full.gfn2ds` | 124 | CCSD(T)/cc-pV(Q+d)Z equilibrium |
| `w417_extra.gfn2ds` | 74 | CCSD(T)/cc-pV(Q+d)Z equilibrium |
| `frequencies_extra.gfn2ds` | 291 | CCSD(T)/cc-pVTZ (geometry and frequencies at the same level) |

Deliberately **not** flagged:

* **413 `frequencies_extra` structures at B3LYP/6-31G\*.** They are optimized
  geometries, so the flag would be formally valid — but 6-31G\* carries a known
  bond-length bias, and asserting a zero GFN2+NN gradient there would pull the
  model toward it. That is the level mismatch this revision exists to avoid, so
  adding it would be self-defeating.
* **The 1301 dissociation-curve structures** (`s66x8`, `nbc10`, `hbc6`,
  `s22x5`) and everything else non-equilibrium. Their reference force is
  non-zero and **we do not have it**; asserting zero would teach the model that
  a stretched dimer sits at a minimum. Non-equilibrium geometries need
  reference force *vectors*, and for these there are none.
* **6 free atoms** in `w411_full` — a single atom's force is zero by
  translational invariance, so the target carries no information.
* **The 252 S22/S66 monomers**, which are held rigid at the dimer geometry and
  are therefore not their own minima.

An unconverged SCC never enters the objective either way: the trainer accepts a
result only when `converged` is true, climbs its ladder otherwise, and skips
the item if every rung fails (`train.rs`, `Ok(eval) if
eval.electronic.converged`). Revision B costs 3 such skips out of 489.

### By source file

| file | reactions | structures |
| --- | ---: | ---: |
| `gmtkn55_more.gfn2ds` | 1007 | 1644 |
| `rmd17_conformers.gfn2ds` | 515 | 0 |
| `s66x8.gfn2ds` | 462 | 518 |
| `nbc10.gfn2ds` | 184 | 341 |
| `w411_full.gfn2ds` | 124 | 130 |
| `hbc6.gfn2ds` | 118 | 354 |
| `s22x5.gfn2ds` | 88 | 88 |
| `w417_extra.gfn2ds` | 74 | 74 |
| `s66.gfn2ds` | 62 | 186 |
| `conformers.gfn2ds` | 32 | 37 |
| `organometallic2.gfn2ds` | 30 | 59 |
| `s22.gfn2ds` | 22 | 66 |
| `atomization.gfn2ds` | 16 | 6 |
| `organometallic.gfn2ds` | 8 | 18 |
| `forces2.gfn2ds` | 0 | 2054 |
| `frequencies_extra.gfn2ds` | 0 | 704 |
| `forces.gfn2ds` | 0 | 96 |
| `dipoles.gfn2ds` | 0 | 8 |
| `equilibrium.gfn2ds` | 0 | 8 |

### Where it comes from

By record count, largest first:

| origin | records | licence |
| --- | ---: | --- |
| GMTKN55 (Grimme group) | 3012 | CC-BY-4.0 |
| BOTNet-datasets (Kovacs et al.) | 2150 | MIT |
| psi4 database files (S66by8, NBC10, HBC6, S66, S22by5, S22) | 2137 | LGPL-3.0 |
| NIST CCCBDB | 704 | US government work |
| rMD17 | 515 | CC0 / see notices |
| benchmark-MOR41 (Grimme group) | 89 | LGPL-3.0 |
| W4-17 | 74 | see notices |

`THIRD_PARTY_NOTICES.md` § 4 carries the full citation, pinned commit and
licence for every one of these, and it **does** ship in every channel.

Reference: 
- (MOR41) Dohm, S., Hansen, A., Steinmetz, M., Grimme, S., & Checinski, M. P. (2018). Comprehensive Thermochemical Benchmark Set of Realistic Closed-Shell Metal Organic Reactions. Journal of Chemical Theory and Computation, 14(5), 2596–2608. DOI: 10.1021/acs.jctc.7b01183
- (GMTKN55) Goerigk, L., Hansen, A., Bauer, C., Ehrlich, S., Najibi, A., & Grimme, S. (2017). A look at the density functional theory zoo with the GMTKN55 database for general main group thermochemistry, kinetics and noncovalent interactions. Physical Chemistry Chemical Physics, 19(48), 32184–32215. DOI: 10.1039/C7CP04913G

### Levels of theory — and the floor they impose

The dataset mixes reference levels, deliberately, and that has a consequence
worth stating plainly.

| target | level |
| --- | --- |
| S22 / S66 / S66x8 / NBC10 / HBC6 interaction energies | estimated CCSD(T)/CBS |
| W4-11 / W4-17 atomization | W4 (zero-point exclusive, clamped nuclei) |
| ACONF / SCONF and other GMTKN55 sets | the set's own reference, mostly CCSD(T)-quality |
| **forces** (BOTNet) | **DFT** — PBE/def2-SVP, PBE-D3/def2-SVP, wB97X/6-31G(d) |
| frequencies (CCCBDB) | B3LYP/6-31G\* and CCSD(T)/cc-pVTZ, unscaled |
| rMD17 conformer differences | PBE/def2-SVP |

The energetics are CCSD(T)-quality; the **forces are DFT**. Fitting a
correction to GFN2 against DFT forces has an irreducible floor — the two
levels disagree with each other before the model enters — so the force term
cannot be driven to zero and its residual is not all model error. The source
file says so in its own header, and it is the reason the force loss plateaus
well above the energy loss.

### Element coverage

Counted as the number of structures containing each element. **Absence of an
element here means the model has no training signal for it**, and
`--nn-element-coverage` checks a model's recorded `train_elements` against the
system you hand it.

| structures containing it | elements |
| ---: | --- |
| ≥ 1000 | H 5922, C 5555, O 3884, N 2213 |
| 100–999 | F 298, Cl 288, S 263, P 166 |
| 10–99 | Br 90, B 79, I 57, Si 53, Al 38, Li 22, Se 20, Ge 16, Be 14, As 12, Na 12, Ga 12, Ca 11, Te 11, Pb 10, Sb 10, Rh 10 |
| < 10 | Ar 9, Ne 9, Bi 9, Mg 8, Ti 7, Ir 7, K 7, Zn 6, Ni 6, Ru 6, He 6, Mo 5, Kr 5, Cr 5, Pt 4, Sc 4, Pd 3, Co 2, Mn 2, Cu 2, Fe 2, Sn 2, V 1 |

So: **organic chemistry in H/C/N/O is well covered; everything else is thin to
absent.** The transition metals that MOR41 improves on are represented by a
handful of structures each — Fe and Cu by two, V by one. Treat a good MOR41
number as evidence about MOR41, not about transition metals in general.

### Two things that limit what the numbers mean

**The train/held-out split leaks.** S22 and S66 reactions each reference a
dimer and its two rigid monomers; the ACONF/SCONF conformer reactions share a
common reference conformer; and the W4-11 free atoms are shared by *every*
atomization reaction and cannot be isolated at all. A random split at the
reaction level therefore puts structure energies on both sides of it. **No
number produced from this dataset is a clean generalization estimate**, the
held-out column included.

**The reaction and force sets are differently distributed.** The 2150 force
structures are thermally distorted geometries of a comparatively small set of
molecules (rMD17, 3BPA, QM-met); the 2742 reaction energies span the GMTKN55
breadth. A model can be good at one and not the other, and
`docs/whats-new-0.6.1.md` records that this one is.

### Reproducing any of this

```bash
# every count in this document
grep -c '^\$reaction'  my_dataset/*.gfn2ds
grep -c '^\$structure' my_dataset/*.gfn2ds
grep -h '^provenance=' my_dataset/*.gfn2ds | sort | uniq -c | sort -rn

# the atom count, which no grep above produces - it was wrong here (88 330)
# until v0.6.1 because the number had no command next to it. The geometry
# lines are `<symbol> x y z` inside a $structure block:
grep -hE '^ *[A-Z][a-z]? +-?[0-9]' my_dataset/*.gfn2ds | wc -l

# the accuracy tables in models/README.md
nn_eval --weights models/<model>.gfn2nn --dataset my_dataset \
        --split-holdout 0.1 --split-seed 20260821 --report report.md

# and, for any grouping finer than the report's seven families, one row per
# scored reaction with the provenance and reference level it carries
nn_eval --weights models/<model>.gfn2nn --dataset my_dataset \
        --split-holdout 0.1 --split-seed 20260821 --per-reaction rows.tsv
```

Both need the corpus itself, which ships in no channel — substitute your own
`--dataset`. See [`pip_reachability.md`](pip_reachability.md).

## Distillation to a static parameter file

*(was `docs/nn-xtb.md`)*


**EXPERIMENTAL.** Written 2026-09-08 against v0.6.1.

### What it produces

```bash
nn_eval --weights models/<model>.gfn2nn --dataset my_dataset \
        --distill-params distilled.txt
```

`distilled.txt` is a **static GFN2 parameter file** in the same format as
`data/param_gfn2-xtb.txt`. Any GFN2 code that reads that format reads this one.
No network, no `.gfn2nn`, no inference at run time — that is the whole point of
the object.

A companion `distilled.txt.stats.tsv` is written next to it.

### How it is built, and what it throws away

The NN predicts, per structure, a set of **shifts** to the GFN2 parameters —
per element and per shell: level energies, Slater exponents, third-order
hardness, polarizabilities, and the global D4/AES scalars. Those shifts are a
function of the local environment; that environment dependence is the model.

Distillation runs the network over every structure in the dataset, collects the
observed values for each shift key, and replaces the whole distribution with
**one number**: the median by default, the mean under `--distill-stat mean`.

So the distilled file answers "what if the network's AVERAGE correction were
baked into the parameters", and it discards precisely the thing that made the
network more than a parameter refit. `FILE.stats.tsv` records what was
discarded, per key: `n`, mean, median, standard deviation and `std/|mean|`.

That ratio is the number to read first. On the v0.6.0 model the worst keys are

| key | element / shell | n | std / \|mean\| |
| --- | --- | ---: | ---: |
| `atom.mpvcn` | Sb | 12 | 103.88 |
| `shell.third` | Al 3s | 46 | 72.83 |
| `shell.exp` | Cr 4s | 5 | 61.58 |
| `shell.lev` | Na 3s | 23 | 51.22 |

A key whose spread is a hundred times its mean has no meaningful median. The
report's "Variance disclosure" section lists these so the file cannot be used
without seeing them.

### What it costs in accuracy

The `--report` table scores all three side by side on the same reactions, and
the answer is **not** uniformly worse — the static file beats the live network
wherever the network was hurting:

| family | n | plain GFN2 | NN-xTB | distilled static |
| --- | ---: | ---: | ---: | ---: |
| w411 atomization | 140 | 120.732 | **37.063** | 74.379 |
| mor41 | 38 | 14.067 | **7.602** | 13.180 |
| other | 2448 | 9.675 | **4.613** | 7.255 |
| sconf | 17 | **1.644** | 2.451 | 1.794 |
| s66 | 62 | 0.734 | 1.411 | **0.545** |
| s22 | 22 | 0.769 | 1.259 | **0.689** |
| aconf | 15 | **0.194** | 1.257 | 0.260 |

(v0.6.0 model, `--nn-fallback on`, all 2742 reactions.) Distillation recovers
about half of the network's gain where the gain is large, and undoes most of
its damage on the non-covalent and conformer families. For a finer breakdown
than these seven families — `other` holds 2448 of the 2742 — use
`--per-reaction FILE`, which writes one TSV row per scored reaction with the
`provenance` and reference level the record carries, so any grouping can be
made afterwards without a second evaluation.

### What the file says about its own origin

`nn::distill::stamp_info` writes three `$info` keys, and `$info` is
re-serialized verbatim, so they travel with the file:

* `nn_distill` — the model, the dataset path, the statistic, and the warning
  that the environment dependence is discarded.
* `nn_distill_derived_from` — that these are MODIFIED GFN2-xTB parameters, and
  which base they were modified from.
* `nn_distill_license` — that the base is LGPL-3.0-or-later, that this file is
  a derivative of it, and where to read the full texts (`gfn2_rs --licenses`).

The last two exist because a distilled file leaves this repository as a single
text file and is then on its own. The upstream GFN2 parameter file carries no
licence header of its own — the attribution lives in this repository's
`NOTICE` — so without the stamp its holder has modified LGPL data and nothing
on it saying so. `stamped_parameters_name_their_upstream` pins that the keys
survive a write/read round trip, not merely that they are written.

The **base** is whatever `Gfn2Parameters::load` resolved: an explicit
`--param`, else `GFN2_XTB_PARAM`, else the file bundled into the binary. The
stamp records the source it actually read; only for the bundled file can it
name a pinned upstream commit.

### What is NOT in the distilled file, and never travels with it

The training dataset. It is distributed in no channel, and the stamp records
only the **path string** it was given. The values in the file are medians over
every structure in the set, so no individual record can be recovered from them.

### Scope and caveats

* The aggregation is over the structures the dataset happens to contain. A key
  seen in three structures (`atom.gam3` Pd, `n = 3`) has a median in the same
  sense that three samples have a median.
* Some learned degrees of freedom have no representation in a GFN2 parameter
  file at all; the report's "Not representable in a GFN2 parameter file"
  section lists them. Those are dropped, not approximated.
* Structures the out-of-domain guard rejected are excluded from the
  accumulation, and the count is reported (`distill_skipped`).
* `--distill-params` and `--report` and `--per-reaction` all need `--dataset`:
  the shifts are aggregated over dataset geometries, and there is nothing to
  aggregate without them.

## Where the time goes

*(was `docs/nn-xtb.md`)*


**EXPERIMENTAL.** Where the NN-xTB (`src/nn/`) time actually goes, measured
rather than guessed, and what has been done about it. Start here before
optimizing anything in this module — in particular read **Tried and rejected**
first, because the two most natural optimization ideas in this module have both
been measured and refuted.

The profile below is the v0.5.0 baseline; **Results** and **Tried and rejected**
are kept current through v0.6.0.

### How to reproduce

```powershell
$env:CARGO_TARGET_DIR = "<a scratch dir, never the shared target/>"
cargo run --release --example nn_bench -- --preset small --reps 5
# scope breakdown (stderr; also enables the noisy per-call profile_event lines)
$env:GFN2_PROFILE = "1"
cargo run --release --example nn_bench -- --preset small --reps 1 --only c5oh
```

`examples/nn_bench.rs` builds a deterministic `small`-preset calculator with
genuinely non-zero (unsaturated) head weights and times `evaluate`,
`head_gradients` and `gradient` on three references:

| case | atoms | note |
| --- | --- | --- |
| `water` | 3 | smallest molecular reference |
| `c5oh` | 19 | representative "~20 atom" organic |
| `periodic` | 8 | H2 x 4 in a 7 A cubic cell, Gamma point |

It prints `min/median` over `--reps`, plus a checksum (total energy + gradient
components) so a numerical change is visible immediately.

**Measurement caveat.** This machine normally has a live NN training run (and
often several `cargo` builds) competing for the same 16 hardware threads, so
absolute wall times drift by a factor of ~2 between quiet and busy periods and
the rayon-parallel periodic probe loop is the most sensitive of all. Always
report RELATIVE before/after measured back-to-back (ideally interleaved) on the
same machine state; never compare a number taken an hour apart.

### Profile: where the time goes (v0.5.0, before this pass)

`small` preset (3 layers, `l_max = 2`, `nu_max = 3`, 64 channels, 128 hidden,
35 heads, 1.01 M parameters). Percentages are of the named operation.

#### Molecular, 19 atoms (`c5oh`) — the shape training actually runs

| operation | ms | dominated by |
| --- | ---: | --- |
| `evaluate` | ~300 | encoder forward ~157 (52%), SCC ~101 (33%), heads ~18 |
| `head_gradients` | ~300 | `nn::analytic_zeta` ~305 (>99%) |
| `gradient` | ~560 | `nn::param_response` ~259 (46%, of which `tape_backward` ~236), fixed-p gradient ~186 (33%) |

Two facts drive everything:

1. **`head_gradients` on a molecular reference is 100% the `shell.exp`
   (Slater-exponent) closed form.** `analytic_head_gradients` covers *every*
   head class for molecules, so the finite-difference probe loop is empty — but
   its `shell.exp` block walks all `O(N_AO^2)` ordered AO pairs calling
   `contracted_pair_with_exponent_derivatives`, and everything else in that
   function (the IES eta sum, the band contraction) is under 2 ms combined.
2. **The encoder forward and the tape reverse pass are the other half.** The
   A-basis and message stages dominate the forward; the reverse pass is
   `gather`/`segment_sum`/`cg_contract` over 64-channel matrices.

#### Periodic, 8 atoms — `head_gradients` is 20x the molecular cost

There are no periodic closed forms, so every head component takes a pair of
frozen-orbital energy evaluations: 270 components x 2 signs = **540
`frozen_orbital_energy` calls per gradient** (measured 5.6 s wall, ~199 s of
summed thread CPU). Inside one call:

| term | share of `frozen_orbital_energy` CPU |
| --- | ---: |
| `nn::frozen_aes` (Ewald AES) | 55% |
| `nn::frozen_integral_cache` (AO image-pair rebuild) | 21% |
| `nn::frozen_d4` | 21% |
| `nn::frozen_ies` | 1.6% |
| repulsion / basis / H0 / Mulliken | < 1% |

The AES and D4 terms are recomputed 540 times even though only a handful of
heads can move them, and the whole image-pair list was rebuilt per probe
because its `h0_prefactor` field is parameter-dependent.

### What was done

All five changes below are **arithmetic-neutral**: the same floating-point
operations in the same order, so results are bit-identical. Each has a test
that pins that claim.

#### 1. `Moment1dAxis`: hoist the 1-D Gaussian-moment constants (`src/integrals.rs`)

`moment_1d` recomputed the Gaussian product centre, the `K_ab` prefactor (one
`exp`) and `even_gaussian_moment` (one `powf`) *inside* its power loops, and
`moment_1d_table` called it once per `(i, j)` cell — so a single primitive pair
paid dozens of transcendentals for values that never change. `Moment1dAxis`
computes them once per (primitive pair, axis) and caches
`even_gaussian_moment(n, p)` in a stack array indexed by `u + v`; the inner
`cb` factor is hoisted out of the `u` loop. `primitive_moments_up_to_quadrupole`
now builds three axis contexts instead of making nine independent `moment_1d`
calls.

This is the crate's central integral kernel, so the win is not confined to the
NN paths: the SCC integral build, the analytic gradient, the Hessian's
second-derivative integrals and the periodic image-pair build all use it.

*Pinned by* `integrals::moment_kernel_tests::moment_axis_matches_naive_bitwise`,
which keeps a literal copy of the old kernel and asserts `to_bits()` equality
over a grid of exponents, centres and Cartesian powers.

#### 2. Tape data-movement kernels use row slices (`src/nn/tape.rs`)

`gather`, `segment_sum` and `cg_contract` (forward and backward) walked their
operands with per-element `matrix[(r, c)]` indexing. They now take row slices
once and iterate those — same operand order, same accumulation order, no
per-element bounds checks. `gather` became a `copy_from_slice`.

*Pinned by* `tape::tests::slice_kernels_match_indexed_reference_bitwise`.

#### 3. `Tape::backward` stops cloning every node adjoint (`src/nn/tape.rs`)

The reverse sweep did `grads[id].clone()` on entry to every node — a full
matrix copy per node, for a tape with thousands of nodes. Because every op
references strictly earlier nodes, `grads[id]` is final once the sweep reaches
it, so it is now `take()`n for the duration of the fan-out and put back
afterwards.

#### 4. Encoder index sets and CG tables are built once, not once per layer (`src/nn/mace.rs`)

Every gather index, scatter target and Clebsch-Gordan coupling table in
`MaceEncoder::forward` depends on the graph and the angular path only — never
on the layer index — yet all of them were rebuilt inside the `layers` loop.
`edge_coupling_table` in particular expands `base_triples x n_edges` entries
(hundreds of kB per path). They are now built once before the loop and shared
by `Arc`, which removes `(layers - 1)/layers` of that work — 2/3 for the
`small` preset, 3/4 for `unified`.

#### 5. Periodic probe loop: keep the geometry, refresh only what moved (`src/nn/param_grad.rs`)

Two independent reuses, both bit-identical:

* **`FrozenIntegralCache::with_refreshed_h0_prefactors`.** An
  `AoImageIntegralPair` stores contracted Gaussian moments (geometry and Slater
  exponents only) *and* an `h0_prefactor` (`k * zeta_scale * poly * S`, which
  the Wolfsberg globals, `shell.poly` and `atom.en` all move). Reusing the pair
  list wholesale silently zeroed those gradient classes; rebuilding it per
  probe was the conservative fix. Now the moments are kept and only the
  prefactor scalar is recomputed, through the same routine on the same overlap
  value. `shell.exp` probes move the basis itself and still rebuild.
* **`FrozenTermReuse`.** The AES and D4 terms are carried across from the
  reference evaluation for every head that provably cannot reach them
  (`head_moves_aes` / `head_moves_d4`). Substituting the identical `f64` both
  branches of a central difference would have computed leaves `(E+ - E-)`
  bit-identical. AES is reachable only from `shell.exp`, `atom.dpol`,
  `atom.qpol` and the five `aes*` damping globals; D4 only from `shell.exp` and
  `global.a1/a2/s8/s9`. That is 21 and 4 of 270 components respectively.

*Pinned by* `param_grad::tests::frozen_term_reuse_is_bit_identical_for_every_head`,
which walks every head of the schema on a periodic reference and asserts the
reused energy matches a full rebuild bit-for-bit. A head wrongly declared
harmless fails there instead of silently biasing a gradient class. The physics
arbiters are
`nn::calculator::tests::periodic_frozen_head_gradients_match_full_scf_fd` (which
deliberately includes `global.ks`, the class the stale-prefactor bug zeroed) and
`periodic_nn_gradient_matches_energy_fd`.

### Results

Each row was measured back-to-back on the same machine state, per the caveat
above. Nothing here is an estimate.

| change | measured effect | conditions |
| --- | --- | --- |
| `D4SelfConsistent::scf_context()` — hoist the geometry-only D4 state (covCN, geometry caches, C6 prefetch) out of the SCC iteration | `electronic.scf_iteration` mean **93.1 → 32.7 ms**; `d4_energy_potential` mean **91.7 → 2.2 ms** | profiled 48-item trainer slice |
| `native_analytic_gradient_with_electronic` — feed the converged `ElectronicResult` into gradient assembly instead of re-running the SCC | removed a `run_electronic_core` re-run of ~9 s mean × 2623 calls; halves the displaced points of `hessian_fd_of_exact_gradient` (2 SCCs → 1) | same slice |
| Thread-local memos for `env::var` knobs and the `Mutex<HashMap>` geometry/C6 caches | removed the process-global serialization points that capped the trainer near two cores | see the parallel-scaling note below |
| `defaults::run_inner_sections_serially()` — stop nesting inner parallel sections under the item-level pool | fixed NEGATIVE scaling past ~4 rayon threads | — |
| `encoder_jacobian_and_curvature` — parallelize the `3N` direction columns (v0.6.0) | `nn::encoder_second_order` **49,121 → 29,075 ms (−41%)**; enclosing `nn::analytic_hessian` **60,402 → 40,054 ms (−34%)**; largest single call 23,661 → 14,147 ms | identical 24-item workload, `RAYON_NUM_THREADS=3`; unchanged scopes in the same runs moved −11%…+18% |

The last row is the one that matters most for the trainer's wall clock even
though the percentage looks ordinary: items run in parallel and an epoch ends
when its LAST item does, so a single slow frequency structure leaves the machine
idling on one thread. The epoch's floor is that loop.

### Tried and rejected

Every entry here was measured, not argued. They are recorded because each is
the obvious thing to try again.

* **"98.6% of the SCC is D4."** Largely a MEASUREMENT ARTIFACT: `profile::event`
  used to `eprintln!` per call, `d4.pair_count` fired every SCC iteration, and
  32 rayon workers serialized on the stderr lock — with the wait attributed to
  the enclosing scope. Distrust any `GFN2_PROFILE` number taken before events
  were changed to aggregate into a registry.
* **A thread-caching `#[global_allocator]`.** Correct (full suite green) but
  SLOWER: `NT=1` 67.2 → 84.2 s, `NT=2` 45.9 → 105 s. The regression was the
  clue that threads were short-lived, which led to the `std::thread::scope`
  root cause.
* **"Heap contention is the parallel ceiling."** It was not; nor was faer's
  internal rayon. The ceiling was per-process state: `env::var` reads and
  `Mutex<HashMap>` memos in the per-SCC-iteration path, then `thread::scope`
  spawning fresh OS threads per structure. Locate this class of problem by
  running the same work as N separate single-threaded PROCESSES — four `NT=1`
  processes each finished in 79–80 s against 67.2 s alone (nearly 4× aggregate)
  while one `NT=4` process took 76.5 s. The machine had capacity; the process
  did not.
* **"The fully-analytic frequency Hessian is the fast route."** It is not, by
  enough to matter: on 15 real structures across 6/10/15/20-atom bands the
  analytic and semi-numerical routes are within noise of each other — speedups
  0.7×–1.7×, **mean 1.13×, with no size trend**. The analytic route pays `3N`
  parameter-direction responses of its own, which cancels the `6N` displaced
  gradients it avoids. Re-take with
  `tests/nn_freq_route_cost.rs::nn_frequency_route_cost_census`.
* **"Force items are slow because the double FD pays `6N` displaced SCCs."**
  The force loss differentiates along ONE direction `w`, so its double FD is
  **two** displaced evaluations regardless of `N`. Measured through the
  production item path, the analytic adjoint is **9× SLOWER** at 27 atoms
  (49.4 s vs 5.3 s) and 3.4× slower at 9 atoms, worsening with size —
  `FORCE_ANALYTIC_STATE`'s cached decision to keep the double FD is correct.
  Re-take with `nn::train::tests::force_route_cost_census`.
* **"`1/kT` amplifies SCC noise in the smeared parameter response."** A
  plausible story, and wrong: a step scan was FLAT from `5e-4` to `4e-3`, so
  the `2.4e-8` systematic error was neither `1/h` oracle noise nor `h^2`
  truncation. It was the AES loop's tolerance, copied at `1e-8`; `1e-12` fixes
  it but needs the iteration cap at 300, not 60.

### Still on the table

* **Periodic closed forms.** `analytic_head_gradients` is molecular-only, so a
  periodic reference still pays 540 frozen-energy evaluations where a molecule
  pays none. Porting the closed forms to the Ewald kernels and the image-pair
  walk would remove the probe loop entirely — the single biggest remaining
  periodic win, and a correctness-preserving one.
* **`ParamSet::leaves` clones every weight tensor into the tape** on every
  forward pass (~8 MB for the `small` preset, ~5-6 ms). Holding leaf values as
  `Arc<Matrix>` would remove it, at the cost of touching every tape op.
* **`Matrix::matmul` round-trips through `faer::Mat::from_fn`** in both
  directions, so every small matmul pays two O(n^2) element-by-element format
  conversions. A `MatRef` view would avoid them but may select a different
  gemm kernel, i.e. it is *not* guaranteed bit-identical — it needs its own
  numerical sign-off before anyone tries it.
* **`analytic_zeta` is still the molecular bottleneck** and is a textbook
  `O(N_AO^2)` loop with no rayon coverage. Parallelizing it over `mu` would
  need a fixed-order reduction and would *not* be bit-identical (the sequential
  accumulation into `de_dzeta[shell]` interleaves across `mu`), so it was left
  alone here.

## Analytic third derivatives on the NN-xTB PES

*(was `docs/nn-xtb.md`)*


**EXPERIMENTAL.** Written 2026-09-09 against v0.6.1. Molecular systems only.

The plain-GFN2 analytic `E^xyz` has been complete since v0.6.0
(`docs/README.md` → `rust-api.md`). This page is about the NN-xTB PES, where
the parameters themselves depend on the geometry, and about how much of that
tensor v0.6.1 actually assembles.

### Why it is not just the GFN2 tensor at shifted parameters

The NN PES is

```text
E(R) = E_scc(R, p0 + s . theta(R))
```

with `theta` the bounded head outputs of the encoder. Because `theta` moves
with the geometry, the third total derivative is NOT the third derivative of
`E_scc` at fixed parameters. Writing `J = d theta / dR`, Faa di Bruno splits it
into seven groups:

```text
E_abc = E_,RRR                                (1)  fixed-parameter tensor
      + E_,RRth   [J]                   (x3)  (2)
      + E_,Rthth  [J, J]                (x3)  (3)
      + E_,ththth [J, J, J]                   (4)
      + M  [theta'']                    (x3)  (5)
      + K  [J, theta'']                 (x3)  (6)
      + G_th [theta''']                       (7)
```

`M = E_,Rth`, `K = E_,thth` and `G_th = dE/dtheta` are the same objects the
analytic NN Hessian assembles for its Eq. 25 blocks; `theta''` is its encoder
curvature.

### What v0.6.1 assembles, and what it refuses

| group | state | acceptance test |
| --- | --- | --- |
| (1) fixed-parameter tensor | **complete**, reachable | measured against FD of the analytic NN Hessian |
| (2) `E_,RRth [J]` | **complete for the REPULSION family**, missing for the other five | 9.8e-9 vs FD of that family's Hessian block |
| (3), (4) | **frozen** | repulsion only, along for the ride |
| (5) `M [theta'']` | **built, not summed** | linearity of the family walks, pinned on the production builders |
| (6) `K [J, theta'']` | **built, not summed** | polarization symmetry + linear scaling |
| (7) `G_th [theta''']` | **built, not summed** | 2.3e-10 vs FD of the Hessian's curvature block |

**"Built, not summed" is the state to read carefully.** Groups (5), (6) and (7)
each have a verified builder — `parameter_chain_third_blocks` and
`encoder_curvature_third_block`, callable on their own, each landed with an
acceptance test against a finite difference of the next lower order. What they
do not do is contribute to a total, because groups (3), (4) and five families'
worth of (2) are absent.

So `NnThirdDerivativeMode::Chain` — the assembled seven-group tensor — is
**REFUSED**. A partial sum is not returned: it would be a wrong number rather
than an approximate one. This is the staging rule `nn::hessian_analytic` landed
its head families under.

The rejection prints the whole table, one line per group, marked `BUILT, not
summed` or `MISSING` with what each is waiting on. That message went stale once
— it kept reporting group (7) as blocked on a third-order encoder pass after
`nn::tape` had grown one — so
`chain_mode_refuses_and_names_what_is_missing` now pins the built/missing
distinction and every group number, not just that some groups are named.

What IS reachable is `NnThirdDerivativeMode::FrozenParameters`: group (1)
evaluated at the parameters the network produced AT THIS GEOMETRY.

```bash
cubic_check --xyz water.xyz --no-fd --form block --block-coords 0 \
            --nn-weights models/nnxtb-v0.6.1-provisional.gfn2nn
```

`--nn-weights` requires `--no-fd`: this binary's finite-difference oracles
displace a PLAIN-GFN2 energy closure, so comparing them against an NN tensor
would measure the difference between two potential-energy surfaces rather than
a derivative error.

#### What the frozen mode is worth

It is a well-defined quantity, not a truncation with a hand-wave: the exact
third derivative of the GFN2 PES whose parameters are pinned at
`p0 + s theta(R0)` — the same object a distilled static parameter file gives,
except pinned at the geometry of interest rather than as a median over a
dataset.

Measured against the central difference of the exact analytic NN Hessian, on
water:

| model | \|frozen\| | \|FD\| | gap / \|FD\| |
| --- | ---: | ---: | ---: |
| restricted 3-head schema, head magnitude x300 | 1.592e1 | 1.565e1 | **0.029** |
| **shipped v0.6.0 model, full schema** | 5.134e0 | 5.484e0 | **0.092** |

So the frozen mode captures about **91%** of the true third derivative on this
system, and groups (2)-(7) are worth the remaining 9%. That is not negligible
for anharmonic work, which is why the chain is being built rather than
declared unnecessary — but it does mean the frozen tensor is useful today.

Note the ordering: the *inflated* restricted schema shows a SMALLER gap than
the real model. The chain terms all carry a factor of `J`, so inflating the
head magnitude inflates them — but the restricted fixture has only three
repulsion heads, while the real model runs the AES, D4, exponent and charge
families too. Head count beats head magnitude here.

### The pieces underneath

Building groups (5)-(7) needed three new layers, each verified on its own
before the group that consumes it.

**Third-order tape passes** (`nn::tape`). `forward_tangent2` propagates the
mixed second value tangent; `backward_with_two_tangents` is
forward-over-forward-over-reverse, returning `(g, g_u, g_v, g_uv)`. Verified
against finite differences of the existing first- and second-order passes over
a graph exercising every op — including `cg_contract` with the SAME node on
both inputs, which is where a rule that forgets one of the two cross terms
shows up. Worst relative deviation **2.7e-11**, and both passes reproduce the
existing `backward` / `backward_with_tangent` to 1e-12, so the Hessian path
they extend provably did not move.

**Third-order featurization** (`nn::radial`, `nn::spherical`, `nn::mace`).
`R'''` for the Bessel basis and its polynomial envelope; a constant
third-derivative table for the real spherical harmonics (the `l <= 3`
representatives are cubic, so their third derivatives are constants, and
`l <= 2` is identically zero); and the second tangent of the unit-vector
projector chain. Assembled by `position_gradient_second_tangent`, verified
against FD of the analytic Hessian-vector product at **9.0e-11**, with rigid
translations annihilating it.

**Contraction with a second factor** (`nn::hessian_analytic`). The `K` block
accumulates in SLOT space (`m x m`) rather than Cartesian (`ndim x ndim`)
inside every AO-pair walk; that shape is the optimization and it is untouched.
`slot_space_to_cartesian_pair` makes the second factor a parameter, and
`slot_space_to_cartesian` delegates to it with both factors equal — the loop
nest, the accumulation order and both sparsity skips are unchanged, pinned
BIT-for-BIT by `two_factor_contraction_reproduces_the_square_form_bitwise`.

Group (6) is then reached by polarization,
`k_{J+T} - k_J - k_T = J K T + T K J`, of which two of the three walks are
needed anyway — so it costs ONE extra family walk and no family internals.

### Cost

Groups (5)-(7) are `O(3N)` encoder passes per contracted direction, the same
order as the analytic Hessian's own encoder sweep — not the `(3N)^2` a pure
forward-mode third derivative would need. Group (5)+(6) additionally costs
three family walks (two of which are needed regardless).

Ask for the `block` or `vec` output form. The `dense` form materializes
`3N^3` and is for validation on small systems.

### A note on the head bound

The heads end in a bounded map. Under the paper's hard clamp
(`--bound clamp`, the default) a head that REACHES the bound puts a kink in
the PES: the true derivative is `scale` on one side and `0` on the other, so
the Hessian carries a delta and the third derivative does not exist. No
derivative convention repairs that, which is why reaching the bound is treated
as out-of-domain by `NnFallbackPolicy` rather than differentiated.

Away from the bound the straight-through convention IS the exact derivative —
`B` is exactly linear there. `NnEvaluation::saturation_fraction` is
`max |output| / SHIFT_LIMIT` over every head, a MAXIMUM and not a fraction of
heads, so any value below 1.0 means no clamp is active anywhere.

v0.6.1 adds `nn_train --bound tanh`, the analytic
`SHIFT_LIMIT tanh(SHIFT_SCALE x / SHIFT_LIMIT)`. It agrees with the clamp to
third order in a small argument (0.003% at a tenth of the bound, 0.3% at half)
and saturates to the same limit, but every derivative is exact everywhere and
no straight-through convention is needed. The choice is recorded in the
`.gfn2nn` header, because the weights of a model trained under one bound do
not transfer to the other once any head approaches it.

**Group (1) never differentiates through the bound at all** — it consumes the
overlaid parameter VALUES, which are exact whether or not a head is clamped.
Only the tape-borne groups inherit the convention.

### Scope

Molecular only, matching `crate::third_derivatives`, whose molecular
restriction is by design rather than deferred work: periodic (lattice-image /
Ewald) third derivatives are out of scope. The electronic block is
closed-shell and integer-occupation only, guarded the same way.

The third derivative is **not a training target** and is not differentiable
with respect to the network weights. That was never required.

## Divergence from the paper and the official capsule

*(carried forward from the retired v0.5.0 engineering notes, which
`THIRD_PARTY_NOTICES.md` and `src/nn/` point at. It is kept because it is the
only record of where this implementation deliberately departs from the work it
is based on, and that is not derivable from the code.)*

Before Phase 5 started, a gate document (`docs/nn_design_review.md`) recorded a
line-by-line self-critique of the planned NN-xTB implementation against Xia et
al., *Nat. Commun.* **17**:7302 (2026), its SI, and the official CodeOcean
capsule (1479726, MIT, (c) 2025 Yufan Xia). The review document was retired
before release; everything in it that is not derivable from the code is
preserved here.

**Deliberate divergences that still hold in the released code:**

- **e3nn numerical parity is not claimed.** The encoder is a from-scratch Rust
  MACE; spherical-harmonic/CG normalization and radial-basis constants are not
  guaranteed to match e3nn/PyTorch. Consequences: transferring published MACE
  weights needs the converter's parity check, and feature *distillation* is
  the robust transfer path when conventions differ. Our own trained weights
  are self-consistent regardless; equivariance tests pin the symmetry
  properties, not the e3nn normalization.
- **Eq. 16 update parametrization.** The per-element update is a shared dense
  per-`L` channel mix `U_L` plus per-element *diagonal* residual gains
  `V_L[z]` (product-basis path weights as per-channel vectors). Full
  per-element `ch x ch` updates at 256 channels would be ~0.5 GB of weights;
  the compromise keeps the Z-dependence at the planned few-million-parameter
  scale.
- **Head structure follows the paper text, not the capsule.** The capsule uses
  one residual head per scalar output (3 residual blocks of width 128 +
  Linear-to-1) fed by `[element one-hot ++ invariant features]` with
  per-output half-ranges; this crate implements the text's per-parameter-type
  3-layer MLPs with `clamp(1e-4 x, +-1/2)` and a straight-through estimator.
- **Radius-type parameters: no longer a divergence.** The capsule learns
  `arad`, `rcov`, `mprad`, `mpvcn` (the k_poly polynomial radius, the CN
  counting radius, and the two AES damping radii), and so does this crate as of
  this release. They were the hard ones precisely because they feed the
  CN/AES *geometry* chains rather than sitting in a prefactor, so every jet and
  Hessian walk had to reach them through the `Gfn2Parameters::*_for_atom`
  accessors instead of the frozen tables — a wiring bug that class actually had,
  and that the analytic-vs-FD probes caught.

  All four are now covered to SECOND order as well, `atom.rcov` last: it is the
  only head that reaches the energy through an intermediate variable, so it is
  routed as an effective coordination-number tangent through the CN's two
  consumers (the H0 onsite level and the AES damping radius). The D4 covCN keeps
  its own frozen radii — deliberately, since it is a different constant set.
  (`3rd_scale` = per-shell K_{a,l} and the per-atom electronegativity `en`, also
  capsule-learned, were added earlier — see the "learnable set" entry above.)
- **Dataset scale.** The paper trains on ~millions of structures
  (SPICE/MACEOFF23, VQM24, GMTKN55+DES15K); this project trains on a curated,
  provenance-checked literature dataset. All accuracy claims are scoped to
  the bundled report's held-out split, never to the paper's benchmark
  numbers.
- **Pair-specific D4 parameters** are excluded — by the paper itself (SI
  Note 1, "Not Included").
- **Dipole moments** are not among the unified model's training targets (SI
  Note 3b: dipole variants used post-hoc task-specific heads); dipoles are
  evaluation-only here as well.

**Official capsule findings worth keeping on record:**

- **Per-atom parameters are the official mechanism too**: the capsule runs
  dxtb with `per_atom: true` and even materializes per-atom xtb parameter
  files — independent validation of this crate's `AtomOverlay` design.
- **Architecture confirmed** against `train_unified.yaml`: hidden irreps
  `256x0e+256x1o+256x2e+256x3o`, `num_interactions 4`, `max_ell 3`,
  `correlation 3`, `r_max 5 A`, output scaling `1e-4`.
- **No dropout, anywhere.** The whole capsule (vendored `dxtb` and `mace`
  trees included, every `.py`/`.yaml`/`.md`) has zero occurrences of
  dropout, and no BatchNorm/LayerNorm in the model path. The reference
  implementation's regularization is exactly what this crate implements:
  AdamW weight decay (default `1e-5`; the unified config ships `1e-8`),
  global gradient-norm clipping at 0.5, and ReduceLROnPlateau. The head
  clamp `clamp(1e-4 x, +-1/2)` is the architectural regularizer. Dropout
  would also be actively harmful here: head outputs feed a *physical*
  parameter overlay, and a stochastic mask would make the SCC solve — and
  the frozen-orbital parameter gradients — non-deterministic.
- **Task weights 10/10/1** (NCI/relative-energy : force+energy : frequency)
  with a force-loss prefactor curriculum (100 -> 1). With this crate's
  pre-normalization bringing each loss term to ~10, `w_energy = w_force = 1,
  w_freq = 0.1` reproduces the official ratio.
- **Adopted from the capsule**: gradient-norm clip 0.5, `starting_lr = 1e-4`,
  and the KO exponent `gexp` (= param-file `alphaj`) in the learnable
  globals. The capsule's dxtb-only knobs (`wexp`, `klight`, `s10`, bare
  `s`/`p`/`d`) have no GFN2 param-file counterpart here.

**Review-time decisions later superseded (so the retired document cannot be
quoted against the shipped behaviour):**

- The originally planned frozen-Delta-p force was dropped *during* the review:
  paper Eq. 23-25 include dp/dR, and the shipped force is the exact
  `[fixed-p analytic gradient] + grad_R[g^T Delta-p(R)]` reverse pass.
- The review excluded the frequency loss (`w_freq != 0` was a hard error);
  it was later implemented (semi-numerical NN Hessian over exact analytic
  forces + Hellmann-Feynman mode-projected adjoint — see the frequency-loss
  entry above).
- The review's frozen-orbital *finite-difference* dE/dp strategy was later
  replaced by analytic parameter gradients for every molecular head class
  (zeta included); FD probes remain only on the periodic path.
- The "I_learn reconstructed without SI" caveat was resolved mid-project when
  the SI was obtained: the reconstruction matched Supplementary Note 1
  exactly (atom/shell-wise) and the globals were extended to the full
  22-key set.
