# Bundled NN-xTB models

**EXPERIMENTAL, and every model here is PROVISIONAL.** Read this before using
one for anything you care about.

Nothing in this directory is ever deleted: a release adds a model, it does not
replace one, so a result from an earlier version stays reproducible.

## Where the model is, per channel

`--nn-weights` and `nn_weights=` take a filesystem path, resolved against the
working directory. From a checkout or an unpacked release archive that is this
directory:

```bash
gfn2_rs --xyz water.xyz --nn-weights models/nnxtb-v0.6.1-provisional.gfn2nn
```

A `pip install` has no such root, so since v0.6.1 the wheel carries the current
model **inside the importable package** and names it:

```python
import gfn2_rs
gfn2_rs.bundled_model_path()      # absolute path to the file
gfn2_rs.BUNDLED_MODEL_NAME        # nnxtb-v0.6.1-provisional.gfn2nn
```

That copy lives at `python/gfn2_rs/models/` in the source tree and is
**byte-identical** to the one here — same weights, second distribution channel.
`tests/attribution.rs` hashes both and fails if they ever differ. The crate and
the sdist carry the package copy; this directory is what the release zip
carries, including the superseded models the wheel leaves out.
`docs/pip_reachability.md` has the reasoning and the size arithmetic.

## How to read the accuracy tables

A MAE in kcal/mol says nothing on its own. What matters is its size against the
quantity being computed, and that scale is a property of the dataset, so it is
the same for every model here:

| family | n | median \|ref\| (kcal/mol) |
| --- | ---: | ---: |
| W4-11 atomization | 140 | 280.8 |
| MOR41 transition metal | 38 | 34.2 |
| SCONF conformers | 17 | 5.54 |
| S22 non-covalent | 22 | 4.54 |
| S66 non-covalent | 62 | 4.19 |
| **ACONF conformers** | 15 | **1.30** |

A 1.3 kcal/mol MAE is 0.5% of a W4-11 atomization energy and 100% of an ACONF
conformer difference. The per-model tables below quote the MAE; divide by this
column before drawing a conclusion.

Quote the **`--nn-fallback on` (default)** report for per-family comparisons: it
scores every reaction, so `n` matches across models. The `off` report
reproduces the training log and carries the SCC-robustness counts.

## `nnxtb-v0.6.1-provisional.gfn2nn`

| | |
|---|---|
| preset | `small` (3 layers, `l_max = 2`, 64 channels, 128 hidden) |
| schema | `default_v050` less `global.gam3s/gam3p/gam3d1/gam3d2`, `atom.dpol`, `global.kdiff` |
| head bound | `clamp` (the paper's; `--bound tanh` is new in v0.6.1 but this model predates it) |
| seed | 20260821 |
| optimizer | AdamW, `lr` 2.5e-5, `--energy-normalization wtmad2` |
| epochs | 30, warm-started from the v0.6.0 lineage; **the best-holdout checkpoint, which is the last one, at epoch 29** |
| training elements | 47 (`train_elements` in the header) |
| SHA-256 | `CCD73E3E18C28559BA816DBA59EA63D1FAE5BB4C5CCC330DE459AD7B64A4C339` |

> **The header's `provenance` line was scrubbed before release.** `nn_train`
> records its own `--dataset` argument there, which named a local directory that
> does not ship in any channel; it now reads `dataset=<caller-supplied>`. Only
> that free-text field changed: the tensor table is byte-identical to what the
> trainer wrote, the file's FNV-1a checksum was recomputed, and the model
> reproduces the same energies, frequencies and head saturation to the last
> digit. The same scrub was applied to the v0.6.0 model, whose weights are also
> unchanged.

The run went to completion, and `--select-by holdout` picked its final
checkpoint: the held-out MAE improved at every evaluation, 6.386 (@4), 6.302
(@9), 6.186 (@14), 6.143 (@19), 6.083 (@24), **6.009 (@29)**, and so did the
held-out RMS and the force and frequency residuals.

**A monotone holdout curve that never turns up is a run that stopped early, not
one that converged.** Nothing here says epoch 29 is the best this
architecture can do — it says the budget ran out before the curve did. The
training loss was NOT monotone over the same stretch (29.426 at epoch 24,
28.716 at 28, 29.408 at 29), which is the ordinary reminder that the two curves
are different quantities and only the held-out one decides anything.

### Against the incumbent, `--nn-fallback on`, all 2742 reactions

`n` is identical across models here by construction, so these rows compare
directly.

| | n | plain GFN2 | v0.6.0 | **v0.6.1** |
| --- | ---: | ---: | ---: | ---: |
| all reactions, MAE | 2742 | 15.031 | 6.180 | **5.284** |
| all reactions, RMS | 2742 | 49.888 | 17.972 | **14.833** |
| all reactions, max abs | 2742 | 533.724 | 345.295 | **268.123** |
| held-out, MAE | 274 | 16.534 | 6.550 | **6.009** |
| held-out, RMS | 274 | 49.266 | 17.850 | **15.030** |
| held-out, max abs | 274 | 301.807 | 154.945 | **120.595** |

### Per family (MAE, kcal/mol; lower is better)

| family | n | plain GFN2 | v0.6.0 | **v0.6.1** | vs v0.6.0 |
| --- | ---: | ---: | ---: | ---: | --- |
| w411 | 140 | 120.732 | 37.063 | **28.129** | better |
| mor41 | 38 | 14.067 | 7.602 | **7.212** | better |
| other | 2448 | 9.675 | 4.613 | **4.133** | better |
| sconf | 17 | *1.644* | 2.451 | **2.040** | better |
| s66 | 62 | *0.734* | 1.411 | **1.238** | better |
| s22 | 22 | *0.769* | 1.259 | 1.516 | **worse** |
| aconf | 15 | *0.194* | 1.257 | **0.946** | better |

Six of the seven families improved. The one that did not is `s22`
(1.259 → 1.516).

**The aggregate gain is not spread evenly, and three families moved the wrong
way late in the run.** Against this run's own epoch-19 checkpoint — which was
the candidate before the run finished — `w411` fell 30.515 → 28.129, `aconf`
1.072 → 0.946, `mor41` 7.254 → 7.212 and `other` 4.163 → 4.133, while `s66`
rose 1.059 → 1.238, `sconf` 1.975 → 2.040 and `s22` 1.486 → 1.516. The
held-out MAE improved (6.143 → 6.009) because `other` and `w411` carry the
count and the scale, not because every family did.

So the last ten epochs bought accuracy where plain GFN2 is already bad and
gave a little back where it is good. That is the same trade the whole model
makes, sharpened — and it means the warning below applies MORE strongly to
this checkpoint than it did to epoch 19, not less.

**The non-covalent and conformer regression against plain GFN2 is REDUCED but
NOT REMOVED.** The italicised plain-GFN2 cells are still the best column in
their row. Concretely:

> **Do not use this model for S22/S66 non-covalent interaction energies, or
> for ACONF/SCONF conformer energies.** Plain GFN2 is better there — by 4.9x
> on ACONF, 2.0x on S22, 1.7x on S66 and 1.2x on SCONF. Use it where plain
> GFN2's own error is large: atomization energies, transition-metal
> reactions, and the bulk `other` set.

The crossover is around a plain-GFN2 MAE of 2-3 kcal/mol, unchanged in
character from v0.6.0 — `--energy-normalization wtmad2` narrowed the gap
without closing it.

#### Two reasons the non-covalent families may be harder than they look

Neither is a fix, and neither has been tested. They are recorded because the
obvious next attempt — reweight the loss again — has now been tried and did not
close the gap, so the next attempt should be something else.

* **The head with the most direct claim on this physics was not in the run.**
  `--drop-heads` removed `atom.dpol` along with the `gam3*` and `kdiff` heads.
  `dpol` is the dipole polarizability of GFN2's anisotropic-electrostatics
  block — the term non-covalent interaction energies actually turn on. It was
  dropped because it kept reaching the clamp, not because it was judged
  useless. v0.6.1 adds `nn_train --bound tanh`, a smooth bound whose derivative
  does not die at saturation, which is precisely the condition that forced the
  drop. **Restoring `atom.dpol` under `--bound tanh` is the first thing to try**
  — with the caveat that another head may then saturate in its place.
* **These families' numbers are not a clean generalization estimate.** S22 and
  S66 reactions each reference a dimer and its two rigid monomers, and the
  ACONF/SCONF reactions share a common reference conformer, so a random split
  at the reaction level leaks structure energies across it
  (`docs/nn-xtb.md`). The measured NCI numbers could be flattering or
  punishing; a family-level split is needed before they mean much. They are
  also 116 of 2742 reactions, so the gradient budget goes elsewhere whatever
  the normalization.

### Zero-force residual gradient

Aggregate RMS of the analytic gradient over the `zero_force` structures
(Eh/bohr; the reference is 0):

| method | v0.6.1, over 505 structures |
| --- | ---: |
| plain GFN2 | 1.3536e-2 |
| NN-xTB | 1.3608e-2 |
| distilled static | **1.2431e-2** |

**Not comparable to the v0.6.0 row below**: the dataset revision raised the
`zero_force` count from 16 to 505, so the two measure different populations.
Within v0.6.1's own set the NN column is marginally WORSE than plain GFN2 —
another way of saying the force term has not been the binding constraint on
this run.

### The fallback is not carrying this model

`--nn-fallback off` — the mode that reproduces the training log and removes the
out-of-domain rescue — gives **the same numbers**:

| | `--nn-fallback on` | `--nn-fallback off` |
| --- | ---: | ---: |
| all reactions, MAE | 5.284 | 5.285 |
| held-out, MAE | 6.009 | 6.009 |

The policy fired on **4 of 6391 structures** (`cccbdb_nao2_12034127`,
`cccbdb_vo_12035982`, `carbhb12_1N`, `heavysb11_teme`), which is why the two
columns differ in the fourth digit at all. Every structure converged under
every method in both modes.

That is worth stating because it is not automatic: a model can look good on the
default because the policy quietly substitutes plain GFN2 wherever the network
is out of its depth. Here the two modes agree to the third digit, so the
accuracy above is the learned correction's own.

### SCC robustness and out-of-domain

**Every structure converged under every method, in both fallback modes** — 0
ladder failures and 0 reactions excluded for want of a converged species.
The incumbent had **13** failing (structure, method) pairs and **7** excluded
reactions under `--nn-fallback off`. That is an improvement no accuracy column
shows, and it is what makes the `off` numbers above comparable at all.

5 of 6391 structures were scored as plain GFN2 because the out-of-domain policy
rejected the learned correction (v0.6.0: 3): `cccbdb_nao2_12034127`,
`cccbdb_vo_12035982`, `cccbdb_ko_12401706`, `carbhb12_1N`, `heavysb11_teme`.

### Reproduce

```bash
nn_eval --weights models/nnxtb-v0.6.1-provisional.gfn2nn --dataset <your corpus> \
        --split-holdout 0.1 --split-seed 20260821 \
        --report report.md --per-reaction rows.tsv
```

Add `--nn-fallback off` for the numbers that reproduce the training log.

---

The v0.6.0 rows above were measured the same way. Its own zero-force figures,
over the 16-structure revision it was trained against: plain GFN2 median
5.62e-3 / RMS 9.06e-3; v0.6.0 median 1.070e-2; distilled static RMS 8.836e-3.
Its SCC robustness under `--nn-fallback off`: 13 (structure, method) pairs
failed every ladder rung and 7 reactions were excluded for want of a converged
species.

## `nnxtb-v0.6.0-provisional.gfn2nn`

A checkpoint of a training run that was still going when v0.6.0 was cut. It is
included so the release is usable end to end, not because the run finished.

| | |
|---|---|
| preset | `small` (3 layers, `l_max = 2`, 64 channels, 128 hidden) |
| schema | 35 heads — `default_v050` less `global.gam3s/gam3p/gam3d1/gam3d2` |
| seed | 20260821 |
| optimizer | AdamW |
| dataset | local training corpus (2227 reactions, 6391 structures) |
| epochs | ~42 (a resume; the checkpoint carries the best-holdout weights) |

### What it does well, and what it does worse than plain GFN2

Measured over all 2226 scorable reactions with `--nn-fallback off`, against the
plain GFN2 baseline on the same reactions. **Both columns are MAE in kcal/mol,
lower is better.**

| subset | n | plain GFN2 | this model | |
|---|---:|---:|---:|---|
| W4-17 atomization | 74 | 190.340 | **43.620** | 4.4x better |
| W4-11 atomization | 140 | 120.732 | **37.612** | 3.2x better |
| ALKBDE10 | 10 | 63.649 | **40.874** | 1.6x better |
| BH76 barriers | 76 | 17.216 | **10.480** | 1.6x better |
| MOR41 | 37 | 14.084 | **7.344** | 1.9x better |
| … | | | | |
| S66x8 noncovalent | 462 | **0.591** | 1.174 | **2.0x WORSE** |
| S22 / S66 | 84 | **0.75** | 1.3 | **~1.8x WORSE** |
| ACONF conformers | 15 | **0.194** | 1.677 | **8.6x WORSE** |
| RG18 rare-gas dimers | 18 | **0.112** | 0.398 | **3.6x WORSE** |
| SCONF conformers | 17 | **1.643** | 2.366 | **1.4x WORSE** |

The pattern is systematic, not noise: the model wins wherever plain GFN2's own
error is large and loses wherever it is small, crossing over at a plain-GFN2 MAE
of about 2–3 kcal/mol. The cause is that this run trained on an UNWEIGHTED
squared kcal/mol energy loss, so subsets whose reference energies are hundreds
of kcal/mol took the whole gradient budget. v0.6.0 adds
`nn_train --energy-normalization wtmad2` for exactly this, and this model
predates it.

**So: do not use it for noncovalent interactions, conformer energies or
dispersion-bound complexes.** Plain GFN2 — and, on those subsets, even the
distilled static parameter file — is better there.

### Other known limitations

* **It saturates.** `atom.dpol` on carbon sits at ~0.99 of its clamp bound. A
  saturated head's straight-through gradient no longer matches the true
  derivative, so forces and Hessians from it are less trustworthy than its
  energies. v0.6.0's default `--nn-fallback` reports this
  (`NnEvaluation::extrapolation_warning`) instead of silently substituting
  plain GFN2, because substituting measured WORSE — see the CHANGELOG.
* **It does not record its training elements.** The file was written before
  v0.6.0 added the `train_elements` header key, so `--nn-element-coverage`
  cannot check it and is skipped. Absence of the record is not evidence of
  coverage. The dataset it trained on contains H, C, N, O in quantity and
  F/Cl/S/P/Br/B/I/Si/Al/Li thinly (22–298 structures each); anything else is
  effectively untrained.
* **The run was not finished**, and its later epochs were degrading in ways the
  loss does not show: items were being skipped for saturation and two
  structures had been quarantined for SCC failure.

### Reproducing the numbers above

```bash
nn_eval --weights models/nnxtb-v0.6.0-provisional.gfn2nn --dataset my_dataset \
        --split-holdout 0.1 --split-seed 20260821 --nn-fallback off --report report.md
```

`--nn-fallback off` is what the TRAINING log measures. The default (`on`) is
what a caller of the model gets; report both, never one alone.
