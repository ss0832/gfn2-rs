<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# What's new in v0.6.1

Reader-facing notes. `CHANGELOG.md` has the exhaustive list with the
measurements; this is what changed and what you have to do about it.

## Read this first if you have periodic results from an earlier version

**Slab and wire energies that included AES are affected.** The anisotropic
electrostatics applied its Yeh-Berkowitz slab correction with the *full* cell
dipole, while the Ewald sum it corrects deliberately leaves charge-charge to
the Coulomb path. The extra term is proportional to `1/V`, so on a slab it
decayed only as one over the vacuum thickness and never settled.

Measured on a water layer in a 12 x 12 bohr cell: doubling the vacuum from 60
to 120 bohr moved the total energy by **1.4e-4 hartree**, and halved again with
every further doubling. After the fix the same sweep from 60 to 480 bohr moves
3.0e-14 hartree.

What this means in practice:

* **Affected:** any 2D-periodic (`pbc="T T F"`) or 1D-periodic run with AES on,
  which is the default. The size of the shift depends on the vacuum thickness
  the input happened to use and on the layer's dipole; a non-polar slab is
  barely affected, a polar one can move by ~1e-4 hartree.
* **Not affected:** fully periodic (3D) cells, molecules, and any run with
  `--no-aes-scf`. The Coulomb slab sum was already exact — vacuum-independent
  to 3e-11 hartree at fixed charges — so the drift was entirely AES.
* **What to do:** re-run affected slab and wire calculations. Relative energies
  between structures computed in the *same* cell are much less affected than
  absolute ones, because the spurious term depends on the cell rather than the
  geometry, but it is not constant when the dipole changes.

`physics::slab_energy_is_independent_of_the_vacuum_thickness` now asserts
flatness for the slab and prints how far the same layer treated as a crystal is
from flat (2.8e-4 hartree per doubling), so the reason for the separate 2D path
is on the record.

## Cell relaxation

```bash
gfn2_rs --xyz crystal.xyz --opt-cell full --opt-stress-tol 1e-6
gfn2_rs --xyz crystal.xyz --opt-cell volume     # shape free, volume held exactly
gfn2_rs --xyz slab.xyz    --opt-cell full       # relaxes in-plane only
```

The L-BFGS optimizer steps in six strain parameters alongside the atomic
coordinates, so a periodic structure can relax its cell.

* `full` frees shape and volume; `volume` frees the shape and holds the volume
  **exactly** (the deformation is rescaled by `det(I + eps)^(-1/3)`, measured to
  preserve the volume to 1.5e-16 relative, not to first order in the strain);
  `fixed` is the default and is what every earlier version did.
* Only strains between periodic axes are free. A slab relaxes in its plane and
  never along the vacuum, and `--opt-cell volume` on a slab is **refused by
  name** — a partially periodic cell's volume is set by whatever vacuum
  thickness the input chose, so constraining it constrains nothing physical.
* Convergence needs the force **and** the free stress below their tolerances
  (`--opt-stress-tol`, default 1e-6 Eh/bohr^3). The per-iteration line and the
  trace TSV gain `stress_max` and `volume_bohr3`; the run ends with
  `opt_final_stress_Eh_per_bohr3`, `opt_final_lattice_bohr[k]` and
  `opt_final_volume_bohr3`, and the written extXYZ carries the relaxed cell.

How it is verified, since a cell gradient is easy to get subtly wrong: the
strain block is `V sigma F^-T`, and both the inverse and the transpose there
change nothing on a cubic cell and everything on a triclinic one. So every one
of the `3N + 6` parameter derivatives is differenced against the energy the same
code produces, on a triclinic cell at non-zero strain — 8.6e-7 for `full`,
4.0e-7 for `volume`. A hydrogen wire relaxed from 4.2 and from 2.6 bohr reaches
the same lattice constant (3.19370 against 3.19365) and the same energy to
8e-9 hartree.

The molecular path is unchanged **bit for bit**; the test compares the two
trajectories with `f64::to_bits`.

Rust callers set `LbfgsOptions::cell_relaxation` and `stress_tolerance`. From
ASE, the stress masking below makes `FrechetCellFilter` behave on a slab.

## Reading an SCC iteration

`scf_converged true` says the residual reached its tolerance. It does not say
whether the iteration got there in three steps or nearly failed to. Every run
now also prints:

* `scc_verdict` — **converging**, **sloshing** (over-correcting) or **stiff**
  (converging at a rate that will not arrive), read off the ratios of
  consecutive residuals;
* `scc_class` — insulator or metallic, from the frontier gap and whether the
  occupations came out fractional;
* `scc_residual_final`, `scc_residual_best`, `scc_residual_iterations`.

`--scc-trace FILE` writes the whole residual sequence with its ratios.

The two failing verdicts want **opposite** remedies, which is why they are told
apart: damping a stiff iteration makes it creep more slowly. On a *stiff*
verdict the CLI now converges at a raised electronic temperature and anneals
back down to the requested one **before** it tries the convergence ladder,
because every rung of that ladder is a variation on damping. The final solve is
at exactly the requested temperature, so this is a convergence aid and not a
change of method — measured against a direct solve, 3.6e-15 hartree.

`--scc-preset auto|insulator|metal` picks which regime's settings to start
from. `auto` (the default) starts from the insulator settings and switches only
if the first attempt fails *and* the solution classifies as metallic — decided
by measuring, not by guessing before any diagonalization exists.

### The one thing this does not fix, stated plainly

A **metallic cell at zero electronic temperature on a k-mesh does not
converge.** `docs/measurements.md` has the census, and the diagnosis is a
2x2 factorial rather than a hypothesis: the unstable quantity is the
self-consistent *multipole* (AES) response, and it needs zero electronic
temperature as well — switch off either and the same system converges in a
handful of iterations. Any symmetry breaking at all triggers it; 1e-8 bohr,
about what an angstrom-to-bohr conversion costs, is enough.

The remedy is the finite electronic temperature the physics wants anyway, and
the shipped 300 K default already provides it. `--scc-preset metal` warns when
`--etemp` is 0.

`--kerker-beta` implements the charge-space analogue of plane-wave Kerker
mixing, damping each eigenmode of the shell Coulomb kernel by
`1/(1 + beta lambda)`. It is **off by default because it was measured not to
help**: on the metallic fixtures it ranges from neutral to harmful, and on the
one hard case that converged without it, it stops it converging. That follows
from the diagnosis above — it preconditions the charge residual, and the charges
are not what is diverging. It ships because its per-eigenmode behaviour is
exact and tested, and a system whose instability really is in the charge
distribution may want it.

## Orbital energies and the frontier

```bash
gfn2_rs --xyz mol.xyz --orbitals                 # energies, occupations, HOMO/LUMO/gap
gfn2_rs --xyz mol.xyz --orbital-coefficients     # and the MO matrix
```

The SCC always produced these; nothing reported them.
`ElectronicResult::frontier_orbitals()`, the Python accessors
(`result.homo_lumo_gap_ev`, `result.orbital_energies_hartree`, ...) and the ASE
calculator (`get_orbital_energies()`, `get_homo_lumo()`) expose the same
analysis.

Three things the definition has to get right, each pinned by a test:

* occupations are fractional at any non-zero electronic temperature, so the
  occupied/empty split is a threshold at half the channel's capacity —
  `integer_occupations` says whether that was a formality or a judgement call;
* a doublet's singly occupied orbital sits at exactly half capacity in the
  spin-summed channel and is the **HOMO**, with a tolerance, because a
  finite-temperature fill lands it a few parts in 1e9 short of it;
* on a k-point run the gap is the **fundamental** one, taken across the whole
  Brillouin zone, and `gap_is_indirect` says when its two ends sit at different
  k-points.

Refused on the divide-and-conquer path, whose pooled subsystem eigenvalues are
not bands of one Hamiltonian.

## CLI corrections

* **`--gradients` alone printed no gradient.** It did not imply `--electronic`,
  so the run fell through to the fixed-charge path and reported a
  repulsion-only energy with no gradient and no warning. `--gradients` and
  `--stress` now imply it, as every other output flag already did. Nothing that
  produced output before changes.
* **Stress components touching a non-periodic axis are reported as zero**, in
  the CLI, the Python bindings and ASE alike, with `stress_masked_axes` naming
  which. Along a vacuum axis the strain derivative measures what happens when
  the vacuum is stretched, divided by a volume the input chose; it is not a
  stress, and reporting one invited `FrechetCellFilter` to relax the vacuum.
  `result.unmasked_stress_hartree_per_bohr3` has the raw tensor.
* **`--molden` with `-u/--uhf`** now names the way out. `-u` switches
  `--spinpol` on by itself, so an open-shell Molden export tripped a rejection
  the user never asked for; the message says to add `--no-spinpol`.
* **The D4 dispersion cutoff follows whether a cell is periodic at all**, not
  whether it is periodic in all three directions. A slab used to get the
  molecular 60 bohr cutoff — a shorter dispersion sum over what is still an
  infinite lattice.
* **A 1D-periodic cell warns once** that its electrostatics are a direct sum
  truncated at the short-range cutoff: there is no 1D Ewald here, so the
  long-range tail along the wire is not summed to convergence.
* **Removed flags stay recognised** and are refused with a sentence about what
  replaced them, rather than "unknown argument". A test now requires that.

Two mechanical checks were added so the CLI and its help cannot drift apart:
the parser's own source and the usage text are compared in both directions
(every feature is documented under at least one spelling; every documented flag
is accepted), and `tests/cli_matrix.rs` runs 33 mode combinations end to end
asserting the **output keys** each promises, not merely the exit status. The
`--gradients` defect above is what that found.

## NN-xTB frequencies and Molden from Python and ASE

The Rust library has had a fully analytic molecular NN Hessian and an overlaid
Molden export for a while — `gfn2_rs --nn-weights --freq` and
`--nn-weights --molden` both work. Python had neither, so the ASE calculator
refused `get_hessian` and `export_molden` along with `get_tda` and
`get_td_gradient`, and told the reader the Rust API implemented "the NN-xTB
Hessian and TD gradients" — half right, and misleading in the half that was
wrong.

Both now run on the learned surface:

```python
import gfn2_rs

atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
result = atoms.calc.get_hessian()          # fully analytic NN Hessian
atoms.calc.export_molden("out.molden")     # the OVERLAID wavefunction
```

`gfn2_rs.NnCalculator` is the lower-level form, and holds the model open across
calls instead of reparsing megabytes per call. `get_hessian` refuses the
keywords that would pick a strategy the NN route does not have
(`hessian_mode="fd"`, `relaxed=False`, the `include_*` toggles, `cphf_*`)
rather than accepting and ignoring them.

**`get_tda` and `get_td_gradient` still refuse**, and that is not a wrapper
limitation to fix later: the library refuses an excited-state request on an
NN-overlaid density too. No excited-state solver here has been validated
against a learned parameter shift, so there is no capability to expose.

## `pip install` can now run NN-xTB at all

The trained weights are the only runtime input that is not compiled into the
binary — `--nn-weights` and `nn_weights=` open a filesystem path — and through
v0.6.0 the wheel carried no model. So every documented invocation
(`--nn-weights models/nnxtb-...gfn2nn`) named a file a pip user did not have,
and the feature was not merely inconvenient from a wheel but unreachable.

The wheel now carries the current model inside the package, and names it:

```python
import gfn2_rs

gfn2_rs.bundled_model_path()   # absolute path inside site-packages
gfn2_rs.BUNDLED_MODEL_NAME     # nnxtb-v0.6.1-provisional.gfn2nn

atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
```

The wheel goes from 3.84 MB to 10.9 MB. `--nn-weights` is unchanged — it still
takes a path, with no bundled default — but its load-failure message now says
where a model comes from in each channel instead of leaving the reader to guess.

One side effect worth knowing: the crate **shrank**, from 16.4 MiB compressed to
9.0 MiB, and is now under the 10 MiB crates.io accepts without an exemption. It
had been carrying both trained models; it now carries the single copy the wheel
build needs. The release zip is unchanged and still has the full `models/`
directory, superseded models included. `docs/pip_reachability.md` has the
arithmetic and the two tests that keep the copies identical.

## NN-xTB: a retrained model, and a limitation it does not remove

The bundled NN-xTB model is retrained for v0.6.1 with
`--energy-normalization wtmad2`. That option exists precisely to address the
defect the v0.6.0 model has: it trained on an **unweighted** squared kcal/mol
energy loss, so subsets whose reference energies run to hundreds of kcal/mol
took the whole gradient budget, and the model ended up winning wherever plain
GFN2's own error is large and losing wherever it is small.

**The retrain reduces that effect but does not remove it.** Measured against
the shipped v0.6.0 model on the same reactions, the aggregate improves and the
large-error families improve further, while the non-covalent and conformer
families remain **worse than plain GFN2** — which is the case they were
supposed to stop being worse at. `models/README.md` carries the per-family
table for both models.

Measured, `--nn-fallback on`, identical `n` across models:

| | n | plain GFN2 | v0.6.0 | **v0.6.1** |
| --- | ---: | ---: | ---: | ---: |
| all reactions, MAE | 2742 | 15.031 | 6.180 | **5.284** |
| held-out, MAE | 274 | 16.534 | 6.550 | **6.009** |
| held-out, max abs | 274 | 301.807 | 154.945 | **120.595** |

Per family, **six of seven improved**: `w411` 37.06 → **28.13**, `other`
4.613 → **4.133**, `mor41` 7.602 → **7.212**, `sconf` 2.451 → **2.040**,
`s66` 1.411 → **1.238**, `aconf` 1.257 → **0.946**. The exception is `s22`,
1.259 → **1.516**.

Three things that no accuracy column shows:

* **`--nn-fallback off` gives the same numbers** (all-reaction MAE 5.285,
  held-out 6.009). The default mode is not propping this model up.
* **The aggregate gain is not spread evenly.** Against this run's own epoch-19
  checkpoint, `w411`, `aconf`, `mor41` and `other` improved while `s66`
  (1.059 → 1.238), `sconf` (1.975 → 2.040) and `s22` (1.486 → 1.516) went the
  other way. The held-out MAE fell because `other` and `w411` carry the count
  and the scale — so the non-covalent warning below applies MORE strongly to
  this checkpoint, not less.
* **Every structure converged under every method, in both modes** — 0 ladder
  failures and 0 excluded reactions, against the incumbent's 13 and 7.

The bundled model is the **best-holdout checkpoint at epoch 29**, which is the
last epoch of a completed 30-epoch run. Its held-out MAE improved at every
evaluation — 6.386 (@4), 6.302 (@9), 6.186 (@14), 6.143 (@19), 6.083 (@24),
**6.009 (@29)** — and so did the held-out RMS and the force and frequency
residuals.

A holdout curve that is still falling when the run ends means the budget ran
out before the curve did; it is not evidence that this is the best the
architecture can do. The training loss over the same stretch was NOT monotone
(29.426 at epoch 24, 28.716 at 28, 29.408 at 29), which is the usual reminder
that only the held-out curve decides anything.

### How much this actually costs, per family

A MAE in kcal/mol says nothing on its own; what matters is its size against the
quantity being computed. The reference-energy scale of each family is a
property of the dataset, so it is the same for every model:

| family | n | median \|ref\| | plain GFN2 MAE | as % of ref | v0.6.0 model MAE | as % of ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4-11 atomization | 140 | 280.8 | 120.73 | 43% | 37.06 | **13%** |
| MOR41 transition metal | 38 | 34.2 | 14.07 | 41% | 7.60 | **22%** |
| S22 non-covalent | 22 | 4.54 | 0.77 | 17% | 1.26 | 28% |
| S66 non-covalent | 62 | 4.19 | 0.73 | 18% | 1.41 | 34% |
| SCONF conformers | 17 | 5.54 | 1.64 | 30% | 2.45 | 44% |
| ACONF conformers | 15 | **1.30** | 0.19 | 15% | 1.26 | **97%** |

That reads very differently from the ratios alone, and the guidance follows the
table rather than the ratios:

* **Atomization and transition-metal reaction energies:** use the model. It cuts
  the relative error by a factor of two to three.
* **S22 / S66-scale interaction energies (a few kcal/mol):** usable, at a cost.
  Roughly a doubling of the relative error, from about one sixth to about one
  third of the interaction energy. If you are ranking binding motifs that
  differ by more than ~1.5 kcal/mol it will not change your ordering; if you
  are resolving finer than that, use plain GFN2.
* **Conformer energy differences of order 1 kcal/mol (ACONF and anything like
  it): do not use this model.** Its error is 97% of the median energy
  difference — the error *is* the signal, and the computed ordering carries no
  information. This is the one case that earns a flat prohibition, and it earns
  it because of the scale of the question, not because the MAE is large.

Plain GFN2 — and, on the non-covalent and conformer families, the distilled
static parameter file — is better throughout the lower half of that table.

(The percentages are the v0.6.0 model's, measured with the default
`--nn-fallback`. `models/README.md` carries the same table for the v0.6.1
model; the `median |ref|` column is a property of the dataset and does not
move.)

### Forces and geometries

The energy numbers above say nothing about gradients, and the two do not move
together. Measured on the 16 `zero_force` structures — small closed-shell
molecules at reference geometries, where the true force is zero, so the
residual gradient is how far a method's own minimum sits from the reference
one (Eh/bohr):

| | median | RMS | better than GFN2 on |
| --- | ---: | ---: | ---: |
| plain GFN2 | 5.62e-3 | 9.06e-3 | — |
| v0.6.1 model | 1.00e-2 | 1.03e-2 | 6 of 16 |
| distilled static | 6.63e-3 | 8.89e-3 | 8 of 16 |

The aggregate RMS is only 14% above plain GFN2's, but that understates the
spread: the RMS is carried by a few large improvements while the **median**
residual force is about 1.8x GFN2's. The direction is the same as the energies
— the model improves the structures GFN2 handles worst (`hcn` 2.05e-2 →
4.63e-3, `hf` 1.01e-2 → 8.89e-4) and worsens those it handles best (`h2o`
2.70e-3 → 1.21e-2, `ch4` 2.00e-3 → 6.77e-3) — with noticeably more scatter than
in the energies.

Two things to keep in mind before reading much into it. **n = 16**, and they are
all small closed-shell first- and second-row molecules: this set does not touch
the transition-metal and atomization chemistry where the energy improvement is
largest, so it is not a verdict on forces in general. And against *reference
forces* rather than zero, on the 217-structure held-out set, the model's force
RMS improves through training (1.357e-3 → 1.327e-3 Eh/bohr over ten epochs) —
slowly, but in the right direction.

**The practical reading:** the energy improvement does not automatically carry
over to gradients, so for force-driven work — geometry optimization, MD,
vibrational analysis — pick on the case rather than assuming it does. On this
set the distilled static parameter file is the steadiest of the three, and
plain GFN2 is a reasonable default. If your system resembles the chemistry the
model is strongest on, measure it there rather than relying on this table.

None of this is a defect in the derivative code: the NN gradient is verified
against finite differences of its own energy, molecular and periodic, closed-
and open-shell, smeared and not (`nn_gradient_matches_energy_finite_difference`,
`periodic_nn_gradient_matches_energy_fd`,
`force_adjoint_full_schema_matches_double_fd`), and the analytic NN Hessian
satisfies the acoustic sum rule for the NN correction alone to 6.7e-9. The
error is in the model, not the differentiation.

One implementation caveat does apply, and it improved this release: a head
sitting at its clamp bound has a straight-through gradient that no longer
matches the true derivative. The v0.6.0 model had `atom.dpol` at ~0.99 of its
clamp; dropping it took head saturation from 0.92 to 0.82, and the zero-force
RMS with it, 1.070e-2 to 1.031e-2.

### Why this model in particular, and what would change it

The loss weighting was only half the cause. The other half is what the schema
lets the network reach, and on dispersion that is very little:

* **The whole learnable D4 surface is four element-independent globals** —
  `a1`, `a2` (Becke-Johnson damping) and `s8`, `s9` (two- and three-body
  scaling). All four *were* trained in this run. But the C6 coefficients
  themselves come from the dftd4 reference tables, interpolated by coordination
  number and charge, and **none of those tables is learnable**. So the model
  can rescale and re-damp dispersion uniformly across the periodic table; it
  has no way to fix one dimer without moving every dispersion pair in the
  dataset.
* **`atom.dpol` — the per-element AES dipole polarizability — was dropped from
  this run.** It is the other short-range term an NCI geometry probes, and it
  is element-resolved, which is exactly the leverage the four globals lack. It
  was dropped because in the v0.6.0 model it had saturated at ~0.99 of its
  clamp bound, where a straight-through gradient no longer matches the true
  derivative. Dropping it was the right call for *that* problem and removed the
  only element-resolved handle on this physics.

So the next run has somewhere specific to go: restore `atom.dpol` with a wider
clamp (or a reparametrization that does not saturate), and give D4 an
element-resolved head rather than four globals. Neither is a change to the
method; both are changes to this schema and this run.

It ships anyway because it is a genuine improvement on the model it replaces,
in the aggregate and on the families it was already good at, and because
shipping a better model with a documented weakness is more useful than shipping
the older one with the same weakness undocumented. The NN-xTB path stays
**experimental** and opt-in (`--nn-weights`); nothing reaches it by default.

One improvement worth naming separately, because it is not an accuracy number:
the retrained model's parameter shifts make the SCC **converge more reliably**.
Over the same dataset, the number of (structure, method) pairs that failed
every rung of the convergence ladder drops from 13 to 3, and the reactions
excluded from the means for want of a converged species from 7 to 1.

## Third derivatives on the NN-xTB surface, and a smooth head bound

Two related additions, both experimental and both molecular-only.

**`d^3E/dR^3` for an NN-xTB PES is not the GFN2 tensor at shifted
parameters.** The network's parameters move with the geometry, so the chain
rule splits the third derivative into seven groups. v0.6.1 assembles four of
them plus one family of a fifth, and **refuses the rest by name**:
`NnThirdDerivativeMode::Chain` returns an error listing every missing group
rather than a partial sum. What is reachable is the frozen-parameter tensor —
the exact `E^xyz` of the GFN2 surface pinned at the parameters the network
produced for that geometry:

```bash
cubic_check --xyz water.xyz --no-fd --form block --block-coords 0 \
            --nn-weights models/nnxtb-v0.6.1-provisional.gfn2nn
```

Measured, it captures about **91%** of the true third derivative on water with
the shipped model. `docs/nn-xtb.md` has the split, the
verification numbers and the cost.

**`nn_train --bound tanh`** replaces the paper's hard clamp with the analytic
`(1/2) tanh(2e-4 x)`. The two agree to third order in a small argument (0.003%
at a tenth of the bound) and saturate to the same limit, but only one of them
is differentiable AT the bound. Under the hard clamp a head that reaches the
limit puts a kink in the surface — the Hessian carries a delta and the third
derivative does not exist — which is why reaching it is treated as
out-of-domain rather than differentiated.

*If you have not seen a saturation warning, this changes nothing for you.*
Away from the bound the existing straight-through convention **is** the exact
derivative. The choice travels in the `.gfn2nn` header, and a model must be
trained under the bound it is evaluated with, so the shipped v0.6.1 model
(trained before this option) is a `clamp` model and reads back as one.

## Licensing

The published binaries now carry the notices they owe. `LICENSES/`, `NOTICE`,
`THIRD_PARTY_NOTICES.md` and a generated `THIRD_PARTY_LICENSES_RUST.md` (every
notice file of all 83 resolved crates, verbatim) travel in every channel and are
embedded in the binaries themselves — `gfn2_rs --licenses`,
`gfn2_rs.third_party_licenses()`. See the `CHANGELOG.md` entry for what was
missing and against which clause.

## New documents

| document | what it holds |
| --- | --- |
| [`measurements.md`](measurements.md) | the periodic-SCC census, the metallic-chain diagnosis, and the measured Kerker result |
| [`pip_reachability.md`](pip_reachability.md) | which functionality survives a `pip install`, and what the parts that do not say when you hit them |
| [`nn-xtb.md`](nn-xtb.md) | what the bundled NN-xTB model was trained on — the data itself ships in no channel, so this is where its composition, sources, reference levels and element coverage are recorded |
| [`release-procedure.md`](release-procedure.md) | the packing checklist this release was cut with |
| [`measurements.md`](measurements.md) | the four defects in the k-point relaxed Hessian, the supercell-fold oracle that found them, and the hypotheses that were tested and rejected |
| [`nn-xtb.md`](nn-xtb.md) | what `nn_eval --distill-params` produces, what it discards, and what it stamps about its own origin |
| [`nn-xtb.md`](nn-xtb.md) | the `.gfn2ds` format and a worked training procedure, for training on data of your own |
| [`nn-xtb.md`](nn-xtb.md) | analytic `d^3E/dR^3` on the NN-xTB PES: the seven-group chain rule, which groups this release assembles and which it refuses, and what the frozen-parameter mode is worth |
