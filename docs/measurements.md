<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Measurement records

Four investigations, each pinned to the release it was made for and not maintained afterwards. They are kept because the rejected hypotheses are the reusable part: they are the ones a reader would otherwise try again.

## Contents

* [Against tblite and xtb: 216 single points](#against-tblite-and-xtb-216-single-points)
* [Periodic SCC convergence](#periodic-scc-convergence)
* [The k-point relaxed Hessian](#the-k-point-relaxed-hessian)
* [Divide-and-conquer SCC scaling](#divide-and-conquer-scc-scaling)

## Against tblite and xtb: 216 single points

*(was `docs/measurements.md`)*


Companion to `tests/oracle_tblite.rs`, `tests/oracle/tblite_data.rs` and
`scripts/make_tblite_oracle.py`. Measured 2026-09-07 against **tblite 0.6.0**
and **xtb**, both at their defaults (GFN2-xTB, electronic temperature 300 K,
`--acc 1.0`).

### Why a second oracle

`tests/oracle_gfn2.rs` transcribes 170 values from the xtb unit-test suite:
a handful of molecules, each at one geometry, chosen to cover the terms of the
Hamiltonian. It answers *is each term assembled correctly*. It cannot answer
*does the SCC find the right solution across a broad slice of chemistry, at
geometries nobody curated* — and that turns out to be a different question
with a different answer.

The new set is 54 molecules spanning H, Li, Be, B, C, N, O, F, Na, Mg, Al, Si,
P, S, Cl, Sc, Ti, V, Zn, Ge, As, Br, Zr, I, Hf, plus two ions, each at four
geometries: the constructed one (textbook bond lengths, already off any GFN2
minimum) and three with root-mean-square displacements of 0.06, 0.13 and 0.24
Å. **216 single points, none of them a stationary point.**

The geometries live in the same file as the energies. A reference energy
without the structure it belongs to pins nothing, and the coordinate tokens
are copied through verbatim so the Rust literal parses to the same `f64` the
reference program read.

### The result

| comparison | n | median | worst |
| --- | ---: | ---: | ---: |
| tblite vs xtb (the oracle's own spread) | 216 | 2.5e-9 | 2.0e-8 |
| gfn2-rs vs tblite, excluding the titanium halides | 207 | 3.9e-9 | 1.7e-6 |
| gfn2-rs vs tblite, titanium halides | 9 | — | 2.4e+1 |

The worst of the 207 is benzene at the largest displacement, 1.68e-6 Eh; the
deviation does not grow with displacement, so it is integral cutoffs and SCC
residual rather than anything geometry-dependent.

### The titanium halides

Nine references — TiCl4, TiBr4 at all four geometries and TiF4 at one — are
off by 5 to 24 Eh. This is **not** a Hamiltonian defect:

| TiCl4 (constructed geometry) | total energy / Eh | Mulliken q(Ti) |
| --- | ---: | ---: |
| gfn2-rs, default accelerator (Fock ADIIS→CDIIS) | −25.0332568 | −6.44 |
| gfn2-rs, `--scf-accel charge` | −20.0494303 | +0.92 |
| tblite | −20.0494308 | +0.92 |
| xtb | −20.0494308 | +0.92 |

With the charge-space accelerator this crate reproduces tblite on all nine to
≤ 5.3e-7 Eh. The two accelerators solve the *same* equations and converge to
*different* self-consistent solutions; the default one reports
`scf_converged true` while sitting on a solution with a titanium Mulliken
charge of −6.44 on an atom with four valence electrons.

Why titanium, and why the default accelerator:

* **The third-order term is unbounded below on the negative-charge side.**
  GFN2's on-site third-order energy goes as `Γ³ q³`, so for `q < 0` it falls
  away without bound. Titanium has `GAM3 = 1.767` in the shipped parameter
  file, against 0.50 for Sc, 0.90 for V and 0.70 for Zr — by far the deepest
  such well in its neighbourhood, which is why titanium is the element that
  falls into it. The spurious solution's third-order energy is −7.95 Eh; the
  physical one's is small.
* **ADIIS→CDIIS is curvature-blind.** It drives the Fock-space commutator
  residual `FPS − SPF` to zero, and that residual vanishes at *any* stationary
  point, minimum or not. Charge-space DIIS with damping stays in the basin it
  started in, which for a neutral molecule is the physical one.
* **The spurious solution is degenerate at the frontier.** At 300 K its
  occupations come out fractional, which is why `--tda` refuses it outright
  ("TDA driver requires integer closed-shell occupations"). The physical
  solution has a lowest TDA excitation of +0.101 Eh.

`tests/oracle_tblite.rs` pins both halves of this: that the charge-space
accelerator reproduces tblite (so nobody "fixes" the deviation by touching a
parameter), and that the default accelerator still disagrees (so whoever fixes
the accelerator is told to move the names out of the list).

### All-element sweep

A wider sweep — MH, MH2, MF, MF2 for every `Z` in 1..86, at two geometries,
688 probes of which 344 have an even electron count and were compared —
puts the titanium case in context.

| accelerator | n | median | > 1e-6 Eh | > 1e-4 Eh |
| --- | ---: | ---: | ---: | ---: |
| default (Fock ADIIS→CDIIS) | 344 | 4.0e-9 | 16 | 16 |
| charge-space | 344 | 4.0e-9 | 8 | 6 |

The outliers fall into two classes:

* **Accelerator-dependent, fixed by the charge-space solver**: Ne, Si, Ge, V,
  Ni, Pd, Te, Ta, Po. Same failure mode as titanium.
* **Hard for both**: W (18.7 Eh default, 4.1 Eh charge-space, neither
  converged), Tc, Cr, Ru. These need the convergence ladder, not a different
  accelerator.

Half the probes (odd electron counts) were skipped because this crate refuses
a closed-shell calculation on an odd electron count while tblite fills
fractionally. Extending the sweep to those needs `-u 1 --no-spinpol` on one
side and `--spin 1` on the other; it is not covered yet.

### What was done about it

All of the following landed in v0.6.1, and every number below is measured
against the tblite references above.

**The default starting point changed.** Both reference programs start the SCC
from a superposition of atomic densities; this crate started from `q = 0`. Zero
charges are the wrong basin for a polar reference: the first iterations move a
large amount of charge at once, which is when a `q^3` term unbounded below can
be overshot into. The default is now the EEQ-BC charges
(`ElectronicOptions::initial_guess`, `InitialGuess::Eeq`), with
`InitialGuess::Zero` kept for reproducing older numbers. **On its own this does
not fix titanium** — measured, TiCl4 still lands on the spurious solution from
the EEQ guess — but it is the right default and it matches the references.

**A convergence ladder, on by default in the CLI.** After the SCC converges its
answer is tested: it must have converged *and* be a minimum in the charges. If
it is not, the same equations are solved again on progressively more damped
settings — charge-space DIIS with Broyden, Fock ADIIS→CDIIS, plain charge DIIS,
mixing 0.15, mixing 0.05 with a level shift, mixing 0.02 with a large iteration
budget — from both the EEQ and the zero starting point, and then, if still
nothing, at charge tolerances relaxed to 1e-7 and 1e-6. The first acceptable
answer wins and the rung, the guess and any relaxed tolerance are reported.
Nothing is silently loosened, and a failure reports the best attempt with the
reason rather than aborting.

| probe | before | after | what fixed it |
| --- | ---: | ---: | --- |
| `ticl4_v0` | 4.98 | 5.3e-7 | rung 0 (charge-space + Broyden) |
| `z74_W_H2_v1` | 18.7 | 1.3e-8 | rung 5 at a 1e-6 tolerance |
| `z74_W_H2_v0` | 5.13 | 1.4e-8 | rung 5 at a 1e-6 tolerance |
| `z24_Cr_H2_v1` | 2.6e-2 | 5.4e-8 | rung 5 at a 1e-7 tolerance |
| `z77_Ir_H1_v1` | 2.9e-1 | 6.1e-9 | ladder |
| `z33_As_F1_v1` | 2.8e-2 | 6.8e-10 | ladder |

**`--scc-search` for genuinely multiple solutions.** A few references converge
to a stable minimum that is not tblite's. Walking the whole ladder and keeping
the LOWEST acceptable solution is the variational answer, and it costs the full
ladder on every call, so it is opt-in.

| probe | default | `--scc-search` | note |
| --- | ---: | ---: | --- |
| `z43_Tc_H1_v1` | 5.9e-2 | 9.6e-9 | ours was the shallower minimum |
| `z32_Ge_H2_v0` | 9.3e-3 | 2.5e-8 | ours was the shallower minimum |
| `z14_Si_H2_v1` | 1.1e-2 | 1.1e-2 | **ours is 1.1e-2 Eh LOWER** than tblite's |
| `z10_Ne_F2_v1` | 8.9e-1 | 8.9e-1 | **ours is 0.89 Eh LOWER**; NeF2 is not chemistry |

For the last two the disagreement is not ours to fix: both solutions are stable
minima of the same functional and this crate is in the deeper one.

**`--stability`** runs the analysis proper: the charge curvature, whether the
frontier gap is open, and the lowest singlet (internal) and triplet (external,
restricted-to-unrestricted) Tamm-Dancoff eigenvalues. `src/stability.rs`.

### Open shells

The odd-electron half of the sweep is covered at both levels: occupation-only
(`-u N --no-spinpol` against tblite's `--spin N`) and spin-polarized
(`-u N` against `--spin N --spin-polarized`). Measured on 344 probes, **split
by whether this crate's SCC converged**:

| level | n | median | max | > 1e-4 |
| --- | ---: | ---: | ---: | ---: |
| occupation-only, converged | 316 | 6.9e-9 | 2.8e-2 | 3 |
| occupation-only, not converged | 28 | 2.5e-8 | 1.9e+1 | 6 |
| spin-polarized, converged | 126 | 3.5e-9 | 3.8e-2 | 1 |
| spin-polarized, not converged | 218 | 1.6e-6 | 8.3e-1 | 73 |

The spin-polarized model agrees with tblite to 3.5e-9 wherever its SCC
converges. What it does not do is converge: 218 of 344 spin-polarized runs miss
the charge tolerance, against 28 of 344 for the occupation-only path. That is
the next convergence target, not a physics discrepancy. For scale, tblite puts
the spin-polarization term itself at a median 7.3e-3 Eh (max 0.30).

### What this argues for

1. **A physicality guard on the converged charges.** `|q_A|` above the atom's
   valence electron count is impossible, and catches every case above at no
   cost. Today the SCC reports success instead.
2. **A frontier-gap check.** Fractional occupations at 300 K on a closed-shell
   molecule mean the gap collapsed; the code already computes everything
   needed.
3. **A better starting guess.** xtb seeds the SCC from EEQ charges, which puts
   the iteration in the physical basin from the start. This crate's NN trainer
   already does exactly that on rung 0 of its ladder; the CLI does not.
4. **Stability analysis, behind those guards rather than in front of them.**
   The rigorous test is the lowest eigenvalue of the electronic Hessian: the
   singlet TDA channel for internal stability, the triplet channel for the
   spin-polarized (external) one. Both already exist here (`--tda`,
   `--td-spin triplet`). A Davidson solve on every SCF would be wasteful, but
   running one when a guard trips would say whether the converged point is a
   minimum or a saddle, which is the difference between "retry" and "this
   system really is like that".

## Periodic SCC convergence

*(was `docs/measurements.md`)*


Companion to `src/electronic/scc_strategy.rs`. Everything below was measured on
this tree with the v0.6.1 CLI; nothing is quoted from the literature without
being checked here.

### Why this is a separate problem from the molecular one

`docs/measurements.md` covers the molecular failure mode: an accelerator that
drives a stationarity residual to zero and lands on a stationary point that is
not a minimum. The periodic failure mode is different. It is not that the
iteration converges to the wrong thing — it is that it does not converge at
all, and the reason is the Coulomb kernel.

In a periodic cell the electrostatic response to a long-wavelength charge
rearrangement diverges as the wavelength grows. A mixing step that is stable
for a localized rearrangement therefore over-corrects a delocalized one, and
the iteration sloshes charge back and forth between the ends of the cell. This
is the classic charge-sloshing instability, and it gets worse with cell size and
with the number of k-points, because both put more long-wavelength modes into
the problem.

There is no single accelerator that handles this and the molecular case too.
What follows is the census that says which regime each system is in, and the
machinery that reads the regime off a running iteration.

### The three verdicts

Every iteration records one residual — the largest change in any charge, shell
charge or multipole — in `ElectronicResult::scc_residual_history`. The ratios of
consecutive residuals classify the iteration
([`ResidualMonitor::verdict`](../src/electronic/scc_strategy.rs)):

| verdict | test | what it means | remedy |
| --- | --- | --- | --- |
| `converging` | geometric mean of the last 5 ratios < 0.9 | working | none |
| `sloshing` | 2+ of the last 5 ratios above 1, **or** the residual is 10x its own best | over-correcting a delocalized mode | damp that mode: Kerker filter, lower mixing, drop the extrapolation history |
| `stiff` | 10 consecutive ratios >= 0.99 | converging at a rate that will not arrive | raise the electronic temperature and anneal back down |
| `too-early` | fewer than 5 ratios, or between the thresholds | no verdict yet | none |

Separating the last two is the point of the exercise. Their remedies are
opposites: damping a stiff iteration makes it creep more slowly, and heating a
sloshing one does not address the instability. A pipeline that answers every
failure with more damping will damp a stiff iteration into never finishing.

`gfn2_rs --scc-trace FILE` writes the whole residual sequence with its ratios;
`scc_verdict` on stdout gives the same reading in one word.

### Census

Every shipped periodic example, at three electronic temperatures and both
accelerators, with the convergence ladder off so the raw behaviour shows.
Columns are SCC iterations to the default 1e-7 charge tolerance.

| system | 300 K Fock | 300 K charge | 0 K Fock | 0 K charge | 1000 K Fock | 1000 K charge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `h2_pbc_12a` | 2 | 3 | 2 | 3 | 2 | 3 |
| `h2_pbc_12a`, 4x1x1 | 2 | 3 | 2 | 3 | 2 | 3 |
| `h2_slab` | 2 | 3 | 2 | 3 | 2 | 3 |
| `water_dimer_pbc_16a` | 10 | 13 | 10 | 16 | 10 | 13 |
| `ferrocene_pbc_20a` | 14 | 23 | 14 | 44 | 14 | 23 |
| `ferrocene_pbc_24a` | 14 | 23 | 14 | 37 | 14 | 23 |
| ferrocene, molecular | 15 | 30 | 15 | 39 | 15 | 30 |
| water dimer, molecular | 10 | 13 | 10 | 14 | 10 | 13 |

Every one of them converges. The Fock-space accelerator is uniformly faster,
and by the largest margin exactly where the charge-space one starts to
struggle: ferrocene at 0 K takes it 44 iterations against 14. Two of those runs
(`ferrocene_pbc_24a` at 0 K and molecular ferrocene at 300 K, both charge-space)
are classified `sloshing` even though they finish, which is the verdict doing
its job — they finish in spite of the oscillation, not without it.

**The shipped examples are not hard.** They are all gapped molecular solids
with a large vacuum gap, which is the easy case. To measure the hard one the
census below uses two fixtures from `tests/identities.rs`: a uniform hydrogen
chain (2 H per 4.8 bohr cell, so the 1s band is half filled — metallic at this
mean-field level) and a polar HF chain (a genuine insulator with a large
dipole per cell).

| system | 300 K Fock | 300 K charge | 0 K Fock | 0 K charge | 1000 K Fock | 1000 K charge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H chain, Gamma | 2 | 3 | 2 | 3 | 2 | 3 |
| H chain, 4x1x1 | 6 | 8 | **40, failed** | **42, failed** | 2 | 6 |
| H chain, 8x1x1 | 5 | 6 | **52, failed** | 82 | 2 | 3 |
| HF chain, Gamma | 8 | 15 | 8 | 15 | 8 | 15 |
| HF chain, 4x1x1 | 8 | 15 | 8 | 15 | 8 | 15 |

This is the whole story in one table.

* **The polar insulator is easy at every temperature and every k-mesh.** A
  large dipole per cell is not what makes an SCC hard.
* **The metal is easy at Gamma and easy at 1000 K.** At Gamma there are no
  long-wavelength modes to slosh, because there is only one k-point. At 1000 K
  the Fermi smearing damps them.
* **The metal at 0 K with a k-mesh fails**, and the verdict is `sloshing` in
  every failing case. Fermi smearing is doing the work at 300 K; take it away
  and the instability is there.

So the practical advice, measured rather than assumed: **a metal needs a finite
electronic temperature.** The default 300 K is already enough for this fixture.
What is unstable without it turns out to be the self-consistent *multipole*
response rather than the charge response, and the trigger is a symmetry
breaking of any size at all — see "Why not" below, where both are measured.

### What the convergence ladder recovers

Re-running the failures with the ladder on (the CLI default):

| system | ladder off | ladder on |
| --- | --- | --- |
| H chain 4x1x1, 0 K | not converged, residual 1.9e-1 | **still not converged**, residual 2.1e-1 |
| H chain 8x1x1, 0 K | not converged, residual 7.0e-2 | converged, residual 1.1e-9, and to a **lower** energy (-0.95152 against -0.94755 Eh) |

The ladder rescues one of the two and finds a better solution while doing it.
The 4x1x1 case at zero electronic temperature remains an open failure, and is
recorded here as one.

### Kerker-style preconditioning

The plane-wave remedy for charge sloshing multiplies the residual by
`q^2 / (q^2 + q0^2)`, suppressing exactly the long-wavelength modes whose
Coulomb response diverges. This crate iterates on shell-resolved charges rather
than plane waves, and the same structure is available there: the shell Coulomb
kernel `J` (already built once per run as `ShellSccKernel`) has its largest
eigenvalues on the most delocalized charge rearrangements, so damping by
`(I + beta J~)^-1` — `J~` being `J` without its on-site diagonal — reproduces
Kerker's behaviour without a reciprocal-space grid.

`kerker_precondition` is verified eigenmode by eigenmode rather than by whether
some system converged faster: each eigenmode of the kernel comes out scaled by
exactly `1 / (1 + beta lambda)`
(`kerker_damps_each_coulomb_eigenmode_by_one_over_one_plus_beta_lambda`).

Two things had to be right for it to be usable at all, and one of them was
found only by running it:

* **It belongs on the target the mixer aims at, not in the undamped fallback.**
  Applied only where the plain damped step runs, it is switched off for almost
  every iteration, because DIIS or Broyden normally succeed. Measured: with the
  filter in the fallback branch, `beta` from 0.5 to 5.0 gave results identical
  to `beta = 0` on every probe.
* **The total charge is not a degree of freedom.** `P` mixes the components of
  the residual, and the sum of a mixed vector is not the mixed sum, so the raw
  filter moves charge into the cell — measured, 4.6e-2 electrons on the
  hydrogen chain, which the 3D shell Ewald then refuses outright. Projecting
  the uniform component out afterwards is the exact analogue of Kerker's
  `A(q = 0) = 0`: in a plane-wave code the `q = 0` component *is* the total
  charge.

#### Measured: it does not help here, and it is not the default

`--kerker-beta` against the metallic chains at 0 K, ladder off, charge-space
accelerator (the Fock-space path replaces the charge-space update wholesale and
never reaches the filter at all, which is worth knowing before reading any
`--kerker-beta` result: with the default accelerator every `beta` gives byte-
identical output). Numbers are SCC iterations / final residual.

| system | beta = 0 | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 |
| --- | --- | --- | --- | --- | --- | --- |
| H2 chain, 4x1x1 | 42, 2.4e-1 | 42, 2.4e-1 | 76, 2.5e-1 | 43, 2.4e-1 | 67, 2.4e-1 | 67, 2.5e-1 |
| H2 chain, 8x1x1 | **82, 1.1e-9** | 109, 1.2e-1 | 94, 9.6e-2 | 81, 1.2e-1 | 90, 1.2e-1 | 41, 1.2e-1 |
| H8 chain, 4x1x1 | 49, 2.7e-2 | 56, 5.4e-2 | 58, 6.8e-2 | 56, 6.4e-2 | 58, 5.4e-2 | 49, 5.6e-2 |
| H8 chain, 2x1x1 | 49, 1.3e-1 | 48, 1.3e-1 | 48, 1.2e-1 | 48, 1.4e-1 | 48, 1.4e-1 | 52, 1.4e-1 |
| H8 chain, 4x1x1, 300 K | 9, 7.8e-8 | 9, 2.5e-8 | 9, 2.9e-8 | 9, 3.1e-8 | 13, 7.1e-8 | 11, 3.1e-8 |

**It does not help, and on the one hard case that converged without it, it
stops it converging.** The 8x1x1 chain reaches 1.1e-9 at `beta = 0` and fails at
every positive `beta`. The converged energies agree across `beta` to the last
digits printed, so the filter is not moving the fixed point — it is only making
the path to it worse.

#### Why not: it is not the charge response that is unstable

A charge-space preconditioner can only help if what is unstable is the charge
response. It is not. Two measurements say so.

**First, the residual trace of a failing run.** H8 chain, 4x1x1, 0 K:

| iteration | 1 | 2 | 3 | ... | 12 | 13 | **14** |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| residual | 4.2e-1 | 3.1e-1 | 1.2e-1 | | 7.0e-2 | 6.9e-2 | **1.3e-1** |
| ratio | — | 0.75 | 0.38 | | 0.980 | 0.984 | **1.82** |

A steady creep with the ratios climbing toward 0.98, then a discontinuous jump
by a factor of 1.8. That is not the alternating over-correction of charge
sloshing.

**Second, the factorial.** Half-filled H chain, 8x1x1, one atom displaced by
1e-4 bohr, SCC iterations to the 1e-7 charge tolerance:

| | self-consistent multipoles ON | OFF |
| --- | --- | --- |
| **0 K** | **45, not converged** (residual 3.4e-2) | 2 |
| **300 K** | 5 | 2 |

Both factors are necessary and neither is sufficient. The unstable quantity is
the self-consistent atomic **multipole** (AES) response at zero electronic
temperature; switching off either the smearing-free occupations or the
multipole self-consistency converges the same system in a handful of
iterations. Turning D4 off changes nothing (52 iterations, still failing), so
dispersion is not involved.

That is why the charge-space Kerker filter cannot help: it preconditions the
charge residual, and the charges are not what is diverging.

**And the trigger is a symmetry breaking of any size.** A perfectly uniform
chain has all its charges and multipoles zero by symmetry, so there is nothing
to iterate and even the hard combination converges in 2 iterations. Displacing
one atom by **1e-8 bohr** — below any meaningful geometric precision, and about
what an angstrom-to-bohr conversion costs — is already enough to make the
zero-temperature run fail:

| displacement / bohr | 0 | 1e-8 | 1e-6 | 1e-4 | 1e-2 | 5e-2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 K | 2 | **52, failed** | **40, failed** | **40, failed** | **40, failed** | **40, failed** |
| 300 K | 2 | 4 | 4 | 5 | 9 | 8 |

There is no threshold to stay under. Any real input is perturbed, so the
practical reading is the one already stated: **a metal needs a finite
electronic temperature**, and the shipped default of 300 K provides it.

Pinned by `physics::a_metallic_chain_needs_smearing_or_no_self_consistent_multipoles`,
which runs the whole 2x2 plus the symmetric control, so neither factor can be
credited with the other's effect.

`--kerker-beta` stays in the release: it is implemented, its per-eigenmode
behaviour is exact and tested, and a caller with a system whose instability
*is* in the charge distribution may want it. It is **off by default**, because
on everything measured here it ranges from neutral to harmful.

One practical limit worth stating: `J~` is the kernel without its on-site
diagonal, so it has negative eigenvalues too, and `1 + beta lambda` passes
through zero at `beta = -1 / lambda_min`. Past that the filter is singular and
the call errors rather than returning a silently wrong step.

### Electronic-temperature annealing

The remedy for the `stiff` verdict, and the one case where damping is the wrong
answer. `anneal_electronic_temperature` converges at four times the requested
electronic temperature (capped at 3000 K), then halves its way back down,
seeding each solve from the one above it. The last solve is at exactly the
requested temperature, so the answer is the requested temperature's answer and
not a smeared approximation to it: measured against a direct solve on water,
3.6e-15 Eh at a 300 K target and 1.8e-15 Eh at 1000 K
(`annealing_reaches_the_same_answer_as_a_direct_solve`).

The CLI takes this detour automatically, ahead of the convergence ladder, when
the first attempt fails and its residual history reads `stiff`. Ahead of the
ladder because every rung of the ladder is a variation on damping, and damping
a stiff iteration is the wrong direction.

### Classification

`classify_from_frontier` labels a converged solution `insulator` or `metallic`
from two independent signals, either of which is enough: a fundamental gap
below 0.02 hartree (about 2 k_B T at 300 K, which is where the occupations stop
being integers), or occupations that came out fractional. On a k-point run the
gap is the fundamental one, taken across the whole Brillouin zone, so a metal
that is gapped at every individual k-point but whose bands cross between them
is classified correctly.

The CLI prints it as `scc_class`. Two things it is useful for:

* A `metallic` label on a system that ought to be gapped is a finding about the
  solution, not about the system — it is what a collapsed frontier looks like
  from the outside.
* The label is read off the solution the SCC actually produced. On the failing
  H-chain runs above it reads `insulator`, because an unconverged density has
  an unconverged frontier. A classification is only as good as the solution it
  is computed from, and this one is recorded rather than trusted.

### What is not done

* **No 1D Ewald.** A cell periodic along one axis falls back to a direct sum
  truncated at the short-range cutoff, and the CLI warns once per process.
  Converge it by varying `--scc-cutoff` and watching.
* **Wavefunction direct minimization (OT).** Not implemented and not planned
  for this release: the GFN2 basis is small enough that dense diagonalization
  is cheap, so the iteration cost is in the number of SCC steps rather than in
  each step, and orbital-transformation methods buy nothing there.
* **The 4x1x1 metallic chain at 0 K.** Open, recorded above. Its remedy today
  is the one the physics asks for anyway: a finite electronic temperature.

## The k-point relaxed Hessian

*(was `docs/measurements.md`)*


Measured 2026-09-08. This is an investigation record, not a reference page.

A phonon survey over eight crystal structures started it. Zinc-blende ZnS came
out with its Gamma optical modes at **-1233.4, -651.1, +740.1 cm^-1**. Those
three modes are one triply degenerate `T2` mode: any splitting at all is a
symmetry violation, and this was not a small one. Diamond and silicon, run the
same way, were exactly degenerate. That contrast is what made it a code
question rather than a chemistry one.

Four separate defects came out of it. Two of them had been in the tree since
k-point Hessians existed.

### 1. The mesh was Gamma-centred only for even `n`

`kpoints::mp_coord` produced `i/n - 1/2`. For even `n` that is the same SET as
`i/n`; for odd `n` it is not — `n = 3` gave `{-1/2, -1/6, 1/6}`, which is not a
subset of `(1/3)Z`.

A mesh whose coordinates are not all multiples of `1/n` is **not closed under
the point group** of a lattice whose symmetry operations mix the primitive
reciprocal axes. Face-centred cubic is the everyday case: a 90-degree rotation
about `z` maps `b1 -> -b3`, `b2 -> b1+b2+b3`, `b3 -> -b2`, so a shift of
`(-1/2,-1/2,-1/2)` moves to `(-1/2,0,0)` and the difference `(0,1/2,1/2)` is in
`(1/n)Z^3` only for even `n`.

The consequence is visible in the answers, not hidden in a convention. Diamond's
Gamma optical mode, semi-numerical Hessian:

| `--kgrid` | before | after |
| --- | --- | --- |
| 2 | 1595.35 x3 | 1595.35 x3 |
| 3 | 1182.29, 1315.43, 1315.43 | **1366.19 x3** |
| 4 | 1300.39 x3 | 1300.37 x3 |
| 5 | 1268.43, 1277.81, 1277.81 | **1282.00 x3** |
| 6 | 1276.94 x3 | 1276.93 x3 |

The sequence used to zig-zag between the parities; it is now monotone in `n`
(experiment: 1332 cm^-1). Even meshes are unchanged — same set, and
`kpoints::mesh_tests::even_meshes_are_the_same_set_as_before_the_fix` pins it.

What is pinned is the PROPERTY, not the formula:
`the_default_mesh_is_closed_under_the_fcc_point_group` rotates every mesh point
by two generators of the cubic group and requires it back on the mesh modulo a
reciprocal lattice vector. `the_old_default_was_not_closed_for_odd_meshes`
keeps the record of what that is protecting against.

### 2. The Bloch CPHF spanned half the response space

This is the big one, and it is invisible at every mesh the test suite used.

For a `q = 0` perturbation the Hermitian occupied-virtual block at each `k` is
spanned by TWO real directions per `(i,a)`:

```
R+ = |a><i| + |i><a|
R- = i( |a><i| - |i><a| )
```

`src/cphf/bloch.rs` carried **one real amplitude per `(k,i,a)`** and spanned
only `R+`. The scheme is therefore a Ritz restriction of the exact CPHF
quadratic form, and the Hessian comes out too STIFF by a Gram matrix:

```
H_code - H_exact = + sum_k w_k sum_ia (2/Delta_ia) Im[B_ia(row)] Im[B_ia(col)],
B_ia = <i| (dF_k - eps_i dS_k) |a>
```

Three things follow, and all three were measured:

* it vanishes **iff every k is time-reversal invariant** (`Im B = 0` there),
* it is **positive semidefinite** — a Gram matrix,
* it **annihilates rigid translations**, so the acoustic sum rule stays exact
  at `4e-16` while the Hessian is wrong by `1.8e-3 Eh/bohr^2`.

Measured error eigenvalues on a 2-atom H2 cell (`3x1x1`, no AES/D4):
`[-3.0e-6, -2.3e-6, 0, 0, 0, +3.508e-3]` — the two negatives are the
finite-difference floor, the structure is rank one. `3x3x1` gives rank two, an
HF chain with four transitions per k gives rank three. Rank tracks the number
of non-time-reversal-invariant k stars, exactly as the Gram form predicts.

The single sharpest fact: **`--kgrid 2 1 1 --shifted-k`** (two k-points, at
`+-1/4`) fails at `2.905e-3` while unshifted `2 1 1` passes at `1.4e-5`. Mesh
size is irrelevant; time-reversal invariance is everything.

### 3. The finite-temperature response had the conjugation backwards

`bloch_finite_temperature_density_point` stores `D = conj(P)`, and
`add_complex_mo_outer_with_complex_coeff(.., r, s, c)` adds
`c * conj(c_r[mu]) c_s[nu]`, so the coefficient on that outer product is
`conj((drho)_rs)`. The code passed `(drho)_rs`. Every other site in the file
conjugates correctly.

That is the SAME channel as defect 2, sign-flipped rather than dropped, which
gives a falsifiable prediction: the finite-temperature error must be exactly
**twice** the `T = 0` error. Measured before the fix, `3x1x1`, no AES/D4:
`3.5227e-3 / 1.7529e-3 = 2.0096`. After: `1.3866e-5`, the FD floor.

### 4. The Bloch column had no D4 charge-response cross gradient

`cphf_gamma` adds `sum_A dq_A(col) dV^D4_A/dR`; `cphf_bloch` had no
counterpart. Isolated at an all-time-reversal-invariant mesh, where defects 2
and 3 are inert: **1.79e-7 with D4 on, 7.3e-12 with D4 off**, mesh-independent.
After the fix both sit at `7.3e-12`.

### The oracle, and why finite differences were not enough

An `n x 1 x 1` mesh must reproduce the block fold of the GAMMA Hessian of the
`n`-fold supercell:

```
H_k[a alpha, b beta] = sum_j H_super[(a,0) alpha, (b,j) beta]
```

The supercell side runs the validated Gamma assembly with no k-point machinery
in it at all. There is no step to tune and no truncation floor to argue with:
the all-TRI control sits at `3.2e-14`. That is what turned "probably a defect"
into a number, and it is what
`hessian::tests::pbc_non_trim_kpoint_hessian_folds_the_supercell` now runs on
every build.

Final state, full GFN2 (AES and D4 on), `--cphf-tol 1e-12`:

| mesh | before | after |
| --- | --- | --- |
| `2x1x1` | 7.8e-14 | 7.8e-14 |
| `3x1x1` | 1.77e-3 | **6.2e-14** |
| `4x1x1` | 1.46e-3 | **7.3e-14** |
| `5x1x1` | 1.50e-3 | **1.1e-13** |

At the DEFAULT `--cphf-tol 1e-8` the same rows read `2.1e-9 / 3.6e-10 /
6.2e-10`. That is not structure: the relaxed Hessian is FIRST ORDER in the CPHF
solver's residual. `--cphf-tol` and `--cphf-max-iter` exist on `gfn2_rs`, on
`hessian_check` (added for this investigation) and in the Python/ASE API, and
tightening them is how one tells an iterative stopping point from a defect.

### Hypotheses that were tested and REJECTED

The most reusable part of this page.

* **An index-order / image-sign mismatch in the assembly.** Gamma writes
  `density[(nu, mu)]` where Bloch writes `pair_contraction(mu, nu, offset)`,
  and for a Hermitian k-resolved matrix those differ by the sign of the
  imaginary part — a perfect fit for "invisible at real k". It is wrong:
  because `P(mu0, nu n) = P(nu 0, mu -n)`, both Gamma index orders map onto the
  same `pair_contraction`, so there is no index freedom to get wrong. All four
  transposition combinations were measured at `1.06e-2` to `1.23e-2`.
* **The AES partner term should use the full response, matching Gamma.**
  `GFN2_DIAG_BLOCH_AES_PARTNER_TOTAL=1` LOWERS the `3x1x1` residual from
  `1.06e-2` to `3.0e-3` — and BREAKS the all-TRI `2x1x1` mesh, from `2.1e-5` to
  `1.18e-2`. A knob that improves the case under study while destroying the
  case that already worked is the signature of curve-fitting, not of a fix.
  This is why the diagnosis was done algebraically in the end.
* **`hessian_pulay` / the direct Pulay k-point block.** Exonerated by the
  oracle: `--no-cphf-response` folds at `8.2e-14` at every mesh, so the
  classical and fixed-density blocks are exact and the whole residual is in the
  response.

### Why the test suite missed all of it

Every k-point Hessian and CPHF test in `src/hessian/tests.rs` used `[2,1,1]` or
`[2,2,2]` — fifteen call sites. Both meshes hold only `k = 0` and `k = 1/2`,
where the Bloch matrices are real and the imaginary channel is identically
zero. Defects 2 and 3 are exactly zero on every one of them.

The acoustic sum rule did not help and could not have: the missing block
annihilates translations by construction. **A conserved quantity is a necessary
condition, not a sufficient one**, and this is the cleanest example of that in
the tree — the ASR read `4e-16` throughout.

### Still open

`--no-cphf-response` **with AES on** shows a `1.18e-2` fold residual at every
mesh including the all-TRI ones. That is the frozen-AES-without-response path,
independent of everything above (with the response on, AES folds to `6e-14`).
Not chased.

### Which Hessian route actually runs, and how to tell

`compute_hessian` routes a reference it has no closed-form assembly for to the
finite difference of the analytic gradient, and `HessianResult::mode_used`
records what ran. Until v0.6.1 **no surface printed it**: `gfn2_rs --freq`
emitted a hard-coded `mode native-hessian` and `hessian_check` emitted nothing,
so a caller could not tell an analytic Hessian from a differenced one. Both now
print `hessian_mode_used`, and `gfn2_rs` adds a `hessian_mode_note` line when
what ran differs from what was asked for. `hessian_fd_step_bohr` now reads
`not used (analytic)` instead of quoting a step the analytic assembly never
touches.

The route falls back when, and only when:

* the experimental long-range-corrected path is active (`electronic.lc`), which
  has no analytic base at all;
* the reference is a **spin-polarized k-point mesh** — that additionally needs
  three fixed-orbital spin blocks in Bloch form, which do not exist. A mesh UHF
  reference at integer occupations is analytic; only the spin-polarized one is
  not;
* the reference is **Fermi-smeared** and the temperature that produced the
  smear never reached the solver (`HessianOptions::electronic_options` unset).
  From the CLI `--etemp` supplies it, so this mostly bites library callers.

Measured, v0.6.1: molecular H2 at equilibrium, H2 stretched to 3.0 A, the
distorted water dimer and a `[2,1,1]` mesh all report `Analytic`;
`--hessian-mode fd` reports `FiniteDifference`. Stretching H2 to 3.0 A does
NOT trigger a fallback on the plain path — it stays analytic and gives
-766.74 cm^-1.

#### The NN-xTB Hessian is stricter than the plain one

`nn::hessian_analytic::analytic_hessian` has no finite-difference fallback of
its own, and its CPHF precondition is tighter. The same stretched H2 that the
plain analytic route handles is refused:

```
gfn2_rs --xyz h2_3.0A.xyz --freq --nn-weights <model>
  error: invalid input: CPHF requires at least one occupied-virtual pair
```

That is an honest refusal rather than a wrong number, and it is the right
trade for a path with no validated fallback — but a user working near
dissociation will meet it. Not diagnosed further.

## Divide-and-conquer SCC scaling

*(was `docs/measurements.md`)*


Measured answer, water clusters, `gfn2-rs` v0.5.0. The DC path has not changed
since, so the series still stands; the absolute times were taken on a quiet
machine and should be compared against each other, not against a number from a
later document.

Reference for divide-and-conquer applied to extended tight-binding:
M. Nishida, K. Fujiwara, T. Taketsugu, M. Kobayashi, "Divide-And-Conquer
Extended Tight-Binding Molecular Dynamics: A General-Purpose, Very Large-Scale
Quantum Molecular Dynamics Method", *J. Comput. Chem.* **46**, e70255 (2025),
DOI [10.1002/jcc.70255](https://doi.org/10.1002/jcc.70255). This crate's DC
path (`src/dc.rs`) is an independent implementation of the idea on gfn2-rs's
own SCC machinery.

### Short answer

**No.** What DC actually delivers is narrower than "linear scaling", and still
worth having:

* The **eigen-solve is no longer cubic.** The exact path's `lowdin_solve` scales
  as **N^2.95** between 384 and 768 atoms — textbook cubic. The DC replacement
  `dc_density_step` scales as **N^1.59** over the same interval. That is the one
  thing DC set out to do, and it does it.
* **The calculation as a whole is not linear, and is not close.** Total wall
  time scales as **N^1.68** (DC) against **N^2.64** (exact) over the same
  interval. DC removes the cubic term and leaves everything else where it was:
  H/S construction, the isotropic/third-order SCC kernel, AES and the Ewald
  electrostatics are still exact, full-system, and evaluated on **every** SCC
  iteration. Once the cubic term is gone, those are what dominate — at 768 atoms
  the DC run spends **47% in AES** and only 26% in the density step.
* The two **O(N³) leftovers this document used to report are now fixed**: the
  full-system Löwdin orthogonalizer is skipped entirely under DC, and the D4 ATM
  three-body term no longer allocates its `nat × nat × nat` buffer. The memory
  wall is gone — 768 atoms now runs **with three-body dispersion on**, and DC
  reaches **1536 atoms**. What took its place is not a wall but a cost: the
  streamed ATM triple sum is genuinely ~O(N³) *in time* at these cluster sizes,
  and in the shipped default configuration it is now **73% of the 768-atom DC
  run**. See "The two O(N³) leftovers" below.

Speedup where DC does pay: **4.93x at 768 atoms** (2.53x at 384) with
`--no-d4-atm`, **1.92x at 768** in the default configuration, with crossover
between **96 and 192 atoms**.

### What DC does and does not replace

`src/dc.rs` partitions the system into disjoint *cores* plus a *buffer* shell,
diagonalizes each subsystem block of the current H/S on its own, ties the
spectra together with one common Fermi level, and reassembles the density with
normalized Yang-Lee weights.

Per SCC iteration that replaces **only** the generalized eigenproblem and the
density build. Unchanged, and still full-system on every iteration:

| stage | complexity | replaced by DC? |
|---|---|---|
| AO image-pair integrals, H⁰, S | O(N²) with a cutoff-dependent constant | no (built once) |
| Fock build (`build_fock_gamma`) | O(N²) | no |
| isotropic SCC / third-order kernel | O(N²), exact Ewald when periodic | no |
| AES multipole potentials | O(N²) with cutoff | no |
| D4 pair dispersion | O(N²) | no |
| D4 ATM three-body | **~O(N³) in time** while the cutoff spans the cluster | no |
| **generalized eigensolve + density** | **O(N³) → per-subsystem** | **yes** |
| Löwdin orthogonalizer (setup) | O(N³) | **n/a — not built under DC** |

So the a-priori expectation is exactly what the measurement shows: the cubic
eigensolve goes, an O(N²) envelope remains, and with three-body dispersion on
a separate cubic term in the *dispersion* still sets the pace.

### Method

Deterministic water clusters: simple-cubic O lattice at 3.20 Å spacing, compact
(sites sorted by distance from the centroid), reproducible pseudo-random
molecular orientations with a 1.45 Å minimum-contact rejection, seeded per size.
The series was **regenerated from that recipe for this pass**, so absolute
energies differ in the last digits from earlier runs of this document; extents
and every scaling conclusion track the original series.

| waters | atoms | AOs | max extent (Å) |
|---:|---:|---:|---:|
| 8 | 24 | 48 | 7.92 |
| 16 | 48 | 96 | 8.03 |
| 32 | 96 | 192 | 14.02 |
| 64 | 192 | 384 | 14.52 |
| 128 | 384 | 768 | 20.82 |
| 256 | 768 | 1536 | 26.50 |
| 512 | 1536 | 3072 | 32.81 |

DC settings held fixed across the whole series:
`--dc --dc-core-atoms 24 --dc-buffer-radius 8` (8 bohr = 4.23 Å). Everything
else is the shipped default, including `electronic_temperature = 300 K`.

**Timing caveat, stated up front.** This box (16 logical CPUs, 15.4 GB RAM, only
~1.7 GB free at the end of the sweep) was running unrelated `cargo`/`rustc`
builds for part of the sweep. Absolute wall times are therefore not
machine-clean; the `(size, mode)` pairs were run back-to-back so a transient
load cannot land on only one arm of a comparison. Trust the *exponents and
ratios* here, not the seconds.

Stage times come from `GFN2_PROFILE=1` (`src/profile.rs`); totals are process
wall time, and the MB columns are peak working set sampled at 150 ms.

In the exponent tables, `global` is the least-squares slope of log(time) vs
log(N_atoms) fitted over **24–768 atoms** — the range both paths reach, so the
two columns are directly comparable — and **`last` is the local slope from 384
to 768 atoms**, which is the asymptotically meaningful one: at small N the
buffers still saturate the entire cluster and fixed overheads dominate, both of
which drag the global fit down. The DC path alone reaches 1536 atoms, so its
768→1536 slope is reported in a **separate column** rather than folded into the
others.

### Series A — default settings, exactly as shipped

This series **used to stop at 384 atoms** because the D4 ATM buffer exhausted
memory. It now runs to 1536.

| atoms | AOs | exact (s) | its | DC (s) | its | speedup | exact MB | DC MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 48 | 0.359 | 11 | 0.210 | 14 | 1.71x | 7 | 5 |
| 48 | 96 | 0.391 | 12 | 0.543 | 20 | 0.72x | 14 | 13 |
| 96 | 192 | 1.204 | 12 | 1.214 | 16 | 0.99x | 38 | 41 |
| 192 | 384 | 4.365 | 12 | 4.167 | 16 | 1.05x | 82 | 70 |
| 384 | 768 | 25.860 | 14 | 13.847 | 17 | **1.87x** | 284 | 201 |
| 768 | 1536 | 139.751 | 15 | 72.708 | 19 | **1.92x** | 1020 | 632 |
| 1536 | 3072 | not run | — | 631.620 | 41 | — | — | 2260 |

| metric | exact: global / last | DC: global / last | DC 768→1536 |
|---|---|---|---|
| total wall | 1.80 / **2.43** | 1.66 / **2.39** | **3.12** |
| per SCC iteration | 2.14 / 2.40 | 1.87 / 2.31 | 2.08 |
| **eigensolve / density** | **2.52 / 2.74** | **1.52 / 1.44** | 2.20 |
| `aes_potential` | 1.97 / 1.49 | 1.89 / 1.74 | 2.47 |
| `d4_energy_potential` | 2.10 / 2.48 | 2.08 / 2.82 | 3.35 |
| `d4.atm.energy_potential_stream` | 2.66 / 2.51 | 2.59 / 2.87 | 3.33 |
| Löwdin orthogonalizer (setup) | 2.26 / 2.82 | **absent** | — |

The DC *total* exponent is worse than the exact one past 768 atoms, and the
reason is entirely the three-body dispersion: with ATM on it is **73% of the
768-atom DC run and 84% of the 1536-atom run**, scaling N^2.8–3.3. DC shrinks
everything it touches and then sits behind a cubic term it does not touch.

### Series B — same series with `--no-d4-atm`

Disabling the three-body dispersion isolates what DC actually does to the SCC.
This is the series to read for DC's own behaviour.

| atoms | AOs | exact (s) | its | DC (s) | its | speedup | exact MB | DC MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 48 | 0.201 | 11 | 0.197 | 14 | 1.02x | 5 | 5 |
| 48 | 96 | 0.348 | 12 | 0.364 | 20 | 0.96x | 12 | 12 |
| 96 | 192 | 0.891 | 12 | 0.884 | 16 | 1.01x | 28 | 26 |
| 192 | 384 | 3.749 | 12 | 2.766 | 16 | 1.36x | 84 | 69 |
| 384 | 768 | 15.188 | 14 | 6.010 | 17 | 2.53x | 281 | 190 |
| 768 | 1536 | 94.622 | 15 | 19.202 | 19 | **4.93x** | 1016 | 524 |
| 1536 | 3072 | did not finish † | — | 99.135 | 43 | — | >3862 | 1898 |

† The 1536-atom **exact** run was stopped after 19 minutes at a 3862 MB working
set, on a box with ~1.7 GB free: it was swapping, so any time it eventually
produced would have measured the page file rather than the method. Note the
reversal this represents — the memory ceiling that used to belong to the D4 ATM
buffer now belongs to the *exact* path's dense nao × nao workspace, and DC is
what makes 1536 atoms reachable at all here, finishing the same system in 99 s
at 1898 MB.

#### Fitted exponents, series B

| metric | exact: global / last | DC: global / last | DC 768→1536 |
|---|---|---|---|
| total wall | 1.79 / **2.64** | 1.34 / **1.68** | **2.37** |
| `gamma_total` | 2.18 / 2.66 | 1.65 / 1.68 | 2.38 |
| per SCC iteration | 2.24 / 2.63 | 1.64 / 1.59 | **1.33** |
| **eigensolve / density** | **2.55 / 2.95** (`lowdin_solve`) | **1.55 / 1.59** (`dc_density_step`) | 2.13 |
| `density_from_coefficients` | 2.75 / 2.87 | n/a (inside the DC step) | — |
| `build_fock_gamma` | 1.93 / 2.20 | 1.81 / 2.26 | 3.04 |
| `fock_accel` | 2.69 / 2.85 | n/a (disabled under DC) | — |
| `aes_potential` | 1.95 / 1.71 | 1.88 / 1.79 | **2.60** |
| `d4_energy_potential` | 1.67 / 1.63 | 1.57 / 1.77 | 2.80 |
| AO image pairs (setup) | 1.43 / 1.26 | 1.44 / 1.32 | 1.01 |
| **Löwdin orthogonalizer (setup)** | 2.33 / 2.83 | **absent (not built)** | — |
| `dc_build_partition` | — | 1.57 / 1.30 | 1.20 |

Local wall-time exponents, size to size:

```
exact   24->48: 0.79   48->96: 1.36   96->192: 2.07   192->384: 2.02   384->768: 2.64
DC      24->48: 0.89   48->96: 1.28   96->192: 1.65   192->384: 1.12   384->768: 1.68   768->1536: 2.37
```

The exact path is accelerating towards N³. The DC path sits near N^1.6 through
768 atoms and then **rises to N^2.37 on the last step** — the earlier claim that
it was "flat at ~N^1.5 with no sign of accelerating" does not survive the
1536-atom point. Two things drive the rise, and only one of them is about cost
per iteration:

* **AES takes over.** It is 47% of the 768-atom DC run and 54% at 1536, scaling
  N^2.60 over the last step. It is exactly the O(N²) envelope DC was designed
  not to touch.
* **The DC SCC needs many more iterations at 1536**: 43, against 19 at 768. Per
  SCC iteration the DC path still scales at **N^1.33** over 768→1536 — better
  than over the previous interval — so most of the total-time rise is iteration
  count, not per-iteration cost. Convergence behaviour of the partitioned
  density at that size is a separate issue from its scaling.

So DC still **changes the asymptotic class** of the calculation, from
cubic-dominated to roughly quadratic-with-a-good-constant. It does not make it
linear.

### Where the time actually goes

Share of `gamma_total`, largest first. Profiler scopes **nest**, so these do not
sum to 100%: the two AES entries are `aes.direct_potentials` (the kernel, also
reached from the final polish) and `electronic.scf.aes_potential` (the SCC-loop
caller), written here as `47+43%` rather than added together.

Series B (`--no-d4-atm`):

| size | exact | DC |
|---|---|---|
| 768 atoms | **eigensolve 37%, Fock-accel 37%**, AES 8+7%, orthogonalizer 2% | **AES 47+43%**, **DC density 26%**, AO pairs 9% |
| 1536 atoms | did not finish (see above) | **AES 54+50%**, **DC density 22%**, Fock build 9% |

Series A (default, ATM on):

| size | exact | DC |
|---|---|---|
| 768 atoms | ATM stream 31%, eigensolve 26%, Fock-accel 25%, AES 5+5% | **ATM stream 73%**, AES 13+12%, DC density 6% |
| 1536 atoms | not run | **ATM stream 84%**, AES 8+8%, DC density 3% |

This table is the whole story:

* At **small N** (≤96 atoms) neither path is eigensolve-bound — AES and the AO
  integral build dominate — and DC is no better than break-even, sometimes a net
  *loss* (0.72–1.02x), because it costs extra SCC iterations for nothing.
* By **768 atoms the exact path is ~74% cubic work**: the eigensolve (37%) plus
  the Fock-space ADIIS/CDIIS accelerator (37%), whose commutator build is itself
  made of dense N³ matmuls. The orthogonalizer that DC now skips is a further
  2% there.
* In the **DC run at 768 atoms the density step is down to 26%** and **AES is
  47%**. DC has already done its job; what remains is the O(N²) envelope it was
  never designed to touch.
* **With the default three-body dispersion on, none of this is what you pay
  for**: the ATM stream is 73–84% of the DC run and everything else is noise
  around it.

### Accuracy along the series

`dE = E_DC − E_exact`, same geometry, same settings, 8-bohr buffers (series B,
so exact and DC differ only in the density construction). The series-A values
agree with these to three significant figures — the three-body term does not
interact with the partition.

| atoms | E_exact (Eh) | dE (Eh) | dE per atom (Eh) |
|---:|---:|---:|---:|
| 24 | −40.5556910787 | −4.3e-14 | −1.8e-15 |
| 48 | −81.1584773937 | +8.7e-06 | +1.8e-07 |
| 96 | −162.3560122615 | +1.3e-04 | +1.3e-06 |
| 192 | −324.7355478276 | +1.7e-05 | +9.0e-08 |
| 384 | −650.4909369786 | −1.5e-04 | −3.9e-07 |
| 768 | −1310.6712241418 | −1.2e-03 | −1.5e-06 |

* At 24 atoms the 8-bohr buffer **saturates** the whole cluster (extent 7.9 Å =
  15.0 bohr), so DC reproduces the exact energy to 4e-14 Eh — the partition is
  exact there, as the single-subsystem tests in `src/dc.rs` already assert.
* Once the buffers stop saturating the error becomes **bounded per atom**: it
  sits in the 1e-7 … 1e-6 Eh/atom band from 48 atoms on, and its **sign changes
  along the series**, which is what a partition-boundary error should look like
  — a bounded per-boundary cost, not something that compounds with system size.
* It is a real approximation nonetheless: 1.2e-3 Eh on 768 atoms is ~0.73
  kcal/mol on the total energy. It is tunable through `--dc-buffer-radius` at
  the usual exponential accuracy/cost trade-off, and `src/dc.rs` quantifies the
  matching gradient residual (5.5e-5 Eh/Bohr at 6-bohr buffers, FD noise floor
  by 10 bohr).

So the timing result is **not** bought at a hidden accuracy cost — but it is
bought at a stated one.

### The two O(N³) leftovers — both fixed

#### 1. The O(N³) memory wall — fixed, and what replaced it

Earlier revisions of this document reported that 768-atom runs aborted with

```
memory allocation of 3623878656 bytes failed
```

— exactly `768³ × 8`, a dense `nat × nat × nat` f64 accumulator allocated **per
worker thread** by the D4 ATM (Axilrod-Teller-Muto) three-body dispersion. That
allocation is gone. `src/dispersion.rs` now collapses image-resolved triples
onto distinct `(j, k)` atom pairs with a per-center accumulator:

```rust
struct D4AtmCenterAccumulator {
    slot_of_atom: Vec<u32>,   // global atom -> dense slot
    atoms: Vec<u32>,          // distinct neighbour atoms of the current center
    plane: Vec<f64>,          // m x m, m = atoms.len()
}
```

The live scratch is one `m × m` plane in the *current center's* distinct
neighbour atoms, flushed as the center advances, instead of a full cube. On top
of that a cap decides — from neighbour-list lengths alone, without walking a
single triple — whether a cached group table is worth building at all:

```rust
const D4_ATM_MAX_CACHED_GROUPS: usize = 2_000_000;   // env: GFN2_D4_ATM_MAX_GROUPS
```

Past the cap `d4_atm_energy_geometry` returns `None` and the energy path
**streams** the triples with no table whatsoever. In this series the crossover
falls between 96 atoms (428 640 groups, cached) and 192 atoms (3 483 840
triples, streamed); the profile reports which was used as
`profile_event d4.atm_group_count <n | streamed>`.

Measured effect — the wall is gone:

| run | peak working set | wall |
|---|---:|---:|
| 768 atoms, exact, **ATM on** | 1020 MB | 139.8 s |
| 768 atoms, DC, **ATM on** | 632 MB | 72.7 s |
| 1536 atoms, DC, **ATM on** | 2260 MB | 631.6 s |

**But be clear about what was fixed.** The buffer was an implementation choice
and it is gone; the *work* is not. For a compact cluster under the default
60-bohr ATM cutoff the retained triple count really does grow as ~N³/6 —
measured 6 072 → 51 888 → 428 640 → 3 483 840 → 28 090 752 for 24 → 384 atoms,
a clean factor of 8 per doubling — and 60 bohr still spans the entire cluster
even at 1536 atoms (32.8 Å ≈ 62 bohr). So the streamed term costs **N^2.87**
(384→768) and **N^3.33** (768→1536) in time, and it dominates the shipped
default configuration. The memory wall became a time cost, which is a strictly
better failure mode — the calculation completes — but it is not a speedup.

Note also that `--no-d4-atm` is a **model change, not a free workaround**: it
shifts the total energy by +18 mEh at 384 atoms and +54 mEh at 768 atoms
(~34 kcal/mol). It is the right flag for scaling studies of the SCC itself; it
is not the right flag for production energetics.

#### 2. The dead Löwdin orthogonalizer — fixed

`src/electronic/gamma.rs` used to build the full-system Löwdin orthogonalizer
unconditionally, right after the integrals — an O(N³) `self_adjoint_eigen` of
the nao × nao overlap plus two dense matmuls — whose value the DC path never
read. It is now gated:

```rust
// src/electronic/gamma.rs
let orthogonalizer = if dc_partition.is_none() {
    let _profile = crate::profile::scope("electronic.lowdin_orthogonalizer");
    Some(lowdin_orthogonalizer(&integrals.overlap, options.eigen_tolerance)?)
} else {
    None
};
```

This is numerically inert: the DC branch diagonalizes its own subsystem blocks,
each with its own generalized Löwdin solve (so the overlap is still checked for
positive definiteness there), and the only other consumer — the Fock-space
accelerator — is force-disabled under DC.

Measured: the `electronic.lowdin_orthogonalizer` scope is **absent from every DC
profile in both series**, at every size. It previously cost 2.14 s of the
23.8 s 768-atom DC run (**9%**, scaling N^2.87) and is now **0 s**. On the exact
path it is still built and still cubic — 1.77 s of the 94.6 s 768-atom run
(1.9%), scaling N^2.83 — which is what the removed work would have cost DC.

### Verdict

> **DC法により本当に線形スケーリング化しているか → いいえ。**
> 三次のスケーリングを持つ対角化は確かに除去されているが、計算全体としては線形には
> なっていない (実測 N^1.68)。

The divide-and-conquer path does what its name promises for the *density
matrix*: it turns an N^2.95 eigensolve into an N^1.59 partitioned solve, and that
is a genuine, measured win that flips the total cost in DC's favour between 96
and 192 atoms and reaches 4.93x at 768 atoms. But calling the result "linear
scaling"
would be wrong on three counts:

1. **Total cost still scales as ~N^1.7** through 768 atoms and **N^2.37** from
   768 to 1536, because H/S, the SCC kernel, AES and the Ewald electrostatics
   are recomputed exactly and full-system on every iteration. DC was explicitly
   designed not to touch them, and AES alone is 47% of the 768-atom DC run and
   54% of the 1536-atom run.
2. **The DC eigensolve itself is not N^1** over the measured range (N^1.59 to
   768 atoms, N^2.13 beyond). True asymptotic linearity requires the cluster to
   be much larger than one subsystem, and the partitioned SCC additionally needs
   **43 iterations at 1536 atoms against 19 at 768** — per iteration the DC path
   is still improving (N^1.33 over that step), but the iteration count is not.
3. **In the shipped default configuration you do not measure any of this**, you
   measure the D4 ATM triple sum: 73% of the 768-atom DC run and 84% at 1536,
   scaling N^2.9–3.3. That term no longer *stops* the calculation — the O(N³)
   buffer that used to cap the crate near 600 atoms is gone — but while the
   60-bohr cutoff spans the whole cluster it is cubic work that DC does not
   touch, and it sets the pace.

One-line summary: **DC removes the cubic eigensolve and changes the practical
scaling of the SCC from ~N^2.6 to ~N^1.7 (4.9x at 768 atoms); it does not make
GFN2-xTB linear-scaling, and in the shipped default configuration the total is
instead paced by the D4 three-body dispersion, which is now streamed rather than
buffered — so the calculation reaches 1536 atoms, but at ~N^3 in time.**

### Reproducing

```bash
# exact
gfn2_rs --xyz water_0128.xyz --electronic --angstrom
# divide and conquer, the fixed partition settings used above
gfn2_rs --xyz water_0128.xyz --angstrom --dc --dc-core-atoms 24 --dc-buffer-radius 8
# stage breakdown (prints the profile summary table to stderr)
GFN2_PROFILE=1 gfn2_rs --xyz water_0128.xyz --angstrom --dc --dc-core-atoms 24 --dc-buffer-radius 8
# to time the SCC itself rather than the three-body dispersion. NOTE: this is a
# model change worth ~54 mEh at 768 atoms, not a memory workaround -- the O(N^3)
# ATM allocation that used to require it is gone.
gfn2_rs --xyz water_0256.xyz --angstrom --no-d4-atm --dc --dc-core-atoms 24 --dc-buffer-radius 8
```

`--dc` implies `--electronic`, and Angstrom is the default unit. The ATM
cached-table cap can be moved with `GFN2_D4_ATM_MAX_GROUPS` (default 2 000 000
groups); raising it trades memory for a table that the energy path can reuse
across SCC iterations, lowering it forces the streamed path.

Python / ASE takes the same knobs (`dc=True`, `dc_core_atoms=`,
`dc_buffer_radius=`, `dc_fragments=`); see [`python-api.md`](python-api.md).

