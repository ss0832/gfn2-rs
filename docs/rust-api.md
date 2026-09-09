# Rust API

The library target is `gfn2_rs_core` (Cargo package `gfn2-rs`). Downstream Rust
callers may alias it to `gfn2_rs` in their own `Cargo.toml`.

> New in v0.6.1? [`whats-new-0.6.1.md`](whats-new-0.6.1.md) walks through every
> feature this release adds — ADIIS→CDIIS, the Ln-xTB overlay, analytic Hessian
> modes, TD-GFN2 gradients, NN-xTB end to end, divide-and-conquer SCC, analytic
> third derivatives — with runnable examples and the measured limitations.

## Single point

Build a `Gfn2PbcModel` from parsed parameters, run `run_electronic_core` (or
`native_analytic_gradient`), and read component energies from
`ElectronicResult::energy_terms()`:

```rust
let params = gfn2_rs_core::Gfn2Parameters::from_file("param_gfn2-xtb.txt")?;
let model = gfn2_rs_core::Gfn2PbcModel::new(params);
let result = gfn2_rs_core::run_electronic_core(&system, &model, options)?;
for (name, value_hartree) in result.energy_terms().named_values() {
    println!("{name}\t{value_hartree:.16}");
}
```

## SCC convergence controls

Optional convergence controls (DIIS, adaptive mixing, MO level shifting,
multipole-aware DIIS weighting, bad-Broyden fallback) live on
`ElectronicOptions`:

```rust
let mut options = gfn2_rs_core::ElectronicOptions::default();
options.level_shift = 0.05;
options.level_shift_decay = 0.5;
options.scf_broyden = true;
options.kpoint_grid = Some([2, 1, 1]); // None / [1,1,1] => Gamma real path
options.electronic_temperature = 300.0; // K; default 300 (xtb/tblite), 0 = T=0 Aufbau
options.scf_accelerator = gfn2_rs_core::SccAccelerator::FockAdiisCdiis; // default in 0.5.0
```

Gamma uses the real-matrix path; non-Gamma meshes use the complex Bloch path.

`ElectronicOptions::default()` (80 iterations, 1e-7 charge tolerance) stays the
default for direct Rust callers. The *front ends* share their own defaults from
`gfn2_rs_core::defaults` — `DEFAULT_MAX_SCF` (250) and `DEFAULT_SCF_TOLERANCE`
(1e-7) — so `gfn2_rs --max-scf/--scf-tol` and the Python/ASE `max_scf`/`scf_tol`
now start from the same values (the Python side previously defaulted to
200 / 1e-8).

### Reading a running iteration (0.6.1)

Every driver records its per-iteration residual, and `ResidualMonitor` reads the
ratios back as a verdict. The three verdicts have different remedies, and two
of them are opposites — damping a *stiff* iteration makes it creep more slowly:

```rust
use gfn2_rs_core::{ResidualMonitor, ResidualVerdict, classify_from_frontier};

let result = gfn2_rs_core::run_electronic_core(&system, &model, options.clone())?;
let verdict = ResidualMonitor::from_history(&result.scc_residual_history).verdict();
match verdict {
    ResidualVerdict::Converging => {}                    // leave it alone
    ResidualVerdict::Sloshing => { /* damp: lower mixing, drop the history */ }
    ResidualVerdict::Stiff => {
        // Raise the electronic temperature and walk it back down. The final
        // solve is at exactly `options.electronic_temperature`, so this is a
        // convergence aid and not a change of method.
        let (annealed, report) = gfn2_rs_core::anneal_electronic_temperature(
            &system, &model, &options, gfn2_rs_core::AnnealingSchedule::default())?;
        println!("{:?} K -> {}", report.temperatures, annealed.total_energy);
    }
    ResidualVerdict::TooEarly => {}
}

// Which regime the solution is in: gap below 0.02 Eh, or fractional occupations.
let class = classify_from_frontier(&result.frontier_orbitals()?);
```

`SccPreset::{Auto, Insulator, Metal}` applies the matching settings via
`preset.apply(&mut options)`, and `preset.warning(&options)` returns the one
thing a caller of the metal preset needs to hear: a metal at zero electronic
temperature has a discontinuous SCC map and no amount of damping converges it.

`ElectronicOptions::kerker_beta` enables the charge-space analogue of Kerker
mixing on the Bloch path. It is off by default and **measured not to help** on
the fixtures in `docs/measurements.md`; it is kept because its
per-eigenmode behaviour is exact and a system whose instability really is in
the charge distribution may want it.

### Frontier orbitals (0.6.1)

```rust
let frontier = result.frontier_orbitals()?;
let total = frontier.total.as_ref().expect("a closed shell has a summed channel");
println!("HOMO {:?} LUMO {:?} gap {:?} indirect {:?}",
    total.homo_index, total.lumo_index, total.gap_hartree, total.gap_is_indirect());
```

Indices are flat and k-point-major (`homo_kpoint()` / `homo_band()` split
them). The gap is the fundamental one across the whole Brillouin zone.
Refused on the divide-and-conquer path.

### Cell relaxation (0.6.1)

```rust
let options = gfn2_rs_core::LbfgsOptions {
    cell_relaxation: gfn2_rs_core::CellRelaxation::Full, // or FixedVolume / Fixed
    stress_tolerance: 1.0e-6,                            // Eh/bohr^3
    ..Default::default()
};
let relaxed = gfn2_rs_core::lbfgs_optimize(&system, &model, gradient_options, options)?;
println!("{} {:?}", relaxed.max_stress, relaxed.system.lattice.unwrap().cell);
```

The optimizer steps in six strain parameters alongside the atomic coordinates.
Only strains between periodic axes are free, `FixedVolume` needs all three axes
periodic, and convergence requires both the force and the free stress below
their tolerances. `CellRelaxation::Fixed` reproduces the old trajectory bit for
bit.

### Fock-space ADIIS → CDIIS (default since 0.5.0)

`ElectronicOptions::scf_accelerator` selects what drives the self-consistency
loop:

| `SccAccelerator` variant | meaning |
| --- | --- |
| `FockAdiisCdiis` (**default** in 0.5.0) | Fock-space hybrid: ADIIS far from the fixed point, CDIIS near it. |
| `ChargeSpace` | Legacy charge-space DIIS / Broyden / adaptive mixing (`scf_diis`, `scf_broyden`, `mixing`) — the 0.4.x behaviour. |

`src/scc_accel.rs` implements both halves of the hybrid:

- **CDIIS** is Pulay commutator DIIS, with the error vector taken in the
  orthonormal basis, `e = X^T (FPS − SPF) X` (X = S^−1/2). It is quadratically
  convergent near the fixed point and unreliable far from it.
- **ADIIS** is the Hu & Yang energy-model DIIS (*J. Chem. Phys.* **132**,
  054109 (2010)), minimized over the coefficient simplex (`c_i >= 0`,
  `sum_i c_i = 1`). It is robust in the region where CDIIS extrapolation is
  meaningless.

The driver runs ADIIS until the commutator infinity-norm falls below `1e-2`,
then switches to CDIIS.

A **divergence guard** inside the SCF loop protects the pathological cases:
from iteration 8 onwards, if the residual exceeds 100× the best value seen so
far, the Fock-space history is dropped and the remaining iterations are handed
back to the legacy charge-space DIIS/Broyden/mixing. Such runs therefore behave
no worse than they did in v0.4.5.

Scope in 0.5.0: the **Gamma real path and the Bloch k-point path**. On the
Bloch path each k-point contributes one realified block, weighted by its
k-weight; the extrapolation coefficients are shared across the blocks and the
per-k error is the AO-basis commutator `F P S - S P F` of the realified
matrices (measured: a 2x2x2 periodic water dimer drops from 23 to 12
iterations with fixed-point agreement 5e-15 Eh). While the accelerator is
active the complex MO level shift is bypassed. The spin-polarized and LC paths
currently ignore `scf_accelerator` and always use the legacy charge-space
accelerators.

Front ends: CLI `--scf-accel adiis-cdiis|charge`, Python/ASE
`scf_accelerator="adiis-cdiis"|"charge"`.

Measured against the legacy path — identical fixed points, energies agreeing to
~1e-15..1e-13 Eh:

| system | charge-space | ADIIS → CDIIS |
| --- | --- | --- |
| water dimer | 29 iterations | 12 |
| ferrocene | 32 | 15 |
| PrF3 (Ln-xTB) | stalled at 300 | converges tightly in 64 |

Wall time of the full xtb-oracle suite is roughly halved.

**Caveat.** On surfaces that carry more than one SCC solution, the
energy-seeking ADIIS step can converge to a *lower* fixed point than damped
iteration reaches. That is arguably the correct variational behaviour, but it
can differ from loosely converged reference implementations — see the Pr/Sm
note under [Lanthanides: the Ln-xTB overlay](#lanthanides-the-ln-xtb-overlay).
Set `scf_accelerator = SccAccelerator::ChargeSpace` to reproduce the 0.4.x
iteration path.

## Entry points by task

- **Gradients / stress**: `native_analytic_gradient`;
  `lattice_gradient_from_strain_derivative` (strain → lattice-vector gradient).
- **Hessian** (fully analytic by default since 0.5.0): `compute_hessian` returns
  the relaxed Hessian. `HessianOptions.mode: HessianMode` picks the strategy and
  `HessianResult.mode_used` reports the one that actually ran (they differ when a
  fallback fires, see below). The three variants of
  [`HessianMode`] (re-exported as `gfn2_rs::HessianMode`):
  - `HessianMode::Analytic` — **the default.** The closed-form CPHF-response
    Hessian: one reference SCF, no displaced gradients. Since 0.5.0 it is exact
    to the finite-difference truncation floor — against the central FD of the
    analytic gradient, with every term enabled: water 5.9e-8, CO₂ 3.7e-7,
    NH₃ 6.7e-8, H₂ in a Gamma cell 7.6e-9, H₂ on a `[2,1,1]` k-grid
    7.6e-9 Eh/bohr². (The residual the 0.4.x docs attributed to this route was
    five real defects in the assembly, root-caused and fixed — see the
    CHANGELOG.)
  - `HessianMode::SemiNumerical` — the 0.4.x default, kept for cross-checks:
    `H = FD(g_full) − FD(g_classical) + classical_hessian`. The **classical /
    non-electronic-structure block** — nuclear repulsion + D4 dispersion
    (`classical_hessian`) — enters as the **exact analytic** Hessian, because the
    classical FD `FD(g_classical)` cancels that block's FD truncation inside the
    full-gradient FD (no FD noise → tighter acoustic sum rule); everything that
    involves the **SCC/electronic** structure (H0, Pulay, isotropic SCC, AES, and
    the full density/charge relaxation) is the central finite difference of the
    validated analytic gradient.
  - `HessianMode::FiniteDifference` — central finite difference of the analytic
    gradient for *everything* (`finite_difference_relaxed_hessian`, warm-started
    from the reference SCC charges). This is the independent reference the
    analytic route is validated against, and the automatic fallback for
    references with no analytic CPHF assembly.

  Both finite-difference routes require `HessianOptions.electronic_options` (the
  SCF options / k-point mesh used for the displaced points) and return
  `InvalidInput` without it; the analytic route does not. Their 6N displaced-geometry
  gradients run in parallel (inner D4/Pulay forced serial to avoid nested-thread
  oversubscription; `GFN2_HESSIAN_FD_WORKERS` caps the worker count to bound
  peak memory).

  **Automatic fallback.** A relaxed request on a reference that has no analytic
  CPHF assembly is silently routed to `FiniteDifference`, and `mode_used` says
  so. Reading `compute_hessian`'s dispatch, the exact rule in 0.5.0 is:

  | reference | route taken |
  | --- | --- |
  | LC / range-separated exchange (`electronic.lc.is_some()`) | always `FiniteDifference` |
  | EEQ-BC D4 charge source (`D4ChargeSource::EeqBc`) | always `FiniteDifference` |
  | open-shell (`uhf > 0`) or spin-polarized, **molecular Gamma** | `Analytic` — new in 0.5.0 (integer occupations) and 0.6.0 (Fermi-smeared), see [Open-shell and spin-polarized analytic Hessian](#open-shell-and-spin-polarized-analytic-hessian) |
  | open-shell / spin-polarized **with a lattice or on a k-point mesh** | `FiniteDifference` |
  | a Fermi-smeared open shell whose `HessianOptions::electronic_options` carries no positive temperature | `FiniteDifference` — the Mermin response needs the temperature that produced the smear |
  | everything else | as requested |

  Always read `HessianResult::mode_used` rather than assuming the requested
  mode ran.

#### Open-shell and spin-polarized analytic Hessian

Since 0.5.0 an open-shell (`uhf > 0`) or spin-polarized **molecular Gamma**
reference takes the analytic route as well. A coupled two-channel spin CPHF
(`cphf::spin_gamma`) solves the charge response (gamma + third-order + D4) and
the spin response (`W_{ll'}` magnetization) *together*, AES included, and builds
spin-summed density and energy-weighted responses from the full per-channel
perturbed Fock — which then feed the same validated closed-shell response
assembly.

Since 0.6.0 that covers **Fermi-smeared** references too. The occupied-virtual
amplitude parameterisation does not exist at finite temperature — a level that
is 0.63 occupied is neither occupied nor virtual, and the response gains a
diagonal occupation part no amplitude can carry — so a second solver, the
two-channel Mermin response, sits beside it and the entry points choose between
them on the occupations themselves. Two conventions matter if you read the code:
the Fermi-Dirac occupation derivative is taken on the **channel** scale
(`f in [0, 1]`, `-f(1-f)/kT`), which is exactly twice the spatial-orbital one at
the same physical filling; and alpha and beta each conserve their **own**
electron count, so the chemical-potential shift is per channel and the two
channels couple only through the kernels.

The Mermin route needs the electronic temperature, which reaches it through
`HessianOptions::electronic_options`; without one the dispatcher routes a
smeared reference to `FiniteDifference` rather than failing.

Spin polarization adds three blocks the spin-agnostic machinery cannot know
about: the ground spin-potential fold against the overlap curvature
`1/2 (V_mu + V_nu) P^spin d2S`, the response-potential × frozen-magnetization
cross `(K_W dm^x) . (P^spin dS^y)`, and the spin-fold × response-density cross
`1/2 (V_mu + V_nu) dP_spin^x dS^y`.

Acceptance (water cation, all terms — CN + D4 + AES — against the central FD of
the spin-complete analytic gradient): plain UHF 6.6e-8, spin-polarized with the
bundled spGFN2 constants 6.5e-8 Eh/bohr², gated at 1e-6.

Two ground-state prerequisites landed with it:

- The spin-polarized **gradient** was missing the explicit spin Mulliken-Pulay
  overlap chain `sum_l (W m)_l d m_l` of `E_spin = 1/2 m^T W m`
  (`native_gradient::spin_polarization_pulay_gradient`); with it the analytic
  gradient matches the energy FD to 1.2e-9 Eh/bohr (was 1.8e-4).
  `ElectronicResult` now also carries the AO spin density.
- The spin-polarized **stress** is implemented: `compute_stress` no longer
  errors on a spin-polarized reference. `E_spin` depends on the geometry only
  through the overlap inside the shell magnetizations (`W` is a constant table
  and the spin density is variational), so its virial is the strain projection
  of exactly the per-pair contribution the spin Pulay force already used.
  Against the oracle it actually differentiates — `E_spin` at frozen spin
  density with only the overlap re-evaluated under strain — it agrees to ~9
  significant digits on every component (NO2 radical in a 9-bohr cell), and the
  total spin-polarized stress lands at 1.28e-6 Eh/bohr³ against the strain FD of
  the total energy, the same residual the identical fixture reaches with spin
  polarization *off* (1.27e-6): that number is set by the periodic stress
  machinery and the fixture's FD/SCC noise, not by the spin term.

  Front ends: CLI (`gfn2_rs` and `hessian_check`)
  `--hessian-mode analytic|semi-numerical|fd` (default `analytic`; an
  unrecognised value exits 2); Python/ASE `hessian_mode=`. Lower-level Gamma
  pieces of the analytic response: `gamma_ao_derivative_matrices`,
  `cphf_rhs_vector`, `cphf_matvec`, `solve_gamma_cartesian_cphf_response`,
  `response_density`, `response_energy_weighted_density`.
  `HessianOptions.finite_difference_step` sets the displacement of the two FD
  routes (CLI `--hessian-fd-step`, Python `hessian_fd_step`; default 1e-4 Bohr),
  and `HessianOptions.cphf` sets the iteration controls of the closed-form
  response (CLI `--cphf-tol` / `--cphf-max-iter`, Python `cphf_tol` /
  `cphf_max_iter`; `HESSIAN_CPHF_DEFAULTS` is the historical 1e-8 / 200 pair).

  *Deprecated, still honored for this release:* `GFN2_ANALYTIC_HESSIAN` is now a
  no-op — it forces the analytic mode, which is already the default; drop it or
  write `--hessian-mode analytic`. `GFN2_NON_GAMMA_FD_HESSIAN` forces the
  full-FD route on non-Gamma references and is superseded by
  `--hessian-mode fd`.
- **PBC**: Monkhorst-Pack grids with *opt-in* time-reversal folding (off by
  default — see [k-point meshes and time-reversal
  folding](#k-point-meshes-and-time-reversal-folding)), PME orders 2/4/6,
  complex-band compaction, explicit Bloch k-point analytical gradients.
- **Spin / TD-GFN2** (run from the SCF result):
  `compute_spin_projection_from_electronic` (spGFN2 spin-contamination
  correction); `solve_tda_from_electronic` (+ `_with_amplitudes`) and
  `solve_kpoint_td_gfn2_from_electronic` (excitations);
  `td_gfn2_excited_state_gradient` (excited-state gradients). The TD-GFN2 kernel
  uses the TD-DFTB Mulliken transition-charge form (Niehaus et al., Phys. Rev. B
  63, 085108 (2001)).

  `td_gfn2_excited_state_gradient(&system, &model, options)` **dispatches
  automatically** on `TdGfn2GradientOptions`: a non-`[1,1,1]`
  `options.gradient.electronic.kpoint_grid` routes to the k-point path, and an
  open-shell / spin-split reference routes to the open-shell path.
  `td_gfn2_excited_state_gradient_from_ground` is the same entry point when you
  already hold a `NativeAnalyticGradientResult`.

  ```rust
  let mut td = gfn2_rs_core::TdGfn2GradientOptions::default();
  td.state_index = 0;                                      // 0-based: the lowest root
  td.tda.n_states = 3;
  td.tda.spin_adaptation = gfn2_rs_core::TdaSpinAdaptation::Singlet;
  td.cphf.tol = 1.0e-10;
  td.gradient.electronic.kpoint_grid = Some([2, 1, 1]);    // routes to the Bloch path

  let out = gfn2_rs_core::td_gfn2_excited_state_gradient(&system, &model, td)?;
  let dedr   = &out.gradient;             // Vec<Vec3>, Eh/bohr, of E0 + omega
  let domega = &out.excitation_gradient;  // Vec<Vec3>, Eh/bohr, of omega alone
  ```

  All three paths were rebuilt in 0.5.0 and are now exact: the Gamma path became
  **AES-complete** (it previously dropped the AES blocks entirely, ~1.6e-5
  Eh/bohr on water; now ≤ 1e-6, actual ~1e-9), the k-point path was rebuilt on
  the direct method (the old Z-vector assembly was off by ~7.5e-2 Eh/bohr behind
  a 1e-1 tolerance; now 3.3e-8 singlet / 3.8e-8 triplet with full AES), and the
  open-shell path was rebuilt on the new coupled two-channel spin CPHF
  (`cphf::spin_gamma`, 1.2e-11 with AES on). **Spin-polarized k-point TD
  gradients still use the historical machinery and refuse AES.** Full details:
  `CHANGELOG.md`, under the v0.5.0 TD-GFN2 entries.

Target multiplicities are requested as `singlet`, `triplet`, or
`multiplicity:N`. Closed-shell and spin-conserving open-shell sectors (Gamma and
Bloch) are supported; sectors requiring explicit spin-flip response are rejected
rather than silently approximated.

`TdaOptions` exposes the Davidson controls `davidson_tol` (1e-5),
`max_davidson_iter` (100) and `n_guess_multiplier` (4), and `CphfOptions`
exposes `tol` / `max_iter` for the Z-vector solve. Both are reachable from the
front ends: CLI `--td-davidson-tol`, `--td-max-davidson-iter`,
`--td-guess-multiplier`, `--cphf-tol`, `--cphf-max-iter`; Python
`davidson_tol`, `max_davidson_iter`, `guess_multiplier`, `cphf_tol`,
`cphf_max_iter`. Without `--cphf-tol` / `cphf_tol` the TD gradient keeps its
historical `max(gradient_scf_tol, 1e-10)` coupling.

The unimplemented `solve_cphf_kpoints` stub (and its `BlochCphfResult` /
`ComplexAmplitude` types) has been removed; the working Bloch CPHF entry points
are `solve_bloch_cartesian_cphf_hessian_response` and the k-point gradient
routines.

## Molden wavefunction export

`molden::molden_string(&system, &result) -> Result<String>` and
`molden::write_molden(&system, &result, path)` (both re-exported at the crate
root) turn a converged `ElectronicResult` into a Molden file: `[Atoms] AU` in
Bohr, the STO-nG contracted-Gaussian AO basis in `[GTO]`, the spherical-d marker
`[5D]`, and `[MO]` with coefficients, orbital energies and occupations. CLI
`--molden FILE`, Python/ASE `export_molden`.

```rust
let result = gfn2_rs_core::run_electronic_core(&system, &model, options)?;
gfn2_rs_core::write_molden(&system, &result, "water.molden")?;
```

Conventions, all covered by `src/molden.rs`'s tests:

- **MO coefficients** are not stored on `ElectronicResult`; they are recovered
  exactly like `src/tda.rs` does it, by re-solving
  `lowdin_solve_generalized(result.fock, result.integrals.overlap)`. The
  eigenvalues of that solve reproduce `result.orbital_energies` to ~1e-8 (the
  residual of the final Gamma polish step); the energies written to the file are
  the canonical `result.orbital_energies`.
- **AO order.** `p` is `px, py, pz` in both conventions. The in-tree spherical
  `d` order `dx2-y2, dz2, dxy, dxz, dyz` is remapped to Molden's `[5D]` order
  `D 0, D+1, D-1, D+2, D-2`; the in-tree `dz2` is stored as
  `0.5 x² + 0.5 y² − z²`, i.e. **minus** the standard `D 0`, so that one slot is
  also sign-flipped. The full table is in the `src/molden.rs` module docs.
- **Primitive normalization.** Molden coefficients multiply normalized
  primitives, whereas `sto::slater_to_gauss` folds
  `N(l,a) = (2a/π)^(3/4) (4a)^(l/2) / sqrt((2l−1)!!)` into the stored
  coefficient, so the exported value is `coefficient / N(l, exponent)` — exactly
  the raw Stewart STO-nG table value. Nothing is renormalized, and nothing needs
  to be: the GFN2 contractions already have a unit AO norm to ~1e-10.
- The acceptance test rebuilds the AO overlap matrix **from the written file
  text alone** (an independent Gaussian-overlap routine that shares no code with
  `src/integrals.rs`) and compares it with `result.integrals.overlap` for H2O and
  H2S — the observed deviation is ~2e-13.

Scope: Gamma point / molecular. A result from a non-`[1,1,1]` k-point mesh is
rejected with `Gfn2Error::InvalidInput` (it carries `nk × nbasis` bands and the
format has no place for Bloch phases), as are spin-polarized and experimental LC
results, whose alpha/beta *spatial* orbitals differ. Closed shell writes one
`Spin= Alpha` block with occupations up to 2.0; `unpaired_electrons > 0` writes
`Alpha` and `Beta` blocks sharing the spatial orbitals with the per-channel
occupations. A Gamma-point *periodic* result is accepted with a note in
`[Title]`: the format carries no lattice, so the file describes the home image
only.

## k-point meshes and time-reversal folding

Every k-point consumer goes through a single k-list builder, `scf_kpoint_list`,
so the SCF, the gradients, the band reconstruction, and the response solvers
can never disagree about the mesh.

`ElectronicOptions::kpoint_time_reversal` (CLI `--kpoint-trs`, Python/ASE
`kpoint_trs=True`) folds the Monkhorst-Pack mesh onto its
time-reversal-irreducible half: k is merged with −k and the weights are
accumulated. This is **exact** for the real SCC ground state, and is validated
against the unfolded mesh (energy to 1e-9 Eh, charges to 1e-8). It roughly
halves the diagonalization work on non-Gamma meshes.

```rust
let mut options = gfn2_rs_core::ElectronicOptions::default();
options.kpoint_grid = Some([4, 4, 1]);
options.kpoint_time_reversal = true;   // opt-in; off by default in 0.5.0
```

Folding is **off by default** in v0.5.0, and the flag above is the only way to
enable it: reduced meshes are never selected automatically.

## Spin-polarization constants (bundled since 0.5.0)

`SpinPolarizationParameters` holds the atomic spin constants `W^A_{ll'}` in
Hartree for s/p/d shell pairs. They used to be deliberately *not* embedded; as
of v0.5.0 the spGFN2 table for Z = 1..86 ships as `data/param_spin_gfn2.txt`
(`BUNDLED_SPIN_GFN2_PARAM_TEXT`, included with `include_str!`), so the
spin-polarized SCC runs out of the box.

`SpinPolarizationParameters::load(explicit)` mirrors `Gfn2Parameters::load`:
explicit path > `GFN2_SPIN_PARAM` (`SPIN_PARAM_ENV`) > bundled.
`resolve_spin_param_source` reports which of the three applies
(`SpinParamSource::{Explicit, Environment, Bundled}`), which is how the CLI
decides whether to print its one-line "using the bundled spin constants" note.
`SpinPolarizationParameters::bundled_spin_gfn2()` parses the bundled table
directly, and `from_file` / `from_str` are unchanged.

```rust
let mut options = gfn2_rs_core::ElectronicOptions::default();
options.charge = 1.0;
options.unpaired_electrons = Some(1);
options.spin_polarization = gfn2_rs_core::SpinPolarizationOptions {
    enabled: true,
    parameters: gfn2_rs_core::SpinPolarizationParameters::load(None)?, // bundled
};
let result = gfn2_rs_core::run_electronic_core(&system, &model, options)?;
println!("{}", result.spin_polarization_energy);
```

`require_basis_coverage` still checks that every shell pair the AO basis needs is
present; the bundled table covers all six pairs for every element H..Rn, so it
only fires for a user-supplied file with gaps.

Provenance: transcribed verbatim (conversion factor exactly 1.0 — the tblite
values are already Hartree) from `tblite`'s `src/tblite/data/spin.f90` at commit
`66175172f1e80b899fd67f79128ee27b2be8dafa`, LGPL-3.0-or-later. Method
reference: H. Neugebauer, B. Bädorf, S. Ehlert, A. Hansen, S. Grimme, *J.
Comput. Chem.* **44**(27), 2120 (2023), DOI 10.1002/jcc.27185. See
`THIRD_PARTY_NOTICES.md` section 3 and the file's own header.

## Lanthanides: the Ln-xTB overlay

`Gfn2Parameters::apply_lnxtb_overlay()` (CLI `--ln-xtb`, Python/ASE
`ln_xtb=True`) replaces the La-Lu (Z=57-71) element blocks of the loaded
parameter set with the re-optimized Ln-xTB blocks of Y.-Y. Zhang, *J. Comput.
Chem.* **47**(4), e70321 (2026), DOI 10.1002/jcc.70321 (SI Part H,
Tables S60-S62).

**The overlay parameters are not distributed with this project.** Build the file
from your own copy of the article's Supporting Information -- Table S62 already
prints it in the required `$Z=` syntax -- and point the loader at it:

```bash
python scripts/extract_lnxtb_params.py --si jcc70321-sup-0002-datas2.pdf -o param_lnxtb.txt
```

```rust
let mut params = gfn2_rs_core::Gfn2Parameters::load(None)?; // bundled GFN2-xTB
params.apply_lnxtb_overlay(Some("param_lnxtb.txt"))?;       // then the Ln blocks
let model = gfn2_rs_core::Gfn2PbcModel::new(params);
```

`apply_lnxtb_overlay(None)` falls back to the `GFN2_LNXTB_PARAM` environment
variable and, failing that, returns an error naming both inputs and the
generator script -- it never silently leaves plain GFN2 lanthanides in place.
The reason for not shipping the values is in `THIRD_PARTY_NOTICES.md` section 2,
assessed in full in [`lnxtb_licensing.md`](lnxtb_licensing.md). **Cite that
paper if you use the overlay.**

### Reference protocol (UHF)

The 4f electrons are **f-in-core**. The SI reference protocol sets UHF to the
Ln(III) 4f unpaired-electron count, parity-floored for even-electron systems:

| Ln | UHF |
| --- | --- |
| La, Ce, Yb, Lu | 0 |
| Pr, Nd, Er, Tm | 2 |
| Pm, Sm, Dy, Ho | 4 |
| Eu, Gd, Tb | 6 |

With those settings this implementation reproduces the SI's embedded xtb
6.7.1pre total energies to 1e-7..1e-9 Eh across LnF3/LnCl3/LnBr3 and the
[Ln(H2O)8/9]3+ cations, and LnF3 geometry relaxations recover the SI bond
lengths to ≤ 0.003 bohr. That validation ran against the SI geometry files,
which are no longer redistributed, so these are reported measurements rather
than tests you can re-run from this repository. The aqua cations were checked at
`charge = +3` with the same protocol, agreeing to ~2e-4 Eh — a tolerance set by
the reference side's own convergence, not by this implementation.

**The +3 aqua cations do not converge with default SCF settings** (verified: the
SI nona-aqua Nd cation at charge 3 / uhf 2 is still unconverged after 2000
iterations, with either accelerator). Reaching them needs a convergence ladder at
`charge_tolerance = 5e-8` and `max_scf = 600`, seeding the SCC from EEQ charges
via `ElectronicOptions::initial_atomic_charges` and varying the accelerator. Use
the same approach — and check `ElectronicResult::converged` — before trusting a
+3 lanthanide energy. The neutral trihalides converge normally.

### Mulliken charges at uhf > 0

At `uhf > 0` the Ln Mulliken charge is legitimately **negative** for the
mid-series elements: the unpaired "4f" electrons are represented in the
5d/6s/6p valence. Do not read these charges as oxidation states.

### Known instability: the Pr and Sm halides

For the Pr and Sm halides the SCC equations of the Ln-xTB parameter blocks
possess an **additional self-consistent solution far below** the SI-reported
one — up to ~17 Eh lower for PrBr3/SmBr3, with strongly inverted charges. xtb's
loosely converged damped Broyden stays near the metastable SI solution;
tightly converging or energy-seeking solvers descend to the lower fixed point.
This was verified with every accelerator in this crate and with a 5000-iteration
mixing-0.01 anneal from the EEQ guess. The other 13 lanthanides validate at
1e-7..1e-9 Eh with identical machinery, so this is a property of the Pr/Sm
parameter blocks rather than of the solver. **Treat Pr and Sm Ln-xTB results
with caution.**

## Divide-and-conquer SCC (experimental)

`src/dc.rs` implements a Yang-Lee normalized-weight divide-and-conquer density
construction for the SCC — molecular, Gamma-periodic and **k-point (Bloch)**
references alike (per-k subsystem solves on the complex `H(k)`/`S(k)` blocks,
coupled by one **global** Fermi level over the k-weighted electron count). The
DC step replaces **only** the eigen-solve + density-build half of an SCC
iteration:
H, S, the isotropic/third-order SCC kernels, AES, D4 and the Ewald long-range
electrostatics stay exact and full-system on every iteration, so the
approximation is confined to the one-particle density matrix.

Each subsystem owns a disjoint set of *core* atoms plus a *buffer* shell of every
atom within `dc_buffer_radius` of a core atom; each subsystem block of the
current H/S is diagonalized on its own, a single **common Fermi level** (by
bisection) ties the spectra together, and the density is reassembled with
normalized Yang-Lee partition weights. Single-subsystem DC == exact SCC to
1e-12 Eh.

It is configured entirely from `ElectronicOptions`:

```rust
let mut options = gfn2_rs_core::ElectronicOptions::default();
options.dc_enabled = true;
options.dc_scheme = gfn2_rs_core::DcPartitionScheme::SpatialBoxes {
    target_atoms_per_core: 8,
};
options.dc_buffer_radius = 10.0;          // bohr
options.electronic_temperature = 300.0;   // must be > 0

let result = gfn2_rs_core::run_electronic_core(&system, &model, options.clone())?;

// Explicit cores instead of recursive spatial bisection (0-based atom indices):
let fragments = gfn2_rs_core::DcPartitionScheme::Fragments(vec![vec![0, 1, 2], vec![3, 4, 5]]);
```

`DcPartitionScheme::default()` is `SpatialBoxes { target_atoms_per_core: 64 }`.
Lower-level pieces are re-exported at the crate root: `build_partition`,
`dc_density_step`, `DcSubsystem`, `DcSubsystemSolution`, `DcDensityStep`,
`DcBufferAtom`, `DcResultData`.

### Analytic DC nuclear gradient and stress

`native_analytic_gradient` with `dc_enabled` differentiates the DC **Mermin free
energy** at **fixed partition** (the atom-to-core assignment, the buffer lists
and the buffer lattice images are treated as geometry-independent). No
DC-specific contraction code exists — the partition-assembled `P_DC` / `W_DC`
blocks drop into the standard band/Pulay, SCC/D4 scalar-fold, AES and CN
contractions, and, because every DC subsystem block is cut out of the
(k-phased) **folded** H/S, into the periodic and k-point ones unchanged: on a
mesh the k-point walker contracts `Σ_k w_k Re(P_DC(k)_{μν} e^{-ik·T})` and the
same for `W_DC(k)`.

```rust
let mut gopts = gfn2_rs_core::NativeAnalyticGradientOptions::default();
gopts.electronic = options;      // the same options that carry dc_enabled
gopts.compute_stress = true;     // fixed-partition virial (lattice references)
let grad = gfn2_rs_core::native_analytic_gradient(&system, &model, gopts)?;
```

The gradient is **exact** once every buffer covers the whole system (the
per-subsystem eigen-stationarity derivation is in the `src/dc.rs` module docs;
the off-diagonal rotations cancel and the common-Fermi-level μ-shift term
vanishes at fixed electron count — for a k-point mesh, at fixed **k-weighted
global** electron count — verified numerically, not assumed). Measured:
single-subsystem DC == exact native gradient to 3.6e-16; saturated-buffer FD of
the DC energy 1.6e-9 (2-box water dimer) and 1.4e-9 (4-box trimer) Eh/Bohr;
periodic single-subsystem 8.2e-16, periodic dimer 1.6e-9, periodic 24-atom
cluster 2.2e-9 on all 72 components; k-point `[2,1,1]` single-subsystem 3.1e-16
against the exact k-point gradient and 1.7e-9 against the FD of the per-k DC
energy (2-subsystem dimer).

The **stress** (`compute_stress = true`) is the fixed-partition virial: the same
walkers accumulate the strain derivative with the partition frozen. The
partition-boundary strain response (buffer spheres and buffer image resolutions
moving under strain) is **excluded by the fixed-partition contract** — zero with
saturated buffers, otherwise a cutoff-control-style small term decaying with the
buffer radius like the DC energy error. Measured against a strain FD of the DC
energy with the partition asserted frozen at every FD point: single-subsystem DC
stress == exact native stress to 6.2e-19 Eh/Bohr³ (Gamma and `[2,1,1]`, 10-Bohr
cell); 2-subsystem water dimer 1.4e-9 Eh/Bohr³ on all 9 components (Gamma and
`[2,1,1]`).

With **truncated** buffers the DC state is genuinely non-variational: the
partition-boundary response (a coupled-perturbed DC term) is **not implemented**,
and its size is stated rather than hidden — 5.5e-5 Eh/Bohr at 6-Bohr buffers on
the 24-atom water cluster, decaying to the ~1.5e-9 FD noise floor by 10 Bohr
(periodic: 5.4e-5 → 1.9e-9).

### Scope errors

`dc::validate_dc_options` refuses, with explicit errors: LC / one-center-d,
spin-polarized SCC, open-shell references (`uhf ≠ 0` / multiplicity ≠ 1),
**k-point meshes** (the DC energy path is Gamma-only, so there is no per-k DC
state to differentiate), and `electronic_temperature ≤ 0` (the common Fermi level
is undefined at T = 0). The homogeneous-strain **stress/virial** is also refused:
the strain derivative would have to move the buffer spheres and the lattice
images the buffer atoms resolve to, which the fixed-partition functional does not
describe. **`compute_stress` must be off for any DC gradient.**

`level_shift` and the Fock-space accelerator do not apply to the DC step; the
accelerator falls back to `SccAccelerator::ChargeSpace` automatically.

**Structural limit (periodic).** The Gamma-folding guard requires the cell
perpendicular width to exceed `2 × (buffer + largest core diameter)`, so a
saturating buffer forces a cell wider than about twice the cluster: a periodic DC
partition can be dense-and-truncated or sparse-and-saturated, **never both**.

Front end: CLI `--dc` / `--divide-and-conquer`, `--dc-buffer-radius`,
`--dc-core-atoms`, `--dc-fragments` (`--dc` implies `--electronic`); Python /
ASE `dc=`, `dc_buffer_radius=`, `dc_core_atoms=`, `dc_fragments=` (see
`docs/python-api.md`). `--dc-fragments` / `dc_fragments` take **1-based** atom
indices, unlike `DcPartitionScheme::Fragments`, which is 0-based like the rest
of the Rust API.

Measured scaling, accuracy and the honest answer to "is DC linear scaling?" are
in [`docs/measurements.md`](measurements.md).

## Analytic third derivatives (experimental)

`third_derivatives` assembles analytic third energy derivatives
`E^xyz = ∂³E/∂R_a∂R_b∂R_c`, built on `Local3`/`Jet3` third-order forward-mode AD,
an L+3-padded Obara-Saika ladder for the third Cartesian derivatives of the
contracted AO pair moments (`integrals_third_derivatives`), and third derivatives
of the CN counting function (`h0_pref3`).

Every block writes into the **same sink**, so the total is exact in whichever
output form is requested: `classical` (frozen-charge nuclear repulsion + DFT-D4
pair and ATM, full CN chain), `response3` (the fixed-density electronic block
`Tr(P H0^xyz) − Tr(W S^xyz)`, the SCC Pulay fold, the H0 CN chains, the
frozen-charge shell IES `1/2 qᵀ γ^xyz q`, the **2n+1 CPHF response cross terms**
and the **D4 charge-response** terms), and `aes3` / `aes_response3` (the
frozen-multipole AES block and the AES moment-response cross terms). The
pair/triple enumeration is shared with the analytic Hessian, so the tensor is the
exact derivative of the Hessian this crate returns: against the five-point FD of
the **relaxed** analytic Hessian, water 8.681e-10 and the water dimer 3.334e-9
(gate 1e-6); permutation symmetry exactly 0.

### The three output forms

`ThirdDerivativeRequest` picks how the tensor comes back. All three accumulate
into the same `classical::Sink`, so they agree to round-off where they overlap
(`dense[a][b][c] == block(c)[(a, b)] == vec(e_c)[(a, b)]`) and the molecular-only
/ closed-shell / integer-occupation guards raise the same error for each.

| form | request | result payload | memory |
| --- | --- | --- | --- |
| `dense` | `ThirdDerivativeRequest::dense()` | `result.tensor` (symmetric-packed) and `result.dense_tensor()` (plain row-major `3N × 3N × 3N`) | `3N³/6` packed doubles, `+3N³` if materialized; capped at `MAX_FULL_TENSOR_NDIM` = 150 |
| `block` | `ThirdDerivativeRequest::block(coords)` | `result.coordinate_blocks`, `M⁽ᶜ⁾_ab = E_abc` | `k · 3N²` for `k` coordinates; never materializes `3N³`; no cap |
| `vec` | `ThirdDerivativeRequest::vec(vectors)` | `result.mode_contractions`, `M⁽ᵐ⁾_ab = Σ_c E_abc v⁽ᵐ⁾_c` | `m · 3N²` for `m` vectors; never materializes `3N³`; no cap |

```rust
use gfn2_rs_core::{
    compute_third_derivatives, ThirdDerivativeForm, ThirdDerivativeOptions,
    ThirdDerivativeRequest, MAX_FULL_TENSOR_NDIM,
};

let electronic = gfn2_rs_core::run_electronic_core(&system, &model, options)?;
let ndim = 3 * system.atoms.len();
let terms = ThirdDerivativeOptions::default();

// dense: the whole tensor. Symmetric-packed by default (n(n+1)(n+2)/6 doubles).
assert!(ndim <= MAX_FULL_TENSOR_NDIM);
let full = compute_third_derivatives(
    &system, &model, &electronic, terms,
    &ThirdDerivativeRequest::dense(),
)?;
let e_xyz = full.tensor_at(0, 1, 2).unwrap();          // Eh/bohr^3
// ... or as a plain row-major 3N x 3N x 3N buffer, no index arithmetic needed:
let dense = full.dense_tensor().unwrap();
assert_eq!(dense[gfn2_rs_core::dense_third_index(ndim, 0, 1, 2)], e_xyz);

// block: dH_ab / dR_c for chosen coordinates. Never materializes 3N^3.
let blocks = compute_third_derivatives(
    &system, &model, &electronic, terms,
    &ThirdDerivativeRequest::block(vec![0, 4, 7]),
)?;
let dh_dx0 = blocks.block(0).unwrap();                 // symmetric 3N x 3N
assert_eq!(blocks.form, ThirdDerivativeForm::Block);
// ThirdDerivativeRequest::all_blocks(ndim) is the full cubic force field.

// vec: contract against arbitrary modes. The primary large-system API.
let mut v = vec![0.0; ndim];
v[0] = 1.0;
let contracted = compute_third_derivatives(
    &system, &model, &electronic, terms,
    &ThirdDerivativeRequest::vec(vec![v]),
)?;
let dh_dv = &contracted.mode_contractions[0];          // symmetric 3N x 3N
```

`ThirdDerivativeResult::form` reports which form was produced, and exactly one of
`tensor` / `coordinate_blocks` / `mode_contractions` is populated. Above the
`dense` cap the error names the actual byte cost of both stores and points at the
two uncapped forms.

The classical block alone, at frozen D4 charges:

```rust
let mut classical = gfn2_rs_core::ClassicalThirdDerivativeOptions::default();
classical.include_d4 = true;    // off by default: D4 needs the frozen charges
let out = gfn2_rs_core::compute_classical_third_derivatives_with_options(
    &system, &model,
    Some(&electronic.atomic_charges),
    classical,
    &ThirdDerivativeRequest::dense(),
)?;
```

`compute_classical_third_derivatives(&system, &model, &request)` is the same call
with the default term selection (repulsion only).

**Molecular only, by design.** Periodic (lattice-image / Ewald) third derivatives
are permanently out of scope — this is the design, not a staging step. A system
carrying a lattice is rejected with an explicit error before any block touches a
sink, identically for `dense`, `block` and `vec`. Open-shell, spin-polarized and
fractional-occupation references are guarded the same way.

**Term selection.** `ElectronicThirdDerivativeOptions` gates each separately
validated block. The defaults are conservative because several blocks impose a
contract on the *reference SCF*, which only the caller can guarantee; a
combination that would produce a silently incomplete tensor is rejected with an
explicit error rather than returned quietly.

| flag | default | status |
| --- | --- | --- |
| `include_fixed_density` | `true` | implemented |
| `include_scc_gamma` | `true` | implemented |
| `include_response` | `false` | implemented (2n+1 CPHF response cross terms); requires the two blocks above, and an SCF reference consistent with the other flags |
| `include_d4` | `false` | implemented, **complete** (two-body pair AND three-body ATM charge response); requires `include_response`, and a reference run with `enable_d4 = true` (`enable_d4_atm` free) |
| `include_aes` | `false` | implemented (frozen-multipole block, plus the moment-response cross terms when combined with `include_response`); requires a reference run with `enable_aes_scf = true` |

**Nothing is staged.** SCC, the D4 charge response (two-body pair *and*
three-body ATM) and AES (frozen and response) are all assembled. The flags above
gate *contracts on the reference SCF*, not missing code — which is why they
default off: only the caller can guarantee the SCF was run consistently.

`ThirdDerivativeResult::energy` is the sum of the *assembled* term energies — a
consistency check against the matching Hessian call, **not** the total GFN2
energy.

Validation / front-end binary: `cubic_check` (molecular only) prints
`max |analytic E^xyz − FD(analytic Hessian)|` per term class plus the translation
sum rule and permutation symmetry of each block; `--electronic-only` /
`--no-electronic` select the `electronic_fixed_density` and
`repulsion_plus_electronic` rows. `--form dense|block|vec` assembles the tensor
in a public output form and prints its invariants, `--block-coords` /
`--vectors FILE` choose what `block` / `vec` return, `--compare-forms` prints the
max disagreement between the three, `--out FILE` writes the selected form as a
TSV, and `--no-fd` skips the finite-difference rows so `--form block|vec` can run
above the `dense` cap — naming the coordinates or vectors you need, since `block`
and `vec` otherwise default to all `3N`, which is the same `3N³` doubles the
dense cap refuses (and is rejected above it).

```bash
target/release/cubic_check --xyz examples/water_dimer_distorted.xyz --compare-forms
target/release/cubic_check --xyz big.xyz --no-fd --form block --block-coords 0,1,2 --out fc3.tsv
```

## Parameter finite-difference derivatives (refitting)

The `param_deriv` CLI writes energy/force/stress derivatives w.r.t. parameters,
and exports updated parameter files. By default it differentiates only explicit
targets or targets expanded from the input structure's elements:

```bash
target/release/param_deriv \
  --xyz examples/water_dimer_pbc_16a.xyz \
  --active-targets --target-chunk 1/4 --step 1e-4 \
  --forces --stress --out results/param_deriv_chunk_1.tsv

# export updated parameters
target/release/param_deriv \
  --set glob:a1=0.42 --set elem:8:REPA=1.8 --write-param param_refit.txt
```

`--active-targets` expands to global parameters, element parameters for the
input elements, and existing pair parameters whose two elements are both
present. Use `--target glob:a1`, `--targets glob:a1,elem:8:REPA`, or
`--elements 1,8 --target-group elements` for smaller explicit slices;
`--all-targets` differentiates the full file. `param_deriv --help` also lists
the accepted `--etemp` and experimental-correction flags (`--experimental-lc`,
`--lc-omega`, `--lc-exx-sr`, `--lc-exx-lr`, `--lc-one-center-d`, `--q4`) plus
`--deriv-option omega|exx-sr|exx-lr|q4`, which finite-differences the
observables with respect to a knob that does not live in the parameter file.

The single-valued per-shell element keys (`KCN*`, `POLY*`, `LPAR*`) accept only
index 0. `Gfn2Parameters::set_element_value` now rejects a higher index with
`InvalidInput` instead of silently mutating the raw table without updating the
shell parameters.

## Experimental corrections (non-periodic, opt-in)

All of these keep the GFN2 baseline fixed, are off by default, and are gated to
non-periodic systems. Set them on `ElectronicOptions`.

The whole calibrated stack (the MOR41-fit uniform optimum) is applied in one call by
[`ElectronicOptions::with_experimental_corrections`] (builder) /
[`ElectronicOptions::apply_experimental_corrections`] (in place):

```rust
let opts = ElectronicOptions::default().with_experimental_corrections();
let result = run_electronic_core(&system, &model, opts)?;   // non-periodic only
```

It turns on EEQ-BC D4 charges + LC range-separated exchange + d-only OFX + the 4th-order
charge term from the constants in [`range_separation::experimental_corrections`] (`OMEGA`,
`EXX_SHORT_RANGE`, `EXX_LONG_RANGE`, `ONE_CENTER_D`, `FOURTH_ORDER_C`) — the single source
of truth shared with the CLI `--experimental-corrections` flag and the Python/ASE
`experimental_corrections=True` keyword.

### EEQ-BC charges for D4 dispersion

`d4_charge_source: D4ChargeSource::EeqBc` feeds the SCF-independent bond-capacitor
EEQ charges ([`eeqbc::eeqbc_charges`]) into D4 instead of the SCF Mulliken charges
(Froitzheim et al., *J. Chem. Phys.* **162**, 214109 (2025)). The D4 term then
adds no Fock shift, and the analytic nuclear gradient picks up the explicit
`dq/dR` response ([`eeqbc::eeqbc_charge_gradient`], validated vs finite
difference). Energy and forces are supported on the closed-shell, spin-polarized,
and LC non-periodic paths; the Hessian has no analytic CPHF assembly here and
falls back to `HessianMode::FiniteDifference` (central difference of the analytic
gradient), which `HessianResult::mode_used` reports. The charges are solved with a Jacobi-preconditioned
range-space conjugate gradient that automatically falls back to a direct LU solve of
the bordered KKT system when the interaction block is not positive-definite — e.g.
homonuclear diatomics like H₂/I₂, whose symmetric block is indefinite and previously
aborted with "EEQ-BC CG did not converge" (fixed in 0.4.1).

```rust
let mut opts = ElectronicOptions::default();
opts.d4_charge_source = D4ChargeSource::EeqBc; // non-periodic only
let result = run_electronic_core(&system, &model, opts)?;
```

CLI: `--d4-eeqbc`. Python/ASE: `d4_eeqbc=True`.

`ElectronicOptions::allow_native_d4_reference` still defaults to `false` on the
bare struct, but every front end and driver turns it on, because the native
route is the only D4 implementation in this build. The CLI therefore defaults it
to `true` and offers `--no-native-d4-reference` to clear it, with
`--allow-native-d4` kept as an accepted no-op alias. The flag is inert
downstream today — `D4SelfConsistent::ensure_native_reference_allowed` no longer
gates the D4 expression — so clearing it changes no numbers; it exists so the
route can be gated again without another API change.

### Onsite Fock exchange (OFX) and range-separated exchange (LC)

`one_center_d: OneCenterDOptions { enabled: true, mode: OneCenterDMode::OrbitalOnlyJK, .. }`
enables the omega-independent onsite Fock-exchange correction (s/p/d + cross
shells on the dual density fluctuation). `range_separation: Some(RangeSeparationOptions{..})`
enables the LC-omega-xTB-style range-separated exchange (`omega`, `exx_short_range`,
`exx_long_range`, `exchange_density`). Both provide energy + analytic gradient
and support **finite electronic temperature** (Mermin free energy, since v0.4.0);
the Hessian falls back to `HessianMode::FiniteDifference`. Periodic input with
either enabled returns
`InvalidInput`. CLI: `--lc-one-center-d orbital-only`, `--experimental-lc`.

The LC SCF (spin-resolved, Pulay/commutator DIIS on the spin Fock matrices) gained
robustness in 0.4.2: a damped-mixing fallback when DIIS cannot extrapolate, a DIIS
restart on residual growth, and an auto-engaged virtual level shift — together they
converge small-gap references (e.g. CO) that previously stalled. In 0.4.3 the DIIS
error vector is the *orthonormalised* commutator `X^T(FPS−SPF)X` (X = S^−1/2), the
true MO-basis off-diagonal Fock; this keeps DIIS effective up to the tight (1e-10)
tolerance the gradient path uses, so the energy and gradient paths reach the same
solution (a near-degenerate 22-atom complex went from 2129 to 92 iterations). Note
`omega = 0` is
the degenerate *no-LR-exchange* point (the LR kernel is identically zero), where the
spin-resolved path can oscillate on a near-degeneracy that no exchange lifts; use plain
GFN2 (without `--experimental-lc`) for that baseline and `omega >= 0.05` for LC.

### Parameter-free 4th-order charge term

`fourth_order_coefficient: C` (default `0.0`) adds an experimental on-site
*quartic* charge penalty to the SCC, extending the existing 2nd-order
(`eta`, hardness `[Eh/e^2]`) and 3rd-order (`kappa`, `[Eh/e^3]`) on-site terms.
The per-shell coefficient is fixed *parameter-free* by dimensional analysis: the
unique `[Eh/e^4]` combination of the existing GFN2 parameters is

```
gamma4_shell = C * kappa^2 / eta
```

so `E4 = sum_shell (1/4) gamma4 q^4`, with the self-consistent on-site potential
`dE4/dq = gamma4 q^3` folded into the SCC Fock and the analytic gradient (energy,
Fock, and force stay variationally consistent — verified vs finite difference).
`C = 0` reproduces standard GFN2 exactly; it is available on every path
(closed-shell, spin-polarized, periodic/Gamma/Bloch, gradient, Hessian). Since
0.5.0 the analytic Hessian also carries the quartic response-kernel second
derivative (`3·gamma4·q²`), so `HessianMode::Analytic` stays exact with the term
on (6.1e-8 Eh/bohr² vs. the FD of the analytic gradient on water at `C = 2`).

```rust
let mut opts = ElectronicOptions::default();
opts.fourth_order_coefficient = 5.0;       // experimental; 0.0 = standard GFN2
let result = run_electronic_core(&system, &model, opts)?;
```

Internally the field is bridged to a process-global knob
([`set_fourth_order_coefficient`]) read by the leaf SCC routines; the
`GFN2_FOURTH_ORDER_C` environment variable overrides it when set (so concurrent
calculations needing *different* `C` are not supported). CLI:
`--q4 C` / `--fourth-order C`. Python/ASE: `fourth_order_coefficient=C`.

## NN-xTB (experimental)

A trained neural-network overlay on the GFN2 parameters. `nn_train` writes a
`.gfn2nn` model file; `nn_eval` and the `gfn2_rs --nn-weights FILE` flag read one
back. [`nn::calculator::load_nn_calculator`] rebuilds the encoder, heads, and
frozen de-normalization scales from the file and returns an
[`nn::calculator::NnCalculator`]; `evaluate` runs the SCC on the overlaid
parameters and `gradient` returns the exact analytic gradient of the NN
potential-energy surface (fixed-parameter gradient plus the parameter-response
correction).

```rust
use gfn2_rs_core::nn::calculator::load_nn_calculator;

let calc = load_nn_calculator(Path::new("model.gfn2nn"))?;
let template = Gfn2PbcModel::new(calc.base.clone());
let eval = calc.evaluate(&system, &template, &options)?;
println!("{}", eval.electronic.total_free);
```

**The CLI scope is deliberately narrow — narrower than the library's.**
`--nn-weights` implies `--electronic` and prints the NN energy next to the plain
GFN2 energy for comparison. On top of the single point it accepts `--gradients`
(the exact NN gradient), `--freq`/`--hessian` (the fully analytic NN Hessian of
[`nn::hessian_analytic::analytic_hessian`], with the same projection and the
same output keys the plain frequency route prints) and `--molden` (the
wavefunction of that same overlaid single point — `shell.exp` is a learnable
head, so the exported basis exponents are the shifted ones).

It rejects (exit 2) any combination with lattice/PBC input, `--optimize`,
`--ln-xtb`, spin-polarization, the experimental corrections, TDA/excited-state
requests or `--stress`; also `--qpoint` and a non-analytic `--hessian-mode`,
which have no meaning on this route, and `--molden` together with `-u/--uhf`,
because `-u/--uhf` does not turn `--spinpol` on here and the plain path's
open-shell rejection therefore cannot fire. Python's `nn_single_point` is
narrower still (no `cell`/`pbc` argument, and single point only).

```
gfn2_rs --xyz water.xyz --nn-weights model.gfn2nn --gradients
gfn2_rs --xyz water.xyz --nn-weights model.gfn2nn --freq
gfn2_rs --xyz water.xyz --nn-weights model.gfn2nn --molden nn.molden
```

On a fallback evaluation (`--nn-fallback on` rejecting the learned shift) the
Hessian is exactly the fixed-`p` analytic Hessian and the export is the plain
GFN2 wavefunction; both blocks say so in the output, next to the numbers rather
than only in the earlier `WARNING:` line.

The Rust surface reaches further. Three capabilities exist **only** here:

### Periodic evaluation and forces

The MACE encoder graph enumerates periodic **image edges** within `r_cut`
(directed pairs including self-images, whose constant lattice edge vectors
contribute to the descriptor but cancel exactly in the position chain). The
molecular branch keeps its historical enumeration order, so existing trained
models evaluate **bit-identically**. `NnCalculator::evaluate` accepts a system
carrying a lattice and the overlaid parameters flow into the periodic SCC
unchanged.

Periodic **forces** work too: the frozen-orbital functional (`nn::param_grad`)
gained a periodic branch mirroring the production periodic SCC term for term
(image-resolved Gamma H0 and Mulliken/CAMM map, Ewald IES/AES, periodic D4 and
repulsion), because the parameter-response half of
`dE/dR = [fixed-p gradient] + (dp/dR)ᵀ dE/dp` needs `dE/dp` on the *periodic*
energy expression. Acceptance: periodic NN gradient vs central FD of the NN
energy **1.9e-9 Eh/bohr** (H₂ in a 9-bohr cell, all terms), with the
parameter-response correction (4.8e-5) asserted non-zero so a silently dead
reverse pass cannot pass the check.

Scope: periodic parameter gradients run the frozen-orbital FD probes for every
head class, so they cost one frozen-energy pair per head component — a
**performance** item, not a correctness one. **k-point references stay an
explicit error.**

### Excited-state gradients: `NnCalculator::tda_gradient`

The exact excited-state gradient on the true NN PES
`E*(R) = E_0(p(R), R) + ω(p(R), R)`, assembled as the fixed-parameter TD-GFN2
gradient on the overlaid model plus one tape reverse pass seeded with
`g_0 + g_ω`.

```rust
let tda = calc.tda(&system, &eval, gfn2_rs_core::TdaOptions::default())?;

let td_grad = calc.tda_gradient(
    &system, &template, &options, &eval,
    gfn2_rs_core::TdGfn2GradientOptions::default(),
    1.0e-4,   // head_grad_step
)?;
```

`g_ω = dω/d(head outputs)` needs its own machinery (`src/nn/tda_gradient.rs`):
the frozen-**orbital** trick that gives `g_0` does not apply to ω, because a TDA
eigenvalue is not stationary under orbital rotations. What ω *is* stationary in
are the TDA amplitudes (it is a Rayleigh quotient of `A(p)`), so
`dω/dp = tᵀ (dA/dp) t` at the reference amplitudes; each probe re-converges the
SCC and contracts the rebuilt TDA matrix with **frozen** amplitudes, which is
also what tracks the same excited state. MO phases are aligned to the reference
orbitals first.

Acceptance: analytic vs central FD of `E_0 + ω` with the network re-run at every
displaced geometry, **1.1e-8 Eh/bohr** on water, with the `dω/dp` share (8.4e-6)
asserted non-zero. **Molecular closed-shell Gamma references only**; periodic and
k-point excited-state NN gradients are explicit errors.

### Hessian: two routes

`NnCalculator::hessian_fd_of_exact_gradient` is the NN-xTB Hessian of the true
PES `E(p_θ(R), R)` as the central FD of the **exact analytic** NN gradient — the
design review's sanctioned semi-numerical route, and the trainer's
frequency-loss route. Returns the symmetrized `3N × 3N` matrix plus the maximum
pre-symmetrization asymmetry.

```rust
let (hessian, max_asymmetry) = calc.hessian_fd_of_exact_gradient(
    &system, &template, &options, &grad_options,
    1.0e-3,                        // displacement, bohr
    &NnFallbackPolicy::default(),  // applied to the reference AND every displaced point
)?;
```

The policy is applied per displaced geometry (a displacement can leave the
trained domain the reference is inside); pass `NnFallbackPolicy::off()` for the
strict behaviour. Tests pin symmetry, the acoustic sum rule, agreement with the
energy curvature along a random direction, and the zero-shift reduction to the
analytic GFN2 Hessian (≤ 2e-6, the FD truncation floor).

`nn::hessian_analytic::analytic_hessian` is the **fully analytic** Eq. 25
assembly, and it covers the shipped schema head for head. `IMPLEMENTED_HEADS` is
the coverage list, complete as of the `atom.rcov` families, and the test
`analytic_nn_hessian_rejects_unimplemented_heads` fails if a head ever falls out
of it — a schema extension cannot quietly lose its second derivatives. The
SCC-side
parameter-response blocks (`d²E/dR dp`, `d²E/dp²`) are built family by family
and closed with parameter-direction CPHF solves; each family is pinned against a
Richardson-extrapolated finite difference of the *exact* NN gradient, and the
same family blocks drive the force adjoint, where a double finite difference of
the head gradients checks them a second, independent way.

`atom.rcov` was the last one to land and is the only head that reaches the
energy through an intermediate variable: it is the CN counting radius, so it
moves the coordination number, and the coordination number has exactly two
consumers — the H0 onsite level `h = hdiag − 0.1 kcn CN eV` and the AES damping
radius `R(CN)`. (The D4 covCN keeps its own frozen radii by design.) It is
therefore routed as an *effective CN tangent*: the band family adds it to the
per-shell onsite tangent, the AES family carries it as a sixth radius axis, and
only the two terms that differentiate `CN` itself — `d²CN/dR drcov` and
`d²CN/drcov²` — are folded separately against the CN adjoint. Molecular
references only, like the AES and Slater-exponent families.

### Training and the dataset

`nn::train::TrainConfig` carries the trainer knobs, including the v0.5.0
frequency (Hessian) loss:

```rust
use gfn2_rs_core::nn::train::TrainConfig;

let mut config = TrainConfig::default();
config.epochs = 500;
config.lr = 1.0e-4;                 // official NN-xTB starting_lr
config.w_energy = 1.0;
config.w_force = 1.0;
config.w_freq = 1.0;                // needs `frequencies_cm=` dataset records
config.freq_tau = 1.0e-2;           // mode-projected second-difference step, bohr
config.freq_hessian_step = 1.0e-3;  // NN Hessian FD step, bohr
config.holdout_fraction = 0.2;
```

`HoldoutMetrics` now reports `n_freq_structures` and `freq_rms_cm` alongside the
energy and force metrics. CLI: `nn_train --w-freq X`, plus `--init-model FILE`
(warm-start, tensors matched by name+shape) and `--select-by holdout`.

The training data live in the line-oriented `.gfn2ds` format read by
`nn::dataset::Dataset`:

```rust
use gfn2_rs_core::nn::dataset::Dataset;

let dataset = Dataset::load_dir("my_dataset")?;
for s in &dataset.structures {
    if let Some(f) = s.forces_eh_bohr.as_ref() {
        assert_eq!(f.len(), 3 * s.numbers.len());   // Eh/bohr, F = -dE/dR
    }
}

// `load_paths` is the general form behind the repeatable `--dataset` flag:
// each path is a .gfn2ds FILE or a DIRECTORY of them (no recursion), and all
// of them load into ONE dataset sharing one structure-name namespace, so a
// $reaction may name species defined in a different source. A name defined
// twice anywhere in the load is a hard error.
let mixed = Dataset::load_paths(&["my_dataset", "extra/co2_forces.gfn2ds"])?;
let _ = mixed.reactions.len();
```

`DatasetStructure::positions_bohr` is always in bohr regardless of the record's
`unit=`. The complete field reference — including the units and sign convention
of the new `forces_eh_bohr=` and `frequencies_cm=` targets — is in
[`nn-xtb.md`](nn-xtb.md#training-the-gfn2ds-format-and-the-procedure); the data
provenance is in `docs/nn-xtb.md`.

### Out-of-domain fallback

A trained overlay is only trustworthy on geometries resembling its training
set. [`nn::calculator::NnFallbackPolicy`] rejects the learned correction
(`Delta-p := 0`) and reports **plain GFN2** when the evaluation looks
out-of-domain. `evaluate_with_fallback` applies it; plain `evaluate` is the
strict path (no fallback, saturation is a hard error) and is what training uses.

```rust
use gfn2_rs_core::nn::calculator::NnFallbackPolicy;

let eval = calc.evaluate_with_fallback(
    &system, &template, &options,
    &NnFallbackPolicy::default(),   // enabled, saturation threshold 0.9
)?;
if eval.used_fallback {
    eprintln!("plain GFN2: {}", eval.fallback_reason);
}
```

Triggers:

- **head saturation** — `eval.saturation_fraction()` (max
  `|bounded head output| / SHIFT_LIMIT`) at or above `saturation_threshold`
  (default 0.9, matching the trainer's `saturation_guard`);
- **clamp saturation** (`>= 1.0`) — always, whatever the threshold says; this
  replaces the hard error while the policy is enabled;
- **physical-floor rejection** — `build_overlaid_parameters` refusing the
  shifted parameters (`zeta < 0.05`, `GAM`/`REPA` floors);
- **SCC failure on the overlay while plain GFN2 converges**. If plain GFN2
  fails too there is nothing better to fall back to, and the NN result (or its
  error) is reported unchanged.

**These signals are proxies for "out of the trained domain", not a guarantee
that plain GFN2 is the more accurate answer for this geometry.** They detect
that the network is extrapolating; they do not compare the two methods'
errors, which would require a reference the calculation does not have.

The decision is made ONCE per evaluation and carried on `used_fallback`, so
`gradient` (the plain GFN2 analytic gradient — bit-identical to a non-NN run),
`tda`, and `hessian_fd_of_exact_gradient` all follow it consistently. The
fallback energy and gradient are bit-identical to a plain GFN2 run of the same
system, since the rejected path runs the unshifted template through exactly the
code a non-NN run does.

CLI: `--nn-fallback on|off` (default `on`). A rejection prints a `WARNING:` line
to stderr and reports `nn_fallback USED (plain GFN2)` plus `nn_fallback_reason`;
`nn_head_saturation` is printed on every NN run. `nn_eval --dataset` counts and
names the structures it scored as plain GFN2.

### Parameter distillation

A trained model produces a *per-atom* `Delta-p(environment)`. **Distillation**
collapses that into ONE static GFN2 parameter file — a plain `param_gfn2-xtb.txt`
that any GFN2 code can read, with no network at evaluation time. It is a lossy
projection by construction: a static file has one value per element (and per
element shell), so all environment dependence is discarded.

```
nn_eval --weights model.gfn2nn --dataset my_dataset \
        --distill-params distilled.txt --distill-stat median \
        --report distill_report.md --trained-on s22,w411,mor41
```

[`nn::distill`] does the work: [`nn::distill::DistillAccumulator`] collects each
atom's `Delta-p` (the overlaid block minus that element's baseline) over every
dataset geometry, [`nn::distill::DistillReport`] aggregates it per element — and
per element **shell** for shell-wise keys — into mean / median / standard
deviation / min / max / count, and
[`nn::distill::build_distilled_parameters`] applies the chosen statistic to a
clone of the baseline. Both the parsed fields and the `raw` tables are updated,
so [`params::Gfn2Parameters::to_param_file_string`] round-trips the result; the
CLI re-parses the emitted text before writing it and scores the *re-parsed*
parameters, so the report measures the file rather than an in-memory shortcut.
Global `$globpar` scalings are already element-independent and carry straight
through. A model whose heads output zero distils to a file byte-identical to the
baseline.

`--distill-stat median` (the default) is the robust choice: a handful of atoms
in an unusual environment must not drag a whole element's value. `mean` is
available for comparison.

**Variance disclosure.** The point of the exercise is what gets thrown away, so
every run prints — and writes to a companion `FILE.stats.tsv` — the per-key
spread, flagging any bucket whose standard deviation exceeds
[`nn::distill::SPREAD_FLAG_FRACTION`] (25%) of its mean absolute shift. A
flagged key is one the network was genuinely using environment-dependently, and
freezing it is where the accuracy goes.

**Two learnable keys cannot be distilled at all.** They have no column in the
GFN2 parameter-file format, so their shift is lost entirely rather than merely
frozen:

- `atom.en` — the per-atom Pauling electronegativity of the H0 `enscale`
  prefactor lives in `data_tables`, not in the `$Z=` blocks;
- `shell.third` — the shell-resolved third-order multiplier `K_{a,l}` is 1.0 in
  every parameter file and has no key at all.

Both are measured and reported as `DROPPED`, never silently folded in. Models
trained before those heads existed simply have no such buckets.

**Honesty rules the report follows.** A reaction enters a mean only when all
three methods (plain GFN2, NN-xTB, distilled) have a converged SCC for every
species; structures that fail every SCC ladder rung are listed, never averaged
in. Structures whose learned correction the out-of-domain policy rejected are
counted separately and contribute **no** shift samples, since a fallback carries
`Delta-p == 0` and would bias every bucket towards zero.
`--trained-on F[,F..]` asserts which families the model saw so the report can
separate in-sample from never-seen families — the claim is *not* verified, since
a `.gfn2nn` records the training dataset path and seed but not its contents.
`--split-holdout X [--split-seed S]` replays the trainer's seeded reaction split
instead; that replay is only valid when the dataset directory has the same
reaction count and ordering it had at training time, so cross-check it against
the training log's `final holdout: reactions N` line.

## Notes

- Dense linear algebra uses `faer`; BLAS/LAPACK are not required.
- The library target name (`gfn2_rs_core`) differs from the binary (`gfn2_rs`)
  so Windows/MSVC release builds do not emit colliding `gfn2_rs.pdb` files.
- Set `GFN2_PROFILE=1` to collect native scope timings. The CLI prints the
  summary automatically; Rust callers can use `gfn2_rs_core::profile::report()`
  or `report_on_drop()`.
