# Rust API

The library target is `gfn2_rs_core` (Cargo package `gfn2-rs`). Downstream Rust
callers may alias it to `gfn2_rs` in their own `Cargo.toml`.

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
```

Gamma uses the real-matrix path; non-Gamma meshes use the complex Bloch path.

## Entry points by task

- **Gradients / stress**: `native_analytic_gradient`;
  `lattice_gradient_from_strain_derivative` (strain → lattice-vector gradient).
- **Hessian** (semi-numerical by default): `compute_hessian` returns the relaxed
  Hessian as `H = FD(g_full) − FD(g_classical) + classical_hessian`. The
  **classical / non-electronic-structure block** — nuclear repulsion + D4
  dispersion (`classical_hessian`) — is the **exact analytic** Hessian; the
  classical FD `FD(g_classical)` cancels that block's FD-truncation inside the
  full-gradient FD so it is restored at its exact analytic value (no FD noise →
  tighter acoustic sum rule). Everything that involves the **SCC/electronic**
  structure (H0, Pulay, isotropic SCC, AES, and the full density/charge
  relaxation) stays the **central finite difference of the validated analytic
  gradient** (`finite_difference_relaxed_hessian`, warm-started from the
  reference SCC charges; the same route used for the LC and EEQ-BC paths). This
  is the default because the closed-form analytic CPHF response for that block
  carries an irreducible ~9e-5 Eh/bohr² structural residual (a coupled
  `dP/dW` ↔ `dhpref` assembler-convention mismatch, **not** numerical noise — it
  is flat to 7 digits across an 8-decade SCF/charge/CPHF convergence sweep),
  whereas the gradient-FD route is exact to the gradient's accuracy (~1e-7,
  confirmed against a gradient-free energy-double-FD). The 3N displacement
  gradients run in parallel (inner D4/Pulay forced serial to avoid nested-thread
  oversubscription; `GFN2_HESSIAN_FD_WORKERS` caps the worker count to bound
  peak memory). Requires `HessianOptions.electronic_options` (the SCF options /
  k-point mesh; already the case for non-Gamma). Set `GFN2_ANALYTIC_HESSIAN=1`
  to force the fast closed-form analytic CPHF response instead
  (≈0.04%-of-force-constant accuracy, no extra gradient evaluations). Lower-level
  Gamma pieces for the analytic response: `gamma_ao_derivative_matrices`,
  `cphf_rhs_vector`, `cphf_matvec`, `solve_gamma_cartesian_cphf_response`,
  `response_density`, `response_energy_weighted_density`.
- **PBC**: time-reversal-reduced Monkhorst-Pack grids, PME orders 2/4/6,
  complex-band compaction, explicit Bloch k-point analytical gradients.
- **Spin / TD-GFN2** (run from the SCF result):
  `compute_spin_projection_from_electronic` (spGFN2 spin-contamination
  correction); `solve_tda_from_electronic` (+ `_with_amplitudes`) and
  `solve_kpoint_td_gfn2_from_electronic` (excitations);
  `td_gfn2_excited_state_gradient` (excited-state gradients). The TD-GFN2 kernel
  uses the TD-DFTB Mulliken transition-charge form (Niehaus et al., Phys. Rev. B
  63, 085108 (2001)).

Target multiplicities are requested as `singlet`, `triplet`, or
`multiplicity:N`. Closed-shell and spin-conserving open-shell sectors (Gamma and
Bloch) are supported; sectors requiring explicit spin-flip response are rejected
rather than silently approximated.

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
`--all-targets` differentiates the full file.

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
and LC non-periodic paths; the Hessian is the semi-numerical (central-difference
of the analytic gradient) route. The charges are solved with a Jacobi-preconditioned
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

### Onsite Fock exchange (OFX) and range-separated exchange (LC)

`one_center_d: OneCenterDOptions { enabled: true, mode: OneCenterDMode::OrbitalOnlyJK, .. }`
enables the omega-independent onsite Fock-exchange correction (s/p/d + cross
shells on the dual density fluctuation). `range_separation: Some(RangeSeparationOptions{..})`
enables the LC-omega-xTB-style range-separated exchange (`omega`, `exx_short_range`,
`exx_long_range`, `exchange_density`). Both provide energy + analytic gradient
and support **finite electronic temperature** (Mermin free energy, since v0.4.0);
the Hessian is semi-numerical. Periodic input with either enabled returns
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
(closed-shell, spin-polarized, periodic/Gamma/Bloch, gradient, Hessian).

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

## Notes

- Dense linear algebra uses `faer`; BLAS/LAPACK are not required.
- The library target name (`gfn2_rs_core`) differs from the binary (`gfn2_rs`)
  so Windows/MSVC release builds do not emit colliding `gfn2_rs.pdb` files.
- Set `GFN2_PROFILE=1` to collect native scope timings. The CLI prints the
  summary automatically; Rust callers can use `gfn2_rs_core::profile::report()`
  or `report_on_drop()`.
