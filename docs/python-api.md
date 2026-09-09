# Python / ASE API

> New in v0.6.1? [`whats-new-0.6.1.md`](whats-new-0.6.1.md) walks through every
> feature this release adds, with runnable examples and the measured limitations
> — including which capabilities are reachable from Python and which are
> Rust-only.

Build the extension (Python 3.9–3.14):

```bash
python -m pip install maturin "ase>=3.22" "numpy>=1.22"
maturin develop --release --features python
```

For a Python newer than PyO3's support window, set
`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` before `cargo`/`maturin`.
`default_param_path()` returns `$GFN2_XTB_PARAM`, or pass `param_path=...`.

## Console commands in Python environments

Installing the package (`maturin develop` or `pip install`) also puts three
console scripts on `PATH` in the active environment:

| command | cargo binary |
| --- | --- |
| `gfn2-rs` | `gfn2_rs` |
| `gfn2-nn-train` | `nn_train` |
| `gfn2-nn-eval` | `nn_eval` |

```bash
gfn2-rs --xyz examples/h2.xyz --electronic
gfn2-nn-eval --help
```

They call the same Rust drivers as the cargo-built binaries (`crate::cli`), so
the flags, output and exit codes are identical -- no `cargo build` or `PATH`
juggling needed once the wheel is installed.

## Low-level: `Gfn2NativeCalculator`

Accepts the same model controls as the CLI, including `kgrid`, `kshift`,
`charged_pbc`, `ewald_boundary`, `spin_polarized`, and `spin_param_path`.

```python
from gfn2_rs import Gfn2NativeCalculator, default_param_path

numbers = [1, 1]
positions = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]

calc = Gfn2NativeCalculator(
    param_path=default_param_path(),
    charge=0.0, uhf=0,
    max_scf=250, scf_tol=1.0e-7,   # these are also the defaults
    enable_d4=True, enable_d4_atm=True, enable_aes=True,
)
result = calc.calculate(numbers, positions, unit="angstrom", compute_gradient=True)
print(result.energy_ev)                    # Mermin free energy F
print(result.energy_extrapolated_0k_ev)    # E0 = (F + U)/2
print(dict(result.energy_terms_hartree()))
print(result.forces_ev_per_angstrom)
print(result.charges)
```

The SCF defaults `max_scf=250` / `scf_tol=1.0e-7` come from the shared
`gfn2_rs_core::defaults` constants and match the `gfn2_rs` CLI. Earlier releases
defaulted the Python side to `200` / `1.0e-8`, so the two front ends disagreed;
pass the values explicitly to pin the old behaviour.

### SCC accelerator (`scf_accelerator`)

`scf_accelerator` chooses what drives the self-consistency loop. It defaults to
`"adiis-cdiis"` in v0.5.0:

| value | meaning |
|---|---|
| `"adiis-cdiis"` (default) | Fock-space hybrid: ADIIS (Hu & Yang energy model, *J. Chem. Phys.* **132**, 054109 (2010)) far from the fixed point, switching to CDIIS (Pulay commutator DIIS on the orthonormal-basis error `X^T(FPS-SPF)X`) once the commutator infinity-norm drops below `1e-2`. |
| `"charge"` | The legacy charge-space DIIS / Broyden / adaptive mixing only — the v0.4.x behaviour. |

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    scf_accelerator="adiis-cdiis",   # or "charge" for the legacy path
)
```

A divergence guard inside the SCF loop watches the residual from iteration 8
onwards; if it exceeds 100x the best value seen so far, the run is handed back
to the legacy charge-space accelerators automatically, so pathological cases
behave no worse than in v0.4.5.

The accelerator drives the **Gamma real path and the Bloch k-point path**
(per-k realified blocks with shared extrapolation coefficients; a 2x2x2
periodic water dimer drops from 23 to 12 iterations at fixed-point agreement
5e-15 Eh) — the spin-polarized and LC paths ignore the keyword and use the
legacy charge-space accelerators.

Against the legacy path the fixed points are identical (energies agree to
~1e-15..1e-13 Eh) and the iteration counts drop sharply: water dimer 29 -> 12,
ferrocene 32 -> 15, and PrF3 under the Ln-xTB overlay — which previously stalled
at 300 iterations — converges tightly in 64. Wall time of the full xtb-oracle
suite is roughly halved.

One caveat is worth stating: on surfaces with more than one SCC solution the
energy-seeking ADIIS step can converge to a *lower* fixed point than damped
iteration reaches. That is arguably the correct variational behaviour, but it
can differ from loosely converged reference implementations (see the Pr/Sm note
under the Ln-xTB overlay below). Pass `scf_accelerator="charge"` to reproduce
the v0.4.x iteration path.

The CLI exposes the same choice as `--scf-accel adiis-cdiis|charge`.

`GFN2RSCalculator` takes the same keyword and forwards it to the native
calculator, so `GFN2RSCalculator(scf_accelerator="charge")` runs the legacy path
on the ASE route too. The native parser is the validator: an unknown value
raises `ValueError` when the calculator is constructed rather than quietly
falling back to the default.

### Energies at finite electronic temperature

`CalculationResult.energy_hartree` / `energy_ev` is the variational Mermin free
energy `F` at the requested `electronic_temperature`. The electronic entropy
term `-T*S = F - U` is `electronic_entropy_hartree` /
`electronic_entropy_term_ev`, and the 0 K extrapolation
`E0 = F - (F - U)/2 = (F + U)/2` is `energy_extrapolated_0k_hartree` /
`energy_extrapolated_0k_ev` (also in the `energy_terms_*` mapping as
`energy_extrapolated_0k`). At `electronic_temperature=0` they coincide.

### Orbital energies and the frontier

The SCC already produced these; since v0.6.1 they are reachable. Every
accessor returns `None` rather than raising when the solution has no orbitals
that mean anything — today that is the divide-and-conquer path, whose pooled
subsystem eigenvalues are not bands of one Hamiltonian.

```python
result = calc.calculate(numbers=[8, 1, 1], positions=..., compute_gradient=False)

result.orbital_energies_hartree   # list, k-point-major; alpha on a spin-polarized run
result.orbital_energies_ev
result.occupations                # spin-summed, 0..2; None when the spins differ
result.alpha_occupations, result.beta_occupations
result.n_bands, result.n_kpoints  # level i is band i % n_bands at k-point i // n_bands
result.spin_polarized
result.fermi_level_hartree, result.fermi_level_ev

result.homo_index, result.lumo_index          # 0-based, or None
result.homo_energy_hartree, result.lumo_energy_hartree
result.homo_lumo_gap_hartree, result.homo_lumo_gap_ev
result.gap_is_indirect            # True when the two ends sit at different k-points
result.integer_occupations        # False under smearing or a collapsed gap
result.alpha_homo_index, result.beta_homo_index, ...
```

Three things worth knowing about the definition:

* Occupations are fractional at any non-zero electronic temperature, so the
  occupied/empty split is a threshold at half the channel's capacity.
  `integer_occupations` tells you whether that was a formality.
* A doublet's singly occupied orbital sits at exactly half capacity in the
  spin-summed channel and counts as the HOMO.
* On a k-point run the gap is the **fundamental** one, taken across the whole
  Brillouin zone, so it can be indirect.

From ASE, the same information without ASE's `eigenvalues` shape convention
(which this is not):

```python
energies = atoms.calc.get_orbital_energies(atoms)      # eV, k-point-major
frontier = atoms.calc.get_homo_lumo(atoms)
frontier["gap_ev"], frontier["homo_index"], frontier["fermi_level_ev"]
```

`calc.results` also carries `orbital_energies_ev`, `occupations`,
`fermi_level_ev`, `homo_index`, `lumo_index` and `homo_lumo_gap_ev` after any
single point.

### Stress on slabs and wires

`stress_voigt_ev_per_angstrom3`, `stress_hartree_per_bohr3` and ASE's
`results["stress"]` report **zero** for every component touching a non-periodic
axis. Along a vacuum axis the strain derivative measures what happens when the
vacuum is stretched, divided by a volume the input file chose, so it is not a
stress; reporting one invites `FrechetCellFilter` to relax the vacuum.
`result.unmasked_stress_hartree_per_bohr3` has the raw tensor, and
`result.stress_was_masked` says whether anything non-zero was removed.

### Periodic k-points

Periodic Bloch k-point input (Angstrom cell vectors). Gamma-only stays on the
real path; non-Gamma meshes use the complex Bloch path:

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    kgrid=[2, 1, 1], kshift=True, charged_pbc="reject",
)
result = calc.calculate(
    numbers=numbers, positions=positions,
    cell=[[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
    pbc=[True, True, True], unit="angstrom",
    compute_gradient=True, compute_stress=True,
)
```

`kpoint_trs=True` (CLI `--kpoint-trs`) folds the Monkhorst-Pack mesh onto its
time-reversal-irreducible half — k merged with -k, weights accumulated — which
roughly halves the diagonalization work on non-Gamma meshes. The folding is
exact for the real SCC ground state and is validated against the full mesh
(energy to 1e-9 Eh, charges to 1e-8). It is **off by default** in v0.5.0:

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    kgrid=[4, 4, 1], kpoint_trs=True,   # opt-in mesh reduction
)
```

All k-point paths (SCF, gradients, band reconstruction, response) share one
k-list builder, so the mesh they see can never disagree. The same keyword works
on the ASE calculator (`GFN2RSCalculator(kgrid=[4, 4, 1], kpoint_trs=True)`).

### TD-GFN2 and Hessian

TD-GFN2 and Hessian are explicit native methods:

```python
tda = calc.calculate_tda(numbers, positions, unit="angstrom",
                         n_states=3, spin_adaptation="multiplicity:1")
print([s.excitation_energy_ev for s in tda.states])

td_grad = calc.calculate_td_gradient(numbers, positions, unit="angstrom",
                                     state=1, n_states=3, spin_adaptation="multiplicity:1")
print(td_grad.gradient_ev_per_angstrom)

hess = calc.calculate_hessian(numbers, positions, unit="angstrom",
                              relaxed=True, include_direct_pulay=True)
print(hess.hessian_ev_per_angstrom2)
```

Solver controls (all optional, defaults shown):

| method | kwarg | default | meaning |
|---|---|---|---|
| `calculate_tda`, `calculate_td_gradient` | `davidson_tol` | `1.0e-5` | Davidson residual tolerance |
| `calculate_tda`, `calculate_td_gradient` | `max_davidson_iter` | `100` | Davidson iteration cap |
| `calculate_tda`, `calculate_td_gradient` | `guess_multiplier` | `4` | Davidson guess-space size per root |
| `calculate_td_gradient`, `calculate_hessian` | `cphf_tol` | `None` | CPHF / Z-vector residual tolerance |
| `calculate_td_gradient`, `calculate_hessian` | `cphf_max_iter` | `200` | CPHF / Z-vector iteration cap |
| `calculate_hessian` | `hessian_fd_step` | `1.0e-4` | displacement (Bohr) of the finite-difference Hessian routes |
| `calculate_hessian` | `hessian_mode` | `None` | relaxed-Hessian strategy: `"analytic"`, `"semi-numerical"` or `"fd"` |

`cphf_tol=None` keeps the native fallback: `max(gradient_scf_tol, 1e-10)` for the
TD gradient, `1e-8` for the Hessian response. The same names are accepted by the
ASE `get_tda`, `get_td_gradient` and `get_hessian` methods. Like the CLI,
`calculate_hessian` tightens the reference SCF for the call (charge tolerance
capped at 1e-10, at least 40 final polish iterations), so the Hessian no longer
depends on how loose the calculator's own SCF settings are.

`hessian_mode` selects the relaxed-Hessian strategy; `None` means "use the
native default", which since v0.5.0 is `"analytic"`. Anything other than these
three strings raises `ValueError`.

- `"analytic"` (default) — the closed-form CPHF-response Hessian: one reference
  SCF, no displaced gradients. It is now exact to the finite-difference
  truncation floor; against the central FD of the analytic gradient with every
  term enabled: water 5.9e-8, CO₂ 3.7e-7, NH₃ 6.7e-8, H₂ in a Gamma cell
  7.6e-9, H₂ on a `[2,1,1]` k-grid 7.6e-9 Eh/bohr².
- `"semi-numerical"` — the v0.4.x default: the classical / non-electronic-structure
  block (nuclear repulsion + D4 dispersion) is the exact analytic Hessian, while
  everything that involves the SCC/electronic structure (H0, Pulay, isotropic
  SCC, AES, and the full density/charge relaxation) is the central finite
  difference of the validated analytic gradient (the displacement gradients run
  in parallel).
- `"fd"` — central finite difference of the analytic gradient for everything;
  the independent cross-check the analytic route is validated against.

Both finite-difference routes cost 6N displaced-geometry gradient evaluations
(the calculator supplies the displaced-SCF settings itself); the analytic route
needs only the reference SCF. The ASE calculator passes the keyword straight
through: `atoms.calc.get_hessian(relaxed=True, hessian_mode="fd")`.

**Automatic fallback.** A reference with no analytic CPHF assembly is routed to
`"fd"` regardless of what was requested:

| reference | route taken |
|---|---|
| `experimental_lc=True` / `lc_one_center_d` (LC path) | always `"fd"` |
| `d4_eeqbc=True` | always `"fd"` |
| open-shell (`uhf > 0`) or `spin_polarized=True`, **molecular Gamma**, integer channel occupations | `"analytic"` — new in v0.5.0 |
| the same with **fractional (Fermi-smeared) channel occupations** | `"analytic"` — new in v0.6.0, via the two-channel Mermin response |
| open-shell / spin-polarized **with a cell or on a k-point mesh** | `"fd"` |

Do not infer the route from that table — read it off the result. The Python
`HessianResult` exposes `mode_used`, the strategy that actually ran, spelled
exactly like the `hessian_mode` keyword (`"analytic"`, `"semi-numerical"`,
`"fd"`), alongside `hessian_hartree_per_bohr2`, `hessian_ev_per_angstrom2`,
`fixed_charge_energy_hartree`, `d4_energy_hartree`, `aes_energy_hartree`,
`includes_cphf_response` and `includes_direct_pulay`:

```python
result = calc.calculate_hessian(numbers=..., positions=..., hessian_mode="analytic")
if result.mode_used != "analytic":
    print(f"fell back to {result.mode_used}")  # e.g. "fd" on a d4_eeqbc=True calculator
```

The ASE `get_hessian` stores the same string in
`atoms.calc.results["hessian_mode_used"]` (next to the `HessianResult` object in
`results["hessian_native"]`).

The environment variables `GFN2_ANALYTIC_HESSIAN` and `GFN2_NON_GAMMA_FD_HESSIAN`
are **deprecated** (still honored this release): the former is now a no-op that
forces the already-default analytic mode, and the latter is superseded by
`hessian_mode="fd"`.

### Analytic third derivatives (experimental)

`calc.third_derivatives(...)` returns the analytic third energy derivative
`E^xyz = ∂³E/∂R_a∂R_b∂R_c` in **Hartree/bohr³** (multiply by
`gfn2_rs.THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3` for eV/Å³). It
is **EXPERIMENTAL**, like the rest of the NN/DC surface, and there is no ASE
wrapper — this is the native calculator only.

**Molecular only, by design.** Periodic (lattice-image / Ewald) third
derivatives are permanently out of scope, not deferred: passing a `cell`/`pbc`
that gives the system a lattice raises `ValueError`. The electronic block is
closed-shell and integer-occupation only, guarded the same way. Every guard
raises the identical message whatever `form` is.

`form` picks how the tensor comes back. All three go through the same
accumulation sink, so they agree to round-off where they overlap:

| `form` | returns | memory | use it for |
|---|---|---|---|
| `"dense"` (default) | `tensor_packed` (symmetric-packed) and `dense_tensor()` (plain `3N × 3N × 3N` nesting) | `3N³/6` doubles, `+3N³` if materialized; capped at `3N ≤ 150` | small systems, validation |
| `"block"` | `blocks`, one symmetric `3N × 3N` matrix `M[a][b] = E_abc` per coordinate in `coordinates` (default: **all**) | `k · 3N²`; never materializes `3N³`; no cap — but the default `k = 3N` holds the same `3N³` doubles the `"dense"` cap refuses, so pass `coordinates` on anything large | cubic force fields / anharmonic consumers |
| `"vec"` | `mode_contractions`, one symmetric `3N × 3N` matrix `M[a][b] = Σ_c E_abc v[c]` per vector in `vectors` (required) | `m · 3N²`; never materializes `3N³`; no cap | large systems, normal-mode anharmonicity |

```python
import numpy as np
from gfn2_rs import Gfn2NativeCalculator

calc = Gfn2NativeCalculator()
numbers = [8, 1, 1]
positions = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]

# dense: the whole tensor
dense = calc.third_derivatives(numbers, positions, form="dense")
e_xyz = dense.tensor_at(0, 1, 2)                    # Eh/bohr^3
t = np.array(dense.dense_tensor())                  # (3N, 3N, 3N), fully symmetric

# block: dH_ab / dR_c for chosen coordinates -- never materializes 3N^3
blocks = calc.third_derivatives(numbers, positions, form="block", coordinates=[0, 4, 7])
dh_dx0 = np.array(blocks.block(0))                  # symmetric (3N, 3N)
assert blocks.block_coordinates == [0, 4, 7]

# vec: contract against arbitrary modes -- the primary large-system API
ndim = 3 * len(numbers)
v = np.zeros(ndim); v[0] = 1.0
modes = calc.third_derivatives(numbers, positions, form="vec", vectors=[v.tolist()])
dh_dv = np.array(modes.mode_contractions[0])        # symmetric (3N, 3N)

assert np.allclose(t[:, :, 0], dh_dx0) and np.allclose(dh_dx0, dh_dv)
```

`ThirdDerivativeResult` also carries `ndim`, `form` (the string that was
produced), and the assembled-term energies `energy_hartree`,
`repulsion_energy_hartree`, `d4_energy_hartree`, `electronic_energy_hartree` —
a consistency check against the matching Hessian call, **not** the total GFN2
energy. Above the `"dense"` cap the `ValueError` names the actual byte cost of
both stores and points at `"block"` / `"vec"`.

The term flags mirror the Rust `ThirdDerivativeOptions`:
`include_classical`, `include_repulsion`, `include_d4` (the frozen-charge D4
geometry block), `include_electronic`, `include_fixed_density`,
`include_scc_gamma`, `include_response` (the 2n+1 CPHF cross terms),
`include_d4_response` (the D4 **charge** response) and `include_aes`. Several
impose a contract on the reference SCF that only the caller can guarantee, which
is why they default off; a combination that would produce a silently incomplete
tensor raises `ValueError` instead of returning quietly. **Nothing is staged:**
SCC, the D4 charge response (two-body pair *and* three-body ATM) and AES (frozen
and response) are all assembled.

### Molden wavefunction export

`export_molden` runs a single-point SCC for the given geometry and writes the
converged wavefunction as a Molden file — structure (`[Atoms] AU`, Bohr), the
STO-nG contracted-Gaussian AO basis (`[GTO]`, spherical d via `[5D]`) and the
molecular orbitals (`[MO]`: coefficients, orbital energies, occupations) — so
Multiwfn, Avogadro or Molden can read it. The method returns the path it wrote.

```python
calc.export_molden("water.molden", numbers, positions, unit="angstrom")

# ASE
atoms.calc.export_molden("water.molden")            # uses the attached atoms
atoms.calc.export_molden("other.molden", atoms=other_atoms)
```

The geometry keywords are the ones `calculate` takes (`numbers`, `positions`,
`cell`, `pbc`, `unit`, `wrap`); the ASE wrapper fills them from the `Atoms`
object.

Scope: **Gamma point only**. A calculator built with a non-`[1, 1, 1]` `kgrid`
raises `ValueError` (the Molden format has no place for Bloch phases), and so do
spin-polarized (`spin_polarized=True`) and experimental LC results, whose
alpha/beta *spatial* orbitals differ. Closed shell writes one `Spin= Alpha`
block with occupations up to 2.0; `uhf > 0` writes an `Alpha` and a `Beta` block
that share the spatial orbitals and carry the per-channel occupations. A
Gamma-point periodic result is written with a note in `[Title]`: the file
describes the home image only.

### Profiling

Enable the native profiler before running Python, then call `report_profile()`
after the calculation to print the same aggregated scope summary as the CLI:

```python
from gfn2_rs import profile_enabled, report_profile

print(profile_enabled())  # true when GFN2_PROFILE=1 was set before use
td_grad = calc.calculate_td_gradient(numbers, positions, unit="angstrom",
                                     state=1, n_states=1,
                                     spin_adaptation="multiplicity:1")
report_profile()
```

### Spin-polarized runs

Since v0.5.0 the spGFN2 spin constants `W_ll'` (Z = 1..86, all six shell pairs)
are bundled into the native extension as `data/param_spin_gfn2.txt`, so
`spin_polarized=True` is self-contained — no external file, no environment
setup:

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=1.0, uhf=1,
    spin_polarized=True,
)
```

`spin_param_path` is now an *override*. The resolution order matches the
GFN2-xTB parameter file: `spin_param_path=` wins, then the `GFN2_SPIN_PARAM`
environment variable, then the bundled table.

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=1.0, uhf=1,
    spin_polarized=True, spin_param_path="spin_params.txt",  # overrides the bundle
)
```

The constants are transcribed verbatim (already in Hartree; conversion factor
1.0) from `tblite`'s `src/tblite/data/spin.f90` at commit `6617517`
(LGPL-3.0-or-later). Method citation: H. Neugebauer, B. Bädorf, S. Ehlert,
A. Hansen, S. Grimme, *J. Comput. Chem.* **44**(27), 2120 (2023), DOI
10.1002/jcc.27185. Provenance: `THIRD_PARTY_NOTICES.md` section 3 and the
header of `data/param_spin_gfn2.txt`. The ASE `GFN2RSCalculator` takes the same
two kwargs and plumbs them through unchanged.

### Parameter vectors for refitting

Parameter vectors for external optimizers are plain Python lists (no PyTorch
dependency):

```python
from gfn2_rs import ParameterVector, default_param_path, parameter_targets_for_elements

targets = parameter_targets_for_elements(default_param_path(), [1, 8])
pv = ParameterVector(default_param_path(), targets)
values = pv.values()                 # -> torch.tensor(values) if desired
new = values.copy(); new[0] *= 1.01
pv.with_values(new).write_param_file("param_refit.txt")
```

## Lanthanides: the Ln-xTB overlay (`ln_xtb`)

`ln_xtb=True` with `ln_xtb_param="param_lnxtb.txt"` (CLI `--ln-xtb-param FILE`)
replaces the La-Lu (Z=57-71) element blocks of the loaded parameter set with the
re-optimized Ln-xTB blocks of Y.-Y. Zhang, *J. Comput. Chem.* **47**(4), e70321
(2026), DOI 10.1002/jcc.70321 (SI Part H, Tables S60-S62).

**The parameters are not distributed with this project.** Build the file from
your own copy of the article's Supporting Information:

```bash
python scripts/extract_lnxtb_params.py --si jcc70321-sup-0002-datas2.pdf -o param_lnxtb.txt
```

Then pass `ln_xtb_param=` (or set `GFN2_LNXTB_PARAM` and pass only
`ln_xtb=True`). Without one of those the call raises rather than quietly using
plain GFN2 lanthanides. The reason for not shipping the values is in
`THIRD_PARTY_NOTICES.md` section 2, assessed in full in
[`lnxtb_licensing.md`](lnxtb_licensing.md). **Cite that paper if you use the
overlay.** The same keywords work on the ASE calculator.

The 4f electrons are **f-in-core**. The SI reference protocol sets `uhf` to the
Ln(III) 4f unpaired-electron count, parity-floored for even-electron systems:

| Ln | `uhf` |
|---|---|
| La, Ce, Yb, Lu | 0 |
| Pr, Nd, Er, Tm | 2 |
| Pm, Sm, Dy, Ho | 4 |
| Eu, Gd, Tb | 6 |

```python
# NdF3 with the reference protocol: Nd -> uhf=2
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=2, ln_xtb=True,
)

# [Nd(H2O)9]3+ -- the aqua cations are validated at charge=+3
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=3.0, uhf=2, ln_xtb=True,
)
```

With those settings this implementation reproduces the SI's embedded xtb
6.7.1pre total energies to 1e-7..1e-9 Eh across LnF3/LnCl3/LnBr3 and the
[Ln(H2O)8/9]3+ cations, and LnF3 geometry relaxations recover the SI bond
lengths to within 0.003 bohr. The aqua cations agree to ~2e-4 Eh, a tolerance
set by the reference side's own convergence.

**The +3 aqua cations need help converging.** With default SCF settings they do
not reach self-consistency (verified: `Nd_water.xyz` at `charge=3.0, uhf=2` is
still unconverged after 2000 iterations). Reaching them needs a convergence
ladder at a tight charge tolerance (5e-8) with `max_scf=600`, seeding the SCC
from EEQ charges. Raise `max_scf` and `scf_tol` accordingly, and
always check `result.converged` before using a +3 lanthanide number. The neutral
trihalides converge normally.

**Mulliken charges.** At `uhf > 0` the Ln Mulliken charge is legitimately
*negative* for the mid-series elements, because the unpaired "4f" electrons are
represented in the 5d/6s/6p valence. Do not read these charges as oxidation
states.

**Known instability (Pr and Sm halides).** For the Pr and Sm halides the SCC
equations of the Ln-xTB parameter blocks possess an additional self-consistent
solution far below the SI-reported one — up to ~17 Eh lower for PrBr3/SmBr3,
with strongly inverted charges. xtb's loosely converged damped Broyden stays
near the metastable SI solution, while tightly converging or energy-seeking
solvers descend to the lower fixed point. This was verified with every
accelerator in this crate and with a 5000-iteration mixing-0.01 anneal from the
EEQ guess. The other 13 lanthanides validate at 1e-7..1e-9 Eh with identical
machinery, so this is a property of the Pr/Sm parameter blocks rather than of
the solver. **Treat Pr and Sm Ln-xTB results with caution.**

## Experimental corrections (non-periodic, opt-in)

Opt-in add-ons on top of GFN2. They keep the GFN2 baseline fixed and contribute
nothing when disabled; all are **non-periodic only**.

### Calibrated preset (`experimental_corrections`)

`experimental_corrections=True` applies the whole calibrated stack as **one switch** —
EEQ-BC D4 + LC range-separated exchange + d-only OFX + the 4th-order charge term — at the
values fitted to all 41 MOR41 reactions (energy + gradient, randomized cross-validation)
at T = 300 K:

| knob | preset value |
|---|---|
| `d4_eeqbc` | `True` |
| `experimental_lc` / `lc_omega` / `lc_exx_sr` / `lc_exx_lr` | `True` / `0.05` / `0.0` / `1.0576` |
| `lc_one_center_d` | `"d-only"` |
| `fourth_order_coefficient` (C) | `0.6499` |

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    experimental_corrections=True,   # the whole calibrated stack, one switch
)
```

The same keyword works on the ASE calculator
(`GFN2RSCalculator(experimental_corrections=True)`), and the CLI exposes it as
`--experimental-corrections`. It **overrides** the individual experimental keywords below;
leave it `False` (default) to tune them by hand. Against plain GFN2 on MOR41 it converges
more species and reduces the over-binding bias, while reaction-energy scatter is
essentially unchanged (GFN2-xTB targets geometries, not absolute thermochemistry). A
uniform `omega` is used deliberately: element-dependent long-range damping on heavy metals
was evaluated and rejected (it trades a small heavy-metal force gain for a large
reaction-energy penalty). The individual knobs it bundles are documented below.

### EEQ-BC charges for D4 dispersion (`d4_eeqbc`)

Use the SCF-independent bond-capacitor electronegativity-equilibration charges
(EEQ-BC; Froitzheim, Müller, Hansen, Grimme, *J. Chem. Phys.* **162**, 214109
(2025)) as the D4 dispersion charge source instead of the SCF Mulliken charges.
Energy and analytic forces are supported (validated against finite difference);
the analytic Hessian is pending, so `calculate_hessian` falls back to
`hessian_mode="fd"` on this path.

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    enable_d4=True, d4_eeqbc=True,   # EEQ-BC D4 charges (non-periodic only)
)
result = calc.calculate(numbers, positions, unit="angstrom", compute_gradient=True)
```

The same keyword works on the ASE calculator: `GFN2RSCalculator(d4_eeqbc=True)`.

### Onsite Fock exchange (OFX) and range-separated exchange (LC)

Experimental and omega-fixed. `lc_one_center_d="orbital-only"` enables the
omega-independent onsite Fock-exchange correction (s/p/d + cross shells, acting on
the dual density fluctuation). `experimental_lc=True` enables the LC-omega-xTB
style range-separated exchange, controlled by `lc_omega`, `lc_exx_sr`,
`lc_exx_lr`, and `lc_exchange_full`. Both support energy and analytic gradient,
and finite electronic temperature (Mermin free energy, since v0.4.0); the Hessian
falls back to `hessian_mode="fd"`. Periodic input with these enabled is rejected.

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    lc_one_center_d="orbital-only",          # OFX
    experimental_lc=True, lc_omega=0.3, lc_exx_lr=1.0,  # LC range-separated exchange
)
```

### Parameter-free 4th-order charge term (`fourth_order_coefficient`)

Adds an on-site *quartic* charge penalty `E4 = (1/4) gamma4 q^4` to the SCC,
extending the GFN2 2nd-order hardness (`eta`) and 3rd-order (`kappa`) on-site
terms. The per-shell coefficient is fixed parameter-free by dimensional analysis
as the unique `[Eh/e^4]` combination `gamma4 = C * kappa^2 / eta`. The
self-consistent potential `dE4/dq = gamma4 q^3` enters the Fock and the analytic
gradient consistently. `fourth_order_coefficient=0.0` (default) is exactly
standard GFN2; this term is **not** restricted to non-periodic systems.

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=0.0, uhf=0,
    fourth_order_coefficient=5.0,   # experimental quartic; 0.0 = standard GFN2
)
```

The same keyword works on the ASE calculator
(`GFN2RSCalculator(fourth_order_coefficient=5.0)`). It is a process-global knob,
so the `GFN2_FOURTH_ORDER_C` environment variable overrides it when set.

## Divide-and-conquer SCC (experimental)

`dc=True` runs the SCC density through the divide-and-conquer path (`src/dc.rs`).
Only the eigen-solve and density build of each iteration are partitioned: H, S,
the isotropic/third-order SCC kernels, AES, D4 and the Ewald long-range
electrostatics stay **exact and full-system** every iteration, so the
approximation is confined to the one-particle density matrix.

| keyword | default | meaning |
|---|---|---|
| `dc` | `False` | enable the DC density path |
| `dc_buffer_radius` | `12.0` | buffer radius in bohr around each core |
| `dc_core_atoms` | `64` | target atoms per spatial-box core |
| `dc_fragments` | `None` | explicit cores, **1-based** atom indices, one list per fragment |

```python
from gfn2_rs import Gfn2NativeCalculator, default_param_path

calc = Gfn2NativeCalculator(
    param_path=default_param_path(),
    dc=True,
    dc_core_atoms=24,
    dc_buffer_radius=8.0,      # bohr
    electronic_temperature=300.0,   # must be > 0 for DC
)

# Explicit cores instead of recursive spatial bisection (1-based here, unlike
# the 0-based Rust `DcPartitionScheme::Fragments`):
calc = Gfn2NativeCalculator(param_path=default_param_path(), dc=True,
                            dc_fragments=[[1, 2, 3], [4, 5, 6]])
```

`dc_fragments` and a non-default `dc_core_atoms` describe incompatible
partitions, so passing both raises rather than letting one silently win. DC is
**closed-shell only** (molecular, Gamma-periodic and k-point meshes — a mesh
runs the per-k DC step with one global Fermi level) and needs
`electronic_temperature > 0`; LC / OFX, spin polarization and open-shell
references are refused with explicit errors. Gradients and the stress/virial
are fixed-partition analytic (see `docs/rust-api.md`).

The same four keywords work on the ASE calculator, e.g.
`GFN2RSCalculator(dc=True, dc_core_atoms=24, dc_buffer_radius=8.0)`.

Measured scaling and accuracy along a water-cluster size series — including the
honest answer to "is this linear scaling?" — are in
[`docs/measurements.md`](measurements.md).

## NN-xTB (experimental)

`nn_single_point` runs a molecular single point through a trained neural-network
overlay on the GFN2 parameters. The `nn_train` binary writes the `.gfn2nn` model
files; `nn_eval` and the `gfn2_rs --nn-weights FILE` CLI flag consume the same
format.

### Getting a model without a checkout

Every entry point takes a filesystem path, resolved against the working
directory — which is why `models/nnxtb-...gfn2nn` works from a checkout or an
unpacked release archive and not from a `pip install`. Since 0.6.1 the wheel
carries the current model inside the package:

```python
import gfn2_rs

gfn2_rs.bundled_model_path()   # absolute path; raises FileNotFoundError if the
                               # installation was built without its package data
gfn2_rs.BUNDLED_MODEL_NAME     # e.g. "nnxtb-v0.6.1-provisional.gfn2nn"
```

It is the same file as `models/<name>` in the source tree, byte for byte, and
it is what to pass to `nn_weights_path=` / `nn_weights=` below. `models/README.md`
records what it was trained on and how it scores; it is **provisional**, and the
non-covalent and conformer families are still worse than plain GFN2.

```python
from gfn2_rs import bundled_model_path, nn_single_point

out = nn_single_point(
    numbers=[8, 1, 1],
    positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
    nn_weights_path=bundled_model_path(),
    charge=0.0, unpaired_electrons=None, unit="angstrom",
    compute_gradient=True,
    nn_fallback=True,
)
out["energy"]            # NN-xTB total energy, Hartree
out["baseline_energy"]   # plain GFN2 total energy, Hartree
out["atomic_charges"]    # list, one Mulliken charge per atom
out["gradient"]          # N x 3 list, Eh/bohr (only with compute_gradient=True)
out["used_fallback"]     # bool: True => "energy" IS plain GFN2 (see below)
out["fallback_reason"]   # str, empty unless used_fallback
out["head_saturation"]   # float, max |head output| / clamp bound
```

### `NnCalculator`: the analytic Hessian and the Molden export

`nn_single_point` reparses the `.gfn2nn` on every call. `NnCalculator` holds it
open, and carries the two things the free function does not:

```python
from gfn2_rs import NnCalculator, bundled_model_path

nn = NnCalculator(bundled_model_path(), param_path=None, nn_fallback=True)

h = nn.hessian(numbers=[8, 1, 1], positions=[...], charge=0.0, unit="angstrom")
h.hessian_hartree_per_bohr2   # 3N x 3N list of lists
h.hessian_ev_per_angstrom2    # the same matrix in ASE units
h.dimension                   # 3N
h.energy_hartree              # the evaluation it was differentiated about
h.used_fallback               # bool; True => this IS the plain-GFN2 Hessian
h.fallback_reason
h.head_saturation
h.source                      # "exact-nn-pes-analytic-cphf-plus-parameter-response"

nn.export_molden("out.molden", numbers=[8, 1, 1], positions=[...])
```

The Hessian is **fully analytic** — the fixed-parameter CPHF Hessian at the
overlaid parameters plus the parameter-response blocks, the object the
trainer's frequency loss runs on, verified against the semi-numerical route to
9.757e-9 on a scale of 4.055e-3. There is no finite-difference or
semi-numerical NN route, so there is no `hessian_mode` here. The reference SCC
is tightened for the call exactly as the CLI tightens it, because a loosely
converged reference puts its own error into the second derivatives.

The Molden export writes the OVERLAID single point: the learned `shell.exp`
shift is in the basis, so the file belongs to the NN energy rather than to
plain GFN2. Closed shell only — `unpaired_electrons > 0` is refused by name.

**Not here: TDA and the TD gradient.** That is a library-level gap and not a
missing binding — `gfn2_rs --nn-weights --td-gfn2` refuses too, because no
excited-state solver in this project has been validated against a learned
parameter shift.

### The same three through ASE

```python
import gfn2_rs

atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
atoms.get_potential_energy()            # NN-xTB energy
atoms.get_forces()                      # exact gradient of the learned surface
result = atoms.calc.get_hessian()       # the analytic NN Hessian
atoms.calc.export_molden("out.molden")  # the overlaid wavefunction
atoms.calc.results["nn_hessian_source"]
```

`get_hessian` refuses the keywords that would select a strategy the NN route
does not have (`hessian_mode="fd"`, `relaxed=False`, the `include_*` toggles,
`cphf_*`, `hessian_fd_step`) rather than accepting and ignoring them.
`get_tda`, `get_td_gradient` and `get_orbital_energies` raise while
`nn_weights` is set.

### Out-of-domain fallback

`nn_fallback=True` (the default) arms a guard that REJECTS the learned
parameter correction and reports plain GFN2 when the network looks out of its
trained domain. It triggers on head saturation at or above 0.9 of the clamp
bound, on an overlay the physical parameter floors reject, and on an SCC that
converges only without the shift. When it fires, `used_fallback` is `True`,
`fallback_reason` names the trigger, and `energy`/`gradient` equal
`baseline_energy` and the plain GFN2 gradient bit for bit.

**These are proxies for out-of-domain input, not a guarantee that plain GFN2 is
more accurate for that geometry** — they detect that the network is
extrapolating, not which method has the smaller error. Pass
`nn_fallback=False` for the strict behaviour, where a saturated head raises
instead.

### Parameter distillation

There is no Python entry point for distillation; it is a `gfn2-nn-eval`
(= `nn_eval`) command, because it aggregates over a whole dataset rather than a
single geometry:

```
gfn2-nn-eval --weights model.gfn2nn --dataset my_dataset \
             --distill-params distilled.txt --distill-stat median \
             --report distill_report.md --trained-on s22,w411,mor41
```

It collapses the trained model's per-atom `Delta-p(environment)` into ONE static
GFN2 parameter file (`distilled.txt`) that any GFN2 code reads with no network
at evaluation time — including this package, via `param_path="distilled.txt"`
or the `GFN2_XTB_PARAM` environment variable. The companion
`distilled.stats.tsv` lists the per-key spread the projection discards, and
`--report` writes a three-way markdown comparison of plain GFN2, the NN model
and the distilled file. See `docs/rust-api.md` for the full description,
including the two learnable keys (`atom.en`, `shell.third`) that have no column
in the parameter-file format and are therefore reported as `DROPPED` rather
than distilled.

Scope is deliberately narrow: **molecular single-point energy and gradient
only**. There is no `cell`/`pbc` argument — periodic input is not supported — and
the function is not wired into `Gfn2NativeCalculator` or the ASE calculator.
`param_path` selects the GFN2 parameter file the overlay shifts (and hence the
`baseline_energy` reference); omitted, it resolves via `GFN2_XTB_PARAM` and then
the bundled file.

Three NN-xTB capabilities added in v0.5.0 exist in the **Rust library only** and
have no Python surface:

| capability | Rust entry point |
|---|---|
| periodic evaluation and periodic forces | `NnCalculator::{evaluate, gradient}` with a lattice |
| excited-state (TD-GFN2) gradient on the NN PES | `NnCalculator::tda_gradient` |
| NN Hessian (FD of the exact analytic NN gradient) | `NnCalculator::hessian_fd_of_exact_gradient` |

### From ASE (`nn_weights`)

`GFN2RSCalculator(nn_weights="model.gfn2nn")` puts the learned surface behind
the ordinary ASE properties, so an optimizer or an MD run needs no other change:

```python
from ase.optimize import LBFGS
from gfn2_rs.ase import GFN2RSCalculator

atoms.calc = GFN2RSCalculator(nn_weights="model.gfn2nn", nn_fallback=True)
LBFGS(atoms).run(fmax=0.02)          # energies and forces both from NN-xTB

atoms.calc.results["nn_used_fallback"]     # bool
atoms.calc.results["nn_fallback_reason"]   # str, empty unless it fired
atoms.calc.results["nn_baseline_energy"]   # plain GFN2, eV
atoms.calc.results["nn_head_saturation"]   # fraction of the clamp bound
```

The forces are **exact for the learned surface**: the correction's own
dependence on the geometry is differentiated rather than frozen, so the energy
and the forces belong to the same potential-energy surface and a geometry
optimization converges to a real stationary point of it.

Scope, and what happens outside it — the calculator raises rather than quietly
returning plain-GFN2 numbers under an NN-xTB calculator:

| Request | Behaviour with `nn_weights` set |
| --- | --- |
| `get_potential_energy`, `get_forces`, `charges` | NN-xTB |
| periodic `Atoms`, or `stress` | `NotImplementedError` — molecular only here (the Rust API does support periodic NN energies and forces) |
| `spin_polarized`, `dc`, `experimental_corrections` | `NotImplementedError` — not part of the learned surface |
| `get_tda`, `get_td_gradient`, `get_hessian`, `export_molden` | `NotImplementedError` — these run through the plain-GFN2 native calculator, which never sees the overlay; the Rust API implements the NN-xTB Hessian and TD gradients |

That last row is deliberate. Those four go through `Gfn2NativeCalculator`, which
has no knowledge of the overlay, so allowing them would pair NN-xTB energies
with GFN2 derivatives — a silent inconsistency that is much harder to notice
than an error.

See [`rust-api.md`](rust-api.md#nn-xtb-experimental) and
[`nn-xtb.md`](nn-xtb.md).

## ASE: `GFN2RSCalculator`

One calculator class. ASE-standard properties are `energy`, `forces`, `stress`,
`charges`; TD-GFN2 and Hessian are explicit methods. Units are ASE-standard:
Angstrom, eV, eV/A, eV/A^3.

GFN2 runs at a finite electronic temperature by default
(`electronic_temperature=300` K), and the **GFN2-xTB total energy is by
definition the Mermin finite-temperature energy** the SCF minimises — the
Fermi-smearing term is part of the method (this is the number xtb prints as
"TOTAL ENERGY"), not a thermodynamic `G = H - TS` correction:

- `results["energy"]`, what `atoms.get_potential_energy()` returns, is that
  GFN2-xTB energy.
- `results["free_energy"]` is the identical number (it is already the
  force-consistent variational quantity ASE means by "free energy").
- The informational 0 K extrapolation `E0 = (F + U)/2` is kept in
  `results["energy_extrapolated_0k"]`; it is NOT the GFN2-xTB energy.

(v0.4.x briefly split `energy`/`free_energy`; v0.5.0 unifies them again on the
GFN2-xTB energy.)

```python
from ase import Atoms
from ase.optimize import LBFGS
from gfn2_rs.ase import GFN2RSCalculator

atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
atoms.calc = GFN2RSCalculator(charge=0.0, uhf=0, max_scf=250,
                              scf_tol=1.0e-7, reuse_scf_guess=True)

opt = LBFGS(atoms, logfile="ase_water.log")
opt.run(fmax=0.05)
print(atoms.get_potential_energy(), atoms.get_forces())
print(atoms.calc.results["native_energy_terms_hartree"])

tda = atoms.calc.get_tda(n_states=1, spin_adaptation="multiplicity:1")
td_gradient = atoms.calc.get_td_gradient(state=1, spin_adaptation="multiplicity:1")
hessian = atoms.calc.get_hessian(relaxed=True).hessian_ev_per_angstrom2
atoms.calc.export_molden("h2.molden")     # Molden wavefunction, Gamma point
```

Periodic ASE example:

```python
atoms.set_cell([16.0, 16.0, 16.0]); atoms.set_pbc(True)
atoms.calc = GFN2RSCalculator(charge=0.0, uhf=0, kgrid=[2, 1, 1],
                              kshift=True, d4_atm_workers=8)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

`GFN2RSCalculator` accepts the full default-parameter set (charge/uhf/spin,
SCF/DIIS/mixing/level-shift controls, `scf_accelerator`, all cutoffs, Ewald
controls, `kgrid`, `kshift`, `kpoint_trs`, `charged_pbc`,
`electronic_temperature`, `ln_xtb`, `reuse_scf_guess`, etc.); unset values fall
back to the native defaults.
