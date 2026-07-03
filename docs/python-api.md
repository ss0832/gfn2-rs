# Python / ASE API

Build the extension (Python 3.9–3.14):

```bash
python -m pip install maturin "ase>=3.22" "numpy>=1.22"
maturin develop --release --features python
```

For a Python newer than PyO3's support window, set
`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` before `cargo`/`maturin`.
`default_param_path()` returns `$GFN2_XTB_PARAM`, or pass `param_path=...`.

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
    max_scf=200, scf_tol=1.0e-8,
    enable_d4=True, enable_d4_atm=True, enable_aes=True,
)
result = calc.calculate(numbers, positions, unit="angstrom", compute_gradient=True)
print(result.energy_ev)
print(dict(result.energy_terms_hartree()))
print(result.forces_ev_per_angstrom)
print(result.charges)
```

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

The relaxed Hessian is **semi-numerical**: the classical / non-electronic-structure
block (nuclear repulsion + D4 dispersion) is the exact analytic Hessian, while
everything that involves the SCC/electronic structure (H0, Pulay, isotropic SCC,
AES, and the full density/charge relaxation) is the central finite difference of
the validated analytic gradient (exact to ~1e-7; the displacement gradients run
in parallel). The closed-form analytic CPHF response for that block has an
irreducible ~9e-5 Eh/bohr² structural residual (verified *not* to be convergence
noise), so the gradient-FD route is the default; set the environment variable
`GFN2_ANALYTIC_HESSIAN=1` to force the fast closed-form response instead.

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

Open-shell spin-polarized runs require an external spin-parameter file
(`spin_param_path`); these constants are not bundled and not inferred from
`param_gfn2-xtb.txt`:

```python
calc = Gfn2NativeCalculator(
    param_path=default_param_path(), charge=1.0, uhf=1,
    spin_polarized=True, spin_param_path="spin_params.txt",
)
```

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
the analytic Hessian is pending.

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
is semi-numerical. Periodic input with these enabled is rejected.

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

## ASE: `GFN2RSCalculator`

One calculator class. ASE-standard properties are `energy`, `forces`, `stress`,
`charges`; TD-GFN2 and Hessian are explicit methods. Units are ASE-standard:
Angstrom, eV, eV/A, eV/A^3.

```python
from ase import Atoms
from ase.optimize import LBFGS
from gfn2_rs.ase import GFN2RSCalculator

atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
atoms.calc = GFN2RSCalculator(charge=0.0, uhf=0, max_scf=200,
                              scf_tol=1.0e-8, reuse_scf_guess=True)

opt = LBFGS(atoms, logfile="ase_water.log")
opt.run(fmax=0.05)
print(atoms.get_potential_energy(), atoms.get_forces())
print(atoms.calc.results["native_energy_terms_hartree"])

tda = atoms.calc.get_tda(n_states=1, spin_adaptation="multiplicity:1")
td_gradient = atoms.calc.get_td_gradient(state=1, spin_adaptation="multiplicity:1")
hessian = atoms.calc.get_hessian(relaxed=True)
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
SCF/DIIS/mixing/level-shift controls, all cutoffs, Ewald controls, `kgrid`,
`kshift`, `charged_pbc`, `electronic_temperature`, `reuse_scf_guess`, etc.);
unset values fall back to the native defaults.
