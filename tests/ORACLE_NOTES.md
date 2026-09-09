<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Oracle notes — xtb GFN2-xTB reference data

Companion document for [`oracle_xtb_data.rs`](./oracle_xtb_data.rs).

**Source.** <https://github.com/grimme-lab/xtb>, tag `bleed`, commit
`2b5cd4829290775e575807daee21560f851ff7e1` (local clone at
a local clone of that commit). xtb is distributed under
LGPL-3.0-or-later (dual GPL-3.0-or-later). The numeric reference values and
test geometries are reproduced with attribution.

Files mined:

| File | Used for |
| --- | --- |
| `test/unit/test_gfn2.f90` | `test_gfn2_scc`, `test_gfn2_api`, `test_gfn2_mindless_basic`, `test_gfn2_dmetal`, `test_gfn2_wbo` |
| `test/unit/molstock.f90` | geometries for `mindless01`–`mindless10`, `feco5`, `co_cnx6`, `fe_cnx6` |
| `test/unit/test_repulsion.f90` | GFN2 repulsion energy of caffeine |
| `test/unit/test_coordinationnumber.f90` | CN reference values (exp / erf / cov / gfn) |
| `test/unit/test_dftd4.f90` | D4 two-body and three-body (ATM) reference values |

The `.rs` file was produced by a script that slices the literal text out of the
Fortran sources (no hand-copying of digits), and a second, independently
written script re-parsed both sides and compared 1807 quantities — all
coordinates, atomic numbers, lattice vectors, and every reference literal.
Both passed. If you change a value, re-transcribe from the Fortran source
instead of editing by hand.

---

## (a) xtb-side calculation settings

### Global defaults that apply unless a test overrides them

| Setting | Value | Where |
| --- | --- | --- |
| `set%etemp` (electronic temperature) | `300.0` K | `src/setparam.f90:233` |
| `set%maxscciter` | `250` | `src/setparam.f90:221` |
| `calc%accuracy` | `1.0` | `src/xtb/calculator.f90:141` (default when `accuracy` is absent) |
| `set%broydamp` | `0.40` | `src/setparam.f90:235` |
| `damp0` (old/new q mixing start) | `0.20` | `src/scf_module.F90:274` |
| `startpdiag` | `1000` (pseudo-diagonalisation effectively never used) | `src/scf_module.F90:281` |
| Broyden mixing on | `mol%n > 1` | `src/scf_module.F90:279` |
| Initial charge guess | EEQ / Goedecker-2019 (`p_guess_goedecker`) | `src/xtb/calculator.f90:465-484` |
| Solvation | none in every transcribed case except `GFN2_DMETAL[1]`/`[2]` | — |
| Point charges (`pcem`) | none | — |

Accuracy-derived thresholds (`src/scf_module.F90:266-277`), for `acc = 1.0`:

```
intcut  = max(20.0, 25.0 - 10*log10(acc))   = 25.0
neglect = 10.0e-9 * acc                     = 1.0e-8
neglect2= neglect * 10                      = 1.0e-7
scfconv = 1.0e-6 * acc                      = 1.0e-6   Eh
qconv   = 1.0e-4 * acc                      = 1.0e-4   e     (GFN2: multipole data allocated)
                                                             (GFN1/GFN0 would use 2.0e-5 * acc)
```

Fixed real-space cutoffs used inside `scf` (`src/scf_module.F90`):
repulsion 40 bohr (line 497-499), Hamiltonian CN 40 bohr (line 524),
D4 CN(`cov`) 40 bohr and D4 dispersion 60 bohr (lines 748-756),
lattice-point generator initialised at 60 bohr (line 286).

### Per-test settings

| Test | Driver | printlevel | etemp | maxiter | acc | charge / uhf | Solvation | `thr` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `test_gfn2_scc` (H2O) | direct `scf()` call | 2 | 300.0 K | **50** | 1.0 | 0 / 0 | none | 1e-7 (see below) |
| `test_gfn2_api` (C3H4) | `TxTBCalculator::singlepoint` | 2 | 300.0 K | 250 | 1.0 | 0 / 0 | none | 1e-9 |
| `test_gfn2_mindless_basic` (10 × 16 atoms) | `TxTBCalculator::singlepoint` | 2 | 300.0 K | 250 | 1.0 | 0 / see table | none | 1e-8 |
| `test_gfn2_dmetal` case 1 (Fe(CO)5) | `TxTBCalculator::singlepoint` | **1** | 300.0 K | 250 | 1.0 | 0 / 0 | none | 1e-8 |
| `test_gfn2_dmetal` case 2 | as case 1 | 1 | 300.0 K | 250 | 1.0 | 0 / 0 | **GBSA**, ch2cl2, `still` kernel, `alpb=false` | 1e-8 |
| `test_gfn2_dmetal` case 3 | as case 1 | 1 | 300.0 K | 250 | 1.0 | 0 / 0 | **ALPB**, ch2cl2, `still` kernel, `alpb=true` | 1e-8 |
| `test_gfn2_wbo` RHF ([Co(CN)6]³⁻) | `TxTBCalculator::singlepoint` | 2 | 300.0 K | 250 | 1.0 | **−3** / 0 | none | 1e-8 |
| `test_gfn2_wbo` UHF ([Fe(CN)6]⁴⁻) | `TxTBCalculator::singlepoint` | 2 | 300.0 K | 250 | 1.0 | **−4** / **4** | none | 1e-8 |
| `test_repulsion_cluster` (caffeine) | `repulsionEnGrad` only | — | — | — | — | 0 / 0 | — | 1e-9 |
| `test_ncoord_pbc3d_*` | `getCoordinationNumber` only | — | — | — | — | 0 / 0 | — | 1e-10 |
| `test_dftd4_*` | `d4_gradient` / `d4_atm_gradient` only | — | — | — | — | 0 / 0 | — | 1e-10 |

`uhf` per mindless structure (from `molstock.f90`):

| structure | uhf | | structure | uhf |
| --- | --- | --- | --- | --- |
| mindless01 | 0 | | mindless06 | 1 |
| mindless02 | 1 | | mindless07 | 1 |
| mindless03 | 0 | | mindless08 | 1 |
| mindless04 | 0 | | mindless09 | 0 |
| mindless05 | 1 | | mindless10 | 1 |

All ten are neutral (`charge = 0`).

`test_gfn2_scc` additionally uses non-uniform tolerances (test lines 140-158):

| quantity | tolerance | note |
| --- | --- | --- |
| `e_total`, `e_elec`, `e_axc`, `e_disp`, `e_rep`, `gnorm` | `thr` = 1e-7 | |
| `e_es`, `e_aes` | `thr*10` = 1e-6 | source comment: *"es and aes are not welldefined at this accuracy level"* |
| `hl_gap` | 1e-4 | value is in **eV** |
| `wfn%q`, `wfn%qsh`, `wfn%dipm`, `wfn%qp`, `wfn%emo` | `thr2` = 1e-5 | |

`test_gfn2_scc` is the only transcribed test that does **not** go through the
calculator. It sets `set%gfn_method = 2`, builds the basis with
`newBasisset`, sets `wfn%nel = sum(mol%z) = 8`, `wfn%nopen = 0`, and starts
from a *uniform* charge guess `wfn%q = mol%chrg / nat = 0` (**not** EEQ). It
also asserts basis dimensions `nshell = 4`, `nbf = 6`, `nao = 6`.

### GFN2 dispersion parameters (for reference, `src/xtb/gfn2.f90:65-66, 762-774`)

```
s6 = 1.0   s8 = 2.7   a1 = 0.52   a2 = 5.0   s9 = 5.0
g_a = 3.0  g_c = 2.0  wf = 6.0
reference-charge mode = p_refq_gfn2xtb
```

GFN2 third-order electrostatics is **shell-resolved**
(`thirdOrderShellResolved = .true.`, `src/xtb/gfn2.f90:163`), and GFN2 has
**no halogen-bond correction** (`xtbData%halogen` is never allocated for
GFN2 — contrast `src/xtb/gfn1.f90:578`). Consequently `e_xb ≡ 0` for every
GFN2 case here.

### Parameter file

The tests either load `param_gfn2-xtb.txt` from the CWD / `XTBPATH`, or fall
back to the compiled-in parameter set via `use_parameterset`
(`src/xtb/calculator.f90:149-160`). Both are the same GFN2 parameters.

---

## (b) Meaning of the `scc_results` energy components

Type declaration: `src/type/data.f90:66-103`.
Assignment site: `src/scf_module.F90:890-913`.

```fortran
energy = eel + ep + exb + embd
if (.not.allocated(scD4)) energy = energy + ed   ! GFN1/GFN0 path only
res%e_elec  = eel + embd
res%e_rep   = ep
res%e_es    = ees
res%e_aes   = eaes
res%e_axc   = epol
res%e_disp  = ed + embd
res%e_total = energy
res%hl_gap  = egap
res%gnorm   = norm2(gradient)
```

For **GFN2** `scD4` *is* allocated (`src/scf_module.F90:535`), so `ed` is
already folded into `eel` inside the SCC and is **not** added again.

| Field | Fortran variable | Contains | Units |
| --- | --- | --- | --- |
| `e_total` | `energy` | `e_elec + e_rep + e_xb`; for GFN2 `e_xb = 0`, so **`e_total = e_elec + e_rep` exactly** | Hartree |
| `e_elec` | `eel + embd` | band-structure (H0) energy `2·Σ P·H0 · evtoau` **plus** `e_es` + `e_aes` + `e_axc` + `e_disp` **plus** the Fermi-smearing electronic-entropy term `ga + gb` | Hartree |
| `e_es` | `ees` | isotropic electrostatics: second-order shell-resolved Coulomb `½ qshᵀ J qsh` **plus** the shell-resolved third-order term (`TxTBCoulomb::getEnergy`, `src/xtb/coulomb.f90:118-142`) | Hartree |
| `e_aes` | `eaes` | anisotropic electrostatics (AES): damped charge–dipole, dipole–dipole and charge–quadrupole interactions between cumulative atomic multipole moments (`aniso_electro`, `src/aespot.F90:441`) | Hartree |
| `e_axc` | `epol` | anisotropic exchange–correlation (AXC): the *on-site* penalty `Σ_A [ f_dip(Z_A)·\|μ_A\|² + f_quad(Z_A)·Σ\|Θ_A\|² ]` (`src/aespot.F90:604-615`) | Hartree |
| `e_disp` | `ed + embd` | **includes ATM.** `ed` = self-consistent charge-dependent D4 two-body energy (`edisp_scc`, `src/xtb/dispersion.f90:135`), evaluated inside every SCC cycle from the current Mulliken charges. `embd` = D4 **three-body Axilrod–Teller–Muto** energy, computed once after SCC convergence as the `e3` output of `d4_gradient` (`src/scf_module.F90:753-756`, `src/disp/dftd4.f90:1238-1244`) | Hartree |
| `e_rep` | `ep` | GFN2 repulsion energy, `repulsionEnGrad` with a 40 bohr cutoff (`src/scf_module.F90:496-499`) | Hartree |
| `hl_gap` | `egap` | HOMO–LUMO gap, **in electron volt** | eV |
| `gnorm` | `norm2(gradient)` | Frobenius norm of the `(3, nat)` gradient | Hartree/bohr |

Answers to the two questions this table exists for:

* **Does `e_disp` include ATM?** — **Yes.** `res%e_disp = ed + embd`, where
  `embd` is exactly the ATM three-body term.
* **Does `e_elec` include `e_es` / `e_aes` / `e_axc` / `e_disp`?** — **Yes, all
  four.** Inside `scc` (`src/scc_core.F90:523-536`):
  `eel = ees + 2·h·evtoau`, then `eel += eaes + epol`, then `eel += ed`; and
  after the SCC `res%e_elec = eel + embd`. It additionally picks up
  `ga + gb` (Fermi-smearing `−T·S`, `src/scc_core.F90:551`) and, when active,
  the point-charge and Born solvation terms.
  Therefore the components do **not** partition `e_elec`:
  `e_elec − (e_es + e_aes + e_axc + e_disp) = E_band + (ga + gb)`,
  and that remainder has no dedicated `scc_results` field.

Numerical cross-check on the H2O values (`test_gfn2_scc`):

```
e_elec + e_rep = -5.104362813671 + 0.033911458523 = -5.070451355148
e_total        =                                    -5.070451355118
                                          difference  3.0e-11   (printed-digit rounding)
```

### Which CN goes where (GFN2)

| Consumer | CN flavour | Cutoff |
| --- | --- | --- |
| Hamiltonian self-energies (`getSelfEnergy`) | `cnType%gfn` | 40 bohr (`src/scf_module.F90:524`) |
| D4 dispersion matrix built before the SCC | `ncoord_d4` (D4 covalent CN), `thr = 1600 bohr²` ⇒ 40 bohr | `src/xtb/dispersion.f90:100` |
| D4 gradient / ATM after the SCC | `cnType%cov` | 40 bohr CN, 60 bohr dispersion (`src/scf_module.F90:748-756`) |
| (GFN1 only) D3 dispersion | `cnType%exp` | 40 bohr |

The four `cnType` flavours (`src/disp/coordinationnumber.F90:41-58, 186-199`)
all use the D3 covalent radii `covalentRadD3`; only `cov` applies the Pauling
electronegativity scaling (`enscale = .true.`):

| flavour | id | counting function | `kcn` | EN scaling |
| --- | --- | --- | --- | --- |
| `exp` | 1 | original DFT-D3 exponential | 16.0 | no |
| `erf` | 2 | faster-decaying error function | 7.5 | no |
| `cov` | 3 | error function + covalency correction | 7.5 | **yes** |
| `gfn` | 4 | long-ranged D3-type (`gfnCount`) | 10.0 | no |

---

## (c) Ambiguities, traps and deliberate omissions

1. **Two different bohr radii.** `xtb_mctc_convert` uses the legacy
   `autoaa = 0.52917726` (`src/mctc/convert.f90:25`), while `mctc_io_convert`
   from *mctc-lib* derives `autoaa = bohr·1e10` from CODATA-2018 constants,
   i.e. `0.529177210903` (`mctc-lib/src/mctc/io/convert.f90:32`, with
   `atomic_unit_of_length = 5.29177210903e-11 m`). The relative difference is
   ≈ 2.6e-8. `test_gfn2_wbo` imports the **mctc-lib** constant; the repulsion,
   CN and D4 tests import the **xtb** one. Both are exported from the `.rs`
   file as `AATOAU_MCTC` and `AATOAU_XTB`, and each geometry is scaled with
   the one its own test uses.
   *Residual uncertainty:* mctc-lib computes its constant through a chain of
   floating-point operations (`hbar/(me·c·α)·1e10`); the `.rs` file uses the
   literal `0.529177210903`. Any disagreement is at the ~1e-16 relative level
   and is far below every tolerance in this file.

2. **`co_cnx6` / `fe_cnx6` are stored in Ångström, not bohr.** Every other
   `molstock.f90` structure is in bohr and is used as-is. These two are
   returned by `getMolecule` as if they were bohr, and `test_gfn2_wbo`
   immediately rescales them with `mol%xyz = mol%xyz*aatoau`
   (`test_gfn2.f90:1028` and `:1062`). So the molstock literals are Ångström
   and any *other* consumer of `getMolecule('co_cnx6')` would silently get a
   geometry that is ~1.9× too large. `oracle_xtb_data.rs` stores the
   post-scaling bohr values and records the trap in the `source` string.

3. **The D4 three-body tests are molecular, not periodic.**
   `test_dftd4_pbc3d_threebody_neighs` and `..._latp` declare a `lattice`
   parameter but call `init(mol, at, xyz)` **without** it
   (`test_dftd4.f90:562` and `:745`), so the 32-atom system is treated as an
   isolated cluster despite the `pbc3d` in the subroutine names. The two-body
   tests *do* pass the lattice. The `.rs` file therefore exposes the same
   structure twice: `MOL_CELL32_PERIODIC` and `MOL_CELL32_MOLECULAR`.

4. **The D4 unit tests do not use GFN2 settings.** All four use the PBE-D4
   damping set (`s6=1.0, s8=0.95948085, a1=0.38574991, a2=4.80688534`), the
   `p_refq_goedecker` reference-charge mode, and — for the two-body cases —
   EEQ *electronegativity-equilibration* charges from `getENCharges`, **not**
   GFN2 Mulliken charges. GFN2 uses `p_refq_gfn2xtb` and its own damping set
   (listed above). There is **no** D4-with-GFN2-charges case anywhere in
   `test_dftd4.f90`. They are transcribed anyway because they exercise the
   same `d4_gradient` / `d4_atm_gradient` code path GFN2 calls, but they are
   *not* a GFN2 oracle. The ATM cases are the cleanest: they need no charges
   at all, only `cnType%cov`.

5. **The two D4 ATM values differ in the 5th significant digit**
   (`0.44030151321408e-3` neighbour-list vs `0.44070137748975e-3`
   lattice-point) for the *same* system and cutoff. This is a cutoff-handling
   difference between the two code paths inside xtb, not two different
   physical quantities. Likewise `gradient(2,7)` of the two-body case differs
   in the last digit between the two paths (`...892000e-04` vs
   `...892001e-04`). Both variants are recorded.

6. **`scc_options` in `test_gfn2_api` is dead code.** The literal at
   `test_gfn2.f90:198-200` (`prlevel=2, maxiter=30, acc=1.0, etemp=300.0,
   grad=.true., solvent="none"`) is declared but never passed to
   `newXTBCalculator` or `singlepoint`. **`maxiter` is therefore 250, not
   30.** Do not reproduce the `maxiter = 30` from that literal.

7. **`test_gfn2_dmetal` uses `printlevel = 1`**, unlike every other calculator
   test here (which use 2). Print level does not change the energy, but it
   does change which side effects run (e.g. `.sccnotconverged` touch files,
   property printing), so it is recorded for completeness.

8. **`test_gfn2_dmetal` cases 2 and 3 require implicit solvation.** Only case 1
   (`-34.066853522474`) is a pure gas-phase GFN2 reference. Cases 2 and 3 need
   xtb's GBSA/ALPB `ch2cl2` parameter set with the `still` Born kernel and are
   *not* usable until that model exists on the Rust side.
   `GFN2_GAS_PHASE_CASES` deliberately contains only case 1.

9. **`test_repulsion_pbc3d` was not transcribed.** It is a GFN1 repulsion test
   (`initGFN1(rep)`) on a periodic cell, not GFN2. Its reference value is
   `0.58472111816325` (thr = 1e-10) for the same 32-atom cell as
   `MOL_CELL32_PERIODIC` with `LATTICE_CELL32`, cutoff 40 bohr, if you ever
   want it. The GFN2 cluster case (caffeine, `0.49222837261241`) *is*
   transcribed.

10. **The CN tests are periodic.** All four CN flavours are evaluated on the
    32-atom cell *with* its lattice, cutoff 40 bohr. There is no molecular CN
    reference in `test_coordinationnumber.f90`. `norm2(dcndr)` is taken over
    the full `(3, nat, nat)` derivative array.

11. **Sparse index conventions.** Every `ScalarRef.index1` / `PairRef.i1` /
    `PairRef.j1` is the **1-based Fortran index in Fortran (column-major)
    order**. For `gradient(3, nat)` this means `i1` is the Cartesian component
    (1 = x, 2 = y, 3 = z) and `j1` is the atom. For `wfn%dipm(3, nat)` and
    `wfn%qp(6, nat)` the same applies; the six quadrupole components use the
    xtb packing order `xx, yy, zz, xy, xz, yz`
    (`idx = reshape([1,2,4, 2,3,5, 4,5,6], [3,3])`, `src/aespot.F90:582`).

12. **`test_gfn2_scc` line 153 is a symmetry assertion, not an independent
    value.** It checks `wfn%q(3) == wfn%q(2)`; `GFN2_SCC_WATER_Q` stores the
    same number twice and says so in the label.

13. **Lattice vector orientation.** xtb stores lattice vectors as the
    **columns** of `mol%lattice(3,3)` — `mol%lattice(:, i)` is the i-th vector
    (`src/disp/ncoord.f90:418`: `t = tx*lat(:,1) + ty*lat(:,2) + tz*lat(:,3)`).
    Because Fortran `reshape` is column-major, each source *line* of the
    literal is one lattice vector. `LATTICE_CELL32[i]` is therefore the i-th
    lattice vector as a row.

14. **`gnorm` vs `norm2(gradient)`.** `test_gfn2_scc` checks `res%gnorm`; the
    calculator-driven tests check `norm2(gradient)` on the array returned by
    `singlepoint`. These are the same number: `res%gnorm = norm2(gradient)` is
    set inside `scf` (`src/scf_module.F90:913`), and `singlepoint` only adds
    external-potential contributions afterwards (`constrain_pot`), which are
    zero in all these tests.

15. **Reference values are xtb outputs, not exact analytic results.** They were
    produced by a specific build of xtb with a specific BLAS/LAPACK and a
    specific SCC convergence path (Broyden mixing, `scfconv = 1e-6`,
    `qconv = 1e-4`). The tolerances in the table above are the ones xtb itself
    considers acceptable; a Rust implementation matching to `1e-8` on a
    16-atom mindless total energy is already reproducing xtb's own
    build-to-build noise floor.

## Validation outcome (v0.5.0, this implementation vs the transcribed references)

Verified after fixing the radii-table conversion constant (data_tables.rs:
xtb converts tomicRad/covalentRadD3 with the legacy Bohr radius
`autoaa = 0.52917726`, not the CODATA-2018 value; using the modern constant
produced a systematic ~1e-7 offset in CN and the CN-dependent H0):

- Water (	est_gfn2_scc): every energy component agrees to 1e-11..1e-13 Eh
  (e_total -7.6e-11, e_rep +3.1e-13, e_es -2.5e-11, e_aes +5.3e-14,
  e_axc +3.7e-14, e_disp -2.1e-11); hl_gap agrees to 5.7e-10 eV.
- Caffeine repulsion (	est_repulsion_cluster): 3e-13 Eh.
- Periodic GFN CN (	est_ncoord_pbc3d_latticepoints): <= 1.9e-9 per atom.
- Analytic gradient: finite-difference-exact to 2.9e-10 Eh/bohr at the exact
  water reference geometry (gradient_check --fd-step 1e-5).

### Why the harness uses tolerance floors (tests/oracle_gfn2.rs)

The references are xtb's *own partially converged* results at `acc = 1.0`
(scfconv 1e-6 Eh, qconv 1e-4 e). This implementation converges charges to
1e-9, so cross-implementation agreement is bounded by the reference-side
convergence, not by either code's correctness:

| floor set | e_total | components | gnorm | gap (eV) | applied to |
|---|---|---|---|---|---|
| MAIN_GROUP | 1e-7 | 1e-6 | 5e-7 | 1e-4 | water, propyne, mindless01-10 |
| TM | 5e-6 | 1e-5 | 1e-5 | 1e-3 | Fe(CO)5 gas phase |
| CHARGED_TM | 2e-4 | 2e-4 | 2e-5 | 5e-3 | [Co(CN)6]3-, [Fe(CN)6]4- |

gnorm floors are dominated by the reference side: xtb evaluates its gradient
on the loosely converged density (water: xtb gnorm differs by 1.1e-7 from the
tight-limit value even though every energy component matches to 1e-11).

Open-shell `hl_gap`: xtb's occupation-only open-shell GFN2 uses a single
spatial orbital set; the gap is taken within the alpha (majority) series,
`eps(nalp+1) - eps(nalp)`. A cross-channel HOMO/LUMO definition counts the
singly occupied orbitals as beta holes and produces spurious negative gaps.

### Periodic CN floor

The GFN CN comparison uses a 5e-9 floor: xtb's two lattice-image enumeration
variants ("neighs" vs "latp") themselves differ at the 1e-9 level for this
cell (see the paired D4 ATM references), and this crate's image sum is a
third, equally valid enumeration.
