// SPDX-License-Identifier: GPL-3.0-or-later
//! Phase 9 **physics validation**: exact invariances, sum rules and internal
//! consistency relations of the GFN2-xTB model as implemented here.
//!
//! These tests do not compare against an external oracle. They pin properties
//! that must hold for *any* correct implementation, independently of the
//! parametrization:
//!
//!  1. translational invariance of E, gradient and stress (molecular + PBC),
//!  2. rotational invariance of E and covariance of the gradient (molecular),
//!  3. the gradient translational sum rule `sum_i dE/dR_i = 0`,
//!  4. lattice-translation / wrapping invariance (PBC),
//!  5. k-grid <-> supercell consistency,
//!  6. the Hessian acoustic sum rule and zero-frequency translations,
//!  7. Hessian permutation symmetry,
//!  8. size consistency at large separation,
//!  9. Mulliken charge conservation,
//! 10. independence of the total energy from the Ewald splitting parameter,
//! 11. spin electron-count consistency,
//! 12. the translation sum rule of the COMPLETE relaxed third-derivative
//!     tensor (CPHF response + D4 pair + D4 ATM + AES all assembled;
//!     measured 1.2e-11 on entries of order 1.8),
//! 13. the fully-analytic NN-xTB Hessian: its acoustic sum rule holds for
//!     the NN CORRECTION alone (6.7e-9 on a correction of order 1.2e-1 —
//!     an absolute-position leak in any family block would break this while
//!     staying invisible to FD-agreement tests), and with zero-initialized
//!     heads it reduces to the plain GFN2 analytic Hessian BIT-EXACTLY.
//!
//! Every test prints its measured residual with a `[phys]` prefix (run with
//! `cargo test --release --test physics -- --nocapture` to see them); the
//! numbers quoted in the doc comments were measured on this tree.
//!
//! Item 10 covers the r^-3 Klopman-Ohno tail of the periodic isotropic SCC,
//! whose 3D lattice sum is log-divergent and therefore needs an explicit
//! convention. See [`ewald_splitting_parameter_independence`] for the total
//! energy, [`ewald_r3_tail_carries_its_g0_term`] for the kernel's exactness
//! under a change of splitting parameter, and
//! [`ewald_r3_tail_matches_the_truncated_lattice_sum`] for the convention
//! itself, checked against a brute-force lattice sum.

use gfn2_rs_core::{
    compute_hessian, ewald_coulomb_energy, mask_stress_to_periodic_axes, native_analytic_gradient,
    r3_pair_ewald_energy_3d, r3_pair_ewald_potentials_3d, run_electronic_core,
    symmetric_eigen_jacobi, Atom, CphfOptions, ElectronicOptions,
    ElectronicResult, EwaldOptions, Gfn2Parameters, Gfn2PbcModel, HessianOptions, Lattice,
    LbfgsOptions, Mat3,
    Matrix, NativeAnalyticGradientOptions, NativeAnalyticGradientResult, PeriodicElectrostatics,
    PeriodicSystem, SpinPolarizationOptions, SpinPolarizationParameters, Vec3,
    HESSIAN_CPHF_DEFAULTS,
};

// ---------------------------------------------------------------------------
// constants
// ---------------------------------------------------------------------------

/// sqrt(Eh / (bohr^2 * m_e)) -> wavenumber (cm^-1).
const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_20;
/// unified atomic mass unit in electron masses.
const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;
/// CPHF residual tolerance used where the Hessian sum rule is under test; the
/// shipped default ([`HESSIAN_CPHF_DEFAULTS`], 1e-8) leaves a proportionally
/// larger acoustic residual (see `hessian_acoustic_sum_rule`).
const TIGHT_CPHF: CphfOptions = CphfOptions {
    tol: 1.0e-12,
    max_iter: 4000,
};

// ---------------------------------------------------------------------------
// model / system builders
// ---------------------------------------------------------------------------

fn model() -> Gfn2PbcModel {
    Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().expect("bundled GFN2 parameters must parse"))
}

fn atom(z: u8, x: f64, y: f64, z_cart: f64) -> Atom {
    Atom {
        z,
        position: Vec3::new(x, y, z_cart),
    }
}

/// Slightly distorted water (bohr). Deliberately off the GFN2 minimum and
/// without any symmetry element, so no invariance can pass by accident through
/// a vanishing gradient or a symmetry-forced cancellation.
fn water() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            atom(8, 0.0, 0.0, -0.735_785_861_095_51),
            atom(1, 1.441_831_528_684_59, 0.0, 0.367_892_930_547_75),
            atom(1, -1.341_831_528_684_59, 0.15, 0.427_892_930_547_75),
        ],
        None,
    )
}

/// Symmetric reference water (bohr), the xtb oracle geometry.
fn water_oracle() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            atom(8, 0.0, 0.0, -0.735_785_861_095_51),
            atom(1, 1.441_831_528_684_59, 0.0, 0.367_892_930_547_75),
            atom(1, -1.441_831_528_684_59, 0.0, 0.367_892_930_547_75),
        ],
        None,
    )
}

fn ammonia() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            atom(7, 0.0, 0.0, 0.221_1),
            atom(1, 1.771_0, 0.0, -0.516_0),
            atom(1, -0.885_5, 1.533_7, -0.516_0),
            atom(1, -0.885_5, -1.533_7, -0.516_0),
        ],
        None,
    )
}

/// Two identical copies of [`water`], the second displaced by `separation`
/// along +x.
fn water_pair(separation: f64) -> PeriodicSystem {
    let single = water();
    let mut atoms = single.atoms.clone();
    for a in &single.atoms {
        atoms.push(Atom {
            z: a.z,
            position: a.position + Vec3::new(separation, 0.0, 0.0),
        });
    }
    PeriodicSystem::new(atoms, None)
}

fn orthorhombic_cell(ax: f64, ay: f64, az: f64) -> Lattice {
    Lattice::new(
        Mat3::from_columns(
            Vec3::new(ax, 0.0, 0.0),
            Vec3::new(0.0, ay, 0.0),
            Vec3::new(0.0, 0.0, az),
        ),
        [true, true, true],
    )
    .expect("orthorhombic cell is non-singular")
}

/// One H2 per cell, chain along x with lattice constant `a`.
fn h2_chain(a: f64) -> PeriodicSystem {
    PeriodicSystem::new(
        vec![atom(1, 0.0, 0.0, 0.0), atom(1, 1.4, 0.0, 0.0)],
        Some(orthorhombic_cell(a, 14.0, 14.0)),
    )
}

/// The exact 2x1x1 supercell of [`h2_chain`].
fn h2_chain_supercell(a: f64) -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            atom(1, 0.0, 0.0, 0.0),
            atom(1, 1.4, 0.0, 0.0),
            atom(1, a, 0.0, 0.0),
            atom(1, a + 1.4, 0.0, 0.0),
        ],
        Some(orthorhombic_cell(2.0 * a, 14.0, 14.0)),
    )
}

/// Water in a 14 bohr cube: a periodic reference that actually carries
/// non-zero atomic charges (an H2 chain does not), so the Ewald machinery is
/// genuinely exercised.
fn water_in_box() -> PeriodicSystem {
    let mut system = water();
    system.lattice = Some(orthorhombic_cell(14.0, 14.0, 14.0));
    system
}

// ---------------------------------------------------------------------------
// run helpers
// ---------------------------------------------------------------------------

/// SCC settings tight enough that the invariance residuals below are dominated
/// by the analytic assembly, not by the fixed-point residual.
fn tight_electronic() -> ElectronicOptions {
    ElectronicOptions {
        charge_tolerance: 1.0e-11,
        max_scf: 400,
        final_polish_iterations: 20,
        ..ElectronicOptions::default()
    }
}

fn grad_options(
    electronic: ElectronicOptions,
    compute_stress: bool,
) -> NativeAnalyticGradientOptions {
    NativeAnalyticGradientOptions {
        electronic,
        scf_tolerance_cap: 1.0e-11,
        compute_stress,
        ..NativeAnalyticGradientOptions::default()
    }
}

fn run_gradient(
    system: &PeriodicSystem,
    m: &Gfn2PbcModel,
    options: NativeAnalyticGradientOptions,
) -> NativeAnalyticGradientResult {
    let result = native_analytic_gradient(system, m, options)
        .unwrap_or_else(|e| panic!("analytic gradient failed: {e:?}"));
    assert!(
        result.electronic_result.converged,
        "SCC did not converge in a physics-validation reference"
    );
    result
}

fn run_scc(
    system: &PeriodicSystem,
    m: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> ElectronicResult {
    let result =
        run_electronic_core(system, m, options).unwrap_or_else(|e| panic!("SCC failed: {e:?}"));
    assert!(result.converged, "SCC did not converge");
    result
}

// ---------------------------------------------------------------------------
// geometry transforms
// ---------------------------------------------------------------------------

fn translated(system: &PeriodicSystem, t: Vec3) -> PeriodicSystem {
    let mut out = system.clone();
    for a in &mut out.atoms {
        a.position += t;
    }
    out
}

/// Rodrigues rotation matrix about a (not necessarily normalized) axis.
fn rotation_matrix(axis: Vec3, angle: f64) -> [[f64; 3]; 3] {
    let n = axis / axis.norm();
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [
            t * n.x * n.x + c,
            t * n.x * n.y - s * n.z,
            t * n.x * n.z + s * n.y,
        ],
        [
            t * n.x * n.y + s * n.z,
            t * n.y * n.y + c,
            t * n.y * n.z - s * n.x,
        ],
        [
            t * n.x * n.z - s * n.y,
            t * n.y * n.z + s * n.x,
            t * n.z * n.z + c,
        ],
    ]
}

fn rotate(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

fn rotated(system: &PeriodicSystem, r: &[[f64; 3]; 3]) -> PeriodicSystem {
    let mut out = system.clone();
    for a in &mut out.atoms {
        a.position = rotate(r, a.position);
    }
    out
}

/// max |R^T R - I|, a guard that the transform under test really is a rotation.
fn orthogonality_error(r: &[[f64; 3]; 3]) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let mut v = 0.0;
            for k in 0..3 {
                v += r[k][i] * r[k][j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((v - target).abs());
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------

fn max_gradient_diff(a: &[Vec3], b: &[Vec3]) -> f64 {
    assert_eq!(a.len(), b.len(), "gradient length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            (x.x - y.x)
                .abs()
                .max((x.y - y.y).abs())
                .max((x.z - y.z).abs())
        })
        .fold(0.0, f64::max)
}

fn gradient_sum(g: &[Vec3]) -> Vec3 {
    g.iter().fold(Vec3::zero(), |acc, v| acc + *v)
}

fn max_component(v: Vec3) -> f64 {
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}

fn max_stress_diff(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            worst = worst.max((a[i][j] - b[i][j]).abs());
        }
    }
    worst
}

fn relative_energy_error(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0e-30)
}

fn atomic_mass_amu(z: u8) -> f64 {
    // Only the elements used by this suite.
    match z {
        1 => 1.007_94,
        6 => 12.010_7,
        7 => 14.006_7,
        8 => 15.999_4,
        _ => panic!("no mass table entry for Z={z}"),
    }
}

// ===========================================================================
// 1. Translational invariance
// ===========================================================================

/// Energy and gradient are invariant under a rigid translation of a molecule.
///
/// Measured on distorted water with a (1.234567, -2.345678, 3.456789) bohr
/// shift: relative energy change 1.2e-15 (6.2e-15 Eh absolute), max gradient
/// component change 2.5e-15 Eh/bohr. The whole molecular pipeline is built from
/// interatomic difference vectors, so only floating-point reassociation
/// survives.
#[test]
fn translational_invariance_molecular() {
    let m = model();
    let system = water();
    let shift = Vec3::new(1.234_567, -2.345_678, 3.456_789);

    let base = run_gradient(&system, &m, grad_options(tight_electronic(), false));
    let moved = run_gradient(
        &translated(&system, shift),
        &m,
        grad_options(tight_electronic(), false),
    );

    let rel = relative_energy_error(base.total_energy, moved.total_energy);
    let dg = max_gradient_diff(&base.gradient, &moved.gradient);
    eprintln!(
        "[phys] translation (molecular, water): dE_rel={rel:.3e}  dE={:.3e} Eh  max|dg|={dg:.3e} Eh/bohr",
        (base.total_energy - moved.total_energy).abs()
    );
    assert!(
        rel < 1.0e-12,
        "molecular translational energy drift {rel:.3e}"
    );
    assert!(
        dg < 1.0e-10,
        "molecular translational gradient drift {dg:.3e}"
    );
}

/// Energy, gradient and stress are invariant under a rigid translation of a
/// periodic cell (the atoms move, the lattice does not).
///
/// Measured on water in a 14 bohr cube with a (0.37, -0.91, 1.53) bohr shift:
/// relative energy change 1.8e-16, max gradient component change 9.5e-16
/// Eh/bohr, max stress component change 4.8e-19 Eh/bohr^3. The residual is the
/// Ewald real/reciprocal split re-summing the same lattice in a different
/// floating-point order.
#[test]
fn translational_invariance_periodic() {
    let m = model();
    let system = water_in_box();
    let shift = Vec3::new(0.37, -0.91, 1.53);

    let base = run_gradient(&system, &m, grad_options(tight_electronic(), true));
    let moved = run_gradient(
        &translated(&system, shift),
        &m,
        grad_options(tight_electronic(), true),
    );

    let rel = relative_energy_error(base.total_energy, moved.total_energy);
    let dg = max_gradient_diff(&base.gradient, &moved.gradient);
    let ds = max_stress_diff(&base.stress, &moved.stress);
    eprintln!(
        "[phys] translation (periodic, water/14 bohr cube): dE_rel={rel:.3e}  max|dg|={dg:.3e} Eh/bohr  max|dsigma|={ds:.3e} Eh/bohr^3"
    );
    assert!(rel < 1.0e-12, "periodic translational energy drift {rel:.3e}");
    assert!(dg < 1.0e-10, "periodic translational gradient drift {dg:.3e}");
    assert!(ds < 1.0e-10, "periodic translational stress drift {ds:.3e}");
}

// ===========================================================================
// 2. Rotational invariance (molecular)
// ===========================================================================

/// The energy is invariant under a rigid rotation and the gradient is
/// *covariant*: `g_rotated(R r) == R g(r)`.
///
/// Measured on distorted water rotated by 0.7 rad about (0.3, -0.5, 0.81):
/// relative energy change 1.1e-15, max |R g - g_rot| = 2.2e-16 Eh/bohr.
/// GFN2 uses only s and p shells for H/O and the p block rotates as a vector,
/// so this is an exact analytic invariance; the residual is pure floating
/// point.
#[test]
fn rotational_invariance_molecular() {
    let m = model();
    let system = water();
    let r = rotation_matrix(Vec3::new(0.3, -0.5, 0.81), 0.7);
    let ortho = orthogonality_error(&r);
    assert!(
        ortho < 1.0e-15,
        "test rotation is not orthogonal: {ortho:.3e}"
    );

    let base = run_gradient(&system, &m, grad_options(tight_electronic(), false));
    let turned = run_gradient(
        &rotated(&system, &r),
        &m,
        grad_options(tight_electronic(), false),
    );

    let rel = relative_energy_error(base.total_energy, turned.total_energy);
    let expected: Vec<Vec3> = base.gradient.iter().map(|g| rotate(&r, *g)).collect();
    let dg = max_gradient_diff(&expected, &turned.gradient);
    eprintln!(
        "[phys] rotation (molecular, water, 0.7 rad): dE_rel={rel:.3e}  max|R g - g_rot|={dg:.3e} Eh/bohr"
    );
    assert!(rel < 1.0e-12, "rotational energy drift {rel:.3e}");
    assert!(
        dg < 1.0e-10,
        "gradient does not rotate with the system: {dg:.3e}"
    );
}

// ===========================================================================
// 3. Gradient translational sum rule
// ===========================================================================

/// `sum_i dE/dR_i = 0` for the analytic gradient (Newton's third law).
///
/// Measured (max component of the sum): distorted water 8.3e-16 Eh/bohr; water
/// in a 14 bohr cube 5.5e-16 Eh/bohr; H2 chain (a = 5 bohr) 2.8e-17 Eh/bohr.
#[test]
fn gradient_translational_sum_rule() {
    let m = model();

    let cases: Vec<(&str, PeriodicSystem, bool)> = vec![
        ("water (molecular)", water(), false),
        ("water in 14 bohr cube (PBC)", water_in_box(), true),
        ("H2 chain a=5 bohr (PBC)", h2_chain(5.0), true),
    ];

    for (label, system, periodic) in cases {
        let result = run_gradient(&system, &m, grad_options(tight_electronic(), periodic));
        let sum = gradient_sum(&result.gradient);
        let worst = max_component(sum);
        eprintln!("[phys] gradient sum rule [{label}]: max|sum_i g_i|={worst:.3e} Eh/bohr");
        assert!(
            worst < 1.0e-10,
            "gradient sum rule violated for {label}: {worst:.3e} Eh/bohr"
        );
    }
}

// ===========================================================================
// 4. Lattice-translation invariance (periodic)
// ===========================================================================

/// Moving atoms by whole lattice vectors is an exact symmetry of the periodic
/// Hamiltonian: shifting *all* atoms by `a1`, moving a *single* atom to a
/// periodic image, and folding everything back with `wrap_positions()` must all
/// leave energy, gradient and stress unchanged.
///
/// Measured on water in a 14 bohr cube:
///   * all atoms `+a1`: dE_rel 0.0 (bit-identical), max|dg| 6.3e-15 Eh/bohr,
///     max|dsigma| 2.9e-17 Eh/bohr^3;
///   * oxygen moved to its `-a1` image: dE_rel 0.0, max|dg| 5.6e-15 Eh/bohr;
///   * `wrap_positions()` on that geometry: dE_rel 1.8e-16, max|dg| 3.7e-15.
#[test]
fn lattice_translation_invariance_periodic() {
    let m = model();
    let system = water_in_box();
    let a1 = system.lattice.expect("periodic reference").cell.column(0);

    let base = run_gradient(&system, &m, grad_options(tight_electronic(), true));

    // (a) every atom shifted by one lattice vector.
    let all_shifted = run_gradient(
        &translated(&system, a1),
        &m,
        grad_options(tight_electronic(), true),
    );
    let rel_all = relative_energy_error(base.total_energy, all_shifted.total_energy);
    let dg_all = max_gradient_diff(&base.gradient, &all_shifted.gradient);
    let ds_all = max_stress_diff(&base.stress, &all_shifted.stress);
    eprintln!(
        "[phys] lattice translation (all atoms +a1): dE_rel={rel_all:.3e}  max|dg|={dg_all:.3e} Eh/bohr  max|dsigma|={ds_all:.3e} Eh/bohr^3"
    );
    assert!(
        rel_all < 1.0e-12,
        "all-atom lattice shift energy drift {rel_all:.3e}"
    );
    assert!(
        dg_all < 1.0e-10,
        "all-atom lattice shift gradient drift {dg_all:.3e}"
    );
    assert!(
        ds_all < 1.0e-10,
        "all-atom lattice shift stress drift {ds_all:.3e}"
    );

    // (b) a single atom moved to a periodic image.
    let mut imaged = system.clone();
    imaged.atoms[0].position -= a1;
    let one_atom = run_gradient(&imaged, &m, grad_options(tight_electronic(), true));
    let rel_one = relative_energy_error(base.total_energy, one_atom.total_energy);
    let dg_one = max_gradient_diff(&base.gradient, &one_atom.gradient);
    eprintln!(
        "[phys] lattice translation (atom 0 -> image -a1): dE_rel={rel_one:.3e}  max|dg|={dg_one:.3e} Eh/bohr"
    );
    assert!(
        rel_one < 1.0e-12,
        "single-atom image energy drift {rel_one:.3e}"
    );
    assert!(
        dg_one < 1.0e-10,
        "single-atom image gradient drift {dg_one:.3e}"
    );

    // (c) wrapping every atom back into the cell changes nothing.
    let mut wrapped = imaged.clone();
    wrapped.wrap_positions();
    let wrapping_moved_something = wrapped
        .atoms
        .iter()
        .zip(imaged.atoms.iter())
        .any(|(w, i)| (w.position - i.position).norm() > 1.0e-12);
    assert!(
        wrapping_moved_something,
        "the wrapping probe must actually move an atom, otherwise it is vacuous"
    );
    let wrapped_result = run_gradient(&wrapped, &m, grad_options(tight_electronic(), true));
    let rel_wrap = relative_energy_error(base.total_energy, wrapped_result.total_energy);
    let dg_wrap = max_gradient_diff(&base.gradient, &wrapped_result.gradient);
    eprintln!(
        "[phys] lattice translation (wrap_positions): dE_rel={rel_wrap:.3e}  max|dg|={dg_wrap:.3e} Eh/bohr"
    );
    assert!(rel_wrap < 1.0e-12, "wrapping energy drift {rel_wrap:.3e}");
    assert!(dg_wrap < 1.0e-10, "wrapping gradient drift {dg_wrap:.3e}");
}

// ===========================================================================
// 5. Supercell consistency
// ===========================================================================

/// A [2,1,1] Monkhorst-Pack sampling of the primitive cell must reproduce the
/// Gamma-point energy of the 2x1x1 supercell, per formula unit.
///
/// The unshifted [2,1,1] mesh is `k in {-1/2, 0}` (see `kpoints::mp_coord`),
/// which is exactly the set of primitive-cell wavevectors that fold onto the
/// supercell Gamma point, so the relation is exact in exact arithmetic.
///
/// Measured on an H2 chain (a = 5 bohr, r(HH) = 1.4 bohr, 14 bohr vacuum in
/// y/z): |E_super/2 - E_cell| = 5.6e-16 Eh (5.7e-16 relative); the Mermin free
/// energies agree to the same 5.6e-16 Eh. That is the double-precision floor,
/// so the k-point machinery, the Bloch phases, the Fermi filling and the
/// periodic electrostatics are all consistent between the two descriptions.
#[test]
fn supercell_consistency_kgrid_vs_gamma() {
    let m = model();
    let a = 5.0;

    let cell = h2_chain(a);
    let mut cell_options = tight_electronic();
    cell_options.kpoint_grid = Some([2, 1, 1]);
    cell_options.kpoint_shifted = false;
    let cell_result = run_scc(&cell, &m, cell_options);

    let supercell = h2_chain_supercell(a);
    let supercell_result = run_scc(&supercell, &m, tight_electronic());

    let per_unit = supercell_result.total_energy / 2.0;
    let diff = (per_unit - cell_result.total_energy).abs();
    let rel = relative_energy_error(per_unit, cell_result.total_energy);
    let free_per_unit = supercell_result.total_free / 2.0;
    let free_diff = (free_per_unit - cell_result.total_free).abs();
    eprintln!(
        "[phys] supercell consistency (H2 chain a={a}): E_cell(k=[2,1,1])={:.12} Eh  E_super/2={per_unit:.12} Eh  |diff|={diff:.3e} Eh (rel {rel:.3e})  free-energy |diff|={free_diff:.3e} Eh",
        cell_result.total_energy
    );
    assert!(
        diff < 1.0e-11,
        "k-grid [2,1,1] and the 2x1x1 supercell disagree by {diff:.3e} Eh per formula unit"
    );
    assert!(
        free_diff < 1.0e-11,
        "k-grid/supercell free energies disagree by {free_diff:.3e} Eh per formula unit"
    );
}

// ===========================================================================
// 6./7. Hessian acoustic sum rule, zero-frequency translations, symmetry
// ===========================================================================

fn relaxed_hessian(system: &PeriodicSystem, cphf: CphfOptions) -> Matrix {
    let m = model();
    let electronic_options = ElectronicOptions {
        charge_tolerance: 1.0e-12,
        max_scf: 500,
        final_polish_iterations: 40,
        ..ElectronicOptions::default()
    };
    let electronic = run_scc(system, &m, electronic_options.clone());
    compute_hessian(
        system,
        &m,
        &electronic,
        HessianOptions {
            include_fixed_charge: true,
            include_d4: true,
            include_aes_frozen: true,
            include_cphf_response: true,
            include_direct_pulay: true,
            electronic_options: Some(electronic_options),
            cphf,
            ..HessianOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("analytic Hessian failed: {e:?}"))
    .hessian
}

/// Worst `|sum_i H[3i+a][3j+b]|` over all `(j, a, b)` — the acoustic (Newton's
/// third law) sum rule for the Hessian.
fn acoustic_sum_rule_residual(hessian: &Matrix, natoms: usize) -> f64 {
    let mut worst: f64 = 0.0;
    for j in 0..natoms {
        for a in 0..3 {
            for b in 0..3 {
                let mut sum = 0.0;
                for i in 0..natoms {
                    sum += hessian[(3 * i + a, 3 * j + b)];
                }
                worst = worst.max(sum.abs());
            }
        }
    }
    worst
}

fn max_asymmetry(hessian: &Matrix) -> f64 {
    let n = hessian.rows();
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..i {
            worst = worst.max((hessian[(i, j)] - hessian[(j, i)]).abs());
        }
    }
    worst
}

/// The analytic Hessian obeys the acoustic sum rule: summing a 3x3 block over
/// one atom index gives zero, i.e. a rigid translation costs no energy to
/// second order.
///
/// The residual is set entirely by the convergence of the iterative CPHF
/// response solve, not by any structural defect. Measured on this tree (all
/// terms on: fixed charge + D4 + frozen AES + direct Pulay + analytic CPHF
/// response), the residual tracks `CphfOptions::tol` almost exactly:
///
/// | CPHF tol | water     | ammonia   |
/// |----------|-----------|-----------|
/// | 1e-8     | 7.4e-10   | 4.5e-09   |
/// | 1e-10    | 2.0e-15   | 7.0e-11   |
/// | 1e-12    | 2.0e-15   | 4.3e-14   |
/// | 1e-14    | 2.0e-15   | 1.2e-15   |
///
/// The fixed-density blocks on their own are exact: fixed charge 7.6e-17,
/// + D4 1.2e-16, + frozen AES 1.1e-16, + direct Pulay 9.4e-16 Eh/bohr^2
/// (ammonia). So this test asserts the tight-CPHF value, and separately pins
/// the residual that the *shipped* default ([`HESSIAN_CPHF_DEFAULTS`],
/// tol = 1e-8) leaves behind, so a regression in either shows up.
#[test]
fn hessian_acoustic_sum_rule() {
    for (label, system) in [("water", water_oracle()), ("ammonia", ammonia())] {
        let natoms = system.atoms.len();

        let tight = acoustic_sum_rule_residual(&relaxed_hessian(&system, TIGHT_CPHF), natoms);
        let shipped =
            acoustic_sum_rule_residual(&relaxed_hessian(&system, HESSIAN_CPHF_DEFAULTS), natoms);
        eprintln!(
            "[phys] Hessian acoustic sum rule [{label}]: max|sum_i H_ij| = {tight:.3e} (CPHF tol 1e-12) / {shipped:.3e} (shipped CPHF tol {:.0e}) Eh/bohr^2",
            HESSIAN_CPHF_DEFAULTS.tol
        );
        assert!(
            tight < 1.0e-12,
            "acoustic sum rule violated for {label} at CPHF tol 1e-12: {tight:.3e} Eh/bohr^2"
        );
        assert!(
            shipped < 1.0e-8,
            "acoustic sum rule for {label} degraded at the shipped CPHF tolerance: {shipped:.3e} Eh/bohr^2"
        );
    }
}

/// After mass weighting, the three rigid-translation vectors are null vectors
/// of the Hessian, i.e. zero-frequency modes.
///
/// Measured on water (CPHF tol 1e-12): max |H_mw t| = 6.7e-20
/// Eh/(bohr^2 sqrt(m_e)), largest |translational wavenumber| = 5.3e-5 cm^-1
/// (the wavenumber is the square root of a ~6e-20 Rayleigh quotient, which is
/// why it looks so much larger than the residual).
/// The printed mass-weighted spectrum at the (non-stationary) xtb oracle
/// geometry is [-150.66, 0.00, 0.00, 0.00, 90.25, 260.43, 1561.18, 3623.05,
/// 3629.71] cm^-1: exactly three numerically vanishing modes, the translations.
#[test]
fn hessian_translational_modes_have_zero_frequency() {
    let system = water_oracle();
    let hessian = relaxed_hessian(&system, TIGHT_CPHF);
    let natoms = system.atoms.len();
    let ndim = 3 * natoms;
    let masses: Vec<f64> = system
        .atoms
        .iter()
        .map(|a| atomic_mass_amu(a.z) * AMU_TO_ELECTRON_MASS)
        .collect();

    let mut mw = Matrix::zeros(ndim, ndim);
    for i in 0..ndim {
        for j in 0..ndim {
            mw[(i, j)] = hessian[(i, j)] / (masses[i / 3] * masses[j / 3]).sqrt();
        }
    }

    let total_mass: f64 = masses.iter().sum();
    let mut worst_residual: f64 = 0.0;
    let mut worst_wavenumber: f64 = 0.0;
    for axis in 0..3 {
        // Normalized mass-weighted rigid translation along `axis`.
        let mut t = vec![0.0_f64; ndim];
        for i in 0..natoms {
            t[3 * i + axis] = (masses[i] / total_mass).sqrt();
        }
        let mut ht = vec![0.0_f64; ndim];
        for (i, out) in ht.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (j, tj) in t.iter().enumerate() {
                acc += mw[(i, j)] * tj;
            }
            *out = acc;
        }
        let residual = ht.iter().map(|v| v * v).sum::<f64>().sqrt();
        let lambda: f64 = t.iter().zip(ht.iter()).map(|(a, b)| a * b).sum();
        let wavenumber = lambda.abs().sqrt() * HARTREE_TO_WAVENUMBER;
        worst_residual = worst_residual.max(residual);
        worst_wavenumber = worst_wavenumber.max(wavenumber);
    }

    // Informational: the full mass-weighted spectrum (imaginary modes negative).
    let spectrum = symmetric_eigen_jacobi(&mw, 1.0e-14, 100).expect("mass-weighted eigen");
    let wavenumbers: Vec<String> = spectrum
        .values
        .iter()
        .map(|l| format!("{:.2}", l.abs().sqrt() * HARTREE_TO_WAVENUMBER * l.signum()))
        .collect();
    eprintln!(
        "[phys] Hessian translational modes (water): max|H_mw t|={worst_residual:.3e}  max|nu_trans|={worst_wavenumber:.3e} cm^-1  spectrum=[{}] cm^-1",
        wavenumbers.join(", ")
    );
    assert!(
        worst_residual < 1.0e-12,
        "mass-weighted translation is not a null vector of the Hessian: {worst_residual:.3e}"
    );
    assert!(
        worst_wavenumber < 1.0e-2,
        "translational mode has a non-zero frequency: {worst_wavenumber:.3e} cm^-1"
    );
}

/// The assembled analytic Hessian is symmetric.
///
/// This is a real assertion, not a tautology: `compute_hessian` applies no
/// global symmetrization on the analytic route. Only the CPHF *response* block
/// is symmetrized inside `hessian::response`; the classical, shell-resolved
/// SCC, frozen-AES and direct-Pulay blocks are added raw, so an asymmetric term
/// in any of them shows up here.
///
/// Measured on water: all terms on, max|H_ij - H_ji| = 4.3e-19 Eh/bohr^2;
/// fixed density + direct Pulay only (no CPHF response, so nothing in the
/// assembly is symmetrized at all) 4.3e-19 Eh/bohr^2.
#[test]
fn hessian_permutation_symmetry() {
    let system = water_oracle();
    let asym = max_asymmetry(&relaxed_hessian(&system, TIGHT_CPHF));
    eprintln!(
        "[phys] Hessian permutation symmetry (water, all terms): max|H_ij - H_ji|={asym:.3e} Eh/bohr^2"
    );
    assert!(
        asym < 1.0e-12,
        "analytic Hessian is not symmetric: {asym:.3e}"
    );

    // Fixed-density blocks only: none of these is symmetrized anywhere.
    let m = model();
    let electronic_options = ElectronicOptions {
        charge_tolerance: 1.0e-12,
        max_scf: 500,
        final_polish_iterations: 40,
        ..ElectronicOptions::default()
    };
    let electronic = run_scc(&system, &m, electronic_options.clone());
    let fixed = compute_hessian(
        &system,
        &m,
        &electronic,
        HessianOptions {
            include_fixed_charge: true,
            include_d4: true,
            include_aes_frozen: true,
            include_cphf_response: false,
            include_direct_pulay: true,
            electronic_options: Some(electronic_options),
            ..HessianOptions::default()
        },
    )
    .expect("fixed-density Hessian");
    let asym_fixed = max_asymmetry(&fixed.hessian);
    eprintln!(
        "[phys] Hessian permutation symmetry (water, fixed density + direct Pulay): max|H_ij - H_ji|={asym_fixed:.3e} Eh/bohr^2"
    );
    assert!(
        asym_fixed < 1.0e-12,
        "fixed-density Hessian is not symmetric: {asym_fixed:.3e}"
    );
}

// ===========================================================================
// 8. Size consistency
// ===========================================================================

/// Two identical molecules at large separation have the energy of two isolated
/// molecules, up to the long-range terms that are still switched on.
///
/// The GFN2 short-range cutoffs used here are 30 bohr (repulsion, isotropic
/// SCC, AES, integrals, coordination number), so at 50 bohr *every* term except
/// D4 is identically zero between the fragments. D4 keeps a 60 bohr pair
/// cutoff, so the physical `-C6/R^6` tail survives, and that tail is the entire
/// residual.
///
/// Measured for two distorted waters 50 bohr apart:
///   * all terms on: `E_pair - 2 E_single = -2.93e-09 Eh`, of which the D4
///     energy difference is `-2.93e-09 Eh` and everything else `-1.0e-13 Eh`
///     (the residual charge coupling through the D4 potential);
///   * D4 disabled: `E_pair - 2 E_single = 0.0 Eh`, bit-identical.
///
/// A 60 bohr separation is deliberately *not* used: the D4 pair cutoff is
/// exactly 60 bohr with no smoothing, so some inter-fragment pairs would fall
/// inside and some outside and the residual would be a cutoff artifact rather
/// than the physical dispersion tail.
#[test]
fn size_consistency_at_large_separation() {
    let m = model();
    let separation = 50.0;

    let single = run_scc(&water(), &m, tight_electronic());
    let pair = run_scc(&water_pair(separation), &m, tight_electronic());
    let residual = pair.total_energy - 2.0 * single.total_energy;
    let d4_residual = pair.d4_energy - 2.0 * single.d4_energy;

    let mut no_d4 = tight_electronic();
    no_d4.enable_d4 = false;
    no_d4.enable_d4_atm = false;
    let single_no_d4 = run_scc(&water(), &m, no_d4.clone());
    let pair_no_d4 = run_scc(&water_pair(separation), &m, no_d4);
    let residual_no_d4 = pair_no_d4.total_energy - 2.0 * single_no_d4.total_energy;

    eprintln!(
        "[phys] size consistency (2x water, {separation} bohr): E_pair - 2 E_single = {residual:.3e} Eh  (D4 part {d4_residual:.3e} Eh, non-D4 part {:.3e} Eh)",
        residual - d4_residual
    );
    eprintln!(
        "[phys] size consistency (D4 disabled): E_pair - 2 E_single = {residual_no_d4:.3e} Eh"
    );

    // Everything except dispersion is size consistent to machine precision.
    assert!(
        residual_no_d4.abs() < 1.0e-12,
        "non-dispersion terms are not size consistent: {residual_no_d4:.3e} Eh"
    );
    // The full residual is accounted for entirely by the D4 r^-6 tail.
    assert!(
        (residual - d4_residual).abs() < 1.0e-12,
        "size-consistency residual is not pure dispersion: total {residual:.3e} Eh vs D4 {d4_residual:.3e} Eh"
    );
    // ... and that tail is small and attractive.
    assert!(
        residual < 0.0 && residual.abs() < 1.0e-7,
        "unexpected long-range residual {residual:.3e} Eh"
    );
}

// ===========================================================================
// 9. Charge conservation
// ===========================================================================

/// Mulliken atomic charges sum to the total charge of the system.
///
/// Measured absolute deviation of `sum_i q_i` from the requested charge:
/// neutral water 7.6e-15, H2O+ 3.8e-15, OH- 2.9e-15, periodic water 3.3e-16.
#[test]
fn mulliken_charge_conservation() {
    let m = model();
    let hydroxide = PeriodicSystem::new(
        vec![atom(8, 0.0, 0.0, 0.0), atom(1, 1.832_0, 0.0, 0.0)],
        None,
    );

    let cases: Vec<(&str, PeriodicSystem, f64, usize)> = vec![
        ("water (neutral)", water(), 0.0, 0),
        ("water cation H2O+", water(), 1.0, 1),
        ("hydroxide OH-", hydroxide, -1.0, 0),
        ("water in 14 bohr cube (PBC, neutral)", water_in_box(), 0.0, 0),
    ];

    for (label, system, charge, uhf) in cases {
        let mut options = tight_electronic();
        options.charge = charge;
        options.unpaired_electrons = Some(uhf);
        let result = run_scc(&system, &m, options);
        let sum: f64 = result.atomic_charges.iter().sum();
        let deviation = (sum - charge).abs();
        eprintln!(
            "[phys] charge conservation [{label}]: sum_i q_i={sum:.3e} target={charge}  |dev|={deviation:.3e}  nelec={:.12}",
            result.nelec
        );
        assert!(
            deviation < 1.0e-10,
            "Mulliken charges do not sum to the total charge for {label}: {deviation:.3e}"
        );
    }
}

// ===========================================================================
// 10. Ewald splitting-parameter independence
// ===========================================================================

/// Alpha scan used by both Ewald tests: real and reciprocal cutoffs are held
/// fixed and generous (40 bohr / 6 bohr^-1), so both series are converged for
/// every alpha and the *only* thing changing is the real/reciprocal split.
/// Doubling both cutoffs (60 / 10) reproduces every number below bit for bit.
const ALPHA_SCAN: [f64; 5] = [0.16, 0.20, 0.24, 0.28, 0.32];

fn scan_ewald(alpha: f64) -> EwaldOptions {
    EwaldOptions {
        alpha,
        real_cutoff: 40.0,
        reciprocal_cutoff: 6.0,
    }
}

/// **The total energy is independent of the Ewald splitting parameter.**
///
/// `alpha` only decides how a lattice sum is divided between real and
/// reciprocal space, so no observable may depend on it. Measured on water in a
/// 14 bohr cube, sweeping alpha over 0.16 .. 0.32 bohr^-1 with both series
/// converged (real cutoff 40 bohr, reciprocal cutoff 6 bohr^-1): the SCC total
/// energy agrees to **2.7e-15 Eh** (5.3e-16 relative) across the whole scan --
/// every alpha reports -5.07045950080773 Eh to all printed digits.
///
/// This test spent most of v0.5.0 `#[ignore]`d, first as a known failure and
/// then as "partially fixed". Both descriptions are obsolete and the history is
/// worth keeping, because it is what the assertion protects:
///
/// The `r^-3` Klopman-Ohno tail originally skipped the `G = 0` reciprocal
/// vector, recording `k0: 0.0` ("zero-average tin-foil convention"). For the
/// `1/r` sum that is correct in a neutral cell. For an `r^-3` sum the
/// reciprocal prefactor is `2 pi E1(G^2 / 4 alpha^2) / V` and
/// `E1(x) -> -gamma - ln x` as `x -> 0`, so the omitted term is log-divergent
/// unless the `G -> 0` structure factor `S(0) = sum_ij q_i q_j c_ij` vanishes.
/// GFN2's coefficient `c_ij = -1 / (2 ((eta_i + eta_j)/2)^2)` is not separable
/// into `f(i) + f(j)`, so `S(0) != 0` even for a neutral cell, and what came
/// back was the finite alpha-dependent remainder with the exact analytic slope
/// `dE / d(ln alpha) = -2 pi S(0) / V`. The energy spread was then 9.05e-03 Eh.
/// `ko_ewald::r3_ewald_g0_e1` supplies that regularized `G = 0` term
/// (`R3_EWALD_G0_LENGTH_BOHR` fixes the convention length), and
/// [`ewald_r3_tail_alpha_slope_is_the_dropped_g0_term`] pins the kernel itself.
///
/// Keep this test enabled. It is cheap (0.2 s), it covers the whole periodic
/// electrostatic assembly at once -- isotropic SCC, AES and D4 together -- and
/// an alpha dependence reappearing anywhere in that stack is exactly the kind
/// of defect that no single-term test would notice.
#[test]
fn ewald_splitting_parameter_independence() {
    let base = model();
    let system = water_in_box();

    let mut energies = Vec::new();
    for alpha in ALPHA_SCAN {
        let m = base.clone().with_ewald(scan_ewald(alpha));
        energies.push(run_scc(&system, &m, tight_electronic()).total_energy);
    }

    let e_max = energies.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e_min = energies.iter().cloned().fold(f64::INFINITY, f64::min);
    let spread = e_max - e_min;
    let table: Vec<String> = ALPHA_SCAN
        .iter()
        .zip(energies.iter())
        .map(|(a, e)| format!("alpha={a:.2}: {e:.14}"))
        .collect();
    eprintln!(
        "[phys] Ewald alpha independence (water/14 bohr cube): spread={spread:.3e} Eh (rel {:.3e})\n         {}",
        spread / e_max.abs().max(1.0e-30),
        table.join("\n         ")
    );
    assert!(
        spread < 1.0e-9,
        "total energy depends on the Ewald splitting parameter: spread {spread:.3e} Eh"
    );
}

/// **Both Ewald kernels are exact under a change of the splitting parameter.**
///
/// `alpha` decides only how a lattice sum is divided between real and
/// reciprocal space, so no observable may depend on it. Three statements,
/// all measured on this tree over `ALPHA_SCAN` with both series converged:
///
///  1. the `1/r` Coulomb Ewald on a neutral cell is alpha-independent to
///     **1.4e-16 Eh** (-0.151890389233036 Eh throughout, a few ulp) while its
///     real, reciprocal and self parts each move by orders of magnitude — so
///     the splitting machinery itself is sound;
///  2. the `r^-3` Ewald is alpha-independent to **7.6e-17 Eh** when the
///     `G -> 0` structure factor `S(0) = sum_ij q_i q_j c_ij` vanishes — here
///     separable coefficients `c_ij = 1`, giving `S(0) = (sum_i q_i)^2 = 0`.
///     That case never needed the `G = 0` term and is the control;
///  3. **it is equally alpha-independent when `S(0) != 0`** — 5.8e-17 Eh for a
///     block coefficient matrix (`S(0) = 6.503e-01`) and 3.1e-16 Eh for the
///     true GFN2 Klopman-Ohno shape (`S(0) = -2.156e-02`).
///
/// Statement 3 is the one that moved. Before the regularized `G = 0` term was
/// added (`ko_ewald::r3_ewald_g0_e1`), those two cases drifted at exactly the
/// slope of the *omitted* term, `dE/d(ln alpha) = -2 pi S(0)/V`: -1.489119e-03
/// and +4.937689e-05 Eh per ln alpha, matched to 1.5e-13 and 1.2e-11 relative.
/// The predicted slope is still computed and printed, so that historical
/// analysis stays readable and a regression is recognizable on sight.
///
/// Alpha-exactness alone does not pin *which* finite value the divergent sum
/// takes — any constant added to `E1_0` is equally alpha-exact. That is pinned
/// separately, against the definition, by
/// [`ewald_r3_tail_matches_the_truncated_lattice_sum`].
#[test]
fn ewald_r3_tail_carries_its_g0_term() {
    let a = 14.0;
    let lattice = orthorhombic_cell(a, a, a);
    let volume = lattice.volume();
    let positions: Vec<Vec3> = water_in_box().atoms.iter().map(|at| at.position).collect();
    // Converged GFN2 Mulliken charges of this cell (neutral to 2.8e-16).
    let q = vec![
        -0.570_232_241_724_244_9,
        0.284_529_416_919_546_9,
        0.285_702_824_804_698_3,
    ];
    assert!(
        q.iter().sum::<f64>().abs() < 1.0e-12,
        "the probe cell must be neutral"
    );

    // (1) the 1/r Ewald is exactly alpha-independent on a neutral cell.
    let system = water_in_box();
    let coulomb: Vec<f64> = ALPHA_SCAN
        .iter()
        .map(|&alpha| {
            ewald_coulomb_energy(
                &system,
                &q,
                scan_ewald(alpha),
                PeriodicElectrostatics::default(),
            )
            .expect("1/r Ewald")
            .total
        })
        .collect();
    let coulomb_spread = coulomb
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        - coulomb.iter().cloned().fold(f64::INFINITY, f64::min);
    eprintln!(
        "[phys] Ewald alpha independence, 1/r kernel: E={:.15} Eh, spread over alpha={coulomb_spread:.3e} Eh",
        coulomb[0]
    );
    assert!(
        coulomb_spread < 1.0e-14,
        "the 1/r Ewald split is not alpha-exact: spread {coulomb_spread:.3e} Eh"
    );

    // (2)/(3) the r^-3 kernel: alpha-exact iff S(0) = 0, otherwise the slope is
    // exactly the dropped G = 0 term.
    let eta = [0.461_493_f64, 0.405_771, 0.405_771];
    let mut ko = vec![vec![0.0_f64; 3]; 3];
    for (i, row) in ko.iter_mut().enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            let fav = 0.5 * (eta[i] + eta[j]);
            *c = -0.5 / (fav * fav);
        }
    }
    let cases: Vec<(&str, Vec<Vec<f64>>)> = vec![
        ("separable c_ij = 1", vec![vec![1.0_f64; 3]; 3]),
        (
            "block c_ij",
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 1.0],
                vec![0.0, 1.0, 1.0],
            ],
        ),
        ("GFN2 Klopman-Ohno c_ij", ko),
    ];

    for (label, coeff) in cases {
        let mut s0 = 0.0;
        for (i, row) in coeff.iter().enumerate() {
            for (j, c) in row.iter().enumerate() {
                s0 += q[i] * q[j] * c;
            }
        }
        let predicted_slope = -2.0 * std::f64::consts::PI * s0 / volume;

        let energies: Vec<f64> = ALPHA_SCAN
            .iter()
            .map(|&alpha| {
                r3_pair_ewald_energy_3d(&lattice, &positions, &q, &coeff, scan_ewald(alpha))
                    .expect("r^-3 Ewald")
                    .total
            })
            .collect();

        if s0.abs() < 1.0e-12 {
            let spread = energies.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                - energies.iter().cloned().fold(f64::INFINITY, f64::min);
            eprintln!(
                "[phys] Ewald alpha independence, r^-3 kernel [{label}]: S(0)={s0:.3e} -> E={:.14} Eh, spread over alpha={spread:.3e} Eh",
                energies[0]
            );
            assert!(
                spread < 1.0e-14,
                "the r^-3 Ewald split is not alpha-exact even at S(0)=0: spread {spread:.3e} Eh"
            );
            continue;
        }

        // Least-squares-free check: every consecutive pair must give the same slope.
        let mut worst_relative: f64 = 0.0;
        for k in 1..ALPHA_SCAN.len() {
            let slope = (energies[k] - energies[k - 1])
                / (ALPHA_SCAN[k].ln() - ALPHA_SCAN[k - 1].ln());
            worst_relative =
                worst_relative.max(((slope - predicted_slope) / predicted_slope).abs());
        }
        // The regularized G = 0 term (`ko_ewald::R3_EWALD_G0_LENGTH_BOHR`) is
        // now included, so the drift this test was written to characterize is
        // GONE: the r^-3 Ewald kernel is alpha-exact even when S(0) != 0. The
        // check is inverted accordingly — it now pins the FIX, and the
        // predicted slope is kept so the historical analysis stays readable.
        let mut spread = 0.0_f64;
        for k in 1..ALPHA_SCAN.len() {
            spread = spread.max((energies[k] - energies[0]).abs());
        }
        eprintln!(
            "[phys] Ewald alpha independence, r^-3 kernel [{label}]: S(0)={s0:.6e}  spread over alpha={spread:.3e} Eh  (before the G=0 fix this drifted at the predicted {predicted_slope:.6e} Eh per ln alpha; residual slope deviation now {worst_relative:.3e})"
        );
        assert!(
            spread < 1.0e-12 * energies[0].abs().max(1.0),
            "the r^-3 Ewald kernel still depends on alpha for {label}: spread {spread:.3e} Eh"
        );
    }
}

/// Probe cell shared by the `r^-3` convention tests: water in a 14 bohr cube
/// with its converged GFN2 Mulliken charges and the true Klopman-Ohno tail
/// coefficients `c_ij = -1 / (2 ((eta_i + eta_j)/2)^2)`.
fn r3_probe() -> (Lattice, Vec<Vec3>, Vec<f64>, Vec<Vec<f64>>, f64) {
    let a = 14.0;
    let lattice = orthorhombic_cell(a, a, a);
    let positions: Vec<Vec3> = water_in_box().atoms.iter().map(|at| at.position).collect();
    let q = vec![
        -0.570_232_241_724_244_9,
        0.284_529_416_919_546_9,
        0.285_702_824_804_698_3,
    ];
    let eta = [0.461_493_f64, 0.405_771, 0.405_771];
    let mut coeff = vec![vec![0.0_f64; 3]; 3];
    for (i, row) in coeff.iter_mut().enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            let fav = 0.5 * (eta[i] + eta[j]);
            *c = -0.5 / (fav * fav);
        }
    }
    let mut s0 = 0.0;
    for (i, row) in coeff.iter().enumerate() {
        for (j, c) in row.iter().enumerate() {
            s0 += q[i] * q[j] * c;
        }
    }
    (lattice, positions, q, coeff, s0)
}

/// Every image contribution to `1/2 sum_ij sum_L q_i q_j c_ij / |r_ij + L|^3`
/// out to `r_max`, sorted by distance and cumulatively summed, so the sharply
/// truncated lattice sum at any radius is one prefix lookup. No Ewald, no
/// reciprocal space: the thing the Ewald sum claims to be.
fn cumulative_direct_r3_sum(
    lattice_constant: f64,
    positions: &[Vec3],
    q: &[f64],
    coeff: &[Vec<f64>],
    r_max: f64,
) -> Vec<(f64, f64)> {
    let reach = (r_max / lattice_constant).ceil() as i64 + 1;
    let n = positions.len();
    let mut terms: Vec<(f64, f64)> = Vec::new();
    for lx in -reach..=reach {
        for ly in -reach..=reach {
            for lz in -reach..=reach {
                for i in 0..n {
                    for j in 0..n {
                        let d = Vec3::new(
                            positions[i].x - positions[j].x + lx as f64 * lattice_constant,
                            positions[i].y - positions[j].y + ly as f64 * lattice_constant,
                            positions[i].z - positions[j].z + lz as f64 * lattice_constant,
                        );
                        let r = d.norm2().sqrt();
                        if r <= 1.0e-12 || r >= r_max {
                            continue;
                        }
                        terms.push((r, 0.5 * q[i] * q[j] * coeff[i][j] / (r * r * r)));
                    }
                }
            }
        }
    }
    terms.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite distances"));
    let mut acc = 0.0;
    for t in terms.iter_mut() {
        acc += t.1;
        t.1 = acc;
    }
    terms
}

/// **The `r^-3` Ewald sum is the truncated real-space lattice sum it claims to
/// be, and nothing else.**
///
/// [`ewald_r3_tail_carries_its_g0_term`] pins that the regularized `G = 0` term
/// makes the split alpha-exact. That alone does not pin *which* finite value the
/// divergent sum takes: any constant added to `E1_0` is equally alpha-exact.
/// This test pins the constant, by comparing against the definition.
///
/// The convention is xtb's: the tail is summed over the ball of radius
/// `real_cutoff`. So
///
/// ```text
/// E_ewald(Rc)  ==  1/2 sum_ij sum_{0 < |r_ij + L| < Rc} q_i q_j c_ij / |r_ij+L|^3
/// ```
///
/// up to the boundary-commensurability wobble of a sharp spherical cut, which
/// the smooth `I(Rc)` replaces by its average. That wobble is what the sweep
/// over `Rc` averages away; it is also exactly why the analytic form is used
/// rather than a literal truncation (a literal one is not differentiable in the
/// cell, so it would have no usable stress).
///
/// Also checked: the residual `Rc` dependence obeys `dE/d(ln Rc) = +2 pi S(0)/V`
/// exactly, which is the honest, irreducible signature of a log-divergent sum.
#[test]
fn ewald_r3_tail_matches_the_truncated_lattice_sum() {
    let (lattice, positions, q, coeff, s0) = r3_probe();
    let volume = lattice.volume();
    let alpha = 0.30;

    let ewald_at = |rc: f64| {
        r3_pair_ewald_energy_3d(
            &lattice,
            &positions,
            &q,
            &coeff,
            EwaldOptions {
                alpha,
                real_cutoff: rc,
                reciprocal_cutoff: 6.0,
            },
        )
        .expect("r^-3 Ewald")
    };

    // A sharp spherical cut is a staircase in Rc: whole shells of images enter
    // at once, so the residual is a sawtooth of amplitude ~4e-4 Eh here. The
    // convention is the staircase's mean, so the comparison has to average over
    // a range covering many shells, not a single radius.
    let cumulative = cumulative_direct_r3_sum(14.0, &positions, &q, &coeff, 60.0);
    let direct_at = |rc: f64| -> f64 {
        let idx = cumulative.partition_point(|&(r, _)| r < rc);
        if idx == 0 {
            0.0
        } else {
            cumulative[idx - 1].1
        }
    };

    let mut residuals = Vec::new();
    let mut rc = 20.0_f64;
    while rc <= 55.0 + 1.0e-9 {
        residuals.push(direct_at(rc) - ewald_at(rc).total);
        rc += 0.01;
    }
    let n = residuals.len() as f64;
    let mean = residuals.iter().sum::<f64>() / n;
    let rms = (residuals.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
    let k0 = ewald_at(30.0).k0;
    // What a factor-of-e error in the convention length would cost. This is the
    // scale the mean has to beat for the test to say anything about the
    // convention at all.
    let discrimination = (2.0 * std::f64::consts::PI * s0 / volume).abs();
    eprintln!(
        "[phys] r^-3 Ewald vs truncated lattice sum (Rc 20..55 bohr, {} samples): mean residual={mean:.3e} Eh, sawtooth rms={rms:.3e} Eh; k0 at Rc=30 is {k0:.6e} Eh; an e-fold convention error would be {discrimination:.3e} Eh",
        residuals.len()
    );
    assert!(
        mean.abs() < 0.25 * discrimination,
        "the r^-3 Ewald G=0 convention does not reproduce the truncated lattice sum: \
         mean residual {mean:.3e} Eh, while an e-fold error in the convention length \
         would be {discrimination:.3e} Eh"
    );

    // The residual Rc dependence is exactly the log law of the divergent sum.
    let predicted = 2.0 * std::f64::consts::PI * s0 / volume;
    let (lo, hi) = (24.0_f64, 36.0_f64);
    let measured = (ewald_at(hi).total - ewald_at(lo).total) / (hi.ln() - lo.ln());
    let relative = ((measured - predicted) / predicted).abs();
    eprintln!(
        "[phys] r^-3 Ewald cutoff law: dE/d(ln Rc)={measured:.9e} Eh, predicted 2 pi S(0)/V={predicted:.9e} Eh, relative deviation={relative:.3e}"
    );
    assert!(
        relative < 1.0e-9,
        "the r^-3 cutoff dependence is not 2 pi S(0)/V: relative deviation {relative:.3e}"
    );
}

/// Energy and potential of the `r^-3` kernel stay each other's derivatives once
/// the `G = 0` term is in: `E = 1/2 q . V` must hold including `k0`, or the SCF
/// would converge to a stationary point of something other than the energy it
/// reports.
#[test]
fn ewald_r3_energy_is_half_charge_times_potential() {
    let (lattice, positions, q, coeff, _s0) = r3_probe();
    let mut worst = 0.0_f64;
    for alpha in ALPHA_SCAN {
        let ewald = scan_ewald(alpha);
        let energy = r3_pair_ewald_energy_3d(&lattice, &positions, &q, &coeff, ewald)
            .expect("r^-3 Ewald energy")
            .total;
        let pot = r3_pair_ewald_potentials_3d(&lattice, &positions, &q, &coeff, ewald)
            .expect("r^-3 Ewald potential");
        let half_qv = 0.5 * q.iter().zip(pot.iter()).map(|(a, b)| a * b).sum::<f64>();
        worst = worst.max((energy - half_qv).abs());
    }
    eprintln!("[phys] r^-3 Ewald E - 0.5 q.V over the alpha scan: max {worst:.3e} Eh");
    assert!(
        worst < 1.0e-14,
        "the r^-3 Ewald energy and potential disagree: max |E - 0.5 q.V| {worst:.3e} Eh"
    );
}

// ===========================================================================
// 11. Spin electron-count consistency
// ===========================================================================

/// For a spin-polarized open-shell run the alpha/beta electron counts must
/// reproduce the requested number of unpaired electrons, and the Mulliken shell
/// magnetizations must sum to the same number.
///
/// Measured: H2O+ doublet `|n_a - n_b - 1| = 0.0` and
/// `|sum m_shell - 1| = 8.9e-16`; O2 triplet `|n_a - n_b - 2| = 0.0` and
/// `|sum m_shell - 2| = 8.9e-16`. In both cases `|n_a + n_b - nelec| = 0.0`.
#[test]
fn spin_electron_count_consistency() {
    let m = model();
    let spin = SpinPolarizationOptions {
        enabled: true,
        parameters: SpinPolarizationParameters::bundled_spin_gfn2()
            .expect("bundled spin constants must parse"),
    };
    let oxygen = PeriodicSystem::new(
        vec![atom(8, 0.0, 0.0, 0.0), atom(8, 2.282_0, 0.0, 0.0)],
        None,
    );

    let cases: Vec<(&str, PeriodicSystem, f64, usize)> = vec![
        ("H2O+ doublet", water(), 1.0, 1),
        ("O2 triplet", oxygen, 0.0, 2),
    ];

    for (label, system, charge, uhf) in cases {
        let mut options = tight_electronic();
        options.charge = charge;
        options.unpaired_electrons = Some(uhf);
        options.spin_polarization = spin.clone();
        let result = run_scc(&system, &m, options);

        let spin_count = result.n_alpha - result.n_beta;
        let count_error = (spin_count - uhf as f64).abs();
        let magnetization: f64 = result.spin_shell_magnetizations.iter().sum();
        let magnetization_error = (magnetization - uhf as f64).abs();
        let total_error = (result.n_alpha + result.n_beta - result.nelec).abs();

        eprintln!(
            "[phys] spin counts [{label}]: n_a={:.12} n_b={:.12} n_a-n_b={spin_count:.12} (target {uhf})  |err|={count_error:.3e}  sum m_shell={magnetization:.12} |err|={magnetization_error:.3e}  |n_a+n_b-nelec|={total_error:.3e}  E_spinpol={:.3e} Eh",
            result.n_alpha, result.n_beta, result.spin_polarization_energy
        );

        assert_eq!(
            result.unpaired_electrons, uhf,
            "{label}: reported unpaired-electron count"
        );
        assert_eq!(
            result.spin_multiplicity,
            uhf + 1,
            "{label}: reported multiplicity"
        );
        assert!(
            count_error < 1.0e-10,
            "{label}: n_alpha - n_beta = {spin_count} != {uhf} (error {count_error:.3e})"
        );
        assert!(
            total_error < 1.0e-10,
            "{label}: n_alpha + n_beta != nelec (error {total_error:.3e})"
        );
        assert!(
            magnetization_error < 1.0e-10,
            "{label}: shell magnetizations sum to {magnetization}, expected {uhf} (error {magnetization_error:.3e})"
        );
        assert!(
            result.spin_polarization_energy < 0.0,
            "{label}: spin-polarization energy should stabilize the open shell, got {:.3e} Eh",
            result.spin_polarization_energy
        );
    }
}

// ===== TEMPORARY DIAGNOSTIC (remove before finishing) =====
#[test]
fn tmp_alpha_channel_breakdown() {
    let base = model();
    let system = water_in_box();
    let labels = [
        "total", "isotropic_scc", "third_order", "aes", "d4", "repulsion", "electronic", "entropy",
    ];
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); labels.len()];
    for alpha in ALPHA_SCAN {
        let m = base.clone().with_ewald(scan_ewald(alpha));
        let r = run_scc(&system, &m, tight_electronic());
        let vals = [
            r.total_energy,
            r.isotropic_scc_energy,
            r.third_order_energy,
            r.aes_energy,
            r.d4_energy,
            r.repulsion_energy,
            r.electronic_energy,
            r.electronic_entropy_term,
        ];
        for (c, v) in cols.iter_mut().zip(vals.iter()) {
            c.push(*v);
        }
    }
    for (label, col) in labels.iter().zip(cols.iter()) {
        let hi = col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo = col.iter().cloned().fold(f64::INFINITY, f64::min);
        eprintln!("[tmp] {label:<14} spread={:.4e}   first={:.12}", hi - lo, col[0]);
    }

    // Same scan with AES switched off in the SCF.
    let mut noaes = Vec::new();
    let mut noaes_iso = Vec::new();
    for alpha in ALPHA_SCAN {
        let m = base.clone().with_ewald(scan_ewald(alpha));
        let mut opts = tight_electronic();
        opts.enable_aes_scf = false;
        let r = run_scc(&system, &m, opts);
        noaes.push(r.total_energy);
        noaes_iso.push(r.isotropic_scc_energy);
    }
    for (label, col) in [("NOAES total", &noaes), ("NOAES iso_scc", &noaes_iso)] {
        let hi = col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo = col.iter().cloned().fold(f64::INFINITY, f64::min);
        eprintln!("[tmp] {label:<14} spread={:.4e}   first={:.12}", hi - lo, col[0]);
    }
    for (a, e) in ALPHA_SCAN.iter().zip(noaes.iter()) {
        eprintln!("[tmp]   noaes alpha={a:.2}: {e:.14}");
    }
}

// ---------------------------------------------------------------------------
// 12. analytic third derivatives: translation sum rule of the FULL relaxed
//     tensor (response + D4 pair + D4 ATM + AES, everything on)
// ---------------------------------------------------------------------------

/// `sum_atoms E^{(3a+axis), b, c} = 0`: contracting ANY index of the exact
/// third-derivative tensor with a rigid translation must vanish, because a
/// rigid translation changes nothing. The module tests pin this for the
/// SCC-only tensor; this is the first pin for the COMPLETE relaxed tensor
/// with the CPHF response, both D4 charge responses (pair + three-body) and
/// the full AES block assembled together — the cancellation runs across every
/// term class at once, so a translation-variant error in any one of them
/// breaks it.
#[test]
fn relaxed_third_derivative_translation_sum_rule_all_terms() {
    use gfn2_rs_core::third_derivatives::{
        compute_third_derivatives, third_index, ThirdDerivativeOptions, ThirdDerivativeRequest,
    };
    let model = model();
    let system = water();
    let mut options = ElectronicOptions::default();
    options.enable_d4 = true;
    options.enable_d4_atm = true;
    options.enable_aes_scf = true;
    options.charge_tolerance = 1.0e-12;
    let electronic = run_electronic_core(&system, &model, options).unwrap();
    assert!(electronic.converged);
    let mut third = ThirdDerivativeOptions::all_available();
    third.electronic.include_response = true;
    third.electronic.include_d4 = true;
    third.electronic.include_aes = true;
    third.classical.include_d4 = true;
    third.classical.d4 = {
        let mut d4 = gfn2_rs_core::dispersion::default_d4_options_from_system(&system);
        d4.enabled = true;
        d4.native_reference_enabled = true;
        d4.atm_enabled = true;
        d4
    };
    let result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        third,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap();
    let packed = result.tensor.as_ref().unwrap();
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut max_abs = 0.0_f64;
    for v in packed.iter() {
        max_abs = max_abs.max(v.abs());
    }
    let mut worst = 0.0_f64;
    for axis in 0..3 {
        for b in 0..ndim {
            for c in 0..ndim {
                let mut sum = 0.0;
                for atom in 0..nat {
                    sum += packed[third_index(ndim, 3 * atom + axis, b, c)];
                }
                worst = worst.max(sum.abs());
            }
        }
    }
    println!(
        "[phys] relaxed E^xyz (all terms): max |entry| {max_abs:.3e}, translation sum rule \
         residual {worst:.3e}"
    );
    // Measured 1.204e-11 on entries of order 1.8 — eleven orders of
    // cancellation across every term class at once.
    assert!(
        worst < 1.0e-9,
        "full relaxed third derivative violates the translation sum rule: {worst:.3e}"
    );
}

// ---------------------------------------------------------------------------
// 13. fully-analytic NN-xTB Hessian: acoustic sum rule and the zero-shift
//     reduction
// ---------------------------------------------------------------------------

/// A small NN calculator over the full v0.5.0 learning schema. `magnitude`
/// scales the randomized final head layers; 0.0 leaves them at their
/// zero-initialized values, which makes the parameter shift IDENTICALLY zero
/// for every geometry.
fn physics_nn_calculator(magnitude: f64) -> gfn2_rs_core::nn::calculator::NnCalculator {
    use gfn2_rs_core::nn::heads::HeadStack;
    use gfn2_rs_core::nn::mace::{MaceConfig, MaceEncoder};
    use gfn2_rs_core::nn::overlay::LearnSchema;
    use gfn2_rs_core::nn::rng::Pcg32;
    let base = Gfn2Parameters::bundled_gfn2().unwrap();
    let mut config = MaceConfig::tiny();
    config.channels = 4;
    config.l_max = 1;
    config.layers = 1;
    config.nu_max = 2;
    let encoder = MaceEncoder::new(config).unwrap();
    // The fully-analytic NN Hessian covers `nn::hessian_analytic::IMPLEMENTED_HEADS`
    // and errors loudly on anything else. The whole shipped schema is covered as
    // of the `atom.rcov` Eq. 25 families, so these fixtures use it unfiltered --
    // an earlier revision had to drop `atom.rcov` here. `hessian_analytic`'s own
    // coverage test is what keeps that true; this one would fail on the guard's
    // error if a head ever fell back out.
    let schema = LearnSchema::default_v050();
    let heads = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
    let scales = schema.denorm_scales(&base).unwrap();
    let mut rng = Pcg32::new(2026, 99);
    let mut weights = encoder.init_params(&mut rng).unwrap();
    heads.init_params(&mut weights, &mut rng).unwrap();
    if magnitude != 0.0 {
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * magnitude;
            }
        }
    }
    gfn2_rs_core::nn::calculator::NnCalculator {
        encoder,
        heads,
        schema,
        scales,
        weights,
        base,
        train_elements: None,
    }
}

/// Acoustic sum rule of the fully-analytic NN Hessian at a genuinely nonzero
/// parameter shift, asserted separately for the TOTAL and for the NN
/// CORRECTION alone (`H_NN - H_fixed`). The correction assembles the encoder
/// Jacobian and curvature, five head families of frozen mixed/second blocks
/// and two CPHF response folds; every one of those pieces is built from
/// pair/triple walks and edge features that depend only on interatomic
/// vectors, so the correction must be translation invariant BY ITSELF - a
/// violation localizes a translation-variant term (an absolute-position leak)
/// that agreement-with-FD tests cannot see, because the FD reference would
/// share it.
#[test]
fn nn_analytic_hessian_acoustic_sum_rule() {
    let calc = physics_nn_calculator(300.0);
    let template = Gfn2PbcModel::new(calc.base.clone());
    let system = water();
    let mut options = ElectronicOptions::default();
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    let eval = calc.evaluate(&system, &template, &options).unwrap();
    assert!(!eval.used_fallback);
    let h_nn = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
        &calc, &system, &template, &options, &eval,
    )
    .unwrap();
    let zero = physics_nn_calculator(0.0);
    let eval0 = zero.evaluate(&system, &template, &options).unwrap();
    let h_fixed = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
        &zero, &system, &template, &options, &eval0,
    )
    .unwrap();
    let nat = system.atoms.len();
    let asr = |h: &Matrix| -> f64 { acoustic_sum_rule_residual(h, nat) };
    let mut corr = Matrix::zeros(h_nn.rows(), h_nn.cols());
    let mut corr_scale = 0.0_f64;
    for a in 0..h_nn.rows() {
        for b in 0..h_nn.cols() {
            corr[(a, b)] = h_nn[(a, b)] - h_fixed[(a, b)];
            corr_scale = corr_scale.max(corr[(a, b)].abs());
        }
    }
    let total = asr(&h_nn);
    let correction = asr(&corr);
    println!(
        "[phys] NN analytic Hessian acoustic sum rule: total {total:.3e}, correction alone \
         {correction:.3e} (correction scale {corr_scale:.3e})"
    );
    assert!(
        corr_scale > 1.0e-4,
        "shift too small for the correction test to mean anything: {corr_scale:.3e}"
    );
    assert!(total < 1.0e-6, "NN Hessian acoustic sum rule: {total:.3e}");
    assert!(
        correction < 1.0e-6,
        "NN correction violates translation invariance on its own: {correction:.3e}"
    );
}

/// The fully-analytic NN Hessian is BIT-IDENTICAL across repeated calls.
///
/// Its dominant cost, `encoder_jacobian_and_curvature`, walks the `3N`
/// direction columns on the rayon pool. That is safe only because each column
/// is independent and the section BUILDS a list rather than reducing one — it
/// concatenates in index order, so unlike the crate's chunked reduction walkers
/// (see `defaults::run_inner_sections_serially`, which documents exactly this
/// distinction) no sum is reassociated and the worker count is not an input to
/// the answer.
///
/// That argument is structural, and structural arguments are what this suite
/// exists to stop trusting on their own: if any part of the parallel walk ever
/// acquired a scheduling-dependent reduction, or shared a scratch buffer
/// between columns, the result would wobble in the last bits from run to run
/// while every agreement-with-FD test in this file still passed at its
/// tolerance. Two calls, one `assert_eq!` on the raw bits — the cheapest probe
/// that can see it.
#[test]
fn nn_analytic_hessian_is_bitwise_reproducible() {
    let calc = physics_nn_calculator(300.0);
    let template = Gfn2PbcModel::new(calc.base.clone());
    let system = water();
    let mut options = ElectronicOptions::default();
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    let eval = calc.evaluate(&system, &template, &options).unwrap();
    assert!(!eval.used_fallback, "zero shift would make this vacuous");
    let first = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
        &calc, &system, &template, &options, &eval,
    )
    .unwrap();
    let second = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
        &calc, &system, &template, &options, &eval,
    )
    .unwrap();
    let mut scale = 0.0_f64;
    for a in 0..first.rows() {
        for b in 0..first.cols() {
            scale = scale.max(first[(a, b)].abs());
            assert_eq!(
                first[(a, b)].to_bits(),
                second[(a, b)].to_bits(),
                "NN analytic Hessian is not bitwise reproducible at ({a}, {b}): \
                 {:.17e} vs {:.17e}",
                first[(a, b)],
                second[(a, b)]
            );
        }
    }
    assert!(
        scale > 1.0e-3,
        "Hessian is degenerate, so the comparison proves nothing: {scale:.3e}"
    );
    println!("[phys] NN analytic Hessian bitwise reproducible (scale {scale:.3e})");
}

/// With zero-initialized final head layers the parameter shift is identically
/// zero for EVERY geometry, so the encoder Jacobian, its curvature and all
/// mixed/second blocks vanish and the fully-analytic NN Hessian must reduce
/// to the plain fixed-parameter analytic Hessian - not approximately, but to
/// the last addition.
#[test]
fn nn_analytic_hessian_zero_shift_reduces_to_gfn2() {
    let calc = physics_nn_calculator(0.0);
    let template = Gfn2PbcModel::new(calc.base.clone());
    let system = water();
    let mut options = ElectronicOptions::default();
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    let eval = calc.evaluate(&system, &template, &options).unwrap();
    let h_nn = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
        &calc, &system, &template, &options, &eval,
    )
    .unwrap();
    let gfn2 = compute_hessian(
        &system,
        &eval.overlaid_model,
        &eval.electronic,
        HessianOptions {
            include_fixed_charge: true,
            include_d4: options.enable_d4,
            include_aes_frozen: options.enable_aes_scf,
            include_cphf_response: true,
            include_direct_pulay: true,
            electronic_options: Some(options.clone()),
            // Match the NN path's CPHF settings (it tightens to 1e-10/300 so
            // its captured response can seed the third-derivative context):
            // the invariant under test is that a zero shift reduces to the
            // SAME assembly, not that two different CG tolerances agree.
            cphf: gfn2_rs_core::cphf::CphfOptions {
                tol: 1.0e-10,
                max_iter: 300,
            },
            ..HessianOptions::default()
        },
    )
    .unwrap();
    let mut worst = 0.0_f64;
    for a in 0..h_nn.rows() {
        for b in 0..h_nn.cols() {
            // analytic_hessian symmetrizes its output; compare against the
            // symmetrized GFN2 matrix so the comparison is exact.
            let g = 0.5 * (gfn2.hessian[(a, b)] + gfn2.hessian[(b, a)]);
            worst = worst.max((h_nn[(a, b)] - g).abs());
        }
    }
    println!("[phys] NN analytic Hessian zero-shift reduction: max diff {worst:.3e}");
    assert!(
        worst < 1.0e-13,
        "zero parameter shift must reduce to the GFN2 Hessian exactly: {worst:.3e}"
    );
}

// ---------------------------------------------------------------------------
// 14. per-axis periodicity: slabs and wires are not crystals
// ---------------------------------------------------------------------------

/// An H2 layer with 12 bohr in-plane spacing and `c` bohr along z.
fn h2_layer(c: f64, periodic: [bool; 3]) -> PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::new(0.0, 0.0, c),
        ),
        periodic,
    )
    .expect("layer cell is non-singular");
    PeriodicSystem::new(
        vec![atom(1, 0.0, 0.0, 0.0), atom(1, 0.0, 0.0, 1.4)],
        Some(lattice),
    )
}

/// A slab and the same slab treated as a crystal with a large vacuum gap must
/// agree, because the images the 3D treatment adds are too far away to matter.
///
/// H2 rather than water on purpose: a 3D periodic array of dipoles carries a
/// depolarization term that falls off only as `1/V`, so a polar molecule would
/// measure the tinfoil convention rather than the vacuum separation. H2 is
/// non-polar and its atomic charges vanish by symmetry, so every Ewald term is
/// identically zero on both sides and the agreement is exact rather than
/// merely close. What this pins is that the two dimensionalities assemble the
/// same short-range terms and enumerate the same images, plus the stress
/// masking below. The polar case is
/// [`slab_energy_is_independent_of_the_vacuum_thickness`].
#[test]
fn slab_energy_matches_3d_with_large_vacuum() {
    let m = model();
    let vacuum = 113.0; // 60 angstrom
    let slab = h2_layer(vacuum, [true, true, false]);
    let crystal = h2_layer(vacuum, [true, true, true]);

    let a = run_gradient(&slab, &m, grad_options(tight_electronic(), true));
    let b = run_gradient(&crystal, &m, grad_options(tight_electronic(), true));

    let de = (a.total_energy - b.total_energy).abs();
    let df = a
        .gradient
        .iter()
        .zip(b.gradient.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max);
    println!("[phys] slab vs 3D with {vacuum:.0} bohr of vacuum: dE {de:.3e} Eh, dF {df:.3e}");
    assert!(de < 1.0e-6, "slab and 3D energies differ by {de:.3e} Eh");
    assert!(df < 1.0e-6, "slab and 3D gradients differ by {df:.3e}");

    // The 3D stress has a non-zero zz component (compressing the vacuum does
    // change the energy, because it moves the images closer); the slab's is
    // masked away, because that is not a degree of freedom of a slab.
    let (masked, was_masked) = mask_stress_to_periodic_axes(a.stress, [true, true, false]);
    for row in 0..3 {
        for col in 0..3 {
            if row == 2 || col == 2 {
                assert_eq!(
                    masked[row][col], 0.0,
                    "masked stress must vanish at [{row}][{col}]"
                );
            } else {
                assert_eq!(masked[row][col], a.stress[row][col], "[{row}][{col}]");
            }
        }
    }
    println!(
        "[phys] slab stress zz before masking {:.3e} Eh/bohr^3 (masked away: {was_masked})",
        a.stress[2][2]
    );
}

/// A polar layer in a cell periodic in x and y only: its energy must not
/// depend on how much vacuum the input file left along z.
///
/// This is the property the 2D treatment exists for, and it is a sharp test
/// rather than a convergence one, because a Yeh-Berkowitz correction that is
/// right removes the vacuum dependence exactly rather than making it small.
/// Treating the same layer as a crystal keeps the dependence, because a 3D
/// periodic stack of dipole layers goes on interacting however far apart the
/// layers are; the test prints that number so the reason for the separate 2D
/// path is on the record.
///
/// This caught a real defect. The anisotropic-electrostatics slab correction
/// used the full cell dipole `M^q + M^mu`, while the AES Ewald sum it corrects
/// deliberately leaves charge-charge to the Coulomb path, which applies its own
/// `(M^q)^2` correction. The extra copy is proportional to `1/V`, so the total
/// energy of this layer drifted 1.4e-4 hartree per doubling of the vacuum and
/// halved with every further doubling instead of settling. See
/// `aes::slab_normal_moments`.
#[test]
fn slab_energy_is_independent_of_the_vacuum_thickness() {
    let m = model();
    let layer = |c: f64, periodic: [bool; 3]| {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, c),
            ),
            periodic,
        )
        .expect("layer cell is non-singular");
        let mut system = water();
        system.lattice = Some(lattice);
        system
    };

    // Four thicknesses, not two: a 1/c residual is only obvious against a
    // reference far enough away, and a term that happened to cancel between
    // one pair would show up against another.
    let reference = run_scc(&layer(60.0, [true, true, false]), &m, tight_electronic());
    let mut slab_drift = 0.0_f64;
    for c in [120.0, 240.0, 480.0] {
        let r = run_scc(&layer(c, [true, true, false]), &m, tight_electronic());
        slab_drift = slab_drift.max((r.total_energy - reference.total_energy).abs());
    }

    let crystal_thin = run_scc(&layer(60.0, [true, true, true]), &m, tight_electronic());
    let crystal_thick = run_scc(&layer(120.0, [true, true, true]), &m, tight_electronic());
    let crystal_drift = (crystal_thin.total_energy - crystal_thick.total_energy).abs();

    println!(
        "[phys] vacuum 60 -> 480 bohr: slab drifts {slab_drift:.3e} Eh; the same layer as a \
         crystal drifts {crystal_drift:.3e} Eh on one doubling"
    );
    assert!(
        slab_drift < 1.0e-10,
        "a 2D-periodic energy must not depend on the vacuum thickness: {slab_drift:.3e} Eh"
    );
    assert!(
        crystal_drift > 1.0e-5,
        "the 3D treatment of a polar layer is expected to depend on the vacuum thickness; \
         measured {crystal_drift:.3e} Eh"
    );
}

/// The D4 cutoff follows whether the cell is periodic at all, not whether it is
/// periodic in all three directions.
///
/// A slab used to be given the molecular 60 bohr cutoff, which is a shorter
/// dispersion sum over what is still an infinite lattice.
#[test]
fn d4_cutoff_is_the_periodic_one_for_a_slab_and_a_wire() {
    let molecular = gfn2_rs_core::default_d4_options_from_system(&water()).cutoff;
    let crystal = gfn2_rs_core::default_d4_options_from_system(&h2_layer(30.0, [true, true, true]))
        .cutoff;
    let slab =
        gfn2_rs_core::default_d4_options_from_system(&h2_layer(30.0, [true, true, false])).cutoff;
    let wire =
        gfn2_rs_core::default_d4_options_from_system(&h2_layer(30.0, [true, false, false])).cutoff;
    println!(
        "[phys] D4 cutoffs: molecule {molecular}, crystal {crystal}, slab {slab}, wire {wire}"
    );
    assert_eq!(crystal, slab, "a slab is periodic and needs the periodic sum");
    assert_eq!(crystal, wire, "a wire is periodic and needs the periodic sum");
    assert!(
        crystal > molecular,
        "the periodic cutoff must be the longer one"
    );
    // A cell whose every axis is switched off is a molecule in a box.
    let boxed =
        gfn2_rs_core::default_d4_options_from_system(&h2_layer(30.0, [false; 3])).cutoff;
    assert_eq!(boxed, molecular);
}

// ---------------------------------------------------------------------------
// 15. cell relaxation
// ---------------------------------------------------------------------------

fn cell_opt_options(mode: gfn2_rs_core::CellRelaxation, max_iter: usize) -> LbfgsOptions {
    LbfgsOptions {
        cell_relaxation: mode,
        stress_tolerance: 1.0e-7,
        gradient_tolerance: 1.0e-5,
        max_iter,
        ..LbfgsOptions::default()
    }
}

/// A hydrogen wire relaxed from two different lattice constants must land on
/// the same one, with the stress along its periodic axis gone and the two
/// vacuum axes untouched.
///
/// Agreement between two starting points, rather than a guess about which way
/// the cell should move: the relaxed lattice constant is a property of the
/// system, so an optimizer that reaches it from above and from below is doing
/// the right thing whatever direction that turns out to be. (Measured, GFN2
/// pulls this fixture in, not out: 4.2 and 2.6 bohr both settle near 3.19.)
///
/// One periodic axis on purpose: the mask then leaves exactly one strain free,
/// so the test says something sharp about which degree of freedom moved. The
/// same fixture as a fully periodic cell would also relax the 14 bohr
/// transverse spacing, which is a different and much slower question.
#[test]
fn cell_relaxation_finds_the_same_wire_lattice_constant_from_either_side() {
    let m = model();
    let wire = |a: f64| {
        let mut system = h2_chain(a);
        system.lattice = Some(
            Lattice::new(
                Mat3::from_columns(
                    Vec3::new(a, 0.0, 0.0),
                    Vec3::new(0.0, 14.0, 0.0),
                    Vec3::new(0.0, 0.0, 14.0),
                ),
                [true, false, false],
            )
            .expect("wire cell is non-singular"),
        );
        system
    };

    let mut relaxed = Vec::new();
    for a0 in [4.2, 2.6] {
        let system = wire(a0);
        let start = run_gradient(&system, &m, grad_options(tight_electronic(), true));
        let result = gfn2_rs_core::lbfgs_optimize(
            &system,
            &m,
            grad_options(tight_electronic(), true),
            cell_opt_options(gfn2_rs_core::CellRelaxation::Full, 60),
        )
        .expect("wire cell relaxation");
        let cell = result.system.lattice.as_ref().expect("cell").cell;
        println!(
            "[phys] wire relaxation from a = {a0}: -> {:.6} bohr, E {:.10} -> {:.10} Eh, \
             sigma_xx {:.3e} -> {:.3e}, converged {} in {} iterations",
            cell.col[0].x,
            start.total_energy,
            result.energy,
            start.stress[0][0],
            result.stress[0][0],
            result.converged,
            result.iterations
        );
        assert!(
            result.energy < start.total_energy,
            "relaxation from {a0} must lower the energy: {:.10} -> {:.10}",
            start.total_energy,
            result.energy
        );
        assert!(
            result.max_stress <= 1.0e-7,
            "the free stress component must be relaxed away, left {:.3e}",
            result.max_stress
        );
        // The two vacuum axes are untouched, exactly.
        assert_eq!(cell.col[1], Vec3::new(0.0, 14.0, 0.0));
        assert_eq!(cell.col[2], Vec3::new(0.0, 0.0, 14.0));
        relaxed.push((cell.col[0].x, result.energy));
    }

    let (a_from_above, e_from_above) = relaxed[0];
    let (a_from_below, e_from_below) = relaxed[1];
    let spread = (a_from_above - a_from_below).abs();
    println!(
        "[phys] relaxed wire lattice constant: {a_from_above:.8} from above, \
         {a_from_below:.8} from below, spread {spread:.3e} bohr"
    );
    assert!(
        spread < 1.0e-3,
        "the relaxed lattice constant must not depend on where the optimization started: \
         {a_from_above:.8} vs {a_from_below:.8} bohr"
    );
    assert!(
        (e_from_above - e_from_below).abs() < 1.0e-7,
        "the two relaxations must reach the same energy: {e_from_above:.10} vs \
         {e_from_below:.10} Eh"
    );
    // And the answer really did move: neither starting point was the minimum.
    assert!((a_from_above - 4.2).abs() > 0.1 && (a_from_below - 2.6).abs() > 0.1);
}

/// The fixed-volume mode holds the volume while it changes the shape.
#[test]
fn fixed_volume_cell_relaxation_preserves_the_volume() {
    let m = model();
    // A 3D cell that is NOT at its optimum shape: the two transverse axes
    // differ, so there is a shape gradient to follow.
    let system = PeriodicSystem::new(
        vec![atom(1, 0.0, 0.0, 0.0), atom(1, 1.4, 0.0, 0.0)],
        Some(orthorhombic_cell(5.4, 11.0, 13.0)),
    );
    let volume0 = system.lattice.as_ref().expect("cell").volume();

    let result = gfn2_rs_core::lbfgs_optimize(
        &system,
        &m,
        grad_options(tight_electronic(), true),
        cell_opt_options(gfn2_rs_core::CellRelaxation::FixedVolume, 12),
    )
    .expect("fixed-volume relaxation");

    let volume = result.system.lattice.as_ref().expect("cell").volume();
    let relative = (volume - volume0).abs() / volume0;
    println!(
        "[phys] fixed-volume relaxation: V {volume0:.8} -> {volume:.8} bohr^3 (relative \
         {relative:.3e}), E {:.10} Eh after {} iterations",
        result.energy, result.iterations
    );
    assert!(
        relative < 1.0e-12,
        "the volume must be held exactly, drifted {relative:.3e}"
    );
    // The shape did move, or the test proves nothing about the constraint.
    let cell = result.system.lattice.as_ref().expect("cell").cell;
    let moved = (0..3)
        .map(|k| (cell.col[k] - system.lattice.as_ref().unwrap().cell.col[k]).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        moved > 1.0e-4,
        "the shape must actually have changed; largest cell-vector move {moved:.3e} bohr"
    );
}

/// Relaxing the cell must not change what a fixed-cell optimization does.
///
/// The Cartesian parameter space was rewritten to sit under the same
/// abstraction as the cell space; this pins that the rewrite is a refactor.
/// Bit-exact, not approximate: the arithmetic on the atomic block is the same
/// sequence of IEEE operations it always was.
#[test]
fn fixed_cell_optimization_is_unchanged_by_the_cell_parameter_space() {
    let m = model();
    let system = water();
    let options = LbfgsOptions {
        max_iter: 6,
        gradient_tolerance: 1.0e-8,
        ..LbfgsOptions::default()
    };
    let result = gfn2_rs_core::lbfgs_optimize(
        &system,
        &m,
        grad_options(tight_electronic(), false),
        options.clone(),
    )
    .expect("molecular optimization");
    // Explicitly asking for the default must give the identical trajectory.
    let explicit = gfn2_rs_core::lbfgs_optimize(
        &system,
        &m,
        grad_options(tight_electronic(), false),
        LbfgsOptions {
            cell_relaxation: gfn2_rs_core::CellRelaxation::Fixed,
            ..options
        },
    )
    .expect("molecular optimization");
    assert_eq!(result.history.len(), explicit.history.len());
    for (a, b) in result.history.iter().zip(explicit.history.iter()) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits(), "iteration {}", a.iteration);
        assert_eq!(a.gradient_max.to_bits(), b.gradient_max.to_bits());
        assert_eq!(a.stress_max, 0.0, "a fixed cell reports no stress");
    }
    assert_eq!(result.energy.to_bits(), explicit.energy.to_bits());
    println!(
        "[phys] fixed-cell trajectory reproduced bit-for-bit over {} iterations",
        result.history.len()
    );
}

/// Cell relaxation is refused where it cannot be defined or has not been
/// validated, by name rather than by silently doing nothing.
#[test]
fn cell_relaxation_is_refused_where_it_has_no_meaning() {
    let m = model();
    // A molecule has no cell.
    let err = gfn2_rs_core::lbfgs_optimize(
        &water(),
        &m,
        grad_options(tight_electronic(), false),
        cell_opt_options(gfn2_rs_core::CellRelaxation::Full, 1),
    )
    .expect_err("a molecule has no cell to relax")
    .to_string();
    assert!(err.contains("needs a periodic cell"), "{err}");

    // A slab has no meaningful volume to hold fixed.
    let mut slab = h2_chain(6.0);
    slab.lattice = Some(
        Lattice::new(
            Mat3::from_columns(
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 40.0),
            ),
            [true, true, false],
        )
        .expect("slab cell"),
    );
    let err = gfn2_rs_core::lbfgs_optimize(
        &slab,
        &m,
        grad_options(tight_electronic(), false),
        cell_opt_options(gfn2_rs_core::CellRelaxation::FixedVolume, 1),
    )
    .expect_err("a slab has no volume constraint")
    .to_string();
    assert!(err.contains("all three axes periodic"), "{err}");
}

// ---------------------------------------------------------------------------
// 16. what a metal needs from the SCC
// ---------------------------------------------------------------------------

/// What actually stops a metallic chain converging: two factors, both needed.
///
/// The failure is the self-consistent atomic MULTIPOLE (AES) response at zero
/// electronic temperature. Take away either one — smear the occupations, or
/// stop iterating the multipoles — and the same system converges in a handful
/// of iterations. This test runs the full 2x2 so neither factor can be
/// credited with the other's effect.
///
/// It also pins the trigger, which is a symmetry breaking of ANY size. A
/// perfectly uniform chain has all its charges and multipoles zero by symmetry
/// and converges trivially at both temperatures; displacing one atom by 1e-8
/// bohr — far below any meaningful geometric precision, and about what a unit
/// conversion costs — is enough to make the zero-temperature run fail. That is
/// why this is worth a test rather than a footnote: an exactly symmetric
/// fixture would pass while saying nothing, and every real input is perturbed.
#[test]
fn a_metallic_chain_needs_smearing_or_no_self_consistent_multipoles() {
    let m = model();
    // Two H per 4.8 bohr cell: the 1s band is half filled. The 1e-4 bohr
    // displacement breaks the exact symmetry; see the doc comment.
    let chain = |displacement: f64| {
        PeriodicSystem::new(
            vec![
                atom(1, 0.0, 0.0, 0.0),
                atom(1, 2.4 + displacement, 0.0, 0.0),
            ],
            Some(orthorhombic_cell(4.8, 16.0, 16.0)),
        )
    };
    // `aes_cutoff` comes from the model, exactly as the CLI sets it:
    // `ElectronicOptions::default()` leaves it at zero, which selects a
    // different AES treatment. The numbers in `docs/measurements.md`
    // are the CLI's, so this test asks the CLI's question.
    let run = |displacement: f64, temperature: f64, aes: bool| {
        run_electronic_core(
            &chain(displacement),
            &m,
            ElectronicOptions {
                charge_tolerance: 1.0e-7,
                max_scf: 120,
                electronic_temperature: temperature,
                kpoint_grid: Some([8, 1, 1]),
                enable_aes_scf: aes,
                aes_cutoff: m.cutoffs.aes,
                ..ElectronicOptions::default()
            },
        )
        .expect("k-point SCC")
    };

    let hard = run(1.0e-4, 0.0, true);
    let smeared = run(1.0e-4, 300.0, true);
    let no_aes_cold = run(1.0e-4, 0.0, false);
    let no_aes_warm = run(1.0e-4, 300.0, false);
    for (label, result) in [
        ("AES + 0 K", &hard),
        ("AES + 300 K", &smeared),
        ("no AES + 0 K", &no_aes_cold),
        ("no AES + 300 K", &no_aes_warm),
    ] {
        println!(
            "[phys] metallic chain, {label:15}: converged {:5} in {:3} iterations, final \
             residual {:.3e}, verdict {}",
            result.converged,
            result.iterations,
            result.scc_residual_history.last().copied().unwrap_or(f64::NAN),
            gfn2_rs_core::ResidualMonitor::from_history(&result.scc_residual_history)
                .verdict()
                .label()
        );
    }

    // Three of the four converge, and quickly.
    for (label, result) in [
        ("AES + 300 K", &smeared),
        ("no AES + 0 K", &no_aes_cold),
        ("no AES + 300 K", &no_aes_warm),
    ] {
        assert!(result.converged, "{label} must converge");
        assert!(
            result.iterations <= 20,
            "{label} took {} iterations",
            result.iterations
        );
    }
    // The fourth does not, and it is the one with both factors present.
    assert!(
        !hard.converged,
        "self-consistent multipoles at zero electronic temperature converged in {} iterations; \
         if that is now genuinely easy, docs/measurements.md needs updating",
        hard.iterations
    );

    // Smearing is what makes the difference, and it is real smearing: the
    // entropy term is exactly zero at T = 0 and finite at 300 K.
    assert_eq!(hard.electronic_entropy_term, 0.0);
    assert!(
        smeared.electronic_entropy_term.abs() > 1.0e-6,
        "a metal at 300 K must have genuinely fractional occupations, entropy {:.3e}",
        smeared.electronic_entropy_term
    );
    // And the smeared solution is classified as the metal it is.
    let frontier = smeared.frontier_orbitals().expect("frontier");
    assert_eq!(
        gfn2_rs_core::classify_from_frontier(&frontier),
        gfn2_rs_core::SccClass::Metallic
    );

    // The control: with the symmetry exact, there is nothing to iterate and
    // even the hard combination converges immediately. This is what makes the
    // displacement above load-bearing rather than decorative.
    let symmetric = run(0.0, 0.0, true);
    println!(
        "[phys] metallic chain, exactly symmetric AES + 0 K: converged {} in {} iterations",
        symmetric.converged, symmetric.iterations
    );
    assert!(symmetric.converged && symmetric.iterations <= 4);
}

/// Every driver records its residual history, and it lines up with the
/// iteration count the result reports.
#[test]
fn every_scc_driver_records_its_residual_history() {
    let m = model();
    for (label, system, options) in [
        (
            "molecular gamma",
            water(),
            ElectronicOptions {
                charge_tolerance: 1.0e-9,
                ..ElectronicOptions::default()
            },
        ),
        (
            "spin-polarized",
            water(),
            ElectronicOptions {
                charge_tolerance: 1.0e-9,
                charge: 1.0,
                unpaired_electrons: Some(1),
                spin_polarization: SpinPolarizationOptions {
                    enabled: true,
                    parameters: SpinPolarizationParameters::load(None)
                        .expect("bundled spin constants"),
                },
                ..ElectronicOptions::default()
            },
        ),
        (
            "k-point",
            h2_chain(6.0),
            ElectronicOptions {
                charge_tolerance: 1.0e-9,
                kpoint_grid: Some([2, 1, 1]),
                ..ElectronicOptions::default()
            },
        ),
    ] {
        let result = run_electronic_core(&system, &m, options)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        let history = &result.scc_residual_history;
        assert!(!history.is_empty(), "{label}: no residual history recorded");
        assert!(
            history.iter().all(|r| r.is_finite() && *r >= 0.0),
            "{label}: residual history must be finite and non-negative"
        );
        assert!(
            history.len() <= result.iterations.max(1),
            "{label}: {} residuals for {} iterations",
            history.len(),
            result.iterations
        );
        if result.converged {
            assert!(
                *history.last().expect("non-empty") < 1.0e-9,
                "{label}: a converged run's last residual must be under the tolerance"
            );
        }
        println!(
            "[phys] {label}: {} residuals, last {:.3e}",
            history.len(),
            history.last().copied().unwrap_or(f64::NAN)
        );
    }
}

// ---------------------------------------------------------------------------
// 1D (wire) electrostatics
// ---------------------------------------------------------------------------

/// A polar chain: HF units along x, tilted so the cell carries both an axial
/// and a transverse dipole, with vacuum in y and z.
///
/// Polarity matters here.  A neutral cell with no dipole hides most of what a
/// long-range treatment is for, and an H2 chain carries essentially no atomic
/// charge at all.
fn hf_wire(a: f64, vacuum: f64) -> PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.0, vacuum, 0.0),
            Vec3::new(0.0, 0.0, vacuum),
        ),
        [true, false, false],
    )
    .expect("wire cell is non-singular");
    PeriodicSystem::new(
        vec![atom(9, 0.0, 0.0, 0.0), atom(1, 1.32, 0.63, 0.21)],
        Some(lattice),
    )
}

/// The Coulomb part of a wire's SCC is summed exactly, so the only cutoff
/// dependence left is the short-range Klopman--Ohno residual.
///
/// Before v0.6.1 the whole `1/r` lattice sum stopped at this cutoff.  The
/// residual `gamma_KO - 1/r` falls off like `r^-3`, which along a single axis
/// converges absolutely, so what is left is a genuinely small tail rather than
/// a truncated long-range sum.  The measured spread over a 20 -> 100 bohr
/// cutoff sweep is quoted in the assertion.
#[test]
fn wire_scc_energy_is_stable_against_the_short_range_cutoff() {
    let system = hf_wire(6.2, 40.0);
    let mut energies = Vec::new();
    for cutoff in [20.0_f64, 40.0, 70.0, 100.0, 130.0] {
        let mut m = model();
        m.cutoffs.scc_short_range = cutoff;
        let result = run_scc(&system, &m, tight_electronic());
        energies.push((cutoff, result.isotropic_scc_energy));
    }
    let reference = energies.last().expect("at least one cutoff").1;
    let mut worst: f64 = 0.0;
    for (cutoff, energy) in &energies {
        let diff = (energy - reference).abs();
        println!("[phys] wire cutoff {cutoff:6.1} bohr: E = {energy:.14} Eh, diff {diff:.3e}");
        worst = worst.max(diff);
    }
    // Measured on this tree: 1.4e-5 Eh over the whole sweep, monotone.
    //
    // Before v0.6.1 the same sweep moved by 9.0e-4 Eh AND was discontinuous —
    // 20/40/60/70 bohr converged smoothly while 30/50/80/100/130 jumped by up
    // to 4e-3, because the spherical cutoff kept an asymmetric set of images
    // of the `1/r` sum. That is the shape of the defect this pins: a smooth
    // sequence with a few outliers, not a uniformly large error.
    assert!(
        worst < 2.0e-5,
        "wire SCC energy moved {worst:e} Eh across a 20-130 bohr cutoff sweep"
    );
}

/// The two non-periodic axes are vacuum, and a 1D sum must not know how much of
/// it there is.
///
/// This is the wire's version of the slab test that caught the AES
/// double-counting: a 3D Ewald applied to a wire drifts here, because its
/// images in the vacuum directions are still interacting.
#[test]
fn wire_scc_energy_does_not_move_with_the_vacuum_padding() {
    let m = model();
    let reference = run_scc(&hf_wire(6.2, 40.0), &m, tight_electronic()).isotropic_scc_energy;
    let mut worst: f64 = 0.0;
    for vacuum in [60.0_f64, 120.0, 300.0] {
        let energy = run_scc(&hf_wire(6.2, vacuum), &m, tight_electronic()).isotropic_scc_energy;
        let diff = (energy - reference).abs();
        println!("[phys] wire vacuum {vacuum:6.1} bohr: diff {diff:.3e} Eh");
        worst = worst.max(diff);
    }
    assert!(
        worst < 1.0e-10,
        "wire SCC energy moved {worst:e} Eh when the vacuum grew from 40 to 300 bohr"
    );
}

/// Sliding a wire along its own axis changes nothing, and neither does sliding
/// it sideways through the vacuum.
#[test]
fn wire_energy_and_gradient_are_translation_invariant() {
    let m = model();
    let system = hf_wire(6.2, 40.0);
    let base = run_gradient(&system, &m, grad_options(tight_electronic(), false));
    for shift in [
        Vec3::new(1.7, 0.0, 0.0),
        Vec3::new(0.0, 2.4, -1.1),
        Vec3::new(-3.3, 0.9, 0.5),
    ] {
        let moved = run_gradient(
            &translated(&system, shift),
            &m,
            grad_options(tight_electronic(), false),
        );
        let de = relative_energy_error(moved.total_energy, base.total_energy);
        let dg = max_gradient_diff(&moved.gradient, &base.gradient);
        println!("[phys] wire translation {shift:?}: dE/E {de:.3e}, dG {dg:.3e}");
        assert!(de < 1.0e-12, "wire energy moved by {de:e} under translation");
        assert!(dg < 1.0e-9, "wire gradient moved by {dg:e} under translation");
    }
}

/// A wire's gradient still sums to zero.
#[test]
fn wire_gradient_translational_sum_rule() {
    let m = model();
    let system = hf_wire(6.2, 40.0);
    let result = run_gradient(&system, &m, grad_options(tight_electronic(), false));
    let residual = max_component(gradient_sum(&result.gradient));
    println!("[phys] wire gradient sum rule residual: {residual:.3e} Eh/bohr");
    assert!(residual < 1.0e-9, "wire gradient sums to {residual:e}");
}

/// Only the axial stress component survives the mask, and it is the one the
/// exact wire sum contributes to.
#[test]
fn wire_stress_keeps_only_its_periodic_axis() {
    let m = model();
    let system = hf_wire(6.2, 40.0);
    let result = run_gradient(&system, &m, grad_options(tight_electronic(), true));
    let stress = result.stress;
    let (masked, _) = mask_stress_to_periodic_axes(stress, [true, false, false]);
    for a in 0..3 {
        for b in 0..3 {
            if a == 0 && b == 0 {
                continue;
            }
            assert_eq!(
                masked[a][b], 0.0,
                "stress[{a}][{b}] survived the vacuum-axis mask"
            );
        }
    }
    println!("[phys] wire axial stress: {:.6e} Eh/bohr^3", masked[0][0]);
    assert!(masked[0][0].is_finite());
    assert!(masked[0][0].abs() > 0.0, "the axial stress must not be zero");
}
