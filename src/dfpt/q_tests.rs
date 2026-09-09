// SPDX-License-Identifier: GPL-3.0-or-later
//! Acceptance tests of the non-zero-`q` route, part by part.
//!
//! The discipline here is the crate's standing order: pin each PART of the
//! formula against its own oracle before trusting the assembled number. Every
//! skeleton block has a `q = 0` original and a folded-supercell twin; the
//! kernel has finite differences, splitting-parameter independence and the
//! supercell fold; the bare perturbation has the `q = 0` Bloch derivative
//! matrices; the whole response has the `q = 0` relaxed Hessian. Only then
//! comes the decisive identity — the commensurate-`q` supercell fold — which
//! a wrong phase would fail while leaving the matrix Hermitian and the
//! frequencies real.

use super::complex::{C64, CMat};
use super::kernel::{build_ies_kernel_at_q, IesKernelAtQ};
use super::skeleton::{fixed_density_at_q, repulsion_at_q, shell_ies_at_q};
use super::solver::{build_context, force_constants_at_q_dfpt, perturbations};
use super::*;
use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::hessian::HESSIAN_CPHF_DEFAULTS;
use crate::lattice::Lattice;
use crate::math::{Mat3, Vec3};
use crate::model::{ChargedCellTreatment, EwaldOptions, Gfn2PbcModel};
use crate::params::Gfn2Parameters;
use crate::system::{Atom, PeriodicSystem};

fn param_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn q_point(fraction: f64) -> KPoint {
    KPoint {
        fractional: [fraction, 0.0, 0.0],
        weight: 1.0,
    }
}

/// An H2 lattice with REAL intercell coupling along `x` (5 bohr period; the
/// molecules are 3.55 bohr apart end to end) and a clear frontier gap. The
/// 12-bohr cell of the `q = 0` tests has essentially flat dispersion and
/// could not tell a correct `C(q)` from one that dropped the phase.
fn h2_lattice() -> PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 7.0, 0.0),
            Vec3::new(0.0, 0.0, 7.0),
        ),
        [true, true, true],
    )
    .unwrap();
    PeriodicSystem::new(
        vec![
            Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.1),
            },
            Atom {
                z: 1,
                position: Vec3::new(1.45, 0.05, 0.0),
            },
        ],
        Some(lattice),
    )
}

fn model() -> Gfn2PbcModel {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let mut model = Gfn2PbcModel::new(params);
    model.pbc_electrostatics.charged_cell = ChargedCellTreatment::UniformNeutralizingBackground;
    model
}

fn electronic_options(mesh: [usize; 3]) -> ElectronicOptions {
    let mut eo = ElectronicOptions::default();
    eo.enable_d4 = false;
    eo.enable_d4_atm = false;
    eo.enable_aes_scf = false;
    eo.charge_tolerance = 1.0e-12;
    eo.final_polish_iterations = 40;
    eo.max_scf = 300;
    eo.kpoint_grid = Some(mesh);
    // No shift: since v0.6.1 the DEFAULT mesh is `i/n`, the Gamma-centred set
    // an n-fold supercell at Gamma folds onto, for every `n`. Until then the
    // default was `i/n - 1/2`, which is that set for even `n` but not for odd
    // `n` ([3,1,1] gave {1/2, +-1/6}, the fold of the supercell's ZONE-BOUNDARY
    // point), and this helper had to ask for the half-step shift to get the
    // supercell identity to hold at odd meshes. See
    // `the_response_mesh_is_the_supercell_gamma_fold_at_commensurate_q`.
    eo.kpoint_shifted = false;
    eo
}

fn hessian_options(eo: &ElectronicOptions) -> HessianOptions {
    HessianOptions {
        include_fixed_charge: true,
        include_d4: false,
        include_aes_frozen: false,
        include_cphf_response: true,
        include_direct_pulay: true,
        mode: HessianMode::Analytic,
        electronic_options: Some(eo.clone()),
        cphf: HESSIAN_CPHF_DEFAULTS,
        ..HessianOptions::default()
    }
}

/// A POLAR lattice: LiH units, 6.5 bohr apart along `x`, so the fixed-charge
/// IES block and the charge cross terms carry real weight (on the H2 lattice
/// every shell charge is zero by symmetry and those terms cannot be tested).
fn lih_lattice() -> PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(6.5, 0.0, 0.0),
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::new(0.0, 0.0, 8.0),
        ),
        [true, true, true],
    )
    .unwrap();
    PeriodicSystem::new(
        vec![
            Atom {
                z: 3,
                position: Vec3::new(0.0, 0.0, 0.1),
            },
            Atom {
                z: 1,
                position: Vec3::new(3.0, 0.05, 0.0),
            },
        ],
        Some(lattice),
    )
}

struct Reference {
    system: PeriodicSystem,
    model: Gfn2PbcModel,
    electronic: ElectronicResult,
    eo: ElectronicOptions,
    hessian: HessianOptions,
}

fn reference(mesh: [usize; 3]) -> Reference {
    reference_for(h2_lattice(), mesh)
}

/// A reference built from explicit [`ElectronicOptions`], so a test can hand
/// in an electronic temperature.
fn reference_with_options(system: PeriodicSystem, eo: ElectronicOptions) -> Reference {
    let model = model();
    let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
    assert!(electronic.converged);
    let hessian = hessian_options(&eo);
    Reference {
        system,
        model,
        electronic,
        eo,
        hessian,
    }
}

/// Away from Gamma the dynamical matrix is genuinely complex, so the
/// eigenvectors are too. This pins that the complex pair returned by
/// [`modes_from_dynamical_matrix`] satisfies `D z = lambda z` with the SAME
/// `lambda` its wavenumber encodes, and that the columns are orthonormal
/// under the Hermitian inner product.
#[test]
fn complex_phonon_eigenvectors_diagonalise_the_dynamical_matrix() {
    let r = reference([2, 1, 1]);
    let q = q_point(0.5);
    let result = force_constants_at_q(&r.system, &r.model, &r.electronic, &r.hessian, q).unwrap();
    let (d_re, d_im) = dynamical_matrix_from_force_constants(&r.system, &result).unwrap();
    let modes = modes_from_dynamical_matrix(&d_re, &d_im).unwrap();
    let n = d_re.rows();
    assert_eq!(modes.frequencies_cm.len(), n);
    assert_eq!(modes.eigenvectors_re.cols(), n);
    let biggest_im = modes
        .eigenvectors_im
        .as_slice()
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    println!("q = 1/2: largest imaginary eigenvector component {biggest_im:.3e}");

    for a in 0..n {
        for b in 0..n {
            // <a|b> = sum_i conj(z_ia) z_ib
            let mut re = 0.0;
            let mut im = 0.0;
            for i in 0..n {
                let (ar, ai) = (modes.eigenvectors_re[(i, a)], modes.eigenvectors_im[(i, a)]);
                let (br, bi) = (modes.eigenvectors_re[(i, b)], modes.eigenvectors_im[(i, b)]);
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
            }
            let want = if a == b { 1.0 } else { 0.0 };
            assert!(
                (re - want).abs() < 1.0e-9 && im.abs() < 1.0e-9,
                "<{a}|{b}> = {re} + {im}i"
            );
        }
    }

    for k in 0..n {
        let f = modes.frequencies_cm[k];
        let lambda = f.signum() * (f / CM_PER_SQRT_AU).powi(2);
        let mut worst = 0.0_f64;
        for i in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for j in 0..n {
                re += d_re[(i, j)] * modes.eigenvectors_re[(j, k)]
                    - d_im[(i, j)] * modes.eigenvectors_im[(j, k)];
                im += d_re[(i, j)] * modes.eigenvectors_im[(j, k)]
                    + d_im[(i, j)] * modes.eigenvectors_re[(j, k)];
            }
            worst = worst
                .max((re - lambda * modes.eigenvectors_re[(i, k)]).abs())
                .max((im - lambda * modes.eigenvectors_im[(i, k)]).abs());
        }
        assert!(
            worst < 1.0e-9,
            "branch {k} ({f:.3} cm^-1): |D z - lambda z| = {worst:.3e}"
        );
    }

    // The Cartesian displacements are the mass-weighted vectors scaled by
    // 1/sqrt(m); the largest atomic amplitude of each branch is normalised to 1.
    let (re, im) = modes.cartesian_displacements(&r.system).unwrap();
    for k in 0..n {
        let peak = (0..re.rows())
            .map(|i| (re[(i, k)] * re[(i, k)] + im[(i, k)] * im[(i, k)]).sqrt())
            .fold(0.0_f64, f64::max);
        assert!((peak - 1.0).abs() < 1.0e-12, "branch {k} peak amplitude {peak}");
    }
}

/// THE metallic acceptance: a Fermi-smeared reference at `q = 1/2` against
/// the exact supercell fold.
///
/// The fold is a genuinely independent route — it builds the `2 x 1 x 1`
/// supercell and takes its relaxed Hessian, which for fractional occupations
/// goes through the crate's Mermin CPHF (validated separately against a
/// gradient finite difference in `hessian::spin_response`), never through the
/// `q`-point solver under test. Agreement therefore pins the whole metallic
/// path: the fixed-chemical-potential filling of `k + q`, the `df/deps`
/// limits of the band-pair quotients, and the claim that no
/// chemical-potential shift belongs at `q != 0`.
#[test]
fn smeared_reference_matches_the_supercell_fold() {
    let mut eo = electronic_options([2, 1, 1]);
    // Hot enough that the frontier occupations are unmistakably fractional on
    // this gapped fixture; the code path is the one a real metal takes.
    eo.electronic_temperature = 60000.0;
    let r = reference_with_options(h2_lattice(), eo);
    let worst_fractional = r
        .electronic
        .occupations
        .iter()
        .map(|&o| o.min(2.0 - o))
        .fold(0.0_f64, f64::max);
    println!(
        "smeared reference: furthest an occupation sits from 0 or 2 is {worst_fractional:.3e}, \
         Fermi level {:.6} Eh",
        r.electronic.fermi_level
    );
    assert!(
        worst_fractional > 1.0e-6,
        "the reference is not smeared (worst fractional occupation {worst_fractional:.3e}); \
         raise the temperature"
    );
    let q = q_point(0.5);
    let direct = force_constants_at_q(&r.system, &r.model, &r.electronic, &r.hessian, q).unwrap();
    let folded =
        force_constants_at_commensurate_q(&r.system, &r.model, &r.eo, &r.hessian, [2, 1, 1], q)
            .unwrap();
    let scale = folded
        .force_constants_re
        .as_slice()
        .iter()
        .chain(folded.force_constants_im.as_slice())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let worst = direct
        .force_constants_re
        .max_abs_diff(&folded.force_constants_re)
        .max(
            direct
                .force_constants_im
                .max_abs_diff(&folded.force_constants_im),
        );
    println!(
        "smeared q = 1/2: worst |DFPT - supercell fold| {worst:.3e} on a scale of {scale:.3e}"
    );
    assert!(
        worst <= 1.0e-6 * scale.max(1.0e-6),
        "metallic q-point force constants disagree with the supercell fold: {worst:.3e} \
         (scale {scale:.3e})"
    );
}

fn reference_for(system: PeriodicSystem, mesh: [usize; 3]) -> Reference {
    let model = model();
    let eo = electronic_options(mesh);
    let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
    assert!(electronic.converged);
    let hessian = hessian_options(&eo);
    Reference {
        system,
        model,
        electronic,
        eo,
        hessian,
    }
}

/// The supercell exactly as `force_constants_at_commensurate_q` builds it:
/// atom `(L, b)` at index `cell_index * nat + b`, home cell first.
fn supercell(system: &PeriodicSystem, multiple: [usize; 3]) -> (PeriodicSystem, Vec<[usize; 3]>) {
    let lattice = system.lattice.as_ref().unwrap();
    let cells: Vec<[usize; 3]> = (0..multiple[0])
        .flat_map(|l1| {
            (0..multiple[1]).flat_map(move |l2| (0..multiple[2]).map(move |l3| [l1, l2, l3]))
        })
        .collect();
    let mut atoms = Vec::new();
    for cell in &cells {
        let shift = lattice.cell.col[0] * cell[0] as f64
            + lattice.cell.col[1] * cell[1] as f64
            + lattice.cell.col[2] * cell[2] as f64;
        for atom in &system.atoms {
            atoms.push(Atom {
                z: atom.z,
                position: atom.position + shift,
            });
        }
    }
    let super_lattice = Lattice::new(
        Mat3::from_columns(
            lattice.cell.col[0] * multiple[0] as f64,
            lattice.cell.col[1] * multiple[1] as f64,
            lattice.cell.col[2] * multiple[2] as f64,
        ),
        lattice.periodic,
    )
    .unwrap();
    (PeriodicSystem::new(atoms, Some(super_lattice)), cells)
}

/// `C(q) = sum_L H[(0, a), (L, b)] e^{iq.L}` from a supercell Gamma block.
fn fold(big: &Matrix, nat: usize, cells: &[[usize; 3]], q: KPoint) -> CMat {
    let ndim = 3 * nat;
    let mut out = CMat::zeros(ndim, ndim);
    for (cell_index, cell) in cells.iter().enumerate() {
        let phase = C64::from_angle(
            2.0 * std::f64::consts::PI
                * (q.fractional[0] * cell[0] as f64
                    + q.fractional[1] * cell[1] as f64
                    + q.fractional[2] * cell[2] as f64),
        );
        for a in 0..nat {
            for b in 0..nat {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let value = big[(3 * a + alpha, 3 * (cell_index * nat + b) + beta)];
                        out.add_at(3 * a + alpha, 3 * b + beta, phase.scale(value));
                    }
                }
            }
        }
    }
    out
}

fn real_as_cmat(m: &Matrix) -> CMat {
    CMat {
        re: m.clone(),
        im: Matrix::zeros(m.rows(), m.cols()),
    }
}

fn report(label: &str, mine: &CMat, oracle: &CMat) -> (f64, f64) {
    let worst = mine.max_abs_diff(oracle);
    let scale = oracle.max_abs();
    println!("{label}: max |mine - oracle| = {worst:.3e} on a scale of {scale:.3e}");
    (worst, scale)
}

// ---------------------------------------------------------------- mesh

/// The premise behind "an `n`-fold supercell pairs with an `[n,1,1]` mesh",
/// stated as a test rather than searched for.
///
/// It is NOT closure under `k -> k + 1/n`: every equispaced mesh with spacing
/// `1/n` is closed under that shift whatever its offset (the first version of
/// this probe asserted otherwise and was refuted - `{1/2, +-1/6} + 1/3` is
/// `{-1/6, 1/6, 1/2}`, the same set). The premise is that the supercell's
/// GAMMA point unfolds to the Gamma-centred set `{m/n}`, so every mesh
/// coordinate times `n` must be an integer.
///
/// Until v0.6.1 the default mesh was `i/n - 1/2`, which is that set for even
/// `n` and NOT for odd `n` - `{1/2, +-1/6}` is the fold of the supercell's
/// zone-boundary point - and this test asserted the failure, because the fix
/// then available was to ask for the half-step shift at odd meshes (which is
/// what moved the `q = 1/3` acceptance from `1.6e-3` to `1.5e-10` while the
/// `q = 1/2` one never changed). The default is now `i/n`, the Gamma-centred
/// set for every `n`, so the assertion is the other way round and the shift is
/// no longer needed anywhere. `kpoints::mesh_tests` keeps the record of the old
/// formula and of the point-group closure the fix was really about.
#[test]
fn the_response_mesh_is_the_supercell_gamma_fold_at_commensurate_q() {
    fn mesh_points(mesh: [usize; 3], shifted: bool) -> Vec<f64> {
        let mut eo = ElectronicOptions::default();
        eo.kpoint_grid = Some(mesh);
        eo.kpoint_shifted = shifted;
        super::bands::response_mesh(&eo)
            .unwrap()
            .iter()
            .map(|p| p.fractional[0])
            .collect()
    }
    fn is_closed(points: &[f64], q: f64) -> bool {
        points.iter().all(|k| {
            points.iter().any(|p| {
                let d = k + q - p;
                (d - d.round()).abs() < 1.0e-12
            })
        })
    }
    fn is_gamma_fold(points: &[f64], n: usize) -> std::result::Result<(), String> {
        for &k in points {
            let m = k * n as f64;
            if (m - m.round()).abs() > 1.0e-12 {
                return Err(format!(
                    "k = {k:.4} is not a multiple of 1/{n}; the mesh {points:?} is not the \
                     {n}-fold supercell's Gamma fold"
                ));
            }
        }
        Ok(())
    }
    // Closure holds for every one of these - it is not the discriminating premise.
    for (mesh, shifted, q) in [
        ([2usize, 1, 1], false, 0.5_f64),
        ([4, 1, 1], false, 0.25),
        ([3, 1, 1], true, 1.0 / 3.0),
        ([3, 1, 1], false, 1.0 / 3.0),
    ] {
        assert!(is_closed(&mesh_points(mesh, shifted), q), "{mesh:?} shifted={shifted}");
    }
    // The Gamma fold is, and the DEFAULT mesh is it for every n - odd included,
    // which is the v0.6.1 fix.
    for n in [2usize, 3, 4, 5, 6] {
        is_gamma_fold(&mesh_points([n, 1, 1], false), n)
            .unwrap_or_else(|e| panic!("unshifted [{n},1,1]: {e}"));
    }
    // The half-step shift is now a no-op exactly where it used to be the
    // remedy: at odd `n` the textbook Monkhorst-Pack offset lands back on the
    // Gamma-centred set, while at even `n` it still moves the mesh off Gamma.
    for n in [3usize, 5] {
        let mut plain = mesh_points([n, 1, 1], false);
        let mut shifted = mesh_points([n, 1, 1], true);
        plain.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        shifted.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        for (a, b) in plain.iter().zip(shifted.iter()) {
            assert!((a - b).abs() < 1.0e-12, "n = {n}: {plain:?} vs {shifted:?}");
        }
    }
    for n in [2usize, 4] {
        assert!(
            is_gamma_fold(&mesh_points([n, 1, 1], true), n).is_err(),
            "the shifted even mesh must stay off Gamma"
        );
    }
    // And no caller needs to ask for the shift any more.
    for mesh in [[2usize, 1, 1], [3, 1, 1], [4, 1, 1]] {
        assert!(!electronic_options(mesh).kpoint_shifted);
    }
}

// ---------------------------------------------------------------- kernel

/// The phased kernel's gradient and Hessian are the derivatives of its value.
/// Per component, by central differences of the VALUE (for the gradient) and
/// of the GRADIENT (for the Hessian) — this is what pins the sign of the
/// `e^{-i(G+q).d}` reciprocal-space derivatives.
#[test]
fn phased_kernel_derivatives_are_finite_differences_of_its_value() {
    let system = h2_lattice();
    let model = model();
    let eo = electronic_options([1, 1, 1]);
    let electronic = run_electronic_core(&system, &model, eo).unwrap();
    let basis = &electronic.basis;
    let q = KPoint {
        fractional: [0.3, 0.1, 0.2],
        weight: 1.0,
    };
    let h = 1.0e-4;
    // Shell `s` on atom 0, shell `t` on atom 1: moving atom 1 moves `d`.
    let (s, t) = (0usize, 1usize);
    assert_eq!(basis.shells[s].atom_index, 0);
    assert_eq!(basis.shells[t].atom_index, 1);
    for (label, include_g0) in [("with G=0", true), ("without G=0", false)] {
        let kernel = build_ies_kernel_at_q(&system, &model, basis, q, include_g0).unwrap();
        let idx = kernel.at(s, t);
        let mut worst_grad = 0.0_f64;
        let mut worst_hess = 0.0_f64;
        let mut worst_grad0 = 0.0_f64;
        let mut worst_hess0 = 0.0_f64;
        for axis in 0..3 {
            let displaced = |delta: f64| -> IesKernelAtQ {
                let mut moved = system.clone();
                let mut r = moved.atoms[1].position.to_array();
                r[axis] += delta;
                moved.atoms[1].position = Vec3::new(r[0], r[1], r[2]);
                build_ies_kernel_at_q(&moved, &model, basis, q, include_g0).unwrap()
            };
            let plus = displaced(h);
            let minus = displaced(-h);
            let fd_grad = plus.value.get(s, t).sub(minus.value.get(s, t)).scale(0.5 / h);
            worst_grad = worst_grad.max(fd_grad.sub(kernel.grad_q[idx][axis]).norm());
            for i in 0..3 {
                let fd_hess = plus.grad_q[idx][i].sub(minus.grad_q[idx][i]).scale(0.5 / h);
                worst_hess = worst_hess.max(fd_hess.sub(kernel.hess_q[idx][i][axis]).norm());
                let fd_hess0 = (plus.grad_0[idx][i] - minus.grad_0[idx][i]) * 0.5 / h;
                worst_hess0 = worst_hess0.max((fd_hess0 - kernel.hess_0[idx][i][axis]).abs());
            }
            // The unphased gradient is the derivative of the unphased value,
            // which the kernel does not store; reconstruct it from the
            // `q = 0` kernel instead.
            let zero = KPoint {
                fractional: [0.0; 3],
                weight: 1.0,
            };
            let k0 = |delta: f64| -> IesKernelAtQ {
                let mut moved = system.clone();
                let mut r = moved.atoms[1].position.to_array();
                r[axis] += delta;
                moved.atoms[1].position = Vec3::new(r[0], r[1], r[2]);
                build_ies_kernel_at_q(&moved, &model, basis, zero, false).unwrap()
            };
            let fd0 = (k0(h).value.get(s, t).re - k0(-h).value.get(s, t).re) * 0.5 / h;
            worst_grad0 = worst_grad0.max((fd0 - kernel.grad_0[idx][axis]).abs());
        }
        println!(
            "kernel derivatives {label}: grad {worst_grad:.3e}, hess {worst_hess:.3e}, \
             grad_0 {worst_grad0:.3e}, hess_0 {worst_hess0:.3e}"
        );
        assert!(worst_grad < 1.0e-8, "{label}: phased gradient vs FD {worst_grad:.3e}");
        assert!(worst_hess < 1.0e-7, "{label}: phased Hessian vs FD {worst_hess:.3e}");
        assert!(worst_grad0 < 1.0e-8, "{label}: unphased gradient vs FD {worst_grad0:.3e}");
        assert!(worst_hess0 < 1.0e-7, "{label}: unphased Hessian vs FD {worst_hess0:.3e}");
    }
}

/// An Ewald sum is a sum, not a splitting: at `q != 0` the value, gradient and
/// Hessian of the phased kernel must not move when the splitting parameter
/// does. This is the check of the real/reciprocal consistency of the phased
/// sums, `G = 0` term included.
#[test]
fn phased_kernel_does_not_depend_on_the_ewald_splitting() {
    let system = h2_lattice();
    let base = model();
    let eo = electronic_options([1, 1, 1]);
    let electronic = run_electronic_core(&system, &base, eo).unwrap();
    let basis = &electronic.basis;
    let q = KPoint {
        fractional: [0.3, 0.1, 0.2],
        weight: 1.0,
    };
    let mut other = base.clone();
    other.ewald = EwaldOptions::from_real_cutoff(30.0)
        .with_alpha(0.31)
        .with_reciprocal_cutoff(2.0 * 0.31 * (23.0_f64).sqrt());
    let a = build_ies_kernel_at_q(&system, &base, basis, q, true).unwrap();
    let b = build_ies_kernel_at_q(&system, &other, basis, q, true).unwrap();
    let value = a.value.max_abs_diff(&b.value);
    let mut grad = 0.0_f64;
    let mut hess = 0.0_f64;
    for idx in 0..a.grad_q.len() {
        for i in 0..3 {
            grad = grad.max(a.grad_q[idx][i].sub(b.grad_q[idx][i]).norm());
            for j in 0..3 {
                hess = hess.max(a.hess_q[idx][i][j].sub(b.hess_q[idx][i][j]).norm());
            }
        }
    }
    println!(
        "phased kernel alpha {:.3} vs {:.3}: value {value:.3e}, grad {grad:.3e}, hess {hess:.3e}",
        base.ewald.alpha, other.ewald.alpha
    );
    assert!(value < 1.0e-9, "kernel value depends on alpha: {value:.3e}");
    assert!(grad < 1.0e-9, "kernel gradient depends on alpha: {grad:.3e}");
    assert!(hess < 1.0e-8, "kernel Hessian depends on alpha: {hess:.3e}");

    // And the converse, measured rather than argued: with the `G = 0` terms
    // dropped (`LongRange::Off`) the kernel DOES depend on the splitting,
    // because those terms are what balance the real-space sums' `alpha`
    // dependence. `Off` is a diagnostic quantity at the shipped splitting,
    // not a second physical kernel.
    let a_off = build_ies_kernel_at_q(&system, &base, basis, q, false).unwrap();
    let b_off = build_ies_kernel_at_q(&system, &other, basis, q, false).unwrap();
    let value_off = a_off.value.max_abs_diff(&b_off.value);
    println!("  with G=0 dropped the value moves by {value_off:.3e} between the two alphas");
    assert!(
        value_off > 1.0e-6,
        "dropping the G=0 terms should leave an alpha-dependent kernel, got {value_off:.3e}"
    );
}

/// At a commensurate `q` the phased kernel is the fold of the supercell's
/// `q = 0` shell kernel: `gamma_prim(q)_{st} = sum_L K_super[(s,0),(t,L)] e^{iq.L}`.
/// The supercell kernel's neutral-difference column is constant over `L`, so
/// the fold kills it at `q != 0` — the identity holds for the plain phased
/// kernel WITH its `G = 0` term, which is exactly the supercell's `G_s = q`
/// reciprocal vector.
#[test]
fn phased_kernel_is_the_fold_of_the_supercell_kernel() {
    let system = h2_lattice();
    let model = model();
    let eo = electronic_options([1, 1, 1]);
    let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
    let basis = &electronic.basis;
    let nshell = basis.shells.len();
    let nat = system.atoms.len();
    for (multiple, fraction) in [([2usize, 1, 1], 0.5_f64), ([3, 1, 1], 1.0 / 3.0)] {
        let q = q_point(fraction);
        let (big, cells) = supercell(&system, multiple);
        let mut super_eo = eo.clone();
        super_eo.kpoint_grid = Some([1, 1, 1]);
        let super_electronic = run_electronic_core(&big, &model, super_eo).unwrap();
        let super_basis = &super_electronic.basis;
        assert_eq!(super_basis.shells.len(), cells.len() * nshell);
        for (c, cell) in cells.iter().enumerate() {
            let _ = cell;
            for s in 0..nshell {
                assert_eq!(
                    super_basis.shells[c * nshell + s].atom_index,
                    c * nat + basis.shells[s].atom_index,
                    "supercell shell ordering is not cell-major"
                );
            }
        }
        let k_super =
            crate::electronic::response_shell_scc_kernel_matrix(&big, &model, super_basis).unwrap();
        let mine = build_ies_kernel_at_q(&system, &model, basis, q, true).unwrap();
        let mut folded = CMat::zeros(nshell, nshell);
        for (c, cell) in cells.iter().enumerate() {
            let phase = C64::from_angle(
                2.0 * std::f64::consts::PI * (q.fractional[0] * cell[0] as f64),
            );
            for s in 0..nshell {
                for t in 0..nshell {
                    folded.add_at(s, t, phase.scale(k_super[(s, c * nshell + t)]));
                }
            }
        }
        let (worst, scale) = report(
            &format!("gamma(q={fraction:.3}) vs folded {multiple:?} supercell kernel"),
            &mine.value,
            &folded,
        );
        assert!(scale > 0.1, "kernel too small to test");
        assert!(worst < 1.0e-9, "phased kernel does not fold: {worst:.3e}");
    }
}

// ---------------------------------------------------------------- skeleton

#[test]
fn phased_repulsion_reduces_to_the_hessian_and_folds_the_supercell() {
    let system = h2_lattice();
    let model = model();
    let nat = system.atoms.len();
    let zero = q_point(0.0);
    let mine0 = repulsion_at_q(&system, &model, zero).unwrap();
    let (_, oracle0) = crate::hessian::repulsion_hessian(&system, &model).unwrap();
    let (worst, scale) = report("repulsion at q=0 vs repulsion_hessian", &mine0, &real_as_cmat(&oracle0));
    assert!(scale > 1.0e-3);
    assert!(worst < 1.0e-13, "{worst:.3e}");
    for (multiple, fraction) in [([2usize, 1, 1], 0.5_f64), ([3, 1, 1], 1.0 / 3.0)] {
        let q = q_point(fraction);
        let (big, cells) = supercell(&system, multiple);
        let (_, big_h) = crate::hessian::repulsion_hessian(&big, &model).unwrap();
        let folded = fold(&big_h, nat, &cells, q);
        let mine = repulsion_at_q(&system, &model, q).unwrap();
        let (worst, _) = report(
            &format!("repulsion at q={fraction:.3} vs folded {multiple:?} supercell"),
            &mine,
            &folded,
        );
        assert!(worst < 1.0e-12, "{worst:.3e}");
    }
}

/// The fixed-charge IES block is a pure function of geometry and shell
/// charges, so it is pinned with CHOSEN charges (the H2 lattice's own are
/// zero by symmetry): a neutral set on the H2 lattice and the converged
/// polar set of the LiH lattice, each against the `q = 0` original and the
/// folded supercell block.
#[test]
fn phased_shell_ies_reduces_to_the_hessian_and_folds_the_supercell() {
    let h2 = reference([2, 1, 1]);
    let lih = reference_for(lih_lattice(), [2, 1, 1]);
    println!("LiH shell charges: {:?}", lih.electronic.shell_charges);
    for (label, reference, charges) in [
        ("H2 lattice, charges (0.3, -0.3)", &h2, vec![0.3, -0.3]),
        ("LiH lattice, SCF charges", &lih, lih.electronic.shell_charges.clone()),
    ] {
        let (system, model, electronic) = (&reference.system, &reference.model, &reference.electronic);
        let basis = &electronic.basis;
        let nat = system.atoms.len();
        let nshell = basis.shells.len();
        assert_eq!(charges.len(), nshell);
        let zero = q_point(0.0);
        let kernel0 = build_ies_kernel_at_q(system, model, basis, zero, false).unwrap();
        let mine0 = shell_ies_at_q(basis, &charges, &kernel0, nat).unwrap();
        let (_, oracle0) =
            crate::hessian::shell_resolved_ies_hessian(system, model, basis, &charges).unwrap();
        let (worst, scale) = report(
            &format!("{label}: shell IES at q=0 vs shell_resolved_ies_hessian"),
            &mine0,
            &real_as_cmat(&oracle0),
        );
        assert!(scale > 1.0e-4, "the IES block is too small to test ({scale:.3e})");
        assert!(worst < 1.0e-10, "{worst:.3e}");
        for (multiple, fraction) in [([2usize, 1, 1], 0.5_f64), ([3, 1, 1], 1.0 / 3.0)] {
            let q = q_point(fraction);
            let (big, cells) = supercell(system, multiple);
            let mut super_eo = reference.eo.clone();
            super_eo.kpoint_grid = Some([1, 1, 1]);
            let super_electronic = run_electronic_core(&big, model, super_eo).unwrap();
            let super_basis = &super_electronic.basis;
            let mut super_charges = Vec::with_capacity(cells.len() * nshell);
            for _ in &cells {
                super_charges.extend_from_slice(&charges);
            }
            let (_, big_h) =
                crate::hessian::shell_resolved_ies_hessian(&big, model, super_basis, &super_charges)
                    .unwrap();
            let folded = fold(&big_h, nat, &cells, q);
            let kernel = build_ies_kernel_at_q(system, model, basis, q, true).unwrap();
            let mine = shell_ies_at_q(basis, &charges, &kernel, nat).unwrap();
            let (worst, _) = report(
                &format!("{label}: shell IES at q={fraction:.3} vs folded {multiple:?} supercell"),
                &mine,
                &folded,
            );
            assert!(worst < 1.0e-10, "{worst:.3e}");
        }
    }
}

#[test]
fn phased_fixed_density_block_reduces_to_direct_pulay_and_folds_the_supercell() {
    let base = reference([2, 1, 1]);
    let ctx0 = build_context(
        &base.system,
        &base.model,
        &base.electronic,
        &base.hessian,
        &DfptOptions::default(),
        q_point(0.0),
    )
    .unwrap();
    let mine0 = fixed_density_at_q(
        ctx0.system,
        ctx0.model,
        ctx0.electronic,
        &ctx0.bands.mesh,
        &ctx0.cn,
        ctx0.q,
        &ctx0.ao_scalar_potential,
        ctx0.integral,
    )
    .unwrap();
    let oracle0 = crate::hessian::direct_pulay_hessian_kpoints(
        ctx0.system,
        ctx0.model,
        ctx0.electronic,
        &ctx0.bands.mesh,
        false,
        false,
        ctx0.integral,
    )
    .unwrap();
    let (worst, scale) = report(
        "fixed-density block at q=0 vs direct_pulay_hessian_kpoints",
        &mine0,
        &real_as_cmat(&oracle0),
    );
    assert!(scale > 1.0e-3);
    assert!(worst < 1.0e-10, "{worst:.3e}");

    let nat = base.system.atoms.len();
    for (multiple, fraction) in [([2usize, 1, 1], 0.5_f64), ([3, 1, 1], 1.0 / 3.0)] {
        let q = q_point(fraction);
        let mesh = [multiple[0], 1, 1];
        let prim = reference(mesh);
        let ctx = build_context(
            &prim.system,
            &prim.model,
            &prim.electronic,
            &prim.hessian,
            &DfptOptions::default(),
            q,
        )
        .unwrap();
        let mine = fixed_density_at_q(
            ctx.system,
            ctx.model,
            ctx.electronic,
            &ctx.bands.mesh,
            &ctx.cn,
            ctx.q,
            &ctx.ao_scalar_potential,
            ctx.integral,
        )
        .unwrap();
        let (big, cells) = supercell(&prim.system, multiple);
        let mut super_eo = prim.eo.clone();
        super_eo.kpoint_grid = Some([1, 1, 1]);
        let super_electronic = run_electronic_core(&big, &prim.model, super_eo).unwrap();
        let big_h = crate::hessian::direct_pulay_hessian(
            &big,
            &prim.model,
            &super_electronic,
            false,
            false,
            ctx.integral,
        )
        .unwrap();
        let folded = fold(&big_h, nat, &cells, q);
        let (worst, _) = report(
            &format!("fixed-density block at q={fraction:.3} vs folded {multiple:?} supercell"),
            &mine,
            &folded,
        );
        assert!(worst < 1.0e-7, "{worst:.3e}");
    }
}

// ---------------------------------------------------------------- perturbation

/// At `q = 0` the bare perturbation IS the Bloch derivative matrix set of
/// `cphf::bloch`, matrix for matrix: same tasks, same integrals, same CN
/// chain, same scalar-shift folds — one phase that happens to be the same.
#[test]
fn bare_perturbation_at_gamma_is_the_bloch_derivative_matrix_set() {
    let reference = reference([2, 1, 1]);
    let (system, model, electronic) = (&reference.system, &reference.model, &reference.electronic);
    let ctx = build_context(
        system,
        model,
        electronic,
        &reference.hessian,
        &DfptOptions::default(),
        q_point(0.0),
    )
    .unwrap();
    let pert = perturbations(&ctx).unwrap();

    let basis = &electronic.basis;
    let mut kernel = crate::electronic::response_shell_scc_kernel_matrix(system, model, basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, model, electronic).unwrap();
    let bands = crate::electronic::reconstruct_kpoint_gradient_bands(system, model, electronic, &reference.eo).unwrap();
    let problem = crate::cphf::BlochCphfProblem::build(basis, &kernel, bands).unwrap();
    let scalar_derivatives =
        crate::hessian::cphf_ao_scalar_potential_derivatives(system, model, electronic, false).unwrap();
    let cn_derivatives =
        crate::hessian::cphf_cn_h0_cartesian_derivatives(system, model, &reference.hessian).unwrap();
    let potential = crate::cphf::CphfDerivativePotential {
        ao_scalar_potential: Some(&ctx.ao_scalar_potential),
        ao_scalar_potential_derivatives: Some(&scalar_derivatives),
        cn_h0_derivatives: Some(&cn_derivatives),
        ..Default::default()
    };
    let oracle = crate::cphf::bloch_cartesian_ao_derivative_matrices(
        system,
        &model.params,
        &electronic.coordination_numbers,
        crate::cphf::AoDerivativeOptions {
            cutoff: ctx.integral.cutoff,
            screening_threshold: ctx.integral.screening_threshold,
        },
        potential,
        &problem,
    )
    .unwrap();

    // The scalar-potential geometric derivative, shell by shell (the oracle
    // stores it per AO).
    let mut worst_dv = 0.0_f64;
    for coord in 0..pert.ndim {
        for (ao_idx, ao) in basis.aos.iter().enumerate() {
            let mine = pert.potential_derivative[coord][ao.shell_index];
            worst_dv = worst_dv
                .max((mine.re - scalar_derivatives[coord][ao_idx]).abs())
                .max(mine.im.abs());
        }
    }
    println!("geometric potential derivative at q=0 vs cphf_ao_scalar_potential_derivatives: {worst_dv:.3e}");
    assert!(worst_dv < 1.0e-9, "{worst_dv:.3e}");

    let mut worst_h = 0.0_f64;
    let mut worst_s = 0.0_f64;
    let mut scale_h = 0.0_f64;
    for coord in 0..pert.ndim {
        for (kp, _pair) in ctx.bands.pairs.iter().enumerate() {
            let mut fock = pert.fock[coord][kp].clone();
            fock.hermitize();
            let mut sigma = pert.overlap[coord][kp].clone();
            sigma.hermitize();
            let o = &oracle[coord][kp];
            let oh = CMat {
                re: o.h0_deriv_re.clone(),
                im: o.h0_deriv_im.clone(),
            };
            let os = CMat {
                re: o.overlap_deriv_re.clone(),
                im: o.overlap_deriv_im.clone(),
            };
            worst_h = worst_h.max(fock.max_abs_diff(&oh));
            worst_s = worst_s.max(sigma.max_abs_diff(&os));
            scale_h = scale_h.max(oh.max_abs());
        }
    }
    println!(
        "bare perturbation at q=0 vs Bloch derivative matrices: Fock {worst_h:.3e} (scale \
         {scale_h:.3e}), overlap {worst_s:.3e}"
    );
    assert!(scale_h > 1.0e-3);
    assert!(worst_h < 1.0e-12, "Fock derivative differs: {worst_h:.3e}");
    assert!(worst_s < 1.0e-12, "overlap derivative differs: {worst_s:.3e}");
}

// ---------------------------------------------------------------- whole response

/// The whole `q`-machinery, run AT `q = 0`, must land on the relaxed analytic
/// Hessian: the sum-over-states response with its metric branch, the dense
/// shell-space solve, the two charge cross terms, and the skeleton. If this
/// fails, nothing at `q != 0` is worth reading.
#[test]
fn the_periodic_cphf_route_at_gamma_reproduces_the_relaxed_hessian() {
    let reference = reference([2, 1, 1]);
    let direct = compute_hessian(
        &reference.system,
        &reference.model,
        &reference.electronic,
        reference.hessian.clone(),
    )
    .unwrap();
    assert_eq!(direct.mode_used, HessianMode::Analytic);
    let mine = force_constants_at_q_dfpt(
        &reference.system,
        &reference.model,
        &reference.electronic,
        &reference.hessian,
        &DfptOptions::default(),
        q_point(0.0),
    )
    .unwrap();
    assert_eq!(mine.route, DfptRoute::PeriodicCphf);
    let mine_c = CMat {
        re: mine.force_constants_re.clone(),
        im: mine.force_constants_im.clone(),
    };
    let (worst, scale) = report(
        "periodic CPHF route at q=0 vs compute_hessian",
        &mine_c,
        &real_as_cmat(&direct.hessian),
    );
    let worst_im = mine.force_constants_im.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!(
        "  hermiticity residual {:.3e}, response residual {:.3e}, gap {:?}, max |imag| {worst_im:.3e}",
        mine.hermiticity_residual, mine.response_residual, mine.frontier_gap
    );
    assert!(scale > 1.0e-2);
    assert!(worst_im < 1.0e-10, "q = 0 must be real: {worst_im:.3e}");
    assert!(worst < 1.0e-8, "the q-route at q = 0 misses the relaxed Hessian by {worst:.3e}");

    // Translational invariance through the whole assembly.
    let nat = reference.system.atoms.len();
    let mut asr = 0.0_f64;
    for a in 0..nat {
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for b in 0..nat {
                    sum += mine.force_constants_re[(3 * a + i, 3 * b + j)];
                }
                asr = asr.max(sum.abs());
            }
        }
    }
    println!("  acoustic sum rule at q=0: {asr:.3e}");
    assert!(asr < 1.0e-7, "acoustic sum rule: {asr:.3e}");
}

/// THE identity. At a `q` commensurate with an `n`-fold supercell, the
/// periodic CPHF on the primitive cell must reproduce that supercell's frozen
/// phonon, having shared no code beyond the SCF and the integrals. `q = 1/2`
/// against `2x1x1`, and `q = 1/3` against `3x1x1` — each on the primitive
/// mesh the supercell folds, which is `[n,1,1]` and nothing else.
#[test]
fn commensurate_q_reproduces_the_supercell_frozen_phonon() {
    for (multiple, fraction) in [([2usize, 1, 1], 0.5_f64), ([3, 1, 1], 1.0 / 3.0)] {
        let q = q_point(fraction);
        let prim = reference([multiple[0], 1, 1]);
        let mine = force_constants_at_q(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q)
            .unwrap();
        assert_eq!(mine.route, DfptRoute::PeriodicCphf);
        let oracle = force_constants_at_commensurate_q(
            &prim.system,
            &prim.model,
            &prim.eo,
            &prim.hessian,
            multiple,
            q,
        )
        .unwrap();
        assert_eq!(oracle.route, DfptRoute::Supercell);
        let mine_c = CMat {
            re: mine.force_constants_re.clone(),
            im: mine.force_constants_im.clone(),
        };
        let oracle_c = CMat {
            re: oracle.force_constants_re.clone(),
            im: oracle.force_constants_im.clone(),
        };
        let (worst, scale) = report(
            &format!("C(q={fraction:.3}) DFPT vs folded {multiple:?} supercell"),
            &mine_c,
            &oracle_c,
        );
        println!(
            "  hermiticity residual {:.3e}, response residual {:.3e}, frontier gap {:.4} Eh, \
             max |imag| {:.3e}",
            mine.hermiticity_residual,
            mine.response_residual,
            mine.frontier_gap.unwrap(),
            mine.force_constants_im.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs()))
        );
        // Not vacuous: the zone-boundary force constants really differ from
        // the Gamma ones on this lattice.
        let gamma = force_constants_at_q(
            &prim.system,
            &prim.model,
            &prim.electronic,
            &prim.hessian,
            q_point(0.0),
        )
        .unwrap();
        let dispersion = oracle_c.max_abs_diff(&real_as_cmat(&gamma.force_constants_re));
        println!("  |C(q) - C(0)| = {dispersion:.3e}: the intercell coupling this test sees");
        assert!(dispersion > 1.0e-3, "flat dispersion; this cell cannot test the phase");
        assert!(scale > 1.0e-2);
        assert!(
            worst < 1.0e-7,
            "DFPT and the supercell frozen phonon disagree at q = {fraction}: {worst:.3e}"
        );
    }
}

/// The same identity on a POLAR lattice, where the fixed-charge IES block,
/// the geometric potential derivative and the charge cross terms all carry
/// weight (on the H2 lattice they are zero or nearly so by symmetry). With
/// two shells on Li and one on H the shell-space solve is also genuinely
/// non-trivial.
#[test]
fn commensurate_q_reproduces_the_supercell_frozen_phonon_on_a_polar_lattice() {
    let prim = reference_for(lih_lattice(), [2, 1, 1]);
    println!("LiH shell charges: {:?}", prim.electronic.shell_charges);
    let q = q_point(0.5);
    let mine =
        force_constants_at_q(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q).unwrap();
    assert_eq!(mine.route, DfptRoute::PeriodicCphf);
    let oracle = force_constants_at_commensurate_q(
        &prim.system,
        &prim.model,
        &prim.eo,
        &prim.hessian,
        [2, 1, 1],
        q,
    )
    .unwrap();
    let mine_c = CMat {
        re: mine.force_constants_re.clone(),
        im: mine.force_constants_im.clone(),
    };
    let oracle_c = CMat {
        re: oracle.force_constants_re.clone(),
        im: oracle.force_constants_im.clone(),
    };
    let (worst, scale) = report("LiH C(q=1/2) DFPT vs folded [2,1,1] supercell", &mine_c, &oracle_c);
    println!(
        "  hermiticity residual {:.3e}, response residual {:.3e}, frontier gap {:.4} Eh",
        mine.hermiticity_residual,
        mine.response_residual,
        mine.frontier_gap.unwrap()
    );
    // The fixed-charge IES skeleton alone, to show it is not negligible here.
    let ctx = build_context(
        &prim.system,
        &prim.model,
        &prim.electronic,
        &prim.hessian,
        &DfptOptions::default(),
        q,
    )
    .unwrap();
    let ies = shell_ies_at_q(
        &prim.electronic.basis,
        &prim.electronic.shell_charges,
        &ctx.kernel,
        prim.system.atoms.len(),
    )
    .unwrap();
    println!("  fixed-charge IES block scale {:.3e}", ies.max_abs());
    assert!(ies.max_abs() > 1.0e-4, "the IES block is too small on this lattice to matter");
    assert!(scale > 1.0e-2);
    assert!(worst < 1.0e-7, "LiH: DFPT vs supercell at q = 1/2 disagree by {worst:.3e}");
}

#[test]
fn force_constants_are_hermitian_and_conjugate_symmetric_in_q() {
    let prim = reference([4, 1, 1]);
    let plus = force_constants_at_q(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q_point(0.25)).unwrap();
    let minus = force_constants_at_q(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q_point(-0.25)).unwrap();
    let ndim = plus.force_constants_re.rows();
    let mut conj = 0.0_f64;
    for i in 0..ndim {
        for j in 0..ndim {
            conj = conj
                .max((plus.force_constants_re[(i, j)] - minus.force_constants_re[(i, j)]).abs())
                .max((plus.force_constants_im[(i, j)] + minus.force_constants_im[(i, j)]).abs());
        }
    }
    let worst_im = plus.force_constants_im.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!(
        "q = 1/4: hermiticity residual before symmetrization {:.3e}, C(-q) vs C(q)* {conj:.3e}, \
         max |imag| {worst_im:.3e}",
        plus.hermiticity_residual
    );
    assert!(plus.hermiticity_residual < 1.0e-8, "{:.3e}", plus.hermiticity_residual);
    assert!(conj < 1.0e-9, "C(-q) != C(q)*: {conj:.3e}");
    assert!(worst_im > 1.0e-4, "q = 1/4 must have a genuinely complex C(q)");
}

#[test]
fn an_incommensurate_q_gives_real_continuous_frequencies() {
    let prim = reference([4, 1, 1]);
    let a = frequencies_dfpt(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q_point(0.31)).unwrap();
    let b = frequencies_dfpt(&prim.system, &prim.model, &prim.electronic, &prim.hessian, q_point(0.32)).unwrap();
    println!("q = 0.31: {a:?}");
    println!("q = 0.32: {b:?}");
    assert_eq!(a.len(), 3 * prim.system.atoms.len());
    assert!(a.iter().chain(b.iter()).all(|f| f.is_finite()));
    let jump = a.iter().zip(b.iter()).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    println!("largest change over dq = 0.01: {jump:.3} cm^-1");
    assert!(jump < 50.0, "the branches jump by {jump:.1} cm^-1 over a 1% change in q");
}

#[test]
fn the_long_range_term_changes_the_answer_and_require_is_satisfiable() {
    let prim = reference([2, 1, 1]);
    let q = q_point(0.5);
    let with = force_constants_at_q_with(
        &prim.system,
        &prim.model,
        &prim.electronic,
        &prim.hessian,
        &DfptOptions {
            long_range: LongRange::Require,
            ..DfptOptions::default()
        },
        q,
    )
    .unwrap();
    assert!(with.long_range_included);
    let without = force_constants_at_q_with(
        &prim.system,
        &prim.model,
        &prim.electronic,
        &prim.hessian,
        &DfptOptions {
            long_range: LongRange::Off,
            ..DfptOptions::default()
        },
        q,
    )
    .unwrap();
    assert!(!without.long_range_included);
    let a = CMat {
        re: with.force_constants_re.clone(),
        im: with.force_constants_im.clone(),
    };
    let b = CMat {
        re: without.force_constants_re.clone(),
        im: without.force_constants_im.clone(),
    };
    let diff = a.max_abs_diff(&b);
    println!("q = 1/2: |C(with G=0) - C(without)| = {diff:.3e}");
    assert!(diff > 1.0e-7, "the long-range term is indistinguishable from off: {diff:.3e}");
}

#[test]
fn unsupported_references_are_refused_by_name() {
    // A time-reversal-folded mesh.
    let mut eo = electronic_options([4, 1, 1]);
    eo.kpoint_time_reversal = true;
    let system = h2_lattice();
    let model = model();
    let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
    let err = force_constants_at_q(&system, &model, &electronic, &hessian_options(&eo), q_point(0.25))
        .expect_err("a folded mesh must be refused");
    assert!(format!("{err}").contains("time-reversal"), "{err}");

    // NOTE: a Fermi-smeared (metallic) reference is NO LONGER on this list.
    // It is supported since v0.6.1 and validated against the exact supercell
    // fold by `smeared_reference_matches_the_supercell_fold`. What is still
    // refused there is a filling that does not reproduce the reference: the
    // electron-count guard in `bands`, and the shell-charge consistency check
    // in `solver`, both compare the rebuilt mesh against the SCF's own.

    // A 2D cell.
    let slab_lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 7.0, 0.0),
            Vec3::new(0.0, 0.0, 12.0),
        ),
        [true, true, false],
    )
    .unwrap();
    let slab = PeriodicSystem::new(h2_lattice().atoms.clone(), Some(slab_lattice));
    let eo = electronic_options([2, 1, 1]);
    let slab_electronic = run_electronic_core(&slab, &model, eo.clone()).unwrap();
    let err = force_constants_at_q(&slab, &model, &slab_electronic, &hessian_options(&eo), q_point(0.5))
        .expect_err("a 2D cell must be refused");
    assert!(format!("{err}").contains("3D"), "{err}");
}

#[test]
fn hermitian_frequencies_come_from_the_realified_spectrum() {
    // D = U diag(l) U^H with a known complex unitary U (2x2), then check.
    let l = [0.04_f64, 0.09];
    let theta = 0.7_f64;
    let phi = 1.1_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let e = C64::from_angle(phi);
    // U = [[c, -s e^*], [s e, c]]
    let u = [
        [C64::real(c), e.conj().scale(-s)],
        [e.scale(s), C64::real(c)],
    ];
    let mut d_re = Matrix::zeros(2, 2);
    let mut d_im = Matrix::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = C64::zero();
            for k in 0..2 {
                acc = acc.add(u[i][k].mul(u[j][k].conj()).scale(l[k]));
            }
            d_re[(i, j)] = acc.re;
            d_im[(i, j)] = acc.im;
        }
    }
    let freqs = frequencies_from_dynamical_matrix(&d_re, &d_im).unwrap();
    assert_eq!(freqs.len(), 2);
    for (f, lam) in freqs.iter().zip(l.iter()) {
        assert!((f - lam.sqrt() * CM_PER_SQRT_AU).abs() < 1.0e-8, "{f} vs {}", lam.sqrt() * CM_PER_SQRT_AU);
    }
}
