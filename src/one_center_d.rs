// SPDX-License-Identifier: GPL-3.0-or-later
//! Experimental omega-independent **onsite Fock-exchange (OFX) correction** for
//! the GFN2-DeltaLRX / LC-omega-xTB path.
//!
//! The Mulliken (Eq. 37) long-range exchange collapses same-atom orbital
//! products to an atomic monopole and therefore cannot represent the onsite
//! exchange that distinguishes which orbital carries a hole/electron/spin. This
//! module adds the missing **rotation-invariant onsite exchange** built from the
//! from-basis Slater-Condon radial integrals `F^k / G^k` and universal angular
//! tensors. Only the EXCHANGE (Fock) part is added: the onsite Coulomb
//! anisotropy (Hartree, k>=1 multipoles) is already covered by the GFN2
//! anisotropic electrostatics (AES), so including it would double count. The
//! `k = 0` monopole stays in the GFN2 hardness/AES and is omitted.
//!
//! Two complementary pieces are provided:
//! 1. The original d-only `J-K` machinery (`OneCenterDTensor`,
//!    `one_center_correction`, `radial_f2_f4`) kept for the unit invariants.
//! 2. The generalized **OFX** (`OneCenterDContext`) acting on the **dual**
//!    density fluctuation `dP~ = 1/2 (dP S + S dP)` over all `s/p/d` shells and
//!    their cross terms, with per-shell spherical subtraction so a spherical
//!    occupation gives zero correction.
//!
//! The onsite two-electron tensor factorises as
//! `V_{ab,cd} = sum_{k>=1} A^k_{ab,cd} R^k_{(ab),(cd)}`, where `A^k` is a
//! universal angular tensor from the Legendre addition theorem,
//! `A^k_{ab,cd} = int int z_a z_b(n1) z_c z_d(n2) P_k(n1.n2) dO1 dO2`, with
//! `z_{lm}` the real solid harmonics (`basis::spherical_components` convention)
//! and `R^k` the radial Slater integral of the from-basis STO-nG radial AOs.
//!
//! # References
//! 1. A. Dominguez, B. Aradi, T. Frauenheim, V. Lutsker, T. A. Niehaus,
//!    "Extensions of the time-dependent density functional based tight-binding
//!    approach," J. Chem. Theory Comput. 9, 4901-4914 (2013); arXiv:1302.3362,
//!    appendix A (onsite four-index integrals beyond the Mulliken approximation
//!    on the dual density matrix; rotational invariance via the angular
//!    structure).
//! 2. T. Froitzheim, M. Mueller, A. Hansen, S. Grimme, "g-xTB ...," ChemRxiv
//!    2025, doi:10.26434/chemrxiv-2025-bjxvt, eq. 43 (onsite Fock exchange, OFX).
//! 3. S. Stepanovic et al., Phys. Chem. Chem. Phys. 22, 27084 (2020)
//!    (rotationally invariant d interaction with Slater integrals F^0,F^2,F^4).
//! 4. T. A. Niehaus et al., Phys. Rev. A 71, 022508 (2005).

use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{symmetric_eigen_jacobi, Matrix};
use crate::params::AngularMomentum;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

// ===========================================================================
// Legacy d-only J-K machinery (kept for the unit invariants and public API).
// ===========================================================================

/// Number of real d functions.
pub const ND: usize = 5;

/// Value of the `m`-th real d angular function at the unit vector `n`, matching
/// the order in `basis::spherical_components(D)`:
/// `0:dx2-y2, 1:dz2, 2:dxy, 3:dxz, 4:dyz`.
fn d_angular(m: usize, n: [f64; 3]) -> f64 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let s3 = 3.0_f64.sqrt();
    match m {
        0 => 0.5 * s3 * (x * x - y * y),
        1 => 0.5 * (x * x + y * y) - z * z,
        2 => s3 * x * y,
        3 => s3 * x * z,
        4 => s3 * y * z,
        _ => 0.0,
    }
}

/// Legendre polynomials needed for the d-d multipole expansion (`k = 2, 4`).
fn legendre(k: usize, x: f64) -> f64 {
    match k {
        2 => 0.5 * (3.0 * x * x - 1.0),
        4 => (35.0 * x.powi(4) - 30.0 * x * x + 3.0) / 8.0,
        _ => 0.0,
    }
}

/// Legendre polynomials `P_k` for `k = 1..4` (the OFX channels).
fn legendre_general(k: usize, x: f64) -> f64 {
    match k {
        1 => x,
        2 => 0.5 * (3.0 * x * x - 1.0),
        3 => 0.5 * (5.0 * x.powi(3) - 3.0 * x),
        4 => (35.0 * x.powi(4) - 30.0 * x * x + 3.0) / 8.0,
        _ => 0.0,
    }
}

/// Lebedev-free angular grid: Gauss-Legendre in `cos(theta)` times a uniform
/// trapezoidal rule in `phi`. Exact for spherical polynomials up to degree
/// `min(2*n_theta-1, m_phi-1)`; the integrands here are degree <= 8.
struct AngularGrid {
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
}

fn angular_grid() -> &'static AngularGrid {
    static CACHE: OnceLock<AngularGrid> = OnceLock::new();
    CACHE.get_or_init(|| build_angular_grid(12, 24))
}

fn build_angular_grid(n_theta: usize, m_phi: usize) -> AngularGrid {
    let (nodes, gl_weights) = gauss_legendre(n_theta); // cos(theta) on [-1, 1]
    let dphi = 2.0 * PI / m_phi as f64;
    let mut points = Vec::with_capacity(n_theta * m_phi);
    let mut weights = Vec::with_capacity(n_theta * m_phi);
    for (ct, wc) in nodes.iter().zip(gl_weights.iter()) {
        let st = (1.0 - ct * ct).max(0.0).sqrt();
        for j in 0..m_phi {
            let phi = j as f64 * dphi;
            points.push([st * phi.cos(), st * phi.sin(), *ct]);
            weights.push(wc * dphi);
        }
    }
    AngularGrid { points, weights }
}

/// Gauss-Legendre nodes/weights on `[-1, 1]` via Golub-Welsch.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jac = Matrix::zeros(n, n);
    for k in 1..n {
        let kf = k as f64;
        let beta = kf / (4.0 * kf * kf - 1.0).sqrt();
        jac[(k - 1, k)] = beta;
        jac[(k, k - 1)] = beta;
    }
    let eig = symmetric_eigen_jacobi(&jac, 1.0e-14, 0).expect("Gauss-Legendre eigensolve");
    let nodes = eig.values.clone();
    let weights = (0..n).map(|i| 2.0 * eig.vectors[(0, i)].powi(2)).collect();
    (nodes, weights)
}

/// Universal angular tensors `A^2` and `A^4` (each `5x5x5x5`) for the d-d case.
fn angular_tensors() -> &'static [[[[[f64; ND]; ND]; ND]; ND]; 2] {
    static CACHE: OnceLock<[[[[[f64; ND]; ND]; ND]; ND]; 2]> = OnceLock::new();
    CACHE.get_or_init(build_angular_tensors)
}

fn build_angular_tensors() -> [[[[[f64; ND]; ND]; ND]; ND]; 2] {
    let grid = angular_grid();
    let ng = grid.points.len();
    let mut zz = vec![[[0.0_f64; ND]; ND]; ng];
    let mut zval = vec![[0.0_f64; ND]; ng];
    for g in 0..ng {
        for m in 0..ND {
            zval[g][m] = d_angular(m, grid.points[g]);
        }
        for m in 0..ND {
            for n in 0..ND {
                zz[g][m][n] = zval[g][m] * zval[g][n];
            }
        }
    }
    let mut out = [[[[[0.0_f64; ND]; ND]; ND]; ND]; 2];
    for (ki, &k) in [2usize, 4usize].iter().enumerate() {
        for g1 in 0..ng {
            let w1 = grid.weights[g1];
            let n1 = grid.points[g1];
            for g2 in 0..ng {
                let w2 = grid.weights[g2];
                let n2 = grid.points[g2];
                let dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
                let pk = legendre(k, dot) * w1 * w2;
                if pk == 0.0 {
                    continue;
                }
                for m in 0..ND {
                    for n in 0..ND {
                        let a = zz[g1][m][n] * pk;
                        if a == 0.0 {
                            continue;
                        }
                        for p in 0..ND {
                            for q in 0..ND {
                                out[ki][m][n][p][q] += a * zz[g2][p][q];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// One-center d two-electron tensor `V_{mn,pq} = F2*A2 + F4*A4` for an element.
#[derive(Clone, Debug)]
pub struct OneCenterDTensor {
    v: [[[[f64; ND]; ND]; ND]; ND],
}

impl OneCenterDTensor {
    /// Build from the Slater-Condon radial integrals `f2`, `f4` (Hartree).
    pub fn from_slater_condon(f2: f64, f4: f64) -> Self {
        let a = angular_tensors();
        let mut v = [[[[0.0_f64; ND]; ND]; ND]; ND];
        for m in 0..ND {
            for n in 0..ND {
                for p in 0..ND {
                    for q in 0..ND {
                        v[m][n][p][q] = f2 * a[0][m][n][p][q] + f4 * a[1][m][n][p][q];
                    }
                }
            }
        }
        Self { v }
    }

    fn coulomb(&self, x: &[[f64; ND]; ND]) -> [[f64; ND]; ND] {
        let mut j = [[0.0_f64; ND]; ND];
        for m in 0..ND {
            for n in 0..ND {
                let mut acc = 0.0;
                for p in 0..ND {
                    for q in 0..ND {
                        acc += self.v[m][n][p][q] * x[q][p];
                    }
                }
                j[m][n] = acc;
            }
        }
        j
    }

    fn exchange(&self, x: &[[f64; ND]; ND]) -> [[f64; ND]; ND] {
        let mut kk = [[0.0_f64; ND]; ND];
        for m in 0..ND {
            for n in 0..ND {
                let mut acc = 0.0;
                for p in 0..ND {
                    for q in 0..ND {
                        acc += self.v[m][p][q][n] * x[q][p];
                    }
                }
                kk[m][n] = acc;
            }
        }
        kk
    }
}

fn trace5(x: &[[f64; ND]; ND]) -> f64 {
    (0..ND).map(|i| x[i][i]).sum()
}

fn frob5(a: &[[f64; ND]; ND], b: &[[f64; ND]; ND]) -> f64 {
    let mut acc = 0.0;
    for i in 0..ND {
        for j in 0..ND {
            acc += a[i][j] * b[i][j];
        }
    }
    acc
}

fn spherical_average(d: &[[f64; ND]; ND]) -> [[f64; ND]; ND] {
    let avg = trace5(d) / ND as f64;
    let mut out = [[0.0_f64; ND]; ND];
    for i in 0..ND {
        out[i][i] = avg;
    }
    out
}

fn jk_potential(
    tensor: &OneCenterDTensor,
    d_total: &[[f64; ND]; ND],
    d_sigma: &[[f64; ND]; ND],
    lambda: f64,
) -> [[f64; ND]; ND] {
    let j = tensor.coulomb(d_total);
    let k = tensor.exchange(d_sigma);
    let mut v = [[0.0_f64; ND]; ND];
    for i in 0..ND {
        for jx in 0..ND {
            v[i][jx] = lambda * (j[i][jx] - k[i][jx]);
        }
    }
    v
}

fn jk_energy(
    tensor: &OneCenterDTensor,
    d_alpha: &[[f64; ND]; ND],
    d_beta: &[[f64; ND]; ND],
    lambda: f64,
) -> f64 {
    let mut d_total = [[0.0_f64; ND]; ND];
    for i in 0..ND {
        for j in 0..ND {
            d_total[i][j] = d_alpha[i][j] + d_beta[i][j];
        }
    }
    let j_tot = tensor.coulomb(&d_total);
    let k_a = tensor.exchange(d_alpha);
    let k_b = tensor.exchange(d_beta);
    0.5 * lambda * frob5(&d_total, &j_tot)
        - 0.5 * lambda * (frob5(d_alpha, &k_a) + frob5(d_beta, &k_b))
}

/// Anisotropic one-center d `J-K` correction for a single atom (legacy d-only
/// path); returns `(V_alpha, V_beta, energy)` with the spherical part removed.
pub fn one_center_correction(
    tensor: &OneCenterDTensor,
    lambda: f64,
    d_alpha: &[[f64; ND]; ND],
    d_beta: &[[f64; ND]; ND],
) -> ([[f64; ND]; ND], [[f64; ND]; ND], f64) {
    let bar_a = spherical_average(d_alpha);
    let bar_b = spherical_average(d_beta);
    let mut d_total = [[0.0_f64; ND]; ND];
    let mut bar_total = [[0.0_f64; ND]; ND];
    for i in 0..ND {
        for j in 0..ND {
            d_total[i][j] = d_alpha[i][j] + d_beta[i][j];
            bar_total[i][j] = bar_a[i][j] + bar_b[i][j];
        }
    }

    let energy =
        jk_energy(tensor, d_alpha, d_beta, lambda) - jk_energy(tensor, &bar_a, &bar_b, lambda);

    let v_full_a = jk_potential(tensor, &d_total, d_alpha, lambda);
    let v_full_b = jk_potential(tensor, &d_total, d_beta, lambda);
    let v_bar_a = jk_potential(tensor, &bar_total, &bar_a, lambda);
    let v_bar_b = jk_potential(tensor, &bar_total, &bar_b, lambda);
    let sub_a = trace5(&v_bar_a) / ND as f64;
    let sub_b = trace5(&v_bar_b) / ND as f64;
    let mut v_a = v_full_a;
    let mut v_b = v_full_b;
    for i in 0..ND {
        v_a[i][i] -= sub_a;
        v_b[i][i] -= sub_b;
    }
    (v_a, v_b, energy)
}

/// Radial Slater-Condon integrals `F^2`, `F^4` (Hartree) of a normalized d shell
/// (legacy d-only path; kept for the unit invariants). See module docs.
pub fn radial_f2_f4(primitive_exponents: &[f64], primitive_coeffs: &[f64]) -> Result<(f64, f64)> {
    if primitive_exponents.len() != primitive_coeffs.len() || primitive_exponents.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "one-center d radial: empty/mismatched primitives".to_string(),
        ));
    }
    let g = |r: f64| -> f64 {
        let r2 = r * r;
        primitive_exponents
            .iter()
            .zip(primitive_coeffs.iter())
            .map(|(&a, &c)| c * (-a * r2).exp())
            .sum()
    };
    let a_min = primitive_exponents
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let r_max = (12.0 / a_min.max(1.0e-6)).sqrt().max(20.0);
    let n: usize = 4000;
    let h = r_max / n as f64;
    let mut norm = 0.0;
    for i in 0..=n {
        let r = i as f64 * h;
        let w = simpson_weight(i, n);
        let rr = r * r;
        norm += w * rr * rr * rr * g(r) * g(r);
    }
    norm *= h / 3.0;
    if !(norm > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "one-center d radial: non-positive radial norm".to_string(),
        ));
    }
    let scale2 = (5.0 / (4.0 * PI)) / norm;
    let mut f = [0.0_f64; 2];
    let dens: Vec<f64> = (0..=n)
        .map(|i| {
            let r = i as f64 * h;
            let rr = r * r;
            rr * rr * rr * g(r) * g(r) * scale2
        })
        .collect();
    for (fi, &k) in [2usize, 4usize].iter().enumerate() {
        let mut acc = 0.0;
        for i in 0..=n {
            let ri = i as f64 * h;
            let wi = simpson_weight(i, n);
            if dens[i] == 0.0 {
                continue;
            }
            let mut inner = 0.0;
            for j in 0..=n {
                let rj = j as f64 * h;
                let wj = simpson_weight(j, n);
                let (rl, rg) = if ri <= rj { (ri, rj) } else { (rj, ri) };
                if rg <= 0.0 {
                    continue;
                }
                let kernel = rl.powi(k as i32) / rg.powi(k as i32 + 1);
                inner += wj * dens[j] * kernel;
            }
            acc += wi * dens[i] * inner * (h / 3.0);
        }
        f[fi] = acc * (h / 3.0);
    }
    Ok((f[0], f[1]))
}

fn simpson_weight(i: usize, n: usize) -> f64 {
    if i == 0 || i == n {
        1.0
    } else if i % 2 == 1 {
        4.0
    } else {
        2.0
    }
}

fn cart_label_to_index(label: &str) -> Option<usize> {
    match label {
        "dx2-y2" => Some(0),
        "dz2" => Some(1),
        "dxy" => Some(2),
        "dxz" => Some(3),
        "dyz" => Some(4),
        _ => None,
    }
}

// ===========================================================================
// Generalized onsite Fock exchange (OFX): s/p/d + cross-shell, dual density.
// ===========================================================================

/// Universal angular index size: s(1) + p(3) + d(5).
const NU: usize = 9;

/// OFX multipole channels (the `k = 0` monopole stays in the GFN2 hardness/AES).
const OFX_KS: [usize; 4] = [1, 2, 3, 4];

/// Decode the universal angular index into `(l, m)`.
fn u_decode(u: usize) -> (usize, usize) {
    match u {
        0 => (0, 0),
        1..=3 => (1, u - 1),
        _ => (2, u - 4),
    }
}

/// Map `(l, m)` to the universal angular index.
fn u_encode(l: usize, m: usize) -> usize {
    match l {
        0 => 0,
        1 => 1 + m,
        _ => 4 + m,
    }
}

/// Real solid-harmonic angular value `z_{lm}(n)` normalized so that
/// `int z_{lm}^2 dO = 4 pi / (2 l + 1)` (the GFN2 Cartesian-to-spherical
/// convention; matches `basis::spherical_components`).
fn angular_value(l: usize, m: usize, n: [f64; 3]) -> f64 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let s3 = 3.0_f64.sqrt();
    match (l, m) {
        (0, _) => 1.0,
        (1, 0) => x,
        (1, 1) => y,
        (1, 2) => z,
        (2, 0) => 0.5 * s3 * (x * x - y * y),
        (2, 1) => 0.5 * (x * x + y * y) - z * z,
        (2, 2) => s3 * x * y,
        (2, 3) => s3 * x * z,
        (2, 4) => s3 * y * z,
        _ => 0.0,
    }
}

/// Universal angular tensors `A^k_{ab,cd}` for `k in {1,2,3,4}`, each `9^4`.
/// Heap-stored (a `Vec` of four `9^4` sub-tensors): the full `9^4 x 4` array is
/// ~210 KB and overflowed the stack when built/returned by value (debug builds,
/// d-metal atoms). The `a[ki][a][b][c][d]` indexing is unchanged.
fn universal_tensors() -> &'static Vec<[[[[f64; NU]; NU]; NU]; NU]> {
    static CACHE: OnceLock<Vec<[[[[f64; NU]; NU]; NU]; NU]>> = OnceLock::new();
    CACHE.get_or_init(build_universal_tensors)
}

fn build_universal_tensors() -> Vec<[[[[f64; NU]; NU]; NU]; NU]> {
    let grid = angular_grid();
    let ng = grid.points.len();
    let mut zz = vec![[[0.0_f64; NU]; NU]; ng];
    let mut zval = vec![[0.0_f64; NU]; ng];
    for g in 0..ng {
        for u in 0..NU {
            let (l, m) = u_decode(u);
            zval[g][u] = angular_value(l, m, grid.points[g]);
        }
        for a in 0..NU {
            for b in 0..NU {
                zz[g][a][b] = zval[g][a] * zval[g][b];
            }
        }
    }
    // Build the four 9^4 sub-tensors in parallel (one per k; each independent
    // and ~52 KB). This angular tensor is geometry-independent but the single
    // most expensive OFX step, and it is rebuilt once per process, so
    // parallelizing it speeds every calculation (and the per-species benchmark).
    use rayon::prelude::*;
    OFX_KS
        .par_iter()
        .map(|&k| {
            let mut sub = [[[[0.0_f64; NU]; NU]; NU]; NU];
            for g1 in 0..ng {
                let w1 = grid.weights[g1];
                let n1 = grid.points[g1];
                for g2 in 0..ng {
                    let w2 = grid.weights[g2];
                    let n2 = grid.points[g2];
                    let dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
                    let pk = legendre_general(k, dot) * w1 * w2;
                    if pk == 0.0 {
                        continue;
                    }
                    for a in 0..NU {
                        for b in 0..NU {
                            let ab = zz[g1][a][b] * pk;
                            if ab == 0.0 {
                                continue;
                            }
                            for c in 0..NU {
                                for d in 0..NU {
                                    sub[a][b][c][d] += ab * zz[g2][c][d];
                                }
                            }
                        }
                    }
                }
            }
            sub
        })
        .collect()
}

/// Common radial grid for an atom's shells.
struct RadialGrid {
    r: Vec<f64>,
    w: Vec<f64>,
    h: f64,
    n: usize,
}

fn radial_grid(min_exponent: f64) -> RadialGrid {
    let r_max = (12.0 / min_exponent.max(1.0e-6)).sqrt().max(20.0);
    let n: usize = 2000;
    let h = r_max / n as f64;
    let r: Vec<f64> = (0..=n).map(|i| i as f64 * h).collect();
    let w: Vec<f64> = (0..=n).map(|i| simpson_weight(i, n)).collect();
    RadialGrid { r, w, h, n }
}

/// Normalized radial AO `R_l(r) = r^l g(r)` on the grid, with `g` renormalized so
/// that `int R_l^2 r^2 dr = (2 l + 1) / (4 pi)` (unit AO norm with the angular
/// convention of `angular_value`).
fn normalized_radial(
    grid: &RadialGrid,
    l: usize,
    exps: &[f64],
    coeffs: &[f64],
) -> Result<Vec<f64>> {
    if exps.len() != coeffs.len() || exps.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "OFX radial: empty/mismatched primitives".to_string(),
        ));
    }
    let mut rad = vec![0.0_f64; grid.n + 1];
    for i in 0..=grid.n {
        let r = grid.r[i];
        let r2 = r * r;
        let g: f64 = exps
            .iter()
            .zip(coeffs.iter())
            .map(|(&a, &c)| c * (-a * r2).exp())
            .sum();
        rad[i] = r.powi(l as i32) * g;
    }
    let mut norm = 0.0;
    for i in 0..=grid.n {
        norm += grid.w[i] * rad[i] * rad[i] * grid.r[i] * grid.r[i];
    }
    norm *= grid.h / 3.0;
    if !(norm > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "OFX radial: non-positive radial norm".to_string(),
        ));
    }
    let scale = (((2.0 * l as f64 + 1.0) / (4.0 * PI)) / norm).sqrt();
    for v in rad.iter_mut() {
        *v *= scale;
    }
    Ok(rad)
}

/// Slater integral `R^k = int int rho_bra(r1) (r_<^k / r_>^{k+1}) rho_ket(r2) dr`
/// with `rho_xy(r) = R_x(r) R_y(r) r^2`, via the `O(n)` Hartree recursion.
fn slater_rk(grid: &RadialGrid, rho_bra: &[f64], rho_ket: &[f64], k: usize) -> f64 {
    let n = grid.n;
    let h = grid.h;
    let r = &grid.r;
    let ki = k as i32;
    // lower(i) = int_0^{r_i} rho_ket(r') r'^k dr'  (cumulative trapezoid)
    let mut lower = vec![0.0_f64; n + 1];
    let mut acc = 0.0;
    for i in 1..=n {
        let f0 = rho_ket[i - 1] * r[i - 1].powi(ki);
        let f1 = rho_ket[i] * r[i].powi(ki);
        acc += 0.5 * (f0 + f1) * h;
        lower[i] = acc;
    }
    // upper(i) = int_{r_i}^inf rho_ket(r') r'^{-(k+1)} dr'  (cumulative from top)
    let mut upper = vec![0.0_f64; n + 1];
    let mut acc2 = 0.0;
    for i in (0..n).rev() {
        let g0 = if r[i] > 0.0 {
            rho_ket[i] / r[i].powi(ki + 1)
        } else {
            0.0
        };
        let g1 = rho_ket[i + 1] / r[i + 1].powi(ki + 1);
        acc2 += 0.5 * (g0 + g1) * h;
        upper[i] = acc2;
    }
    // R^k = int rho_bra(r) [ lower(r)/r^{k+1} + r^k upper(r) ] dr
    let mut res = 0.0;
    let yk = |i: usize| -> f64 {
        let t1 = if r[i] > 0.0 {
            lower[i] / r[i].powi(ki + 1)
        } else {
            0.0
        };
        t1 + r[i].powi(ki) * upper[i]
    };
    for i in 1..=n {
        res += 0.5 * (rho_bra[i - 1] * yk(i - 1) + rho_bra[i] * yk(i)) * h;
    }
    res
}

/// Map an AO `(angular, cart_label)` to its within-shell `m` index.
fn ao_m_index(angular: AngularMomentum, cart_label: &str) -> Option<usize> {
    match angular {
        AngularMomentum::S => (cart_label == "s").then_some(0),
        AngularMomentum::P => match cart_label {
            "px" => Some(0),
            "py" => Some(1),
            "pz" => Some(2),
            _ => None,
        },
        AngularMomentum::D => cart_label_to_index(cart_label),
        _ => None,
    }
}

/// Per-atom onsite exchange tensor over the atom's combined angular orbitals.
#[derive(Clone, Debug)]
struct OfxAtomTensor {
    /// Global AO index of each combined orbital (per-atom).
    ao_indices: Vec<usize>,
    /// `v[(((a*n+b)*n+c)*n+d)] = (ab|cd)` onsite ERI (k>=1 channels). Shared
    /// (via `Arc`) across all atoms of the same element, since the onsite ERIs
    /// depend only on the element's radial basis and the universal angular
    /// tensors, not on geometry.
    v: Arc<Vec<f64>>,
    n: usize,
}

impl OfxAtomTensor {
    #[inline]
    fn get(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.v[((a * self.n + b) * self.n + c) * self.n + d]
    }

    /// Exchange operator `K(X)_{ab} = sum_{cd} (a c|d b) X_{dc}` (the d-block
    /// convention generalized to the combined orbital index).
    fn exchange(&self, x: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut kk = vec![0.0_f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    for d in 0..n {
                        s += self.get(a, c, d, b) * x[d * n + c];
                    }
                }
                kk[a * n + b] = s;
            }
        }
        kk
    }
}

/// Build the per-atom OFX tensor from the atom's normalized radial shells.
/// Returns the tensor and the combined-orbital index list per shell.
fn build_atom_tensor(
    shells: &[(usize, Vec<usize>, Vec<f64>)],
    grid: &RadialGrid,
) -> (OfxAtomTensor, Vec<Vec<usize>>) {
    let mut ao_indices = Vec::new();
    let mut us = Vec::new();
    let mut sh_of = Vec::new();
    let mut shells_orbitals: Vec<Vec<usize>> = Vec::new();
    for (si, (l, aoidx, _rad)) in shells.iter().enumerate() {
        let mut orbs = Vec::new();
        for (m, &gi) in aoidx.iter().enumerate() {
            orbs.push(ao_indices.len());
            ao_indices.push(gi);
            us.push(u_encode(*l, m));
            sh_of.push(si);
        }
        shells_orbitals.push(orbs);
    }
    let n = ao_indices.len();
    let ns = shells.len();
    // Radial product densities rho[si*ns+sj](r) = R_i R_j r^2.
    let mut rho = vec![Vec::new(); ns * ns];
    for i in 0..ns {
        for j in 0..ns {
            let ri = &shells[i].2;
            let rj = &shells[j].2;
            let mut v = vec![0.0_f64; grid.n + 1];
            for g in 0..=grid.n {
                v[g] = ri[g] * rj[g] * grid.r[g] * grid.r[g];
            }
            rho[i * ns + j] = v;
        }
    }
    let a = universal_tensors();
    let mut rk_cache: HashMap<(usize, usize, usize), f64> = HashMap::new();
    let mut v = vec![0.0_f64; n * n * n * n];
    for ia in 0..n {
        for ib in 0..n {
            let pab = sh_of[ia] * ns + sh_of[ib];
            for ic in 0..n {
                for id in 0..n {
                    let pcd = sh_of[ic] * ns + sh_of[id];
                    let mut acc = 0.0;
                    for (ki, &k) in OFX_KS.iter().enumerate() {
                        let ang = a[ki][us[ia]][us[ib]][us[ic]][us[id]];
                        if ang == 0.0 {
                            continue;
                        }
                        let rk = *rk_cache
                            .entry((pab, pcd, k))
                            .or_insert_with(|| slater_rk(grid, &rho[pab], &rho[pcd], k));
                        acc += ang * rk;
                    }
                    v[((ia * n + ib) * n + ic) * n + id] = acc;
                }
            }
        }
    }
    (
        OfxAtomTensor {
            ao_indices,
            v: Arc::new(v),
            n,
        },
        shells_orbitals,
    )
}

/// Per-shell spherical (diagonal-averaged) projection of a combined block.
fn spherical_project(block: &[f64], n: usize, shells_orbitals: &[Vec<usize>]) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for orbs in shells_orbitals {
        if orbs.is_empty() {
            continue;
        }
        let avg: f64 = orbs.iter().map(|&i| block[i * n + i]).sum::<f64>() / orbs.len() as f64;
        for &i in orbs {
            out[i * n + i] = avg;
        }
    }
    out
}

/// Onsite exchange energy `E = -1/2 lambda sum_s Tr[B^s K(B^s)]`.
fn exchange_energy(tensor: &OfxAtomTensor, lambda: f64, b_alpha: &[f64], b_beta: &[f64]) -> f64 {
    let ka = tensor.exchange(b_alpha);
    let kb = tensor.exchange(b_beta);
    let mut e = 0.0;
    for i in 0..b_alpha.len() {
        e += b_alpha[i] * ka[i] + b_beta[i] * kb[i];
    }
    -0.5 * lambda * e
}

/// Onsite Fock-exchange correction for one atom block (combined orbitals) acting
/// on the dual fluctuation blocks `b_alpha/beta`, with the spherical reference
/// subtracted. Returns `(V_alpha, V_beta, energy)` (potentials are `dE/dB^s`).
fn atom_correction(
    tensor: &OfxAtomTensor,
    lambda: f64,
    b_alpha: &[f64],
    b_beta: &[f64],
    n: usize,
    shells_orbitals: &[Vec<usize>],
) -> (Vec<f64>, Vec<f64>, f64) {
    let bar_a = spherical_project(b_alpha, n, shells_orbitals);
    let bar_b = spherical_project(b_beta, n, shells_orbitals);

    let energy = exchange_energy(tensor, lambda, b_alpha, b_beta)
        - exchange_energy(tensor, lambda, &bar_a, &bar_b);

    let ka = tensor.exchange(b_alpha);
    let kb = tensor.exchange(b_beta);
    let kbar_a = tensor.exchange(&bar_a);
    let kbar_b = tensor.exchange(&bar_b);
    let mut va = vec![0.0_f64; n * n];
    let mut vb = vec![0.0_f64; n * n];
    for i in 0..n * n {
        va[i] = -lambda * ka[i];
        vb[i] = -lambda * kb[i];
    }
    // Subtract the per-shell diagonal projection of the spherical-reference
    // potential P(V[Bbar]) (the derivative of E[Bbar] w.r.t. B^s).
    for orbs in shells_orbitals {
        if orbs.is_empty() {
            continue;
        }
        let inv = 1.0 / orbs.len() as f64;
        let sub_a: f64 = orbs
            .iter()
            .map(|&i| -lambda * kbar_a[i * n + i])
            .sum::<f64>()
            * inv;
        let sub_b: f64 = orbs
            .iter()
            .map(|&i| -lambda * kbar_b[i * n + i])
            .sum::<f64>()
            * inv;
        for &i in orbs {
            va[i * n + i] -= sub_a;
            vb[i * n + i] -= sub_b;
        }
    }
    (va, vb, energy)
}

/// One OFX atom: its onsite tensor and the per-shell orbital index lists.
#[derive(Clone, Debug)]
struct OfxAtom {
    tensor: OfxAtomTensor,
    shells_orbitals: Vec<Vec<usize>>,
}

/// Element/basis signature of an atom's OFX shells: `(l, exponent_bits,
/// coefficient_bits)` per shell, in shell order. Atoms sharing a signature have
/// identical onsite tensors.
type OfxTensorSignature = Vec<(usize, Vec<u64>, Vec<u64>)>;

/// The geometry-independent part of an atom's OFX data, shared across all atoms
/// of the same element.
struct CachedOfxTensor {
    v: Arc<Vec<f64>>,
    n: usize,
    shells_orbitals: Vec<Vec<usize>>,
}

/// Process-global memoization of the per-element onsite tensors. The onsite
/// ERIs depend only on the element's radial basis (exponents/coefficients) and
/// the universal angular tensors — never on geometry — so a tensor built once is
/// reused for every other atom of that element, across both the SCF and gradient
/// `build` calls and across every geometry-optimization step. This turns the
/// dominant `build_context` cost (the per-atom radial Slater-Condon integration,
/// previously redone for every atom) into a one-off per unique element.
fn ofx_tensor_cache() -> &'static Mutex<HashMap<OfxTensorSignature, Arc<CachedOfxTensor>>> {
    static CACHE: OnceLock<Mutex<HashMap<OfxTensorSignature, Arc<CachedOfxTensor>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Precomputed onsite Fock-exchange (OFX) context: every atom with onsite
/// exchange anisotropy gets a correction. The onsite ERIs are
/// distance/`omega`-independent, so the energy has no explicit nuclear
/// derivative *at fixed AO density*; with the dual density `dP~ = 1/2(dP S+S dP)`
/// it acquires an explicit overlap derivative handled in the gradient module.
#[derive(Clone, Debug)]
pub struct OneCenterDContext {
    atoms: Vec<OfxAtom>,
    lambda: f64,
}

impl OneCenterDContext {
    /// Build from the AO basis. With `d_only == false` every atom carrying an
    /// anisotropic onsite exchange (at least a p or d shell, or s-p/p-d cross
    /// terms) gets a correction over all its s/p/d shells. With `d_only == true`
    /// only d shells contribute (no s/p, no cross terms) — this avoids
    /// double-counting GFN2's effective s/p exchange on light elements.
    /// `lambda` scales the exchange (1.0 for the parameter-free prototype).
    pub fn build(basis: &BasisSet, lambda: f64, d_only: bool) -> Result<Self> {
        let _profile = crate::profile::scope("one_center_d.build_context");
        struct ShellAccum {
            l: usize,
            n_m: usize,
            ao: Vec<Option<usize>>,
            exps: Vec<f64>,
            coeffs: Vec<f64>,
        }
        let mut atoms: BTreeMap<usize, BTreeMap<usize, ShellAccum>> = BTreeMap::new();
        for (idx, ao) in basis.aos.iter().enumerate() {
            let (l, n_m) = match ao.angular {
                AngularMomentum::D => (2usize, 5usize),
                AngularMomentum::S if !d_only => (0, 1),
                AngularMomentum::P if !d_only => (1, 3),
                _ => continue,
            };
            let m = match ao_m_index(ao.angular, ao.cart_label) {
                Some(m) => m,
                None => continue,
            };
            let shell = atoms
                .entry(ao.atom_index)
                .or_default()
                .entry(ao.shell_index)
                .or_insert_with(|| ShellAccum {
                    l,
                    n_m,
                    ao: vec![None; n_m],
                    exps: ao.primitives.iter().map(|p| p.exponent).collect(),
                    coeffs: ao.primitives.iter().map(|p| p.coefficient).collect(),
                });
            shell.ao[m] = Some(idx);
        }
        let mut ofx_atoms = Vec::new();
        for (_atom, shells_map) in atoms {
            let mut shells: Vec<(usize, Vec<usize>, Vec<f64>, Vec<f64>)> = Vec::new();
            for (_si, sh) in shells_map {
                let mut aoidx = Vec::with_capacity(sh.n_m);
                for slot in &sh.ao {
                    match slot {
                        Some(i) => aoidx.push(*i),
                        None => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "incomplete shell (l={}) for OFX",
                                sh.l
                            )))
                        }
                    }
                }
                shells.push((sh.l, aoidx, sh.exps, sh.coeffs));
            }
            let min_exp = shells
                .iter()
                .flat_map(|s| s.2.iter().cloned())
                .fold(f64::INFINITY, f64::min);
            if !min_exp.is_finite() {
                continue;
            }
            // Per-atom global AO indices, in the same shell/m order the tensor
            // builder assigns its local orbital index.
            let ao_indices: Vec<usize> = shells.iter().flat_map(|s| s.1.iter().copied()).collect();
            // Element/basis signature keying the geometry-independent tensor.
            let signature: OfxTensorSignature = shells
                .iter()
                .map(|(l, _, exps, coeffs)| {
                    (
                        *l,
                        exps.iter().map(|x| x.to_bits()).collect(),
                        coeffs.iter().map(|x| x.to_bits()).collect(),
                    )
                })
                .collect();
            let cached = {
                let mut cache = ofx_tensor_cache()
                    .lock()
                    .expect("OFX tensor cache mutex poisoned");
                if let Some(hit) = cache.get(&signature) {
                    Arc::clone(hit)
                } else {
                    let grid = radial_grid(min_exp);
                    let mut radial_shells: Vec<(usize, Vec<usize>, Vec<f64>)> = Vec::new();
                    for (l, aoidx, exps, coeffs) in &shells {
                        let rad = normalized_radial(&grid, *l, exps, coeffs)?;
                        radial_shells.push((*l, aoidx.clone(), rad));
                    }
                    let (tensor, shells_orbitals) = build_atom_tensor(&radial_shells, &grid);
                    let entry = Arc::new(CachedOfxTensor {
                        v: tensor.v,
                        n: tensor.n,
                        shells_orbitals,
                    });
                    cache.insert(signature, Arc::clone(&entry));
                    entry
                }
            };
            if cached.v.iter().all(|&x| x.abs() < 1.0e-14) {
                continue;
            }
            ofx_atoms.push(OfxAtom {
                tensor: OfxAtomTensor {
                    ao_indices,
                    v: Arc::clone(&cached.v),
                    n: cached.n,
                },
                shells_orbitals: cached.shells_orbitals.clone(),
            });
        }
        Ok(Self {
            atoms: ofx_atoms,
            lambda,
        })
    }

    /// Whether any atom carries an OFX correction (otherwise the term is inert).
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Embedded onsite-exchange spin potentials `V_full^sigma = dE/dP~^sigma`
    /// (zero outside the atom blocks) for the dual fluctuation
    /// `dP~ = 1/2 (dP S + S dP)`, together with the total correction energy.
    /// `apply` dresses these into the Fock; the gradient module uses them to
    /// build the explicit `dS/dR` adjoint.
    pub fn dual_potentials(
        &self,
        dp_alpha: &Matrix,
        dp_beta: &Matrix,
        overlap: &Matrix,
    ) -> (Matrix, Matrix, f64) {
        let _profile = crate::profile::scope("one_center_d.dual_potentials");
        let n = overlap.rows();
        let pt_a = dual_density(dp_alpha, overlap);
        let pt_b = dual_density(dp_beta, overlap);
        let mut vfull_a = Matrix::zeros(n, n);
        let mut vfull_b = Matrix::zeros(n, n);
        let mut energy = 0.0;
        for atom in &self.atoms {
            let na = atom.tensor.n;
            let aoi = &atom.tensor.ao_indices;
            let mut ba = vec![0.0_f64; na * na];
            let mut bb = vec![0.0_f64; na * na];
            for i in 0..na {
                for j in 0..na {
                    ba[i * na + j] = pt_a[(aoi[i], aoi[j])];
                    bb[i * na + j] = pt_b[(aoi[i], aoi[j])];
                }
            }
            let (va, vb, e) = atom_correction(
                &atom.tensor,
                self.lambda,
                &ba,
                &bb,
                na,
                &atom.shells_orbitals,
            );
            energy += e;
            for i in 0..na {
                for j in 0..na {
                    vfull_a[(aoi[i], aoi[j])] += va[i * na + j];
                    vfull_b[(aoi[i], aoi[j])] += vb[i * na + j];
                }
            }
        }
        (vfull_a, vfull_b, energy)
    }

    /// Add the onsite Fock-exchange spin potentials to `fock_alpha/beta` (in
    /// place) from the spin density fluctuations `dp_alpha/beta` (full AO
    /// matrices) and the overlap `S`, acting on the dual fluctuation
    /// `dP~ = 1/2 (dP S + S dP)`. Returns the total correction energy.
    pub fn apply(
        &self,
        dp_alpha: &Matrix,
        dp_beta: &Matrix,
        overlap: &Matrix,
        fock_alpha: &mut Matrix,
        fock_beta: &mut Matrix,
    ) -> f64 {
        let _profile = crate::profile::scope("one_center_d.apply");
        let (vfull_a, vfull_b, energy) = self.dual_potentials(dp_alpha, dp_beta, overlap);
        add_dual_fock(fock_alpha, &vfull_a, overlap);
        add_dual_fock(fock_beta, &vfull_b, overlap);
        energy
    }
}

/// Dual fluctuation `1/2 (dP S + S dP) = 1/2 (M + M^T)` with `M = dP S`.
fn dual_density(dp: &Matrix, s: &Matrix) -> Matrix {
    let m = dp.matmul(s).expect("OFX dual: dP*S dimension");
    let n = dp.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = 0.5 * (m[(i, j)] + m[(j, i)]);
        }
    }
    out
}

/// Add the dual-density Fock contribution `1/2 (S V + V S) = 1/2 (N + N^T)` with
/// `N = S V` (the adjoint of `dP -> dP~`).
fn add_dual_fock(fock: &mut Matrix, vfull: &Matrix, s: &Matrix) {
    let nmat = s.matmul(vfull).expect("OFX dual: S*V dimension");
    let n = fock.rows();
    for i in 0..n {
        for j in 0..n {
            fock[(i, j)] += 0.5 * (nmat[(i, j)] + nmat[(j, i)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_density(seed: f64) -> [[f64; ND]; ND] {
        let mut d = [[0.0_f64; ND]; ND];
        for i in 0..ND {
            for j in 0..=i {
                let v = (0.3 * (i as f64 + 1.0) - 0.2 * (j as f64 + 1.0) + seed).sin() * 0.1;
                d[i][j] = v;
                d[j][i] = v;
            }
        }
        d
    }

    #[test]
    fn angular_tensor_has_expected_symmetries() {
        let a = angular_tensors();
        for t in a.iter() {
            for m in 0..ND {
                for n in 0..ND {
                    for p in 0..ND {
                        for q in 0..ND {
                            assert!((t[m][n][p][q] - t[n][m][p][q]).abs() < 1e-10);
                            assert!((t[m][n][p][q] - t[m][n][q][p]).abs() < 1e-10);
                            assert!((t[m][n][p][q] - t[p][q][m][n]).abs() < 1e-10);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_fluctuation_gives_zero() {
        let tensor = OneCenterDTensor::from_slater_condon(0.5, 0.3);
        let zero = [[0.0_f64; ND]; ND];
        let (va, vb, e) = one_center_correction(&tensor, 1.0, &zero, &zero);
        assert!(e.abs() < 1e-14);
        assert!(frob5(&va, &va).sqrt() < 1e-14);
        assert!(frob5(&vb, &vb).sqrt() < 1e-14);
    }

    #[test]
    fn spherical_density_gives_zero_correction() {
        let tensor = OneCenterDTensor::from_slater_condon(0.5, 0.3);
        let mut d = [[0.0_f64; ND]; ND];
        for i in 0..ND {
            d[i][i] = 0.37;
        }
        let mut db = [[0.0_f64; ND]; ND];
        for i in 0..ND {
            db[i][i] = 0.21;
        }
        let (va, vb, e) = one_center_correction(&tensor, 1.0, &d, &db);
        assert!(e.abs() < 1e-12, "spherical energy {e}");
        assert!(frob5(&va, &va).sqrt() < 1e-12, "spherical V_alpha nonzero");
        assert!(frob5(&vb, &vb).sqrt() < 1e-12, "spherical V_beta nonzero");
    }

    #[test]
    fn energy_fock_consistency() {
        let tensor = OneCenterDTensor::from_slater_condon(0.5, 0.3);
        let da = sample_density(0.0);
        let db = sample_density(1.3);
        let xa = sample_density(2.6);
        let xb = sample_density(3.9);
        let (va, vb, _e) = one_center_correction(&tensor, 1.0, &da, &db);
        let analytic = frob5(&xa, &va) + frob5(&xb, &vb);

        let energy = |eta: f64| {
            let mut pa = da;
            let mut pb = db;
            for i in 0..ND {
                for j in 0..ND {
                    pa[i][j] += eta * xa[i][j];
                    pb[i][j] += eta * xb[i][j];
                }
            }
            one_center_correction(&tensor, 1.0, &pa, &pb).2
        };
        let h = 1e-6;
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-7 * (1.0 + analytic.abs()),
            "energy-Fock {analytic} vs FD {fd}"
        );
    }

    #[test]
    fn radial_f2_f4_positive_and_ordered() {
        let (f2, f4) = radial_f2_f4(&[0.5], &[1.0]).unwrap();
        assert!(f2 > 0.0, "F2 = {f2}");
        assert!(f4 > 0.0, "F4 = {f4}");
        assert!(f2 > f4, "expected F2 > F4, got {f2} vs {f4}");
    }

    // --- Generalized OFX tests --------------------------------------------

    #[test]
    fn universal_tensor_symmetries() {
        let a = universal_tensors();
        for t in a.iter() {
            for p in 0..NU {
                for q in 0..NU {
                    for r in 0..NU {
                        for s in 0..NU {
                            assert!((t[p][q][r][s] - t[q][p][r][s]).abs() < 1e-9);
                            assert!((t[p][q][r][s] - t[p][q][s][r]).abs() < 1e-9);
                            assert!((t[p][q][r][s] - t[r][s][p][q]).abs() < 1e-9);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn slater_rk_matches_legacy_f2_f4() {
        // The O(n) generalized Slater integral for the d-d radial product must
        // reproduce the legacy O(n^2) F2/F4 within the grid accuracy.
        let exps = [0.8_f64, 0.2];
        let coeffs = [0.6_f64, 0.5];
        let (f2, f4) = radial_f2_f4(&exps, &coeffs).unwrap();
        let min_exp = 0.2;
        let grid = radial_grid(min_exp);
        let rad = normalized_radial(&grid, 2, &exps, &coeffs).unwrap();
        let rho: Vec<f64> = (0..=grid.n)
            .map(|i| rad[i] * rad[i] * grid.r[i] * grid.r[i])
            .collect();
        let r2 = slater_rk(&grid, &rho, &rho, 2);
        let r4 = slater_rk(&grid, &rho, &rho, 4);
        assert!((r2 - f2).abs() < 2e-3 * (1.0 + f2.abs()), "F2 {f2} vs {r2}");
        assert!((r4 - f4).abs() < 2e-3 * (1.0 + f4.abs()), "F4 {f4} vs {r4}");
    }

    /// Build a synthetic single-atom OFX context with an s + p shell over AO
    /// indices 0..=3 (s at 0; px,py,pz at 1,2,3), unit exponents.
    fn synthetic_sp_atom() -> (OfxAtom, RadialGrid) {
        let grid = radial_grid(0.5);
        let rs = normalized_radial(&grid, 0, &[0.7], &[1.0]).unwrap();
        let rp = normalized_radial(&grid, 1, &[0.5], &[1.0]).unwrap();
        let shells = vec![(0usize, vec![0usize], rs), (1usize, vec![1, 2, 3], rp)];
        let (tensor, shells_orbitals) = build_atom_tensor(&shells, &grid);
        (
            OfxAtom {
                tensor,
                shells_orbitals,
            },
            grid,
        )
    }

    fn sym_block(n: usize, seed: f64) -> Vec<f64> {
        let mut b = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = (0.3 * (i as f64 + 1.0) - 0.17 * (j as f64 + 1.0) + seed).sin() * 0.12;
                b[i * n + j] = v;
                b[j * n + i] = v;
            }
        }
        b
    }

    #[test]
    fn ofx_atom_zero_and_spherical_give_zero() {
        let (atom, _grid) = synthetic_sp_atom();
        let n = atom.tensor.n;
        let zero = vec![0.0_f64; n * n];
        let (va, vb, e) =
            atom_correction(&atom.tensor, 1.0, &zero, &zero, n, &atom.shells_orbitals);
        assert!(e.abs() < 1e-14);
        assert!(va.iter().all(|&x| x.abs() < 1e-14));
        assert!(vb.iter().all(|&x| x.abs() < 1e-14));

        // Per-shell spherical (block diagonal, constant within shell).
        let mut sph = vec![0.0_f64; n * n];
        for &i in &atom.shells_orbitals[0] {
            sph[i * n + i] = 0.31;
        }
        for &i in &atom.shells_orbitals[1] {
            sph[i * n + i] = 0.19;
        }
        let (va, vb, e) = atom_correction(&atom.tensor, 1.0, &sph, &sph, n, &atom.shells_orbitals);
        assert!(e.abs() < 1e-10, "spherical OFX energy {e}");
        assert!(va.iter().all(|&x| x.abs() < 1e-10), "spherical V_alpha");
        assert!(vb.iter().all(|&x| x.abs() < 1e-10), "spherical V_beta");
    }

    #[test]
    fn ofx_atom_energy_fock_consistency() {
        let (atom, _grid) = synthetic_sp_atom();
        let n = atom.tensor.n;
        let ba = sym_block(n, 0.0);
        let bb = sym_block(n, 1.1);
        let xa = sym_block(n, 2.2);
        let xb = sym_block(n, 3.3);
        let (va, vb, _e) = atom_correction(&atom.tensor, 1.0, &ba, &bb, n, &atom.shells_orbitals);
        let analytic: f64 = (0..n * n).map(|i| xa[i] * va[i] + xb[i] * vb[i]).sum();
        let energy = |eta: f64| {
            let pa: Vec<f64> = (0..n * n).map(|i| ba[i] + eta * xa[i]).collect();
            let pb: Vec<f64> = (0..n * n).map(|i| bb[i] + eta * xb[i]).collect();
            atom_correction(&atom.tensor, 1.0, &pa, &pb, n, &atom.shells_orbitals).2
        };
        let h = 1e-6;
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-6 * (1.0 + analytic.abs()),
            "OFX energy-Fock {analytic} vs FD {fd}"
        );
    }

    #[test]
    fn ofx_rotational_invariance_p_shell() {
        // Rotate a p-shell density block by a 3D rotation; the onsite exchange
        // energy must be invariant. (s is a scalar; px,py,pz rotate as a vector.)
        let (atom, _grid) = synthetic_sp_atom();
        let n = atom.tensor.n; // 4: s, px, py, pz
                               // Random-ish rotation about z then y.
        let (ca, sa) = (0.6_f64.cos(), 0.6_f64.sin());
        let (cb, sb) = (0.9_f64.cos(), 0.9_f64.sin());
        // Rotation matrix on (px,py,pz): Rz then Ry.
        let rz = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]];
        let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let mut rot = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    rot[i][j] += ry[i][k] * rz[k][j];
                }
            }
        }
        // Full 4x4 orbital transform U (s invariant, p block = rot).
        let mut u = [[0.0_f64; 4]; 4];
        u[0][0] = 1.0;
        for i in 0..3 {
            for j in 0..3 {
                u[i + 1][j + 1] = rot[i][j];
            }
        }
        let ba = sym_block(n, 0.5);
        let bb = sym_block(n, 1.7);
        // Rotated block B' = U B U^T.
        let rotate = |b: &[f64]| -> Vec<f64> {
            let mut tmp = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0.0;
                    for p in 0..n {
                        for q in 0..n {
                            s += u[i][p] * b[p * n + q] * u[j][q];
                        }
                    }
                    tmp[i * n + j] = s;
                }
            }
            tmp
        };
        let e0 = atom_correction(&atom.tensor, 1.0, &ba, &bb, n, &atom.shells_orbitals).2;
        let rba = rotate(&ba);
        let rbb = rotate(&bb);
        let e1 = atom_correction(&atom.tensor, 1.0, &rba, &rbb, n, &atom.shells_orbitals).2;
        assert!(
            (e0 - e1).abs() < 1e-9 * (1.0 + e0.abs()),
            "OFX not rotationally invariant: {e0} vs {e1}"
        );
    }

    #[test]
    fn dual_fock_energy_consistency() {
        // Full apply path: E[P + eta X] FD vs Tr[X . F_ofx] with the dual density.
        let (atom, _grid) = synthetic_sp_atom();
        let n = 4usize;
        let ctx = OneCenterDContext {
            atoms: vec![atom],
            lambda: 1.0,
        };
        // A symmetric positive-definite-ish overlap (not identity, to exercise dual).
        let mut s = Matrix::zeros(n, n);
        for i in 0..n {
            s[(i, i)] = 1.0;
        }
        s[(0, 1)] = 0.12;
        s[(1, 0)] = 0.12;
        s[(2, 3)] = 0.08;
        s[(3, 2)] = 0.08;
        let mk = |seed: f64| -> Matrix {
            let b = sym_block(n, seed);
            let mut m = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    m[(i, j)] = b[i * n + j];
                }
            }
            m
        };
        let dpa = mk(0.3);
        let dpb = mk(1.9);
        let xa = mk(2.5);
        let xb = mk(4.1);
        let mut fa = Matrix::zeros(n, n);
        let mut fb = Matrix::zeros(n, n);
        let _e = ctx.apply(&dpa, &dpb, &s, &mut fa, &mut fb);
        let mut analytic = 0.0;
        for i in 0..n {
            for j in 0..n {
                analytic += xa[(i, j)] * fa[(i, j)] + xb[(i, j)] * fb[(i, j)];
            }
        }
        let energy = |eta: f64| -> f64 {
            let mut pa = Matrix::zeros(n, n);
            let mut pb = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    pa[(i, j)] = dpa[(i, j)] + eta * xa[(i, j)];
                    pb[(i, j)] = dpb[(i, j)] + eta * xb[(i, j)];
                }
            }
            let mut f1 = Matrix::zeros(n, n);
            let mut f2 = Matrix::zeros(n, n);
            ctx.apply(&pa, &pb, &s, &mut f1, &mut f2)
        };
        let h = 1e-6;
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-6 * (1.0 + analytic.abs()),
            "dual OFX energy-Fock {analytic} vs FD {fd}"
        );
    }
}
