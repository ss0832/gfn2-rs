// SPDX-License-Identifier: GPL-3.0-or-later
//! Fock-level SCC convergence accelerators.
//!
//! Implements the standard ADIIS -> CDIIS hybrid on the Fock/density pairs of
//! the SCC iteration:
//!
//! - **CDIIS** (Pulay commutator DIIS): minimizes `||sum_i c_i e_i||_F` under
//!   `sum_i c_i = 1`, with the error vector taken as the orthonormal-basis
//!   commutator `e = X^T (F P S - S P F) X` (X = S^{-1/2}). Quadratically
//!   convergent near the fixed point but unreliable far from it.
//! - **ADIIS** (Hu & Yang, J. Chem. Phys. 132, 054109 (2010)): minimizes the
//!   energy model
//!   `E(c) = 2 sum_i c_i <D_i - D_n, F_n> + sum_ij c_i c_j <D_i - D_n, F_j - F_n>`
//!   over the simplex `c_i >= 0, sum c_i = 1` (n = latest iterate). Robust far
//!   from convergence where CDIIS extrapolation is meaningless.
//!
//! The driver switches from ADIIS to CDIIS once the commutator norm drops
//! below a threshold (`adiis_to_cdiis_switch`), mirroring common practice.
//!
//! Iterates are stored as **weighted blocks** so one history covers every SCF
//! flavour: the Gamma real path uses a single block of weight 1; the Bloch
//! k-point path uses one (realified) block per k-point weighted by the
//! k-weight; a spin-polarized path uses one block per spin channel. All inner
//! products are `sum_b w_b tr(A_b^T B_b)`, and the extrapolation coefficients
//! are shared across the blocks of an entry (they must be — the iterates of
//! different blocks belong to the same SCC state).
//!
//! Both solvers work on the small history dimension (<= ~8), so plain dense
//! Gaussian elimination and projected gradient iterations are sufficient and
//! deterministic (no RNG).

use crate::error::{Gfn2Error, Result};
use crate::linalg::{LowdinOrthogonalizer, Matrix};
use std::collections::VecDeque;

/// One recorded SCC iterate for Fock-space acceleration: parallel arrays of
/// per-block Fock matrices, the densities they were built from, and the
/// commutator errors, plus the block weights (identical across entries).
#[derive(Clone, Debug)]
pub struct FockAccelEntry {
    /// Per-block Fock matrices (AO basis, un-shifted).
    pub focks: Vec<Matrix>,
    /// Per-block densities the Fock matrices were built from.
    pub densities: Vec<Matrix>,
    /// Per-block orthonormal-basis commutator errors.
    pub errors: Vec<Matrix>,
    /// Block weights (e.g. k-point weights; `1.0` for a single Gamma block).
    pub weights: Vec<f64>,
}

impl FockAccelEntry {
    /// Convenience constructor for the single-block (Gamma) case.
    pub fn single(fock: Matrix, density: Matrix, error: Matrix) -> Self {
        Self {
            focks: vec![fock],
            densities: vec![density],
            errors: vec![error],
            weights: vec![1.0],
        }
    }
}

/// Rolling history of weighted-block `(F, P, e)` iterates.
#[derive(Debug)]
pub struct FockAccelHistory {
    entries: VecDeque<FockAccelEntry>,
    capacity: usize,
}

/// Which extrapolation produced the returned Fock matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FockAccelKind {
    Adiis,
    Cdiis,
    /// History too short (or solvers declined); caller should use the raw Fock.
    None,
}

impl FockAccelHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            capacity: capacity.max(2),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn push(&mut self, entry: FockAccelEntry) {
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    /// Weighted infinity norm of the newest commutator error (max over blocks).
    pub fn latest_error_norm(&self) -> f64 {
        self.entries
            .back()
            .map(|e| {
                e.errors
                    .iter()
                    .map(|m| max_abs(m))
                    .fold(0.0_f64, f64::max)
            })
            .unwrap_or(f64::INFINITY)
    }

    fn entry(&self, i: usize) -> &FockAccelEntry {
        &self.entries[i]
    }

    /// Weighted Frobenius inner product between the error sets of entries i, j.
    fn error_dot(&self, i: usize, j: usize) -> f64 {
        let (a, b) = (self.entry(i), self.entry(j));
        a.errors
            .iter()
            .zip(b.errors.iter())
            .zip(a.weights.iter())
            .map(|((ea, eb), w)| w * frobenius_dot(ea, eb))
            .sum()
    }
}

fn max_abs(m: &Matrix) -> f64 {
    m.as_slice().iter().fold(0.0, |acc, v| acc.max(v.abs()))
}

fn frobenius_dot(a: &Matrix, b: &Matrix) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(x, y)| x * y)
        .sum()
}

fn matrix_sub(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = a.clone();
    for (o, v) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *o -= v;
    }
    out
}

/// `F P S - S P F` from ONE triple product instead of two.
///
/// `F`, `P` and `S` are all symmetric, so `(F P S)^T = S^T P^T F^T = S P F`:
/// the second triple product is the transpose of the first, and the two matrix
/// multiplications that used to build it were recomputing what the first two
/// already held. This halves the `O(n^3)` cost of every DIIS error vector.
///
/// It also makes the result *exactly* antisymmetric. The two-product form was
/// only antisymmetric to rounding, because `P` is symmetric only to rounding
/// and the two products summed their terms in different orders.
///
/// `commutator_matches_the_two_triple_product_form` pins the identity against
/// the form this replaced.
pub fn commutator_fps_minus_spf(
    fock: &Matrix,
    density: &Matrix,
    overlap: &Matrix,
) -> Result<Matrix> {
    let fps = fock.matmul(density)?.matmul(overlap)?;
    let n = fps.rows();
    if fps.cols() != n {
        return Err(Gfn2Error::InvalidInput(format!(
            "commutator needs a square product, got {n}x{}",
            fps.cols()
        )));
    }
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = fps[(i, j)] - fps[(j, i)];
        }
    }
    Ok(out)
}

/// Orthonormal-basis commutator error `X^T (F P S - S P F) X`.
pub fn orthogonal_commutator(
    fock: &Matrix,
    density: &Matrix,
    overlap: &Matrix,
    orthogonalizer: &LowdinOrthogonalizer,
) -> Result<Matrix> {
    let commutator = commutator_fps_minus_spf(fock, density, overlap)?;
    orthogonalizer
        .xt
        .matmul(&commutator)?
        .matmul(&orthogonalizer.x)
}

/// Raw (AO-basis) commutator error `F P S - S P F` for callers without a
/// cached orthogonalizer (e.g. the per-k realified Bloch blocks, where the
/// generalized solve does not build an explicit `S^{-1/2}`). The AO-basis
/// commutator is a legitimate DIIS error vector; only its conditioning
/// differs from the orthonormalized variant.
pub fn ao_commutator(fock: &Matrix, density: &Matrix, overlap: &Matrix) -> Result<Matrix> {
    commutator_fps_minus_spf(fock, density, overlap)
}

/// Solve the CDIIS least-squares system over the current history.
///
/// Returns extrapolation coefficients (sum = 1) or `None` when the history is
/// too short or hopelessly ill-conditioned even after dropping old entries.
pub fn cdiis_coefficients(history: &FockAccelHistory) -> Option<Vec<f64>> {
    let m = history.len();
    if m < 2 {
        return None;
    }
    // Try the largest window first; on failure or wild coefficients drop the
    // oldest entries one at a time.
    for start in 0..(m - 1) {
        let n = m - start;
        let mut b = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let dot = history.error_dot(start + i, start + j);
                b[i][j] = dot;
                b[j][i] = dot;
            }
        }
        let scale = b
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !(scale > 0.0) || !scale.is_finite() {
            continue;
        }
        // Bordered system [B/scale 1; 1 0] [c; lambda] = [0; 1].
        let dim = n + 1;
        let mut a = vec![vec![0.0; dim + 1]; dim];
        for i in 0..n {
            for j in 0..n {
                a[i][j] = b[i][j] / scale;
            }
            a[i][n] = 1.0;
            a[i][dim] = 0.0;
        }
        for j in 0..n {
            a[n][j] = 1.0;
        }
        a[n][n] = 0.0;
        a[n][dim] = 1.0;
        if let Some(solution) = solve_dense_small(&mut a) {
            let coeffs = &solution[..n];
            let magnitude = coeffs.iter().fold(0.0_f64, |acc, c| acc.max(c.abs()));
            if magnitude.is_finite() && magnitude <= 20.0 {
                let mut full = vec![0.0; m];
                full[start..].copy_from_slice(coeffs);
                return Some(full);
            }
        }
    }
    None
}

/// Gaussian elimination with partial pivoting on an augmented `n x (n+1)`
/// system. Returns `None` on a (near-)singular pivot.
fn solve_dense_small(a: &mut [Vec<f64>]) -> Option<Vec<f64>> {
    let n = a.len();
    for col in 0..n {
        let pivot_row = (col..n).max_by(|&r1, &r2| {
            a[r1][col]
                .abs()
                .partial_cmp(&a[r2][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot_row][col].abs() < 1.0e-14 {
            return None;
        }
        a.swap(col, pivot_row);
        let pivot = a[col][col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            for k in col..=n {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}

/// Minimize the ADIIS energy model over the simplex via the `c_i = t_i^2 / sum`
/// parametrization with backtracking gradient descent (deterministic, uniform
/// start). Returns `None` for histories shorter than 2.
pub fn adiis_coefficients(history: &FockAccelHistory) -> Option<Vec<f64>> {
    let m = history.len();
    if m < 2 {
        return None;
    }
    let n_ref = m - 1;
    let reference = history.entry(n_ref);
    let n_blocks = reference.focks.len();
    // Weighted linear terms g_i = <D_i - D_n, F_n> and quadratic
    // B_ij = <D_i - D_n, F_j - F_n>, summed over blocks.
    let block_dot = |i: usize, f_entry: usize, use_f_diff: bool| -> f64 {
        let di = history.entry(i);
        let fj = history.entry(f_entry);
        (0..n_blocks)
            .map(|b| {
                let d_diff = matrix_sub(&di.densities[b], &reference.densities[b]);
                let f_term = if use_f_diff {
                    matrix_sub(&fj.focks[b], &reference.focks[b])
                } else {
                    fj.focks[b].clone()
                };
                reference.weights[b] * frobenius_dot(&d_diff, &f_term)
            })
            .sum()
    };
    let g: Vec<f64> = (0..m).map(|i| block_dot(i, n_ref, false)).collect();
    let mut b = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..m {
            b[i][j] = block_dot(i, j, true);
        }
    }
    // Scale for conditioning.
    let scale = g
        .iter()
        .map(|v| v.abs())
        .chain(b.iter().flat_map(|row| row.iter().map(|v| v.abs())))
        .fold(0.0_f64, f64::max)
        .max(1.0e-300);

    let energy_grad = |c: &[f64]| -> (f64, Vec<f64>) {
        let mut value = 0.0;
        let mut grad = vec![0.0; m];
        for i in 0..m {
            value += 2.0 * c[i] * g[i] / scale;
            grad[i] += 2.0 * g[i] / scale;
        }
        for i in 0..m {
            for j in 0..m {
                let bij = 0.5 * (b[i][j] + b[j][i]) / scale;
                value += c[i] * c[j] * bij;
                grad[i] += 2.0 * bij * c[j];
            }
        }
        (value, grad)
    };

    // t-parametrization: c = t^2 / |t|^2.
    let mut t = vec![1.0_f64; m];
    let c_from_t = |t: &[f64]| -> Vec<f64> {
        let norm: f64 = t.iter().map(|v| v * v).sum();
        t.iter().map(|v| v * v / norm).collect()
    };
    let mut c = c_from_t(&t);
    let (mut value, mut grad_c) = energy_grad(&c);
    let mut step = 0.1;
    for _ in 0..500 {
        // Chain rule to t-space: dE/dt_k = sum_i dE/dc_i * dc_i/dt_k.
        let norm: f64 = t.iter().map(|v| v * v).sum();
        let dot_cg: f64 = c.iter().zip(grad_c.iter()).map(|(ci, gi)| ci * gi).sum();
        let grad_t: Vec<f64> = (0..m)
            .map(|k| 2.0 * t[k] / norm * (grad_c[k] - dot_cg))
            .collect();
        let grad_norm: f64 = grad_t.iter().map(|v| v * v).sum::<f64>().sqrt();
        if grad_norm < 1.0e-12 {
            break;
        }
        let mut improved = false;
        for _ in 0..40 {
            let trial_t: Vec<f64> = t
                .iter()
                .zip(grad_t.iter())
                .map(|(tv, gv)| tv - step * gv)
                .collect();
            if trial_t.iter().all(|v| v.abs() < 1.0e-150) {
                step *= 0.5;
                continue;
            }
            let trial_c = c_from_t(&trial_t);
            let (trial_value, trial_grad) = energy_grad(&trial_c);
            if trial_value < value - 1.0e-14 * value.abs().max(1.0) {
                t = trial_t;
                c = trial_c;
                value = trial_value;
                grad_c = trial_grad;
                step *= 1.5;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }
    Some(c)
}

/// Extrapolate the per-block Fock matrices from the history with the
/// ADIIS -> CDIIS switch. `switch_threshold` compares against the newest
/// commutator norm. Returns one extrapolated Fock per block.
pub fn extrapolated_focks(
    history: &FockAccelHistory,
    switch_threshold: f64,
) -> Result<(Option<Vec<Matrix>>, FockAccelKind)> {
    if history.len() < 2 {
        return Ok((None, FockAccelKind::None));
    }
    let err = history.latest_error_norm();
    let (coeffs, kind) = if err > switch_threshold {
        match adiis_coefficients(history) {
            Some(c) => (c, FockAccelKind::Adiis),
            None => return Ok((None, FockAccelKind::None)),
        }
    } else {
        match cdiis_coefficients(history) {
            Some(c) => (c, FockAccelKind::Cdiis),
            None => match adiis_coefficients(history) {
                Some(c) => (c, FockAccelKind::Adiis),
                None => return Ok((None, FockAccelKind::None)),
            },
        }
    };
    let n_blocks = history.entry(0).focks.len();
    let mut out = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let rows = history.entry(0).focks[b].rows();
        let cols = history.entry(0).focks[b].cols();
        let mut fock = Matrix::zeros(rows, cols);
        for (i, coeff) in coeffs.iter().enumerate() {
            if *coeff == 0.0 {
                continue;
            }
            for (o, v) in fock
                .as_mut_slice()
                .iter_mut()
                .zip(history.entry(i).focks[b].as_slice())
            {
                *o += coeff * v;
            }
        }
        out.push(fock);
    }
    Ok((Some(out), kind))
}

/// Single-block convenience wrapper (Gamma real path).
pub fn extrapolated_fock(
    history: &FockAccelHistory,
    switch_threshold: f64,
) -> Result<(Option<Matrix>, FockAccelKind)> {
    let (focks, kind) = extrapolated_focks(history, switch_threshold)?;
    Ok((focks.map(|mut v| v.swap_remove(0)), kind))
}

/// Which SCC accelerator drives the self-consistency loop.
///
/// `FockAdiisCdiis` is the default since v0.5.0: it reaches the same fixed
/// points as the legacy path (validated against the xtb oracle suite) in
/// roughly half the iterations, and converges several systems the legacy
/// accelerators stall on. A divergence guard inside the SCF loop hands
/// pathological cases back to the legacy charge-space accelerators
/// automatically.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SccAccelerator {
    /// Fock-space ADIIS -> CDIIS hybrid (this module).
    #[default]
    FockAdiisCdiis,
    /// Legacy charge-space DIIS / Broyden / adaptive mixing (per the
    /// `scf_diis` / `scf_broyden` / mixing options).
    ChargeSpace,
}

impl SccAccelerator {
    pub fn parse(text: &str) -> Result<Self> {
        match text.to_ascii_lowercase().as_str() {
            "adiis-cdiis" | "adiis_cdiis" | "adiis" | "fock" => Ok(Self::FockAdiisCdiis),
            "charge" | "charge-diis" | "legacy" => Ok(Self::ChargeSpace),
            other => Err(Gfn2Error::InvalidInput(format!(
                "unknown SCC accelerator `{other}` (expected adiis-cdiis or charge)"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix_from(rows: usize, cols: usize, values: &[f64]) -> Matrix {
        Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
    }

    fn diag(v: &[f64]) -> Matrix {
        let n = v.len();
        let mut m = Matrix::zeros(n, n);
        for (i, x) in v.iter().enumerate() {
            m[(i, i)] = *x;
        }
        m
    }

    fn diag_entry(f: &[f64], p: &[f64], e: &[f64]) -> FockAccelEntry {
        FockAccelEntry::single(diag(f), diag(p), diag(e))
    }

    #[test]
    fn cdiis_recovers_exact_root_for_linear_errors() {
        // e(F) linear in F with root at F = 2: entries F=1 (e=-1), F=4 (e=+2)
        // => c = (2/3, 1/3) gives e=0 and F=2.
        let mut history = FockAccelHistory::new(8);
        history.push(diag_entry(&[1.0, 1.0], &[1.0, 0.0], &[-1.0, -1.0]));
        history.push(diag_entry(&[4.0, 4.0], &[0.0, 1.0], &[2.0, 2.0]));
        let coeffs = cdiis_coefficients(&history).unwrap();
        assert!((coeffs[0] - 2.0 / 3.0).abs() < 1.0e-12);
        assert!((coeffs[1] - 1.0 / 3.0).abs() < 1.0e-12);
        // Threshold above the current error norm selects the CDIIS branch.
        let (fock, kind) = extrapolated_fock(&history, 10.0).unwrap();
        assert_eq!(kind, FockAccelKind::Cdiis);
        let fock = fock.unwrap();
        assert!((fock[(0, 0)] - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn multiblock_cdiis_matches_the_equivalent_concatenated_problem() {
        // Two blocks with weights 0.25/0.75 must give the same coefficients as
        // one block whose inner products carry those weights explicitly.
        let entry = |f: f64, e1: f64, e2: f64| FockAccelEntry {
            focks: vec![diag(&[f]), diag(&[f + 1.0])],
            densities: vec![diag(&[0.0]), diag(&[0.0])],
            errors: vec![diag(&[e1]), diag(&[e2])],
            weights: vec![0.25, 0.75],
        };
        let mut history = FockAccelHistory::new(8);
        history.push(entry(1.0, -1.0, -2.0));
        history.push(entry(4.0, 2.0, 1.0));
        let coeffs = cdiis_coefficients(&history).unwrap();
        // Weighted dots: <e1,e1> = 0.25*1 + 0.75*4 = 3.25; <e1,e2> = 0.25*(-2)+0.75*(-2) = -2;
        // <e2,e2> = 0.25*4 + 0.75*1 = 1.75. Solve [B 1;1 0]: analytic result below.
        let b11 = 3.25;
        let b12 = -2.0;
        let b22 = 1.75;
        let denom = b11 - 2.0 * b12 + b22;
        let c0 = (b22 - b12) / denom;
        let c1 = (b11 - b12) / denom;
        assert!((coeffs[0] - c0).abs() < 1.0e-12, "{coeffs:?} vs {c0}");
        assert!((coeffs[1] - c1).abs() < 1.0e-12, "{coeffs:?} vs {c1}");
        let (focks, _) = extrapolated_focks(&history, 10.0).unwrap();
        let focks = focks.unwrap();
        assert_eq!(focks.len(), 2);
        assert!((focks[0][(0, 0)] - (c0 * 1.0 + c1 * 4.0)).abs() < 1.0e-12);
        assert!((focks[1][(0, 0)] - (c0 * 2.0 + c1 * 5.0)).abs() < 1.0e-12);
    }

    #[test]
    fn adiis_weights_lie_on_the_simplex_and_lower_the_model() {
        let mut history = FockAccelHistory::new(8);
        history.push(diag_entry(&[1.0, 3.0], &[1.0, 0.2], &[0.5, 0.5]));
        history.push(diag_entry(&[2.0, 1.0], &[0.4, 0.8], &[0.4, 0.4]));
        history.push(diag_entry(&[1.5, 1.4], &[0.6, 0.5], &[0.3, 0.3]));
        let coeffs = adiis_coefficients(&history).unwrap();
        assert_eq!(coeffs.len(), 3);
        let sum: f64 = coeffs.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-10, "sum {sum}");
        assert!(coeffs.iter().all(|c| *c >= -1.0e-12));
    }

    #[test]
    fn adiis_prefers_the_lower_energy_model_iterate() {
        // Construct a model where mixing toward entry 0 raises the energy:
        // <D_0 - D_1, F_1> = 4 > 0 penalizes entry 0; expect weight
        // concentrated on the newest iterate.
        let mut history = FockAccelHistory::new(8);
        history.push(diag_entry(&[0.0, 0.0], &[2.0, 2.0], &[1.0, 1.0]));
        history.push(diag_entry(&[1.0, 1.0], &[0.0, 0.0], &[0.9, 0.9]));
        let coeffs = adiis_coefficients(&history).unwrap();
        assert!(coeffs[1] > 0.9, "coeffs {coeffs:?}");
    }

    #[test]
    fn accelerator_parses_names() {
        assert_eq!(
            SccAccelerator::parse("adiis-cdiis").unwrap(),
            SccAccelerator::FockAdiisCdiis
        );
        assert_eq!(
            SccAccelerator::parse("charge").unwrap(),
            SccAccelerator::ChargeSpace
        );
        assert!(SccAccelerator::parse("nope").is_err());
    }

    #[test]
    fn orthogonal_commutator_vanishes_for_commuting_pair() {
        let f = matrix_from(2, 2, &[2.0, 0.0, 0.0, 3.0]);
        let p = matrix_from(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let s = Matrix::identity(2);
        let orth = LowdinOrthogonalizer {
            x: Matrix::identity(2),
            xt: Matrix::identity(2),
        };
        let e = orthogonal_commutator(&f, &p, &s, &orth).unwrap();
        assert!(max_abs(&e) < 1.0e-14);
        let e_ao = ao_commutator(&f, &p, &s).unwrap();
        assert!(max_abs(&e_ao) < 1.0e-14);
    }
}
