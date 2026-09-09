// SPDX-License-Identifier: GPL-3.0-or-later
//! Core CPHF operator pieces: right-hand sides, matrix-vector products, the
//! iterative/dense solvers, and the response density matrices they feed.

use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{matrix_vector_product, Matrix};

use super::{
    dot, mo_matrix_element, project_out, symmetrize_real_matrix, trace_product,
    validate_same_shape, validate_square_like, CphfOptions, CphfSolution, CphfSpace,
    GammaAesCphfKernel,
};

pub fn cphf_rhs_vector(
    _basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    h0_deriv: &Matrix,
    overlap_deriv: &Matrix,
    orbital_energies: &[f64],
) -> Result<Vec<f64>> {
    validate_square_like(mos, h0_deriv, "h0_deriv")?;
    validate_square_like(mos, overlap_deriv, "overlap_deriv")?;
    if mos.cols() != occupations.len() || orbital_energies.len() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "CPHF MO, occupation, and orbital-energy dimensions differ".to_string(),
        ));
    }
    let space = CphfSpace::from_occupations(occupations)?;
    // A structurally zero overlap perturbation is the common case here (every
    // response-Fock RHS passes one), and `mo_matrix_element` over an all-zero
    // operator returns exactly `+0.0`. Detecting it once, in O(nao^2), replaces
    // one O(nao^2) MO transform per occupied-virtual pair with a constant.
    let overlap_is_zero = matrix_is_all_zero(overlap_deriv);
    let mut rhs = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let f1_ia = mo_matrix_element(mos, h0_deriv, i, a);
        let s1_ia = if overlap_is_zero {
            0.0
        } else {
            mo_matrix_element(mos, overlap_deriv, i, a)
        };
        rhs.push(-f1_ia + orbital_energies[i] * s1_ia);
    }
    Ok(rhs)
}

/// Column indices of the occupied MOs, using the CPHF occupancy threshold.
fn occupied_indices(occupations: &[f64]) -> Vec<usize> {
    (0..occupations.len())
        .filter(|&i| occupations[i] > 1.0e-8)
        .collect()
}

/// The occupied block of `mos` as a dense `nao x nocc` matrix.
fn occupied_coefficients(mos: &Matrix, occupied: &[usize]) -> Matrix {
    let n = mos.rows();
    let mut out = Matrix::zeros(n, occupied.len());
    for (col, &i) in occupied.iter().enumerate() {
        for mu in 0..n {
            out[(mu, col)] = mos[(mu, i)];
        }
    }
    out
}

/// `C_occ^T A C_occ` — the occupied-occupied MO block of an AO operator, in
/// `O(nao^2 nocc + nao nocc^2)` instead of one `O(nao^2)` transform per element.
fn occupied_mo_block(c_occ: &Matrix, a: &Matrix) -> Result<Matrix> {
    c_occ.transpose().matmul(&a.matmul(c_occ)?)
}

/// `dst += C_occ W C_occ^T` — the occupied back-transform of an MO-space weight
/// block, in `O(nao^2 nocc + nao nocc^2)` instead of one `O(nao^2)` rank-one
/// update per `(i, j)` pair.
fn add_occupied_back_transform(dst: &mut Matrix, c_occ: &Matrix, w: &Matrix) -> Result<()> {
    let product = c_occ.matmul(w)?.matmul(&c_occ.transpose())?;
    for (d, s) in dst.as_mut_slice().iter_mut().zip(product.as_slice().iter()) {
        *d += *s;
    }
    Ok(())
}

/// `true` when every entry compares equal to zero (`-0.0` included).
///
/// Used to short-circuit MO transforms of a structurally zero perturbation:
/// `mo_matrix_element` of an all-zero operator is exactly `+0.0` (a sum of
/// signed zeros starting from `+0.0`), so replacing the transform by that
/// constant leaves the arithmetic downstream bit-for-bit unchanged.
fn matrix_is_all_zero(matrix: &Matrix) -> bool {
    matrix.as_slice().iter().all(|&v| v == 0.0)
}

pub fn apply_orbital_gap_matrix(
    orbital_energies: &[f64],
    occupations: &[f64],
    u_vec: &[f64],
) -> Result<Vec<f64>> {
    let space = CphfSpace::from_occupations(occupations)?;
    if u_vec.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "CPHF vector has length {}, expected {}",
            u_vec.len(),
            space.len()
        )));
    }
    if orbital_energies.len() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "orbital energy and occupation lengths differ".to_string(),
        ));
    }
    Ok(space
        .pairs
        .iter()
        .zip(u_vec.iter())
        .map(|(&(i, a), &u)| (orbital_energies[a] - orbital_energies[i]) * u)
        .collect())
}

pub fn apply_scc_coupling_matrix(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
    u_vec: &[f64],
) -> Result<Vec<f64>> {
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    if transition.len() != u_vec.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "CPHF vector has length {}, expected {}",
            u_vec.len(),
            transition.len()
        )));
    }
    let nshell = basis.shells.len();
    if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
        return Err(Gfn2Error::InvalidInput(
            "shell SCC kernel shape does not match basis shells".to_string(),
        ));
    }
    let mut induced_shell_charges = vec![0.0_f64; nshell];
    for (qia, &u) in transition.iter().zip(u_vec.iter()) {
        for shell in 0..nshell {
            induced_shell_charges[shell] += qia[shell] * u;
        }
    }
    let shell_potential = matrix_vector_product(shell_scc_kernel, &induced_shell_charges)?;
    let coupling_scale = std::env::var("GFN2_DIAG_SCC_COUPLING_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);
    let mut out = vec![0.0_f64; transition.len()];
    for (row, qia) in transition.iter().enumerate() {
        // Direct projection of the scalar SCC Fock response is q_ia . K dq.
        // The closed-shell occupation factor is already in the density response
        // that generates dq, so adding another factor of two over-couples CPHF.
        out[row] = coupling_scale
            * qia
                .iter()
                .zip(shell_potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
    }
    Ok(out)
}

pub fn cphf_matvec(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    u_vec: &[f64],
) -> Result<Vec<f64>> {
    let mut out = apply_orbital_gap_matrix(orbital_energies, occupations, u_vec)?;
    let coupling =
        apply_scc_coupling_matrix(basis, shell_scc_kernel, mos, occupations, overlap, u_vec)?;
    for (dst, add) in out.iter_mut().zip(coupling.iter()) {
        *dst += *add;
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn cphf_matvec_precomputed(
    shell_scc_kernel: &Matrix,
    orbital_gaps: &[f64],
    transition: &[Vec<f64>],
    aes_kernel: Option<&GammaAesCphfKernel<'_>>,
    u_vec: &[f64],
) -> Result<Vec<f64>> {
    if u_vec.len() != orbital_gaps.len() || transition.len() != u_vec.len() {
        return Err(Gfn2Error::InvalidInput(
            "precomputed CPHF vector dimensions differ".to_string(),
        ));
    }
    let mut out = orbital_gaps
        .iter()
        .zip(u_vec.iter())
        .map(|(&gap, &u)| gap * u)
        .collect::<Vec<_>>();
    let coupling = apply_scc_coupling_matrix_from_transition(shell_scc_kernel, transition, u_vec)?;
    for (dst, add) in out.iter_mut().zip(coupling.iter()) {
        *dst += *add;
    }
    if let Some(kernel) = aes_kernel {
        let coupling = kernel.apply(u_vec)?;
        for (dst, add) in out.iter_mut().zip(coupling.iter()) {
            *dst += *add;
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn build_dense_cphf_operator<F>(n: usize, matvec: F) -> Result<Matrix>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    let mut out = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let au = matvec(&unit)?;
        if au.len() != n {
            return Err(Gfn2Error::InvalidInput(
                "dense CPHF operator matvec length mismatch".to_string(),
            ));
        }
        for row in 0..n {
            out[(row, col)] = au[row];
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn solve_cphf_dense(operator: &Matrix, rhs: &[f64]) -> Result<CphfSolution> {
    let amplitudes = solve_dense_linear_system(operator, rhs)?;
    let ax = matrix_vector_product(operator, &amplitudes)?;
    let residual_norm = ax
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    Ok(CphfSolution {
        amplitudes,
        iterations: 1,
        residual_norm,
        converged: residual_norm <= 1.0e-8_f64.max(1.0e-10 * norm(rhs)),
    })
}

// pub(crate) for the module split
pub(crate) fn solve_dense_linear_system(a: &Matrix, rhs: &[f64]) -> Result<Vec<f64>> {
    let n = rhs.len();
    if a.rows() != n || a.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "dense linear solve shape mismatch".to_string(),
        ));
    }
    let mut mat = a.as_slice().to_vec();
    let mut b = rhs.to_vec();
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = mat[k * n + k].abs();
        for row in (k + 1)..n {
            let value = mat[row * n + k].abs();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if !(pivot_abs.is_finite() && pivot_abs > 1.0e-18) {
            return Err(Gfn2Error::InvalidInput(
                "dense CPHF operator is singular".to_string(),
            ));
        }
        if pivot != k {
            for col in k..n {
                mat.swap(k * n + col, pivot * n + col);
            }
            b.swap(k, pivot);
        }
        let diag = mat[k * n + k];
        for row in (k + 1)..n {
            let factor = mat[row * n + k] / diag;
            if factor == 0.0 {
                continue;
            }
            mat[row * n + k] = 0.0;
            for col in (k + 1)..n {
                mat[row * n + col] -= factor * mat[k * n + col];
            }
            b[row] -= factor * b[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for irev in 0..n {
        let row = n - 1 - irev;
        let mut sum = b[row];
        for col in (row + 1)..n {
            sum -= mat[row * n + col] * x[col];
        }
        x[row] = sum / mat[row * n + row];
    }
    Ok(x)
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

// pub(crate) for the module split
pub(crate) fn apply_scc_coupling_matrix_from_transition(
    shell_scc_kernel: &Matrix,
    transition: &[Vec<f64>],
    u_vec: &[f64],
) -> Result<Vec<f64>> {
    if transition.len() != u_vec.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "CPHF vector has length {}, expected {}",
            u_vec.len(),
            transition.len()
        )));
    }
    let nshell = shell_scc_kernel.rows();
    if shell_scc_kernel.cols() != nshell {
        return Err(Gfn2Error::InvalidInput(
            "shell SCC kernel must be square".to_string(),
        ));
    }
    let mut induced_shell_charges = vec![0.0_f64; nshell];
    for (qia, &u) in transition.iter().zip(u_vec.iter()) {
        if qia.len() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "transition charge shell dimension mismatch".to_string(),
            ));
        }
        for shell in 0..nshell {
            induced_shell_charges[shell] += qia[shell] * u;
        }
    }
    let shell_potential = matrix_vector_product(shell_scc_kernel, &induced_shell_charges)?;
    let coupling_scale = std::env::var("GFN2_DIAG_SCC_COUPLING_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);
    let mut out = vec![0.0_f64; transition.len()];
    for (row, qia) in transition.iter().enumerate() {
        out[row] = coupling_scale
            * qia
                .iter()
                .zip(shell_potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
    }
    Ok(out)
}

pub fn transition_shell_charges(
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
) -> Result<Vec<Vec<f64>>> {
    if mos.rows() != overlap.rows() || overlap.rows() != overlap.cols() {
        return Err(Gfn2Error::InvalidInput(
            "transition charge matrix shape mismatch".to_string(),
        ));
    }
    if mos.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "transition charge occupation dimension mismatch".to_string(),
        ));
    }
    let space = CphfSpace::from_occupations(occupations)?;
    let sc = overlap.matmul(mos)?;
    let mut out = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let mut q = vec![0.0_f64; basis.shells.len()];
        for (shell_idx, shell) in basis.shells.iter().enumerate() {
            let end = shell.first_ao + shell.nao;
            for mu in shell.first_ao..end {
                q[shell_idx] -= mos[(mu, a)] * sc[(mu, i)] + mos[(mu, i)] * sc[(mu, a)];
            }
        }
        out.push(q);
    }
    Ok(out)
}

pub fn solve_cphf<F>(a_times_u: F, rhs: &[f64], tol: f64, max_iter: usize) -> Result<CphfSolution>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    if rhs.is_empty() {
        return Ok(CphfSolution {
            amplitudes: Vec::new(),
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }
    let mut x = vec![0.0_f64; rhs.len()];
    let mut r = rhs.to_vec();
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    let rhs_norm = rr.sqrt().max(1.0);
    let target = tol.max(0.0) * rhs_norm;
    if rr.sqrt() <= target {
        return Ok(CphfSolution {
            amplitudes: x,
            iterations: 0,
            residual_norm: rr.sqrt(),
            converged: true,
        });
    }
    let mut iterations = 0usize;
    for iter in 1..=max_iter.max(1) {
        iterations = iter;
        let ap = a_times_u(&p)?;
        if ap.len() != rhs.len() {
            return Err(Gfn2Error::InvalidInput(
                "CPHF matrix-vector product returned wrong length".to_string(),
            ));
        }
        let denom = dot(&p, &ap);
        if !(denom.is_finite() && denom.abs() > 1.0e-30) {
            break;
        }
        let alpha = rr / denom;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let rr_next = dot(&r, &r);
        if rr_next.sqrt() <= target {
            return Ok(CphfSolution {
                amplitudes: x,
                iterations,
                residual_norm: rr_next.sqrt(),
                converged: true,
            });
        }
        let beta = rr_next / rr;
        for k in 0..p.len() {
            p[k] = r[k] + beta * p[k];
        }
        rr = rr_next;
    }
    Ok(CphfSolution {
        amplitudes: x,
        iterations,
        residual_norm: rr.sqrt(),
        converged: false,
    })
}

pub fn solve_cphf_with_options<F>(
    options: CphfOptions,
    a_times_u: F,
    rhs: &[f64],
) -> Result<CphfSolution>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    solve_cphf(a_times_u, rhs, options.tol, options.max_iter)
}

/// Floor on the Jacobi preconditioner diagonal.  Occupied/virtual orbital-energy
/// gaps are positive for a stable closed-shell reference, but a tiny or
/// (numerically) non-positive gap would make `1/gap` blow up; clamp to this
/// floor so the preconditioner stays a bounded, positive-definite scaling.
const CPHF_PRECOND_GAP_FLOOR: f64 = 1.0e-4;

/// If the preconditioned-CG residual ever exceeds this multiple of the best
/// residual seen so far, treat the iteration as diverging, stop, and fall back to
/// the best iterate (and, for small problems, a direct dense solve).
const CPHF_PCG_DIVERGENCE_FACTOR: f64 = 1.0e3;

/// Maximum CPHF problem dimension for which a non-converged preconditioned CG
/// falls back to a robust direct dense solve.  Building the dense operator costs
/// one matvec per column, so this is a last-resort rescue capped to keep the
/// fallback affordable.
const CPHF_DENSE_FALLBACK_MAX_DIM: usize = 2048;

/// Diagonal- (Jacobi-) preconditioned conjugate gradient for the CPHF/CP-SCF
/// linear system `A u = b`.
///
/// `precond_diag` is the dominant diagonal of `A` (the occupied→virtual
/// orbital-energy gaps `eps_a - eps_i`); the response coupling only perturbs it.
/// Preconditioning with `M = diag(precond_diag)` collapses the spread of the
/// spectrum that plain CG has to chew through, so small-gap periodic references
/// (where unpreconditioned CG stalls) converge in far fewer matrix-vector
/// products.  PCG reaches the *same* solution as `solve_cphf` for the same
/// tolerance — only the iteration path changes — so analytic Hessians are
/// numerically unchanged where plain CG already converged.
pub fn solve_cphf_preconditioned<F>(
    a_times_u: F,
    rhs: &[f64],
    precond_diag: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<CphfSolution>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    if rhs.is_empty() {
        return Ok(CphfSolution {
            amplitudes: Vec::new(),
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }
    if precond_diag.len() != rhs.len() {
        return Err(Gfn2Error::InvalidInput(
            "CPHF preconditioner diagonal length mismatch".to_string(),
        ));
    }
    let inv: Vec<f64> = precond_diag
        .iter()
        .map(|&d| {
            if d.is_finite() && d > CPHF_PRECOND_GAP_FLOOR {
                1.0 / d
            } else {
                1.0 / CPHF_PRECOND_GAP_FLOOR
            }
        })
        .collect();
    let target = tol.max(0.0) * norm(rhs).max(1.0);
    let mut x = vec![0.0_f64; rhs.len()];
    let mut r = rhs.to_vec();
    let mut best_resid = norm(&r);
    if best_resid <= target {
        return Ok(CphfSolution {
            amplitudes: x,
            iterations: 0,
            residual_norm: best_resid,
            converged: true,
        });
    }
    // Track the lowest-residual iterate so a stalling or oscillating CG never
    // returns a worse vector than it has already found.
    let mut best_x = x.clone();
    let mut z: Vec<f64> = r.iter().zip(inv.iter()).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut iterations = 0usize;
    for iter in 1..=max_iter.max(1) {
        iterations = iter;
        let ap = a_times_u(&p)?;
        if ap.len() != rhs.len() {
            return Err(Gfn2Error::InvalidInput(
                "CPHF matrix-vector product returned wrong length".to_string(),
            ));
        }
        let denom = dot(&p, &ap);
        if !(denom.is_finite() && denom.abs() > 1.0e-30) {
            // Indefinite / near-singular curvature: CG cannot proceed safely.
            break;
        }
        let alpha = rz / denom;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let rnorm = norm(&r);
        if !rnorm.is_finite() {
            break;
        }
        if rnorm < best_resid {
            best_resid = rnorm;
            best_x.copy_from_slice(&x);
        }
        if rnorm <= target {
            return Ok(CphfSolution {
                amplitudes: x,
                iterations,
                residual_norm: rnorm,
                converged: true,
            });
        }
        if rnorm > CPHF_PCG_DIVERGENCE_FACTOR * best_resid {
            // Residual has blown up far past the best iterate: stop and rescue.
            break;
        }
        for k in 0..z.len() {
            z[k] = r[k] * inv[k];
        }
        let rz_next = dot(&r, &z);
        if !(rz.is_finite() && rz.abs() > 1.0e-300) {
            break;
        }
        let beta = rz_next / rz;
        for k in 0..p.len() {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_next;
    }
    // CG did not converge.  For a tractable problem size, fall back to a robust
    // direct dense solve (builds the operator one matvec per column); keep it
    // only if it beats the best CG iterate.
    if rhs.len() <= CPHF_DENSE_FALLBACK_MAX_DIM {
        if let Ok(operator) = build_dense_cphf_operator(rhs.len(), &a_times_u) {
            if let Ok(dense) = solve_cphf_dense(&operator, rhs) {
                if dense.residual_norm.is_finite() && dense.residual_norm <= best_resid {
                    return Ok(CphfSolution {
                        amplitudes: dense.amplitudes,
                        iterations,
                        residual_norm: dense.residual_norm,
                        converged: dense.residual_norm <= target,
                    });
                }
            }
        }
    }
    Ok(CphfSolution {
        amplitudes: best_x,
        iterations,
        residual_norm: best_resid,
        converged: best_resid <= target,
    })
}

pub fn solve_cphf_with_deflation<F>(
    a_times_u: F,
    rhs: &[f64],
    null_vec: &[f64],
    options: CphfOptions,
) -> Result<CphfSolution>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    if rhs.len() != null_vec.len() {
        return Err(Gfn2Error::InvalidInput(
            "deflated CPHF rhs/null-vector length mismatch".to_string(),
        ));
    }
    if rhs.is_empty() {
        return Ok(CphfSolution {
            amplitudes: Vec::new(),
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }
    let null_norm = dot(null_vec, null_vec).sqrt();
    if !(null_norm.is_finite() && null_norm > 1.0e-14) {
        return Err(Gfn2Error::InvalidInput(
            "deflated CPHF null vector has zero norm".to_string(),
        ));
    }
    let unit_null = null_vec
        .iter()
        .map(|&value| value / null_norm)
        .collect::<Vec<_>>();
    let mut x = vec![0.0_f64; rhs.len()];
    let mut r = rhs.to_vec();
    project_out(&mut r, &unit_null);
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    let rhs_norm = rr.sqrt().max(1.0);
    let target = options.tol.max(0.0) * rhs_norm;
    if rr.sqrt() <= target {
        return Ok(CphfSolution {
            amplitudes: x,
            iterations: 0,
            residual_norm: rr.sqrt(),
            converged: true,
        });
    }
    let mut iterations = 0usize;
    for iter in 1..=options.max_iter.max(1) {
        iterations = iter;
        project_out(&mut p, &unit_null);
        let mut ap = a_times_u(&p)?;
        if ap.len() != rhs.len() {
            return Err(Gfn2Error::InvalidInput(
                "deflated CPHF matrix-vector product returned wrong length".to_string(),
            ));
        }
        project_out(&mut ap, &unit_null);
        let denom = dot(&p, &ap);
        if !(denom.is_finite() && denom.abs() > 1.0e-30) {
            break;
        }
        let alpha = rr / denom;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        project_out(&mut x, &unit_null);
        project_out(&mut r, &unit_null);
        let rr_next = dot(&r, &r);
        if rr_next.sqrt() <= target {
            return Ok(CphfSolution {
                amplitudes: x,
                iterations,
                residual_norm: rr_next.sqrt(),
                converged: true,
            });
        }
        let beta = rr_next / rr;
        for k in 0..p.len() {
            p[k] = r[k] + beta * p[k];
        }
        project_out(&mut p, &unit_null);
        rr = rr_next;
    }
    Ok(CphfSolution {
        amplitudes: x,
        iterations,
        residual_norm: rr.sqrt(),
        converged: false,
    })
}

pub fn response_density(mos: &Matrix, occupations: &[f64], u_response: &[f64]) -> Result<Matrix> {
    let space = CphfSpace::from_occupations(occupations)?;
    if mos.cols() != occupations.len() || u_response.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "response-density dimension mismatch".to_string(),
        ));
    }
    let n = mos.rows();
    let mut out = Matrix::zeros(n, n);
    for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
        let weight = (occupations[i] - occupations[a]) * u_response[pair_idx];
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] +=
                    weight * (mos[(mu, a)] * mos[(nu, i)] + mos[(mu, i)] * mos[(nu, a)]);
            }
        }
    }
    Ok(out)
}

pub fn response_energy_weighted_density(
    mos: &Matrix,
    occupations: &[f64],
    orbital_energies: &[f64],
    u_response: &[f64],
) -> Result<Matrix> {
    let space = CphfSpace::from_occupations(occupations)?;
    if mos.cols() != occupations.len()
        || orbital_energies.len() != occupations.len()
        || u_response.len() != space.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "response energy-weighted density dimension mismatch".to_string(),
        ));
    }
    let n = mos.rows();
    let mut out = Matrix::zeros(n, n);
    for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
        let weight = (occupations[i] - occupations[a]) * orbital_energies[i] * u_response[pair_idx];
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] +=
                    weight * (mos[(mu, a)] * mos[(nu, i)] + mos[(mu, i)] * mos[(nu, a)]);
            }
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn add_occupied_metric_density_response(
    density_response: &mut Matrix,
    mos: &Matrix,
    occupations: &[f64],
    overlap_deriv: &Matrix,
) -> Result<()> {
    validate_square_like(mos, overlap_deriv, "overlap_deriv")?;
    if density_response.rows() != mos.rows()
        || density_response.cols() != mos.rows()
        || mos.cols() != occupations.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "occupied metric density-response dimensions differ".to_string(),
        ));
    }
    // Hoisted out of the occupied loops: this diagnostic scale is a
    // process-global environment read whose value cannot change during one
    // call, and the lookup (lock + OsString allocation + UTF-8 validation) cost
    // far more than the arithmetic it guards.
    let dpm = std::env::var("GFN2_DIAG_DPMETRIC_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);
    // With a structurally zero overlap perturbation every weight below is a
    // signed zero and the whole fold collapses; see [`matrix_is_all_zero`].
    if matrix_is_all_zero(overlap_deriv) {
        return Ok(());
    }
    let occupied = occupied_indices(occupations);
    if occupied.is_empty() {
        return Ok(());
    }
    // MO transform and back-transform as matrix products. The element-wise form
    // this replaces cost `O(nocc^2 * nao^2)` — one full `O(nao^2)` MO transform
    // AND one full `O(nao^2)` rank-one update per occupied pair — which is the
    // `O(N^4)` term of the relaxed Hessian (measured: 9.0 s of a 41 s 48-atom
    // Hessian across the three folds of this shape). This is the same sum with
    // the products grouped differently, so it agrees to floating-point
    // round-off rather than bit-for-bit.
    let c_occ = occupied_coefficients(mos, &occupied);
    let s_mo = occupied_mo_block(&c_occ, overlap_deriv)?;
    let nocc = occupied.len();
    let mut weights = Matrix::zeros(nocc, nocc);
    for (a, &i) in occupied.iter().enumerate() {
        for (b, &j) in occupied.iter().enumerate() {
            let occ_scale = 0.5 * (occupations[i] + occupations[j]);
            weights[(a, b)] = -dpm * occ_scale * s_mo[(a, b)];
        }
    }
    add_occupied_back_transform(density_response, &c_occ, &weights)
}

// pub(crate) for the module split
pub(crate) fn add_occupied_metric_energy_weighted_response(
    w_response: &mut Matrix,
    mos: &Matrix,
    occupations: &[f64],
    orbital_energies: &[f64],
    h0_deriv: &Matrix,
    overlap_deriv: &Matrix,
) -> Result<()> {
    validate_square_like(mos, h0_deriv, "h0_deriv")?;
    validate_square_like(mos, overlap_deriv, "overlap_deriv")?;
    if w_response.rows() != mos.rows()
        || w_response.cols() != mos.rows()
        || mos.cols() != occupations.len()
        || orbital_energies.len() != occupations.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "occupied metric energy-weighted response dimensions differ".to_string(),
        ));
    }
    // Hoisted out of the occupied loops for the same reason as in
    // `add_occupied_metric_density_response`: process-global diagnostic reads,
    // constant for the duration of one call.
    let emix = std::env::var("GFN2_DIAG_EWMETRIC_EMIX")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);
    let f1off = std::env::var("GFN2_DIAG_EWMETRIC_F1OFF")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0);
    let occupied = occupied_indices(occupations);
    if occupied.is_empty() {
        return Ok(());
    }
    // Matrix-product form of the same fold; see the note in
    // `add_occupied_metric_density_response`.
    let c_occ = occupied_coefficients(mos, &occupied);
    let f_mo = occupied_mo_block(&c_occ, h0_deriv)?;
    // Response-Fock folds pass a structurally zero overlap perturbation; see
    // [`matrix_is_all_zero`].
    let s_mo = if matrix_is_all_zero(overlap_deriv) {
        None
    } else {
        Some(occupied_mo_block(&c_occ, overlap_deriv)?)
    };
    let nocc = occupied.len();
    let mut weights = Matrix::zeros(nocc, nocc);
    for (a, &i) in occupied.iter().enumerate() {
        for (b, &j) in occupied.iter().enumerate() {
            let occ_scale = 0.5 * (occupations[i] + occupations[j]);
            let f1 = f_mo[(a, b)];
            let s1 = s_mo.as_ref().map(|s| s[(a, b)]).unwrap_or(0.0);
            let f1eff = if i == j { f1 } else { f1off * f1 };
            weights[(a, b)] =
                occ_scale * (f1eff - emix * (orbital_energies[i] + orbital_energies[j]) * s1);
        }
    }
    add_occupied_back_transform(w_response, &c_occ, &weights)
}

pub fn assemble_hessian_pulay_response(
    density_response: &Matrix,
    h0_deriv_x: &Matrix,
    overlap_deriv_x: &Matrix,
    w_response: &Matrix,
) -> Result<f64> {
    validate_same_shape(
        density_response,
        h0_deriv_x,
        "density_response",
        "h0_deriv_x",
    )?;
    validate_same_shape(w_response, overlap_deriv_x, "w_response", "overlap_deriv_x")?;
    Ok(trace_product(density_response, h0_deriv_x) - trace_product(w_response, overlap_deriv_x))
}

pub(crate) fn assemble_hessian_response_from_rhs(
    rhs_vectors: &[Vec<f64>],
    solutions: &[CphfSolution],
    space: &CphfSpace,
    occupations: &[f64],
) -> Result<Matrix> {
    let ndim = rhs_vectors.len();
    if solutions.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "CPHF RHS/solution coordinate count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        if rhs_vectors[row].len() != space.len() {
            return Err(Gfn2Error::InvalidInput(
                "CPHF RHS vector length mismatch".to_string(),
            ));
        }
        for col in 0..ndim {
            if solutions[col].amplitudes.len() != space.len() {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF solution vector length mismatch".to_string(),
                ));
            }
            let mut value = 0.0;
            for pair_idx in 0..space.len() {
                let (i, a) = space.pairs[pair_idx];
                value += (occupations[i] - occupations[a])
                    * solutions[col].amplitudes[pair_idx]
                    * rhs_vectors[row][pair_idx];
            }
            out[(row, col)] = -2.0 * value;
        }
    }
    symmetrize_real_matrix(&mut out);
    Ok(out)
}
