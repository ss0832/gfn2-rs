// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled-perturbed SCF helpers for real Gamma-point response equations.
//!
//! This module provides the response-space pieces needed by a future full
//! electronic Hessian: occupied-virtual indexing, RHS construction, SCC
//! coupling matrix-vector products, a small CG solver, and response densities.

use crate::aes::{ewald_aes_potentials, AesPotentials};
use crate::basis::{AOBasisFunction, BasisSet, EV_TO_HARTREE};
use crate::data_tables::{atomic_radius_bohr, pauling_en};
use crate::electronic::{
    KPointAoResponse, KPointAoResponsePoint, KPointGradientBands, KScfBand, KScfPoint,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_bound, contracted_pair_with_derivatives};
use crate::kpoints::{KPoint, KPointSolution};
use crate::lattice::ImageOffset;
use crate::linalg::{matrix_vector_product, Matrix};
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, EwaldOptions};
use crate::multipole::AtomicMultipole;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::system::PeriodicSystem;
use std::thread;

const H0_WEXP: f64 = 0.5;
const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
pub struct CphfOptions {
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for CphfOptions {
    fn default() -> Self {
        Self {
            tol: 1.0e-8,
            max_iter: 100,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CphfSpace {
    pub occupied: Vec<usize>,
    pub virtuals: Vec<usize>,
    pub pairs: Vec<(usize, usize)>,
}

impl CphfSpace {
    pub fn from_occupations(occupations: &[f64]) -> Result<Self> {
        let mut occupied = Vec::new();
        let mut virtuals = Vec::new();
        for (idx, &occ) in occupations.iter().enumerate() {
            if !occ.is_finite() {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF occupation is not finite".to_string(),
                ));
            }
            if occ > 1.0e-8 {
                occupied.push(idx);
            } else {
                virtuals.push(idx);
            }
        }
        let mut pairs = Vec::with_capacity(occupied.len() * virtuals.len());
        for &i in &occupied {
            for &a in &virtuals {
                pairs.push((i, a));
            }
        }
        if pairs.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "CPHF requires at least one occupied-virtual pair".to_string(),
            ));
        }
        Ok(Self {
            occupied,
            virtuals,
            pairs,
        })
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct CphfSolution {
    pub amplitudes: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AoDerivativeOptions {
    pub cutoff: f64,
    pub screening_threshold: f64,
}

impl Default for AoDerivativeOptions {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            screening_threshold: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AoDerivativeMatrices {
    pub h0_deriv: Matrix,
    pub overlap_deriv: Matrix,
}

#[derive(Clone, Debug)]
struct BlochAoDerivativeMatrices {
    h0_deriv_re: Matrix,
    h0_deriv_im: Matrix,
    overlap_deriv_re: Matrix,
    overlap_deriv_im: Matrix,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CphfDerivativePotential<'a> {
    pub(crate) ao_scalar_potential: Option<&'a [f64]>,
    pub(crate) ao_scalar_potential_derivatives: Option<&'a [Vec<f64>]>,
    pub(crate) cn_h0_derivatives: Option<&'a [Vec<f64>]>,
    pub(crate) aes_potential: Option<&'a AesPotentials>,
    pub(crate) aes_potential_derivatives: Option<&'a [AesPotentials]>,
    pub(crate) aes_response: Option<CphfAesResponseOptions>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CphfAesResponseOptions {
    pub(crate) ewald: EwaldOptions,
    pub(crate) charged_cell: ChargedCellTreatment,
    pub(crate) damping_cutoff: f64,
}

impl<'a> CphfDerivativePotential<'a> {
    fn validate(self, system: &PeriodicSystem, basis: &BasisSet) -> Result<()> {
        if let Some(ao) = self.ao_scalar_potential {
            if ao.len() != basis.len() {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF derivative AO scalar potential dimension mismatch".to_string(),
                ));
            }
        }
        if let Some(derivs) = self.ao_scalar_potential_derivatives {
            let ndim = 3 * system.atoms.len();
            if derivs.len() != ndim || derivs.iter().any(|d| d.len() != basis.len()) {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF derivative AO scalar-potential derivative dimension mismatch".to_string(),
                ));
            }
        }
        if let Some(derivs) = self.cn_h0_derivatives {
            let ndim = 3 * system.atoms.len();
            let nat = system.atoms.len();
            if derivs.len() != ndim || derivs.iter().any(|d| d.len() != nat) {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF derivative CN-H0 derivative dimension mismatch".to_string(),
                ));
            }
        }
        if let Some(aes) = self.aes_potential {
            let nat = system.atoms.len();
            if aes.scalar.len() != nat || aes.dipole.len() != nat || aes.quadrupole.len() != nat {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF derivative AES potential atom dimension mismatch".to_string(),
                ));
            }
        }
        if let Some(derivs) = self.aes_potential_derivatives {
            let ndim = 3 * system.atoms.len();
            let nat = system.atoms.len();
            if derivs.len() != ndim
                || derivs.iter().any(|aes| {
                    aes.scalar.len() != nat
                        || aes.dipole.len() != nat
                        || aes.quadrupole.len() != nat
                })
            {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF derivative AES-potential derivative dimension mismatch".to_string(),
                ));
            }
        }
        if let Some(aes) = self.aes_response {
            if !(aes.damping_cutoff.is_finite() && aes.damping_cutoff >= 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "CPHF AES response damping cutoff must be finite and non-negative".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn scalar_shift(self, mu: usize, nu: usize) -> f64 {
        self.ao_scalar_potential
            .map(|ao| 0.5 * (ao[mu] + ao[nu]))
            .unwrap_or(0.0)
    }

    fn scalar_shift_derivative(self, coord: usize, mu: usize, nu: usize) -> f64 {
        self.ao_scalar_potential_derivatives
            .map(|derivs| 0.5 * (derivs[coord][mu] + derivs[coord][nu]))
            .unwrap_or(0.0)
    }

    fn cn_derivative(self, coord: usize, atom: usize) -> f64 {
        self.cn_h0_derivatives
            .map(|derivs| derivs[coord][atom])
            .unwrap_or(0.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct AoDerivativeTask {
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    translation: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct AesCphfPair {
    mu: usize,
    nu: usize,
    bra_atom: usize,
    ket_atom: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
}

#[derive(Clone, Debug)]
struct GammaAesCphfKernel<'a> {
    system: &'a PeriodicSystem,
    params: &'a Gfn2Parameters,
    options: CphfAesResponseOptions,
    pairs: Vec<AesCphfPair>,
    mos: &'a Matrix,
    orbital_pairs: Vec<(usize, usize)>,
    transitions: Vec<Vec<AtomicMultipole>>,
}

#[derive(Clone, Debug)]
struct BlochAesCphfKernel<'a> {
    system: &'a PeriodicSystem,
    params: &'a Gfn2Parameters,
    options: CphfAesResponseOptions,
    pairs: Vec<AesCphfPair>,
    transitions: Vec<Vec<AtomicMultipole>>,
}

#[derive(Clone, Debug)]
pub struct GammaCartesianCphfResult {
    pub derivative_matrices: Vec<AoDerivativeMatrices>,
    pub solutions: Vec<CphfSolution>,
    pub density_responses: Vec<Matrix>,
    pub energy_weighted_density_responses: Vec<Matrix>,
    pub hessian_response: Matrix,
    pub rhs_vectors: Vec<Vec<f64>>,
    pub converged: bool,
    pub max_residual_norm: f64,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct BlochCartesianCphfHessianResult {
    pub(crate) ao_responses: Vec<KPointAoResponse>,
    pub(crate) shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) orbital_shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) metric_shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) aes_multipole_responses: Vec<Vec<AtomicMultipole>>,
    pub(crate) band_response_hessian: Matrix,
    pub(crate) rhs_response_hessian: Matrix,
    pub converged: bool,
    pub max_residual_norm: f64,
}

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
    let mut rhs = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let f1_ia = mo_matrix_element(mos, h0_deriv, i, a);
        let s1_ia = mo_matrix_element(mos, overlap_deriv, i, a);
        rhs.push(-f1_ia + orbital_energies[i] * s1_ia);
    }
    Ok(rhs)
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

fn cphf_matvec_precomputed(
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

fn build_dense_cphf_operator<F>(n: usize, matvec: F) -> Result<Matrix>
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

fn solve_cphf_dense(operator: &Matrix, rhs: &[f64]) -> Result<CphfSolution> {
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

fn solve_dense_linear_system(a: &Matrix, rhs: &[f64]) -> Result<Vec<f64>> {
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

fn apply_scc_coupling_matrix_from_transition(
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

fn add_occupied_metric_density_response(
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
    let n = mos.rows();
    for i in 0..occupations.len() {
        if occupations[i] <= 1.0e-8 {
            continue;
        }
        for j in 0..occupations.len() {
            if occupations[j] <= 1.0e-8 {
                continue;
            }
            let occ_scale = 0.5 * (occupations[i] + occupations[j]);
            let s1 = mo_matrix_element(mos, overlap_deriv, i, j);
            let dpm = std::env::var("GFN2_DIAG_DPMETRIC_SCALE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0);
            let weight = -dpm * occ_scale * s1;
            if weight.abs() <= 1.0e-30 {
                continue;
            }
            for mu in 0..n {
                for nu in 0..n {
                    density_response[(mu, nu)] += weight * mos[(mu, i)] * mos[(nu, j)];
                }
            }
        }
    }
    Ok(())
}

fn add_occupied_metric_energy_weighted_response(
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
    let n = mos.rows();
    for i in 0..occupations.len() {
        if occupations[i] <= 1.0e-8 {
            continue;
        }
        for j in 0..occupations.len() {
            if occupations[j] <= 1.0e-8 {
                continue;
            }
            let occ_scale = 0.5 * (occupations[i] + occupations[j]);
            let f1 = mo_matrix_element(mos, h0_deriv, i, j);
            let s1 = mo_matrix_element(mos, overlap_deriv, i, j);
            let emix = std::env::var("GFN2_DIAG_EWMETRIC_EMIX")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0);
            let f1off = std::env::var("GFN2_DIAG_EWMETRIC_F1OFF")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0);
            let f1eff = if i == j { f1 } else { f1off * f1 };
            let weight =
                occ_scale * (f1eff - emix * (orbital_energies[i] + orbital_energies[j]) * s1);
            if weight.abs() <= 1.0e-30 {
                continue;
            }
            for mu in 0..n {
                for nu in 0..n {
                    w_response[(mu, nu)] += weight * mos[(mu, i)] * mos[(nu, j)];
                }
            }
        }
    }
    Ok(())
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

pub fn gamma_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    atom_index: usize,
    axis: usize,
    options: AoDerivativeOptions,
) -> Result<AoDerivativeMatrices> {
    if atom_index >= system.atoms.len() || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "AO derivative coordinate is outside the system".to_string(),
        ));
    }
    let n = basis.len();
    let mut h0_deriv = Matrix::zeros(n, n);
    let mut overlap_deriv = Matrix::zeros(n, n);
    let cutoff = options.cutoff;
    let screening = options.screening_threshold.max(0.0);
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO derivative matrices require a positive integral cutoff".to_string(),
        ));
    }

    let mut process_pair =
        |mu: usize, nu: usize, offset: ImageOffset, translation: Vec3| -> Result<()> {
            let ao_mu = &basis.aos[mu];
            let ao_nu = &basis.aos[nu];
            let bra_atom = ao_mu.atom_index;
            let ket_atom = ao_nu.atom_index;
            let rmu = system.atoms[bra_atom].position;
            let rnu = system.atoms[ket_atom].position + translation;
            if cutoff > 0.0 && (rnu - rmu).norm2() > cutoff * cutoff {
                return Ok(());
            }
            if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
                return Ok(());
            }
            let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
                return Ok(());
            }
            let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
                params,
                system,
                basis,
                mu,
                nu,
                offset,
                coordination_numbers,
            )?;
            let diagonal_self = mu == nu && offset == ImageOffset::origin();
            let mut ds = 0.0;
            let mut dhpref = 0.0;
            if bra_atom == atom_index {
                ds += component(d_bra[0], axis);
                dhpref += component(dhpref_bra, axis);
            }
            if ket_atom == atom_index {
                ds += component(d_ket[0], axis);
                dhpref += component(dhpref_ket, axis);
            }
            let dh = if diagonal_self {
                h_pref * ds
            } else {
                h_pref * ds + moments[0] * dhpref
            };
            overlap_deriv[(mu, nu)] += ds;
            h0_deriv[(mu, nu)] += dh;
            Ok(())
        };

    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    process_pair(mu, nu, ImageOffset::origin(), Vec3::zero())?;
                }
            }
        }
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            for &mu in &ao_by_atom[pair.i] {
                for &nu in &ao_by_atom[pair.j] {
                    process_pair(mu, nu, pair.offset, pair.translation)?;
                }
            }
            Ok(())
        })?;
    } else {
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                process_pair(mu, nu, ImageOffset::origin(), Vec3::zero())?;
            }
        }
    }
    symmetrize_real_matrix(&mut overlap_deriv);
    symmetrize_real_matrix(&mut h0_deriv);
    Ok(AoDerivativeMatrices {
        h0_deriv,
        overlap_deriv,
    })
}

fn gamma_cartesian_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<Vec<AoDerivativeMatrices>> {
    let ndim = 3 * system.atoms.len();
    let n = basis.len();
    let cutoff = options.cutoff;
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO derivative matrices require a positive integral cutoff".to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, basis, cutoff)?;
    crate::profile::event("cphf.gamma_cartesian_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.gamma_cartesian_ao_workers", workers);

    let mut out = if workers <= 1 {
        let mut out = zero_ao_derivative_matrices(ndim, n);
        for &task in &tasks {
            accumulate_cartesian_ao_derivative_task(
                &mut out,
                system,
                params,
                basis,
                coordination_numbers,
                options,
                derivative_potential,
                task,
            )?;
        }
        out
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        let partials = thread::scope(|scope| -> Result<Vec<Vec<AoDerivativeMatrices>>> {
            let mut handles = Vec::new();
            for chunk in tasks.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<AoDerivativeMatrices>> {
                    let mut local = zero_ao_derivative_matrices(ndim, n);
                    for &task in chunk {
                        accumulate_cartesian_ao_derivative_task(
                            &mut local,
                            system,
                            params,
                            basis,
                            coordination_numbers,
                            options,
                            derivative_potential,
                            task,
                        )?;
                    }
                    Ok(local)
                }));
            }

            let mut partials = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(result) => partials.push(result?),
                    Err(_) => {
                        return Err(Gfn2Error::InvalidInput(
                            "AO derivative matrix worker panicked".to_string(),
                        ))
                    }
                }
            }
            Ok(partials)
        })?;
        combine_ao_derivative_partials(ndim, n, partials)
    };

    add_all_coordinate_aes_potential_derivative_matrices(
        &mut out,
        system,
        basis,
        options,
        derivative_potential,
        &tasks,
    )?;

    for matrices in &mut out {
        symmetrize_real_matrix(&mut matrices.overlap_deriv);
        symmetrize_real_matrix(&mut matrices.h0_deriv);
    }
    Ok(out)
}

fn add_all_coordinate_aes_potential_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    basis: &BasisSet,
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    tasks: &[AoDerivativeTask],
) -> Result<()> {
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return Ok(());
    };
    if aes_derivatives.len() != out.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES-potential derivative coordinate count mismatch".to_string(),
        ));
    }
    let screening = options.screening_threshold.max(0.0);
    for &task in tasks {
        let ao_mu = &basis.aos[task.mu];
        let ao_nu = &basis.aos[task.nu];
        let bra_atom = ao_mu.atom_index;
        let ket_atom = ao_nu.atom_index;
        let rmu = system.atoms[bra_atom].position;
        let rnu = system.atoms[ket_atom].position + task.translation;
        if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
            continue;
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
            continue;
        }
        let (moments, _, _) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
            continue;
        }
        let (reverse_moments, _, _) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        for (coord, aes_deriv) in aes_derivatives.iter().enumerate() {
            out[coord].h0_deriv[(task.mu, task.nu)] -= aes_fock_pair_from_moments(
                aes_deriv,
                &AesCphfPair {
                    mu: task.mu,
                    nu: task.nu,
                    bra_atom,
                    ket_atom,
                    offset: task.offset,
                    moments,
                    reverse_moments,
                },
            );
        }
    }
    Ok(())
}

fn zero_ao_derivative_matrices(ndim: usize, n: usize) -> Vec<AoDerivativeMatrices> {
    (0..ndim)
        .map(|_| AoDerivativeMatrices {
            h0_deriv: Matrix::zeros(n, n),
            overlap_deriv: Matrix::zeros(n, n),
        })
        .collect()
}

fn combine_ao_derivative_partials(
    ndim: usize,
    n: usize,
    partials: Vec<Vec<AoDerivativeMatrices>>,
) -> Vec<AoDerivativeMatrices> {
    let mut out = zero_ao_derivative_matrices(ndim, n);
    for partial in partials {
        for (dst, src) in out.iter_mut().zip(partial.iter()) {
            for (d, s) in dst
                .overlap_deriv
                .as_mut_slice()
                .iter_mut()
                .zip(src.overlap_deriv.as_slice().iter())
            {
                *d += *s;
            }
            for (d, s) in dst
                .h0_deriv
                .as_mut_slice()
                .iter_mut()
                .zip(src.h0_deriv.as_slice().iter())
            {
                *d += *s;
            }
        }
    }
    out
}

fn zero_bloch_ao_derivative_matrices(
    ndim: usize,
    npoints: usize,
    n: usize,
) -> Vec<Vec<BlochAoDerivativeMatrices>> {
    (0..ndim)
        .map(|_| {
            (0..npoints)
                .map(|_| BlochAoDerivativeMatrices {
                    h0_deriv_re: Matrix::zeros(n, n),
                    h0_deriv_im: Matrix::zeros(n, n),
                    overlap_deriv_re: Matrix::zeros(n, n),
                    overlap_deriv_im: Matrix::zeros(n, n),
                })
                .collect()
        })
        .collect()
}

fn combine_bloch_ao_derivative_partials(
    ndim: usize,
    npoints: usize,
    n: usize,
    partials: Vec<Vec<Vec<BlochAoDerivativeMatrices>>>,
) -> Vec<Vec<BlochAoDerivativeMatrices>> {
    let mut out = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
    for partial in partials {
        for (dst_coord, src_coord) in out.iter_mut().zip(partial.iter()) {
            for (dst, src) in dst_coord.iter_mut().zip(src_coord.iter()) {
                for (d, s) in dst
                    .overlap_deriv_re
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.overlap_deriv_re.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .overlap_deriv_im
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.overlap_deriv_im.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .h0_deriv_re
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.h0_deriv_re.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .h0_deriv_im
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.h0_deriv_im.as_slice().iter())
                {
                    *d += *s;
                }
            }
        }
    }
    out
}

fn ao_derivative_worker_count(ntasks: usize) -> usize {
    if ntasks < 64 {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32)
        .min(ntasks)
        .max(1)
}

/// Worker count for the per-perturbation-column CPHF loops (metric-AES RHS, the
/// linear solves, response-density reconstruction). Unlike
/// [`ao_derivative_worker_count`], there is no large minimum-task threshold: each
/// column carries an `O(N_basis^2)` response build/solve, so even the handful of
/// columns of a small metal complex (where `N_basis` is large from the d shells)
/// is worth spreading across cores.
fn cphf_column_worker_count(ndim: usize) -> usize {
    if ndim < 2 {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32)
        .min(ndim)
        .max(1)
}

fn ao_derivative_tasks(
    system: &PeriodicSystem,
    basis: &BasisSet,
    cutoff: f64,
) -> Result<Vec<AoDerivativeTask>> {
    let mut tasks = Vec::new();
    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    tasks.push(AoDerivativeTask {
                        mu,
                        nu,
                        offset: ImageOffset::origin(),
                        translation: Vec3::zero(),
                    });
                }
            }
        }
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            for &mu in &ao_by_atom[pair.i] {
                for &nu in &ao_by_atom[pair.j] {
                    tasks.push(AoDerivativeTask {
                        mu,
                        nu,
                        offset: pair.offset,
                        translation: pair.translation,
                    });
                }
            }
            Ok(())
        })?;
    } else {
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                tasks.push(AoDerivativeTask {
                    mu,
                    nu,
                    offset: ImageOffset::origin(),
                    translation: Vec3::zero(),
                });
            }
        }
    }
    Ok(tasks)
}

fn accumulate_cartesian_ao_derivative_task(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        (
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_center_derivative(
        out,
        bra_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
    );
    add_center_derivative(
        out,
        ket_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
    );
    add_all_coordinate_scalar_derivative_matrices(
        out,
        task.mu,
        task.nu,
        moments[0],
        derivative_potential,
    );
    add_all_coordinate_cn_h0_derivative_matrices(
        out,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        basis,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gamma_cartesian_cphf_rhs_vectors(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    orbital_energies: &[f64],
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    space: &CphfSpace,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let npairs = space.len();
    let cutoff = options.cutoff;
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic CPHF RHS derivatives require a positive integral cutoff".to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, basis, cutoff)?;
    crate::profile::event("cphf.gamma_cartesian_rhs_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.gamma_cartesian_rhs_workers", workers);
    let rhs = if workers <= 1 {
        let mut rhs = zero_rhs_vectors(ndim, npairs);
        for &task in &tasks {
            accumulate_cartesian_cphf_rhs_task(
                &mut rhs,
                system,
                params,
                basis,
                mos,
                orbital_energies,
                coordination_numbers,
                options,
                derivative_potential,
                space,
                task,
            )?;
        }
        rhs
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        let partials = thread::scope(|scope| -> Result<Vec<Vec<Vec<f64>>>> {
            let mut handles = Vec::new();
            for chunk in tasks.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<Vec<f64>>> {
                    let mut local = zero_rhs_vectors(ndim, npairs);
                    for &task in chunk {
                        accumulate_cartesian_cphf_rhs_task(
                            &mut local,
                            system,
                            params,
                            basis,
                            mos,
                            orbital_energies,
                            coordination_numbers,
                            options,
                            derivative_potential,
                            space,
                            task,
                        )?;
                    }
                    Ok(local)
                }));
            }

            let mut partials = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(result) => partials.push(result?),
                    Err(_) => {
                        return Err(Gfn2Error::InvalidInput(
                            "CPHF RHS derivative worker panicked".to_string(),
                        ))
                    }
                }
            }
            Ok(partials)
        })?;
        combine_rhs_partials(ndim, npairs, partials)
    };
    Ok(rhs)
}

fn zero_rhs_vectors(ndim: usize, npairs: usize) -> Vec<Vec<f64>> {
    (0..ndim).map(|_| vec![0.0; npairs]).collect()
}

fn combine_rhs_partials(ndim: usize, npairs: usize, partials: Vec<Vec<Vec<f64>>>) -> Vec<Vec<f64>> {
    let mut out = zero_rhs_vectors(ndim, npairs);
    for partial in partials {
        for (dst, src) in out.iter_mut().zip(partial.iter()) {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += *s;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn accumulate_cartesian_cphf_rhs_task(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    orbital_energies: &[f64],
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    space: &CphfSpace,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        (
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_rhs_center_derivative(
        rhs,
        bra_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        mos,
        orbital_energies,
        space,
    );
    add_rhs_center_derivative(
        rhs,
        ket_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        mos,
        orbital_energies,
        space,
    );
    add_all_coordinate_scalar_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        moments[0],
        derivative_potential,
        mos,
        orbital_energies,
        space,
    );
    add_all_coordinate_cn_h0_derivative_rhs(
        rhs,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        basis,
        mos,
        space,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_rhs_center_derivative(
    rhs: &mut [Vec<f64>],
    atom: usize,
    mu: usize,
    nu: usize,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    mos: &Matrix,
    orbital_energies: &[f64],
    space: &CphfSpace,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs[coord][pair_idx] += sym_mo * (-fock_deriv + orbital_energies[i] * ds[axis]);
        }
    }
}

fn aes_fock_pair_projection_derivative(
    aes: &AesPotentials,
    bra_atom: usize,
    ket_atom: usize,
    d_forward: &[Vec3; 10],
    d_reverse: &[Vec3; 10],
) -> Vec3 {
    d_forward[0] * (0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]))
        + (aes_moment_projection_derivative(aes, ket_atom, d_forward)
            + aes_moment_projection_derivative(aes, bra_atom, d_reverse))
            * 0.5
}

fn bloch_aes_fock_pair_projection_derivative(
    aes: &AesPotentials,
    bra_atom: usize,
    ket_atom: usize,
    d_forward: &[Vec3; 10],
    d_reverse: &[Vec3; 10],
) -> Vec3 {
    d_forward[0] * (0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]))
        + (aes_moment_projection_derivative(aes, ket_atom, d_forward)
            + aes_moment_projection_derivative(aes, bra_atom, d_reverse))
            * 0.5
}

fn aes_moment_projection_derivative(aes: &AesPotentials, atom: usize, d: &[Vec3; 10]) -> Vec3 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d[1] * dip.x
        + d[2] * dip.y
        + d[3] * dip.z
        + d[4] * q.xx
        + d[5] * q.xy
        + d[6] * q.yy
        + d[7] * q.xz
        + d[8] * q.yz
        + d[9] * q.zz
}

#[allow(clippy::too_many_arguments)]
fn add_center_derivative(
    out: &mut [AoDerivativeMatrices],
    atom: usize,
    mu: usize,
    nu: usize,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        out[coord].overlap_deriv[(mu, nu)] += ds[axis];
        out[coord].h0_deriv[(mu, nu)] += fock_deriv;
    }
}

fn add_all_coordinate_scalar_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    mu: usize,
    nu: usize,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, matrices) in out.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() > 1.0e-30 {
            matrices.h0_deriv[(mu, nu)] -= dscalar * overlap;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_cn_h0_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    basis: &BasisSet,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, matrices) in out.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() > 1.0e-30 {
            matrices.h0_deriv[(mu, nu)] += dh0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_scalar_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    mos: &Matrix,
    _orbital_energies: &[f64],
    space: &CphfSpace,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let rhs_factor = dscalar * overlap;
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs_coord[pair_idx] += sym_mo * rhs_factor;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_cn_h0_derivative_rhs(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    basis: &BasisSet,
    mos: &Matrix,
    space: &CphfSpace,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs_coord[pair_idx] += sym_mo * (-dh0);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn solve_gamma_cartesian_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
) -> Result<GammaCartesianCphfResult> {
    solve_gamma_cartesian_cphf_response_impl(
        system,
        params,
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        coordination_numbers,
        ao_derivative_options,
        cphf_options,
        CphfDerivativePotential::default(),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_cartesian_cphf_hessian_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<GammaCartesianCphfResult> {
    solve_gamma_cartesian_cphf_response_impl(
        system,
        params,
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        coordination_numbers,
        ao_derivative_options,
        cphf_options,
        derivative_potential,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_cartesian_cphf_response_impl(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    store_response_densities: bool,
) -> Result<GammaCartesianCphfResult> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.total");
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = space
        .pairs
        .iter()
        .map(|&(i, a)| orbital_energies[a] - orbital_energies[i])
        .collect::<Vec<_>>();
    let transition = {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.transition_charges");
        transition_shell_charges(basis, mos, occupations, overlap)?
    };
    let aes_kernel = if let Some(aes_options) = derivative_potential.aes_response {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.aes_transition_kernel");
        Some(GammaAesCphfKernel::build(
            system,
            params,
            basis,
            mos,
            occupations,
            &space,
            ao_derivative_options,
            aes_options,
        )?)
    } else {
        None
    };
    let (derivative_matrices, mut rhs_vectors) = if store_response_densities {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.derivative_matrices");
        let mut rhs_vectors = Vec::with_capacity(ndim);
        let matrices = gamma_cartesian_ao_derivative_matrices(
            system,
            params,
            basis,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
        )?;
        for deriv in &matrices {
            let rhs = cphf_rhs_vector(
                basis,
                mos,
                occupations,
                &deriv.h0_deriv,
                &deriv.overlap_deriv,
                orbital_energies,
            )?;
            rhs_vectors.push(rhs);
        }
        (matrices, rhs_vectors)
    } else {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.derivative_rhs");
        (
            Vec::new(),
            gamma_cartesian_cphf_rhs_vectors(
                system,
                params,
                basis,
                mos,
                orbital_energies,
                coordination_numbers,
                ao_derivative_options,
                derivative_potential,
                &space,
            )?,
        )
    };
    if store_response_densities {
        add_gamma_metric_scc_rhs(
            &mut rhs_vectors,
            basis,
            shell_scc_kernel,
            mos,
            occupations,
            overlap,
            orbital_energies,
            &derivative_matrices,
        )?;
        if let Some(kernel) = aes_kernel.as_ref() {
            add_gamma_metric_aes_rhs(
                &mut rhs_vectors,
                system,
                basis,
                mos,
                occupations,
                orbital_energies,
                &derivative_matrices,
                kernel,
            )?;
        }
    }
    let mut solutions = Vec::with_capacity(ndim);
    let mut density_responses = Vec::new();
    let mut w_responses = Vec::new();
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.solve_columns");
        let mut total_iterations = 0usize;
        let dense_operator =
            if aes_kernel.is_some() && std::env::var("GFN2_DIAG_GAMMA_CPHF_DENSE_SOLVE").is_ok() {
                Some(build_dense_cphf_operator(
                    rhs_vectors.first().map(|v| v.len()).unwrap_or(0),
                    |u| {
                        cphf_matvec_precomputed(
                            shell_scc_kernel,
                            &orbital_gaps,
                            &transition,
                            aes_kernel.as_ref(),
                            u,
                        )
                    },
                )?)
            } else {
                None
            };
        // Each perturbation column is an independent linear solve sharing the same
        // (read-only) CPHF operator, so solve them across cores. Jacobi-
        // preconditioned CG: the orbital-energy gaps are the dominant diagonal of
        // the CPHF operator, so using them as the preconditioner makes small-gap
        // periodic references converge robustly in far fewer matrix-vector products.
        let solve_one = |rhs: &[f64]| -> Result<CphfSolution> {
            if let Some(operator) = dense_operator.as_ref() {
                solve_cphf_dense(operator, rhs)
            } else {
                solve_cphf_preconditioned(
                    |u| {
                        cphf_matvec_precomputed(
                            shell_scc_kernel,
                            &orbital_gaps,
                            &transition,
                            aes_kernel.as_ref(),
                            u,
                        )
                    },
                    rhs,
                    &orbital_gaps,
                    cphf_options.tol,
                    cphf_options.max_iter,
                )
            }
        };
        let workers = cphf_column_worker_count(rhs_vectors.len());
        if workers <= 1 {
            for rhs in &rhs_vectors {
                solutions.push(solve_one(rhs)?);
            }
        } else {
            let chunk = (rhs_vectors.len() + workers - 1) / workers;
            let solve_ref = &solve_one;
            let mut partials = thread::scope(|scope| -> Result<Vec<(usize, Vec<CphfSolution>)>> {
                let mut handles = Vec::new();
                let mut start = 0usize;
                for chunk_slice in rhs_vectors.chunks(chunk) {
                    let base = start;
                    handles.push(scope.spawn(move || -> Result<(usize, Vec<CphfSolution>)> {
                        let mut local = Vec::with_capacity(chunk_slice.len());
                        for rhs in chunk_slice {
                            local.push(solve_ref(rhs)?);
                        }
                        Ok((base, local))
                    }));
                    start += chunk_slice.len();
                }
                let mut partials = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle.join() {
                        Ok(result) => partials.push(result?),
                        Err(_) => {
                            return Err(Gfn2Error::InvalidInput(
                                "CPHF solve worker panicked".to_string(),
                            ))
                        }
                    }
                }
                Ok(partials)
            })?;
            partials.sort_by_key(|(start, _)| *start);
            for (_, local) in partials {
                solutions.extend(local);
            }
        }
        for solution in &solutions {
            total_iterations += solution.iterations;
            converged &= solution.converged;
            max_residual_norm = max_residual_norm.max(solution.residual_norm);
        }
        crate::profile::event("cphf.gamma_cartesian_total_iterations", total_iterations);
    }
    if store_response_densities {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.response_densities");
        density_responses.reserve(ndim);
        w_responses.reserve(ndim);
        // Each column's response density and energy-weighted response are
        // independent; reconstruct them across cores.
        let compute_response = |coord: usize| -> Result<(Matrix, Matrix)> {
            let solution = &solutions[coord];
            let mut density = response_density(mos, occupations, &solution.amplitudes)?;
            add_occupied_metric_density_response(
                &mut density,
                mos,
                occupations,
                &derivative_matrices[coord].overlap_deriv,
            )?;
            let mut weighted = response_energy_weighted_density(
                mos,
                occupations,
                orbital_energies,
                &solution.amplitudes,
            )?;
            add_occupied_metric_energy_weighted_response(
                &mut weighted,
                mos,
                occupations,
                orbital_energies,
                &derivative_matrices[coord].h0_deriv,
                &derivative_matrices[coord].overlap_deriv,
            )?;
            let shell_response = gamma_response_shell_charges_from_density(
                basis,
                mos,
                occupations,
                overlap,
                &density,
                &derivative_matrices[coord].overlap_deriv,
            )?;
            let shell_potential = matrix_vector_product(shell_scc_kernel, &shell_response)?;
            let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
            let zero_overlap = Matrix::zeros(overlap.rows(), overlap.cols());
            add_occupied_metric_energy_weighted_response(
                &mut weighted,
                mos,
                occupations,
                orbital_energies,
                &response_fock,
                &zero_overlap,
            )?;
            Ok((density, weighted))
        };
        let workers = cphf_column_worker_count(ndim);
        if workers <= 1 {
            for coord in 0..ndim {
                let (density, weighted) = compute_response(coord)?;
                density_responses.push(density);
                w_responses.push(weighted);
            }
        } else {
            let chunk = (ndim + workers - 1) / workers;
            let compute_ref = &compute_response;
            let mut partials =
                thread::scope(|scope| -> Result<Vec<(usize, Vec<(Matrix, Matrix)>)>> {
                    let mut handles = Vec::new();
                    let mut start = 0usize;
                    while start < ndim {
                        let end = (start + chunk).min(ndim);
                        handles.push(scope.spawn(
                            move || -> Result<(usize, Vec<(Matrix, Matrix)>)> {
                                let mut local = Vec::with_capacity(end - start);
                                for coord in start..end {
                                    local.push(compute_ref(coord)?);
                                }
                                Ok((start, local))
                            },
                        ));
                        start = end;
                    }
                    let mut partials = Vec::with_capacity(handles.len());
                    for handle in handles {
                        match handle.join() {
                            Ok(result) => partials.push(result?),
                            Err(_) => {
                                return Err(Gfn2Error::InvalidInput(
                                    "CPHF response-density worker panicked".to_string(),
                                ))
                            }
                        }
                    }
                    Ok(partials)
                })?;
            partials.sort_by_key(|(start, _)| *start);
            for (_, local) in partials {
                for (density, weighted) in local {
                    density_responses.push(density);
                    w_responses.push(weighted);
                }
            }
        }
    }

    let hessian_response = {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.assemble_hessian_response");
        if store_response_densities {
            let mut response = Matrix::zeros(ndim, ndim);
            for row in 0..ndim {
                for col in 0..ndim {
                    response[(row, col)] = assemble_hessian_pulay_response(
                        &density_responses[col],
                        &derivative_matrices[row].h0_deriv,
                        &derivative_matrices[row].overlap_deriv,
                        &w_responses[col],
                    )?;
                }
            }
            symmetrize_real_matrix(&mut response);
            response
        } else {
            assemble_hessian_response_from_rhs(&rhs_vectors, &solutions, &space, occupations)?
        }
    };
    Ok(GammaCartesianCphfResult {
        derivative_matrices,
        solutions,
        density_responses,
        energy_weighted_density_responses: w_responses,
        hessian_response,
        rhs_vectors,
        converged,
        max_residual_norm,
    })
}

#[allow(clippy::too_many_arguments)]
fn add_gamma_metric_scc_rhs(
    rhs_vectors: &mut [Vec<f64>],
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
    orbital_energies: &[f64],
    derivative_matrices: &[AoDerivativeMatrices],
) -> Result<()> {
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-SCC RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = basis.len();
    let zero_overlap = Matrix::zeros(n, n);
    for (rhs, deriv) in rhs_vectors.iter_mut().zip(derivative_matrices.iter()) {
        let mut metric_density = Matrix::zeros(n, n);
        add_occupied_metric_density_response(
            &mut metric_density,
            mos,
            occupations,
            &deriv.overlap_deriv,
        )?;
        let metric_shell = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &metric_density,
            &deriv.overlap_deriv,
        )?;
        let shell_potential = matrix_vector_product(shell_scc_kernel, &metric_shell)?;
        let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
        let add = cphf_rhs_vector(
            basis,
            mos,
            occupations,
            &response_fock,
            &zero_overlap,
            orbital_energies,
        )?;
        if add.len() != rhs.len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-SCC RHS vector length mismatch".to_string(),
            ));
        }
        for (dst, value) in rhs.iter_mut().zip(add.iter()) {
            *dst += *value;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_gamma_metric_aes_rhs(
    rhs_vectors: &mut [Vec<f64>],
    system: &PeriodicSystem,
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    orbital_energies: &[f64],
    derivative_matrices: &[AoDerivativeMatrices],
    kernel: &GammaAesCphfKernel<'_>,
) -> Result<()> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.metric_aes_rhs");
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = basis.len();
    let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    let zero_overlap = Matrix::zeros(n, n);
    let ndim = derivative_matrices.len();
    // The per-column metric-AES response build (multipoles -> potential -> Fock ->
    // RHS) is independent across columns, so evaluate them in parallel.
    let compute_add = |coord: usize| -> Result<Vec<f64>> {
        let mut metric_density = Matrix::zeros(n, n);
        add_occupied_metric_density_response(
            &mut metric_density,
            mos,
            occupations,
            &derivative_matrices[coord].overlap_deriv,
        )?;
        let multipoles = gamma_metric_aes_multipoles(
            system,
            basis,
            &kernel.pairs,
            coord,
            &metric_density,
            &ground_density,
        )?;
        let charged_cell =
            aes_response_charged_cell(system, kernel.options.charged_cell, &multipoles);
        let potential = ewald_aes_potentials(
            kernel.system,
            kernel.params,
            &multipoles,
            kernel.options.ewald,
            charged_cell,
            kernel.options.damping_cutoff,
        )?;
        let response_fock = aes_response_fock_matrix(n, &kernel.pairs, &potential)?;
        cphf_rhs_vector(
            basis,
            mos,
            occupations,
            &response_fock,
            &zero_overlap,
            orbital_energies,
        )
    };
    let workers = cphf_column_worker_count(ndim);
    let adds: Vec<Vec<f64>> = if workers <= 1 {
        (0..ndim).map(compute_add).collect::<Result<Vec<_>>>()?
    } else {
        let chunk = (ndim + workers - 1) / workers;
        let compute_ref = &compute_add;
        let partials = thread::scope(|scope| -> Result<Vec<(usize, Vec<Vec<f64>>)>> {
            let mut handles = Vec::new();
            let mut start = 0;
            while start < ndim {
                let end = (start + chunk).min(ndim);
                handles.push(scope.spawn(move || -> Result<(usize, Vec<Vec<f64>>)> {
                    let mut local = Vec::with_capacity(end - start);
                    for coord in start..end {
                        local.push(compute_ref(coord)?);
                    }
                    Ok((start, local))
                }));
                start = end;
            }
            let mut partials = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(result) => partials.push(result?),
                    Err(_) => {
                        return Err(Gfn2Error::InvalidInput(
                            "Gamma metric-AES RHS worker panicked".to_string(),
                        ))
                    }
                }
            }
            Ok(partials)
        })?;
        let mut adds: Vec<Vec<f64>> = vec![Vec::new(); ndim];
        for (start, local) in partials {
            for (offset, add) in local.into_iter().enumerate() {
                adds[start + offset] = add;
            }
        }
        adds
    };
    for (coord, add) in adds.iter().enumerate() {
        if add.len() != rhs_vectors[coord].len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-AES RHS vector length mismatch".to_string(),
            ));
        }
        for (dst, value) in rhs_vectors[coord].iter_mut().zip(add.iter()) {
            *dst += *value;
        }
    }
    Ok(())
}

fn gamma_ground_density_from_mos(mos: &Matrix, occupations: &[f64]) -> Result<Matrix> {
    if mos.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma ground density MO/occupation dimension mismatch".to_string(),
        ));
    }
    let n = mos.rows();
    let mut density = Matrix::zeros(n, n);
    for (i, &occ) in occupations.iter().enumerate() {
        if occ.abs() <= 1.0e-14 {
            continue;
        }
        for mu in 0..n {
            for nu in 0..n {
                density[(mu, nu)] += occ * mos[(mu, i)] * mos[(nu, i)];
            }
        }
    }
    Ok(density)
}

fn gamma_metric_aes_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    pairs: &[AesCphfPair],
    coord: usize,
    metric_density: &Matrix,
    ground_density: &Matrix,
) -> Result<Vec<AtomicMultipole>> {
    let n = basis.len();
    if metric_density.rows() != n
        || metric_density.cols() != n
        || ground_density.rows() != n
        || ground_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES density matrix shape mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let atom = coord / 3;
    let axis = coord % 3;
    if atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES coordinate out of range".to_string(),
        ));
    }
    let mut out = zero_multipoles(nat);
    for pair in pairs {
        if pair.mu >= n || pair.nu >= n || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-AES pair index mismatch".to_string(),
            ));
        }
        let rho_metric = metric_density[(pair.nu, pair.mu)];
        accumulate_moments_on_atom(&mut out, pair.ket_atom, rho_metric, &pair.moments)?;
        if pair.bra_atom == atom || pair.ket_atom == atom {
            let ao_mu = &basis.aos[pair.mu];
            let ao_nu = &basis.aos[pair.nu];
            let rmu = system.atoms[pair.bra_atom].position;
            let rnu = system.atoms[pair.ket_atom].position
                + system
                    .lattice
                    .as_ref()
                    .map(|lat| lat.translation(pair.offset))
                    .unwrap_or_else(Vec3::zero);
            let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            let mut moments = [0.0_f64; 10];
            if pair.bra_atom == atom {
                for idx in 0..10 {
                    moments[idx] += component(d_bra[idx], axis);
                }
            }
            if pair.ket_atom == atom {
                for idx in 0..10 {
                    moments[idx] += component(d_ket[idx], axis);
                }
            }
            let rho_ground = ground_density[(pair.nu, pair.mu)];
            accumulate_moments_on_atom(&mut out, pair.ket_atom, rho_ground, &moments)?;
        }
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

fn accumulate_moments_on_atom(
    multipoles: &mut [AtomicMultipole],
    atom: usize,
    rho: f64,
    moments: &[f64; 10],
) -> Result<()> {
    if rho.abs() <= 1.0e-30 {
        return Ok(());
    }
    if atom >= multipoles.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES metric multipole atom index is out of range".to_string(),
        ));
    }
    multipoles[atom].charge -= rho * moments[0];
    multipoles[atom].dipole.x -= rho * moments[1];
    multipoles[atom].dipole.y -= rho * moments[2];
    multipoles[atom].dipole.z -= rho * moments[3];
    multipoles[atom].quadrupole.xx -= rho * moments[4];
    multipoles[atom].quadrupole.xy -= rho * moments[5];
    multipoles[atom].quadrupole.yy -= rho * moments[6];
    multipoles[atom].quadrupole.xz -= rho * moments[7];
    multipoles[atom].quadrupole.yz -= rho * moments[8];
    multipoles[atom].quadrupole.zz -= rho * moments[9];
    Ok(())
}

fn aes_response_charged_cell(
    system: &PeriodicSystem,
    charged_cell: ChargedCellTreatment,
    multipoles: &[AtomicMultipole],
) -> ChargedCellTreatment {
    if system.lattice.is_some()
        && charged_cell == ChargedCellTreatment::Reject
        && multipoles.iter().map(|m| m.charge).sum::<f64>().abs() > 1.0e-8
    {
        ChargedCellTreatment::UniformNeutralizingBackground
    } else {
        charged_cell
    }
}

fn gamma_response_shell_charges_from_density(
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
    density_response: &Matrix,
    overlap_deriv: &Matrix,
) -> Result<Vec<f64>> {
    let n = basis.len();
    if overlap.rows() != n
        || overlap.cols() != n
        || mos.rows() != n
        || mos.cols() != occupations.len()
        || density_response.rows() != n
        || density_response.cols() != n
        || overlap_deriv.rows() != n
        || overlap_deriv.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "CPHF response shell-charge dimensions differ".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; basis.shells.len()];
    for nu in 0..n {
        let mut population = 0.0;
        for kappa in 0..n {
            population += density_response[(nu, kappa)] * overlap[(kappa, nu)];
        }
        out[basis.aos[nu].shell_index] -= population;
    }
    for nu in 0..n {
        let mut population_deriv = 0.0;
        for kappa in 0..n {
            let mut p = 0.0;
            for i in 0..occupations.len() {
                if occupations[i].abs() > 1.0e-14 {
                    p += occupations[i] * mos[(nu, i)] * mos[(kappa, i)];
                }
            }
            population_deriv += p * overlap_deriv[(kappa, nu)];
        }
        out[basis.aos[nu].shell_index] -= population_deriv;
    }
    Ok(out)
}

fn scalar_response_fock_matrix(
    basis: &BasisSet,
    overlap: &Matrix,
    shell_potential: &[f64],
) -> Result<Matrix> {
    let n = basis.len();
    if overlap.rows() != n || overlap.cols() != n || shell_potential.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "CPHF response scalar-potential matrix dimensions differ".to_string(),
        ));
    }
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        let v_mu = shell_potential[basis.aos[mu].shell_index];
        for nu in 0..n {
            let v_nu = shell_potential[basis.aos[nu].shell_index];
            out[(mu, nu)] = -0.5 * (v_mu + v_nu) * overlap[(mu, nu)];
        }
    }
    Ok(out)
}

/// Orbital-energy separation (Hartree) below which a pair of states is treated as
/// degenerate.  Below this the finite-temperature difference quotients
/// `(f_r - f_s)/(eps_r - eps_s)` are replaced by their smooth analytic limits
/// (the Fermi-Dirac derivative `df/deps`, proportional to `1/kT`) so the 0/0 does
/// not blow up.  The quotient and its limit agree to O(Delta eps^2) at the
/// switch, so the response is continuous through degeneracies.
const FT_DEGENERACY_TOL: f64 = 1.0e-9;

/// Spatial-orbital Fermi-Dirac occupation derivative `df/deps` for occupation
/// `f in [0, 2]` at temperature `kt` (Hartree).  For `f = 2/(1+exp((eps-mu)/kT))`
/// this is exactly `-f(2-f)/(2 kT) <= 0`; it vanishes for fully empty/filled
/// states (no occupation response) and grows like `1/kT` near half filling.
fn fermi_dirac_occupation_derivative(occ: f64, kt: f64) -> f64 {
    -occ * (2.0 - occ) / (2.0 * kt)
}

/// `(w_r - w_s)/(eps_r - eps_s)` with the degenerate-limit guard: within
/// `FT_DEGENERACY_TOL` it returns the supplied analytic midpoint limit
/// `dw/deps` instead of dividing by (nearly) zero.  `w_p` is a per-orbital
/// weight (`f_p` for the density response, `f_p eps_p` for the energy-weighted
/// response).
fn weight_difference_quotient(w_r: f64, w_s: f64, e_r: f64, e_s: f64, limit: f64) -> f64 {
    let de = e_r - e_s;
    if de.abs() > FT_DEGENERACY_TOL {
        (w_r - w_s) / de
    } else {
        limit
    }
}

/// `(w_r eps_r - w_s eps_s)/(eps_r - eps_s)` with the degenerate-limit guard;
/// `limit` is the analytic `d(w eps)/deps` midpoint value.  This is the
/// overlap-derivative coefficient in the Mermin density-matrix response.
fn weighted_energy_difference_quotient(w_r: f64, w_s: f64, e_r: f64, e_s: f64, limit: f64) -> f64 {
    let de = e_r - e_s;
    if de.abs() > FT_DEGENERACY_TOL {
        (w_r * e_r - w_s * e_s) / de
    } else {
        limit
    }
}

/// Self-consistent finite-temperature (Mermin) Gamma CPHF response.
///
/// Returns the per-coordinate AO derivative matrices together with the
/// fractional-occupation density and energy-weighted-density responses, ready to
/// be contracted by [`crate::hessian`]'s Gamma response assembly exactly like the
/// integer-occupation path.  Implements the non-orthogonal Mermin density-matrix
/// response
///   `D_rs = [(f_r - f_s) F~_rs - (f_r eps_r - f_s eps_s) S~_rs] / (eps_r - eps_s)`
/// for `r != s` (with the degenerate-limit guard), and the diagonal occupation
/// response `D_rr = f_r^x - f_r S~_rr`, `f_r^x = f'_r (eps_r^x - mu^x)`, where the
/// chemical-potential shift `mu^x` enforces particle-number conservation
/// `sum_r f_r^x = 0`.  The induced isotropic SCC (+ third-order + D4 charge)
/// potential is converged self-consistently.
pub(crate) struct GammaFiniteTemperatureCphfResult {
    pub(crate) derivative_matrices: Vec<AoDerivativeMatrices>,
    pub(crate) density_responses: Vec<Matrix>,
    pub(crate) energy_weighted_density_responses: Vec<Matrix>,
    pub(crate) converged: bool,
    pub(crate) max_residual_norm: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_finite_temperature_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    electronic_temperature: f64,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    // Optional per-coordinate extra explicit AO Fock derivative.  Used by the
    // AES self-consistency outer loop to inject the AES-induced potential as an
    // additional explicit perturbation; `None` gives the SCC(+3rd-order+D4)-only
    // self-consistent response.
    extra_explicit_fock: Option<&[Matrix]>,
) -> Result<GammaFiniteTemperatureCphfResult> {
    let _profile = crate::profile::scope("cphf.gamma_finite_temperature.total");
    let kt = electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
    if !(kt > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature CPHF requires a positive electronic temperature".to_string(),
        ));
    }
    let n = basis.len();
    let norb = occupations.len();
    if mos.rows() != n || mos.cols() != norb || orbital_energies.len() != norb {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature CPHF MO/occupation dimensions differ".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let derivative_matrices = gamma_cartesian_ao_derivative_matrices(
        system,
        params,
        basis,
        coordination_numbers,
        ao_derivative_options,
        derivative_potential,
    )?;
    let focc_deriv: Vec<f64> = occupations
        .iter()
        .map(|&f| fermi_dirac_occupation_derivative(f, kt))
        .collect();
    let sum_focc_deriv: f64 = focc_deriv.iter().sum();
    let mos_t = mos.transpose();
    let nshell = basis.shells.len();
    let zero_ao = Matrix::zeros(n, n);
    // Geometry-fixed isotropic-charge coupling matrix A_q.  Column j is the
    // Mulliken shell-charge response generated by a unit shell-charge
    // perturbation fed through the SCC (+third-order +D4) kernel and the
    // overlap-free Mermin susceptibility.  The self-consistent response charge
    // then solves the small dense system (I - A_q) dq = source directly, which
    // is robust where a damped fixed-point iteration would diverge for strongly
    // polarizable references (e.g. C2's pi system).  The susceptibility is
    // geometry-fixed, so A_q is built once and reused for every coordinate.
    let mut coupling = Matrix::zeros(nshell, nshell);
    for j in 0..nshell {
        let mut unit = vec![0.0_f64; nshell];
        unit[j] = 1.0;
        let potential = matrix_vector_product(shell_scc_kernel, &unit)?;
        let induced_fock = scalar_response_fock_matrix(basis, overlap, &potential)?;
        let (dp_j, _) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &induced_fock,
            &zero_ao,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
        )?;
        let col_charges = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &dp_j,
            &zero_ao,
        )?;
        for s in 0..nshell {
            coupling[(s, j)] = col_charges[s];
        }
    }
    let mut system_matrix = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        for j in 0..nshell {
            system_matrix[(i, j)] = if i == j { 1.0 } else { 0.0 } - coupling[(i, j)];
        }
    }
    if let Some(extra) = extra_explicit_fock {
        if extra.len() != ndim {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature CPHF extra explicit Fock count mismatch".to_string(),
            ));
        }
    }
    let mut density_responses = Vec::with_capacity(ndim);
    let mut energy_weighted_density_responses = Vec::with_capacity(ndim);
    let mut max_residual_norm = 0.0_f64;
    for col in 0..ndim {
        let s_deriv = &derivative_matrices[col].overlap_deriv;
        // Explicit AO Fock derivative for this coordinate, plus any injected
        // AES-induced Fock from the self-consistency outer loop.
        let mut h0_eff = derivative_matrices[col].h0_deriv.clone();
        if let Some(extra) = extra_explicit_fock {
            for i in 0..n {
                for j in 0..n {
                    h0_eff[(i, j)] += extra[col][(i, j)];
                }
            }
        }
        // Bare response with no induced isotropic potential.
        let (dp_bare, _) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &h0_eff,
            s_deriv,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
        )?;
        // Source charge = full Mulliken response of the bare density response
        // (includes the fixed -P dS overlap-derivative term).
        let source = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &dp_bare,
            s_deriv,
        )?;
        let dq = solve_dense_linear_system(&system_matrix, &source)?;
        let check = matrix_vector_product(&system_matrix, &dq)?;
        let resid = check
            .iter()
            .zip(source.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_residual_norm = max_residual_norm.max(resid);
        // Self-consistent total Fock response, then the final density and
        // energy-weighted density responses.
        let potential = matrix_vector_product(shell_scc_kernel, &dq)?;
        let induced_fock = scalar_response_fock_matrix(basis, overlap, &potential)?;
        let mut total_fock = h0_eff;
        for i in 0..n {
            for j in 0..n {
                total_fock[(i, j)] += induced_fock[(i, j)];
            }
        }
        let (density, weighted) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &total_fock,
            s_deriv,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
        )?;
        density_responses.push(density);
        energy_weighted_density_responses.push(weighted);
    }
    Ok(GammaFiniteTemperatureCphfResult {
        derivative_matrices,
        density_responses,
        energy_weighted_density_responses,
        converged: max_residual_norm.is_finite()
            && max_residual_norm < cphf_options.tol.max(1.0e-6),
        max_residual_norm,
    })
}

/// AO-basis Mermin density (`dP`) and energy-weighted density (`dW`) responses
/// for an AO Fock response `g_ao` and AO overlap derivative `s_ao`.  Performs the
/// MO transform, the orbital-energy and chemical-potential responses, the
/// diagonal occupation response, and assembles `dP = C D C^T`, `dW = C DW C^T`.
#[allow(clippy::too_many_arguments)]
fn finite_temperature_response_matrices(
    mos: &Matrix,
    mos_t: &Matrix,
    g_ao: &Matrix,
    s_ao: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    focc_deriv: &[f64],
    sum_focc_deriv: f64,
    kt: f64,
) -> Result<(Matrix, Matrix)> {
    let norb = occupations.len();
    let f_mo = mos_t.matmul(g_ao)?.matmul(mos)?;
    let s_mo = mos_t.matmul(s_ao)?.matmul(mos)?;
    let mut eps_x = vec![0.0_f64; norb];
    for p in 0..norb {
        eps_x[p] = f_mo[(p, p)] - orbital_energies[p] * s_mo[(p, p)];
    }
    let mu_x = if sum_focc_deriv.abs() > 1.0e-300 {
        focc_deriv
            .iter()
            .zip(eps_x.iter())
            .map(|(&fp, &ex)| fp * ex)
            .sum::<f64>()
            / sum_focc_deriv
    } else {
        0.0
    };
    let focc_x: Vec<f64> = (0..norb)
        .map(|p| focc_deriv[p] * (eps_x[p] - mu_x))
        .collect();
    let d_mo = finite_temperature_response_matrix(
        occupations,
        orbital_energies,
        &focc_x,
        &f_mo,
        &s_mo,
        kt,
    );
    let dw_mo = finite_temperature_energy_weighted_response_matrix(
        occupations,
        orbital_energies,
        &focc_x,
        &eps_x,
        &f_mo,
        &s_mo,
        kt,
    );
    let density = mos.matmul(&d_mo)?.matmul(mos_t)?;
    let weighted = mos.matmul(&dw_mo)?.matmul(mos_t)?;
    Ok((density, weighted))
}

/// Build the MO-basis Mermin density-matrix response `D` (symmetric, `D_rs =
/// D_sr`).  Off-diagonal uses the occupation weight `f_p`:
///   `D_rs = q_f F~_rs - q_fe S~_rs`,
/// `q_f = (f_r - f_s)/(eps_r - eps_s)` (limit `f'`), `q_fe = (f_r eps_r - f_s
/// eps_s)/(eps_r - eps_s)` (limit `f' eps + f`); the diagonal occupation response
/// `D_rr = f_r^x - f_r S~_rr` is supplied via `focc_x`.
fn finite_temperature_response_matrix(
    occupations: &[f64],
    orbital_energies: &[f64],
    focc_x: &[f64],
    f_mo: &Matrix,
    s_mo: &Matrix,
    kt: f64,
) -> Matrix {
    let norb = occupations.len();
    let mut d = Matrix::zeros(norb, norb);
    for r in 0..norb {
        d[(r, r)] = focc_x[r] - occupations[r] * s_mo[(r, r)];
        for s in (r + 1)..norb {
            let (e_r, e_s) = (orbital_energies[r], orbital_energies[s]);
            let f_mid = 0.5 * (occupations[r] + occupations[s]);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = fermi_dirac_occupation_derivative(f_mid, kt);
            let q_f =
                weight_difference_quotient(occupations[r], occupations[s], e_r, e_s, fprime_mid);
            let q_fe = weighted_energy_difference_quotient(
                occupations[r],
                occupations[s],
                e_r,
                e_s,
                fprime_mid * e_mid + f_mid,
            );
            let value = q_f * f_mo[(r, s)] - q_fe * s_mo[(r, s)];
            d[(r, s)] = value;
            d[(s, r)] = value;
        }
    }
    d
}

/// Build the MO-basis Mermin energy-weighted-density response `DW` (weight
/// `g_p = f_p eps_p`).  Mirrors [`finite_temperature_response_matrix`] with
/// `q_g = (g_r - g_s)/(eps_r - eps_s)` (limit `d(f eps)/deps = f' eps + f`) and
/// `q_ge = (g_r eps_r - g_s eps_s)/(eps_r - eps_s)` (limit `d(f eps^2)/deps =
/// f' eps^2 + 2 f eps`); diagonal `DW_rr = (f_r eps_r)^x - g_r S~_rr`.
fn finite_temperature_energy_weighted_response_matrix(
    occupations: &[f64],
    orbital_energies: &[f64],
    focc_x: &[f64],
    eps_x: &[f64],
    f_mo: &Matrix,
    s_mo: &Matrix,
    kt: f64,
) -> Matrix {
    let norb = occupations.len();
    let mut dw = Matrix::zeros(norb, norb);
    for r in 0..norb {
        let g_r = occupations[r] * orbital_energies[r];
        let g_x_r = focc_x[r] * orbital_energies[r] + occupations[r] * eps_x[r];
        dw[(r, r)] = g_x_r - g_r * s_mo[(r, r)];
        for s in (r + 1)..norb {
            let (e_r, e_s) = (orbital_energies[r], orbital_energies[s]);
            let g_r = occupations[r] * e_r;
            let g_s = occupations[s] * e_s;
            let f_mid = 0.5 * (occupations[r] + occupations[s]);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = fermi_dirac_occupation_derivative(f_mid, kt);
            let q_g = weight_difference_quotient(g_r, g_s, e_r, e_s, fprime_mid * e_mid + f_mid);
            let q_ge = weighted_energy_difference_quotient(
                g_r,
                g_s,
                e_r,
                e_s,
                fprime_mid * e_mid * e_mid + 2.0 * f_mid * e_mid,
            );
            let value = q_g * f_mo[(r, s)] - q_ge * s_mo[(r, s)];
            dw[(r, s)] = value;
            dw[(s, r)] = value;
        }
    }
    dw
}

impl<'a> GammaAesCphfKernel<'a> {
    fn build(
        system: &'a PeriodicSystem,
        params: &'a Gfn2Parameters,
        basis: &BasisSet,
        mos: &'a Matrix,
        occupations: &[f64],
        space: &CphfSpace,
        ao_options: AoDerivativeOptions,
        options: CphfAesResponseOptions,
    ) -> Result<Self> {
        let pairs = build_aes_cphf_pairs(system, basis, ao_options)?;
        crate::profile::event("cphf.gamma_cartesian_aes_pairs", pairs.len());
        let transitions = gamma_aes_transition_multipoles(system, &pairs, mos, occupations, space)?;
        Ok(Self {
            system,
            params,
            options,
            pairs,
            mos,
            orbital_pairs: space.pairs.clone(),
            transitions,
        })
    }

    fn apply(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.transitions.len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma AES CPHF vector length mismatch".to_string(),
            ));
        }
        let induced = induced_multipoles(self.system.atoms.len(), &self.transitions, amplitudes)?;
        let potential = ewald_aes_potentials(
            self.system,
            self.params,
            &induced,
            self.options.ewald,
            self.options.charged_cell,
            self.options.damping_cutoff,
        )?;
        let fock = aes_response_fock_matrix(self.mos.rows(), &self.pairs, &potential)?;
        let mut out = Vec::with_capacity(self.orbital_pairs.len());
        for &(i, a) in &self.orbital_pairs {
            out.push(mo_matrix_element(self.mos, &fock, i, a));
        }
        if out.len() != self.transitions.len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma AES CPHF transition pair bookkeeping mismatch".to_string(),
            ));
        }
        Ok(out)
    }
}

impl<'a> BlochAesCphfKernel<'a> {
    fn build(
        system: &'a PeriodicSystem,
        params: &'a Gfn2Parameters,
        problem: &BlochCphfProblem<'_>,
        ao_options: AoDerivativeOptions,
        options: CphfAesResponseOptions,
    ) -> Result<Self> {
        let pairs = build_aes_cphf_pairs(system, problem.basis, ao_options)?;
        crate::profile::event("cphf.bloch_cartesian_aes_pairs", pairs.len());
        let transitions = bloch_aes_transition_multipoles(system, &pairs, problem)?;
        Ok(Self {
            system,
            params,
            options,
            pairs,
            transitions,
        })
    }

    fn apply(&self, problem: &BlochCphfProblem<'_>, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.transitions.len() || amplitudes.len() != problem.labels.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch AES CPHF vector length mismatch".to_string(),
            ));
        }
        let induced = self.induced_response_multipoles(amplitudes)?;
        let potential = ewald_aes_potentials(
            self.system,
            self.params,
            &induced,
            self.options.ewald,
            self.options.charged_cell,
            self.options.damping_cutoff,
        )?;
        let n = problem.basis.len();
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for pair in &self.pairs {
                let value = -bloch_aes_fock_pair_from_moments(&potential, pair);
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                re[(pair.mu, pair.nu)] += value * phase.cos();
                im[(pair.mu, pair.nu)] += value * phase.sin();
            }
            hermitize_complex_matrix_pair(&mut re, &mut im)?;
            fock_by_point.push((re, im));
        }
        let mut out = vec![0.0_f64; amplitudes.len()];
        for (idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let (value_re, _) = bloch_complex_mo_matrix_element(
                re,
                im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )?;
            out[idx] = point.kpoint.weight.sqrt() * value_re;
        }
        Ok(out)
    }

    fn induced_response_multipoles(&self, amplitudes: &[f64]) -> Result<Vec<AtomicMultipole>> {
        induced_multipoles(self.system.atoms.len(), &self.transitions, amplitudes)
    }
}

fn build_aes_cphf_pairs(
    system: &PeriodicSystem,
    basis: &BasisSet,
    options: AoDerivativeOptions,
) -> Result<Vec<AesCphfPair>> {
    let cutoff = options.cutoff;
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "AES CPHF response requires a positive periodic AO integral cutoff".to_string(),
        ));
    }
    let screening = options.screening_threshold.max(0.0);
    let mut out = Vec::new();
    for task in ao_derivative_tasks(system, basis, cutoff)? {
        let ao_mu = &basis.aos[task.mu];
        let ao_nu = &basis.aos[task.nu];
        let bra_atom = ao_mu.atom_index;
        let ket_atom = ao_nu.atom_index;
        let rmu = system.atoms[bra_atom].position;
        let rnu = system.atoms[ket_atom].position + task.translation;
        if cutoff > 0.0 && (rnu - rmu).norm2() > cutoff * cutoff {
            continue;
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
            continue;
        }
        let (moments, _, _) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
            continue;
        }
        let (reverse_moments, _, _) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        out.push(AesCphfPair {
            mu: task.mu,
            nu: task.nu,
            bra_atom,
            ket_atom,
            offset: task.offset,
            moments,
            reverse_moments,
        });
    }
    Ok(out)
}

fn gamma_aes_transition_multipoles(
    system: &PeriodicSystem,
    pairs: &[AesCphfPair],
    mos: &Matrix,
    occupations: &[f64],
    space: &CphfSpace,
) -> Result<Vec<Vec<AtomicMultipole>>> {
    if mos.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES transition occupation dimension mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let mut out = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let occ_diff = occupations[i] - occupations[a];
        let mut multipoles = zero_multipoles(nat);
        for pair in pairs {
            let rho = occ_diff
                * (mos[(pair.nu, a)] * mos[(pair.mu, i)] + mos[(pair.nu, i)] * mos[(pair.mu, a)]);
            accumulate_pair_multipoles(&mut multipoles, pair, rho)?;
        }
        finalize_transition_multipoles(&mut multipoles);
        out.push(multipoles);
    }
    Ok(out)
}

fn bloch_aes_transition_multipoles(
    system: &PeriodicSystem,
    pairs: &[AesCphfPair],
    problem: &BlochCphfProblem<'_>,
) -> Result<Vec<Vec<AtomicMultipole>>> {
    let nat = system.atoms.len();
    let mut out = Vec::with_capacity(problem.labels.len());
    // Ket-referenced CAMM moments assign to the ket atom by default, matching the
    // validated Gamma `gamma_aes_transition_multipoles` (which uses
    // `accumulate_pair_multipoles` -> `pair.ket_atom`).  The legacy bra-assigned
    // center is reachable via GFN2_DIAG_BLOCH_AES_BRA_CENTER for diagnostics.
    let use_bra_center = std::env::var("GFN2_DIAG_BLOCH_AES_BRA_CENTER").is_ok();
    for label in &problem.labels {
        let point = &problem.points[label.point].point;
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let scale = point.kpoint.weight.sqrt();
        let occ_diff = if std::env::var("GFN2_DIAG_BLOCH_AES_NO_OCCDIFF").is_ok() {
            1.0
        } else {
            occupied.occupation - virtual_orbital.occupation
        };
        let mut multipoles = zero_multipoles(nat);
        for pair in pairs {
            let phase = bloch_phase(point.kpoint, pair.offset);
            let (rho_re, rho_im) =
                complex_symmetric_mo_outer_element(occupied, virtual_orbital, pair.mu, pair.nu);
            let rho = occ_diff * scale * (rho_re * phase.cos() - rho_im * phase.sin());
            let atom = if use_bra_center {
                pair.bra_atom
            } else {
                pair.ket_atom
            };
            accumulate_pair_multipoles_on_atom(&mut multipoles, atom, pair, rho)?;
        }
        finalize_transition_multipoles(&mut multipoles);
        out.push(multipoles);
    }
    Ok(out)
}

fn zero_multipoles(natoms: usize) -> Vec<AtomicMultipole> {
    vec![AtomicMultipole::default(); natoms]
}

fn accumulate_pair_multipoles(
    multipoles: &mut [AtomicMultipole],
    pair: &AesCphfPair,
    rho: f64,
) -> Result<()> {
    accumulate_pair_multipoles_on_atom(multipoles, pair.ket_atom, pair, rho)
}

fn accumulate_pair_multipoles_on_atom(
    multipoles: &mut [AtomicMultipole],
    atom: usize,
    pair: &AesCphfPair,
    rho: f64,
) -> Result<()> {
    if rho.abs() <= 1.0e-30 {
        return Ok(());
    }
    if atom >= multipoles.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES CPHF pair atom index is out of range".to_string(),
        ));
    }
    let m = pair.moments;
    multipoles[atom].charge -= rho * m[0];
    multipoles[atom].dipole.x -= rho * m[1];
    multipoles[atom].dipole.y -= rho * m[2];
    multipoles[atom].dipole.z -= rho * m[3];
    multipoles[atom].quadrupole.xx -= rho * m[4];
    multipoles[atom].quadrupole.xy -= rho * m[5];
    multipoles[atom].quadrupole.yy -= rho * m[6];
    multipoles[atom].quadrupole.xz -= rho * m[7];
    multipoles[atom].quadrupole.yz -= rho * m[8];
    multipoles[atom].quadrupole.zz -= rho * m[9];
    Ok(())
}

fn finalize_transition_multipoles(multipoles: &mut [AtomicMultipole]) {
    for multipole in multipoles {
        multipole.quadrupole = multipole.quadrupole.gfn2_traceless();
    }
}

fn induced_multipoles(
    natoms: usize,
    transitions: &[Vec<AtomicMultipole>],
    amplitudes: &[f64],
) -> Result<Vec<AtomicMultipole>> {
    if transitions.len() != amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES CPHF transition/amplitude length mismatch".to_string(),
        ));
    }
    let mut out = zero_multipoles(natoms);
    for (transition, &amp) in transitions.iter().zip(amplitudes.iter()) {
        if transition.len() != natoms {
            return Err(Gfn2Error::InvalidInput(
                "AES CPHF transition atom count mismatch".to_string(),
            ));
        }
        if amp.abs() <= 1.0e-30 {
            continue;
        }
        for (dst, src) in out.iter_mut().zip(transition.iter()) {
            dst.charge += amp * src.charge;
            dst.dipole.x += amp * src.dipole.x;
            dst.dipole.y += amp * src.dipole.y;
            dst.dipole.z += amp * src.dipole.z;
            dst.quadrupole.xx += amp * src.quadrupole.xx;
            dst.quadrupole.xy += amp * src.quadrupole.xy;
            dst.quadrupole.yy += amp * src.quadrupole.yy;
            dst.quadrupole.xz += amp * src.quadrupole.xz;
            dst.quadrupole.yz += amp * src.quadrupole.yz;
            dst.quadrupole.zz += amp * src.quadrupole.zz;
        }
    }
    Ok(out)
}

fn add_multipole_vectors(
    a: &[AtomicMultipole],
    b: &[AtomicMultipole],
) -> Result<Vec<AtomicMultipole>> {
    if a.len() != b.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES multipole-response vector length mismatch".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(a.len());
    for (&left, &right) in a.iter().zip(b.iter()) {
        let mut sum = left;
        sum.charge += right.charge;
        sum.dipole += right.dipole;
        sum.quadrupole.xx += right.quadrupole.xx;
        sum.quadrupole.xy += right.quadrupole.xy;
        sum.quadrupole.yy += right.quadrupole.yy;
        sum.quadrupole.xz += right.quadrupole.xz;
        sum.quadrupole.yz += right.quadrupole.yz;
        sum.quadrupole.zz += right.quadrupole.zz;
        out.push(sum);
    }
    Ok(out)
}

fn aes_response_fock_matrix(
    n: usize,
    pairs: &[AesCphfPair],
    aes: &AesPotentials,
) -> Result<Matrix> {
    let mut fock = Matrix::zeros(n, n);
    for pair in pairs {
        if pair.mu >= n || pair.nu >= n {
            return Err(Gfn2Error::InvalidInput(
                "AES CPHF pair AO index is out of range".to_string(),
            ));
        }
        fock[(pair.mu, pair.nu)] -= aes_fock_pair_from_moments(aes, pair);
    }
    symmetrize_real_matrix(&mut fock);
    Ok(fock)
}

fn aes_fock_pair_from_moments(aes: &AesPotentials, pair: &AesCphfPair) -> f64 {
    let scalar = 0.5 * (aes.scalar[pair.bra_atom] + aes.scalar[pair.ket_atom]) * pair.moments[0];
    let forward = aes_pair_moment_projection(aes, pair.ket_atom, pair.moments);
    let reverse = aes_pair_moment_projection(aes, pair.bra_atom, pair.reverse_moments);
    scalar + 0.5 * (forward + reverse)
}

fn bloch_aes_fock_pair_from_moments(aes: &AesPotentials, pair: &AesCphfPair) -> f64 {
    // Ket-referenced CAMM convention (matches the validated Gamma
    // `aes_fock_pair_from_moments`): the forward (ket-referenced) moments project
    // with the ket atom and the reverse (bra-referenced) moments with the bra
    // atom.  Was forward->bra / reverse->ket (consistent with the old
    // bra-assigned CAMM), which disagreed with the corrected Bloch CAMM.
    let scalar = 0.5 * (aes.scalar[pair.bra_atom] + aes.scalar[pair.ket_atom]) * pair.moments[0];
    let forward = aes_pair_moment_projection(aes, pair.ket_atom, pair.moments);
    let reverse = aes_pair_moment_projection(aes, pair.bra_atom, pair.reverse_moments);
    scalar + 0.5 * (forward + reverse)
}

fn aes_pair_moment_projection(aes: &AesPotentials, atom: usize, moments: [f64; 10]) -> f64 {
    let d = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d.x * moments[1]
        + d.y * moments[2]
        + d.z * moments[3]
        + q.xx * moments[4]
        + q.xy * moments[5]
        + q.yy * moments[6]
        + q.xz * moments[7]
        + q.yz * moments[8]
        + q.zz * moments[9]
}

fn complex_symmetric_mo_outer_element(
    left: &KScfBand,
    right: &KScfBand,
    row: usize,
    col: usize,
) -> (f64, f64) {
    let (a_re, a_im) = complex_mo_outer_element(left, right, row, col);
    let (b_re, b_im) = complex_mo_outer_element(right, left, row, col);
    (a_re + b_re, a_im + b_im)
}

fn complex_mo_outer_element(
    left: &KScfBand,
    right: &KScfBand,
    row: usize,
    col: usize,
) -> (f64, f64) {
    (
        left.coeff_re[row] * right.coeff_re[col] + left.coeff_im[row] * right.coeff_im[col],
        left.coeff_re[row] * right.coeff_im[col] - left.coeff_im[row] * right.coeff_re[col],
    )
}

#[derive(Clone, Debug)]
struct BlochCphfProblem<'a> {
    basis: &'a BasisSet,
    shell_scc_kernel: &'a Matrix,
    points: Vec<BlochCphfPoint>,
    diagonal: Vec<f64>,
    transition_shell_charges: Vec<Vec<f64>>,
    labels: Vec<BlochCphfLabel>,
}

#[derive(Clone, Debug)]
struct BlochCphfPoint {
    point: KScfPoint,
}

#[derive(Clone, Copy, Debug)]
struct BlochCphfLabel {
    point: usize,
    occupied: usize,
    virtual_orbital: usize,
}

impl<'a> BlochCphfProblem<'a> {
    fn build(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        if bands.beta.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF Hessian response is currently implemented for closed-shell k-point references only"
                    .to_string(),
            ));
        }
        let mut points = Vec::with_capacity(bands.closed_or_common.len());
        let mut diagonal = Vec::new();
        let mut transitions = Vec::new();
        let mut labels = Vec::new();
        for point in bands.closed_or_common {
            append_bloch_cphf_point(
                basis,
                &mut points,
                &mut diagonal,
                &mut transitions,
                &mut labels,
                point,
            )?;
        }
        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF requires at least one occupied-virtual band pair".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    /// Build a problem holding only the per-k band data (no occ-virt labels,
    /// diagonal gaps or transition charges).  Used by the finite-temperature
    /// (Mermin) Bloch response, which works in the full band-pair space and so
    /// needs neither the occ-virt amplitude structure nor the integer-occupation
    /// guard that [`build`](Self::build) enforces for the strict T=0 path.
    fn build_density_only(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        if bands.beta.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature Bloch CPHF response is implemented for closed-shell k-point references only"
                    .to_string(),
            ));
        }
        let points = bands
            .closed_or_common
            .into_iter()
            .map(|point| BlochCphfPoint { point })
            .collect::<Vec<_>>();
        if points.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature Bloch CPHF response requires at least one k-point".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            diagonal: Vec::new(),
            transition_shell_charges: Vec::new(),
            labels: Vec::new(),
        })
    }

    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn sigma(
        &self,
        aes_kernel: Option<&BlochAesCphfKernel<'_>>,
        amplitudes: &[f64],
    ) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "Bloch CPHF vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let mut out = self
            .diagonal
            .iter()
            .zip(amplitudes.iter())
            .map(|(&gap, &u)| gap * u)
            .collect::<Vec<_>>();
        let coupling = apply_scc_coupling_matrix_from_transition(
            self.shell_scc_kernel,
            &self.transition_shell_charges,
            amplitudes,
        )?;
        for (dst, add) in out.iter_mut().zip(coupling.iter()) {
            *dst += *add;
        }
        if let Some(kernel) = aes_kernel {
            let coupling = kernel.apply(self, amplitudes)?;
            let aes_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_SIGN_FLIP").is_ok() {
                -1.0
            } else if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_HALF").is_ok() {
                0.5
            } else if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_DOUBLE").is_ok() {
                2.0
            } else {
                1.0
            };
            for (dst, add) in out.iter_mut().zip(coupling.iter()) {
                *dst += aes_scale * *add;
            }
        }
        Ok(out)
    }
}

fn append_bloch_cphf_point(
    basis: &BasisSet,
    points: &mut Vec<BlochCphfPoint>,
    diagonal: &mut Vec<f64>,
    transitions: &mut Vec<Vec<f64>>,
    labels: &mut Vec<BlochCphfLabel>,
    point: KScfPoint,
) -> Result<()> {
    let point_index = points.len();
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    for (band_idx, band) in point.bands.iter().enumerate() {
        let integer = band.occupation.abs() <= 1.0e-8 || (band.occupation - 2.0).abs() <= 1.0e-8;
        if !integer {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF Hessian response requires closed-shell integer band occupations; disable electronic temperature"
                    .to_string(),
            ));
        }
        if band.occupation > 1.0e-8 {
            occupied.push(band_idx);
        } else {
            virtuals.push(band_idx);
        }
    }
    for &i in &occupied {
        for &a in &virtuals {
            let gap = point.bands[a].energy - point.bands[i].energy;
            if gap <= 1.0e-12 {
                continue;
            }
            let mut q = bloch_transition_shell_charge(basis, &point, i, a)?;
            let scale = point.kpoint.weight.sqrt();
            for value in &mut q {
                *value *= scale;
            }
            diagonal.push(gap);
            transitions.push(q);
            labels.push(BlochCphfLabel {
                point: point_index,
                occupied: i,
                virtual_orbital: a,
            });
        }
    }
    points.push(BlochCphfPoint { point });
    Ok(())
}

pub(crate) fn solve_bloch_cartesian_cphf_hessian_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    bands: KPointGradientBands,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<BlochCartesianCphfHessianResult> {
    let _profile = crate::profile::scope("cphf.bloch_cartesian.total");
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let problem = BlochCphfProblem::build(basis, shell_scc_kernel, bands)?;
    let aes_kernel = if std::env::var("GFN2_DIAG_NO_BLOCH_AES_KERNEL").is_err() {
        if let Some(aes_options) = derivative_potential.aes_response {
            let _profile = crate::profile::scope("cphf.bloch_cartesian.aes_transition_kernel");
            Some(BlochAesCphfKernel::build(
                system,
                params,
                &problem,
                ao_derivative_options,
                aes_options,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let mut rhs_vectors = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.derivative_rhs");
        bloch_cartesian_cphf_rhs_vectors(
            system,
            params,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
            &problem,
        )?
    };
    if rhs_vectors.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS coordinate count mismatch".to_string(),
        ));
    }
    let derivative_matrices = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.derivative_matrices");
        bloch_cartesian_ao_derivative_matrices(
            system,
            params,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
            &problem,
        )?
    };
    if derivative_matrices.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AO derivative coordinate count mismatch".to_string(),
        ));
    }
    add_bloch_metric_scc_rhs(&mut rhs_vectors, &problem, &derivative_matrices, 1.0)?;
    // Bloch metric-AES RHS is ON by default: the occ-occ metric density's AES
    // potential is a genuine source term in the CPHF equation (the k-point
    // analogue of the metric-SCC RHS above), and with the AES dV RHS term it
    // makes the FD response satisfy the CPHF equation to ~1e-11.  Disable for
    // diagnostics with GFN2_DIAG_NO_BLOCH_METRIC_AES_RHS.
    if let Some(kernel) = aes_kernel.as_ref() {
        if std::env::var("GFN2_DIAG_NO_BLOCH_METRIC_AES_RHS").is_err() {
            add_bloch_metric_aes_rhs(&mut rhs_vectors, &problem, &derivative_matrices, kernel)?;
        }
    }
    let mut solutions = Vec::with_capacity(ndim);
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.solve_columns");
        let mut total_iterations = 0usize;
        let dense_operator = if std::env::var("GFN2_DIAG_BLOCH_CPHF_DENSE_SOLVE").is_ok() {
            Some(build_dense_cphf_operator(problem.len(), |u| {
                problem.sigma(aes_kernel.as_ref(), u)
            })?)
        } else {
            None
        };
        for rhs in &rhs_vectors {
            let solution = if let Some(operator) = dense_operator.as_ref() {
                solve_cphf_dense(operator, rhs)?
            } else {
                // Jacobi-preconditioned CG with the per-k band gaps as the
                // dominant diagonal (mirrors the Gamma path).
                solve_cphf_preconditioned(
                    |u| problem.sigma(aes_kernel.as_ref(), u),
                    rhs,
                    &problem.diagonal,
                    cphf_options.tol,
                    cphf_options.max_iter,
                )?
            };
            total_iterations += solution.iterations;
            converged &= solution.converged;
            max_residual_norm = max_residual_norm.max(solution.residual_norm);
            solutions.push(solution);
        }
        crate::profile::event("cphf.bloch_cartesian_total_iterations", total_iterations);
    }
    let mut ao_responses = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.response_densities");
        let mut out = Vec::with_capacity(ndim);
        for (coord, solution) in solutions.iter().enumerate() {
            let mut response = bloch_response_density(&problem, &solution.amplitudes)?;
            if std::env::var("GFN2_DIAG_BLOCH_RESPONSE_ORBITAL_ONLY").is_err() {
                add_bloch_occupied_metric_response(
                    &mut response,
                    &problem,
                    &derivative_matrices[coord],
                )?;
            }
            out.push(response);
        }
        out
    };
    let orbital_shell_charge_responses = solutions
        .iter()
        .map(|solution| bloch_response_shell_charges(&problem, &solution.amplitudes))
        .collect::<Result<Vec<_>>>()?;
    let full_shell_charge_responses = ao_responses
        .iter()
        .zip(derivative_matrices.iter())
        .map(|(response, derivatives)| {
            bloch_response_shell_charges_from_response(&problem, response, derivatives)
        })
        .collect::<Result<Vec<_>>>()?;
    let metric_shell_charge_responses = full_shell_charge_responses
        .iter()
        .zip(orbital_shell_charge_responses.iter())
        .map(|(full, orbital)| {
            full.iter()
                .zip(orbital.iter())
                .map(|(&f, &o)| f - o)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let shell_charge_responses = full_shell_charge_responses.clone();
    let aes_multipole_responses = if let Some(kernel) = aes_kernel.as_ref() {
        solutions
            .iter()
            .map(|solution| kernel.induced_response_multipoles(&solution.amplitudes))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    // Induced-SCC-potential (charge-response) contribution to the Bloch energy-weighted
    // density, the k-point analogue of the Gamma `response_fock` dW term. Without it the
    // Bloch relaxed Hessian over-disperses the k-dependence.
    for (response, shell_response) in ao_responses.iter_mut().zip(shell_charge_responses.iter()) {
        add_bloch_response_fock_energy_weighted(response, &problem, shell_response)?;
    }
    if let Some(kernel) = aes_kernel.as_ref() {
        if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DW").is_err() {
            let dw_full_dm = std::env::var("GFN2_DIAG_BLOCH_AES_DW_SPLIT_DM").is_err();
            for (coord, response) in ao_responses.iter_mut().enumerate() {
                let multipoles = if std::env::var("GFN2_DIAG_BLOCH_AES_DW_ORBITAL_DM").is_ok() {
                    aes_multipole_responses[coord].clone()
                } else if dw_full_dm {
                    // Uniform full-delta-P multipole response, matching the
                    // assembly AES cross: the FULL response density (orbital +
                    // occ-occ metric) times the moments, plus the explicit
                    // moment-integral derivative.  bloch_metric_aes_multipoles
                    // computes exactly density*moments + explicit, so feeding it
                    // the full ao_response (instead of just the metric piece)
                    // yields the consistent uniform response and avoids the
                    // orbital/metric weight-convention mismatch that over-
                    // disperses the Bloch AES Hessian.
                    bloch_metric_aes_multipoles(
                        system,
                        &problem,
                        &kernel.pairs,
                        coord,
                        &*response,
                        &derivative_matrices[coord],
                    )?
                } else {
                    let mut metric_response = KPointAoResponse {
                        points: problem
                            .points
                            .iter()
                            .map(|point| KPointAoResponsePoint {
                                kpoint: point.point.kpoint,
                                density_re: Matrix::zeros(problem.basis.len(), problem.basis.len()),
                                density_im: Matrix::zeros(problem.basis.len(), problem.basis.len()),
                                spin_density_re: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                spin_density_im: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                energy_weighted_re: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                energy_weighted_im: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                            })
                            .collect(),
                    };
                    add_bloch_occupied_metric_response(
                        &mut metric_response,
                        &problem,
                        &derivative_matrices[coord],
                    )?;
                    let metric = bloch_metric_aes_multipoles(
                        system,
                        &problem,
                        &kernel.pairs,
                        coord,
                        &metric_response,
                        &derivative_matrices[coord],
                    )?;
                    add_multipole_vectors(&aes_multipole_responses[coord], &metric)?
                };
                add_bloch_aes_response_fock_energy_weighted(
                    response,
                    &problem,
                    kernel,
                    &multipoles,
                )?;
            }
        }
    }
    let band_response_hessian =
        assemble_bloch_band_response_hessian(&ao_responses, &derivative_matrices)?;
    let rhs_response_hessian =
        assemble_bloch_hessian_response_from_rhs(&problem, &rhs_vectors, &solutions)?;
    Ok(BlochCartesianCphfHessianResult {
        ao_responses,
        shell_charge_responses,
        orbital_shell_charge_responses,
        metric_shell_charge_responses,
        aes_multipole_responses,
        band_response_hessian,
        rhs_response_hessian,
        converged,
        max_residual_norm,
    })
}

/// Result of the finite-temperature (Mermin) non-Gamma Bloch CPHF Hessian
/// response.  Mirrors the integer [`BlochCartesianCphfHessianResult`] fields that
/// [`crate::hessian::bloch_cphf_response_hessian`] consumes, so the same assembly
/// contracts both the integer and the fractional-occupation responses.
pub(crate) struct BlochFiniteTemperatureCphfResult {
    pub(crate) ao_responses: Vec<KPointAoResponse>,
    pub(crate) shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) aes_multipole_responses: Vec<Vec<AtomicMultipole>>,
    pub(crate) converged: bool,
    pub(crate) max_residual_norm: f64,
}

/// Complex MO transform `(C^dagger M C)` of an AO matrix `M = m_re + i m_im` over
/// the bands at one k-point.  Element-for-element identical to repeated
/// [`bloch_complex_mo_matrix_element`] calls, but evaluates the whole
/// `norb x norb` block in `O(n^3)` instead of `O(n^4)`.
fn bloch_full_mo_transform(
    m_re: &Matrix,
    m_im: &Matrix,
    bands: &[KScfBand],
) -> Result<(Matrix, Matrix)> {
    let norb = bands.len();
    let mut out_re = Matrix::zeros(norb, norb);
    let mut out_im = Matrix::zeros(norb, norb);
    for s in 0..norb {
        let (mc_re, mc_im) =
            bloch_complex_matvec(m_re, m_im, &bands[s].coeff_re, &bands[s].coeff_im)?;
        for (r, band_r) in bands.iter().enumerate() {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            for mu in 0..mc_re.len() {
                // conj(C_r[mu]) * (M C_s)[mu]
                acc_re += band_r.coeff_re[mu] * mc_re[mu] + band_r.coeff_im[mu] * mc_im[mu];
                acc_im += band_r.coeff_re[mu] * mc_im[mu] - band_r.coeff_im[mu] * mc_re[mu];
            }
            out_re[(r, s)] = acc_re;
            out_im[(r, s)] = acc_im;
        }
    }
    Ok((out_re, out_im))
}

/// Per-k induced isotropic-SCC Fock blocks `F(k)[mu,nu] = -0.5 (v_mu + v_nu) S(k)[mu,nu]`
/// for a real shell potential `v` -- the k-point analogue of
/// [`scalar_response_fock_matrix`].
fn bloch_induced_scc_fock_blocks(
    problem: &BlochCphfProblem<'_>,
    shell_potential: &[f64],
) -> Vec<(Matrix, Matrix)> {
    let n = problem.basis.len();
    problem
        .points
        .iter()
        .map(|point| {
            let overlap = &point.point.matrices.overlap;
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for mu in 0..n {
                let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
                for nu in 0..n {
                    let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                    let coeff = -0.5 * (v_mu + v_nu);
                    re[(mu, nu)] = coeff * overlap.re[(mu, nu)];
                    im[(mu, nu)] = coeff * overlap.im[(mu, nu)];
                }
            }
            (re, im)
        })
        .collect()
}

/// Assemble the single-k Mermin AO density (and, if requested, energy-weighted)
/// response from the precomputed MO-basis Fock/overlap responses, the
/// orbital-energy response `eps_x` and the occupation response `focc_x` (which
/// already carries the global chemical-potential shift).  Complex generalisation
/// of [`finite_temperature_response_matrix`] /
/// [`finite_temperature_energy_weighted_response_matrix`]: the difference
/// quotients are real, only `F~_rs`, `S~_rs` and the resulting `D_rs` are complex,
/// and `D` is Hermitian (`D_sr = conj(D_rs)`).
#[allow(clippy::too_many_arguments)]
fn bloch_finite_temperature_density_point(
    point: &KScfPoint,
    f_mo_re: &Matrix,
    f_mo_im: &Matrix,
    s_mo_re: &Matrix,
    s_mo_im: &Matrix,
    eps_x: &[f64],
    focc_x: &[f64],
    kt: f64,
    want_energy_weighted: bool,
) -> Result<KPointAoResponsePoint> {
    let bands = &point.bands;
    let norb = bands.len();
    let n = if norb > 0 { bands[0].coeff_re.len() } else { 0 };
    let mut density_re = Matrix::zeros(n, n);
    let mut density_im = Matrix::zeros(n, n);
    let mut ew_re = Matrix::zeros(n, n);
    let mut ew_im = Matrix::zeros(n, n);
    for r in 0..norb {
        let e_r = bands[r].energy;
        let f_r = bands[r].occupation;
        let s_rr = s_mo_re[(r, r)];
        let d_rr = focc_x[r] - f_r * s_rr;
        add_complex_mo_outer_with_complex_coeff(
            &mut density_re,
            &mut density_im,
            &bands[r],
            &bands[r],
            d_rr,
            0.0,
        )?;
        if want_energy_weighted {
            let g_r = f_r * e_r;
            let g_x_r = focc_x[r] * e_r + f_r * eps_x[r];
            let dw_rr = g_x_r - g_r * s_rr;
            add_complex_mo_outer_with_complex_coeff(
                &mut ew_re, &mut ew_im, &bands[r], &bands[r], dw_rr, 0.0,
            )?;
        }
        for s in (r + 1)..norb {
            let e_s = bands[s].energy;
            let f_s = bands[s].occupation;
            let f_mid = 0.5 * (f_r + f_s);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = fermi_dirac_occupation_derivative(f_mid, kt);
            let f_re = f_mo_re[(r, s)];
            let f_im = f_mo_im[(r, s)];
            let s_re = s_mo_re[(r, s)];
            let s_im = s_mo_im[(r, s)];
            let q_f = weight_difference_quotient(f_r, f_s, e_r, e_s, fprime_mid);
            let q_fe =
                weighted_energy_difference_quotient(f_r, f_s, e_r, e_s, fprime_mid * e_mid + f_mid);
            let d_re = q_f * f_re - q_fe * s_re;
            let d_im = q_f * f_im - q_fe * s_im;
            // D_rs at (r,s); the Hermitian partner D_sr = conj(D_rs) at (s,r).
            add_complex_mo_outer_with_complex_coeff(
                &mut density_re,
                &mut density_im,
                &bands[r],
                &bands[s],
                d_re,
                d_im,
            )?;
            add_complex_mo_outer_with_complex_coeff(
                &mut density_re,
                &mut density_im,
                &bands[s],
                &bands[r],
                d_re,
                -d_im,
            )?;
            if want_energy_weighted {
                let g_r = f_r * e_r;
                let g_s = f_s * e_s;
                let q_g =
                    weight_difference_quotient(g_r, g_s, e_r, e_s, fprime_mid * e_mid + f_mid);
                let q_ge = weighted_energy_difference_quotient(
                    g_r,
                    g_s,
                    e_r,
                    e_s,
                    fprime_mid * e_mid * e_mid + 2.0 * f_mid * e_mid,
                );
                let dw_re = q_g * f_re - q_ge * s_re;
                let dw_im = q_g * f_im - q_ge * s_im;
                add_complex_mo_outer_with_complex_coeff(
                    &mut ew_re, &mut ew_im, &bands[r], &bands[s], dw_re, dw_im,
                )?;
                add_complex_mo_outer_with_complex_coeff(
                    &mut ew_re, &mut ew_im, &bands[s], &bands[r], dw_re, -dw_im,
                )?;
            }
        }
    }
    Ok(KPointAoResponsePoint {
        kpoint: point.kpoint,
        density_re,
        density_im,
        spin_density_re: Matrix::zeros(n, n),
        spin_density_im: Matrix::zeros(n, n),
        energy_weighted_re: ew_re,
        energy_weighted_im: ew_im,
    })
}

/// Build the finite-temperature Mermin AO response across the whole k-mesh for a
/// given per-k complex Fock derivative and overlap derivative.  The
/// chemical-potential response `mu^x` is solved globally over the mesh so that the
/// particle number is conserved (`sum_k w_k sum_p f^x_{kp} = 0`); this is the one
/// piece that couples the otherwise independent k-points.
#[allow(clippy::too_many_arguments)]
fn bloch_finite_temperature_ao_response(
    problem: &BlochCphfProblem<'_>,
    fock_blocks: &[(Matrix, Matrix)],
    overlap_blocks: &[(Matrix, Matrix)],
    focc_deriv: &[Vec<f64>],
    sum_w_focc_deriv: f64,
    kt: f64,
    want_energy_weighted: bool,
) -> Result<KPointAoResponse> {
    let npoints = problem.points.len();
    let mut f_mo = Vec::with_capacity(npoints);
    let mut s_mo = Vec::with_capacity(npoints);
    let mut eps_x = Vec::with_capacity(npoints);
    let mut mu_x_num = 0.0_f64;
    for (k, point) in problem.points.iter().enumerate() {
        let bands = &point.point.bands;
        let (f_re, f_im) = bloch_full_mo_transform(&fock_blocks[k].0, &fock_blocks[k].1, bands)?;
        let (sd_re, sd_im) =
            bloch_full_mo_transform(&overlap_blocks[k].0, &overlap_blocks[k].1, bands)?;
        let w = point.point.kpoint.weight;
        let mut ex = vec![0.0_f64; bands.len()];
        for (p, band) in bands.iter().enumerate() {
            ex[p] = f_re[(p, p)] - band.energy * sd_re[(p, p)];
            mu_x_num += w * focc_deriv[k][p] * ex[p];
        }
        f_mo.push((f_re, f_im));
        s_mo.push((sd_re, sd_im));
        eps_x.push(ex);
    }
    let mu_x = if sum_w_focc_deriv.abs() > 1.0e-300 {
        mu_x_num / sum_w_focc_deriv
    } else {
        0.0
    };
    let mut points = Vec::with_capacity(npoints);
    for (k, point) in problem.points.iter().enumerate() {
        let bands = &point.point.bands;
        let focc_x: Vec<f64> = (0..bands.len())
            .map(|p| focc_deriv[k][p] * (eps_x[k][p] - mu_x))
            .collect();
        points.push(bloch_finite_temperature_density_point(
            &point.point,
            &f_mo[k].0,
            &f_mo[k].1,
            &s_mo[k].0,
            &s_mo[k].1,
            &eps_x[k],
            &focc_x,
            kt,
            want_energy_weighted,
        )?);
    }
    Ok(KPointAoResponse { points })
}

/// Self-consistent finite-temperature (Mermin) non-Gamma Bloch CPHF Hessian
/// response.  The k-point analogue of [`solve_gamma_finite_temperature_cphf_response`]:
/// the per-k complex Mermin density-matrix response is solved with a global
/// chemical-potential shift, and the induced isotropic SCC (+third-order +D4)
/// potential is converged via the small dense `(I - A_q) dq = source` system
/// (geometry-fixed `A_q`, built once).  Returns the per-coordinate per-k AO
/// density and energy-weighted-density responses that
/// [`crate::hessian::bloch_cphf_response_hessian`] contracts -- the same assembly
/// used by the integer-occupation Bloch path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_bloch_finite_temperature_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    bands: KPointGradientBands,
    coordination_numbers: &[f64],
    electronic_temperature: f64,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<BlochFiniteTemperatureCphfResult> {
    let _profile = crate::profile::scope("cphf.bloch_finite_temperature.total");
    let kt = electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
    if !(kt > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature Bloch CPHF requires a positive electronic temperature".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let problem = BlochCphfProblem::build_density_only(basis, shell_scc_kernel, bands)?;
    let npoints = problem.points.len();
    let n = basis.len();
    let nshell = basis.shells.len();
    // Geometry-fixed per-k Fermi-Dirac occupation derivatives and the global
    // particle-number normaliser `sum_k w_k sum_p f'_{kp}`.
    let mut focc_deriv = Vec::with_capacity(npoints);
    let mut sum_w_focc_deriv = 0.0_f64;
    for point in &problem.points {
        let w = point.point.kpoint.weight;
        let mut fd = Vec::with_capacity(point.point.bands.len());
        for band in &point.point.bands {
            let d = fermi_dirac_occupation_derivative(band.occupation, kt);
            sum_w_focc_deriv += w * d;
            fd.push(d);
        }
        focc_deriv.push(fd);
    }
    let derivative_matrices = bloch_cartesian_ao_derivative_matrices(
        system,
        params,
        coordination_numbers,
        ao_derivative_options,
        derivative_potential,
        &problem,
    )?;
    if derivative_matrices.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch finite-temperature AO derivative coordinate count mismatch".to_string(),
        ));
    }
    let zero_overlap_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
        .map(|_| (Matrix::zeros(n, n), Matrix::zeros(n, n)))
        .collect();
    let zero_derivs: Vec<BlochAoDerivativeMatrices> = (0..npoints)
        .map(|_| BlochAoDerivativeMatrices {
            h0_deriv_re: Matrix::zeros(n, n),
            h0_deriv_im: Matrix::zeros(n, n),
            overlap_deriv_re: Matrix::zeros(n, n),
            overlap_deriv_im: Matrix::zeros(n, n),
        })
        .collect();
    // Geometry-fixed isotropic-charge coupling A_q: column j is the weighted
    // Mulliken shell-charge response generated by a unit shell-charge perturbation
    // fed through the SCC kernel and the complex Mermin susceptibility (with the
    // global chemical-potential shift).  Reused for every coordinate.
    let mut coupling = Matrix::zeros(nshell, nshell);
    for j in 0..nshell {
        let mut unit = vec![0.0_f64; nshell];
        unit[j] = 1.0;
        let potential = matrix_vector_product(shell_scc_kernel, &unit)?;
        let fock_blocks = bloch_induced_scc_fock_blocks(&problem, &potential);
        let response = bloch_finite_temperature_ao_response(
            &problem,
            &fock_blocks,
            &zero_overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            false,
        )?;
        let col = bloch_response_shell_charges_from_response(&problem, &response, &zero_derivs)?;
        for s in 0..nshell {
            coupling[(s, j)] = col[s];
        }
    }
    let mut system_matrix = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        for j in 0..nshell {
            system_matrix[(i, j)] = if i == j { 1.0 } else { 0.0 } - coupling[(i, j)];
        }
    }
    let mut ao_responses = Vec::with_capacity(ndim);
    let mut shell_charge_responses = Vec::with_capacity(ndim);
    let mut max_residual_norm = 0.0_f64;
    for col in 0..ndim {
        let explicit_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                (
                    derivative_matrices[col][k].h0_deriv_re.clone(),
                    derivative_matrices[col][k].h0_deriv_im.clone(),
                )
            })
            .collect();
        let overlap_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                (
                    derivative_matrices[col][k].overlap_deriv_re.clone(),
                    derivative_matrices[col][k].overlap_deriv_im.clone(),
                )
            })
            .collect();
        // Bare response (no induced isotropic potential) -> source shell charges.
        let bare = bloch_finite_temperature_ao_response(
            &problem,
            &explicit_blocks,
            &overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            false,
        )?;
        let source =
            bloch_response_shell_charges_from_response(&problem, &bare, &derivative_matrices[col])?;
        let dq = solve_dense_linear_system(&system_matrix, &source)?;
        let check = matrix_vector_product(&system_matrix, &dq)?;
        let resid = check
            .iter()
            .zip(source.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_residual_norm = max_residual_norm.max(resid);
        // Self-consistent total Fock response = explicit + induced isotropic SCC.
        let potential = matrix_vector_product(shell_scc_kernel, &dq)?;
        let induced = bloch_induced_scc_fock_blocks(&problem, &potential);
        let total_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                let mut re = explicit_blocks[k].0.clone();
                let mut im = explicit_blocks[k].1.clone();
                for mu in 0..n {
                    for nu in 0..n {
                        re[(mu, nu)] += induced[k].0[(mu, nu)];
                        im[(mu, nu)] += induced[k].1[(mu, nu)];
                    }
                }
                (re, im)
            })
            .collect();
        let response = bloch_finite_temperature_ao_response(
            &problem,
            &total_blocks,
            &overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            true,
        )?;
        let full_charges = bloch_response_shell_charges_from_response(
            &problem,
            &response,
            &derivative_matrices[col],
        )?;
        ao_responses.push(response);
        shell_charge_responses.push(full_charges);
    }
    crate::profile::event("cphf.bloch_finite_temperature_kpoints", npoints);
    Ok(BlochFiniteTemperatureCphfResult {
        ao_responses,
        shell_charge_responses,
        aes_multipole_responses: Vec::new(),
        converged: max_residual_norm.is_finite()
            && max_residual_norm < cphf_options.tol.max(1.0e-6),
        max_residual_norm,
    })
}

fn assemble_bloch_hessian_response_from_rhs(
    problem: &BlochCphfProblem<'_>,
    rhs_vectors: &[Vec<f64>],
    solutions: &[CphfSolution],
) -> Result<Matrix> {
    let ndim = rhs_vectors.len();
    if solutions.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS/solution coordinate count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        if rhs_vectors[row].len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF RHS vector length mismatch".to_string(),
            ));
        }
        for col in 0..ndim {
            if solutions[col].amplitudes.len() != problem.len() {
                return Err(Gfn2Error::InvalidInput(
                    "Bloch CPHF solution vector length mismatch".to_string(),
                ));
            }
            let mut value = 0.0;
            for (pair_idx, label) in problem.labels.iter().enumerate() {
                let point = &problem.points[label.point].point;
                let occ = point.bands[label.occupied].occupation;
                let virt = point.bands[label.virtual_orbital].occupation;
                let occ_factor = if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_NO_OCCDIFF").is_ok()
                {
                    1.0
                } else {
                    occ - virt
                };
                value +=
                    occ_factor * solutions[col].amplitudes[pair_idx] * rhs_vectors[row][pair_idx];
            }
            let mut scale = if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_HALF").is_ok() {
                -1.0
            } else {
                -2.0
            };
            if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_SIGN_FLIP").is_ok() {
                scale = -scale;
            }
            out[(row, col)] = scale * value;
        }
    }
    symmetrize_real_matrix(&mut out);
    Ok(out)
}

fn bloch_cartesian_cphf_rhs_vectors(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let npairs = problem.len();
    let cutoff = options.cutoff;
    if system.lattice.is_none() || !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS derivatives require a periodic system and a positive integral cutoff"
                .to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, problem.basis, cutoff)?;
    crate::profile::event("cphf.bloch_cartesian_rhs_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.bloch_cartesian_rhs_workers", workers);
    if workers <= 1 {
        let mut rhs = zero_rhs_vectors(ndim, npairs);
        for &task in &tasks {
            accumulate_bloch_cphf_rhs_task(
                &mut rhs,
                system,
                params,
                coordination_numbers,
                options,
                derivative_potential,
                problem,
                task,
            )?;
        }
        return Ok(rhs);
    }

    let chunk_size = (tasks.len() + workers - 1) / workers;
    let partials = thread::scope(|scope| -> Result<Vec<Vec<Vec<f64>>>> {
        let mut handles = Vec::new();
        for chunk in tasks.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<Vec<f64>>> {
                let mut local = zero_rhs_vectors(ndim, npairs);
                for &task in chunk {
                    accumulate_bloch_cphf_rhs_task(
                        &mut local,
                        system,
                        params,
                        coordination_numbers,
                        options,
                        derivative_potential,
                        problem,
                        task,
                    )?;
                }
                Ok(local)
            }));
        }

        let mut partials = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(result) => partials.push(result?),
                Err(_) => {
                    return Err(Gfn2Error::InvalidInput(
                        "Bloch CPHF RHS derivative worker panicked".to_string(),
                    ))
                }
            }
        }
        Ok(partials)
    })?;
    Ok(combine_rhs_partials(ndim, npairs, partials))
}

fn bloch_cartesian_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<Vec<Vec<BlochAoDerivativeMatrices>>> {
    let ndim = 3 * system.atoms.len();
    let n = problem.basis.len();
    let npoints = problem.points.len();
    let cutoff = options.cutoff;
    if system.lattice.is_none() || !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AO derivative matrices require a periodic system and a positive integral cutoff"
                .to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, problem.basis, cutoff)?;
    crate::profile::event("cphf.bloch_cartesian_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.bloch_cartesian_ao_workers", workers);

    let mut out = if workers <= 1 {
        let mut out = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
        for &task in &tasks {
            accumulate_bloch_ao_derivative_task(
                &mut out,
                system,
                params,
                coordination_numbers,
                options,
                derivative_potential,
                problem,
                task,
            )?;
        }
        out
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        let partials = thread::scope(
            |scope| -> Result<Vec<Vec<Vec<BlochAoDerivativeMatrices>>>> {
                let mut handles = Vec::new();
                for chunk in tasks.chunks(chunk_size) {
                    handles.push(scope.spawn(
                        move || -> Result<Vec<Vec<BlochAoDerivativeMatrices>>> {
                            let mut local = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
                            for &task in chunk {
                                accumulate_bloch_ao_derivative_task(
                                    &mut local,
                                    system,
                                    params,
                                    coordination_numbers,
                                    options,
                                    derivative_potential,
                                    problem,
                                    task,
                                )?;
                            }
                            Ok(local)
                        },
                    ));
                }

                let mut partials = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle.join() {
                        Ok(result) => partials.push(result?),
                        Err(_) => {
                            return Err(Gfn2Error::InvalidInput(
                                "Bloch AO derivative matrix worker panicked".to_string(),
                            ))
                        }
                    }
                }
                Ok(partials)
            },
        )?;
        combine_bloch_ao_derivative_partials(ndim, npoints, n, partials)
    };

    for coord in &mut out {
        for matrices in coord {
            hermitize_complex_matrix_pair(
                &mut matrices.overlap_deriv_re,
                &mut matrices.overlap_deriv_im,
            )?;
            hermitize_complex_matrix_pair(&mut matrices.h0_deriv_re, &mut matrices.h0_deriv_im)?;
        }
    }
    Ok(out)
}

fn accumulate_bloch_cphf_rhs_task(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let basis = problem.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let reverse = if derivative_potential.aes_potential.is_some() {
        Some(contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu))
    } else {
        None
    };
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = reverse.as_ref().expect("reverse AES derivatives");
        (
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_bloch_rhs_center_derivative(
        rhs,
        bra_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        problem,
    );
    add_bloch_rhs_center_derivative(
        rhs,
        ket_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        problem,
    );
    add_all_coordinate_bloch_scalar_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    );
    add_all_coordinate_bloch_cn_h0_derivative_rhs(
        rhs,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    )?;
    add_all_coordinate_bloch_aes_potential_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        task.offset,
        moments,
        reverse
            .as_ref()
            .map(|(reverse_moments, _, _)| *reverse_moments)
            .unwrap_or_else(|| {
                let (reverse_moments, _, _) =
                    contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
                reverse_moments
            }),
        bra_atom,
        ket_atom,
        derivative_potential,
        problem,
    );
    Ok(())
}

fn accumulate_bloch_ao_derivative_task(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let basis = problem.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let reverse = if derivative_potential.aes_potential.is_some() {
        Some(contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu))
    } else {
        None
    };
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = reverse.as_ref().expect("reverse AES derivatives");
        (
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_bloch_derivative_center(
        out,
        bra_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        problem,
    );
    add_bloch_derivative_center(
        out,
        ket_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        problem,
    );
    add_all_coordinate_bloch_scalar_derivative_matrices(
        out,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    );
    add_all_coordinate_bloch_cn_h0_derivative_matrices(
        out,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    )?;
    add_all_coordinate_bloch_aes_potential_derivative_matrices(
        out,
        task.mu,
        task.nu,
        task.offset,
        moments,
        reverse
            .as_ref()
            .map(|(reverse_moments, _, _)| *reverse_moments)
            .unwrap_or_else(|| {
                let (reverse_moments, _, _) =
                    contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
                reverse_moments
            }),
        bra_atom,
        ket_atom,
        derivative_potential,
        problem,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_bloch_rhs_center_derivative(
    rhs: &mut [Vec<f64>],
    atom: usize,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    problem: &BlochCphfProblem<'_>,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
            );
            let scale = point.kpoint.weight.sqrt();
            rhs[coord][pair_idx] +=
                scale * mo * (-fock_deriv + point.bands[label.occupied].energy * ds[axis]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_bloch_derivative_center(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    atom: usize,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    problem: &BlochCphfProblem<'_>,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut out[coord][point_idx];
            matrices.overlap_deriv_re[(mu, nu)] += ds[axis] * cp;
            matrices.overlap_deriv_im[(mu, nu)] += ds[axis] * sp;
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

fn add_all_coordinate_bloch_scalar_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let rhs_factor = dscalar * overlap;
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * rhs_factor;
        }
    }
}

fn add_all_coordinate_bloch_scalar_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let fock_deriv = -dscalar * overlap;
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_cn_h0_derivative_rhs(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let basis = problem.basis;
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * (-dh0);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_cn_h0_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let basis = problem.basis;
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += dh0 * cp;
            matrices.h0_deriv_im[(mu, nu)] += dh0 * sp;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_aes_potential_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
    bra_atom: usize,
    ket_atom: usize,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return;
    };
    // AES explicit-potential-derivative (dV/dR on the ground density) is ON by
    // default in the CPHF RHS; disable with GFN2_DIAG_NO_BLOCH_AES_DV[_RHS].
    if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV").is_ok()
        || std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV_RHS").is_ok()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let pair = AesCphfPair {
            mu,
            nu,
            bra_atom,
            ket_atom,
            offset,
            moments,
            reverse_moments,
        };
        let scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DV_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DV_DOUBLE").is_ok() {
            2.0
        } else {
            1.0
        };
        let mut fock_deriv =
            -scale * bloch_aes_fock_pair_from_moments(&aes_derivatives[coord], &pair);
        if std::env::var("GFN2_DIAG_BLOCH_AES_DV_SIGN_FLIP").is_ok() {
            fock_deriv = -fock_deriv;
        }
        if fock_deriv.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * (-fock_deriv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_aes_potential_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
    bra_atom: usize,
    ket_atom: usize,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return;
    };
    // AES explicit-potential-derivative in the CPHF derivative matrices is ON by
    // default; disable with GFN2_DIAG_NO_BLOCH_AES_DV[_MAT].
    if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV").is_ok()
        || std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV_MAT").is_ok()
    {
        return;
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let pair = AesCphfPair {
            mu,
            nu,
            bra_atom,
            ket_atom,
            offset,
            moments,
            reverse_moments,
        };
        let scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DV_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DV_DOUBLE").is_ok() {
            2.0
        } else {
            1.0
        };
        let mut fock_deriv =
            -scale * bloch_aes_fock_pair_from_moments(&aes_derivatives[coord], &pair);
        if std::env::var("GFN2_DIAG_BLOCH_AES_DV_SIGN_FLIP").is_ok() {
            fock_deriv = -fock_deriv;
        }
        if fock_deriv.abs() <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

fn hermitize_complex_matrix_pair(re: &mut Matrix, im: &mut Matrix) -> Result<()> {
    if re.rows() != re.cols() || im.rows() != im.cols() || re.rows() != im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex derivative matrix Hermitian symmetrization shape mismatch".to_string(),
        ));
    }
    let n = re.rows();
    for i in 0..n {
        im[(i, i)] = 0.0;
        for j in (i + 1)..n {
            let r = 0.5 * (re[(i, j)] + re[(j, i)]);
            let z = 0.5 * (im[(i, j)] - im[(j, i)]);
            re[(i, j)] = r;
            re[(j, i)] = r;
            im[(i, j)] = z;
            im[(j, i)] = -z;
        }
    }
    Ok(())
}

fn bloch_response_density(
    problem: &BlochCphfProblem<'_>,
    amplitudes: &[f64],
) -> Result<KPointAoResponse> {
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF response vector length mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut response_points = problem
        .points
        .iter()
        .map(|point| KPointAoResponsePoint {
            kpoint: point.point.kpoint,
            density_re: Matrix::zeros(n, n),
            density_im: Matrix::zeros(n, n),
            spin_density_re: Matrix::zeros(n, n),
            spin_density_im: Matrix::zeros(n, n),
            energy_weighted_re: Matrix::zeros(n, n),
            energy_weighted_im: Matrix::zeros(n, n),
        })
        .collect::<Vec<_>>();
    for (pair_idx, label) in problem.labels.iter().enumerate() {
        let point = &problem.points[label.point].point;
        let target = response_points.get_mut(label.point).ok_or_else(|| {
            Gfn2Error::InvalidInput("Bloch CPHF response point index is out of range".to_string())
        })?;
        let weight_sqrt = point.kpoint.weight.sqrt();
        let coeff = if weight_sqrt > 1.0e-14 {
            amplitudes[pair_idx] / weight_sqrt
        } else {
            amplitudes[pair_idx]
        };
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let occ_diff = occupied.occupation - virtual_orbital.occupation;
        add_complex_symmetric_mo_outer(
            &mut target.density_re,
            &mut target.density_im,
            occupied,
            virtual_orbital,
            occ_diff * coeff,
        )?;
        let weighted_energy = if std::env::var("GFN2_DIAG_BLOCH_RESPONSE_W_AVG_ENERGY").is_ok() {
            0.5 * (occupied.energy + virtual_orbital.energy)
        } else {
            occupied.energy
        };
        add_complex_symmetric_mo_outer(
            &mut target.energy_weighted_re,
            &mut target.energy_weighted_im,
            occupied,
            virtual_orbital,
            occ_diff * coeff * weighted_energy,
        )?;
    }
    Ok(KPointAoResponse {
        points: response_points,
    })
}

fn add_bloch_occupied_metric_response(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<()> {
    if response.points.len() != problem.points.len() || derivatives.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch occupied metric response point count mismatch".to_string(),
        ));
    }
    for ((target, point), matrices) in response
        .points
        .iter_mut()
        .zip(problem.points.iter())
        .zip(derivatives.iter())
    {
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (s1_re, s1_im) = bloch_complex_mo_matrix_element(
                    &matrices.overlap_deriv_re,
                    &matrices.overlap_deriv_im,
                    occupied,
                    right,
                )?;
                let density_re = -occ_scale * s1_re;
                let density_im = occ_scale * s1_im;
                if density_re.abs().max(density_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.density_re,
                        &mut target.density_im,
                        occupied,
                        right,
                        density_re,
                        density_im,
                    )?;
                }
                let (f1_re, f1_im) = bloch_complex_mo_matrix_element(
                    &matrices.h0_deriv_re,
                    &matrices.h0_deriv_im,
                    occupied,
                    right,
                )?;
                let energy_sum = occupied.energy + right.energy;
                let weighted_re = occ_scale * (f1_re - energy_sum * s1_re);
                let weighted_im = -occ_scale * (f1_im - energy_sum * s1_im);
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn add_bloch_metric_scc_rhs(
    rhs_vectors: &mut [Vec<f64>],
    problem: &BlochCphfProblem<'_>,
    derivative_matrices: &[Vec<BlochAoDerivativeMatrices>],
    scale: f64,
) -> Result<()> {
    if scale.abs() <= 1.0e-30 {
        return Ok(());
    }
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-SCC RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    for (rhs, derivatives) in rhs_vectors.iter_mut().zip(derivative_matrices.iter()) {
        if rhs.len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch metric-SCC RHS vector length mismatch".to_string(),
            ));
        }
        let mut metric_response = KPointAoResponse {
            points: problem
                .points
                .iter()
                .map(|point| KPointAoResponsePoint {
                    kpoint: point.point.kpoint,
                    density_re: Matrix::zeros(n, n),
                    density_im: Matrix::zeros(n, n),
                    spin_density_re: Matrix::zeros(n, n),
                    spin_density_im: Matrix::zeros(n, n),
                    energy_weighted_re: Matrix::zeros(n, n),
                    energy_weighted_im: Matrix::zeros(n, n),
                })
                .collect(),
        };
        add_bloch_occupied_metric_response(&mut metric_response, problem, derivatives)?;
        let metric_shell =
            bloch_response_shell_charges_from_response(problem, &metric_response, derivatives)?;
        let shell_potential = matrix_vector_product(problem.shell_scc_kernel, &metric_shell)?;
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for mu in 0..n {
                let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
                for nu in 0..n {
                    let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                    let coeff = -0.5 * (v_mu + v_nu);
                    re[(mu, nu)] = coeff * point.point.matrices.overlap.re[(mu, nu)];
                    im[(mu, nu)] = coeff * point.point.matrices.overlap.im[(mu, nu)];
                }
            }
            fock_by_point.push((re, im));
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let (f_ai, _) = bloch_complex_mo_matrix_element(
                re,
                im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )?;
            rhs[pair_idx] += scale * point.kpoint.weight.sqrt() * (-f_ai);
        }
        crate::profile::event(
            "cphf.bloch_cartesian_metric_scc_rhs_max_abs",
            metric_shell
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max),
        );
    }
    Ok(())
}

fn add_bloch_metric_aes_rhs(
    rhs_vectors: &mut [Vec<f64>],
    problem: &BlochCphfProblem<'_>,
    derivative_matrices: &[Vec<BlochAoDerivativeMatrices>],
    kernel: &BlochAesCphfKernel<'_>,
) -> Result<()> {
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    for (coord, (rhs, derivatives)) in rhs_vectors
        .iter_mut()
        .zip(derivative_matrices.iter())
        .enumerate()
    {
        if rhs.len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch metric-AES RHS vector length mismatch".to_string(),
            ));
        }
        let mut metric_response = KPointAoResponse {
            points: problem
                .points
                .iter()
                .map(|point| KPointAoResponsePoint {
                    kpoint: point.point.kpoint,
                    density_re: Matrix::zeros(n, n),
                    density_im: Matrix::zeros(n, n),
                    spin_density_re: Matrix::zeros(n, n),
                    spin_density_im: Matrix::zeros(n, n),
                    energy_weighted_re: Matrix::zeros(n, n),
                    energy_weighted_im: Matrix::zeros(n, n),
                })
                .collect(),
        };
        add_bloch_occupied_metric_response(&mut metric_response, problem, derivatives)?;
        let multipoles = if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_RHS_DENSITY_DM").is_ok() {
            bloch_aes_multipoles_from_response(kernel.system, &kernel.pairs, &metric_response)?
        } else {
            bloch_metric_aes_multipoles(
                kernel.system,
                problem,
                &kernel.pairs,
                coord,
                &metric_response,
                derivatives,
            )?
        };
        let charged_cell =
            aes_response_charged_cell(kernel.system, kernel.options.charged_cell, &multipoles);
        let potential = ewald_aes_potentials(
            kernel.system,
            kernel.params,
            &multipoles,
            kernel.options.ewald,
            charged_cell,
            kernel.options.damping_cutoff,
        )?;
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for pair in &kernel.pairs {
                let value = -bloch_aes_fock_pair_from_moments(&potential, pair);
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                re[(pair.mu, pair.nu)] += value * phase.cos();
                im[(pair.mu, pair.nu)] += value * phase.sin();
            }
            hermitize_complex_matrix_pair(&mut re, &mut im)?;
            fock_by_point.push((re, im));
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let (value_re, _) = bloch_complex_mo_matrix_element(
                re,
                im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )?;
            rhs[pair_idx] += point.kpoint.weight.sqrt() * (-value_re);
        }
    }
    Ok(())
}

fn bloch_aes_multipoles_from_response(
    system: &PeriodicSystem,
    pairs: &[AesCphfPair],
    response: &KPointAoResponse,
) -> Result<Vec<AtomicMultipole>> {
    let mut out = zero_multipoles(system.atoms.len());
    // Ket-referenced CAMM moments assign to the ket atom by default (matches the
    // Gamma response CAMM); opt out to bra via GFN2_DIAG_BLOCH_AES_BRA_CENTER.
    let use_bra_center = std::env::var("GFN2_DIAG_BLOCH_AES_BRA_CENTER").is_ok();
    for pair in pairs {
        let rho = response
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        let atom = if use_bra_center {
            pair.bra_atom
        } else {
            pair.ket_atom
        };
        accumulate_pair_multipoles_on_atom(&mut out, atom, pair, rho)?;
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

fn bloch_metric_aes_multipoles(
    system: &PeriodicSystem,
    problem: &BlochCphfProblem<'_>,
    pairs: &[AesCphfPair],
    coord: usize,
    metric_response: &KPointAoResponse,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<Vec<AtomicMultipole>> {
    if metric_response.points.len() != problem.points.len()
        || derivatives.len() != problem.points.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES response point count mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let moved_atom = coord / 3;
    let axis = coord % 3;
    if moved_atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES coordinate out of range".to_string(),
        ));
    }
    let mut out = zero_multipoles(nat);
    // Ket-referenced CAMM moments assign to the ket atom by default, matching the
    // validated Gamma `gamma_metric_aes_multipoles` (both the response-density and
    // the explicit moment-derivative terms accumulate on `pair.ket_atom`).  Opt out
    // to the legacy bra center via GFN2_DIAG_BLOCH_AES_BRA_CENTER.
    let use_bra_center = std::env::var("GFN2_DIAG_BLOCH_AES_BRA_CENTER").is_ok();
    let metric_density_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY").is_ok() {
        0.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_HALF").is_ok() {
        0.5
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_FLIP").is_ok() {
        -1.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_DOUBLE").is_ok() {
        2.0
    } else {
        1.0
    };
    let explicit_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT").is_ok() {
        0.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_HALF").is_ok() {
        0.5
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_FLIP").is_ok() {
        -1.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_DOUBLE").is_ok() {
        2.0
    } else {
        1.0
    };
    for pair in pairs {
        let rho_metric = metric_response
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        let atom = if use_bra_center {
            pair.bra_atom
        } else {
            pair.ket_atom
        };
        accumulate_pair_multipoles_on_atom(
            &mut out,
            atom,
            pair,
            metric_density_scale * rho_metric,
        )?;

        if moved_atom != pair.bra_atom && moved_atom != pair.ket_atom {
            continue;
        }
        let ao_mu = &problem.basis.aos[pair.mu];
        let ao_nu = &problem.basis.aos[pair.nu];
        let rmu = system.atoms[pair.bra_atom].position;
        let rnu = system.atoms[pair.ket_atom].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let rho_ground = problem_ground_pair_density(problem, pair)?;
        if rho_ground.abs() <= 1.0e-30 {
            continue;
        }
        let mut moments = [0.0_f64; 10];
        if moved_atom == pair.bra_atom {
            for idx in 0..10 {
                moments[idx] += component(d_bra[idx], axis);
            }
        }
        if moved_atom == pair.ket_atom {
            for idx in 0..10 {
                moments[idx] += component(d_ket[idx], axis);
            }
        }
        accumulate_moments_on_atom(&mut out, atom, explicit_scale * rho_ground, &moments)?;
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

fn problem_ground_pair_density(problem: &BlochCphfProblem<'_>, pair: &AesCphfPair) -> Result<f64> {
    let mut density = 0.0_f64;
    for point in &problem.points {
        let phase = bloch_phase(point.point.kpoint, pair.offset);
        let cp = phase.cos();
        let sp = phase.sin();
        for band in &point.point.bands {
            let wocc = point.point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            let re = band.coeff_re[pair.mu] * band.coeff_re[pair.nu]
                + band.coeff_im[pair.mu] * band.coeff_im[pair.nu];
            let im = band.coeff_re[pair.mu] * band.coeff_im[pair.nu]
                - band.coeff_im[pair.mu] * band.coeff_re[pair.nu];
            density += wocc * (re * cp - im * sp);
        }
    }
    Ok(density)
}

/// k-point analogue of the Gamma `response_fock` energy-weighted term: the induced
/// SCC potential from the (neutral) response shell charges shifts the occupied
/// orbital energies, contributing to dW. Mirrors the Gamma path that builds
/// `scalar_response_fock_matrix * 0.5` and feeds it to
/// `add_occupied_metric_energy_weighted_response` with a zero overlap derivative.
/// Bloch AO responses are already spin-summed closed-shell derivatives, so the
/// induced SCC potential enters the energy-weighted response with the full
/// closed-shell coefficient.
fn add_bloch_response_fock_energy_weighted(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    shell_response: &[f64],
) -> Result<()> {
    if response.points.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch response-Fock energy-weighted point count mismatch".to_string(),
        ));
    }
    let shell_potential = matrix_vector_product(problem.shell_scc_kernel, shell_response)?;
    let n = problem.basis.len();
    for (target, point) in response.points.iter_mut().zip(problem.points.iter()) {
        let overlap = &point.point.matrices.overlap;
        // V(k)[mu,nu] = -0.5 (v_mu + v_nu) S(k)[mu,nu].
        let mut rf_re = Matrix::zeros(n, n);
        let mut rf_im = Matrix::zeros(n, n);
        for mu in 0..n {
            let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
            for nu in 0..n {
                let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                let coeff = -0.5 * (v_mu + v_nu);
                rf_re[(mu, nu)] = coeff * overlap.re[(mu, nu)];
                rf_im[(mu, nu)] = coeff * overlap.im[(mu, nu)];
            }
        }
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (f1_re, f1_im) =
                    bloch_complex_mo_matrix_element(&rf_re, &rf_im, occupied, right)?;
                let weighted_re = occ_scale * f1_re;
                let weighted_im = -occ_scale * f1_im;
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn add_bloch_aes_response_fock_energy_weighted(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    kernel: &BlochAesCphfKernel<'_>,
    multipoles: &[AtomicMultipole],
) -> Result<()> {
    if response.points.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AES response-Fock point count mismatch".to_string(),
        ));
    }
    let charged_cell =
        aes_response_charged_cell(kernel.system, kernel.options.charged_cell, multipoles);
    let potential = ewald_aes_potentials(
        kernel.system,
        kernel.params,
        multipoles,
        kernel.options.ewald,
        charged_cell,
        kernel.options.damping_cutoff,
    )?;
    let n = problem.basis.len();
    for (target, point) in response.points.iter_mut().zip(problem.points.iter()) {
        let mut rf_re = Matrix::zeros(n, n);
        let mut rf_im = Matrix::zeros(n, n);
        let aes_response_fock_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DW_SIGN_FLIP").is_ok() {
            1.0
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_PLUS_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_MINUS_HALF").is_ok() {
            -0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_DOUBLE").is_ok() {
            -2.0
        } else {
            -1.0
        };
        for pair in &kernel.pairs {
            let value =
                aes_response_fock_scale * bloch_aes_fock_pair_from_moments(&potential, pair);
            if value.abs() <= 1.0e-30 {
                continue;
            }
            let phase = bloch_phase(point.point.kpoint, pair.offset);
            rf_re[(pair.mu, pair.nu)] += value * phase.cos();
            rf_im[(pair.mu, pair.nu)] += value * phase.sin();
        }
        hermitize_complex_matrix_pair(&mut rf_re, &mut rf_im)?;
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (f1_re, f1_im) =
                    bloch_complex_mo_matrix_element(&rf_re, &rf_im, occupied, right)?;
                let weighted_re = occ_scale * f1_re;
                let weighted_im = -occ_scale * f1_im;
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn assemble_bloch_band_response_hessian(
    responses: &[KPointAoResponse],
    derivatives: &[Vec<BlochAoDerivativeMatrices>],
) -> Result<Matrix> {
    let ndim = derivatives.len();
    if responses.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch band response Hessian column count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        for col in 0..ndim {
            if responses[col].points.len() != derivatives[row].len() {
                return Err(Gfn2Error::InvalidInput(
                    "Bloch band response Hessian k-point count mismatch".to_string(),
                ));
            }
            let mut value = 0.0_f64;
            for (response, deriv) in responses[col].points.iter().zip(derivatives[row].iter()) {
                let density = complex_trace_product(
                    &response.density_re,
                    &response.density_im,
                    &deriv.h0_deriv_re,
                    &deriv.h0_deriv_im,
                )?;
                let weighted = complex_trace_product(
                    &response.energy_weighted_re,
                    &response.energy_weighted_im,
                    &deriv.overlap_deriv_re,
                    &deriv.overlap_deriv_im,
                )?;
                value += response.kpoint.weight * (density - weighted);
            }
            out[(row, col)] = value;
        }
    }
    symmetrize_real_matrix(&mut out);
    Ok(out)
}

fn complex_trace_product(
    a_re: &Matrix,
    a_im: &Matrix,
    b_re: &Matrix,
    b_im: &Matrix,
) -> Result<f64> {
    if a_re.rows() != a_im.rows()
        || a_re.cols() != a_im.cols()
        || b_re.rows() != b_im.rows()
        || b_re.cols() != b_im.cols()
        || a_re.rows() != b_re.cols()
        || a_re.cols() != b_re.rows()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex trace-product matrix shape mismatch".to_string(),
        ));
    }
    let mut value = 0.0_f64;
    for i in 0..a_re.rows() {
        for j in 0..a_re.cols() {
            value += a_re[(i, j)] * b_re[(j, i)] - a_im[(i, j)] * b_im[(j, i)];
        }
    }
    Ok(value)
}

fn bloch_response_shell_charges(
    problem: &BlochCphfProblem<'_>,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF response charge vector length mismatch".to_string(),
        ));
    }
    let nshell = problem.basis.shells.len();
    let mut out = vec![0.0_f64; nshell];
    for ((transition, &amp), label) in problem
        .transition_shell_charges
        .iter()
        .zip(amplitudes.iter())
        .zip(problem.labels.iter())
    {
        if transition.len() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF transition charge shell dimension mismatch".to_string(),
            ));
        }
        let point = &problem.points[label.point].point;
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let occ_diff = occupied.occupation - virtual_orbital.occupation;
        for shell in 0..nshell {
            out[shell] += occ_diff * amp * transition[shell];
        }
    }
    Ok(out)
}

fn bloch_response_shell_charges_from_response(
    problem: &BlochCphfProblem<'_>,
    response: &KPointAoResponse,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<Vec<f64>> {
    if response.points.len() != problem.points.len() || derivatives.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch response shell-charge k-point count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut out = vec![0.0_f64; problem.basis.shells.len()];
    for ((point, response_point), deriv) in problem
        .points
        .iter()
        .zip(response.points.iter())
        .zip(derivatives.iter())
    {
        if response_point.density_re.rows() != n
            || response_point.density_re.cols() != n
            || response_point.density_im.rows() != n
            || response_point.density_im.cols() != n
            || deriv.overlap_deriv_re.rows() != n
            || deriv.overlap_deriv_re.cols() != n
            || deriv.overlap_deriv_im.rows() != n
            || deriv.overlap_deriv_im.cols() != n
        {
            return Err(Gfn2Error::InvalidInput(
                "Bloch response shell-charge matrix shape mismatch".to_string(),
            ));
        }
        let mut ground_re = Matrix::zeros(n, n);
        let mut ground_im = Matrix::zeros(n, n);
        for band in &point.point.bands {
            if band.occupation.abs() <= 1.0e-14 {
                continue;
            }
            add_complex_mo_outer(&mut ground_re, &mut ground_im, band, band, band.occupation)?;
        }
        let weight = point.point.kpoint.weight;
        for mu in 0..n {
            let mut population = 0.0_f64;
            for nu in 0..n {
                population += complex_same_index_product(
                    response_point.density_re[(mu, nu)],
                    response_point.density_im[(mu, nu)],
                    point.point.matrices.overlap.re[(mu, nu)],
                    point.point.matrices.overlap.im[(mu, nu)],
                );
                population += complex_same_index_product(
                    ground_re[(mu, nu)],
                    ground_im[(mu, nu)],
                    deriv.overlap_deriv_re[(mu, nu)],
                    deriv.overlap_deriv_im[(mu, nu)],
                );
            }
            out[problem.basis.aos[mu].shell_index] -= weight * population;
        }
    }
    Ok(out)
}

#[inline]
fn complex_same_index_product(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> f64 {
    a_re * b_re - a_im * b_im
}

fn add_complex_symmetric_mo_outer(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff: f64,
) -> Result<()> {
    add_complex_mo_outer(re, im, left, right, coeff)?;
    add_complex_mo_outer(re, im, right, left, coeff)
}

fn add_complex_mo_outer(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff: f64,
) -> Result<()> {
    let n = left.coeff_re.len();
    if left.coeff_im.len() != n
        || right.coeff_re.len() != n
        || right.coeff_im.len() != n
        || re.rows() != n
        || re.cols() != n
        || im.rows() != n
        || im.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF complex MO outer-product shape mismatch".to_string(),
        ));
    }
    for mu in 0..n {
        for nu in 0..n {
            re[(mu, nu)] += coeff
                * (left.coeff_re[mu] * right.coeff_re[nu] + left.coeff_im[mu] * right.coeff_im[nu]);
            im[(mu, nu)] += coeff
                * (left.coeff_re[mu] * right.coeff_im[nu] - left.coeff_im[mu] * right.coeff_re[nu]);
        }
    }
    Ok(())
}

fn add_complex_mo_outer_with_complex_coeff(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff_re: f64,
    coeff_im: f64,
) -> Result<()> {
    let n = left.coeff_re.len();
    if left.coeff_im.len() != n
        || right.coeff_re.len() != n
        || right.coeff_im.len() != n
        || re.rows() != n
        || re.cols() != n
        || im.rows() != n
        || im.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF complex-coefficient MO outer-product shape mismatch".to_string(),
        ));
    }
    for mu in 0..n {
        for nu in 0..n {
            let outer_re =
                left.coeff_re[mu] * right.coeff_re[nu] + left.coeff_im[mu] * right.coeff_im[nu];
            let outer_im =
                left.coeff_re[mu] * right.coeff_im[nu] - left.coeff_im[mu] * right.coeff_re[nu];
            re[(mu, nu)] += coeff_re * outer_re - coeff_im * outer_im;
            im[(mu, nu)] += coeff_re * outer_im + coeff_im * outer_re;
        }
    }
    Ok(())
}

fn bloch_transition_shell_charge(
    basis: &BasisSet,
    point: &KScfPoint,
    occupied: usize,
    virtual_orbital: usize,
) -> Result<Vec<f64>> {
    let occ = &point.bands[occupied];
    let virt = &point.bands[virtual_orbital];
    let (s_virt_re, s_virt_im) = bloch_complex_matvec(
        &point.matrices.overlap.re,
        &point.matrices.overlap.im,
        &virt.coeff_re,
        &virt.coeff_im,
    )?;
    let (s_occ_re, s_occ_im) = bloch_complex_matvec(
        &point.matrices.overlap.re,
        &point.matrices.overlap.im,
        &occ.coeff_re,
        &occ.coeff_im,
    )?;
    let mut q = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            q[shell_idx] -= virt.coeff_re[mu] * s_occ_re[mu]
                + virt.coeff_im[mu] * s_occ_im[mu]
                + occ.coeff_re[mu] * s_virt_re[mu]
                + occ.coeff_im[mu] * s_virt_im[mu];
        }
    }
    Ok(q)
}

fn bloch_complex_matvec(
    re: &Matrix,
    im: &Matrix,
    x_re: &[f64],
    x_im: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if x_re.len() != x_im.len()
        || re.rows() != x_re.len()
        || re.cols() != x_re.len()
        || im.rows() != x_re.len()
        || im.cols() != x_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch complex matrix-vector shape mismatch".to_string(),
        ));
    }
    let re_re = matrix_vector_product(re, x_re)?;
    let im_im = matrix_vector_product(im, x_im)?;
    let re_im = matrix_vector_product(re, x_im)?;
    let im_re = matrix_vector_product(im, x_re)?;
    let mut out_re = Vec::with_capacity(x_re.len());
    let mut out_im = Vec::with_capacity(x_re.len());
    for idx in 0..x_re.len() {
        out_re.push(re_re[idx] - im_im[idx]);
        out_im.push(re_im[idx] + im_re[idx]);
    }
    Ok((out_re, out_im))
}

fn bloch_complex_mo_matrix_element(
    re: &Matrix,
    im: &Matrix,
    left: &KScfBand,
    right: &KScfBand,
) -> Result<(f64, f64)> {
    if left.coeff_re.len() != left.coeff_im.len()
        || right.coeff_re.len() != left.coeff_re.len()
        || right.coeff_im.len() != left.coeff_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch complex MO matrix element coefficient shape mismatch".to_string(),
        ));
    }
    let (mx_re, mx_im) = bloch_complex_matvec(re, im, &right.coeff_re, &right.coeff_im)?;
    let mut out_re = 0.0;
    let mut out_im = 0.0;
    for idx in 0..left.coeff_re.len() {
        out_re += left.coeff_re[idx] * mx_re[idx] + left.coeff_im[idx] * mx_im[idx];
        out_im += left.coeff_re[idx] * mx_im[idx] - left.coeff_im[idx] * mx_re[idx];
    }
    Ok((out_re, out_im))
}

fn bloch_sym_mo_pair_factor(
    left: &KScfBand,
    right: &KScfBand,
    mu: usize,
    nu: usize,
    cp: f64,
    sp: f64,
) -> f64 {
    0.5 * (conj_left_phase_right_re(
        left.coeff_re[mu],
        left.coeff_im[mu],
        right.coeff_re[nu],
        right.coeff_im[nu],
        cp,
        sp,
    ) + conj_left_phase_right_re(
        left.coeff_re[nu],
        left.coeff_im[nu],
        right.coeff_re[mu],
        right.coeff_im[mu],
        cp,
        -sp,
    ))
}

#[inline]
fn conj_left_phase_right_re(
    left_re: f64,
    left_im: f64,
    right_re: f64,
    right_im: f64,
    cp: f64,
    sp: f64,
) -> f64 {
    let phased_re = cp * right_re - sp * right_im;
    let phased_im = cp * right_im + sp * right_re;
    left_re * phased_re + left_im * phased_im
}

#[inline]
fn bloch_phase(kpoint: KPoint, offset: ImageOffset) -> f64 {
    2.0 * std::f64::consts::PI
        * (kpoint.fractional[0] * offset.n[0] as f64
            + kpoint.fractional[1] * offset.n[1] as f64
            + kpoint.fractional[2] * offset.n[2] as f64)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ComplexAmplitude {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Debug)]
pub struct BlochCphfResult {
    pub u_ia_k: Vec<Vec<ComplexAmplitude>>,
    pub density_response_ksum: Matrix,
    pub converged: bool,
    pub n_iter: usize,
}

pub fn solve_cphf_kpoints(
    _options: CphfOptions,
    kpoints: &[KPoint],
    kpoint_solutions: &[KPointSolution],
    _shell_scc_kernel: &Matrix,
    basis: &BasisSet,
) -> Result<BlochCphfResult> {
    if kpoints.len() != kpoint_solutions.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF k-point and solution counts differ".to_string(),
        ));
    }
    Err(Gfn2Error::InvalidInput(format!(
        "Bloch CPHF response is not assembled yet for {} k-points and {} basis functions",
        kpoints.len(),
        basis.len()
    )))
}

fn ao_indices_by_atom(natoms: usize, basis: &BasisSet) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); natoms];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= natoms {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but system has {natoms} atoms",
                ao.atom_index
            )));
        }
        out[ao.atom_index].push(idx);
    }
    Ok(out)
}

fn h0_prefactor_and_derivatives(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    cn: &[f64],
) -> Result<(f64, Vec3, Vec3)> {
    if mu == nu && offset == ImageOffset::origin() {
        return Ok((basis.aos[mu].hdiag_ha, Vec3::zero(), Vec3::zero()));
    }
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
    let k = h0_scaling(
        params,
        si.z,
        sj.z,
        si.angular,
        sj.angular,
        si.is_valence,
        sj.is_valence,
    )?;
    let hii = ao_hdiag_with_cn(&basis.aos[mu], cn);
    let hjj = ao_hdiag_with_cn(&basis.aos[nu], cn);
    let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
    let (poly, dpoly_bra, dpoly_ket) = shell_poly_factor_derivative(
        system,
        si.atom_index,
        sj.atom_index,
        si.z,
        sj.z,
        si.poly_raw,
        sj.poly_raw,
        offset,
    )?;
    let base = 0.5 * k * (hii + hjj) * zeta_scale;
    Ok((base * poly, dpoly_bra * base, dpoly_ket * base))
}

fn h0_cn_derivative_coefficients(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
) -> Result<(f64, f64)> {
    if mu == nu && offset == ImageOffset::origin() {
        return Ok((cn_hdiag_derivative(basis.aos[mu].kcn_raw), 0.0));
    }
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
    let k = h0_scaling(
        params,
        si.z,
        sj.z,
        si.angular,
        sj.angular,
        si.is_valence,
        sj.is_valence,
    )?;
    let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
    let (poly, _, _) = shell_poly_factor_derivative(
        system,
        si.atom_index,
        sj.atom_index,
        si.z,
        sj.z,
        si.poly_raw,
        sj.poly_raw,
        offset,
    )?;
    let prefactor = 0.5 * k * zeta_scale * poly;
    Ok((
        prefactor * cn_hdiag_derivative(basis.aos[mu].kcn_raw),
        prefactor * cn_hdiag_derivative(basis.aos[nu].kcn_raw),
    ))
}

fn cn_hdiag_derivative(kcn_raw: Option<f64>) -> f64 {
    -0.1 * kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE
}

fn ao_hdiag_with_cn(ao: &AOBasisFunction, cn: &[f64]) -> f64 {
    let c = cn.get(ao.atom_index).copied().unwrap_or(0.0);
    let kcn_ev = 0.1 * ao.kcn_raw.unwrap_or(0.0);
    ao.hdiag_ha - kcn_ev * c * EV_TO_HARTREE
}

fn h0_scaling(
    params: &Gfn2Parameters,
    za: u8,
    zb: u8,
    la: AngularMomentum,
    lb: AngularMomentum,
    val_a: bool,
    val_b: bool,
) -> Result<f64> {
    let kdiff = params.required_global("kdiff")?;
    Ok(match (val_a, val_b) {
        (true, true) => {
            let base = valence_k_scale(params, la, lb)?;
            let den = (pauling_en(za)? - pauling_en(zb)?).powi(2);
            let en_scale = 0.01 * params.required_global("enscale")?;
            let en_scale4 = params.global("enscale4", 0.0);
            base * (1.0 + en_scale * den * (1.0 + en_scale4 * den)) * params.pair_scaling(za, zb)
        }
        (false, false) => kdiff,
        (false, true) => 0.5 * (valence_k_scale(params, lb, lb)? + kdiff),
        (true, false) => 0.5 * (valence_k_scale(params, la, la)? + kdiff),
    })
}

fn valence_k_scale(
    params: &Gfn2Parameters,
    la: AngularMomentum,
    lb: AngularMomentum,
) -> Result<f64> {
    use AngularMomentum::*;
    match (la, lb) {
        (S, S) => params.required_global("ks"),
        (P, P) => params.required_global("kp"),
        (D, D) | (F, F) | (G, G) => params.required_global("kd"),
        (S, D) | (D, S) => params.required_global("ksd"),
        (P, D) | (D, P) => params.required_global("kpd"),
        _ => Ok(0.5 * (angular_k(params, la)? + angular_k(params, lb)?)),
    }
}

fn angular_k(params: &Gfn2Parameters, l: AngularMomentum) -> Result<f64> {
    match l {
        AngularMomentum::S => params.required_global("ks"),
        AngularMomentum::P => params.required_global("kp"),
        AngularMomentum::D | AngularMomentum::F | AngularMomentum::G => {
            params.required_global("kd")
        }
    }
}

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

fn shell_poly_factor_derivative(
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
    offset: ImageOffset,
) -> Result<(f64, Vec3, Vec3)> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    let translation = system
        .lattice
        .as_ref()
        .map(|lat| lat.translation(offset))
        .unwrap_or_else(Vec3::zero);
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    let rr = atomic_radius_bohr(zi)? + atomic_radius_bohr(zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    let fi = 1.0 + 0.01 * ipoly * scaled;
    let fj = 1.0 + 0.01 * jpoly * scaled;
    let poly = fi * fj;
    let dscaled_dr = 0.5 / (rr * scaled.max(1.0e-16));
    let dpoly_dr = (0.01 * ipoly * fj + 0.01 * jpoly * fi) * dscaled_dr;
    let u = dr / r;
    Ok((poly, u * (-dpoly_dr), u * dpoly_dr))
}

fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => unreachable!(),
    }
}

fn symmetrize_real_matrix(matrix: &mut Matrix) {
    let n = matrix.rows().min(matrix.cols());
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = avg;
            matrix[(j, i)] = avg;
        }
    }
}

fn mo_matrix_element(mos: &Matrix, operator: &Matrix, left: usize, right: usize) -> f64 {
    let n = mos.rows();
    let mut value = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            value += mos[(mu, left)] * operator[(mu, nu)] * mos[(nu, right)];
        }
    }
    value
}

fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
    let mut value = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            value += a[(i, j)] * b[(j, i)];
        }
    }
    value
}

fn project_out(vector: &mut [f64], unit_null: &[f64]) {
    let overlap = dot(vector, unit_null);
    for (value, &null_value) in vector.iter_mut().zip(unit_null.iter()) {
        *value -= overlap * null_value;
    }
}

fn validate_square_like(mos: &Matrix, matrix: &Matrix, name: &str) -> Result<()> {
    if matrix.rows() != mos.rows() || matrix.cols() != mos.rows() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{name} must be square in the AO dimension"
        )));
    }
    Ok(())
}

fn validate_same_shape(a: &Matrix, b: &Matrix, a_name: &str, b_name: &str) -> Result<()> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{a_name} and {b_name} shape mismatch"
        )));
    }
    Ok(())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{
        precompute_ao_image_integral_pairs, reconstruct_kpoint_gradient_bands,
        response_shell_scc_kernel_matrix, run_electronic_core, ElectronicOptions,
    };
    use crate::integrals::IntegralOptions;
    use crate::lattice::Lattice;
    use crate::linalg::lowdin_solve_generalized;
    use crate::math::Mat3;
    use crate::model::Gfn2PbcModel;
    use crate::native_gradient::native_ao_scalar_potentials;
    use crate::system::Atom;
    use crate::Quadrupole;
    use std::path::PathBuf;

    #[test]
    fn cphf_cg_solves_diagonal_problem() {
        let rhs = vec![2.0, -3.0, 4.0];
        let diag = [2.0, 3.0, 4.0];
        let sol = solve_cphf(
            |x| Ok(x.iter().zip(diag.iter()).map(|(&v, &d)| d * v).collect()),
            &rhs,
            1.0e-12,
            16,
        )
        .unwrap();
        assert!(sol.converged);
        assert!((sol.amplitudes[0] - 1.0).abs() < 1.0e-12);
        assert!((sol.amplitudes[1] + 1.0).abs() < 1.0e-12);
        assert!((sol.amplitudes[2] - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn deflated_cphf_projects_null_component() {
        let rhs = vec![3.0, 4.0];
        let null = vec![1.0, 0.0];
        let sol = solve_cphf_with_deflation(
            |x| Ok(x.to_vec()),
            &rhs,
            &null,
            CphfOptions {
                tol: 1.0e-12,
                max_iter: 8,
            },
        )
        .unwrap();
        assert!(sol.converged);
        assert!(sol.amplitudes[0].abs() < 1.0e-12);
        assert!((sol.amplitudes[1] - 4.0).abs() < 1.0e-12);
    }

    #[test]
    fn hessian_response_from_rhs_uses_spin_factor_once() {
        let space = CphfSpace::from_occupations(&[2.0, 0.0]).unwrap();
        let rhs = vec![vec![0.25], vec![0.50]];
        let solutions = vec![
            CphfSolution {
                amplitudes: vec![2.0],
                iterations: 1,
                residual_norm: 0.0,
                converged: true,
            },
            CphfSolution {
                amplitudes: vec![-1.0],
                iterations: 1,
                residual_norm: 0.0,
                converged: true,
            },
        ];
        let h = assemble_hessian_response_from_rhs(&rhs, &solutions, &space, &[2.0, 0.0]).unwrap();
        assert!((h[(0, 0)] + 2.0).abs() < 1.0e-12);
        assert!((h[(0, 1)] + 1.5).abs() < 1.0e-12);
        assert!((h[(1, 0)] + 1.5).abs() < 1.0e-12);
        assert!((h[(1, 1)] - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn density_response_path_matches_rhs_contraction_sign() {
        let mos = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let occupations = [2.0, 0.0];
        let orbital_energies = [-0.7, 0.2];
        let amplitudes = [0.4];
        let h0_deriv = Matrix::from_vec(2, 2, vec![0.0, 1.2, 1.2, 0.0]).unwrap();
        let overlap_deriv = Matrix::from_vec(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap();

        let density = response_density(&mos, &occupations, &amplitudes).unwrap();
        let weighted =
            response_energy_weighted_density(&mos, &occupations, &orbital_energies, &amplitudes)
                .unwrap();
        let from_density =
            assemble_hessian_pulay_response(&density, &h0_deriv, &overlap_deriv, &weighted)
                .unwrap();
        let rhs = cphf_rhs_vector(
            &BasisSet {
                shells: Vec::new(),
                aos: Vec::new(),
                reference_electrons: Vec::new(),
                total_reference_electrons: 0.0,
            },
            &mos,
            &occupations,
            &h0_deriv,
            &overlap_deriv,
            &orbital_energies,
        )
        .unwrap();

        assert!((from_density + 4.0 * amplitudes[0] * rhs[0]).abs() < 1.0e-12);
    }

    #[test]
    fn precomputed_scc_coupling_has_no_extra_closed_shell_factor() {
        let kernel = Matrix::from_vec(1, 1, vec![3.0]).unwrap();
        let transition = vec![vec![0.5]];
        let out = apply_scc_coupling_matrix_from_transition(&kernel, &transition, &[2.0]).unwrap();
        assert!((out[0] - 1.5).abs() < 1.0e-12);
    }

    #[test]
    #[ignore]
    fn water_bloch_overlap_derivative_matrices_match_fixed_fd() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-11;
        electronic_options.final_polish_iterations = 20;
        electronic_options.max_scf = 300;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let kernel = response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
        let problem = BlochCphfProblem::build(&electronic.basis, &kernel, bands).unwrap();
        let zero_atom_shift = vec![0.0; system.atoms.len()];
        let ao_scalar = native_ao_scalar_potentials(
            &system,
            &model,
            &electronic.basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &zero_atom_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: None,
            cn_h0_derivatives: None,
            aes_potential: Some(&electronic.aes_potential),
            aes_potential_derivatives: None,
            aes_response: None,
        };
        let derivatives = bloch_cartesian_ao_derivative_matrices(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let rhs = bloch_cartesian_cphf_rhs_vectors(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let step = 1.0e-4;
        for coord in [1usize, 2usize] {
            let mut plus = system.clone();
            add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
            let mut minus = system.clone();
            add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
            let plus_bands =
                reconstruct_kpoint_gradient_bands(&plus, &model, &electronic, &electronic_options)
                    .unwrap();
            let minus_bands =
                reconstruct_kpoint_gradient_bands(&minus, &model, &electronic, &electronic_options)
                    .unwrap();
            let mut max_re = 0.0_f64;
            let mut max_im = 0.0_f64;
            let mut max_h_re = 0.0_f64;
            let mut max_h_im = 0.0_f64;
            let mut worst_re = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            let mut worst_im = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            let mut worst_h_re = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            let mut worst_h_im = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            for (point_idx, ((analytic, plus_point), minus_point)) in derivatives[coord]
                .iter()
                .zip(plus_bands.closed_or_common.iter())
                .zip(minus_bands.closed_or_common.iter())
                .enumerate()
            {
                for mu in 0..electronic.basis.len() {
                    for nu in 0..electronic.basis.len() {
                        let fd_re = (plus_point.matrices.overlap.re[(mu, nu)]
                            - minus_point.matrices.overlap.re[(mu, nu)])
                            / (2.0 * step);
                        let fd_im = (plus_point.matrices.overlap.im[(mu, nu)]
                            - minus_point.matrices.overlap.im[(mu, nu)])
                            / (2.0 * step);
                        let fd_h_re = (plus_point.matrices.fock.re[(mu, nu)]
                            - minus_point.matrices.fock.re[(mu, nu)])
                            / (2.0 * step);
                        let fd_h_im = (plus_point.matrices.fock.im[(mu, nu)]
                            - minus_point.matrices.fock.im[(mu, nu)])
                            / (2.0 * step);
                        let diff_re = analytic.overlap_deriv_re[(mu, nu)] - fd_re;
                        let diff_im = analytic.overlap_deriv_im[(mu, nu)] - fd_im;
                        let diff_h_re = analytic.h0_deriv_re[(mu, nu)] - fd_h_re;
                        let diff_h_im = analytic.h0_deriv_im[(mu, nu)] - fd_h_im;
                        if diff_re.abs() > max_re {
                            max_re = diff_re.abs();
                            worst_re = (
                                point_idx,
                                mu,
                                nu,
                                analytic.overlap_deriv_re[(mu, nu)],
                                fd_re,
                            );
                        }
                        if diff_im.abs() > max_im {
                            max_im = diff_im.abs();
                            worst_im = (
                                point_idx,
                                mu,
                                nu,
                                analytic.overlap_deriv_im[(mu, nu)],
                                fd_im,
                            );
                        }
                        if diff_h_re.abs() > max_h_re {
                            max_h_re = diff_h_re.abs();
                            worst_h_re =
                                (point_idx, mu, nu, analytic.h0_deriv_re[(mu, nu)], fd_h_re);
                        }
                        if diff_h_im.abs() > max_h_im {
                            max_h_im = diff_h_im.abs();
                            worst_h_im =
                                (point_idx, mu, nu, analytic.h0_deriv_im[(mu, nu)], fd_h_im);
                        }
                    }
                }
            }
            println!(
                "Bloch overlap derivative coord {coord}: max_re={max_re:.3e} worst_re={worst_re:?} max_im={max_im:.3e} worst_im={worst_im:?}"
            );
            println!(
                "Bloch fixed-Fock derivative coord {coord}: max_re={max_h_re:.3e} worst_re={worst_h_re:?} max_im={max_h_im:.3e} worst_im={worst_h_im:?}"
            );
            let mut max_rhs = 0.0_f64;
            let mut worst_rhs = (0usize, 0.0_f64, 0.0_f64);
            for (pair_idx, label) in problem.labels.iter().enumerate() {
                let point = &problem.points[label.point].point;
                let matrices = &derivatives[coord][label.point];
                let occupied = &point.bands[label.occupied];
                let virtual_orbital = &point.bands[label.virtual_orbital];
                let (f_ai, _) = bloch_complex_mo_matrix_element(
                    &matrices.h0_deriv_re,
                    &matrices.h0_deriv_im,
                    occupied,
                    virtual_orbital,
                )
                .unwrap();
                let (s_ai, _) = bloch_complex_mo_matrix_element(
                    &matrices.overlap_deriv_re,
                    &matrices.overlap_deriv_im,
                    occupied,
                    virtual_orbital,
                )
                .unwrap();
                let projected = point.kpoint.weight.sqrt() * (-f_ai + occupied.energy * s_ai);
                let diff = rhs[coord][pair_idx] - projected;
                if diff.abs() > max_rhs {
                    max_rhs = diff.abs();
                    worst_rhs = (pair_idx, rhs[coord][pair_idx], projected);
                }
            }
            println!("Bloch RHS projection coord {coord}: max={max_rhs:.3e} worst={worst_rhs:?}");
        }
        let zero_derivatives =
            zero_bloch_ao_derivative_matrices(1, problem.points.len(), electronic.basis.len())
                .pop()
                .unwrap();
        let mut max_transition_shell = 0.0_f64;
        let mut worst_transition_shell = (0usize, 0usize, 0.0_f64, 0.0_f64);
        for pair_idx in 0..problem.len() {
            let mut unit = vec![0.0_f64; problem.len()];
            unit[pair_idx] = 1.0;
            let density = bloch_response_density(&problem, &unit).unwrap();
            let from_density =
                bloch_response_shell_charges_from_response(&problem, &density, &zero_derivatives)
                    .unwrap();
            let from_transition = bloch_response_shell_charges(&problem, &unit).unwrap();
            for shell in 0..from_density.len() {
                let diff = from_density[shell] - from_transition[shell];
                if diff.abs() > max_transition_shell {
                    max_transition_shell = diff.abs();
                    worst_transition_shell =
                        (pair_idx, shell, from_density[shell], from_transition[shell]);
                }
            }
        }
        println!(
            "Bloch transition shell convention: max={max_transition_shell:.3e} worst={worst_transition_shell:?}"
        );
    }

    #[test]
    #[ignore]
    fn water_bloch_aes_potential_derivative_matrices_match_fixed_density_fd() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-11;
        electronic_options.final_polish_iterations = 20;
        electronic_options.max_scf = 300;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let image_pairs = precompute_ao_image_integral_pairs(
            &system,
            &model.params,
            &electronic.basis,
            IntegralOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
        )
        .unwrap();
        let nbasis = electronic.basis.len();
        let ndim = 3 * system.atoms.len();
        let step = 1.0e-5;
        let potential_at = |coord: usize, delta: f64| {
            let mut displaced = system.clone();
            add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            ewald_aes_potentials(
                &displaced,
                &model.params,
                &electronic.multipoles,
                model.ewald,
                model.pbc_electrostatics.charged_cell,
                model.cutoffs.aes,
            )
            .unwrap()
        };
        let potential_derivative = |coord: usize| {
            let p2 = potential_at(coord, 2.0 * step);
            let p1 = potential_at(coord, step);
            let m1 = potential_at(coord, -step);
            let m2 = potential_at(coord, -2.0 * step);
            let mut out = AesPotentials::zeros(system.atoms.len());
            let scale = 1.0 / (12.0 * step);
            for atom in 0..system.atoms.len() {
                out.scalar[atom] = (-p2.scalar[atom] + 8.0 * p1.scalar[atom]
                    - 8.0 * m1.scalar[atom]
                    + m2.scalar[atom])
                    * scale;
                out.dipole[atom] = (p2.dipole[atom] * -1.0 + p1.dipole[atom] * 8.0
                    - m1.dipole[atom] * 8.0
                    + m2.dipole[atom])
                    * scale;
                out.quadrupole[atom].xx = (-p2.quadrupole[atom].xx + 8.0 * p1.quadrupole[atom].xx
                    - 8.0 * m1.quadrupole[atom].xx
                    + m2.quadrupole[atom].xx)
                    * scale;
                out.quadrupole[atom].xy = (-p2.quadrupole[atom].xy + 8.0 * p1.quadrupole[atom].xy
                    - 8.0 * m1.quadrupole[atom].xy
                    + m2.quadrupole[atom].xy)
                    * scale;
                out.quadrupole[atom].yy = (-p2.quadrupole[atom].yy + 8.0 * p1.quadrupole[atom].yy
                    - 8.0 * m1.quadrupole[atom].yy
                    + m2.quadrupole[atom].yy)
                    * scale;
                out.quadrupole[atom].xz = (-p2.quadrupole[atom].xz + 8.0 * p1.quadrupole[atom].xz
                    - 8.0 * m1.quadrupole[atom].xz
                    + m2.quadrupole[atom].xz)
                    * scale;
                out.quadrupole[atom].yz = (-p2.quadrupole[atom].yz + 8.0 * p1.quadrupole[atom].yz
                    - 8.0 * m1.quadrupole[atom].yz
                    + m2.quadrupole[atom].yz)
                    * scale;
                out.quadrupole[atom].zz = (-p2.quadrupole[atom].zz + 8.0 * p1.quadrupole[atom].zz
                    - 8.0 * m1.quadrupole[atom].zz
                    + m2.quadrupole[atom].zz)
                    * scale;
            }
            out
        };
        let bands_with_potential = |sys: &PeriodicSystem, aes_potential: AesPotentials| {
            let mut fixed = electronic.clone();
            fixed.aes_potential = aes_potential;
            reconstruct_kpoint_gradient_bands(sys, &model, &fixed, &electronic_options).unwrap()
        };
        let mut global_max_re = 0.0_f64;
        let mut global_max_im = 0.0_f64;
        let mut global_worst_re = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut global_worst_im = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        for coord in 0..ndim {
            let aes_deriv = potential_derivative(coord);
            let mut analytic = bands
                .closed_or_common
                .iter()
                .map(|point| {
                    (
                        point.kpoint,
                        Matrix::zeros(nbasis, nbasis),
                        Matrix::zeros(nbasis, nbasis),
                    )
                })
                .collect::<Vec<_>>();
            for pair in &image_pairs {
                let value = -bloch_aes_fock_pair_from_moments(
                    &aes_deriv,
                    &AesCphfPair {
                        mu: pair.mu,
                        nu: pair.nu,
                        bra_atom: pair.bra_atom,
                        ket_atom: pair.ket_atom,
                        offset: pair.offset,
                        moments: pair.moments,
                        reverse_moments: pair.reverse_moments,
                    },
                );
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                for (kpoint, re, im) in &mut analytic {
                    let phase = bloch_phase(*kpoint, pair.offset);
                    re[(pair.mu, pair.nu)] += value * phase.cos();
                    im[(pair.mu, pair.nu)] += value * phase.sin();
                }
            }
            for (_, re, im) in &mut analytic {
                hermitize_complex_matrix_pair(re, im).unwrap();
            }

            let mut plus = system.clone();
            add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
            let plus_base = bands_with_potential(&plus, electronic.aes_potential.clone());
            let plus_shifted = bands_with_potential(&plus, potential_at(coord, step));
            let mut minus = system.clone();
            add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
            let minus_base = bands_with_potential(&minus, electronic.aes_potential.clone());
            let minus_shifted = bands_with_potential(&minus, potential_at(coord, -step));

            let mut coord_max_re = 0.0_f64;
            let mut coord_max_im = 0.0_f64;
            for (point_idx, ((((_, ana_re, ana_im), plus_s), plus_b), (minus_s, minus_b))) in
                analytic
                    .iter()
                    .zip(plus_shifted.closed_or_common.iter())
                    .zip(plus_base.closed_or_common.iter())
                    .zip(
                        minus_shifted
                            .closed_or_common
                            .iter()
                            .zip(minus_base.closed_or_common.iter()),
                    )
                    .enumerate()
            {
                for mu in 0..nbasis {
                    for nu in 0..nbasis {
                        let fd_re = ((plus_s.matrices.fock.re[(mu, nu)]
                            - plus_b.matrices.fock.re[(mu, nu)])
                            - (minus_s.matrices.fock.re[(mu, nu)]
                                - minus_b.matrices.fock.re[(mu, nu)]))
                            / (2.0 * step);
                        let fd_im = ((plus_s.matrices.fock.im[(mu, nu)]
                            - plus_b.matrices.fock.im[(mu, nu)])
                            - (minus_s.matrices.fock.im[(mu, nu)]
                                - minus_b.matrices.fock.im[(mu, nu)]))
                            / (2.0 * step);
                        let diff_re = ana_re[(mu, nu)] - fd_re;
                        let diff_im = ana_im[(mu, nu)] - fd_im;
                        if diff_re.abs() > coord_max_re {
                            coord_max_re = diff_re.abs();
                        }
                        if diff_im.abs() > coord_max_im {
                            coord_max_im = diff_im.abs();
                        }
                        if diff_re.abs() > global_max_re {
                            global_max_re = diff_re.abs();
                            global_worst_re = (coord, point_idx, mu, nu, ana_re[(mu, nu)], fd_re);
                        }
                        if diff_im.abs() > global_max_im {
                            global_max_im = diff_im.abs();
                            global_worst_im = (coord, point_idx, mu, nu, ana_im[(mu, nu)], fd_im);
                        }
                    }
                }
            }
            println!(
                "Bloch AES VxM fixed-density coord {coord}: max_re={coord_max_re:.3e} max_im={coord_max_im:.3e}"
            );
        }
        println!(
            "Bloch AES VxM fixed-density global: max_re={global_max_re:.3e} worst_re={global_worst_re:?} max_im={global_max_im:.3e} worst_im={global_worst_im:?}"
        );
    }

    #[test]
    #[ignore]
    fn water_bloch_uncoupled_response_matches_fixed_fock_fd() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = false;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-11;
        electronic_options.final_polish_iterations = 20;
        electronic_options.max_scf = 300;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let zero_kernel =
            Matrix::zeros(electronic.basis.shells.len(), electronic.basis.shells.len());
        let problem = BlochCphfProblem::build(&electronic.basis, &zero_kernel, bands).unwrap();
        let zero_atom_shift = vec![0.0; system.atoms.len()];
        let ao_scalar = native_ao_scalar_potentials(
            &system,
            &model,
            &electronic.basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &zero_atom_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: None,
            cn_h0_derivatives: None,
            aes_potential: None,
            aes_potential_derivatives: None,
            aes_response: None,
        };
        let rhs = bloch_cartesian_cphf_rhs_vectors(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let derivatives = bloch_cartesian_ao_derivative_matrices(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let step = 1.0e-4;
        for coord in [1usize, 2usize] {
            let solution = solve_cphf_with_options(
                CphfOptions {
                    tol: 1.0e-12,
                    max_iter: 64,
                },
                |u| problem.sigma(None, u),
                &rhs[coord],
            )
            .unwrap();
            let mut response = bloch_response_density(&problem, &solution.amplitudes).unwrap();
            add_bloch_occupied_metric_response(&mut response, &problem, &derivatives[coord])
                .unwrap();
            let (plus, minus) = {
                let mut plus = system.clone();
                add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
                let mut minus = system.clone();
                add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
                (
                    reconstruct_kpoint_gradient_bands(
                        &plus,
                        &model,
                        &electronic,
                        &electronic_options,
                    )
                    .unwrap(),
                    reconstruct_kpoint_gradient_bands(
                        &minus,
                        &model,
                        &electronic,
                        &electronic_options,
                    )
                    .unwrap(),
                )
            };
            let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
            let (d_p, d_w) = max_kpoint_response_diff_for_test(&response, &fd);
            println!(
                "Bloch uncoupled fixed-Fock response coord {coord}: dP={d_p:.3e} dW={d_w:.3e}"
            );
        }
    }

    #[test]
    #[ignore]
    fn water_bloch_uncoupled_aes_response_matches_fixed_fock_fd() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-11;
        electronic_options.final_polish_iterations = 20;
        electronic_options.max_scf = 300;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let zero_kernel =
            Matrix::zeros(electronic.basis.shells.len(), electronic.basis.shells.len());
        let problem = BlochCphfProblem::build(&electronic.basis, &zero_kernel, bands).unwrap();
        let zero_atom_shift = vec![0.0; system.atoms.len()];
        let ao_scalar = native_ao_scalar_potentials(
            &system,
            &model,
            &electronic.basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &zero_atom_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: None,
            cn_h0_derivatives: None,
            aes_potential: Some(&electronic.aes_potential),
            aes_potential_derivatives: None,
            aes_response: None,
        };
        let rhs = bloch_cartesian_cphf_rhs_vectors(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let derivatives = bloch_cartesian_ao_derivative_matrices(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            derivative_potential,
            &problem,
        )
        .unwrap();
        let step = 1.0e-4;
        for coord in [0usize, 1usize, 2usize] {
            let solution = solve_cphf_with_options(
                CphfOptions {
                    tol: 1.0e-12,
                    max_iter: 64,
                },
                |u| problem.sigma(None, u),
                &rhs[coord],
            )
            .unwrap();
            let mut response = bloch_response_density(&problem, &solution.amplitudes).unwrap();
            add_bloch_occupied_metric_response(&mut response, &problem, &derivatives[coord])
                .unwrap();
            let (plus, minus) = {
                let mut plus = system.clone();
                add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
                let mut minus = system.clone();
                add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
                (
                    reconstruct_kpoint_gradient_bands(
                        &plus,
                        &model,
                        &electronic,
                        &electronic_options,
                    )
                    .unwrap(),
                    reconstruct_kpoint_gradient_bands(
                        &minus,
                        &model,
                        &electronic,
                        &electronic_options,
                    )
                    .unwrap(),
                )
            };
            let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
            let (d_p, d_w) = max_kpoint_response_diff_for_test(&response, &fd);
            println!(
                "Bloch uncoupled AES fixed-Fock response coord {coord}: dP={d_p:.3e} dW={d_w:.3e}"
            );
        }
    }

    #[test]
    #[ignore]
    fn gamma_aes_kernel_matches_direct_density_response_fock() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let b = 1.8897259886_f64;
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        );
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.charge_tolerance = 1.0e-12;
        electronic_options.final_polish_iterations = 40;
        electronic_options.max_scf = 500;
        let electronic = run_electronic_core(&system, &model, electronic_options).unwrap();
        let eig =
            lowdin_solve_generalized(&electronic.fock, &electronic.integrals.overlap, 1.0e-10)
                .unwrap();
        let space = CphfSpace::from_occupations(&electronic.occupations).unwrap();
        let kernel = GammaAesCphfKernel::build(
            &system,
            &model.params,
            &electronic.basis,
            &eig.vectors,
            &electronic.occupations,
            &space,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            CphfAesResponseOptions {
                ewald: model.ewald,
                charged_cell: ChargedCellTreatment::UniformNeutralizingBackground,
                damping_cutoff: model.cutoffs.aes,
            },
        )
        .unwrap();
        let amplitudes = (0..space.len())
            .map(|idx| 0.01 * ((idx % 5) as f64 - 2.0))
            .collect::<Vec<_>>();
        let density = response_density(&eig.vectors, &electronic.occupations, &amplitudes).unwrap();
        let mut direct_multipoles = zero_multipoles(system.atoms.len());
        for pair in &kernel.pairs {
            let rho = density[(pair.nu, pair.mu)];
            accumulate_pair_multipoles_on_atom(&mut direct_multipoles, pair.ket_atom, pair, rho)
                .unwrap();
        }
        finalize_transition_multipoles(&mut direct_multipoles);
        let potential = ewald_aes_potentials(
            &system,
            &model.params,
            &direct_multipoles,
            model.ewald,
            ChargedCellTreatment::UniformNeutralizingBackground,
            model.cutoffs.aes,
        )
        .unwrap();
        let fock =
            aes_response_fock_matrix(electronic.basis.len(), &kernel.pairs, &potential).unwrap();
        let direct = space
            .pairs
            .iter()
            .map(|&(i, a)| mo_matrix_element(&eig.vectors, &fock, i, a))
            .collect::<Vec<_>>();
        let kernel_apply = kernel.apply(&amplitudes).unwrap();
        let max_direct = direct
            .iter()
            .zip(kernel_apply.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_half = direct
            .iter()
            .zip(kernel_apply.iter())
            .map(|(&a, &b)| (0.5 * a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_minus = direct
            .iter()
            .zip(kernel_apply.iter())
            .map(|(&a, &b)| (a + b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "Gamma AES kernel direct comparison: direct={max_direct:.3e} half={max_half:.3e} minus={max_minus:.3e}"
        );
    }

    #[test]
    #[ignore]
    fn bloch_aes_transition_kernel_matches_density_and_rotation_fd() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-11;
        electronic_options.final_polish_iterations = 20;
        electronic_options.max_scf = 300;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let kernel_matrix =
            response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
        let problem = BlochCphfProblem::build(&electronic.basis, &kernel_matrix, bands).unwrap();
        let kernel = BlochAesCphfKernel::build(
            &system,
            &model.params,
            &problem,
            AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            CphfAesResponseOptions {
                ewald: model.ewald,
                charged_cell: model.pbc_electrostatics.charged_cell,
                damping_cutoff: model.cutoffs.aes,
            },
        )
        .unwrap();

        let amplitudes = (0..problem.len())
            .map(|idx| 0.01 * ((idx % 7) as f64 - 3.0))
            .collect::<Vec<_>>();
        let response = bloch_response_density(&problem, &amplitudes).unwrap();
        let direct_multipoles =
            bloch_aes_multipoles_from_response(&system, &kernel.pairs, &response).unwrap();
        let transition_multipoles = kernel.induced_response_multipoles(&amplitudes).unwrap();
        let max_multipoles =
            max_atomic_multipole_diff_for_test(&direct_multipoles, &transition_multipoles);

        let potential = ewald_aes_potentials(
            &system,
            &model.params,
            &direct_multipoles,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            model.cutoffs.aes,
        )
        .unwrap();
        let direct = bloch_aes_project_kernel_fock_for_test(&problem, &kernel.pairs, &potential);
        let applied = kernel.apply(&problem, &amplitudes).unwrap();
        let max_apply = direct
            .iter()
            .zip(applied.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let theta = 1.0e-5;
        let mut max_rotation_multipoles = 0.0_f64;
        let mut worst_rotation_multipoles = (0usize, 0.0_f64);
        let mut max_rotation_fock = 0.0_f64;
        let mut worst_rotation_fock = (0usize, 0usize, 0.0_f64, 0.0_f64);
        for label_idx in 0..problem.len() {
            let weight_sqrt = problem.points[problem.labels[label_idx].point]
                .point
                .kpoint
                .weight
                .sqrt();
            if weight_sqrt <= 1.0e-14 {
                continue;
            }
            let rotated_plus =
                rotated_bloch_problem_points_for_test(&problem, label_idx, theta).unwrap();
            let rotated_minus =
                rotated_bloch_problem_points_for_test(&problem, label_idx, -theta).unwrap();
            let multipoles_plus = bloch_aes_ground_multipoles_from_problem_points_for_test(
                &system,
                &kernel.pairs,
                &rotated_plus,
            )
            .unwrap();
            let multipoles_minus = bloch_aes_ground_multipoles_from_problem_points_for_test(
                &system,
                &kernel.pairs,
                &rotated_minus,
            )
            .unwrap();
            let fd_amp_multipoles = finite_difference_multipoles_for_test(
                &multipoles_plus,
                &multipoles_minus,
                2.0 * theta * weight_sqrt,
            );
            let unit = (0..problem.len())
                .map(|idx| if idx == label_idx { 1.0 } else { 0.0 })
                .collect::<Vec<_>>();
            let transition_unit = kernel.induced_response_multipoles(&unit).unwrap();
            let rotation_multipoles =
                max_atomic_multipole_diff_for_test(&fd_amp_multipoles, &transition_unit);
            if rotation_multipoles > max_rotation_multipoles {
                max_rotation_multipoles = rotation_multipoles;
                worst_rotation_multipoles = (label_idx, rotation_multipoles);
            }

            let potential_plus = ewald_aes_potentials(
                &system,
                &model.params,
                &multipoles_plus,
                model.ewald,
                ChargedCellTreatment::UniformNeutralizingBackground,
                model.cutoffs.aes,
            )
            .unwrap();
            let potential_minus = ewald_aes_potentials(
                &system,
                &model.params,
                &multipoles_minus,
                model.ewald,
                ChargedCellTreatment::UniformNeutralizingBackground,
                model.cutoffs.aes,
            )
            .unwrap();
            let fd_fock =
                bloch_aes_project_kernel_fock_for_test(&problem, &kernel.pairs, &potential_plus)
                    .iter()
                    .zip(
                        bloch_aes_project_kernel_fock_for_test(
                            &problem,
                            &kernel.pairs,
                            &potential_minus,
                        )
                        .iter(),
                    )
                    .map(|(&p, &m)| (p - m) / (2.0 * theta * weight_sqrt))
                    .collect::<Vec<_>>();
            let unit_apply = kernel.apply(&problem, &unit).unwrap();
            for (row, (&fd, &applied)) in fd_fock.iter().zip(unit_apply.iter()).enumerate() {
                let diff = (fd - applied).abs();
                if diff > max_rotation_fock {
                    max_rotation_fock = diff;
                    worst_rotation_fock = (label_idx, row, fd, applied);
                }
            }
        }

        println!(
            "Bloch AES kernel comparison: multipoles={max_multipoles:.3e} apply={max_apply:.3e} rotation_multipoles={max_rotation_multipoles:.3e} worst_m={worst_rotation_multipoles:?} rotation_fock={max_rotation_fock:.3e} worst_f={worst_rotation_fock:?}"
        );
    }

    #[test]
    #[ignore]
    fn water_bloch_aes_fd_response_satisfies_cphf_equation() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water_pbc_system_bohr();
        let mut electronic_options = ElectronicOptions::default();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = true;
        electronic_options.kpoint_grid = Some([2, 2, 2]);
        electronic_options.kpoint_shifted = true;
        electronic_options.charge_tolerance = 1.0e-12;
        electronic_options.final_polish_iterations = 40;
        electronic_options.max_scf = 500;
        let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands =
            reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
                .unwrap();
        let shell_kernel =
            response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
        let problem = BlochCphfProblem::build(&electronic.basis, &shell_kernel, bands).unwrap();
        let trial = (0..problem.len())
            .map(|idx| 0.01 * ((idx % 5) as f64 - 2.0))
            .collect::<Vec<_>>();
        let trial_response = bloch_response_density(&problem, &trial).unwrap();
        let trial_projected = project_bloch_amplitudes_for_test(&problem, &trial_response).unwrap();
        let projection_roundtrip = trial
            .iter()
            .zip(trial_projected.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!("Bloch amplitude projection roundtrip={projection_roundtrip:.3e}");
        let zero_atom_shift = vec![0.0; system.atoms.len()];
        let ao_scalar = native_ao_scalar_potentials(
            &system,
            &model,
            &electronic.basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &zero_atom_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let aes_potential_derivs = crate::hessian::cphf_aes_potential_derivatives_fd(
            &system,
            &model,
            &electronic.multipoles,
            1.0e-5,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: None,
            cn_h0_derivatives: None,
            aes_potential: Some(&electronic.aes_potential),
            aes_potential_derivatives: Some(&aes_potential_derivs),
            aes_response: Some(CphfAesResponseOptions {
                ewald: model.ewald,
                charged_cell: model.pbc_electrostatics.charged_cell,
                damping_cutoff: model.cutoffs.aes,
            }),
        };
        let ao_options = AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        };
        let aes_kernel = BlochAesCphfKernel::build(
            &system,
            &model.params,
            &problem,
            ao_options,
            derivative_potential.aes_response.unwrap(),
        )
        .unwrap();
        let saved_dv = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV");
        let saved_dv_rhs = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS");
        let saved_dv_mat = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT");
        std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV");
        std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS");
        std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT");
        let derivative_matrices_no_dv = bloch_cartesian_ao_derivative_matrices(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            ao_options,
            derivative_potential,
            &problem,
        )
        .unwrap();
        let mut rhs_no_dv = bloch_cartesian_cphf_rhs_vectors(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            ao_options,
            derivative_potential,
            &problem,
        )
        .unwrap();
        let rhs_no_dv_base = rhs_no_dv.clone();
        add_bloch_metric_scc_rhs(&mut rhs_no_dv, &problem, &derivative_matrices_no_dv, 1.0)
            .unwrap();
        let rhs_no_dv_no_metric_aes = rhs_no_dv.clone();
        add_bloch_metric_aes_rhs(
            &mut rhs_no_dv,
            &problem,
            &derivative_matrices_no_dv,
            &aes_kernel,
        )
        .unwrap();
        let rhs_no_dv_full = rhs_no_dv.clone();

        std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV", "1");
        let derivative_matrices_dv = bloch_cartesian_ao_derivative_matrices(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            ao_options,
            derivative_potential,
            &problem,
        )
        .unwrap();
        let mut rhs_dv = bloch_cartesian_cphf_rhs_vectors(
            &system,
            &model.params,
            &electronic.coordination_numbers,
            ao_options,
            derivative_potential,
            &problem,
        )
        .unwrap();
        let rhs_dv_base = rhs_dv.clone();
        add_bloch_metric_scc_rhs(&mut rhs_dv, &problem, &derivative_matrices_dv, 1.0).unwrap();
        let rhs_dv_no_metric_aes = rhs_dv.clone();
        add_bloch_metric_aes_rhs(&mut rhs_dv, &problem, &derivative_matrices_dv, &aes_kernel)
            .unwrap();
        let rhs_dv_full = rhs_dv.clone();
        match saved_dv {
            Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV", value),
            None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV"),
        }
        match saved_dv_rhs {
            Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS", value),
            None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS"),
        }
        match saved_dv_mat {
            Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT", value),
            None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT"),
        }
        let derivative_matrices = derivative_matrices_no_dv;
        let rhs_no_metric_aes = rhs_no_dv_no_metric_aes.clone();
        let rhs_full = rhs_no_dv_full.clone();
        let mut rhs_metric_aes_flipped = rhs_no_metric_aes.clone();
        for coord in 0..rhs_metric_aes_flipped.len() {
            for idx in 0..rhs_metric_aes_flipped[coord].len() {
                rhs_metric_aes_flipped[coord][idx] =
                    2.0 * rhs_no_metric_aes[coord][idx] - rhs_full[coord][idx];
            }
        }

        let step = 1.0e-5;
        let ground_aes_pairs =
            build_aes_cphf_pairs(&system, &electronic.basis, ao_options).unwrap();
        let ground_fixed_multipoles = bloch_aes_ground_multipoles_with_reference_for_test(
            &system,
            &electronic.basis,
            &ground_aes_pairs,
            &problem.points,
        )
        .unwrap();
        let fixed_charge = ground_fixed_multipoles
            .iter()
            .map(|m| m.charge)
            .sum::<f64>();
        let electronic_charge = electronic.multipoles.iter().map(|m| m.charge).sum::<f64>();
        println!(
            "Bloch fixed-density ground multipoles: max={:.3e} q_fixed={fixed_charge:.12e} q_electronic={electronic_charge:.12e}",
            max_atomic_multipole_diff_for_test(&ground_fixed_multipoles, &electronic.multipoles)
        );
        let fixed_density_bands = |coord: usize, delta: f64| {
            let mut displaced = system.clone();
            add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            let pairs = build_aes_cphf_pairs(&displaced, &electronic.basis, ao_options).unwrap();
            let multipoles = bloch_aes_ground_multipoles_with_reference_for_test(
                &displaced,
                &electronic.basis,
                &pairs,
                &problem.points,
            )
            .unwrap();
            let potential = ewald_aes_potentials(
                &displaced,
                &model.params,
                &multipoles,
                model.ewald,
                aes_response_charged_cell(
                    &displaced,
                    model.pbc_electrostatics.charged_cell,
                    &multipoles,
                ),
                model.cutoffs.aes,
            )
            .unwrap();
            let mut fixed = electronic.clone();
            fixed.multipoles = multipoles;
            fixed.aes_potential = potential;
            reconstruct_kpoint_gradient_bands(&displaced, &model, &fixed, &electronic_options)
                .unwrap()
        };
        let fixed_density_multipoles = |coord: usize, delta: f64| {
            let mut displaced = system.clone();
            add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            let pairs = build_aes_cphf_pairs(&displaced, &electronic.basis, ao_options).unwrap();
            bloch_aes_ground_multipoles_with_reference_for_test(
                &displaced,
                &electronic.basis,
                &pairs,
                &problem.points,
            )
            .unwrap()
        };
        for coord in [0usize, 1usize, 2usize] {
            let displaced_bands = |delta: f64| {
                let mut displaced = system.clone();
                add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
                let scf =
                    run_electronic_core(&displaced, &model, electronic_options.clone()).unwrap();
                reconstruct_kpoint_gradient_bands(&displaced, &model, &scf, &electronic_options)
                    .unwrap()
            };
            let plus = displaced_bands(step);
            let minus = displaced_bands(-step);
            let plus_fixed_density = fixed_density_bands(coord, step);
            let minus_fixed_density = fixed_density_bands(coord, -step);
            let fixed_mp_plus = fixed_density_multipoles(coord, step);
            let fixed_mp_minus = fixed_density_multipoles(coord, -step);
            let mut fixed_mp_fd = zero_multipoles(system.atoms.len());
            for atom in 0..system.atoms.len() {
                fixed_mp_fd[atom].charge =
                    (fixed_mp_plus[atom].charge - fixed_mp_minus[atom].charge) / (2.0 * step);
                fixed_mp_fd[atom].dipole =
                    (fixed_mp_plus[atom].dipole - fixed_mp_minus[atom].dipole) * (0.5 / step);
                fixed_mp_fd[atom].quadrupole.xx = (fixed_mp_plus[atom].quadrupole.xx
                    - fixed_mp_minus[atom].quadrupole.xx)
                    / (2.0 * step);
                fixed_mp_fd[atom].quadrupole.xy = (fixed_mp_plus[atom].quadrupole.xy
                    - fixed_mp_minus[atom].quadrupole.xy)
                    / (2.0 * step);
                fixed_mp_fd[atom].quadrupole.yy = (fixed_mp_plus[atom].quadrupole.yy
                    - fixed_mp_minus[atom].quadrupole.yy)
                    / (2.0 * step);
                fixed_mp_fd[atom].quadrupole.xz = (fixed_mp_plus[atom].quadrupole.xz
                    - fixed_mp_minus[atom].quadrupole.xz)
                    / (2.0 * step);
                fixed_mp_fd[atom].quadrupole.yz = (fixed_mp_plus[atom].quadrupole.yz
                    - fixed_mp_minus[atom].quadrupole.yz)
                    / (2.0 * step);
                fixed_mp_fd[atom].quadrupole.zz = (fixed_mp_plus[atom].quadrupole.zz
                    - fixed_mp_minus[atom].quadrupole.zz)
                    / (2.0 * step);
            }
            let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
            let mut metric = KPointAoResponse {
                points: problem
                    .points
                    .iter()
                    .map(|point| KPointAoResponsePoint {
                        kpoint: point.point.kpoint,
                        density_re: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                        density_im: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                        spin_density_re: Matrix::zeros(
                            electronic.basis.len(),
                            electronic.basis.len(),
                        ),
                        spin_density_im: Matrix::zeros(
                            electronic.basis.len(),
                            electronic.basis.len(),
                        ),
                        energy_weighted_re: Matrix::zeros(
                            electronic.basis.len(),
                            electronic.basis.len(),
                        ),
                        energy_weighted_im: Matrix::zeros(
                            electronic.basis.len(),
                            electronic.basis.len(),
                        ),
                    })
                    .collect(),
            };
            add_bloch_occupied_metric_response(&mut metric, &problem, &derivative_matrices[coord])
                .unwrap();
            let saved_no_density = std::env::var_os("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
            let saved_no_explicit = std::env::var_os("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT");
            std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
            std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT");
            let metric_mp = bloch_metric_aes_multipoles(
                &system,
                &problem,
                &aes_kernel.pairs,
                coord,
                &metric,
                &derivative_matrices[coord],
            )
            .unwrap();
            std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY", "1");
            let metric_mp_explicit = bloch_metric_aes_multipoles(
                &system,
                &problem,
                &aes_kernel.pairs,
                coord,
                &metric,
                &derivative_matrices[coord],
            )
            .unwrap();
            std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
            std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT", "1");
            let metric_mp_density = bloch_metric_aes_multipoles(
                &system,
                &problem,
                &aes_kernel.pairs,
                coord,
                &metric,
                &derivative_matrices[coord],
            )
            .unwrap();
            match saved_no_density {
                Some(value) => std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY", value),
                None => std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY"),
            }
            match saved_no_explicit {
                Some(value) => std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT", value),
                None => std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT"),
            }
            println!(
                "Bloch AES fixed-density multipole derivative coord {coord}: metric={:.3e} explicitOnly={:.3e} densityOnly={:.3e}",
                max_atomic_multipole_diff_for_test(&metric_mp, &fixed_mp_fd),
                max_atomic_multipole_diff_for_test(&metric_mp_explicit, &fixed_mp_fd),
                max_atomic_multipole_diff_for_test(&metric_mp_density, &fixed_mp_fd),
            );
            let mut fd_orbital = fd.clone();
            for (target, metric_point) in fd_orbital.points.iter_mut().zip(metric.points.iter()) {
                for idx in 0..target.density_re.as_slice().len() {
                    target.density_re.as_mut_slice()[idx] -=
                        metric_point.density_re.as_slice()[idx];
                    target.density_im.as_mut_slice()[idx] -=
                        metric_point.density_im.as_slice()[idx];
                    target.energy_weighted_re.as_mut_slice()[idx] -=
                        metric_point.energy_weighted_re.as_slice()[idx];
                    target.energy_weighted_im.as_mut_slice()[idx] -=
                        metric_point.energy_weighted_im.as_slice()[idx];
                }
            }
            let amplitudes = project_bloch_amplitudes_for_test(&problem, &fd_orbital).unwrap();
            let induced_kernel_mp = aes_kernel.induced_response_multipoles(&amplitudes).unwrap();
            let induced_density_mp =
                bloch_aes_multipoles_from_response(&system, &aes_kernel.pairs, &fd_orbital)
                    .unwrap();
            println!(
                "Bloch AES induced multipoles coord {coord}: kernelVsDensity={:.3e}",
                max_atomic_multipole_diff_for_test(&induced_kernel_mp, &induced_density_mp)
            );
            let full_sigma = problem.sigma(Some(&aes_kernel), &amplitudes).unwrap();
            let no_aes_sigma = problem.sigma(None, &amplitudes).unwrap();
            let mut max_fd_coupling_diff = 0.0_f64;
            let mut worst_fd_coupling = (0usize, 0.0_f64, 0.0_f64);
            let mut max_fd_coupling_diff_no_dv = 0.0_f64;
            let mut worst_fd_coupling_no_dv = (0usize, 0.0_f64, 0.0_f64);
            let mut max_fixed_density_rhs_diff_no_dv = 0.0_f64;
            let mut worst_fixed_density_rhs_no_dv = (0usize, 0.0_f64, 0.0_f64);
            let mut max_fixed_density_rhs_diff_dv = 0.0_f64;
            let mut worst_fixed_density_rhs_dv = (0usize, 0.0_f64, 0.0_f64);
            let mut fixed_rhs_stage_max = [0.0_f64; 6];
            let mut fixed_rhs_stage_worst = [(0usize, 0.0_f64, 0.0_f64); 6];
            for (idx, label) in problem.labels.iter().enumerate() {
                let point = &problem.points[label.point].point;
                let plus_point = &plus.closed_or_common[label.point];
                let minus_point = &minus.closed_or_common[label.point];
                let plus_fixed_point = &plus_fixed_density.closed_or_common[label.point];
                let minus_fixed_point = &minus_fixed_density.closed_or_common[label.point];
                let n = electronic.basis.len();
                let mut resp_re = Matrix::zeros(n, n);
                let mut resp_im = Matrix::zeros(n, n);
                let mut resp_re_no_dv = Matrix::zeros(n, n);
                let mut resp_im_no_dv = Matrix::zeros(n, n);
                let mut fixed_density_f_re = Matrix::zeros(n, n);
                let mut fixed_density_f_im = Matrix::zeros(n, n);
                let mut fixed_density_s_re = Matrix::zeros(n, n);
                let mut fixed_density_s_im = Matrix::zeros(n, n);
                for row in 0..n {
                    for col in 0..n {
                        let fd_re = (plus_point.matrices.fock.re[(row, col)]
                            - minus_point.matrices.fock.re[(row, col)])
                            / (2.0 * step);
                        let fd_im = (plus_point.matrices.fock.im[(row, col)]
                            - minus_point.matrices.fock.im[(row, col)])
                            / (2.0 * step);
                        resp_re[(row, col)] = fd_re
                            - derivative_matrices_dv[coord][label.point].h0_deriv_re[(row, col)];
                        resp_im[(row, col)] = fd_im
                            - derivative_matrices_dv[coord][label.point].h0_deriv_im[(row, col)];
                        resp_re_no_dv[(row, col)] =
                            fd_re - derivative_matrices[coord][label.point].h0_deriv_re[(row, col)];
                        resp_im_no_dv[(row, col)] =
                            fd_im - derivative_matrices[coord][label.point].h0_deriv_im[(row, col)];
                        fixed_density_f_re[(row, col)] = (plus_fixed_point.matrices.fock.re
                            [(row, col)]
                            - minus_fixed_point.matrices.fock.re[(row, col)])
                            / (2.0 * step);
                        fixed_density_f_im[(row, col)] = (plus_fixed_point.matrices.fock.im
                            [(row, col)]
                            - minus_fixed_point.matrices.fock.im[(row, col)])
                            / (2.0 * step);
                        fixed_density_s_re[(row, col)] = (plus_fixed_point.matrices.overlap.re
                            [(row, col)]
                            - minus_fixed_point.matrices.overlap.re[(row, col)])
                            / (2.0 * step);
                        fixed_density_s_im[(row, col)] = (plus_fixed_point.matrices.overlap.im
                            [(row, col)]
                            - minus_fixed_point.matrices.overlap.im[(row, col)])
                            / (2.0 * step);
                    }
                }
                let (fd_ai, _) = bloch_complex_mo_matrix_element(
                    &resp_re,
                    &resp_im,
                    &point.bands[label.occupied],
                    &point.bands[label.virtual_orbital],
                )
                .unwrap();
                let (fd_ai_no_dv, _) = bloch_complex_mo_matrix_element(
                    &resp_re_no_dv,
                    &resp_im_no_dv,
                    &point.bands[label.occupied],
                    &point.bands[label.virtual_orbital],
                )
                .unwrap();
                let (fixed_density_f_ai, _) = bloch_complex_mo_matrix_element(
                    &fixed_density_f_re,
                    &fixed_density_f_im,
                    &point.bands[label.occupied],
                    &point.bands[label.virtual_orbital],
                )
                .unwrap();
                let (fixed_density_s_ai, _) = bloch_complex_mo_matrix_element(
                    &fixed_density_s_re,
                    &fixed_density_s_im,
                    &point.bands[label.occupied],
                    &point.bands[label.virtual_orbital],
                )
                .unwrap();
                let fd_coupling = point.kpoint.weight.sqrt() * fd_ai;
                let fd_coupling_no_dv = point.kpoint.weight.sqrt() * fd_ai_no_dv;
                let fixed_density_rhs = point.kpoint.weight.sqrt()
                    * (-fixed_density_f_ai
                        + point.bands[label.occupied].energy * fixed_density_s_ai);
                let kernel_coupling = full_sigma[idx] - problem.diagonal[idx] * amplitudes[idx];
                let diff = (fd_coupling - kernel_coupling).abs();
                if diff > max_fd_coupling_diff {
                    max_fd_coupling_diff = diff;
                    worst_fd_coupling = (idx, fd_coupling, kernel_coupling);
                }
                let diff_no_dv = (fd_coupling_no_dv - kernel_coupling).abs();
                if diff_no_dv > max_fd_coupling_diff_no_dv {
                    max_fd_coupling_diff_no_dv = diff_no_dv;
                    worst_fd_coupling_no_dv = (idx, fd_coupling_no_dv, kernel_coupling);
                }
                let fixed_no_dv_diff = (rhs_no_dv_full[coord][idx] - fixed_density_rhs).abs();
                if fixed_no_dv_diff > max_fixed_density_rhs_diff_no_dv {
                    max_fixed_density_rhs_diff_no_dv = fixed_no_dv_diff;
                    worst_fixed_density_rhs_no_dv =
                        (idx, rhs_no_dv_full[coord][idx], fixed_density_rhs);
                }
                let fixed_dv_diff = (rhs_dv_full[coord][idx] - fixed_density_rhs).abs();
                if fixed_dv_diff > max_fixed_density_rhs_diff_dv {
                    max_fixed_density_rhs_diff_dv = fixed_dv_diff;
                    worst_fixed_density_rhs_dv = (idx, rhs_dv_full[coord][idx], fixed_density_rhs);
                }
                for (stage, value) in [
                    rhs_no_dv_base[coord][idx],
                    rhs_no_dv_no_metric_aes[coord][idx],
                    rhs_no_dv_full[coord][idx],
                    rhs_dv_base[coord][idx],
                    rhs_dv_no_metric_aes[coord][idx],
                    rhs_dv_full[coord][idx],
                ]
                .into_iter()
                .enumerate()
                {
                    let stage_diff = (value - fixed_density_rhs).abs();
                    if stage_diff > fixed_rhs_stage_max[stage] {
                        fixed_rhs_stage_max[stage] = stage_diff;
                        fixed_rhs_stage_worst[stage] = (idx, value, fixed_density_rhs);
                    }
                }
            }
            let full_residual = full_sigma
                .iter()
                .zip(rhs_full[coord].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let dv_residual = full_sigma
                .iter()
                .zip(rhs_dv_full[coord].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let mut worst_full = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            let mut worst_dv = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
            for (idx, (&sigma_value, &rhs_value)) in
                full_sigma.iter().zip(rhs_full[coord].iter()).enumerate()
            {
                let diff = (sigma_value - rhs_value).abs();
                if diff > (worst_full.4 - worst_full.5).abs() {
                    let label = problem.labels[idx];
                    worst_full = (
                        idx,
                        label.point,
                        label.occupied,
                        label.virtual_orbital,
                        sigma_value,
                        rhs_value,
                    );
                }
            }
            for (idx, (&sigma_value, &rhs_value)) in
                full_sigma.iter().zip(rhs_dv_full[coord].iter()).enumerate()
            {
                let diff = (sigma_value - rhs_value).abs();
                if diff > (worst_dv.4 - worst_dv.5).abs() {
                    let label = problem.labels[idx];
                    worst_dv = (
                        idx,
                        label.point,
                        label.occupied,
                        label.virtual_orbital,
                        sigma_value,
                        rhs_value,
                    );
                }
            }
            let no_aes_residual = no_aes_sigma
                .iter()
                .zip(rhs_full[coord].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let no_metric_rhs_residual = full_sigma
                .iter()
                .zip(rhs_no_metric_aes[coord].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let flipped_metric_rhs_residual = full_sigma
                .iter()
                .zip(rhs_metric_aes_flipped[coord].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let rhs_norm = rhs_full[coord]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            let reconstructed = bloch_response_density(&problem, &amplitudes).unwrap();
            let (d_p_orb, _) = max_kpoint_response_diff_for_test(&reconstructed, &fd_orbital);
            let mut reconstructed_full = reconstructed.clone();
            add_bloch_occupied_metric_response(
                &mut reconstructed_full,
                &problem,
                &derivative_matrices[coord],
            )
            .unwrap();
            let (d_p_full, _) = max_kpoint_response_diff_for_test(&reconstructed_full, &fd);
            println!(
                "Bloch AES FD CPHF residual coord {coord}: noDV={full_residual:.3e} withDV={dv_residual:.3e} noAESkernel={no_aes_residual:.3e} noMetricRhs={no_metric_rhs_residual:.3e} flipMetricRhs={flipped_metric_rhs_residual:.3e} rhs={rhs_norm:.3e} proj_dP_orb={d_p_orb:.3e} proj_dP_full={d_p_full:.3e} worst_no_dv={worst_full:?} worst_dv={worst_dv:?}"
            );
            println!(
                "Bloch AES FD coupling coord {coord}: fixedDV={max_fd_coupling_diff:.3e} worst={worst_fd_coupling:?} fixedNoDV={max_fd_coupling_diff_no_dv:.3e} worstNoDV={worst_fd_coupling_no_dv:?}"
            );
            println!(
                "Bloch AES fixed-density RHS coord {coord}: noDV={max_fixed_density_rhs_diff_no_dv:.3e} worstNoDV={worst_fixed_density_rhs_no_dv:?} withDV={max_fixed_density_rhs_diff_dv:.3e} worstDV={worst_fixed_density_rhs_dv:?}"
            );
            println!(
                "Bloch AES fixed-density RHS stages coord {coord}: base={:.3e} scc={:.3e} aes={:.3e} dvBase={:.3e} dvScc={:.3e} dvAes={:.3e} worst={fixed_rhs_stage_worst:?}",
                fixed_rhs_stage_max[0],
                fixed_rhs_stage_max[1],
                fixed_rhs_stage_max[2],
                fixed_rhs_stage_max[3],
                fixed_rhs_stage_max[4],
                fixed_rhs_stage_max[5],
            );
            for &(tag, idx) in &[
                ("coupling_dv", worst_fd_coupling.0),
                ("coupling_no_dv", worst_fd_coupling_no_dv.0),
            ] {
                let fd_dv = if tag == "coupling_dv" {
                    worst_fd_coupling.1
                } else {
                    worst_fd_coupling_no_dv.1
                };
                let kernel = if tag == "coupling_dv" {
                    worst_fd_coupling.2
                } else {
                    worst_fd_coupling_no_dv.2
                };
                let scc_kernel = no_aes_sigma[idx] - problem.diagonal[idx] * amplitudes[idx];
                let aes_kernel_part = full_sigma[idx] - no_aes_sigma[idx];
                let metric_scc_no_dv =
                    rhs_no_dv_no_metric_aes[coord][idx] - rhs_no_dv_base[coord][idx];
                let metric_scc_dv = rhs_dv_no_metric_aes[coord][idx] - rhs_dv_base[coord][idx];
                let metric_aes_no_dv =
                    rhs_no_dv_full[coord][idx] - rhs_no_dv_no_metric_aes[coord][idx];
                let metric_aes_dv = rhs_dv_full[coord][idx] - rhs_dv_no_metric_aes[coord][idx];
                let metric_no_dv = metric_scc_no_dv + metric_aes_no_dv;
                let metric_dv = metric_scc_dv + metric_aes_dv;
                println!(
                    "Bloch AES coupling components coord {coord} {tag} idx={idx}: fd={fd_dv:.12e} kernel={kernel:.12e} sccKernel={scc_kernel:.12e} aesKernel={aes_kernel_part:.12e} kernelMinusMetricNoDV={:.12e} kernelMinusMetricDV={:.12e} metricSccNoDV={metric_scc_no_dv:.12e} metricAesNoDV={metric_aes_no_dv:.12e} metricNoDV={metric_no_dv:.12e} metricSccDV={metric_scc_dv:.12e} metricAesDV={metric_aes_dv:.12e} metricDV={metric_dv:.12e}",
                    kernel - metric_no_dv,
                    kernel - metric_dv,
                );
            }
            for &(tag, idx) in &[("no_dv", worst_full.0), ("dv", worst_dv.0)] {
                let target = full_sigma[idx];
                let no_dv = rhs_no_dv_full[coord][idx];
                let with_dv = rhs_dv_full[coord][idx];
                let metric_scc_no_dv =
                    rhs_no_dv_no_metric_aes[coord][idx] - rhs_no_dv_base[coord][idx];
                let metric_scc_dv = rhs_dv_no_metric_aes[coord][idx] - rhs_dv_base[coord][idx];
                let metric_aes_no_dv =
                    rhs_no_dv_full[coord][idx] - rhs_no_dv_no_metric_aes[coord][idx];
                let metric_aes_dv = rhs_dv_full[coord][idx] - rhs_dv_no_metric_aes[coord][idx];
                println!(
                    "Bloch AES RHS components coord {coord} {tag} idx={idx}: target={target:.12e} noDV={no_dv:.12e} withDV={with_dv:.12e} dVdelta={:.12e} metricSccNoDV={metric_scc_no_dv:.12e} metricAesNoDV={metric_aes_no_dv:.12e} metricSccDV={metric_scc_dv:.12e} metricAesDV={metric_aes_dv:.12e}",
                    with_dv - no_dv
                );
            }
        }
    }

    fn bloch_aes_project_kernel_fock_for_test(
        problem: &BlochCphfProblem<'_>,
        pairs: &[AesCphfPair],
        potential: &AesPotentials,
    ) -> Vec<f64> {
        let n = problem.basis.len();
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for pair in pairs {
                let value = -bloch_aes_fock_pair_from_moments(potential, pair);
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                re[(pair.mu, pair.nu)] += value * phase.cos();
                im[(pair.mu, pair.nu)] += value * phase.sin();
            }
            hermitize_complex_matrix_pair(&mut re, &mut im).unwrap();
            fock_by_point.push((re, im));
        }
        problem
            .labels
            .iter()
            .map(|label| {
                let point = &problem.points[label.point].point;
                let (re, im) = &fock_by_point[label.point];
                let (value_re, _) = bloch_complex_mo_matrix_element(
                    re,
                    im,
                    &point.bands[label.occupied],
                    &point.bands[label.virtual_orbital],
                )
                .unwrap();
                point.kpoint.weight.sqrt() * value_re
            })
            .collect()
    }

    fn rotated_bloch_problem_points_for_test(
        problem: &BlochCphfProblem<'_>,
        label_idx: usize,
        theta: f64,
    ) -> Result<Vec<BlochCphfPoint>> {
        let mut points = problem.points.clone();
        let label = problem.labels[label_idx];
        let point = &mut points[label.point].point;
        let occ = point.bands[label.occupied].clone();
        let virt = point.bands[label.virtual_orbital].clone();
        let c = theta.cos();
        let s = theta.sin();
        for mu in 0..occ.coeff_re.len() {
            point.bands[label.occupied].coeff_re[mu] = c * occ.coeff_re[mu] + s * virt.coeff_re[mu];
            point.bands[label.occupied].coeff_im[mu] = c * occ.coeff_im[mu] + s * virt.coeff_im[mu];
            point.bands[label.virtual_orbital].coeff_re[mu] =
                c * virt.coeff_re[mu] - s * occ.coeff_re[mu];
            point.bands[label.virtual_orbital].coeff_im[mu] =
                c * virt.coeff_im[mu] - s * occ.coeff_im[mu];
        }
        Ok(points)
    }

    fn bloch_aes_ground_multipoles_from_problem_points_for_test(
        system: &PeriodicSystem,
        pairs: &[AesCphfPair],
        points: &[BlochCphfPoint],
    ) -> Result<Vec<AtomicMultipole>> {
        let mut out = zero_multipoles(system.atoms.len());
        for point in points {
            for band in &point.point.bands {
                let wocc = point.point.kpoint.weight * band.occupation;
                if wocc.abs() <= 1.0e-14 {
                    continue;
                }
                for pair in pairs {
                    let phase = bloch_phase(point.point.kpoint, pair.offset);
                    let (rho_re, rho_im) = complex_mo_outer_element(band, band, pair.mu, pair.nu);
                    let rho = wocc * (rho_re * phase.cos() - rho_im * phase.sin());
                    // Ket-referenced CAMM convention (matches the validated
                    // `kpoint_mulliken_and_multipoles`); was bra_atom.
                    accumulate_pair_multipoles_on_atom(&mut out, pair.ket_atom, pair, rho)?;
                }
            }
        }
        finalize_transition_multipoles(&mut out);
        Ok(out)
    }

    fn bloch_aes_ground_multipoles_with_reference_for_test(
        system: &PeriodicSystem,
        basis: &BasisSet,
        pairs: &[AesCphfPair],
        points: &[BlochCphfPoint],
    ) -> Result<Vec<AtomicMultipole>> {
        let nat = system.atoms.len();
        let mut atomic_populations = vec![0.0_f64; nat];
        let mut dip = vec![Vec3::zero(); nat];
        let mut quad = vec![Quadrupole::default(); nat];
        for point in points {
            for band in &point.point.bands {
                let wocc = point.point.kpoint.weight * band.occupation;
                if wocc.abs() <= 1.0e-14 {
                    continue;
                }
                for pair in pairs {
                    let phase = bloch_phase(point.point.kpoint, pair.offset);
                    let (rho_re, rho_im) = complex_mo_outer_element(band, band, pair.mu, pair.nu);
                    let rho = wocc * (rho_re * phase.cos() - rho_im * phase.sin());
                    if rho.abs() <= 1.0e-30 {
                        continue;
                    }
                    // Ket-referenced CAMM convention (matches the validated
                    // `kpoint_mulliken_and_multipoles`); was bra_atom.
                    let atom = pair.ket_atom;
                    let m = pair.moments;
                    atomic_populations[atom] += rho * m[0];
                    dip[atom].x -= rho * m[1];
                    dip[atom].y -= rho * m[2];
                    dip[atom].z -= rho * m[3];
                    quad[atom].xx -= rho * m[4];
                    quad[atom].xy -= rho * m[5];
                    quad[atom].yy -= rho * m[6];
                    quad[atom].xz -= rho * m[7];
                    quad[atom].yz -= rho * m[8];
                    quad[atom].zz -= rho * m[9];
                }
            }
        }
        Ok((0..nat)
            .map(|atom| {
                AtomicMultipole::new(
                    basis.reference_electrons[atom] - atomic_populations[atom],
                    dip[atom],
                    quad[atom].gfn2_traceless(),
                )
            })
            .collect())
    }

    fn finite_difference_multipoles_for_test(
        plus: &[AtomicMultipole],
        minus: &[AtomicMultipole],
        denom: f64,
    ) -> Vec<AtomicMultipole> {
        plus.iter()
            .zip(minus.iter())
            .map(|(p, m)| AtomicMultipole {
                charge: (p.charge - m.charge) / denom,
                dipole: (p.dipole - m.dipole) / denom,
                quadrupole: Quadrupole {
                    xx: (p.quadrupole.xx - m.quadrupole.xx) / denom,
                    xy: (p.quadrupole.xy - m.quadrupole.xy) / denom,
                    yy: (p.quadrupole.yy - m.quadrupole.yy) / denom,
                    xz: (p.quadrupole.xz - m.quadrupole.xz) / denom,
                    yz: (p.quadrupole.yz - m.quadrupole.yz) / denom,
                    zz: (p.quadrupole.zz - m.quadrupole.zz) / denom,
                },
            })
            .collect()
    }

    fn max_atomic_multipole_diff_for_test(a: &[AtomicMultipole], b: &[AtomicMultipole]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                (x.charge - y.charge)
                    .abs()
                    .max((x.dipole - y.dipole).norm())
                    .max((x.quadrupole.xx - y.quadrupole.xx).abs())
                    .max((x.quadrupole.xy - y.quadrupole.xy).abs())
                    .max((x.quadrupole.yy - y.quadrupole.yy).abs())
                    .max((x.quadrupole.xz - y.quadrupole.xz).abs())
                    .max((x.quadrupole.yz - y.quadrupole.yz).abs())
                    .max((x.quadrupole.zz - y.quadrupole.zz).abs())
            })
            .fold(0.0_f64, f64::max)
    }

    fn water_pbc_system_bohr() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(14.0 * b, 0.0, 0.0),
                Vec3::new(0.0, 14.0 * b, 0.0),
                Vec3::new(0.0, 0.0, 14.0 * b),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(7.0 * b, 6.9946992696 * b, 7.0 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(7.7623785517 * b, 7.5886503652 * b, 7.0 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(6.2376214483 * b, 7.5886503652 * b, 7.0 * b),
                },
            ],
            Some(lattice),
        )
    }

    fn add_axis(position: &mut Vec3, axis: usize, delta: f64) {
        match axis {
            0 => position.x += delta,
            1 => position.y += delta,
            2 => position.z += delta,
            _ => unreachable!(),
        }
    }

    fn param_path() -> PathBuf {
        if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
    }

    fn kpoint_response_fd_for_test(
        plus: &KPointGradientBands,
        minus: &KPointGradientBands,
        nbasis: usize,
        step: f64,
    ) -> KPointAoResponse {
        let plus = kpoint_bands_as_response_for_test(plus, nbasis);
        let minus = kpoint_bands_as_response_for_test(minus, nbasis);
        let mut points = Vec::with_capacity(plus.points.len());
        for (p, m) in plus.points.iter().zip(minus.points.iter()) {
            let mut point = KPointAoResponsePoint {
                kpoint: p.kpoint,
                density_re: p.density_re.clone(),
                density_im: p.density_im.clone(),
                spin_density_re: Matrix::zeros(nbasis, nbasis),
                spin_density_im: Matrix::zeros(nbasis, nbasis),
                energy_weighted_re: p.energy_weighted_re.clone(),
                energy_weighted_im: p.energy_weighted_im.clone(),
            };
            for idx in 0..point.density_re.as_slice().len() {
                point.density_re.as_mut_slice()[idx] =
                    (p.density_re.as_slice()[idx] - m.density_re.as_slice()[idx]) / (2.0 * step);
                point.density_im.as_mut_slice()[idx] =
                    (p.density_im.as_slice()[idx] - m.density_im.as_slice()[idx]) / (2.0 * step);
                point.energy_weighted_re.as_mut_slice()[idx] =
                    (p.energy_weighted_re.as_slice()[idx] - m.energy_weighted_re.as_slice()[idx])
                        / (2.0 * step);
                point.energy_weighted_im.as_mut_slice()[idx] =
                    (p.energy_weighted_im.as_slice()[idx] - m.energy_weighted_im.as_slice()[idx])
                        / (2.0 * step);
            }
            points.push(point);
        }
        KPointAoResponse { points }
    }

    fn kpoint_bands_as_response_for_test(
        bands: &KPointGradientBands,
        nbasis: usize,
    ) -> KPointAoResponse {
        let mut points = Vec::with_capacity(bands.closed_or_common.len());
        for point in &bands.closed_or_common {
            let mut density_re = Matrix::zeros(nbasis, nbasis);
            let mut density_im = Matrix::zeros(nbasis, nbasis);
            let mut energy_weighted_re = Matrix::zeros(nbasis, nbasis);
            let mut energy_weighted_im = Matrix::zeros(nbasis, nbasis);
            for band in &point.bands {
                if band.occupation.abs() <= 1.0e-14 {
                    continue;
                }
                for mu in 0..nbasis {
                    for nu in 0..nbasis {
                        let re = band.coeff_re[mu] * band.coeff_re[nu]
                            + band.coeff_im[mu] * band.coeff_im[nu];
                        let im = band.coeff_re[mu] * band.coeff_im[nu]
                            - band.coeff_im[mu] * band.coeff_re[nu];
                        density_re[(mu, nu)] += band.occupation * re;
                        density_im[(mu, nu)] += band.occupation * im;
                        energy_weighted_re[(mu, nu)] += band.occupation * band.energy * re;
                        energy_weighted_im[(mu, nu)] += band.occupation * band.energy * im;
                    }
                }
            }
            points.push(KPointAoResponsePoint {
                kpoint: point.kpoint,
                density_re,
                density_im,
                spin_density_re: Matrix::zeros(nbasis, nbasis),
                spin_density_im: Matrix::zeros(nbasis, nbasis),
                energy_weighted_re,
                energy_weighted_im,
            });
        }
        KPointAoResponse { points }
    }

    fn project_bloch_amplitudes_for_test(
        problem: &BlochCphfProblem<'_>,
        response: &KPointAoResponse,
    ) -> Result<Vec<f64>> {
        if response.points.len() != problem.points.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch test projection point count mismatch".to_string(),
            ));
        }
        let mut amplitudes = Vec::with_capacity(problem.len());
        let mut max_imag = 0.0_f64;
        for label in &problem.labels {
            let point = &problem.points[label.point].point;
            let resp = &response.points[label.point];
            let occupied = &point.bands[label.occupied];
            let virtual_orbital = &point.bands[label.virtual_orbital];
            let (s_occ_re, s_occ_im) = bloch_complex_matvec(
                &point.matrices.overlap.re,
                &point.matrices.overlap.im,
                &occupied.coeff_re,
                &occupied.coeff_im,
            )?;
            let (s_virt_re, s_virt_im) = bloch_complex_matvec(
                &point.matrices.overlap.re,
                &point.matrices.overlap.im,
                &virtual_orbital.coeff_re,
                &virtual_orbital.coeff_im,
            )?;
            let (d_s_occ_re, d_s_occ_im) =
                bloch_complex_matvec(&resp.density_re, &resp.density_im, &s_occ_re, &s_occ_im)?;
            let mut value_re = 0.0_f64;
            let mut value_im = 0.0_f64;
            for mu in 0..s_virt_re.len() {
                value_re += s_virt_re[mu] * d_s_occ_re[mu] + s_virt_im[mu] * d_s_occ_im[mu];
                value_im += s_virt_re[mu] * d_s_occ_im[mu] - s_virt_im[mu] * d_s_occ_re[mu];
            }
            max_imag = max_imag.max(value_im.abs());
            let occ_diff = occupied.occupation - virtual_orbital.occupation;
            amplitudes.push(point.kpoint.weight.sqrt() * value_re / occ_diff);
        }
        if max_imag > 1.0e-6 {
            println!("Bloch FD amplitude projection max_imag={max_imag:.3e}");
        }
        Ok(amplitudes)
    }

    fn max_kpoint_response_diff_for_test(a: &KPointAoResponse, b: &KPointAoResponse) -> (f64, f64) {
        let mut density = 0.0_f64;
        let mut weighted = 0.0_f64;
        for (pa, pb) in a.points.iter().zip(b.points.iter()) {
            density = density.max(pa.density_re.max_abs_diff(&pb.density_re));
            density = density.max(pa.density_im.max_abs_diff(&pb.density_im));
            weighted = weighted.max(pa.energy_weighted_re.max_abs_diff(&pb.energy_weighted_re));
            weighted = weighted.max(pa.energy_weighted_im.max_abs_diff(&pb.energy_weighted_im));
        }
        (density, weighted)
    }
}
