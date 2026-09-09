// SPDX-License-Identifier: GPL-3.0-or-later
//! TD-GFN2 building blocks.
//!
//! Dense and Davidson solvers share the same TD-DFTB-style transition-charge
//! response kernel. The direct predecessor is the Mulliken-transition-charge
//! TD-DFTB implementation of Niehaus et al., Phys. Rev. B 63, 085108 (2001).
//!
//! Singlet and triplet channels do not require an explicit exchange term in
//! this GFN2-xTB response model. For spin-polarized spGFN2 references, the
//! spin-adapted amplitudes are assembled from alpha/beta spin-conserving
//! channels as
//!
//! ```text
//! X^S = (X^alpha + X^beta) / sqrt(2)
//! X^T = (X^alpha - X^beta) / sqrt(2)
//! ```
//!
//! The electronic-result driver `solve_spin_conserving_open_shell_tda_from_electronic`
//! is kept for the existing CLI path; `solve_spin_adapted_td_gfn2` exposes the
//! explicit spin-adaptation step once alpha/beta channel results are available.

use crate::basis::BasisSet;
use crate::cphf::{CphfOptions, CphfSolution, CphfSpace};
use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::native_gradient::{NativeAnalyticGradientOptions, NativeAnalyticGradientResult};

mod davidson;
mod gamma_states;
mod gradient;
mod kpoint_states;
mod sigma;
pub(crate) use sigma::closed_shell_tda_sigma_vectors_precomputed;

pub use davidson::{solve_tda_davidson, solve_tda_davidson_with_amplitudes, solve_tda_dense};
pub use gamma_states::{
    solve_spin_adapted_td_gfn2,
    solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes,
    solve_spin_conserving_open_shell_tda_from_electronic, solve_tda_from_electronic,
    solve_tda_from_electronic_with_amplitudes,
};
pub use gradient::{
    solve_tda_z_vector, td_gfn2_excited_state_gradient, td_gfn2_excited_state_gradient_from_ground,
    tda_relaxed_density_matrices, tda_unrelaxed_ao_density, tda_unrelaxed_density_blocks,
};
pub use kpoint_states::{
    solve_kpoint_gap_tda_from_electronic, solve_kpoint_td_gfn2_from_electronic,
    solve_kpoint_td_gfn2_from_electronic_with_amplitudes,
};
pub use sigma::{tda_sigma_vectors, tda_triplet_sigma_vectors};

// Reached only by the `crate::hessian` regression tests, which keep using the
// historical `crate::tda::` path for this helper.
#[cfg(test)]
pub(crate) use gradient::td_cn_h0_cartesian_derivatives;

#[derive(Clone, Copy, Debug)]
pub struct TdaOptions {
    pub n_states: usize,
    pub n_guess_multiplier: usize,
    pub davidson_tol: f64,
    pub max_davidson_iter: usize,
    pub spin_adaptation: TdaSpinAdaptation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TdaSpinAdaptation {
    SpinConserving,
    Singlet,
    Triplet,
    Multiplicity(usize),
}

impl TdaSpinAdaptation {
    pub fn label(self) -> String {
        match self {
            Self::SpinConserving => "spin-conserving".to_string(),
            Self::Singlet => "singlet".to_string(),
            Self::Triplet => "triplet".to_string(),
            Self::Multiplicity(m) => format!("multiplicity:{m}"),
        }
    }

    pub fn target_multiplicity(self) -> Option<usize> {
        match self {
            Self::SpinConserving => None,
            Self::Singlet => Some(1),
            Self::Triplet => Some(3),
            Self::Multiplicity(m) => Some(m),
        }
    }

    pub(crate) fn closed_shell_channel(self) -> Result<ClosedShellSpinChannel> {
        match self.target_multiplicity() {
            None | Some(1) => Ok(ClosedShellSpinChannel::Singlet),
            Some(3) => Ok(ClosedShellSpinChannel::Triplet),
            Some(m) => Err(Gfn2Error::InvalidInput(format!(
                "closed-shell single-reference TD-GFN2 has no spin-pure single-excitation subspace for multiplicity {m}; supported closed-shell target multiplicities are 1 and 3"
            ))),
        }
    }
}

impl std::str::FromStr for TdaSpinAdaptation {
    type Err = Gfn2Error;

    fn from_str(value: &str) -> Result<Self> {
        let normalized = value.trim().to_ascii_lowercase();
        if let Some(rest) = normalized
            .strip_prefix("multiplicity:")
            .or_else(|| normalized.strip_prefix("multiplicity="))
            .or_else(|| normalized.strip_prefix("mult:"))
            .or_else(|| normalized.strip_prefix("mult="))
        {
            let multiplicity = rest.parse::<usize>().map_err(|_| {
                Gfn2Error::InvalidInput(format!("invalid TD-GFN2 spin multiplicity '{value}'"))
            })?;
            if multiplicity == 0 {
                return Err(Gfn2Error::InvalidInput(
                    "TD-GFN2 spin multiplicity must be positive".to_string(),
                ));
            }
            return Ok(Self::Multiplicity(multiplicity));
        }
        if let Some(rest) = normalized.strip_prefix('m') {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                let multiplicity = rest.parse::<usize>().map_err(|_| {
                    Gfn2Error::InvalidInput(format!("invalid TD-GFN2 spin multiplicity '{value}'"))
                })?;
                if multiplicity == 0 {
                    return Err(Gfn2Error::InvalidInput(
                        "TD-GFN2 spin multiplicity must be positive".to_string(),
                    ));
                }
                return Ok(Self::Multiplicity(multiplicity));
            }
        }
        match normalized.as_str() {
            "spin-conserving" | "spin_conserving" | "conserving" | "sc" | "none" => {
                Ok(Self::SpinConserving)
            }
            "singlet" | "s" => Ok(Self::Singlet),
            "triplet" | "t" => Ok(Self::Triplet),
            "doublet" => Ok(Self::Multiplicity(2)),
            "quartet" => Ok(Self::Multiplicity(4)),
            "quintet" => Ok(Self::Multiplicity(5)),
            "sextet" => Ok(Self::Multiplicity(6)),
            "septet" => Ok(Self::Multiplicity(7)),
            other => Err(Gfn2Error::InvalidInput(format!(
                "invalid TD-GFN2 spin adaptation '{other}', expected spin-conserving, singlet, triplet, doublet, quartet, or multiplicity:N"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClosedShellSpinChannel {
    Singlet,
    Triplet,
}

impl Default for TdaOptions {
    fn default() -> Self {
        Self {
            n_states: 5,
            n_guess_multiplier: 4,
            davidson_tol: 1.0e-5,
            max_davidson_iter: 100,
            spin_adaptation: TdaSpinAdaptation::SpinConserving,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TdaState {
    pub excitation_energy: f64,
    pub oscillator_strength: f64,
    pub transition_dipole: Vec3,
    pub dominant_excitations: Vec<(usize, usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct TdaResult {
    pub states: Vec<TdaState>,
    pub n_iterations: usize,
    pub converged: bool,
}

#[derive(Clone, Debug)]
pub struct TdaResultWithAmplitudes {
    pub result: TdaResult,
    /// TDA eigenvectors X^I in the CPHF occupied-virtual pair order.
    pub amplitudes: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct TdGfn2GradientOptions {
    pub gradient: NativeAnalyticGradientOptions,
    pub tda: TdaOptions,
    pub cphf: CphfOptions,
    pub state_index: usize,
}

impl Default for TdGfn2GradientOptions {
    fn default() -> Self {
        Self {
            gradient: NativeAnalyticGradientOptions::default(),
            tda: TdaOptions::default(),
            cphf: CphfOptions::default(),
            state_index: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TdGfn2ExcitedStateGradientResult {
    pub ground_state: NativeAnalyticGradientResult,
    pub td_result: TdaResultWithAmplitudes,
    pub state_index: usize,
    pub state: TdaState,
    pub z_vector: CphfSolution,
    pub relaxed_density: Matrix,
    pub density_response: Matrix,
    pub energy_weighted_response: Matrix,
    pub excitation_energy: f64,
    pub total_energy: f64,
    pub excitation_gradient: Vec<Vec3>,
    pub gradient: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    pub stress: [[f64; 3]; 3],
    pub max_gradient: f64,
}

pub(crate) fn orbital_gaps_for_space(space: &CphfSpace, orbital_energies: &[f64]) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        if i >= orbital_energies.len() || a >= orbital_energies.len() {
            return Err(Gfn2Error::InvalidInput(
                "TDA orbital energy dimension mismatch".to_string(),
            ));
        }
        out.push(orbital_energies[a] - orbital_energies[i]);
    }
    Ok(out)
}

fn axpy(out: &mut [f64], x: &[f64], alpha: f64) {
    for (dst, &src) in out.iter_mut().zip(x.iter()) {
        *dst += alpha * src;
    }
}

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(&a, &b)| a * b).sum()
}

fn vector_norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

fn matrix_difference(lhs: &Matrix, rhs: &Matrix) -> Result<Matrix> {
    if lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols() {
        return Err(Gfn2Error::InvalidInput(
            "matrix difference shape mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(lhs.rows(), lhs.cols());
    for (dst, (&a, &b)) in out
        .as_mut_slice()
        .iter_mut()
        .zip(lhs.as_slice().iter().zip(rhs.as_slice().iter()))
    {
        *dst = a - b;
    }
    Ok(out)
}

fn matrix_sum(lhs: &Matrix, rhs: &Matrix) -> Result<Matrix> {
    if lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols() {
        return Err(Gfn2Error::InvalidInput(
            "matrix sum shape mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(lhs.rows(), lhs.cols());
    for (dst, (&a, &b)) in out
        .as_mut_slice()
        .iter_mut()
        .zip(lhs.as_slice().iter().zip(rhs.as_slice().iter()))
    {
        *dst = a + b;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// pub(crate) for the module split
pub(crate) enum SpinChannel {
    Alpha,
    Beta,
}

fn validate_closed_shell_tda(electronic: &ElectronicResult) -> Result<()> {
    if electronic.unpaired_electrons != 0 {
        return Err(Gfn2Error::InvalidInput(
            "TDA driver currently supports closed-shell singlet references only".to_string(),
        ));
    }
    if electronic
        .alpha_occupations
        .iter()
        .zip(electronic.beta_occupations.iter())
        .any(|(&a, &b)| (a - b).abs() > 1.0e-8)
    {
        return Err(Gfn2Error::InvalidInput(
            "TDA driver requires alpha and beta occupations to match".to_string(),
        ));
    }
    for &occ in &electronic.occupations {
        let closed = occ.abs() <= 1.0e-8 || (occ - 2.0).abs() <= 1.0e-8;
        if !closed {
            return Err(Gfn2Error::InvalidInput(
                "TDA driver requires integer closed-shell occupations; disable electronic temperature".to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_integer_spin_tda(electronic: &ElectronicResult) -> Result<()> {
    for (&alpha, &beta) in electronic
        .alpha_occupations
        .iter()
        .zip(electronic.beta_occupations.iter())
    {
        let alpha_integer = alpha.abs() <= 1.0e-8 || (alpha - 1.0).abs() <= 1.0e-8;
        let beta_integer = beta.abs() <= 1.0e-8 || (beta - 1.0).abs() <= 1.0e-8;
        if !alpha_integer || !beta_integer {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA requires integer alpha/beta occupations; disable electronic temperature"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_open_shell_channel(
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    name: &str,
) -> Result<()> {
    if mos.cols() != occupations.len() || orbital_energies.len() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{name} open-shell TDA MO, occupation, and orbital-energy dimensions differ"
        )));
    }
    for &occ in occupations {
        let integer = occ.abs() <= 1.0e-8 || (occ - 1.0).abs() <= 1.0e-8;
        if !integer {
            return Err(Gfn2Error::InvalidInput(format!(
                "{name} open-shell TDA requires 0/1 occupations"
            )));
        }
    }
    Ok(())
}

fn cphf_space_allow_empty(occupations: &[f64]) -> Result<CphfSpace> {
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    for (idx, &occ) in occupations.iter().enumerate() {
        if !occ.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA occupation is not finite".to_string(),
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
    Ok(CphfSpace {
        occupied,
        virtuals,
        pairs,
    })
}

fn transition_shell_charges_for_space(
    basis: &BasisSet,
    mos: &Matrix,
    space: &CphfSpace,
    overlap: &Matrix,
) -> Result<Vec<Vec<f64>>> {
    if mos.rows() != overlap.rows() || overlap.rows() != overlap.cols() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell transition charge matrix shape mismatch".to_string(),
        ));
    }
    let sc = overlap.matmul(mos)?;
    let mut out = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let mut q = vec![0.0_f64; basis.shells.len()];
        for (shell_idx, shell) in basis.shells.iter().enumerate() {
            let end = shell.first_ao + shell.nao;
            for mu in shell.first_ao..end {
                q[shell_idx] += mos[(mu, i)] * sc[(mu, a)];
            }
        }
        out.push(q);
    }
    Ok(out)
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

/// Precompute the occupied->virtual MO-basis dipole matrix element for every
/// TDA pair (per axis), folding in the `sqrt(occupation)` weight. This is done
/// ONCE so each excited state's transition dipole is an O(n_pairs) dot product
/// over the amplitudes instead of an O(n_pairs * n_ao^2) recomputation of
/// `<i|r|a>` for every state (the dominant cost for many-state TD-GFN2).
struct WeightedMoDipoles {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

fn precompute_weighted_mo_dipoles(
    mos: &Matrix,
    occupations: &[f64],
    space: &CphfSpace,
    dipole_x: &Matrix,
    dipole_y: &Matrix,
    dipole_z: &Matrix,
) -> Result<WeightedMoDipoles> {
    // D_ao . C : column `a` is the AO vector D_ao c_a (O(n_ao^2 * n_mo)).
    let dcx = dipole_x.matmul(mos)?;
    let dcy = dipole_y.matmul(mos)?;
    let dcz = dipole_z.matmul(mos)?;
    let n = mos.rows();
    let mut x = Vec::with_capacity(space.pairs.len());
    let mut y = Vec::with_capacity(space.pairs.len());
    let mut z = Vec::with_capacity(space.pairs.len());
    for &(i, a) in &space.pairs {
        // <i|r|a> = c_i . (D_ao c_a) per axis; weight by sqrt(occ_i).
        let w = occupations[i].sqrt();
        let mut ex = 0.0;
        let mut ey = 0.0;
        let mut ez = 0.0;
        for mu in 0..n {
            let c = mos[(mu, i)];
            ex += c * dcx[(mu, a)];
            ey += c * dcy[(mu, a)];
            ez += c * dcz[(mu, a)];
        }
        x.push(w * ex);
        y.push(w * ey);
        z.push(w * ez);
    }
    Ok(WeightedMoDipoles { x, y, z })
}

fn transition_dipole_from_weighted(amplitudes: &[f64], dipoles: &WeightedMoDipoles) -> Vec3 {
    Vec3 {
        x: dot(amplitudes, &dipoles.x),
        y: dot(amplitudes, &dipoles.y),
        z: dot(amplitudes, &dipoles.z),
    }
}

pub fn dominant_excitations(
    occupations: &[f64],
    amplitudes: &[f64],
    max_items: usize,
) -> Result<Vec<(usize, usize, f64)>> {
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "dominant-excitation vector length mismatch".to_string(),
        ));
    }
    let mut items = space
        .pairs
        .iter()
        .zip(amplitudes.iter())
        .map(|(&(i, a), &c)| (i, a, c))
        .collect::<Vec<_>>();
    items.sort_by(|a, b| {
        b.2.abs()
            .partial_cmp(&a.2.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    items.truncate(max_items);
    Ok(items)
}

#[cfg(test)]
mod tests;
