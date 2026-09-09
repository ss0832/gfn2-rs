// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled-perturbed SCF helpers for real Gamma-point response equations.
//!
//! This module provides the response-space pieces needed by a future full
//! electronic Hessian: occupied-virtual indexing, RHS construction, SCC
//! coupling matrix-vector products, a small CG solver, and response densities.

use crate::aes::{ewald_aes_potentials, AesPotentials};
use crate::basis::{AOBasisFunction, BasisSet, EV_TO_HARTREE};
use crate::electronic::{KPointAoResponse, KScfBand};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_bound, contracted_pair_with_derivatives};
use crate::lattice::ImageOffset;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, EwaldOptions};
use crate::multipole::AtomicMultipole;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

mod bloch;
mod gamma;
mod rhs_gamma;
mod solver;
mod spin_bloch;
mod spin_gamma;

pub(crate) use spin_gamma::{
    prepared_channel_occupations, solve_spin_gamma_cartesian_cphf, spin_band_energy_gradient,
    spin_occupations_are_fractional, spin_shell_kernel,
};
/// Two-channel spin CPHF reference data and the PARAMETER-direction relaxed
/// response built on it. Public for the same reason as the closed-shell
/// [`solve_gamma_parameter_cphf_relaxed_response`]: an open-shell reference
/// driven through the closed-shell parameter solver is silently mis-assembled
/// (singly occupied orbitals counted as occupied, beta doubly-to-singly
/// rotations dropped), so this is the entry point an open-shell caller must
/// reach for.
pub use spin_gamma::{solve_spin_gamma_parameter_cphf_relaxed_response, SpinChannelRef};
/// Two-channel (spin-polarized) Bloch Cartesian CPHF and the DIRECT band-gap
/// derivatives the spin-polarized k-point TD-GFN2 gradient contracts.
pub(crate) use spin_bloch::{solve_spin_bloch_cartesian_cphf, spin_bloch_band_gap_gradients_for_labels};

pub use gamma::solve_gamma_cartesian_cphf_response;
pub use rhs_gamma::gamma_ao_derivative_matrices;
pub use solver::{
    apply_orbital_gap_matrix, apply_scc_coupling_matrix, assemble_hessian_pulay_response,
    cphf_matvec, cphf_rhs_vector, response_density, response_energy_weighted_density, solve_cphf,
    solve_cphf_preconditioned, solve_cphf_with_deflation, solve_cphf_with_options,
    transition_shell_charges,
};
// The occupied-metric halves of a response. The geometric solver applies them
// internally; a caller driving the PARAMETER-direction solve with a non-zero
// overlap perturbation (only `shell.exp` moves the basis) has to apply them
// itself, so they are reachable outside `solver`.
pub(crate) use solver::{
    add_occupied_metric_density_response, add_occupied_metric_energy_weighted_response,
};

pub(crate) use bloch::{
    bloch_band_gap_gradients_for_labels, solve_bloch_cartesian_cphf_hessian_response,
    solve_bloch_finite_temperature_cphf_response,
};
// The `q = 0` Bloch derivative matrices and the problem they are built on:
// the oracle the `q != 0` bare-perturbation builder in `dfpt` reduces to.
#[cfg(test)]
pub(crate) use bloch::bloch_cartesian_ao_derivative_matrices;
pub(crate) use bloch::BlochCphfProblem;
pub(crate) use gamma::{
    gamma_aes_response_focks_for_coordinates,
    gamma_aes_response_multipoles_and_focks_for_coordinates,
    solve_gamma_cartesian_cphf_hessian_response, solve_gamma_finite_temperature_cphf_response,
};

// Reached only by the `crate::hessian` regression tests, which keep using the
// historical `crate::cphf::` paths for these two entry points.
#[cfg(test)]
pub(crate) use gamma::solve_gamma_cartesian_cphf_response_impl;
#[cfg(test)]
pub(crate) use solver::assemble_hessian_response_from_rhs;

use self::bloch::{bloch_label_fock_projection, bloch_phase, hermitize_complex_matrix_pair};
use self::rhs_gamma::ao_derivative_tasks;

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
// pub(crate) for the module split; the fields are pub(crate) so the `q != 0`
// perturbation builder in `dfpt` can pin its `q = 0` reduction against these
// matrices element for element.
pub(crate) struct BlochAoDerivativeMatrices {
    pub(crate) h0_deriv_re: Matrix,
    pub(crate) h0_deriv_im: Matrix,
    pub(crate) overlap_deriv_re: Matrix,
    pub(crate) overlap_deriv_im: Matrix,
}

pub(crate) use gamma::solve_gamma_parameter_cphf_response;
/// The COMPLETE parameter-direction response (see its own documentation for
/// what [`solve_gamma_parameter_cphf_response`] leaves to the caller). Public
/// because a non-zero overlap perturbation makes the incomplete entry point a
/// silent trap, and this is the one a new caller should reach for.
pub use gamma::solve_gamma_parameter_cphf_relaxed_response;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CphfDerivativePotential<'a> {
    pub(crate) ao_scalar_potential: Option<&'a [f64]>,
    pub(crate) ao_scalar_potential_derivatives: Option<&'a [Vec<f64>]>,
    pub(crate) cn_h0_derivatives: Option<&'a [Vec<f64>]>,
    pub(crate) aes_potential: Option<&'a AesPotentials>,
    pub(crate) aes_potential_derivatives: Option<&'a [AesPotentials]>,
    pub(crate) aes_response: Option<CphfAesResponseOptions>,
}

/// Controls for the AES induced-multipole response operator inside the CPHF
/// matrix-vector product.
///
/// `pub` (rather than `pub(crate)`) because it is an argument of the public
/// [`solve_gamma_parameter_cphf_relaxed_response`]; every field is a public
/// model type.
#[derive(Clone, Copy, Debug)]
pub struct CphfAesResponseOptions {
    pub ewald: EwaldOptions,
    pub charged_cell: ChargedCellTreatment,
    pub damping_cutoff: f64,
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
// pub(crate) for the module split
pub(crate) struct AoDerivativeTask {
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    translation: Vec3,
}

#[derive(Clone, Copy, Debug)]
// pub(crate) for the module split
pub(crate) struct AesCphfPair {
    mu: usize,
    nu: usize,
    bra_atom: usize,
    ket_atom: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct GammaAesCphfKernel<'a> {
    system: &'a PeriodicSystem,
    params: &'a Gfn2Parameters,
    options: CphfAesResponseOptions,
    pairs: Vec<AesCphfPair>,
    mos: &'a Matrix,
    orbital_pairs: Vec<(usize, usize)>,
    transitions: Vec<Vec<AtomicMultipole>>,
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct BlochAesCphfKernel<'a> {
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
pub(crate) struct BlochCartesianCphfHessianResult {
    pub(crate) ao_responses: Vec<KPointAoResponse>,
    pub(crate) shell_charge_responses: Vec<Vec<f64>>,
    /// Orbital-relaxation and metric halves of `shell_charge_responses`.
    ///
    /// Dead in a non-test build and live in a test one: `hessian::tests` is the
    /// only reader, separating the two contributions against their own finite
    /// differences. The `allow` sits on the FIELDS, not on the struct — a
    /// struct-level one (which is what this was) also hides every field added
    /// later, and the other nine here are all live.
    #[allow(dead_code)]
    pub(crate) orbital_shell_charge_responses: Vec<Vec<f64>>,
    #[allow(dead_code)]
    pub(crate) metric_shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) aes_multipole_responses: Vec<Vec<AtomicMultipole>>,
    pub(crate) band_response_hessian: Matrix,
    pub(crate) rhs_response_hessian: Matrix,
    /// Per-coordinate CPHF solutions in the realified label space, plus the
    /// label list they refer to (the k-point TD direct gradient rebuilds
    /// per-k orbital rotations from them).
    pub(crate) solutions: Vec<CphfSolution>,
    pub(crate) labels: Vec<bloch::BlochCphfLabel>,
    pub converged: bool,
    pub max_residual_norm: f64,
}

/// Orbital-energy separation (Hartree) below which a pair of states is treated as
/// degenerate.  Below this the finite-temperature difference quotients
/// `(f_r - f_s)/(eps_r - eps_s)` are replaced by their smooth analytic limits
/// (the Fermi-Dirac derivative `df/deps`, proportional to `1/kT`) so the 0/0 does
/// not blow up.  The quotient and its limit agree to O(Delta eps^2) at the
/// switch, so the response is continuous through degeneracies.
const FT_DEGENERACY_TOL: f64 = 1.0e-9;

/// Whether an occupation vector counts a SPATIAL orbital or a single SPIN
/// CHANNEL.
///
/// This is not bookkeeping: it selects the Fermi-Dirac occupation derivative,
/// and the two differ **by a factor of two at the same physical filling**. A
/// spatial orbital holds `f in [0, 2]` and a channel holds `f in [0, 1]`, so a
/// half-filled level is `f = 1` on one scale and `f = 0.5` on the other; feeding
/// channel occupations to the spatial derivative would double every occupation
/// response in the Mermin CPHF, silently and everywhere.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OccupationScale {
    /// Closed-shell spatial orbitals, `f = 2/(1+exp((eps-mu)/kT))` in `[0, 2]`.
    Spatial,
    /// One spin channel, `f = 1/(1+exp((eps-mu)/kT))` in `[0, 1]`.
    Channel,
}

impl OccupationScale {
    /// Occupation of a fully filled level on this scale.
    pub(crate) fn full_occupation(self) -> f64 {
        match self {
            Self::Spatial => 2.0,
            Self::Channel => 1.0,
        }
    }

    /// Fermi-Dirac occupation derivative `df/deps` at temperature `kt`
    /// (Hartree).
    ///
    /// For `f = n/(1+exp((eps-mu)/kT))` with `n` the full occupation this is
    /// exactly `-f(n-f)/(n kT) <= 0`: it vanishes for fully empty and fully
    /// filled states (no occupation response) and grows like `1/kT` near half
    /// filling. `Spatial` reproduces `-f(2-f)/(2 kT)` and `Channel` gives
    /// `-f(1-f)/kT`.
    pub(crate) fn occupation_derivative(self, occ: f64, kt: f64) -> f64 {
        let n = self.full_occupation();
        -occ * (n - occ) / (n * kt)
    }
}

/// Spatial-orbital Fermi-Dirac occupation derivative `df/deps` for occupation
/// `f in [0, 2]` at temperature `kt` (Hartree).  For `f = 2/(1+exp((eps-mu)/kT))`
/// this is exactly `-f(2-f)/(2 kT) <= 0`; it vanishes for fully empty/filled
/// states (no occupation response) and grows like `1/kT` near half filling.
///
/// Thin alias for [`OccupationScale::Spatial`]; the spin-channel counterpart is
/// [`OccupationScale::Channel`], which is NOT the same function.
pub(crate) fn fermi_dirac_occupation_derivative(occ: f64, kt: f64) -> f64 {
    OccupationScale::Spatial.occupation_derivative(occ, kt)
}

/// `(w_r - w_s)/(eps_r - eps_s)` with the degenerate-limit guard: within
/// `FT_DEGENERACY_TOL` it returns the supplied analytic midpoint limit
/// `dw/deps` instead of dividing by (nearly) zero.  `w_p` is a per-orbital
/// weight (`f_p` for the density response, `f_p eps_p` for the energy-weighted
/// response).
///
/// Also used by the `q`-point response ([`crate::dfpt`]), whose band-pair
/// weights are the same objects across `(k + q, k)`.
pub(crate) fn weight_difference_quotient(w_r: f64, w_s: f64, e_r: f64, e_s: f64, limit: f64) -> f64 {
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
            let value = bloch_label_fock_projection(re, im, point, label)?;
            out[idx] = point.kpoint.weight.sqrt() * value;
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
            // Real-space weight of this AO pair, `Re[G_{mu,nu} e^{i phi}]`, with
            // `G` the label's own Hermitian transition density:
            //   `R+`: G = a + b        ->  Re[G e^{i phi}] = rho_re cos - rho_im sin
            //   `R-`: G = i( a - b )   ->  Re[G e^{i phi}] = -rho_im cos - rho_re sin
            // where `a = conj(c_i[mu]) c_a[nu]`, `b = conj(c_a[mu]) c_i[nu]` and
            // `rho` is the symmetric or antisymmetric combination accordingly.
            // Using the same weight here and in `apply` is what keeps the AES
            // block of the CPHF kernel symmetric.
            let (rho_re, rho_im) = if label.imaginary {
                complex_antisymmetric_mo_outer_element(
                    occupied,
                    virtual_orbital,
                    pair.mu,
                    pair.nu,
                )
            } else {
                complex_symmetric_mo_outer_element(occupied, virtual_orbital, pair.mu, pair.nu)
            };
            let folded = if label.imaginary {
                -rho_im * phase.cos() - rho_re * phase.sin()
            } else {
                rho_re * phase.cos() - rho_im * phase.sin()
            };
            let rho = occ_diff * scale * folded;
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

/// The `R-` partner of [`complex_symmetric_mo_outer_element`]: `a - b`, whose
/// `i` multiple is the Hermitian antisymmetric transition density
/// `i(|a><i| - |i><a|)`.
fn complex_antisymmetric_mo_outer_element(
    left: &KScfBand,
    right: &KScfBand,
    row: usize,
    col: usize,
) -> (f64, f64) {
    let (a_re, a_im) = complex_mo_outer_element(left, right, row, col);
    let (b_re, b_im) = complex_mo_outer_element(right, left, row, col);
    (a_re - b_re, a_im - b_im)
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
        si.atom_index,
        si.z,
        sj.atom_index,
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
        params,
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
        si.atom_index,
        si.z,
        sj.atom_index,
        sj.z,
        si.angular,
        sj.angular,
        si.is_valence,
        sj.is_valence,
    )?;
    let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
    let (poly, _, _) = shell_poly_factor_derivative(
        params,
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

// The Wolfsberg/EN H0 scaling is shared with every other path (and carries
// the NN-xTB per-atom electronegativity overlay through the atom indices).
use crate::electronic::h0_scaling;

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

#[allow(clippy::too_many_arguments)]
fn shell_poly_factor_derivative(
    params: &crate::params::Gfn2Parameters,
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
    // Per-atom `atom.arad` overlay when installed, else the table.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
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
mod tests;
