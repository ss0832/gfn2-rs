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

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::FRAC_1_SQRT_2;

use crate::basis::BasisSet;
use crate::coordination::{coordination_with_derivatives, CoordinationOptions};
use crate::cphf::{
    solve_cphf_preconditioned, solve_cphf_with_deflation,
    solve_gamma_cartesian_cphf_hessian_response, transition_shell_charges, AoDerivativeOptions,
    CphfDerivativePotential, CphfOptions, CphfSolution, CphfSpace,
};
use crate::electronic::{
    kpoint_electronic_response_gradient_stress, reconstruct_kpoint_gradient_bands,
    response_shell_scc_kernel_matrix, ComplexMatrixBlock, ElectronicResult, KPointAoResponse,
    KPointAoResponsePoint, KPointGradientBands, KScfBand, KScfPoint,
};
use crate::error::{Gfn2Error, Result};
use crate::hessian::{
    add_d4_charge_response_kernel, add_third_order_response_kernel,
    cphf_ao_scalar_potential_derivatives, cphf_d4_atomic_potential,
};
use crate::linalg::{
    lowdin_solve_generalized, matrix_vector_product, symmetric_eigen_jacobi, Matrix,
};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{
    electronic_density_response_gradient_stress, native_analytic_gradient,
    shell_resolved_ies_gradient_stress, NativeAnalyticGradientOptions,
    NativeAnalyticGradientResult,
};
use crate::spin::{apply_spin_polarization_fock, spin_polarization_state, SpinPolarizationOptions};
use crate::system::PeriodicSystem;

const TD_CN_DERIV_DIST_EPS: f64 = 1.0e-12;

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

    fn closed_shell_channel(self) -> Result<ClosedShellSpinChannel> {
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
enum ClosedShellSpinChannel {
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

pub fn td_gfn2_excited_state_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: TdGfn2GradientOptions,
) -> Result<TdGfn2ExcitedStateGradientResult> {
    let _profile = crate::profile::scope("td_gfn2.gradient.total");
    let ground = {
        let _profile = crate::profile::scope("td_gfn2.gradient.ground_state_gradient");
        native_analytic_gradient(system, model, options.gradient.clone())?
    };
    td_gfn2_excited_state_gradient_from_ground(system, model, ground, options)
}

pub fn td_gfn2_excited_state_gradient_from_ground(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    ground: NativeAnalyticGradientResult,
    options: TdGfn2GradientOptions,
) -> Result<TdGfn2ExcitedStateGradientResult> {
    let _profile = crate::profile::scope("td_gfn2.gradient.from_ground");
    let electronic = &ground.electronic_result;
    if let Some(mesh) = options.gradient.electronic.kpoint_grid {
        if mesh != [1, 1, 1] {
            return td_gfn2_kpoint_excited_state_gradient_from_ground(
                system, model, ground, options,
            );
        }
    }
    if electronic.unpaired_electrons != 0
        || electronic
            .alpha_occupations
            .iter()
            .zip(electronic.beta_occupations.iter())
            .any(|(&a, &b)| (a - b).abs() > 1.0e-8)
    {
        return td_gfn2_open_shell_excited_state_gradient_from_ground(
            system, model, ground, options,
        );
    }
    validate_closed_shell_tda(electronic)?;
    let td_result = {
        let _profile = crate::profile::scope("td_gfn2.gradient.solve_td");
        solve_tda_from_electronic_with_amplitudes(system, model, electronic, options.tda)?
    };
    if !td_result.result.converged {
        return Err(Gfn2Error::InvalidInput(
            "TD-GFN2 excited-state gradient requires converged TD-GFN2 amplitudes".to_string(),
        ));
    }
    if options.state_index >= td_result.result.states.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "requested TD-GFN2 state {} but only {} state(s) are available",
            options.state_index,
            td_result.result.states.len()
        )));
    }
    let state = td_result.result.states[options.state_index].clone();
    let excitation_energy = state.excitation_energy;
    let amplitudes = &td_result.amplitudes[options.state_index];
    let eig = lowdin_solve_generalized(
        &electronic.fock,
        &electronic.integrals.overlap,
        options.tda.davidson_tol.max(1.0e-12),
    )?;
    let shell_scc_kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    let z_vector = {
        let _profile = crate::profile::scope("td_gfn2.gradient.solve_z_vector");
        solve_tda_z_vector_for_options(
            system,
            model,
            electronic,
            &electronic.basis,
            &shell_scc_kernel,
            &eig.vectors,
            &eig.values,
            &electronic.occupations,
            &electronic.integrals.overlap,
            amplitudes,
            excitation_energy,
            options.tda,
            options.cphf,
            options.gradient.include_d4 && options.gradient.electronic.enable_d4,
        )?
    };
    if !z_vector.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "TD-GFN2 Z-vector did not converge; residual {:.3e}",
            z_vector.residual_norm
        )));
    }
    let coupling_scale = match options.tda.spin_adaptation.closed_shell_channel()? {
        ClosedShellSpinChannel::Singlet => 2.0,
        ClosedShellSpinChannel::Triplet => 0.0,
    };
    let (relaxed_density, energy_weighted_response) = {
        let _profile = crate::profile::scope("td_gfn2.gradient.relaxed_density");
        tda_lagrangian_density_matrices(
            &electronic.basis,
            &shell_scc_kernel,
            &eig.vectors,
            &eig.values,
            &electronic.occupations,
            &electronic.integrals.overlap,
            &electronic.density,
            amplitudes,
            excitation_energy,
            &z_vector.amplitudes,
            coupling_scale,
        )?
    };
    let density_response = matrix_difference(&relaxed_density, &electronic.density)?;
    // The relaxed one-particle difference density above carries the orbital-gap
    // and orbital-relaxation derivatives, but the TDA excitation energy also
    // contains the transition-transition Coulomb coupling `c * P^T K P`, which
    // is two-particle in the amplitudes and cannot be represented by any
    // one-particle response density.  Its explicit nuclear derivative is added
    // here: the kernel-derivative piece as an extra gradient/stress, the
    // transition-charge overlap (Pulay) piece folded into a working copy of the
    // energy-weighted response so the validated `-Tr[W dS]` machinery emits it.
    let mut effective_energy_weighted = energy_weighted_response.clone();
    let (_coupling_gradient, coupling_stress) = {
        let _profile = crate::profile::scope("td_gfn2.gradient.coupling_derivative");
        td_coupling_explicit_gradient_stress(
            system,
            model,
            electronic,
            &shell_scc_kernel,
            &eig.vectors,
            &electronic.occupations,
            amplitudes,
            coupling_scale,
            &mut effective_energy_weighted,
        )?
    };
    let response_gradient = {
        let _profile = crate::profile::scope("td_gfn2.gradient.response_contraction");
        electronic_density_response_gradient_stress(
            system,
            model,
            electronic,
            &options.gradient,
            &density_response,
            &effective_energy_weighted,
        )?
    };
    let direct_gradient = td_direct_tda_gradient(
        system,
        model,
        electronic,
        &options.gradient,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        amplitudes,
        coupling_scale,
        options.cphf,
        options.gradient.include_d4 && options.gradient.electronic.enable_d4,
    )?;
    let mut gradient = ground.gradient.clone();
    for (dst, src) in gradient.iter_mut().zip(direct_gradient.iter()) {
        *dst += *src;
    }
    let mut stress = ground.stress;
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] += response_gradient.stress[a][b] + coupling_stress[a][b];
        }
    }
    let forces = gradient.iter().map(|&g| -g).collect::<Vec<_>>();
    let max_gradient = gradient
        .iter()
        .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
        .fold(0.0, f64::max);
    let total_energy = ground.total_energy + excitation_energy;
    Ok(TdGfn2ExcitedStateGradientResult {
        ground_state: ground,
        td_result,
        state_index: options.state_index,
        state,
        z_vector,
        relaxed_density,
        density_response,
        energy_weighted_response,
        excitation_energy,
        total_energy,
        excitation_gradient: direct_gradient,
        gradient,
        forces,
        stress,
        max_gradient,
    })
}

/// Explicit nuclear-coordinate derivative of the closed-shell TDA
/// transition-transition Coulomb coupling `E_c = c * P^T K P`, where
/// `P_s = sum_{ia} X_{ia} q^{ia}_s` are the state transition shell charges, `K`
/// is the charge-independent second-order SCC shell kernel and `c` is the
/// channel coupling scale (`2` for singlet, `0` for triplet).
///
/// The relaxed one-particle difference density already accounts for the
/// orbital-gap and orbital-relaxation derivatives, but `E_c` is genuinely
/// two-particle in the amplitudes and has no one-particle density
/// representation.  Differentiating it at fixed amplitudes gives:
///
///   * Kernel derivative `c * P^T (dK/dR) P`.  This has the same functional
///     form as the ground-state IES energy gradient `(1/2) q^T (dK/dR) q` with
///     `q -> P`, so it equals `2c` times `shell_resolved_ies_gradient_stress`
///     evaluated with the transition shell charges.  The geometry-independent
///     on-site and third-order IES pieces drop out at fixed charges, leaving
///     exactly the off-diagonal `dgamma/dR` contribution.  This is returned.
///   * Transition-charge overlap (Pulay) derivative.  Because `P_s` is the
///     Mulliken population of the AO transition density
///     `T_{mu,nu} = sum_{ia} X_{ia} (C_{mu i} C_{nu a} + C_{mu a} C_{nu i})`,
///     this term equals `-Tr[M dS/dR]` with `M_{mu,nu} = c (V_mu + V_nu)
///     T_{mu,nu}` and shell potential `V = K P`.  `M` is folded into
///     `energy_weighted_response` so the validated `-Tr[W dS]` overlap-derivative
///     machinery emits it (the closed-shell density response uses `W` only for
///     the Pulay overlap term).
#[allow(clippy::too_many_arguments)]
fn td_coupling_explicit_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    occupations: &[f64],
    amplitudes: &[f64],
    coupling_scale: f64,
    energy_weighted_response: &mut Matrix,
) -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
    let nat = system.atoms.len();
    if coupling_scale == 0.0 {
        return Ok((vec![Vec3::zero(); nat], [[0.0_f64; 3]; 3]));
    }
    let basis = &electronic.basis;
    let n = basis.len();
    let n_shells = basis.shells.len();
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA coupling-gradient amplitude dimension mismatch".to_string(),
        ));
    }
    // State transition shell charges P_s = sum_{ia} X_{ia} q^{ia}_s.
    let transition =
        transition_shell_charges(basis, mos, occupations, &electronic.integrals.overlap)?;
    let mut p_shell = vec![0.0_f64; n_shells];
    for (qia, &amp) in transition.iter().zip(amplitudes.iter()) {
        if amp == 0.0 {
            continue;
        }
        for (s, &q) in qia.iter().enumerate() {
            p_shell[s] += amp * q;
        }
    }
    // Shell potential V = K P, broadcast to AOs.
    let v_shell = matrix_vector_product(shell_scc_kernel, &p_shell)?;
    let mut v_ao = vec![0.0_f64; n];
    for (s, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            v_ao[mu] = v_shell[s];
        }
    }
    // AO transition density T and Pulay weight M_{mu,nu} = c (V_mu + V_nu) T_{mu,nu}.
    let mut transition_density = Matrix::zeros(n, n);
    for (idx, &(i, a)) in space.pairs.iter().enumerate() {
        add_symmetric_mo_outer(&mut transition_density, mos, i, a, amplitudes[idx]);
    }
    for mu in 0..n {
        let vmu = v_ao[mu];
        for nu in 0..n {
            let m = coupling_scale * (vmu + v_ao[nu]) * transition_density[(mu, nu)];
            if m != 0.0 {
                energy_weighted_response[(mu, nu)] += m;
            }
        }
    }
    // Kernel-derivative gradient: c * P^T (dK/dR) P = 2c * (1/2) P^T (dK/dR) P.
    let ies = shell_resolved_ies_gradient_stress(
        system,
        model,
        basis,
        &p_shell,
        model.cutoffs.scc_short_range,
    )?;
    let scale = 2.0 * coupling_scale;
    let gradient = ies.gradient.iter().map(|&g| g * scale).collect::<Vec<_>>();
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = ies.stress[a][b] * scale;
        }
    }
    Ok((gradient, stress))
}

#[allow(clippy::too_many_arguments)]
fn td_direct_orbital_gap_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &NativeAnalyticGradientOptions,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    amplitudes: &[f64],
    cphf_options: CphfOptions,
    include_d4_response: bool,
) -> Result<Vec<Vec3>> {
    let basis = &electronic.basis;
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "direct TD orbital-gap gradient amplitude dimension mismatch".to_string(),
        ));
    }
    let mut kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut kernel, system, model, electronic, include_d4_response)?;
    let d4_shift = cphf_d4_atomic_potential(system, model, electronic, include_d4_response)?;
    let ao_scalar = crate::native_gradient::native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )?;
    let ao_scalar_derivatives =
        cphf_ao_scalar_potential_derivatives(system, model, electronic, include_d4_response)?;
    let cn_h0_derivatives = td_cn_h0_cartesian_derivatives(system, model, options)?;
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: Some(&cn_h0_derivatives),
        aes_potential: None,
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let ao_options = AoDerivativeOptions {
        cutoff: if options.electronic.integral_cutoff > 0.0 {
            options.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: options.electronic.integral_screening.max(0.0),
    };
    let response = solve_gamma_cartesian_cphf_hessian_response(
        system,
        &model.params,
        basis,
        &kernel,
        mos,
        orbital_energies,
        occupations,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )?;
    if !response.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "direct TD orbital-gap CPHF did not converge; residual {:.3e}",
            response.max_residual_norm
        )));
    }
    let n = basis.len();
    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for coord in 0..(3 * system.atoms.len()) {
        let deriv = &response.derivative_matrices[coord];
        let density_response = &response.density_responses[coord];
        let mut f_total = deriv.h0_deriv.clone();
        let shell_response = td_shell_charges_from_density_response(
            basis,
            mos,
            occupations,
            &electronic.integrals.overlap,
            density_response,
            &deriv.overlap_deriv,
        )?;
        let shell_potential = matrix_vector_product(&kernel, &shell_response)?;
        let response_fock =
            td_scalar_response_fock_matrix(basis, &electronic.integrals.overlap, &shell_potential)?;
        for idx in 0..f_total.as_slice().len() {
            f_total.as_mut_slice()[idx] += response_fock.as_slice()[idx];
        }
        let mut value = 0.0;
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let weight = amplitudes[pair_idx] * amplitudes[pair_idx];
            if weight == 0.0 {
                continue;
            }
            if i >= orbital_energies.len() || a >= orbital_energies.len() {
                return Err(Gfn2Error::InvalidInput(
                    "direct TD orbital-gap index out of range".to_string(),
                ));
            }
            let faa = mo_matrix_element_local(mos, &f_total, a, a);
            let fii = mo_matrix_element_local(mos, &f_total, i, i);
            let saa = mo_matrix_element_local(mos, &deriv.overlap_deriv, a, a);
            let sii = mo_matrix_element_local(mos, &deriv.overlap_deriv, i, i);
            value +=
                weight * ((faa - orbital_energies[a] * saa) - (fii - orbital_energies[i] * sii));
        }
        let atom = coord / 3;
        match coord % 3 {
            0 => out[atom].x = value,
            1 => out[atom].y = value,
            _ => out[atom].z = value,
        }
    }
    let _ = n;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn td_direct_tda_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &NativeAnalyticGradientOptions,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    amplitudes: &[f64],
    coupling_scale: f64,
    cphf_options: CphfOptions,
    include_d4_response: bool,
) -> Result<Vec<Vec3>> {
    let basis = &electronic.basis;
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "direct TD gradient amplitude dimension mismatch".to_string(),
        ));
    }
    if coupling_scale == 0.0 {
        return td_direct_orbital_gap_gradient(
            system,
            model,
            electronic,
            options,
            mos,
            orbital_energies,
            occupations,
            amplitudes,
            cphf_options,
            include_d4_response,
        );
    }

    let mut kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut kernel, system, model, electronic, include_d4_response)?;
    let d4_shift = cphf_d4_atomic_potential(system, model, electronic, include_d4_response)?;
    let ao_scalar = crate::native_gradient::native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )?;
    let ao_scalar_derivatives =
        cphf_ao_scalar_potential_derivatives(system, model, electronic, include_d4_response)?;
    let cn_h0_derivatives = td_cn_h0_cartesian_derivatives(system, model, options)?;
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: Some(&cn_h0_derivatives),
        aes_potential: None,
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let ao_options = AoDerivativeOptions {
        cutoff: if options.electronic.integral_cutoff > 0.0 {
            options.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: options.electronic.integral_screening.max(0.0),
    };
    let response = solve_gamma_cartesian_cphf_hessian_response(
        system,
        &model.params,
        basis,
        &kernel,
        mos,
        orbital_energies,
        occupations,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )?;
    if !response.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "direct TD TDA CPHF did not converge; residual {:.3e}",
            response.max_residual_norm
        )));
    }

    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for coord in 0..(3 * system.atoms.len()) {
        let deriv = &response.derivative_matrices[coord];
        let density_response = &response.density_responses[coord];
        let mut f_total = deriv.h0_deriv.clone();
        let shell_response = td_shell_charges_from_density_response(
            basis,
            mos,
            occupations,
            &electronic.integrals.overlap,
            density_response,
            &deriv.overlap_deriv,
        )?;
        let shell_potential = matrix_vector_product(&kernel, &shell_response)?;
        let response_fock =
            td_scalar_response_fock_matrix(basis, &electronic.integrals.overlap, &shell_potential)?;
        for idx in 0..f_total.as_slice().len() {
            f_total.as_mut_slice()[idx] += response_fock.as_slice()[idx];
        }
        let mut value = 0.0;
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let weight = amplitudes[pair_idx] * amplitudes[pair_idx];
            if weight == 0.0 {
                continue;
            }
            if i >= orbital_energies.len() || a >= orbital_energies.len() {
                return Err(Gfn2Error::InvalidInput(
                    "direct TD orbital-gap index out of range".to_string(),
                ));
            }
            let faa = mo_matrix_element_local(mos, &f_total, a, a);
            let fii = mo_matrix_element_local(mos, &f_total, i, i);
            let saa = mo_matrix_element_local(mos, &deriv.overlap_deriv, a, a);
            let sii = mo_matrix_element_local(mos, &deriv.overlap_deriv, i, i);
            value +=
                weight * ((faa - orbital_energies[a] * saa) - (fii - orbital_energies[i] * sii));
        }
        let atom = coord / 3;
        match coord % 3 {
            0 => out[atom].x = value,
            1 => out[atom].y = value,
            _ => out[atom].z = value,
        }
    }

    let transitions =
        transition_shell_charges(basis, mos, occupations, &electronic.integrals.overlap)?;
    let nshell = basis.shells.len();
    let mut p_shell = vec![0.0_f64; nshell];
    for (qia, &amp) in transitions.iter().zip(amplitudes.iter()) {
        for shell in 0..nshell {
            p_shell[shell] += amp * qia[shell];
        }
    }
    let p_potential = matrix_vector_product(&kernel, &p_shell)?;
    let coupling_kernel = shell_resolved_ies_gradient_stress(
        system,
        model,
        basis,
        &p_shell,
        model.cutoffs.scc_short_range,
    )?;
    for (dst, src) in out.iter_mut().zip(coupling_kernel.gradient.iter()) {
        *dst += *src * (2.0 * coupling_scale);
    }

    let sc = electronic.integrals.overlap.matmul(mos)?;
    let nmo = mos.cols();
    for coord in 0..(3 * system.atoms.len()) {
        let s_deriv = &response.derivative_matrices[coord].overlap_deriv;
        let mut s_mo = Matrix::zeros(nmo, nmo);
        for p in 0..nmo {
            for q in 0..nmo {
                s_mo[(p, q)] = mo_matrix_element_local(mos, s_deriv, p, q);
            }
        }
        let mut u_mo = Matrix::zeros(nmo, nmo);
        for p in 0..nmo {
            for q in 0..nmo {
                u_mo[(p, q)] = -0.5 * s_mo[(p, q)];
            }
        }
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let u = response.solutions[coord].amplitudes[pair_idx];
            u_mo[(a, i)] = u;
            u_mo[(i, a)] = -u - s_mo[(i, a)];
        }
        let c_deriv = mos.matmul(&u_mo)?;
        let mut dsc = s_deriv.matmul(mos)?;
        let s_cderiv = electronic.integrals.overlap.matmul(&c_deriv)?;
        for idx in 0..dsc.as_slice().len() {
            dsc.as_mut_slice()[idx] += s_cderiv.as_slice()[idx];
        }
        let mut dp_shell = vec![0.0_f64; nshell];
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let dq = td_transition_shell_charge_derivative_for_mo_pair(
                basis, mos, &sc, &c_deriv, &dsc, i, a,
            )?;
            let amp = amplitudes[pair_idx];
            for shell in 0..nshell {
                dp_shell[shell] += amp * dq[shell];
            }
        }
        let value = 2.0 * coupling_scale * dot(&dp_shell, &p_potential);
        let atom = coord / 3;
        match coord % 3 {
            0 => out[atom].x += value,
            1 => out[atom].y += value,
            _ => out[atom].z += value,
        }
    }
    Ok(out)
}

fn td_shell_charges_from_density_response(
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
            "TD response shell-charge matrix dimension mismatch".to_string(),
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

pub(crate) fn td_cn_h0_cartesian_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &NativeAnalyticGradientOptions,
) -> Result<Vec<Vec<f64>>> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cn_deriv = coordination_with_derivatives(
        system,
        CoordinationOptions {
            cutoff: options
                .electronic
                .coordination_cutoff
                .max(model.cutoffs.coordination),
            smooth_width: options.electronic.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
    )?;
    let mut out = vec![vec![0.0_f64; nat]; ndim];
    for pair in &cn_deriv.pairs {
        if pair.i == pair.j {
            continue;
        }
        let r = pair.r_ij.norm();
        if r <= TD_CN_DERIV_DIST_EPS {
            continue;
        }
        let dcn_drij = (pair.r_ij * (pair.dcn_dr / r)).to_array();
        for (axis, &component) in dcn_drij.iter().enumerate() {
            let ci = 3 * pair.i + axis;
            let cj = 3 * pair.j + axis;
            out[ci][pair.i] -= component;
            out[cj][pair.i] += component;
            out[ci][pair.j] -= component;
            out[cj][pair.j] += component;
        }
    }
    Ok(out)
}

fn td_transition_shell_charge_derivative_for_mo_pair(
    basis: &BasisSet,
    mos: &Matrix,
    sc: &Matrix,
    c_deriv: &Matrix,
    dsc: &Matrix,
    left: usize,
    right: usize,
) -> Result<Vec<f64>> {
    if mos.rows() != sc.rows()
        || mos.cols() != sc.cols()
        || c_deriv.rows() != mos.rows()
        || c_deriv.cols() != mos.cols()
        || dsc.rows() != mos.rows()
        || dsc.cols() != mos.cols()
        || left >= mos.cols()
        || right >= mos.cols()
    {
        return Err(Gfn2Error::InvalidInput(
            "TDA transition-charge derivative dimensions differ".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            out[shell_idx] -= c_deriv[(mu, right)] * sc[(mu, left)]
                + mos[(mu, right)] * dsc[(mu, left)]
                + c_deriv[(mu, left)] * sc[(mu, right)]
                + mos[(mu, left)] * dsc[(mu, right)];
        }
    }
    Ok(out)
}

fn td_scalar_response_fock_matrix(
    basis: &BasisSet,
    overlap: &Matrix,
    shell_potential: &[f64],
) -> Result<Matrix> {
    let n = basis.len();
    if overlap.rows() != n || overlap.cols() != n || shell_potential.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "TD scalar response Fock matrix dimension mismatch".to_string(),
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

fn mo_matrix_element_local(mos: &Matrix, ao_matrix: &Matrix, left: usize, right: usize) -> f64 {
    let n = mos.rows();
    let mut value = 0.0;
    for mu in 0..n {
        let c_mu = mos[(mu, left)];
        if c_mu == 0.0 {
            continue;
        }
        for nu in 0..n {
            value += c_mu * ao_matrix[(mu, nu)] * mos[(nu, right)];
        }
    }
    value
}

fn td_gfn2_kpoint_excited_state_gradient_from_ground(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    ground: NativeAnalyticGradientResult,
    options: TdGfn2GradientOptions,
) -> Result<TdGfn2ExcitedStateGradientResult> {
    let electronic = &ground.electronic_result;
    let shell_scc_kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    let bands = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.reconstruct_bands");
        reconstruct_kpoint_gradient_bands(system, model, electronic, &options.gradient.electronic)?
    };
    let problem = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.build_problem");
        KPointTdaProblem::build(&electronic.basis, &shell_scc_kernel, bands)?
    };
    let td_result = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.solve_td");
        solve_kpoint_tda_problem_with_amplitudes(&problem, options.tda)?
    };
    if !td_result.result.converged {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 excited-state gradient requires converged amplitudes".to_string(),
        ));
    }
    if options.state_index >= td_result.result.states.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "requested TD-GFN2 state {} but only {} state(s) are available",
            options.state_index,
            td_result.result.states.len()
        )));
    }
    let state = td_result.result.states[options.state_index].clone();
    let excitation_energy = state.excitation_energy;
    let amplitudes = &td_result.amplitudes[options.state_index];
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 amplitude/problem dimension mismatch".to_string(),
        ));
    }
    let rhs = amplitudes
        .iter()
        .map(|&x| -2.0 * excitation_energy * x)
        .collect::<Vec<_>>();
    let kpoint_triplet_like = !problem.is_spin_polarized()
        && matches!(
            options.tda.spin_adaptation,
            TdaSpinAdaptation::Triplet | TdaSpinAdaptation::Multiplicity(3)
        );
    let z_vector = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.solve_z_vector");
        solve_cphf_with_deflation(
            |u| {
                if kpoint_triplet_like {
                    Ok(problem
                        .diagonal
                        .iter()
                        .zip(u.iter())
                        .map(|(&gap, &x)| gap * x)
                        .collect::<Vec<_>>())
                } else {
                    problem.sigma(u)
                }
            },
            &rhs,
            amplitudes,
            options.cphf,
        )?
    };
    if !z_vector.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point TD-GFN2 Z-vector did not converge; residual {:.3e}",
            z_vector.residual_norm
        )));
    }
    let response = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.response_density");
        kpoint_tda_response_density(&problem, amplitudes, &z_vector.amplitudes)?
    };
    let (density_response, energy_weighted_response, relaxed_density) = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.home_density_views");
        let density_response = kpoint_response_home_matrix(&response, false)?;
        let energy_weighted_response = kpoint_response_home_matrix(&response, true)?;
        let relaxed_density = matrix_sum(&electronic.density, &density_response)?;
        (density_response, energy_weighted_response, relaxed_density)
    };
    let response_gradient = {
        let _profile = crate::profile::scope("td_gfn2.kpoint.response_gradient");
        kpoint_electronic_response_gradient_stress(
            system,
            model,
            electronic,
            &options.gradient.electronic,
            &response,
            options.gradient.compute_stress,
        )?
    };
    let kernel_gradient = if kpoint_triplet_like {
        crate::native_gradient::ShellIesGradientStress {
            energy: 0.0,
            gradient: vec![Vec3::zero(); system.len()],
            forces: vec![Vec3::zero(); system.len()],
            stress: [[0.0; 3]; 3],
        }
    } else {
        let _profile = crate::profile::scope("td_gfn2.kpoint.kernel_gradient");
        kpoint_tda_kernel_gradient_stress(
            system,
            model,
            &problem,
            amplitudes,
            options.gradient.compute_stress,
        )?
    };
    let mut gradient = ground.gradient.clone();
    for (dst, src) in gradient.iter_mut().zip(response_gradient.gradient.iter()) {
        *dst += *src;
    }
    for (dst, src) in gradient.iter_mut().zip(kernel_gradient.gradient.iter()) {
        *dst += *src;
    }
    let mut stress = ground.stress;
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] += response_gradient.stress[a][b];
            stress[a][b] += kernel_gradient.stress[a][b];
        }
    }
    let forces = gradient.iter().map(|&g| -g).collect::<Vec<_>>();
    let max_gradient = gradient
        .iter()
        .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
        .fold(0.0, f64::max);
    let total_energy = ground.total_energy + excitation_energy;
    Ok(TdGfn2ExcitedStateGradientResult {
        ground_state: ground,
        td_result,
        state_index: options.state_index,
        state,
        z_vector,
        relaxed_density,
        density_response,
        energy_weighted_response,
        excitation_energy,
        total_energy,
        excitation_gradient: response_gradient
            .gradient
            .iter()
            .zip(kernel_gradient.gradient.iter())
            .map(|(&a, &b)| a + b)
            .collect(),
        gradient,
        forces,
        stress,
        max_gradient,
    })
}

fn td_gfn2_open_shell_excited_state_gradient_from_ground(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    ground: NativeAnalyticGradientResult,
    options: TdGfn2GradientOptions,
) -> Result<TdGfn2ExcitedStateGradientResult> {
    let electronic = &ground.electronic_result;
    validate_integer_spin_tda(electronic)?;
    if !options.gradient.electronic.spin_polarization.enabled {
        return Err(Gfn2Error::InvalidInput(
            "open-shell TD-GFN2 analytical gradients require the spin-polarized reference options"
                .to_string(),
        ));
    }
    let spin_state = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.spin_state");
        spin_polarization_state(
            &electronic.basis,
            &options.gradient.electronic.spin_polarization.parameters,
            &electronic.spin_shell_magnetizations,
        )?
    };
    let (fock_alpha, fock_beta) = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.spin_fock");
        apply_spin_polarization_fock(
            &electronic.basis,
            &electronic.integrals.overlap,
            &electronic.fock,
            &spin_state.shell_potentials,
        )?
    };
    let (eig_alpha, eig_beta) = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.lowdin_solve");
        let eig_alpha = lowdin_solve_generalized(
            &fock_alpha,
            &electronic.integrals.overlap,
            options.tda.davidson_tol.max(1.0e-12),
        )?;
        let eig_beta = lowdin_solve_generalized(
            &fock_beta,
            &electronic.integrals.overlap,
            options.tda.davidson_tol.max(1.0e-12),
        )?;
        (eig_alpha, eig_beta)
    };
    let shell_scc_kernel = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.scc_kernel");
        crate::electronic::response_shell_scc_kernel_matrix(system, model, &electronic.basis)?
    };
    let problem = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.build_problem");
        OpenShellTdaProblem::build(
            &electronic.basis,
            &shell_scc_kernel,
            &eig_alpha.vectors,
            &eig_alpha.values,
            &electronic.alpha_occupations,
            &eig_beta.vectors,
            &eig_beta.values,
            &electronic.beta_occupations,
            &electronic.integrals.overlap,
        )?
    };
    let td_result = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.solve_td");
        solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes(
            system,
            model,
            electronic,
            &options.gradient.electronic.spin_polarization,
            options.tda,
        )?
    };
    if !td_result.result.converged {
        return Err(Gfn2Error::InvalidInput(
            "open-shell TD-GFN2 excited-state gradient requires converged amplitudes".to_string(),
        ));
    }
    if options.state_index >= td_result.result.states.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "requested TD-GFN2 state {} but only {} state(s) are available",
            options.state_index,
            td_result.result.states.len()
        )));
    }
    let state = td_result.result.states[options.state_index].clone();
    let excitation_energy = state.excitation_energy;
    let amplitudes = &td_result.amplitudes[options.state_index];
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell TD-GFN2 amplitude/problem dimension mismatch".to_string(),
        ));
    }
    let rhs = amplitudes
        .iter()
        .map(|&x| -2.0 * excitation_energy * x)
        .collect::<Vec<_>>();
    let z_vector = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.solve_z_vector");
        solve_cphf_with_deflation(|u| problem.sigma(u), &rhs, amplitudes, options.cphf)?
    };
    if !z_vector.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "open-shell TD-GFN2 Z-vector did not converge; residual {:.3e}",
            z_vector.residual_norm
        )));
    }
    let (relaxed_density, energy_weighted_response) = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.relaxed_density");
        open_shell_tda_relaxed_density_matrices(
            &problem,
            &eig_alpha.values,
            &eig_beta.values,
            electronic,
            amplitudes,
            &z_vector.amplitudes,
        )?
    };
    let density_response = matrix_difference(&relaxed_density, &electronic.density)?;
    let response_gradient = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.response_contraction");
        electronic_density_response_gradient_stress(
            system,
            model,
            electronic,
            &options.gradient,
            &density_response,
            &energy_weighted_response,
        )?
    };
    let mut gradient = ground.gradient.clone();
    for (dst, src) in gradient.iter_mut().zip(response_gradient.gradient.iter()) {
        *dst += *src;
    }
    let mut stress = ground.stress;
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] += response_gradient.stress[a][b];
        }
    }
    let forces = gradient.iter().map(|&g| -g).collect::<Vec<_>>();
    let max_gradient = gradient
        .iter()
        .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
        .fold(0.0, f64::max);
    let total_energy = ground.total_energy + excitation_energy;
    Ok(TdGfn2ExcitedStateGradientResult {
        ground_state: ground,
        td_result,
        state_index: options.state_index,
        state,
        z_vector,
        relaxed_density,
        density_response,
        energy_weighted_response,
        excitation_energy,
        total_energy,
        excitation_gradient: response_gradient.gradient,
        gradient,
        forces,
        stress,
        max_gradient,
    })
}

pub fn solve_spin_adapted_td_gfn2(
    alpha_result: &TdaResultWithAmplitudes,
    beta_result: &TdaResultWithAmplitudes,
    options: TdaOptions,
) -> Result<(TdaResultWithAmplitudes, TdaResultWithAmplitudes)> {
    validate_result_amplitudes(alpha_result, "alpha")?;
    validate_result_amplitudes(beta_result, "beta")?;
    let n_states = options
        .n_states
        .min(alpha_result.result.states.len())
        .min(beta_result.result.states.len());
    let mut singlet_states = Vec::with_capacity(n_states);
    let mut triplet_states = Vec::with_capacity(n_states);
    let mut singlet_amplitudes = Vec::with_capacity(n_states);
    let mut triplet_amplitudes = Vec::with_capacity(n_states);
    for state_idx in 0..n_states {
        let alpha_state = &alpha_result.result.states[state_idx];
        let beta_state = &beta_result.result.states[state_idx];
        let alpha_amplitudes = &alpha_result.amplitudes[state_idx];
        let beta_amplitudes = &beta_result.amplitudes[state_idx];
        if alpha_amplitudes.len() != beta_amplitudes.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "TD-GFN2 alpha/beta amplitude dimensions differ for state {state_idx}"
            )));
        }
        let singlet_amp = spin_adapt_amplitudes(alpha_amplitudes, beta_amplitudes, 1.0);
        let triplet_amp = spin_adapt_amplitudes(alpha_amplitudes, beta_amplitudes, -1.0);
        let omega = 0.5 * (alpha_state.excitation_energy + beta_state.excitation_energy);
        let singlet_mu =
            (alpha_state.transition_dipole + beta_state.transition_dipole) * FRAC_1_SQRT_2;
        let triplet_mu =
            (alpha_state.transition_dipole - beta_state.transition_dipole) * FRAC_1_SQRT_2;
        let singlet_oscillator = if omega > 0.0 {
            (2.0 / 3.0) * omega * singlet_mu.norm2()
        } else {
            0.0
        };
        singlet_states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength: singlet_oscillator,
            transition_dipole: singlet_mu,
            dominant_excitations: spin_adapted_dominant_excitations(
                &alpha_state.dominant_excitations,
                &beta_state.dominant_excitations,
                1.0,
                8,
            ),
        });
        triplet_states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength: 0.0,
            transition_dipole: triplet_mu,
            dominant_excitations: spin_adapted_dominant_excitations(
                &alpha_state.dominant_excitations,
                &beta_state.dominant_excitations,
                -1.0,
                8,
            ),
        });
        singlet_amplitudes.push(singlet_amp);
        triplet_amplitudes.push(triplet_amp);
    }
    let n_iterations = alpha_result
        .result
        .n_iterations
        .max(beta_result.result.n_iterations);
    let converged = alpha_result.result.converged && beta_result.result.converged;
    Ok((
        TdaResultWithAmplitudes {
            result: TdaResult {
                states: singlet_states,
                n_iterations,
                converged,
            },
            amplitudes: singlet_amplitudes,
        },
        TdaResultWithAmplitudes {
            result: TdaResult {
                states: triplet_states,
                n_iterations,
                converged,
            },
            amplitudes: triplet_amplitudes,
        },
    ))
}

pub fn tda_sigma_vectors(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    closed_shell_tda_sigma_vectors_precomputed(
        shell_scc_kernel,
        &orbital_gaps,
        Some(&transition),
        2.0,
        vectors,
    )
}

pub fn tda_triplet_sigma_vectors(
    orbital_energies: &[f64],
    occupations: &[f64],
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    closed_shell_tda_sigma_vectors_precomputed(
        &Matrix::zeros(0, 0),
        &orbital_gaps,
        None,
        0.0,
        vectors,
    )
}

fn orbital_gaps_for_space(space: &CphfSpace, orbital_energies: &[f64]) -> Result<Vec<f64>> {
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

fn closed_shell_tda_sigma_vectors_precomputed(
    shell_scc_kernel: &Matrix,
    orbital_gaps: &[f64],
    transition: Option<&[Vec<f64>]>,
    coupling_scale: f64,
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let _p = crate::profile::scope("td_gfn2.gamma.sigma_vectors");
    if let Some(transition) = transition {
        if transition.len() != orbital_gaps.len() {
            return Err(Gfn2Error::InvalidInput(
                "TDA transition-charge dimension mismatch".to_string(),
            ));
        }
        if shell_scc_kernel.rows() != shell_scc_kernel.cols() {
            return Err(Gfn2Error::InvalidInput(
                "TDA SCC kernel must be square".to_string(),
            ));
        }
        for qia in transition {
            if qia.len() != shell_scc_kernel.rows() {
                return Err(Gfn2Error::InvalidInput(
                    "TDA transition-charge/kernel shell dimension mismatch".to_string(),
                ));
            }
        }
    } else if coupling_scale != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "TDA SCC coupling requested without transition charges".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(vectors.len());
    for vector in vectors {
        if vector.len() != orbital_gaps.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "TDA trial vector has length {}, expected {}",
                vector.len(),
                orbital_gaps.len()
            )));
        }
        let mut sigma = orbital_gaps
            .iter()
            .zip(vector.iter())
            .map(|(&gap, &u)| gap * u)
            .collect::<Vec<_>>();
        if coupling_scale != 0.0 {
            let transition = transition.expect("transition checked above");
            let mut induced_shell_charges = vec![0.0_f64; shell_scc_kernel.rows()];
            for (qia, &u) in transition.iter().zip(vector.iter()) {
                if u == 0.0 {
                    continue;
                }
                for (shell, &q) in qia.iter().enumerate() {
                    induced_shell_charges[shell] += q * u;
                }
            }
            let shell_potential = matrix_vector_product(shell_scc_kernel, &induced_shell_charges)?;
            for (row, qia) in transition.iter().enumerate() {
                sigma[row] += coupling_scale * dot(qia, &shell_potential);
            }
        }
        out.push(sigma);
    }
    Ok(out)
}

pub fn solve_tda_dense(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_dense_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )?
    .result)
}

pub fn solve_tda_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_from_electronic_with_amplitudes(system, model, electronic, options)?.result)
}

pub fn solve_tda_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    validate_closed_shell_tda(electronic)?;
    let eig = lowdin_solve_generalized(
        &electronic.fock,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let shell_scc_kernel =
        crate::electronic::response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    solve_tda_davidson_with_amplitudes_impl(
        &electronic.basis,
        &shell_scc_kernel,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        Some((
            &electronic.integrals.dipole_x,
            &electronic.integrals.dipole_y,
            &electronic.integrals.dipole_z,
        )),
        options,
    )
}

pub fn solve_spin_conserving_open_shell_tda_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    spin_polarization: &SpinPolarizationOptions,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(
        solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes(
            system,
            model,
            electronic,
            spin_polarization,
            options,
        )?
        .result,
    )
}

pub fn solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    spin_polarization: &SpinPolarizationOptions,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    validate_integer_spin_tda(electronic)?;
    if electronic.unpaired_electrons == 0
        && electronic
            .alpha_occupations
            .iter()
            .zip(electronic.beta_occupations.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1.0e-8)
    {
        return solve_tda_from_electronic_with_amplitudes(system, model, electronic, options);
    }
    if !spin_polarization.enabled {
        return Err(Gfn2Error::InvalidInput(
            "open-shell TD-GFN2 requires spin-polarization options used to build the UHF reference"
                .to_string(),
        ));
    }
    let spin_state = spin_polarization_state(
        &electronic.basis,
        &spin_polarization.parameters,
        &electronic.spin_shell_magnetizations,
    )?;
    let (fock_alpha, fock_beta) = apply_spin_polarization_fock(
        &electronic.basis,
        &electronic.integrals.overlap,
        &electronic.fock,
        &spin_state.shell_potentials,
    )?;
    let eig_alpha = lowdin_solve_generalized(
        &fock_alpha,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let eig_beta = lowdin_solve_generalized(
        &fock_beta,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let shell_scc_kernel =
        crate::electronic::response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    solve_open_shell_tda_dense_impl(
        &electronic.basis,
        &shell_scc_kernel,
        &eig_alpha.vectors,
        &eig_alpha.values,
        &electronic.alpha_occupations,
        &eig_beta.vectors,
        &eig_beta.values,
        &electronic.beta_occupations,
        &electronic.integrals.overlap,
        Some((
            &electronic.integrals.dipole_x,
            &electronic.integrals.dipole_y,
            &electronic.integrals.dipole_z,
        )),
        options,
    )
}

pub fn solve_kpoint_td_gfn2_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    electronic_options: &crate::electronic::ElectronicOptions,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_kpoint_td_gfn2_from_electronic_with_amplitudes(
        system,
        model,
        electronic,
        electronic_options,
        options,
    )?
    .result)
}

pub fn solve_kpoint_td_gfn2_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    electronic_options: &crate::electronic::ElectronicOptions,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let shell_scc_kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    let bands = reconstruct_kpoint_gradient_bands(system, model, electronic, electronic_options)?;
    let problem = KPointTdaProblem::build(&electronic.basis, &shell_scc_kernel, bands)?;
    solve_kpoint_tda_problem_with_amplitudes(&problem, options)
}

/// Legacy minimal k-point TDA diagnostic over the flattened weighted band spectrum.
///
/// Production k-point TD-GFN2 uses
/// `solve_kpoint_td_gfn2_from_electronic_with_amplitudes`, which reconstructs
/// final Bloch coefficients from the converged SCC potentials and assembles
/// k-resolved transition shell charges. This compatibility routine intentionally
/// exposes only positive orbital-gap excitations.
pub fn solve_kpoint_gap_tda_from_electronic(
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResult> {
    if electronic.orbital_energies.len() != electronic.occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point gap TDA requires matching flattened band energies and occupations".to_string(),
        ));
    }
    for &occ in &electronic.occupations {
        let integer = occ.abs() <= 1.0e-8 || (occ - 2.0).abs() <= 1.0e-8;
        if !integer {
            return Err(Gfn2Error::InvalidInput(
                "k-point gap TDA requires integer closed-shell band occupations; disable electronic temperature"
                    .to_string(),
            ));
        }
    }
    let mut candidates = Vec::new();
    for (i, &occ_i) in electronic.occupations.iter().enumerate() {
        if occ_i <= 1.0e-8 {
            continue;
        }
        for (a, &occ_a) in electronic.occupations.iter().enumerate() {
            if occ_a > 1.0e-8 {
                continue;
            }
            let gap = electronic.orbital_energies[a] - electronic.orbital_energies[i];
            if gap > 1.0e-12 {
                candidates.push((gap, i, a));
            }
        }
    }
    candidates.sort_by(|lhs, rhs| {
        lhs.0
            .partial_cmp(&rhs.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let n_states = options.n_states.min(candidates.len());
    let states = candidates
        .into_iter()
        .take(n_states)
        .map(|(gap, i, a)| TdaState {
            excitation_energy: gap,
            oscillator_strength: 0.0,
            transition_dipole: Vec3::zero(),
            dominant_excitations: vec![(i, a, 1.0)],
        })
        .collect::<Vec<_>>();
    Ok(TdaResult {
        states,
        n_iterations: 0,
        converged: true,
    })
}

pub fn solve_tda_davidson(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_davidson_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )?
    .result)
}

pub fn solve_tda_davidson_with_amplitudes(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    solve_tda_davidson_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )
}

pub fn tda_unrelaxed_density_blocks(
    amplitudes: &[f64],
    n_occ: usize,
    n_virt: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if amplitudes.len() != n_occ * n_virt {
        return Err(Gfn2Error::InvalidInput(format!(
            "TDA amplitude length {} does not match {n_occ} occupied x {n_virt} virtual pairs",
            amplitudes.len()
        )));
    }
    let mut hole = vec![0.0_f64; n_occ * n_occ];
    let mut particle = vec![0.0_f64; n_virt * n_virt];
    for i in 0..n_occ {
        for j in 0..n_occ {
            let mut value = 0.0;
            for a in 0..n_virt {
                value -= amplitudes[i * n_virt + a] * amplitudes[j * n_virt + a];
            }
            hole[i * n_occ + j] = value;
        }
    }
    for a in 0..n_virt {
        for b in 0..n_virt {
            let mut value = 0.0;
            for i in 0..n_occ {
                value += amplitudes[i * n_virt + a] * amplitudes[i * n_virt + b];
            }
            particle[a * n_virt + b] = value;
        }
    }
    Ok((hole, particle, amplitudes.to_vec()))
}

pub fn tda_unrelaxed_ao_density(
    mos: &Matrix,
    occupations: &[f64],
    amplitudes: &[f64],
) -> Result<Matrix> {
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() || mos.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA unrelaxed density dimensions are inconsistent".to_string(),
        ));
    }
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();
    let (hole, particle, transition) = tda_unrelaxed_density_blocks(amplitudes, n_occ, n_virt)?;
    let mut out = Matrix::zeros(mos.rows(), mos.rows());
    add_mo_block_to_ao(&mut out, mos, &space.occupied, &space.occupied, &hole);
    add_mo_block_to_ao(&mut out, mos, &space.virtuals, &space.virtuals, &particle);
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for a_pos in 0..n_virt {
            let a = space.virtuals[a_pos];
            let amp = transition[i_pos * n_virt + a_pos];
            add_symmetric_mo_outer(&mut out, mos, i, a, amp);
        }
    }
    Ok(out)
}

pub fn solve_tda_z_vector(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    amplitudes: &[f64],
    omega: f64,
    options: CphfOptions,
) -> Result<CphfSolution> {
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA Z-vector amplitude length mismatch".to_string(),
        ));
    }
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    let rhs = amplitudes
        .iter()
        .map(|&x| -2.0 * omega * x)
        .collect::<Vec<_>>();
    solve_cphf_with_deflation(
        |u| {
            Ok(closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &orbital_gaps,
                Some(&transition),
                2.0,
                &[u.to_vec()],
            )?
            .remove(0))
        },
        &rhs,
        amplitudes,
        options,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_tda_z_vector_for_options(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    amplitudes: &[f64],
    omega: f64,
    tda_options: TdaOptions,
    cphf_options: CphfOptions,
    include_d4_response: bool,
) -> Result<CphfSolution> {
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA Z-vector amplitude length mismatch".to_string(),
        ));
    }
    let spin_channel = tda_options.spin_adaptation.closed_shell_channel()?;
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let coupling_scale = match spin_channel {
        ClosedShellSpinChannel::Singlet => 2.0,
        ClosedShellSpinChannel::Triplet => 0.0,
    };
    let (tdiff_hplus_scale, transition_hplus_scale) = match spin_channel {
        ClosedShellSpinChannel::Singlet => (coupling_scale, coupling_scale),
        ClosedShellSpinChannel::Triplet => (1.0, 0.0),
    };
    let mut cphf_kernel = shell_scc_kernel.clone();
    add_third_order_response_kernel(&mut cphf_kernel, model, electronic)?;
    add_d4_charge_response_kernel(
        &mut cphf_kernel,
        system,
        model,
        electronic,
        include_d4_response,
    )?;
    let terms = tda_lagrangian_terms(
        basis,
        &cphf_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        amplitudes,
        omega,
        tdiff_hplus_scale,
        transition_hplus_scale,
    )?;
    let rhs = terms
        .q_vo
        .iter()
        .zip(terms.q_ov.iter())
        .zip(amplitudes.iter())
        .map(|((&q_ai, &q_ia), _)| q_ai - q_ia)
        .collect::<Vec<_>>();
    if rhs.iter().map(|x| x * x).sum::<f64>().sqrt() <= 1.0e-14 {
        return Ok(CphfSolution {
            amplitudes: vec![0.0; space.len()],
            iterations: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    solve_cphf_preconditioned(
        |u| {
            Ok(closed_shell_tda_sigma_vectors_precomputed(
                &cphf_kernel,
                &orbital_gaps,
                Some(&transition),
                1.0,
                &[u.to_vec()],
            )?
            .remove(0))
        },
        &rhs,
        &orbital_gaps,
        cphf_options.tol,
        cphf_options.max_iter,
    )
}

struct TdaLagrangianTerms {
    space: CphfSpace,
    t_oo: Vec<f64>,
    t_vv: Vec<f64>,
    q_oo: Vec<f64>,
    q_vv: Vec<f64>,
    q_ov: Vec<f64>,
    q_vo: Vec<f64>,
    charges_oo: Vec<Vec<f64>>,
    charges_ov: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn tda_lagrangian_terms(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    amplitudes: &[f64],
    omega: f64,
    tdiff_hplus_scale: f64,
    transition_hplus_scale: f64,
) -> Result<TdaLagrangianTerms> {
    let space = CphfSpace::from_occupations(occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA Lagrangian amplitude length mismatch".to_string(),
        ));
    }
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();
    let nshell = basis.shells.len();
    let (hole, t_vv, _) = tda_unrelaxed_density_blocks(amplitudes, n_occ, n_virt)?;
    let t_oo = hole.iter().map(|&v| -v).collect::<Vec<_>>();
    let sc = overlap.matmul(mos)?;
    let mut charges_oo = Vec::with_capacity(n_occ * n_occ);
    for &i in &space.occupied {
        for &j in &space.occupied {
            charges_oo.push(transition_shell_charge_for_mo_pair(basis, mos, &sc, i, j)?);
        }
    }
    let mut charges_vv = Vec::with_capacity(n_virt * n_virt);
    for &a in &space.virtuals {
        for &b in &space.virtuals {
            charges_vv.push(transition_shell_charge_for_mo_pair(basis, mos, &sc, a, b)?);
        }
    }
    let charges_ov = transition_shell_charges(basis, mos, occupations, overlap)?;
    let induced_x = induced_shell_charges(nshell, &charges_ov, amplitudes)?;
    let induced_too = induced_shell_charges(nshell, &charges_oo, &t_oo)?;
    let induced_tvv = induced_shell_charges(nshell, &charges_vv, &t_vv)?;
    let pot_x = matrix_vector_product(shell_scc_kernel, &induced_x)?;
    let pot_too = matrix_vector_product(shell_scc_kernel, &induced_too)?;
    let pot_tvv = matrix_vector_product(shell_scc_kernel, &induced_tvv)?;
    let pot_tdiff = pot_tvv
        .iter()
        .zip(pot_too.iter())
        .map(|(&v, &o)| v - o)
        .collect::<Vec<_>>();
    let diag_tdiff_scale = 1.0;
    let diag_transition_scale = 1.0;
    let diag_w_transition_oo_scale = 0.0;
    let diag_w_transition_vv_scale = 0.0;

    let mut q_oo = vec![0.0_f64; n_occ * n_occ];
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for j_pos in 0..n_occ {
            let j = space.occupied[j_pos];
            let mut eps_sum = 0.0;
            for a_pos in 0..n_virt {
                let a = space.virtuals[a_pos];
                eps_sum += orbital_energies[a]
                    * amplitudes[i_pos * n_virt + a_pos]
                    * amplitudes[j_pos * n_virt + a_pos];
            }
            let idx = i_pos * n_occ + j_pos;
            let mut transition_oo = 0.0;
            if transition_hplus_scale != 0.0 && diag_w_transition_oo_scale != 0.0 {
                transition_oo += dot(&charges_oo[idx], &pot_x);
                for a_pos in 0..n_virt {
                    let q_ai = &charges_ov[i_pos * n_virt + a_pos];
                    transition_oo += amplitudes[j_pos * n_virt + a_pos] * dot(q_ai, &pot_x);
                }
                transition_oo *= diag_w_transition_oo_scale * transition_hplus_scale;
            }
            q_oo[idx] = 2.0 * omega * t_oo[idx] - 2.0 * eps_sum
                + diag_tdiff_scale * tdiff_hplus_scale * dot(&charges_oo[idx], &pot_tdiff)
                + transition_oo;
            if i >= orbital_energies.len() || j >= orbital_energies.len() {
                return Err(Gfn2Error::InvalidInput(
                    "TDA occupied orbital index out of range".to_string(),
                ));
            }
        }
    }

    let mut q_vv = vec![0.0_f64; n_virt * n_virt];
    for a_pos in 0..n_virt {
        let a = space.virtuals[a_pos];
        for b_pos in 0..n_virt {
            let b = space.virtuals[b_pos];
            let mut eps_sum = 0.0;
            for i_pos in 0..n_occ {
                let i = space.occupied[i_pos];
                eps_sum += orbital_energies[i]
                    * amplitudes[i_pos * n_virt + a_pos]
                    * amplitudes[i_pos * n_virt + b_pos];
            }
            q_vv[a_pos * n_virt + b_pos] =
                2.0 * omega * t_vv[a_pos * n_virt + b_pos] + 2.0 * eps_sum;
            if transition_hplus_scale != 0.0 && diag_w_transition_vv_scale != 0.0 {
                let mut transition_vv = 0.0;
                for i_pos in 0..n_occ {
                    let q_ci = &charges_ov[i_pos * n_virt + b_pos];
                    transition_vv += amplitudes[i_pos * n_virt + a_pos] * dot(q_ci, &pot_x);
                }
                q_vv[a_pos * n_virt + b_pos] +=
                    diag_w_transition_vv_scale * transition_hplus_scale * transition_vv;
            }
            if a >= orbital_energies.len() || b >= orbital_energies.len() {
                return Err(Gfn2Error::InvalidInput(
                    "TDA virtual orbital index out of range".to_string(),
                ));
            }
        }
    }

    let mut q_ov = vec![0.0_f64; space.len()];
    let mut q_vo = vec![0.0_f64; space.len()];
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for a_pos in 0..n_virt {
            let a = space.virtuals[a_pos];
            let idx = i_pos * n_virt + a_pos;
            let q_ia = &charges_ov[idx];
            let mut left = diag_tdiff_scale * tdiff_hplus_scale * dot(q_ia, &pot_tdiff);
            let mut right = 0.0;
            if transition_hplus_scale != 0.0 {
                for c_pos in 0..n_virt {
                    let q_ac = transition_shell_charge_for_mo_pair(
                        basis,
                        mos,
                        &sc,
                        a,
                        space.virtuals[c_pos],
                    )?;
                    left += diag_transition_scale
                        * transition_hplus_scale
                        * amplitudes[i_pos * n_virt + c_pos]
                        * dot(&q_ac, &pot_x);
                }
                for k_pos in 0..n_occ {
                    let q_ki = transition_shell_charge_for_mo_pair(
                        basis,
                        mos,
                        &sc,
                        space.occupied[k_pos],
                        i,
                    )?;
                    right += diag_transition_scale
                        * transition_hplus_scale
                        * amplitudes[k_pos * n_virt + a_pos]
                        * dot(&q_ki, &pot_x);
                }
            }
            q_ov[idx] = left;
            q_vo[idx] = right;
        }
    }

    Ok(TdaLagrangianTerms {
        space,
        t_oo,
        t_vv,
        q_oo,
        q_vv,
        q_ov,
        q_vo,
        charges_oo,
        charges_ov,
    })
}

fn induced_shell_charges(
    n_shells: usize,
    pair_charges: &[Vec<f64>],
    weights: &[f64],
) -> Result<Vec<f64>> {
    if pair_charges.len() != weights.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA induced shell-charge vector length mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; n_shells];
    for (charges, &weight) in pair_charges.iter().zip(weights.iter()) {
        if charges.len() != n_shells {
            return Err(Gfn2Error::InvalidInput(
                "TDA induced shell-charge shell dimension mismatch".to_string(),
            ));
        }
        if weight == 0.0 {
            continue;
        }
        for (dst, &charge) in out.iter_mut().zip(charges.iter()) {
            *dst += weight * charge;
        }
    }
    Ok(out)
}

fn transition_shell_charge_for_mo_pair(
    basis: &BasisSet,
    mos: &Matrix,
    sc: &Matrix,
    left: usize,
    right: usize,
) -> Result<Vec<f64>> {
    if mos.rows() != sc.rows() || mos.cols() != sc.cols() {
        return Err(Gfn2Error::InvalidInput(
            "TDA arbitrary transition-charge matrix dimensions differ".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            out[shell_idx] -= mos[(mu, right)] * sc[(mu, left)] + mos[(mu, left)] * sc[(mu, right)];
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn tda_lagrangian_density_matrices(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    ground_state_density: &Matrix,
    amplitudes: &[f64],
    omega: f64,
    z_vector: &[f64],
    coupling_scale: f64,
) -> Result<(Matrix, Matrix)> {
    let tdiff_hplus_scale = coupling_scale;
    let transition_hplus_scale = coupling_scale;
    let terms = tda_lagrangian_terms(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        amplitudes,
        omega,
        tdiff_hplus_scale,
        transition_hplus_scale,
    )?;
    let space = &terms.space;
    if z_vector.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "TDA Lagrangian Z-vector length mismatch".to_string(),
        ));
    }
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();
    let diag_z_scale = 1.0;
    let diag_density_t_scale = 1.0;
    let mut density_response = Matrix::zeros(mos.rows(), mos.rows());
    let hole = terms.t_oo.iter().map(|&v| -v).collect::<Vec<_>>();
    let hole = hole
        .iter()
        .map(|&v| diag_density_t_scale * v)
        .collect::<Vec<_>>();
    let t_vv_density = terms
        .t_vv
        .iter()
        .map(|&v| diag_density_t_scale * v)
        .collect::<Vec<_>>();
    add_mo_block_to_ao(
        &mut density_response,
        mos,
        &space.occupied,
        &space.occupied,
        &hole,
    );
    add_mo_block_to_ao(
        &mut density_response,
        mos,
        &space.virtuals,
        &space.virtuals,
        &t_vv_density,
    );
    let z_lower = {
        let mut out = vec![0.0_f64; n_virt * n_occ];
        for i_pos in 0..n_occ {
            for a_pos in 0..n_virt {
                out[a_pos * n_occ + i_pos] = diag_z_scale * z_vector[i_pos * n_virt + a_pos];
            }
        }
        out
    };
    add_mo_block_to_ao(
        &mut density_response,
        mos,
        &space.virtuals,
        &space.occupied,
        &z_lower,
    );
    let diag_w_oo_scale = 1.0;
    let diag_w_vv_scale = 1.0;
    let diag_w_ov_scale = 1.0;
    let mut w_mo = Matrix::zeros(mos.cols(), mos.cols());
    let scaled_z_vector = z_vector
        .iter()
        .map(|&z| diag_z_scale * z)
        .collect::<Vec<_>>();
    let induced_z = induced_shell_charges(basis.shells.len(), &terms.charges_ov, &scaled_z_vector)?;
    let pot_z = matrix_vector_product(shell_scc_kernel, &induced_z)?;
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for j_pos in i_pos..n_occ {
            let j = space.occupied[j_pos];
            let idx = i_pos * n_occ + j_pos;
            let hz = tdiff_hplus_scale * dot(&terms.charges_oo[idx], &pot_z);
            let denom = if i == j { 2.0 } else { 1.0 };
            w_mo[(i, j)] = diag_w_oo_scale * (terms.q_oo[idx] + hz) / denom;
        }
    }
    for a_pos in 0..n_virt {
        let a = space.virtuals[a_pos];
        for b_pos in a_pos..n_virt {
            let b = space.virtuals[b_pos];
            let idx = a_pos * n_virt + b_pos;
            let denom = if a == b { 2.0 } else { 1.0 };
            w_mo[(a, b)] = diag_w_vv_scale * terms.q_vv[idx] / denom;
        }
    }
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for a_pos in 0..n_virt {
            let a = space.virtuals[a_pos];
            let idx = i_pos * n_virt + a_pos;
            w_mo[(a, i)] =
                diag_w_ov_scale * (terms.q_vo[idx] + orbital_energies[i] * scaled_z_vector[idx]);
        }
    }
    let mut energy_weighted = Matrix::zeros(mos.rows(), mos.rows());
    for p in 0..mos.cols() {
        for q in 0..mos.cols() {
            let coeff = w_mo[(p, q)];
            if coeff != 0.0 {
                add_mo_outer(&mut energy_weighted, mos, p, q, coeff);
            }
        }
    }
    let relaxed_density = matrix_sum(ground_state_density, &density_response)?;
    Ok((relaxed_density, energy_weighted))
}

pub fn tda_relaxed_density_matrices(
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    ground_state_density: &Matrix,
    amplitudes: &[f64],
    z_vector: &[f64],
) -> Result<(Matrix, Matrix)> {
    let space = CphfSpace::from_occupations(occupations)?;
    if mos.cols() != occupations.len()
        || orbital_energies.len() != occupations.len()
        || ground_state_density.rows() != mos.rows()
        || ground_state_density.cols() != mos.rows()
        || amplitudes.len() != space.len()
        || z_vector.len() != space.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "TDA relaxed density dimensions are inconsistent".to_string(),
        ));
    }
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();
    let (hole, particle, _) = tda_unrelaxed_density_blocks(amplitudes, n_occ, n_virt)?;
    let mut density = ground_state_density.clone();
    add_mo_block_to_ao(&mut density, mos, &space.occupied, &space.occupied, &hole);
    add_mo_block_to_ao(
        &mut density,
        mos,
        &space.virtuals,
        &space.virtuals,
        &particle,
    );
    let mut energy_weighted = Matrix::zeros(mos.rows(), mos.rows());
    for (idx, &(i, a)) in space.pairs.iter().enumerate() {
        add_symmetric_mo_outer(&mut density, mos, i, a, z_vector[idx]);
        add_symmetric_mo_outer(
            &mut energy_weighted,
            mos,
            i,
            a,
            0.5 * (z_vector[idx] + amplitudes[idx]) * orbital_energies[i],
        );
    }
    // Energy-weighted contributions of the unrelaxed difference-density diagonal
    // blocks.  Within the canonical occupied and virtual subspaces the Fock
    // matrix is diagonal with orbital energies, so the energy-weighted density
    // of the hole/particle blocks is W_ij = (eps_i+eps_j)/2 hole_ij and
    // W_ab = (eps_a+eps_b)/2 particle_ab.  Omitting these (keeping only the ov
    // block) under-counts the Pulay -Tr[W dS] term of the excitation gradient.
    let mut hole_ew = vec![0.0_f64; n_occ * n_occ];
    for i_pos in 0..n_occ {
        let i = space.occupied[i_pos];
        for j_pos in 0..n_occ {
            let j = space.occupied[j_pos];
            hole_ew[i_pos * n_occ + j_pos] =
                0.5 * (orbital_energies[i] + orbital_energies[j]) * hole[i_pos * n_occ + j_pos];
        }
    }
    add_mo_block_to_ao(
        &mut energy_weighted,
        mos,
        &space.occupied,
        &space.occupied,
        &hole_ew,
    );
    let mut particle_ew = vec![0.0_f64; n_virt * n_virt];
    for a_pos in 0..n_virt {
        let a = space.virtuals[a_pos];
        for b_pos in 0..n_virt {
            let b = space.virtuals[b_pos];
            particle_ew[a_pos * n_virt + b_pos] = 0.5
                * (orbital_energies[a] + orbital_energies[b])
                * particle[a_pos * n_virt + b_pos];
        }
    }
    add_mo_block_to_ao(
        &mut energy_weighted,
        mos,
        &space.virtuals,
        &space.virtuals,
        &particle_ew,
    );
    Ok((density, energy_weighted))
}

fn open_shell_tda_relaxed_density_matrices(
    problem: &OpenShellTdaProblem<'_>,
    alpha_energies: &[f64],
    beta_energies: &[f64],
    electronic: &ElectronicResult,
    amplitudes: &[f64],
    z_vector: &[f64],
) -> Result<(Matrix, Matrix)> {
    if amplitudes.len() != problem.len() || z_vector.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell relaxed TD density dimensions are inconsistent".to_string(),
        ));
    }
    let n = electronic.basis.len();
    let mut density = Matrix::zeros(n, n);
    let mut energy_weighted = Matrix::zeros(n, n);
    add_weighted_mo_density(&mut density, problem.alpha_mos, problem.alpha_occupations)?;
    add_weighted_mo_density(&mut density, problem.beta_mos, problem.beta_occupations)?;
    let alpha_space = cphf_space_allow_empty(problem.alpha_occupations)?;
    let beta_space = cphf_space_allow_empty(problem.beta_occupations)?;
    let mut alpha_x = vec![0.0_f64; alpha_space.len()];
    let mut alpha_z = vec![0.0_f64; alpha_space.len()];
    let mut beta_x = vec![0.0_f64; beta_space.len()];
    let mut beta_z = vec![0.0_f64; beta_space.len()];
    let alpha_pair_index = pair_index_map(&alpha_space);
    let beta_pair_index = pair_index_map(&beta_space);
    for (idx, label) in problem.labels.iter().enumerate() {
        match label.spin {
            SpinChannel::Alpha => {
                let key = (label.occupied, label.virtual_orbital);
                let pos = alpha_pair_index.get(&key).copied().ok_or_else(|| {
                    Gfn2Error::InvalidInput("alpha open-shell TD pair map mismatch".to_string())
                })?;
                alpha_x[pos] = amplitudes[idx];
                alpha_z[pos] = z_vector[idx];
            }
            SpinChannel::Beta => {
                let key = (label.occupied, label.virtual_orbital);
                let pos = beta_pair_index.get(&key).copied().ok_or_else(|| {
                    Gfn2Error::InvalidInput("beta open-shell TD pair map mismatch".to_string())
                })?;
                beta_x[pos] = amplitudes[idx];
                beta_z[pos] = z_vector[idx];
            }
        }
    }
    add_open_shell_channel_relaxation(
        &mut density,
        &mut energy_weighted,
        problem.alpha_mos,
        alpha_energies,
        &alpha_space,
        &alpha_x,
        &alpha_z,
    )?;
    add_open_shell_channel_relaxation(
        &mut density,
        &mut energy_weighted,
        problem.beta_mos,
        beta_energies,
        &beta_space,
        &beta_x,
        &beta_z,
    )?;
    Ok((density, energy_weighted))
}

fn add_weighted_mo_density(out: &mut Matrix, mos: &Matrix, occupations: &[f64]) -> Result<()> {
    if mos.cols() != occupations.len() || out.rows() != mos.rows() || out.cols() != mos.rows() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell ground density dimensions are inconsistent".to_string(),
        ));
    }
    for (orb, &occ) in occupations.iter().enumerate() {
        if occ.abs() <= 1.0e-14 {
            continue;
        }
        for mu in 0..mos.rows() {
            for nu in 0..mos.rows() {
                out[(mu, nu)] += occ * mos[(mu, orb)] * mos[(nu, orb)];
            }
        }
    }
    Ok(())
}

fn pair_index_map(space: &CphfSpace) -> BTreeMap<(usize, usize), usize> {
    space
        .pairs
        .iter()
        .enumerate()
        .map(|(idx, &pair)| (pair, idx))
        .collect()
}

fn add_open_shell_channel_relaxation(
    density: &mut Matrix,
    energy_weighted: &mut Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    space: &CphfSpace,
    amplitudes: &[f64],
    z_vector: &[f64],
) -> Result<()> {
    if amplitudes.len() != space.len() || z_vector.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell channel TD vector dimensions are inconsistent".to_string(),
        ));
    }
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();
    if amplitudes.is_empty() {
        return Ok(());
    }
    let (hole, particle, _) = tda_unrelaxed_density_blocks(amplitudes, n_occ, n_virt)?;
    add_mo_block_to_ao(density, mos, &space.occupied, &space.occupied, &hole);
    add_mo_block_to_ao(density, mos, &space.virtuals, &space.virtuals, &particle);
    for (idx, &(i, a)) in space.pairs.iter().enumerate() {
        add_symmetric_mo_outer(density, mos, i, a, z_vector[idx]);
        add_symmetric_mo_outer(
            energy_weighted,
            mos,
            i,
            a,
            0.5 * (z_vector[idx] + amplitudes[idx]) * orbital_energies[i],
        );
    }
    Ok(())
}

fn solve_tda_dense_with_amplitudes_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.gamma.solve_dense");
    let space = CphfSpace::from_occupations(occupations)?;
    let spin_channel = options.spin_adaptation.closed_shell_channel()?;
    let n = space.len();
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = match spin_channel {
        ClosedShellSpinChannel::Singlet => {
            let _profile = crate::profile::scope("td_gfn2.gamma.precompute_transition_charges");
            Some(transition_shell_charges(basis, mos, occupations, overlap)?)
        }
        ClosedShellSpinChannel::Triplet => None,
    };
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = match spin_channel {
            ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &orbital_gaps,
                transition.as_deref(),
                2.0,
                &[unit],
            )?
            .remove(0),
            ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &orbital_gaps,
                None,
                0.0,
                &[unit],
            )?
            .remove(0),
        };
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let weighted_dipoles = match (spin_channel, dipoles) {
        (ClosedShellSpinChannel::Singlet, Some((dx, dy, dz))) => Some(
            precompute_weighted_mo_dipoles(mos, occupations, &space, dx, dy, dz)?,
        ),
        _ => None,
    };
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = match &weighted_dipoles {
            Some(d) => transition_dipole_from_weighted(&amplitudes, d),
            None => Vec3::zero(),
        };
        let mu2 = transition_dipole.norm2();
        let omega = eig.values[state];
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * mu2
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: dominant_excitations(occupations, &amplitudes, 8)?,
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_open_shell_tda_dense_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    alpha_mos: &Matrix,
    alpha_energies: &[f64],
    alpha_occupations: &[f64],
    beta_mos: &Matrix,
    beta_energies: &[f64],
    beta_occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve");
    let problem = OpenShellTdaProblem::build(
        basis,
        shell_scc_kernel,
        alpha_mos,
        alpha_energies,
        alpha_occupations,
        beta_mos,
        beta_energies,
        beta_occupations,
        overlap,
    )?;
    if options.spin_adaptation != TdaSpinAdaptation::SpinConserving {
        return solve_open_shell_spin_adapted_tda_problem_with_amplitudes(
            &problem, dipoles, options,
        );
    }
    solve_open_shell_tda_problem_with_amplitudes(&problem, dipoles, options)
}

fn solve_open_shell_tda_problem_with_amplitudes(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    if problem.len() <= dense_tda_cutoff(options) {
        return solve_open_shell_tda_problem_dense(problem, dipoles, options);
    }
    solve_open_shell_tda_problem_davidson(problem, dipoles, options)
}

fn solve_open_shell_tda_problem_dense(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_dense_matrix");
    let n = problem.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = problem.sigma(&unit)?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = if let Some((dx, dy, dz)) = dipoles {
            problem.transition_dipole(&amplitudes, dx, dy, dz)?
        } else {
            Vec3::zero()
        };
        let omega = eig.values[state];
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_open_shell_tda_problem_davidson(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_davidson");
    let n = problem.len();
    if n == 0 || options.n_states == 0 {
        return Ok(TdaResultWithAmplitudes {
            result: TdaResult {
                states: Vec::new(),
                n_iterations: 0,
                converged: true,
            },
            amplitudes: Vec::new(),
        });
    }
    let n_states = options.n_states.min(n);
    let tol = options.davidson_tol.max(1.0e-12);
    let max_iter = options.max_davidson_iter.max(1);
    let diagonal = &problem.diagonal;

    let n_guess = (n_states * options.n_guess_multiplier.max(1))
        .max(n_states + 2)
        .min(n);
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&lhs, &rhs| {
        diagonal[lhs]
            .partial_cmp(&diagonal[rhs])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut basis_vectors = Vec::<Vec<f64>>::with_capacity(n_guess);
    for &idx in order.iter().take(n_guess) {
        let mut unit = vec![0.0; n];
        unit[idx] = 1.0;
        basis_vectors.push(unit);
    }
    let mut sigma_vectors = Vec::with_capacity(basis_vectors.len());
    for vector in &basis_vectors {
        sigma_vectors.push(problem.sigma(vector)?);
    }

    let max_subspace =
        n.min((n_states * options.n_guess_multiplier.max(4) * 4).max(n_guess + n_states + 4));
    let mut final_values = Vec::new();
    let mut final_vectors = Vec::new();
    let mut final_converged = false;
    let mut iterations = 0;

    for iter in 1..=max_iter {
        iterations = iter;
        let projected = {
            let _p = crate::profile::scope("td_gfn2.davidson.projected_matrix");
            projected_matrix(&basis_vectors, &sigma_vectors)?
        };
        let eig = {
            let _p = crate::profile::scope("td_gfn2.davidson.subspace_eigen");
            symmetric_eigen_jacobi(
                &projected,
                tol,
                100 * projected.rows().max(1) * projected.rows().max(1),
            )?
        };
        let take = n_states.min(eig.values.len());
        let mut ritz_values = Vec::with_capacity(take);
        let mut ritz_vectors = Vec::with_capacity(take);
        let mut residuals = Vec::with_capacity(take);
        let mut converged_count = 0;

        for state in 0..take {
            let sub = eig.vectors.column(state);
            let x = combine_vectors(&basis_vectors, &sub);
            let ax = combine_vectors(&sigma_vectors, &sub);
            let omega = eig.values[state];
            let mut residual = ax.clone();
            axpy(&mut residual, &x, -omega);
            let rnorm = vector_norm(&residual);
            if rnorm <= tol {
                converged_count += 1;
            }
            ritz_values.push(omega);
            ritz_vectors.push(x);
            residuals.push(residual);
        }

        if converged_count >= take {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = true;
            break;
        }

        let mut corrections = Vec::new();
        for state in 0..take {
            if vector_norm(&residuals[state]) <= tol {
                continue;
            }
            let omega = ritz_values[state];
            let mut correction = residuals[state]
                .iter()
                .zip(diagonal.iter())
                .map(|(&r, &d)| {
                    let denom = omega - d;
                    if denom.abs() > 1.0e-8 {
                        r / denom
                    } else {
                        let safe = if denom >= 0.0 { 1.0e-8 } else { -1.0e-8 };
                        r / safe
                    }
                })
                .collect::<Vec<_>>();
            if orthonormalize_against(&mut correction, &basis_vectors, &corrections, 1.0e-10) {
                corrections.push(correction);
            }
        }

        if corrections.is_empty() || basis_vectors.len() + corrections.len() > max_subspace {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = false;
            break;
        }

        let mut new_sigmas = Vec::with_capacity(corrections.len());
        for correction in &corrections {
            new_sigmas.push(problem.sigma(correction)?);
        }
        basis_vectors.extend(corrections);
        sigma_vectors.extend(new_sigmas);

        final_values = ritz_values;
        final_vectors = ritz_vectors;
    }

    let mut states = Vec::with_capacity(final_vectors.len());
    let mut state_amplitudes = Vec::with_capacity(final_vectors.len());
    for (omega, amplitudes) in final_values.into_iter().zip(final_vectors.into_iter()) {
        let transition_dipole = if let Some((dx, dy, dz)) = dipoles {
            problem.transition_dipole(&amplitudes, dx, dy, dz)?
        } else {
            Vec3::zero()
        };
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: iterations,
            converged: final_converged,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_open_shell_spin_adapted_tda_problem_with_amplitudes(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_spin_adapted");
    let alpha_indices = problem.spin_channel_indices(SpinChannel::Alpha);
    let beta_indices = problem.spin_channel_indices(SpinChannel::Beta);
    if problem.spin_adapted_oscillator_allowed(options)? {
        let mut fallback = options;
        fallback.spin_adaptation = TdaSpinAdaptation::SpinConserving;
        return solve_open_shell_tda_problem_with_amplitudes(problem, dipoles, fallback);
    }
    validate_matching_open_shell_spin_pairs(problem, &alpha_indices, &beta_indices)?;
    let beta_sign = problem.spin_adapted_beta_sign(options)?;
    let n = alpha_indices.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = open_shell_spin_adapted_sigma(
            problem,
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &unit,
        )?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let oscillator_allowed = problem.spin_adapted_oscillator_allowed(options)?;
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let reduced = eig.vectors.column(state);
        let full = open_shell_spin_adapted_full_amplitudes(
            problem.len(),
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &reduced,
        )?;
        let transition_dipole = if oscillator_allowed {
            if let Some((dx, dy, dz)) = dipoles {
                problem.transition_dipole(&full, dx, dy, dz)?
            } else {
                Vec3::zero()
            }
        } else {
            Vec3::zero()
        };
        let omega = eig.values[state];
        let oscillator_strength = if oscillator_allowed && omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations_from_indices(
                &reduced,
                Some(&alpha_indices),
                8,
                false,
            ),
        });
        state_amplitudes.push(full);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_tda_davidson_with_amplitudes_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.gamma.solve_davidson");
    let space = CphfSpace::from_occupations(occupations)?;
    let spin_channel = options.spin_adaptation.closed_shell_channel()?;
    let n = space.len();
    if n == 0 || options.n_states == 0 {
        return Ok(TdaResultWithAmplitudes {
            result: TdaResult {
                states: Vec::new(),
                n_iterations: 0,
                converged: true,
            },
            amplitudes: Vec::new(),
        });
    }
    let n_states = options.n_states.min(n);
    if n <= dense_tda_cutoff(options) {
        return solve_tda_dense_with_amplitudes_impl(
            basis,
            shell_scc_kernel,
            mos,
            orbital_energies,
            occupations,
            overlap,
            dipoles,
            options,
        );
    }

    let tol = options.davidson_tol.max(1.0e-12);
    let max_iter = options.max_davidson_iter.max(1);
    let diagonal = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = match spin_channel {
        ClosedShellSpinChannel::Singlet => {
            let _profile = crate::profile::scope("td_gfn2.gamma.precompute_transition_charges");
            Some(transition_shell_charges(basis, mos, occupations, overlap)?)
        }
        ClosedShellSpinChannel::Triplet => None,
    };

    let n_guess = (n_states * options.n_guess_multiplier.max(1))
        .max(n_states + 2)
        .min(n);
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&lhs, &rhs| {
        diagonal[lhs]
            .partial_cmp(&diagonal[rhs])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut basis_vectors = Vec::<Vec<f64>>::with_capacity(n_guess);
    for &idx in order.iter().take(n_guess) {
        let mut unit = vec![0.0; n];
        unit[idx] = 1.0;
        basis_vectors.push(unit);
    }
    let mut sigma_vectors = match spin_channel {
        ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
            shell_scc_kernel,
            &diagonal,
            transition.as_deref(),
            2.0,
            &basis_vectors,
        )?,
        ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
            shell_scc_kernel,
            &diagonal,
            None,
            0.0,
            &basis_vectors,
        )?,
    };

    let max_subspace =
        n.min((n_states * options.n_guess_multiplier.max(4) * 4).max(n_guess + n_states + 4));
    let mut final_values = Vec::new();
    let mut final_vectors = Vec::new();
    let mut final_converged = false;
    let mut iterations = 0;

    for iter in 1..=max_iter {
        iterations = iter;
        let projected = {
            let _p = crate::profile::scope("td_gfn2.davidson.projected_matrix");
            projected_matrix(&basis_vectors, &sigma_vectors)?
        };
        let eig = {
            let _p = crate::profile::scope("td_gfn2.davidson.subspace_eigen");
            symmetric_eigen_jacobi(
                &projected,
                tol,
                100 * projected.rows().max(1) * projected.rows().max(1),
            )?
        };
        let take = n_states.min(eig.values.len());
        let mut ritz_values = Vec::with_capacity(take);
        let mut ritz_vectors = Vec::with_capacity(take);
        let mut residuals = Vec::with_capacity(take);
        let mut converged_count = 0;

        for state in 0..take {
            let sub = eig.vectors.column(state);
            let x = combine_vectors(&basis_vectors, &sub);
            let ax = combine_vectors(&sigma_vectors, &sub);
            let omega = eig.values[state];
            let mut residual = ax.clone();
            axpy(&mut residual, &x, -omega);
            let rnorm = vector_norm(&residual);
            if rnorm <= tol {
                converged_count += 1;
            }
            ritz_values.push(omega);
            ritz_vectors.push(x);
            residuals.push(residual);
        }

        if converged_count >= take {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = true;
            break;
        }

        let mut corrections = Vec::new();
        for state in 0..take {
            if vector_norm(&residuals[state]) <= tol {
                continue;
            }
            let omega = ritz_values[state];
            let mut correction = residuals[state]
                .iter()
                .zip(diagonal.iter())
                .map(|(&r, &d)| {
                    let denom = omega - d;
                    if denom.abs() > 1.0e-8 {
                        r / denom
                    } else {
                        let safe = if denom >= 0.0 { 1.0e-8 } else { -1.0e-8 };
                        r / safe
                    }
                })
                .collect::<Vec<_>>();
            if orthonormalize_against(&mut correction, &basis_vectors, &corrections, 1.0e-10) {
                corrections.push(correction);
            }
        }

        if corrections.is_empty() || basis_vectors.len() + corrections.len() > max_subspace {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = false;
            break;
        }

        let new_sigmas = match spin_channel {
            ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &diagonal,
                transition.as_deref(),
                2.0,
                &corrections,
            )?,
            ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &diagonal,
                None,
                0.0,
                &corrections,
            )?,
        };
        basis_vectors.extend(corrections);
        sigma_vectors.extend(new_sigmas);

        final_values = ritz_values;
        final_vectors = ritz_vectors;
    }

    let _pfinal = crate::profile::scope("td_gfn2.davidson.final_states");
    let weighted_dipoles = match (spin_channel, dipoles) {
        (ClosedShellSpinChannel::Singlet, Some((dx, dy, dz))) => Some(
            precompute_weighted_mo_dipoles(mos, occupations, &space, dx, dy, dz)?,
        ),
        _ => None,
    };
    let mut states = Vec::with_capacity(final_vectors.len());
    let mut state_amplitudes = Vec::with_capacity(final_vectors.len());
    for (omega, amplitudes) in final_values.into_iter().zip(final_vectors.into_iter()) {
        let transition_dipole = match &weighted_dipoles {
            Some(d) => transition_dipole_from_weighted(&amplitudes, d),
            None => Vec3::zero(),
        };
        let mu2 = transition_dipole.norm2();
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * mu2
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: dominant_excitations(occupations, &amplitudes, 8)?,
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: iterations,
            converged: final_converged,
        },
        amplitudes: state_amplitudes,
    })
}

fn dense_tda_cutoff(options: TdaOptions) -> usize {
    (options.n_states * options.n_guess_multiplier.max(1) * 2).max(32)
}

fn projected_matrix(basis_vectors: &[Vec<f64>], sigma_vectors: &[Vec<f64>]) -> Result<Matrix> {
    if basis_vectors.len() != sigma_vectors.len() {
        return Err(Gfn2Error::InvalidInput(
            "Davidson projected-space basis/sigma length mismatch".to_string(),
        ));
    }
    let n = basis_vectors.len();
    let mut out = Matrix::zeros(n, n);
    // The Rayleigh-Ritz matrix P[i][j] = <b_i | A b_j> is symmetric for the
    // symmetric TDA operator A, so compute only the upper triangle and mirror it
    // (halves the O(m^2 * len) dot products that dominate many-state Davidson).
    for i in 0..n {
        for j in i..n {
            let value = dot(&basis_vectors[i], &sigma_vectors[j]);
            out[(i, j)] = value;
            out[(j, i)] = value;
        }
    }
    Ok(out)
}

fn combine_vectors(vectors: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
    let n = vectors.first().map_or(0, Vec::len);
    let mut out = vec![0.0; n];
    for (vector, &coeff) in vectors.iter().zip(coefficients.iter()) {
        axpy(&mut out, vector, coeff);
    }
    out
}

fn orthonormalize_against(
    vector: &mut [f64],
    basis_vectors: &[Vec<f64>],
    pending_vectors: &[Vec<f64>],
    threshold: f64,
) -> bool {
    for basis in basis_vectors.iter().chain(pending_vectors.iter()) {
        let overlap = dot(vector, basis);
        axpy(vector, basis, -overlap);
    }
    let norm = vector_norm(vector);
    if norm <= threshold {
        return false;
    }
    for value in vector.iter_mut() {
        *value /= norm;
    }
    true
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

fn validate_result_amplitudes(result: &TdaResultWithAmplitudes, name: &str) -> Result<()> {
    if result.result.states.len() != result.amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "TD-GFN2 {name} result has {} states but {} amplitude vectors",
            result.result.states.len(),
            result.amplitudes.len()
        )));
    }
    Ok(())
}

fn spin_adapt_amplitudes(alpha: &[f64], beta: &[f64], beta_sign: f64) -> Vec<f64> {
    alpha
        .iter()
        .zip(beta.iter())
        .map(|(&a, &b)| (a + beta_sign * b) * FRAC_1_SQRT_2)
        .collect()
}

fn spin_adapted_dominant_excitations(
    alpha: &[(usize, usize, f64)],
    beta: &[(usize, usize, f64)],
    beta_sign: f64,
    max_items: usize,
) -> Vec<(usize, usize, f64)> {
    let mut by_pair = BTreeMap::<(usize, usize), f64>::new();
    for &(i, a, c) in alpha {
        *by_pair.entry((i, a)).or_insert(0.0) += c * FRAC_1_SQRT_2;
    }
    for &(i, a, c) in beta {
        *by_pair.entry((i, a)).or_insert(0.0) += beta_sign * c * FRAC_1_SQRT_2;
    }
    let mut items = by_pair
        .into_iter()
        .map(|((i, a), c)| (i, a, c))
        .collect::<Vec<_>>();
    items.sort_by(|lhs, rhs| {
        rhs.2
            .abs()
            .partial_cmp(&lhs.2.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    items.truncate(max_items);
    items
}

#[derive(Clone, Debug)]
struct KPointTdaProblem<'a> {
    basis: &'a BasisSet,
    shell_scc_kernel: &'a Matrix,
    points: Vec<KPointTdaPoint>,
    response_kpoints: Vec<crate::kpoints::KPoint>,
    coupling_factor: f64,
    diagonal: Vec<f64>,
    transition_shell_charges: Vec<Vec<f64>>,
    labels: Vec<KPointExcitation>,
}

#[derive(Clone, Debug)]
struct KPointTdaPoint {
    point: KScfPoint,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
    spin: Option<SpinChannel>,
    response_index: usize,
    spin_density_sign: f64,
}

#[derive(Clone, Copy, Debug)]
struct KPointExcitation {
    point: usize,
    occupied: usize,
    virtual_orbital: usize,
}

impl<'a> KPointTdaProblem<'a> {
    fn build(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        let spin_polarized = bands.beta.is_some();
        let mut points = Vec::with_capacity(if spin_polarized {
            2 * bands.closed_or_common.len()
        } else {
            bands.closed_or_common.len()
        });
        let mut response_kpoints = Vec::with_capacity(bands.closed_or_common.len());
        let mut diagonal = Vec::new();
        let mut transitions = Vec::new();
        let mut labels = Vec::new();

        if let Some(beta_points) = bands.beta {
            if beta_points.len() != bands.closed_or_common.len() {
                return Err(Gfn2Error::InvalidInput(
                    "k-point open-shell TD-GFN2 alpha/beta k-point counts differ".to_string(),
                ));
            }
            for (alpha, beta) in bands
                .closed_or_common
                .into_iter()
                .zip(beta_points.into_iter())
            {
                let response_index = response_kpoints.len();
                ensure_same_kpoint(alpha.kpoint, beta.kpoint, response_index)?;
                response_kpoints.push(alpha.kpoint);
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    alpha,
                    Some(SpinChannel::Alpha),
                    response_index,
                    1.0,
                )?;
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    beta,
                    Some(SpinChannel::Beta),
                    response_index,
                    -1.0,
                )?;
            }
        } else {
            for point in bands.closed_or_common {
                let response_index = response_kpoints.len();
                response_kpoints.push(point.kpoint);
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    point,
                    None,
                    response_index,
                    0.0,
                )?;
            }
        }

        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 requires at least one occupied-virtual band pair".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            response_kpoints,
            coupling_factor: if spin_polarized { 1.0 } else { 2.0 },
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn is_spin_polarized(&self) -> bool {
        self.points.iter().any(|point| point.spin.is_some())
    }

    fn reference_multiplicity(&self) -> Result<usize> {
        let mut n_alpha = 0.0_f64;
        let mut n_beta = 0.0_f64;
        for point in &self.points {
            let electron_count = point
                .point
                .bands
                .iter()
                .map(|band| band.occupation * point.point.kpoint.weight)
                .sum::<f64>();
            match point.spin {
                Some(SpinChannel::Alpha) => n_alpha += electron_count,
                Some(SpinChannel::Beta) => n_beta += electron_count,
                None => {
                    n_alpha += 0.5 * electron_count;
                    n_beta += 0.5 * electron_count;
                }
            }
        }
        let unpaired = (n_alpha - n_beta).abs().round();
        if ((n_alpha - n_beta).abs() - unpaired).abs() > 1.0e-6 {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 reference spin population is not integer".to_string(),
            ));
        }
        Ok(unpaired as usize + 1)
    }

    fn spin_adapted_beta_sign(&self, options: TdaOptions) -> Result<f64> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(1.0);
        };
        let reference_multiplicity = self.reference_multiplicity()?;
        if target_multiplicity == reference_multiplicity {
            return Ok(1.0);
        }
        if target_multiplicity == reference_multiplicity + 2 {
            return Ok(-1.0);
        }
        if reference_multiplicity == 1 && target_multiplicity == 3 {
            return Ok(-1.0);
        }
        Err(Gfn2Error::InvalidInput(format!(
            "spin-pure k-point TD-GFN2 target multiplicity {target_multiplicity} requires spin-flip CSF response from reference multiplicity {reference_multiplicity}; the current analytical-gradient contraction supports the spin-conserving spin-adapted sectors M and M+2"
        )))
    }

    fn spin_channel_indices(&self, spin: SpinChannel) -> Vec<usize> {
        self.labels
            .iter()
            .enumerate()
            .filter_map(|(idx, label)| (self.points[label.point].spin == Some(spin)).then_some(idx))
            .collect()
    }

    fn sigma(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.basis.shells.len();
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        let potential = matrix_vector_product(self.shell_scc_kernel, &induced)?;
        let mut out = vec![0.0_f64; self.len()];
        for idx in 0..self.len() {
            let coupling = self.transition_shell_charges[idx]
                .iter()
                .zip(potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
            out[idx] = self.diagonal[idx] * amplitudes[idx] + self.coupling_factor * coupling;
        }
        Ok(out)
    }

    fn induced_transition_shell_charges(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.basis.shells.len();
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        Ok(induced)
    }

    fn transition_dipole(&self, amplitudes: &[f64]) -> Result<Vec3> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 transition-dipole amplitude length mismatch".to_string(),
            ));
        }
        let mut out = Vec3::zero();
        for (idx, label) in self.labels.iter().enumerate() {
            let point = &self.points[label.point].point;
            let occupied = &point.bands[label.occupied];
            let virtual_band = &point.bands[label.virtual_orbital];
            let weight = amplitudes[idx] * (point.kpoint.weight * occupied.occupation).sqrt();
            out.x += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_x, occupied, virtual_band)?;
            out.y += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_y, occupied, virtual_band)?;
            out.z += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_z, occupied, virtual_band)?;
        }
        Ok(out)
    }

    fn dominant_excitations(
        &self,
        amplitudes: &[f64],
        max_items: usize,
    ) -> Vec<(usize, usize, f64)> {
        self.dominant_excitations_from_indices(amplitudes, None, max_items, true)
    }

    fn dominant_excitations_from_indices(
        &self,
        amplitudes: &[f64],
        indices: Option<&[usize]>,
        max_items: usize,
        include_spin_offset: bool,
    ) -> Vec<(usize, usize, f64)> {
        let nband = self.points.first().map_or(0, |p| p.point.bands.len());
        let mut items = match indices {
            Some(indices) => indices
                .iter()
                .zip(amplitudes.iter())
                .map(|(&global_idx, &c)| {
                    let label = &self.labels[global_idx];
                    let point = &self.points[label.point];
                    let spin_offset = if include_spin_offset {
                        match point.spin {
                            Some(SpinChannel::Beta) => self.response_kpoints.len() * nband,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    (
                        spin_offset + point.response_index * nband + label.occupied,
                        spin_offset + point.response_index * nband + label.virtual_orbital,
                        c,
                    )
                })
                .collect::<Vec<_>>(),
            None => self
                .labels
                .iter()
                .zip(amplitudes.iter())
                .map(|(label, &c)| {
                    let point = &self.points[label.point];
                    let spin_offset = if include_spin_offset {
                        match point.spin {
                            Some(SpinChannel::Beta) => self.response_kpoints.len() * nband,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    (
                        spin_offset + point.response_index * nband + label.occupied,
                        spin_offset + point.response_index * nband + label.virtual_orbital,
                        c,
                    )
                })
                .collect::<Vec<_>>(),
        };
        items.sort_by(|a, b| {
            b.2.abs()
                .partial_cmp(&a.2.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items.truncate(max_items);
        items
    }
}

fn kpoint_tda_kernel_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    problem: &KPointTdaProblem<'_>,
    amplitudes: &[f64],
    compute_stress: bool,
) -> Result<crate::native_gradient::ShellIesGradientStress> {
    let induced = problem.induced_transition_shell_charges(amplitudes)?;
    let mut out = shell_resolved_ies_gradient_stress(
        system,
        model,
        problem.basis,
        &induced,
        model.cutoffs.scc_short_range,
    )?;
    let scale = 2.0 * problem.coupling_factor;
    for g in &mut out.gradient {
        *g = *g * scale;
    }
    for f in &mut out.forces {
        *f = *f * scale;
    }
    out.energy *= scale;
    if compute_stress {
        for a in 0..3 {
            for b in 0..3 {
                out.stress[a][b] *= scale;
            }
        }
    } else {
        out.stress = [[0.0; 3]; 3];
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn append_kpoint_tda_channel(
    basis: &BasisSet,
    points: &mut Vec<KPointTdaPoint>,
    diagonal: &mut Vec<f64>,
    transitions: &mut Vec<Vec<f64>>,
    labels: &mut Vec<KPointExcitation>,
    point: KScfPoint,
    spin: Option<SpinChannel>,
    response_index: usize,
    spin_density_sign: f64,
) -> Result<()> {
    let point_index = points.len();
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    let expected_occ = if spin.is_some() { 1.0 } else { 2.0 };
    for (band_idx, band) in point.bands.iter().enumerate() {
        let integer =
            band.occupation.abs() <= 1.0e-8 || (band.occupation - expected_occ).abs() <= 1.0e-8;
        if !integer {
            let reference = if spin.is_some() {
                "open-shell spin-channel"
            } else {
                "closed-shell"
            };
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 requires integer {reference} band occupations; disable electronic temperature"
            )));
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
            let mut q = kpoint_transition_shell_charge(basis, &point, i, a)?;
            let scale = point.kpoint.weight.sqrt();
            for value in &mut q {
                *value *= scale;
            }
            diagonal.push(gap);
            transitions.push(q);
            labels.push(KPointExcitation {
                point: point_index,
                occupied: i,
                virtual_orbital: a,
            });
        }
    }
    points.push(KPointTdaPoint {
        point,
        occupied,
        virtuals,
        spin,
        response_index,
        spin_density_sign,
    });
    Ok(())
}

fn ensure_same_kpoint(
    lhs: crate::kpoints::KPoint,
    rhs: crate::kpoints::KPoint,
    index: usize,
) -> Result<()> {
    for axis in 0..3 {
        if (lhs.fractional[axis] - rhs.fractional[axis]).abs() > 1.0e-12 {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point open-shell TD-GFN2 alpha/beta point {index} differs on axis {axis}"
            )));
        }
    }
    if (lhs.weight - rhs.weight).abs() > 1.0e-12 {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point open-shell TD-GFN2 alpha/beta point {index} weights differ"
        )));
    }
    Ok(())
}

fn solve_kpoint_tda_problem_with_amplitudes(
    problem: &KPointTdaProblem<'_>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.solve_dense_problem");
    match options.spin_adaptation {
        TdaSpinAdaptation::SpinConserving => {}
        TdaSpinAdaptation::Singlet if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Multiplicity(1) if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Triplet | TdaSpinAdaptation::Multiplicity(3)
            if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Multiplicity(m) if !problem.is_spin_polarized() => {
            return Err(Gfn2Error::InvalidInput(format!(
                "closed-shell k-point single-reference TD-GFN2 has no spin-pure single-excitation subspace for multiplicity {m}; supported closed-shell target multiplicities are 1 and 3"
            )));
        }
        TdaSpinAdaptation::Singlet
        | TdaSpinAdaptation::Triplet
        | TdaSpinAdaptation::Multiplicity(_) => {
            return solve_kpoint_spin_adapted_tda_problem_with_amplitudes(problem, options);
        }
    }
    let triplet_like = matches!(
        options.spin_adaptation,
        TdaSpinAdaptation::Triplet | TdaSpinAdaptation::Multiplicity(3)
    ) && !problem.is_spin_polarized();
    let n = problem.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = if triplet_like {
            problem
                .diagonal
                .iter()
                .zip(unit.iter())
                .map(|(&gap, &x)| gap * x)
                .collect::<Vec<_>>()
        } else {
            problem.sigma(&unit)?
        };
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = if triplet_like {
            Vec3::zero()
        } else {
            problem.transition_dipole(&amplitudes)?
        };
        let omega = eig.values[state];
        let oscillator_strength = if !triplet_like && omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_kpoint_spin_adapted_tda_problem_with_amplitudes(
    problem: &KPointTdaProblem<'_>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.solve_spin_adapted");
    if !problem.is_spin_polarized() {
        return Err(Gfn2Error::InvalidInput(
            "k-point spin-adapted TD-GFN2 requires an open-shell spin-polarized reference"
                .to_string(),
        ));
    }
    let alpha_indices = problem.spin_channel_indices(SpinChannel::Alpha);
    let beta_indices = problem.spin_channel_indices(SpinChannel::Beta);
    let target_is_reference = options
        .spin_adaptation
        .target_multiplicity()
        .map_or(false, |m| {
            problem
                .reference_multiplicity()
                .map_or(false, |reference| m == reference)
        });
    if target_is_reference {
        let mut fallback = options;
        fallback.spin_adaptation = TdaSpinAdaptation::SpinConserving;
        return solve_kpoint_tda_problem_with_amplitudes(problem, fallback);
    }
    if alpha_indices.is_empty() || beta_indices.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point spin-adapted TD-GFN2 requires alpha and beta occupied-virtual pairs; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    validate_matching_kpoint_spin_pairs(problem, &alpha_indices, &beta_indices)?;
    let beta_sign = problem.spin_adapted_beta_sign(options)?;
    let oscillator_allowed = options
        .spin_adaptation
        .target_multiplicity()
        .map_or(true, |m| {
            problem.reference_multiplicity().map_or(false, |r| m == r)
        });
    let n = alpha_indices.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma =
            kpoint_spin_adapted_sigma(problem, &alpha_indices, &beta_indices, beta_sign, &unit)?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state_idx in 0..n_states {
        let reduced = eig.vectors.column(state_idx);
        let full = kpoint_spin_adapted_full_amplitudes(
            problem.len(),
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &reduced,
        )?;
        let omega = eig.values[state_idx];
        let transition_dipole = if oscillator_allowed {
            problem.transition_dipole(&full)?
        } else {
            Vec3::zero()
        };
        let oscillator_strength = match options.spin_adaptation {
            _ if oscillator_allowed && omega > 0.0 => {
                (2.0 / 3.0) * omega * transition_dipole.norm2()
            }
            _ => 0.0,
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations_from_indices(
                &reduced,
                Some(&alpha_indices),
                8,
                false,
            ),
        });
        state_amplitudes.push(full);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn validate_matching_kpoint_spin_pairs(
    problem: &KPointTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
) -> Result<()> {
    if alpha_indices.len() != beta_indices.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point spin-adapted TD-GFN2 requires matching alpha/beta pair counts; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    for (pair_idx, (&alpha_idx, &beta_idx)) in
        alpha_indices.iter().zip(beta_indices.iter()).enumerate()
    {
        let alpha = problem.labels[alpha_idx];
        let beta = problem.labels[beta_idx];
        let alpha_point = &problem.points[alpha.point];
        let beta_point = &problem.points[beta.point];
        if alpha_point.response_index != beta_point.response_index
            || alpha.occupied != beta.occupied
            || alpha.virtual_orbital != beta.virtual_orbital
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point spin-adapted TD-GFN2 requires matching alpha/beta occupied-virtual labels; pair {pair_idx} differs, so arbitrary-multiplicity spin adaptation is not available"
            )));
        }
    }
    Ok(())
}

fn kpoint_spin_adapted_full_amplitudes(
    n_full: usize,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if alpha_indices.len() != beta_indices.len() || alpha_indices.len() != amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point spin-adapted TDA vector length mismatch".to_string(),
        ));
    }
    let mut full = vec![0.0_f64; n_full];
    for ((&alpha_idx, &beta_idx), &amp) in alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .zip(amplitudes.iter())
    {
        if alpha_idx >= n_full || beta_idx >= n_full {
            return Err(Gfn2Error::InvalidInput(
                "k-point spin-adapted TDA index is out of range".to_string(),
            ));
        }
        full[alpha_idx] = amp * FRAC_1_SQRT_2;
        full[beta_idx] = beta_sign * amp * FRAC_1_SQRT_2;
    }
    Ok(full)
}

fn kpoint_spin_adapted_sigma(
    problem: &KPointTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    let full = kpoint_spin_adapted_full_amplitudes(
        problem.len(),
        alpha_indices,
        beta_indices,
        beta_sign,
        amplitudes,
    )?;
    let sigma = problem.sigma(&full)?;
    Ok(alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .map(|(&alpha_idx, &beta_idx)| {
            (sigma[alpha_idx] + beta_sign * sigma[beta_idx]) * FRAC_1_SQRT_2
        })
        .collect())
}

/// Symmetric Mulliken transition shell charges for a Bloch excitation `i -> a`.
///
/// The shell charge is `q^A = Re( <i|S|a>_A + <a|S|i>_A )`, the symmetric
/// Mulliken partition of the transition density restricted to shell `A`. BOTH
/// orderings are required: although `<i|S|a> = <a|S|i>* ` so they share the same
/// (zero) total, their per-shell partial sums differ by the inter-atomic overlap
/// (`<i|S|a>_A ~ c_i c_a (1-S_AB)`, `<a|S|i>_A ~ c_i c_a (1+S_AB)`). Keeping only
/// the `<i|S|a>_A` ordering (as a one-sided Mulliken population) underestimates
/// the on-shell transition charge by a factor `~1/(1+S_AB)` and collapses the
/// k-point singlet exchange onto the triplet (it folds to ~35x too-weak coupling
/// for a dispersive chain). This now matches the real-space `transition_shell_charges`
/// convention used by the Gamma path, so a single k-point reproduces the molecular
/// TDA and a Monkhorst-Pack grid band-folds onto the equivalent Gamma supercell.
fn kpoint_transition_shell_charge(
    basis: &BasisSet,
    point: &KScfPoint,
    occupied: usize,
    virtual_orbital: usize,
) -> Result<Vec<f64>> {
    let occ = &point.bands[occupied];
    let virt = &point.bands[virtual_orbital];
    let (sc_virt_re, sc_virt_im) =
        complex_matvec(&point.matrices.overlap, &virt.coeff_re, &virt.coeff_im)?;
    let (sc_occ_re, sc_occ_im) =
        complex_matvec(&point.matrices.overlap, &occ.coeff_re, &occ.coeff_im)?;
    let mut q = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            // Re(<occ|S|virt>_mu) + Re(<virt|S|occ>_mu)
            q[shell_idx] += occ.coeff_re[mu] * sc_virt_re[mu]
                + occ.coeff_im[mu] * sc_virt_im[mu]
                + virt.coeff_re[mu] * sc_occ_re[mu]
                + virt.coeff_im[mu] * sc_occ_im[mu];
        }
    }
    Ok(q)
}

fn complex_matvec(
    m: &ComplexMatrixBlock,
    x_re: &[f64],
    x_im: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if x_re.len() != x_im.len()
        || m.re.rows() != x_re.len()
        || m.re.cols() != x_re.len()
        || m.im.rows() != x_re.len()
        || m.im.cols() != x_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex matrix-vector shape mismatch".to_string(),
        ));
    }
    let re_re = matrix_vector_product(&m.re, x_re)?;
    let im_im = matrix_vector_product(&m.im, x_im)?;
    let re_im = matrix_vector_product(&m.re, x_im)?;
    let im_re = matrix_vector_product(&m.im, x_re)?;
    let mut out_re = Vec::with_capacity(x_re.len());
    let mut out_im = Vec::with_capacity(x_re.len());
    for idx in 0..x_re.len() {
        out_re.push(re_re[idx] - im_im[idx]);
        out_im.push(re_im[idx] + im_re[idx]);
    }
    Ok((out_re, out_im))
}

fn complex_mo_matrix_element_re(
    operator: &ComplexMatrixBlock,
    left: &KScfBand,
    right: &KScfBand,
) -> Result<f64> {
    let (op_re, op_im) = complex_matvec(operator, &right.coeff_re, &right.coeff_im)?;
    let mut value = 0.0;
    for mu in 0..left.coeff_re.len() {
        value += left.coeff_re[mu] * op_re[mu] + left.coeff_im[mu] * op_im[mu];
    }
    Ok(value)
}

fn kpoint_tda_response_density(
    problem: &KPointTdaProblem<'_>,
    amplitudes: &[f64],
    z_vector: &[f64],
) -> Result<KPointAoResponse> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.response_density.build_ao");
    if amplitudes.len() != problem.len() || z_vector.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 response vector length mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut response_points = problem
        .response_kpoints
        .iter()
        .map(|&kpoint| KPointAoResponsePoint {
            kpoint,
            density_re: Matrix::zeros(n, n),
            density_im: Matrix::zeros(n, n),
            spin_density_re: Matrix::zeros(n, n),
            spin_density_im: Matrix::zeros(n, n),
            energy_weighted_re: Matrix::zeros(n, n),
            energy_weighted_im: Matrix::zeros(n, n),
        })
        .collect::<Vec<_>>();
    for pidx in 0..problem.points.len() {
        let point = &problem.points[pidx];
        let mut density_re = Matrix::zeros(n, n);
        let mut density_im = Matrix::zeros(n, n);
        let mut energy_re = Matrix::zeros(n, n);
        let mut energy_im = Matrix::zeros(n, n);
        let local = problem
            .labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label.point == pidx)
            .collect::<Vec<_>>();
        let local_index = local
            .iter()
            .map(|&(idx, label)| ((label.occupied, label.virtual_orbital), idx))
            .collect::<HashMap<_, _>>();

        for &i in &point.occupied {
            for &j in &point.occupied {
                let mut coeff = 0.0;
                for &a in &point.virtuals {
                    if let (Some(&ia), Some(&ja)) =
                        (local_index.get(&(i, a)), local_index.get(&(j, a)))
                    {
                        coeff -= amplitudes[ia] * amplitudes[ja];
                    }
                }
                if coeff.abs() > 1.0e-18 {
                    add_complex_mo_outer(
                        &mut density_re,
                        &mut density_im,
                        &point.point.bands[i],
                        &point.point.bands[j],
                        coeff,
                    )?;
                }
            }
        }
        for &a in &point.virtuals {
            for &b in &point.virtuals {
                let mut coeff = 0.0;
                for &i in &point.occupied {
                    if let (Some(&ia), Some(&ib)) =
                        (local_index.get(&(i, a)), local_index.get(&(i, b)))
                    {
                        coeff += amplitudes[ia] * amplitudes[ib];
                    }
                }
                if coeff.abs() > 1.0e-18 {
                    add_complex_mo_outer(
                        &mut density_re,
                        &mut density_im,
                        &point.point.bands[a],
                        &point.point.bands[b],
                        coeff,
                    )?;
                }
            }
        }
        for &(global_idx, label) in &local {
            let i = label.occupied;
            let a = label.virtual_orbital;
            add_complex_symmetric_mo_outer(
                &mut density_re,
                &mut density_im,
                &point.point.bands[i],
                &point.point.bands[a],
                z_vector[global_idx],
            )?;
            add_complex_symmetric_mo_outer(
                &mut energy_re,
                &mut energy_im,
                &point.point.bands[i],
                &point.point.bands[a],
                0.5 * (z_vector[global_idx] + amplitudes[global_idx]) * point.point.bands[i].energy,
            )?;
        }
        let target = response_points
            .get_mut(point.response_index)
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "k-point TD-GFN2 response index is out of range".to_string(),
                )
            })?;
        let response_weight = if point.point.kpoint.weight > 1.0e-14 {
            point.point.kpoint.weight.recip()
        } else {
            1.0
        };
        add_matrix_scaled(&mut target.density_re, &density_re, response_weight)?;
        add_matrix_scaled(&mut target.density_im, &density_im, response_weight)?;
        if point.spin_density_sign != 0.0 {
            add_matrix_scaled(
                &mut target.spin_density_re,
                &density_re,
                point.spin_density_sign * response_weight,
            )?;
            add_matrix_scaled(
                &mut target.spin_density_im,
                &density_im,
                point.spin_density_sign * response_weight,
            )?;
        }
        add_matrix_scaled(&mut target.energy_weighted_re, &energy_re, response_weight)?;
        add_matrix_scaled(&mut target.energy_weighted_im, &energy_im, response_weight)?;
    }
    Ok(KPointAoResponse {
        points: response_points,
    })
}

fn add_matrix_scaled(dst: &mut Matrix, src: &Matrix, scale: f64) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 response accumulation shape mismatch".to_string(),
        ));
    }
    for (d, &s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
        *d += scale * s;
    }
    Ok(())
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
            "complex MO outer-product shape mismatch".to_string(),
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

fn kpoint_response_home_matrix(
    response: &KPointAoResponse,
    energy_weighted: bool,
) -> Result<Matrix> {
    let first = response
        .points
        .first()
        .ok_or_else(|| Gfn2Error::InvalidInput("empty k-point TD-GFN2 response".to_string()))?;
    let n = first.density_re.rows();
    let mut out = Matrix::zeros(n, n);
    for point in &response.points {
        let matrix = if energy_weighted {
            &point.energy_weighted_re
        } else {
            &point.density_re
        };
        if matrix.rows() != n || matrix.cols() != n {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 response matrix shape mismatch".to_string(),
            ));
        }
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] += point.kpoint.weight * matrix[(mu, nu)];
            }
        }
    }
    Ok(out)
}

fn add_mo_block_to_ao(
    out: &mut Matrix,
    mos: &Matrix,
    left_orbitals: &[usize],
    right_orbitals: &[usize],
    block: &[f64],
) {
    let n_left = left_orbitals.len();
    let n_right = right_orbitals.len();
    debug_assert_eq!(block.len(), n_left * n_right);
    for (p, &left) in left_orbitals.iter().enumerate() {
        for (q, &right) in right_orbitals.iter().enumerate() {
            let coeff = block[p * n_right + q];
            if coeff == 0.0 {
                continue;
            }
            for mu in 0..mos.rows() {
                for nu in 0..mos.rows() {
                    out[(mu, nu)] += coeff * mos[(mu, left)] * mos[(nu, right)];
                }
            }
        }
    }
}

fn add_mo_outer(out: &mut Matrix, mos: &Matrix, left: usize, right: usize, coeff: f64) {
    if coeff == 0.0 {
        return;
    }
    for mu in 0..mos.rows() {
        for nu in 0..mos.rows() {
            out[(mu, nu)] += coeff * mos[(mu, left)] * mos[(nu, right)];
        }
    }
}

fn add_symmetric_mo_outer(out: &mut Matrix, mos: &Matrix, left: usize, right: usize, coeff: f64) {
    if coeff == 0.0 {
        return;
    }
    for mu in 0..mos.rows() {
        for nu in 0..mos.rows() {
            out[(mu, nu)] +=
                coeff * (mos[(mu, left)] * mos[(nu, right)] + mos[(mu, right)] * mos[(nu, left)]);
        }
    }
}

#[derive(Clone, Debug)]
struct OpenShellTdaProblem<'a> {
    shell_scc_kernel: &'a Matrix,
    alpha_mos: &'a Matrix,
    beta_mos: &'a Matrix,
    alpha_occupations: &'a [f64],
    beta_occupations: &'a [f64],
    diagonal: Vec<f64>,
    transition_shell_charges: Vec<Vec<f64>>,
    labels: Vec<OpenShellExcitation>,
}

#[derive(Clone, Copy, Debug)]
struct OpenShellExcitation {
    spin: SpinChannel,
    occupied: usize,
    virtual_orbital: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpinChannel {
    Alpha,
    Beta,
}

impl<'a> OpenShellTdaProblem<'a> {
    #[allow(clippy::too_many_arguments)]
    fn build(
        basis: &BasisSet,
        shell_scc_kernel: &'a Matrix,
        alpha_mos: &'a Matrix,
        alpha_energies: &[f64],
        alpha_occupations: &'a [f64],
        beta_mos: &'a Matrix,
        beta_energies: &[f64],
        beta_occupations: &'a [f64],
        overlap: &Matrix,
    ) -> Result<Self> {
        let alpha_space = cphf_space_allow_empty(alpha_occupations)?;
        let beta_space = cphf_space_allow_empty(beta_occupations)?;
        validate_open_shell_channel(alpha_mos, alpha_energies, alpha_occupations, "alpha")?;
        validate_open_shell_channel(beta_mos, beta_energies, beta_occupations, "beta")?;
        let alpha_transition =
            transition_shell_charges_for_space(basis, alpha_mos, &alpha_space, overlap)?;
        let beta_transition =
            transition_shell_charges_for_space(basis, beta_mos, &beta_space, overlap)?;
        let mut diagonal = Vec::with_capacity(alpha_space.len() + beta_space.len());
        let mut transitions = Vec::with_capacity(alpha_space.len() + beta_space.len());
        let mut labels = Vec::with_capacity(alpha_space.len() + beta_space.len());
        for (idx, &(i, a)) in alpha_space.pairs.iter().enumerate() {
            diagonal.push(alpha_energies[a] - alpha_energies[i]);
            transitions.push(alpha_transition[idx].clone());
            labels.push(OpenShellExcitation {
                spin: SpinChannel::Alpha,
                occupied: i,
                virtual_orbital: a,
            });
        }
        for (idx, &(i, a)) in beta_space.pairs.iter().enumerate() {
            diagonal.push(beta_energies[a] - beta_energies[i]);
            transitions.push(beta_transition[idx].clone());
            labels.push(OpenShellExcitation {
                spin: SpinChannel::Beta,
                occupied: i,
                virtual_orbital: a,
            });
        }
        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA requires at least one spin-conserving occupied-virtual pair"
                    .to_string(),
            ));
        }
        Ok(Self {
            shell_scc_kernel,
            alpha_mos,
            beta_mos,
            alpha_occupations,
            beta_occupations,
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn spin_channel_indices(&self, spin: SpinChannel) -> Vec<usize> {
        self.labels
            .iter()
            .enumerate()
            .filter_map(|(idx, label)| (label.spin == spin).then_some(idx))
            .collect()
    }

    fn reference_multiplicity(&self) -> Result<usize> {
        let n_alpha = self.alpha_occupations.iter().sum::<f64>();
        let n_beta = self.beta_occupations.iter().sum::<f64>();
        let unpaired = (n_alpha - n_beta).abs().round();
        if ((n_alpha - n_beta).abs() - unpaired).abs() > 1.0e-8 {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TD-GFN2 reference spin population is not integer".to_string(),
            ));
        }
        Ok(unpaired as usize + 1)
    }

    fn spin_adapted_beta_sign(&self, options: TdaOptions) -> Result<f64> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(1.0);
        };
        let reference_multiplicity = self.reference_multiplicity()?;
        if target_multiplicity == reference_multiplicity {
            return Ok(1.0);
        }
        if target_multiplicity == reference_multiplicity + 2 {
            return Ok(-1.0);
        }
        if reference_multiplicity == 1 && target_multiplicity == 3 {
            return Ok(-1.0);
        }
        Err(Gfn2Error::InvalidInput(format!(
            "spin-pure open-shell TD-GFN2 target multiplicity {target_multiplicity} requires spin-flip CSF response from reference multiplicity {reference_multiplicity}; the current analytical-gradient contraction supports the spin-conserving spin-adapted sectors M and M+2"
        )))
    }

    fn spin_adapted_oscillator_allowed(&self, options: TdaOptions) -> Result<bool> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(true);
        };
        Ok(target_multiplicity == self.reference_multiplicity()?)
    }

    fn sigma(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "open-shell TDA vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.shell_scc_kernel.rows();
        if self.shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA SCC kernel must be square".to_string(),
            ));
        }
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        let potential = matrix_vector_product(self.shell_scc_kernel, &induced)?;
        let mut out = vec![0.0; self.len()];
        for idx in 0..self.len() {
            let coupling = self.transition_shell_charges[idx]
                .iter()
                .zip(potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
            out[idx] = self.diagonal[idx] * amplitudes[idx] + coupling;
        }
        Ok(out)
    }

    fn transition_dipole(
        &self,
        amplitudes: &[f64],
        dipole_x: &Matrix,
        dipole_y: &Matrix,
        dipole_z: &Matrix,
    ) -> Result<Vec3> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA transition-dipole amplitude length mismatch".to_string(),
            ));
        }
        let mut out = Vec3::zero();
        for (idx, label) in self.labels.iter().enumerate() {
            let (mos, occupations) = match label.spin {
                SpinChannel::Alpha => (self.alpha_mos, self.alpha_occupations),
                SpinChannel::Beta => (self.beta_mos, self.beta_occupations),
            };
            let weight = amplitudes[idx] * occupations[label.occupied].sqrt();
            out.x +=
                weight * mo_matrix_element(mos, dipole_x, label.occupied, label.virtual_orbital);
            out.y +=
                weight * mo_matrix_element(mos, dipole_y, label.occupied, label.virtual_orbital);
            out.z +=
                weight * mo_matrix_element(mos, dipole_z, label.occupied, label.virtual_orbital);
        }
        Ok(out)
    }

    fn dominant_excitations(
        &self,
        amplitudes: &[f64],
        max_items: usize,
    ) -> Vec<(usize, usize, f64)> {
        self.dominant_excitations_from_indices(amplitudes, None, max_items, true)
    }

    fn dominant_excitations_from_indices(
        &self,
        amplitudes: &[f64],
        indices: Option<&[usize]>,
        max_items: usize,
        include_spin_offset: bool,
    ) -> Vec<(usize, usize, f64)> {
        let beta_offset = self.alpha_occupations.len();
        let mut items = match indices {
            Some(indices) => indices
                .iter()
                .zip(amplitudes.iter())
                .map(|(&global_idx, &c)| {
                    let label = self.labels[global_idx];
                    match label.spin {
                        SpinChannel::Alpha => (label.occupied, label.virtual_orbital, c),
                        SpinChannel::Beta if include_spin_offset => (
                            label.occupied + beta_offset,
                            label.virtual_orbital + beta_offset,
                            c,
                        ),
                        SpinChannel::Beta => (label.occupied, label.virtual_orbital, c),
                    }
                })
                .collect::<Vec<_>>(),
            None => self
                .labels
                .iter()
                .zip(amplitudes.iter())
                .map(|(label, &c)| match label.spin {
                    SpinChannel::Alpha => (label.occupied, label.virtual_orbital, c),
                    SpinChannel::Beta if include_spin_offset => (
                        label.occupied + beta_offset,
                        label.virtual_orbital + beta_offset,
                        c,
                    ),
                    SpinChannel::Beta => (label.occupied, label.virtual_orbital, c),
                })
                .collect::<Vec<_>>(),
        };
        items.sort_by(|a, b| {
            b.2.abs()
                .partial_cmp(&a.2.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items.truncate(max_items);
        items
    }
}

fn validate_matching_open_shell_spin_pairs(
    problem: &OpenShellTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
) -> Result<()> {
    if alpha_indices.is_empty() || beta_indices.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-adapted open-shell TD-GFN2 requires alpha and beta occupied-virtual pairs; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    if alpha_indices.len() != beta_indices.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-adapted open-shell TD-GFN2 requires matching alpha/beta pair counts; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    for (pair_idx, (&alpha_idx, &beta_idx)) in
        alpha_indices.iter().zip(beta_indices.iter()).enumerate()
    {
        let alpha = problem.labels[alpha_idx];
        let beta = problem.labels[beta_idx];
        if alpha.occupied != beta.occupied || alpha.virtual_orbital != beta.virtual_orbital {
            return Err(Gfn2Error::InvalidInput(format!(
                "spin-adapted open-shell TD-GFN2 requires matching alpha/beta occupied-virtual labels; pair {pair_idx} differs"
            )));
        }
    }
    Ok(())
}

fn open_shell_spin_adapted_full_amplitudes(
    n_full: usize,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if alpha_indices.len() != beta_indices.len() || alpha_indices.len() != amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell spin-adapted TDA vector length mismatch".to_string(),
        ));
    }
    let mut full = vec![0.0_f64; n_full];
    for ((&alpha_idx, &beta_idx), &amp) in alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .zip(amplitudes.iter())
    {
        if alpha_idx >= n_full || beta_idx >= n_full {
            return Err(Gfn2Error::InvalidInput(
                "open-shell spin-adapted TDA index is out of range".to_string(),
            ));
        }
        full[alpha_idx] = amp * FRAC_1_SQRT_2;
        full[beta_idx] = beta_sign * amp * FRAC_1_SQRT_2;
    }
    Ok(full)
}

fn open_shell_spin_adapted_sigma(
    problem: &OpenShellTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    let full = open_shell_spin_adapted_full_amplitudes(
        problem.len(),
        alpha_indices,
        beta_indices,
        beta_sign,
        amplitudes,
    )?;
    let sigma = problem.sigma(&full)?;
    Ok(alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .map(|(&alpha_idx, &beta_idx)| {
            (sigma[alpha_idx] + beta_sign * sigma[beta_idx]) * FRAC_1_SQRT_2
        })
        .collect())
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
mod tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn param_path() -> String {
        if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
            return path;
        }
        format!("{}\\data\\param_gfn2-xtb.txt", env!("CARGO_MANIFEST_DIR"))
    }

    fn h2_periodic_system(r_bohr: f64) -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(r_bohr, 0.0, 0.0),
                },
            ],
            Some(lattice),
        )
    }

    fn kpoint_td_h2_options() -> TdGfn2GradientOptions {
        let mut options = TdGfn2GradientOptions::default();
        options.gradient.include_d4 = false;
        options.gradient.include_aes = false;
        options.gradient.compute_stress = false;
        options.gradient.electronic.enable_d4 = false;
        options.gradient.electronic.enable_d4_atm = false;
        options.gradient.electronic.enable_aes_scf = false;
        options.gradient.electronic.enable_cn_hamiltonian = false;
        options.gradient.electronic.kpoint_grid = Some([2, 1, 1]);
        options.gradient.electronic.max_scf = 80;
        options.gradient.electronic.charge_tolerance = 1.0e-8;
        options.gradient.electronic.final_polish_iterations = 2;
        options.tda.n_states = 1;
        options.cphf.tol = 1.0e-8;
        options.cphf.max_iter = 100;
        options
    }

    #[test]
    fn dominant_excitations_sorts_by_amplitude() {
        let occ = [2.0, 0.0, 0.0];
        let amps = [0.2, -0.5];
        let got = dominant_excitations(&occ, &amps, 1).unwrap();
        assert_eq!(got, vec![(0, 2, -0.5)]);
    }

    #[test]
    fn spin_adapted_td_gfn2_combines_alpha_beta_channels() {
        let alpha = TdaResultWithAmplitudes {
            result: TdaResult {
                states: vec![TdaState {
                    excitation_energy: 1.0,
                    oscillator_strength: 0.0,
                    transition_dipole: Vec3::new(1.0, 0.0, 0.0),
                    dominant_excitations: vec![(0, 1, 1.0)],
                }],
                n_iterations: 3,
                converged: true,
            },
            amplitudes: vec![vec![1.0]],
        };
        let beta = alpha.clone();
        let (singlets, triplets) =
            solve_spin_adapted_td_gfn2(&alpha, &beta, TdaOptions::default()).unwrap();
        assert_eq!(singlets.result.states.len(), 1);
        assert_eq!(triplets.result.states.len(), 1);
        assert!((singlets.amplitudes[0][0] - 2.0_f64.sqrt()).abs() < 1.0e-14);
        assert!(triplets.amplitudes[0][0].abs() < 1.0e-14);
        assert!((singlets.result.states[0].oscillator_strength - 4.0 / 3.0).abs() < 1.0e-14);
        assert_eq!(triplets.result.states[0].oscillator_strength, 0.0);
        assert!(triplets.result.states[0].transition_dipole.norm() < 1.0e-14);
    }

    #[test]
    fn tda_spin_adaptation_parses_target_multiplicity() {
        assert_eq!(
            "multiplicity:4".parse::<TdaSpinAdaptation>().unwrap(),
            TdaSpinAdaptation::Multiplicity(4)
        );
        assert_eq!(
            "quartet".parse::<TdaSpinAdaptation>().unwrap(),
            TdaSpinAdaptation::Multiplicity(4)
        );
        assert_eq!(TdaSpinAdaptation::Multiplicity(2).label(), "multiplicity:2");
    }

    #[test]
    fn closed_shell_triplet_sigma_uses_orbital_gaps_only() {
        let sigma = tda_triplet_sigma_vectors(&[-0.5, 0.25], &[2.0, 0.0], &[vec![2.0]]).unwrap();
        assert_eq!(sigma.len(), 1);
        assert!((sigma[0][0] - 1.5).abs() < 1.0e-14);
    }

    #[test]
    fn tda_density_blocks_have_expected_signs() {
        let amps = [1.0, 2.0, 3.0, 4.0];
        let (hole, particle, transition) = tda_unrelaxed_density_blocks(&amps, 2, 2).unwrap();
        assert_eq!(transition, amps);
        assert_eq!(hole, vec![-5.0, -11.0, -11.0, -25.0]);
        assert_eq!(particle, vec![10.0, 14.0, 14.0, 20.0]);
    }

    #[test]
    fn tda_unrelaxed_ao_density_is_symmetric() {
        let mos = Matrix::identity(2);
        let occupations = [2.0, 0.0];
        let density = tda_unrelaxed_ao_density(&mos, &occupations, &[0.5]).unwrap();
        assert!((density[(0, 0)] + 0.25).abs() < 1.0e-14);
        assert!((density[(1, 1)] - 0.25).abs() < 1.0e-14);
        assert!((density[(0, 1)] - 0.5).abs() < 1.0e-14);
        assert!((density[(1, 0)] - 0.5).abs() < 1.0e-14);
    }

    #[test]
    fn tda_relaxed_density_adds_z_correction_and_weighted_density() {
        let mos = Matrix::identity(2);
        let occupations = [2.0, 0.0];
        let ground = Matrix::zeros(2, 2);
        let (density, weighted) = tda_relaxed_density_matrices(
            &mos,
            &[-1.0, 0.5],
            &occupations,
            &ground,
            &[0.5],
            &[0.25],
        )
        .unwrap();
        assert!((density[(0, 0)] + 0.25).abs() < 1.0e-14);
        assert!((density[(1, 1)] - 0.25).abs() < 1.0e-14);
        assert!((density[(0, 1)] - 0.25).abs() < 1.0e-14);
        assert!((density[(1, 0)] - 0.25).abs() < 1.0e-14);
        assert!((weighted[(0, 0)] - 0.25).abs() < 1.0e-14);
        assert!((weighted[(1, 1)] - 0.125).abs() < 1.0e-14);
        assert!((weighted[(0, 1)] + 0.375).abs() < 1.0e-14);
        assert!((weighted[(1, 0)] + 0.375).abs() < 1.0e-14);
    }

    #[test]
    fn kpoint_td_gfn2_gradient_matches_finite_difference_for_h2() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let model = Gfn2PbcModel::new(params);
        let step = 2.0e-4;
        let r0 = 1.45;
        let options = kpoint_td_h2_options();
        let center =
            td_gfn2_excited_state_gradient(&h2_periodic_system(r0), &model, options.clone())
                .unwrap();
        let plus =
            td_gfn2_excited_state_gradient(&h2_periodic_system(r0 + step), &model, options.clone())
                .unwrap();
        let minus = td_gfn2_excited_state_gradient(&h2_periodic_system(r0 - step), &model, options)
            .unwrap();
        let finite = (plus.total_energy - minus.total_energy) / (2.0 * step);
        let analytic = center.gradient[1].x;
        assert!(
            (analytic - finite).abs() < 1.0e-1,
            "analytic={analytic:.8e} finite={finite:.8e} diff={:.3e}",
            (analytic - finite).abs()
        );
    }
}
