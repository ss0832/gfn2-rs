// SPDX-License-Identifier: GPL-3.0-or-later
//! TD-GFN2 excited-state gradients: the Gamma-point, k-point and open-shell
//! drivers, the Z-vector (CPHF) solve for orbital relaxation, the Lagrangian and
//! relaxed/unrelaxed density assembly, and the CN-dependent H0 derivatives.

use std::collections::BTreeMap;

use crate::basis::BasisSet;
use crate::coordination::CoordinationOptions;
use crate::cphf::{
    bloch_band_gap_gradients_for_labels, gamma_aes_response_focks_for_coordinates,
    solve_cphf_preconditioned, solve_cphf_with_deflation,
    solve_gamma_cartesian_cphf_hessian_response, transition_shell_charges, AoDerivativeOptions,
    CphfAesResponseOptions, CphfDerivativePotential, CphfOptions, CphfSolution, CphfSpace,
};
use crate::electronic::{
    kpoint_electronic_response_gradient_stress, reconstruct_kpoint_gradient_bands,
    response_shell_scc_kernel_matrix, ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::hessian::{
    add_d4_charge_response_kernel, add_third_order_response_kernel,
    cphf_ao_scalar_potential_derivatives, cphf_d4_atomic_potential,
};
use crate::linalg::{lowdin_solve_generalized, matrix_vector_product, Matrix};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{
    electronic_density_response_gradient_stress, native_analytic_gradient,
    shell_resolved_ies_gradient_stress, NativeAnalyticGradientOptions,
    NativeAnalyticGradientResult,
};
use crate::spin::{apply_spin_polarization_fock, spin_polarization_state};
use crate::system::PeriodicSystem;

use super::gamma_states::{
    solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes,
    solve_tda_from_electronic_with_amplitudes, OpenShellTdaProblem,
};
use super::kpoint_states::{
    kpoint_response_home_matrix, kpoint_tda_kernel_gradient_stress, kpoint_tda_response_density,
    solve_kpoint_tda_problem_with_amplitudes, KPointTdaProblem,
};
use super::sigma::closed_shell_tda_sigma_vectors_precomputed;
use super::{
    cphf_space_allow_empty, dot, matrix_difference, matrix_sum, orbital_gaps_for_space,
    validate_closed_shell_tda, validate_integer_spin_tda, ClosedShellSpinChannel, SpinChannel,
    TdGfn2ExcitedStateGradientResult, TdGfn2GradientOptions, TdaOptions, TdaSpinAdaptation,
};

const TD_CN_DERIV_DIST_EPS: f64 = 1.0e-12;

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
    // The CN chain of dH0/dx belongs in the CPHF derivative potential ONLY
    // when the reference Hamiltonian carries the CN shift; injecting it with
    // enable_cn_hamiltonian = false poisons h^x and the orbital response (the
    // historical k-point 3.2e-3 omega-gradient defect).
    let cn_h0_derivatives = if options.electronic.enable_cn_hamiltonian {
        Some(td_cn_h0_cartesian_derivatives(system, model, options)?)
    } else {
        None
    };
    // AES was enabled in the ground state -> the orbital-energy derivatives
    // must carry the AES Fock derivative and the AES density response, or the
    // analytic omega gradient disagrees with omega finite differences.
    let aes_on = options.include_aes && options.electronic.enable_aes_scf;
    let aes_derivatives = if aes_on {
        Some(crate::hessian::cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: cn_h0_derivatives.as_deref(),
        aes_potential: aes_on.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivatives.as_deref(),
        aes_response: aes_on.then_some(aes_response_options),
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
    let aes_response_focks = if aes_on {
        Some(gamma_aes_response_focks_for_coordinates(
            system,
            &model.params,
            basis,
            mos,
            occupations,
            ao_options,
            aes_response_options,
            &response.density_responses,
            &response.derivative_matrices,
        )?)
    } else {
        None
    };
    let n = basis.len();
    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for coord in 0..(3 * system.atoms.len()) {
        let deriv = &response.derivative_matrices[coord];
        let density_response = &response.density_responses[coord];
        let mut f_total = deriv.h0_deriv.clone();
        if let Some(focks) = aes_response_focks.as_ref() {
            for (dst, src) in f_total
                .as_mut_slice()
                .iter_mut()
                .zip(focks[coord].as_slice())
            {
                *dst += *src;
            }
        }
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
    // The CN chain of dH0/dx belongs in the CPHF derivative potential ONLY
    // when the reference Hamiltonian carries the CN shift; injecting it with
    // enable_cn_hamiltonian = false poisons h^x and the orbital response (the
    // historical k-point 3.2e-3 omega-gradient defect).
    let cn_h0_derivatives = if options.electronic.enable_cn_hamiltonian {
        Some(td_cn_h0_cartesian_derivatives(system, model, options)?)
    } else {
        None
    };
    // Same AES wiring as `td_direct_orbital_gap_gradient` (see the comment
    // there); the TDA coupling term itself has no AES because the TDA kernel
    // does not model multipole coupling.
    let aes_on = options.include_aes && options.electronic.enable_aes_scf;
    let aes_derivatives = if aes_on {
        Some(crate::hessian::cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: cn_h0_derivatives.as_deref(),
        aes_potential: aes_on.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivatives.as_deref(),
        aes_response: aes_on.then_some(aes_response_options),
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
    let aes_response_focks = if aes_on {
        Some(gamma_aes_response_focks_for_coordinates(
            system,
            &model.params,
            basis,
            mos,
            occupations,
            ao_options,
            aes_response_options,
            &response.density_responses,
            &response.derivative_matrices,
        )?)
    } else {
        None
    };

    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for coord in 0..(3 * system.atoms.len()) {
        let deriv = &response.derivative_matrices[coord];
        let density_response = &response.density_responses[coord];
        let mut f_total = deriv.h0_deriv.clone();
        if let Some(focks) = aes_response_focks.as_ref() {
            for (dst, src) in f_total
                .as_mut_slice()
                .iter_mut()
                .zip(focks[coord].as_slice())
            {
                *dst += *src;
            }
        }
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
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: options
                .electronic
                .coordination_cutoff
                .max(model.cutoffs.coordination),
            smooth_width: options.electronic.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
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

/// DIRECT k-point omega-gap gradient: `sum_p t_p^2 d(gap_p)/dR` through one
/// Bloch Cartesian CPHF solve with the full derivative potential (CN, SCC
/// scalar shifts, D4 and - when the ground state carries it - the complete
/// AES response). The k-point analogue of `td_direct_orbital_gap_gradient`.
fn td_direct_kpoint_omega_gap_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &TdGfn2GradientOptions,
    amplitudes: &[f64],
    labels: &[(usize, usize, usize)],
    // `(K.Q transition potential per shell, coupling factor c)` when the
    // coupling term is active: adds its transition-charge RESPONSE
    // `2 c dQ.(K Q)` (the explicit kernel derivative stays with the caller).
    coupling: Option<(&[f64], f64)>,
    include_d4_response: bool,
) -> Result<Vec<Vec3>> {
    let basis = &electronic.basis;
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
    let cn_h0_derivatives = if options.gradient.electronic.enable_cn_hamiltonian {
        Some(td_cn_h0_cartesian_derivatives(system, model, &options.gradient)?)
    } else {
        None
    };
    let aes_on =
        options.gradient.include_aes && options.gradient.electronic.enable_aes_scf;
    let aes_derivatives = if aes_on {
        Some(crate::hessian::cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: cn_h0_derivatives.as_deref(),
        aes_potential: aes_on.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivatives.as_deref(),
        aes_response: aes_on.then_some(aes_response_options),
    };
    let ao_options = AoDerivativeOptions {
        cutoff: if options.gradient.electronic.integral_cutoff > 0.0 {
            options.gradient.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: options.gradient.electronic.integral_screening.max(0.0),
    };
    let bands = reconstruct_kpoint_gradient_bands(
        system,
        model,
        electronic,
        &options.gradient.electronic,
    )?;
    let (dgaps, coupling_response) = bloch_band_gap_gradients_for_labels(
        system,
        &model.params,
        basis,
        &kernel,
        bands,
        &electronic.coordination_numbers,
        ao_options,
        options.cphf,
        derivative_potential,
        labels,
        coupling.map(|(potential, _)| (amplitudes, potential)),
    )?;
    let coupling_factor = coupling.map(|(_, c)| c).unwrap_or(0.0);
    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for (coord, per_label) in dgaps.iter().enumerate() {
        let mut value = 0.0;
        for (idx, &t) in amplitudes.iter().enumerate() {
            if t != 0.0 {
                value += t * t * per_label[idx];
            }
        }
        value += 2.0 * coupling_factor * coupling_response[coord];
        let atom = coord / 3;
        match coord % 3 {
            0 => out[atom].x = value,
            1 => out[atom].y = value,
            _ => out[atom].z = value,
        }
    }
    Ok(out)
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
    // Both closed-shell AND spin-polarized k-point references use the DIRECT
    // gap gradient (one Bloch CPHF solve, AES-complete) for the omega
    // gradient: the historical Z-vector/response-density assembly above
    // mis-derived the band-energy part by ~8% (see the H2 acceptance test).
    // Its outputs are still used for the reported relaxed density and the
    // stress. The spin-polarized branch drives the two-channel Bloch CPHF
    // (`cphf::spin_bloch`), which is why it no longer has to refuse AES.
    let closed_shell = !problem.is_spin_polarized();
    let transition_potential = if kpoint_triplet_like {
        None
    } else {
        Some(matrix_vector_product(
            problem.kernel(),
            &problem.contracted_transition_charges(amplitudes)?,
        )?)
    };
    let coupling = transition_potential
        .as_deref()
        .map(|p| (p, problem.coupling_factor()));
    let include_d4_response =
        options.gradient.include_d4 && options.gradient.electronic.enable_d4;
    let direct_gap_gradient = if closed_shell {
        td_direct_kpoint_omega_gap_gradient(
            system,
            model,
            electronic,
            &options,
            amplitudes,
            &problem.excitation_labels(),
            coupling,
            include_d4_response,
        )?
    } else {
        td_direct_spin_kpoint_omega_gap_gradient(
            system,
            model,
            electronic,
            &options,
            amplitudes,
            &problem.spin_excitation_labels()?,
            coupling,
            include_d4_response,
        )?
    };
    let mut gradient = ground.gradient.clone();
    for (dst, src) in gradient.iter_mut().zip(direct_gap_gradient.iter()) {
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
        excitation_gradient: direct_gap_gradient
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

/// DIRECT spin-polarized k-point omega-gap gradient: the two-channel mirror of
/// [`td_direct_kpoint_omega_gap_gradient`], through one coupled spin-polarized
/// Bloch Cartesian CPHF with the full derivative potential — CN, SCC scalar
/// shifts, D4, the spin (`W`) kernel, and, when the ground state carries it,
/// the complete AES response.
///
/// This replaces the historical Z-vector/response-density assembly for
/// spin-polarized k-point references, which mis-derived the band-energy part by
/// the same mechanism that cost the closed-shell k-point path ~7.5e-2 and which
/// had to refuse AES outright.
#[allow(clippy::too_many_arguments)]
fn td_direct_spin_kpoint_omega_gap_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &TdGfn2GradientOptions,
    amplitudes: &[f64],
    labels: &[(bool, usize, usize, usize)],
    coupling: Option<(&[f64], f64)>,
    include_d4_response: bool,
) -> Result<Vec<Vec3>> {
    use crate::cphf::{spin_bloch_band_gap_gradients_for_labels, spin_shell_kernel};

    let basis = &electronic.basis;
    let mut kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut kernel, system, model, electronic, include_d4_response)?;
    let spin_kernel = spin_shell_kernel(
        basis,
        &options.gradient.electronic.spin_polarization.parameters,
    )?;
    let spin_state = spin_polarization_state(
        basis,
        &options.gradient.electronic.spin_polarization.parameters,
        &electronic.spin_shell_magnetizations,
    )?;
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
    let cn_h0_derivatives = if options.gradient.electronic.enable_cn_hamiltonian {
        Some(td_cn_h0_cartesian_derivatives(system, model, &options.gradient)?)
    } else {
        None
    };
    let aes_on = options.gradient.include_aes && options.gradient.electronic.enable_aes_scf;
    let aes_derivatives = if aes_on {
        Some(crate::hessian::cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: cn_h0_derivatives.as_deref(),
        aes_potential: aes_on.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivatives.as_deref(),
        aes_response: aes_on.then_some(aes_response_options),
    };
    let ao_options = AoDerivativeOptions {
        cutoff: if options.gradient.electronic.integral_cutoff > 0.0 {
            options.gradient.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: options.gradient.electronic.integral_screening.max(0.0),
    };
    let bands = reconstruct_kpoint_gradient_bands(
        system,
        model,
        electronic,
        &options.gradient.electronic,
    )?;
    let (dgaps, coupling_response) = spin_bloch_band_gap_gradients_for_labels(
        system,
        &model.params,
        basis,
        &kernel,
        &spin_kernel,
        bands,
        &spin_state.shell_potentials,
        &electronic.coordination_numbers,
        ao_options,
        options.cphf,
        derivative_potential,
        labels,
        coupling.map(|(potential, _)| (amplitudes, potential)),
    )?;
    let coupling_factor = coupling.map(|(_, c)| c).unwrap_or(0.0);
    let mut out = vec![Vec3::zero(); system.atoms.len()];
    for (coord, per_label) in dgaps.iter().enumerate() {
        let mut value = 0.0;
        for (idx, &t) in amplitudes.iter().enumerate() {
            if t != 0.0 {
                value += t * t * per_label[idx];
            }
        }
        value += 2.0 * coupling_factor * coupling_response[coord];
        let atom = coord / 3;
        match coord % 3 {
            0 => out[atom].x = value,
            1 => out[atom].y = value,
            _ => out[atom].z = value,
        }
    }
    Ok(out)
}

/// DIRECT spin-conserving open-shell omega gradient:
/// `d omega = sum_labels t^2 d(gap_sigma) + [coupling explicit] +
/// [coupling transition-charge response]`, with per-channel band-energy
/// derivatives from the coupled spin-polarized Cartesian CPHF and the
/// transition-charge response from the per-channel orbital rotations
/// (`U^sigma_{ai}` from the solve, `U_pq = -1/2 S^x_pq` elsewhere,
/// `U_ia = -U_ai - S^x_ia`).
#[allow(clippy::too_many_arguments)]
fn td_direct_open_shell_omega_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &TdGfn2GradientOptions,
    problem: &OpenShellTdaProblem<'_>,
    amplitudes: &[f64],
    eig_alpha: (&Matrix, &[f64]),
    eig_beta: (&Matrix, &[f64]),
    spin_shell_potentials: &[f64],
    include_d4_response: bool,
) -> Result<Vec<Vec3>> {
    use crate::cphf::{
        solve_spin_gamma_cartesian_cphf, spin_band_energy_gradient, spin_shell_kernel,
        SpinChannelRef,
    };

    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let overlap = &electronic.integrals.overlap;
    let mut cphf_kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut cphf_kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut cphf_kernel, system, model, electronic, include_d4_response)?;
    let w_kernel = spin_shell_kernel(
        basis,
        &options.gradient.electronic.spin_polarization.parameters,
    )?;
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
    let cn_h0_derivatives = if options.gradient.electronic.enable_cn_hamiltonian {
        Some(td_cn_h0_cartesian_derivatives(system, model, &options.gradient)?)
    } else {
        None
    };
    let aes_on =
        options.gradient.include_aes && options.gradient.electronic.enable_aes_scf;
    let aes_derivatives = if aes_on {
        Some(crate::hessian::cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: cn_h0_derivatives.as_deref(),
        aes_potential: aes_on.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivatives.as_deref(),
        aes_response: aes_on.then_some(aes_response_options),
    };
    let ao_options = AoDerivativeOptions {
        cutoff: if options.gradient.electronic.integral_cutoff > 0.0 {
            options.gradient.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: options.gradient.electronic.integral_screening.max(0.0),
    };
    let aes_reconstruction = aes_on.then_some((aes_response_options, ao_options));
    let alpha_ref = SpinChannelRef {
        mos: eig_alpha.0,
        orbital_energies: eig_alpha.1,
        occupations: &electronic.alpha_occupations,
    };
    let beta_ref = SpinChannelRef {
        mos: eig_beta.0,
        orbital_energies: eig_beta.1,
        occupations: &electronic.beta_occupations,
    };
    let response = solve_spin_gamma_cartesian_cphf(
        system,
        &model.params,
        basis,
        &cphf_kernel,
        &w_kernel,
        alpha_ref,
        beta_ref,
        spin_shell_potentials,
        overlap,
        &electronic.coordination_numbers,
        ao_options,
        options.cphf,
        derivative_potential,
        // A Fermi-smeared reference routes itself through the Mermin solver,
        // which needs the temperature that produced the smear.
        Some(options.gradient.electronic.electronic_temperature),
    )?;
    if !response.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-polarized CPHF did not converge; residual {:.3e}",
            response.max_residual_norm
        )));
    }

    // Coupling data in the TDA conventions.
    let q_total = problem.contracted_transition_charges(amplitudes)?;
    let transition_potential = matrix_vector_product(problem.kernel(), &q_total)?;
    let explicit = shell_resolved_ies_gradient_stress(
        system,
        model,
        basis,
        &q_total,
        model.cutoffs.scc_short_range,
    )?;

    let sc_alpha = overlap.matmul(eig_alpha.0)?;
    let sc_beta = overlap.matmul(eig_beta.0)?;
    let nmo_a = eig_alpha.0.cols();
    let nmo_b = eig_beta.0.cols();
    let mut out = vec![Vec3::zero(); nat];
    for coord in 0..ndim {
        // ---- gap part ----------------------------------------------------
        let mut value = 0.0;
        for (label, &t) in problem.labels.iter().zip(amplitudes.iter()) {
            if t == 0.0 {
                continue;
            }
            let alpha_channel = matches!(label.spin, SpinChannel::Alpha);
            let de_a = spin_band_energy_gradient(
                system,
                &model.params,
                basis,
                &response,
                &cphf_kernel,
                &w_kernel,
                alpha_ref,
                beta_ref,
                spin_shell_potentials,
                overlap,
                aes_reconstruction,
                coord,
                alpha_channel,
                label.virtual_orbital,
            )?;
            let de_i = spin_band_energy_gradient(
                system,
                &model.params,
                basis,
                &response,
                &cphf_kernel,
                &w_kernel,
                alpha_ref,
                beta_ref,
                spin_shell_potentials,
                overlap,
                aes_reconstruction,
                coord,
                alpha_channel,
                label.occupied,
            )?;
            value += t * t * (de_a - de_i);
        }
        // ---- coupling explicit (c = 1: Q^T dK Q = 2 * grad(1/2 Q^T K Q)) --
        let atom = coord / 3;
        let expl = match coord % 3 {
            0 => explicit.gradient[atom].x,
            1 => explicit.gradient[atom].y,
            _ => explicit.gradient[atom].z,
        };
        value += 2.0 * expl;
        // ---- coupling transition-charge response --------------------------
        let deriv = &response.derivative_matrices[coord];
        let mut dq_total = vec![0.0_f64; basis.shells.len()];
        for (channel_is_alpha, mos, sc, nmo, energies_len) in [
            (true, eig_alpha.0, &sc_alpha, nmo_a, eig_alpha.1.len()),
            (false, eig_beta.0, &sc_beta, nmo_b, eig_beta.1.len()),
        ] {
            let _ = energies_len;
            // Full orbital rotation for this channel.
            let mut s_mo = Matrix::zeros(nmo, nmo);
            for p in 0..nmo {
                for q in 0..nmo {
                    s_mo[(p, q)] = mo_matrix_element_local(mos, &deriv.overlap_deriv, p, q);
                }
            }
            let mut u_mo = Matrix::zeros(nmo, nmo);
            for p in 0..nmo {
                for q in 0..nmo {
                    u_mo[(p, q)] = -0.5 * s_mo[(p, q)];
                }
            }
            for (cphf_idx, cphf_label) in response.labels.iter().enumerate() {
                if cphf_label.alpha != channel_is_alpha {
                    continue;
                }
                let u = response.solutions[coord].amplitudes[cphf_idx];
                let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                u_mo[(a, i)] = u;
                u_mo[(i, a)] = -u - s_mo[(i, a)];
            }
            let c_deriv = mos.matmul(&u_mo)?;
            let mut dsc = deriv.overlap_deriv.matmul(mos)?;
            let s_cderiv = overlap.matmul(&c_deriv)?;
            for idx in 0..dsc.as_slice().len() {
                dsc.as_mut_slice()[idx] += s_cderiv.as_slice()[idx];
            }
            for (label, &t) in problem.labels.iter().zip(amplitudes.iter()) {
                if t == 0.0 || matches!(label.spin, SpinChannel::Alpha) != channel_is_alpha {
                    continue;
                }
                let (i, a) = (label.occupied, label.virtual_orbital);
                for (shell_idx, shell) in basis.shells.iter().enumerate() {
                    let end = shell.first_ao + shell.nao;
                    let mut dq = 0.0;
                    for mu in shell.first_ao..end {
                        // TDA one-sided convention: q = C_i (S C_a).
                        dq += c_deriv[(mu, i)] * sc[(mu, a)]
                            + mos[(mu, i)] * dsc[(mu, a)];
                    }
                    dq_total[shell_idx] += t * dq;
                }
            }
        }
        let mut resp = 0.0;
        for (shell_idx, &dq) in dq_total.iter().enumerate() {
            resp += dq * transition_potential[shell_idx];
        }
        value += 2.0 * resp;
        match coord % 3 {
            0 => out[atom].x = value,
            1 => out[atom].y = value,
            _ => out[atom].z = value,
        }
    }
    Ok(out)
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
    // DIRECT omega gradient (the historical Z-vector assembly above was
    // ~3.6e-2 Eh/bohr off omega finite differences; it still supplies the
    // reported relaxed density and the stress).
    let direct_omega = {
        let _profile = crate::profile::scope("td_gfn2.open_shell.direct_omega");
        td_direct_open_shell_omega_gradient(
            system,
            model,
            electronic,
            &options,
            &problem,
            amplitudes,
            (&eig_alpha.vectors, &eig_alpha.values),
            (&eig_beta.vectors, &eig_beta.values),
            &spin_state.shell_potentials,
            options.gradient.include_d4 && options.gradient.electronic.enable_d4,
        )?
    };
    let mut gradient = ground.gradient.clone();
    for (dst, src) in gradient.iter_mut().zip(direct_omega.iter()) {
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
        excitation_gradient: direct_omega,
        gradient,
        forces,
        stress,
        max_gradient,
    })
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

#[cfg(test)]
mod aes_gap_tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::system::Atom;

    /// Diagnostic acceptance for the AES-aware orbital-gap derivative: the
    /// gap functional `omega = eps_LUMO - eps_HOMO` (unit amplitude on the
    /// HOMO->LUMO pair) through `td_direct_orbital_gap_gradient` must match
    /// the FD of the Lowdin orbital energies of the AES-containing SCF.
    #[test]
    fn orbital_gap_gradient_with_aes_matches_fd() {
        let params = crate::params::Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let b = 1.8897259886_f64;
        let base = [
            Vec3::new(0.0, -0.0024138852 * b, 0.0),
            Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.02 * b),
            Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
        ];
        let system_at = |p: &[Vec3; 3]| {
            PeriodicSystem::new(
                vec![
                    Atom {
                        z: 8,
                        position: p[0],
                    },
                    Atom {
                        z: 1,
                        position: p[1],
                    },
                    Atom {
                        z: 1,
                        position: p[2],
                    },
                ],
                None,
            )
        };
        let mut eo = ElectronicOptions::default();
        eo.charge_tolerance = 1.0e-12;
        eo.final_polish_iterations = 40;
        assert!(eo.enable_aes_scf, "premise: AES on by default");
        let grad_options = NativeAnalyticGradientOptions {
            electronic: eo.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        };
        let system = system_at(&base);
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
        let eig = lowdin_solve_generalized(
            &electronic.fock,
            &electronic.integrals.overlap,
            1.0e-12,
        )
        .unwrap();
        let homo = electronic
            .occupations
            .iter()
            .rposition(|&o| o > 1.0e-8)
            .unwrap();
        let lumo = homo + 1;
        let space = CphfSpace::from_occupations(&electronic.occupations).unwrap();
        let pair_idx = space
            .pairs
            .iter()
            .position(|&(i, a)| i == homo && a == lumo)
            .unwrap();
        let mut amplitudes = vec![0.0; space.len()];
        amplitudes[pair_idx] = 1.0;
        let cphf = CphfOptions {
            tol: 1.0e-10,
            max_iter: 200,
            ..CphfOptions::default()
        };
        let analytic = td_direct_orbital_gap_gradient(
            &system,
            &model,
            &electronic,
            &grad_options,
            &eig.vectors,
            &eig.values,
            &electronic.occupations,
            &amplitudes,
            cphf,
            true,
        )
        .unwrap();
        let gap_at = |p: &[Vec3; 3]| -> f64 {
            let s = system_at(p);
            let mut o = eo.clone();
            o.initial_atomic_charges = Some(electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(electronic.shell_charges.clone());
            let r = run_electronic_core(&s, &model, o).unwrap();
            let e = lowdin_solve_generalized(&r.fock, &r.integrals.overlap, 1.0e-12).unwrap();
            e.values[lumo] - e.values[homo]
        };
        let step = 1.0e-4;
        for (atom, axis) in [(0usize, 0usize), (1, 1), (2, 2)] {
            let mut plus = base;
            let mut minus = base;
            match axis {
                0 => {
                    plus[atom].x += step;
                    minus[atom].x -= step;
                }
                1 => {
                    plus[atom].y += step;
                    minus[atom].y -= step;
                }
                _ => {
                    plus[atom].z += step;
                    minus[atom].z -= step;
                }
            }
            let fd = (gap_at(&plus) - gap_at(&minus)) / (2.0 * step);
            let ana = match axis {
                0 => analytic[atom].x,
                1 => analytic[atom].y,
                _ => analytic[atom].z,
            };
            println!(
                "gap d/dR atom {atom} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e} \
                 (diff {:.3e})",
                (ana - fd).abs()
            );
            assert!(
                (ana - fd).abs() < 1.0e-6,
                "atom {atom} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e}"
            );
        }
    }
}
