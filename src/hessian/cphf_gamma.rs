// SPDX-License-Identifier: GPL-3.0-or-later
//! Gamma-point CPHF response assembly for the Cartesian Hessian, together with
//! the charge-response kernels (third-order shell gamma, D4 pair/ATM) that the
//! TDA Z-vector machinery reuses.

use crate::cutoff::{all_center_neighbors, SmoothCutoff};
use crate::d4_reference;
use crate::dispersion::{default_d4_options_from_system, D4Options, D4SelfConsistent};
use crate::electronic::{
    precompute_ao_image_integral_pairs, response_shell_scc_kernel_matrix, ElectronicOptions,
    ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, Gfn2PbcModel};
use crate::native_gradient::{DensityResponsePulayContext, NativeAnalyticGradientOptions};
use crate::pairlist::unique_short_range_pairs;
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::system::PeriodicSystem;
use std::thread;

use super::d4::{d4_atm_distance_factor_derivatives, Jet2};
use super::response::{
    add_gamma_response_fock_energy_weighted, aes_cross_charged_cell, aes_multipole_cross_gradient,
    cphf_ao_scalar_potential_derivatives, d4_potential_cross_gradient,
    gamma_aes_response_fock_matrix_from_image_pairs,
    gamma_aes_response_potential_ground_moment_gradient,
    gamma_ao_scalar_derivative_ground_density_gradient, gamma_response_multipoles_from_image_pairs,
    gamma_response_shell_charges_from_image_pairs, precompute_gamma_aes_explicit_dm,
    precompute_gamma_pair_moment_derivatives, shell_ies_cross_gradient, shell_kernel_product,
};
use super::{
    add_gradient, d4_atm_hessian_cutoff, set_hessian_column_from_gradient, symmetrize_matrix,
    HessianOptions, D4_ATM_HESSIAN_CUTOFF, DIST_EPS,
};

pub(crate) fn cphf_d4_atomic_potential(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
) -> Result<Vec<f64>> {
    if !include_d4 {
        return Ok(vec![0.0; system.atoms.len()]);
    }
    if electronic.d4_atomic_potential.len() == system.atoms.len() {
        return Ok(electronic.d4_atomic_potential.clone());
    }
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    // Hessian-grade (short) ATM cutoff: this potential feeds the CPHF response,
    // which is part of the second derivative, so it uses the same tighter cutoff
    // as the rest of the Hessian (see `d4_atm_hessian_cutoff`).
    d4_opts.atm_cutoff = d4_atm_hessian_cutoff(d4_opts.atm_cutoff);
    Ok(D4SelfConsistent::new(d4_opts)
        .energy_and_potential_with_cn(
            system,
            &model.params,
            &electronic.atomic_charges,
            &electronic.coordination_numbers,
        )?
        .atomic_potential)
}

pub(crate) fn add_third_order_response_kernel(
    shell_kernel: &mut Matrix,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<()> {
    let basis = &electronic.basis;
    if shell_kernel.rows() != basis.shells.len()
        || shell_kernel.cols() != basis.shells.len()
        || electronic.shell_charges.len() != basis.shells.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "third-order CPHF response kernel dimension mismatch".to_string(),
        ));
    }
    // Experimental on-site quartic (E4 = 1/4 gamma4 q^4, enabled by the same
    // `fourth_order_coefficient` that drives the SCC energy/potential): its
    // response kernel diagonal is d2E4/dq2 = 3 gamma4 q^2. Zero when the
    // coefficient is unset (standard GFN2).
    let c4 = crate::electronic::fourth_order_coefficient();
    for (idx, shell) in basis.shells.iter().enumerate() {
        let gamma = third_order_shell_gamma_hessian(
            &model.params,
            shell.atom_index,
            shell.z,
            shell.angular,
        )?;
        let q = electronic.shell_charges[idx];
        shell_kernel[(idx, idx)] += 2.0 * gamma * q;
        if c4 != 0.0 {
            let g4 = crate::electronic::fourth_order_shell_gamma(&model.params, shell, c4)?;
            shell_kernel[(idx, idx)] += 3.0 * g4 * q * q;
        }
    }
    Ok(())
}

// pub(crate): shared with the third-derivative response assembly
// (`third_derivatives::response3`), whose K' = 2*Gamma + 6*gamma4*q charge
// kernel derivative must use the SAME per-shell Gamma this kernel does.
pub(crate) fn third_order_shell_gamma_hessian(
    params: &Gfn2Parameters,
    atom_index: usize,
    z: u8,
    l: AngularMomentum,
) -> Result<f64> {
    let element = params.element_for_atom(atom_index, z)?;
    let atom = element.gam3_model();
    let scale = match l {
        AngularMomentum::S => params.required_global("gam3s")?,
        AngularMomentum::P => params.required_global("gam3p")?,
        AngularMomentum::D | AngularMomentum::F | AngularMomentum::G => {
            if gfn2_kind_native(z) == 1 {
                params.required_global("gam3d1")?
            } else {
                params.required_global("gam3d2")?
            }
        }
    };
    // NN-xTB learnable K_{a,l}: 1.0 unless a per-atom overlay shifts it.
    Ok(atom * scale * element.third_order_scale_for(l))
}

pub(crate) fn add_d4_charge_response_kernel(
    shell_kernel: &mut Matrix,
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
) -> Result<()> {
    if !include_d4 {
        return Ok(());
    }
    let nat = system.atoms.len();
    let nshell = electronic.basis.shells.len();
    if shell_kernel.rows() != nshell
        || shell_kernel.cols() != nshell
        || electronic.atomic_charges.len() != nat
        || electronic.coordination_numbers.len() != nat
    {
        return Err(Gfn2Error::InvalidInput(
            "D4 charge-response kernel dimension mismatch".to_string(),
        ));
    }
    let atom_kernel = d4_charge_response_atom_kernel(system, model, electronic)?;
    for (row, row_shell) in electronic.basis.shells.iter().enumerate() {
        for (col, col_shell) in electronic.basis.shells.iter().enumerate() {
            shell_kernel[(row, col)] += atom_kernel[(row_shell.atom_index, col_shell.atom_index)];
        }
    }
    Ok(())
}

fn d4_charge_response_atom_kernel(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<Matrix> {
    d4_charge_response_atom_kernel_for_charges(system, model, &electronic.atomic_charges)
}

/// `d2 E_D4 / dq_A dq_B` (`nat x nat`) at frozen geometry and frozen covCN,
/// for an EXPLICIT charge vector.
///
/// Split out of [`d4_charge_response_atom_kernel`] (which is the same thing at
/// `electronic.atomic_charges`) for the EEQ-BC D4 charge source: there the
/// dispersion is evaluated at SCF-independent charges that are not
/// `electronic.atomic_charges`, and `hessian::compute_hessian` needs this
/// curvature at those charges to close the `dq/dR` chain. The body is
/// unchanged; only the charge vector became a parameter.
pub(crate) fn d4_charge_response_atom_kernel_for_charges(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    atomic_charges: &[f64],
) -> Result<Matrix> {
    let nat = system.atoms.len();
    if atomic_charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "D4 charge-response kernel: charge count does not match the system".to_string(),
        ));
    }
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    // D4 uses the DFT-D4 covCN, not the H0 dexp CN stored in `coordination_numbers`.
    let covcn = D4SelfConsistent::new(d4_opts).d4_covcn(system)?;
    let charges = (0..nat)
        .map(|atom| Jet2::variable(atomic_charges[atom], atom, nat))
        .collect::<Vec<_>>();
    let mut energy = Jet2::constant(0.0, nat);
    add_d4_pair_charge_energy(system, model, d4_opts, &charges, &covcn, &mut energy)?;
    if d4_opts.atm_enabled {
        add_d4_atm_charge_energy(system, model, d4_opts, &charges, &covcn, &mut energy)?;
    }
    let mut atom_kernel = Matrix::zeros(nat, nat);
    for row in 0..nat {
        for col in 0..nat {
            atom_kernel[(row, col)] = energy.hess[row * nat + col];
        }
    }
    symmetrize_matrix(&mut atom_kernel);
    Ok(atom_kernel)
}

fn add_d4_pair_charge_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4: D4Options,
    charges: &[Jet2],
    cn: &[f64],
    energy: &mut Jet2,
) -> Result<()> {
    let cutoff = d4.cutoff;
    let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
    if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "D4 charge-response pair cutoff must be positive and finite for periodic systems"
                .to_string(),
        ));
    }
    let sw = if no_cutoff_molecule || d4.cutoff_smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, d4.cutoff_smoothing)?)
    };
    for pair in unique_short_range_pairs(system, cutoff)? {
        let switch = sw.map(|s| s.value(pair.r)).unwrap_or(1.0);
        if switch <= 0.0 {
            continue;
        }
        let contrib = d4_pair_charge_energy_jet(
            model,
            system.atoms[pair.i].z,
            system.atoms[pair.j].z,
            &charges[pair.i],
            &charges[pair.j],
            pair.r,
            cn[pair.i],
            cn[pair.j],
            switch,
        )?;
        *energy = energy.add(&contrib);
    }
    Ok(())
}

fn d4_pair_charge_energy_jet(
    model: &Gfn2PbcModel,
    zi: u8,
    zj: u8,
    qi: &Jet2,
    qj: &Jet2,
    r: f64,
    cni: f64,
    cnj: f64,
    switch: f64,
) -> Result<Jet2> {
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let s8 = model.params.required_global("s8")?;
    let c6_deriv =
        d4_reference::d4_c6_with_charge_derivatives2(zi, zj, qi.value, qj.value, cni, cnj)?;
    let c6 = d4_c6_charge_from_derivatives(qi, qj, &c6_deriv);
    let r4r2_i = d4_reference::d4_r4r2_atom(zi)?;
    let r4r2_j = d4_reference::d4_r4r2_atom(zj)?;
    let r2r4 = (r4r2_i * r4r2_j).sqrt().max(0.5);
    let c8_scale = 3.0 * r2r4 * r2r4;
    let r0 = a1 * c8_scale.sqrt() + a2;
    let r2 = r * r;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let factor = -1.0 / (r6 + r0.powi(6)) - s8 * c8_scale / (r8 + r0.powi(8));
    Ok(c6.scale(switch * factor))
}

fn add_d4_atm_charge_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4: D4Options,
    charges: &[Jet2],
    cn: &[f64],
    energy: &mut Jet2,
) -> Result<()> {
    let s9 = model.params.required_global("s9")?;
    if s9.abs() <= 1.0e-16 || system.atoms.is_empty() {
        return Ok(());
    }
    let cutoff = d4_atm_hessian_cutoff(d4.atm_cutoff);
    let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
    if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "D4 charge-response ATM cutoff must be positive and finite for periodic systems"
                .to_string(),
        ));
    }
    let sw = if no_cutoff_molecule || d4.atm_smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, d4.atm_smoothing)?)
    };
    let cutoff2 = if no_cutoff_molecule {
        f64::INFINITY
    } else {
        cutoff * cutoff
    };
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let alp3 = d4.atm_damping_exponent / 3.0;
    let nat = system.atoms.len();
    let mut r0_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            let ri = d4_reference::d4_r4r2_atom(system.atoms[i].z)?;
            let rj = d4_reference::d4_r4r2_atom(system.atoms[j].z)?;
            r0_pair[i * nat + j] = a1 * (3.0 * ri * rj).sqrt() + a2;
        }
    }
    let all_neigh = all_center_neighbors(system, cutoff)?;
    for i in 0..nat {
        let mut neigh = Vec::new();
        for n in &all_neigh[i] {
            if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            if sw.map(|s| s.value(n.r)).unwrap_or(1.0) <= 0.0 {
                continue;
            }
            neigh.push(*n);
        }
        for a_idx in 0..neigh.len() {
            let n_j = neigh[a_idx];
            for n_k in neigh.iter().skip(a_idx + 1) {
                if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
                    continue;
                }
                let vjk = n_k.dr - n_j.dr;
                let r2jk = vjk.norm2();
                if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let rjk = r2jk.sqrt();
                if sw.map(|s| s.value(rjk)).unwrap_or(1.0) <= 0.0 {
                    continue;
                }
                let distance = d4_atm_distance_factor_derivatives(
                    s9,
                    alp3,
                    r0_pair[i * nat + n_j.atom],
                    r0_pair[i * nat + n_k.atom],
                    r0_pair[n_j.atom * nat + n_k.atom],
                    n_j.r,
                    n_k.r,
                    rjk,
                    sw,
                )
                .value;
                if distance.abs() <= 1.0e-30 {
                    continue;
                }
                let c6ij = d4_c6_charge_jet(system, charges, cn, i, n_j.atom)?;
                let c6ik = d4_c6_charge_jet(system, charges, cn, i, n_k.atom)?;
                let c6jk = d4_c6_charge_jet(system, charges, cn, n_j.atom, n_k.atom)?;
                let root = c6ij.mul(&c6ik).mul(&c6jk).sqrt();
                if root.value <= 1.0e-30 {
                    continue;
                }
                *energy = energy.add(&root.scale(distance));
            }
        }
    }
    Ok(())
}

fn d4_c6_charge_jet(
    system: &PeriodicSystem,
    charges: &[Jet2],
    cn: &[f64],
    i: usize,
    j: usize,
) -> Result<Jet2> {
    let deriv = d4_reference::d4_c6_with_charge_derivatives2(
        system.atoms[i].z,
        system.atoms[j].z,
        charges[i].value,
        charges[j].value,
        cn[i],
        cn[j],
    )?;
    Ok(d4_c6_charge_from_derivatives(
        &charges[i],
        &charges[j],
        &deriv,
    ))
}

fn d4_c6_charge_from_derivatives(
    qi: &Jet2,
    qj: &Jet2,
    d: &d4_reference::D4C6ChargeDerivatives,
) -> Jet2 {
    Jet2::lift2(
        qi,
        qj,
        d.c6,
        d.dc6_dqi,
        d.dc6_dqj,
        d.d2c6_dqi2,
        d.d2c6_dqi_dqj,
        d.d2c6_dqj2,
    )
}

fn gfn2_kind_native(z: u8) -> u8 {
    if matches!(z, 21..=30 | 39..=48 | 57..=80) {
        2
    } else {
        1
    }
}

// pub(crate) for the module split
pub(crate) fn cphf_response_gradient_options(
    hessian_options: &HessianOptions,
    electronic_options: Option<&ElectronicOptions>,
) -> NativeAnalyticGradientOptions {
    let mut electronic = electronic_options.cloned().unwrap_or_default();
    electronic.enable_d4 &= hessian_options.include_d4;
    electronic.enable_d4_atm &= hessian_options.include_d4;
    electronic.enable_aes_scf &= hessian_options.include_aes_frozen;
    electronic.allow_native_d4_reference = true;
    // The per-perturbation density-response D4 forces are part of the second
    // derivative, so cap their three-body cutoff to the Hessian-grade value to
    // avoid repeatedly rebuilding the full 40-bohr ATM geometry (see
    // `D4_ATM_HESSIAN_CUTOFF`). Energy/gradient/stress keep the full cutoff.
    electronic.d4_atm_cutoff = D4_ATM_HESSIAN_CUTOFF;
    NativeAnalyticGradientOptions {
        electronic,
        include_repulsion: false,
        include_scc: false,
        include_d4: hessian_options.include_d4,
        include_aes: hessian_options.include_aes_frozen,
        scf_tolerance_cap: 1.0e-10,
        compute_stress: false,
    }
}

// pub(crate) for the module split
#[allow(clippy::too_many_arguments)]
pub(crate) fn gamma_cphf_response_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    hessian_options: &HessianOptions,
    mos: &Matrix,
    derivative_matrices: &[crate::cphf::AoDerivativeMatrices],
    density_responses: &[Matrix],
    energy_weighted_responses: &[Matrix],
    // When the supplied energy-weighted responses already contain the
    // AES-induced contribution (finite-temperature path, whose self-consistent
    // solve folds the AES potential into the total Fock), skip re-adding it here
    // to avoid double-counting.  The integer occ-virt path keeps the AES
    // energy-weighted term out of its solve, so it passes `false`.
    response_w_includes_aes: bool,
) -> Result<Matrix> {
    let _profile = crate::profile::scope("hessian.gamma_response.total");
    let ndim = 3 * system.atoms.len();
    if derivative_matrices.len() != ndim
        || density_responses.len() != ndim
        || energy_weighted_responses.len() != ndim
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma CPHF response density column count mismatch".to_string(),
        ));
    }
    let grad_options = cphf_response_gradient_options(hessian_options, None);
    // The CPHF density response is charge-conserving only up to the Mulliken/basis
    // artifact: Tr(dP S) = -Tr(P dS) != 0, so the response shell charges are
    // non-neutral. For 3D/2D cells the periodic IES then needs a neutralizing
    // background (matching cphf_ao_scalar_potential_derivatives), otherwise the
    // strict-neutral Ewald path rejects it.
    let mut charged_model;
    let response_model = if system.lattice.is_some()
        && model.pbc_electrostatics.charged_cell == ChargedCellTreatment::Reject
    {
        charged_model = model.clone();
        charged_model.pbc_electrostatics.charged_cell =
            ChargedCellTreatment::UniformNeutralizingBackground;
        &charged_model
    } else {
        model
    };
    let scc_response_context = {
        let _profile = crate::profile::scope("hessian.gamma_response.scc_context");
        let image_pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            &electronic.basis,
            IntegralOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
        )?;
        let mut kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
        add_third_order_response_kernel(&mut kernel, model, electronic)?;
        add_d4_charge_response_kernel(
            &mut kernel,
            system,
            model,
            electronic,
            hessian_options.include_d4,
        )?;
        let scalar_derivatives = cphf_ao_scalar_potential_derivatives(
            system,
            model,
            electronic,
            hessian_options.include_d4,
        )?;
        (image_pairs, kernel, scalar_derivatives)
    };
    // The AES walks need exactly the pair list `scc_response_context` already
    // built (same basis, same `model.cutoffs.integral`, same zero screening), so
    // borrow it instead of running `precompute_ao_image_integral_pairs` a second
    // time over the identical inputs.
    let aes_response_context = hessian_options
        .include_aes_frozen
        .then_some(&scc_response_context.0);
    // The explicit (ground-density) AES response-multipole derivative term is a
    // per-column constant; precompute it ONCE for all 3N columns so each column
    // skips the per-pair `contracted_pair_with_derivatives` recompute.
    // Geometry-only AO moment derivatives of every image pair, built ONCE and
    // shared read-only by all 3N column workers. Before this, each of the three
    // dominant per-column walks below (scalar-derivative gradient, shell-charge
    // response, AES partner gradient) rebuilt the contracted-Gaussian moment
    // derivatives of every pair for every column 窶・3N times more integral work
    // than the physics needs, and ~95% of the relaxed-Hessian assembly time.
    // The `scc_response_context` pair list and the AES pair list are the same
    // `precompute_ao_image_integral_pairs` output, so one cache serves both.
    let pair_derivs = precompute_gamma_pair_moment_derivatives(
        system,
        &electronic.basis,
        &scc_response_context.0,
    )?;
    // Frozen (column-independent) half of the shell-IES cross gradient, for the
    // same reason: `g(q_ref)` does not depend on the response column.
    let ies_base_gradient =
        super::response::shell_ies_base_gradient(system, response_model, electronic)?;
    // Frozen (column-independent) half of the AES multipole cross gradient:
    // `g(base)` was rebuilt inside every one of the 3N columns even though it
    // only depends on the converged reference multipoles.
    let aes_base_gradient = if hessian_options.include_aes_frozen {
        Some(super::response::aes_base_multipole_gradient(
            system,
            model,
            &electronic.multipoles,
        )?)
    } else {
        None
    };
    let aes_explicit_dm = if let Some(image_pairs) = &aes_response_context {
        let _profile = crate::profile::scope("hessian.gamma_response.aes_explicit_dm");
        Some(precompute_gamma_aes_explicit_dm(
            system,
            &electronic.basis,
            image_pairs,
            &electronic.density,
            Some(&pair_derivs),
        )?)
    } else {
        None
    };
    // Precompute the geometry-only Pulay integral context ONCE. Every perturbation
    // column reuses it and only contracts its response density, so the dominant
    // AO-integral work drops from O(3N * N_pair) to O(N_pair) (see
    // `DensityResponsePulayContext`). Shared read-only across the parallel columns.
    let response_pulay_ctx = {
        let _profile = crate::profile::scope("hessian.gamma_response.pulay_context");
        DensityResponsePulayContext::new(system, response_model, electronic, &grad_options)?
    };
    // d^2 E_D4 / dq_A dR in the `[coord][atom]` layout, for the D4 charge-response
    // cross gradient below (see `response::d4_potential_cross_gradient`).
    // Geometry-only, so it is evaluated once and shared read-only across columns.
    let d4_potential_derivatives = if hessian_options.include_d4 {
        let _profile = crate::profile::scope("hessian.gamma_response.d4_potential_derivs");
        Some(super::d4_potential_deriv::d4_atomic_potential_derivatives(
            system, model, electronic,
        )?)
    } else {
        None
    };
    // Each perturbation column is an independent response gradient written to a
    // disjoint Hessian column, so the assembly parallelizes exactly (no summation
    // reorder). This is the dominant relaxed-Hessian cost after the CPHF solve.
    let eval_col = |col: usize| -> Result<Vec<Vec3>> {
        let _profile = crate::profile::scope("hessian.gamma_response.eval_col");
        let mut energy_weighted_response = energy_weighted_responses[col].clone();
        let aes_multipole_response = if let Some(image_pairs) = &aes_response_context {
            let multipole_response = gamma_response_multipoles_from_image_pairs(
                system,
                &electronic.basis,
                image_pairs,
                col,
                &density_responses[col],
                &electronic.density,
                aes_explicit_dm.as_ref().map(|v| v[col].as_slice()),
                Some(&pair_derivs),
            )?;
            let response_potential = {
                let _profile =
                    crate::profile::scope("hessian.gamma_response.eval_col.aes_potential");
                crate::aes::ewald_aes_potentials(
                    system,
                    &model.params,
                    &multipole_response,
                    model.ewald,
                    aes_cross_charged_cell(system, model, &multipole_response),
                    model.cutoffs.aes,
                )?
            };
            let response_fock = gamma_aes_response_fock_matrix_from_image_pairs(
                &electronic.basis,
                image_pairs,
                &response_potential,
            )?;
            if !response_w_includes_aes && std::env::var("GFN2_DIAG_NO_GAMMA_AES_DW").is_err() {
                let _profile = crate::profile::scope("hessian.gamma_response.eval_col.aes_dw");
                add_gamma_response_fock_energy_weighted(
                    &mut energy_weighted_response,
                    mos,
                    &electronic.occupations,
                    &response_fock,
                )?;
                if std::env::var("GFN2_DIAG_DOUBLE_GAMMA_AES_DW").is_ok() {
                    add_gamma_response_fock_energy_weighted(
                        &mut energy_weighted_response,
                        mos,
                        &electronic.occupations,
                        &response_fock,
                    )?;
                }
            }
            Some(multipole_response)
        } else {
            None
        };
        let response = {
            let _profile = crate::profile::scope("hessian.gamma_response.eval_col.pulay_contract");
            response_pulay_ctx.contract(&density_responses[col], &energy_weighted_response)
        };
        let mut gradient = response.gradient;
        if std::env::var("GFN2_DIAG_NO_CORE_CONTRACT").is_ok() {
            for g in gradient.iter_mut() {
                *g = Vec3::zero();
            }
        }
        // Shell-resolved CPHF charge response dq(col) of this perturbation:
        // consumed by the IES cross gradient, the D4 cross gradient and the
        // response-potential term below, so evaluate it once.
        let shell_response = {
            let _profile = crate::profile::scope("hessian.gamma_response.eval_col.shell_charges");
            gamma_response_shell_charges_from_image_pairs(
                system,
                &electronic.basis,
                &scc_response_context.0,
                col,
                &density_responses[col],
                &electronic.density,
                Some(&pair_derivs),
            )?
        };
        if hessian_options.include_fixed_charge
            && std::env::var("GFN2_DIAG_NO_CORE_IES").is_err()
        {
            let cross =
                shell_ies_cross_gradient(
                system,
                response_model,
                electronic,
                &shell_response,
                Some(&ies_base_gradient),
            )?;
            add_gradient(&mut gradient, &cross)?;
        }
        // D4 analogue of the IES cross gradient above: sum_A dq_A(col) *
        // dV^D4_A/dR. D4 depends on the charges AND the geometry exactly like the
        // isotropic SCC, so it needs the same cross term; leaving it out was a
        // step-independent structural residual (see
        // `response::d4_potential_cross_gradient`).
        if let Some(dv) = d4_potential_derivatives.as_ref() {
            let cross =
                d4_potential_cross_gradient(system, &electronic.basis, dv, &shell_response)?;
            add_gradient(&mut gradient, &cross)?;
        }
        if std::env::var("GFN2_DIAG_NO_CORE_SCALAR").is_err() {
            let _profile = crate::profile::scope("hessian.gamma_response.eval_col.scalar_deriv");
            let (image_pairs, kernel, scalar_derivatives) = &scc_response_context;
            let shell_potential = shell_kernel_product(kernel, &shell_response)?;
            let mut total_ao_scalar_derivative = scalar_derivatives[col].clone();
            for (ao_idx, ao) in electronic.basis.aos.iter().enumerate() {
                total_ao_scalar_derivative[ao_idx] += shell_potential[ao.shell_index];
            }
            let scalar_deriv_gradient = gamma_ao_scalar_derivative_ground_density_gradient(
                system,
                &electronic.basis,
                image_pairs,
                &electronic.density,
                &total_ao_scalar_derivative,
                Some(&pair_derivs),
            )?;
            add_gradient(&mut gradient, &scalar_deriv_gradient)?;
        }
        if let (Some(image_pairs), Some(multipole_response)) =
            (&aes_response_context, aes_multipole_response.as_ref())
        {
            if std::env::var("GFN2_DIAG_NO_GAMMA_AES_CROSS").is_err() {
                let _profile = crate::profile::scope("hessian.gamma_response.eval_col.aes_cross");
                let cross = aes_multipole_cross_gradient(
                    system,
                    model,
                    &electronic.multipoles,
                    multipole_response,
                    aes_base_gradient.as_deref(),
                )?;
                add_gradient(&mut gradient, &cross)?;
                if std::env::var("GFN2_DIAG_DOUBLE_GAMMA_AES_CROSS").is_ok() {
                    add_gradient(&mut gradient, &cross)?;
                }
            }
            if std::env::var("GFN2_DIAG_NO_GAMMA_AES_PARTNER").is_err() {
                let _profile =
                    crate::profile::scope("hessian.gamma_response.eval_col.aes_partner");
                let partner = gamma_aes_response_potential_ground_moment_gradient(
                    system,
                    &electronic.basis,
                    image_pairs,
                    &electronic.density,
                    model,
                    multipole_response,
                    Some(&pair_derivs),
                )?;
                add_gradient(&mut gradient, &partner)?;
                if std::env::var("GFN2_DIAG_DOUBLE_GAMMA_AES_PARTNER").is_ok() {
                    add_gradient(&mut gradient, &partner)?;
                }
            }
        }
        Ok(gradient)
    };
    let ndim_workers = if ndim < 2 {
        1
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32)
            .min(ndim)
    };
    let mut out = Matrix::zeros(ndim, ndim);
    if ndim_workers <= 1 {
        for col in 0..ndim {
            let gradient = eval_col(col)?;
            set_hessian_column_from_gradient(&mut out, col, &gradient)?;
        }
    } else {
        let chunk = (ndim + ndim_workers - 1) / ndim_workers;
        let eval_ref = &eval_col;
        // rayon's persistent pool (see `defaults::map_index_chunks`).
        let partials: Vec<Result<Vec<(usize, Vec<Vec3>)>>> =
            crate::defaults::map_index_chunks(ndim, chunk, |start, end| {
                // This worker is the outer (per-perturbation) parallelism, so
                // keep the inner Pulay gradient serial to avoid nested
                // oversubscription of the cores.
                crate::native_gradient::set_pulay_force_serial(true);
                crate::dispersion::set_d4_force_serial(true);
                let mut local = Vec::with_capacity(end - start);
                for col in start..end {
                    local.push((col, eval_ref(col)?));
                }
                Ok(local)
            });
        for part in partials {
            for (col, gradient) in part? {
                set_hessian_column_from_gradient(&mut out, col, &gradient)?;
            }
        }
    }
    if std::env::var("GFN2_DIAG_NO_SYMMETRIZE").is_err() {
        symmetrize_matrix(&mut out);
    }
    Ok(out)
}
