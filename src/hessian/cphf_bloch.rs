// SPDX-License-Identifier: GPL-3.0-or-later
//! Bloch (k-point) CPHF response assembly for the Cartesian Hessian.

use crate::electronic::{
    kpoint_electronic_response_gradients_stress, precompute_ao_image_integral_pairs,
    reconstruct_kpoint_gradient_bands, response_shell_scc_kernel_matrix, AoImageIntegralPair,
    ElectronicOptions, ElectronicResult, KPointAoResponse,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, Gfn2PbcModel};
use crate::multipole::AtomicMultipole;
use crate::system::PeriodicSystem;
use std::thread;

use super::cphf_gamma::{
    add_d4_charge_response_kernel, add_third_order_response_kernel, cphf_response_gradient_options,
};
use super::response::{
    accumulate_aes_response_moment, add_bloch_explicit_aes_moment_response, aes_cross_charged_cell,
    aes_cross_energy_from_potentials, aes_multipole_cross_energy, aes_multipole_cross_gradient,
    aes_multipole_potentials, aes_response_potential_ground_moment_gradient,
    ao_scalar_derivative_ground_density_gradient,
    bloch_aes_fock_pair_projection_value, bloch_phase, complex_trace_product,
    d4_potential_cross_gradient,
    cphf_aes_potential_derivatives_fd, cphf_ao_scalar_potential_derivatives,
    hermitize_complex_for_hessian, shell_ies_cross_gradient, shell_kernel_product,
    subtract_atomic_multipoles,
};
use super::{add_gradient, set_hessian_column_from_gradient, symmetrize_matrix, HessianOptions};

// pub(crate) for the module split
pub(crate) fn bloch_cphf_response_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    hessian_options: &HessianOptions,
    electronic_options: &ElectronicOptions,
    ao_responses: &[KPointAoResponse],
    shell_charge_responses: &[Vec<f64>],
    aes_multipole_responses: &[Vec<AtomicMultipole>],
) -> Result<Matrix> {
    let ndim = 3 * system.atoms.len();
    if ao_responses.len() != ndim || shell_charge_responses.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF response density column count mismatch".to_string(),
        ));
    }
    if hessian_options.include_aes_frozen
        && !aes_multipole_responses.is_empty()
        && aes_multipole_responses.len() != ndim
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF AES multipole-response column count mismatch".to_string(),
        ));
    }
    let grad_options = cphf_response_gradient_options(hessian_options, Some(electronic_options));
    // See gamma_cphf_response_hessian: the response shell charges are non-neutral
    // (Mulliken/basis artifact), so the periodic IES needs a neutralizing background.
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
    let response_gradients = kpoint_electronic_response_gradients_stress(
        system,
        response_model,
        electronic,
        &grad_options.electronic,
        ao_responses,
        false,
    )?;
    let scc_response_context = if hessian_options.include_fixed_charge {
        let cutoff = if electronic_options.integral_cutoff > 0.0 {
            electronic_options.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let image_pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            &electronic.basis,
            IntegralOptions {
                cutoff,
                screening_threshold: electronic_options.integral_screening.max(0.0),
            },
        )?;
        let bands =
            reconstruct_kpoint_gradient_bands(system, model, electronic, electronic_options)?;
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
        Some((image_pairs, bands, kernel, scalar_derivatives))
    } else {
        None
    };
    let aes_response_context = if hessian_options.include_aes_frozen {
        let cutoff = if electronic_options.integral_cutoff > 0.0 {
            electronic_options.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let image_pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            &electronic.basis,
            IntegralOptions {
                cutoff,
                screening_threshold: electronic_options.integral_screening.max(0.0),
            },
        )?;
        let bands =
            reconstruct_kpoint_gradient_bands(system, model, electronic, electronic_options)?;
        Some((image_pairs, bands))
    } else {
        None
    };
    // Frozen (column-independent) halves of the two cross gradients; the
    // per-column calls below used to rebuild them 3N times each.
    let ies_base_gradient = if hessian_options.include_fixed_charge {
        Some(super::response::shell_ies_base_gradient(
            system,
            response_model,
            electronic,
        )?)
    } else {
        None
    };
    // d^2 E_D4 / dq_A dR in the `[coord][atom]` layout, for the D4
    // charge-response cross gradient below. Geometry-only, so it is built once
    // and shared read-only across columns - exactly as `cphf_gamma` does it.
    // Its absence here was a structural asymmetry with the Gamma column: the
    // Bloch relaxed Hessian was missing `sum_A dq_A(col) dV^D4_A/dR`
    // altogether, a step-independent residual wherever D4 carries charge
    // dependence (1.8e-7 Eh/bohr^2 on an HF chain at an all-time-reversal-
    // invariant mesh, where every other k-point defect is inert).
    let d4_potential_derivatives = if hessian_options.include_d4 {
        Some(super::d4_potential_deriv::d4_atomic_potential_derivatives(
            system, model, electronic,
        )?)
    } else {
        None
    };
    let aes_base_gradient = if hessian_options.include_aes_frozen {
        Some(super::response::aes_base_multipole_gradient(
            system,
            model,
            &electronic.multipoles,
        )?)
    } else {
        None
    };
    let mut out = Matrix::zeros(ndim, ndim);
    let explicit_aes_response_curvature = if std::env::var("GFN2_DIAG_BLOCH_AES_DIRECT_ZKZ").is_ok()
    {
        if let Some((image_pairs, bands)) = &aes_response_context {
            let mut responses = Vec::with_capacity(ndim);
            for col in 0..ndim {
                let mut multipoles = bloch_aes_response_multipoles_from_ao_response(
                    system,
                    image_pairs,
                    &ao_responses[col],
                )?;
                add_bloch_explicit_aes_moment_response(
                    system,
                    &electronic.basis,
                    image_pairs,
                    bands,
                    col,
                    &mut multipoles,
                )?;
                responses.push(multipoles);
            }
            Some(responses)
        } else {
            None
        }
    } else {
        None
    };
    // Each perturbation column is independent and written to a disjoint Hessian
    // column (same structure as gamma_cphf_response_hessian), so parallelize the
    // assembly over perturbations. Base response gradients are pre-extracted so
    // the closure can index them by column.
    let base_gradients: Vec<Vec<Vec3>> =
        response_gradients.into_iter().map(|g| g.gradient).collect();
    let eval_bloch_col = |col: usize| -> Result<Vec<Vec3>> {
        let mut column_gradient = base_gradients[col].clone();
        if hessian_options.include_fixed_charge {
            let shell_response = shell_charge_responses[col].clone();
            let cross =
                shell_ies_cross_gradient(
                    system,
                    response_model,
                    electronic,
                    &shell_response,
                    ies_base_gradient.as_deref(),
                )?;
            add_gradient(&mut column_gradient, &cross)?;
        }
        // D4 analogue of the IES cross gradient above, and NOT gated on
        // `include_fixed_charge`: D4 depends on the charges and the geometry
        // the same way the isotropic SCC does. Matches `cphf_gamma`.
        if let Some(dv) = d4_potential_derivatives.as_ref() {
            let cross = d4_potential_cross_gradient(
                system,
                &electronic.basis,
                dv,
                &shell_charge_responses[col],
            )?;
            add_gradient(&mut column_gradient, &cross)?;
        }
        if let Some((image_pairs, bands, kernel, scalar_derivatives)) = &scc_response_context {
            let shell_response = &shell_charge_responses[col];
            let shell_potential = shell_kernel_product(kernel, shell_response)?;
            let mut total_ao_scalar_derivative = scalar_derivatives[col].clone();
            for (ao_idx, ao) in electronic.basis.aos.iter().enumerate() {
                total_ao_scalar_derivative[ao_idx] += shell_potential[ao.shell_index];
            }
            let scalar_deriv_gradient = ao_scalar_derivative_ground_density_gradient(
                system,
                &electronic.basis,
                image_pairs,
                bands,
                &total_ao_scalar_derivative,
            )?;
            add_gradient(&mut column_gradient, &scalar_deriv_gradient)?;
        }
        if let Some((image_pairs, bands)) = &aes_response_context {
            let orbital_multipole_response = if !aes_multipole_responses.is_empty() {
                aes_multipole_responses[col].clone()
            } else {
                vec![AtomicMultipole::default(); system.atoms.len()]
            };
            let density_multipole_response =
                if std::env::var("GFN2_DIAG_BLOCH_AES_ORBITAL_DENSITY_DM").is_ok() {
                    orbital_multipole_response.clone()
                } else {
                    bloch_aes_response_multipoles_from_ao_response(
                        system,
                        image_pairs,
                        &ao_responses[col],
                    )?
                };
            let mut multipole_response = density_multipole_response.clone();
            add_bloch_explicit_aes_moment_response(
                system,
                &electronic.basis,
                image_pairs,
                bands,
                col,
                &mut multipole_response,
            )?;
            if std::env::var("GFN2_DIAG_NO_BLOCH_AES_CROSS").is_err() {
                let cross_response =
                    if std::env::var("GFN2_DIAG_BLOCH_AES_CROSS_ORBITAL_ONLY").is_ok() {
                        &orbital_multipole_response
                    } else if std::env::var("GFN2_DIAG_BLOCH_AES_CROSS_DENSITY_ONLY").is_ok() {
                        &density_multipole_response
                    } else {
                        &multipole_response
                    };
                let cross = aes_multipole_cross_gradient(
                    system,
                    model,
                    &electronic.multipoles,
                    cross_response,
                    aes_base_gradient.as_deref(),
                )?;
                let cross = if std::env::var("GFN2_DIAG_BLOCH_AES_CROSS_HALF").is_ok() {
                    cross.into_iter().map(|g| g * 0.5).collect::<Vec<_>>()
                } else if std::env::var("GFN2_DIAG_BLOCH_AES_CROSS_DOUBLE").is_ok() {
                    cross.into_iter().map(|g| g * 2.0).collect::<Vec<_>>()
                } else {
                    cross
                };
                add_gradient(&mut column_gradient, &cross)?;
            }
            if std::env::var("GFN2_DIAG_NO_BLOCH_AES_PARTNER").is_err() {
                // Default: the FULL response-density (orbital + occ-occ metric)
                // multipoles, since the induced AES potential physically comes from
                // the total response density (matches the density cross and dW).
                let partner_response = if std::env::var("GFN2_DIAG_BLOCH_AES_PARTNER_TOTAL").is_ok()
                {
                    &multipole_response
                } else if std::env::var("GFN2_DIAG_BLOCH_AES_PARTNER_ORBITAL").is_ok() {
                    &orbital_multipole_response
                } else {
                    &density_multipole_response
                };
                let mut partner = aes_response_potential_ground_moment_gradient(
                    system,
                    &electronic.basis,
                    image_pairs,
                    bands,
                    model,
                    partner_response,
                )?;
                if std::env::var("GFN2_DIAG_FLIP_BLOCH_AES_PARTNER").is_ok() {
                    for value in &mut partner {
                        *value = -*value;
                    }
                } else if std::env::var("GFN2_DIAG_BLOCH_AES_PARTNER_HALF").is_ok() {
                    for value in &mut partner {
                        *value = *value * 0.5;
                    }
                } else if std::env::var("GFN2_DIAG_BLOCH_AES_PARTNER_DOUBLE").is_ok() {
                    for value in &mut partner {
                        *value = *value * 2.0;
                    }
                }
                add_gradient(&mut column_gradient, &partner)?;
            }
        }
        Ok(column_gradient)
    };
    let bloch_workers = if ndim < 2 {
        1
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32)
            .min(ndim)
    };
    if bloch_workers <= 1 {
        for col in 0..ndim {
            let column_gradient = eval_bloch_col(col)?;
            set_hessian_column_from_gradient(&mut out, col, &column_gradient)?;
        }
    } else {
        let chunk = (ndim + bloch_workers - 1) / bloch_workers;
        let eval_ref = &eval_bloch_col;
        // rayon's persistent pool (see `defaults::map_index_chunks`).
        let partials: Vec<Result<Vec<(usize, Vec<Vec3>)>>> =
            crate::defaults::map_index_chunks(ndim, chunk, |start, end| {
                crate::native_gradient::set_pulay_force_serial(true);
                crate::dispersion::set_d4_force_serial(true);
                let mut local = Vec::with_capacity(end - start);
                for col in start..end {
                    local.push((col, eval_ref(col)?));
                }
                Ok(local)
            });
        for part in partials {
            for (col, column_gradient) in part? {
                set_hessian_column_from_gradient(&mut out, col, &column_gradient)?;
            }
        }
    }
    if let Some(responses) = &explicit_aes_response_curvature {
        let mut scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DIRECT_ZKZ_HALF").is_ok() {
            0.5
        } else {
            1.0
        };
        if std::env::var("GFN2_DIAG_BLOCH_AES_DIRECT_ZKZ_NEG").is_ok() {
            scale = -scale;
        }
        // The Bloch twin of the frozen AES block in `hessian::direct`: the AES
        // energy is a quadratic form in the moments, so one potential set per
        // column plus a contraction replaces `3 ndim^2` Ewald sums with `ndim`.
        // See `aes_cross_energy_from_potentials` for the basis the contraction
        // works in, and `hessian::tests::aes_potential_contract` for the
        // premises it rests on.
        let potentials = responses
            .iter()
            .map(|m| aes_multipole_potentials(system, model, m))
            .collect::<Result<Vec<_>>>()?;
        for row in 0..ndim {
            for col in 0..ndim {
                out[(row, col)] +=
                    scale * aes_cross_energy_from_potentials(&responses[row], &potentials[col]);
            }
        }
    }
    if hessian_options.include_aes_frozen
        && std::env::var("GFN2_DIAG_BLOCH_AES_ORBITAL_ZKZ").is_ok()
        && aes_multipole_responses.len() == ndim
    {
        let mut scale = if std::env::var("GFN2_DIAG_BLOCH_AES_ORBITAL_ZKZ_HALF").is_ok() {
            0.5
        } else {
            1.0
        };
        if std::env::var("GFN2_DIAG_BLOCH_AES_ORBITAL_ZKZ_NEG").is_ok() {
            scale = -scale;
        }
        for row in 0..ndim {
            for col in 0..ndim {
                out[(row, col)] += scale
                    * aes_multipole_cross_energy(
                        system,
                        model,
                        &aes_multipole_responses[row],
                        &aes_multipole_responses[col],
                    )?;
            }
        }
    }
    if hessian_options.include_aes_frozen
        && (std::env::var("GFN2_DIAG_BLOCH_AES_EXPLICIT_ZKZ").is_ok()
            || std::env::var("GFN2_DIAG_BLOCH_AES_DENSITY_EXPLICIT_ZKZ").is_ok())
    {
        if let Some((image_pairs, bands)) = &aes_response_context {
            let mut density_responses = Vec::with_capacity(ndim);
            let mut explicit_responses = Vec::with_capacity(ndim);
            for col in 0..ndim {
                let density = bloch_aes_response_multipoles_from_ao_response(
                    system,
                    image_pairs,
                    &ao_responses[col],
                )?;
                let mut total = density.clone();
                add_bloch_explicit_aes_moment_response(
                    system,
                    &electronic.basis,
                    image_pairs,
                    bands,
                    col,
                    &mut total,
                )?;
                let explicit = total
                    .iter()
                    .zip(density.iter())
                    .map(|(&t, &d)| subtract_atomic_multipoles(t, d))
                    .collect::<Vec<_>>();
                density_responses.push(density);
                explicit_responses.push(explicit);
            }
            let mut scale = if std::env::var("GFN2_DIAG_BLOCH_AES_ZKZ_HALF").is_ok() {
                0.5
            } else {
                1.0
            };
            if std::env::var("GFN2_DIAG_BLOCH_AES_ZKZ_NEG").is_ok() {
                scale = -scale;
            }
            for row in 0..ndim {
                for col in 0..ndim {
                    if std::env::var("GFN2_DIAG_BLOCH_AES_EXPLICIT_ZKZ").is_ok() {
                        out[(row, col)] += scale
                            * aes_multipole_cross_energy(
                                system,
                                model,
                                &explicit_responses[row],
                                &explicit_responses[col],
                            )?;
                    }
                    if std::env::var("GFN2_DIAG_BLOCH_AES_DENSITY_EXPLICIT_ZKZ").is_ok() {
                        let de = aes_multipole_cross_energy(
                            system,
                            model,
                            &density_responses[row],
                            &explicit_responses[col],
                        )?;
                        let ed = aes_multipole_cross_energy(
                            system,
                            model,
                            &explicit_responses[row],
                            &density_responses[col],
                        )?;
                        out[(row, col)] += 0.5 * scale * (de + ed);
                    }
                }
            }
        }
    }
    if hessian_options.include_aes_frozen
        && std::env::var("GFN2_DIAG_BLOCH_AES_RESPONSE_DV_BAND").is_ok()
    {
        if let Some((image_pairs, _)) = &aes_response_context {
            let potential_derivatives =
                cphf_aes_potential_derivatives_fd(system, model, &electronic.multipoles, 1.0e-5)?;
            let n = electronic.basis.len();
            let mut scale = if std::env::var("GFN2_DIAG_BLOCH_AES_RESPONSE_DV_BAND_HALF").is_ok() {
                0.5
            } else {
                1.0
            };
            if std::env::var("GFN2_DIAG_BLOCH_AES_RESPONSE_DV_BAND_NEG").is_ok() {
                scale = -scale;
            }
            for row in 0..ndim {
                for (point_idx, point) in ao_responses[0].points.iter().enumerate() {
                    let mut f_re = Matrix::zeros(n, n);
                    let mut f_im = Matrix::zeros(n, n);
                    for pair in image_pairs {
                        let value = -bloch_aes_fock_pair_projection_value(
                            &potential_derivatives[row],
                            pair,
                        );
                        if value.abs() <= 1.0e-30 {
                            continue;
                        }
                        let phase = bloch_phase(point.kpoint, pair.offset);
                        f_re[(pair.mu, pair.nu)] += value * phase.cos();
                        f_im[(pair.mu, pair.nu)] += value * phase.sin();
                    }
                    hermitize_complex_for_hessian(&mut f_re, &mut f_im)?;
                    for col in 0..ndim {
                        let response = &ao_responses[col].points[point_idx];
                        out[(row, col)] += scale
                            * point.kpoint.weight
                            * complex_trace_product(
                                &response.density_re,
                                &response.density_im,
                                &f_re,
                                &f_im,
                            )?;
                    }
                }
            }
        }
    }
    if hessian_options.include_aes_frozen
        && std::env::var("GFN2_DIAG_BLOCH_AES_EXPLICIT_POTENTIAL_BAND").is_ok()
    {
        if let Some((image_pairs, bands)) = &aes_response_context {
            let n = electronic.basis.len();
            let mut scale =
                if std::env::var("GFN2_DIAG_BLOCH_AES_EXPLICIT_POTENTIAL_BAND_HALF").is_ok() {
                    0.5
                } else {
                    1.0
                };
            if std::env::var("GFN2_DIAG_BLOCH_AES_EXPLICIT_POTENTIAL_BAND_NEG").is_ok() {
                scale = -scale;
            }
            for row in 0..ndim {
                let mut explicit = vec![AtomicMultipole::default(); system.atoms.len()];
                add_bloch_explicit_aes_moment_response(
                    system,
                    &electronic.basis,
                    image_pairs,
                    bands,
                    row,
                    &mut explicit,
                )?;
                let potential = crate::aes::ewald_aes_potentials(
                    system,
                    &model.params,
                    &explicit,
                    model.ewald,
                    aes_cross_charged_cell(system, model, &explicit),
                    model.cutoffs.aes,
                )?;
                for (point_idx, point) in ao_responses[0].points.iter().enumerate() {
                    let mut f_re = Matrix::zeros(n, n);
                    let mut f_im = Matrix::zeros(n, n);
                    for pair in image_pairs {
                        let value = -bloch_aes_fock_pair_projection_value(&potential, pair);
                        if value.abs() <= 1.0e-30 {
                            continue;
                        }
                        let phase = bloch_phase(point.kpoint, pair.offset);
                        f_re[(pair.mu, pair.nu)] += value * phase.cos();
                        f_im[(pair.mu, pair.nu)] += value * phase.sin();
                    }
                    hermitize_complex_for_hessian(&mut f_re, &mut f_im)?;
                    for col in 0..ndim {
                        let response = &ao_responses[col].points[point_idx];
                        out[(row, col)] += scale
                            * point.kpoint.weight
                            * complex_trace_product(
                                &response.density_re,
                                &response.density_im,
                                &f_re,
                                &f_im,
                            )?;
                    }
                }
            }
        }
    }
    symmetrize_matrix(&mut out);
    Ok(out)
}

fn bloch_aes_response_multipoles_from_ao_response(
    system: &PeriodicSystem,
    image_pairs: &[AoImageIntegralPair],
    response: &KPointAoResponse,
) -> Result<Vec<AtomicMultipole>> {
    let mut out = vec![AtomicMultipole::default(); system.atoms.len()];
    for pair in image_pairs {
        let rho = response
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        // Ket-referenced CAMM moments assign to the ket atom (matches the fixed
        // Gamma-convention ground/response CAMM); was bra_atom.
        accumulate_aes_response_moment(&mut out, pair.ket_atom, rho, &pair.moments)?;
    }
    for multipole in &mut out {
        multipole.quadrupole = multipole.quadrupole.gfn2_traceless();
    }
    Ok(out)
}
