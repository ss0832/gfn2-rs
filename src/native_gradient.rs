// SPDX-License-Identifier: GPL-3.0-or-later
//! Native analytical nuclear gradients for the in-tree GFN2-xTB energy path.
//!
//! This module is pure Rust and uses the in-tree electronic state. The electronic part uses
//! the stationary generalized-eigenvalue derivative
//!
//!   dE = Tr[P dH0] - Tr[W dS]
//!
//! with the final SCF density P and energy-weighted density W.  Density-response
//! terms for SCC/D4/AES are therefore not approximated by finite differences;
//! explicit geometry terms are added analytically from the same pair kernels used
//! by the energy path.

use crate::aes::{
    direct_aes_explicit_gradient, direct_aes_explicit_gradient_stress, ewald_aes_explicit_gradient,
    ewald_aes_explicit_gradient_stress, ewald_aes_potentials, AesPotentials,
};
use crate::basis::{AOBasisFunction, BasisSet, BasisShell, EV_TO_HARTREE};
use crate::coordination::{coordination_with_derivatives, CoordinationOptions};
use crate::data_tables::{atomic_radius_bohr, pauling_en};
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::electronic::{
    kpoint_electronic_pulay_gradient_stress, run_electronic_core, ElectronicOptions,
    ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::gradients::{classical_gradients_stress, GradientOptions};
use crate::integrals::{
    contracted_pair, contracted_pair_bound, contracted_pair_with_derivatives, IntegralOptions,
};
use crate::ko_ewald::{
    ewald_coulomb_forces_stress, ewald_coulomb_potential, periodic_dimensionality,
    r3_pair_ewald_forces_stress_3d_with_coeff, r3_pair_ewald_geometry_matrix_3d, r3_self_potential,
    PeriodicDimensionality,
};
use crate::lattice::{ImageOffset, Lattice};
use crate::linalg::{column_weighted_gram, lowdin_solve_generalized, Matrix};
use crate::math::Vec3;
use crate::model::{atom_r3_coefficient, klopman_ohno_gamma, Gfn2PbcModel};
use crate::occupations::spin_resolved_occupations;
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::system::PeriodicSystem;
use std::{env, thread};

const H0_WEXP: f64 = 0.5;
const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Debug)]
pub struct NativeAnalyticGradientOptions {
    pub electronic: ElectronicOptions,
    pub include_repulsion: bool,
    pub include_scc: bool,
    pub include_d4: bool,
    pub include_aes: bool,
    /// Tightest SCC residual enforced by native analytical gradient.
    /// FD validation keeps the default 1e-10. Geometry optimization can pass a
    /// looser value, e.g. 1e-8, to avoid spending most of the wall time on final
    /// stationary-polish iterations when only an optimization step is needed.
    pub scf_tolerance_cap: f64,
    /// Compute homogeneous-strain stress together with the gradient.
    /// Geometry optimization does not need stress and can disable this to avoid
    /// stress-only accumulation work while retaining the same Cartesian gradient.
    pub compute_stress: bool,
}

impl Default for NativeAnalyticGradientOptions {
    fn default() -> Self {
        Self {
            electronic: ElectronicOptions::default(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-10,
            compute_stress: true,
        }
    }
}

pub fn lattice_gradient_from_strain_derivative(
    lattice: &Lattice,
    strain_derivative: [[f64; 3]; 3],
) -> [[f64; 3]; 3] {
    let inv = lattice.inverse_rows();
    let inv_rows = [inv[0].to_array(), inv[1].to_array(), inv[2].to_array()];
    let mut grad = [[0.0_f64; 3]; 3];
    for lattice_vector in 0..3 {
        for cart in 0..3 {
            let mut value = 0.0;
            for beta in 0..3 {
                value += strain_derivative[cart][beta] * inv_rows[beta][lattice_vector];
            }
            grad[lattice_vector][cart] = value;
        }
    }
    grad
}

#[derive(Clone, Debug)]
pub struct NativeAnalyticGradientResult {
    pub electronic_result: ElectronicResult,
    pub total_energy: f64,
    pub gradient: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    pub stress: [[f64; 3]; 3],
    pub electronic_pulay_gradient: Vec<Vec3>,
    pub classical_gradient: Vec<Vec3>,
    /// Explicit nuclear gradient of the experimental range-separated exchange
    /// (zero unless the LC path was active).
    pub lr_exchange_gradient: Vec<Vec3>,
    pub max_gradient: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct DensityResponseGradientStress {
    pub gradient: Vec<Vec3>,
    pub stress: [[f64; 3]; 3],
}

pub(crate) fn electronic_density_response_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &NativeAnalyticGradientOptions,
    density_response: &Matrix,
    energy_weighted_response: &Matrix,
) -> Result<DensityResponseGradientStress> {
    let _profile = crate::profile::scope("native_gradient.density_response.total");
    let n = result.basis.len();
    if density_response.rows() != n
        || density_response.cols() != n
        || energy_weighted_response.rows() != n
        || energy_weighted_response.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "density-response gradient matrix shape mismatch".to_string(),
        ));
    }

    let cn_cutoff = native_effective_coordination_cutoff(system, &options.electronic, model);
    let mut d4_opts = default_d4_options_from_system(system);
    if options.electronic.d4_cutoff > 0.0 {
        d4_opts.cutoff = options.electronic.d4_cutoff;
    }
    if options.electronic.d4_atm_cutoff > 0.0 {
        d4_opts.atm_cutoff = options.electronic.d4_atm_cutoff;
    }
    d4_opts.cn_cutoff = if options.electronic.d4_cn_cutoff > 0.0 {
        options.electronic.d4_cn_cutoff
    } else {
        cn_cutoff
    };
    d4_opts.cn_smoothing = options.electronic.coordination_smoothing.max(0.0);
    if options.electronic.d4_smoothing >= 0.0 {
        d4_opts.cutoff_smoothing = options.electronic.d4_smoothing;
        d4_opts.atm_smoothing = options.electronic.d4_smoothing;
    }
    if options.electronic.d4_atm_smoothing >= 0.0 {
        d4_opts.atm_smoothing = options.electronic.d4_atm_smoothing;
    }
    d4_opts.atm_workers = options.electronic.d4_atm_workers;
    d4_opts.enabled = options.include_d4 && options.electronic.enable_d4;
    d4_opts.atm_enabled = options.electronic.enable_d4_atm;
    d4_opts.native_reference_enabled = true;
    if system.lattice.is_none() {
        if options.electronic.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.cutoff = 0.0;
        }
        if options.electronic.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.atm_cutoff = 0.0;
        }
        if options.electronic.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
            d4_opts.cn_cutoff = 0.0;
        }
    }

    let d4_scalar_shift = if d4_opts.enabled {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            let _profile =
                crate::profile::scope("native_gradient.density_response.d4_scalar_shift");
            D4SelfConsistent::new(d4_opts)
                .energy_and_potential_with_cn(
                    system,
                    &model.params,
                    &result.atomic_charges,
                    &result.coordination_numbers,
                )?
                .atomic_potential
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let ao_scalar_potential = {
        let _profile =
            crate::profile::scope("native_gradient.density_response.ao_scalar_potentials");
        native_ao_scalar_potentials(
            system,
            model,
            &result.basis,
            &result.shell_charges,
            Some(&result.shell_scc_potential),
            &d4_scalar_shift,
            model.cutoffs.scc_short_range,
        )?
    };

    let aes = if options.include_aes && options.electronic.enable_aes_scf {
        let cutoff = if options.electronic.aes_cutoff > 0.0 {
            options.electronic.aes_cutoff
        } else {
            model.cutoffs.aes
        };
        if result.aes_potential.scalar.len() == system.atoms.len()
            && result.aes_potential.dipole.len() == system.atoms.len()
            && result.aes_potential.quadrupole.len() == system.atoms.len()
        {
            Some(result.aes_potential.clone())
        } else {
            let _profile = crate::profile::scope("native_gradient.density_response.aes_potentials");
            Some(ewald_aes_potentials(
                system,
                &model.params,
                &result.multipoles,
                model.ewald,
                model.pbc_electrostatics.charged_cell,
                cutoff,
            )?)
        }
    } else {
        None
    };

    let mut response_result = result.clone();
    response_result.density = density_response.clone();
    response_result.energy_weighted_density = energy_weighted_response.clone();
    let pulay = {
        let _profile = crate::profile::scope("native_gradient.density_response.pulay");
        electronic_pulay_gradient_stress(
            system,
            model,
            &response_result,
            &options.electronic,
            aes.as_ref(),
            &ao_scalar_potential,
            options.compute_stress,
        )?
    };
    let mut gradient = pulay.gradient;
    let mut stress = pulay.stress;
    if options.electronic.enable_cn_hamiltonian {
        let cutoff = if options.electronic.integral_cutoff > 0.0 {
            options.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let integral_options = IntegralOptions {
            cutoff,
            screening_threshold: options.electronic.integral_screening.max(0.0),
        };
        let cn_extra = cn_dependent_h0_gradient_stress(
            system,
            model,
            &response_result,
            &options.electronic,
            &integral_options,
            options.compute_stress,
        )?;
        // `electronic_pulay_gradient_stress` contributes one CN-H0 response
        // block through the substituted density.  Density responses are
        // spin-summed closed-shell derivatives, so the response CN-H0 Pulay
        // term carries the same factor of two as the non-Gamma response path.
        for (g, cg) in gradient.iter_mut().zip(cn_extra.gradient.iter()) {
            *g += *cg;
        }
        if options.compute_stress {
            for a in 0..3 {
                for b in 0..3 {
                    stress[a][b] += cn_extra.stress[a][b];
                }
            }
        }
    }
    Ok(DensityResponseGradientStress { gradient, stress })
}

// Perturbation-independent per-pair data for one classical Pulay AO pair.
struct PreparedResponsePair {
    mu: usize,
    nu: usize,
    a: usize,
    b: usize,
    rmu: Vec3,
    rnu: Vec3,
    overlap: f64,
    d_bra0: Vec3,
    d_ket0: Vec3,
    h_overlap_coeff: f64,
    dhpref_bra: Vec3,
    dhpref_ket: Vec3,
    scalar_shift: f64,
    aes_bra: Vec3,
    aes_ket: Vec3,
    diagonal_self: bool,
}

// Perturbation-independent per-pair CN-H0 coupling factor.
struct PreparedResponseCnPair {
    mu: usize,
    nu: usize,
    a: usize,
    b: usize,
    coeff_base_dhi: f64,
    coeff_base_dhj: f64,
    diagonal: bool,
}

/// Precomputed, geometry-only context for the Gamma fixed-density-response Pulay
/// gradient used by the relaxed (CPHF) Hessian and TD-GFN2 gradients.
///
/// The relaxed Hessian evaluates [`electronic_density_response_gradient_stress`]
/// for each of the `3N` perturbation response densities. The AO integral
/// derivatives, H0 prefactor derivatives, scalar/AES projection potentials and the
/// CN-H0 coupling factors all depend only on the frozen geometry and ground-state
/// density, so recomputing them per column made the dominant integral work scale
/// as `3N * N_pair = O(N^3)`. This context evaluates that geometry work ONCE; each
/// column then contracts the response density in `O(N_pair)` cheap arithmetic via
/// [`DensityResponsePulayContext::contract`], dropping the expensive integral
/// evaluation to `O(N^2)`. The stored per-pair data is `O(N_pair)` (the same order
/// as the overlap matrix) and shared read-only across the parallel columns, so no
/// `O(N^3)` intermediate is materialized.
pub(crate) struct DensityResponsePulayContext {
    pairs: Vec<PreparedResponsePair>,
    cn_pairs: Vec<PreparedResponseCnPair>,
    cn_deriv: crate::coordination::CoordinationDerivatives,
    enable_cn: bool,
    natoms: usize,
    compute_stress: bool,
}

impl DensityResponsePulayContext {
    pub(crate) fn new(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        result: &ElectronicResult,
        options: &NativeAnalyticGradientOptions,
    ) -> Result<Self> {
        let _profile = crate::profile::scope("native_gradient.density_response.prepare");
        let basis = &result.basis;
        let natoms = system.atoms.len();

        // --- perturbation-independent scalar/AES potentials (mirror
        // electronic_density_response_gradient_stress) ---
        let cn_cutoff = native_effective_coordination_cutoff(system, &options.electronic, model);
        let mut d4_opts = default_d4_options_from_system(system);
        if options.electronic.d4_cutoff > 0.0 {
            d4_opts.cutoff = options.electronic.d4_cutoff;
        }
        if options.electronic.d4_atm_cutoff > 0.0 {
            d4_opts.atm_cutoff = options.electronic.d4_atm_cutoff;
        }
        d4_opts.cn_cutoff = if options.electronic.d4_cn_cutoff > 0.0 {
            options.electronic.d4_cn_cutoff
        } else {
            cn_cutoff
        };
        d4_opts.cn_smoothing = options.electronic.coordination_smoothing.max(0.0);
        if options.electronic.d4_smoothing >= 0.0 {
            d4_opts.cutoff_smoothing = options.electronic.d4_smoothing;
            d4_opts.atm_smoothing = options.electronic.d4_smoothing;
        }
        if options.electronic.d4_atm_smoothing >= 0.0 {
            d4_opts.atm_smoothing = options.electronic.d4_atm_smoothing;
        }
        d4_opts.atm_workers = options.electronic.d4_atm_workers;
        d4_opts.enabled = options.include_d4 && options.electronic.enable_d4;
        d4_opts.atm_enabled = options.electronic.enable_d4_atm;
        d4_opts.native_reference_enabled = true;
        if system.lattice.is_none() {
            if options.electronic.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
                d4_opts.cutoff = 0.0;
            }
            if options.electronic.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
                d4_opts.atm_cutoff = 0.0;
            }
            if options.electronic.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
                d4_opts.cn_cutoff = 0.0;
            }
        }
        let d4_scalar_shift = if d4_opts.enabled {
            if result.d4_atomic_potential.len() == system.atoms.len() {
                result.d4_atomic_potential.clone()
            } else {
                D4SelfConsistent::new(d4_opts)
                    .energy_and_potential_with_cn(
                        system,
                        &model.params,
                        &result.atomic_charges,
                        &result.coordination_numbers,
                    )?
                    .atomic_potential
            }
        } else {
            vec![0.0; system.atoms.len()]
        };
        let ao_scalar_potential = native_ao_scalar_potentials(
            system,
            model,
            &result.basis,
            &result.shell_charges,
            Some(&result.shell_scc_potential),
            &d4_scalar_shift,
            model.cutoffs.scc_short_range,
        )?;
        let aes = if options.include_aes && options.electronic.enable_aes_scf {
            let cutoff = if options.electronic.aes_cutoff > 0.0 {
                options.electronic.aes_cutoff
            } else {
                model.cutoffs.aes
            };
            if result.aes_potential.scalar.len() == system.atoms.len()
                && result.aes_potential.dipole.len() == system.atoms.len()
                && result.aes_potential.quadrupole.len() == system.atoms.len()
            {
                Some(result.aes_potential.clone())
            } else {
                Some(ewald_aes_potentials(
                    system,
                    &model.params,
                    &result.multipoles,
                    model.ewald,
                    model.pbc_electrostatics.charged_cell,
                    cutoff,
                )?)
            }
        } else {
            None
        };

        let cutoff = if options.electronic.integral_cutoff > 0.0 {
            options.electronic.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        if system.lattice.is_some() && (cutoff <= 0.0 || !cutoff.is_finite()) {
            return Err(Gfn2Error::InvalidInput(
                "native analytical gradient for periodic AO sums requires positive --integral-cutoff"
                    .to_string(),
            ));
        }
        let screening = options.electronic.integral_screening.max(0.0);
        let enable_cn = options.electronic.enable_cn_hamiltonian;

        // --- enumerate AO pair tasks (identical to the per-call path) ---
        let mut tasks = Vec::new();
        if cutoff > 0.0 && cutoff.is_finite() {
            let ao_by_atom = ao_indices_by_atom(natoms, basis)?;
            for atom in 0..natoms {
                for &mu in &ao_by_atom[atom] {
                    for &nu in &ao_by_atom[atom] {
                        tasks.push((mu, nu, ImageOffset::origin(), Vec3::zero()));
                    }
                }
            }
            for_each_directed_short_range_pair(system, cutoff, |pair| {
                for &mu in &ao_by_atom[pair.i] {
                    for &nu in &ao_by_atom[pair.j] {
                        tasks.push((mu, nu, pair.offset, pair.translation));
                    }
                }
                Ok(())
            })?;
        } else {
            for mu in 0..basis.len() {
                for nu in 0..basis.len() {
                    tasks.push((mu, nu, ImageOffset::origin(), Vec3::zero()));
                }
            }
        }

        let mut pairs = Vec::with_capacity(tasks.len());
        let mut cn_pairs = Vec::new();
        for &(mu, nu, offset, translation) in &tasks {
            let ao_mu = &basis.aos[mu];
            let ao_nu = &basis.aos[nu];
            let a = ao_mu.atom_index;
            let b = ao_nu.atom_index;
            let rmu = system.atoms[a].position;
            let rnu = system.atoms[b].position + translation;
            let within_cutoff = !(cutoff > 0.0 && (rnu - rmu).norm2() > cutoff * cutoff);
            // Classical Pulay pair.
            if within_cutoff
                && !(screening > 0.0
                    && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening)
            {
                let (moments, d_bra, d_ket) =
                    contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
                if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) >= 1.0e-18 {
                    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
                        &model.params,
                        system,
                        basis,
                        mu,
                        nu,
                        offset,
                        &result.coordination_numbers,
                    )?;
                    let scalar_shift = 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
                    let diagonal_self = mu == nu && offset == ImageOffset::origin();
                    let h_overlap_coeff = if diagonal_self { 0.0 } else { h_pref };
                    let (aes_bra, aes_ket) = if let Some(aes) = aes.as_ref() {
                        (
                            density_multipole_projection_derivative(aes, b, &d_bra),
                            density_multipole_projection_derivative(aes, b, &d_ket),
                        )
                    } else {
                        (Vec3::zero(), Vec3::zero())
                    };
                    pairs.push(PreparedResponsePair {
                        mu,
                        nu,
                        a,
                        b,
                        rmu,
                        rnu,
                        overlap: moments[0],
                        d_bra0: d_bra[0],
                        d_ket0: d_ket[0],
                        h_overlap_coeff,
                        dhpref_bra,
                        dhpref_ket,
                        scalar_shift,
                        aes_bra,
                        aes_ket,
                        diagonal_self,
                    });
                }
            }
            // CN-H0 coupling pair.
            if enable_cn {
                if mu == nu && offset == ImageOffset::origin() {
                    let dh = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
                    cn_pairs.push(PreparedResponseCnPair {
                        mu,
                        nu,
                        a,
                        b,
                        coeff_base_dhi: dh,
                        coeff_base_dhj: 0.0,
                        diagonal: true,
                    });
                } else if within_cutoff
                    && !(screening > 0.0
                        && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 0) < screening)
                {
                    let overlap = contracted_pair(ao_mu, ao_nu, rmu, rnu).0;
                    if overlap.abs() >= 1.0e-18 {
                        let si = basis.shell_of_ao(mu);
                        let sj = basis.shell_of_ao(nu);
                        let k = h0_scaling(
                            &model.params,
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
                        let coeff_base = overlap * 0.5 * k * zeta_scale * poly;
                        let dhi = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
                        let dhj = -0.1 * ao_nu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
                        cn_pairs.push(PreparedResponseCnPair {
                            mu,
                            nu,
                            a,
                            b,
                            coeff_base_dhi: coeff_base * dhi,
                            coeff_base_dhj: coeff_base * dhj,
                            diagonal: false,
                        });
                    }
                }
            }
        }

        let cn_deriv = if enable_cn {
            coordination_with_derivatives(
                system,
                CoordinationOptions {
                    cutoff: options
                        .electronic
                        .coordination_cutoff
                        .max(model.cutoffs.coordination),
                    smooth_width: options.electronic.coordination_smoothing.max(0.0),
                    steepness: 16.0,
                },
            )?
        } else {
            crate::coordination::CoordinationDerivatives {
                cn: Vec::new(),
                pairs: Vec::new(),
            }
        };

        Ok(Self {
            pairs,
            cn_pairs,
            cn_deriv,
            enable_cn,
            natoms,
            compute_stress: options.compute_stress,
        })
    }

    /// Contract a single perturbation response density (and energy-weighted
    /// response) against the precomputed integrals. Pure arithmetic, no integral
    /// evaluation. Reproduces [`electronic_density_response_gradient_stress`]
    /// exactly, including the Gamma response convention that the CN-H0 Pulay block
    /// is counted twice (the spin-summed closed-shell factor of two).
    pub(crate) fn contract(
        &self,
        density: &Matrix,
        energy_weighted: &Matrix,
    ) -> DensityResponseGradientStress {
        let mut grad = vec![Vec3::zero(); self.natoms];
        let mut sigma = [[0.0_f64; 3]; 3];
        for pp in &self.pairs {
            let p = density[(pp.mu, pp.nu)];
            let w = energy_weighted[(pp.mu, pp.nu)];
            let prefactor_derivative_scale = if pp.diagonal_self {
                0.0
            } else {
                p * pp.overlap
            };
            let overlap_derivative_coeff = p * (pp.h_overlap_coeff - pp.scalar_shift) - w;
            let d_bra_e = pp.d_bra0 * overlap_derivative_coeff
                + pp.dhpref_bra * prefactor_derivative_scale
                - pp.aes_bra * p;
            let d_ket_e = pp.d_ket0 * overlap_derivative_coeff
                + pp.dhpref_ket * prefactor_derivative_scale
                - pp.aes_ket * p;
            grad[pp.a] += d_bra_e;
            grad[pp.b] += d_ket_e;
            if self.compute_stress {
                add_center_gradient_strain(&mut sigma, pp.rmu, d_bra_e);
                add_center_gradient_strain(&mut sigma, pp.rnu, d_ket_e);
            }
        }
        if self.enable_cn {
            let mut denergy_dcn = vec![0.0_f64; self.natoms];
            for cp in &self.cn_pairs {
                let p = density[(cp.mu, cp.nu)];
                denergy_dcn[cp.a] += p * cp.coeff_base_dhi;
                if !cp.diagonal {
                    denergy_dcn[cp.b] += p * cp.coeff_base_dhj;
                }
            }
            // CN-H0 chain rule: dE/dR_pair = (dE/dCN_i + dE/dCN_j) * dCN_pair/dR.
            // The dE/dCN factors above are the full per-atom CN potential, so this is the
            // complete CN-geometry coupling at chain-rule weight 1 — validated by the
            // Hellmann-Feynman identity contract(P_eq) == relaxed gradient (max diff 0) and by
            // the fixed-density Hessian matching its frozen-force FD to ~1e-11. (A previous
            // factor-of-2 "fold" double-counted this and left the relaxed Hessian ~1e-4 high.)
            for pair in &self.cn_deriv.pairs {
                let r = pair.r_ij.norm();
                if r <= DIST_EPS {
                    continue;
                }
                let de_dr = (denergy_dcn[pair.i] + denergy_dcn[pair.j]) * pair.dcn_dr;
                let cn_fold = std::env::var("GFN2_DIAG_CN_FOLD_SCALE")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(1.0);
                let g_j = pair.r_ij * (cn_fold * de_dr / r);
                if pair.i != pair.j {
                    grad[pair.i] -= g_j;
                    grad[pair.j] += g_j;
                }
                if self.compute_stress {
                    add_pair_strain(&mut sigma, pair.r_ij, g_j);
                }
            }
        }
        DensityResponseGradientStress {
            gradient: grad,
            stress: sigma,
        }
    }
}

pub fn native_analytic_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut options: NativeAnalyticGradientOptions,
) -> Result<NativeAnalyticGradientResult> {
    let _profile_total = crate::profile::scope("native_gradient.total");
    crate::electronic::apply_fourth_order_coefficient(&options.electronic);
    // EEQ-BC D4 charge source (non-PBC): the dispersion uses SCF-independent
    // charges, so the D4 geometric force is evaluated at q_eeqbc and the explicit
    // charge response dq/dR is added at the end (the SCF carries no D4 coupling).
    let eeqbc_d4_charges: Option<Vec<f64>> = if options.include_d4
        && options.electronic.enable_d4
        && options.electronic.d4_charge_source == crate::dispersion::D4ChargeSource::EeqBc
    {
        if system.lattice.is_some() {
            return Err(crate::error::Gfn2Error::InvalidInput(
                "EEQ-BC D4 charge source is implemented for non-periodic systems only".to_string(),
            ));
        }
        Some(crate::eeqbc::eeqbc_charges(system, options.electronic.charge)?.q)
    } else {
        None
    };
    if let Some(mesh) = options.electronic.kpoint_grid {
        if mesh != [1, 1, 1] {
            return native_kpoint_analytic_gradient(system, model, options);
        }
    }
    options.electronic.kpoint_grid = None;
    options.electronic.enable_d4 &= options.include_d4;
    options.electronic.enable_d4_atm &= options.include_d4;
    options.electronic.enable_aes_scf &= options.include_aes;
    options.electronic.allow_native_d4_reference = true;
    // Analytical SCF gradients assume that the variational SCC variables are at a
    // stationary point.  FD validation keeps this cap at 1e-10.  Geometry
    // optimization can pass a looser cap, accepting small non-stationarity in
    // exchange for much lower wall time per optimization step.
    let native_tol_cap = if options.scf_tolerance_cap.is_finite() && options.scf_tolerance_cap > 0.0
    {
        options.scf_tolerance_cap
    } else {
        1.0e-10
    };
    options.electronic.charge_tolerance = options.electronic.charge_tolerance.min(native_tol_cap);
    options.electronic.max_scf = options.electronic.max_scf.max(1);
    let result = {
        let _profile = crate::profile::scope("native_gradient.run_electronic_core");
        run_electronic_core(system, model, options.electronic.clone())?
    };

    // Keep the native-gradient D4 settings in the same policy family as the SCF
    // energy path, including CN, ATM smoothing, and cutoffs.
    let cn_cutoff = native_effective_coordination_cutoff(system, &options.electronic, model);
    let mut d4_opts = default_d4_options_from_system(system);
    if options.electronic.d4_cutoff > 0.0 {
        d4_opts.cutoff = options.electronic.d4_cutoff;
    }
    if options.electronic.d4_atm_cutoff > 0.0 {
        d4_opts.atm_cutoff = options.electronic.d4_atm_cutoff;
    }
    d4_opts.cn_cutoff = if options.electronic.d4_cn_cutoff > 0.0 {
        options.electronic.d4_cn_cutoff
    } else {
        cn_cutoff
    };
    d4_opts.cn_smoothing = options.electronic.coordination_smoothing.max(0.0);
    if options.electronic.d4_smoothing >= 0.0 {
        d4_opts.cutoff_smoothing = options.electronic.d4_smoothing;
        d4_opts.atm_smoothing = options.electronic.d4_smoothing;
    }
    if options.electronic.d4_atm_smoothing >= 0.0 {
        d4_opts.atm_smoothing = options.electronic.d4_atm_smoothing;
    }
    d4_opts.atm_workers = options.electronic.d4_atm_workers;
    d4_opts.enabled = options.include_d4 && options.electronic.enable_d4;
    d4_opts.atm_enabled = options.electronic.enable_d4_atm;
    d4_opts.native_reference_enabled = true;
    if system.lattice.is_none() {
        if options.electronic.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.cutoff = 0.0;
        }
        if options.electronic.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.atm_cutoff = 0.0;
        }
        if options.electronic.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
            d4_opts.cn_cutoff = 0.0;
        }
    }

    // Use the generic classical route for repulsion and D4 only.  Its SCC block is
    // atom-resolved and is meant for fixed-charge model diagnostics; the electronic
    // GFN2 energy path is shell-resolved IES.  Mixing the atom-resolved force with
    // shell-resolved energy was the main source of the persistent finite-difference
    // mismatch reported for water clusters.
    let mut class = {
        let _profile = crate::profile::scope("native_gradient.classical_gradients_stress");
        classical_gradients_stress(
            system,
            model,
            Some(
                eeqbc_d4_charges
                    .as_deref()
                    .unwrap_or(&result.atomic_charges),
            ),
            GradientOptions {
                include_repulsion: options.include_repulsion,
                include_scc: false,
                include_d4: d4_opts.enabled,
                d4: d4_opts,
                compute_stress: options.compute_stress,
            },
        )?
    };
    if options.include_scc {
        let shell_ies = {
            let _profile = crate::profile::scope("native_gradient.shell_resolved_ies_gradient");
            shell_resolved_ies_gradient_stress(
                system,
                model,
                &result.basis,
                &result.shell_charges,
                model.cutoffs.scc_short_range,
            )?
        };
        for (g, sg) in class.gradient.iter_mut().zip(shell_ies.gradient.iter()) {
            *g += *sg;
        }
        for (f, sf) in class.forces.iter_mut().zip(shell_ies.forces.iter()) {
            *f += *sf;
        }
        if options.compute_stress {
            for a in 0..3 {
                for b in 0..3 {
                    class.stress[a][b] += shell_ies.stress[a][b];
                }
            }
        }
        class.scc_energy = shell_ies.energy;
        class.energy += shell_ies.energy;
    }

    // EEQ-BC D4 charge source: add the explicit dispersion charge response
    // sum_i (dE_D4/dq_i)(dq_i/dR). The classical block above already evaluated the
    // D4 geometric force at q_eeqbc; the SCF carries no D4 coupling (the potential
    // was zeroed), so this charge response is added here analytically.
    if let Some(q) = &eeqbc_d4_charges {
        let _profile = crate::profile::scope("native_gradient.eeqbc_d4_charge_response");
        let pot = D4SelfConsistent::new(d4_opts)
            .energy_and_potential_with_cn(system, &model.params, q, &result.coordination_numbers)?
            .atomic_potential;
        let charge_grad =
            crate::eeqbc::eeqbc_charge_gradient(system, options.electronic.charge, &pot)?;
        for (g, e) in class.gradient.iter_mut().zip(charge_grad.iter()) {
            *g += *e;
        }
    }

    let aes = if options.include_aes && options.electronic.enable_aes_scf {
        let cutoff = if options.electronic.aes_cutoff > 0.0 {
            options.electronic.aes_cutoff
        } else {
            model.cutoffs.aes
        };
        if result.aes_potential.scalar.len() == system.atoms.len()
            && result.aes_potential.dipole.len() == system.atoms.len()
            && result.aes_potential.quadrupole.len() == system.atoms.len()
        {
            Some(result.aes_potential.clone())
        } else {
            let _profile = crate::profile::scope("native_gradient.aes_potentials");
            Some(ewald_aes_potentials(
                system,
                &model.params,
                &result.multipoles,
                model.ewald,
                model.pbc_electrostatics.charged_cell,
                cutoff,
            )?)
        }
    } else {
        None
    };

    // Reconstruct the scalar potential shifts that are multiplied by the AO
    // overlap in the final Fock matrix.  The previous native gradient used only
    // P dH0 - W dS and the AES derivative; it missed the overlap derivative of
    // -0.5*(V_mu+V_nu)S_mu,nu for IES/IXC/D4 scalar shifts.  The upstream xTB
    // Fock builder applies the same scalar shell shift before diagonalization,
    // so the Pulay term must see it as part of dF.
    let d4_scalar_shift = if d4_opts.enabled {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            let _profile = crate::profile::scope("native_gradient.d4_scalar_shift");
            D4SelfConsistent::new(d4_opts.clone())
                .energy_and_potential_with_cn(
                    system,
                    &model.params,
                    &result.atomic_charges,
                    &result.coordination_numbers,
                )?
                .atomic_potential
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let ao_scalar_potential = {
        let _profile = crate::profile::scope("native_gradient.ao_scalar_potentials");
        native_ao_scalar_potentials(
            system,
            model,
            &result.basis,
            &result.shell_charges,
            Some(&result.shell_scc_potential),
            &d4_scalar_shift,
            model.cutoffs.scc_short_range,
        )?
    };

    // The AES branch inside electronic_pulay_gradient no longer differentiates
    // the symmetrized Fock packing.  It directly differentiates the ordered
    // density-to-multipole definitions used by density_multipoles, reusing the
    // AO pair derivatives already needed for H0/Pulay.
    let electronic_pulay = {
        let _profile = crate::profile::scope("native_gradient.electronic_pulay_gradient_stress");
        electronic_pulay_gradient_stress(
            system,
            model,
            &result,
            &options.electronic,
            aes.as_ref(),
            &ao_scalar_potential,
            options.compute_stress,
        )?
    };

    let (aes_explicit_gradient, aes_explicit_stress) = if options.include_aes
        && options.electronic.enable_aes_scf
    {
        let cutoff = if options.electronic.aes_cutoff > 0.0 {
            options.electronic.aes_cutoff
        } else {
            model.cutoffs.aes
        };
        match periodic_dimensionality(system.lattice.as_ref()) {
            PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD => {
                if options.compute_stress {
                    let _profile = crate::profile::scope("native_gradient.direct_aes_explicit");
                    direct_aes_explicit_gradient_stress(
                        system,
                        &model.params,
                        &result.multipoles,
                        cutoff,
                    )?
                } else {
                    let grad = {
                        let _profile = crate::profile::scope("native_gradient.direct_aes_explicit");
                        direct_aes_explicit_gradient(
                            system,
                            &model.params,
                            &result.multipoles,
                            cutoff,
                        )?
                    };
                    (grad, [[0.0; 3]; 3])
                }
            }
            PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => {
                if options.compute_stress {
                    let _profile = crate::profile::scope("native_gradient.ewald_aes_explicit");
                    ewald_aes_explicit_gradient_stress(
                        system,
                        &model.params,
                        &result.multipoles,
                        model.ewald,
                        model.pbc_electrostatics.charged_cell,
                        cutoff,
                    )?
                } else {
                    let grad = {
                        let _profile = crate::profile::scope("native_gradient.ewald_aes_explicit");
                        ewald_aes_explicit_gradient(
                            system,
                            &model.params,
                            &result.multipoles,
                            model.ewald,
                            model.pbc_electrostatics.charged_cell,
                            cutoff,
                        )?
                    };
                    (grad, [[0.0; 3]; 3])
                }
            }
        }
    } else {
        (vec![Vec3::zero(); system.atoms.len()], [[0.0; 3]; 3])
    };
    let mut gradient = class.gradient.clone();
    for (g, e) in gradient.iter_mut().zip(electronic_pulay.gradient.iter()) {
        *g += *e;
    }
    for (g, e) in gradient.iter_mut().zip(aes_explicit_gradient.iter()) {
        *g += *e;
    }
    // Explicit fixed-density gradient of the experimental range-separated
    // exchange. Returns zeros unless the LC path produced spin-resolved data.
    let lr_exchange_gradient =
        lr_explicit_exchange_gradient(system, model, &result, &options.electronic)?;
    for (g, e) in gradient.iter_mut().zip(lr_exchange_gradient.iter()) {
        *g += *e;
    }
    let mut stress = if options.compute_stress {
        class.stress
    } else {
        [[0.0; 3]; 3]
    };
    if options.compute_stress {
        add_matrix_local(&mut stress, &electronic_pulay.stress);
        add_matrix_local(&mut stress, &aes_explicit_stress);
    }
    let forces = gradient.iter().map(|&g| -g).collect::<Vec<_>>();
    let max_gradient = gradient
        .iter()
        .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
        .fold(0.0, f64::max);
    Ok(NativeAnalyticGradientResult {
        total_energy: result.total_energy,
        electronic_result: result,
        gradient,
        forces,
        stress,
        electronic_pulay_gradient: electronic_pulay.gradient,
        classical_gradient: class.gradient,
        lr_exchange_gradient,
        max_gradient,
    })
}

/// Explicit nuclear gradient of the experimental range-separated exchange at
/// fixed density, `1/2 sum_s Tr[D^s K^s,[x]]`, assembled from the conjugate
/// matrices `dE/dS` and `dE/dGamma` contracted with the overlap and kernel
/// derivatives. The stationary `-Tr[W dS]` Pulay term is handled by the shared
/// electronic gradient using the spin-resolved `W` stored in the result, so this
/// adds only the explicit kernel/overlap dependence of the exchange energy.
/// Returns zeros unless the LC path produced active range-separation data.
fn lr_explicit_exchange_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    electronic: &ElectronicOptions,
) -> Result<Vec<Vec3>> {
    let nat = system.atoms.len();
    let lc = match result.lc.as_ref() {
        Some(lc) => lc,
        None => return Ok(vec![Vec3::zero(); nat]),
    };
    let basis = &result.basis;
    let overlap = &result.integrals.overlap;
    let n = basis.len();

    let mut total_gs = Matrix::zeros(n, n);
    let mut grad = vec![Vec3::zero(); nat];

    // --- Range-separated (MFX) exchange: kernel + overlap dependence. ---
    if let Some(rs) = electronic.range_separation.filter(|rs| rs.has_exchange()) {
        // Exchange density D^sigma held fixed: dP^sigma (Fluctuation) or P^sigma (Full).
        let use_full = matches!(
            rs.exchange_density,
            crate::range_separation::ExchangeDensity::Full
        );
        let mut d_alpha = lc.alpha_density.clone();
        let mut d_beta = lc.beta_density.clone();
        if !use_full {
            for i in 0..n {
                for j in 0..n {
                    let half_ref = 0.5 * lc.reference_density[(i, j)];
                    d_alpha[(i, j)] -= half_ref;
                    d_beta[(i, j)] -= half_ref;
                }
            }
        }
        if rs.needs_long_range() {
            let atom_gamma =
                crate::lr_exchange::build_atom_gamma_lr(system, &model.params, rs.omega)?;
            let ao_gamma = crate::lr_exchange::ao_gamma_from_atom(basis, &atom_gamma);
            let (gs_a, gg_a) =
                crate::lr_exchange::lr_exchange_conjugates(overlap, &ao_gamma, &d_alpha)?;
            let (gs_b, gg_b) =
                crate::lr_exchange::lr_exchange_conjugates(overlap, &ao_gamma, &d_beta)?;
            for i in 0..n {
                for j in 0..n {
                    total_gs[(i, j)] += rs.exx_long_range * (gs_a[(i, j)] + gs_b[(i, j)]);
                }
            }
            accumulate_lr_gamma_gradient(
                &mut grad,
                system,
                model,
                basis,
                &gg_a,
                &gg_b,
                rs.exx_long_range,
                rs.omega,
                false,
            )?;
        }
        if rs.needs_short_range() {
            let atom_gamma =
                crate::lr_exchange::build_atom_gamma_sr(system, &model.params, rs.omega)?;
            let ao_gamma = crate::lr_exchange::ao_gamma_from_atom(basis, &atom_gamma);
            let (gs_a, gg_a) =
                crate::lr_exchange::lr_exchange_conjugates(overlap, &ao_gamma, &d_alpha)?;
            let (gs_b, gg_b) =
                crate::lr_exchange::lr_exchange_conjugates(overlap, &ao_gamma, &d_beta)?;
            for i in 0..n {
                for j in 0..n {
                    total_gs[(i, j)] += rs.exx_short_range * (gs_a[(i, j)] + gs_b[(i, j)]);
                }
            }
            accumulate_lr_gamma_gradient(
                &mut grad,
                system,
                model,
                basis,
                &gg_a,
                &gg_b,
                rs.exx_short_range,
                rs.omega,
                true,
            )?;
        }
    }

    // --- Onsite Fock exchange (OFX): explicit dS/dR term from the dual
    // fluctuation dP~ = 1/2 (dP S + S dP). The onsite ERIs are R-independent, so
    // the only explicit nuclear dependence is the overlap S in dP~ and in the
    // Fock dressing; this contributes G^S_OFX = 1/2 sum_s (dP^s V^s + V^s dP^s),
    // contracted with dS/dR by the shared loop below. (Orbital relaxation is
    // already carried by the energy-weighted density W.) ---
    if electronic.one_center_d.is_active() {
        let d_only = matches!(
            electronic.one_center_d.mode,
            crate::range_separation::OneCenterDMode::DOnlyJk
        );
        let ctx = crate::one_center_d::OneCenterDContext::build(basis, 1.0, d_only)?;
        if !ctx.is_empty() {
            let mut dp_a = lc.alpha_density.clone();
            let mut dp_b = lc.beta_density.clone();
            for i in 0..n {
                for j in 0..n {
                    let half_ref = 0.5 * lc.reference_density[(i, j)];
                    dp_a[(i, j)] -= half_ref;
                    dp_b[(i, j)] -= half_ref;
                }
            }
            let (vfull_a, vfull_b, _e) = ctx.dual_potentials(&dp_a, &dp_b, overlap);
            accumulate_ofx_overlap_adjoint(&mut total_gs, &dp_a, &vfull_a);
            accumulate_ofx_overlap_adjoint(&mut total_gs, &dp_b, &vfull_b);
        }
    }

    // Overlap-derivative contraction: sum over ordered AO pairs of
    // G^S_{mu,nu} * dS_{mu,nu}/dR, accumulated onto the bra/ket atoms.
    for mu in 0..n {
        let a = basis.aos[mu].atom_index;
        let rmu = system.atoms[a].position;
        for nu in 0..n {
            let coeff = total_gs[(mu, nu)];
            if coeff.abs() < 1.0e-18 {
                continue;
            }
            let b = basis.aos[nu].atom_index;
            let rnu = system.atoms[b].position;
            let (_m, d_bra, d_ket) =
                contracted_pair_with_derivatives(&basis.aos[mu], &basis.aos[nu], rmu, rnu);
            grad[a] += d_bra[0] * coeff;
            grad[b] += d_ket[0] * coeff;
        }
    }
    Ok(grad)
}

/// Accumulate the onsite-exchange (OFX) overlap adjoint
/// `G^S += 1/2 (dP V + V dP)` for one spin channel. With symmetric `dP` and `V`
/// this is `dE_OFX/dS` at fixed density for the dual fluctuation
/// `dP~ = 1/2 (dP S + S dP)` (the chain rule of `dP -> dP~`).
fn accumulate_ofx_overlap_adjoint(total_gs: &mut Matrix, dp: &Matrix, v: &Matrix) {
    let n = total_gs.rows();
    let dv = dp.matmul(v).expect("OFX adjoint: dP*V dimension");
    let vd = v.matmul(dp).expect("OFX adjoint: V*dP dimension");
    for i in 0..n {
        for j in 0..n {
            total_gs[(i, j)] += 0.5 * (dv[(i, j)] + vd[(i, j)]);
        }
    }
}

/// Contract the kernel conjugate `G^Gamma = dE/dGamma` (summed over spin) with
/// the atom-pair radial derivatives `dgamma/dR`. The contribution to atom `a` is
/// `sum_{q != a} (Ghat_{a,q} + Ghat_{q,a}) * coeff * dgamma_{a,q}/dR * e_{a,q}`,
/// where `Ghat_{P,Q} = sum_{k in P, l in Q} G^Gamma_{k,l}`.
#[allow(clippy::too_many_arguments)]
fn accumulate_lr_gamma_gradient(
    grad: &mut [Vec3],
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    gg_alpha: &Matrix,
    gg_beta: &Matrix,
    coeff: f64,
    omega: f64,
    is_sr: bool,
) -> Result<()> {
    let nat = system.atoms.len();
    let taus = crate::lr_exchange::atom_taus(system, &model.params)?;
    let nbasis = basis.len();
    let mut ghat = vec![0.0_f64; nat * nat];
    for k in 0..nbasis {
        let p = basis.aos[k].atom_index;
        for l in 0..nbasis {
            let q = basis.aos[l].atom_index;
            ghat[p * nat + q] += gg_alpha[(k, l)] + gg_beta[(k, l)];
        }
    }
    for a in 0..nat {
        for q in 0..nat {
            if a == q {
                continue;
            }
            let rvec = system.atoms[a].position - system.atoms[q].position;
            let r = rvec.norm();
            if r <= 0.0 {
                continue;
            }
            let d_dr = if is_sr {
                crate::range_separation::gamma_sr_jet(taus[a], taus[q], r, omega).d_r
            } else {
                crate::range_separation::gamma_lr_jet(taus[a], taus[q], r, omega).d_r
            };
            let factor = (ghat[a * nat + q] + ghat[q * nat + a]) * coeff;
            grad[a] += crate::range_separation::radial_to_cartesian_grad(d_dr, rvec, r) * factor;
        }
    }
    Ok(())
}

fn native_kpoint_analytic_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut options: NativeAnalyticGradientOptions,
) -> Result<NativeAnalyticGradientResult> {
    let _profile_total = crate::profile::scope("native_gradient.kpoint.total");
    options.electronic.enable_d4 &= options.include_d4;
    options.electronic.enable_d4_atm &= options.include_d4;
    options.electronic.enable_aes_scf &= options.include_aes;
    options.electronic.allow_native_d4_reference = true;
    let native_tol_cap = if options.scf_tolerance_cap.is_finite() && options.scf_tolerance_cap > 0.0
    {
        options.scf_tolerance_cap
    } else {
        1.0e-10
    };
    options.electronic.charge_tolerance = options.electronic.charge_tolerance.min(native_tol_cap);
    options.electronic.max_scf = options.electronic.max_scf.max(1);
    let result = {
        let _profile = crate::profile::scope("native_gradient.kpoint.run_electronic_core");
        run_electronic_core(system, model, options.electronic.clone())?
    };

    let cn_cutoff = native_effective_coordination_cutoff(system, &options.electronic, model);
    let mut d4_opts = default_d4_options_from_system(system);
    if options.electronic.d4_cutoff > 0.0 {
        d4_opts.cutoff = options.electronic.d4_cutoff;
    }
    if options.electronic.d4_atm_cutoff > 0.0 {
        d4_opts.atm_cutoff = options.electronic.d4_atm_cutoff;
    }
    d4_opts.cn_cutoff = if options.electronic.d4_cn_cutoff > 0.0 {
        options.electronic.d4_cn_cutoff
    } else {
        cn_cutoff
    };
    d4_opts.cn_smoothing = options.electronic.coordination_smoothing.max(0.0);
    if options.electronic.d4_smoothing >= 0.0 {
        d4_opts.cutoff_smoothing = options.electronic.d4_smoothing;
        d4_opts.atm_smoothing = options.electronic.d4_smoothing;
    }
    if options.electronic.d4_atm_smoothing >= 0.0 {
        d4_opts.atm_smoothing = options.electronic.d4_atm_smoothing;
    }
    d4_opts.atm_workers = options.electronic.d4_atm_workers;
    d4_opts.enabled = options.include_d4 && options.electronic.enable_d4;
    d4_opts.atm_enabled = options.electronic.enable_d4_atm;
    d4_opts.native_reference_enabled = true;

    let mut class = {
        let _profile = crate::profile::scope("native_gradient.kpoint.classical_gradients_stress");
        classical_gradients_stress(
            system,
            model,
            Some(&result.atomic_charges),
            GradientOptions {
                include_repulsion: options.include_repulsion,
                include_scc: false,
                include_d4: d4_opts.enabled,
                d4: d4_opts,
                compute_stress: options.compute_stress,
            },
        )?
    };
    if options.include_scc {
        let shell_ies = {
            let _profile =
                crate::profile::scope("native_gradient.kpoint.shell_resolved_ies_gradient");
            shell_resolved_ies_gradient_stress(
                system,
                model,
                &result.basis,
                &result.shell_charges,
                model.cutoffs.scc_short_range,
            )?
        };
        for (g, sg) in class.gradient.iter_mut().zip(shell_ies.gradient.iter()) {
            *g += *sg;
        }
        for (f, sf) in class.forces.iter_mut().zip(shell_ies.forces.iter()) {
            *f += *sf;
        }
        if options.compute_stress {
            for a in 0..3 {
                for b in 0..3 {
                    class.stress[a][b] += shell_ies.stress[a][b];
                }
            }
        }
        class.scc_energy = shell_ies.energy;
        class.energy += shell_ies.energy;
    }

    let electronic_pulay = {
        let _profile = crate::profile::scope("native_gradient.kpoint.electronic_pulay");
        kpoint_electronic_pulay_gradient_stress(
            system,
            model,
            &result,
            &options.electronic,
            options.compute_stress,
        )?
    };

    let (aes_explicit_gradient, aes_explicit_stress) =
        if options.include_aes && options.electronic.enable_aes_scf {
            let cutoff = if options.electronic.aes_cutoff > 0.0 {
                options.electronic.aes_cutoff
            } else {
                model.cutoffs.aes
            };
            match periodic_dimensionality(system.lattice.as_ref()) {
                PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD => {
                    if options.compute_stress {
                        direct_aes_explicit_gradient_stress(
                            system,
                            &model.params,
                            &result.multipoles,
                            cutoff,
                        )?
                    } else {
                        let grad = direct_aes_explicit_gradient(
                            system,
                            &model.params,
                            &result.multipoles,
                            cutoff,
                        )?;
                        (grad, [[0.0; 3]; 3])
                    }
                }
                PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => {
                    if options.compute_stress {
                        ewald_aes_explicit_gradient_stress(
                            system,
                            &model.params,
                            &result.multipoles,
                            model.ewald,
                            model.pbc_electrostatics.charged_cell,
                            cutoff,
                        )?
                    } else {
                        let grad = ewald_aes_explicit_gradient(
                            system,
                            &model.params,
                            &result.multipoles,
                            model.ewald,
                            model.pbc_electrostatics.charged_cell,
                            cutoff,
                        )?;
                        (grad, [[0.0; 3]; 3])
                    }
                }
            }
        } else {
            (vec![Vec3::zero(); system.atoms.len()], [[0.0; 3]; 3])
        };

    let mut gradient = class.gradient.clone();
    for (g, e) in gradient.iter_mut().zip(electronic_pulay.gradient.iter()) {
        *g += *e;
    }
    for (g, e) in gradient.iter_mut().zip(aes_explicit_gradient.iter()) {
        *g += *e;
    }
    // Explicit fixed-density gradient of the experimental range-separated
    // exchange. Returns zeros unless the LC path produced spin-resolved data.
    let lr_exchange_gradient =
        lr_explicit_exchange_gradient(system, model, &result, &options.electronic)?;
    for (g, e) in gradient.iter_mut().zip(lr_exchange_gradient.iter()) {
        *g += *e;
    }
    let mut stress = if options.compute_stress {
        class.stress
    } else {
        [[0.0; 3]; 3]
    };
    if options.compute_stress {
        add_matrix_local(&mut stress, &electronic_pulay.stress);
        add_matrix_local(&mut stress, &aes_explicit_stress);
    }
    let forces = gradient.iter().map(|&g| -g).collect::<Vec<_>>();
    let max_gradient = gradient
        .iter()
        .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
        .fold(0.0, f64::max);
    Ok(NativeAnalyticGradientResult {
        total_energy: result.total_energy,
        electronic_result: result,
        gradient,
        forces,
        stress,
        electronic_pulay_gradient: electronic_pulay.gradient,
        classical_gradient: class.gradient,
        lr_exchange_gradient,
        max_gradient,
    })
}

fn native_effective_coordination_cutoff(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    model: &Gfn2PbcModel,
) -> f64 {
    if options.coordination_cutoff > 0.0 {
        options.coordination_cutoff
    } else if system.lattice.is_none()
        && (model.cutoffs.coordination <= 0.0 || !model.cutoffs.coordination.is_finite())
    {
        model.cutoffs.coordination
    } else {
        model.cutoffs.coordination.max(1.0)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ElectronicPulayGradientStress {
    pub(crate) gradient: Vec<Vec3>,
    pub(crate) stress: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Debug)]
struct PulayAoTask {
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    translation: Vec3,
}

thread_local! {
    // Set on a worker thread that is itself already running inside an outer
    // parallel loop (e.g. the relaxed-Hessian per-perturbation column loop), so
    // the inner Pulay gradient runs serially instead of spawning a second layer
    // of threads and oversubscribing the cores.
    static PULAY_FORCE_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Force the Pulay/overlap-derivative gradient to run single-threaded on the
/// current thread (used by callers that parallelize an outer loop themselves).
pub(crate) fn set_pulay_force_serial(value: bool) {
    PULAY_FORCE_SERIAL.with(|c| c.set(value));
}

fn pulay_worker_count(ntasks: usize) -> usize {
    if PULAY_FORCE_SERIAL.with(|c| c.get()) {
        return 1;
    }
    if ntasks < 2048 {
        return 1;
    }
    let requested = env::var("GFN2_GRAD_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            // Use the full machine parallelism (the k-point Pulay path already
            // caps at 32). The old cap of 8 left half the cores idle on >=16-core
            // machines for the dominant Pulay/overlap-derivative phase.
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(32)
        });
    requested.max(1).min(ntasks.max(1))
}

pub(crate) fn electronic_pulay_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    aes: Option<&AesPotentials>,
    ao_scalar_potential: &[f64],
    compute_stress: bool,
) -> Result<ElectronicPulayGradientStress> {
    let basis = &result.basis;
    if ao_scalar_potential.len() != basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "AO scalar potential length mismatch in native gradient".to_string(),
        ));
    }
    let mut grad = vec![Vec3::zero(); system.atoms.len()];
    let mut sigma = [[0.0_f64; 3]; 3];
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let screening = options.integral_screening.max(0.0);
    let integral_options = IntegralOptions {
        cutoff,
        screening_threshold: screening,
    };
    if system.lattice.is_some()
        && (integral_options.cutoff <= 0.0 || !integral_options.cutoff.is_finite())
    {
        return Err(Gfn2Error::InvalidInput(
            "native analytical gradient for periodic AO sums requires positive --integral-cutoff"
                .to_string(),
        ));
    }

    // Use an energy-weighted density generated from the same final Fock matrix
    // stored in the result.  The Lagrangian Pulay term -Tr[W dS] is only
    // consistent when W and F belong to the same generalized eigenproblem.
    let stationary_w = stationary_energy_weighted_density(result, options)?;

    let process_pair = |mu: usize,
                        nu: usize,
                        offset: ImageOffset,
                        translation: Vec3,
                        grad: &mut [Vec3],
                        sigma: &mut [[f64; 3]; 3]|
     -> Result<()> {
        let ao_mu = &basis.aos[mu];
        let ao_nu = &basis.aos[nu];
        let a = ao_mu.atom_index;
        let b = ao_nu.atom_index;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position + translation;
        if integral_options.cutoff > 0.0
            && (rnu - rmu).norm2() > integral_options.cutoff * integral_options.cutoff
        {
            return Ok(());
        }
        let p = result.density[(mu, nu)];
        let w = stationary_w[(mu, nu)];
        if p.abs().max(w.abs()) < 1.0e-18 {
            return Ok(());
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
            return Ok(());
        }
        let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1.0e-18 {
            return Ok(());
        }
        let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
            &model.params,
            system,
            basis,
            mu,
            nu,
            offset,
            &result.coordination_numbers,
        )?;
        let scalar_shift = 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
        // Same-AO, same-cell H0 is the diagonal self energy and is not an
        // overlap-scaled off-diagonal Wolfsberg--Helmholtz term.  Applying
        // P*h_diag*dS_mu,mu here is wrong whenever the contracted AO derivative is
        // numerically non-zero.  Scalar SCC/IXC/D4 shifts and the Pulay W term still
        // multiply dS because they are overlap operators.
        let diagonal_self = mu == nu && offset == ImageOffset::origin();
        let h_overlap_coeff = if diagonal_self { 0.0 } else { h_pref };
        let prefactor_derivative_scale = if diagonal_self { 0.0 } else { p * moments[0] };
        let overlap_derivative_coeff = p * (h_overlap_coeff - scalar_shift) - w;
        let mut d_bra_e =
            d_bra[0] * overlap_derivative_coeff + dhpref_bra * prefactor_derivative_scale;
        let mut d_ket_e =
            d_ket[0] * overlap_derivative_coeff + dhpref_ket * prefactor_derivative_scale;
        if let Some(aes) = aes {
            // Direct fixed-density derivative of the ket-centred CAMM map.
            // For the ordered AO integral (mu,nu), the ket AO `nu` selects the
            // atom whose q/mu/theta moment receives -P_{mu,nu} times the
            // integral derivative.  This is equivalent to differentiating
            // density_multipoles directly and avoids the previous reverse-pair
            // ambiguity in the symmetrized AES Fock packing.
            let aes_bra = density_multipole_projection_derivative(aes, b, &d_bra);
            let aes_ket = density_multipole_projection_derivative(aes, b, &d_ket);
            d_bra_e -= aes_bra * p;
            d_ket_e -= aes_ket * p;
        }
        grad[a] += d_bra_e;
        grad[b] += d_ket_e;
        if compute_stress {
            add_center_gradient_strain(sigma, rmu, d_bra_e);
            add_center_gradient_strain(sigma, rnu, d_ket_e);
        }
        Ok(())
    };

    let mut tasks = Vec::new();
    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    tasks.push(PulayAoTask {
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
                    tasks.push(PulayAoTask {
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
        // Non-periodic no-cutoff diagnostic path.  Periodic runs with a disabled
        // AO cutoff are rejected above because the image sum would be undefined.
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                tasks.push(PulayAoTask {
                    mu,
                    nu,
                    offset: ImageOffset::origin(),
                    translation: Vec3::zero(),
                });
            }
        }
    }
    crate::profile::event("native_gradient.pulay_ao_tasks", tasks.len());
    let workers = pulay_worker_count(tasks.len());
    if workers <= 1 {
        for task in &tasks {
            process_pair(
                task.mu,
                task.nu,
                task.offset,
                task.translation,
                &mut grad,
                &mut sigma,
            )?;
        }
    } else {
        let chunk = (tasks.len() + workers - 1) / workers;
        let mut partials = Vec::new();
        let process_pair_ref = &process_pair;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in tasks.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
                    let mut local_grad = vec![Vec3::zero(); system.atoms.len()];
                    let mut local_sigma = [[0.0_f64; 3]; 3];
                    for task in part {
                        process_pair_ref(
                            task.mu,
                            task.nu,
                            task.offset,
                            task.translation,
                            &mut local_grad,
                            &mut local_sigma,
                        )?;
                    }
                    Ok((local_grad, local_sigma))
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value),
                    Err(_) => panic!("electronic Pulay gradient worker thread panicked"),
                }
            }
        });
        for part in partials {
            let (local_grad, local_sigma) = part?;
            for (g, lg) in grad.iter_mut().zip(local_grad.iter()) {
                *g += *lg;
            }
            add_matrix_local(&mut sigma, &local_sigma);
        }
    }
    let cn_block = cn_dependent_h0_gradient_stress(
        system,
        model,
        result,
        options,
        &integral_options,
        compute_stress,
    )?;
    for (g, cng) in grad.iter_mut().zip(cn_block.gradient.iter()) {
        *g += *cng;
    }
    if compute_stress {
        add_matrix_local(&mut sigma, &stress_to_strain(system, cn_block.stress));
    }
    Ok(ElectronicPulayGradientStress {
        gradient: grad,
        stress: if compute_stress {
            virial_to_stress_local(system, sigma)
        } else {
            [[0.0; 3]; 3]
        },
    })
}

/// Projection of AES moment potentials onto derivatives of the raw ket-centred
/// AO moment integrals.  This differentiates the same ordered CAMM definitions
/// used in `density_multipoles`: q and mu are reference/minus-population
/// moments, and theta uses xTB's CAMM convention.  `AesPotentials::finish`
/// already converts the quadrupole conjugate potential back to the raw packed
/// AO-quadrupole adjoint, so no second trace projection is applied here.
fn density_multipole_projection_derivative(
    aes: &AesPotentials,
    atom: usize,
    d: &[Vec3; 10],
) -> Vec3 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d[0] * aes.scalar[atom]
        + d[1] * dip.x
        + d[2] * dip.y
        + d[3] * dip.z
        + d[4] * q.xx
        + d[5] * q.xy
        + d[6] * q.yy
        + d[7] * q.xz
        + d[8] * q.yz
        + d[9] * q.zz
}

fn stationary_energy_weighted_density(
    result: &ElectronicResult,
    options: &ElectronicOptions,
) -> Result<Matrix> {
    let n = result.basis.len();
    if result.energy_weighted_density.rows() == n && result.energy_weighted_density.cols() == n {
        return Ok(result.energy_weighted_density.clone());
    }
    final_fock_energy_weighted_density(result, options)
}

fn final_fock_energy_weighted_density(
    result: &ElectronicResult,
    options: &ElectronicOptions,
) -> Result<Matrix> {
    let eig = lowdin_solve_generalized(
        &result.fock,
        &result.integrals.overlap,
        options.eigen_tolerance,
    )?;
    let occ = spin_resolved_occupations(
        &eig.values,
        result.nelec,
        options.unpaired_electrons,
        options.multiplicity,
        options.electronic_temperature,
    )?;
    energy_weighted_density_from_coefficients_native(&eig.vectors, &occ.occupations, &eig.values)
}

fn energy_weighted_density_from_coefficients_native(
    c: &Matrix,
    occ: &[f64],
    eps: &[f64],
) -> Result<Matrix> {
    if c.cols() != occ.len() || eps.len() != occ.len() {
        return Err(Gfn2Error::InvalidInput(
            "energy-weighted density dimension mismatch in native gradient".to_string(),
        ));
    }
    let weights = occ
        .iter()
        .zip(eps.iter())
        .map(|(&f, &e)| f * e)
        .collect::<Vec<_>>();
    column_weighted_gram(c, &weights)
}

fn cn_dependent_h0_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    integral_options: &IntegralOptions,
    compute_stress: bool,
) -> Result<ElectronicPulayGradientStress> {
    let _profile = crate::profile::scope("native_gradient.cn_h0_gradient_stress");
    if !options.enable_cn_hamiltonian {
        return Ok(ElectronicPulayGradientStress {
            gradient: vec![Vec3::zero(); system.atoms.len()],
            stress: [[0.0; 3]; 3],
        });
    }
    let basis = &result.basis;
    let mut denergy_dcn = vec![0.0_f64; system.atoms.len()];
    let cutoff = integral_options.cutoff;
    let screening = integral_options.screening_threshold;
    let accumulate = |mu: usize,
                      nu: usize,
                      offset: ImageOffset,
                      translation: Vec3,
                      denergy_dcn: &mut [f64]|
     -> Result<()> {
        let ao_mu = &basis.aos[mu];
        let ao_nu = &basis.aos[nu];
        let a = ao_mu.atom_index;
        let b = ao_nu.atom_index;
        if mu == nu && offset == ImageOffset::origin() {
            let dh = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            denergy_dcn[a] += result.density[(mu, nu)] * dh;
            return Ok(());
        }
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position + translation;
        if cutoff > 0.0 && (rnu - rmu).norm2() > cutoff * cutoff {
            return Ok(());
        }
        let p_mu_nu = result.density[(mu, nu)];
        if p_mu_nu.abs() < 1.0e-18 {
            return Ok(());
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 0) < screening {
            return Ok(());
        }
        let overlap = contracted_pair(ao_mu, ao_nu, rmu, rnu).0;
        if overlap.abs() < 1.0e-18 {
            return Ok(());
        }
        let si = basis.shell_of_ao(mu);
        let sj = basis.shell_of_ao(nu);
        let k = h0_scaling(
            &model.params,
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
        let coeff = p_mu_nu * overlap * 0.5 * k * zeta_scale * poly;
        let dhi = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        let dhj = -0.1 * ao_nu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        denergy_dcn[a] += coeff * dhi;
        denergy_dcn[b] += coeff * dhj;
        Ok(())
    };
    let mut tasks = Vec::new();
    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    tasks.push(PulayAoTask {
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
                    tasks.push(PulayAoTask {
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
                tasks.push(PulayAoTask {
                    mu,
                    nu,
                    offset: ImageOffset::origin(),
                    translation: Vec3::zero(),
                });
            }
        }
    }
    let workers = pulay_worker_count(tasks.len());
    if workers <= 1 {
        for task in &tasks {
            accumulate(
                task.mu,
                task.nu,
                task.offset,
                task.translation,
                &mut denergy_dcn,
            )?;
        }
    } else {
        let chunk = (tasks.len() + workers - 1) / workers;
        let accumulate_ref = &accumulate;
        let mut partials = Vec::new();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in tasks.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<Vec<f64>> {
                    let mut local = vec![0.0_f64; system.atoms.len()];
                    for task in part {
                        accumulate_ref(
                            task.mu,
                            task.nu,
                            task.offset,
                            task.translation,
                            &mut local,
                        )?;
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value),
                    Err(_) => panic!("CN-H0 gradient worker thread panicked"),
                }
            }
        });
        for part in partials {
            let local = part?;
            for (dst, src) in denergy_dcn.iter_mut().zip(local.iter()) {
                *dst += *src;
            }
        }
    }
    let cn_deriv = coordination_with_derivatives(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
    )?;
    let mut grad = vec![Vec3::zero(); system.atoms.len()];
    let mut sigma = [[0.0_f64; 3]; 3];
    for pair in &cn_deriv.pairs {
        let r = pair.r_ij.norm();
        if r <= DIST_EPS {
            continue;
        }
        let de_dr = (denergy_dcn[pair.i] + denergy_dcn[pair.j]) * pair.dcn_dr;
        let g_j = pair.r_ij * (de_dr / r);
        if pair.i != pair.j {
            grad[pair.i] -= g_j;
            grad[pair.j] += g_j;
        }
        if compute_stress {
            add_pair_strain(&mut sigma, pair.r_ij, g_j);
        }
    }
    Ok(ElectronicPulayGradientStress {
        gradient: grad,
        stress: if compute_stress {
            virial_to_stress_local(system, sigma)
        } else {
            [[0.0; 3]; 3]
        },
    })
}

#[derive(Clone, Debug)]
pub(crate) struct ShellIesGradientStress {
    pub(crate) energy: f64,
    pub(crate) gradient: Vec<Vec3>,
    pub(crate) forces: Vec<Vec3>,
    pub(crate) stress: [[f64; 3]; 3],
}

pub(crate) fn native_ao_scalar_potentials(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
    precomputed_shell_scc: Option<&[f64]>,
    extra_atom_potential: &[f64],
    cutoff: f64,
) -> Result<Vec<f64>> {
    if extra_atom_potential.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "extra atom potential length mismatch in native gradient".to_string(),
        ));
    }
    let shell_scc = if let Some(pot) = precomputed_shell_scc {
        if pot.len() == basis.shells.len() {
            pot.to_vec()
        } else {
            shell_resolved_ies_potentials(system, model, basis, shell_charges, cutoff)?
        }
    } else {
        shell_resolved_ies_potentials(system, model, basis, shell_charges, cutoff)?
    };
    let third = third_order_shell_potentials_native(&model.params, basis, shell_charges)?;
    let mut ao = vec![0.0_f64; basis.len()];
    for (mu, bf) in basis.aos.iter().enumerate() {
        ao[mu] =
            shell_scc[bf.shell_index] + third[bf.shell_index] + extra_atom_potential[bf.atom_index];
    }
    Ok(ao)
}

fn shell_resolved_ies_potentials(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} shell charges for {} basis shells",
            shell_charges.len(),
            basis.shells.len()
        )));
    }
    let nat = system.atoms.len();
    let atom_shells = shell_indices_by_atom(basis, nat);
    let mut pot = vec![0.0_f64; basis.shells.len()];
    add_onsite_shell_ies_potentials(&model.params, basis, shell_charges, &mut pot)?;
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD | PeriodicDimensionality::TwoD { .. } => {
            let atom_charges = atom_charges_from_shells(nat, basis, shell_charges)?;
            let atom_pot = ewald_coulomb_potential(
                system,
                &atom_charges,
                model.ewald,
                model.pbc_electrostatics,
            )?;
            for (ish, shell) in basis.shells.iter().enumerate() {
                pot[ish] += atom_pot[shell.atom_index];
            }
            let subtract_r3 = matches!(
                periodic_dimensionality(system.lattice.as_ref()),
                PeriodicDimensionality::ThreeD
            ) && (model.params.required_global("alphaj")? - 2.0).abs() <= 1.0e-10;
            add_shell_short_range_ies_residual_potentials(
                system,
                &model.params,
                basis,
                shell_charges,
                &atom_shells,
                cutoff,
                subtract_r3,
                &mut pot,
            )?;
            if subtract_r3 {
                let lattice = system.lattice.as_ref().ok_or_else(|| {
                    Gfn2Error::InvalidInput(
                        "shell r^-3 IES potential requested without lattice".to_string(),
                    )
                })?;
                let positions = system
                    .atoms
                    .iter()
                    .map(|atom| atom.position)
                    .collect::<Vec<_>>();
                let geometry = r3_pair_ewald_geometry_matrix_3d(lattice, &positions, model.ewald)?;
                let self_term = r3_self_potential(model.ewald.alpha.max(1.0e-12));
                for (ish, si) in basis.shells.iter().enumerate() {
                    let ai = si.atom_index;
                    let mut value = 0.0;
                    for (jsh, sj) in basis.shells.iter().enumerate() {
                        let aj = sj.atom_index;
                        let mut kernel = geometry[ai][aj];
                        if ai == aj && ish != jsh {
                            kernel -= self_term;
                        }
                        value += shell_charges[jsh]
                            * shell_r3_coefficient_for_shells(&model.params, si, sj)?
                            * kernel;
                    }
                    pot[ish] += value;
                }
            }
        }
        _ => {
            add_shell_direct_ies_potentials(
                system,
                &model.params,
                basis,
                shell_charges,
                &atom_shells,
                cutoff,
                &mut pot,
            )?;
        }
    }
    Ok(pot)
}

fn add_onsite_shell_ies_potentials(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    pot: &mut [f64],
) -> Result<()> {
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                pot[i] += shell_charges[j] * shell_gamma_kernel(params, si, sj, 0.0)?;
            }
        }
    }
    Ok(())
}

fn add_shell_direct_ies_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    pot: &mut [f64],
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                pot[ish] += shell_charges[jsh] * shell_gamma_kernel(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })
}

fn add_shell_short_range_ies_residual_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    subtract_r3: bool,
    pot: &mut [f64],
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                let gamma = shell_gamma_kernel(params, si, sj, pair.r)?;
                let mut long = 1.0 / pair.r;
                if subtract_r3 {
                    long += shell_r3_coefficient_for_shells(params, si, sj)? / pair.r.powi(3);
                }
                pot[ish] += shell_charges[jsh] * (gamma - long);
            }
        }
        Ok(())
    })
}

fn third_order_shell_potentials_native(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "third-order shell charge length mismatch in native gradient".to_string(),
        ));
    }
    let c4 = crate::electronic::fourth_order_coefficient();
    let mut out = vec![0.0; basis.shells.len()];
    for (i, shell) in basis.shells.iter().enumerate() {
        let gamma = third_order_shell_gamma_native(params, shell.z, shell.angular)?;
        let q = shell_charges[i];
        out[i] = gamma * q * q;
        if c4 != 0.0 {
            // Experimental quartic on-site potential dE4/dq = gamma4 q^3, with
            // gamma4 = C * kappa^2 / eta (eta = gam*(1+0.1*lpar), the shell
            // hardness). Mirrors `electronic::third_order_shell_potentials` so the
            // SCF and the gradient stay consistent.
            let eta =
                params.element(shell.z)?.gam * (1.0 + 0.1 * shell.lpar_raw.unwrap_or(0.0));
            if eta.abs() > 1.0e-12 {
                let g4 = c4 * gamma * gamma / eta;
                out[i] += g4 * q * q * q;
            }
        }
    }
    Ok(out)
}

fn third_order_shell_gamma_native(
    params: &Gfn2Parameters,
    z: u8,
    l: AngularMomentum,
) -> Result<f64> {
    let atom = params.element(z)?.gam3_model();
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
    Ok(atom * scale)
}

fn gfn2_kind_native(z: u8) -> u8 {
    GFN2_KIND_NATIVE.get(z as usize).copied().unwrap_or(1)
}

const GFN2_KIND_NATIVE: [u8; 87] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
];

pub(crate) fn shell_resolved_ies_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<ShellIesGradientStress> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} shell charges for {} basis shells",
            shell_charges.len(),
            basis.shells.len()
        )));
    }
    let nat = system.atoms.len();
    let mut energy = onsite_shell_ies_energy(&model.params, basis, shell_charges)?;
    let mut forces = vec![Vec3::zero(); nat];
    let mut virial = [[0.0_f64; 3]; 3];
    let atom_shells = shell_indices_by_atom(basis, nat);

    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD | PeriodicDimensionality::TwoD { .. } => {
            let atom_charges = atom_charges_from_shells(nat, basis, shell_charges)?;
            let coul = ewald_coulomb_forces_stress(
                system,
                &atom_charges,
                model.ewald,
                model.pbc_electrostatics,
            )?;
            energy += coul.energy;
            for (f, cf) in forces.iter_mut().zip(coul.forces.iter()) {
                *f += *cf;
            }
            add_virial_matrix_local(&mut virial, &coul.virial);
            let subtract_r3 = matches!(
                periodic_dimensionality(system.lattice.as_ref()),
                PeriodicDimensionality::ThreeD
            ) && (model.params.required_global("alphaj")? - 2.0).abs() <= 1.0e-10;
            add_shell_short_range_ies_residual(
                system,
                &model.params,
                basis,
                shell_charges,
                &atom_shells,
                cutoff,
                subtract_r3,
                &mut energy,
                &mut forces,
                &mut virial,
            )?;
            if subtract_r3 {
                let lattice = system.lattice.as_ref().ok_or_else(|| {
                    Gfn2Error::InvalidInput(
                        "shell r^-3 IES derivative requested without lattice".to_string(),
                    )
                })?;
                let positions = system
                    .atoms
                    .iter()
                    .map(|atom| atom.position)
                    .collect::<Vec<_>>();
                let mut atom_coeff = vec![vec![0.0_f64; nat]; nat];
                let mut shell_diag_self = vec![0.0_f64; nat];
                for (ish, si) in basis.shells.iter().enumerate() {
                    let ai = si.atom_index;
                    let qi = shell_charges[ish];
                    for (jsh, sj) in basis.shells.iter().enumerate() {
                        let aj = sj.atom_index;
                        let value = qi
                            * shell_charges[jsh]
                            * shell_r3_coefficient_for_shells(&model.params, si, sj)?;
                        atom_coeff[ai][aj] += value;
                        if ish == jsh {
                            shell_diag_self[ai] += value;
                        }
                    }
                }
                let weights = vec![1.0_f64; nat];
                let r3 = r3_pair_ewald_forces_stress_3d_with_coeff(
                    lattice,
                    &positions,
                    &weights,
                    |i, j| Ok(atom_coeff[i][j]),
                    model.ewald,
                )?;
                energy += r3.energy;
                let self_energy_pref = -2.0 * model.ewald.alpha.max(1.0e-12).powi(3)
                    / (3.0 * std::f64::consts::PI.sqrt());
                for atom in 0..nat {
                    energy += self_energy_pref * (shell_diag_self[atom] - atom_coeff[atom][atom]);
                }
                for (f, rf) in forces.iter_mut().zip(r3.forces.iter()) {
                    *f += *rf;
                }
                add_virial_matrix_local(&mut virial, &r3.virial);
            }
        }
        _ => {
            add_shell_direct_ies(
                system,
                &model.params,
                basis,
                shell_charges,
                &atom_shells,
                cutoff,
                &mut energy,
                &mut forces,
                &mut virial,
            )?;
        }
    }

    let gradient = forces.iter().map(|&f| -f).collect::<Vec<_>>();
    let stress = virial_to_stress_local(system, virial);
    Ok(ShellIesGradientStress {
        energy,
        gradient,
        forces,
        stress,
    })
}

fn add_shell_direct_ies(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    energy: &mut f64,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<()> {
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                let qq = shell_charges[ish] * shell_charges[jsh];
                if qq.abs() <= 1.0e-30 {
                    continue;
                }
                let gamma = shell_gamma_kernel(params, si, sj, pair.r)?;
                let dgamma = shell_gamma_derivative(params, si, sj, pair.r)?;
                *energy += qq * gamma;
                let f_i = pair.dr * (qq * dgamma / pair.r);
                forces[pair.i] += f_i;
                forces[pair.j] -= f_i;
                add_virial_local(virial, pair.dr, f_i);
            }
        }
        Ok(())
    })
}

fn add_shell_short_range_ies_residual(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    subtract_r3: bool,
    energy: &mut f64,
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
) -> Result<()> {
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                let qq = shell_charges[ish] * shell_charges[jsh];
                if qq.abs() <= 1.0e-30 {
                    continue;
                }
                let gamma = shell_gamma_kernel(params, si, sj, pair.r)?;
                let dgamma = shell_gamma_derivative(params, si, sj, pair.r)?;
                let mut long = 1.0 / pair.r;
                let mut dlong = -1.0 / (pair.r * pair.r);
                if subtract_r3 {
                    let c = shell_r3_coefficient_for_shells(params, si, sj)?;
                    long += c / pair.r.powi(3);
                    dlong += -3.0 * c / pair.r.powi(4);
                }
                let residual = gamma - long;
                let dresidual = dgamma - dlong;
                *energy += qq * residual;
                let f_i = pair.dr * (qq * dresidual / pair.r);
                forces[pair.i] += f_i;
                forces[pair.j] -= f_i;
                add_virial_local(virial, pair.dr, f_i);
            }
        }
        Ok(())
    })
}

fn onsite_shell_ies_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    let mut e = 0.0;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                e += 0.5
                    * shell_charges[i]
                    * shell_charges[j]
                    * shell_gamma_kernel(params, si, sj, 0.0)?;
            }
        }
    }
    Ok(e)
}

fn shell_indices_by_atom(basis: &BasisSet, nat: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); nat];
    for (ish, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < nat {
            out[shell.atom_index].push(ish);
        }
    }
    out
}

fn atom_charges_from_shells(
    nat: usize,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    let mut atom_charges = vec![0.0; nat];
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        if shell.atom_index >= nat {
            return Err(Gfn2Error::InvalidInput(
                "basis shell atom index out of range".to_string(),
            ));
        }
        atom_charges[shell.atom_index] += q;
    }
    Ok(atom_charges)
}

fn shell_gamma_kernel(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
    r: f64,
) -> Result<f64> {
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    klopman_ohno_gamma_checked(eta_i, eta_j, r, params.required_global("alphaj")?)
}

fn shell_gamma_derivative(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
    r: f64,
) -> Result<f64> {
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let gexp = params.required_global("alphaj")?;
    if r <= DIST_EPS {
        return Ok(0.0);
    }
    let fav = 0.5 * (eta_i + eta_j);
    let a = r.powf(gexp) + fav.powf(-gexp);
    Ok(-r.powf(gexp - 1.0) * a.powf(-1.0 / gexp - 1.0))
}

fn shell_hardness(params: &Gfn2Parameters, shell: &BasisShell) -> Result<f64> {
    let angular_offset = 0.1 * shell.lpar_raw.unwrap_or(0.0);
    Ok(params.element(shell.z)?.gam * (1.0 + angular_offset))
}

fn shell_r3_coefficient_for_shells(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
) -> Result<f64> {
    let gexp = params.required_global("alphaj")?;
    if (gexp - 2.0).abs() > 1.0e-10 {
        return Ok(0.0);
    }
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    Ok(atom_r3_coefficient(eta_i, eta_j, gexp))
}

fn klopman_ohno_gamma_checked(eta_a: f64, eta_b: f64, r: f64, gexp: f64) -> Result<f64> {
    Ok(klopman_ohno_gamma(eta_a, eta_b, r, gexp))
}

fn add_virial_local(virial: &mut [[f64; 3]; 3], dr: Vec3, force: Vec3) {
    let r = dr.to_array();
    let f = force.to_array();
    for a in 0..3 {
        for b in 0..3 {
            virial[a][b] += r[a] * f[b];
        }
    }
}

fn add_virial_matrix_local(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn add_matrix_local(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn add_center_gradient_strain(sigma: &mut [[f64; 3]; 3], center: Vec3, grad: Vec3) {
    let r = center.to_array();
    let g = grad.to_array();
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] += r[a] * g[b];
        }
    }
}

fn add_pair_strain(sigma: &mut [[f64; 3]; 3], dr: Vec3, grad_j: Vec3) {
    let r = dr.to_array();
    let g = grad_j.to_array();
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] += r[a] * g[b];
        }
    }
}

fn stress_to_strain(system: &PeriodicSystem, stress: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let volume = system
        .lattice
        .as_ref()
        .map(|l| l.volume())
        .unwrap_or(1.0)
        .max(1.0e-30);
    let mut sigma = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] = stress[a][b] * volume;
        }
    }
    sigma
}

fn virial_to_stress_local(system: &PeriodicSystem, virial: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let volume = system
        .lattice
        .as_ref()
        .map(|l| l.volume())
        .unwrap_or(1.0)
        .max(1.0e-30);
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = virial[a][b] / volume;
        }
    }
    stress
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
    let hii = ao_hdiag_with_cn(&basis.aos[mu], cn)?;
    let hjj = ao_hdiag_with_cn(&basis.aos[nu], cn)?;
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

fn ao_hdiag_with_cn(ao: &AOBasisFunction, cn: &[f64]) -> Result<f64> {
    let c = cn.get(ao.atom_index).copied().unwrap_or(0.0);
    let kcn_ev = 0.1 * ao.kcn_raw.unwrap_or(0.0);
    Ok(ao.hdiag_ha - kcn_ev * c * EV_TO_HARTREE)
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
        .unwrap_or(Vec3::zero());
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
