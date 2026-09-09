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
//!
//! **EXPERIMENTAL divide-and-conquer references**: when the electronic options
//! request the DC density path (`dc_enabled`), the same contractions run with
//! the partition-assembled `P_DC`/`W_DC` stored on the result (molecular /
//! Gamma) or with the Fourier-summed per-k `P_DC(k)`/`W_DC(k)` contractions
//! (k-point meshes), which is the analytic gradient of the DC Mermin free
//! energy at fixed partition (exact in the saturated-buffer regime; see the
//! derivation notes in [`crate::dc`]).  The homogeneous-strain stress is the
//! fixed-partition virial: the same walkers accumulate the strain derivative
//! with the partition frozen, excluding only the partition-boundary strain
//! response (zero with saturated buffers).

use crate::aes::{
    direct_aes_explicit_gradient, direct_aes_explicit_gradient_stress, ewald_aes_explicit_gradient,
    ewald_aes_explicit_gradient_stress, ewald_aes_potentials, AesPotentials,
};
use crate::basis::{AOBasisFunction, BasisSet, BasisShell, EV_TO_HARTREE};
use crate::coordination::CoordinationOptions;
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
    r3_pair_ewald_forces_stress_3d_with_coeff, r3_pair_ewald_geometry_matrix_3d,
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
use std::thread;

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

/// Convert a homogeneous-strain derivative `dE/deps` into the derivative with
/// respect to the Cartesian components of the individual lattice vectors,
/// `grad[i][c] = dE/da_{i,c}`, with the atoms held at fixed FRACTIONAL
/// coordinates (the constraint the strain derivative itself carries).
///
/// # The contraction
///
/// Write `A` for the matrix whose COLUMNS are the lattice vectors, so
/// `A[c][i]` is component `c` of lattice vector `i` and a fixed fractional
/// coordinate `f` sits at `r = A f`. A displacement `dA` of the cell is the
/// strain `eps = dA A^{-1}`, so
///
/// ```text
/// dE = sum_{c,beta} S[c][beta] eps[c][beta]
///    = sum_{c,i} dA[c][i] { sum_beta S[c][beta] (A^-1)[i][beta] }
/// ```
///
/// i.e. the strain derivative contracts with the **row** of `A^{-1}` belonging
/// to the lattice vector being differentiated. [`Lattice::inverse_rows`]
/// returns exactly those rows, so the index pair is `inv_rows[i][beta]`.
///
/// Contracting with the column instead — `inv_rows[beta][i]`, what this
/// function did before v0.6.1 — is the transpose. `A^{-1}` is symmetric
/// exactly when the cell is orthorhombic, so the two agree on every
/// orthorhombic cell and disagree on every other one; that is why the defect
/// survived a test suite whose periodic fixtures are all orthorhombic. It is
/// pinned now by
/// `tests::lattice_gradient_conversion_matches_a_model_energy_finite_difference`,
/// which differences a model energy of the cell in both parametrisations.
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
                value += strain_derivative[cart][beta] * inv_rows[lattice_vector][beta];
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

    let d4_opts =
        native_gradient_d4_options(system, &options.electronic, model, options.include_d4);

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
        let d4_opts =
            native_gradient_d4_options(system, &options.electronic, model, options.include_d4);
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
                            &model.params,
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
            crate::coordination::coordination_with_derivatives_and_radii(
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

/// D4 options for the native-gradient assemblies, kept in the same policy
/// family as the SCF energy path (CN, ATM smoothing, cutoffs, all-pair
/// molecular fallback). One definition shared by the molecular/Gamma gradient,
/// the k-point gradient and both density-response preparations — these four
/// used to carry verbatim copies of this block. The no-lattice cutoff zeroing
/// is a no-op on the k-point path (a k-point mesh requires a cell), so sharing
/// it is behavior-identical there.
fn native_gradient_d4_options(
    system: &PeriodicSystem,
    electronic: &ElectronicOptions,
    model: &Gfn2PbcModel,
    include_d4: bool,
) -> crate::dispersion::D4Options {
    let cn_cutoff = native_effective_coordination_cutoff(system, electronic, model);
    let mut d4_opts = default_d4_options_from_system(system);
    if electronic.d4_cutoff > 0.0 {
        d4_opts.cutoff = electronic.d4_cutoff;
    }
    if electronic.d4_atm_cutoff > 0.0 {
        d4_opts.atm_cutoff = electronic.d4_atm_cutoff;
    }
    d4_opts.cn_cutoff = if electronic.d4_cn_cutoff > 0.0 {
        electronic.d4_cn_cutoff
    } else {
        cn_cutoff
    };
    d4_opts.cn_smoothing = electronic.coordination_smoothing.max(0.0);
    if electronic.d4_smoothing >= 0.0 {
        d4_opts.cutoff_smoothing = electronic.d4_smoothing;
        d4_opts.atm_smoothing = electronic.d4_smoothing;
    }
    if electronic.d4_atm_smoothing >= 0.0 {
        d4_opts.atm_smoothing = electronic.d4_atm_smoothing;
    }
    d4_opts.atm_workers = electronic.d4_atm_workers;
    d4_opts.enabled = include_d4 && electronic.enable_d4;
    d4_opts.atm_enabled = electronic.enable_d4_atm;
    d4_opts.native_reference_enabled = true;
    if system.lattice.is_none() {
        if electronic.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.cutoff = 0.0;
        }
        if electronic.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_opts.atm_cutoff = 0.0;
        }
        if electronic.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
            d4_opts.cn_cutoff = 0.0;
        }
    }
    d4_opts
}

pub fn native_analytic_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: NativeAnalyticGradientOptions,
) -> Result<NativeAnalyticGradientResult> {
    native_analytic_gradient_impl(system, model, options, None)
}

/// [`native_analytic_gradient`] reusing an ALREADY-CONVERGED SCC state instead
/// of re-running `run_electronic_core`. The caller asserts that `electronic`
/// was produced on this exact `system`/`model` with electronic options
/// equivalent to `options.electronic` (same physics switches) at a charge
/// tolerance at least as tight as the gradient's stationarity cap. Used by the
/// NN trainer, whose evaluation SCC already converges at gradient-grade
/// tolerance - re-running the SCC here cost seconds per gradient for zero
/// information. Molecular/Gamma references only (the k-point path manages its
/// own SCC state).
pub fn native_analytic_gradient_with_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: NativeAnalyticGradientOptions,
    electronic: ElectronicResult,
) -> Result<NativeAnalyticGradientResult> {
    if !electronic.converged {
        return Err(Gfn2Error::InvalidInput(
            "native_analytic_gradient_with_electronic requires a converged SCC state".to_string(),
        ));
    }
    if electronic.atomic_charges.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "native_analytic_gradient_with_electronic: the SCC state does not match this system"
                .to_string(),
        ));
    }
    native_analytic_gradient_impl(system, model, options, Some(electronic))
}

fn native_analytic_gradient_impl(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut options: NativeAnalyticGradientOptions,
    precomputed_electronic: Option<ElectronicResult>,
) -> Result<NativeAnalyticGradientResult> {
    let _profile_total = crate::profile::scope("native_gradient.total");
    crate::electronic::apply_fourth_order_coefficient(&options.electronic);
    // Divide-and-conquer references (molecular, Gamma-periodic, k-point) all
    // share one derivation: the subsystem eigenproblems are solved on the
    // (k-phased) folded H/S blocks, so `-Tr(W_DC dS)` already means the folded
    // image sum `sum_T dS_{mu 0, nu T}` the periodic Pulay walkers evaluate
    // (see the derivation notes in [`crate::dc`]).  A k-point mesh dispatches
    // to `native_kpoint_analytic_gradient`, whose DC branch feeds the per-k
    // `P_DC(k)`/`W_DC(k)` contractions to the standard k-point walker.  The
    // homogeneous-strain stress is the FIXED-PARTITION virial: the same
    // contractions accumulate the strain derivative with the partition (cores,
    // buffer spheres, buffer lattice images) held fixed; the excluded
    // partition-boundary strain response is a cutoff-control-style small term
    // that vanishes with saturated buffers (see [`crate::dc`]).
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
            if precomputed_electronic.is_some() {
                return Err(Gfn2Error::InvalidInput(
                    "native_analytic_gradient_with_electronic supports molecular/Gamma \
                     references only; the k-point gradient manages its own SCC state"
                        .to_string(),
                ));
            }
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
    let result = match precomputed_electronic {
        Some(result) => result,
        None => {
            let _profile = crate::profile::scope("native_gradient.run_electronic_core");
            run_electronic_core(system, model, options.electronic.clone())?
        }
    };

    // Keep the native-gradient D4 settings in the same policy family as the SCF
    // energy path, including CN, ATM smoothing, and cutoffs.
    let d4_opts =
        native_gradient_d4_options(system, &options.electronic, model, options.include_d4);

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
            PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {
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
    // Spin-polarization Mulliken-Pulay term: E_spin = 1/2 m^T W m with the
    // shell magnetizations m built from the SPIN density and the overlap, so
    // its explicit overlap chain dE_spin = sum_l V_l dm_l (V = W m) survives
    // the frozen-orbital stationarity. It was entirely missing before v0.5.0
    // (spin-polarized ground gradients were ~2e-4 off their FD).
    let mut spin_stress = [[0.0_f64; 3]; 3];
    if options.electronic.spin_polarization.enabled && result.spin_polarization_energy != 0.0 {
        let _profile = crate::profile::scope("native_gradient.spin_pulay");
        let (spin_pulay, spin_virial) = spin_polarization_pulay_gradient_stress(
            system,
            &result,
            &options.electronic.spin_polarization.parameters,
            model.cutoffs.integral,
            options.compute_stress,
        )?;
        for (g, e) in gradient.iter_mut().zip(spin_pulay.iter()) {
            *g += *e;
        }
        spin_stress = spin_virial;
    }
    let mut stress = if options.compute_stress {
        class.stress
    } else {
        [[0.0; 3]; 3]
    };
    if options.compute_stress {
        add_matrix_local(&mut stress, &electronic_pulay.stress);
        add_matrix_local(&mut stress, &aes_explicit_stress);
        add_matrix_local(&mut stress, &spin_stress);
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

    let d4_opts =
        native_gradient_d4_options(system, &options.electronic, model, options.include_d4);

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
        if options.electronic.dc_enabled {
            // Per-k DC gradient: the standard k-point Pulay/CN walker runs with
            // the Fourier-summed `P_DC(k)`/`W_DC(k)` contractions of the fixed
            // partition stored on the result. The global-Fermi-level term
            // vanishes through the k-weighted electron-count constraint
            // (`mu_F dN = 0`); see `crate::dc` and
            // `kpoint_dc_electronic_pulay_gradient_stress` for the derivation.
            crate::electronic::kpoint_dc_electronic_pulay_gradient_stress(
                system,
                model,
                &result,
                &options.electronic,
                options.compute_stress,
            )?
        } else {
            kpoint_electronic_pulay_gradient_stress(
                system,
                model,
                &result,
                &options.electronic,
                options.compute_stress,
            )?
        }
    };

    let (aes_explicit_gradient, aes_explicit_stress) =
        if options.include_aes && options.electronic.enable_aes_scf {
            let cutoff = if options.electronic.aes_cutoff > 0.0 {
                options.electronic.aes_cutoff
            } else {
                model.cutoffs.aes
            };
            match periodic_dimensionality(system.lattice.as_ref()) {
                PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {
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
    // Spin-polarization Mulliken-Pulay term (E_spin = 1/2 m^T W m): on the
    // k-point path this overlap chain is folded INSIDE the k-point Pulay
    // walker (`accumulate_kpoint_pulay_pair` adds
    // `contraction.spin_density * spin_scalar` to the per-pair overlap
    // derivative coefficient, with the per-image phase contraction of the
    // per-k spin densities), so the molecular
    // `spin_polarization_pulay_gradient_stress` walker must NOT run here:
    // it would double-count the term, and it needs the real AO spin density
    // that a multi-k reference does not carry.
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
    if ntasks < 2048 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    // Cached: both the env read and `available_parallelism` are process-wide
    // calls, and this sits on the per-gradient path of every worker.
    let requested = crate::defaults::cached_env("GFN2_GRAD_THREADS", |v| {
        v.and_then(|s| s.parse::<usize>().ok()).unwrap_or_else(|| {
            // Use the full machine parallelism (the k-point Pulay path already
            // caps at 32). The old cap of 8 left half the cores idle on >=16-core
            // machines for the dominant Pulay/overlap-derivative phase.
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(32)
        })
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
        let process_pair_ref = &process_pair;
        // rayon's persistent pool rather than `std::thread::scope`: this runs
        // once per gradient, and spawning a fresh set of OS threads that often
        // serializes concurrent callers on the OS's process-wide
        // thread-creation locks (see the measurements at the equivalent site
        // in `electronic::scc_common::precompute_ao_image_integral_pairs`).
        // Same chunking and the same in-order merge, so bit-identical.
        let partials: Vec<Result<(Vec<Vec3>, [[f64; 3]; 3])>> = {
            use rayon::prelude::*;
            tasks
                .par_chunks(chunk)
                .map(|part| -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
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
                })
                .collect()
        };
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
            &model.params,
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
        // rayon's persistent pool, same reasoning and same bit-identical
        // chunking as the electronic Pulay walker above.
        let partials: Vec<Result<Vec<f64>>> = {
            use rayon::prelude::*;
            tasks
                .par_chunks(chunk)
                .map(|part| -> Result<Vec<f64>> {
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
                })
                .collect()
        };
        for part in partials {
            let local = part?;
            for (dst, src) in denergy_dcn.iter_mut().zip(local.iter()) {
                *dst += *src;
            }
        }
    }
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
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
        PeriodicDimensionality::ThreeD
        | PeriodicDimensionality::TwoD { .. }
        | PeriodicDimensionality::OneD { .. } => {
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
                // Same-atom shell pairs sit at r = 0 and keep the r = 0
                // correction that is already in `geometry[a][a]`; see
                // `scc_common::add_shell_r3_long_range_kernel_3d`.
                for (ish, si) in basis.shells.iter().enumerate() {
                    let ai = si.atom_index;
                    let mut value = 0.0;
                    for (jsh, sj) in basis.shells.iter().enumerate() {
                        let aj = sj.atom_index;
                        value += shell_charges[jsh]
                            * shell_r3_coefficient_for_shells(&model.params, si, sj)?
                            * geometry[ai][aj];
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
        let gamma =
            third_order_shell_gamma_native(params, shell.atom_index, shell.z, shell.angular)?;
        let q = shell_charges[i];
        out[i] = gamma * q * q;
        if c4 != 0.0 {
            // Experimental quartic on-site potential dE4/dq = gamma4 q^3, with
            // gamma4 = C * kappa^2 / eta (eta = gam*(1+0.1*lpar), the shell
            // hardness). Mirrors `electronic::third_order_shell_potentials` so the
            // SCF and the gradient stay consistent.
            let eta = params.element_for_atom(shell.atom_index, shell.z)?.gam
                * (1.0 + 0.1 * shell.lpar_raw.unwrap_or(0.0));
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
        PeriodicDimensionality::ThreeD
        | PeriodicDimensionality::TwoD { .. }
        | PeriodicDimensionality::OneD { .. } => {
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
                for (ish, si) in basis.shells.iter().enumerate() {
                    let ai = si.atom_index;
                    let qi = shell_charges[ish];
                    for (jsh, sj) in basis.shells.iter().enumerate() {
                        let aj = sj.atom_index;
                        atom_coeff[ai][aj] += qi
                            * shell_charges[jsh]
                            * shell_r3_coefficient_for_shells(&model.params, si, sj)?;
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
                // The r = 0 correction that `r3_pair_ewald_*` applies to the
                // atom diagonal already covers every same-atom shell pair,
                // which is what the shell-resolved sum needs; see
                // `scc_common::add_shell_r3_long_range_kernel_3d`.
                energy += r3.energy;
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
    Ok(params.element_for_atom(shell.atom_index, shell.z)?.gam * (1.0 + angular_offset))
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

/// Explicit overlap chain of the spin-polarization energy:
/// `dE_spin/dx = sum_l V_l dm_l/dx` with `V = W m` and
/// `dm_l = sum_{mu in l, nu} P_spin_{mu,nu} dS_{mu,nu}` (the same row-shell
/// Mulliken attribution as `shell_magnetizations_from_spin_density`,
/// symmetrized over the pair). Self-image pairs cancel exactly in the
/// gradient (both centers are the same atom).
/// Explicit overlap chain of `E_spin = 1/2 m^T W m` and its VIRIAL.
///
/// `W` is a table of element/shell constants and the spin density is frozen
/// (variational), so the only geometry dependence of the spin-polarization
/// energy is the overlap inside the shell magnetizations `m_l = sum_{mu in l,
/// nu} P^spin_{mu,nu} S_{mu,nu}`. The strain derivative is therefore the
/// exact strain analogue of the force: the same per-pair contribution
/// projected onto the two centers, which is what makes the virial a
/// two-line addition to this walker rather than a separate derivation.
pub(crate) fn spin_polarization_pulay_gradient_stress(
    system: &PeriodicSystem,
    result: &crate::electronic::ElectronicResult,
    spin_params: &crate::spin::SpinPolarizationParameters,
    integral_cutoff: f64,
    compute_stress: bool,
) -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
    let basis = &result.basis;
    let n = basis.len();
    let Some(spin_density) = result.spin_density.as_ref() else {
        return Err(crate::error::Gfn2Error::InvalidInput(
            "spin Pulay gradient: the reference carries no AO spin density".to_string(),
        ));
    };
    if spin_density.rows() != n || spin_density.cols() != n {
        return Err(crate::error::Gfn2Error::InvalidInput(
            "spin Pulay gradient: spin density shape mismatch".to_string(),
        ));
    }
    let state = crate::spin::spin_polarization_state(
        basis,
        spin_params,
        &result.spin_shell_magnetizations,
    )?;
    let potentials = &state.shell_potentials;
    let mut ao_by_atom: Vec<Vec<usize>> = vec![Vec::new(); system.atoms.len()];
    for (idx, ao) in basis.aos.iter().enumerate() {
        ao_by_atom[ao.atom_index].push(idx);
    }
    let mut out = vec![Vec3::zero(); system.atoms.len()];
    let mut sigma = [[0.0_f64; 3]; 3];
    crate::pairlist::for_each_directed_short_range_pair(system, integral_cutoff, |pair| {
        if pair.i == pair.j {
            // Self-image: both centers move together; zero net force. The
            // VIRIAL is not zero for such a pair in general, but a self-image
            // overlap depends on the lattice vector alone, and that dependence
            // is carried by `rj = ri + dr` below for the i != j images; the
            // i == j case contributes `r_i (x) g + (r_i + dr) (x) (-g) =
            // -dr (x) g`, which is exactly what the `add_pair_strain` form
            // below accumulates when the two centers are the same atom.
            let ri = system.atoms[pair.i].position;
            let rj = ri + pair.dr;
            for &mu in &ao_by_atom[pair.i] {
                let v_mu = potentials[basis.aos[mu].shell_index];
                for &nu in &ao_by_atom[pair.j] {
                    let p = spin_density[(mu, nu)];
                    if p.abs() < 1.0e-18 {
                        continue;
                    }
                    let v_nu = potentials[basis.aos[nu].shell_index];
                    let weight = p * 0.5 * (v_mu + v_nu);
                    if weight.abs() < 1.0e-18 || !compute_stress {
                        continue;
                    }
                    let (_, _, d_ket) =
                        contracted_pair_with_derivatives(&basis.aos[mu], &basis.aos[nu], ri, rj);
                    add_pair_strain(&mut sigma, pair.dr, d_ket[0] * weight);
                }
            }
            return Ok(());
        }
        let ri = system.atoms[pair.i].position;
        let rj = system.atoms[pair.i].position + pair.dr;
        for &mu in &ao_by_atom[pair.i] {
            let v_mu = potentials[basis.aos[mu].shell_index];
            for &nu in &ao_by_atom[pair.j] {
                let p = spin_density[(mu, nu)];
                if p.abs() < 1.0e-18 {
                    continue;
                }
                let v_nu = potentials[basis.aos[nu].shell_index];
                let weight = p * 0.5 * (v_mu + v_nu);
                if weight.abs() < 1.0e-18 {
                    continue;
                }
                let (_, d_bra, d_ket) =
                    contracted_pair_with_derivatives(&basis.aos[mu], &basis.aos[nu], ri, rj);
                let g_bra = d_bra[0] * weight;
                let g_ket = d_ket[0] * weight;
                out[pair.i] += g_bra;
                out[pair.j] += g_ket;
                if compute_stress {
                    // The ket center sits at `ri + dr`, NOT at the ket atom's
                    // home position: the image translation is part of the
                    // strained geometry.
                    add_center_gradient_strain(&mut sigma, ri, g_bra);
                    add_center_gradient_strain(&mut sigma, rj, g_ket);
                }
            }
        }
        Ok(())
    })?;
    // The walker accumulates the VIRIAL `sum r (x) dE/dr`; the stress the
    // caller adds to is the virial per unit volume.
    Ok((out, virial_to_stress_local(system, sigma)))
}

pub(crate) fn h0_prefactor_and_derivatives(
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
    let hii = ao_hdiag_with_cn(&basis.aos[mu], cn)?;
    let hjj = ao_hdiag_with_cn(&basis.aos[nu], cn)?;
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

fn ao_hdiag_with_cn(ao: &AOBasisFunction, cn: &[f64]) -> Result<f64> {
    let c = cn.get(ao.atom_index).copied().unwrap_or(0.0);
    let kcn_ev = 0.1 * ao.kcn_raw.unwrap_or(0.0);
    Ok(ao.hdiag_ha - kcn_ev * c * EV_TO_HARTREE)
}

// Shared with every other path (carries the NN-xTB per-atom EN overlay).
use crate::electronic::h0_scaling;

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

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
        .unwrap_or(Vec3::zero());
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::model::Gfn2PbcModel;
    use crate::system::Atom;

    /// Displacement (bohr) of ONE lattice-vector component in the finite
    /// difference below. Large enough that the central difference clears the
    /// SCC noise floor (~1e-12 Eh at `charge_tolerance = 1e-12`, so ~1e-8
    /// Eh/bohr after dividing by `2h`), small enough that the `O(h^2)`
    /// truncation stays far below the 1e-6 acceptance.
    const CELL_FD_STEP: f64 = 1.0e-4;

    fn gradient_options() -> NativeAnalyticGradientOptions {
        let mut electronic = ElectronicOptions::default();
        electronic.charge_tolerance = 1.0e-12;
        electronic.final_polish_iterations = 40;
        electronic.max_scf = 400;
        NativeAnalyticGradientOptions {
            electronic,
            // Match `charge_tolerance` so the gradient's own SCC and the
            // finite difference's differentiate the same converged energy.
            scf_tolerance_cap: 1.0e-12,
            compute_stress: true,
            ..NativeAnalyticGradientOptions::default()
        }
    }

    /// Near-equilibrium water (bohr), placed away from the cell origin so that
    /// no fractional coordinate is 0 and every lattice vector moves the atoms.
    fn water_cartesian() -> Vec<(u8, Vec3)> {
        let o = Vec3::new(2.0, 2.5, 3.0);
        vec![
            (8, o),
            (1, o + Vec3::new(1.441_831_528_684_59, 0.0, 1.103_678_791_643_26)),
            (1, o + Vec3::new(-1.441_831_528_684_59, 0.0, 1.103_678_791_643_26)),
        ]
    }

    /// Rebuild the system on `cell` with the atoms held at FIXED FRACTIONAL
    /// coordinates. That constraint is what `dE/da_i` means: the derivative
    /// the strain tensor knows about moves the atoms affinely with the cell.
    fn system_on(cell: Mat3, fracs: &[(u8, Vec3)]) -> PeriodicSystem {
        let lattice = Lattice::new(cell, [true; 3]).expect("non-singular cell");
        let atoms = fracs
            .iter()
            .map(|(z, f)| Atom {
                z: *z,
                position: cell.mul_vec(*f),
            })
            .collect();
        PeriodicSystem::new(atoms, Some(lattice))
    }

    fn shifted_cell(cell: Mat3, lattice_vector: usize, cart: usize, delta: f64) -> Mat3 {
        let mut columns = [cell.col[0], cell.col[1], cell.col[2]];
        let mut a = columns[lattice_vector].to_array();
        a[cart] += delta;
        columns[lattice_vector] = Vec3::new(a[0], a[1], a[2]);
        Mat3::from_columns(columns[0], columns[1], columns[2])
    }

    /// `(I + h e_c e_beta^T) A`: the strain that
    /// [`lattice_gradient_from_strain_derivative`]'s argument differentiates,
    /// applied to the cell alone.
    fn strained_cell(cell: Mat3, c: usize, beta: usize, h: f64) -> Mat3 {
        let mut columns = [cell.col[0], cell.col[1], cell.col[2]];
        for col in columns.iter_mut() {
            let mut a = col.to_array();
            a[c] += h * a[beta];
            *col = Vec3::new(a[0], a[1], a[2]);
        }
        Mat3::from_columns(columns[0], columns[1], columns[2])
    }

    /// A smooth, rotation-invariant model energy of the CELL ALONE,
    /// `E(A) = sum_ij c_ij (a_i . a_j)` with arbitrary fixed `c_ij = c_ji`.
    ///
    /// It stands in for the real energy in the conversion test below. Being
    /// quadratic in `A`, its central difference is exact to roundoff in BOTH
    /// parametrisations (strain and lattice vector), so the only thing that
    /// test can fail on is the conversion between them.
    fn model_energy(cell: Mat3) -> f64 {
        const C: [[f64; 3]; 3] = [[1.0, 0.3, -0.2], [0.3, 0.7, 0.5], [-0.2, 0.5, 1.3]];
        let mut energy = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                energy += C[i][j] * cell.col[i].dot(cell.col[j]);
            }
        }
        energy
    }

    /// THE pin for the convention, with no SCC and no physics noise in the way.
    ///
    /// For `cell' = (I + eps) cell` the chain rule through `eps = dA A^{-1}`
    /// gives `dE/da_{i,c} = sum_beta (dE/deps)[c][beta] (A^{-1})[i][beta]`:
    /// the strain derivative contracts with the ROW of `A^{-1}` belonging to
    /// the lattice vector being differentiated. Contracting with the column is
    /// the transpose, and `A^{-1}` is symmetric exactly when the cell is
    /// orthorhombic — which is why the triclinic case below is the one that
    /// can tell them apart, and why every periodic test in this crate (all of
    /// them orthorhombic) could not.
    ///
    /// Both sides here are finite differences of the same model energy, so
    /// neither restates the formula under test.
    #[test]
    fn lattice_gradient_conversion_matches_a_model_energy_finite_difference() {
        for (label, lattice) in [
            (
                "triclinic",
                Lattice::from_lengths_angles(9.0, 10.0, 11.0, 80.0, 85.0, 95.0, [true; 3]).unwrap(),
            ),
            (
                "orthorhombic",
                Lattice::from_lengths_angles(9.0, 10.0, 11.0, 90.0, 90.0, 90.0, [true; 3]).unwrap(),
            ),
        ] {
            let cell = lattice.cell;
            let h = 1.0e-4;
            let mut strain = [[0.0_f64; 3]; 3];
            for (c, row) in strain.iter_mut().enumerate() {
                for (beta, value) in row.iter_mut().enumerate() {
                    *value = (model_energy(strained_cell(cell, c, beta, h))
                        - model_energy(strained_cell(cell, c, beta, -h)))
                        / (2.0 * h);
                }
            }
            let converted = lattice_gradient_from_strain_derivative(&lattice, strain);
            for i in 0..3 {
                for c in 0..3 {
                    let direct = (model_energy(shifted_cell(cell, i, c, h))
                        - model_energy(shifted_cell(cell, i, c, -h)))
                        / (2.0 * h);
                    assert!(
                        (converted[i][c] - direct).abs() <= 1.0e-8 * direct.abs().max(1.0),
                        "{label}: dE/da[{i}][{c}] from the strain derivative {:.9e} vs the \
                         direct finite difference {direct:.9e}",
                        converted[i][c]
                    );
                }
            }
        }
    }

    fn total_energy(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        electronic: &ElectronicOptions,
    ) -> f64 {
        let result =
            run_electronic_core(system, model, electronic.clone()).expect("SCC in the cell FD");
        assert!(
            result.converged,
            "the cell finite difference needs a converged SCC at every displaced cell"
        );
        result.total_energy
    }

    /// `lattice_gradient_from_strain_derivative` must turn `dE/deps` into
    /// `dE/da_{i,c}` — the derivative of the total energy with respect to one
    /// Cartesian component of ONE lattice vector, atoms held at fixed
    /// fractional coordinates. This differentiates the energy directly and
    /// compares.
    fn cell_gradient_matches_finite_difference(lattice: Lattice, label: &str) {
        let params = Gfn2Parameters::bundled_gfn2().expect("bundled GFN2 parameters");
        let model = Gfn2PbcModel::new(params);
        let options = gradient_options();
        let cell = lattice.cell;
        let fracs: Vec<(u8, Vec3)> = water_cartesian()
            .into_iter()
            .map(|(z, r)| (z, lattice.frac_of(r)))
            .collect();
        let system = system_on(cell, &fracs);

        let result = native_analytic_gradient(&system, &model, options.clone())
            .expect("analytic gradient with stress");
        // The finite difference below differentiates exactly the energy the
        // stress tensor belongs to; pin that before differentiating it.
        let reference = total_energy(&system, &model, &options.electronic);
        assert!(
            (result.total_energy - reference).abs() < 1.0e-9,
            "{label}: the gradient's total energy {:.12} and the SCC energy {reference:.12} differ",
            result.total_energy
        );

        // `dE/deps` is symmetric for a rotationally invariant energy, so the
        // row/column convention of `stress` cannot change what follows — and
        // an asymmetric result would mean the stress itself is wrong.
        let volume = lattice.volume();
        let mut strain = [[0.0_f64; 3]; 3];
        for (c, row) in strain.iter_mut().enumerate() {
            for (b, value) in row.iter_mut().enumerate() {
                *value = volume * result.stress[c][b];
            }
        }
        for c in 0..3 {
            for b in 0..3 {
                assert!(
                    (strain[c][b] - strain[b][c]).abs() < 1.0e-7,
                    "{label}: dE/deps is not symmetric at ({c},{b}): {:.6e} vs {:.6e}",
                    strain[c][b],
                    strain[b][c]
                );
            }
        }

        let analytic = lattice_gradient_from_strain_derivative(&lattice, strain);
        for i in 0..3 {
            for c in 0..3 {
                let plus = system_on(shifted_cell(cell, i, c, CELL_FD_STEP), &fracs);
                let minus = system_on(shifted_cell(cell, i, c, -CELL_FD_STEP), &fracs);
                let fd = (total_energy(&plus, &model, &options.electronic)
                    - total_energy(&minus, &model, &options.electronic))
                    / (2.0 * CELL_FD_STEP);
                // Measured baseline on this fixture: 5.7e-6 Eh/bohr, i.e.
                // 7e-8 Eh/bohr^3 once divided back through the cell, which is
                // the periodic analytic-stress/finite-difference residual of
                // this crate (`spin.rs` records ~1.2e-6 Eh/bohr^3 for its own
                // 9-bohr fixture and attributes it to the same machinery).
                // This test therefore pins sign, magnitude and the factor of
                // the volume end to end; the ROW-vs-COLUMN convention is
                // pinned separately, and exactly, by
                // `lattice_gradient_conversion_matches_a_model_energy_finite_difference`.
                assert!(
                    (analytic[i][c] - fd).abs() < 2.0e-5,
                    "{label}: dE/da[{i}][{c}] analytic {:.9e} vs finite difference {fd:.9e} \
                     (difference {:.3e} Eh/bohr)",
                    analytic[i][c],
                    (analytic[i][c] - fd).abs()
                );
            }
        }
    }

    /// End-to-end check on a triclinic cell with the real GFN2 energy: sign,
    /// magnitude and the factor of the volume, all the way from the analytic
    /// stress to `dE/da`. The ROW-vs-COLUMN convention is pinned exactly, and
    /// without physics noise, by
    /// [`lattice_gradient_conversion_matches_a_model_energy_finite_difference`].
    ///
    /// **The cell lengths are deliberately not round numbers.** The image
    /// counts are `ceil(cutoff / plane_height)`, so a cell whose plane height
    /// divides one of the cutoffs exactly sits on a step of that ceiling and
    /// the two sides of the finite difference then sum different numbers of
    /// images. Measured on `9, 10, 11` bohr (where `30 / 10` is exactly 3):
    /// every derivative touching the `b` axis carried a fixed ~1.5e-7 Eh jump,
    /// so its finite-difference error grew as `1 / h` — 4.2e-4 at
    /// `h = 2e-4`, 7.7e-4 at 1e-4, 1.5e-3 at 5e-5 — while every other
    /// component stayed put. The energy really is only piecewise smooth in the
    /// cell there; the fixture avoids the steps rather than pretending
    /// otherwise.
    #[test]
    fn lattice_gradient_matches_cell_finite_difference_triclinic() {
        let lattice =
            Lattice::from_lengths_angles(9.37, 10.53, 11.71, 80.0, 85.0, 95.0, [true; 3]).unwrap();
        cell_gradient_matches_finite_difference(lattice, "triclinic");
    }

    /// Control: for an orthorhombic cell `A^{-1}` is diagonal, both
    /// contractions agree, and this case says nothing about the convention.
    /// It is here so a future change cannot "fix" the triclinic test by
    /// breaking the case every other periodic test uses.
    #[test]
    fn lattice_gradient_matches_cell_finite_difference_orthorhombic() {
        let lattice =
            Lattice::from_lengths_angles(9.37, 10.53, 11.71, 90.0, 90.0, 90.0, [true; 3]).unwrap();
        cell_gradient_matches_finite_difference(lattice, "orthorhombic");
    }

    /// Diagnostic, not an acceptance test: prints the analytic strain
    /// derivative against its OWN finite difference (the `stress_check`
    /// protocol) and then the converted lattice-vector gradient against its
    /// finite difference, at three step sizes. Run with
    /// `cargo test --release --lib -- cell_derivative_diagnostic --ignored --nocapture`.
    /// Noise moves with `h`; a wrong term does not.
    #[test]
    #[ignore = "diagnostic printout, not an assertion"]
    fn cell_derivative_diagnostic() {
        let lattice =
            Lattice::from_lengths_angles(9.0, 10.0, 11.0, 90.0, 90.0, 90.0, [true; 3]).unwrap();
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let options = gradient_options();
        let cell = lattice.cell;
        let fracs: Vec<(u8, Vec3)> = water_cartesian()
            .into_iter()
            .map(|(z, r)| (z, lattice.frac_of(r)))
            .collect();
        let system = system_on(cell, &fracs);
        let result = native_analytic_gradient(&system, &model, options.clone()).unwrap();
        let volume = lattice.volume();
        let mut strain = [[0.0_f64; 3]; 3];
        for c in 0..3 {
            for b in 0..3 {
                strain[c][b] = volume * result.stress[c][b];
            }
        }
        println!("volume {volume:.6}");
        for h in [2.0e-4_f64, 1.0e-4, 5.0e-5] {
            println!("--- h = {h:.1e}");
            for c in 0..3 {
                for b in 0..3 {
                    let plus = system_on(strained_cell(cell, c, b, h), &fracs);
                    let minus = system_on(strained_cell(cell, c, b, -h), &fracs);
                    let fd = (total_energy(&plus, &model, &options.electronic)
                        - total_energy(&minus, &model, &options.electronic))
                        / (2.0 * h);
                    println!(
                        "  dE/deps[{c}][{b}] analytic {:+.9e} fd {fd:+.9e} diff {:+.3e}",
                        strain[c][b],
                        strain[c][b] - fd
                    );
                }
            }
            let analytic = lattice_gradient_from_strain_derivative(&lattice, strain);
            for i in 0..3 {
                for c in 0..3 {
                    let plus = system_on(shifted_cell(cell, i, c, h), &fracs);
                    let minus = system_on(shifted_cell(cell, i, c, -h), &fracs);
                    let fd = (total_energy(&plus, &model, &options.electronic)
                        - total_energy(&minus, &model, &options.electronic))
                        / (2.0 * h);
                    println!(
                        "  dE/da[{i}][{c}]   analytic {:+.9e} fd {fd:+.9e} diff {:+.3e}",
                        analytic[i][c],
                        analytic[i][c] - fd
                    );
                }
            }
        }
    }
}
