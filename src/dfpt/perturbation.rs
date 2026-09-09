// SPDX-License-Identifier: GPL-3.0-or-later
//! The bare perturbation at wavevector `q`: the first-order Fock and overlap
//! in the `(k+q, k)` block for every Cartesian displacement pattern
//! `u_{b,L} = e^{iq.L} e_beta`, plus the two charge-side pieces the
//! force-constant assembly needs (the metric charge response and the geometric
//! derivative of the shell potential).
//!
//! # Where `q` enters
//!
//! A real-space matrix element `M_{mu 0, nu T}` depends on the bra atom `a`
//! in cell `0` and the ket atom `b` in cell `T`. Under the phased displacement
//! of atom `c` the two centres move with DIFFERENT phases, `e^{iq.0} = 1` and
//! `e^{iq.T}`, and translational covariance turns that into
//!
//! ```text
//! dM(k+q, k)_{mu nu} = sum_T { [a = c] e^{ik.T}     d_bra M_{mu0,nuT}
//!                            + [b = c] e^{i(k+q).T} d_ket M_{mu0,nuT} }
//! ```
//!
//! - the same accumulation as the `q = 0` Bloch derivative matrices
//! (`cphf::bloch::add_bloch_derivative_center`, called once per centre) with
//! ONE phase changed on the ket call. The coordination-number chain follows the
//! same rule: the CN of the bra site is a bra-attached quantity (phase
//! `e^{ik.T}`), the ket site's CN a ket-attached one (`e^{i(k+q).T}`), and each
//! responds to the displacement of `c` through the site-resolved
//! `d CN / d u_c^(q)` of [`super::cn::CnGeometry`].
//!
//! The block is NOT hermitized: it is a `(k+q, k)` block of an operator whose
//! adjoint is the `-q` perturbation, and the ordered task list already covers
//! both `(mu, nu, T)` and `(nu, mu, -T)`.
//!
//! # The potential's geometric derivative
//!
//! `v_s = sum_t gamma_st q_t` moves with the geometry at fixed charges. Under
//! the phased displacement of atom `c`,
//!
//! ```text
//! dv_s^(c,q) = sum_{t in c} q_t Gamma'_q[s,t] - [s in c] sum_t q_t Gamma'_0[s,t]
//! ```
//!
//! with `Gamma'_q` the phased gradient kernel of [`super::kernel`]: the first
//! term moves the images of `t`'s atom with their phases, the second moves the
//! home-cell site of `s` itself (phase 1). It enters the Fock through the same
//! fold as the induced potential ([`super::response::potential_fold`]).

use crate::basis::{BasisSet, EV_TO_HARTREE};
use crate::electronic::{h0_scaling, slater_exponent_scale, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::hessian::shell_poly_factor_second;
use crate::integrals::{contracted_pair_bound, contracted_pair_with_derivatives, IntegralOptions};
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::h0_prefactor_and_derivatives;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::bands::ResponseBands;
use super::cn::CnGeometry;
use super::complex::{C64, CMat};
use super::kernel::{q_phase, IesKernelAtQ};
use super::response::{metric_shell_charges, potential_fold};

/// One ordered AO image pair `(mu at cell 0, nu at cell T)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DerivativeTask {
    pub mu: usize,
    pub nu: usize,
    pub offset: ImageOffset,
    pub translation: Vec3,
}

/// Every ordered AO image pair within `cutoff`: the home-cell on-site blocks
/// plus every directed atom/image pair (both `(i, j, T)` and `(j, i, -T)`, and
/// the self-images `(i, i, +-T)`). The same enumeration the `q = 0` Bloch CPHF
/// uses (`cphf::rhs_gamma::ao_derivative_tasks`).
pub(crate) fn derivative_tasks(
    system: &PeriodicSystem,
    basis: &BasisSet,
    cutoff: f64,
) -> Result<Vec<DerivativeTask>> {
    if !(cutoff > 0.0 && cutoff.is_finite()) {
        return Err(Gfn2Error::InvalidInput(
            "DFPT AO derivative tasks need a positive finite integral cutoff".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let mut ao_by_atom = vec![Vec::new(); nat];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but the system has {nat} atoms",
                ao.atom_index
            )));
        }
        ao_by_atom[ao.atom_index].push(idx);
    }
    let mut tasks = Vec::new();
    for atom in 0..nat {
        for &mu in &ao_by_atom[atom] {
            for &nu in &ao_by_atom[atom] {
                tasks.push(DerivativeTask {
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
                tasks.push(DerivativeTask {
                    mu,
                    nu,
                    offset: pair.offset,
                    translation: pair.translation,
                });
            }
        }
        Ok(())
    })?;
    Ok(tasks)
}

/// `d h_ii / d CN`: the KCN chain of the diagonal self energy.
#[inline]
pub(crate) fn cn_hdiag_derivative(kcn_raw: Option<f64>) -> f64 {
    -0.1 * kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE
}

/// `(d H0_{mu nu} / d CN_a, d H0_{mu nu} / d CN_b) / S_{mu nu}` for the task:
/// the prefactor `0.5 k zeta poly` times each centre's `dh/dCN`. Mirrors
/// `cphf::h0_cn_derivative_coefficients`.
pub(crate) fn cn_coefficients(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
) -> Result<(f64, f64)> {
    if mu == nu && offset.is_origin() {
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
    let zeta = slater_exponent_scale(si.slater, sj.slater);
    let poly = shell_poly_factor_second(
        params,
        system,
        si.atom_index,
        sj.atom_index,
        si.z,
        sj.z,
        si.poly_raw,
        sj.poly_raw,
        offset,
    )?
    .value;
    let prefactor = 0.5 * k * zeta * poly;
    Ok((
        prefactor * cn_hdiag_derivative(basis.aos[mu].kcn_raw),
        prefactor * cn_hdiag_derivative(basis.aos[nu].kcn_raw),
    ))
}

/// The bare perturbations of every Cartesian coordinate.
pub(crate) struct Perturbations {
    pub ndim: usize,
    /// `[coord][k-pair]`: the first-order Fock at FIXED shell potential
    /// (`dH0` with its CN chain, minus the frozen `1/2 (v_mu + v_nu) dS`).
    /// This is what the response density is contracted against.
    pub fock_fixed: Vec<Vec<CMat>>,
    /// `fock_fixed` plus the fold of the geometric potential derivative: the
    /// complete fixed-density Fock derivative that drives the response.
    pub fock: Vec<Vec<CMat>>,
    /// `[coord][k-pair]`: the first-order overlap.
    pub overlap: Vec<Vec<CMat>>,
    /// `[coord][shell]`: `dv_s^(c,q)` at fixed charges.
    pub potential_derivative: Vec<Vec<C64>>,
    /// `[coord][shell]`: the metric (fixed-density) shell-charge response.
    pub metric_charge: Vec<Vec<C64>>,
}

/// Build the bare perturbations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_perturbations(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    bands: &ResponseBands,
    cn: &CnGeometry,
    kernel: &IesKernelAtQ,
    ao_scalar_potential: &[f64],
    integral: IntegralOptions,
) -> Result<Perturbations> {
    let basis = &electronic.basis;
    let params = &model.params;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let n = basis.len();
    let nshell = basis.shells.len();
    let npairs = bands.pairs.len();
    if ao_scalar_potential.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "DFPT perturbation: AO scalar potential length mismatch".to_string(),
        ));
    }
    let g_table = cn.phased_gradient_table(kernel.q);
    let tasks = derivative_tasks(system, basis, integral.cutoff)?;
    let screening = integral.screening_threshold.max(0.0);
    let cutoff2 = integral.cutoff * integral.cutoff;
    let mut fock_fixed: Vec<Vec<CMat>> = (0..ndim)
        .map(|_| (0..npairs).map(|_| CMat::zeros(n, n)).collect())
        .collect();
    let mut overlap: Vec<Vec<CMat>> = (0..ndim)
        .map(|_| (0..npairs).map(|_| CMat::zeros(n, n)).collect())
        .collect();
    // Bloch phases per (k-pair, image offset) are recomputed per task; the
    // task count is what dominates and the trig is cheap next to the pair
    // integrals.
    for task in &tasks {
        let ao_mu = &basis.aos[task.mu];
        let ao_nu = &basis.aos[task.nu];
        let a = ao_mu.atom_index;
        let b = ao_nu.atom_index;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position + task.translation;
        if (rnu - rmu).norm2() > cutoff2 {
            continue;
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
            continue;
        }
        let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
            continue;
        }
        let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
            params,
            system,
            basis,
            task.mu,
            task.nu,
            task.offset,
            &electronic.coordination_numbers,
        )?;
        let diagonal_self = task.mu == task.nu && task.offset.is_origin();
        let scalar_shift = 0.5 * (ao_scalar_potential[task.mu] + ao_scalar_potential[task.nu]);
        let (coeff_mu, coeff_nu) =
            cn_coefficients(params, system, basis, task.mu, task.nu, task.offset)?;
        let overlap_value = moments[0];
        let ds_bra = d_bra[0].to_array();
        let ds_ket = d_ket[0].to_array();
        let dh_bra = dhpref_bra.to_array();
        let dh_ket = dhpref_ket.to_array();
        let cn_active = overlap_value.abs() > 1.0e-30 && (coeff_mu != 0.0 || coeff_nu != 0.0);
        for (kp, pair) in bands.pairs.iter().enumerate() {
            let ph_k = C64::from_angle(q_phase(pair.k.kpoint, task.offset));
            let ph_kq = C64::from_angle(q_phase(pair.kq.kpoint, task.offset));
            for axis in 0..3 {
                // Bra centre: atom `a` in the home cell, Bloch phase `e^{ik.T}`.
                let ds = ds_bra[axis];
                let dh = if diagonal_self {
                    h_pref * ds
                } else {
                    h_pref * ds + overlap_value * dh_bra[axis]
                };
                let fock = dh - scalar_shift * ds;
                if ds.abs().max(fock.abs()) > 1.0e-30 {
                    let coord = 3 * a + axis;
                    fock_fixed[coord][kp].add_at(task.mu, task.nu, ph_k.scale(fock));
                    overlap[coord][kp].add_at(task.mu, task.nu, ph_k.scale(ds));
                }
                // Ket centre: atom `b` in cell `T`, phase `e^{i(k+q).T}`.
                let ds = ds_ket[axis];
                let dh = if diagonal_self {
                    h_pref * ds
                } else {
                    h_pref * ds + overlap_value * dh_ket[axis]
                };
                let fock = dh - scalar_shift * ds;
                if ds.abs().max(fock.abs()) > 1.0e-30 {
                    let coord = 3 * b + axis;
                    fock_fixed[coord][kp].add_at(task.mu, task.nu, ph_kq.scale(fock));
                    overlap[coord][kp].add_at(task.mu, task.nu, ph_kq.scale(ds));
                }
            }
            if cn_active {
                for c in 0..nat {
                    for axis in 0..3 {
                        let g_bra = g_table[a * nat + c][axis];
                        let g_ket = g_table[b * nat + c][axis];
                        let value = ph_k
                            .mul(g_bra)
                            .scale(coeff_mu * overlap_value)
                            .add(ph_kq.mul(g_ket).scale(coeff_nu * overlap_value));
                        if value.norm() <= 1.0e-30 {
                            continue;
                        }
                        fock_fixed[3 * c + axis][kp].add_at(task.mu, task.nu, value);
                    }
                }
            }
        }
    }

    // The geometric derivative of the shell potential at fixed charges.
    let q_shell = &electronic.shell_charges;
    if q_shell.len() != nshell {
        return Err(Gfn2Error::InvalidInput(
            "DFPT perturbation: shell charge length mismatch".to_string(),
        ));
    }
    let mut potential_derivative = vec![vec![C64::zero(); nshell]; ndim];
    for c in 0..nat {
        for axis in 0..3 {
            let coord = 3 * c + axis;
            for s in 0..nshell {
                let atom_s = basis.shells[s].atom_index;
                let mut v = C64::zero();
                for t in 0..nshell {
                    let atom_t = basis.shells[t].atom_index;
                    let idx = kernel.at(s, t);
                    if atom_t == c {
                        v = v.add(kernel.grad_q[idx][axis].scale(q_shell[t]));
                    }
                    if atom_s == c {
                        v = v.sub(C64::real(kernel.grad_0[idx][axis] * q_shell[t]));
                    }
                }
                potential_derivative[coord][s] = v;
            }
        }
    }

    let mut fock = fock_fixed.clone();
    for coord in 0..ndim {
        for (kp, pair) in bands.pairs.iter().enumerate() {
            let fold = potential_fold(pair, basis, &potential_derivative[coord]);
            fock[coord][kp].add_assign(&fold)?;
        }
    }
    let metric_charge = overlap
        .iter()
        .map(|sigmas| metric_shell_charges(bands, basis, sigmas))
        .collect::<Result<Vec<_>>>()?;
    Ok(Perturbations {
        ndim,
        fock_fixed,
        fock,
        overlap,
        potential_derivative,
        metric_charge,
    })
}
