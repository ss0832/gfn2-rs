// SPDX-License-Identifier: GPL-3.0-or-later
//! Classical (fixed-charge, non-electronic-structure) Cartesian Hessian blocks:
//! nuclear repulsion, atom-resolved fixed-charge SCC electrostatics including the
//! 3D periodic Ewald/r^3-tail kernels, and the D4 dispersion dispatch.

use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{
    atom_r3_coefficient, klopman_ohno_gamma_derivatives, ChargedCellTreatment,
    ElectrostaticBoundary, Gfn2PbcModel,
};
use crate::pairlist::for_each_unique_short_range_pair;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

use super::d4::d4_hessian_analytic;
use super::{
    add_central_pair_block, add_matrix, fill_hessian_phases, screened_coulomb_derivatives,
    ClassicalHessianOptions, ClassicalHessianResult, DIST_EPS,
};

/// Fixed-charge analytic Cartesian Hessian for the local classical xTB terms.
///
/// The repulsion block supports the same finite pair/image enumeration as the
/// energy path. Non-periodic fixed-charge SCC, 3D periodic SCC, and D4 are
/// analytic; unsupported 2D SCC paths fail explicitly instead of falling back
/// to numerical differentiation.
pub fn classical_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalHessianOptions,
) -> Result<ClassicalHessianResult> {
    let _profile = crate::profile::scope("hessian.classical.total");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut energy = 0.0;
    let mut hessian = Matrix::zeros(ndim, ndim);
    let mut repulsion_energy = 0.0;
    let mut scc_energy = 0.0;
    let mut d4_energy = 0.0;

    if options.include_repulsion {
        let _profile = crate::profile::scope("hessian.classical.repulsion");
        let (e, h) = repulsion_hessian(system, model)?;
        repulsion_energy = e;
        add_matrix(&mut hessian, &h)?;
        energy += e;
    }

    if options.include_scc {
        if let Some(q) = charges {
            if q.len() != nat {
                return Err(Gfn2Error::InvalidInput(format!(
                    "got {} charges for {nat} atoms",
                    q.len()
                )));
            }
            match periodic_dimensionality(system.lattice.as_ref()) {
                PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {
                    let _profile = crate::profile::scope("hessian.classical.scc_direct");
                    let (e, h) = fixed_charge_scc_hessian(system, model, q)?;
                    scc_energy = e;
                    add_matrix(&mut hessian, &h)?;
                    energy += e;
                }
                PeriodicDimensionality::ThreeD => {
                    let (e, h) = periodic_fixed_charge_scc_hessian_3d(system, model, q)?;
                    scc_energy = e;
                    add_matrix(&mut hessian, &h)?;
                    energy += e;
                }
                PeriodicDimensionality::TwoD { .. } => {
                    return Err(Gfn2Error::InvalidInput(
                        "2D periodic fixed-charge SCC Hessian is not available without a numerical-difference fallback"
                            .to_string(),
                    ));
                }
            }
        }
    }

    if options.include_d4 {
        if let Some(q) = charges {
            let _profile = crate::profile::scope("hessian.classical.d4");
            let (e, h) = d4_hessian_analytic(system, model, q, options.d4)?;
            d4_energy = e;
            add_matrix(&mut hessian, &h)?;
            energy += e;
        }
    }

    Ok(ClassicalHessianResult {
        energy,
        hessian,
        repulsion_energy,
        scc_energy,
        d4_energy,
    })
}

pub fn repulsion_hessian(system: &PeriodicSystem, model: &Gfn2PbcModel) -> Result<(f64, Matrix)> {
    let ndim = 3 * system.atoms.len();
    let mut energy = 0.0;
    let mut hessian = Matrix::zeros(ndim, ndim);
    for_each_unique_short_range_pair(system, model.cutoffs.repulsion, |pair| {
        let za = system.atoms[pair.i].z;
        let zb = system.atoms[pair.j].z;
        let (value, d1, d2) = repulsion_pair_derivatives(model, pair.i, za, pair.j, zb, pair.r)?;
        energy += value;
        if pair.i != pair.j {
            add_central_pair_block(&mut hessian, pair.i, pair.j, pair.dr, pair.r, d1, d2);
        }
        Ok(())
    })?;
    Ok((energy, hessian))
}

pub fn fixed_charge_scc_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<(f64, Matrix)> {
    if charges.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} charges for {} atoms",
            charges.len(),
            system.atoms.len()
        )));
    }
    let ndim = 3 * system.atoms.len();
    let mut energy = onsite_scc_energy(system, model, charges)?;
    let mut hessian = Matrix::zeros(ndim, ndim);
    let gexp = model.params.required_global("alphaj")?;
    for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
        let eta_i = model
            .params
            .element_for_atom(pair.i, system.atoms[pair.i].z)?
            .gam;
        let eta_j = model
            .params
            .element_for_atom(pair.j, system.atoms[pair.j].z)?
            .gam;
        let (gamma, dgamma, d2gamma) = klopman_ohno_gamma_derivatives(eta_i, eta_j, pair.r, gexp);
        let qq = charges[pair.i] * charges[pair.j];
        energy += qq * gamma;
        if pair.i != pair.j {
            add_central_pair_block(
                &mut hessian,
                pair.i,
                pair.j,
                pair.dr,
                pair.r,
                qq * dgamma,
                qq * d2gamma,
            );
        }
        Ok(())
    })?;
    Ok((energy, hessian))
}

pub fn periodic_fixed_charge_scc_hessian_3d(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<(f64, Matrix)> {
    let _profile = crate::profile::scope("hessian.scc_3d.total");
    let nat = system.atoms.len();
    if charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} charges for {nat} atoms",
            charges.len()
        )));
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("3D periodic SCC Hessian requested without a lattice".to_string())
    })?;
    if periodic_dimensionality(system.lattice.as_ref()) != PeriodicDimensionality::ThreeD {
        return Err(Gfn2Error::InvalidInput(
            "3D periodic SCC Hessian requires a fully periodic lattice".to_string(),
        ));
    }
    let total_charge: f64 = charges.iter().sum();
    if total_charge.abs() > 1.0e-8 {
        match model.pbc_electrostatics.charged_cell {
            ChargedCellTreatment::Reject => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "3D periodic SCC Hessian needs a neutral cell unless charged-cell background is enabled; total charge = {total_charge:.8e}"
                )));
            }
            ChargedCellTreatment::UniformNeutralizingBackground => {
                if model.pbc_electrostatics.boundary == ElectrostaticBoundary::VacuumSphere {
                    return Err(Gfn2Error::InvalidInput(
                        "vacuum-sphere surface Hessian is origin-dependent for charged cells"
                            .to_string(),
                    ));
                }
            }
        }
    }
    if charges.iter().all(|&q| q.abs() <= 1.0e-30) {
        return Ok((
            onsite_scc_energy(system, model, charges)?,
            Matrix::zeros(3 * nat, 3 * nat),
        ));
    }

    let ndim = 3 * nat;
    let mut energy = onsite_scc_energy(system, model, charges)?;
    let mut hessian = Matrix::zeros(ndim, ndim);
    let alpha = model.ewald.alpha.max(1.0e-12);

    {
        let _profile = crate::profile::scope("hessian.scc_3d.coulomb_real");
        for_each_unique_short_range_pair(system, model.ewald.real_cutoff, |pair| {
            let qq = charges[pair.i] * charges[pair.j];
            let (value, d1, d2) = screened_coulomb_derivatives(pair.r, alpha);
            energy += qq * value;
            if pair.i != pair.j {
                add_central_pair_block(
                    &mut hessian,
                    pair.i,
                    pair.j,
                    pair.dr,
                    pair.r,
                    qq * d1,
                    qq * d2,
                );
            }
            Ok(())
        })?;
    }

    {
        let _profile = crate::profile::scope("hessian.scc_3d.coulomb_recip");
        let volume = lattice.volume();
        let mut phases = vec![(0.0_f64, 0.0_f64); nat];
        let pair_weights = reciprocal_pair_weights(charges, |_, _| Ok(1.0))?;
        for (_hkl, g) in lattice.reciprocal_vectors_within(model.ewald.reciprocal_cutoff, false) {
            let g2 = g.norm2();
            if g2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
            fill_hessian_phases(system, g, &mut phases);
            let mut re = 0.0;
            let mut im = 0.0;
            for (&q, &(c, s)) in charges.iter().zip(phases.iter()) {
                re += q * c;
                im += q * s;
            }
            energy += coeff * (re * re + im * im);
            add_reciprocal_weighted_cos_hessian(&mut hessian, g, coeff, &pair_weights, &phases);
        }
    }

    energy += -alpha / PI.sqrt() * charges.iter().map(|q| q * q).sum::<f64>();
    if model.pbc_electrostatics.charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
        && total_charge.abs() > 1.0e-8
    {
        energy += -PI * total_charge * total_charge / (2.0 * alpha * alpha * lattice.volume());
    }
    add_vacuum_surface_scc_hessian(system, charges, model, &mut energy, &mut hessian)?;

    let gexp = model.params.required_global("alphaj")?;
    let subtract_r3 = (gexp - 2.0).abs() <= 1.0e-10;
    {
        let _profile = crate::profile::scope("hessian.scc_3d.ko_residual");
        for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
            let eta_i = model
                .params
                .element_for_atom(pair.i, system.atoms[pair.i].z)?
                .gam;
            let eta_j = model
                .params
                .element_for_atom(pair.j, system.atoms[pair.j].z)?
                .gam;
            let coeff = if subtract_r3 {
                atom_r3_coefficient(eta_i, eta_j, gexp)
            } else {
                0.0
            };
            let (gamma, dgamma, d2gamma) =
                klopman_ohno_gamma_derivatives(eta_i, eta_j, pair.r, gexp);
            let inv_r = 1.0 / pair.r;
            let mut long = inv_r;
            let mut dlong = -inv_r * inv_r;
            let mut d2long = 2.0 * inv_r.powi(3);
            if subtract_r3 {
                long += coeff * inv_r.powi(3);
                dlong += -3.0 * coeff * inv_r.powi(4);
                d2long += 12.0 * coeff * inv_r.powi(5);
            }
            let qq = charges[pair.i] * charges[pair.j];
            energy += qq * (gamma - long);
            if pair.i != pair.j {
                add_central_pair_block(
                    &mut hessian,
                    pair.i,
                    pair.j,
                    pair.dr,
                    pair.r,
                    qq * (dgamma - dlong),
                    qq * (d2gamma - d2long),
                );
            }
            Ok(())
        })?;
    }

    if subtract_r3 {
        add_r3_tail_scc_hessian_3d(system, model, charges, gexp, &mut energy, &mut hessian)?;
    }
    Ok((energy, hessian))
}

fn add_r3_tail_scc_hessian_3d(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    gexp: f64,
    energy: &mut f64,
    hessian: &mut Matrix,
) -> Result<()> {
    let _profile = crate::profile::scope("hessian.scc_3d.r3_tail");
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("r^-3 SCC Hessian requested without lattice".to_string())
    })?;
    let alpha = model.ewald.alpha.max(1.0e-12);
    let gammas = system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| model.params.element_for_atom(i, atom.z).map(|e| e.gam))
        .collect::<Result<Vec<_>>>()?;

    {
        let _profile = crate::profile::scope("hessian.scc_3d.r3_real");
        for_each_unique_short_range_pair(system, model.ewald.real_cutoff, |pair| {
            let c = atom_r3_coefficient(gammas[pair.i], gammas[pair.j], gexp);
            let wc = charges[pair.i] * charges[pair.j] * c;
            let value = crate::ko_ewald::r3_real_kernel(pair.r, alpha);
            let d1 = crate::ko_ewald::r3_real_kernel_derivative(pair.r, alpha);
            let d2 = crate::ko_ewald::r3_real_kernel_second_derivative(pair.r, alpha);
            *energy += wc * value;
            if pair.i != pair.j {
                add_central_pair_block(hessian, pair.i, pair.j, pair.dr, pair.r, wc * d1, wc * d2);
            }
            Ok(())
        })?;
    }

    {
        let _profile = crate::profile::scope("hessian.scc_3d.r3_recip");
        let volume = lattice.volume();
        let mut phases = vec![(0.0_f64, 0.0_f64); system.atoms.len()];
        let self_sum = r3_self_sum(charges, &gammas, gexp);
        let pair_weights = reciprocal_pair_weights(charges, |i, j| {
            Ok(atom_r3_coefficient(gammas[i], gammas[j], gexp))
        })?;
        for (_hkl, g) in lattice.reciprocal_vectors_within(model.ewald.reciprocal_cutoff, false) {
            let g2 = g.norm2();
            if g2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            let pref = PI * crate::ko_ewald::expint_e1(g2 / (4.0 * alpha * alpha)) / volume;
            fill_hessian_phases(system, g, &mut phases);
            let mut structure = self_sum;
            for pair in &pair_weights {
                let (ci, si) = phases[pair.i];
                let (cj, sj) = phases[pair.j];
                structure += 2.0 * pair.weight * (ci * cj + si * sj);
            }
            *energy += pref * structure;
            add_reciprocal_weighted_cos_hessian(hessian, g, pref, &pair_weights, &phases);
        }
    }

    let mut self_sum = 0.0;
    for (i, &q) in charges.iter().enumerate() {
        self_sum += atom_r3_coefficient(gammas[i], gammas[i], gexp) * q * q;
    }
    *energy += -2.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * self_sum;
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn add_vacuum_surface_scc_hessian(
    system: &PeriodicSystem,
    charges: &[f64],
    model: &Gfn2PbcModel,
    energy: &mut f64,
    hessian: &mut Matrix,
) -> Result<()> {
    if model.pbc_electrostatics.boundary != ElectrostaticBoundary::VacuumSphere {
        return Ok(());
    }
    let total_charge: f64 = charges.iter().sum();
    if total_charge.abs() > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(
            "vacuum-sphere surface Hessian requires neutral charges".to_string(),
        ));
    }
    let volume = system
        .lattice
        .as_ref()
        .ok_or_else(|| {
            Gfn2Error::InvalidInput("surface Hessian requested without lattice".to_string())
        })?
        .volume();
    let mut dipole = Vec3::zero();
    for (atom, &q) in system.atoms.iter().zip(charges.iter()) {
        dipole += atom.position * q;
    }
    let pref = 2.0 * PI / (3.0 * volume);
    *energy += pref * dipole.norm2();
    for (i, &qi) in charges.iter().enumerate() {
        for (j, &qj) in charges.iter().enumerate() {
            let block = 2.0 * pref * qi * qj;
            for a in 0..3 {
                hessian[(3 * i + a, 3 * j + a)] += block;
            }
        }
    }
    Ok(())
}

// pub(crate) for the module split
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReciprocalPairWeight {
    pub(crate) i: usize,
    pub(crate) j: usize,
    pub(crate) weight: f64,
}

// pub(crate) for the module split
pub(crate) fn reciprocal_pair_weights<F>(
    charges: &[f64],
    coeff: F,
) -> Result<Vec<ReciprocalPairWeight>>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    let mut out = Vec::with_capacity(charges.len().saturating_mul(charges.len()) / 2);
    for i in 0..charges.len() {
        for j in (i + 1)..charges.len() {
            let weight = charges[i] * charges[j] * coeff(i, j)?;
            if weight.abs() > 1.0e-30 {
                out.push(ReciprocalPairWeight { i, j, weight });
            }
        }
    }
    Ok(out)
}

fn r3_self_sum(charges: &[f64], gammas: &[f64], gexp: f64) -> f64 {
    charges
        .iter()
        .enumerate()
        .map(|(i, &q)| q * q * atom_r3_coefficient(gammas[i], gammas[i], gexp))
        .sum()
}

// pub(crate) for the module split
pub(crate) fn add_reciprocal_weighted_cos_hessian(
    hessian: &mut Matrix,
    g: Vec3,
    pref: f64,
    pair_weights: &[ReciprocalPairWeight],
    phases: &[(f64, f64)],
) {
    for pair in pair_weights {
        let (ci, si) = phases[pair.i];
        let (cj, sj) = phases[pair.j];
        let block_scale = -2.0 * pref * pair.weight * (ci * cj + si * sj);
        add_rank1_pair_block(hessian, pair.i, pair.j, g, block_scale);
    }
}

fn add_rank1_pair_block(hessian: &mut Matrix, i: usize, j: usize, g: Vec3, scale: f64) {
    let gv = g.to_array();
    for a in 0..3 {
        for b in 0..3 {
            let block = scale * gv[a] * gv[b];
            let ia = 3 * i + a;
            let ib = 3 * i + b;
            let ja = 3 * j + a;
            let jb = 3 * j + b;
            hessian[(ia, ib)] += block;
            hessian[(ja, jb)] += block;
            hessian[(ia, jb)] -= block;
            hessian[(ja, ib)] -= block;
        }
    }
}

fn repulsion_pair_derivatives(
    model: &Gfn2PbcModel,
    ia: usize,
    za: u8,
    ib: usize,
    zb: u8,
    r: f64,
) -> Result<(f64, f64, f64)> {
    if r <= DIST_EPS {
        return Err(Gfn2Error::InvalidInput(
            "repulsion Hessian requested for coincident atoms".to_string(),
        ));
    }
    let a = model.params.element_for_atom(ia, za)?;
    let b = model.params.element_for_atom(ib, zb)?;
    let alpha = (a.repa * b.repa).sqrt();
    let zeff = a.repb * b.repb;
    let kexp = if za <= 2 && zb <= 2 {
        model
            .params
            .required_global("kexplight")
            .or_else(|_| model.params.required_global("kexp"))?
    } else {
        model.params.required_global("kexp")?
    };
    let value = zeff * (-alpha * r.powf(kexp)).exp() / r;
    let log_d1 = -alpha * kexp * r.powf(kexp - 1.0) - 1.0 / r;
    let log_d2 = -alpha * kexp * (kexp - 1.0) * r.powf(kexp - 2.0) + 1.0 / (r * r);
    let d1 = value * log_d1;
    let d2 = value * (log_d1 * log_d1 + log_d2);
    Ok((value, d1, d2))
}

fn onsite_scc_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<f64> {
    let mut energy = 0.0;
    for (i, (atom, &q)) in system.atoms.iter().zip(charges.iter()).enumerate() {
        energy += 0.5 * model.params.element_for_atom(i, atom.z)?.gam * q * q;
    }
    Ok(energy)
}
