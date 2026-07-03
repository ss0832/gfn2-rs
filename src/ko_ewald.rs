// SPDX-License-Identifier: GPL-3.0-or-later
//! Generalized periodic Ewald helpers for GFN/xTB Klopman--Ohno electrostatics.
//!
//! The GFN2 Klopman--Ohno kernel approaches `1/r` only asymptotically.  For the
//! GFN2 exponent `alphaj = 2` the first residual term is proportional to `r^-3`.
//! A plain finite cutoff for `gamma_KO(r) - 1/r` therefore leaves a systematic
//! long-range error in 3D periodic cells.  This module separates the periodic
//! `1/r` part, the leading pair-dependent `r^-3` tail, and the remaining fast
//! decaying short-range residual.

use crate::error::{Gfn2Error, Result};
use crate::lattice::Lattice;
use crate::math::{erfc, Vec3};
use crate::model::{
    ChargedCellTreatment, ElectrostaticBoundary, EwaldOptions, PeriodicElectrostatics,
};
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::system::{Atom, PeriodicSystem};
use std::f64::consts::PI;

const DIST_EPS: f64 = 1.0e-12;
const NEUTRAL_EPS: f64 = 1.0e-8;
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicDimensionality {
    ZeroD,
    OneD,
    TwoD { nonperiodic_axis: usize },
    ThreeD,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CoulombEwaldBreakdown {
    pub real: f64,
    pub reciprocal: f64,
    pub self_energy: f64,
    pub background: f64,
    pub surface: f64,
    pub slab_correction: f64,
    pub total: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct R3EwaldBreakdown {
    pub real: f64,
    pub reciprocal: f64,
    pub self_energy: f64,
    /// Shape-dependent k=0 term.  The implementation uses the zero-average
    /// tin-foil convention and records that no explicit k=0 contribution is added.
    pub k0: f64,
    pub total: f64,
}

#[derive(Clone, Debug)]
pub struct EwaldDerivativeResult {
    pub energy: f64,
    pub forces: Vec<Vec3>,
    /// Analytical strain derivative dE/depsilon at fixed fractional coordinates.
    /// The field name is kept for API compatibility with older passes, where it
    /// stored a force-virial diagnostic.
    pub virial: [[f64; 3]; 3],
    /// Same tensor as `virial`, exposed with its physical meaning.
    pub strain_derivative: [[f64; 3]; 3],
    /// Stress-like tensor, `strain_derivative / volume`.
    pub stress: [[f64; 3]; 3],
}

pub fn periodic_dimensionality(lattice: Option<&Lattice>) -> PeriodicDimensionality {
    let Some(lat) = lattice else {
        return PeriodicDimensionality::ZeroD;
    };
    let count = lat.periodic.iter().filter(|&&p| p).count();
    match count {
        0 => PeriodicDimensionality::ZeroD,
        1 => PeriodicDimensionality::OneD,
        2 => {
            let axis = (0..3).find(|&i| !lat.periodic[i]).unwrap_or(2);
            PeriodicDimensionality::TwoD {
                nonperiodic_axis: axis,
            }
        }
        _ => PeriodicDimensionality::ThreeD,
    }
}

pub fn ewald_coulomb_energy(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<CoulombEwaldBreakdown> {
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD => ewald_coulomb_energy_3d(system, charges, ewald, pbc),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            ewald_coulomb_energy_slab_yb(system, charges, ewald, pbc, nonperiodic_axis)
        }
        _ => Err(Gfn2Error::InvalidInput(
            "Ewald Coulomb energy needs 2D or 3D periodicity".to_string(),
        )),
    }
}

pub fn ewald_coulomb_potential(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD => ewald_coulomb_potential_3d(system, charges, ewald, pbc),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            ewald_coulomb_potential_slab_yb(system, charges, ewald, pbc, nonperiodic_axis)
        }
        _ => Err(Gfn2Error::InvalidInput(
            "Ewald Coulomb potential needs 2D or 3D periodicity".to_string(),
        )),
    }
}

pub fn ewald_coulomb_energy_3d(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<CoulombEwaldBreakdown> {
    validate_charges(system, charges)?;
    if charges_are_zero(charges) {
        return Ok(CoulombEwaldBreakdown::default());
    }
    validate_3d_charge_policy(charges.iter().sum(), pbc)?;
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("Ewald requested without a lattice".to_string()))?;
    let alpha = ewald.alpha.max(1.0e-12);
    let real_cutoff = ewald.real_cutoff;
    let mut real = 0.0;

    // Symmetric real-space Ewald term: stream each atom/image pair once.  This
    // keeps the cutoff exactly unchanged while avoiding the temporary pair Vec
    // and distance sort in the most frequently called real-space Ewald path.
    for_each_unique_short_range_pair(system, real_cutoff, |pair| {
        real += charges[pair.i] * charges[pair.j] * erfc(alpha * pair.r) / pair.r;
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut reciprocal = 0.0;
    let mut phases = vec![(0.0_f64, 0.0_f64); system.atoms.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        fill_phases_for_system(system, g, &mut phases);
        let (re, im) = charge_structure_factor(charges, &phases);
        reciprocal +=
            (2.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() / g2 * (re * re + im * im);
    }

    let q2_sum: f64 = charges.iter().map(|q| q * q).sum();
    let self_energy = -alpha / PI.sqrt() * q2_sum;
    let total_charge: f64 = charges.iter().sum();
    let background = background_energy(total_charge, volume, alpha, pbc);
    let surface = spherical_surface_energy(system, charges, pbc)?;
    let total = real + reciprocal + self_energy + background + surface;
    Ok(CoulombEwaldBreakdown {
        real,
        reciprocal,
        self_energy,
        background,
        surface,
        slab_correction: 0.0,
        total,
    })
}

pub fn ewald_coulomb_potential_3d(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    validate_charges(system, charges)?;
    if charges_are_zero(charges) {
        return Ok(vec![0.0; system.atoms.len()]);
    }
    validate_3d_charge_policy(charges.iter().sum(), pbc)?;
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("Ewald potential requested without a lattice".to_string())
    })?;
    let nat = system.atoms.len();
    let mut pot = vec![0.0; nat];
    let alpha = ewald.alpha.max(1.0e-12);
    let real_cutoff = ewald.real_cutoff;

    // Directed potential term: keep the same orientation semantics as the dense
    // image loop, but stream through the cell-list backend to avoid storing all
    // directed pairs.
    for_each_directed_short_range_pair(system, real_cutoff, |pair| {
        pot[pair.i] += charges[pair.j] * erfc(alpha * pair.r) / pair.r;
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); system.atoms.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (4.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
        fill_phases_for_system(system, g, &mut phases);
        let (re, im) = charge_structure_factor(charges, &phases);
        for (i, &(c, ss)) in phases.iter().enumerate() {
            pot[i] += coeff * (re * c + im * ss);
        }
    }

    for (i, &q) in charges.iter().enumerate() {
        pot[i] -= 2.0 * alpha / PI.sqrt() * q;
    }
    let total_charge: f64 = charges.iter().sum();
    let bg = background_potential(total_charge, volume, alpha, pbc);
    if bg != 0.0 {
        for v in &mut pot {
            *v += bg;
        }
    }
    add_spherical_surface_potential(system, charges, pbc, &mut pot)?;
    Ok(pot)
}

/// Atom-site Coulomb Ewald potential matrix for 3D periodic systems.
///
/// `matrix[i][j]` is the potential at site `i` from a unit charge at site `j`,
/// excluding the uniform-background term.  The background contribution is
/// column-independent and cancels in the neutral-difference SCC kernel builder
/// that uses this helper.  Conducting and vacuum-sphere surface conventions are
/// included.
pub fn ewald_coulomb_geometry_matrix_3d(
    system: &PeriodicSystem,
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<Vec<f64>>> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("Ewald geometry matrix requested without a lattice".to_string())
    })?;
    if periodic_dimensionality(system.lattice.as_ref()) != PeriodicDimensionality::ThreeD {
        return Err(Gfn2Error::InvalidInput(
            "Ewald Coulomb geometry matrix currently requires 3D periodicity".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let alpha = ewald.alpha.max(1.0e-12);
    let mut matrix = vec![vec![0.0_f64; nat]; nat];

    for_each_directed_short_range_pair(system, ewald.real_cutoff, |pair| {
        matrix[pair.i][pair.j] += erfc(alpha * pair.r) / pair.r;
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); nat];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (4.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
        fill_phases_for_system(system, g, &mut phases);
        for i in 0..nat {
            matrix[i][i] += coeff;
            let (ci, si) = phases[i];
            for j in (i + 1)..nat {
                let (cj, sj) = phases[j];
                let value = coeff * (ci * cj + si * sj);
                matrix[i][j] += value;
                matrix[j][i] += value;
            }
        }
    }

    let self_term = -2.0 * alpha / PI.sqrt();
    for i in 0..nat {
        matrix[i][i] += self_term;
    }

    if pbc.boundary == ElectrostaticBoundary::VacuumSphere {
        let scale = 4.0 * PI / (3.0 * volume);
        for i in 0..nat {
            let ri = system.atoms[i].position;
            for j in 0..nat {
                matrix[i][j] += scale * ri.dot(system.atoms[j].position);
            }
        }
    }

    Ok(matrix)
}

/// Atom-site Coulomb Ewald potential columns for neutral charge differences.
///
/// Column `j` is the potential generated by a +1 charge at atom `j` and a -1
/// charge at `reference`. This is the quantity required by the shell-resolved
/// neutral SCC kernel and works for both 3D cells and Yeh--Berkowitz 2D slabs.
pub fn ewald_coulomb_neutral_difference_matrix(
    system: &PeriodicSystem,
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
    reference: usize,
) -> Result<Vec<Vec<f64>>> {
    let nat = system.atoms.len();
    if reference >= nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "neutral-difference Ewald reference atom {reference} out of range for {nat} atoms"
        )));
    }
    let mut matrix = vec![vec![0.0_f64; nat]; nat];
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD => {
            let atom_kernel = ewald_coulomb_geometry_matrix_3d(system, ewald, pbc)?;
            for i in 0..nat {
                for j in 0..nat {
                    matrix[i][j] = atom_kernel[i][j] - atom_kernel[i][reference];
                }
            }
        }
        PeriodicDimensionality::TwoD { .. } => {
            let mut charges = vec![0.0_f64; nat];
            for j in 0..nat {
                if j == reference {
                    continue;
                }
                charges[j] = 1.0;
                charges[reference] = -1.0;
                let pot = ewald_coulomb_potential(system, &charges, ewald, pbc)?;
                for i in 0..nat {
                    matrix[i][j] = pot[i];
                }
                charges[j] = 0.0;
                charges[reference] = 0.0;
            }
        }
        _ => {
            return Err(Gfn2Error::InvalidInput(
                "neutral-difference Ewald matrix needs 2D or 3D periodicity".to_string(),
            ));
        }
    }
    Ok(matrix)
}

pub fn ewald_coulomb_energy_slab_yb(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
    nonperiodic_axis: usize,
) -> Result<CoulombEwaldBreakdown> {
    validate_charges(system, charges)?;
    let total_charge: f64 = charges.iter().sum();
    validate_slab_charge_policy(total_charge, pbc)?;
    let full_system = fully_periodic_clone(system)?;
    let mut three_d = ewald_coulomb_energy_3d(
        &full_system,
        charges,
        ewald,
        PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: pbc.charged_cell,
        },
    )?;
    let lattice = system.lattice.as_ref().unwrap();
    let normal = slab_normal(lattice, nonperiodic_axis)?;
    let dipole = slab_compensated_normal_moment(system, charges, normal, pbc)?;
    let corr = 2.0 * PI * dipole * dipole / lattice.volume();
    three_d.slab_correction = corr;
    three_d.total += corr;
    Ok(three_d)
}

pub fn ewald_coulomb_potential_slab_yb(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
    nonperiodic_axis: usize,
) -> Result<Vec<f64>> {
    validate_charges(system, charges)?;
    let total_charge: f64 = charges.iter().sum();
    validate_slab_charge_policy(total_charge, pbc)?;
    let full_system = fully_periodic_clone(system)?;
    let mut pot = ewald_coulomb_potential_3d(
        &full_system,
        charges,
        ewald,
        PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: pbc.charged_cell,
        },
    )?;
    let lattice = system.lattice.as_ref().unwrap();
    let normal = slab_normal(lattice, nonperiodic_axis)?;
    let background_center = slab_background_center(system, normal, total_charge, pbc)?;
    let dipole = charges
        .iter()
        .zip(system.atoms.iter())
        .map(|(&q, atom)| q * normal.dot(atom.position - background_center))
        .sum::<f64>();
    let coeff = 4.0 * PI * dipole / lattice.volume();
    for (v, atom) in pot.iter_mut().zip(system.atoms.iter()) {
        *v += coeff * normal.dot(atom.position - background_center);
    }
    Ok(pot)
}

/// Analytic Cartesian force route for the scalar Coulomb Ewald part.
///
/// This is used by the native fixed-charge diagnostics and by the generalized
/// Klopman--Ohno SCC decomposition, including the native analytical-gradient path.
pub fn ewald_coulomb_forces_stress(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<EwaldDerivativeResult> {
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD => {
            ewald_coulomb_forces_stress_3d(system, charges, ewald, pbc)
        }
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            ewald_coulomb_forces_stress_slab_yb(system, charges, ewald, pbc, nonperiodic_axis)
        }
        _ => Err(Gfn2Error::InvalidInput(
            "Ewald Coulomb forces need 2D or 3D periodicity".to_string(),
        )),
    }
}

pub fn ewald_coulomb_forces_stress_3d(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<EwaldDerivativeResult> {
    validate_charges(system, charges)?;
    if charges_are_zero(charges) {
        let nat = system.atoms.len();
        return Ok(EwaldDerivativeResult {
            energy: 0.0,
            forces: vec![Vec3::zero(); nat],
            virial: [[0.0; 3]; 3],
            strain_derivative: [[0.0; 3]; 3],
            stress: [[0.0; 3]; 3],
        });
    }
    validate_3d_charge_policy(charges.iter().sum(), pbc)?;
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("Ewald derivative requested without a lattice".to_string())
    })?;
    let nat = system.atoms.len();
    let mut forces = vec![Vec3::zero(); nat];
    let mut real_virial = [[0.0_f64; 3]; 3];
    let mut energy = 0.0;
    let mut sigma = [[0.0_f64; 3]; 3];
    let alpha = ewald.alpha.max(1.0e-12);

    for_each_unique_short_range_pair(system, ewald.real_cutoff, |pair| {
        let qq = charges[pair.i] * charges[pair.j];
        let ar = alpha * pair.r;
        let erfcv = erfc(ar);
        let expv = (-(ar * ar)).exp();
        let kernel = erfcv / pair.r;
        let dkernel = -erfcv / (pair.r * pair.r) - 2.0 * alpha * expv / (PI.sqrt() * pair.r);
        energy += qq * kernel;
        let force_i = pair.dr * (qq * dkernel / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += force_i;
            forces[pair.j] -= force_i;
        }
        add_virial(&mut real_virial, pair.dr, force_i);
        Ok(())
    })?;
    // For central pair kernels this pair tensor is the homogeneous-strain
    // derivative dE/depsilon at fixed fractional coordinates.
    add_matrix(&mut sigma, &real_virial);

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); system.atoms.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let expfac = (-g2 / (4.0 * alpha * alpha)).exp();
        let coeff = (2.0 * PI / volume) * expfac / g2;
        fill_phases_for_system(system, g, &mut phases);
        let (re, im) = charge_structure_factor(charges, &phases);
        let sf2 = re * re + im * im;
        let e_g = coeff * sf2;
        energy += e_g;
        for (i, &(c, ss)) in phases.iter().enumerate() {
            let scale = 2.0 * coeff * charges[i] * (re * ss - im * c);
            forces[i] += g * scale;
        }
        // Analytical strain derivative of (2*pi/V) exp(-g^2/4a^2)|S|^2/g^2.
        // At fixed fractional coordinates the phase factors are invariant; only
        // the reciprocal vectors and volume change under homogeneous strain.
        add_coulomb_reciprocal_strain(&mut sigma, e_g, g, g2, alpha);
    }
    // The reciprocal strain helper already includes the -delta_ab volume derivative.
    // Do not subtract reciprocal_energy a second time.

    let q2_sum: f64 = charges.iter().map(|q| q * q).sum();
    energy += -alpha / PI.sqrt() * q2_sum;
    let total_charge: f64 = charges.iter().sum();
    let bg = background_energy(total_charge, volume, alpha, pbc);
    if bg != 0.0 {
        energy += bg;
        // E_bg = -A/V, hence dE_bg/depsilon_aa = -E_bg for each normal strain.
        add_isotropic_strain(&mut sigma, -bg);
    }
    let surface = spherical_surface_energy(system, charges, pbc)?;
    if surface != 0.0 {
        energy += surface;
        let mut dipole = Vec3::zero();
        for (atom, &q) in system.atoms.iter().zip(charges.iter()) {
            dipole += atom.position * q;
        }
        let pref = -4.0 * PI / (3.0 * volume);
        for (i, &q) in charges.iter().enumerate() {
            forces[i] += dipole * (pref * q);
        }
        // E_surf = 2*pi/(3V) M^2; at fixed fractional coordinates,
        // dM_b/depsilon_ab = M_a. This gives the full homogeneous-strain term.
        add_spherical_surface_strain(&mut sigma, dipole, surface);
    }
    let virial = sigma;
    let stress = sigma_to_stress(volume, sigma);
    Ok(EwaldDerivativeResult {
        energy,
        forces,
        virial,
        strain_derivative: sigma,
        stress,
    })
}

pub fn ewald_coulomb_forces_stress_slab_yb(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    pbc: PeriodicElectrostatics,
    nonperiodic_axis: usize,
) -> Result<EwaldDerivativeResult> {
    validate_charges(system, charges)?;
    let total_charge: f64 = charges.iter().sum();
    validate_slab_charge_policy(total_charge, pbc)?;
    let full_system = fully_periodic_clone(system)?;
    let mut out = ewald_coulomb_forces_stress_3d(
        &full_system,
        charges,
        ewald,
        PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: pbc.charged_cell,
        },
    )?;
    let lattice = system.lattice.as_ref().unwrap();
    let normal = slab_normal(lattice, nonperiodic_axis)?;
    let dipole = slab_compensated_normal_moment(system, charges, normal, pbc)?;
    let volume = lattice.volume();
    let corr = 2.0 * PI * dipole * dipole / volume;
    out.energy += corr;
    let pref = -4.0 * PI * dipole / volume;
    for (i, &q) in charges.iter().enumerate() {
        out.forces[i] += normal * (pref * q);
    }
    // Yeh--Berkowitz correction E=2*pi*M_n^2/V. The normal is transformed
    // contravariantly under homogeneous strain, which gives 2*n竓溶 minus the
    // volume term for this correction.
    add_slab_yb_strain(&mut out.strain_derivative, normal, corr);
    out.virial = out.strain_derivative;
    out.stress = sigma_to_stress(volume, out.strain_derivative);
    Ok(out)
}

pub fn r3_real_kernel(r: f64, alpha: f64) -> f64 {
    if r <= DIST_EPS {
        return 0.0;
    }
    let ar = alpha * r;
    erfc(ar) / (r * r * r) + (2.0 * alpha / PI.sqrt()) * (-(ar * ar)).exp() / (r * r)
}

#[inline]
pub fn r3_self_potential(alpha: f64) -> f64 {
    -4.0 * alpha.powi(3) / (3.0 * PI.sqrt())
}

pub fn r3_pair_ewald_geometry_matrix_3d(
    lattice: &Lattice,
    positions: &[Vec3],
    ewald: EwaldOptions,
) -> Result<Vec<Vec<f64>>> {
    if positions.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "r^-3 Ewald requires at least one site".to_string(),
        ));
    }
    let alpha = ewald.alpha.max(1.0e-12);
    let nsite = positions.len();
    let site_system = site_system_from_positions(lattice, positions);
    let mut matrix = vec![vec![0.0_f64; nsite]; nsite];

    for_each_directed_short_range_pair(&site_system, ewald.real_cutoff, |pair| {
        matrix[pair.i][pair.j] += r3_real_kernel(pair.r, alpha);
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); nsite];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let pref = 2.0 * PI * expint_e1(g2 / (4.0 * alpha * alpha)) / volume;
        fill_phases_for_positions(positions, g, &mut phases);
        for i in 0..nsite {
            matrix[i][i] += pref;
            let (ci, si) = phases[i];
            for j in (i + 1)..nsite {
                let (cj, sj) = phases[j];
                let value = pref * (ci * cj + si * sj);
                matrix[i][j] += value;
                matrix[j][i] += value;
            }
        }
    }

    let self_term = r3_self_potential(alpha);
    for i in 0..nsite {
        matrix[i][i] += self_term;
    }
    Ok(matrix)
}

/// r^-3 Ewald energy with a coefficient callback.
///
/// This avoids materializing an O(N^2) coefficient matrix for the GFN2
/// Klopman--Ohno tail, where C_ij is a deterministic symmetric function of the
/// two shell/atom hardnesses.  The existing matrix API is kept for arbitrary
/// callers, but the SCF hot path uses this callback route to remove repeated
/// allocations without changing the numerical kernel.
pub fn r3_pair_ewald_energy_3d_with_coeff<F>(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: F,
    ewald: EwaldOptions,
) -> Result<R3EwaldBreakdown>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    validate_r3_basic(positions, weights)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let site_system = site_system_from_positions(lattice, positions);
    let mut real = 0.0;
    for_each_unique_short_range_pair(&site_system, ewald.real_cutoff, |pair| {
        let c = symmetric_coeff_fn(&coeff, pair.i, pair.j)?;
        real += weights[pair.i] * weights[pair.j] * c * r3_real_kernel(pair.r, alpha);
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut reciprocal = 0.0;
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let e1 = expint_e1(g2 / (4.0 * alpha * alpha));
        fill_phases_for_positions(positions, g, &mut phases);
        let structure = symmetric_weighted_cos_structure_fn(weights, &coeff, &phases)?;
        reciprocal += PI * e1 * structure / volume;
    }

    let mut self_sum = 0.0;
    for (i, &w) in weights.iter().enumerate() {
        self_sum += checked_coeff_diag_fn(&coeff, i)? * w * w;
    }
    let self_energy = -2.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * self_sum;
    let total = real + reciprocal + self_energy;
    Ok(R3EwaldBreakdown {
        real,
        reciprocal,
        self_energy,
        k0: 0.0,
        total,
    })
}

/// r^-3 Ewald potentials with a coefficient callback.  This is the memory-light
/// counterpart of [`r3_pair_ewald_potentials_3d`].
pub fn r3_pair_ewald_potentials_3d_with_coeff<F>(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: F,
    ewald: EwaldOptions,
) -> Result<Vec<f64>>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    validate_r3_basic(positions, weights)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let nsite = positions.len();
    let site_system = site_system_from_positions(lattice, positions);
    let mut pot = vec![0.0; nsite];
    for_each_directed_short_range_pair(&site_system, ewald.real_cutoff, |pair| {
        let c = symmetric_coeff_fn(&coeff, pair.i, pair.j)?;
        pot[pair.i] += weights[pair.j] * c * r3_real_kernel(pair.r, alpha);
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let pref = 2.0 * PI * expint_e1(g2 / (4.0 * alpha * alpha)) / volume;
        fill_phases_for_positions(positions, g, &mut phases);
        add_symmetric_weighted_cos_potentials_fn(&mut pot, pref, weights, &coeff, &phases)?;
    }

    for i in 0..nsite {
        pot[i] -= 4.0 * alpha.powi(3) / (3.0 * PI.sqrt())
            * checked_coeff_diag_fn(&coeff, i)?
            * weights[i];
    }
    Ok(pot)
}

/// r^-3 Ewald forces and analytical strain derivative with a coefficient callback.
pub fn r3_pair_ewald_forces_stress_3d_with_coeff<F>(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: F,
    ewald: EwaldOptions,
) -> Result<EwaldDerivativeResult>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    validate_r3_basic(positions, weights)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let nsite = positions.len();
    let site_system = site_system_from_positions(lattice, positions);
    let mut forces = vec![Vec3::zero(); nsite];
    let mut real_virial = [[0.0_f64; 3]; 3];
    let mut sigma = [[0.0_f64; 3]; 3];
    let mut energy = 0.0;

    for_each_unique_short_range_pair(&site_system, ewald.real_cutoff, |pair| {
        let c = symmetric_coeff_fn(&coeff, pair.i, pair.j)?;
        let wc = weights[pair.i] * weights[pair.j] * c;
        let kernel = r3_real_kernel(pair.r, alpha);
        let dkernel = r3_real_kernel_derivative(pair.r, alpha);
        energy += wc * kernel;
        let force_i = pair.dr * (wc * dkernel / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += force_i;
            forces[pair.j] -= force_i;
        }
        add_virial(&mut real_virial, pair.dr, force_i);
        Ok(())
    })?;
    add_matrix(&mut sigma, &real_virial);

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let x = g2 / (4.0 * alpha * alpha);
        let e1 = expint_e1(x);
        let pref_e = PI * e1 / volume;
        fill_phases_for_positions(positions, g, &mut phases);
        let structure = symmetric_weighted_cos_structure_fn(weights, &coeff, &phases)?;
        let e_g = pref_e * structure;
        energy += e_g;
        add_symmetric_weighted_sin_forces_fn(
            &mut forces,
            g,
            2.0 * pref_e,
            weights,
            &coeff,
            &phases,
        )?;
        add_r3_reciprocal_strain(&mut sigma, e_g, g, g2, alpha, e1);
    }
    // The reciprocal strain helper already includes the -delta_ab volume derivative.
    // Do not subtract reciprocal_energy a second time.

    let mut self_sum = 0.0;
    for (i, &w) in weights.iter().enumerate() {
        self_sum += checked_coeff_diag_fn(&coeff, i)? * w * w;
    }
    energy += -2.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * self_sum;
    let virial = sigma;
    let stress = sigma_to_stress(volume, sigma);
    Ok(EwaldDerivativeResult {
        energy,
        forces,
        virial,
        strain_derivative: sigma,
        stress,
    })
}

pub fn r3_pair_ewald_energy_3d(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: &[Vec<f64>],
    ewald: EwaldOptions,
) -> Result<R3EwaldBreakdown> {
    validate_pair_coefficients(positions, weights, coeff)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let real_cutoff = ewald.real_cutoff;
    let site_system = site_system_from_positions(lattice, positions);
    let mut real = 0.0;
    for_each_unique_short_range_pair(&site_system, real_cutoff, |pair| {
        real += weights[pair.i]
            * weights[pair.j]
            * coeff[pair.i][pair.j]
            * r3_real_kernel(pair.r, alpha);
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut reciprocal = 0.0;
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let e1 = expint_e1(g2 / (4.0 * alpha * alpha));
        fill_phases_for_positions(positions, g, &mut phases);
        let structure = symmetric_weighted_cos_structure(weights, coeff, &phases);
        reciprocal += PI * e1 * structure / volume;
    }

    let self_energy = -2.0 * alpha.powi(3) / (3.0 * PI.sqrt())
        * weights
            .iter()
            .enumerate()
            .map(|(i, &w)| coeff[i][i] * w * w)
            .sum::<f64>();
    let total = real + reciprocal + self_energy;
    Ok(R3EwaldBreakdown {
        real,
        reciprocal,
        self_energy,
        k0: 0.0,
        total,
    })
}

pub fn r3_pair_ewald_potentials_3d(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: &[Vec<f64>],
    ewald: EwaldOptions,
) -> Result<Vec<f64>> {
    validate_pair_coefficients(positions, weights, coeff)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let real_cutoff = ewald.real_cutoff;
    let nsite = positions.len();
    let site_system = site_system_from_positions(lattice, positions);
    let mut pot = vec![0.0; nsite];
    for_each_directed_short_range_pair(&site_system, real_cutoff, |pair| {
        pot[pair.i] += weights[pair.j] * coeff[pair.i][pair.j] * r3_real_kernel(pair.r, alpha);
        Ok(())
    })?;

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let pref = 2.0 * PI * expint_e1(g2 / (4.0 * alpha * alpha)) / volume;
        fill_phases_for_positions(positions, g, &mut phases);
        add_symmetric_weighted_cos_potentials(&mut pot, pref, weights, coeff, &phases);
    }

    for i in 0..nsite {
        pot[i] -= 4.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * coeff[i][i] * weights[i];
    }
    Ok(pot)
}

#[inline]
pub fn r3_real_kernel_derivative(r: f64, alpha: f64) -> f64 {
    if r <= DIST_EPS {
        return 0.0;
    }
    let ar = alpha * r;
    let expv = (-(ar * ar)).exp();
    let c = 2.0 * alpha / PI.sqrt();
    -3.0 * erfc(ar) / r.powi(4) - 3.0 * c * expv / r.powi(3) - 2.0 * c * alpha * alpha * expv / r
}

#[inline]
pub fn r3_real_kernel_second_derivative(r: f64, alpha: f64) -> f64 {
    if r <= DIST_EPS {
        return 0.0;
    }
    let ar = alpha * r;
    let expv = (-(ar * ar)).exp();
    let c = 2.0 * alpha / PI.sqrt();
    12.0 * erfc(ar) / r.powi(5)
        + 12.0 * c * expv / r.powi(4)
        + 8.0 * c * alpha * alpha * expv / (r * r)
        + 4.0 * c * alpha.powi(4) * expv
}

pub fn r3_pair_ewald_forces_stress_3d(
    lattice: &Lattice,
    positions: &[Vec3],
    weights: &[f64],
    coeff: &[Vec<f64>],
    ewald: EwaldOptions,
) -> Result<EwaldDerivativeResult> {
    validate_pair_coefficients(positions, weights, coeff)?;
    let alpha = ewald.alpha.max(1.0e-12);
    let nsite = positions.len();
    let site_system = site_system_from_positions(lattice, positions);
    let mut forces = vec![Vec3::zero(); nsite];
    let mut real_virial = [[0.0_f64; 3]; 3];
    let mut sigma = [[0.0_f64; 3]; 3];
    let mut energy = 0.0;

    for_each_unique_short_range_pair(&site_system, ewald.real_cutoff, |pair| {
        let wc = weights[pair.i] * weights[pair.j] * coeff[pair.i][pair.j];
        let kernel = r3_real_kernel(pair.r, alpha);
        let dkernel = r3_real_kernel_derivative(pair.r, alpha);
        energy += wc * kernel;
        let force_i = pair.dr * (wc * dkernel / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += force_i;
            forces[pair.j] -= force_i;
        }
        add_virial(&mut real_virial, pair.dr, force_i);
        Ok(())
    })?;
    add_matrix(&mut sigma, &real_virial);

    let volume = lattice.volume();
    let mut phases = vec![(0.0_f64, 0.0_f64); positions.len()];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let x = g2 / (4.0 * alpha * alpha);
        let e1 = expint_e1(x);
        let pref_e = PI * e1 / volume;
        fill_phases_for_positions(positions, g, &mut phases);
        let structure = symmetric_weighted_cos_structure(weights, coeff, &phases);
        let e_g = pref_e * structure;
        energy += e_g;
        add_symmetric_weighted_sin_forces(&mut forces, g, 2.0 * pref_e, weights, coeff, &phases);
        // dE1(g^2/4a^2)/depsilon_ab = 2*exp(-x)*g_a*g_b/g^2.
        add_r3_reciprocal_strain(&mut sigma, e_g, g, g2, alpha, e1);
    }
    // The reciprocal strain helper already includes the -delta_ab volume derivative.
    // Do not subtract reciprocal_energy a second time.

    energy += -2.0 * alpha.powi(3) / (3.0 * PI.sqrt())
        * weights
            .iter()
            .enumerate()
            .map(|(i, &w)| coeff[i][i] * w * w)
            .sum::<f64>();
    let virial = sigma;
    let stress = sigma_to_stress(volume, sigma);
    Ok(EwaldDerivativeResult {
        energy,
        forces,
        virial,
        strain_derivative: sigma,
        stress,
    })
}

#[inline]
fn add_isotropic_strain(sigma: &mut [[f64; 3]; 3], value: f64) {
    for a in 0..3 {
        sigma[a][a] += value;
    }
}

#[inline]
fn add_coulomb_reciprocal_strain(
    sigma: &mut [[f64; 3]; 3],
    e_g: f64,
    g: Vec3,
    g2: f64,
    alpha: f64,
) {
    let gv = g.to_array();
    let radial = 2.0 * (1.0 / g2 + 1.0 / (4.0 * alpha * alpha));
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            sigma[a][b] += e_g * (-delta + radial * gv[a] * gv[b]);
        }
    }
}

#[inline]
fn add_r3_reciprocal_strain(
    sigma: &mut [[f64; 3]; 3],
    e_g: f64,
    g: Vec3,
    g2: f64,
    alpha: f64,
    e1: f64,
) {
    if e1.abs() <= 1.0e-300 {
        add_isotropic_strain(sigma, -e_g);
        return;
    }
    let x = g2 / (4.0 * alpha * alpha);
    let gv = g.to_array();
    let radial = 2.0 * (-x).exp() / (g2 * e1);
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            sigma[a][b] += e_g * (-delta + radial * gv[a] * gv[b]);
        }
    }
}

#[inline]
fn add_spherical_surface_strain(sigma: &mut [[f64; 3]; 3], dipole: Vec3, energy: f64) {
    let m2 = dipole.norm2();
    if m2 <= DIST_EPS * DIST_EPS {
        return;
    }
    let mv = dipole.to_array();
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            sigma[a][b] += energy * (2.0 * mv[a] * mv[b] / m2 - delta);
        }
    }
}

#[inline]
fn add_slab_yb_strain(sigma: &mut [[f64; 3]; 3], normal: Vec3, energy: f64) {
    let nv = normal.to_array();
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            sigma[a][b] += energy * (2.0 * nv[a] * nv[b] - delta);
        }
    }
}

#[inline]
fn charges_are_zero(charges: &[f64]) -> bool {
    charges.iter().all(|&q| q.abs() <= 1.0e-30)
}

#[inline]
fn symmetric_coeff(coeff: &[Vec<f64>], i: usize, j: usize) -> f64 {
    if i == j {
        coeff[i][i]
    } else {
        0.5 * (coeff[i][j] + coeff[j][i])
    }
}

fn symmetric_weighted_cos_structure(
    weights: &[f64],
    coeff: &[Vec<f64>],
    phases: &[(f64, f64)],
) -> f64 {
    let n = weights.len();
    let mut structure = 0.0;
    for i in 0..n {
        structure += weights[i] * weights[i] * coeff[i][i];
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            let cos_ij = ci * cj + si * sj;
            structure += 2.0 * weights[i] * weights[j] * symmetric_coeff(coeff, i, j) * cos_ij;
        }
    }
    structure
}

fn add_symmetric_weighted_cos_potentials(
    pot: &mut [f64],
    pref: f64,
    weights: &[f64],
    coeff: &[Vec<f64>],
    phases: &[(f64, f64)],
) {
    let n = weights.len();
    for i in 0..n {
        pot[i] += pref * weights[i] * coeff[i][i];
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            let cos_ij = ci * cj + si * sj;
            let c = symmetric_coeff(coeff, i, j);
            pot[i] += pref * weights[j] * c * cos_ij;
            pot[j] += pref * weights[i] * c * cos_ij;
        }
    }
}

fn add_symmetric_weighted_sin_forces(
    forces: &mut [Vec3],
    g: Vec3,
    pref: f64,
    weights: &[f64],
    coeff: &[Vec<f64>],
    phases: &[(f64, f64)],
) {
    let n = weights.len();
    for i in 0..n {
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            // sin(gﾂｷ(r_i-r_j)) = sin_i cos_j - cos_i sin_j.
            let sin_ij = si * cj - ci * sj;
            let scale = pref * weights[i] * weights[j] * symmetric_coeff(coeff, i, j) * sin_ij;
            let f = g * scale;
            forces[i] += f;
            forces[j] -= f;
        }
    }
}

fn symmetric_weighted_cos_structure_fn<F>(
    weights: &[f64],
    coeff: &F,
    phases: &[(f64, f64)],
) -> Result<f64>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    let n = weights.len();
    let mut structure = 0.0;
    for i in 0..n {
        structure += weights[i] * weights[i] * coeff(i, i)?;
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            let cos_ij = ci * cj + si * sj;
            structure += 2.0 * weights[i] * weights[j] * symmetric_coeff_fn(coeff, i, j)? * cos_ij;
        }
    }
    Ok(structure)
}

fn add_symmetric_weighted_cos_potentials_fn<F>(
    pot: &mut [f64],
    pref: f64,
    weights: &[f64],
    coeff: &F,
    phases: &[(f64, f64)],
) -> Result<()>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    let n = weights.len();
    for i in 0..n {
        pot[i] += pref * weights[i] * coeff(i, i)?;
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            let cos_ij = ci * cj + si * sj;
            let c = symmetric_coeff_fn(coeff, i, j)?;
            pot[i] += pref * weights[j] * c * cos_ij;
            pot[j] += pref * weights[i] * c * cos_ij;
        }
    }
    Ok(())
}

fn add_symmetric_weighted_sin_forces_fn<F>(
    forces: &mut [Vec3],
    g: Vec3,
    pref: f64,
    weights: &[f64],
    coeff: &F,
    phases: &[(f64, f64)],
) -> Result<()>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    let n = weights.len();
    for i in 0..n {
        let (ci, si) = phases[i];
        for j in (i + 1)..n {
            let (cj, sj) = phases[j];
            let sin_ij = si * cj - ci * sj;
            let scale = pref * weights[i] * weights[j] * symmetric_coeff_fn(coeff, i, j)? * sin_ij;
            let f = g * scale;
            forces[i] += f;
            forces[j] -= f;
        }
    }
    Ok(())
}

#[inline]
fn checked_coeff_diag_fn<F>(coeff: &F, i: usize) -> Result<f64>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    let c = coeff(i, i)?;
    if !c.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "r^-3 Ewald coefficient C({i},{i}) is not finite"
        )));
    }
    Ok(c)
}

#[inline]
fn symmetric_coeff_fn<F>(coeff: &F, i: usize, j: usize) -> Result<f64>
where
    F: Fn(usize, usize) -> Result<f64>,
{
    if i == j {
        return checked_coeff_diag_fn(coeff, i);
    }
    let cij = coeff(i, j)?;
    let cji = coeff(j, i)?;
    if !cij.is_finite() || !cji.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "r^-3 Ewald coefficient C({i},{j}) or C({j},{i}) is not finite"
        )));
    }
    let scale = cij.abs().max(cji.abs()).max(1.0);
    if (cij - cji).abs() > 1.0e-10 * scale {
        return Err(Gfn2Error::InvalidInput(format!(
            "r^-3 Ewald callback must be symmetric: C({i},{j})={cij:.8e}, C({j},{i})={cji:.8e}"
        )));
    }
    Ok(0.5 * (cij + cji))
}

fn validate_r3_basic(positions: &[Vec3], weights: &[f64]) -> Result<()> {
    if weights.len() != positions.len() {
        return Err(Gfn2Error::InvalidInput(
            "r^-3 Ewald input length mismatch".to_string(),
        ));
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(Gfn2Error::InvalidInput(format!(
                "r^-3 Ewald weight {i} is not finite"
            )));
        }
    }
    Ok(())
}

#[inline]
fn fill_phases_for_positions(positions: &[Vec3], g: Vec3, phases: &mut Vec<(f64, f64)>) {
    if phases.len() != positions.len() {
        phases.resize(positions.len(), (0.0, 0.0));
    }
    for (slot, &r) in phases.iter_mut().zip(positions.iter()) {
        let phase = g.dot(r);
        let (s, c) = phase.sin_cos();
        *slot = (c, s);
    }
}

#[inline]
fn fill_phases_for_system(system: &PeriodicSystem, g: Vec3, phases: &mut Vec<(f64, f64)>) {
    if phases.len() != system.atoms.len() {
        phases.resize(system.atoms.len(), (0.0, 0.0));
    }
    for (slot, atom) in phases.iter_mut().zip(system.atoms.iter()) {
        let phase = g.dot(atom.position);
        let (s, c) = phase.sin_cos();
        *slot = (c, s);
    }
}

#[inline]
fn charge_structure_factor(charges: &[f64], phases: &[(f64, f64)]) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for (&q, &(c, s)) in charges.iter().zip(phases.iter()) {
        re += q * c;
        im += q * s;
    }
    (re, im)
}

#[inline]
fn add_virial(virial: &mut [[f64; 3]; 3], r: Vec3, f: Vec3) {
    let rv = r.to_array();
    let fv = f.to_array();
    for a in 0..3 {
        for b in 0..3 {
            virial[a][b] += rv[a] * fv[b];
        }
    }
}

#[inline]
fn sigma_to_stress(volume: f64, sigma: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let vol = volume.max(1.0e-30);
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = sigma[a][b] / vol;
        }
    }
    stress
}

#[inline]
fn add_matrix(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn site_system_from_positions(lattice: &Lattice, positions: &[Vec3]) -> PeriodicSystem {
    PeriodicSystem::new(
        positions
            .iter()
            .copied()
            .map(|position| Atom { z: 1, position })
            .collect(),
        Some(*lattice),
    )
}

fn validate_3d_charge_policy(total_charge: f64, pbc: PeriodicElectrostatics) -> Result<()> {
    if total_charge.abs() <= NEUTRAL_EPS {
        return Ok(());
    }
    match pbc.charged_cell {
        ChargedCellTreatment::Reject => Err(Gfn2Error::InvalidInput(format!(
            "3D periodic Coulomb/SCC energy needs a neutral cell unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
        ))),
        ChargedCellTreatment::UniformNeutralizingBackground => {
            if pbc.boundary == ElectrostaticBoundary::VacuumSphere {
                Err(Gfn2Error::InvalidInput("vacuum-sphere surface correction is origin-dependent for charged cells; use conducting boundary or neutralize the cell".to_string()))
            } else {
                Ok(())
            }
        }
    }
}

fn validate_slab_charge_policy(total_charge: f64, pbc: PeriodicElectrostatics) -> Result<()> {
    if total_charge.abs() <= NEUTRAL_EPS {
        return Ok(());
    }
    match pbc.charged_cell {
        ChargedCellTreatment::Reject => Err(Gfn2Error::InvalidInput(format!(
            "2D slab Ewald needs a neutral cell unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
        ))),
        ChargedCellTreatment::UniformNeutralizingBackground => Ok(()),
    }
}

fn background_energy(
    total_charge: f64,
    volume: f64,
    alpha: f64,
    pbc: PeriodicElectrostatics,
) -> f64 {
    if pbc.charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
        && total_charge.abs() > NEUTRAL_EPS
    {
        -PI * total_charge * total_charge / (2.0 * alpha * alpha * volume)
    } else {
        0.0
    }
}

pub(crate) fn background_potential(
    total_charge: f64,
    volume: f64,
    alpha: f64,
    pbc: PeriodicElectrostatics,
) -> f64 {
    if pbc.charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
        && total_charge.abs() > NEUTRAL_EPS
    {
        -PI * total_charge / (alpha * alpha * volume)
    } else {
        0.0
    }
}

fn spherical_surface_energy(
    system: &PeriodicSystem,
    charges: &[f64],
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    if pbc.boundary != ElectrostaticBoundary::VacuumSphere {
        return Ok(0.0);
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("surface correction requested without lattice".to_string())
    })?;
    let total_charge: f64 = charges.iter().sum();
    if total_charge.abs() > NEUTRAL_EPS {
        return Err(Gfn2Error::InvalidInput(
            "vacuum-sphere surface correction requires neutral charges".to_string(),
        ));
    }
    let mut dipole = Vec3::zero();
    for (atom, &q) in system.atoms.iter().zip(charges.iter()) {
        dipole += atom.position * q;
    }
    Ok(2.0 * PI / (3.0 * lattice.volume()) * dipole.norm2())
}

fn add_spherical_surface_potential(
    system: &PeriodicSystem,
    charges: &[f64],
    pbc: PeriodicElectrostatics,
    pot: &mut [f64],
) -> Result<()> {
    if pbc.boundary != ElectrostaticBoundary::VacuumSphere {
        return Ok(());
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("surface potential requested without lattice".to_string())
    })?;
    let total_charge: f64 = charges.iter().sum();
    if total_charge.abs() > NEUTRAL_EPS {
        return Err(Gfn2Error::InvalidInput(
            "vacuum-sphere surface potential requires neutral charges".to_string(),
        ));
    }
    let mut dipole = Vec3::zero();
    for (atom, &q) in system.atoms.iter().zip(charges.iter()) {
        dipole += atom.position * q;
    }
    let scale = 4.0 * PI / (3.0 * lattice.volume());
    for (atom, v) in system.atoms.iter().zip(pot.iter_mut()) {
        *v += scale * dipole.dot(atom.position);
    }
    Ok(())
}

fn fully_periodic_clone(system: &PeriodicSystem) -> Result<PeriodicSystem> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("slab Ewald needs a lattice".to_string()))?;
    let full_lattice = Lattice::new(lattice.cell, [true, true, true])?;
    Ok(PeriodicSystem::new(
        system.atoms.clone(),
        Some(full_lattice),
    ))
}

fn slab_background_center(
    system: &PeriodicSystem,
    normal: Vec3,
    total_charge: f64,
    pbc: PeriodicElectrostatics,
) -> Result<Vec3> {
    if total_charge.abs() <= NEUTRAL_EPS
        || pbc.charged_cell != ChargedCellTreatment::UniformNeutralizingBackground
    {
        return Ok(Vec3::zero());
    }
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("slab background needs a lattice".to_string()))?;
    let center = (lattice.cell.col[0] + lattice.cell.col[1] + lattice.cell.col[2]) * 0.5;
    Ok(normal * normal.dot(center))
}

fn slab_compensated_normal_moment(
    system: &PeriodicSystem,
    charges: &[f64],
    normal: Vec3,
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    let total_charge: f64 = charges.iter().sum();
    let background_center = slab_background_center(system, normal, total_charge, pbc)?;
    Ok(charges
        .iter()
        .zip(system.atoms.iter())
        .map(|(&q, atom)| q * normal.dot(atom.position - background_center))
        .sum::<f64>())
}

fn slab_normal(lattice: &Lattice, nonperiodic_axis: usize) -> Result<Vec3> {
    let axes = match nonperiodic_axis {
        0 => (1, 2),
        1 => (2, 0),
        2 => (0, 1),
        _ => {
            return Err(Gfn2Error::InvalidInput(
                "nonperiodic slab axis must be 0, 1, or 2".to_string(),
            ))
        }
    };
    let n = lattice.cell.col[axes.0].cross(lattice.cell.col[axes.1]);
    let norm = n.norm();
    if norm <= DIST_EPS {
        return Err(Gfn2Error::SingularCell);
    }
    Ok(n / norm)
}

fn validate_charges(system: &PeriodicSystem, charges: &[f64]) -> Result<()> {
    if charges.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} charges for {} atoms",
            charges.len(),
            system.atoms.len()
        )));
    }
    Ok(())
}

fn validate_pair_coefficients(
    positions: &[Vec3],
    weights: &[f64],
    coeff: &[Vec<f64>],
) -> Result<()> {
    let n = positions.len();
    if weights.len() != n || coeff.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "r^-3 Ewald input length mismatch".to_string(),
        ));
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(Gfn2Error::InvalidInput(format!(
                "r^-3 Ewald weight {i} is not finite"
            )));
        }
    }
    for row in coeff {
        if row.len() != n {
            return Err(Gfn2Error::InvalidInput(
                "r^-3 Ewald coefficient matrix is not square".to_string(),
            ));
        }
    }
    for i in 0..n {
        for j in 0..n {
            let cij = coeff[i][j];
            if !cij.is_finite() {
                return Err(Gfn2Error::InvalidInput(
                    "r^-3 Ewald coefficient matrix contains a non-finite value".to_string(),
                ));
            }
            let cji = coeff[j][i];
            let scale = 1.0_f64.max(cij.abs()).max(cji.abs());
            if (cij - cji).abs() > 1.0e-10 * scale {
                return Err(Gfn2Error::InvalidInput(format!(
                    "r^-3 Ewald coefficient matrix must be symmetric; C[{i},{j}]={cij:.6e}, C[{j},{i}]={cji:.6e}"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn expint_e1(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::INFINITY;
    }
    if x <= 1.0 {
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..200 {
            term *= -x / k as f64;
            let add = -term / k as f64;
            sum += add;
            if add.abs() < 1.0e-16 * sum.abs().max(1.0) {
                break;
            }
        }
        -EULER_GAMMA - x.ln() + sum
    } else {
        let tiny = 1.0e-300;
        let mut b = x + 1.0;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..200 {
            let a = -(i as f64) * (i as f64);
            b += 2.0;
            d = a * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + a / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = c * d;
            h *= del;
            if (del - 1.0).abs() < 1.0e-14 {
                break;
            }
        }
        h * (-x).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Mat3;

    fn h2_slab_system() -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 30.0),
            ),
            [true, true, false],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 1.4),
                },
            ],
            Some(lattice),
        )
    }

    #[test]
    fn neutral_difference_matrix_supports_2d_slab() {
        let system = h2_slab_system();
        let ewald = EwaldOptions {
            alpha: 0.2,
            real_cutoff: 20.0,
            reciprocal_cutoff: 1.5,
        };
        let pbc = PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::Reject,
        };
        assert!(ewald_coulomb_geometry_matrix_3d(&system, ewald, pbc).is_err());
        let matrix = ewald_coulomb_neutral_difference_matrix(&system, ewald, pbc, 0).unwrap();
        assert_eq!(matrix.len(), 2);
        assert_eq!(matrix[0].len(), 2);
        assert_eq!(matrix[1].len(), 2);
        assert_eq!(matrix[0][0], 0.0);
        assert_eq!(matrix[1][0], 0.0);
        assert!(matrix[0][1].is_finite());
        assert!(matrix[1][1].is_finite());
        assert!((matrix[0][1] - matrix[1][1]).abs() > 1.0e-8);
    }

    #[test]
    fn charged_2d_slab_requires_background_and_then_evaluates() {
        let system = h2_slab_system();
        let charges = [1.0, 0.0];
        let ewald = EwaldOptions {
            alpha: 0.2,
            real_cutoff: 20.0,
            reciprocal_cutoff: 1.5,
        };
        let reject = PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::Reject,
        };
        assert!(ewald_coulomb_energy(&system, &charges, ewald, reject).is_err());

        let background = PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::UniformNeutralizingBackground,
        };
        let energy = ewald_coulomb_energy(&system, &charges, ewald, background).unwrap();
        assert!(energy.total.is_finite());
        assert!(energy.background.is_finite());
        assert!(energy.slab_correction.is_finite());
        let potential = ewald_coulomb_potential(&system, &charges, ewald, background).unwrap();
        assert_eq!(potential.len(), 2);
        assert!(potential.iter().all(|v| v.is_finite()));
        let derivative = ewald_coulomb_forces_stress(&system, &charges, ewald, background).unwrap();
        assert!(derivative.energy.is_finite());
        assert!(derivative
            .forces
            .iter()
            .all(|f| f.x.is_finite() && f.y.is_finite() && f.z.is_finite()));
        assert!(derivative.stress.iter().flatten().all(|v| v.is_finite()));
    }
}
