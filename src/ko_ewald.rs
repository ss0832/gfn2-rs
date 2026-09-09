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
use crate::math::{erf, erfc, Vec3};
use crate::model::{
    ChargedCellTreatment, ElectrostaticBoundary, EwaldOptions, PeriodicElectrostatics,
};
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::system::{Atom, PeriodicSystem};
use crate::wire_sum::{wire_potential, wire_self_potential};
use std::f64::consts::PI;

const DIST_EPS: f64 = 1.0e-12;
const NEUTRAL_EPS: f64 = 1.0e-8;
/// Euler-Mascheroni constant, for the small-argument expansion of `E1`.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicDimensionality {
    ZeroD,
    OneD { periodic_axis: usize },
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
    /// The regularized `G = 0` term, `pi E1_0 S(0) / V` with
    /// `S(0) = sum_ij w_i w_j c_ij`.  The bare `r^-3` lattice sum is
    /// log-divergent whenever `S(0) != 0`; `E1_0` is the value that replaces
    /// `E1(G^2/4 alpha^2)` at `G = 0` under the real-space-cutoff convention.
    /// See [`r3_ewald_g0_e1`].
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
        1 => {
            let axis = (0..3).find(|&i| lat.periodic[i]).unwrap_or(0);
            PeriodicDimensionality::OneD { periodic_axis: axis }
        }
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
        PeriodicDimensionality::OneD { periodic_axis } => {
            ewald_coulomb_energy_wire(system, charges, periodic_axis)
        }
        PeriodicDimensionality::ZeroD => Err(Gfn2Error::InvalidInput(
            "periodic Coulomb summation needs at least one periodic axis".to_string(),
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
        PeriodicDimensionality::OneD { periodic_axis } => {
            ewald_coulomb_potential_wire(system, charges, periodic_axis)
        }
        PeriodicDimensionality::ZeroD => Err(Gfn2Error::InvalidInput(
            "periodic Coulomb summation needs at least one periodic axis".to_string(),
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
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            // One pass, not one full slab Ewald per column.
            //
            // Building this column by column used to run the whole
            // Yeh--Berkowitz evaluation `nat` times: `nat` clones of the
            // system, `nat` neighbour-list builds and `nat` reciprocal sums,
            // where one of each suffices. The 3D part is exactly the geometry
            // matrix the 3D arm above uses, evaluated on the fully periodic
            // clone with the conducting convention the slab path forces.
            //
            // The slab correction is RANK ONE and needs no Ewald at all: its
            // potential is `V_i = (4 pi/V) z_i sum_j q_j z_j` with
            // `z_i = n . (r_i - r_c)`, so as a matrix it is `(4 pi/V) z_i z_j`.
            //
            // `the_slab_neutral_difference_matrix_matches_the_column_by_column_form`
            // pins the two against each other.
            let lattice = system.lattice.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "neutral-difference Ewald matrix requested without a lattice".to_string(),
                )
            })?;
            let full = fully_periodic_clone(system)?;
            let conducting = PeriodicElectrostatics {
                boundary: ElectrostaticBoundary::Conducting,
                charged_cell: pbc.charged_cell,
            };
            let base = ewald_coulomb_geometry_matrix_3d(&full, ewald, conducting)?;
            let normal = slab_normal(lattice, nonperiodic_axis)?;
            // The columns are neutral by construction, so the background
            // centre is the origin and the moment is origin-independent.
            let center = slab_background_center(system, normal, 0.0, pbc)?;
            let heights = system
                .atoms
                .iter()
                .map(|atom| normal.dot(atom.position - center))
                .collect::<Vec<_>>();
            let scale = 4.0 * PI / lattice.volume();
            for i in 0..nat {
                let shift = base[i][reference] + scale * heights[i] * heights[reference];
                for j in 0..nat {
                    matrix[i][j] = base[i][j] + scale * heights[i] * heights[j] - shift;
                }
            }
        }
        PeriodicDimensionality::OneD { periodic_axis } => {
            // Built in one pass over the pairs rather than by one potential
            // evaluation per column.  The 2D arm above pays O(N) Ewald
            // evaluations, each O(N) or worse; a wire's sum is a pure pair
            // function, so the whole matrix is O(N^2) with the same
            // per-pair cost as the energy.
            let lattice = system.lattice.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "wire Coulomb summation requested without a lattice".to_string(),
                )
            })?;
            let geom = wire_geometry(lattice, periodic_axis)?;
            let self_psi = wire_self_potential(geom.length)?.psi;
            let mut reference_column = vec![self_psi; nat];
            for (i, value) in reference_column.iter_mut().enumerate() {
                if i == reference {
                    continue;
                }
                let separation = wire_separation(
                    &geom,
                    system.atoms[reference].position - system.atoms[i].position,
                );
                *value = wire_potential(geom.length, separation.rho, separation.z)?.psi;
            }
            for (i, row) in matrix.iter_mut().enumerate() {
                row[i] = self_psi;
            }
            for_each_wire_pair(system, &geom, |i, j, _separation, potential| {
                matrix[i][j] = potential.psi;
                matrix[j][i] = potential.psi;
                Ok(())
            })?;
            for (row, shift) in matrix.iter_mut().zip(reference_column.iter()) {
                for value in row.iter_mut() {
                    *value -= *shift;
                }
            }
        }
        PeriodicDimensionality::ZeroD => {
            return Err(Gfn2Error::InvalidInput(
                "neutral-difference Ewald matrix needs at least one periodic axis".to_string(),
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
        PeriodicDimensionality::OneD { periodic_axis } => {
            ewald_coulomb_forces_stress_wire(system, charges, periodic_axis)
        }
        PeriodicDimensionality::ZeroD => Err(Gfn2Error::InvalidInput(
            "periodic Coulomb summation needs at least one periodic axis".to_string(),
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

// ---------------------------------------------------------------------------
// One periodic axis: the exact wire lattice sum
// ---------------------------------------------------------------------------

/// Geometry of a cell that is periodic along exactly one axis.
struct WireGeometry {
    /// The period.
    length: f64,
    /// Unit vector along the periodic lattice vector.
    axis: Vec3,
    /// The periodic lattice vector itself, `length * axis`.
    vector: Vec3,
}

/// Transverse/axial decomposition of one interatomic displacement.
struct WireSeparation {
    /// Axial component, NOT folded into the cell.
    z: f64,
    /// Transverse component as a vector.
    rho_vec: Vec3,
    /// Its length.
    rho: f64,
}

fn wire_geometry(lattice: &Lattice, periodic_axis: usize) -> Result<WireGeometry> {
    let vector = lattice.cell.col[periodic_axis];
    let length = vector.norm2().sqrt();
    if length <= DIST_EPS {
        return Err(Gfn2Error::InvalidInput(format!(
            "the periodic lattice vector of a 1D cell has length {length:.6e}"
        )));
    }
    Ok(WireGeometry {
        length,
        axis: vector * (1.0 / length),
        vector,
    })
}

fn wire_separation(geom: &WireGeometry, d: Vec3) -> WireSeparation {
    let z = d.dot(geom.axis);
    let rho_vec = d - geom.axis * z;
    WireSeparation {
        z,
        rho: rho_vec.norm2().sqrt(),
        rho_vec,
    }
}

/// A charged wire has no finite Coulomb energy, background or no background.
///
/// In 3D a uniform neutralizing background is a finite, well-defined shift, and
/// [`ChargedCellTreatment::UniformNeutralizingBackground`] applies it.  On a
/// wire the other two axes are vacuum, so "uniform inside the cell" names an
/// arbitrary charge spread over an arbitrary volume, and the physical energy
/// still diverges logarithmically with the transverse size of whatever
/// neutralizes the line.  There is no number to return, so none is returned.
fn validate_wire_charge_policy(total_charge: f64) -> Result<()> {
    if total_charge.abs() <= NEUTRAL_EPS {
        return Ok(());
    }
    Err(Gfn2Error::InvalidInput(format!(
        "1D (wire) Coulomb summation needs a neutral cell; total charge = {total_charge:.8e}. \
         Unlike the 3D case this is not relaxed by --charged-pbc background: the energy of a \
         charged line diverges logarithmically with the transverse extent of whatever \
         neutralizes it, and a background confined to the cell does not remove that, because \
         the other two axes are vacuum. Neutralize the cell, or make another axis periodic."
    )))
}

/// Streams every distinct site pair of a wire with its lattice-summed potential.
fn for_each_wire_pair<F>(
    system: &PeriodicSystem,
    geom: &WireGeometry,
    mut f: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &WireSeparation, &crate::wire_sum::WirePotential) -> Result<()>,
{
    let nat = system.atoms.len();
    for i in 0..nat {
        for j in (i + 1)..nat {
            let d = system.atoms[j].position - system.atoms[i].position;
            let sep = wire_separation(geom, d);
            let potential = wire_potential(geom.length, sep.rho, sep.z)?;
            f(i, j, &sep, &potential)?;
        }
    }
    Ok(())
}

/// Coulomb energy of a cell periodic along ONE axis, by exact lattice summation.
///
/// There is no Ewald parameter here.  [`crate::wire_sum`] sums every image in
/// closed form, so unlike the 3D and slab routes this result does not depend on
/// [`EwaldOptions`] and does not move when the real-space cutoff changes:
/// `wire_coulomb_energy_does_not_move_with_the_ewald_settings` pins that.
///
/// The breakdown has no real/reciprocal split to report because there is no
/// split: `real` carries the whole distinct-pair sum, and `self_energy` the
/// sites' interaction with their own images.
///
/// `pbc.boundary` is not consulted.  The spherical surface term is a
/// shape-dependent 3D construction; a neutral wire's sum has no analogous
/// freedom left once the divergent constant cancels.
pub fn ewald_coulomb_energy_wire(
    system: &PeriodicSystem,
    charges: &[f64],
    periodic_axis: usize,
) -> Result<CoulombEwaldBreakdown> {
    validate_charges(system, charges)?;
    if charges_are_zero(charges) {
        return Ok(CoulombEwaldBreakdown::default());
    }
    validate_wire_charge_policy(charges.iter().sum())?;
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("wire Coulomb summation requested without a lattice".to_string())
    })?;
    let geom = wire_geometry(lattice, periodic_axis)?;
    let mut real = 0.0;
    for_each_wire_pair(system, &geom, |i, j, _sep, potential| {
        real += charges[i] * charges[j] * potential.psi;
        Ok(())
    })?;
    let self_psi = wire_self_potential(geom.length)?.psi;
    let self_energy = 0.5 * self_psi * charges.iter().map(|q| q * q).sum::<f64>();
    Ok(CoulombEwaldBreakdown {
        real,
        reciprocal: 0.0,
        self_energy,
        background: 0.0,
        surface: 0.0,
        slab_correction: 0.0,
        total: real + self_energy,
    })
}

/// The SCC potential `dE/dq_i` of [`ewald_coulomb_energy_wire`].
pub fn ewald_coulomb_potential_wire(
    system: &PeriodicSystem,
    charges: &[f64],
    periodic_axis: usize,
) -> Result<Vec<f64>> {
    validate_charges(system, charges)?;
    validate_wire_charge_policy(charges.iter().sum())?;
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("wire Coulomb summation requested without a lattice".to_string())
    })?;
    let geom = wire_geometry(lattice, periodic_axis)?;
    let mut potentials = vec![0.0; system.atoms.len()];
    for_each_wire_pair(system, &geom, |i, j, _sep, potential| {
        potentials[i] += charges[j] * potential.psi;
        potentials[j] += charges[i] * potential.psi;
        Ok(())
    })?;
    let self_psi = wire_self_potential(geom.length)?.psi;
    for (v, &q) in potentials.iter_mut().zip(charges.iter()) {
        *v += q * self_psi;
    }
    Ok(potentials)
}

/// Forces and the homogeneous-strain derivative of [`ewald_coulomb_energy_wire`].
///
/// The strain derivative is the full 3x3 tensor, not just its axial component.
/// Both the displacements and the periodic lattice vector transform under
/// `epsilon`, so `psi` responds through its lattice period as well as through
/// the pair geometry:
///
/// ```text
///   dE/deps_ab = sum_pairs q_i q_j [ (dpsi/dd)_a d_b + (dpsi/da)_a a_b ]
/// ```
///
/// with `a` the periodic lattice vector.  The transverse components are real —
/// squeezing a wire sideways does change its electrostatic energy — even though
/// `mask_stress_to_periodic_axes` discards them downstream, where the absence of
/// a lattice vector along those directions is what makes them meaningless as a
/// *stress*.
pub fn ewald_coulomb_forces_stress_wire(
    system: &PeriodicSystem,
    charges: &[f64],
    periodic_axis: usize,
) -> Result<EwaldDerivativeResult> {
    validate_charges(system, charges)?;
    let nat = system.atoms.len();
    if charges_are_zero(charges) {
        return Ok(EwaldDerivativeResult {
            energy: 0.0,
            forces: vec![Vec3::zero(); nat],
            virial: [[0.0; 3]; 3],
            strain_derivative: [[0.0; 3]; 3],
            stress: [[0.0; 3]; 3],
        });
    }
    validate_wire_charge_policy(charges.iter().sum())?;
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("wire Coulomb summation requested without a lattice".to_string())
    })?;
    let geom = wire_geometry(lattice, periodic_axis)?;
    let mut forces = vec![Vec3::zero(); nat];
    let mut sigma = [[0.0_f64; 3]; 3];
    let mut energy = 0.0;
    for_each_wire_pair(system, &geom, |i, j, sep, potential| {
        let qq = charges[i] * charges[j];
        energy += qq * potential.psi;
        let dpsi_dd =
            sep.rho_vec * potential.dpsi_drho_over_rho + geom.axis * potential.dpsi_dz;
        let force_i = dpsi_dd * qq;
        forces[i] += force_i;
        forces[j] -= force_i;
        add_virial(&mut sigma, system.atoms[j].position - system.atoms[i].position, force_i);
        // d psi / d a with a = L * axis: L varies with |a|, and both z and rho
        // vary because the axis direction turns.
        let dpsi_da = geom.axis * potential.dpsi_dl
            + sep.rho_vec
                * ((potential.dpsi_dz - sep.z * potential.dpsi_drho_over_rho) / geom.length);
        add_virial(&mut sigma, geom.vector, dpsi_da * qq);
        Ok(())
    })?;

    let self_potential = wire_self_potential(geom.length)?;
    let q2_sum: f64 = charges.iter().map(|q| q * q).sum();
    energy += 0.5 * self_potential.psi * q2_sum;
    // The self term depends only on the period, and exerts no force: a site
    // sits at the centre of symmetry of its own image chain.
    add_virial(
        &mut sigma,
        geom.vector,
        geom.axis * (0.5 * q2_sum * self_potential.dpsi_dl),
    );

    let stress = sigma_to_stress(lattice.volume(), sigma);
    Ok(EwaldDerivativeResult {
        energy,
        forces,
        virial: sigma,
        strain_derivative: sigma,
        stress,
    })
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

/// The regularized `G = 0` term of the `r^-3` Ewald sum.
///
/// **The 3D lattice sum of `r^-3` is logarithmically divergent.** The GFN2
/// Klopman-Ohno kernel with `gexp = 2` is `gamma_ij(r) = (r^2 + a_ij^2)^-1/2 =
/// 1/r - a_ij^2/(2 r^3) + O(r^-5)`, so the periodic electrostatics splits into
/// an Ewald-summed `1/r` part, an Ewald-summed `r^-3` part, and a genuinely
/// short-ranged `O(r^-5)` residual. The `1/r` sum is made finite by charge
/// neutrality. The `r^-3` sum is NOT: its far field factorizes as
/// `S(0) * sum_T |T|^-3` with `S(0) = sum_ij q_i q_j c_ij`, and `sum_T |T|^-3`
/// diverges like `ln R`. Neutrality does not save it, because `c_ij =
/// -1/(2 fav_ij^2)` depends on the pair through the shell hardnesses and so
/// does not factor out of `sum_ij q_i q_j`. (It DOES vanish when every shell
/// shares one hardness, and the sum converges there.)
///
/// In reciprocal space that divergence sits precisely in the `G = 0` term:
/// the prefactor is `pi E1(G^2/4 alpha^2)/V` and `E1(x) -> -gamma_E - ln x`,
/// so `G -> 0` diverges as `-ln G^2`. Dropping the term entirely — which this
/// crate did before v0.5.0 — does not remove the divergence, it hides it in a
/// dependence on the Ewald splitting parameter: the total energy drifted by
/// **9.05e-3 Eh** across `alpha` in [0.16, 0.32] with both series fully
/// converged, at a rate matching `dE/d(ln alpha) = -2 pi S(0)/V` to 1.5e-13
/// relative.
///
/// # The convention: truncate the tail at the real-space cutoff
///
/// This is what the reference implementation does. xtb never Ewald-sums the
/// `r^-3` tail at all: `xtb_coulomb_klopmanohno::getRTerm` sums the *full*
/// Klopman-Ohno kernel minus `erf(alpha r)/r` over the real-space translations
/// inside `rCutoff`, and Ewald-sums only the `1/r` part. Its `r^-3` tail is
/// therefore summed over a ball of radius `rCutoff` and nothing else, with
/// `rCutoff` taken from `xtb_coulomb_ewald::getMaxR(alpha, tolerance)`.
///
/// Adopting the same convention here means defining the `r^-3` lattice sum as
/// the sum over the ball of radius `Rc = EwaldOptions::real_cutoff` -- which is
/// already the radius bounding this module's own real-space `r^-3` sum. Poisson
/// summation restricted to that ball replaces the divergent
/// `FT[f_lr](0) = 2 pi E1(0)` by the finite
///
/// ```text
/// I(Rc) = integral over |x| < Rc of f_lr(x) d3x
///       = 4 pi [ int_0^{alpha Rc} erf(u)/u du  -  erf(alpha Rc) ],
/// ```
///
/// where `f_lr(r) = erf(alpha r)/r^3 - (2 alpha/sqrt(pi)) exp(-alpha^2 r^2)/r^2`
/// is the long-range half of the `r^-3` Ewald split. `I(Rc)` grows like
/// `4 pi ln(alpha Rc)`, which cancels the `-2 pi S(0)/V` drift of the truncated
/// sum exactly: the total becomes independent of `alpha`, while depending
/// logarithmically on `Rc`. That residual `Rc` dependence is the honest,
/// irreducible remnant of a divergent sum, and is precisely how xtb behaves
/// (there through `rCutoff(alpha, tolerance)`, which is why xtb is itself not
/// `alpha`-independent).
///
/// Consequences to be aware of:
///
/// * absolute periodic energies of systems with `S(0) != 0` depend on
///   `real_cutoff` at the rate `dE/d(ln Rc) = +2 pi S(0)/V`; the shipped
///   default `EwaldOptions::from_real_cutoff(30)` pins it reproducibly;
/// * energy DIFFERENCES at fixed cell, composition and Ewald settings are
///   affected only through the charge dependence of `S(0)`;
/// * molecular energies are untouched (no lattice, no `G = 0` term).
///
/// Returns the value that replaces `E1(G^2/4 alpha^2)` at `G = 0`, namely
/// `I(Rc) / (2 pi)`, so every caller can reuse its `G != 0` prefactor verbatim.
#[inline]
pub fn r3_ewald_g0_e1(alpha: f64, real_cutoff: f64) -> f64 {
    let x = (alpha * real_cutoff).max(DIST_EPS);
    2.0 * (erf_over_u_integral(x) - erf(x))
}

/// `int_0^x erf(u)/u du` for `x > 0`.
///
/// Below the crossover this is the power series
/// `(2/sqrt(pi)) sum_n (-1)^n x^(2n+1) / (n! (2n+1)^2)`; above it the exact
/// limit `ln x + gamma_E/2 + ln 2` plus the tail `int_x^inf erfc(u)/u du`,
/// taken from the asymptotic expansion of `erfc`. The crossover at `x = 4`
/// keeps the alternating series' internal cancellation to ~3.5 digits while
/// the tail integral is already down at 4.4e-10 there, so both branches carry
/// well over the ~1e-12 Eh that the `G = 0` energy needs.
fn erf_over_u_integral(x: f64) -> f64 {
    if x < 4.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut largest = x;
        for n in 1..256 {
            term *= x2 / (n as f64);
            let k = 2.0 * (n as f64) + 1.0;
            let magnitude = term / (k * k);
            sum += if n % 2 == 0 { magnitude } else { -magnitude };
            largest = largest.max(magnitude);
            if magnitude <= 1.0e-18 * largest {
                break;
            }
        }
        2.0 / PI.sqrt() * sum
    } else {
        let x2 = x * x;
        let tail = (-x2).exp() / (2.0 * PI.sqrt() * x * x2) * (1.0 - 2.0 / x2 + 5.75 / (x2 * x2));
        x.ln() + 0.5 * EULER_GAMMA + std::f64::consts::LN_2 + tail
    }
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

    // Regularized G = 0 term (see `r3_ewald_g0_e1`): the zero
    // wavevector gives unit phases, so it adds the same constant everywhere.
    let pref0 = 2.0 * PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) / volume;
    for i in 0..nsite {
        for j in 0..nsite {
            matrix[i][j] += pref0;
        }
    }

    // r = 0 correction, applied to every coincident pair (see
    // `coincident_site_groups`), not only to the site diagonal.
    let self_term = r3_self_potential(alpha);
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            matrix[i][j] += self_term;
        }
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
    // Regularized G = 0 term, built with the SAME structure factor so the
    // pair-counting convention cannot drift (zero wavevector -> unit phases).
    let k0 = {
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        let structure0 = symmetric_weighted_cos_structure_fn(weights, &coeff, &phases)?;
        PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) * structure0 / volume
    };

    // r = 0 correction over every coincident pair (see `coincident_site_groups`).
    let mut self_sum = 0.0;
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            self_sum += weights[i] * weights[j] * symmetric_coeff_fn(&coeff, i, j)?;
        }
    }
    let self_energy = -2.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * self_sum;
    let total = real + reciprocal + self_energy + k0;
    Ok(R3EwaldBreakdown {
        real,
        reciprocal,
        self_energy,
        k0,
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
    // Regularized G = 0 term (see `r3_ewald_g0_e1`).
    {
        let pref0 = 2.0 * PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) / volume;
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        add_symmetric_weighted_cos_potentials_fn(&mut pot, pref0, weights, &coeff, &phases)?;
    }

    // r = 0 correction over every coincident pair (see `coincident_site_groups`).
    let self_pref = 4.0 * alpha.powi(3) / (3.0 * PI.sqrt());
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            pot[i] -= self_pref * symmetric_coeff_fn(&coeff, i, j)? * weights[j];
        }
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
    // Regularized G = 0 term (see `r3_ewald_g0_e1`). It carries no
    // position dependence, so it contributes NO force; its only strain
    // dependence is the explicit 1/V, hence the isotropic -delta_ab e_g0 —
    // the same volume derivative `add_r3_reciprocal_strain` applies to the
    // G != 0 terms.
    {
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        let structure0 = symmetric_weighted_cos_structure_fn(weights, &coeff, &phases)?;
        let e_g0 = PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) * structure0 / volume;
        energy += e_g0;
        add_isotropic_strain(&mut sigma, -e_g0);
    }
    // The reciprocal strain helper already includes the -delta_ab volume derivative.
    // Do not subtract reciprocal_energy a second time.

    // r = 0 correction over every coincident pair (see `coincident_site_groups`).
    let mut self_sum = 0.0;
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            self_sum += weights[i] * weights[j] * symmetric_coeff_fn(&coeff, i, j)?;
        }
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
    // Regularized G = 0 term (see `r3_ewald_g0_e1`).
    let k0 = {
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        let structure0 = symmetric_weighted_cos_structure(weights, coeff, &phases);
        PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) * structure0 / volume
    };

    let self_energy = -2.0 * alpha.powi(3) / (3.0 * PI.sqrt())
        * coincident_pair_coeff_sum(positions, weights, coeff);
    let total = real + reciprocal + self_energy + k0;
    Ok(R3EwaldBreakdown {
        real,
        reciprocal,
        self_energy,
        k0,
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
    // Regularized G = 0 term (see `r3_ewald_g0_e1`).
    {
        let pref0 = 2.0 * PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) / volume;
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        add_symmetric_weighted_cos_potentials(&mut pot, pref0, weights, coeff, &phases);
    }

    // r = 0 correction over every coincident pair (see `coincident_site_groups`).
    let self_pref = 4.0 * alpha.powi(3) / (3.0 * PI.sqrt());
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            pot[i] -= self_pref * symmetric_coeff(coeff, i, j) * weights[j];
        }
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
    // Regularized G = 0 term (see `r3_ewald_g0_e1`). It carries no
    // position dependence, so it contributes NO force; its only strain
    // dependence is the explicit 1/V, hence the isotropic -delta_ab e_g0 —
    // the same volume derivative `add_r3_reciprocal_strain` applies to the
    // G != 0 terms.
    {
        fill_phases_for_positions(positions, Vec3::zero(), &mut phases);
        let structure0 = symmetric_weighted_cos_structure(weights, coeff, &phases);
        let e_g0 = PI * r3_ewald_g0_e1(alpha, ewald.real_cutoff) * structure0 / volume;
        energy += e_g0;
        add_isotropic_strain(&mut sigma, -e_g0);
    }
    // The reciprocal strain helper already includes the -delta_ab volume derivative.
    // Do not subtract reciprocal_energy a second time.

    energy += -2.0 * alpha.powi(3) / (3.0 * PI.sqrt())
        * coincident_pair_coeff_sum(positions, weights, coeff);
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

/// For every site, the sites sitting at exactly the same point (itself
/// included).
///
/// Coincident sites -- two shells of one atom, say -- are a trap for the
/// `r^-3` Ewald split. The real-space kernel skips them through its `r > 0`
/// guard, while the reciprocal sum still hands them the smooth half
/// `f_lr(0) = 4 alpha^3 / (3 sqrt(pi))` of what is a divergent interaction, so
/// the pair silently absorbs an `alpha`-dependent slice of an infinity. The
/// `r = 0` correction [`r3_self_potential`] must therefore be applied to EVERY
/// coincident pair and not only to `i == j`. What is then left of the tail is
/// the `L != 0` images alone, which is exactly right: the physical on-site
/// interaction is not an `r^-3` quantity at all and is supplied separately by
/// the caller (for GFN2, as `gamma_ij(0) = fav_ij`).
fn coincident_pair_coeff_sum(positions: &[Vec3], weights: &[f64], coeff: &[Vec<f64>]) -> f64 {
    let mut sum = 0.0;
    for (i, group) in coincident_site_groups(positions).iter().enumerate() {
        for &j in group {
            sum += weights[i] * weights[j] * symmetric_coeff(coeff, i, j);
        }
    }
    sum
}

fn coincident_site_groups(positions: &[Vec3]) -> Vec<Vec<usize>> {
    let n = positions.len();
    let mut groups = vec![Vec::new(); n];
    for (i, group) in groups.iter_mut().enumerate() {
        for j in 0..n {
            if (positions[i] - positions[j]).norm2() <= DIST_EPS * DIST_EPS {
                group.push(j);
            }
        }
    }
    groups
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

    /// A cell periodic along z with `vacuum` bohr of empty space either side.
    fn wire_system(period: f64, vacuum: f64, atoms: Vec<Atom>) -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(vacuum, 0.0, 0.0),
                Vec3::new(0.0, vacuum, 0.0),
                Vec3::new(0.0, 0.0, period),
            ),
            [false, false, true],
        )
        .unwrap();
        PeriodicSystem::new(atoms, Some(lattice))
    }

    /// Nothing on the axis, nothing symmetric: every derivative component is
    /// non-zero, so a finite-difference check cannot pass by accident.
    fn asymmetric_wire(vacuum: f64) -> (PeriodicSystem, [f64; 4]) {
        let atoms = vec![
            Atom {
                z: 8,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(1.31, 0.42, 0.97),
            },
            Atom {
                z: 1,
                position: Vec3::new(-0.77, 1.05, 2.31),
            },
            Atom {
                z: 6,
                position: Vec3::new(0.35, -1.22, 3.44),
            },
        ];
        (
            wire_system(5.3, vacuum, atoms),
            [-0.62, 0.31, 0.24, 0.07],
        )
    }

    #[test]
    fn the_slab_neutral_difference_matrix_matches_the_column_by_column_form() {
        // The one-pass build replaced `nat` full slab-Ewald evaluations. This
        // is the definition it replaced, kept here as the reference.
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(11.0, 0.0, 0.0),
                Vec3::new(1.3, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 34.0),
            ),
            [true, true, false],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![
                Atom { z: 8, position: Vec3::new(0.0, 0.0, 0.0) },
                Atom { z: 1, position: Vec3::new(1.4, 0.3, 1.1) },
                Atom { z: 1, position: Vec3::new(-0.7, 1.2, -0.9) },
                Atom { z: 6, position: Vec3::new(3.1, 4.4, 2.7) },
                Atom { z: 7, position: Vec3::new(5.5, 2.2, -2.3) },
            ],
            Some(lattice),
        );
        let ewald = EwaldOptions::from_real_cutoff(24.0);
        let pbc = PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::Reject,
        };
        let nat = system.atoms.len();
        for reference in 0..nat {
            let fast =
                ewald_coulomb_neutral_difference_matrix(&system, ewald, pbc, reference).unwrap();
            let mut worst: f64 = 0.0;
            let mut charges = vec![0.0_f64; nat];
            for j in 0..nat {
                if j == reference {
                    continue;
                }
                charges[j] = 1.0;
                charges[reference] = -1.0;
                let pot = ewald_coulomb_potential(&system, &charges, ewald, pbc).unwrap();
                for i in 0..nat {
                    worst = worst.max((fast[i][j] - pot[i]).abs());
                }
                charges[j] = 0.0;
                charges[reference] = 0.0;
            }
            assert!(
                worst < 1.0e-12,
                "reference {reference}: one-pass slab matrix differs by {worst:e}"
            );
        }
    }
    #[test]
    fn the_wire_sum_reproduces_the_one_dimensional_madelung_constant() {
        // Alternating unit charges spaced `a` apart: the exact energy of the
        // two-ion cell is -2 ln 2 / a, with no free parameter anywhere.
        for &a in &[1.7_f64, 2.5, 4.0] {
            let system = wire_system(
                2.0 * a,
                40.0,
                vec![
                    Atom {
                        z: 11,
                        position: Vec3::zero(),
                    },
                    Atom {
                        z: 17,
                        position: Vec3::new(0.0, 0.0, a),
                    },
                ],
            );
            let charges = [1.0, -1.0];
            let energy = ewald_coulomb_energy_wire(&system, &charges, 2).unwrap();
            let want = -2.0 * (2.0_f64).ln() / a;
            assert!(
                (energy.total - want).abs() < 1.0e-13 * want.abs(),
                "a = {a}: got {:.16e}, want {want:.16e}",
                energy.total
            );
        }
    }

    #[test]
    fn the_wire_sum_does_not_move_with_the_vacuum_padding() {
        // The point of a 1D sum: growing the two non-periodic axes must change
        // nothing at all.  A 3D Ewald applied to a wire would drift here,
        // because the images in the vacuum directions are still there.
        let (reference, charges) = asymmetric_wire(30.0);
        let base = ewald_coulomb_energy_wire(&reference, &charges, 2).unwrap();
        let base_forces = ewald_coulomb_forces_stress_wire(&reference, &charges, 2).unwrap();
        for &vacuum in &[60.0_f64, 120.0, 480.0] {
            let (system, _) = asymmetric_wire(vacuum);
            let energy = ewald_coulomb_energy_wire(&system, &charges, 2).unwrap();
            assert!(
                (energy.total - base.total).abs() < 1.0e-14,
                "vacuum {vacuum}: {:.16e} vs {:.16e}",
                energy.total,
                base.total
            );
            let derivative = ewald_coulomb_forces_stress_wire(&system, &charges, 2).unwrap();
            for (f, g) in derivative.forces.iter().zip(base_forces.forces.iter()) {
                assert!((f.x - g.x).abs() < 1.0e-14);
                assert!((f.y - g.y).abs() < 1.0e-14);
                assert!((f.z - g.z).abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn the_wire_sum_ignores_the_ewald_settings_because_it_has_none() {
        // There is no splitting parameter and no truncation, so two Ewald
        // configurations that disagree by an order of magnitude have to give
        // bit-identical answers through the dispatch.
        let (system, charges) = asymmetric_wire(40.0);
        let pbc = PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::Reject,
        };
        let tight = EwaldOptions {
            alpha: 0.1,
            real_cutoff: 8.0,
            reciprocal_cutoff: 0.9,
        };
        let loose = EwaldOptions {
            alpha: 0.9,
            real_cutoff: 60.0,
            reciprocal_cutoff: 12.0,
        };
        let a = ewald_coulomb_energy(&system, &charges, tight, pbc).unwrap();
        let b = ewald_coulomb_energy(&system, &charges, loose, pbc).unwrap();
        assert_eq!(a.total, b.total);
        assert_eq!(a.real, b.real);
        assert_eq!(a.self_energy, b.self_energy);
        assert_eq!(a.reciprocal, 0.0);
    }

    #[test]
    fn the_wire_potential_is_the_charge_derivative_of_the_wire_energy() {
        // V_i = dE/dq_i.  Charge neutrality has to be preserved by the
        // displacement, so the derivative is taken along q_i - q_j.
        let (system, charges) = asymmetric_wire(40.0);
        let potentials = ewald_coulomb_potential_wire(&system, &charges, 2).unwrap();
        let h = 1.0e-6;
        for j in 1..charges.len() {
            let mut plus = charges;
            let mut minus = charges;
            plus[0] += h;
            plus[j] -= h;
            minus[0] -= h;
            minus[j] += h;
            let fd = (ewald_coulomb_energy_wire(&system, &plus, 2).unwrap().total
                - ewald_coulomb_energy_wire(&system, &minus, 2)
                    .unwrap()
                    .total)
                / (2.0 * h);
            let analytic = potentials[0] - potentials[j];
            assert!(
                (fd - analytic).abs() < 1.0e-8,
                "j = {j}: fd {fd:.12e} vs analytic {analytic:.12e}"
            );
        }
    }

    #[test]
    fn wire_forces_match_finite_differences() {
        let (system, charges) = asymmetric_wire(40.0);
        let analytic = ewald_coulomb_forces_stress_wire(&system, &charges, 2).unwrap();
        assert!((analytic.energy - ewald_coulomb_energy_wire(&system, &charges, 2).unwrap().total).abs() < 1.0e-13);
        let h = 1.0e-6;
        for i in 0..system.atoms.len() {
            for c in 0..3 {
                let shift = |s: f64| {
                    let mut atoms = system.atoms.clone();
                    let mut p = atoms[i].position.to_array();
                    p[c] += s;
                    atoms[i].position = Vec3::new(p[0], p[1], p[2]);
                    PeriodicSystem::new(atoms, system.lattice.clone())
                };
                let ep = ewald_coulomb_energy_wire(&shift(h), &charges, 2)
                    .unwrap()
                    .total;
                let em = ewald_coulomb_energy_wire(&shift(-h), &charges, 2)
                    .unwrap()
                    .total;
                let fd = -(ep - em) / (2.0 * h);
                let got = analytic.forces[i].to_array()[c];
                assert!(
                    (fd - got).abs() < 1.0e-8,
                    "atom {i} component {c}: fd {fd:.12e} vs analytic {got:.12e}"
                );
            }
        }
    }

    #[test]
    fn wire_strain_derivative_matches_finite_differences_in_every_component() {
        // Every component, not just the axial one: the transverse response is
        // real (squeezing a wire sideways changes its electrostatics), and it
        // is what would be silently wrong if `d psi / d a` were dropped.
        let (system, charges) = asymmetric_wire(40.0);
        let analytic = ewald_coulomb_forces_stress_wire(&system, &charges, 2).unwrap();
        let h = 1.0e-6;
        let lattice = system.lattice.as_ref().unwrap();
        for a in 0..3 {
            for b in 0..3 {
                let strained = |s: f64| {
                    let apply = |v: Vec3| {
                        let x = v.to_array();
                        let mut y = x;
                        y[a] += s * x[b];
                        Vec3::new(y[0], y[1], y[2])
                    };
                    let cell = Mat3::from_columns(
                        apply(lattice.cell.col[0]),
                        apply(lattice.cell.col[1]),
                        apply(lattice.cell.col[2]),
                    );
                    let atoms = system
                        .atoms
                        .iter()
                        .map(|atom| Atom {
                            z: atom.z,
                            position: apply(atom.position),
                        })
                        .collect::<Vec<_>>();
                    PeriodicSystem::new(
                        atoms,
                        Some(Lattice::new(cell, lattice.periodic).unwrap()),
                    )
                };
                let ep = ewald_coulomb_energy_wire(&strained(h), &charges, 2)
                    .unwrap()
                    .total;
                let em = ewald_coulomb_energy_wire(&strained(-h), &charges, 2)
                    .unwrap()
                    .total;
                let fd = (ep - em) / (2.0 * h);
                assert!(
                    (fd - analytic.strain_derivative[a][b]).abs() < 1.0e-7,
                    "eps[{a}][{b}]: fd {fd:.12e} vs analytic {:.12e}",
                    analytic.strain_derivative[a][b]
                );
            }
        }
    }

    #[test]
    fn a_charged_wire_is_refused_with_or_without_a_background() {
        let system = wire_system(
            4.0,
            40.0,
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
        );
        let charges = [0.6, 0.0];
        for charged_cell in [
            ChargedCellTreatment::Reject,
            ChargedCellTreatment::UniformNeutralizingBackground,
        ] {
            let pbc = PeriodicElectrostatics {
                boundary: ElectrostaticBoundary::Conducting,
                charged_cell,
            };
            let ewald = EwaldOptions::from_real_cutoff(30.0);
            let err = ewald_coulomb_energy(&system, &charges, ewald, pbc).unwrap_err();
            let text = format!("{err}");
            assert!(text.contains("neutral cell"), "{text}");
            assert!(
                ewald_coulomb_potential(&system, &charges, ewald, pbc).is_err(),
                "the potential has to refuse too"
            );
            assert!(ewald_coulomb_forces_stress(&system, &charges, ewald, pbc).is_err());
        }
    }

    #[test]
    fn the_wire_dispatch_reports_its_periodic_axis() {
        for axis in 0..3 {
            let mut periodic = [false; 3];
            periodic[axis] = true;
            let mut columns = [
                Vec3::new(30.0, 0.0, 0.0),
                Vec3::new(0.0, 30.0, 0.0),
                Vec3::new(0.0, 0.0, 30.0),
            ];
            columns[axis] = columns[axis] * (5.0 / 30.0);
            let lattice =
                Lattice::new(Mat3::from_columns(columns[0], columns[1], columns[2]), periodic)
                    .unwrap();
            assert_eq!(
                periodic_dimensionality(Some(&lattice)),
                PeriodicDimensionality::OneD {
                    periodic_axis: axis
                }
            );
        }
    }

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
