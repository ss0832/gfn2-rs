// SPDX-License-Identifier: GPL-3.0-or-later
//! Shell-resolved isotropic electrostatics (IES) second derivatives: the direct
//! molecular kernel plus the 1D/2D/3D periodic Ewald, slab and r^3-tail kernels.

use crate::basis::{BasisSet, BasisShell};
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{
    atom_r3_coefficient, klopman_ohno_gamma, klopman_ohno_gamma_derivatives, ChargedCellTreatment,
    ElectrostaticBoundary, Gfn2PbcModel, PeriodicElectrostatics,
};
use crate::pairlist::for_each_unique_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

use super::aes::{fully_periodic_clone_for_hessian, slab_normal_for_hessian};
use super::classical::{
    add_reciprocal_weighted_cos_hessian, add_vacuum_surface_scc_hessian, reciprocal_pair_weights,
    ReciprocalPairWeight,
};
use super::{add_central_pair_block, fill_hessian_phases, screened_coulomb_derivatives, DIST_EPS};

pub fn shell_resolved_ies_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<(f64, Matrix)> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} shell charges for {} basis shells",
            shell_charges.len(),
            basis.shells.len()
        )));
    }
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {
            shell_resolved_ies_hessian_direct(system, model, basis, shell_charges)
        }
        PeriodicDimensionality::ThreeD => {
            shell_resolved_ies_hessian_3d(system, model, basis, shell_charges)
        }
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            shell_resolved_ies_hessian_2d(system, model, basis, shell_charges, nonperiodic_axis)
        }
    }
}

fn shell_resolved_ies_hessian_direct(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<(f64, Matrix)> {
    let nat = system.atoms.len();
    let mut energy = onsite_shell_ies_energy(&model.params, basis, shell_charges)?;
    let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
    let atom_shells = shell_indices_by_atom(basis, nat);
    for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                let qq = shell_charges[ish] * shell_charges[jsh];
                if qq.abs() <= 1.0e-30 {
                    continue;
                }
                let (gamma, dgamma, d2gamma) =
                    shell_gamma_derivatives(&model.params, si, sj, pair.r)?;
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
            }
        }
        Ok(())
    })?;
    Ok((energy, hessian))
}

fn shell_resolved_ies_hessian_3d(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<(f64, Matrix)> {
    let _profile = crate::profile::scope("hessian.shell_ies_3d.total");
    let nat = system.atoms.len();
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "3D shell-resolved IES Hessian requested without a lattice".to_string(),
        )
    })?;
    let atom_charges = atom_charges_from_shells(nat, basis, shell_charges)?;
    let total_charge = atom_charges.iter().sum::<f64>();
    if total_charge.abs() > 1.0e-8 {
        match model.pbc_electrostatics.charged_cell {
            ChargedCellTreatment::Reject => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "3D shell-resolved IES Hessian needs a neutral cell unless charged-cell background is enabled; total charge = {total_charge:.8e}"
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
    let ndim = 3 * nat;
    let mut energy = onsite_shell_ies_energy(&model.params, basis, shell_charges)?;
    let mut hessian = Matrix::zeros(ndim, ndim);
    let alpha = model.ewald.alpha.max(1.0e-12);
    {
        let _profile = crate::profile::scope("hessian.shell_ies_3d.coulomb_real");
        for_each_unique_short_range_pair(system, model.ewald.real_cutoff, |pair| {
            let qq = atom_charges[pair.i] * atom_charges[pair.j];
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
        let _profile = crate::profile::scope("hessian.shell_ies_3d.coulomb_recip");
        let volume = lattice.volume();
        let mut phases = vec![(0.0_f64, 0.0_f64); nat];
        let pair_weights = reciprocal_pair_weights(&atom_charges, |_, _| Ok(1.0))?;
        for (_hkl, g) in lattice.reciprocal_vectors_within(model.ewald.reciprocal_cutoff, false) {
            let g2 = g.norm2();
            if g2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
            fill_hessian_phases(system, g, &mut phases);
            let mut re = 0.0;
            let mut im = 0.0;
            for (&q, &(c, s)) in atom_charges.iter().zip(phases.iter()) {
                re += q * c;
                im += q * s;
            }
            energy += coeff * (re * re + im * im);
            add_reciprocal_weighted_cos_hessian(&mut hessian, g, coeff, &pair_weights, &phases);
        }
    }
    energy += -alpha / PI.sqrt() * atom_charges.iter().map(|q| q * q).sum::<f64>();
    if model.pbc_electrostatics.charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
        && total_charge.abs() > 1.0e-8
    {
        energy += -PI * total_charge * total_charge / (2.0 * alpha * alpha * lattice.volume());
    }
    add_vacuum_surface_scc_hessian(system, &atom_charges, model, &mut energy, &mut hessian)?;

    let atom_shells = shell_indices_by_atom(basis, nat);
    let gexp = model.params.required_global("alphaj")?;
    let subtract_r3 = (gexp - 2.0).abs() <= 1.0e-10;
    {
        let _profile = crate::profile::scope("hessian.shell_ies_3d.ko_residual");
        for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
            let inv_r = if pair.r > DIST_EPS { 1.0 / pair.r } else { 0.0 };
            for &ish in &atom_shells[pair.i] {
                let si = &basis.shells[ish];
                for &jsh in &atom_shells[pair.j] {
                    let sj = &basis.shells[jsh];
                    let qq = shell_charges[ish] * shell_charges[jsh];
                    if qq.abs() <= 1.0e-30 {
                        continue;
                    }
                    let (gamma, dgamma, d2gamma) =
                        shell_gamma_derivatives(&model.params, si, sj, pair.r)?;
                    let coeff = if subtract_r3 {
                        shell_r3_coefficient_for_shells(&model.params, si, sj)?
                    } else {
                        0.0
                    };
                    let mut long = inv_r;
                    let mut dlong = -inv_r * inv_r;
                    let mut d2long = 2.0 * inv_r.powi(3);
                    if subtract_r3 {
                        long += coeff * inv_r.powi(3);
                        dlong += -3.0 * coeff * inv_r.powi(4);
                        d2long += 12.0 * coeff * inv_r.powi(5);
                    }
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
                }
            }
            Ok(())
        })?;
    }
    if subtract_r3 {
        add_shell_r3_tail_ies_hessian_3d(
            system,
            model,
            basis,
            shell_charges,
            &atom_shells,
            &mut energy,
            &mut hessian,
        )?;
    }
    Ok((energy, hessian))
}

fn shell_resolved_ies_hessian_2d(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
    nonperiodic_axis: usize,
) -> Result<(f64, Matrix)> {
    let _profile = crate::profile::scope("hessian.shell_ies_2d.total");
    let nat = system.atoms.len();
    let atom_charges = atom_charges_from_shells(nat, basis, shell_charges)?;
    let total_charge = atom_charges.iter().sum::<f64>();
    if total_charge.abs() > 1.0e-8
        && model.pbc_electrostatics.charged_cell == ChargedCellTreatment::Reject
    {
        return Err(Gfn2Error::InvalidInput(format!(
            "2D slab shell-resolved IES Hessian needs a neutral cell unless charged-cell background is enabled; total charge = {total_charge:.8e}"
        )));
    }
    let eval_system = fully_periodic_clone_for_hessian(system)?;
    let mut energy = onsite_shell_ies_energy(&model.params, basis, shell_charges)?;
    let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
    add_ewald_coulomb_hessian_3d_conducting(
        &eval_system,
        model,
        &atom_charges,
        PeriodicElectrostatics {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: model.pbc_electrostatics.charged_cell,
        },
        &mut energy,
        &mut hessian,
    )?;
    add_slab_yb_coulomb_hessian(
        system,
        &atom_charges,
        model,
        nonperiodic_axis,
        &mut energy,
        &mut hessian,
    )?;

    let atom_shells = shell_indices_by_atom(basis, nat);
    for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
        let inv_r = if pair.r > DIST_EPS { 1.0 / pair.r } else { 0.0 };
        for &ish in &atom_shells[pair.i] {
            let si = &basis.shells[ish];
            for &jsh in &atom_shells[pair.j] {
                let sj = &basis.shells[jsh];
                let qq = shell_charges[ish] * shell_charges[jsh];
                if qq.abs() <= 1.0e-30 {
                    continue;
                }
                let (gamma, dgamma, d2gamma) =
                    shell_gamma_derivatives(&model.params, si, sj, pair.r)?;
                let long = inv_r;
                let dlong = -inv_r * inv_r;
                let d2long = 2.0 * inv_r.powi(3);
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
            }
        }
        Ok(())
    })?;
    Ok((energy, hessian))
}

fn add_ewald_coulomb_hessian_3d_conducting(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    pbc: PeriodicElectrostatics,
    energy: &mut f64,
    hessian: &mut Matrix,
) -> Result<()> {
    let nat = system.atoms.len();
    if charges.len() != nat || hessian.rows() != 3 * nat || hessian.cols() != 3 * nat {
        return Err(Gfn2Error::InvalidInput(
            "3D Coulomb Hessian dimension mismatch".to_string(),
        ));
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("3D Coulomb Hessian requested without a lattice".to_string())
    })?;
    let total_charge = charges.iter().sum::<f64>();
    if total_charge.abs() > 1.0e-8 {
        match pbc.charged_cell {
            ChargedCellTreatment::Reject => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "3D Coulomb Hessian needs a neutral cell unless charged-cell background is enabled; total charge = {total_charge:.8e}"
                )));
            }
            ChargedCellTreatment::UniformNeutralizingBackground => {
                if pbc.boundary == ElectrostaticBoundary::VacuumSphere {
                    return Err(Gfn2Error::InvalidInput(
                        "vacuum-sphere surface Hessian is origin-dependent for charged cells"
                            .to_string(),
                    ));
                }
            }
        }
    }
    if charges.iter().all(|&q| q.abs() <= 1.0e-30) {
        return Ok(());
    }
    let alpha = model.ewald.alpha.max(1.0e-12);
    for_each_unique_short_range_pair(system, model.ewald.real_cutoff, |pair| {
        let qq = charges[pair.i] * charges[pair.j];
        let (value, d1, d2) = screened_coulomb_derivatives(pair.r, alpha);
        *energy += qq * value;
        if pair.i != pair.j {
            add_central_pair_block(hessian, pair.i, pair.j, pair.dr, pair.r, qq * d1, qq * d2);
        }
        Ok(())
    })?;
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
        *energy += coeff * (re * re + im * im);
        add_reciprocal_weighted_cos_hessian(hessian, g, coeff, &pair_weights, &phases);
    }
    *energy += -alpha / PI.sqrt() * charges.iter().map(|q| q * q).sum::<f64>();
    if pbc.charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
        && total_charge.abs() > 1.0e-8
    {
        *energy += -PI * total_charge * total_charge / (2.0 * alpha * alpha * volume);
    }
    Ok(())
}

fn add_slab_yb_coulomb_hessian(
    system: &PeriodicSystem,
    charges: &[f64],
    model: &Gfn2PbcModel,
    nonperiodic_axis: usize,
    energy: &mut f64,
    hessian: &mut Matrix,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("slab Coulomb Hessian requested without a lattice".to_string())
    })?;
    let normal = slab_normal_for_hessian(lattice, nonperiodic_axis)?;
    let total_charge = charges.iter().sum::<f64>();
    let background_center = if total_charge.abs() > 1.0e-8
        && model.pbc_electrostatics.charged_cell
            == ChargedCellTreatment::UniformNeutralizingBackground
    {
        let center = (lattice.cell.col[0] + lattice.cell.col[1] + lattice.cell.col[2]) * 0.5;
        normal * normal.dot(center)
    } else {
        Vec3::zero()
    };
    let dipole = charges
        .iter()
        .zip(system.atoms.iter())
        .map(|(&q, atom)| q * normal.dot(atom.position - background_center))
        .sum::<f64>();
    let volume = lattice.volume();
    *energy += 2.0 * PI * dipole * dipole / volume;
    let n = normal.to_array();
    let pref = 4.0 * PI / volume;
    for (i, &qi) in charges.iter().enumerate() {
        for (j, &qj) in charges.iter().enumerate() {
            let scale = pref * qi * qj;
            if scale.abs() <= 1.0e-30 {
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    hessian[(3 * i + a, 3 * j + b)] += scale * n[a] * n[b];
                }
            }
        }
    }
    Ok(())
}

fn onsite_shell_ies_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    let mut energy = 0.0;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                energy += 0.5
                    * shell_charges[i]
                    * shell_charges[j]
                    * shell_gamma_kernel(params, si, sj, 0.0)?;
            }
        }
    }
    Ok(energy)
}

fn shell_indices_by_atom(basis: &BasisSet, nat: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); nat];
    for (idx, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < nat {
            out[shell.atom_index].push(idx);
        }
    }
    out
}

fn atom_charges_from_shells(
    nat: usize,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    let mut atom_charges = vec![0.0_f64; nat];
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
    Ok(klopman_ohno_gamma(
        eta_i,
        eta_j,
        r,
        params.required_global("alphaj")?,
    ))
}

fn shell_gamma_derivatives(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
    r: f64,
) -> Result<(f64, f64, f64)> {
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let gexp = params.required_global("alphaj")?;
    if r <= DIST_EPS {
        return Ok((klopman_ohno_gamma(eta_i, eta_j, 0.0, gexp), 0.0, 0.0));
    }
    Ok(klopman_ohno_gamma_derivatives(eta_i, eta_j, r, gexp))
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

fn add_shell_r3_tail_ies_hessian_3d(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    shell_charges: &[f64],
    atom_shells: &[Vec<usize>],
    energy: &mut f64,
    hessian: &mut Matrix,
) -> Result<()> {
    let _profile = crate::profile::scope("hessian.shell_ies_3d.r3_tail");
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("shell r^-3 IES Hessian requested without lattice".to_string())
    })?;
    let alpha = model.ewald.alpha.max(1.0e-12);
    let nat = system.atoms.len();
    let mut atom_coeff = vec![vec![0.0_f64; nat]; nat];
    let mut shell_diag_self = vec![0.0_f64; nat];
    for (ish, si) in basis.shells.iter().enumerate() {
        let ai = si.atom_index;
        for (jsh, sj) in basis.shells.iter().enumerate() {
            let aj = sj.atom_index;
            let value = shell_charges[ish]
                * shell_charges[jsh]
                * shell_r3_coefficient_for_shells(&model.params, si, sj)?;
            atom_coeff[ai][aj] += value;
            if ish == jsh {
                shell_diag_self[ai] += value;
            }
        }
    }
    {
        let _profile = crate::profile::scope("hessian.shell_ies_3d.r3_real");
        for_each_unique_short_range_pair(system, model.ewald.real_cutoff, |pair| {
            let wc = shell_pair_coeff(
                pair.i,
                pair.j,
                atom_shells,
                basis,
                shell_charges,
                &model.params,
            )?;
            if wc.abs() <= 1.0e-30 {
                return Ok(());
            }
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
        let _profile = crate::profile::scope("hessian.shell_ies_3d.r3_recip");
        let volume = lattice.volume();
        let mut phases = vec![(0.0_f64, 0.0_f64); nat];
        let pair_weights = (0..nat)
            .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
            .filter_map(|(i, j)| {
                let weight = atom_coeff[i][j];
                (weight.abs() > 1.0e-30).then_some(ReciprocalPairWeight { i, j, weight })
            })
            .collect::<Vec<_>>();
        for (_hkl, g) in lattice.reciprocal_vectors_within(model.ewald.reciprocal_cutoff, false) {
            let g2 = g.norm2();
            if g2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            let pref = PI * crate::ko_ewald::expint_e1(g2 / (4.0 * alpha * alpha)) / volume;
            fill_hessian_phases(system, g, &mut phases);
            let mut structure = atom_coeff
                .iter()
                .enumerate()
                .map(|(i, row)| row[i])
                .sum::<f64>();
            for pair in &pair_weights {
                let (ci, si) = phases[pair.i];
                let (cj, sj) = phases[pair.j];
                structure += 2.0 * pair.weight * (ci * cj + si * sj);
            }
            *energy += pref * structure;
            add_reciprocal_weighted_cos_hessian(hessian, g, pref, &pair_weights, &phases);
        }
    }
    let self_energy_pref = -2.0 * alpha.powi(3) / (3.0 * PI.sqrt());
    for atom in 0..nat {
        *energy += self_energy_pref * (shell_diag_self[atom] - atom_coeff[atom][atom]);
    }
    Ok(())
}

fn shell_pair_coeff(
    atom_i: usize,
    atom_j: usize,
    atom_shells: &[Vec<usize>],
    basis: &BasisSet,
    shell_charges: &[f64],
    params: &Gfn2Parameters,
) -> Result<f64> {
    let mut coeff = 0.0;
    for &ish in &atom_shells[atom_i] {
        let si = &basis.shells[ish];
        for &jsh in &atom_shells[atom_j] {
            let sj = &basis.shells[jsh];
            coeff += shell_charges[ish]
                * shell_charges[jsh]
                * shell_r3_coefficient_for_shells(params, si, sj)?;
        }
    }
    Ok(coeff)
}
