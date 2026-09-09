// SPDX-License-Identifier: GPL-3.0-or-later
//! Frozen-multipole anisotropic electrostatics (AES) Cartesian Hessian:
//! the molecular/direct block plus the periodic real-space, reciprocal-space
//! and slab-surface Ewald contributions, all differentiated in forward mode.

use crate::cutoff::SmoothCutoff;
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, Gfn2PbcModel};
use crate::multipole::AtomicMultipole;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

use super::d4::{
    add_aes_damping_local_chain_terms, add_aes_displacement_local_chain_terms, coordination_jets,
    jet_positions, smooth_switch_local, Jet2, Local2,
};
use super::{fill_hessian_phases, DIST_EPS};

// Kernel sign conventions are shared with the production AES energy
// (aes.rs::accumulate_pair_with_kernels); a locally re-derived q-theta
// coefficient here once carried the wrong sign and inverted the entire
// frozen q-theta Hessian block.
use crate::aes::{AES_QTHETA_COEFF, AES_REAL_MUMU_SIGN};

pub fn aes_frozen_multipole_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
) -> Result<Matrix> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {nat} atoms",
            multipoles.len()
        )));
    }
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {}
        PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => {
            return periodic_aes_frozen_multipole_hessian(system, model, multipoles);
        }
    }
    if nat == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let ndim = 3 * nat;
    let coords = jet_positions(system);
    let damping = model.params.multipole_damping()?;
    let effective_cutoff = model.cutoffs.aes;
    let no_cutoff_molecule =
        system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite());
    if (effective_cutoff <= 0.0 || !effective_cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "direct AES analytic Hessian cutoff must be positive for periodic systems".to_string(),
        ));
    }
    let cn_cutoff = if no_cutoff_molecule {
        0.0
    } else {
        effective_cutoff.max(30.0)
    };
    let cn = coordination_jets(&model.params, system, &coords, cn_cutoff, 0.0, 16.0)?;
    let radii = system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            multipole_damping_radius_jet(
                &model.params,
                i,
                atom.z,
                &cn[i],
                damping.shift,
                damping.kexp,
                damping.rmax,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut hessian = Matrix::zeros(ndim, ndim);
    for_each_directed_short_range_pair(system, effective_cutoff, |pair| {
        let rvec = pair.dr * -1.0;
        let local = aes_pair_energy_local(
            rvec,
            multipoles[pair.i],
            multipoles[pair.j],
            radii[pair.i].value,
            radii[pair.j].value,
            damping.dmp3,
            damping.dmp5,
        )
        .scale(0.5);
        add_aes_damping_local_chain_terms(
            &mut hessian,
            &local,
            pair.i,
            pair.j,
            &radii[pair.i],
            &radii[pair.j],
        )?;
        Ok(())
    })?;
    Ok(hessian)
}

fn periodic_aes_frozen_multipole_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
) -> Result<Matrix> {
    let _profile = crate::profile::scope("hessian.aes_periodic.total");
    let nat = system.atoms.len();
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("periodic frozen AES Hessian requested without lattice".to_string())
    })?;
    if nat == 0 {
        return Ok(Matrix::zeros(0, 0));
    }

    let dim = periodic_dimensionality(system.lattice.as_ref());
    let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    if total_charge.abs() > 1.0e-8 {
        match (dim, model.pbc_electrostatics.charged_cell) {
            (
                PeriodicDimensionality::ThreeD,
                ChargedCellTreatment::UniformNeutralizingBackground,
            ) => {}
            (
                PeriodicDimensionality::TwoD { .. },
                ChargedCellTreatment::UniformNeutralizingBackground,
            ) => {}
            _ => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "periodic frozen AES Hessian requires neutral fixed multipole charges unless charged-cell background is enabled; total charge = {total_charge:.8e}"
                )));
            }
        }
    }
    let eval_system = match dim {
        PeriodicDimensionality::ThreeD => system.clone(),
        PeriodicDimensionality::TwoD { .. } => fully_periodic_clone_for_hessian(system)?,
        _ => {
            return Err(Gfn2Error::InvalidInput(
                "periodic AES Hessian requires 2D slab or 3D periodicity".to_string(),
            ))
        }
    };
    let ndim = 3 * nat;
    let coords = jet_positions(system);
    let mut energy = Jet2::constant(0.0, ndim);

    if !hessian_aes_section_disabled_any(&["REAL"]) {
        let _profile = crate::profile::scope("hessian.aes_periodic.real");
        add_periodic_aes_real_energy_jet(&eval_system, model, multipoles, &coords, &mut energy)?;
    }
    if !hessian_aes_section_disabled_any(&["RECIP", "RECIPROCAL"]) {
        let _profile = crate::profile::scope("hessian.aes_periodic.recip");
        add_periodic_aes_reciprocal_energy_jet(
            &eval_system,
            model,
            multipoles,
            &coords,
            &mut energy,
        )?;
    }
    if let PeriodicDimensionality::TwoD { nonperiodic_axis } = dim {
        if !hessian_aes_section_disabled_any(&["SURFACE"]) {
            let _profile = crate::profile::scope("hessian.aes_periodic.surface");
            add_slab_aes_surface_energy_jet(
                system,
                lattice,
                nonperiodic_axis,
                multipoles,
                &coords,
                model.pbc_electrostatics.charged_cell,
                &mut energy,
            )?;
        }
    }
    if !hessian_aes_section_disabled_any(&["DAMPING"]) {
        let _profile = crate::profile::scope("hessian.aes_periodic.damping");
        add_periodic_aes_damping_energy_jet(system, model, multipoles, &coords, &mut energy)?;
    }

    Matrix::from_vec(ndim, ndim, energy.hess)
}

// pub(crate) for the module split
pub(crate) fn fully_periodic_clone_for_hessian(system: &PeriodicSystem) -> Result<PeriodicSystem> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("slab AES Hessian needs a lattice".to_string()))?;
    Ok(PeriodicSystem::new(
        system.atoms.clone(),
        Some(crate::lattice::Lattice::new(
            lattice.cell,
            [true, true, true],
        )?),
    ))
}

fn add_periodic_aes_real_energy_jet(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
    _coords: &[[Jet2; 3]],
    energy: &mut Jet2,
) -> Result<()> {
    let mut hessian = Matrix::from_vec(energy.n, energy.n, energy.hess.clone())?;
    for_each_directed_short_range_pair(system, model.ewald.real_cutoff, |pair| {
        let rvec = pair.dr * -1.0;
        let local = aes_pair_kernel_energy_local(
            local_displacement_vars::<3>(rvec),
            multipoles[pair.i],
            multipoles[pair.j],
            &Local2::<3>::constant(1.0),
            &Local2::<3>::constant(1.0),
            model.ewald.alpha,
        )
        .scale(0.5);
        add_aes_displacement_local_chain_terms(&mut hessian, &local, pair.i, pair.j);
        Ok(())
    })?;
    energy.hess.copy_from_slice(hessian.as_slice());
    Ok(())
}

fn add_periodic_aes_damping_energy_jet(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
    coords: &[[Jet2; 3]],
    energy: &mut Jet2,
) -> Result<()> {
    let damping = model.params.multipole_damping()?;
    let cutoff = if model.cutoffs.aes.is_finite() && model.cutoffs.aes > 0.0 {
        model.cutoffs.aes.max(1.0e-8)
    } else {
        model.ewald.real_cutoff.max(1.0e-8)
    };
    let cn = coordination_jets(&model.params, system, coords, cutoff.max(30.0), 0.0, 16.0)?;
    let radii = system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            multipole_damping_radius_jet(
                &model.params,
                i,
                atom.z,
                &cn[i],
                damping.shift,
                damping.kexp,
                damping.rmax,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let switch = pbc_aes_switch_for_hessian(system, cutoff)?;
    let mut hessian = Matrix::from_vec(energy.n, energy.n, energy.hess.clone())?;
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        let rvec = pair.dr * -1.0;
        let local = aes_pair_damping_energy_local(
            rvec,
            multipoles[pair.i],
            multipoles[pair.j],
            radii[pair.i].value,
            radii[pair.j].value,
            damping.dmp3,
            damping.dmp5,
            switch,
            pair.r,
        )
        .scale(0.5);
        if local.value == 0.0
            && local.grad.iter().all(|v| *v == 0.0)
            && local.hess.iter().flatten().all(|v| *v == 0.0)
        {
            return Ok(());
        }
        add_aes_damping_local_chain_terms(
            &mut hessian,
            &local,
            pair.i,
            pair.j,
            &radii[pair.i],
            &radii[pair.j],
        )?;
        Ok(())
    })?;
    energy.hess.copy_from_slice(hessian.as_slice());
    Ok(())
}

fn add_periodic_aes_reciprocal_energy_jet(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
    _coords: &[[Jet2; 3]],
    energy: &mut Jet2,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("AES reciprocal Hessian requested without lattice".to_string())
    })?;
    let volume = lattice.volume();
    let mut phases = Vec::new();
    for (_hkl, g) in lattice.reciprocal_vectors_within(model.ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff =
            (2.0 * PI / volume) * (-g2 / (4.0 * model.ewald.alpha * model.ewald.alpha)).exp() / g2;
        fill_hessian_phases(system, g, &mut phases);
        for i in 0..multipoles.len() {
            let mi = multipoles[i];
            let kgmu_i = g.dot(mi.dipole);
            let kqk_i = mi.quadrupole.contract_vecs(g, g);
            for (j, mj) in multipoles.iter().copied().enumerate().skip(i + 1) {
                let (ci, si) = phases[i];
                let (cj, sj) = phases[j];
                let sin_phase = si * cj - ci * sj;
                let cos_phase = ci * cj + si * sj;
                let kgmu_j = g.dot(mj.dipole);
                let kqk_j = mj.quadrupole.contract_vecs(g, g);
                let qmu_scale = 2.0 * coeff * (mi.charge * kgmu_j - mj.charge * kgmu_i);
                let mumu_scale = 2.0 * coeff * kgmu_i * kgmu_j;
                let qtheta_scale =
                    2.0 * coeff * AES_QTHETA_COEFF * (mi.charge * kqk_j + mj.charge * kqk_i);
                let cos_scale = mumu_scale + qtheta_scale;
                energy.value += qmu_scale * sin_phase + cos_scale * cos_phase;
                let first = qmu_scale * cos_phase - cos_scale * sin_phase;
                let second = -qmu_scale * sin_phase - cos_scale * cos_phase;
                add_reciprocal_phase_derivatives(energy, i, j, g, first, second);
            }
        }
    }
    Ok(())
}

fn add_reciprocal_phase_derivatives(
    energy: &mut Jet2,
    i: usize,
    j: usize,
    g: Vec3,
    first: f64,
    second: f64,
) {
    let gv = g.to_array();
    for a in 0..3 {
        energy.grad[3 * i + a] += first * gv[a];
        energy.grad[3 * j + a] -= first * gv[a];
        for b in 0..3 {
            let block = second * gv[a] * gv[b];
            let ia = 3 * i + a;
            let ib = 3 * i + b;
            let ja = 3 * j + a;
            let jb = 3 * j + b;
            energy.hess[ia * energy.n + ib] += block;
            energy.hess[ja * energy.n + jb] += block;
            energy.hess[ia * energy.n + jb] -= block;
            energy.hess[ja * energy.n + ib] -= block;
        }
    }
}

fn add_slab_aes_surface_energy_jet(
    system: &PeriodicSystem,
    lattice: &crate::lattice::Lattice,
    nonperiodic_axis: usize,
    multipoles: &[AtomicMultipole],
    coords: &[[Jet2; 3]],
    charged_cell: ChargedCellTreatment,
    energy: &mut Jet2,
) -> Result<()> {
    let normal = slab_normal_for_hessian(lattice, nonperiodic_axis)?;
    let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    let background_center = if total_charge.abs() > 1.0e-8
        && charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
    {
        let center = (lattice.cell.col[0] + lattice.cell.col[1] + lattice.cell.col[2]) * 0.5;
        normal * normal.dot(center)
    } else {
        Vec3::zero()
    };
    let mut mn = Jet2::constant(0.0, energy.n);
    for (i, m) in multipoles.iter().enumerate() {
        let local = coords[i][0]
            .scale(normal.x * m.charge)
            .add(&coords[i][1].scale(normal.y * m.charge))
            .add(&coords[i][2].scale(normal.z * m.charge))
            .add_const(-m.charge * normal.dot(background_center))
            .add_const(normal.dot(m.dipole));
        mn = mn.add(&local);
    }
    let pref = 2.0 * PI
        / system
            .lattice
            .as_ref()
            .ok_or_else(|| {
                Gfn2Error::InvalidInput("slab surface Hessian needs lattice".to_string())
            })?
            .volume();
    *energy = energy.add(&mn.mul(&mn).scale(pref));
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn slab_normal_for_hessian(
    lattice: &crate::lattice::Lattice,
    nonperiodic_axis: usize,
) -> Result<Vec3> {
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

fn pbc_aes_switch_for_hessian(
    system: &PeriodicSystem,
    cutoff: f64,
) -> Result<Option<SmoothCutoff>> {
    if system.lattice.is_none() {
        return Ok(None);
    }
    let width = crate::defaults::cached_env("GFN2_PBC_AES_SWITCH_WIDTH", |v| {
        v.and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(crate::aes::DEFAULT_PBC_AES_SWITCH_WIDTH)
            .max(0.0)
    });
    if width <= 0.0 {
        return Ok(None);
    }
    Ok(Some(SmoothCutoff::new(cutoff, width.min(0.25 * cutoff))?))
}

/// Cached per section name: this sits on the per-Hessian-block AES path and
/// an uncached `env::var` serializes every worker on the process environment
/// lock (see [`crate::defaults::cached_by_key`]). This shares cache entries
/// with `aes::aes_section_disabled` on purpose - same key, same type, same
/// `GFN2_AES_DISABLE_*` predicate, so one entry correctly serves both.
fn hessian_aes_section_disabled_any(names: &[&'static str]) -> bool {
    names.iter().any(|name| {
        crate::defaults::cached_by_key(name, || {
            std::env::var(format!("GFN2_AES_DISABLE_{name}"))
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
                .unwrap_or(false)
        })
    })
}

// pub(crate) for the module split
pub(crate) fn multipole_damping_radius_jet(
    params: &crate::params::Gfn2Parameters,
    atom_index: usize,
    z: u8,
    cn: &Jet2,
    shift: f64,
    kexp: f64,
    rmax: f64,
) -> Result<Jet2> {
    let base = params.multipole_radius_for_atom(atom_index, z)?;
    let vcn = params.multipole_valence_cn_for_atom(atom_index, z)?;
    let t = cn.add_const(-vcn - shift).scale(-kexp).exp();
    Ok(t.add_const(1.0).recip().scale(rmax - base).add_const(base))
}

fn local_displacement_vars<const N: usize>(rvec: Vec3) -> [Local2<N>; 3] {
    [
        Local2::variable(rvec.x, 0),
        Local2::variable(rvec.y, 1),
        Local2::variable(rvec.z, 2),
    ]
}

// pub(crate) for the module split
pub(crate) fn aes_pair_energy_local(
    rvec: Vec3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    ri0: f64,
    rj0: f64,
    dmp3: f64,
    dmp5: f64,
) -> Local2<5> {
    let vars = local_displacement_vars::<5>(rvec);
    let ri = Local2::<5>::variable(ri0, 3);
    let rj = Local2::<5>::variable(rj0, 4);
    let r = local_norm3(&vars);
    let f3 = aes_radial_damping_local(&r, &ri, &rj, dmp3);
    let f5 = aes_radial_damping_local(&r, &ri, &rj, dmp5);
    aes_pair_kernel_energy_local(vars, mi, mj, &f3, &f5, 0.0)
}

fn aes_pair_damping_energy_local(
    rvec: Vec3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    ri0: f64,
    rj0: f64,
    dmp3: f64,
    dmp5: f64,
    switch: Option<SmoothCutoff>,
    base_r: f64,
) -> Local2<5> {
    let vars = local_displacement_vars::<5>(rvec);
    let ri = Local2::<5>::variable(ri0, 3);
    let rj = Local2::<5>::variable(rj0, 4);
    let r = local_norm3(&vars);
    let mut sw = Local2::<5>::constant(1.0);
    if let Some(s) = switch {
        sw = smooth_switch_local(s, base_r, &r);
        if sw.value == 0.0 {
            return Local2::<5>::constant(0.0);
        }
    }
    let f3 = aes_radial_damping_local(&r, &ri, &rj, dmp3)
        .add_const(-1.0)
        .mul(&sw);
    let f5 = aes_radial_damping_local(&r, &ri, &rj, dmp5)
        .add_const(-1.0)
        .mul(&sw);
    aes_pair_kernel_energy_local(vars, mi, mj, &f3, &f5, 0.0)
}

fn aes_pair_kernel_energy_local<const N: usize>(
    rvec: [Local2<N>; 3],
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    f3: &Local2<N>,
    f5: &Local2<N>,
    alpha: f64,
) -> Local2<N> {
    let (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz) = screened_grad_hessian_local(&rvec, alpha);
    // Antisymmetric charge-dipole (q_j*mu_i - q_i*mu_j) to match the AES energy in
    // aes.rs::accumulate_pair_with_kernels; the symmetric form cancels over the
    // directed (i,j)/(j,i) pairs and silently drops the charge-dipole contribution.
    let qmu = gx
        .scale(mj.charge * mi.dipole.x - mi.charge * mj.dipole.x)
        .add(&gy.scale(mj.charge * mi.dipole.y - mi.charge * mj.dipole.y))
        .add(&gz.scale(mj.charge * mi.dipole.z - mi.charge * mj.dipole.z));
    let mumu = hessian_bilinear_local(&hxx, &hxy, &hyy, &hxz, &hyz, &hzz, mi.dipole, mj.dipole)
        .scale(AES_REAL_MUMU_SIGN);
    let theta_j =
        quadrupole_hessian_contract_local(mj.quadrupole, &hxx, &hxy, &hyy, &hxz, &hyz, &hzz);
    let theta_i =
        quadrupole_hessian_contract_local(mi.quadrupole, &hxx, &hxy, &hyy, &hxz, &hyz, &hzz);
    let qtheta = theta_j
        .scale(AES_QTHETA_COEFF * mi.charge)
        .add(&theta_i.scale(AES_QTHETA_COEFF * mj.charge));
    qmu.mul(f3).add(&mumu.add(&qtheta).mul(f5))
}

fn local_norm3<const N: usize>(rvec: &[Local2<N>; 3]) -> Local2<N> {
    rvec[0]
        .mul(&rvec[0])
        .add(&rvec[1].mul(&rvec[1]))
        .add(&rvec[2].mul(&rvec[2]))
        .sqrt()
}

fn screened_grad_hessian_local<const N: usize>(
    rvec: &[Local2<N>; 3],
    alpha: f64,
) -> (
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
    Local2<N>,
) {
    let x = &rvec[0];
    let y = &rvec[1];
    let z = &rvec[2];
    let r = local_norm3(rvec);
    let inv_r = r.recip();
    let inv_r2 = inv_r.mul(&inv_r);
    let inv_r3 = inv_r2.mul(&inv_r);
    let erfcv = r.erfc_scaled(alpha);
    let expf = r.mul(&r).scale(-(alpha * alpha)).exp();
    let c = 2.0 * alpha / PI.sqrt();
    let fp = erfcv
        .mul(&inv_r2)
        .scale(-1.0)
        .sub(&expf.mul(&inv_r).scale(c));
    let fpp = erfcv
        .mul(&inv_r3)
        .scale(2.0)
        .add(&expf.mul(&inv_r2).scale(2.0 * c))
        .add(&expf.scale(2.0 * c * alpha * alpha));
    let common = fpp.sub(&fp.mul(&inv_r)).mul(&inv_r2);
    let diag = fp.mul(&inv_r);
    let gx = x.mul(&diag);
    let gy = y.mul(&diag);
    let gz = z.mul(&diag);
    let hxx = common.mul(x).mul(x).add(&diag);
    let hyy = common.mul(y).mul(y).add(&diag);
    let hzz = common.mul(z).mul(z).add(&diag);
    let hxy = common.mul(x).mul(y);
    let hxz = common.mul(x).mul(z);
    let hyz = common.mul(y).mul(z);
    (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz)
}

fn hessian_bilinear_local<const N: usize>(
    hxx: &Local2<N>,
    hxy: &Local2<N>,
    hyy: &Local2<N>,
    hxz: &Local2<N>,
    hyz: &Local2<N>,
    hzz: &Local2<N>,
    a: Vec3,
    b: Vec3,
) -> Local2<N> {
    hxx.scale(a.x * b.x)
        .add(&hyy.scale(a.y * b.y))
        .add(&hzz.scale(a.z * b.z))
        .add(&hxy.scale(a.x * b.y + a.y * b.x))
        .add(&hxz.scale(a.x * b.z + a.z * b.x))
        .add(&hyz.scale(a.y * b.z + a.z * b.y))
}

fn quadrupole_hessian_contract_local<const N: usize>(
    q: crate::multipole::Quadrupole,
    hxx: &Local2<N>,
    hxy: &Local2<N>,
    hyy: &Local2<N>,
    hxz: &Local2<N>,
    hyz: &Local2<N>,
    hzz: &Local2<N>,
) -> Local2<N> {
    hxx.scale(q.xx)
        .add(&hyy.scale(q.yy))
        .add(&hzz.scale(q.zz))
        .add(&hxy.scale(2.0 * q.xy))
        .add(&hxz.scale(2.0 * q.xz))
        .add(&hyz.scale(2.0 * q.yz))
}

fn aes_radial_damping_local<const N: usize>(
    r: &Local2<N>,
    ri: &Local2<N>,
    rj: &Local2<N>,
    dmp: f64,
) -> Local2<N> {
    ri.add(rj)
        .scale(0.5)
        .mul(&r.recip())
        .powf(dmp)
        .scale(6.0)
        .add_const(1.0)
        .recip()
}
