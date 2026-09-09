// SPDX-License-Identifier: GPL-3.0-or-later
use crate::dispersion::{D4Options, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{
    ewald_coulomb_forces_stress, periodic_dimensionality,
    r3_pair_ewald_forces_stress_3d_with_coeff, PeriodicDimensionality,
};
use crate::math::Vec3;
use crate::model::{
    atom_r3_coefficient, klopman_ohno_gamma, klopman_ohno_gamma_derivatives, Gfn2PbcModel,
};
use crate::pairlist::for_each_unique_short_range_pair;
use crate::system::PeriodicSystem;

#[derive(Clone, Debug)]
pub struct GradientStressResult {
    pub energy: f64,
    pub gradient: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    pub stress: [[f64; 3]; 3],
    pub repulsion_energy: f64,
    pub scc_energy: f64,
    pub d4_energy: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GradientOptions {
    pub include_repulsion: bool,
    pub include_scc: bool,
    pub include_d4: bool,
    pub d4: D4Options,
    pub compute_stress: bool,
}

impl Default for GradientOptions {
    fn default() -> Self {
        let mut d4 = D4Options::default();
        d4.atm_enabled = true;
        Self {
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            d4,
            compute_stress: true,
        }
    }
}

/// Fixed-density/fixed-charge nuclear derivatives for the classical xTB terms.
///
/// Pair repulsion, short-range fixed-charge SCC and native D4 are analytic here.
/// The D4 block differentiates the two-body and ATM expressions directly and
/// propagates CN-response terms through the coordination derivative list.
pub fn classical_gradients_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: GradientOptions,
) -> Result<GradientStressResult> {
    let nat = system.atoms.len();
    if let Some(q) = charges {
        if q.len() != nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} charges for {nat} atoms",
                q.len()
            )));
        }
    }
    let mut energy = 0.0;
    let mut forces = vec![Vec3::zero(); nat];
    let mut virial = [[0.0_f64; 3]; 3];
    let mut erep = 0.0;
    let mut escc = 0.0;
    let mut ed4 = 0.0;

    if options.include_repulsion {
        let (e, f, v) = repulsion_forces_virial(system, model)?;
        erep = e;
        add_forces(&mut forces, &f);
        add_virial_matrix(&mut virial, &v);
        energy += e;
    }
    if options.include_scc {
        if let Some(q) = charges {
            let (e, f, v) = scc_forces_virial(system, model, q)?;
            escc = e;
            add_forces(&mut forces, &f);
            add_virial_matrix(&mut virial, &v);
            energy += e;
        }
    }
    if options.include_d4 {
        if let Some(q) = charges {
            let d4 = D4SelfConsistent::new(options.d4);
            let (e, f, s) = if options.compute_stress {
                d4.forces_and_stress(system, &model.params, q)?
            } else {
                let (e, f) = d4.forces(system, &model.params, q)?;
                (e, f, [[0.0; 3]; 3])
            };
            ed4 = e;
            add_forces(&mut forces, &f);
            if options.compute_stress {
                let volume = system
                    .lattice
                    .as_ref()
                    .map(|l| l.volume())
                    .unwrap_or(1.0)
                    .max(1.0e-30);
                for a in 0..3 {
                    for b in 0..3 {
                        virial[a][b] += s[a][b] * volume;
                    }
                }
            }
            energy += e;
        }
    }
    let stress = if options.compute_stress {
        virial_to_stress(system, virial)
    } else {
        [[0.0; 3]; 3]
    };
    let gradient = forces.iter().map(|&f| -f).collect::<Vec<_>>();
    Ok(GradientStressResult {
        energy,
        gradient,
        forces,
        stress,
        repulsion_energy: erep,
        scc_energy: escc,
        d4_energy: ed4,
    })
}

fn repulsion_forces_virial(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
    let cutoff = model.cutoffs.repulsion;
    let mut energy = 0.0;
    let mut forces = vec![Vec3::zero(); system.atoms.len()];
    let mut virial = [[0.0_f64; 3]; 3];
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        let (pair_e, d_pair) = repulsion_pair_derivative(
            model,
            pair.i,
            system.atoms[pair.i].z,
            pair.j,
            system.atoms[pair.j].z,
            pair.r,
        )?;
        energy += pair_e;
        let f_i = pair.dr * (d_pair / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += f_i;
            forces[pair.j] -= f_i;
        }
        add_virial(&mut virial, pair.dr, f_i);
        Ok(())
    })?;
    Ok((energy, forces, virial))
}

fn repulsion_pair_derivative(
    model: &Gfn2PbcModel,
    ia: usize,
    za: u8,
    ib: usize,
    zb: u8,
    r: f64,
) -> Result<(f64, f64)> {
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
    let df_dr = value * (-alpha * kexp * r.powf(kexp - 1.0) - 1.0 / r);
    Ok((value, df_dr))
}

fn scc_forces_virial(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD
        | PeriodicDimensionality::TwoD { .. }
        | PeriodicDimensionality::OneD { .. } => {
            periodic_scc_forces_virial(system, model, charges)
        }
        PeriodicDimensionality::ZeroD => direct_scc_forces_virial(system, model, charges),
    }
}

fn direct_scc_forces_virial(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
    let cutoff = model.cutoffs.scc_short_range;
    let gexp = model.params.required_global("alphaj")?;
    let mut energy = onsite_scc_energy(system, model, charges)?;
    let mut forces = vec![Vec3::zero(); system.atoms.len()];
    let mut virial = [[0.0_f64; 3]; 3];
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        let eta_i = model
            .params
            .element_for_atom(pair.i, system.atoms[pair.i].z)?
            .gam;
        let eta_j = model
            .params
            .element_for_atom(pair.j, system.atoms[pair.j].z)?
            .gam;
        let gamma = klopman_ohno_gamma(eta_i, eta_j, pair.r, gexp);
        let dgamma = klopman_ohno_derivative(eta_i, eta_j, pair.r, gexp);
        let qq = charges[pair.i] * charges[pair.j];
        energy += qq * gamma;
        let f_i = pair.dr * (qq * dgamma / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += f_i;
            forces[pair.j] -= f_i;
        }
        add_virial(&mut virial, pair.dr, f_i);
        Ok(())
    })?;
    Ok((energy, forces, virial))
}

fn periodic_scc_forces_virial(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
    let nat = system.atoms.len();
    let mut energy = onsite_scc_energy(system, model, charges)?;
    let mut forces = vec![Vec3::zero(); nat];
    let mut virial = [[0.0_f64; 3]; 3];

    // Periodic Klopman--Ohno is evaluated with the same split as the energy path:
    // exact scalar Coulomb Ewald + short-range KO residual +, in 3D for alphaj=2,
    // the pair-dependent r^-3 generalized-Ewald tail.
    let coul = ewald_coulomb_forces_stress(system, charges, model.ewald, model.pbc_electrostatics)?;
    energy += coul.energy;
    add_forces(&mut forces, &coul.forces);
    add_virial_matrix(&mut virial, &coul.virial);

    let gexp = model.params.required_global("alphaj")?;
    let subtract_r3 = matches!(
        periodic_dimensionality(system.lattice.as_ref()),
        PeriodicDimensionality::ThreeD
    ) && (gexp - 2.0).abs() <= 1.0e-10;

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
        let gamma = klopman_ohno_gamma(eta_i, eta_j, pair.r, gexp);
        let dgamma = klopman_ohno_derivative(eta_i, eta_j, pair.r, gexp);
        let mut long = 1.0 / pair.r;
        let mut dlong = -1.0 / (pair.r * pair.r);
        if subtract_r3 {
            long += coeff / pair.r.powi(3);
            dlong += -3.0 * coeff / pair.r.powi(4);
        }
        let residual = gamma - long;
        let dresidual = dgamma - dlong;
        let qq = charges[pair.i] * charges[pair.j];
        energy += qq * residual;
        let f_i = pair.dr * (qq * dresidual / pair.r);
        if pair.i != pair.j {
            forces[pair.i] += f_i;
            forces[pair.j] -= f_i;
        }
        add_virial(&mut virial, pair.dr, f_i);
        Ok(())
    })?;

    if subtract_r3 {
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("r^-3 SCC derivative requested without lattice".to_string())
        })?;
        let positions = system.atoms.iter().map(|a| a.position).collect::<Vec<_>>();
        let gammas = system
            .atoms
            .iter()
            .enumerate()
            .map(|(i, atom)| model.params.element_for_atom(i, atom.z).map(|e| e.gam))
            .collect::<Result<Vec<_>>>()?;
        let r3 = r3_pair_ewald_forces_stress_3d_with_coeff(
            lattice,
            &positions,
            charges,
            |i, j| Ok(atom_r3_coefficient(gammas[i], gammas[j], gexp)),
            model.ewald,
        )?;
        energy += r3.energy;
        add_forces(&mut forces, &r3.forces);
        add_virial_matrix(&mut virial, &r3.virial);
    }

    Ok((energy, forces, virial))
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

fn klopman_ohno_derivative(eta_a: f64, eta_b: f64, r: f64, gexp: f64) -> f64 {
    let (_, dgamma, _) = klopman_ohno_gamma_derivatives(eta_a, eta_b, r, gexp);
    dgamma
}

fn add_forces(dst: &mut [Vec3], src: &[Vec3]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}
fn add_virial_matrix(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn add_virial(virial: &mut [[f64; 3]; 3], dr: Vec3, force: Vec3) {
    let r = dr.to_array();
    let f = force.to_array();
    for a in 0..3 {
        for b in 0..3 {
            virial[a][b] += r[a] * f[b];
        }
    }
}

fn virial_to_stress(system: &PeriodicSystem, virial: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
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
