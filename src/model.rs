// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{
    periodic_dimensionality, r3_pair_ewald_energy_3d_with_coeff, PeriodicDimensionality,
};
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::pairlist::for_each_unique_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
pub struct Cutoffs {
    pub repulsion: f64,
    pub scc_short_range: f64,
    pub coordination: f64,
    pub d4: f64,
    pub aes: f64,
    pub integral: f64,
}
impl Cutoffs {
    pub fn uniform(cutoff: f64) -> Self {
        Self {
            repulsion: cutoff,
            scc_short_range: cutoff,
            coordination: cutoff,
            d4: cutoff,
            aes: cutoff,
            integral: cutoff,
        }
    }
}
impl Default for Cutoffs {
    fn default() -> Self {
        Self {
            repulsion: 30.0,
            scc_short_range: 30.0,
            coordination: 30.0,
            d4: 60.0,
            aes: 30.0,
            integral: 30.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EwaldOptions {
    pub alpha: f64,
    pub real_cutoff: f64,
    pub reciprocal_cutoff: f64,
}
impl EwaldOptions {
    pub fn from_real_cutoff(real_cutoff: f64) -> Self {
        let alpha = 6.0 / real_cutoff.max(1.0);
        let reciprocal_cutoff = 2.0 * alpha * (23.0_f64).sqrt();
        Self {
            alpha,
            real_cutoff,
            reciprocal_cutoff,
        }
    }

    /// Construct a balanced Ewald split from a requested real-space cutoff and
    /// dimensionless truncation target.  This is numerical setup, not a GFN2
    /// model parameter, and is intentionally not read from `param_gfn2-xtb.txt`.
    pub fn from_accuracy(real_cutoff: f64, accuracy: f64) -> Self {
        let rc = real_cutoff.max(1.0e-8);
        let acc = accuracy.clamp(1.0e-16, 1.0e-2);
        let xi = (-acc.ln()).sqrt();
        let alpha = xi / rc;
        let reciprocal_cutoff = 2.0 * alpha * xi;
        Self {
            alpha,
            real_cutoff: rc,
            reciprocal_cutoff,
        }
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
    pub fn with_real_cutoff(mut self, real_cutoff: f64) -> Self {
        self.real_cutoff = real_cutoff;
        self
    }
    pub fn with_reciprocal_cutoff(mut self, reciprocal_cutoff: f64) -> Self {
        self.reciprocal_cutoff = reciprocal_cutoff;
        self
    }
}
impl Default for EwaldOptions {
    fn default() -> Self {
        Self::from_real_cutoff(30.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectrostaticBoundary {
    Conducting,
    VacuumSphere,
}
impl Default for ElectrostaticBoundary {
    fn default() -> Self {
        Self::Conducting
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargedCellTreatment {
    Reject,
    UniformNeutralizingBackground,
}
impl Default for ChargedCellTreatment {
    fn default() -> Self {
        Self::Reject
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PeriodicElectrostatics {
    pub boundary: ElectrostaticBoundary,
    pub charged_cell: ChargedCellTreatment,
}
impl Default for PeriodicElectrostatics {
    fn default() -> Self {
        Self {
            boundary: ElectrostaticBoundary::Conducting,
            charged_cell: ChargedCellTreatment::Reject,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyBreakdown {
    pub repulsion: f64,
    pub isotropic_scc: f64,
    pub total: f64,
}

#[derive(Clone, Debug)]
pub struct Gfn2PbcModel {
    pub params: Gfn2Parameters,
    pub cutoffs: Cutoffs,
    pub ewald: EwaldOptions,
    pub pbc_electrostatics: PeriodicElectrostatics,
}

impl Gfn2PbcModel {
    pub fn new(params: Gfn2Parameters) -> Self {
        Self {
            params,
            cutoffs: Cutoffs::default(),
            ewald: EwaldOptions::default(),
            pbc_electrostatics: PeriodicElectrostatics::default(),
        }
    }

    /// The same model settings as `template`, carrying `params` instead of
    /// the template's own.
    ///
    /// The obvious spelling - `let mut m = template.clone(); m.params = p;` -
    /// clones the template's `Gfn2Parameters` (86 element blocks and three
    /// string-keyed maps) only to drop it on the next line. That sits on the
    /// NN-xTB per-probe path, where the frozen-orbital head gradients build
    /// one overlaid model per head component per structure, so the wasted
    /// clone is paid tens of thousands of times per training epoch. Everything
    /// copied here instead is plain `Copy` configuration.
    pub fn with_params(template: &Self, params: Gfn2Parameters) -> Self {
        Self {
            params,
            cutoffs: template.cutoffs,
            ewald: template.ewald,
            pbc_electrostatics: template.pbc_electrostatics,
        }
    }

    pub fn with_cutoffs(mut self, cutoffs: Cutoffs) -> Self {
        self.cutoffs = cutoffs;
        self.ewald = EwaldOptions::from_real_cutoff(cutoffs.scc_short_range);
        self
    }

    pub fn with_ewald(mut self, ewald: EwaldOptions) -> Self {
        self.ewald = ewald;
        self
    }

    pub fn with_periodic_electrostatics(mut self, opts: PeriodicElectrostatics) -> Self {
        self.pbc_electrostatics = opts;
        self
    }

    pub fn energy(
        &self,
        system: &PeriodicSystem,
        charges: Option<&[f64]>,
    ) -> Result<EnergyBreakdown> {
        let repulsion = self.repulsion_energy(system)?;
        let isotropic_scc = match charges {
            Some(q) => self.isotropic_scc_energy(system, q)?,
            None => 0.0,
        };
        Ok(EnergyBreakdown {
            repulsion,
            isotropic_scc,
            total: repulsion + isotropic_scc,
        })
    }

    pub fn repulsion_energy(&self, system: &PeriodicSystem) -> Result<f64> {
        let mut energy = 0.0;
        for_each_unique_short_range_pair(system, self.cutoffs.repulsion, |pair| {
            energy += self.repulsion_pair(
                pair.i,
                system.atoms[pair.i].z,
                pair.j,
                system.atoms[pair.j].z,
                pair.r,
            )?;
            Ok(())
        })?;
        Ok(energy)
    }

    pub fn repulsion_energy_forces(&self, system: &PeriodicSystem) -> Result<(f64, Vec<Vec3>)> {
        let mut energy = 0.0;
        let mut forces = vec![Vec3::zero(); system.atoms.len()];
        for_each_unique_short_range_pair(system, self.cutoffs.repulsion, |pair| {
            let (value, df_dr) = self.repulsion_pair_with_derivative(
                pair.i,
                system.atoms[pair.i].z,
                pair.j,
                system.atoms[pair.j].z,
                pair.r,
            )?;
            energy += value;
            if pair.i != pair.j {
                let f_i = (df_dr / pair.r) * pair.dr;
                forces[pair.i] += f_i;
                forces[pair.j] -= f_i;
            }
            Ok(())
        })?;
        Ok((energy, forces))
    }

    /// Repulsion energy of one atom pair. `ia`/`ib` are the atom indices in the
    /// current geometry; they select the per-atom block when an experimental
    /// NN-xTB overlay is installed and are ignored otherwise.
    pub fn repulsion_pair(&self, ia: usize, za: u8, ib: usize, zb: u8, r: f64) -> Result<f64> {
        Ok(self.repulsion_pair_with_derivative(ia, za, ib, zb, r)?.0)
    }

    fn repulsion_pair_with_derivative(
        &self,
        ia: usize,
        za: u8,
        ib: usize,
        zb: u8,
        r: f64,
    ) -> Result<(f64, f64)> {
        let a = self.params.element_for_atom(ia, za)?;
        let b = self.params.element_for_atom(ib, zb)?;
        let alpha = (a.repa * b.repa).sqrt();
        let zeff = a.repb * b.repb;
        let kexp = if za <= 2 && zb <= 2 {
            self.params
                .required_global("kexplight")
                .or_else(|_| self.params.required_global("kexp"))?
        } else {
            self.params.required_global("kexp")?
        };
        let value = zeff * (-alpha * r.powf(kexp)).exp() / r;
        let df_dr = value * (-alpha * kexp * r.powf(kexp - 1.0) - 1.0 / r);
        Ok((value, df_dr))
    }

    pub fn isotropic_scc_energy(&self, system: &PeriodicSystem, charges: &[f64]) -> Result<f64> {
        if charges.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} charges for {} atoms",
                charges.len(),
                system.atoms.len()
            )));
        }
        match periodic_dimensionality(system.lattice.as_ref()) {
            PeriodicDimensionality::ThreeD => {
                self.periodic_klopman_ohno_energy(system, charges, true)
            }
            PeriodicDimensionality::TwoD { .. } => {
                self.periodic_klopman_ohno_energy(system, charges, false)
            }
            // A wire takes the same split as a slab: exact Coulomb lattice sum
            // plus a truncated short-range residual.  The r^-3 generalized
            // Ewald is 3D-only, and unlike in 3D it is not needed here: summed
            // along one axis, r^-3 converges absolutely like 1/n^3, so the
            // residual's own cutoff already handles it.
            PeriodicDimensionality::OneD { .. } => {
                self.periodic_klopman_ohno_energy(system, charges, false)
            }
            PeriodicDimensionality::ZeroD => self.direct_klopman_ohno_energy(system, charges),
        }
    }

    fn direct_klopman_ohno_energy(&self, system: &PeriodicSystem, charges: &[f64]) -> Result<f64> {
        let mut energy = self.onsite_charge_energy(system, charges)?;
        let gexp = self.params.required_global("alphaj")?;
        for_each_unique_short_range_pair(system, self.cutoffs.scc_short_range, |pair| {
            let eta_i = self
                .params
                .element_for_atom(pair.i, system.atoms[pair.i].z)?
                .gam;
            let eta_j = self
                .params
                .element_for_atom(pair.j, system.atoms[pair.j].z)?
                .gam;
            energy +=
                charges[pair.i] * charges[pair.j] * klopman_ohno_gamma(eta_i, eta_j, pair.r, gexp);
            Ok(())
        })?;
        Ok(energy)
    }

    fn periodic_klopman_ohno_energy(
        &self,
        system: &PeriodicSystem,
        charges: &[f64],
        include_r3_tail: bool,
    ) -> Result<f64> {
        let coul = crate::ko_ewald::ewald_coulomb_energy(
            system,
            charges,
            self.ewald,
            self.pbc_electrostatics,
        )?
        .total;
        let subtract_r3 = include_r3_tail && self.r3_tail_is_supported()?;
        let mut energy = coul
            + self.onsite_charge_energy(system, charges)?
            + self.ko_short_range_residual(system, charges, subtract_r3)?;
        if subtract_r3 {
            energy += self.ko_r3_long_range_energy_3d(system, charges)?;
        }
        Ok(energy)
    }

    fn onsite_charge_energy(&self, system: &PeriodicSystem, charges: &[f64]) -> Result<f64> {
        let mut energy = 0.0;
        for (i, (atom, &q)) in system.atoms.iter().zip(charges.iter()).enumerate() {
            energy += 0.5 * self.params.element_for_atom(i, atom.z)?.gam * q * q;
        }
        Ok(energy)
    }

    fn ko_short_range_residual(
        &self,
        system: &PeriodicSystem,
        charges: &[f64],
        subtract_r3_tail: bool,
    ) -> Result<f64> {
        let gexp = self.params.required_global("alphaj")?;
        let mut energy = 0.0;
        for_each_unique_short_range_pair(system, self.cutoffs.scc_short_range, |pair| {
            let eta_i = self
                .params
                .element_for_atom(pair.i, system.atoms[pair.i].z)?
                .gam;
            let eta_j = self
                .params
                .element_for_atom(pair.j, system.atoms[pair.j].z)?
                .gam;
            let mut long = 1.0 / pair.r;
            if subtract_r3_tail {
                long += atom_r3_coefficient(eta_i, eta_j, gexp) / (pair.r * pair.r * pair.r);
            }
            energy += charges[pair.i]
                * charges[pair.j]
                * (klopman_ohno_gamma(eta_i, eta_j, pair.r, gexp) - long);
            Ok(())
        })?;
        Ok(energy)
    }

    fn r3_tail_is_supported(&self) -> Result<bool> {
        Ok((self.params.required_global("alphaj")? - 2.0).abs() <= 1.0e-10)
    }

    fn ko_r3_long_range_energy_3d(&self, system: &PeriodicSystem, charges: &[f64]) -> Result<f64> {
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("r^-3 Ewald requested without lattice".to_string())
        })?;
        let positions = system.atoms.iter().map(|a| a.position).collect::<Vec<_>>();
        let gexp = self.params.required_global("alphaj")?;
        let gammas = system
            .atoms
            .iter()
            .enumerate()
            .map(|(i, atom)| self.params.element_for_atom(i, atom.z).map(|e| e.gam))
            .collect::<Result<Vec<_>>>()?;
        Ok(r3_pair_ewald_energy_3d_with_coeff(
            lattice,
            &positions,
            charges,
            |i, j| Ok(atom_r3_coefficient(gammas[i], gammas[j], gexp)),
            self.ewald,
        )?
        .total)
    }
}

#[inline]
pub fn klopman_ohno_gamma(eta_a: f64, eta_b: f64, r: f64, gexp: f64) -> f64 {
    let fav = 0.5 * (eta_a + eta_b);
    if r <= DIST_EPS {
        fav
    } else {
        (r.powf(gexp) + fav.powf(-gexp)).powf(-1.0 / gexp)
    }
}

#[inline]
pub fn klopman_ohno_gamma_derivatives(
    eta_a: f64,
    eta_b: f64,
    r: f64,
    gexp: f64,
) -> (f64, f64, f64) {
    let fav = 0.5 * (eta_a + eta_b);
    if r <= DIST_EPS {
        return (fav, 0.0, 0.0);
    }
    let a = r.powf(gexp) + fav.powf(-gexp);
    let gamma = a.powf(-1.0 / gexp);
    let dgamma = -r.powf(gexp - 1.0) * a.powf(-1.0 / gexp - 1.0);
    let d2gamma = -(gexp - 1.0) * r.powf(gexp - 2.0) * a.powf(-1.0 / gexp - 1.0)
        + (gexp + 1.0) * r.powf(2.0 * gexp - 2.0) * a.powf(-1.0 / gexp - 2.0);
    (gamma, dgamma, d2gamma)
}

#[inline]
pub fn atom_r3_coefficient(eta_a: f64, eta_b: f64, gexp: f64) -> f64 {
    if (gexp - 2.0).abs() > 1.0e-10 {
        return 0.0;
    }
    let fav = 0.5 * (eta_a + eta_b);
    if fav <= DIST_EPS {
        0.0
    } else {
        -0.5 * fav.powf(-2.0)
    }
}

pub fn image_translations(system: &PeriodicSystem, cutoff: f64) -> Vec<(ImageOffset, Vec3)> {
    match &system.lattice {
        Some(lattice) => lattice
            .image_offsets(cutoff)
            .into_iter()
            .map(|offset| (offset, lattice.translation(offset)))
            .collect(),
        None => vec![(ImageOffset::origin(), Vec3::zero())],
    }
}
