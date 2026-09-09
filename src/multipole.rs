// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::math::{erfc, Vec3};
use crate::model::{ChargedCellTreatment, EwaldOptions};
use crate::pairlist::for_each_directed_short_range_pair;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

const DIST_EPS: f64 = 1.0e-12;
const CHARGE_NEUTRAL_EPS: f64 = 1.0e-8;

// Imported, never re-derived. This module used to keep private copies, and the
// single `QTHETA_COEFF = -1/3` it defined was used for BOTH the real-space pair
// kernel and the reciprocal-space structure factor -- correct for the latter,
// wrong for the former, so the standalone multipole-Ewald tool computed the
// charge-quadrupole channel with the sign inverted. That is the same defect,
// in the same constant, that `aes.rs` records having cost a ~9e-3 Eh/bohr^2
// Hessian bug in `hessian::aes`; nothing was checking this copy.
// `standalone_multipole_kernel_agrees_with_the_scf_aes_sign` now does.
//
// The two spaces genuinely need different signs (Poisson summation flips the
// charge-quadrupole channel), which is exactly why they get two names here
// instead of one constant reused.
use crate::aes::{AES_QTHETA_COEFF, AES_RECIP_QTHETA_SIGN, AES_REAL_MUMU_SIGN as REAL_MUMU_SIGN};

/// Real-space charge-quadrupole coefficient (`+1/3`).
const QTHETA_COEFF: f64 = AES_QTHETA_COEFF;
/// Reciprocal-space charge-quadrupole coefficient (`-1/3`).
const RECIP_QTHETA_COEFF: f64 = AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF;

#[derive(Clone, Copy, Debug, Default)]
pub struct Quadrupole {
    pub xx: f64,
    pub xy: f64,
    pub yy: f64,
    pub xz: f64,
    pub yz: f64,
    pub zz: f64,
}

impl Quadrupole {
    pub const fn new(xx: f64, xy: f64, yy: f64, xz: f64, yz: f64, zz: f64) -> Self {
        Self {
            xx,
            xy,
            yy,
            xz,
            yz,
            zz,
        }
    }
    pub fn trace(self) -> f64 {
        self.xx + self.yy + self.zz
    }
    pub fn traceless(self) -> Self {
        let t = self.trace() / 3.0;
        Self {
            xx: self.xx - t,
            yy: self.yy - t,
            zz: self.zz - t,
            xy: self.xy,
            xz: self.xz,
            yz: self.yz,
        }
    }
    pub fn gfn2_traceless(self) -> Self {
        let half_trace = 0.5 * self.trace();
        Self {
            xx: 1.5 * self.xx - half_trace,
            yy: 1.5 * self.yy - half_trace,
            zz: 1.5 * self.zz - half_trace,
            xy: 1.5 * self.xy,
            xz: 1.5 * self.xz,
            yz: 1.5 * self.yz,
        }
    }
    pub fn contract_vecs(self, a: Vec3, b: Vec3) -> f64 {
        self.xx * a.x * b.x
            + self.yy * a.y * b.y
            + self.zz * a.z * b.z
            + self.xy * (a.x * b.y + a.y * b.x)
            + self.xz * (a.x * b.z + a.z * b.x)
            + self.yz * (a.y * b.z + a.z * b.y)
    }
    pub(crate) fn contract_hessian(self, h: Hessian3) -> f64 {
        self.xx * h.xx
            + self.yy * h.yy
            + self.zz * h.zz
            + 2.0 * (self.xy * h.xy + self.xz * h.xz + self.yz * h.yz)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AtomicMultipole {
    pub charge: f64,
    pub dipole: Vec3,
    pub quadrupole: Quadrupole,
}

impl AtomicMultipole {
    pub const fn new(charge: f64, dipole: Vec3, quadrupole: Quadrupole) -> Self {
        Self {
            charge,
            dipole,
            quadrupole,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryCondition {
    Conducting,
    VacuumSphere,
}

impl Default for BoundaryCondition {
    fn default() -> Self {
        Self::Conducting
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MultipoleEnergy {
    pub real: f64,
    pub reciprocal_q_mu: f64,
    pub reciprocal_mu_mu: f64,
    pub reciprocal_q_theta: f64,
    pub self_energy: f64,
    pub surface: f64,
    pub total: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MultipoleEwald3D {
    pub ewald: EwaldOptions,
    pub boundary: BoundaryCondition,
    /// If true, quadrupoles are projected to the xTB CAMM traceless convention
    /// before evaluation: theta = 1.5*Q - 0.5*Tr(Q)*I.
    pub traceless_quadrupoles: bool,
    /// Charged periodic cells require an explicit neutralizing-background request.
    /// For 2D slabs the surface term uses the cell center as the background
    /// centroid, matching the charge-Ewald slab convention in `ko_ewald`.
    pub charged_cell: ChargedCellTreatment,
}

impl MultipoleEwald3D {
    pub fn new(ewald: EwaldOptions) -> Self {
        Self {
            ewald,
            boundary: BoundaryCondition::Conducting,
            traceless_quadrupoles: true,
            charged_cell: ChargedCellTreatment::Reject,
        }
    }
    pub fn with_boundary(mut self, boundary: BoundaryCondition) -> Self {
        self.boundary = boundary;
        self
    }
    pub fn with_charged_cell_treatment(mut self, charged_cell: ChargedCellTreatment) -> Self {
        self.charged_cell = charged_cell;
        self
    }

    /// Evaluate the GFN2 AES-like long-range multipole terms: q-mu, mu-mu, and q-theta.
    /// This intentionally omits mu-theta and theta-theta terms because the documented
    /// GFN2 AES expression omits those couplings.
    pub fn energy(
        &self,
        system: &PeriodicSystem,
        multipoles: &[AtomicMultipole],
    ) -> Result<MultipoleEnergy> {
        if multipoles.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} multipoles for {} atoms",
                multipoles.len(),
                system.atoms.len()
            )));
        }
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("multipole Ewald needs a periodic lattice".to_string())
        })?;
        let dim = periodic_dimensionality(Some(lattice));
        if matches!(
            dim,
            PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. }
        ) {
            return Err(Gfn2Error::InvalidInput(
                "multipole Ewald needs 2D slab or 3D periodicity".to_string(),
            ));
        }
        let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
        if total_charge.abs() > CHARGE_NEUTRAL_EPS
            && self.charged_cell != ChargedCellTreatment::UniformNeutralizingBackground
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "periodic AES-style multipole Ewald requires a neutral cell unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
            )));
        }
        let prepared = self.prepare_multipoles(multipoles);
        let eval_system = if matches!(dim, PeriodicDimensionality::TwoD { .. }) {
            fully_periodic_clone(system)?
        } else {
            system.clone()
        };
        let real = self.real_space_energy(&eval_system, &prepared)?;
        let (qmu, mumu, qtheta) = self.reciprocal_energy(&eval_system, &prepared)?;
        let self_energy = self.self_energy(&prepared);
        let surface = self.surface_energy(system, &prepared)?;
        let total = real + qmu + mumu + qtheta + self_energy + surface;
        Ok(MultipoleEnergy {
            real,
            reciprocal_q_mu: qmu,
            reciprocal_mu_mu: mumu,
            reciprocal_q_theta: qtheta,
            self_energy,
            surface,
            total,
        })
    }

    fn prepare_multipoles(&self, multipoles: &[AtomicMultipole]) -> Vec<AtomicMultipole> {
        multipoles
            .iter()
            .map(|m| AtomicMultipole {
                charge: m.charge,
                dipole: m.dipole,
                quadrupole: if self.traceless_quadrupoles {
                    m.quadrupole.gfn2_traceless()
                } else {
                    m.quadrupole
                },
            })
            .collect()
    }

    fn real_space_energy(
        &self,
        system: &PeriodicSystem,
        multipoles: &[AtomicMultipole],
    ) -> Result<f64> {
        let cutoff = self.ewald.real_cutoff;
        let mut energy = 0.0;
        // Keep the previous directed-pair semantics, but let the shared cutoff
        // pair-list perform image enumeration and distance filtering.  The pair
        // displacement is stored as j+T-i, while the multipole kernel below uses
        // i-(j+T), hence the sign reversal.
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            energy += 0.5
                * screened_pair_energy(
                    -pair.dr,
                    multipoles[pair.i],
                    multipoles[pair.j],
                    self.ewald.alpha,
                );
            Ok(())
        })?;
        Ok(energy)
    }

    fn reciprocal_energy(
        &self,
        system: &PeriodicSystem,
        multipoles: &[AtomicMultipole],
    ) -> Result<(f64, f64, f64)> {
        let lattice = system.lattice.as_ref().unwrap();
        let mut e_qmu = 0.0;
        let mut e_mumu = 0.0;
        let mut e_qtheta = 0.0;
        let mut phases = vec![Complex::zero(); system.atoms.len()];
        for (_hkl, g) in lattice.reciprocal_vectors_within(self.ewald.reciprocal_cutoff, false) {
            let g2 = g.norm2();
            if g2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            for (slot, atom) in phases.iter_mut().zip(system.atoms.iter()) {
                let phase = g.dot(atom.position);
                *slot = Complex::new(phase.cos(), phase.sin());
            }
            let mut sq = Complex::zero();
            let mut smu = Complex::zero();
            let mut sqt = Complex::zero();
            for (&expikr, m) in phases.iter().zip(multipoles.iter()) {
                sq += expikr * m.charge;
                let kgmu = g.dot(m.dipole);
                smu += Complex::new(-kgmu * expikr.im, kgmu * expikr.re);
                let kqk = m.quadrupole.contract_vecs(g, g);
                sqt += expikr * (RECIP_QTHETA_COEFF * kqk);
            }
            let coeff = (2.0 * PI / lattice.volume())
                * (-g2 / (4.0 * self.ewald.alpha * self.ewald.alpha)).exp()
                / g2;
            e_qmu += coeff * 2.0 * (sq * smu.conj()).re;
            e_mumu += coeff * smu.abs2();
            e_qtheta += coeff * 2.0 * (sq * sqt.conj()).re;
        }
        Ok((e_qmu, e_mumu, e_qtheta))
    }

    fn self_energy(&self, multipoles: &[AtomicMultipole]) -> f64 {
        // For the AES subset only the dipole-dipole self correction survives for traceless quadrupoles.
        let mu2: f64 = multipoles.iter().map(|m| m.dipole.norm2()).sum();
        -2.0 * self.ewald.alpha.powi(3) / (3.0 * PI.sqrt()) * mu2
    }

    fn surface_energy(
        &self,
        system: &PeriodicSystem,
        multipoles: &[AtomicMultipole],
    ) -> Result<f64> {
        let lattice = system.lattice.as_ref().unwrap();
        let total = total_cell_dipole(system, multipoles, self.charged_cell)?;
        match periodic_dimensionality(Some(lattice)) {
            PeriodicDimensionality::TwoD { nonperiodic_axis } => {
                let normal = slab_normal(lattice, nonperiodic_axis)?;
                let mn = total.dot(normal);
                Ok(2.0 * PI / lattice.volume() * mn * mn)
            }
            PeriodicDimensionality::ThreeD => {
                if self.boundary == BoundaryCondition::Conducting {
                    Ok(0.0)
                } else {
                    Ok(2.0 * PI / (3.0 * lattice.volume()) * total.norm2())
                }
            }
            _ => Err(Gfn2Error::InvalidInput(
                "multipole surface term needs 2D or 3D periodicity".to_string(),
            )),
        }
    }
}

fn total_cell_dipole(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    charged_cell: ChargedCellTreatment,
) -> Result<Vec3> {
    let mut total = Vec3::zero();
    let net_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    for (atom, m) in system.atoms.iter().zip(multipoles.iter()) {
        total += atom.position * m.charge + m.dipole;
    }
    if net_charge.abs() > CHARGE_NEUTRAL_EPS
        && charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
    {
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("charged multipole background needs a lattice".to_string())
        })?;
        let center = (lattice.cell.col[0] + lattice.cell.col[1] + lattice.cell.col[2]) * 0.5;
        total -= center * net_charge;
    }
    Ok(total)
}

fn fully_periodic_clone(system: &PeriodicSystem) -> Result<PeriodicSystem> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("slab multipole Ewald needs a lattice".to_string())
    })?;
    Ok(PeriodicSystem::new(
        system.atoms.clone(),
        Some(crate::lattice::Lattice::new(
            lattice.cell,
            [true, true, true],
        )?),
    ))
}

fn slab_normal(lattice: &crate::lattice::Lattice, nonperiodic_axis: usize) -> Result<Vec3> {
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

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Hessian3 {
    pub xx: f64,
    pub xy: f64,
    pub yy: f64,
    pub xz: f64,
    pub yz: f64,
    pub zz: f64,
}

impl Hessian3 {
    pub(crate) fn bilinear(self, a: Vec3, b: Vec3) -> f64 {
        self.xx * a.x * b.x
            + self.yy * a.y * b.y
            + self.zz * a.z * b.z
            + self.xy * (a.x * b.y + a.y * b.x)
            + self.xz * (a.x * b.z + a.z * b.x)
            + self.yz * (a.y * b.z + a.z * b.y)
    }
    pub(crate) fn mul_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }
}

fn screened_pair_energy(r: Vec3, a: AtomicMultipole, b: AtomicMultipole, alpha: f64) -> f64 {
    let (grad, hess) = screened_grad_hessian(r, alpha);
    -a.charge * b.dipole.dot(grad) - b.charge * a.dipole.dot(grad)
        + REAL_MUMU_SIGN * hess.bilinear(a.dipole, b.dipole)
        + QTHETA_COEFF
            * (a.charge * b.quadrupole.contract_hessian(hess)
                + b.charge * a.quadrupole.contract_hessian(hess))
}

pub(crate) fn screened_grad_hessian(rvec: Vec3, alpha: f64) -> (Vec3, Hessian3) {
    let r2 = rvec.norm2();
    let r = r2.sqrt();
    let erfc = erfc(alpha * r);
    let expf = (-(alpha * r) * (alpha * r)).exp();
    let c = 2.0 * alpha / PI.sqrt();
    let fp = -erfc / (r * r) - c * expf / r;
    let fpp = 2.0 * erfc / (r * r * r) + 2.0 * c * expf / (r * r) + 2.0 * c * alpha * alpha * expf;
    let inv_r = 1.0 / r;
    let inv_r2 = 1.0 / r2;
    let common = (fpp - fp * inv_r) * inv_r2;
    let diag = fp * inv_r;
    let grad = rvec * (fp * inv_r);
    let h = Hessian3 {
        xx: common * rvec.x * rvec.x + diag,
        yy: common * rvec.y * rvec.y + diag,
        zz: common * rvec.z * rvec.z + diag,
        xy: common * rvec.x * rvec.y,
        xz: common * rvec.x * rvec.z,
        yz: common * rvec.y * rvec.z,
    };
    (grad, h)
}

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}
impl Complex {
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    const fn zero() -> Self {
        Self::new(0.0, 0.0)
    }
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}
impl std::ops::AddAssign for Complex {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}
impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}
impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

pub fn parse_multipoles_file(
    path: impl AsRef<Path>,
    natoms: usize,
) -> Result<Vec<AtomicMultipole>> {
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let vals = trimmed
            .split_whitespace()
            .map(|v| v.parse::<f64>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Gfn2Error::Parse {
                line: idx + 1,
                message: "invalid multipole numeric value".to_string(),
            })?;
        if vals.len() != 10 {
            return Err(Gfn2Error::Parse {
                line: idx + 1,
                message: "multipole line must contain q mux muy muz qxx qxy qyy qxz qyz qzz"
                    .to_string(),
            });
        }
        out.push(AtomicMultipole::new(
            vals[0],
            Vec3::new(vals[1], vals[2], vals[3]),
            Quadrupole::new(vals[4], vals[5], vals[6], vals[7], vals[8], vals[9]),
        ));
    }
    if out.len() != natoms {
        return Err(Gfn2Error::InvalidInput(format!(
            "multipole file has {} records, but system has {natoms} atoms",
            out.len()
        )));
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct DampedMultipoleEwald3D {
    pub base: MultipoleEwald3D,
}

impl DampedMultipoleEwald3D {
    pub fn new(ewald: EwaldOptions) -> Self {
        Self {
            base: MultipoleEwald3D::new(ewald),
        }
    }
    pub fn with_boundary(mut self, boundary: BoundaryCondition) -> Self {
        self.base.boundary = boundary;
        self
    }
    pub fn with_charged_cell_treatment(mut self, charged_cell: ChargedCellTreatment) -> Self {
        self.base.charged_cell = charged_cell;
        self
    }

    /// Evaluate multipolar Ewald with a short-range AES damping correction. The five
    /// damping parameters are read from `param_gfn2-xtb.txt` through `Gfn2Parameters`.
    pub fn energy(
        &self,
        system: &PeriodicSystem,
        params: &crate::params::Gfn2Parameters,
        multipoles: &[AtomicMultipole],
    ) -> Result<MultipoleEnergy> {
        let mut out = self.base.energy(system, multipoles)?;
        let prepared = self.base.prepare_multipoles(multipoles);
        let corr = aes_damping_correction(
            system,
            params,
            &prepared,
            self.base.ewald.alpha,
            self.base.ewald.real_cutoff,
        )?;
        let onsite = aes_onsite_kernel_energy(system, params, &prepared)?;
        out.real += corr + onsite;
        out.total += corr + onsite;
        Ok(out)
    }
}

fn aes_onsite_kernel_energy(
    system: &PeriodicSystem,
    params: &crate::params::Gfn2Parameters,
    multipoles: &[AtomicMultipole],
) -> Result<f64> {
    if multipoles.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            system.atoms.len()
        )));
    }
    let mut energy = 0.0;
    for (i, (atom, m)) in system.atoms.iter().zip(multipoles.iter()).enumerate() {
        let elem = params.element_for_atom(i, atom.z)?;
        let dipole_kernel = elem.dipole_kernel_model();
        let quadrupole_kernel = elem.quadrupole_kernel_model();
        energy += dipole_kernel * m.dipole.norm2();
        energy += quadrupole_kernel * quadrupole_metric(m.quadrupole);
    }
    Ok(energy)
}

fn quadrupole_metric(q: Quadrupole) -> f64 {
    q.xx * q.xx + q.yy * q.yy + q.zz * q.zz + 2.0 * (q.xy * q.xy + q.xz * q.xz + q.yz * q.yz)
}

#[cfg(test)]
mod tests {
    use super::{AtomicMultipole, Quadrupole};

    #[test]
    fn gfn2_traceless_quadrupole_uses_three_halves_convention() {
        let q = Quadrupole::new(2.0, 3.0, 5.0, 7.0, 11.0, 13.0).gfn2_traceless();
        assert!((q.xx - -7.0).abs() < 1.0e-14);
        assert!((q.yy - -2.5).abs() < 1.0e-14);
        assert!((q.zz - 9.5).abs() < 1.0e-14);
        assert!((q.xy - 4.5).abs() < 1.0e-14);
        assert!((q.xz - 10.5).abs() < 1.0e-14);
        assert!((q.yz - 16.5).abs() < 1.0e-14);
        assert!(q.trace().abs() < 1.0e-14);
    }

    /// The standalone multipole-Ewald tool must agree with the SCF's own AES
    /// kernel on the charge-quadrupole channel.
    ///
    /// Why this test exists: `multipole.rs` keeps PRIVATE copies of two sign
    /// constants (`REAL_MUMU_SIGN`, `QTHETA_COEFF`) while every other AES
    /// consumer imports the shared `aes::AES_REAL_MUMU_SIGN` /
    /// `aes::AES_QTHETA_COEFF`. The private `QTHETA_COEFF` here is `-1/3`; the
    /// shared one is `+1/3`. A private duplicate of exactly this constant with
    /// exactly this flipped sign was a real defect once (see the comment above
    /// `AES_QTHETA_COEFF` in `aes.rs`: it inverted the whole frozen q-theta
    /// Hessian block, ~9e-3 Eh/bohr^2), and until this test there was nothing
    /// checking the standalone path at all.
    ///
    /// The comparison deliberately avoids Ewald entirely. `MultipoleEnergy`
    /// splits its sum into real/reciprocal/self/surface parts that the SCF
    /// path does not expose separately, so comparing totals would measure the
    /// decomposition rather than the kernel. Instead this drives the
    /// unscreened real-space pair kernel (`alpha = 0`) against
    /// `aes::direct_aes_potentials` on the same two-atom MOLECULE, one channel
    /// at a time. The SCF side is damped and the standalone side is not, but
    /// the AES damping factors are strictly positive, so damping cannot change
    /// a sign -- which makes the sign a valid, decomposition-free oracle.
    #[test]
    fn standalone_multipole_kernel_agrees_with_the_scf_aes_sign() {
        use crate::params::Gfn2Parameters;
        use crate::system::{Atom, PeriodicSystem};
        use crate::Vec3;

        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(4.0, 0.0, 0.0);
        let system = PeriodicSystem::new(
            vec![Atom { z: 8, position: p0 }, Atom { z: 8, position: p1 }],
            None,
        );
        // The pair-vector convention of this module: `real_space_energy` passes
        // `-pair.dr`, i.e. `r_i - r_j`, with `(a, b) = (i, j)`.
        let r_ij = p0 - p1;

        // One configuration per AES channel. The kernel has exactly three
        // (q-mu, mu-mu, q-theta) and NO charge-charge term -- that is the
        // IES/gamma contribution, not AES -- so each case isolates one.
        // The dipole needs a component ALONG the separation: `q mu . grad` with
        // `grad` parallel to `r` vanishes identically for a perpendicular
        // dipole, which would make the q-mu probe prove nothing.
        let d = Vec3::new(0.2, 0.3, 0.0);
        let theta = Quadrupole::new(0.7, 0.0, -0.35, 0.0, 0.0, -0.35);
        let zero_q = Quadrupole::default();
        let cases: [(&str, [AtomicMultipole; 2], usize); 3] = [
            (
                "q-mu",
                [
                    AtomicMultipole::new(0.5, Vec3::zero(), zero_q),
                    AtomicMultipole::new(-0.5, d, zero_q),
                ],
                0,
            ),
            (
                "mu-mu",
                [
                    AtomicMultipole::new(0.0, d, zero_q),
                    AtomicMultipole::new(0.0, d, zero_q),
                ],
                1,
            ),
            (
                "q-theta",
                [
                    AtomicMultipole::new(0.5, Vec3::zero(), zero_q),
                    AtomicMultipole::new(-0.5, Vec3::zero(), theta),
                ],
                2,
            ),
        ];
        let params = Gfn2Parameters::bundled_gfn2().unwrap();

        let mut disagreeing = Vec::new();
        for (label, multipoles, channel) in &cases {
            let parts = super::screened_pair_components(r_ij, multipoles[0], multipoles[1], 0.0);
            let mine = [parts.0, parts.1, parts.2][*channel];
            // `direct_aes_potentials` applies the on-site polarization too, so
            // take the PAIR term only; with one channel populated it is that
            // channel, damped.
            let reference = crate::aes::direct_aes_potentials(&system, &params, multipoles, 0.0)
                .unwrap()
                .pair_energy;
            println!("[{label:>7}] standalone {mine:+.9e}   SCF pair {reference:+.9e}");
            assert!(
                mine.abs() > 1.0e-12 && reference.abs() > 1.0e-12,
                "{label}: degenerate probe ({mine:.3e} vs {reference:.3e}) - it proves nothing"
            );
            if mine.signum() != reference.signum() {
                disagreeing.push(format!("{label} ({mine:+.6e} vs {reference:+.6e})"));
            }
        }
        assert!(
            disagreeing.is_empty(),
            "the standalone multipole kernel and the SCF AES kernel disagree on the \
             SIGN of these channels: {disagreeing:?}. The private sign constants at \
             the top of multipole.rs are the first thing to check."
        );
    }
}

fn aes_damping_correction(
    system: &PeriodicSystem,
    params: &crate::params::Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    _alpha: f64,
    cutoff: f64,
) -> Result<f64> {
    let damping = params.multipole_damping()?;
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!("AES damping-correction cutoff must be positive for periodic multipole Ewald, got {cutoff}")));
    }
    let correction_cutoff = cutoff.max(1.0e-8);
    let cn = crate::coordination::coordination_numbers_with_radii(
        system,
        correction_cutoff.max(30.0),
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii =
        multipole_damping_radii(params, system, &cn, damping.shift, damping.kexp, damping.rmax)?;
    let mut correction = 0.0;
    for_each_directed_short_range_pair(system, correction_cutoff, |pair| {
        let r_ij = -pair.dr;
        let (qmu, mumu, qtheta) =
            screened_pair_components(r_ij, multipoles[pair.i], multipoles[pair.j], 0.0);
        let f3 = aes_radial_damping_from_radii(pair.r, radii[pair.i], radii[pair.j], damping.dmp3);
        let f5 = aes_radial_damping_from_radii(pair.r, radii[pair.i], radii[pair.j], damping.dmp5);
        correction += 0.5 * ((f3 - 1.0) * qmu + (f5 - 1.0) * (mumu + qtheta));
        Ok(())
    })?;
    Ok(correction)
}

fn screened_pair_components(
    r: Vec3,
    a: AtomicMultipole,
    b: AtomicMultipole,
    alpha: f64,
) -> (f64, f64, f64) {
    let (grad, hess) = screened_grad_hessian(r, alpha);
    let qmu = -a.charge * b.dipole.dot(grad) - b.charge * a.dipole.dot(grad);
    let mumu = REAL_MUMU_SIGN * hess.bilinear(a.dipole, b.dipole);
    let qtheta = QTHETA_COEFF
        * (a.charge * b.quadrupole.contract_hessian(hess)
            + b.charge * a.quadrupole.contract_hessian(hess));
    (qmu, mumu, qtheta)
}

/// Local copy of the AES damping-radius map (see `aes::multipole_damping_radii`
/// for the shared derivation): base radius and valence CN come through the
/// per-atom accessors so the NN-xTB learnable `atom.mprad` / `atom.mpvcn`
/// reach the damping correction consistently with the AES energy path.
fn multipole_damping_radii(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
    cn: &[f64],
    shift: f64,
    kexp: f64,
    rmax: f64,
) -> Result<Vec<f64>> {
    system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let base = params.multipole_radius_for_atom(i, atom.z)?;
            let vcn = params.multipole_valence_cn_for_atom(i, atom.z)?;
            let arg = cn.get(i).copied().unwrap_or(0.0) - vcn - shift;
            let t1 = (-kexp * arg).exp();
            Ok(base + (rmax - base) / (1.0 + t1))
        })
        .collect()
}

fn aes_radial_damping_from_radii(r: f64, ri: f64, rj: f64, dmp: f64) -> f64 {
    let rr = 0.5 * (ri + rj) / r.max(DIST_EPS);
    1.0 / (1.0 + 6.0 * rr.max(0.0).powf(dmp))
}
