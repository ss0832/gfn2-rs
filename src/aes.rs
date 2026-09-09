// SPDX-License-Identifier: GPL-3.0-or-later
use crate::coordination::{
    CoordinationOptions,
};
use crate::cutoff::SmoothCutoff;
use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::lattice::Lattice;
use crate::math::{erfc, Vec3};
use crate::model::{ChargedCellTreatment, EwaldOptions};
use crate::multipole::{screened_grad_hessian, AtomicMultipole, Hessian3, Quadrupole};
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::env;
use std::f64::consts::PI;

const DIST_EPS: f64 = 1.0e-12;
const NEUTRAL_EPS: f64 = 1.0e-8;
// Shared with the frozen AES Hessian (hessian::aes) so the second-derivative
// kernel can never drift from the energy convention again (a private duplicate
// of AES_QTHETA_COEFF with a flipped sign was a ~9e-3 Eh/bohr^2 Hessian bug).
pub(crate) const AES_REAL_MUMU_SIGN: f64 = -1.0;
pub(crate) const AES_QTHETA_COEFF: f64 = 1.0 / 3.0;
/// Sign the reciprocal-space charge-quadrupole kernel carries relative to the
/// real-space one.
///
/// A real-space term is built from `H_ab = d^2/dr_a dr_b [erfc(alpha r)/r]`; the
/// matching reciprocal term is built from `G_a G_b`. Those two are NOT the same
/// object up to a positive factor: Poisson summation gives
/// `sum_L d^2/dr_a dr_b [erf(alpha r)/r] = -(1/V) sum_G F(G) G_a G_b e^{iG.r}`,
/// so a reciprocal kernel written with `+G_a G_b` is the negative of the
/// real-space convention written with `+H_ab`.
///
/// The dipole-dipole channel already absorbs that minus, on the real-space side,
/// in [`AES_REAL_MUMU_SIGN`] — which is why its reciprocal energy is the
/// positive-definite `coeff * |S_mu|^2`. The charge-quadrupole channel uses
/// `+AES_QTHETA_COEFF` in real space, so the minus has to live here instead.
///
/// Getting this wrong does not show up in any derivative-vs-finite-difference
/// test, because those differentiate the same (wrong) energy; it shows up as a
/// dependence of the total energy on the Ewald splitting parameter, since real
/// and reciprocal space then no longer add up to one kernel. Measured before
/// this constant existed: 4.07e-4 Eh over alpha 0.16..0.32 on water in a 14 bohr
/// cube, vanishing to 5.3e-15 Eh with the charge-quadrupole channel masked off.
pub(crate) const AES_RECIP_QTHETA_SIGN: f64 = -1.0;
const DEFAULT_AES_CN_CUTOFF: f64 = 30.0;
/// pub(crate): `hessian::aes` reads the SAME `GFN2_PBC_AES_SWITCH_WIDTH`
/// knob, and the two share one cache entry (see `defaults::cached_env`), so
/// they must agree on the fallback or one of them would silently observe the
/// other's default.
pub(crate) const DEFAULT_PBC_AES_SWITCH_WIDTH: f64 = 2.0;

#[inline]
fn charged_background_allowed(
    dim: PeriodicDimensionality,
    charged_cell: ChargedCellTreatment,
) -> bool {
    matches!(
        dim,
        PeriodicDimensionality::ThreeD | PeriodicDimensionality::TwoD { .. }
    ) && charged_cell == ChargedCellTreatment::UniformNeutralizingBackground
}

#[derive(Clone, Copy, Debug)]
struct AesComponentMask {
    qmu: bool,
    mumu: bool,
    qtheta: bool,
}

impl AesComponentMask {
    #[inline]
    const fn all() -> Self {
        Self {
            qmu: true,
            mumu: true,
            qtheta: true,
        }
    }
    #[inline]
    fn any(self) -> bool {
        self.qmu || self.mumu || self.qtheta
    }
}

/// Runtime diagnostics for PBC AES gradient debugging.  The default leaves the
/// production energy unchanged.  For finite-difference isolation set, for
/// example, `GFN2_AES_REAL_COMPONENTS=qmu` or
/// `GFN2_AES_REAL_COMPONENTS=mumu,qtheta`.  The same mask is applied to energy,
/// potentials, and analytic gradients so selected checks remain variational.
fn parse_aes_component_mask(raw: &str) -> AesComponentMask {
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty() || text == "all" || text == "1" || text == "true" {
        return AesComponentMask::all();
    }
    if text == "none" || text == "0" || text == "false" {
        return AesComponentMask {
            qmu: false,
            mumu: false,
            qtheta: false,
        };
    }
    let mut mask = AesComponentMask {
        qmu: false,
        mumu: false,
        qtheta: false,
    };
    for part in text.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        match part.trim() {
            "" => {}
            "qmu" | "q-mu" | "charge-dipole" => mask.qmu = true,
            "mumu" | "mu-mu" | "dipole-dipole" => mask.mumu = true,
            "qtheta" | "q-theta" | "charge-quadrupole" => mask.qtheta = true,
            _ => {}
        }
    }
    mask
}

/// Component mask for one AES section.  `GFN2_AES_COMPONENTS` is a global
/// fallback; `GFN2_AES_REAL_COMPONENTS`, `GFN2_AES_RECIP_COMPONENTS`, and
/// `GFN2_AES_DAMPING_COMPONENTS` override it section-locally so diagnostics can
/// isolate real-space, reciprocal-space, and damping tensors independently.
/// Cached per section: these masks are consulted on every AES evaluation, so
/// once per SCC iteration per worker, and an uncached `env::var` there
/// serializes the whole rayon pool on the process environment lock (see
/// [`crate::defaults::cached_by_key`]). `section` is a `'static` literal so
/// it can serve as the cache key; the value still comes from the
/// section-local variable first and the global fallback second.
fn aes_component_mask_for_section(section: &'static str) -> AesComponentMask {
    crate::defaults::cached_by_key(section, || {
        if let Ok(raw) = env::var(format!("GFN2_AES_{section}_COMPONENTS")) {
            return parse_aes_component_mask(&raw);
        }
        if let Ok(raw) = env::var("GFN2_AES_COMPONENTS") {
            return parse_aes_component_mask(&raw);
        }
        AesComponentMask::all()
    })
}

fn aes_component_mask_from_env() -> AesComponentMask {
    aes_component_mask_for_section("DIRECT")
}

/// Cached for the same reason as [`aes_component_mask_for_section`].
fn aes_section_disabled(name: &'static str) -> bool {
    crate::defaults::cached_by_key(name, || {
        match env::var(format!("GFN2_AES_DISABLE_{name}")) {
            Ok(v) => matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ),
            Err(_) => false,
        }
    })
}

fn aes_section_disabled_any(names: &[&'static str]) -> bool {
    names.iter().any(|name| aes_section_disabled(name))
}

#[inline]
fn project_quadrupole_potentials_gfn2_raw_adjoint(qpots: &mut [Quadrupole]) {
    for q in qpots {
        *q = q.gfn2_traceless();
    }
}

/// Atom-resolved potential derivatives of the GFN2 anisotropic electrostatic
/// contribution with respect to q, mu and xTB-CAMM theta.
#[derive(Clone, Debug)]
pub struct AesPotentials {
    pub scalar: Vec<f64>,
    pub dipole: Vec<Vec3>,
    pub quadrupole: Vec<Quadrupole>,
    pub energy: f64,
    pub pair_energy: f64,
    pub onsite_polarization_energy: f64,
}

impl AesPotentials {
    pub fn zeros(natoms: usize) -> Self {
        Self {
            scalar: vec![0.0; natoms],
            dipole: vec![Vec3::zero(); natoms],
            quadrupole: vec![Quadrupole::default(); natoms],
            energy: 0.0,
            pair_energy: 0.0,
            onsite_polarization_energy: 0.0,
        }
    }

    fn finish(mut self) -> Self {
        self.energy = self.pair_energy + self.onsite_polarization_energy;
        // The SCF CAMM map stores quadrupoles in the xTB convention
        // theta = 1.5*Q - 0.5*Tr(Q)*I.  Before contracting the potential with raw
        // AO quadrupole integrals in the Fock builder, apply the adjoint of that
        // projection.  It is the same packed operation for this symmetric metric.
        project_quadrupole_potentials_gfn2_raw_adjoint(&mut self.quadrupole);
        self
    }
}

/// Direct real-space AES potentials.  This is retained for molecular systems and
/// for deliberately finite real-space tests.  Periodic 3D cells should normally
/// use `ewald_aes_potentials`, which adds the reciprocal-space AES field and
/// self term instead of cutting the multipolar field in real space.
pub fn direct_aes_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    cutoff: f64,
) -> Result<AesPotentials> {
    let _profile = crate::profile::scope("aes.direct_potentials");
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            nat
        )));
    }
    let damping = params.multipole_damping()?;
    let effective_cutoff = direct_aes_effective_cutoff(system, cutoff)?;
    let cn_cutoff =
        if system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite()) {
            0.0
        } else {
            effective_cutoff.max(DEFAULT_AES_CN_CUTOFF)
        };
    let cn = crate::coordination::coordination_numbers_with_radii(
        system,
        cn_cutoff,
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii =
        multipole_damping_radii(params, system, &cn, damping.shift, damping.kexp, damping.rmax)?;
    let mut out = AesPotentials::zeros(nat);

    for_each_directed_short_range_pair(system, effective_cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let f3 = aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp3);
        let f5 = aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp5);
        let (grad, hess) = screened_grad_hessian(r_ij, 0.0);
        accumulate_pair_with_kernels(
            grad,
            hess,
            multipoles[i],
            multipoles[j],
            f3,
            f5,
            0.5,
            i,
            j,
            aes_component_mask_from_env(),
            &mut out,
        );
        Ok(())
    })?;

    add_onsite_polarization(system, params, multipoles, &mut out)?;
    Ok(out.finish())
}

/// Exact partials of the DIRECT (molecular) AES pair energy with respect to the
/// five learnable damping globals, in the order
/// `[aesdmp3, aesdmp5, aesexp, aesshift, aesrmax]`, at frozen atomic
/// multipoles. NN-xTB parameter training (`crate::nn::param_grad`).
///
/// The on-site polarization term uses none of the five and is omitted; the CN
/// entering the damping radii is a pure geometry function, so it is a constant
/// here. Molecular only — the Ewald AES path splits the same kernel across
/// real/reciprocal/damping sections and is not differentiated here.
/// ...and the two PER-ATOM damping radius heads:
/// `(globals[5], dE/d(mprad)[nat], dE/d(mpvcn)[nat])`.
///
/// The walk already forms the per-atom radius adjoint `dE/dR_i` on its way to
/// the three radius globals; the two atom-resolved heads are that same adjoint
/// against two more chains, so they cost nothing extra. With
/// `R_i = R0_i + (rmax - R0_i) s_i`:
///
/// * `dR_i/dR0_i = 1 - s_i` — the radius is AFFINE in `R0`, since `s` does not
///   depend on it;
/// * `dR_i/dvCN_i == dR_i/dshift` — `vCN` and `shift` reach the model only
///   through the single combination `CN_i - vCN_i - shift`, so the two
///   derivative operators are identical (to all orders, which is also why the
///   NN Hessian's `RadiusJet` copies the whole `shift` row into its `vcn` row).
pub(crate) fn direct_aes_damping_partials_with_atom_radii(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    cutoff: f64,
) -> Result<([f64; 5], Vec<f64>, Vec<f64>)> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            nat
        )));
    }
    let damping = params.multipole_damping()?;
    let effective_cutoff = direct_aes_effective_cutoff(system, cutoff)?;
    let cn_cutoff =
        if system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite()) {
            0.0
        } else {
            effective_cutoff.max(DEFAULT_AES_CN_CUTOFF)
        };
    let cn = crate::coordination::coordination_numbers_with_radii(
        system,
        cn_cutoff,
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii =
        multipole_damping_radii(params, system, &cn, damping.shift, damping.kexp, damping.rmax)?;
    // R_i = base + (rmax - base)/(1 + exp(-kexp (CN_i - vCN_i - shift)))
    let mut dradius = vec![[0.0_f64; 3]; nat]; // [d/dkexp, d/dshift, d/drmax]
    // `dR_i/dR0_i = 1 - s_i` (the radius is affine in the base radius).
    let mut dradius_dr0 = vec![0.0_f64; nat];
    for (i, atom) in system.atoms.iter().enumerate() {
        let base = params.multipole_radius_for_atom(i, atom.z)?;
        let vcn = params.multipole_valence_cn_for_atom(i, atom.z)?;
        let arg = cn.get(i).copied().unwrap_or(0.0) - vcn - damping.shift;
        let t = (-damping.kexp * arg).exp();
        let denom = (1.0 + t) * (1.0 + t);
        dradius[i] = [
            (damping.rmax - base) * arg * t / denom,
            -(damping.rmax - base) * damping.kexp * t / denom,
            1.0 / (1.0 + t),
        ];
        dradius_dr0[i] = t / (1.0 + t);
    }
    let mask = aes_component_mask_from_env();
    let mut out = [0.0_f64; 5];
    let mut denergy_dradius = vec![0.0_f64; nat];
    for_each_directed_short_range_pair(system, effective_cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let (grad, hess) = screened_grad_hessian(r_ij, 0.0);
        let mi = multipoles[i];
        let mj = multipoles[j];
        // Kernel groups exactly as `accumulate_pair_with_kernels` weights them.
        let mut e3 = 0.0;
        let mut e5 = 0.0;
        if mask.qmu {
            e3 += mj.charge * mi.dipole.dot(grad) - mi.charge * mj.dipole.dot(grad);
        }
        if mask.mumu {
            e5 += AES_REAL_MUMU_SIGN * mi.dipole.dot(hess.mul_vec(mj.dipole));
        }
        if mask.qtheta {
            e5 += AES_QTHETA_COEFF
                * (mi.charge * mj.quadrupole.contract_hessian(hess)
                    + mj.charge * mi.quadrupole.contract_hessian(hess));
        }
        let r_safe = pair.r.max(DIST_EPS);
        let rho = (0.5 * (radii[i] + radii[j]) / r_safe).max(0.0);
        let (d3_dexp, d3_dr) = aes_damping_parameter_partials(rho, r_safe, damping.dmp3);
        let (d5_dexp, d5_dr) = aes_damping_parameter_partials(rho, r_safe, damping.dmp5);
        out[0] += 0.5 * d3_dexp * e3;
        out[1] += 0.5 * d5_dexp * e5;
        // f depends on R_i and R_j through 0.5(R_i + R_j) alone.
        let de_dr = 0.5 * (d3_dr * e3 + d5_dr * e5);
        denergy_dradius[i] += de_dr;
        denergy_dradius[j] += de_dr;
        Ok(())
    })?;
    let mut d_mprad = vec![0.0_f64; nat];
    let mut d_mpvcn = vec![0.0_f64; nat];
    for i in 0..nat {
        for (slot, d) in dradius[i].iter().enumerate() {
            out[2 + slot] += denergy_dradius[i] * d;
        }
        d_mprad[i] = denergy_dradius[i] * dradius_dr0[i];
        // `d/dvCN == d/dshift`: both enter only through `CN - vCN - shift`.
        d_mpvcn[i] = denergy_dradius[i] * dradius[i][1];
    }
    Ok((out, d_mprad, d_mpvcn))
}

/// `(df/d(dmp), df/dR_i)` of `f = 1/(1 + 6 rho^dmp)` with
/// `rho = 0.5 (R_i + R_j)/r`. The radius partial mirrors
/// [`aes_radial_damping_derivatives`].
#[inline]
fn aes_damping_parameter_partials(rho: f64, r: f64, dmp: f64) -> (f64, f64) {
    if rho <= 0.0 {
        return (0.0, 0.0);
    }
    let rho_d = rho.powf(dmp);
    let denom = 1.0 + 6.0 * rho_d;
    let df_ddmp = -6.0 * rho_d * rho.ln() / (denom * denom);
    if dmp == 0.0 {
        return (df_ddmp, 0.0);
    }
    let df_dri = -6.0 * dmp * rho.powf(dmp - 1.0) / (denom * denom) * (0.5 / r);
    (df_ddmp, df_dri)
}

/// Explicit Cartesian derivative of the direct AES pair kernel at fixed atomic
/// multipoles, using exactly the same symmetrised/direct-pair convention as
/// `direct_aes_potentials`.
///
/// This intentionally does not change the AES energy. It only adds the
/// derivative of the geometry-dependent kernel and of the CN-dependent damping
/// radii for the current energy path.
pub fn direct_aes_explicit_gradient_stress(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    cutoff: f64,
) -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            nat
        )));
    }
    let damping = params.multipole_damping()?;
    let effective_cutoff = direct_aes_effective_cutoff(system, cutoff)?;
    let cn_cutoff =
        if system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite()) {
            0.0
        } else {
            effective_cutoff.max(DEFAULT_AES_CN_CUTOFF)
        };
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cn_cutoff,
            ..CoordinationOptions::default()
        },
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii = multipole_damping_radii(
        params,
        system,
        &cn_deriv.cn,
        damping.shift,
        damping.kexp,
        damping.rmax,
    )?;
    let dradius_dcn = multipole_damping_radius_cn_derivatives(
        params,
        system,
        &cn_deriv.cn,
        damping.shift,
        damping.kexp,
        damping.rmax,
    )?;

    let mut grad = vec![Vec3::zero(); nat];
    let mut sigma = [[0.0_f64; 3]; 3];
    let mut denergy_dcn = vec![0.0_f64; nat];

    for_each_directed_short_range_pair(system, effective_cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr; // same convention as direct_aes_potentials
        let eval = aes_pair_symmetric_dual_gradient(
            r_ij,
            multipoles[i],
            multipoles[j],
            radii[i],
            radii[j],
            damping.dmp3,
            damping.dmp5,
            0.5,
            0.0,
            None,
            aes_component_mask_from_env(),
        );
        grad[i] += eval.dedr;
        grad[j] -= eval.dedr;
        add_strain_outer(&mut sigma, r_ij, eval.dedr);
        denergy_dcn[i] += eval.ded_ri * dradius_dcn[i];
        denergy_dcn[j] += eval.ded_rj * dradius_dcn[j];
        Ok(())
    })?;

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
        add_strain_outer(&mut sigma, pair.r_ij, g_j);
    }
    Ok((grad, strain_to_stress(system, sigma)))
}

pub fn direct_aes_explicit_gradient(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    cutoff: f64,
) -> Result<Vec<Vec3>> {
    Ok(direct_aes_explicit_gradient_stress(system, params, multipoles, cutoff)?.0)
}

#[derive(Clone, Copy, Debug)]
struct AesPairGradientEval {
    dedr: Vec3,
    ded_ri: f64,
    ded_rj: f64,
}

fn aes_pair_symmetric_dual_gradient(
    rvec: Vec3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    ri: f64,
    rj: f64,
    dmp3: f64,
    dmp5: f64,
    pair_weight: f64,
    damping_offset: f64,
    switch: Option<SmoothCutoff>,
    mask: AesComponentMask,
) -> AesPairGradientEval {
    let x = Dual3::variable(rvec.x, 0);
    let y = Dual3::variable(rvec.y, 1);
    let z = Dual3::variable(rvec.z, 2);
    let r2 = x * x + y * y + z * z;
    let r = r2.sqrt();
    let inv_r = r.recip();
    let inv_r2 = inv_r * inv_r;
    let inv_r3 = inv_r2 * inv_r;
    let inv_r5 = inv_r3 * inv_r2;

    let gx = -x * inv_r3;
    let gy = -y * inv_r3;
    let gz = -z * inv_r3;
    let hxx = Dual3::from(3.0) * x * x * inv_r5 - inv_r3;
    let hyy = Dual3::from(3.0) * y * y * inv_r5 - inv_r3;
    let hzz = Dual3::from(3.0) * z * z * inv_r5 - inv_r3;
    let hxy = Dual3::from(3.0) * x * y * inv_r5;
    let hxz = Dual3::from(3.0) * x * z * inv_r5;
    let hyz = Dual3::from(3.0) * y * z * inv_r5;

    // Mirror accumulate_pair_with_kernels exactly for the alpha=0 direct AES
    // path: symmetrised q--mu/q--theta terms inside a directed-pair record and
    // pair_weight=1/2 from the caller.  The mask is passed by the caller so
    // section diagnostics remain local (real/reciprocal/damping).
    // Antisymmetric charge-dipole (q_j*mu_i - q_i*mu_j) to match the energy in
    // `accumulate_pair_with_kernels`; the symmetric form cancels over directed pairs.
    let e_qmu_raw = gx * (mj.charge * mi.dipole.x - mi.charge * mj.dipole.x)
        + gy * (mj.charge * mi.dipole.y - mi.charge * mj.dipole.y)
        + gz * (mj.charge * mi.dipole.z - mi.charge * mj.dipole.z);
    let e_mumu_raw = hessian_bilinear_dual(hxx, hxy, hyy, hxz, hyz, hzz, mi.dipole, mj.dipole)
        * AES_REAL_MUMU_SIGN;
    let theta_j_h = quadrupole_hessian_contract_dual(mj.quadrupole, hxx, hxy, hyy, hxz, hyz, hzz);
    let theta_i_h = quadrupole_hessian_contract_dual(mi.quadrupole, hxx, hxy, hyy, hxz, hyz, hzz);
    let e_qtheta_raw =
        theta_j_h * (AES_QTHETA_COEFF * mi.charge) + theta_i_h * (AES_QTHETA_COEFF * mj.charge);
    let e_qmu = if mask.qmu {
        e_qmu_raw
    } else {
        Dual3::from(0.0)
    };
    let e_mumu = if mask.mumu {
        e_mumu_raw
    } else {
        Dual3::from(0.0)
    };
    let e_qtheta = if mask.qtheta {
        e_qtheta_raw
    } else {
        Dual3::from(0.0)
    };
    let e5 = e_mumu + e_qtheta;

    let f3 = aes_radial_damping_dual(r, ri, rj, dmp3);
    let f5 = aes_radial_damping_dual(r, ri, rj, dmp5);
    let mut f3_eff = f3 + Dual3::from(damping_offset);
    let mut f5_eff = f5 + Dual3::from(damping_offset);
    let switch_value = if let Some(sw) = switch {
        let s = smooth_switch_dual(r, sw);
        f3_eff = f3_eff * s;
        f5_eff = f5_eff * s;
        s.value
    } else {
        1.0
    };
    let total = (e_qmu * f3_eff + e5 * f5_eff) * pair_weight;

    let (_, _, df3_dri, df3_drj) = aes_radial_damping_derivatives(r.value, ri, rj, dmp3);
    let (_, _, df5_dri, df5_drj) = aes_radial_damping_derivatives(r.value, ri, rj, dmp5);
    AesPairGradientEval {
        dedr: Vec3::new(total.grad[0], total.grad[1], total.grad[2]),
        ded_ri: pair_weight * switch_value * (df3_dri * e_qmu.value + df5_dri * e5.value),
        ded_rj: pair_weight * switch_value * (df3_drj * e_qmu.value + df5_drj * e5.value),
    }
}

/// dR_i/dCN_i of the damping radii. Reads the per-atom base/vcn through
/// `params` for the same reason as [`multipole_damping_radii`].
#[inline]
fn multipole_damping_radius_cn_derivatives(
    params: &Gfn2Parameters,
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
            let t = (-kexp * arg).exp();
            Ok((rmax - base) * kexp * t / (1.0 + t).powi(2))
        })
        .collect()
}

#[inline]
fn aes_radial_damping_dual(r: Dual3, ri: f64, rj: f64, dmp: f64) -> Dual3 {
    let rho = r.recip() * (0.5 * (ri + rj));
    (Dual3::from(1.0) + rho.powf(dmp) * 6.0).recip()
}

#[inline]
fn aes_radial_damping_derivatives(r: f64, ri: f64, rj: f64, dmp: f64) -> (f64, f64, f64, f64) {
    let r_safe = r.max(DIST_EPS);
    let rho = (0.5 * (ri + rj) / r_safe).max(0.0);
    let rho_d = rho.powf(dmp);
    let denom = 1.0 + 6.0 * rho_d;
    let f = 1.0 / denom;
    if rho <= 0.0 || dmp == 0.0 {
        return (f, 0.0, 0.0, 0.0);
    }
    let common = -6.0 * dmp * rho.powf(dmp - 1.0) / (denom * denom);
    let df_dr = common * (-rho / r_safe);
    let df_dri = common * (0.5 / r_safe);
    (f, df_dr, df_dri, df_dri)
}

#[inline]
fn hessian_bilinear_dual(
    hxx: Dual3,
    hxy: Dual3,
    hyy: Dual3,
    hxz: Dual3,
    hyz: Dual3,
    hzz: Dual3,
    a: Vec3,
    b: Vec3,
) -> Dual3 {
    hxx * (a.x * b.x)
        + hyy * (a.y * b.y)
        + hzz * (a.z * b.z)
        + hxy * (a.x * b.y + a.y * b.x)
        + hxz * (a.x * b.z + a.z * b.x)
        + hyz * (a.y * b.z + a.z * b.y)
}

#[inline]
fn quadrupole_hessian_contract_dual(
    q: Quadrupole,
    hxx: Dual3,
    hxy: Dual3,
    hyy: Dual3,
    hxz: Dual3,
    hyz: Dual3,
    hzz: Dual3,
) -> Dual3 {
    hxx * q.xx + hyy * q.yy + hzz * q.zz + (hxy * q.xy + hxz * q.xz + hyz * q.yz) * 2.0
}

#[derive(Clone, Copy, Debug, Default)]
struct Dual3 {
    value: f64,
    grad: [f64; 3],
}
impl Dual3 {
    #[inline]
    fn variable(value: f64, axis: usize) -> Self {
        let mut grad = [0.0; 3];
        grad[axis] = 1.0;
        Self { value, grad }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let v = self.value.sqrt();
        let scale = if v > DIST_EPS { 0.5 / v } else { 0.0 };
        Self {
            value: v,
            grad: [
                self.grad[0] * scale,
                self.grad[1] * scale,
                self.grad[2] * scale,
            ],
        }
    }
    #[inline]
    fn recip(self) -> Self {
        let v = 1.0 / self.value;
        let scale = -v * v;
        Self {
            value: v,
            grad: [
                self.grad[0] * scale,
                self.grad[1] * scale,
                self.grad[2] * scale,
            ],
        }
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if self.value <= 0.0 {
            return Self {
                value: self.value.max(0.0).powf(p),
                grad: [0.0; 3],
            };
        }
        let v = self.value.powf(p);
        let scale = p * self.value.powf(p - 1.0);
        Self {
            value: v,
            grad: [
                self.grad[0] * scale,
                self.grad[1] * scale,
                self.grad[2] * scale,
            ],
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let v = self.value.exp();
        Self {
            value: v,
            grad: [self.grad[0] * v, self.grad[1] * v, self.grad[2] * v],
        }
    }
}
impl From<f64> for Dual3 {
    fn from(value: f64) -> Self {
        Self {
            value,
            grad: [0.0; 3],
        }
    }
}
impl std::ops::Add for Dual3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            grad: [
                self.grad[0] + rhs.grad[0],
                self.grad[1] + rhs.grad[1],
                self.grad[2] + rhs.grad[2],
            ],
        }
    }
}
impl std::ops::Sub for Dual3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            grad: [
                self.grad[0] - rhs.grad[0],
                self.grad[1] - rhs.grad[1],
                self.grad[2] - rhs.grad[2],
            ],
        }
    }
}
impl std::ops::Neg for Dual3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            grad: [-self.grad[0], -self.grad[1], -self.grad[2]],
        }
    }
}
impl std::ops::Mul for Dual3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            grad: [
                self.grad[0] * rhs.value + rhs.grad[0] * self.value,
                self.grad[1] * rhs.value + rhs.grad[1] * self.value,
                self.grad[2] * rhs.value + rhs.grad[2] * self.value,
            ],
        }
    }
}
impl std::ops::Mul<f64> for Dual3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            value: self.value * rhs,
            grad: [self.grad[0] * rhs, self.grad[1] * rhs, self.grad[2] * rhs],
        }
    }
}
impl std::ops::Mul<Dual3> for f64 {
    type Output = Dual3;
    fn mul(self, rhs: Dual3) -> Dual3 {
        rhs * self
    }
}
impl std::ops::Div<f64> for Dual3 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        self * (1.0 / rhs)
    }
}

fn direct_aes_effective_cutoff(system: &PeriodicSystem, requested_cutoff: f64) -> Result<f64> {
    if requested_cutoff.is_finite() && requested_cutoff > 0.0 {
        return Ok(requested_cutoff.max(1.0e-8));
    }
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ZeroD => Ok(0.0),
        PeriodicDimensionality::OneD { .. } => Err(Gfn2Error::InvalidInput(
            "direct AES for 1D periodic systems is a finite-range fallback; pass an explicit positive --aes-cutoff or implement/use a validated 1D long-range backend".to_string(),
        )),
        PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => Err(Gfn2Error::InvalidInput(
            "direct AES for periodic 2D/3D cells would silently truncate long-range multipole fields; use the Ewald AES path or pass an explicit validation cutoff only through a dedicated finite-range test".to_string(),
        )),
    }
}

/// Periodic AES potentials for 3D bulk cells and 2D slabs.
///
/// The implementation mirrors the energy-only multipolar Ewald path: an
/// unscreened q-mu/mu-mu/q-theta Ewald field is evaluated as screened real-space
/// + reciprocal + dipole self/surface term, and the finite GFN2 AES damping is applied as
/// a short-range correction `(f_dmp - 1) * unscreened_kernel`.  This avoids the
/// earlier SCF approximation where the AES field was simply truncated in real
/// space, which is especially problematic for polar or ionic crystals.
pub fn ewald_aes_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    charged_cell: ChargedCellTreatment,
    damping_cutoff: f64,
) -> Result<AesPotentials> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            nat
        )));
    }
    let Some(lattice) = &system.lattice else {
        return direct_aes_potentials(system, params, multipoles, damping_cutoff);
    };
    let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    let dim = periodic_dimensionality(Some(lattice));
    let (eval_system, slab_axis) = match dim {
        PeriodicDimensionality::ThreeD => (system.clone(), None),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            (fully_periodic_clone(system)?, Some(nonperiodic_axis))
        }
        _ => return direct_aes_potentials(system, params, multipoles, damping_cutoff),
    };
    if total_charge.abs() > NEUTRAL_EPS && !charged_background_allowed(dim, charged_cell) {
        return Err(Gfn2Error::InvalidInput(format!(
            "periodic AES Ewald requires neutral multipolar charges unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
        )));
    }

    let mut out = AesPotentials::zeros(nat);
    if !aes_section_disabled_any(&["REAL"]) {
        add_screened_real_aes(&eval_system, multipoles, ewald, &mut out)?;
    }
    if !aes_section_disabled_any(&["RECIP", "RECIPROCAL"]) {
        add_reciprocal_aes(&eval_system, multipoles, ewald, &mut out)?;
    }
    if !aes_section_disabled_any(&["SELF"]) {
        add_dipole_self_aes(multipoles, ewald, &mut out);
    }
    if let Some(axis) = slab_axis {
        if !aes_section_disabled_any(&["SURFACE"]) {
            add_slab_surface_aes(system, multipoles, axis, charged_cell, &mut out)?;
        }
    }
    // The damping correction is the short-range GFN2 AES replacement of the
    // unscreened multipolar kernel.  In 2D it follows the declared periodic axes
    // rather than reintroducing artificial slab replicas along the non-periodic axis.
    if !aes_section_disabled_any(&["DAMPING"]) {
        add_damping_correction(system, params, multipoles, ewald, damping_cutoff, &mut out)?;
    }
    if !aes_section_disabled_any(&["ONSITE", "AXC"]) {
        add_onsite_polarization(system, params, multipoles, &mut out)?;
    }
    Ok(out.finish())
}

#[derive(Clone, Debug)]
struct CachedAesPair {
    i: usize,
    j: usize,
    grad: Vec3,
    hess: Hessian3,
    f3: f64,
    f5: f64,
    weight: f64,
}

#[derive(Clone, Debug)]
struct CachedReciprocalAes {
    g: Vec3,
    coeff: f64,
    phases: Vec<Complex>,
}

#[derive(Clone, Debug)]
pub struct EwaldAesPotentialCache {
    system: PeriodicSystem,
    real_pairs: Vec<CachedAesPair>,
    damping_pairs: Vec<CachedAesPair>,
    reciprocal: Vec<CachedReciprocalAes>,
    dipole_kernels: Vec<f64>,
    quadrupole_kernels: Vec<f64>,
    ewald: EwaldOptions,
    charged_cell: ChargedCellTreatment,
    slab_axis: Option<usize>,
}

pub fn prepare_ewald_aes_potential_cache(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    ewald: EwaldOptions,
    charged_cell: ChargedCellTreatment,
    damping_cutoff: f64,
) -> Result<Option<EwaldAesPotentialCache>> {
    let Some(lattice) = &system.lattice else {
        return Ok(None);
    };
    let dim = periodic_dimensionality(Some(lattice));
    let (eval_system, slab_axis) = match dim {
        PeriodicDimensionality::ThreeD => (system.clone(), None),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            (fully_periodic_clone(system)?, Some(nonperiodic_axis))
        }
        _ => return Ok(None),
    };

    let mut real_pairs = Vec::new();
    for_each_directed_short_range_pair(&eval_system, ewald.real_cutoff, |pair| {
        let r_ij = -pair.dr;
        let (grad, hess) = screened_grad_hessian(r_ij, ewald.alpha);
        real_pairs.push(CachedAesPair {
            i: pair.i,
            j: pair.j,
            grad,
            hess,
            f3: 1.0,
            f5: 1.0,
            weight: 0.5,
        });
        Ok(())
    })?;

    let damping = params.multipole_damping()?;
    let cutoff = if damping_cutoff.is_finite() && damping_cutoff > 0.0 {
        damping_cutoff.max(1.0e-8)
    } else {
        ewald.real_cutoff.max(1.0e-8)
    };
    let cn = crate::coordination::coordination_numbers_with_radii(
        system,
        cutoff.max(DEFAULT_AES_CN_CUTOFF),
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii =
        multipole_damping_radii(params, system, &cn, damping.shift, damping.kexp, damping.rmax)?;
    let switch = pbc_aes_switch(system, cutoff)?;
    let mut damping_pairs = Vec::new();
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        let sw = switch.map(|s| s.value(pair.r)).unwrap_or(1.0);
        if sw == 0.0 {
            return Ok(());
        }
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let (grad, hess) = screened_grad_hessian(r_ij, 0.0);
        damping_pairs.push(CachedAesPair {
            i,
            j,
            grad,
            hess,
            f3: (aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp3) - 1.0)
                * sw,
            f5: (aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp5) - 1.0)
                * sw,
            weight: 0.5,
        });
        Ok(())
    })?;

    let eval_lattice = eval_system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "cached AES reciprocal field requested without a lattice".to_string(),
        )
    })?;
    let volume = eval_lattice.volume();
    let mut reciprocal = Vec::new();
    for (_hkl, g) in eval_lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * ewald.alpha * ewald.alpha)).exp() / g2;
        let phases = eval_system
            .atoms
            .iter()
            .map(|atom| {
                let phase = g.dot(atom.position);
                Complex::new(phase.cos(), phase.sin())
            })
            .collect::<Vec<_>>();
        reciprocal.push(CachedReciprocalAes { g, coeff, phases });
    }

    let mut dipole_kernels = Vec::with_capacity(system.atoms.len());
    let mut quadrupole_kernels = Vec::with_capacity(system.atoms.len());
    for (i, atom) in system.atoms.iter().enumerate() {
        let elem = params.element_for_atom(i, atom.z)?;
        dipole_kernels.push(elem.dipole_kernel_model());
        quadrupole_kernels.push(elem.quadrupole_kernel_model());
    }

    Ok(Some(EwaldAesPotentialCache {
        system: system.clone(),
        real_pairs,
        damping_pairs,
        reciprocal,
        dipole_kernels,
        quadrupole_kernels,
        ewald,
        charged_cell,
        slab_axis,
    }))
}

impl EwaldAesPotentialCache {
    pub fn potentials(&self, multipoles: &[AtomicMultipole]) -> Result<AesPotentials> {
        let nat = self.system.atoms.len();
        if multipoles.len() != nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} multipoles for {} atoms",
                multipoles.len(),
                nat
            )));
        }
        let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
        let dim = periodic_dimensionality(self.system.lattice.as_ref());
        if total_charge.abs() > NEUTRAL_EPS && !charged_background_allowed(dim, self.charged_cell) {
            return Err(Gfn2Error::InvalidInput(format!(
                "periodic AES Ewald requires neutral multipolar charges unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
            )));
        }

        let mut out = AesPotentials::zeros(nat);
        if !aes_section_disabled_any(&["REAL"]) {
            let mask = aes_component_mask_for_section("REAL");
            for pair in &self.real_pairs {
                accumulate_pair_with_kernels(
                    pair.grad,
                    pair.hess,
                    multipoles[pair.i],
                    multipoles[pair.j],
                    pair.f3,
                    pair.f5,
                    pair.weight,
                    pair.i,
                    pair.j,
                    mask,
                    &mut out,
                );
            }
        }
        if !aes_section_disabled_any(&["RECIP", "RECIPROCAL"]) {
            let mask = aes_component_mask_for_section("RECIP");
            let mut cq = vec![Complex::zero(); nat];
            let mut cmu = vec![Complex::zero(); nat];
            let mut cqt = vec![Complex::zero(); nat];
            for term in &self.reciprocal {
                let mut sq = Complex::zero();
                let mut smu = Complex::zero();
                let mut sqt = Complex::zero();
                for (i, (&expikr, m)) in term.phases.iter().zip(multipoles.iter()).enumerate() {
                    cq[i] = expikr * m.charge;
                    let kgmu = term.g.dot(m.dipole);
                    cmu[i] = Complex::new(-kgmu * expikr.im, kgmu * expikr.re);
                    let kqk = m.quadrupole.contract_vecs(term.g, term.g);
                    cqt[i] = expikr * (AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF * kqk);
                    sq += cq[i];
                    smu += cmu[i];
                    sqt += cqt[i];
                }
                let e_qmu = if mask.qmu {
                    term.coeff * 2.0 * (sq * smu.conj()).re
                } else {
                    0.0
                };
                let e_mumu = if mask.mumu {
                    term.coeff * smu.abs2()
                } else {
                    0.0
                };
                let e_qtheta = if mask.qtheta {
                    term.coeff * 2.0 * (sq * sqt.conj()).re
                } else {
                    0.0
                };
                out.pair_energy += e_qmu + e_mumu + e_qtheta;
                for (i, &exp_i) in term.phases.iter().enumerate() {
                    add_reciprocal_atom_potentials_fast(
                        &mut out, i, term.g, term.coeff, sq, smu, sqt, exp_i, mask,
                    );
                }
            }
        }
        if !aes_section_disabled_any(&["SELF"]) {
            add_dipole_self_aes(multipoles, self.ewald, &mut out);
        }
        if let Some(axis) = self.slab_axis {
            if !aes_section_disabled_any(&["SURFACE"]) {
                add_slab_surface_aes(&self.system, multipoles, axis, self.charged_cell, &mut out)?;
            }
        }
        if !aes_section_disabled_any(&["DAMPING"]) {
            let mask = aes_component_mask_for_section("DAMPING");
            for pair in &self.damping_pairs {
                accumulate_pair_with_kernels(
                    pair.grad,
                    pair.hess,
                    multipoles[pair.i],
                    multipoles[pair.j],
                    pair.f3,
                    pair.f5,
                    pair.weight,
                    pair.i,
                    pair.j,
                    mask,
                    &mut out,
                );
            }
        }
        if !aes_section_disabled_any(&["ONSITE", "AXC"]) {
            for (i, m) in multipoles.iter().enumerate() {
                let dker = self.dipole_kernels[i];
                let qker = self.quadrupole_kernels[i];
                out.onsite_polarization_energy += dker * m.dipole.norm2();
                out.dipole[i] += m.dipole * (2.0 * dker);
                let qnorm = quadrupole_norm2(m.quadrupole);
                out.onsite_polarization_energy += qker * qnorm;
                out.quadrupole[i].xx += 2.0 * qker * m.quadrupole.xx;
                out.quadrupole[i].xy += 4.0 * qker * m.quadrupole.xy;
                out.quadrupole[i].yy += 2.0 * qker * m.quadrupole.yy;
                out.quadrupole[i].xz += 4.0 * qker * m.quadrupole.xz;
                out.quadrupole[i].yz += 4.0 * qker * m.quadrupole.yz;
                out.quadrupole[i].zz += 2.0 * qker * m.quadrupole.zz;
            }
        }
        Ok(out.finish())
    }
}

/// Explicit Cartesian derivative of the periodic AES kernel at fixed atomic
/// multipoles for 3D bulk cells and Yeh--Berkowitz-style 2D slabs.  This is the
/// position derivative companion of `ewald_aes_potentials`: screened real-space
/// Ewald term, reciprocal term, slab surface correction, and short-range GFN2
/// damping replacement are all differentiated analytically.  On-site DPOL/QPOL
/// polarization and dipole self terms are position-independent at fixed
/// multipoles; their density/moment derivatives enter through the Fock/Pulay
/// path.
pub fn ewald_aes_explicit_gradient_stress(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    charged_cell: ChargedCellTreatment,
    damping_cutoff: f64,
) -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} multipoles for {} atoms",
            multipoles.len(),
            nat
        )));
    }
    let Some(lattice) = &system.lattice else {
        return direct_aes_explicit_gradient_stress(system, params, multipoles, damping_cutoff);
    };
    let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    let dim = periodic_dimensionality(Some(lattice));
    let (eval_system, slab_axis) = match dim {
        PeriodicDimensionality::ThreeD => (system.clone(), None),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            (fully_periodic_clone(system)?, Some(nonperiodic_axis))
        }
        _ => {
            return direct_aes_explicit_gradient_stress(system, params, multipoles, damping_cutoff)
        }
    };
    if total_charge.abs() > NEUTRAL_EPS && !charged_background_allowed(dim, charged_cell) {
        return Err(Gfn2Error::InvalidInput(format!(
            "periodic AES Ewald gradient requires neutral multipolar charges unless --charged-pbc background is selected; total charge = {total_charge:.8e}"
        )));
    }

    let mut grad = vec![Vec3::zero(); nat];
    let mut sigma = [[0.0_f64; 3]; 3];
    if !aes_section_disabled_any(&["REAL"]) {
        add_screened_real_aes_gradient_stress(
            &eval_system,
            multipoles,
            ewald,
            &mut grad,
            &mut sigma,
        )?;
    }
    if !aes_section_disabled_any(&["RECIP", "RECIPROCAL"]) {
        add_reciprocal_aes_gradient_stress(&eval_system, multipoles, ewald, &mut grad, &mut sigma)?;
    }
    if let Some(axis) = slab_axis {
        if !aes_section_disabled_any(&["SURFACE"]) {
            add_slab_surface_aes_gradient_stress(
                system,
                multipoles,
                axis,
                charged_cell,
                &mut grad,
                &mut sigma,
            )?;
        }
    }
    if !aes_section_disabled_any(&["DAMPING"]) {
        add_damping_correction_gradient_stress(
            system,
            params,
            multipoles,
            ewald,
            damping_cutoff,
            &mut grad,
            &mut sigma,
        )?;
    }
    Ok((grad, strain_to_stress(system, sigma)))
}

pub fn ewald_aes_explicit_gradient(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    charged_cell: ChargedCellTreatment,
    damping_cutoff: f64,
) -> Result<Vec<Vec3>> {
    Ok(ewald_aes_explicit_gradient_stress(
        system,
        params,
        multipoles,
        ewald,
        charged_cell,
        damping_cutoff,
    )?
    .0)
}

pub(crate) fn fully_periodic_clone(system: &PeriodicSystem) -> Result<PeriodicSystem> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("slab AES Ewald needs a lattice".to_string()))?;
    Ok(PeriodicSystem::new(
        system.atoms.clone(),
        Some(Lattice::new(lattice.cell, [true, true, true])?),
    ))
}

pub(crate) fn slab_normal(lattice: &Lattice, nonperiodic_axis: usize) -> Result<Vec3> {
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

pub(crate) fn slab_background_center(
    system: &PeriodicSystem,
    normal: Vec3,
    total_charge: f64,
    charged_cell: ChargedCellTreatment,
) -> Result<Vec3> {
    if total_charge.abs() <= NEUTRAL_EPS
        || charged_cell != ChargedCellTreatment::UniformNeutralizingBackground
    {
        return Ok(Vec3::zero());
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("slab AES background needs a lattice".to_string())
    })?;
    let center = (lattice.cell.col[0] + lattice.cell.col[1] + lattice.cell.col[2]) * 0.5;
    Ok(normal * normal.dot(center))
}

fn add_screened_real_aes(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    out: &mut AesPotentials,
) -> Result<()> {
    for_each_directed_short_range_pair(system, ewald.real_cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let (grad, hess) = screened_grad_hessian(r_ij, ewald.alpha);
        accumulate_pair_with_kernels(
            grad,
            hess,
            multipoles[i],
            multipoles[j],
            1.0,
            1.0,
            0.5,
            i,
            j,
            aes_component_mask_for_section("REAL"),
            out,
        );
        Ok(())
    })
}

pub(crate) fn pbc_aes_switch(system: &PeriodicSystem, cutoff: f64) -> Result<Option<SmoothCutoff>> {
    if system.lattice.is_none() {
        return Ok(None);
    }
    let width = crate::defaults::cached_env("GFN2_PBC_AES_SWITCH_WIDTH", |v| {
        v.and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(DEFAULT_PBC_AES_SWITCH_WIDTH)
            .max(0.0)
    });
    if width <= 0.0 {
        return Ok(None);
    }
    Ok(Some(SmoothCutoff::new(cutoff, width.min(0.25 * cutoff))?))
}

#[inline]
fn smooth_switch_dual(r: Dual3, sw: SmoothCutoff) -> Dual3 {
    let (value, deriv) = sw.value_derivative(r.value);
    Dual3 {
        value,
        grad: [r.grad[0] * deriv, r.grad[1] * deriv, r.grad[2] * deriv],
    }
}

fn add_damping_correction(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    damping_cutoff: f64,
    out: &mut AesPotentials,
) -> Result<()> {
    let damping = params.multipole_damping()?;
    let cutoff = if damping_cutoff.is_finite() && damping_cutoff > 0.0 {
        damping_cutoff.max(1.0e-8)
    } else {
        ewald.real_cutoff.max(1.0e-8)
    };
    let cn = crate::coordination::coordination_numbers_with_radii(
        system,
        cutoff.max(DEFAULT_AES_CN_CUTOFF),
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii =
        multipole_damping_radii(params, system, &cn, damping.shift, damping.kexp, damping.rmax)?;
    let switch = pbc_aes_switch(system, cutoff)?;
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let sw = switch.map(|s| s.value(pair.r)).unwrap_or(1.0);
        if sw == 0.0 {
            return Ok(());
        }
        let f3 =
            (aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp3) - 1.0) * sw;
        let f5 =
            (aes_radial_damping_from_radii(pair.r, radii[i], radii[j], damping.dmp5) - 1.0) * sw;
        let (grad, hess) = screened_grad_hessian(r_ij, 0.0);
        accumulate_pair_with_kernels(
            grad,
            hess,
            multipoles[i],
            multipoles[j],
            f3,
            f5,
            0.5,
            i,
            j,
            aes_component_mask_for_section("DAMPING"),
            out,
        );
        Ok(())
    })
}

fn add_screened_real_aes_gradient_stress(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    grad: &mut [Vec3],
    sigma: &mut [[f64; 3]; 3],
) -> Result<()> {
    for_each_directed_short_range_pair(system, ewald.real_cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let dedr = aes_pair_symmetric_screened_dual_gradient(
            r_ij,
            multipoles[i],
            multipoles[j],
            ewald.alpha,
            Dual3::from(1.0),
            Dual3::from(1.0),
            0.5,
            aes_component_mask_for_section("REAL"),
        );
        grad[i] += dedr;
        grad[j] -= dedr;
        add_strain_outer(sigma, r_ij, dedr);
        Ok(())
    })
}

fn add_damping_correction_gradient_stress(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    damping_cutoff: f64,
    grad: &mut [Vec3],
    sigma: &mut [[f64; 3]; 3],
) -> Result<()> {
    let damping = params.multipole_damping()?;
    let cutoff = if damping_cutoff.is_finite() && damping_cutoff > 0.0 {
        damping_cutoff.max(1.0e-8)
    } else {
        ewald.real_cutoff.max(1.0e-8)
    };
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cutoff.max(DEFAULT_AES_CN_CUTOFF),
            ..CoordinationOptions::default()
        },
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let radii = multipole_damping_radii(
        params,
        system,
        &cn_deriv.cn,
        damping.shift,
        damping.kexp,
        damping.rmax,
    )?;
    let dradius_dcn = multipole_damping_radius_cn_derivatives(
        params,
        system,
        &cn_deriv.cn,
        damping.shift,
        damping.kexp,
        damping.rmax,
    )?;
    let switch = pbc_aes_switch(system, cutoff)?;
    let mut denergy_dcn = vec![0.0_f64; system.atoms.len()];

    for_each_directed_short_range_pair(system, cutoff, |pair| {
        let i = pair.i;
        let j = pair.j;
        let r_ij = -pair.dr;
        let eval = aes_pair_symmetric_dual_gradient(
            r_ij,
            multipoles[i],
            multipoles[j],
            radii[i],
            radii[j],
            damping.dmp3,
            damping.dmp5,
            0.5,
            -1.0,
            switch,
            aes_component_mask_for_section("DAMPING"),
        );
        grad[i] += eval.dedr;
        grad[j] -= eval.dedr;
        add_strain_outer(sigma, r_ij, eval.dedr);
        denergy_dcn[i] += eval.ded_ri * dradius_dcn[i];
        denergy_dcn[j] += eval.ded_rj * dradius_dcn[j];
        Ok(())
    })?;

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
        add_strain_outer(sigma, pair.r_ij, g_j);
    }
    Ok(())
}

fn add_reciprocal_aes_gradient_stress(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    grad: &mut [Vec3],
    sigma: &mut [[f64; 3]; 3],
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("AES reciprocal gradient requested without a lattice".to_string())
    })?;
    let volume = lattice.volume();
    let nat = system.atoms.len();
    let mut phases = vec![Complex::zero(); nat];
    let mut cq = vec![Complex::zero(); nat];
    let mut cmu = vec![Complex::zero(); nat];
    let mut cqt = vec![Complex::zero(); nat];

    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * ewald.alpha * ewald.alpha)).exp() / g2;

        let mut sq = Complex::zero();
        let mut smu = Complex::zero();
        let mut sqt = Complex::zero();
        for (i, atom) in system.atoms.iter().enumerate() {
            let ph = g.dot(atom.position);
            let expikr = Complex::new(ph.cos(), ph.sin());
            phases[i] = expikr;
            cq[i] = expikr * multipoles[i].charge;
            let kgmu = g.dot(multipoles[i].dipole);
            cmu[i] = Complex::new(-kgmu * expikr.im, kgmu * expikr.re);
            let kqk = multipoles[i].quadrupole.contract_vecs(g, g);
            cqt[i] = expikr * (AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF * kqk);
            sq += cq[i];
            smu += cmu[i];
            sqt += cqt[i];
        }

        // Differentiate the exact reciprocal AES energy expression by a
        // three-component dual phase for each atom.  This keeps O(NG) scaling by
        // replacing only the local atom contribution in the already accumulated
        // structure factors.
        let mask = aes_component_mask_for_section("RECIP");
        for i in 0..nat {
            let ph0 = g.dot(system.atoms[i].position);
            let ph = Dual3 {
                value: ph0,
                grad: [g.x, g.y, g.z],
            };
            let exp_dual = complex_phase_dual(ph);
            let kgmu = g.dot(multipoles[i].dipole);
            let kqk = multipoles[i].quadrupole.contract_vecs(g, g);

            let sq_d = ComplexDual3::from_complex(Complex::new(sq.re - cq[i].re, sq.im - cq[i].im))
                + exp_dual * multipoles[i].charge;
            let smu_d =
                ComplexDual3::from_complex(Complex::new(smu.re - cmu[i].re, smu.im - cmu[i].im))
                    + exp_dual.i_times() * kgmu;
            let sqt_d =
                ComplexDual3::from_complex(Complex::new(sqt.re - cqt[i].re, sqt.im - cqt[i].im))
                    + exp_dual * (AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF * kqk);

            let mut e = Dual3::from(0.0);
            if mask.qmu {
                e = e + (sq_d * smu_d.conj()).re() * 2.0;
            }
            if mask.mumu {
                e = e + smu_d.abs2();
            }
            if mask.qtheta {
                e = e + (sq_d * sqt_d.conj()).re() * 2.0;
            }
            let e = e * coeff;
            grad[i] += Vec3::new(e.grad[0], e.grad[1], e.grad[2]);
        }
        add_reciprocal_aes_strain(sigma, g, volume, ewald.alpha, multipoles, &phases, mask);
    }
    Ok(())
}

fn add_slab_surface_aes_gradient_stress(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    nonperiodic_axis: usize,
    charged_cell: ChargedCellTreatment,
    grad: &mut [Vec3],
    sigma: &mut [[f64; 3]; 3],
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("slab AES surface gradient requested without a lattice".to_string())
    })?;
    let normal = slab_normal(lattice, nonperiodic_axis)?;
    let (charge_moment, total_moment) =
        slab_normal_moments(system, multipoles, normal, charged_cell)?;
    let background_center = slab_background_center(
        system,
        normal,
        multipoles.iter().map(|m| m.charge).sum(),
        charged_cell,
    )?;
    let pref = 2.0 * PI / lattice.volume();
    // Both moments move with the atoms through the same `q_i n` derivative, so
    // the charge-square term subtracts inside the bracket exactly as it does
    // in the energy.
    for (i, m) in multipoles.iter().enumerate() {
        let gi = normal * (2.0 * pref * (total_moment - charge_moment) * m.charge);
        grad[i] += gi;
        add_center_strain(sigma, system.atoms[i].position - background_center, gi);
    }
    add_isotropic_strain(
        sigma,
        -pref * (total_moment * total_moment - charge_moment * charge_moment),
    );
    Ok(())
}

fn aes_pair_symmetric_screened_dual_gradient(
    rvec: Vec3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    alpha: f64,
    f3: Dual3,
    f5: Dual3,
    pair_weight: f64,
    mask: AesComponentMask,
) -> Vec3 {
    let (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz) = screened_grad_hessian_dual(rvec, alpha);
    // Antisymmetric charge-dipole (q_j*mu_i - q_i*mu_j) to match the energy in
    // `accumulate_pair_with_kernels`; the symmetric form cancels over directed pairs.
    let e_qmu_raw = gx * (mj.charge * mi.dipole.x - mi.charge * mj.dipole.x)
        + gy * (mj.charge * mi.dipole.y - mi.charge * mj.dipole.y)
        + gz * (mj.charge * mi.dipole.z - mi.charge * mj.dipole.z);
    let e_mumu_raw = hessian_bilinear_dual(hxx, hxy, hyy, hxz, hyz, hzz, mi.dipole, mj.dipole)
        * AES_REAL_MUMU_SIGN;
    let theta_j_h = quadrupole_hessian_contract_dual(mj.quadrupole, hxx, hxy, hyy, hxz, hyz, hzz);
    let theta_i_h = quadrupole_hessian_contract_dual(mi.quadrupole, hxx, hxy, hyy, hxz, hyz, hzz);
    let e_qtheta_raw =
        theta_j_h * (AES_QTHETA_COEFF * mi.charge) + theta_i_h * (AES_QTHETA_COEFF * mj.charge);
    let e_qmu = if mask.qmu {
        e_qmu_raw
    } else {
        Dual3::from(0.0)
    };
    let e_mumu = if mask.mumu {
        e_mumu_raw
    } else {
        Dual3::from(0.0)
    };
    let e_qtheta = if mask.qtheta {
        e_qtheta_raw
    } else {
        Dual3::from(0.0)
    };
    let total = (e_qmu * f3 + (e_mumu + e_qtheta) * f5) * pair_weight;
    Vec3::new(total.grad[0], total.grad[1], total.grad[2])
}

fn screened_grad_hessian_dual(
    rvec: Vec3,
    alpha: f64,
) -> (
    Dual3,
    Dual3,
    Dual3,
    Dual3,
    Dual3,
    Dual3,
    Dual3,
    Dual3,
    Dual3,
) {
    let x = Dual3::variable(rvec.x, 0);
    let y = Dual3::variable(rvec.y, 1);
    let z = Dual3::variable(rvec.z, 2);
    let r2 = x * x + y * y + z * z;
    let r = r2.sqrt();
    let inv_r = r.recip();
    let inv_r2 = inv_r * inv_r;
    let inv_r3 = inv_r2 * inv_r;
    let erfcv = dual_erfc_alpha(r, alpha);
    let expf = (r * r * (-(alpha * alpha))).exp();
    let c = 2.0 * alpha / PI.sqrt();
    let fp = -(erfcv * inv_r2) - expf * c * inv_r;
    let fpp = erfcv * 2.0 * inv_r3 + expf * (2.0 * c) * inv_r2 + expf * (2.0 * c * alpha * alpha);
    let common = (fpp - fp * inv_r) * inv_r2;
    let diag = fp * inv_r;
    let gx = x * (fp * inv_r);
    let gy = y * (fp * inv_r);
    let gz = z * (fp * inv_r);
    let hxx = common * x * x + diag;
    let hyy = common * y * y + diag;
    let hzz = common * z * z + diag;
    let hxy = common * x * y;
    let hxz = common * x * z;
    let hyz = common * y * z;
    (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz)
}

#[inline]
fn dual_erfc_alpha(r: Dual3, alpha: f64) -> Dual3 {
    if alpha == 0.0 {
        return Dual3::from(1.0);
    }
    let ar = alpha * r.value;
    let value = erfc(ar);
    let scale = -2.0 * alpha / PI.sqrt() * (-(ar * ar)).exp();
    Dual3 {
        value,
        grad: [r.grad[0] * scale, r.grad[1] * scale, r.grad[2] * scale],
    }
}

fn add_reciprocal_aes(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    out: &mut AesPotentials,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("AES reciprocal field requested without a lattice".to_string())
    })?;
    let volume = lattice.volume();

    let nat = system.atoms.len();
    let mut phases = vec![Complex::zero(); nat];
    let mut cq = vec![Complex::zero(); nat];
    let mut cmu = vec![Complex::zero(); nat];
    let mut cqt = vec![Complex::zero(); nat];
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * ewald.alpha * ewald.alpha)).exp() / g2;

        // Cache exp(i G.r_i) once per G-vector and reuse the same buffer across
        // all G-vectors.  The AES reciprocal field needs the same phases for the
        // structure factors and for atom-resolved q/mu/theta potentials; repeated
        // allocation and trig recomputation in separate loops was a pure cost bug.
        for (slot, atom) in phases.iter_mut().zip(system.atoms.iter()) {
            let phase = g.dot(atom.position);
            *slot = Complex::new(phase.cos(), phase.sin());
        }

        let mut sq = Complex::zero();
        let mut smu = Complex::zero();
        let mut sqt = Complex::zero();
        for (i, (&expikr, m)) in phases.iter().zip(multipoles.iter()).enumerate() {
            cq[i] = expikr * m.charge;
            let kgmu = g.dot(m.dipole);
            // i*(G.mu)*exp(iG.r)
            cmu[i] = Complex::new(-kgmu * expikr.im, kgmu * expikr.re);
            let kqk = m.quadrupole.contract_vecs(g, g);
            cqt[i] = expikr * (AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF * kqk);
            sq += cq[i];
            smu += cmu[i];
            sqt += cqt[i];
        }

        let mask = aes_component_mask_for_section("RECIP");
        let e_qmu = if mask.qmu {
            coeff * 2.0 * (sq * smu.conj()).re
        } else {
            0.0
        };
        let e_mumu = if mask.mumu { coeff * smu.abs2() } else { 0.0 };
        let e_qtheta = if mask.qtheta {
            coeff * 2.0 * (sq * sqt.conj()).re
        } else {
            0.0
        };
        out.pair_energy += e_qmu + e_mumu + e_qtheta;

        for (i, &exp_i) in phases.iter().enumerate() {
            add_reciprocal_atom_potentials_fast(out, i, g, coeff, sq, smu, sqt, exp_i, mask);
        }
    }
    Ok(())
}

#[inline]
fn complex_re_mul_conj(a: Complex, b: Complex) -> f64 {
    a.re * b.re + a.im * b.im
}

fn add_reciprocal_atom_potentials_fast(
    out: &mut AesPotentials,
    i: usize,
    g: Vec3,
    coeff: f64,
    sq: Complex,
    smu: Complex,
    sqt: Complex,
    exp_i: Complex,
    mask: AesComponentMask,
) {
    // Analytic derivative of the same reciprocal energy used for `pair_energy`:
    // E_G = c [2 Re(Sq Smu*) + |Smu|^2 + 2 Re(Sq Sqt*)].  The closed-form
    // derivatives below avoid per-component automatic differentiation in SCC
    // loops while preserving the same energy convention.
    if mask.qmu {
        out.scalar[i] += coeff * 2.0 * complex_re_mul_conj(exp_i, smu);
    }
    if mask.qtheta {
        out.scalar[i] += coeff * 2.0 * complex_re_mul_conj(exp_i, sqt);
    }

    // Collect the three axis derivatives into a fixed array and fold them onto
    // the dipole once. Each axis wrote a distinct component before, so this is
    // the same arithmetic in the same order - but the `axis` -> x/y/z dispatch
    // no longer needs a catch-all arm, so the panic path is gone rather than
    // merely unreachable.
    let axes = [g.x, g.y, g.z];
    let mut dipole_deriv = [0.0_f64; 3];
    for (deriv, gv) in dipole_deriv.iter_mut().zip(axes.iter().copied()) {
        let d_smu = Complex::new(-gv * exp_i.im, gv * exp_i.re); // d[i(G.mu)e^{iG.r}]/dmu_axis
        if mask.qmu {
            *deriv += coeff * 2.0 * complex_re_mul_conj(sq, d_smu);
        }
        if mask.mumu {
            *deriv += coeff * 2.0 * complex_re_mul_conj(smu, d_smu);
        }
    }
    out.dipole[i].x += dipole_deriv[0];
    out.dipole[i].y += dipole_deriv[1];
    out.dipole[i].z += dipole_deriv[2];

    if mask.qtheta {
        let sq_exp_conj = complex_re_mul_conj(sq, exp_i);
        let factors = [
            g.x * g.x,
            2.0 * g.x * g.y,
            g.y * g.y,
            2.0 * g.x * g.z,
            2.0 * g.y * g.z,
            g.z * g.z,
        ];
        // S_theta local contribution is c_theta (G^T theta G) e^{iG.r},
        // with c_theta = AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF = -1/3 for
        // the stored xTB traceless CAMM tensor. The sign MUST match the one
        // used when building `sqt` above: this block is the conjugate
        // dE/dtheta_i of the same energy, and an unsigned +1/3 here made the
        // reciprocal quadrupole potential the negative of the variational
        // derivative (caught by the analytic-vs-FD AES potential-derivative
        // tests at ~1e-4 on periodic water).
        let scale = 2.0 * coeff * AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF * sq_exp_conj;
        out.quadrupole[i].xx += scale * factors[0];
        out.quadrupole[i].xy += scale * factors[1];
        out.quadrupole[i].yy += scale * factors[2];
        out.quadrupole[i].xz += scale * factors[3];
        out.quadrupole[i].yz += scale * factors[4];
        out.quadrupole[i].zz += scale * factors[5];
    }
}

fn add_slab_surface_aes(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    nonperiodic_axis: usize,
    charged_cell: ChargedCellTreatment,
    out: &mut AesPotentials,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "slab AES surface correction requested without a lattice".to_string(),
        )
    })?;
    let normal = slab_normal(lattice, nonperiodic_axis)?;
    let (charge_moment, total_moment) =
        slab_normal_moments(system, multipoles, normal, charged_cell)?;
    let pref = 2.0 * PI / lattice.volume();
    // Only the part of the dipole-layer artifact this Ewald sum actually
    // produced. See [`slab_normal_moments`].
    out.pair_energy += pref * (total_moment * total_moment - charge_moment * charge_moment);
    let background_center = slab_background_center(
        system,
        normal,
        multipoles.iter().map(|m| m.charge).sum(),
        charged_cell,
    )?;
    // d/dq_i of the expression above: the charge-square term cancels the
    // charge part of the cross term, leaving twice the DIPOLE moment.
    let scalar_scale = 2.0 * pref * (total_moment - charge_moment);
    let dipole_scale = 2.0 * pref * total_moment;
    for (i, atom) in system.atoms.iter().enumerate() {
        out.scalar[i] += scalar_scale * normal.dot(atom.position - background_center);
        out.dipole[i] += normal * dipole_scale;
    }
    Ok(())
}

/// The two normal-direction moments a slab correction needs: the one built
/// from the point charges alone, and the total including the atomic dipoles.
///
/// The Yeh-Berkowitz correction removes the dipole-layer artifact a 3D Ewald
/// sum introduces when it is used on a slab. The artifact is `2 pi M_n^2 / V`
/// in the moment `M_n` of whatever the sum interacted, so the correction has to
/// match the sum it is correcting:
///
/// * the Coulomb Ewald sums charge-charge, and its correction uses the charge
///   moment `M^q` ([`crate::ko_ewald::ewald_coulomb_energy_slab_yb`]);
/// * this AES Ewald sums charge-dipole, dipole-dipole and charge-quadrupole
///   and deliberately leaves charge-charge to the Coulomb path, so its
///   artifact is `2 pi [(M^q + M^mu)^2 - (M^q)^2] / V` - the cross and
///   dipole-dipole parts only.
///
/// Using the full `(M^q + M^mu)^2` here would add a second copy of the
/// charge-charge correction that no sum produced. It is proportional to `1/V`,
/// so on a slab it decays only as one over the vacuum thickness: measured on a
/// water layer in a 12 x 12 bohr cell, the total energy drifted 1.4e-4 hartree
/// when the vacuum was doubled from 60 to 120 bohr, and halved with every
/// further doubling instead of converging.
pub(crate) fn slab_normal_moments(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    normal: Vec3,
    charged_cell: ChargedCellTreatment,
) -> Result<(f64, f64)> {
    let total_charge: f64 = multipoles.iter().map(|m| m.charge).sum();
    let background_center = slab_background_center(system, normal, total_charge, charged_cell)?;
    let mut charge_moment = 0.0;
    let mut dipole_moment = 0.0;
    for (m, atom) in multipoles.iter().zip(system.atoms.iter()) {
        charge_moment += m.charge * normal.dot(atom.position - background_center);
        dipole_moment += normal.dot(m.dipole);
    }
    Ok((charge_moment, charge_moment + dipole_moment))
}

fn add_dipole_self_aes(
    multipoles: &[AtomicMultipole],
    ewald: EwaldOptions,
    out: &mut AesPotentials,
) {
    let pref = -2.0 * ewald.alpha.powi(3) / (3.0 * PI.sqrt());
    for (i, m) in multipoles.iter().enumerate() {
        out.pair_energy += pref * m.dipole.norm2();
        out.dipole[i] += m.dipole * (2.0 * pref);
    }
}

fn accumulate_pair_with_kernels(
    grad: Vec3,
    hess: Hessian3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    f3: f64,
    f5: f64,
    pair_weight: f64,
    i: usize,
    j: usize,
    mask: AesComponentMask,
    out: &mut AesPotentials,
) {
    if !mask.any() {
        return;
    }

    let h_mu_j = hess.mul_vec(mj.dipole);
    let h_mu_i = hess.mul_vec(mi.dipole);
    let theta_j_h = mj.quadrupole.contract_hessian(hess);
    let theta_i_h = mi.quadrupole.contract_hessian(hess);

    if mask.qmu {
        // Charge-dipole must be ANTISYMMETRIC in i<->j (q_j*mu_i - q_i*mu_j). The
        // dipole field grad is odd in the connecting vector, so the symmetric form
        // (-q_i*mu_j - q_j*mu_i) cancels between the (i,j)/(j,i) directed pairs and
        // silently drops the entire charge-dipole AES (the largest pair term).
        // This matches tblite amat_sd: vdp(i)=sum_j (r_i-r_j) g3 q_j.
        let e_qmu = mj.charge * mi.dipole.dot(grad) - mi.charge * mj.dipole.dot(grad);
        out.pair_energy += pair_weight * f3 * e_qmu;
        out.scalar[i] += pair_weight * f3 * (-mj.dipole.dot(grad));
        out.scalar[j] += pair_weight * f3 * mi.dipole.dot(grad);
        out.dipole[i] += pair_weight * f3 * mj.charge * grad;
        out.dipole[j] += pair_weight * f3 * (-mi.charge) * grad;
    }

    if mask.mumu {
        let e_mumu = AES_REAL_MUMU_SIGN * mi.dipole.dot(h_mu_j);
        out.pair_energy += pair_weight * f5 * e_mumu;
        out.dipole[i] += pair_weight * f5 * AES_REAL_MUMU_SIGN * h_mu_j;
        out.dipole[j] += pair_weight * f5 * AES_REAL_MUMU_SIGN * h_mu_i;
    }

    if mask.qtheta {
        let e_qtheta = AES_QTHETA_COEFF * (mi.charge * theta_j_h + mj.charge * theta_i_h);
        out.pair_energy += pair_weight * f5 * e_qtheta;
        out.scalar[i] += pair_weight * f5 * AES_QTHETA_COEFF * theta_j_h;
        out.scalar[j] += pair_weight * f5 * AES_QTHETA_COEFF * theta_i_h;

        let qi = pair_weight * f5 * AES_QTHETA_COEFF * mi.charge;
        let qj = pair_weight * f5 * AES_QTHETA_COEFF * mj.charge;
        out.quadrupole[j].xx += qi * hess.xx;
        out.quadrupole[j].xy += 2.0 * qi * hess.xy;
        out.quadrupole[j].yy += qi * hess.yy;
        out.quadrupole[j].xz += 2.0 * qi * hess.xz;
        out.quadrupole[j].yz += 2.0 * qi * hess.yz;
        out.quadrupole[j].zz += qi * hess.zz;
        out.quadrupole[i].xx += qj * hess.xx;
        out.quadrupole[i].xy += 2.0 * qj * hess.xy;
        out.quadrupole[i].yy += qj * hess.yy;
        out.quadrupole[i].xz += 2.0 * qj * hess.xz;
        out.quadrupole[i].yz += 2.0 * qj * hess.yz;
        out.quadrupole[i].zz += qj * hess.zz;
    }
}

fn add_onsite_polarization(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    out: &mut AesPotentials,
) -> Result<()> {
    for (i, (atom, m)) in system.atoms.iter().zip(multipoles.iter()).enumerate() {
        let elem = params.element_for_atom(i, atom.z)?;
        let dker = elem.dipole_kernel_model();
        let qker = elem.quadrupole_kernel_model();
        out.onsite_polarization_energy += dker * m.dipole.norm2();
        out.dipole[i] += m.dipole * (2.0 * dker);

        let qnorm = quadrupole_norm2(m.quadrupole);
        out.onsite_polarization_energy += qker * qnorm;
        out.quadrupole[i].xx += 2.0 * qker * m.quadrupole.xx;
        out.quadrupole[i].xy += 4.0 * qker * m.quadrupole.xy;
        out.quadrupole[i].yy += 2.0 * qker * m.quadrupole.yy;
        out.quadrupole[i].xz += 4.0 * qker * m.quadrupole.xz;
        out.quadrupole[i].yz += 4.0 * qker * m.quadrupole.yz;
        out.quadrupole[i].zz += 2.0 * qker * m.quadrupole.zz;
    }
    Ok(())
}

/// Per-atom AES damping radii. The base radius and valence CN come from the
/// NN-xTB per-atom overlay when installed (learnable `atom.mprad` /
/// `atom.mpvcn`), else the element tables bit-identically — which is why this
/// takes `params` rather than reading the tables directly.
fn multipole_damping_radii(
    params: &Gfn2Parameters,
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

#[inline]
fn aes_radial_damping_from_radii(r: f64, ri: f64, rj: f64, dmp: f64) -> f64 {
    let rr = 0.5 * (ri + rj) / r.max(DIST_EPS);
    1.0 / (1.0 + 6.0 * rr.max(0.0).powf(dmp))
}

#[inline]
fn add_strain_outer(sigma: &mut [[f64; 3]; 3], r: Vec3, grad: Vec3) {
    let rv = r.to_array();
    let gv = grad.to_array();
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] += rv[a] * gv[b];
        }
    }
}

#[inline]
fn add_center_strain(sigma: &mut [[f64; 3]; 3], center: Vec3, grad: Vec3) {
    add_strain_outer(sigma, center, grad);
}

#[inline]
fn add_isotropic_strain(sigma: &mut [[f64; 3]; 3], value: f64) {
    for a in 0..3 {
        sigma[a][a] += value;
    }
}

#[inline]
fn strain_to_stress(system: &PeriodicSystem, sigma: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let volume = system
        .lattice
        .as_ref()
        .map(|l| l.volume())
        .unwrap_or(1.0)
        .max(1.0e-30);
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = sigma[a][b] / volume;
        }
    }
    stress
}

fn add_reciprocal_aes_strain(
    sigma: &mut [[f64; 3]; 3],
    g: Vec3,
    volume: f64,
    alpha: f64,
    multipoles: &[AtomicMultipole],
    phases: &[Complex],
    mask: AesComponentMask,
) {
    if !mask.any() {
        return;
    }
    let garr = g.to_array();
    let inv_alpha2 = 1.0 / (alpha * alpha).max(DIST_EPS * DIST_EPS);
    for a in 0..3 {
        for b in 0..3 {
            let dg = -garr[b];
            let gx = Dual1 {
                value: g.x,
                deriv: if a == 0 { dg } else { 0.0 },
            };
            let gy = Dual1 {
                value: g.y,
                deriv: if a == 1 { dg } else { 0.0 },
            };
            let gz = Dual1 {
                value: g.z,
                deriv: if a == 2 { dg } else { 0.0 },
            };
            let g2 = gx * gx + gy * gy + gz * gz;
            if g2.value <= DIST_EPS * DIST_EPS {
                continue;
            }
            let inv_v = Dual1 {
                value: 1.0 / volume,
                deriv: if a == b { -1.0 / volume } else { 0.0 },
            };
            let coeff = (2.0 * PI) * inv_v * (g2 * (-0.25 * inv_alpha2)).exp() * g2.recip();
            let mut sq = ComplexDual1::default();
            let mut smu = ComplexDual1::default();
            let mut sqt = ComplexDual1::default();
            for (&phase, m) in phases.iter().zip(multipoles.iter()) {
                let exp_dual = ComplexDual1::from_complex(phase);
                sq = sq + exp_dual * m.charge;
                let kgmu = gx * m.dipole.x + gy * m.dipole.y + gz * m.dipole.z;
                smu = smu + exp_dual.i_times() * kgmu;
                let q = m.quadrupole;
                let kqk = gx * gx * q.xx
                    + gx * gy * (2.0 * q.xy)
                    + gy * gy * q.yy
                    + gx * gz * (2.0 * q.xz)
                    + gy * gz * (2.0 * q.yz)
                    + gz * gz * q.zz;
                sqt = sqt + exp_dual * (kqk * AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF);
            }
            let mut e = Dual1::from(0.0);
            if mask.qmu {
                e = e + (sq * smu.conj()).re() * 2.0;
            }
            if mask.mumu {
                e = e + smu.abs2();
            }
            if mask.qtheta {
                e = e + (sq * sqt.conj()).re() * 2.0;
            }
            e = e * coeff;
            sigma[a][b] += e.deriv;
        }
    }
}

#[inline]
pub fn quadrupole_norm2(q: Quadrupole) -> f64 {
    q.xx * q.xx + q.yy * q.yy + q.zz * q.zz + 2.0 * (q.xy * q.xy + q.xz * q.xz + q.yz * q.yz)
}

#[inline]
pub fn quadrupole_dot(a: Quadrupole, b: Quadrupole) -> f64 {
    a.xx * b.xx + a.yy * b.yy + a.zz * b.zz + 2.0 * (a.xy * b.xy + a.xz * b.xz + a.yz * b.yz)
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

#[derive(Clone, Copy, Debug, Default)]
struct Dual1 {
    value: f64,
    deriv: f64,
}

impl Dual1 {
    #[inline]
    const fn from(value: f64) -> Self {
        Self { value, deriv: 0.0 }
    }
    #[inline]
    fn exp(self) -> Self {
        let v = self.value.exp();
        Self {
            value: v,
            deriv: self.deriv * v,
        }
    }
    #[inline]
    fn recip(self) -> Self {
        let v = 1.0 / self.value;
        Self {
            value: v,
            deriv: -self.deriv * v * v,
        }
    }
}

impl std::ops::Add for Dual1 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            deriv: self.deriv + rhs.deriv,
        }
    }
}
impl std::ops::Sub for Dual1 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            deriv: self.deriv - rhs.deriv,
        }
    }
}
impl std::ops::Neg for Dual1 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            deriv: -self.deriv,
        }
    }
}
impl std::ops::Mul for Dual1 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            deriv: self.deriv * rhs.value + self.value * rhs.deriv,
        }
    }
}
impl std::ops::Mul<f64> for Dual1 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            value: self.value * rhs,
            deriv: self.deriv * rhs,
        }
    }
}
impl std::ops::Mul<Dual1> for f64 {
    type Output = Dual1;
    fn mul(self, rhs: Dual1) -> Dual1 {
        rhs * self
    }
}
impl std::ops::Add<f64> for Dual1 {
    type Output = Self;
    fn add(self, rhs: f64) -> Self {
        Self {
            value: self.value + rhs,
            deriv: self.deriv,
        }
    }
}
impl std::ops::Sub<f64> for Dual1 {
    type Output = Self;
    fn sub(self, rhs: f64) -> Self {
        Self {
            value: self.value - rhs,
            deriv: self.deriv,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ComplexDual1 {
    re: Dual1,
    im: Dual1,
}

impl ComplexDual1 {
    #[inline]
    fn from_complex(z: Complex) -> Self {
        Self {
            re: Dual1::from(z.re),
            im: Dual1::from(z.im),
        }
    }
    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    fn re(self) -> Dual1 {
        self.re
    }
    #[inline]
    fn abs2(self) -> Dual1 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn i_times(self) -> Self {
        Self {
            re: -self.im,
            im: self.re,
        }
    }
}

impl std::ops::Add for ComplexDual1 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}
impl std::ops::Sub for ComplexDual1 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}
impl std::ops::Mul<f64> for ComplexDual1 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}
impl std::ops::Mul<Dual1> for ComplexDual1 {
    type Output = Self;
    fn mul(self, rhs: Dual1) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}
impl std::ops::Mul for ComplexDual1 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ComplexDual3 {
    re: Dual3,
    im: Dual3,
}

impl ComplexDual3 {
    #[inline]
    fn new(re: Dual3, im: Dual3) -> Self {
        Self { re, im }
    }
    #[inline]
    fn from_complex(z: Complex) -> Self {
        Self {
            re: Dual3::from(z.re),
            im: Dual3::from(z.im),
        }
    }
    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    fn re(self) -> Dual3 {
        self.re
    }
    #[inline]
    fn abs2(self) -> Dual3 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn i_times(self) -> Self {
        Self {
            re: -self.im,
            im: self.re,
        }
    }
}

#[inline]
fn complex_phase_dual(phase: Dual3) -> ComplexDual3 {
    let (s, c) = phase.value.sin_cos();
    ComplexDual3::new(
        Dual3 {
            value: c,
            grad: [-s * phase.grad[0], -s * phase.grad[1], -s * phase.grad[2]],
        },
        Dual3 {
            value: s,
            grad: [c * phase.grad[0], c * phase.grad[1], c * phase.grad[2]],
        },
    )
}

impl std::ops::Add for ComplexDual3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}
impl std::ops::Sub for ComplexDual3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}
impl std::ops::Mul<f64> for ComplexDual3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}
impl std::ops::Mul for ComplexDual3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}
