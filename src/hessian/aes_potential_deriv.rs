// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytic Cartesian derivatives of the frozen-multipole AES potentials
//! (`d V_AES / d R` at fixed atomic multipoles) for molecular (no-lattice)
//! systems — the exact replacement of the historical five-point finite
//! difference in the CPHF derivative machinery.
//!
//! For each directed pair (weight 1/2) the potentials are built from the
//! bare-Coulomb kernel derivatives `g = grad(1/r)`, `H = grad grad (1/r)`
//! and the damping factors `f3/f5(r, radii(CN))` exactly as in
//! `aes::direct_aes_potentials`; differentiating needs one more kernel rank
//! (the third-derivative tensor of `1/r`) plus the damping chain through the
//! CN-dependent damping radii. The quadrupole potentials get the same
//! `gfn2_traceless` adjoint projection as the production potentials, so the
//! output is directly comparable (and validated in the tests) against
//! [`super::response::cphf_aes_potential_derivatives_fd`].

use crate::aes::AesPotentials;
use crate::coordination::CoordinationOptions;
use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

const W_PAIR: f64 = 0.5;
const MUMU_SIGN: f64 = -1.0;
const QTHETA_COEFF: f64 = 1.0 / 3.0;
const DIST_EPS: f64 = 1.0e-12;

/// Symmetric 3x3 with the `Hessian3`-style layout, kept local so this module
/// does not depend on `multipole`'s pub(crate) internals.
#[derive(Clone, Copy, Default)]
struct Sym3 {
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    zz: f64,
}

impl Sym3 {
    fn mul_vec(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }
    fn column(&self, axis: usize) -> Vec3 {
        match axis {
            0 => Vec3::new(self.xx, self.xy, self.xz),
            1 => Vec3::new(self.xy, self.yy, self.yz),
            _ => Vec3::new(self.xz, self.yz, self.zz),
        }
    }
    fn contract_quadrupole(&self, q: crate::multipole::Quadrupole) -> f64 {
        q.xx * self.xx
            + q.yy * self.yy
            + q.zz * self.zz
            + 2.0 * (q.xy * self.xy + q.xz * self.xz + q.yz * self.yz)
    }
}

/// Radial factors of the (optionally Ewald-screened) Coulomb kernel
/// `phi(r) = erfc(alpha r)/r` and their combinations for the tensor
/// derivatives: with `A = (phi'' - phi'/r)/r^2` and `B = phi'/r`,
/// `grad phi = B x`, `H_ab = A x_a x_b + B d_ab`, and
/// `T3_abc = A' (x_c/r) x_a x_b + A (d_ac x_b + d_bc x_a) + B' (x_c/r) d_ab`
/// (`B' = A r`). At `alpha = 0` these reduce to the bare
/// `-1/r^3, 3/r^5, -15/r^7` ladder.
struct KernelRadial {
    a: f64,
    b: f64,
    da_dr: f64,
    db_dr: f64,
}

fn kernel_radial(r: f64, alpha: f64) -> KernelRadial {
    let (fp, fpp, fppp) = if alpha == 0.0 {
        let inv2 = 1.0 / (r * r);
        (-inv2, 2.0 * inv2 / r, -6.0 * inv2 * inv2)
    } else {
        let erfc = crate::math::erfc(alpha * r);
        let e = (-alpha * alpha * r * r).exp();
        let c = 2.0 * alpha / std::f64::consts::PI.sqrt();
        let fp = -erfc / (r * r) - c * e / r;
        let fpp = 2.0 * erfc / (r * r * r) + 2.0 * c * e / (r * r) + 2.0 * c * alpha * alpha * e;
        let fppp = -6.0 * erfc / (r * r * r * r)
            - 6.0 * c * e / (r * r * r)
            - 4.0 * c * alpha * alpha * e / r
            - 4.0 * c * alpha.powi(4) * r * e;
        (fp, fpp, fppp)
    };
    let a = (fpp - fp / r) / (r * r);
    let b = fp / r;
    let da_dr = (fppp - fpp / r + fp / (r * r)) / (r * r) - 2.0 * a / r;
    let db_dr = a * r;
    KernelRadial { a, b, da_dr, db_dr }
}

fn kernel_grad_scr(rvec: Vec3, k: &KernelRadial) -> Vec3 {
    rvec * k.b
}

fn kernel_hessian_scr(rvec: Vec3, k: &KernelRadial) -> Sym3 {
    Sym3 {
        xx: k.a * rvec.x * rvec.x + k.b,
        yy: k.a * rvec.y * rvec.y + k.b,
        zz: k.a * rvec.z * rvec.z + k.b,
        xy: k.a * rvec.x * rvec.y,
        xz: k.a * rvec.x * rvec.z,
        yz: k.a * rvec.y * rvec.z,
    }
}

fn kernel_third_slice_scr(rvec: Vec3, r: f64, k: &KernelRadial, axis: usize) -> Sym3 {
    let x = rvec.to_array();
    let c = axis;
    let xc_over_r = x[c] / r;
    let t = |a_idx: usize, b_idx: usize| -> f64 {
        let mut v = k.da_dr * xc_over_r * x[a_idx] * x[b_idx];
        if b_idx == c {
            v += k.a * x[a_idx];
        }
        if a_idx == c {
            v += k.a * x[b_idx];
        }
        if a_idx == b_idx {
            v += k.db_dr * xc_over_r;
        }
        v
    };
    Sym3 {
        xx: t(0, 0),
        xy: t(0, 1),
        yy: t(1, 1),
        xz: t(0, 2),
        yz: t(1, 2),
        zz: t(2, 2),
    }
}


/// Damping factor and its partials: `f = 1/(1 + 6 rr^dmp)` with
/// `rr = (ri + rj) / (2 r)`. Returns `(f, df/dr, df/d ri)` (the `rj` partial
/// equals the `ri` partial).
fn damping_partials(r: f64, ri: f64, rj: f64, dmp: f64) -> (f64, f64, f64) {
    let rr = 0.5 * (ri + rj) / r.max(DIST_EPS);
    let p = rr.max(0.0).powf(dmp);
    let f = 1.0 / (1.0 + 6.0 * p);
    // df/drr = -6 dmp rr^(dmp-1) f^2
    let df_drr = if rr > 0.0 {
        -6.0 * dmp * rr.powf(dmp - 1.0) * f * f
    } else {
        0.0
    };
    let drr_dr = -rr / r.max(DIST_EPS);
    let drr_dri = 0.5 / r.max(DIST_EPS);
    (f, df_drr * drr_dr, df_drr * drr_dri)
}

fn scale_add(dst: &mut AesPotentials, src: &AesPotentials, scale: f64) {
    for (d, s) in dst.scalar.iter_mut().zip(src.scalar.iter()) {
        *d += scale * s;
    }
    for (d, s) in dst.dipole.iter_mut().zip(src.dipole.iter()) {
        *d += *s * scale;
    }
    for (d, s) in dst.quadrupole.iter_mut().zip(src.quadrupole.iter()) {
        d.xx += scale * s.xx;
        d.xy += scale * s.xy;
        d.yy += scale * s.yy;
        d.xz += scale * s.xz;
        d.yz += scale * s.yz;
        d.zz += scale * s.zz;
    }
}

/// Production dispatcher: fully analytic derivatives for every system class,
/// mirroring `aes::ewald_aes_potentials`' own dispatch — the direct pair path
/// for molecules and 0D/1D cells, the Ewald path (real + reciprocal +
/// damping + slab surface) for 2D/3D. The historical five-point FD survives
/// only as the test oracle. `_fd_step` is retained for signature stability.
pub(crate) fn cphf_aes_potential_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
    _fd_step: f64,
) -> Result<Vec<AesPotentials>> {
    use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ThreeD | PeriodicDimensionality::TwoD { .. } => {
            periodic_aes_potential_derivatives(system, model, multipoles)
        }
        _ => cphf_aes_potential_derivatives_analytic(system, model, multipoles),
    }
}

/// Analytic `d V_AES / d R` for molecular systems at frozen multipoles.
pub(crate) fn cphf_aes_potential_derivatives_analytic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
) -> Result<Vec<AesPotentials>> {
    // Direct-path derivative: molecules and 0D/1D cells (the image pairs of
    // low-dimensional lattices flow through the same directed-pair iterator;
    // self-image pairs carry constant pair vectors and are handled inside
    // `pair_cartesian_and_radius_derivatives`).
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "AES potential derivative multipole count mismatch".to_string(),
        ));
    }
    let ndim = 3 * nat;
    let damping = model.params.multipole_damping()?;
    let effective_cutoff = model.cutoffs.aes;
    let no_cutoff_molecule = effective_cutoff <= 0.0 || !effective_cutoff.is_finite();
    let cn_cutoff = if no_cutoff_molecule {
        0.0
    } else {
        effective_cutoff.max(30.0)
    };
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cn_cutoff,
            smooth_width: 0.0,
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
    )?;
    // Damping radii and their CN derivatives (logistic in CN).
    let mut radii = vec![0.0_f64; nat];
    let mut drad_dcn = vec![0.0_f64; nat];
    for (a, atom) in system.atoms.iter().enumerate() {
        let base = model.params.multipole_radius_for_atom(a, atom.z)?;
        let vcn = model.params.multipole_valence_cn_for_atom(a, atom.z)?;
        let arg = cn_deriv.cn[a] - vcn - damping.shift;
        let t = (-damping.kexp * arg).exp();
        let denom = 1.0 + t;
        radii[a] = base + (damping.rmax - base) / denom;
        drad_dcn[a] = (damping.rmax - base) * damping.kexp * t / (denom * denom);
    }

    let mut out: Vec<AesPotentials> = (0..ndim).map(|_| AesPotentials::zeros(nat)).collect();
    // Per-atom radius adjoint: d V / d radius_a.
    let mut radius_adjoint: Vec<AesPotentials> =
        (0..nat).map(|_| AesPotentials::zeros(nat)).collect();

    for_each_directed_short_range_pair(system, effective_cutoff, |pair| {
        let (i, j) = (pair.i, pair.j);
        let rvec = -pair.dr;
        let r = pair.r;
        if r <= DIST_EPS {
            return Ok(());
        }
        let (f3, df3_dr, df3_drad) = damping_partials(r, radii[i], radii[j], damping.dmp3);
        let (f5, df5_dr, df5_drad) = damping_partials(r, radii[i], radii[j], damping.dmp5);
        let (mi, mj) = (multipoles[i], multipoles[j]);
        pair_cartesian_and_radius_derivatives(
            &mut out,
            &mut radius_adjoint,
            i,
            j,
            &mi,
            &mj,
            rvec,
            r,
            0.0,
            f3,
            f5,
            df3_dr,
            df5_dr,
            df3_drad,
            df5_drad,
        );
        Ok(())
    })?;

    // CN chain: dV/dx += sum_b (dV/d radius_b)(d radius_b / d CN_b)(d CN_b / dx).
    apply_radius_cn_chain(&mut out, &radius_adjoint, &drad_dcn, &cn_deriv);

    project_quadrupoles(&mut out);
    Ok(out)
}

/// Core pair-derivative accumulation: given the kernel values `(g, H)`, the
/// damping factors `(f3, f5)` and one set of differentials
/// `(df3, df5, dg, dH)`, add the derivative of every AES pair potential
/// contribution of the directed pair `(i, j)` into `target` (weight 1/2,
/// production sign conventions).
#[allow(clippy::too_many_arguments)]
fn accumulate_pair_derivative(
    target: &mut AesPotentials,
    i: usize,
    j: usize,
    mi: &AtomicMultipole,
    mj: &AtomicMultipole,
    g: Vec3,
    h: &Sym3,
    f3: f64,
    f5: f64,
    df3: f64,
    df5: f64,
    dg: Vec3,
    dh: &Sym3,
) {
    // charge-dipole (f3): scalar and dipole conjugates
    target.scalar[i] += W_PAIR * (df3 * (-mj.dipole.dot(g)) + f3 * (-mj.dipole.dot(dg)));
    target.scalar[j] += W_PAIR * (df3 * (mi.dipole.dot(g)) + f3 * (mi.dipole.dot(dg)));
    target.dipole[i] += (g * df3 + dg * f3) * (W_PAIR * mj.charge);
    target.dipole[j] += (g * df3 + dg * f3) * (-W_PAIR * mi.charge);
    // dipole-dipole (f5)
    target.dipole[i] +=
        (h.mul_vec(mj.dipole) * df5 + dh.mul_vec(mj.dipole) * f5) * (W_PAIR * MUMU_SIGN);
    target.dipole[j] +=
        (h.mul_vec(mi.dipole) * df5 + dh.mul_vec(mi.dipole) * f5) * (W_PAIR * MUMU_SIGN);
    // charge-quadrupole (f5): scalar conjugates
    let th_j = h.contract_quadrupole(mj.quadrupole);
    let th_i = h.contract_quadrupole(mi.quadrupole);
    let dth_j = dh.contract_quadrupole(mj.quadrupole);
    let dth_i = dh.contract_quadrupole(mi.quadrupole);
    target.scalar[i] += W_PAIR * QTHETA_COEFF * (df5 * th_j + f5 * dth_j);
    target.scalar[j] += W_PAIR * QTHETA_COEFF * (df5 * th_i + f5 * dth_i);
    // charge-quadrupole (f5): quadrupole conjugates (off-diagonals packed
    // with the production factor of two)
    let qi = W_PAIR * QTHETA_COEFF * mi.charge;
    let qj = W_PAIR * QTHETA_COEFF * mj.charge;
    let mut add_quad = |t_idx: usize, w: f64| {
        let t = &mut target.quadrupole[t_idx];
        t.xx += w * (df5 * h.xx + f5 * dh.xx);
        t.xy += 2.0 * w * (df5 * h.xy + f5 * dh.xy);
        t.yy += w * (df5 * h.yy + f5 * dh.yy);
        t.xz += 2.0 * w * (df5 * h.xz + f5 * dh.xz);
        t.yz += 2.0 * w * (df5 * h.yz + f5 * dh.yz);
        t.zz += w * (df5 * h.zz + f5 * dh.zz);
    };
    add_quad(j, qi);
    add_quad(i, qj);
}

/// Cartesian (+ radius-adjoint) derivatives of one directed pair with kernels
/// screened at `alpha` and damping factors `(f3, f5)` whose direct radial
/// partials are `(df3_dr, df5_dr)` and radius partials `(df3_drad, df5_drad)`
/// (the latter identical for both atoms). Self-image pairs (`i == j`)
/// contribute no Cartesian derivative (the pair vector is a constant lattice
/// translation) but keep their radius chain.
#[allow(clippy::too_many_arguments)]
fn pair_cartesian_and_radius_derivatives(
    out: &mut [AesPotentials],
    radius_adjoint: &mut [AesPotentials],
    i: usize,
    j: usize,
    mi: &AtomicMultipole,
    mj: &AtomicMultipole,
    rvec: Vec3,
    r: f64,
    alpha: f64,
    f3: f64,
    f5: f64,
    df3_dr: f64,
    df5_dr: f64,
    df3_drad: f64,
    df5_drad: f64,
) {
    let radial = kernel_radial(r, alpha);
    let g = kernel_grad_scr(rvec, &radial);
    let h = kernel_hessian_scr(rvec, &radial);
    if i != j {
        let unit = rvec * (1.0 / r);
        for axis in 0..3 {
            let du = unit.to_array()[axis];
            let dg = h.column(axis);
            let dh = kernel_third_slice_scr(rvec, r, &radial, axis);
            accumulate_pair_derivative(
                &mut out[3 * i + axis],
                i,
                j,
                mi,
                mj,
                g,
                &h,
                f3,
                f5,
                df3_dr * du,
                df5_dr * du,
                dg,
                &dh,
            );
            let neg = Sym3 {
                xx: -dh.xx,
                xy: -dh.xy,
                yy: -dh.yy,
                xz: -dh.xz,
                yz: -dh.yz,
                zz: -dh.zz,
            };
            accumulate_pair_derivative(
                &mut out[3 * j + axis],
                i,
                j,
                mi,
                mj,
                g,
                &h,
                f3,
                f5,
                -df3_dr * du,
                -df5_dr * du,
                dg * -1.0,
                &neg,
            );
        }
    }
    if df3_drad != 0.0 || df5_drad != 0.0 {
        let zero3 = Sym3::default();
        accumulate_pair_derivative(
            &mut radius_adjoint[i],
            i,
            j,
            mi,
            mj,
            g,
            &h,
            f3,
            f5,
            df3_drad,
            df5_drad,
            Vec3::zero(),
            &zero3,
        );
        accumulate_pair_derivative(
            &mut radius_adjoint[j],
            i,
            j,
            mi,
            mj,
            g,
            &h,
            f3,
            f5,
            df3_drad,
            df5_drad,
            Vec3::zero(),
            &zero3,
        );
    }
}

/// Scatter the per-atom radius adjoints through
/// `d radius_b/d CN_b * d CN_b/dx` (the CN pair derivatives are image
/// resolved, so this is valid for molecular and periodic systems alike).
fn apply_radius_cn_chain(
    out: &mut [AesPotentials],
    radius_adjoint: &[AesPotentials],
    drad_dcn: &[f64],
    cn_deriv: &crate::coordination::CoordinationDerivatives,
) {
    for pair in &cn_deriv.pairs {
        if pair.i == pair.j {
            continue;
        }
        let r = pair.r_ij.norm();
        if r <= DIST_EPS {
            continue;
        }
        let comp = (pair.r_ij * (pair.dcn_dr / r)).to_array();
        for axis in 0..3 {
            let ci = 3 * pair.i + axis;
            let cj = 3 * pair.j + axis;
            for &b in &[pair.i, pair.j] {
                let factor = drad_dcn[b];
                if factor.abs() <= 1.0e-30 {
                    continue;
                }
                // dCN_b/dx_(pair.i, axis) = -comp, dCN_b/dx_(pair.j, axis) = +comp
                scale_add(&mut out[ci], &radius_adjoint[b], -comp[axis] * factor);
                scale_add(&mut out[cj], &radius_adjoint[b], comp[axis] * factor);
            }
        }
    }
}

fn project_quadrupoles(out: &mut [AesPotentials]) {
    for pot in out {
        for q in &mut pot.quadrupole {
            *q = q.gfn2_traceless();
        }
    }
}

/// Analytic `d V_AES / d R` for periodic (2D slab / 3D) systems at frozen
/// multipoles: real-space screened Ewald pairs, reciprocal-space structure
/// factors, the short-range damping correction (with its smooth switch and
/// damping-radius CN chain) and the slab surface term. The Ewald dipole
/// self-interaction is position-independent and drops out.
fn periodic_aes_potential_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
) -> Result<Vec<AesPotentials>> {
    use crate::aes::{fully_periodic_clone, pbc_aes_switch, slab_normal, slab_normal_moments};
    use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};

    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let ewald = model.ewald;
    let dim = periodic_dimensionality(system.lattice.as_ref());
    let (eval_system, slab_axis) = match dim {
        PeriodicDimensionality::ThreeD => (system.clone(), None),
        PeriodicDimensionality::TwoD { nonperiodic_axis } => {
            (fully_periodic_clone(system)?, Some(nonperiodic_axis))
        }
        _ => {
            return Err(Gfn2Error::InvalidInput(
                "periodic AES potential derivatives require 2D or 3D periodicity".to_string(),
            ))
        }
    };
    let mut out: Vec<AesPotentials> = (0..ndim).map(|_| AesPotentials::zeros(nat)).collect();
    let mut radius_adjoint: Vec<AesPotentials> =
        (0..nat).map(|_| AesPotentials::zeros(nat)).collect();

    // ---- real-space screened pairs (f3 = f5 = 1, no radius dependence) ---
    for_each_directed_short_range_pair(&eval_system, ewald.real_cutoff, |pair| {
        if pair.i == pair.j {
            return Ok(()); // constant lattice vector, no dependence at all
        }
        let rvec = -pair.dr;
        let r = pair.r;
        if r <= DIST_EPS {
            return Ok(());
        }
        pair_cartesian_and_radius_derivatives(
            &mut out,
            &mut radius_adjoint,
            pair.i,
            pair.j,
            &multipoles[pair.i],
            &multipoles[pair.j],
            rvec,
            r,
            ewald.alpha,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        );
        Ok(())
    })?;

    // ---- short-range damping correction ((f - 1) * switch, bare kernels) --
    let damping = model.params.multipole_damping()?;
    let damping_cutoff = model.cutoffs.aes;
    let cutoff = if damping_cutoff.is_finite() && damping_cutoff > 0.0 {
        damping_cutoff.max(1.0e-8)
    } else {
        ewald.real_cutoff.max(1.0e-8)
    };
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cutoff.max(30.0),
            smooth_width: 0.0,
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
    )?;
    let mut radii = vec![0.0_f64; nat];
    let mut drad_dcn = vec![0.0_f64; nat];
    for (a, atom) in system.atoms.iter().enumerate() {
        let base = model.params.multipole_radius_for_atom(a, atom.z)?;
        let vcn = model.params.multipole_valence_cn_for_atom(a, atom.z)?;
        let arg = cn_deriv.cn[a] - vcn - damping.shift;
        let t = (-damping.kexp * arg).exp();
        let denom = 1.0 + t;
        radii[a] = base + (damping.rmax - base) / denom;
        drad_dcn[a] = (damping.rmax - base) * damping.kexp * t / (denom * denom);
    }
    let switch = pbc_aes_switch(system, cutoff)?;
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        let (i, j) = (pair.i, pair.j);
        let rvec = -pair.dr;
        let r = pair.r;
        if r <= DIST_EPS {
            return Ok(());
        }
        let (sw, dsw_dr) = match switch {
            Some(s) => s.value_derivative(r),
            None => (1.0, 0.0),
        };
        if sw == 0.0 {
            return Ok(());
        }
        let (f3, df3_dr, df3_drad) = damping_partials(r, radii[i], radii[j], damping.dmp3);
        let (f5, df5_dr, df5_drad) = damping_partials(r, radii[i], radii[j], damping.dmp5);
        // factors used by the production damping section: (f - 1) * sw
        let f3s = (f3 - 1.0) * sw;
        let f5s = (f5 - 1.0) * sw;
        let df3s_dr = df3_dr * sw + (f3 - 1.0) * dsw_dr;
        let df5s_dr = df5_dr * sw + (f5 - 1.0) * dsw_dr;
        pair_cartesian_and_radius_derivatives(
            &mut out,
            &mut radius_adjoint,
            i,
            j,
            &multipoles[i],
            &multipoles[j],
            rvec,
            r,
            0.0,
            f3s,
            f5s,
            df3s_dr,
            df5s_dr,
            df3_drad * sw,
            df5_drad * sw,
        );
        Ok(())
    })?;
    apply_radius_cn_chain(&mut out, &radius_adjoint, &drad_dcn, &cn_deriv);

    // ---- reciprocal space -------------------------------------------------
    add_reciprocal_potential_derivatives(&eval_system, multipoles, ewald, &mut out)?;

    // ---- slab surface term (2D) ------------------------------------------
    if let Some(axis) = slab_axis {
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("slab AES derivative requires a lattice".to_string())
        })?;
        let normal = slab_normal(lattice, axis)?;
        let (charge_moment, total_moment) = slab_normal_moments(
            system,
            multipoles,
            normal,
            model.pbc_electrostatics.charged_cell,
        )?;
        let pref = 2.0 * PI / lattice.volume();
        // The corrected potentials (see `aes::slab_normal_moments`) are
        //   scalar_i = 2 pref (M_tot - M_q) n.(r_i - c),
        //   dipole_i = 2 pref M_tot n,
        // and moving an atom changes M_tot and M_q by the SAME q_k n_a, so
        // their difference is position-independent. The scalar potential
        // therefore has only its explicit r_i dependence, and the dipole
        // potential carries the whole moment derivative.
        let dipole_moment = total_moment - charge_moment;
        for k in 0..nat {
            let dmn = normal * multipoles[k].charge;
            for axis_c in 0..3 {
                let dmn_c = dmn.to_array()[axis_c];
                let target = &mut out[3 * k + axis_c];
                for i in 0..nat {
                    target.dipole[i] += normal * (2.0 * pref * dmn_c);
                }
            }
            for axis_c in 0..3 {
                out[3 * k + axis_c].scalar[k] +=
                    2.0 * pref * dipole_moment * normal.to_array()[axis_c];
            }
        }
    }
    // (Ewald dipole self term: position-independent, no derivative.)

    project_quadrupoles(&mut out);
    Ok(out)
}

/// Position derivatives of the reciprocal-space AES potentials. Per G-vector
/// the potentials are (production formulas):
/// `scalar_i = 2c <e_i, Smu + Sqt>`, `dipole_i[a] = 2c <Sq + Smu, i g_a e_i>`,
/// `quad_i = 2c (1/3?) ...` — see `add_reciprocal_atom_potentials_fast` —
/// with `e_i = exp(i G.r_i)` and the structure factors
/// `Sq = sum q_j e_j`, `Smu = sum i (G.mu_j) e_j`,
/// `Sqt = (1/3) sum (G^T theta_j G) e_j` (the same `QTHETA_COEFF` sign as
/// stored). Every factor is an explicit function of the positions through the
/// phases, so the Jacobian is plain complex algebra.
fn add_reciprocal_potential_derivatives(
    system: &PeriodicSystem,
    multipoles: &[AtomicMultipole],
    ewald: crate::model::EwaldOptions,
    out: &mut [AesPotentials],
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("reciprocal AES derivative requires a lattice".to_string())
    })?;
    let volume = lattice.volume();
    let nat = system.atoms.len();
    type C = (f64, f64);
    let cadd = |a: C, b: C| (a.0 + b.0, a.1 + b.1);
    let cscale = |a: C, s: f64| (a.0 * s, a.1 * s);
    let itimes = |a: C| (-a.1, a.0); // i * a
    let dot = |a: C, b: C| a.0 * b.0 + a.1 * b.1; // Re(a conj(b))
    for (_hkl, g) in lattice.reciprocal_vectors_within(ewald.reciprocal_cutoff, false) {
        let g2 = g.norm2();
        if g2 <= DIST_EPS * DIST_EPS {
            continue;
        }
        let coeff = (2.0 * PI / volume) * (-g2 / (4.0 * ewald.alpha * ewald.alpha)).exp() / g2;
        let phases: Vec<C> = system
            .atoms
            .iter()
            .map(|atom| {
                let phase = g.dot(atom.position);
                (phase.cos(), phase.sin())
            })
            .collect();
        // per-atom structure-factor contributions and their sums
        let mut cq: Vec<C> = Vec::with_capacity(nat);
        let mut cmu: Vec<C> = Vec::with_capacity(nat);
        let mut cqt: Vec<C> = Vec::with_capacity(nat);
        let mut sq: C = (0.0, 0.0);
        let mut smu: C = (0.0, 0.0);
        let mut sqt: C = (0.0, 0.0);
        for (i, m) in multipoles.iter().enumerate() {
            let e = phases[i];
            let q_term = cscale(e, m.charge);
            let kgmu = g.dot(m.dipole);
            let mu_term = cscale(itimes(e), kgmu);
            let kqk = m.quadrupole.contract_vecs(g, g);
            let qt_term = cscale(e, QTHETA_COEFF_SIGNED * kqk);
            sq = cadd(sq, q_term);
            smu = cadd(smu, mu_term);
            sqt = cadd(sqt, qt_term);
            cq.push(q_term);
            cmu.push(mu_term);
            cqt.push(qt_term);
        }
        let gaxes = g.to_array();
        for k in 0..nat {
            for (axis_c, &gc) in gaxes.iter().enumerate() {
                let target = &mut out[3 * k + axis_c];
                // d e_j / dr_{k,c} = i gc e_k (only j = k)
                let de_k = cscale(itimes(phases[k]), gc);
                let dsq = cscale(itimes(cq[k]), gc);
                let dsmu = cscale(itimes(cmu[k]), gc);
                let dsqt = cscale(itimes(cqt[k]), gc);
                for i in 0..nat {
                    let e_i = phases[i];
                    let de_i = if i == k { de_k } else { (0.0, 0.0) };
                    // scalar_i = 2c [<e_i, Smu> + <e_i, Sqt>]
                    target.scalar[i] += 2.0
                        * coeff
                        * (dot(de_i, cadd(smu, sqt)) + dot(e_i, cadd(dsmu, dsqt)));
                    // dipole_i[a] = 2c <Sq + Smu, d_a>, d_a = i g_a e_i
                    for (axis_a, &ga) in gaxes.iter().enumerate() {
                        let d_a = cscale(itimes(e_i), ga);
                        let dd_a = cscale(itimes(de_i), ga);
                        let val = 2.0
                            * coeff
                            * (dot(cadd(dsq, dsmu), d_a) + dot(cadd(sq, smu), dd_a));
                        match axis_a {
                            0 => target.dipole[i].x += val,
                            1 => target.dipole[i].y += val,
                            _ => target.dipole[i].z += val,
                        }
                    }
                    // quadrupole_i = 2c * QTHETA * <Sq, e_i> * (G x G packed)
                    let dscale = 2.0
                        * coeff
                        * QTHETA_COEFF_SIGNED
                        * (dot(dsq, e_i) + dot(sq, de_i));
                    let q = &mut target.quadrupole[i];
                    q.xx += dscale * gaxes[0] * gaxes[0];
                    q.xy += dscale * 2.0 * gaxes[0] * gaxes[1];
                    q.yy += dscale * gaxes[1] * gaxes[1];
                    q.xz += dscale * 2.0 * gaxes[0] * gaxes[2];
                    q.yz += dscale * 2.0 * gaxes[1] * gaxes[2];
                    q.zz += dscale * gaxes[2] * gaxes[2];
                }
            }
        }
    }
    Ok(())
}

/// The reciprocal-space charge-quadrupole coefficient as STORED in the
/// production structure factor. Wired to the production constants so this
/// mirror can never drift again: `aes.rs` stores
/// `AES_RECIP_QTHETA_SIGN * AES_QTHETA_COEFF` (the sign is the Poisson-summation
/// minus between the `+H_ab` real-space and `+G_a G_b` reciprocal conventions;
/// see the doc on [`crate::aes::AES_RECIP_QTHETA_SIGN`]).
const QTHETA_COEFF_SIGNED: f64 = crate::aes::AES_RECIP_QTHETA_SIGN * crate::aes::AES_QTHETA_COEFF;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn check_system(system: PeriodicSystem) {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut options = ElectronicOptions::default();
        options.enable_aes_scf = true;
        options.charge_tolerance = 1.0e-12;
        let electronic = run_electronic_core(&system, &model, options).unwrap();
        let analytic =
            cphf_aes_potential_derivatives_analytic(&system, &model, &electronic.multipoles)
                .unwrap();
        let fd = super::super::response::cphf_aes_potential_derivatives_fd(
            &system,
            &model,
            &electronic.multipoles,
            1.0e-5,
        )
        .unwrap();
        let mut max_diff = 0.0_f64;
        for (a, f) in analytic.iter().zip(fd.iter()) {
            for (x, y) in a.scalar.iter().zip(f.scalar.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            for (x, y) in a.dipole.iter().zip(f.dipole.iter()) {
                max_diff = max_diff.max((*x - *y).norm());
            }
            for (x, y) in a.quadrupole.iter().zip(f.quadrupole.iter()) {
                for (u, v) in [
                    (x.xx, y.xx),
                    (x.xy, y.xy),
                    (x.yy, y.yy),
                    (x.xz, y.xz),
                    (x.yz, y.yz),
                    (x.zz, y.zz),
                ] {
                    max_diff = max_diff.max((u - v).abs());
                }
            }
        }
        assert!(
            max_diff < 1.0e-8,
            "analytic vs FD AES potential derivatives: {max_diff:.3e}"
        );
    }

    fn check_periodic_system(system: PeriodicSystem, tolerance: f64) {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut model = Gfn2PbcModel::new(params);
        model.pbc_electrostatics.charged_cell =
            crate::model::ChargedCellTreatment::UniformNeutralizingBackground;
        let mut options = ElectronicOptions::default();
        options.enable_aes_scf = true;
        options.charge_tolerance = 1.0e-11;
        let electronic = run_electronic_core(&system, &model, options).unwrap();
        let analytic =
            periodic_aes_potential_derivatives(&system, &model, &electronic.multipoles).unwrap();
        let fd = super::super::response::cphf_aes_potential_derivatives_fd(
            &system,
            &model,
            &electronic.multipoles,
            1.0e-5,
        )
        .unwrap();
        let mut max_diff = 0.0_f64;
        for (a, f) in analytic.iter().zip(fd.iter()) {
            for (x, y) in a.scalar.iter().zip(f.scalar.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            for (x, y) in a.dipole.iter().zip(f.dipole.iter()) {
                max_diff = max_diff.max((*x - *y).norm());
            }
            for (x, y) in a.quadrupole.iter().zip(f.quadrupole.iter()) {
                for (u, v) in [
                    (x.xx, y.xx),
                    (x.xy, y.xy),
                    (x.yy, y.yy),
                    (x.xz, y.xz),
                    (x.yz, y.yz),
                    (x.zz, y.zz),
                ] {
                    max_diff = max_diff.max((u - v).abs());
                }
            }
        }
        assert!(
            max_diff < tolerance,
            "periodic analytic vs FD AES potential derivatives: {max_diff:.3e}"
        );
    }

    #[test]
    fn periodic_water_3d_matches_fd() {
        let b = 1.8897259886_f64;
        let lat = crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(14.0 * b, 0.0, 0.0),
                Vec3::new(0.0, 14.0 * b, 0.0),
                Vec3::new(0.0, 0.0, 14.0 * b),
            ),
            [true, true, true],
        )
        .unwrap();
        check_periodic_system(
            PeriodicSystem::new(
                vec![
                    Atom {
                        z: 8,
                        position: Vec3::new(7.0 * b, 6.9946992696 * b, 7.0 * b),
                    },
                    Atom {
                        z: 1,
                        position: Vec3::new(7.7623785517 * b, 7.5886503652 * b, 7.05 * b),
                    },
                    Atom {
                        z: 1,
                        position: Vec3::new(6.2376214483 * b, 7.5886503652 * b, 7.0 * b),
                    },
                ],
                Some(lat),
            ),
            1.0e-7,
        );
    }

    #[test]
    fn periodic_water_2d_slab_matches_fd() {
        let b = 1.8897259886_f64;
        let lat = crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(12.0 * b, 0.0, 0.0),
                Vec3::new(0.0, 12.0 * b, 0.0),
                Vec3::new(0.0, 0.0, 16.0 * b),
            ),
            [true, true, false],
        )
        .unwrap();
        check_periodic_system(
            PeriodicSystem::new(
                vec![
                    Atom {
                        z: 8,
                        position: Vec3::new(6.0 * b, 6.0 * b, 8.0 * b),
                    },
                    Atom {
                        z: 1,
                        position: Vec3::new(6.76 * b, 6.59 * b, 8.1 * b),
                    },
                    Atom {
                        z: 1,
                        position: Vec3::new(5.24 * b, 6.59 * b, 7.95 * b),
                    },
                ],
                Some(lat),
            ),
            1.0e-7,
        );
    }

    #[test]
    fn water_matches_fd() {
        let b = 1.8897259886_f64;
        check_system(PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        ));
    }

    #[test]
    fn ammonia_matches_fd() {
        let b = 1.8897259886_f64;
        check_system(PeriodicSystem::new(
            vec![
                Atom {
                    z: 7,
                    position: Vec3::new(0.0, 0.0, 0.116 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.939 * b, 0.0, -0.271 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.4695 * b, 0.8132 * b, -0.271 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.4695 * b, -0.8132 * b, -0.271 * b),
                },
            ],
            None,
        ));
    }
}
