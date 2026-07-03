// SPDX-License-Identifier: GPL-3.0-or-later
//! Bond-capacitor electronegativity equilibration charge model (EEQ-BC),
//! non-periodic (molecular) implementation. Faithful port of grimme-lab
//! `multicharge` v0.5.0 (`model/eeqbc.f90`, `model/type.f90`, `param.f90`;
//! commit 6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf) with the coordination
//! number from `mctc-lib` v0.5.1 (`ncoord/erf.f90`, `ncoord/erf/en.f90`;
//! commit aa89d4bf5c0076fbf169b59eeb9e30185db0e5a5). Both upstreams are
//! Apache-2.0 (one-way compatible with this crate's GPL-3.0-or-later); element
//! parameters live in [`crate::eeqbc_params`] / [`crate::eeqbc_mctc_data`].
//!
//! Model reference: T. Froitzheim, M. Mueller, A. Hansen, S. Grimme,
//! *J. Chem. Phys.* **162**, 214109 (2025), DOI 10.1063/5.0268978.
//!
//! # Solver
//! The charge equations form a symmetric, *indefinite* saddle-point (KKT)
//! system enforcing the total-charge constraint. The charges `q` are solved by
//! a **conjugate-gradient** range-space method (the constraint is eliminated and
//! CG runs on the SPD block `J`, matrix-free, `O(N)` memory). The analytic
//! Cartesian charge derivative `dq/dR` (no finite differences) is obtained by
//! implicit differentiation `A (dq/dR) = dx/dR - (dA/dR) q`, solved with a faer
//! LU factorization of the small bordered matrix (one factorization, many
//! right-hand sides); see [`eeqbc_charge_gradient`]. A fully matrix-free
//! adjoint form of the gradient is a future memory optimization.

use crate::eeqbc_mctc_data::{vdw_pair_index, PAULING_EN, VDWRAD_PAIR};
use crate::eeqbc_params::{
    EEQBC_AVG_CN, EEQBC_CAP, EEQBC_CHI, EEQBC_COV_RADII, EEQBC_ETA, EEQBC_KCNCHI, EEQBC_KQCHI,
    EEQBC_KQETA, EEQBC_MAX_ELEM, EEQBC_RAD,
};
use crate::error::{Gfn2Error, Result};
use crate::math::{erf, Vec3};
use crate::system::PeriodicSystem;
use faer::linalg::solvers::Solve;
use faer::Mat as FaerMat;
use std::f64::consts::PI;

// --- EEQ-BC 2025 model scalars (param.f90 new_eeqbc2025_model). -------------
const KCNRAD: f64 = 0.14;
const KBC: f64 = 0.60;
const CN_KCN: f64 = 2.0;
const NORM_EXP: f64 = 0.75;
const CN_CUTOFF: f64 = 25.0;
const CG_TOL: f64 = 1.0e-12;

fn sqrt2pi() -> f64 {
    (2.0 / PI).sqrt()
}
fn sqrtpi() -> f64 {
    PI.sqrt()
}

/// EEQ-BC electronegativity for atomic number `z` (1-based): raw Pauling value
/// with the actinide special-casing of `param.f90`, normalized by `1/3.98`.
fn eeqbc_en(z: usize) -> f64 {
    let mut en = PAULING_EN[z - 1];
    if z >= 90 {
        en = 1.30;
    }
    if z == 87 {
        en = 0.80;
    }
    if z == 89 {
        en = 1.00;
    }
    if z == 90 || z == 91 || z == 92 || z == 95 {
        en = 1.10;
    }
    if z == 93 || z == 94 || z == 97 || z == 103 {
        en = 1.20;
    }
    en / 3.98
}

#[inline]
fn comp(v: Vec3, c: usize) -> f64 {
    match c {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Per-atom EEQ-BC parameters (looked up by atomic number).
struct AtomParams {
    z: Vec<usize>,
    chi: Vec<f64>,
    eta: Vec<f64>,
    rad: Vec<f64>,
    kcnchi: Vec<f64>,
    kqchi: Vec<f64>,
    kqeta: Vec<f64>,
    cap: Vec<f64>,
    rcov: Vec<f64>,
    avg_cn: Vec<f64>,
    en: Vec<f64>,
}

impl AtomParams {
    fn build(system: &PeriodicSystem) -> Result<Self> {
        let n = system.atoms.len();
        let mut p = AtomParams {
            z: Vec::with_capacity(n),
            chi: Vec::with_capacity(n),
            eta: Vec::with_capacity(n),
            rad: Vec::with_capacity(n),
            kcnchi: Vec::with_capacity(n),
            kqchi: Vec::with_capacity(n),
            kqeta: Vec::with_capacity(n),
            cap: Vec::with_capacity(n),
            rcov: Vec::with_capacity(n),
            avg_cn: Vec::with_capacity(n),
            en: Vec::with_capacity(n),
        };
        for atom in &system.atoms {
            let z = atom.z as usize;
            if z == 0 || z > EEQBC_MAX_ELEM {
                return Err(Gfn2Error::InvalidInput(format!(
                    "EEQ-BC supports Z = 1..={EEQBC_MAX_ELEM}; got Z = {z}"
                )));
            }
            let i = z - 1;
            p.z.push(z);
            p.chi.push(EEQBC_CHI[i]);
            p.eta.push(EEQBC_ETA[i]);
            p.rad.push(EEQBC_RAD[i]);
            p.kcnchi.push(EEQBC_KCNCHI[i]);
            p.kqchi.push(EEQBC_KQCHI[i]);
            p.kqeta.push(EEQBC_KQETA[i]);
            p.cap.push(EEQBC_CAP[i]);
            p.rcov.push(EEQBC_COV_RADII[i]);
            p.avg_cn.push(EEQBC_AVG_CN[i]);
            p.en.push(eeqbc_en(z));
        }
        Ok(p)
    }

    fn rvdw(&self, i: usize, j: usize) -> f64 {
        VDWRAD_PAIR[vdw_pair_index(self.z[i], self.z[j])]
    }
}

/// erf counting function `0.5 (1 + erf(-kcn (r - rc) / rc^norm_exp))`.
fn cn_count(r: f64, rc: f64) -> f64 {
    0.5 * (1.0 + erf(-CN_KCN * (r - rc) / rc.powf(NORM_EXP)))
}

/// Derivative of the counting function w.r.t. distance `r`.
fn cn_dcount(r: f64, rc: f64) -> f64 {
    let rcn = rc.powf(NORM_EXP);
    let arg = CN_KCN * (r - rc) / rcn;
    -(CN_KCN * (-arg * arg).exp()) / (sqrtpi() * rcn)
}

/// Coordination numbers and their Cartesian derivatives (`dcn[a][b]` =
/// d cn_a / d R_b). `directed = +1` (plain) or `-1` (EN-weighted).
fn coordination(
    system: &PeriodicSystem,
    p: &AtomParams,
    en_weighted: bool,
    want_grad: bool,
) -> (Vec<f64>, Vec<Vec<Vec3>>) {
    let n = system.atoms.len();
    let mut cn = vec![0.0; n];
    let mut dcn = if want_grad {
        vec![vec![Vec3::zero(); n]; n]
    } else {
        Vec::new()
    };
    let cutoff2 = CN_CUTOFF * CN_CUTOFF;
    let directed = if en_weighted { -1.0 } else { 1.0 };
    for i in 0..n {
        for j in 0..i {
            let rij = system.atoms[i].position - system.atoms[j].position;
            let r2 = rij.norm2();
            if r2 > cutoff2 || r2 < 1.0e-12 {
                continue;
            }
            let r1 = r2.sqrt();
            let rc = p.rcov[i] + p.rcov[j];
            let den = if en_weighted { p.en[j] - p.en[i] } else { 1.0 };
            let countf = den * cn_count(r1, rc);
            cn[i] += countf;
            cn[j] += countf * directed;
            if want_grad {
                let scale = den * cn_dcount(r1, rc) / r1;
                let cd = Vec3::new(rij.x * scale, rij.y * scale, rij.z * scale);
                dcn[i][i] += cd;
                dcn[j][j] += Vec3::new(-cd.x * directed, -cd.y * directed, -cd.z * directed);
                dcn[i][j] += Vec3::new(-cd.x, -cd.y, -cd.z);
                dcn[j][i] += Vec3::new(cd.x * directed, cd.y * directed, cd.z * directed);
            }
        }
    }
    (cn, dcn)
}

/// `d cpair(i,j) / d R_i` (negative of the `R_j` derivative).
fn dcpair_dri(system: &PeriodicSystem, p: &AtomParams, i: usize, j: usize) -> Vec3 {
    let rvec = system.atoms[i].position - system.atoms[j].position;
    let r = rvec.norm();
    let rvdw = p.rvdw(i, j);
    let arg = (KBC * (r - rvdw) / rvdw).powi(2);
    let dtmp = -(p.cap[i] * p.cap[j]).sqrt() * KBC * (-arg).exp() / (sqrtpi() * rvdw);
    let s = dtmp / r;
    Vec3::new(rvec.x * s, rvec.y * s, rvec.z * s)
}

fn cpair(system: &PeriodicSystem, p: &AtomParams, i: usize, j: usize) -> f64 {
    let r = (system.atoms[i].position - system.atoms[j].position).norm();
    let rvdw = p.rvdw(i, j);
    (p.cap[i] * p.cap[j]).sqrt() * 0.5 * (1.0 + erf(-KBC * (r - rvdw) / rvdw))
}

/// Assembled, geometry-dependent EEQ-BC quantities used by both the charge and
/// gradient routines: the (bordered) system matrix `amat`, the right-hand side
/// `xvec`, the bond-capacitance matrix `cmat`, the effective charge widths and
/// shell quantities.
struct Assembled {
    n1: usize,
    amat: Vec<f64>,
    cmat: Vec<f64>,
    xvec: Vec<f64>,
    xtmp: Vec<f64>,
    radi: Vec<f64>,
    dradi_dcn: Vec<f64>,
}

fn assemble(
    system: &PeriodicSystem,
    p: &AtomParams,
    cn: &[f64],
    qloc: &[f64],
    total_charge: f64,
) -> Assembled {
    let _profile = crate::profile::scope("eeqbc.assemble");
    let n = system.atoms.len();
    let n1 = n + 1;
    let mut radi = vec![0.0; n];
    let mut dradi_dcn = vec![0.0; n];
    for i in 0..n {
        let norm_cn = 1.0 / p.avg_cn[i].powf(NORM_EXP);
        radi[i] = p.rad[i] * (1.0 - KCNRAD * cn[i] * norm_cn);
        dradi_dcn[i] = -p.rad[i] * KCNRAD * norm_cn;
    }
    let mut cmat = vec![0.0; n1 * n1];
    for i in 0..n {
        let mut diag = 0.0;
        for j in 0..n {
            if i == j {
                continue;
            }
            let cp = cpair(system, p, i, j);
            cmat[i * n1 + j] = -cp;
            diag += cp;
        }
        cmat[i * n1 + i] = diag;
    }
    cmat[n * n1 + n] = 1.0;

    let mut xtmp = vec![0.0; n1];
    for i in 0..n {
        xtmp[i] = -p.chi[i] + p.kcnchi[i] * cn[i] + p.kqchi[i] * qloc[i];
    }
    xtmp[n] = total_charge;

    let mut amat = vec![0.0; n1 * n1];
    for i in 0..n {
        for j in 0..i {
            let r = (system.atoms[i].position - system.atoms[j].position).norm();
            let gam = 1.0 / (radi[i] * radi[i] + radi[j] * radi[j]).sqrt();
            let a = erf(r * gam) / r * cmat[i * n1 + j];
            amat[i * n1 + j] = a;
            amat[j * n1 + i] = a;
        }
        let h = p.eta[i] + p.kqeta[i] * qloc[i] + sqrt2pi() / radi[i];
        amat[i * n1 + i] = h * cmat[i * n1 + i] + 1.0;
    }
    for k in 0..n1 {
        amat[n * n1 + k] = 1.0;
        amat[k * n1 + n] = 1.0;
    }
    amat[n * n1 + n] = 0.0;

    let mut xvec = vec![0.0; n1];
    for i in 0..n1 {
        let mut s = 0.0;
        for j in 0..n1 {
            s += cmat[i * n1 + j] * xtmp[j];
        }
        xvec[i] = s;
    }
    Assembled {
        n1,
        amat,
        cmat,
        xvec,
        xtmp,
        radi,
        dradi_dcn,
    }
}

/// EEQ-BC partial charges (and diagnostic self-energy) for a non-periodic system.
pub struct EeqbcCharges {
    pub q: Vec<f64>,
    pub energy: f64,
}

/// Jacobi-preconditioned range-space CG solve of `[[J,1],[1^T,0]][q;mu]=[x;Q]` on
/// the interaction block `J = amat[:n,:n]`. The range-space method needs `J` to be
/// positive-definite; for a few symmetric geometries (e.g. a homonuclear diatomic)
/// the bare block is indefinite, so this returns `None` on a non-SPD breakdown or a
/// stall and the caller falls back to [`direct_charges`] on the full bordered system
/// (which stays non-singular because the charge-neutrality constraint regularizes
/// the indefinite direction).
fn cg_charges(asm: &Assembled, n: usize, total_charge: f64) -> Option<Vec<f64>> {
    let _profile = crate::profile::scope("eeqbc.cg_solve");
    let n1 = asm.n1;
    let jdiag: Vec<f64> = (0..n).map(|i| asm.amat[i * n1 + i]).collect();
    // The Jacobi preconditioner z = r/diag is only valid for a positive diagonal.
    if jdiag.iter().any(|&d| !(d > 0.0)) {
        return None;
    }
    let matvec = |p: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += asm.amat[i * n1 + j] * p[j];
            }
            out[i] = s;
        }
        out
    };
    let cg = |b: &[f64]| -> Option<Vec<f64>> {
        let mut x = vec![0.0; n];
        let mut r = b.to_vec();
        let mut z: Vec<f64> = (0..n).map(|i| r[i] / jdiag[i]).collect();
        let mut p = z.clone();
        let mut rz: f64 = (0..n).map(|i| r[i] * z[i]).sum();
        let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        for _ in 0..(10 * n + 100) {
            let ap = matvec(&p);
            let pap: f64 = (0..n).map(|i| p[i] * ap[i]).sum();
            // p^T J p <= 0 => J is not positive-definite along p: CG cannot proceed.
            if !(pap > 0.0) {
                return None;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            if r.iter().map(|v| v * v).sum::<f64>().sqrt() <= CG_TOL * bnorm {
                return Some(x);
            }
            for i in 0..n {
                z[i] = r[i] / jdiag[i];
            }
            let rz_new: f64 = (0..n).map(|i| r[i] * z[i]).sum();
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        None
    };
    let u = cg(&asm.xvec[..n])?;
    let v = cg(&vec![1.0; n])?;
    let etu: f64 = u.iter().sum();
    let etv: f64 = v.iter().sum();
    if !(etv.abs() > 1.0e-300) {
        return None;
    }
    let mu = (etu - total_charge) / etv;
    Some((0..n).map(|i| u[i] - mu * v[i]).collect())
}

/// Robust fallback: solve the full bordered KKT system `amat [q; mu] = xvec`
/// directly with one faer LU factorization (the same factorization the gradient
/// path uses). Unlike the range-space CG this never assumes the interaction block
/// is positive-definite, so it handles the symmetric/diatomic cases that defeat CG.
fn direct_charges(asm: &Assembled, n: usize) -> Result<Vec<f64>> {
    let n1 = asm.n1;
    let lu = FaerMat::<f64>::from_fn(n1, n1, |i, j| asm.amat[i * n1 + j]).partial_piv_lu();
    let rhs = FaerMat::<f64>::from_fn(n1, 1, |i, _| asm.xvec[i]);
    let sol = lu.solve(&rhs);
    let q: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
    if q.iter().all(|v| v.is_finite()) {
        Ok(q)
    } else {
        Err(Gfn2Error::InvalidInput(
            "EEQ-BC: bordered KKT solve produced a non-finite charge".to_string(),
        ))
    }
}

/// Solve for the EEQ-BC partial charges via the range-space CG method.
pub fn eeqbc_charges(system: &PeriodicSystem, total_charge: f64) -> Result<EeqbcCharges> {
    let _profile = crate::profile::scope("eeqbc.charges");
    let n = system.atoms.len();
    if n == 0 {
        return Ok(EeqbcCharges {
            q: Vec::new(),
            energy: 0.0,
        });
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge model is implemented for non-periodic systems only".to_string(),
        ));
    }
    let p = AtomParams::build(system)?;
    let (cn, _) = coordination(system, &p, false, false);
    let (cn_en, _) = coordination(system, &p, true, false);
    let qloc: Vec<f64> = cn_en.iter().map(|c| c + total_charge / n as f64).collect();
    let asm = assemble(system, &p, &cn, &qloc, total_charge);
    // Fast path: Jacobi-preconditioned range-space CG. Fall back to a direct solve
    // of the bordered KKT system when the interaction block is not SPD (e.g. a
    // homonuclear diatomic), which previously errored as "CG did not converge".
    let q = match cg_charges(&asm, n, total_charge) {
        Some(q) => q,
        None => direct_charges(&asm, n)?,
    };
    let n1 = asm.n1;
    let mut energy = 0.0;
    for i in 0..n {
        let mut jq = 0.0;
        for j in 0..n {
            jq += asm.amat[i * n1 + j] * q[j];
        }
        energy += q[i] * (0.5 * jq - asm.xvec[i]);
    }
    Ok(EeqbcCharges { q, energy })
}

/// Charge-derivative contribution to a gradient: returns
/// `g[a] = sum_i pot_i * dq_i/dR_a` (a `Vec3` per atom). `pot_i = dE/dq_i` is the
/// charge potential of a charge-dependent energy (e.g. D4). The charge Jacobian
/// is obtained analytically (no finite differences) from
/// `dq/dR = A^{-1}(dx/dR - (dA/dR) q)` with one faer LU factorization.
pub fn eeqbc_charge_gradient(
    system: &PeriodicSystem,
    total_charge: f64,
    pot: &[f64],
) -> Result<Vec<Vec3>> {
    let _profile = crate::profile::scope("eeqbc.charge_gradient");
    let n = system.atoms.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if pot.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge gradient: pot length mismatch".to_string(),
        ));
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge model is implemented for non-periodic systems only".to_string(),
        ));
    }
    let p = AtomParams::build(system)?;
    let (cn, dcn) = coordination(system, &p, false, true);
    let (cn_en, dqloc) = coordination(system, &p, true, true);
    let qloc: Vec<f64> = cn_en.iter().map(|c| c + total_charge / n as f64).collect();
    let asm = assemble(system, &p, &cn, &qloc, total_charge);
    let n1 = asm.n1;

    let lu = FaerMat::<f64>::from_fn(n1, n1, |i, j| asm.amat[i * n1 + j]).partial_piv_lu();
    let q = {
        let rhs = FaerMat::<f64>::from_fn(n1, 1, |i, _| asm.xvec[i]);
        let sol = lu.solve(&rhs);
        (0..n).map(|i| sol[(i, 0)]).collect::<Vec<f64>>()
    };

    // RHS columns: (dx/dR - (dA/dR) q) for each (atom b, dir c), border row = 0.
    let ncol = 3 * n;
    let mut dx = vec![0.0; n1 * ncol];
    let mut daq = vec![0.0; n1 * ncol];
    let put = |arr: &mut [f64], k: usize, b: usize, c: usize, val: f64| {
        arr[k * ncol + 3 * b + c] += val;
    };
    let radi = &asm.radi;
    let dradi = &asm.dradi_dcn;
    let xtmp = &asm.xtmp;
    let cmat = &asm.cmat;

    // dx: cmat * d(xtmp) (CN/qloc dependence) + d(cmat) * xtmp (geometry).
    for k in 0..n {
        for j in 0..n {
            let ckj = cmat[k * n1 + j];
            if ckj == 0.0 {
                continue;
            }
            for b in 0..n {
                put(
                    &mut dx,
                    k,
                    b,
                    0,
                    ckj * (p.kcnchi[j] * dcn[j][b].x + p.kqchi[j] * dqloc[j][b].x),
                );
                put(
                    &mut dx,
                    k,
                    b,
                    1,
                    ckj * (p.kcnchi[j] * dcn[j][b].y + p.kqchi[j] * dqloc[j][b].y),
                );
                put(
                    &mut dx,
                    k,
                    b,
                    2,
                    ckj * (p.kcnchi[j] * dcn[j][b].z + p.kqchi[j] * dqloc[j][b].z),
                );
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            let dg = dcpair_dri(system, &p, i, j);
            for c in 0..3 {
                let dgc = comp(dg, c);
                let xi = (-xtmp[j] + xtmp[i]) * dgc;
                put(&mut dx, i, i, c, xi);
                put(&mut dx, i, j, c, -xi);
                let xj = (-xtmp[i] + xtmp[j]) * dgc;
                put(&mut dx, j, i, c, xj);
                put(&mut dx, j, j, c, -xj);
            }
        }
    }

    // (dA/dR) q.
    for i in 0..n {
        for j in 0..i {
            let rvec = system.atoms[i].position - system.atoms[j].position;
            let r = rvec.norm();
            let gam = 1.0 / (radi[i] * radi[i] + radi[j] * radi[j]).sqrt();
            let arg = (gam * r).powi(2);
            let w = erf(r * gam) / r;
            let dwr = 2.0 * gam * (-arg).exp() / (sqrtpi() * r * r) - erf(r * gam) / (r * r * r);
            let dwg = 2.0 * (-arg).exp() / sqrtpi();
            let cij = cmat[i * n1 + j];
            let dgcp = dcpair_dri(system, &p, i, j);
            for c in 0..3 {
                let dgc = comp(dgcp, c);
                let da_geo = dwr * comp(rvec, c) * cij + w * (-dgc);
                put(&mut daq, i, i, c, da_geo * q[j]);
                put(&mut daq, i, j, c, -da_geo * q[j]);
                put(&mut daq, j, i, c, da_geo * q[i]);
                put(&mut daq, j, j, c, -da_geo * q[i]);
            }
            let dgam_i = -gam.powi(3) * radi[i] * dradi[i];
            let dgam_j = -gam.powi(3) * radi[j] * dradi[j];
            let coef = dwg * cij;
            for b in 0..n {
                for c in 0..3 {
                    let dgam_b = dgam_i * comp(dcn[i][b], c) + dgam_j * comp(dcn[j][b], c);
                    let da = coef * dgam_b;
                    put(&mut daq, i, b, c, da * q[j]);
                    put(&mut daq, j, b, c, da * q[i]);
                }
            }
        }
        let h = p.eta[i] + p.kqeta[i] * qloc[i] + sqrt2pi() / radi[i];
        let cii = cmat[i * n1 + i];
        for b in 0..n {
            for c in 0..3 {
                let dh = p.kqeta[i] * comp(dqloc[i][b], c)
                    - (sqrt2pi() / (radi[i] * radi[i])) * dradi[i] * comp(dcn[i][b], c);
                put(&mut daq, i, b, c, dh * cii * q[i]);
            }
        }
        for m in 0..n {
            if m == i {
                continue;
            }
            let dg = dcpair_dri(system, &p, i, m);
            for c in 0..3 {
                let dcp = comp(dg, c);
                put(&mut daq, i, i, c, h * dcp * q[i]);
                put(&mut daq, i, m, c, h * (-dcp) * q[i]);
            }
        }
    }

    // Solve A dq = (dx - daq) for all columns, then contract with pot.
    let rhs = FaerMat::<f64>::from_fn(n1, ncol, |k, col| dx[k * ncol + col] - daq[k * ncol + col]);
    let dqsol = lu.solve(&rhs);
    let mut grad = vec![Vec3::zero(); n];
    for b in 0..n {
        for c in 0..3 {
            let mut g = 0.0;
            for i in 0..n {
                g += pot[i] * dqsol[(i, 3 * b + c)];
            }
            match c {
                0 => grad[b].x = g,
                1 => grad[b].y = g,
                _ => grad[b].z = g,
            }
        }
    }
    Ok(grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Atom;

    fn water() -> PeriodicSystem {
        PeriodicSystem {
            atoms: vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 1.43, 1.11),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, -1.43, 1.11),
                },
            ],
            lattice: None,
        }
    }

    #[test]
    fn charge_conservation_and_symmetry() {
        let res = eeqbc_charges(&water(), 0.0).unwrap();
        let total: f64 = res.q.iter().sum();
        assert!(total.abs() < 1e-8, "sum q = {total}");
        assert!((res.q[1] - res.q[2]).abs() < 1e-7, "H asymmetry");
    }

    #[test]
    fn translation_invariance() {
        let q0 = eeqbc_charges(&water(), 0.0).unwrap().q;
        let mut shifted = water();
        for a in shifted.atoms.iter_mut() {
            a.position += Vec3::new(1.7, -0.9, 2.3);
        }
        let q1 = eeqbc_charges(&shifted, 0.0).unwrap().q;
        for (a, b) in q0.iter().zip(q1.iter()) {
            assert!((a - b).abs() < 1e-8, "translation changed q: {a} vs {b}");
        }
    }

    #[test]
    fn analytic_charge_gradient_matches_finite_difference() {
        let sys = water();
        let pot = [0.7, -0.4, 0.25];
        let g = eeqbc_charge_gradient(&sys, 0.0, &pot).unwrap();
        let n = sys.atoms.len();
        let h = 1.0e-5;
        for b in 0..n {
            for c in 0..3 {
                let mut sp = water();
                let mut sm = water();
                shift(&mut sp.atoms[b].position, c, h);
                shift(&mut sm.atoms[b].position, c, -h);
                let qp = eeqbc_charges(&sp, 0.0).unwrap().q;
                let qm = eeqbc_charges(&sm, 0.0).unwrap().q;
                let mut fd = 0.0;
                for i in 0..n {
                    fd += pot[i] * (qp[i] - qm[i]) / (2.0 * h);
                }
                let an = comp(g[b], c);
                assert!(
                    (fd - an).abs() < 1e-6,
                    "grad[{b},{c}]: analytic {an} vs fd {fd}"
                );
            }
        }
    }

    fn shift(v: &mut Vec3, c: usize, h: f64) {
        match c {
            0 => v.x += h,
            1 => v.y += h,
            _ => v.z += h,
        }
    }

    fn homonuclear(z: u8, r: f64) -> PeriodicSystem {
        PeriodicSystem {
            atoms: vec![
                Atom {
                    z,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z,
                    position: Vec3::new(0.0, 0.0, r),
                },
            ],
            lattice: None,
        }
    }

    #[test]
    fn homonuclear_diatomic_uses_direct_fallback() {
        // Regression: the bare interaction block of a symmetric diatomic is
        // indefinite, so the range-space CG used to error ("EEQ-BC CG did not
        // converge") and abort the whole calculation (H2, I2 in MOR41). The CG must
        // now decline and the bordered direct solve must yield sane, symmetric,
        // charge-conserving charges.
        let h2 = homonuclear(1, 1.4);
        let p = AtomParams::build(&h2).unwrap();
        let (cn, _) = coordination(&h2, &p, false, false);
        let (cn_en, _) = coordination(&h2, &p, true, false);
        let asm = assemble(&h2, &p, &cn, &cn_en, 0.0);
        assert!(
            cg_charges(&asm, 2, 0.0).is_none(),
            "range-space CG should decline the indefinite H2 block"
        );

        let res = eeqbc_charges(&h2, 0.0).unwrap();
        assert!(res.q.iter().all(|v| v.is_finite()), "non-finite q: {:?}", res.q);
        assert!(
            res.q.iter().sum::<f64>().abs() < 1e-10,
            "charge not conserved: {:?}",
            res.q
        );
        assert!(
            (res.q[0] - res.q[1]).abs() < 1e-10,
            "homonuclear asymmetry: {:?}",
            res.q
        );

        // The bordered constraint must still hold for a charged diatomic.
        let cat = eeqbc_charges(&h2, 1.0).unwrap();
        assert!(
            (cat.q.iter().sum::<f64>() - 1.0).abs() < 1e-10,
            "net charge not conserved: {:?}",
            cat.q
        );
    }
}
