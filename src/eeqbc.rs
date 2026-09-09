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
//! Upstream notices (verbatim; both upstreams carry no copyright line and no
//! NOTICE file, so these headers are the complete Apache-2.0 § 4(b)
//! attribution; see `NOTICE` § 4-5 and `LICENSES/Apache-2.0.txt`):
//!
//! ```text
//! ! This file is part of multicharge.
//! ! SPDX-Identifier: Apache-2.0
//! !
//! ! Licensed under the Apache License, Version 2.0 (the "License");
//! ! you may not use this file except in compliance with the License.
//! ! You may obtain a copy of the License at
//! !
//! !     http://www.apache.org/licenses/LICENSE-2.0
//! !
//! ! Unless required by applicable law or agreed to in writing, software
//! ! distributed under the License is distributed on an "AS IS" BASIS,
//! ! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! ! See the License for the specific language governing permissions and
//! ! limitations under the License.
//! ```
//!
//! ```text
//! ! This file is part of mctc-lib.
//! !
//! ! Licensed under the Apache License, Version 2.0 (the "License");
//! ! you may not use this file except in compliance with the License.
//! ! You may obtain a copy of the License at
//! !
//! !     http://www.apache.org/licenses/LICENSE-2.0
//! !
//! ! Unless required by applicable law or agreed to in writing, software
//! ! distributed under the License is distributed on an "AS IS" BASIS,
//! ! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! ! See the License for the specific language governing permissions and
//! ! limitations under the License.
//! ```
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

/// Second derivative of the counting function w.r.t. distance `r`.
fn cn_ddcount(r: f64, rc: f64) -> f64 {
    let rcn = rc.powf(NORM_EXP);
    let arg = CN_KCN * (r - rc) / rcn;
    2.0 * CN_KCN * CN_KCN * arg * (-arg * arg).exp() / (sqrtpi() * rcn * rcn)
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

// ---------------------------------------------------------------------------
// Cartesian charge derivatives
// ---------------------------------------------------------------------------

/// Geometry-derivative context shared by the first- and second-order charge
/// derivative routines: the assembled EEQ-BC system plus the two coordination
/// numbers and their Cartesian gradients that every chain rule runs through.
///
/// The whole geometry dependence of `A` and `xvec` factors through exactly
/// three things: the pair distances `r_ij`, the plain coordination numbers
/// `cn_i` (which set the charge widths `radi_i`, LINEARLY) and the EN-weighted
/// coordination numbers `u_i` (which set `qloc_i`, also linearly). Both
/// derivative orders below are organized around that factorization.
struct DerivContext {
    p: AtomParams,
    /// `dcn[i][b] = d cn_i / d R_b`.
    dcn: Vec<Vec<Vec3>>,
    /// `dqloc[i][b] = d u_i / d R_b` (`qloc = u + Q/n`, so the constant drops).
    dqloc: Vec<Vec<Vec3>>,
    qloc: Vec<f64>,
    asm: Assembled,
}

fn deriv_context(system: &PeriodicSystem, total_charge: f64) -> Result<DerivContext> {
    let n = system.atoms.len();
    let p = AtomParams::build(system)?;
    let (cn, dcn) = coordination(system, &p, false, true);
    let (cn_en, dqloc) = coordination(system, &p, true, true);
    let qloc: Vec<f64> = cn_en.iter().map(|c| c + total_charge / n as f64).collect();
    let asm = assemble(system, &p, &cn, &qloc, total_charge);
    Ok(DerivContext {
        p,
        dcn,
        dqloc,
        qloc,
        asm,
    })
}

#[inline]
fn put_col(arr: &mut [f64], ncol: usize, k: usize, b: usize, c: usize, val: f64) {
    arr[k * ncol + 3 * b + c] += val;
}

/// `d xvec / d R_(b,c)` for every Cartesian column, as an `n1 x 3n` row-major
/// array: `cmat * d(xtmp)` (the CN / `qloc` dependence) plus `d(cmat) * xtmp`
/// (the bond-capacitor geometry).
fn assemble_dxvec(system: &PeriodicSystem, ctx: &DerivContext) -> Vec<f64> {
    let n = system.atoms.len();
    let n1 = ctx.asm.n1;
    let ncol = 3 * n;
    let p = &ctx.p;
    let cmat = &ctx.asm.cmat;
    let xtmp = &ctx.asm.xtmp;
    let mut dx = vec![0.0; n1 * ncol];
    for k in 0..n {
        for j in 0..n {
            let ckj = cmat[k * n1 + j];
            if ckj == 0.0 {
                continue;
            }
            for b in 0..n {
                for c in 0..3 {
                    put_col(
                        &mut dx,
                        ncol,
                        k,
                        b,
                        c,
                        ckj * (p.kcnchi[j] * comp(ctx.dcn[j][b], c)
                            + p.kqchi[j] * comp(ctx.dqloc[j][b], c)),
                    );
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            let dg = dcpair_dri(system, p, i, j);
            for c in 0..3 {
                let dgc = comp(dg, c);
                let xi = (-xtmp[j] + xtmp[i]) * dgc;
                put_col(&mut dx, ncol, i, i, c, xi);
                put_col(&mut dx, ncol, i, j, c, -xi);
                let xj = (-xtmp[i] + xtmp[j]) * dgc;
                put_col(&mut dx, ncol, j, i, c, xj);
                put_col(&mut dx, ncol, j, j, c, -xj);
            }
        }
    }
    dx
}

/// `(dA/dR_(b,c)) v` for every Cartesian column, as an `n1 x 3n` row-major
/// array.
///
/// The walk is LINEAR in `v`, which is what lets the second-derivative path
/// reuse it: with `v = q` it is the right-hand side of the charge Jacobian,
/// and with `v = z` (the adjoint of the charge potential) it is exactly the
/// `z^T (dA/dR_b)` row vector the `2 dA dq` cross term contracts against.
/// `A` is symmetric and its bordered row/column is constant, so `dA` has a
/// zero border and `(dA v)` never reads `v[n]`.
fn assemble_da_times(system: &PeriodicSystem, ctx: &DerivContext, v: &[f64]) -> Vec<f64> {
    let n = system.atoms.len();
    let n1 = ctx.asm.n1;
    let ncol = 3 * n;
    let p = &ctx.p;
    let cmat = &ctx.asm.cmat;
    let radi = &ctx.asm.radi;
    let dradi = &ctx.asm.dradi_dcn;
    let mut dav = vec![0.0; n1 * ncol];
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
            let dgcp = dcpair_dri(system, p, i, j);
            for c in 0..3 {
                let dgc = comp(dgcp, c);
                let da_geo = dwr * comp(rvec, c) * cij + w * (-dgc);
                put_col(&mut dav, ncol, i, i, c, da_geo * v[j]);
                put_col(&mut dav, ncol, i, j, c, -da_geo * v[j]);
                put_col(&mut dav, ncol, j, i, c, da_geo * v[i]);
                put_col(&mut dav, ncol, j, j, c, -da_geo * v[i]);
            }
            let dgam_i = -gam.powi(3) * radi[i] * dradi[i];
            let dgam_j = -gam.powi(3) * radi[j] * dradi[j];
            let coef = dwg * cij;
            for b in 0..n {
                for c in 0..3 {
                    let dgam_b =
                        dgam_i * comp(ctx.dcn[i][b], c) + dgam_j * comp(ctx.dcn[j][b], c);
                    let da = coef * dgam_b;
                    put_col(&mut dav, ncol, i, b, c, da * v[j]);
                    put_col(&mut dav, ncol, j, b, c, da * v[i]);
                }
            }
        }
        let h = p.eta[i] + p.kqeta[i] * ctx.qloc[i] + sqrt2pi() / radi[i];
        let cii = cmat[i * n1 + i];
        for b in 0..n {
            for c in 0..3 {
                let dh = p.kqeta[i] * comp(ctx.dqloc[i][b], c)
                    - (sqrt2pi() / (radi[i] * radi[i])) * dradi[i] * comp(ctx.dcn[i][b], c);
                put_col(&mut dav, ncol, i, b, c, dh * cii * v[i]);
            }
        }
        for m in 0..n {
            if m == i {
                continue;
            }
            let dg = dcpair_dri(system, p, i, m);
            for c in 0..3 {
                let dcp = comp(dg, c);
                put_col(&mut dav, ncol, i, i, c, h * dcp * v[i]);
                put_col(&mut dav, ncol, i, m, c, h * (-dcp) * v[i]);
            }
        }
    }
    dav
}

/// Add one pair's radial second-derivative block to a `3n x 3n` Hessian:
/// `f2 u u^T + (f1/r)(I - u u^T)` with the `(i,i)/(j,j) = +`, `(i,j)/(j,i) = -`
/// sign pattern of a function of `|R_i - R_j|` whose first and second radial
/// derivatives are `f1` and `f2`.
fn add_pair_block(h: &mut [f64], ndim: usize, i: usize, j: usize, u: Vec3, r: f64, f1: f64, f2: f64) {
    if f1 == 0.0 && f2 == 0.0 {
        return;
    }
    let uc = [u.x, u.y, u.z];
    let inv_r = f1 / r;
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            let t = f2 * uc[a] * uc[b] + inv_r * (delta - uc[a] * uc[b]);
            if t == 0.0 {
                continue;
            }
            h[(3 * i + a) * ndim + 3 * i + b] += t;
            h[(3 * j + a) * ndim + 3 * j + b] += t;
            h[(3 * i + a) * ndim + 3 * j + b] -= t;
            h[(3 * j + a) * ndim + 3 * i + b] -= t;
        }
    }
}

/// `d^2 / dR^2 [ z^T A(R) q - z^T xvec(R) ]` (`3n x 3n`, row-major) with `z`
/// and `q` held FIXED.
///
/// This is the whole second-derivative content the implicit differentiation
/// needs: contracting the second derivative of the linear system against fixed
/// vectors turns a rank-3 tensor into the Hessian of a SCALAR, which is what
/// makes the closed form tractable. Writing `c_ij` for the bond capacitance,
/// `W_ij = erf(r gamma)/r` for the screened Coulomb kernel and dropping the
/// constant bordered rows,
///
/// ```text
/// z^T A q - z^T x = sum_{i>j} c(r_ij) [ D_ij W(r_ij, gamma_ij) + B_ij ] + const
/// D_ij = -(z_i q_j + z_j q_i)
/// B_ij = z_i q_i h_i + z_j q_j h_j - (z_i - z_j)(xtmp_i - xtmp_j)
/// ```
///
/// so every pair term is a function of ONE distance and FOUR collective
/// scalars `(cn_i, cn_j, u_i, u_j)`. `gamma` and `h` reach the geometry only
/// through `radi(cn)`, and `xtmp` only through `cn` and `u`, both linearly —
/// so `B` is separable and `d2B/dcn du = d2B/du du = 0`.
fn bilinear_hessian(
    system: &PeriodicSystem,
    ctx: &DerivContext,
    z: &[f64],
    q: &[f64],
) -> Vec<f64> {
    let n = system.atoms.len();
    let ndim = 3 * n;
    let p = &ctx.p;
    let radi = &ctx.asm.radi;
    let drad = &ctx.asm.dradi_dcn;
    let xtmp = &ctx.asm.xtmp;
    let s2pi = sqrt2pi();
    let spi = sqrtpi();
    let mut h = vec![0.0_f64; ndim * ndim];

    // Flattened collective-variable gradients.
    let flat = |g: &[Vec<Vec3>], i: usize| -> Vec<f64> {
        let mut out = vec![0.0; ndim];
        for b in 0..n {
            out[3 * b] = g[i][b].x;
            out[3 * b + 1] = g[i][b].y;
            out[3 * b + 2] = g[i][b].z;
        }
        out
    };
    let dcn_flat: Vec<Vec<f64>> = (0..n).map(|i| flat(&ctx.dcn, i)).collect();
    let du_flat: Vec<Vec<f64>> = (0..n).map(|i| flat(&ctx.dqloc, i)).collect();

    // First-order collective weights (folded against d2cn/dR2, d2u/dR2 below)
    // and the cn-cn curvature block (folded as J^T M J).
    let mut wcn = vec![0.0_f64; n];
    let mut wu = vec![0.0_f64; n];
    let mut mcn = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..i {
            let rvec = system.atoms[i].position - system.atoms[j].position;
            let r = rvec.norm();
            if r <= 1.0e-12 {
                continue;
            }
            let uhat = rvec * (1.0 / r);

            // --- bond capacitance c(r) -------------------------------------
            let rv = p.rvdw(i, j);
            let c0 = (p.cap[i] * p.cap[j]).sqrt();
            let t = KBC * (r - rv) / rv;
            let et = (-t * t).exp();
            let cc = c0 * 0.5 * (1.0 + erf(-t));
            let dc = -c0 * KBC * et / (spi * rv);
            let ddc = c0 * 2.0 * KBC * KBC * t * et / (spi * rv * rv);

            // --- gamma(cn_i, cn_j) -----------------------------------------
            let gam = 1.0 / (radi[i] * radi[i] + radi[j] * radi[j]).sqrt();
            let g3 = gam.powi(3);
            let g5 = gam.powi(5);
            let ri = radi[i] * drad[i];
            let rj = radi[j] * drad[j];
            let gi = -g3 * ri;
            let gj = -g3 * rj;
            let gii = 3.0 * g5 * ri * ri - g3 * drad[i] * drad[i];
            let gjj = 3.0 * g5 * rj * rj - g3 * drad[j] * drad[j];
            let gij = 3.0 * g5 * ri * rj;

            // --- screened Coulomb kernel W(r, gamma) -----------------------
            let a = r * gam;
            let ea = (-a * a).exp();
            let erfa = erf(a);
            let w = erfa / r;
            let w_r = 2.0 * gam * ea / (spi * r) - erfa / (r * r);
            let w_g = 2.0 * ea / spi;
            let w_rr =
                -(2.0 * gam / spi) * ea * (2.0 * gam * gam + 2.0 / (r * r)) + 2.0 * erfa / r.powi(3);
            let w_rg = (2.0 / spi) * ea * (-2.0 * r * gam * gam);
            let w_gg = (2.0 / spi) * ea * (-2.0 * r * r * gam);

            // --- the pair's fixed coefficients and B(cn, u) ------------------
            let dij = -(z[i] * q[j] + z[j] * q[i]);
            let zqi = z[i] * q[i];
            let zqj = z[j] * q[j];
            let zd = z[i] - z[j];
            let hi = p.eta[i] + p.kqeta[i] * ctx.qloc[i] + s2pi / radi[i];
            let hj = p.eta[j] + p.kqeta[j] * ctx.qloc[j] + s2pi / radi[j];
            let bij = zqi * hi + zqj * hj - zd * (xtmp[i] - xtmp[j]);
            let dh_i = -s2pi / (radi[i] * radi[i]) * drad[i];
            let dh_j = -s2pi / (radi[j] * radi[j]) * drad[j];
            let ddh_i = 2.0 * s2pi / radi[i].powi(3) * drad[i] * drad[i];
            let ddh_j = 2.0 * s2pi / radi[j].powi(3) * drad[j] * drad[j];
            let b_cni = zqi * dh_i - zd * p.kcnchi[i];
            let b_cnj = zqj * dh_j + zd * p.kcnchi[j];
            let b_ui = zqi * p.kqeta[i] - zd * p.kqchi[i];
            let b_uj = zqj * p.kqeta[j] + zd * p.kqchi[j];

            // --- partials of P = c (D W + B) --------------------------------
            let m = dij * w + bij;
            let p_r = dc * m + cc * dij * w_r;
            let p_cni = cc * (dij * w_g * gi + b_cni);
            let p_cnj = cc * (dij * w_g * gj + b_cnj);
            let p_ui = cc * b_ui;
            let p_uj = cc * b_uj;

            let p_rr = ddc * m + 2.0 * dc * dij * w_r + cc * dij * w_rr;
            let p_rcni = dc * (dij * w_g * gi + b_cni) + cc * dij * w_rg * gi;
            let p_rcnj = dc * (dij * w_g * gj + b_cnj) + cc * dij * w_rg * gj;
            let p_rui = dc * b_ui;
            let p_ruj = dc * b_uj;
            let p_cnii = cc * (dij * (w_gg * gi * gi + w_g * gii) + zqi * ddh_i);
            let p_cnjj = cc * (dij * (w_gg * gj * gj + w_g * gjj) + zqj * ddh_j);
            let p_cnij = cc * dij * (w_gg * gi * gj + w_g * gij);

            wcn[i] += p_cni;
            wcn[j] += p_cnj;
            wu[i] += p_ui;
            wu[j] += p_uj;
            mcn[i * n + i] += p_cnii;
            mcn[j * n + j] += p_cnjj;
            mcn[i * n + j] += p_cnij;
            mcn[j * n + i] += p_cnij;

            // Pure distance block: p_rr (dr (x) dr) + p_r d2r.
            add_pair_block(&mut h, ndim, i, j, uhat, r, p_r, p_rr);

            // Distance x collective cross terms.
            let cross = [
                (p_rcni, &dcn_flat[i]),
                (p_rcnj, &dcn_flat[j]),
                (p_rui, &du_flat[i]),
                (p_ruj, &du_flat[j]),
            ];
            for (coeff, dv) in cross {
                if coeff == 0.0 {
                    continue;
                }
                for k in 0..3 {
                    let uk = comp(uhat, k);
                    if uk == 0.0 {
                        continue;
                    }
                    for (slot, sign) in [(3 * i + k, 1.0_f64), (3 * j + k, -1.0)] {
                        let f = coeff * sign * uk;
                        for (col, dvc) in dv.iter().enumerate() {
                            if *dvc == 0.0 {
                                continue;
                            }
                            h[slot * ndim + col] += f * *dvc;
                            h[col * ndim + slot] += f * *dvc;
                        }
                    }
                }
            }
        }
    }

    // Collective curvature: H += J^T M J over the cn block (the u block and the
    // cn-u block are identically zero because B is linear in u and W does not
    // see u at all).
    let mut tmp = vec![0.0_f64; n * ndim];
    for k in 0..n {
        for l in 0..n {
            let mkl = mcn[k * n + l];
            if mkl == 0.0 {
                continue;
            }
            for col in 0..ndim {
                tmp[k * ndim + col] += mkl * dcn_flat[l][col];
            }
        }
    }
    for k in 0..n {
        for b in 0..ndim {
            let jb = dcn_flat[k][b];
            if jb == 0.0 {
                continue;
            }
            for c in 0..ndim {
                h[b * ndim + c] += jb * tmp[k * ndim + c];
            }
        }
    }

    // Collective second derivatives. Both coordination numbers are sums of the
    // SAME counting function over pairs, so one pair walk folds both weights:
    //   sum_i wcn_i d2cn_i = sum_{i>m} (wcn_i + wcn_m) d2g_im
    //   sum_i wu_i  d2u_i  = sum_{i>m} (en_m - en_i)(wu_i - wu_m) d2g_im
    let cutoff2 = CN_CUTOFF * CN_CUTOFF;
    for i in 0..n {
        for j in 0..i {
            let rvec = system.atoms[i].position - system.atoms[j].position;
            let r2 = rvec.norm2();
            if r2 > cutoff2 || r2 < 1.0e-12 {
                continue;
            }
            let r = r2.sqrt();
            let rc = p.rcov[i] + p.rcov[j];
            let weight = (wcn[i] + wcn[j]) + (p.en[j] - p.en[i]) * (wu[i] - wu[j]);
            if weight == 0.0 {
                continue;
            }
            let uhat = rvec * (1.0 / r);
            add_pair_block(
                &mut h,
                ndim,
                i,
                j,
                uhat,
                r,
                weight * cn_dcount(r, rc),
                weight * cn_ddcount(r, rc),
            );
        }
    }
    h
}

/// Analytic Cartesian charge derivatives of the EEQ-BC model.
pub struct EeqbcChargeDerivatives {
    /// The EEQ-BC charges themselves.
    pub q: Vec<f64>,
    /// `dq[i * 3n + (3 b + c)] = d q_i / d R_(b,c)`.
    pub dq: Vec<f64>,
    /// `sum_i pot_i d^2 q_i / d R_a d R_b`, `3n x 3n` row-major — the charge
    /// curvature already contracted with the supplied potential.
    pub pot_hessian: Vec<f64>,
}

/// Charges, charge Jacobian and the potential-contracted charge Hessian, all
/// analytic (no finite differences anywhere).
///
/// From the bordered linear system `A(R) [q; mu] = x(R)`,
///
/// ```text
/// A dq     = dx - (dA) q
/// A d2q_ab = d2x_ab - (d2A_ab) q - (dA_a)(dq_b) - (dA_b)(dq_a)
/// ```
///
/// The second-derivative TENSOR is never formed. `pot . d2q` is obtained by
/// the adjoint `A z = [pot; 0]` (one extra solve, `A` symmetric), which turns
/// the `d2A`/`d2x` terms into the Hessian of the scalar `z^T A q - z^T x`
/// ([`bilinear_hessian`]) and the two `dA dq` terms into contractions of the
/// already-available `(dA_b) z` walk with the charge Jacobian.
pub fn eeqbc_charge_derivatives(
    system: &PeriodicSystem,
    total_charge: f64,
    pot: &[f64],
) -> Result<EeqbcChargeDerivatives> {
    let _profile = crate::profile::scope("eeqbc.charge_derivatives");
    let n = system.atoms.len();
    if n == 0 {
        return Ok(EeqbcChargeDerivatives {
            q: Vec::new(),
            dq: Vec::new(),
            pot_hessian: Vec::new(),
        });
    }
    if pot.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge derivatives: pot length mismatch".to_string(),
        ));
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge model is implemented for non-periodic systems only".to_string(),
        ));
    }
    let ctx = deriv_context(system, total_charge)?;
    let n1 = ctx.asm.n1;
    let ncol = 3 * n;
    let lu = FaerMat::<f64>::from_fn(n1, n1, |i, j| ctx.asm.amat[i * n1 + j]).partial_piv_lu();

    // Charges and the adjoint of the supplied potential.
    let qfull = {
        let rhs = FaerMat::<f64>::from_fn(n1, 1, |i, _| ctx.asm.xvec[i]);
        let sol = lu.solve(&rhs);
        (0..n1).map(|i| sol[(i, 0)]).collect::<Vec<f64>>()
    };
    let zfull = {
        let rhs = FaerMat::<f64>::from_fn(n1, 1, |i, _| if i < n { pot[i] } else { 0.0 });
        let sol = lu.solve(&rhs);
        (0..n1).map(|i| sol[(i, 0)]).collect::<Vec<f64>>()
    };
    if !qfull.iter().chain(zfull.iter()).all(|v| v.is_finite()) {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC charge derivatives: bordered KKT solve produced a non-finite value".to_string(),
        ));
    }

    // First order.
    let dx = assemble_dxvec(system, &ctx);
    let daq = assemble_da_times(system, &ctx, &qfull);
    let rhs = FaerMat::<f64>::from_fn(n1, ncol, |k, col| dx[k * ncol + col] - daq[k * ncol + col]);
    let dqsol = lu.solve(&rhs);

    // Second order, contracted with `pot`.
    let daz = assemble_da_times(system, &ctx, &zfull);
    let mut hess = bilinear_hessian(system, &ctx, &zfull, &qfull);
    // `hess` is d2(z^T A q - z^T x); the adjoint needs its NEGATIVE, minus the
    // two `dA dq` cross terms.
    for v in hess.iter_mut() {
        *v = -*v;
    }
    for b in 0..ncol {
        for c in 0..ncol {
            let mut cross = 0.0;
            for k in 0..n1 {
                cross += daz[k * ncol + b] * dqsol[(k, c)];
            }
            hess[b * ncol + c] -= cross;
            hess[c * ncol + b] -= cross;
        }
    }

    let mut dq = vec![0.0; n * ncol];
    for i in 0..n {
        for col in 0..ncol {
            dq[i * ncol + col] = dqsol[(i, col)];
        }
    }
    Ok(EeqbcChargeDerivatives {
        q: qfull[..n].to_vec(),
        dq,
        pot_hessian: hess,
    })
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
    let ctx = deriv_context(system, total_charge)?;
    let n1 = ctx.asm.n1;
    let ncol = 3 * n;
    let lu = FaerMat::<f64>::from_fn(n1, n1, |i, j| ctx.asm.amat[i * n1 + j]).partial_piv_lu();
    let qfull = {
        let rhs = FaerMat::<f64>::from_fn(n1, 1, |i, _| ctx.asm.xvec[i]);
        let sol = lu.solve(&rhs);
        (0..n1).map(|i| sol[(i, 0)]).collect::<Vec<f64>>()
    };
    let dx = assemble_dxvec(system, &ctx);
    let daq = assemble_da_times(system, &ctx, &qfull);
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

    fn water_dimer() -> PeriodicSystem {
        let mut atoms = water().atoms;
        for a in water().atoms {
            atoms.push(Atom {
                z: a.z,
                position: a.position + Vec3::new(5.4, 0.7, -0.3),
            });
        }
        PeriodicSystem {
            atoms,
            lattice: None,
        }
    }

    /// `sum_i pot_i d2 q_i / dR_a dR_b` against the central difference of the
    /// ANALYTIC first derivative, at two steps plus the Richardson
    /// extrapolation `(4 D_h - D_2h)/3` (which cancels the reference's own
    /// `h^2` truncation, so the gate tests the closed form rather than the
    /// difference floor).
    fn assert_charge_hessian_matches_fd(label: &str, sys: &PeriodicSystem, pot: &[f64]) {
        let n = sys.atoms.len();
        let ndim = 3 * n;
        let an = eeqbc_charge_derivatives(sys, 0.0, pot).unwrap();
        // The contraction is a second derivative of a scalar: it must be
        // symmetric to round-off, independently of any reference.
        let mut asym = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                asym = asym.max((an.pot_hessian[a * ndim + b] - an.pot_hessian[b * ndim + a]).abs());
            }
        }
        let fd_at = |h: f64| -> Vec<f64> {
            let mut out = vec![0.0; ndim * ndim];
            for col in 0..ndim {
                let (b, c) = (col / 3, col % 3);
                let mut sp = sys.clone();
                let mut sm = sys.clone();
                shift(&mut sp.atoms[b].position, c, h);
                shift(&mut sm.atoms[b].position, c, -h);
                let gp = eeqbc_charge_gradient(&sp, 0.0, pot).unwrap();
                let gm = eeqbc_charge_gradient(&sm, 0.0, pot).unwrap();
                for row_atom in 0..n {
                    for k in 0..3 {
                        out[(3 * row_atom + k) * ndim + col] =
                            (comp(gp[row_atom], k) - comp(gm[row_atom], k)) / (2.0 * h);
                    }
                }
            }
            out
        };
        let step = 1.0e-4;
        let fd_h = fd_at(step);
        let fd_2h = fd_at(2.0 * step);
        let (mut diff_h, mut diff_rich, mut scale) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut worst = (0usize, 0usize);
        for a in 0..ndim {
            for b in 0..ndim {
                let v = an.pot_hessian[a * ndim + b];
                let rich = (4.0 * fd_h[a * ndim + b] - fd_2h[a * ndim + b]) / 3.0;
                diff_h = diff_h.max((v - fd_h[a * ndim + b]).abs());
                let d = (v - rich).abs();
                if d > diff_rich {
                    diff_rich = d;
                    worst = (a, b);
                }
                scale = scale.max(rich.abs());
            }
        }
        println!(
            "{label}: EEQ-BC d2q/dR2 . pot vs FD of the analytic dq/dR — h {diff_h:.3e}, \
             Richardson {diff_rich:.3e} at {worst:?}; |d2q.pot| max {scale:.3e}; asymmetry \
             {asym:.3e}"
        );
        assert!(
            scale > 1.0e-4,
            "{label}: the charge curvature is only {scale:.3e} — too small to test"
        );
        assert!(asym < 1.0e-12, "{label}: asymmetric contraction {asym:.3e}");
        assert!(
            diff_rich < 1.0e-8,
            "{label}: analytic EEQ-BC charge Hessian disagrees with the \
             Richardson-extrapolated finite difference by {diff_rich:.3e} at {worst:?}"
        );
    }

    #[test]
    fn analytic_charge_hessian_matches_finite_difference() {
        assert_charge_hessian_matches_fd("water", &water(), &[0.7, -0.4, 0.25]);
    }

    #[test]
    fn analytic_charge_hessian_matches_finite_difference_dimer() {
        assert_charge_hessian_matches_fd(
            "water dimer",
            &water_dimer(),
            &[0.7, -0.4, 0.25, -0.31, 0.52, 0.13],
        );
    }

    /// The charge Jacobian returned alongside the curvature must be the same
    /// object [`eeqbc_charge_gradient`] contracts, or the Hessian chain in
    /// `hessian::compute_hessian` would mix two different `dq/dR`.
    #[test]
    fn charge_jacobian_matches_the_contracted_gradient() {
        let sys = water_dimer();
        let pot = [0.7, -0.4, 0.25, -0.31, 0.52, 0.13];
        let n = sys.atoms.len();
        let ndim = 3 * n;
        let der = eeqbc_charge_derivatives(&sys, 0.0, &pot).unwrap();
        let grad = eeqbc_charge_gradient(&sys, 0.0, &pot).unwrap();
        let q = eeqbc_charges(&sys, 0.0).unwrap().q;
        for (a, (qa, qb)) in q.iter().zip(der.q.iter()).enumerate() {
            assert!((qa - qb).abs() < 1.0e-12, "charge {a} mismatch");
        }
        for b in 0..n {
            for c in 0..3 {
                let mut acc = 0.0;
                for i in 0..n {
                    acc += pot[i] * der.dq[i * ndim + 3 * b + c];
                }
                assert!(
                    (acc - comp(grad[b], c)).abs() < 1.0e-12,
                    "dq contraction [{b},{c}]: {acc} vs {}",
                    comp(grad[b], c)
                );
            }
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
