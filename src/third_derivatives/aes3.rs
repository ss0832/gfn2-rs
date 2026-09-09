// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** frozen-multipole AES third derivatives (molecular).
//!
//! The third-order lift of [`crate::hessian::aes_frozen_multipole_hessian`]'s
//! molecular branch: the damped multipole pair energy as a `Local3<5>` jet in
//! (three displacement components, two damping radii), composed with the
//! logistic radius(CN) chain and the `dexp` CN geometry chain. MOLECULAR
//! ONLY, and the Ewald screening specializes to `alpha = 0`, so the screened
//! kernel ladder reduces to the plain `1/r^3, 1/r^5` one (no error functions
//! in the jet).
//!
//! Multipoles are FROZEN (the converged CAMM set): this block is the
//! third-derivative partner of the frozen AES Hessian, exactly as
//! `response3`'s fixed-density block partners `direct_pulay_hessian`. The AES
//! moment-RESPONSE cross terms live in [`super::aes_response3`] and ride on
//! the factored pair kernel defined here ([`aes_pair_kernel_jets`]).
//!
//! Note that the geometry-independent ONSITE polarization channel of the AES
//! energy (`aes::add_onsite_polarization`) is correctly absent from this
//! block: at frozen multipoles it has no geometry dependence at all, so every
//! derivative of it vanishes. It reappears in the response stage, where the
//! multipoles themselves move.
//!
//! Chain composition is the GENERAL multi-variable formula, evaluated
//! directly per canonical coordinate triple (molecular systems are small, so
//! no accumulator bookkeeping is worth its combinatorial risk):
//!
//! ```text
//! E^xyz = sum_abc E_abc u_a'(x) u_b'(y) u_c'(z)
//!       + sum_ab  E_ab [u_a''(xy) u_b'(z) + u_a''(xz) u_b'(y) + u_a''(yz) u_b'(x)]
//!       + sum_a   E_a  u_a'''(xyz)
//! ```
//!
//! with `u_0..2` the (linear) displacement components and `u_3/u_4` the
//! radius chains `rho(CN(c))`; only the radius vars carry `u''`/`u'''`, and
//! the `u'''` term reuses the third-order CN machinery of `response3`.

use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::multipole::{AtomicMultipole, Quadrupole};

use super::jet3::Local3;

/// `|r|` from the three displacement variables.
fn local_norm3<const N: usize>(rvec: &[Local3<N>; 3]) -> Local3<N> {
    rvec[0]
        .mul(&rvec[0])
        .add(&rvec[1].mul(&rvec[1]))
        .add(&rvec[2].mul(&rvec[2]))
        .sqrt()
}

/// Gradient and Hessian fields of the BARE Coulomb kernel `1/r`
/// (`alpha = 0` specialization of the screened ladder: `f' = -1/r^2`,
/// `f'' = 2/r^3`).
#[allow(clippy::type_complexity)]
fn plain_grad_hessian<const N: usize>(
    rvec: &[Local3<N>; 3],
) -> (
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
    Local3<N>,
) {
    let x = &rvec[0];
    let y = &rvec[1];
    let z = &rvec[2];
    let r = local_norm3(rvec);
    let inv_r = r.recip();
    let inv_r2 = inv_r.mul(&inv_r);
    let inv_r3 = inv_r2.mul(&inv_r);
    let fp = inv_r2.scale(-1.0);
    let fpp = inv_r3.scale(2.0);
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

fn hessian_bilinear<const N: usize>(h: &[&Local3<N>; 6], a: Vec3, b: Vec3) -> Local3<N> {
    // order: xx, xy, yy, xz, yz, zz
    h[0].scale(a.x * b.x)
        .add(&h[2].scale(a.y * b.y))
        .add(&h[5].scale(a.z * b.z))
        .add(&h[1].scale(a.x * b.y + a.y * b.x))
        .add(&h[3].scale(a.x * b.z + a.z * b.x))
        .add(&h[4].scale(a.y * b.z + a.z * b.y))
}

fn quadrupole_contract<const N: usize>(q: Quadrupole, h: &[&Local3<N>; 6]) -> Local3<N> {
    h[0].scale(q.xx)
        .add(&h[2].scale(q.yy))
        .add(&h[5].scale(q.zz))
        .add(&h[1].scale(2.0 * q.xy))
        .add(&h[3].scale(2.0 * q.xz))
        .add(&h[4].scale(2.0 * q.yz))
}

/// `1 / (1 + 6 ((ri + rj) / (2 r))^dmp)`.
fn radial_damping<const N: usize>(
    r: &Local3<N>,
    ri: &Local3<N>,
    rj: &Local3<N>,
    dmp: f64,
) -> Local3<N> {
    ri.add(rj)
        .scale(0.5)
        .mul(&r.recip())
        .powf(dmp)
        .scale(6.0)
        .add_const(1.0)
        .recip()
}

/// The damped multipole pair energy as a `Local3<5>` in (x, y, z, ri, rj);
/// mirrors `hessian::aes::aes_pair_kernel_energy_local` term for term
/// (antisymmetric charge-dipole, `AES_REAL_MUMU_SIGN`, `AES_QTHETA_COEFF`).
pub(super) fn aes_pair_energy_local3(
    rvec: Vec3,
    mi: AtomicMultipole,
    mj: AtomicMultipole,
    ri0: f64,
    rj0: f64,
    dmp3: f64,
    dmp5: f64,
) -> Local3<5> {
    let vars = [
        Local3::<5>::var(0, rvec.x),
        Local3::<5>::var(1, rvec.y),
        Local3::<5>::var(2, rvec.z),
    ];
    let ri = Local3::<5>::var(3, ri0);
    let rj = Local3::<5>::var(4, rj0);
    let r = local_norm3(&vars);
    let f3 = radial_damping(&r, &ri, &rj, dmp3);
    let f5 = radial_damping(&r, &ri, &rj, dmp5);
    let (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz) = plain_grad_hessian(&vars);
    let h = [&hxx, &hxy, &hyy, &hxz, &hyz, &hzz];
    let qmu = gx
        .scale(mj.charge * mi.dipole.x - mi.charge * mj.dipole.x)
        .add(&gy.scale(mj.charge * mi.dipole.y - mi.charge * mj.dipole.y))
        .add(&gz.scale(mj.charge * mi.dipole.z - mi.charge * mj.dipole.z));
    let mumu =
        hessian_bilinear(&h, mi.dipole, mj.dipole).scale(crate::aes::AES_REAL_MUMU_SIGN);
    let theta_j = quadrupole_contract(mj.quadrupole, &h);
    let theta_i = quadrupole_contract(mi.quadrupole, &h);
    let qtheta = theta_j
        .scale(crate::aes::AES_QTHETA_COEFF * mi.charge)
        .add(&theta_i.scale(crate::aes::AES_QTHETA_COEFF * mj.charge));
    qmu.mul(&f3).add(&mumu.add(&qtheta).mul(&f5))
}

// ---------------------------------------------------------------------------
// Factored pair kernel (the bilinear form the moment-RESPONSE stage rides on)
// ---------------------------------------------------------------------------

/// Number of geometry-only kernels an AES pair energy factorizes into.
pub(super) const AES_KERNEL_COUNT: usize = 9;

/// The nine geometry-only kernels the damped AES pair energy is a fixed
/// BILINEAR form over,
///
/// ```text
/// [f3 gx, f3 gy, f3 gz, f5 hxx, f5 hxy, f5 hyy, f5 hxz, f5 hyz, f5 hzz]
/// ```
///
/// each a `Local3<5>` in `(dx, dy, dz, rho_i, rho_j)` — the SAME expression
/// tree [`aes_pair_energy_local3`] builds, only with the multipole
/// coefficients factored out, so a single jet evaluation per atom pair serves
/// every multipole-set combination the response stage needs.
/// `kernel_factorization_reproduces_the_pair_energy` pins the identity
/// `E_pair(u, v) = sum_n c_n(u, v) kernel_n` at all four derivative orders.
pub(super) fn aes_pair_kernel_jets(
    rvec: Vec3,
    ri0: f64,
    rj0: f64,
    dmp3: f64,
    dmp5: f64,
) -> [Local3<5>; AES_KERNEL_COUNT] {
    let vars = [
        Local3::<5>::var(0, rvec.x),
        Local3::<5>::var(1, rvec.y),
        Local3::<5>::var(2, rvec.z),
    ];
    let ri = Local3::<5>::var(3, ri0);
    let rj = Local3::<5>::var(4, rj0);
    let r = local_norm3(&vars);
    let f3 = radial_damping(&r, &ri, &rj, dmp3);
    let f5 = radial_damping(&r, &ri, &rj, dmp5);
    let (gx, gy, gz, hxx, hxy, hyy, hxz, hyz, hzz) = plain_grad_hessian(&vars);
    [
        gx.mul(&f3),
        gy.mul(&f3),
        gz.mul(&f3),
        hxx.mul(&f5),
        hxy.mul(&f5),
        hyy.mul(&f5),
        hxz.mul(&f5),
        hyz.mul(&f5),
        hzz.mul(&f5),
    ]
}

/// Coefficients `c` of `E_pair(u, v) = sum_n c_n kernel_n` for the multipole
/// set `u` on the bra centre and `v` on the ket centre, in the kernel order of
/// [`aes_pair_kernel_jets`].
pub(super) fn aes_pair_bilinear_coefficients(
    u: AtomicMultipole,
    v: AtomicMultipole,
) -> [f64; AES_KERNEL_COUNT] {
    let s = crate::aes::AES_REAL_MUMU_SIGN;
    let c = crate::aes::AES_QTHETA_COEFF;
    let (ud, vd) = (u.dipole, v.dipole);
    let (uq, vq) = (u.quadrupole, v.quadrupole);
    [
        v.charge * ud.x - u.charge * vd.x,
        v.charge * ud.y - u.charge * vd.y,
        v.charge * ud.z - u.charge * vd.z,
        s * ud.x * vd.x + c * (u.charge * vq.xx + v.charge * uq.xx),
        s * (ud.x * vd.y + ud.y * vd.x) + 2.0 * c * (u.charge * vq.xy + v.charge * uq.xy),
        s * ud.y * vd.y + c * (u.charge * vq.yy + v.charge * uq.yy),
        s * (ud.x * vd.z + ud.z * vd.x) + 2.0 * c * (u.charge * vq.xz + v.charge * uq.xz),
        s * (ud.y * vd.z + ud.z * vd.y) + 2.0 * c * (u.charge * vq.yz + v.charge * uq.yz),
        s * ud.z * vd.z + c * (u.charge * vq.zz + v.charge * uq.zz),
    ]
}

/// `d E_pair(u, v) / du` in the multipole DUAL space, given the nine kernel
/// VALUES of the pair. The dual vector pairs with a multipole set through the
/// PLAIN component-wise dot product of [`multipole_dot`] (each off-diagonal
/// quadrupole component once), so the factor two the quadrupole contraction
/// carries lives inside this vector — exactly the packing
/// `aes::AesPotentials` uses.
pub(super) fn aes_pair_potential(
    v: AtomicMultipole,
    k: &[f64; AES_KERNEL_COUNT],
) -> AtomicMultipole {
    let s = crate::aes::AES_REAL_MUMU_SIGN;
    let c = crate::aes::AES_QTHETA_COEFF;
    let d = v.dipole;
    let q = v.quadrupole;
    AtomicMultipole {
        charge: -(k[0] * d.x + k[1] * d.y + k[2] * d.z)
            + c * (k[3] * q.xx
                + 2.0 * k[4] * q.xy
                + k[5] * q.yy
                + 2.0 * k[6] * q.xz
                + 2.0 * k[7] * q.yz
                + k[8] * q.zz),
        dipole: Vec3::new(
            v.charge * k[0] + s * (k[3] * d.x + k[4] * d.y + k[6] * d.z),
            v.charge * k[1] + s * (k[4] * d.x + k[5] * d.y + k[7] * d.z),
            v.charge * k[2] + s * (k[6] * d.x + k[7] * d.y + k[8] * d.z),
        ),
        quadrupole: Quadrupole::new(
            c * v.charge * k[3],
            2.0 * c * v.charge * k[4],
            c * v.charge * k[5],
            2.0 * c * v.charge * k[6],
            2.0 * c * v.charge * k[7],
            c * v.charge * k[8],
        ),
    }
}

/// Pairing of a multipole set with a multipole DUAL vector: plain
/// component-wise dot, each off-diagonal quadrupole component ONCE.
pub(super) fn multipole_dot(a: &AtomicMultipole, b: &AtomicMultipole) -> f64 {
    a.charge * b.charge
        + a.dipole.x * b.dipole.x
        + a.dipole.y * b.dipole.y
        + a.dipole.z * b.dipole.z
        + a.quadrupole.xx * b.quadrupole.xx
        + a.quadrupole.xy * b.quadrupole.xy
        + a.quadrupole.yy * b.quadrupole.yy
        + a.quadrupole.xz * b.quadrupole.xz
        + a.quadrupole.yz * b.quadrupole.yz
        + a.quadrupole.zz * b.quadrupole.zz
}

/// Damping radius `R(CN) = base + (rmax - base) / (1 + exp(-kexp (CN - vcn -
/// shift)))` with its first three CN derivatives (the logistic chain of
/// `hessian::aes::multipole_damping_radius_jet`, one order higher).
pub(super) fn damping_radius_chain(
    params: &crate::params::Gfn2Parameters,
    atom_index: usize,
    z: u8,
    cn: f64,
    shift: f64,
    kexp: f64,
    rmax: f64,
) -> Result<[f64; 4]> {
    let base = params.multipole_radius_for_atom(atom_index, z)?;
    let vcn = params.multipole_valence_cn_for_atom(atom_index, z)?;
    let jet = Local3::<1>::var(0, cn)
        .add_const(-vcn - shift)
        .scale(-kexp)
        .exp()
        .add_const(1.0)
        .recip()
        .scale(rmax - base)
        .add_const(base);
    Ok([jet.value, jet.grad[0], jet.hess[0][0], jet.third[0][0][0]])
}

// ---------------------------------------------------------------------------
// Frozen-multipole E^xyz assembly
// ---------------------------------------------------------------------------

use crate::electronic::ElectronicResult;
use crate::model::Gfn2PbcModel;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::system::PeriodicSystem;

use super::classical::Sink;

const DIST_EPS: f64 = 1.0e-12;
const TINY: f64 = 1.0e-30;

/// Frozen-multipole AES `E^xyz` (molecular): the exact third derivative of
/// the energy the frozen AES Hessian is the second derivative of, with the
/// same damping-radius CN chain (dexp CN, steepness 16). Returns the summed
/// pair energy as the cross-check value.
pub(crate) fn add_frozen_aes_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    sink: &mut Sink,
) -> Result<f64> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "frozen AES third derivatives are molecular only".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let multipoles = &electronic.multipoles;
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "AES third derivatives: multipole count mismatch".to_string(),
        ));
    }
    let damping = model.params.multipole_damping()?;
    // Same chain the frozen AES Hessian differentiates: dexp CN, steepness
    // 16 — response3's third-order CN machinery covers it verbatim.
    let cn = super::response3::cn_data_for_aes(system, model)?;
    let radii = system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            damping_radius_chain(
                &model.params,
                i,
                atom.z,
                cn.values[i],
                damping.shift,
                damping.kexp,
                damping.rmax,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut energy = 0.0;
    // Accumulated weight of each atom's d^3 CN (the only sparse fold; the
    // rest is evaluated directly).
    let mut w_cn3 = vec![0.0_f64; nat];
    // Same cutoff argument as `aes_frozen_multipole_hessian` (for the
    // molecular no-cutoff configuration the walker enumerates every pair).
    for_each_directed_short_range_pair(system, model.cutoffs.aes, |pair| {
        if pair.i == pair.j || pair.r <= DIST_EPS {
            return Ok(());
        }
        let (i, j) = (pair.i, pair.j);
        let rvec = pair.dr * -1.0;
        let local = aes_pair_energy_local3(
            rvec,
            multipoles[i],
            multipoles[j],
            radii[i][0],
            radii[j][0],
            damping.dmp3,
            damping.dmp5,
        )
        .scale(0.5);
        energy += local.value;
        // Internal-variable chains. u_0..2: components of rvec = R_i - R_j
        // (first derivative +1 on i's slot, -1 on j's; higher orders zero).
        // u_3/u_4: rho_a = R_a(CN_a(c)) with dense first/second Cartesian
        // derivatives; the d^3 CN part is folded separately through w_cn3.
        let centers = [i, j];
        // First derivatives U1[alpha][c] (dense; displacement vars have two
        // nonzeros, radius vars are dense through the CN gradient).
        let mut u1 = vec![vec![0.0_f64; ndim]; 5];
        for comp in 0..3 {
            u1[comp][3 * i + comp] = 1.0;
            u1[comp][3 * j + comp] = -1.0;
        }
        for (a, &atom_a) in centers.iter().enumerate() {
            let r1 = radii[atom_a][1];
            for c in 0..ndim {
                u1[3 + a][c] = r1 * cn.grad[atom_a][c];
            }
        }
        // Second derivatives U2[alpha] as dense symmetric matrices — radius
        // vars only: rho'' = R'' dCN (x) dCN + R' d2CN.
        let mut u2 = vec![Vec::new(); 5];
        for (a, &atom_a) in centers.iter().enumerate() {
            let (r1, r2) = (radii[atom_a][1], radii[atom_a][2]);
            let g = &cn.grad[atom_a];
            let h = &cn.hess[atom_a];
            let mut m = vec![0.0_f64; ndim * ndim];
            for c1 in 0..ndim {
                for c2 in 0..ndim {
                    m[c1 * ndim + c2] = r2 * g[c1] * g[c2] + r1 * h[c1 * ndim + c2];
                }
            }
            u2[3 + a] = m;
        }
        // The support of this pair's tensor contribution: the six local
        // slots plus every coordinate the two CN chains touch. Collect it so
        // the direct triple loop scales with the pair's neighbourhood rather
        // than blindly with ndim^3.
        let mut support = vec![false; ndim];
        for comp in 0..3 {
            support[3 * i + comp] = true;
            support[3 * j + comp] = true;
        }
        for &atom_a in &centers {
            for c in 0..ndim {
                if cn.grad[atom_a][c] != 0.0 {
                    support[c] = true;
                }
                for c2 in 0..ndim {
                    if cn.hess[atom_a][c * ndim + c2] != 0.0 {
                        support[c] = true;
                        break;
                    }
                }
            }
        }
        let coords: Vec<usize> = (0..ndim).filter(|&c| support[c]).collect();
        // Direct evaluation of the general chain formula per canonical
        // coordinate triple.
        for (ix, &x) in coords.iter().enumerate() {
            for (iy, &y) in coords.iter().enumerate().skip(ix) {
                for &z in coords.iter().skip(iy) {
                    let mut v = 0.0_f64;
                    for a in 0..5 {
                        let uax = u1[a][x];
                        // (E_a u_a''' is folded separately: dense parts in
                        // the block below, the sparse d^3 CN via w_cn3.)
                        for b in 0..5 {
                            // E_ab (u_a'' u_b'), three symmetric placements.
                            if !u2[a].is_empty() {
                                let e2 = local.hess[a][b];
                                if e2 != 0.0 {
                                    v += e2
                                        * (u2[a][x * ndim + y] * u1[b][z]
                                            + u2[a][x * ndim + z] * u1[b][y]
                                            + u2[a][y * ndim + z] * u1[b][x]);
                                }
                            }
                            // E_abc u_a'(x) u_b'(y) u_c'(z).
                            let uab = uax * u1[b][y];
                            if uab != 0.0 {
                                for c in 0..5 {
                                    let e3 = local.third[a][b][c];
                                    if e3 != 0.0 {
                                        v += e3 * uab * u1[c][z];
                                    }
                                }
                            }
                        }
                    }
                    if v != 0.0 {
                        sink.add_sym(x, y, z, v);
                    }
                }
            }
        }
        // E_rho x (R''' dCN^3 + 3 R'' dCN d2CN) — dense parts of u_rho''' —
        // plus the sparse R' d^3 CN weight.
        for (a, &atom_a) in centers.iter().enumerate() {
            let e_rho = local.grad[3 + a];
            if e_rho.abs() <= TINY {
                continue;
            }
            let (r1, r2, r3) = (radii[atom_a][1], radii[atom_a][2], radii[atom_a][3]);
            let g = &cn.grad[atom_a];
            let h = &cn.hess[atom_a];
            for (ix, &x) in coords.iter().enumerate() {
                for (iy, &y) in coords.iter().enumerate().skip(ix) {
                    for &z in coords.iter().skip(iy) {
                        let d3 = r3 * g[x] * g[y] * g[z]
                            + r2 * (g[x] * h[y * ndim + z]
                                + g[y] * h[x * ndim + z]
                                + g[z] * h[x * ndim + y]);
                        if d3 != 0.0 {
                            sink.add_sym(x, y, z, e_rho * d3);
                        }
                    }
                }
            }
            w_cn3[atom_a] += e_rho * r1;
        }
        Ok(())
    })?;
    // Sparse d^3 CN fold (the same pair blocks response3's CN chain uses).
    super::response3::fold_cn_third_weights(&cn, &w_cn3, sink);
    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;
    use crate::third_derivatives::{third_index, ThirdDerivativeRequest};
    use std::path::PathBuf;

    fn param_path() -> PathBuf {
        if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
    }

    fn test_model() -> Gfn2PbcModel {
        Gfn2PbcModel::new(Gfn2Parameters::from_file(param_path()).unwrap())
    }

    /// Bent water, deliberately off-axis (the response3 test geometry).
    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.78, 0.10, -0.05),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.55, 1.70, 0.08),
                },
            ],
            None,
        )
    }

    /// Hydrogen-bonded water dimer (the response3 dimer geometry): real charge
    /// separation, non-trivial dipoles/quadrupoles, an inter-fragment CN
    /// network.
    fn water_dimer() -> PeriodicSystem {
        const A: f64 = crate::system::ANGSTROM_TO_BOHR;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.96 * A, 0.0, 0.05 * A),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.25 * A, 0.93 * A, -0.04 * A),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(2.90 * A, 0.10 * A, 0.15 * A),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(3.45 * A, 0.85 * A, 0.30 * A),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(3.40 * A, -0.62 * A, -0.25 * A),
                },
            ],
            None,
        )
    }

    fn displaced(system: &PeriodicSystem, slot: usize, delta: f64) -> PeriodicSystem {
        let mut out = system.clone();
        let atom = slot / 3;
        match slot % 3 {
            0 => out.atoms[atom].position.x += delta,
            1 => out.atoms[atom].position.y += delta,
            _ => out.atoms[atom].position.z += delta,
        }
        out
    }

    /// The frozen-multipole AES `E^xyz` must be the derivative of
    /// `aes_frozen_multipole_hessian` evaluated with the SAME frozen
    /// multipoles at displaced geometries (CN and damping radii follow the
    /// geometry inside, exactly as the analytic tensor differentiates them).
    fn assert_frozen_aes_third_matches_hessian_fd(name: &str, system: &PeriodicSystem) {
        let model = test_model();
        let electronic = run_electronic_core(system, &model, ElectronicOptions::default()).unwrap();
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let mut sink =
            super::super::classical::Sink::new(ndim, &ThirdDerivativeRequest::FullTensor).unwrap();
        let energy = add_frozen_aes_third(system, &model, &electronic, &mut sink).unwrap();
        assert!(
            (energy - electronic.aes_pair_energy).abs() < 1.0e-9,
            "{name}: frozen AES pair energy {energy:.12e} does not reproduce the converged \
             SCC value {:.12e}",
            electronic.aes_pair_energy
        );
        let (tensor, _) = sink.finish();
        let packed = tensor.expect("full tensor requested");
        let step = 1.0e-3;
        let hessian_at = |slot: usize, delta: f64| {
            crate::hessian::aes_frozen_multipole_hessian(
                &displaced(system, slot, delta),
                &model,
                &electronic.multipoles,
            )
            .unwrap()
        };
        let mut max5 = 0.0_f64;
        let mut max3 = 0.0_f64;
        let mut at5 = (0, 0, 0);
        for a in 0..ndim {
            let hp = hessian_at(a, step);
            let hm = hessian_at(a, -step);
            let hp2 = hessian_at(a, 2.0 * step);
            let hm2 = hessian_at(a, -2.0 * step);
            for b in 0..ndim {
                for c in b..ndim {
                    let fd5 = (hm2[(b, c)] - 8.0 * hm[(b, c)] + 8.0 * hp[(b, c)] - hp2[(b, c)])
                        / (12.0 * step);
                    let fd3 = (hp[(b, c)] - hm[(b, c)]) / (2.0 * step);
                    let analytic = packed[third_index(ndim, a, b, c)];
                    let d5 = (analytic - fd5).abs();
                    if d5 > max5 {
                        max5 = d5;
                        at5 = (a, b, c);
                    }
                    max3 = max3.max((analytic - fd3).abs());
                }
            }
        }
        println!(
            "{name}: frozen AES E^xyz vs frozen-AES-Hessian FD: five-point {max5:.3e} \
             (three-point {max3:.3e}) at {at5:?}"
        );
        assert!(
            max5 < 1.0e-6,
            "{name}: frozen AES third derivatives disagree with the Hessian FD: {max5:.3e} \
             at {at5:?}"
        );
    }

    /// A deterministic, deliberately unsymmetric multipole set.
    fn probe_multipole(seed: f64) -> AtomicMultipole {
        AtomicMultipole {
            charge: 0.31 * seed - 0.07,
            dipole: Vec3::new(0.19 * seed, -0.43 + 0.11 * seed, 0.27 * seed * seed),
            quadrupole: Quadrupole::new(
                0.13 * seed,
                -0.29 * seed,
                0.37 - 0.05 * seed,
                0.41 * seed,
                -0.17,
                0.23 * seed,
            ),
        }
    }

    /// CONVENTION PIN of the factored kernel the moment-response stage rides
    /// on: `E_pair(u, v) = sum_n c_n(u, v) kernel_n(geometry)` must reproduce
    /// [`aes_pair_energy_local3`] at value, gradient, Hessian AND third order,
    /// for arbitrary (non-CAMM) multipole sets. A mis-packed `h` index or a
    /// dropped quadrupole factor two shows up here instead of as a silent
    /// defect in the assembled tensor.
    #[test]
    fn kernel_factorization_reproduces_the_pair_energy() {
        let rvec = Vec3::new(1.31, -0.72, 0.44);
        let (ri, rj) = (2.13, 1.57);
        let (dmp3, dmp5) = (3.0, 4.0);
        let u = probe_multipole(0.7);
        let v = probe_multipole(-1.3);
        let reference = aes_pair_energy_local3(rvec, u, v, ri, rj, dmp3, dmp5);
        let jets = aes_pair_kernel_jets(rvec, ri, rj, dmp3, dmp5);
        let coeff = aes_pair_bilinear_coefficients(u, v);
        let mut factored = Local3::<5>::constant(0.0);
        for (jet, &c) in jets.iter().zip(coeff.iter()) {
            factored = factored.add(&jet.scale(c));
        }
        let mut worst = (factored.value - reference.value).abs();
        let scale = reference.value.abs().max(1.0);
        for a in 0..5 {
            worst = worst.max((factored.grad[a] - reference.grad[a]).abs());
            for b in 0..5 {
                worst = worst.max((factored.hess[a][b] - reference.hess[a][b]).abs());
                for c in 0..5 {
                    worst = worst.max((factored.third[a][b][c] - reference.third[a][b][c]).abs());
                }
            }
        }
        println!("AES kernel factorization worst deviation {worst:.3e}");
        assert!(
            worst < 1.0e-12 * scale,
            "factored AES pair kernel deviates from aes_pair_energy_local3: {worst:.3e}"
        );
    }

    /// CONVENTION PIN of the multipole DUAL vector: `sum_k u_k V[v]_k` must be
    /// the pair energy itself (the form is bilinear, so Euler's identity is
    /// exact), which pins the quadrupole factor-two packing of
    /// [`aes_pair_potential`] against [`aes_pair_bilinear_coefficients`].
    #[test]
    fn pair_potential_is_the_dual_of_the_pair_energy() {
        let rvec = Vec3::new(-0.93, 1.11, 0.58);
        let (ri, rj) = (1.87, 2.41);
        let u = probe_multipole(1.9);
        let v = probe_multipole(0.4);
        let jets = aes_pair_kernel_jets(rvec, ri, rj, 3.0, 4.0);
        let values: [f64; AES_KERNEL_COUNT] = std::array::from_fn(|n| jets[n].value);
        let energy = aes_pair_energy_local3(rvec, u, v, ri, rj, 3.0, 4.0).value;
        let dual = multipole_dot(&u, &aes_pair_potential(v, &values));
        println!("AES pair dual pairing {dual:.12e} vs energy {energy:.12e}");
        assert!(
            (dual - energy).abs() < 1.0e-12 * energy.abs().max(1.0),
            "dual pairing {dual:.12e} does not reproduce the pair energy {energy:.12e}"
        );
    }

    #[test]
    fn frozen_aes_third_matches_hessian_fd_water() {
        assert_frozen_aes_third_matches_hessian_fd("water", &water());
    }

    #[test]
    fn frozen_aes_third_matches_hessian_fd_water_dimer() {
        assert_frozen_aes_third_matches_hessian_fd("water-dimer", &water_dimer());
    }
}
