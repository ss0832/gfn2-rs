// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** DFT-D4 global head family of the fully-analytic NN-xTB
//! Hessian (`global.a1`, `global.a2`, `global.s8`, `global.s9`).
//!
//! One family of the Eq. 25 assembly in [`super::hessian_analytic`]; see that
//! module for the block decomposition and the conventions. `E_D4` touches the
//! density ONLY through the Mulliken ATOMIC charges, so its perturbation
//! operator has the standard charge-fold shape
//!
//! ```text
//! A^(b)_munu = -1/2 S_munu ( w_b[atom(mu)] + w_b[atom(nu)] ),
//! w_b[a]     = sum_th J_b,th  d2 E_D4 / dq_a dth
//! ```
//!
//! (the minus sign is the `q = q0 - population` convention).
//!
//! # Derivation
//!
//! The two-body term is, per (image) pair with radial switch `s(r)`,
//!
//! ```text
//! E_pair = s(r) C6 F(r, R0),   F = -1/(r^6 + R0^6) - s8 K/(r^8 + R0^8)
//! ```
//!
//! with `K = 3 r2r4_ij^2` the element-pair `C8/C6` ratio and
//! `R0 = a1 sqrt(|C8|/|C6|) + a2 = a1 sqrt(K) + a2`. That last identity is the
//! whole reason this family is cheap: the Becke--Johnson radius depends on the
//! ELEMENT PAIR alone, so
//!
//! * `dR0/dq = dR0/dcovCN = 0` — no charge or coordination chain through the
//!   damping radius, and
//! * `R0` is LINEAR in `a1` and `a2` (`d2R0/da_p da_q = 0` for the pair term).
//!
//! `E_pair` is linear in `C6`, so every parameter partial is `s C6 X` with a
//! purely geometric `X`; the charge fold is therefore just `X` reweighted by
//! `dC6/dq`, and the covCN chain just `X dC6/dcovCN`.
//!
//! The three-body (ATM) term is, per triple,
//!
//! ```text
//! E_tri = s9 root W(geometry) fdmp(R0_ijk / r1),  root = sqrt(C6ij C6ik C6jk)
//! R0_ijk = prod_pq (a1 g_pq + a2),  g_pq = sqrt(3 r4r2_p r4r2_q)
//! ```
//!
//! so `s9` is a pure linear prefactor and `a1`/`a2` again enter only through a
//! damping radius — but now through a PRODUCT of three, so `d2R0_ijk/da_p da_q`
//! does NOT vanish and is carried explicitly.
//!
//! Second derivatives that vanish identically, and why:
//!
//! * `d2E/ds8^2 = d2E/ds9^2 = d2E/ds8 ds9 = 0` — each scaling is linear in its
//!   own term and absent from the other's.
//! * `d2E_pair/ds9 dth = 0` (no `s9` in the two-body term) and
//!   `d2E_ATM/ds8 dth = 0` (no `s8` in the three-body term).
//! * `d2E_pair/da_p da_q` carries no `d2R0/da_p da_q` (the two-body `R0` is
//!   affine in `a1`, `a2`); only `d2F/dR0^2` survives.
//! * `B_th = d2E/dW dth = 0` — the heads are globals, the basis is rigid, so
//!   `dS/dth = 0` and there is no Pulay/`W` block.
//! * `d2E/dth dth'` picks up NO charge chain: `q` depends on `theta` only
//!   through `S(theta)`, which these four heads do not move.
//!
//! The FROZEN mixed block holds `P` and `W` fixed as MATRICES, not the charges:
//! `q = q0 - Mulliken(P, S(R))` still moves with the geometry through the
//! overlap metric. That METRIC term,
//! `sum_munu P_munu A^(b)_munu/S_munu dS_munu/dR_a`, is part of this family's
//! `mix` (the caller's `Tr(dP/dR_a . A^(b))` fold only covers the `dP` half).

use std::collections::HashMap;

use crate::coordination::{d4_covcn_with_derivatives, CoordinationOptions};
use crate::cutoff::{all_center_neighbors, CenterNeighbor, SmoothCutoff};
use crate::d4_reference::{
    d4_atom_reference_weights, d4_c6_from_atom_weights_with_table, d4_c6_pair_table, d4_r4r2_atom,
};
use crate::dispersion::default_d4_options_from_system;
use crate::electronic::{ElectronicOptions, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::pairlist::for_each_unique_short_range_pair;
use crate::system::PeriodicSystem;

/// Heads this module covers.
pub(crate) const D4_HEADS: [&str; 4] = ["global.a1", "global.a2", "global.s8", "global.s9"];

/// Degenerate-separation guard, matching `dispersion::DIST_EPS`.
const DIST_EPS: f64 = 1.0e-12;

/// Pair `C6` with its first-order charge and covCN derivatives.
#[derive(Clone, Copy, Default)]
struct C6Entry {
    c6: f64,
    dq_i: f64,
    dq_j: f64,
    dcn_i: f64,
    dcn_j: f64,
}

/// `nat x nat` table of pair `C6` values and their charge/covCN first
/// derivatives. Mirrors the element-table prefetch of the production D4 walks
/// so the global C6 pair-table cache lock is taken once per DISTINCT element
/// pair rather than once per atom pair.
fn c6_table(z: &[u8], charges: &[f64], cn: &[f64]) -> Result<Vec<C6Entry>> {
    let nat = z.len();
    let mut weights = Vec::with_capacity(nat);
    for ((&zz, &q), &c) in z.iter().zip(charges.iter()).zip(cn.iter()) {
        weights.push(d4_atom_reference_weights(zz, q, c)?);
    }
    let mut elem_idx = [usize::MAX; 128];
    let mut elems: Vec<u8> = Vec::new();
    for &zz in z {
        let slot = &mut elem_idx[zz as usize];
        if *slot == usize::MAX {
            *slot = elems.len();
            elems.push(zz);
        }
    }
    let ne = elems.len();
    let mut tables = Vec::with_capacity(ne * ne);
    for &za in &elems {
        for &zb in &elems {
            tables.push(d4_c6_pair_table(za, zb));
        }
    }
    let mut out = vec![C6Entry::default(); nat * nat];
    for i in 0..nat {
        let ti = elem_idx[z[i] as usize] * ne;
        for j in 0..nat {
            let (c6, dq_i, dq_j, dcn_i, dcn_j) = d4_c6_from_atom_weights_with_table(
                z[i],
                z[j],
                &weights[i],
                &weights[j],
                &tables[ti + elem_idx[z[j] as usize]],
            );
            out[i * nat + j] = C6Entry {
                c6,
                dq_i,
                dq_j,
                dcn_i,
                dcn_j,
            };
        }
    }
    Ok(out)
}

/// `(mix, a_ops, k_frozen, w_atom)` — the four blocks of
/// [`d4_family_blocks`].
pub(crate) type D4Blocks = (Matrix, Vec<Matrix>, Matrix, Vec<Vec<f64>>);

/// Frozen mixed block, perturbation operators and frozen theta-theta block of
/// the D4 global family.
///
/// * `tangents[b]` maps a head name to its BOUNDED output tangent along
///   Cartesian direction `b`; multiply by `scales[head]` for the physical
///   parameter tangent `J_b,th` (D4 heads are `1 x 1`).
/// * `model` is the OVERLAID model (parameters at `p0 + s theta`) and
///   `electronic` its converged reference.
///
/// Returns `(mix, a_ops, k_frozen, w_atom)` with
/// `mix[a][b] = sum_th (d2 E_frozen / dR_a dth) J_b,th`,
/// `a_ops[b] = sum_th J_b,th d2 E_frozen / dP dth`,
/// `k_frozen[a][b] = sum_th,th' J_a,th (d2 E_frozen / dth dth') J_b,th'`,
/// all with `P`/`W` held fixed (the responses are folded by the caller), and
/// `w_atom[b][A] = sum_th J_b,th d2 E_frozen / dq_A dth` — the ATOM-resolved
/// charge conjugate of this family's contracted first derivative. `a_ops` is
/// that same object folded against `dq/dP`; the `shell.exp` CROSS block folds
/// it against `dq/dzeta` instead, so it is handed out rather than recomputed
/// (see [`super::hessian_exp_family::CrossConjugate`]).
pub(crate) fn d4_family_blocks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &ElectronicOptions,
    tangents: &[HashMap<String, Matrix>],
    scales: &HashMap<String, f64>,
) -> Result<D4Blocks> {
    let _scope = crate::profile::scope("nn::hessian_d4_family");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let nao = electronic.basis.len();
    let zero = (
        Matrix::zeros(ndim, ndim),
        vec![Matrix::zeros(nao, nao); ndim],
        Matrix::zeros(ndim, ndim),
        vec![vec![0.0_f64; nat]; ndim],
    );
    if !options.enable_d4 || !D4_HEADS.iter().any(|h| scales.contains_key(*h)) {
        return Ok(zero);
    }
    if tangents.len() < ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "D4 Hessian family: got {} tangent columns for {ndim} Cartesian directions",
            tangents.len()
        )));
    }
    if electronic.atomic_charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "D4 Hessian family: atomic-charge count does not match the system".to_string(),
        ));
    }
    // Physical parameter tangents J_b, in the [a1, a2, s8, s9] slot order.
    let mut jt = vec![[0.0_f64; 4]; ndim];
    for (b, row) in jt.iter_mut().enumerate() {
        for (slot, head) in D4_HEADS.iter().enumerate() {
            if let (Some(t), Some(scale)) = (tangents[b].get(*head), scales.get(*head)) {
                if t.rows() == 0 || t.cols() == 0 {
                    continue;
                }
                row[slot] = t[(0, 0)] * scale;
            }
        }
    }
    if jt.iter().all(|r| r.iter().all(|v| *v == 0.0)) {
        return Ok(zero);
    }

    let params = &model.params;
    let a1 = params.required_global("a1")?;
    let a2 = params.required_global("a2")?;
    let s8 = params.required_global("s8")?;
    let s9 = params.required_global("s9")?;

    // Same D4 settings the frozen-orbital functional (and therefore the
    // analytic head gradients this differentiates) evaluates with.
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.atm_enabled = options.enable_d4_atm;
    d4_opts.native_reference_enabled = true;

    // covCN and its Cartesian pair derivatives, with the cutoff clamp
    // `D4SelfConsistent::d4_covcn` applies.
    let cn_cutoff = if system.lattice.is_none()
        && (d4_opts.cn_cutoff <= 0.0 || !d4_opts.cn_cutoff.is_finite())
    {
        d4_opts.cn_cutoff
    } else {
        d4_opts.cn_cutoff.max(1.0)
    };
    let cn_deriv = d4_covcn_with_derivatives(
        system,
        CoordinationOptions {
            cutoff: cn_cutoff,
            smooth_width: d4_opts.cn_smoothing.max(0.0),
            ..CoordinationOptions::default()
        },
    )?;
    let cn = &cn_deriv.cn;

    let z: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    let charges = &electronic.atomic_charges;
    let c6 = c6_table(&z, charges, cn)?;
    let mut r4r2 = Vec::with_capacity(nat);
    for atom in &system.atoms {
        r4r2.push(d4_r4r2_atom(atom.z)?);
    }

    let mut mix = Matrix::zeros(ndim, ndim);
    let mut k_frozen = Matrix::zeros(ndim, ndim);
    // w_atom[b][A] = sum_th J_b,th d2E/dq_A dth (the charge fold).
    let mut w_atom = vec![vec![0.0_f64; nat]; ndim];
    // cn_weight[b][B] multiplies dcovCN_B/dR_a in the mixed block.
    let mut cn_weight = vec![vec![0.0_f64; nat]; ndim];
    // Scratch: the per-direction R0-direction tangent of the current pair/triple.
    let mut j_r0 = vec![0.0_f64; ndim];

    // ---- two-body term ---------------------------------------------------
    {
        let cutoff = d4_opts.cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 Hessian family: pair cutoff must be positive and finite for periodic systems"
                    .to_string(),
            ));
        }
        let sw = if no_cutoff_molecule {
            None
        } else {
            Some(SmoothCutoff::new(cutoff, d4_opts.cutoff_smoothing)?)
        };
        let mut pairs: Vec<(usize, usize, f64, Vec3, f64, f64)> = Vec::new();
        for_each_unique_short_range_pair(system, cutoff, |p| {
            let (s, ds) = sw.map(|c| c.value_derivative(p.r)).unwrap_or((1.0, 0.0));
            if s > 0.0 {
                pairs.push((p.i, p.j, p.r, p.dr, s, ds));
            }
            Ok(())
        })?;

        for &(i, j, r, dr, s, ds_dr) in &pairs {
            let e = c6[i * nat + j];
            let r2r4 = (r4r2[i] * r4r2[j]).sqrt().max(0.5);
            let k8 = 3.0 * r2r4 * r2r4;
            let c8 = k8 * e.c6;
            // g = dR0/da1: the element-pair BJ ratio, free of q and covCN.
            let g = (c8.abs() / e.c6.abs().max(1.0e-16)).sqrt();
            let r0 = a1 * g + a2;
            let r2 = r * r;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let r8 = r4 * r4;
            let d2 = r0 * r0;
            let d4 = d2 * d2;
            let d6 = d4 * d2;
            let d8 = d4 * d4;
            let denom6 = r6 + d6;
            let denom8 = r8 + d8;
            if denom6 <= 0.0 || denom8 <= 0.0 {
                continue;
            }
            let d66 = denom6 * denom6;
            let d88 = denom8 * denom8;
            // dF/dR0 and its R0- and r-derivatives; F is the per-C6 radial factor.
            let f_r0 = 6.0 * (d4 * r0) / d66 + 8.0 * s8 * k8 * (d6 * r0) / d88;
            let f_r0r0 = 30.0 * d4 / d66 - 72.0 * (d8 * d2) / (d66 * denom6)
                + 56.0 * s8 * k8 * d6 / d88
                - 128.0 * s8 * k8 * (d8 * d6) / (d88 * denom8);
            let df_r0_dr = -72.0 * (d4 * r0) * (r4 * r) / (d66 * denom6)
                - 128.0 * s8 * k8 * (d6 * r0) * (r6 * r) / (d88 * denom8);
            // dF/ds8 and its r- / R0-derivatives.
            let f_s8 = -k8 / denom8;
            let df_s8_dr = 8.0 * k8 * (r6 * r) / d88;
            let f_s8r0 = 8.0 * k8 * (d6 * r0) / d88;

            for (b, row) in jt.iter().enumerate() {
                j_r0[b] = row[0] * g + row[1];
            }
            let u = if r > DIST_EPS {
                dr * (1.0 / r)
            } else {
                Vec3::zero()
            };
            let self_image = i == j;
            for b in 0..ndim {
                let p_b = j_r0[b];
                let s8_b = jt[b][2];
                if p_b == 0.0 && s8_b == 0.0 {
                    continue;
                }
                // Contracted first parameter derivative, per unit C6.
                let x_b = f_r0 * p_b + f_s8 * s8_b;
                let dx_b = df_r0_dr * p_b + df_s8_dr * s8_b;
                // Charge fold and covCN chain (E_pair is linear in C6).
                let wgt = s * x_b;
                if self_image {
                    w_atom[b][i] += wgt * (e.dq_i + e.dq_j);
                    cn_weight[b][i] += wgt * (e.dcn_i + e.dcn_j);
                } else {
                    w_atom[b][i] += wgt * e.dq_i;
                    w_atom[b][j] += wgt * e.dq_j;
                    cn_weight[b][i] += wgt * e.dcn_i;
                    cn_weight[b][j] += wgt * e.dcn_j;
                }
                // Distance chain. A periodic self-image translates with its
                // home atom, so it carries no Cartesian force.
                if self_image || r <= DIST_EPS {
                    continue;
                }
                let coeff = e.c6 * (ds_dr * x_b + s * dx_b);
                if coeff == 0.0 {
                    continue;
                }
                mix[(3 * i, b)] -= u.x * coeff;
                mix[(3 * i + 1, b)] -= u.y * coeff;
                mix[(3 * i + 2, b)] -= u.z * coeff;
                mix[(3 * j, b)] += u.x * coeff;
                mix[(3 * j + 1, b)] += u.y * coeff;
                mix[(3 * j + 2, b)] += u.z * coeff;
            }
            // Frozen theta-theta fold. R0 is affine in (a1, a2), so only
            // d2F/dR0^2 and the s8 x R0 cross term survive.
            let base = s * e.c6;
            if base == 0.0 {
                continue;
            }
            for a in 0..ndim {
                let p_a = j_r0[a];
                let s8_a = jt[a][2];
                if p_a == 0.0 && s8_a == 0.0 {
                    continue;
                }
                for b in 0..ndim {
                    let p_b = j_r0[b];
                    let s8_b = jt[b][2];
                    let v = base
                        * (f_r0r0 * p_a * p_b + f_s8r0 * (p_a * s8_b + s8_a * p_b));
                    if v != 0.0 {
                        k_frozen[(a, b)] += v;
                    }
                }
            }
        }
    }

    // ---- three-body (ATM) term -------------------------------------------
    if d4_opts.atm_enabled && s9.abs() > 1.0e-16 {
        let cutoff = d4_opts.atm_cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 Hessian family: ATM cutoff must be positive and finite for periodic systems"
                    .to_string(),
            ));
        }
        let sw = if no_cutoff_molecule {
            None
        } else {
            Some(SmoothCutoff::new(cutoff, d4_opts.atm_smoothing)?)
        };
        let cutoff2 = if no_cutoff_molecule {
            f64::INFINITY
        } else {
            cutoff * cutoff
        };
        let alp3 = d4_opts.atm_damping_exponent / 3.0;
        let weight = 1.0 / 3.0;
        // Undamped and damped BJ radii per atom pair.
        let mut g_pair = vec![0.0_f64; nat * nat];
        let mut b_pair = vec![0.0_f64; nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                let g = (3.0 * r4r2[i] * r4r2[j]).sqrt();
                g_pair[i * nat + j] = g;
                b_pair[i * nat + j] = a1 * g + a2;
            }
        }
        let all_neigh = all_center_neighbors(system, cutoff)?;
        let filtered: Vec<Vec<(CenterNeighbor, (f64, f64))>> = all_neigh
            .iter()
            .map(|list| {
                list.iter()
                    .filter_map(|n| {
                        if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                            return None;
                        }
                        let switch = sw.map(|c| c.value_derivative(n.r)).unwrap_or((1.0, 0.0));
                        if switch.0 <= 0.0 {
                            return None;
                        }
                        Some((*n, switch))
                    })
                    .collect()
            })
            .collect();

        const SLOT_PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for i in 0..nat {
            let neigh_i = &filtered[i];
            for a_idx in 0..neigh_i.len() {
                let (n_j, swij) = neigh_i[a_idx];
                for b_idx in (a_idx + 1)..neigh_i.len() {
                    let (n_k, swik) = neigh_i[b_idx];
                    if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
                        continue;
                    }
                    let vjk = n_k.dr - n_j.dr;
                    let r2jk = vjk.norm2();
                    if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                        continue;
                    }
                    let rjk = r2jk.sqrt();
                    let swjk = sw.map(|c| c.value_derivative(rjk)).unwrap_or((1.0, 0.0));
                    if swjk.0 <= 0.0 {
                        continue;
                    }
                    let (rij, rik) = (n_j.r, n_k.r);
                    let r1 = rij * rik * rjk;
                    let r2prod = n_j.r2 * n_k.r2 * r2jk;
                    let r3 = r2prod * r1;
                    let r5 = r3 * r2prod;
                    if r1 <= DIST_EPS || r3 <= DIST_EPS || r5 <= DIST_EPS {
                        continue;
                    }
                    let smooth = swij.0 * swik.0 * swjk.0;
                    if smooth <= 0.0 {
                        continue;
                    }
                    let (j, k) = (n_j.atom, n_k.atom);
                    let atoms = [i, j, k];
                    let entries = [c6[i * nat + j], c6[i * nat + k], c6[j * nat + k]];
                    let root = (entries[0].c6 * entries[1].c6 * entries[2].c6).abs().sqrt();
                    if root <= 1.0e-30 {
                        continue;
                    }
                    let (bij, bik, bjk) = (
                        b_pair[i * nat + j],
                        b_pair[i * nat + k],
                        b_pair[j * nat + k],
                    );
                    let r0 = bij * bik * bjk;
                    if r0.abs() <= DIST_EPS {
                        continue;
                    }
                    let (gij, gik, gjk) = (
                        g_pair[i * nat + j],
                        g_pair[i * nat + k],
                        g_pair[j * nat + k],
                    );
                    // Damping and its R0 / distance derivatives.
                    let damp = (r0 / r1).powf(alp3);
                    let fdmp = 1.0 / (1.0 + 6.0 * damp);
                    let fdmp2 = fdmp * fdmp;
                    let dfd_dr0 = -6.0 * alp3 * damp * fdmp2 / r0;
                    let d2fd_dr0 = -6.0 * alp3 * (alp3 - 1.0) * damp * fdmp2 / (r0 * r0)
                        + 72.0 * alp3 * alp3 * damp * damp * fdmp2 * fdmp / (r0 * r0);
                    // Angular factor (same algebra as the production walk).
                    let (x, y, zz) = (n_j.r2, n_k.r2, r2jk);
                    let av = x + zz - y;
                    let bv = x - zz + y;
                    let cv = -x + zz + y;
                    let pp = av * bv * cv;
                    let dp_dx = bv * cv + av * cv - av * bv;
                    let dp_dy = -bv * cv + av * cv + av * bv;
                    let dp_dz = bv * cv - av * cv + av * bv;
                    let inv_r1 = 1.0 / r1;
                    let inv_r3 = inv_r1 * inv_r1 * inv_r1;
                    let inv_r5 = inv_r3 * inv_r1 * inv_r1;
                    let angular = 0.375 * pp * inv_r5 + inv_r3;
                    let dangular = |dp_dr: f64, rr: f64| {
                        0.375 * (dp_dr * inv_r5 - 5.0 * pp * inv_r5 / rr) - 3.0 * inv_r3 / rr
                    };
                    let d_ang = [
                        dangular(2.0 * rij * dp_dx, rij),
                        dangular(2.0 * rik * dp_dy, rik),
                        dangular(2.0 * rjk * dp_dz, rjk),
                    ];
                    let d_smooth = [
                        swij.1 * swik.0 * swjk.0,
                        swij.0 * swik.1 * swjk.0,
                        swij.0 * swik.0 * swjk.1,
                    ];
                    let rlen = [rij, rik, rjk];
                    let ang_sm = angular * smooth;
                    // d(fdmp)/dr_m and d(dfdmp/dR0)/dr_m.
                    let mut d_fdmp = [0.0_f64; 3];
                    let mut d_dfd = [0.0_f64; 3];
                    for m in 0..3 {
                        d_fdmp[m] = 6.0 * alp3 * damp * fdmp2 / rlen[m];
                        d_dfd[m] = 6.0 * alp3 * alp3 * damp * fdmp2 / (r0 * rlen[m])
                            * (1.0 - 12.0 * damp * fdmp);
                    }
                    let rw = root * weight;
                    // A1 = E/s9, A2 = d(E/s9)/dR0; both linear in `root`.
                    let a1_val = rw * ang_sm * fdmp;
                    let a2_val = rw * ang_sm * dfd_dr0;
                    let mut d_a1 = [0.0_f64; 3];
                    let mut d_a2 = [0.0_f64; 3];
                    for m in 0..3 {
                        let d_ang_sm = d_ang[m] * smooth + angular * d_smooth[m];
                        d_a1[m] = rw * (d_ang_sm * fdmp + ang_sm * d_fdmp[m]);
                        d_a2[m] = rw * (d_ang_sm * dfd_dr0 + ang_sm * d_dfd[m]);
                    }
                    // R0_ijk parameter derivatives (the product is QUADRATIC in
                    // (a1, a2), so the second derivatives survive here).
                    let dr0_da1 = gij * bik * bjk + bij * gik * bjk + bij * bik * gjk;
                    let dr0_da2 = bik * bjk + bij * bjk + bij * bik;
                    let d2r0_a1a1 = 2.0 * (gij * gik * bjk + gij * bik * gjk + bij * gik * gjk);
                    let d2r0_a1a2 =
                        gij * bik + gij * bjk + bij * gik + gik * bjk + bij * gjk + bik * gjk;
                    let d2r0_a2a2 = 2.0 * (bij + bik + bjk);
                    for (b, row) in jt.iter().enumerate() {
                        j_r0[b] = row[0] * dr0_da1 + row[1] * dr0_da2;
                    }
                    // Reference-interpolation folds L_A (charges) and M_B (covCN).
                    let mut lq = [0.0_f64; 3];
                    let mut mcn = [0.0_f64; 3];
                    for (p, &(sa, sb)) in SLOT_PAIRS.iter().enumerate() {
                        let ent = entries[p];
                        if ent.c6.abs() <= 1.0e-30 {
                            continue;
                        }
                        let inv = 1.0 / ent.c6;
                        lq[sa] += 0.5 * ent.dq_i * inv;
                        lq[sb] += 0.5 * ent.dq_j * inv;
                        mcn[sa] += 0.5 * ent.dcn_i * inv;
                        mcn[sb] += 0.5 * ent.dcn_j * inv;
                    }
                    let uij = n_j.dr * (1.0 / rij);
                    let uik = n_k.dr * (1.0 / rik);
                    let ujk = vjk * (1.0 / rjk);
                    for b in 0..ndim {
                        let p_b = j_r0[b];
                        let s9_b = jt[b][3];
                        if p_b == 0.0 && s9_b == 0.0 {
                            continue;
                        }
                        // Contracted first parameter derivative of this triple.
                        let y_b = s9_b * a1_val + s9 * p_b * a2_val;
                        for sa in 0..3 {
                            w_atom[b][atoms[sa]] += lq[sa] * y_b;
                            cn_weight[b][atoms[sa]] += mcn[sa] * y_b;
                        }
                        let de = [
                            s9_b * d_a1[0] + s9 * p_b * d_a2[0],
                            s9_b * d_a1[1] + s9 * p_b * d_a2[1],
                            s9_b * d_a1[2] + s9 * p_b * d_a2[2],
                        ];
                        let grad = [
                            (uij * -de[0]) + (uik * -de[1]),
                            (uij * de[0]) + (ujk * -de[2]),
                            (uik * de[1]) + (ujk * de[2]),
                        ];
                        for (sc, gv) in grad.iter().enumerate() {
                            let base = 3 * atoms[sc];
                            mix[(base, b)] += gv.x;
                            mix[(base + 1, b)] += gv.y;
                            mix[(base + 2, b)] += gv.z;
                        }
                    }
                    // Frozen theta-theta fold over {a1, a2, s9}. `s8` never
                    // reaches the three-body term and `d2E/ds9^2 = 0`, so the
                    // only entries are the R0-R0 pair and the s9 x R0 cross.
                    let t0 = rw * ang_sm;
                    for a in 0..ndim {
                        let p_a = j_r0[a];
                        let s9_a = jt[a][3];
                        if s9_a == 0.0 && jt[a][0] == 0.0 && jt[a][1] == 0.0 {
                            continue;
                        }
                        for b in 0..ndim {
                            let p_b = j_r0[b];
                            let s9_b = jt[b][3];
                            let q_ab = jt[a][0] * jt[b][0] * d2r0_a1a1
                                + (jt[a][0] * jt[b][1] + jt[a][1] * jt[b][0]) * d2r0_a1a2
                                + jt[a][1] * jt[b][1] * d2r0_a2a2;
                            let v = t0
                                * (s9 * (d2fd_dr0 * p_a * p_b + dfd_dr0 * q_ab)
                                    + dfd_dr0 * (s9_a * p_b + s9_b * p_a));
                            if v != 0.0 {
                                k_frozen[(a, b)] += v;
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- covCN chain of the mixed block ----------------------------------
    if cn_weight
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 0.0))
    {
        for pair in &cn_deriv.pairs {
            if pair.i == pair.j {
                // Self-image covCN terms carry no Cartesian force.
                continue;
            }
            let r = pair.r_ij.norm();
            if r <= DIST_EPS {
                continue;
            }
            let u = pair.r_ij * (pair.dcn_dr / r);
            for b in 0..ndim {
                let w = cn_weight[b][pair.i] + cn_weight[b][pair.j];
                if w == 0.0 {
                    continue;
                }
                mix[(3 * pair.j, b)] += u.x * w;
                mix[(3 * pair.j + 1, b)] += u.y * w;
                mix[(3 * pair.j + 2, b)] += u.z * w;
                mix[(3 * pair.i, b)] -= u.x * w;
                mix[(3 * pair.i + 1, b)] -= u.y * w;
                mix[(3 * pair.i + 2, b)] -= u.z * w;
            }
        }
    }

    // ---- perturbation operators and the overlap-metric mixed term --------
    let basis = &electronic.basis;
    let overlap = &electronic.integrals.overlap;
    let density = &electronic.density;
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut active: Vec<usize> = Vec::new();
    for b in 0..ndim {
        if w_atom[b].iter().any(|v| *v != 0.0) {
            active.push(b);
        }
    }
    for &b in &active {
        let w = &w_atom[b];
        let op = &mut a_ops[b];
        for mu in 0..nao {
            let wm = w[basis.aos[mu].atom_index];
            for nu in 0..nao {
                let s = overlap[(mu, nu)];
                if s == 0.0 {
                    continue;
                }
                op[(mu, nu)] = -0.5 * s * (wm + w[basis.aos[nu].atom_index]);
            }
        }
    }
    // Metric term: `q = q0 - Mulliken(P, S(R))` moves with the geometry even at
    // FROZEN P, so `d2E/dR_a dth|_P` picks up `Tr(P dA^(b)/dR_a)`. Same-atom AO
    // pairs translate rigidly (`dS/dR = 0`) and are skipped.
    if !active.is_empty() {
        for mu in 0..nao {
            let am = basis.aos[mu].atom_index;
            let rmu = system.atoms[am].position;
            for nu in 0..nao {
                let an = basis.aos[nu].atom_index;
                if am == an {
                    continue;
                }
                let p = density[(mu, nu)];
                if p.abs() < 1.0e-18 {
                    continue;
                }
                let rnu = system.atoms[an].position;
                let (_, d_bra, d_ket) = crate::integrals::contracted_pair_with_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    rmu,
                    rnu,
                );
                for &b in &active {
                    let c = -0.5 * p * (w_atom[b][am] + w_atom[b][an]);
                    if c == 0.0 {
                        continue;
                    }
                    let g_bra = d_bra[0] * c;
                    let g_ket = d_ket[0] * c;
                    mix[(3 * am, b)] += g_bra.x;
                    mix[(3 * am + 1, b)] += g_bra.y;
                    mix[(3 * am + 2, b)] += g_bra.z;
                    mix[(3 * an, b)] += g_ket.x;
                    mix[(3 * an + 1, b)] += g_ket.y;
                    mix[(3 * an + 2, b)] += g_ket.z;
                }
            }
        }
    }

    Ok((mix, a_ops, k_frozen, w_atom))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BasisOptions, BasisSet};
    use crate::dispersion::D4SelfConsistent;
    use crate::electronic::{
        integral_matrices_from_image_pairs, mulliken_analysis,
        precompute_ao_image_integral_pairs, run_electronic_core,
    };
    use crate::integrals::IntegralOptions;
    use crate::nn::calculator::{NnCalculator, NnEvaluation};
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
    use crate::nn::rng::Pcg32;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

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

    fn tight_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options
    }

    /// A nonzero-shift calculator over a RESTRICTED head schema (self-contained
    /// duplicate of `hessian_analytic::tests::restricted_calculator_with`).
    ///
    /// `magnitude` scales the randomized FINAL head layer. It has to be large:
    /// the bounded head output is `clamp(1e-4 z, +-1/2)`, so a default O(1)
    /// initialization produces parameter shifts whose Hessian correction blocks
    /// are smaller than the finite-difference noise floor.
    fn restricted_calculator_with(heads: &[&str], magnitude: f64) -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema = LearnSchema::from_head_names(heads.iter().copied()).unwrap();
        let heads_stack = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(2026, 25);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads_stack.init_params(&mut weights, &mut rng).unwrap();
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * magnitude;
            }
        }
        NnCalculator {
            encoder,
            heads: heads_stack,
            schema,
            scales,
            weights,
            base,
            train_elements: None,
        }
    }

    /// Per-direction bounded head-output tangents `d theta / d R_b` (the `J`
    /// columns of the analytic Hessian, before the de-normalization scale).
    fn encoder_tangents(calc: &NnCalculator, eval: &NnEvaluation, nat: usize) -> Vec<HashMap<String, Matrix>> {
        let mut out = Vec::with_capacity(3 * nat);
        for b in 0..3 * nat {
            let mut direction = vec![Vec3::zero(); nat];
            match b % 3 {
                0 => direction[b / 3].x = 1.0,
                1 => direction[b / 3].y = 1.0,
                _ => direction[b / 3].z = 1.0,
            }
            let (radial_dot, sh_dot) = calc.encoder.leaf_tangents(&eval.graph, &direction).unwrap();
            let value_tangents = eval
                .tape
                .forward_tangent(&[
                    (eval.handles.radial_leaf, radial_dot),
                    (eval.handles.sh_leaf, sh_dot),
                ])
                .unwrap();
            let mut col: HashMap<String, Matrix> = HashMap::new();
            for (name, (node, value)) in &eval.head_nodes {
                let t = value_tangents[*node]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
                col.insert(name.clone(), t);
            }
            out.push(col);
        }
        out
    }

    /// The FROZEN-functional D4 parameter partials `dE_D4/d[a1, a2, s8, s9]`:
    /// the production analytic partials evaluated at the Mulliken charges the
    /// FROZEN density `density` produces against the overlap of THIS geometry
    /// and THESE parameters. This is exactly the quantity
    /// `param_grad::analytic_head_gradients` contributes for the four D4
    /// globals, except that the charges follow `S(R)` instead of being pinned
    /// to the reference — which is what "frozen `P`, not frozen `q`" means.
    fn frozen_d4_partials(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        options: &ElectronicOptions,
        density: &Matrix,
    ) -> [f64; 4] {
        let basis = BasisSet::build(system, &model.params, BasisOptions::default()).unwrap();
        let cutoff = if options.integral_cutoff > 0.0 {
            options.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            &basis,
            IntegralOptions {
                cutoff,
                screening_threshold: 0.0,
            },
        )
        .unwrap();
        let ints = integral_matrices_from_image_pairs(basis.len(), &pairs);
        let mull = mulliken_analysis(&basis, &ints.overlap, density).unwrap();
        let mut d4_opts = default_d4_options_from_system(system);
        d4_opts.enabled = true;
        d4_opts.atm_enabled = options.enable_d4_atm;
        d4_opts.native_reference_enabled = true;
        D4SelfConsistent::new(d4_opts)
            .global_parameter_partials(system, &model.params, &mull.atomic_charges)
            .unwrap()
    }

    fn dot4(p: &[f64; 4], j: &[f64; 4]) -> f64 {
        p[0] * j[0] + p[1] * j[1] + p[2] * j[2] + p[3] * j[3]
    }

    /// Fourth-order central difference of `f` at step `h`.
    fn five_point<F: FnMut(f64) -> f64>(mut f: F, h: f64) -> f64 {
        let p2 = f(2.0 * h);
        let p1 = f(h);
        let m1 = f(-h);
        let m2 = f(-2.0 * h);
        (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h)
    }

    fn max_abs(m: &Matrix) -> f64 {
        m.as_slice().iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// Every block of [`d4_family_blocks`] against a targeted finite difference
    /// of the exact quantity it claims to be. This is a stronger gate than the
    /// end-to-end Hessian comparison: each block is isolated, so a
    /// cancellation between two wrong blocks cannot hide.
    #[test]
    fn d4_family_blocks_match_targeted_finite_differences() {
        let calc = restricted_calculator_with(&D4_HEADS, 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback, "fallback evaluation proves nothing");
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "D4-family shifts too small to test: {delta:.3e}"
        );
        assert!(
            options.enable_d4 && options.enable_d4_atm,
            "this test must exercise BOTH the two-body and the ATM branch"
        );

        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let tangents = encoder_tangents(&calc, &eval, nat);
        // Physical parameter tangents, mirroring the production contraction.
        let mut jt = vec![[0.0_f64; 4]; ndim];
        for (b, row) in jt.iter_mut().enumerate() {
            for (slot, head) in D4_HEADS.iter().enumerate() {
                row[slot] = tangents[b][*head][(0, 0)] * calc.scales[*head];
            }
        }
        let tangent_mag = jt
            .iter()
            .flat_map(|r| r.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!("largest physical D4 parameter tangent |J| = {tangent_mag:.6e}");
        assert!(
            tangent_mag > 1.0e-6,
            "encoder tangents are (near) zero — saturated heads would make every \
             block trivially correct: {tangent_mag:.3e}"
        );

        let (mix, a_ops, k_frozen, _) =
            d4_family_blocks(&system, &eval.overlaid_model, &eval.electronic, &options, &tangents, &calc.scales)
                .unwrap();

        let density = eval.electronic.density.clone();
        let model = eval.overlaid_model.clone();

        // ---- mix: d/dR_a [dE_frozen/dth] . J_b ---------------------------
        let mut mix_ref = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            let column = |delta: f64| -> [f64; 4] {
                let mut moved = system.clone();
                let p = &mut moved.atoms[a / 3].position;
                match a % 3 {
                    0 => p.x += delta,
                    1 => p.y += delta,
                    _ => p.z += delta,
                }
                frozen_d4_partials(&moved, &model, &options, &density)
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (
                column(2.0 * h),
                column(h),
                column(-h),
                column(-2.0 * h),
            );
            for b in 0..ndim {
                let f = |v: &[f64; 4]| dot4(v, &jt[b]);
                mix_ref[(a, b)] =
                    (-f(&p2) + 8.0 * f(&p1) - 8.0 * f(&m1) + f(&m2)) / (12.0 * h);
            }
        }
        let mut mix_res = 0.0_f64;
        let mut mix_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (mix[(a, b)] - mix_ref[(a, b)]).abs();
                if d > mix_res {
                    mix_res = d;
                    mix_at = (a, b);
                }
            }
        }
        let mix_mag = max_abs(&mix);
        println!(
            "D4 mix block: |mix|_max {mix_mag:.6e}, max residual vs 5-point FD \
             {mix_res:.3e} at {mix_at:?} (relative {:.3e})",
            mix_res / mix_mag.max(f64::MIN_POSITIVE)
        );

        // ---- k_frozen: J_a^T (d2E/dth dth') J_b --------------------------
        let numbers: Vec<u8> = system.atoms.iter().map(|at| at.z).collect();
        let mut k_ref = Matrix::zeros(ndim, ndim);
        for b in 0..ndim {
            let along = |eps: f64| -> [f64; 4] {
                let mut outputs = eval.head_outputs.clone();
                for head in D4_HEADS.iter() {
                    let step = eps * tangents[b][*head][(0, 0)];
                    outputs.get_mut(*head).unwrap().as_mut_slice()[0] += step;
                }
                let mut probed = model.clone();
                probed.params = build_overlaid_parameters(
                    &calc.base,
                    &numbers,
                    &calc.schema,
                    &outputs,
                    &calc.scales,
                )
                .unwrap();
                frozen_d4_partials(&system, &probed, &options, &density)
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (along(2.0 * h), along(h), along(-h), along(-2.0 * h));
            for a in 0..ndim {
                let f = |v: &[f64; 4]| dot4(v, &jt[a]);
                k_ref[(a, b)] = (-f(&p2) + 8.0 * f(&p1) - 8.0 * f(&m1) + f(&m2)) / (12.0 * h);
            }
        }
        let mut k_res = 0.0_f64;
        let mut k_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (k_frozen[(a, b)] - k_ref[(a, b)]).abs();
                if d > k_res {
                    k_res = d;
                    k_at = (a, b);
                }
            }
        }
        let k_mag = max_abs(&k_frozen);
        println!(
            "D4 k_frozen block: |k|_max {k_mag:.6e}, max residual vs 5-point FD \
             {k_res:.3e} at {k_at:?} (relative {:.3e})",
            k_res / k_mag.max(f64::MIN_POSITIVE)
        );

        // ---- a_ops: Tr(dP . A^(b)) against a density-direction FD --------
        // An explicit small SYMMETRIC density perturbation; the operator claims
        // `d/dlambda [sum_th J_b,th dE/dth](P + lambda dP) = Tr(dP . A^(b))`.
        let nao = eval.electronic.basis.len();
        let mut dp = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..=mu {
                let v = (0.7 + 2.3 * mu as f64 + 1.1 * nu as f64).sin()
                    + (0.3 + 1.9 * (mu + nu) as f64).cos();
                dp[(mu, nu)] = v;
                dp[(nu, mu)] = v;
            }
        }
        let mut a_res = 0.0_f64;
        let mut a_mag = 0.0_f64;
        let mut a_worst = 0usize;
        for b in 0..ndim {
            let analytic: f64 = a_ops[b]
                .as_slice()
                .iter()
                .zip(dp.as_slice())
                .map(|(x, y)| x * y)
                .sum();
            let reference = five_point(
                |lambda| {
                    let mut probed = density.clone();
                    for (t, s) in probed.as_mut_slice().iter_mut().zip(dp.as_slice()) {
                        *t += lambda * s;
                    }
                    dot4(
                        &frozen_d4_partials(&system, &model, &options, &probed),
                        &jt[b],
                    )
                },
                1.0e-3,
            );
            let d = (analytic - reference).abs();
            if d > a_res {
                a_res = d;
                a_worst = b;
            }
            a_mag = a_mag.max(analytic.abs());
        }
        let a_block_mag = a_ops.iter().fold(0.0_f64, |acc, m| acc.max(max_abs(m)));
        println!(
            "D4 a_ops block: |A|_max {a_block_mag:.6e}, |Tr(dP.A)|_max {a_mag:.6e}, \
             max residual {a_res:.3e} at direction {a_worst} (relative {:.3e})",
            a_res / a_mag.max(f64::MIN_POSITIVE)
        );

        // ---- sensitivity guards ------------------------------------------
        // A block that is itself at the FD noise floor proves nothing, so the
        // magnitudes have to dominate the residuals by many orders.
        assert!(
            mix_mag > 1.0e-9 && k_mag > 1.0e-9 && a_block_mag > 1.0e-9,
            "D4 blocks are too small for this test to be meaningful: \
             mix {mix_mag:.3e}, k_frozen {k_mag:.3e}, a_ops {a_block_mag:.3e}"
        );
        assert!(
            mix_res < 1.0e-8 * mix_mag,
            "D4 mix block off its finite difference by {mix_res:.3e} \
             ({:.2e} of the block magnitude {mix_mag:.3e}) at {mix_at:?}",
            mix_res / mix_mag
        );
        assert!(
            k_res < 1.0e-8 * k_mag,
            "D4 k_frozen block off its finite difference by {k_res:.3e} \
             ({:.2e} of the block magnitude {k_mag:.3e}) at {k_at:?}",
            k_res / k_mag
        );
        assert!(
            a_res < 1.0e-8 * a_mag,
            "D4 a_ops block off its finite difference by {a_res:.3e} \
             ({:.2e} of the contracted magnitude {a_mag:.3e}) at direction {a_worst}",
            a_res / a_mag
        );
    }

    /// With D4 disabled every block must be exactly zero (and the walk must not
    /// be entered at all).
    #[test]
    fn d4_family_blocks_are_zero_without_d4() {
        let calc = restricted_calculator_with(&D4_HEADS, 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let mut options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let tangents = encoder_tangents(&calc, &eval, system.atoms.len());
        options.enable_d4 = false;
        let (mix, a_ops, k, w_atom) = d4_family_blocks(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
        )
        .unwrap();
        assert_eq!(max_abs(&mix), 0.0);
        assert_eq!(max_abs(&k), 0.0);
        assert!(a_ops.iter().all(|m| max_abs(m) == 0.0));
        assert!(w_atom.iter().all(|row| row.iter().all(|v| *v == 0.0)));
    }
}
