// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytic DFT-D4 dispersion Hessian (pair + ATM) and the forward-mode
//! second-derivative primitives (`Jet2`, `Local2`) the chain rules are built on.

use crate::cutoff::{all_center_neighbors, SmoothCutoff};
use crate::d4_reference;
use crate::data_tables::covalent_radius_d3_bohr;
use crate::dispersion::D4Options;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::pairlist::unique_short_range_pairs;
use crate::system::PeriodicSystem;
use std::{f64::consts::PI, thread};

use super::{add_central_pair_block, d4_atm_hessian_cutoff, DIST_EPS};

const DEXP_KA: f64 = 10.0;
const DEXP_KB: f64 = 20.0;
const DEXP_R_SHIFT_BOHR: f64 = 2.0;

pub fn d4_hessian_analytic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    d4: D4Options,
) -> Result<(f64, Matrix)> {
    let _profile = crate::profile::scope("hessian.d4.total");
    if !d4.enabled || system.atoms.is_empty() {
        return Ok((
            0.0,
            Matrix::zeros(3 * system.atoms.len(), 3 * system.atoms.len()),
        ));
    }
    if charges.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} D4 charges for {} atoms",
            charges.len(),
            system.atoms.len()
        )));
    }
    let ndim = 3 * system.atoms.len();
    let coords = jet_positions(system);
    let cn = {
        let _profile = crate::profile::scope("hessian.d4.cn_jets");
        d4_coordination_jets(system, &coords, d4)?
    };
    let mut energy = 0.0_f64;
    let mut hessian = Matrix::zeros(ndim, ndim);
    {
        let _profile = crate::profile::scope("hessian.d4.pair");
        add_d4_pair_energy_chain(
            system,
            model,
            charges,
            d4,
            &cn,
            &mut energy,
            hessian.as_mut_slice(),
        )?;
    }
    if d4.atm_enabled {
        let _profile = crate::profile::scope("hessian.d4.atm");
        add_d4_atm_energy_chain(
            system,
            model,
            charges,
            d4,
            &cn,
            &mut energy,
            hessian.as_mut_slice(),
        )?;
    }
    Ok((energy, hessian))
}

fn add_d4_pair_energy_chain(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    d4: D4Options,
    cn: &[Jet2],
    energy: &mut f64,
    hessian: &mut [f64],
) -> Result<()> {
    let cutoff = d4.cutoff;
    let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
    if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "D4 analytic Hessian pair cutoff must be positive and finite for periodic systems"
                .to_string(),
        ));
    }
    let smoothing = d4.cutoff_smoothing.max(0.0);
    let sw = if no_cutoff_molecule || smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut hmat = Matrix::from_vec(ndim, ndim, hessian.to_vec())?;
    let mut cn_first = vec![0.0_f64; nat];
    let mut cn_second = vec![0.0_f64; nat * nat];
    for pair in unique_short_range_pairs(system, cutoff)? {
        let local = d4_pair_local_energy_derivatives(
            model,
            system.atoms[pair.i].z,
            system.atoms[pair.j].z,
            charges[pair.i],
            charges[pair.j],
            pair.r,
            cn[pair.i].value,
            cn[pair.j].value,
            sw,
        )?;
        if local.value.abs() <= 1.0e-30
            && local.grad.iter().all(|v| v.abs() <= 1.0e-30)
            && local.hess.iter().flatten().all(|v| v.abs() <= 1.0e-30)
        {
            continue;
        }
        *energy += local.value;
        let dist_grad = distance_gradient_entries(pair.i, pair.j, pair.dr, pair.r);
        let d1 = local.grad[0];
        let d2 = local.hess[0][0];
        if pair.i != pair.j {
            add_central_pair_block(&mut hmat, pair.i, pair.j, pair.dr, pair.r, d1, d2);
        }
        if local.hess[0][1].abs() > 1.0e-30 {
            add_sparse_dense_outer(&mut hmat, &dist_grad, &cn[pair.i].grad, local.hess[0][1]);
        }
        if local.hess[1][0].abs() > 1.0e-30 {
            add_dense_sparse_outer(&mut hmat, &cn[pair.i].grad, &dist_grad, local.hess[1][0]);
        }
        if local.hess[0][2].abs() > 1.0e-30 {
            add_sparse_dense_outer(&mut hmat, &dist_grad, &cn[pair.j].grad, local.hess[0][2]);
        }
        if local.hess[2][0].abs() > 1.0e-30 {
            add_dense_sparse_outer(&mut hmat, &cn[pair.j].grad, &dist_grad, local.hess[2][0]);
        }
        cn_first[pair.i] += local.grad[1];
        cn_first[pair.j] += local.grad[2];
        cn_second[pair.i * nat + pair.i] += local.hess[1][1];
        cn_second[pair.i * nat + pair.j] += local.hess[1][2];
        cn_second[pair.j * nat + pair.i] += local.hess[2][1];
        cn_second[pair.j * nat + pair.j] += local.hess[2][2];
    }
    for atom in 0..nat {
        let scale = cn_first[atom];
        if scale.abs() > 1.0e-30 {
            add_scaled_hessian_slice(&mut hmat, &cn[atom].hess, scale)?;
        }
    }
    for a in 0..nat {
        for b in 0..nat {
            let scale = cn_second[a * nat + b];
            if scale.abs() > 1.0e-30 {
                add_dense_outer(&mut hmat, &cn[a].grad, &cn[b].grad, scale);
            }
        }
    }
    hessian.copy_from_slice(hmat.as_slice());
    Ok(())
}

fn d4_pair_local_energy_derivatives(
    model: &Gfn2PbcModel,
    zi: u8,
    zj: u8,
    qi: f64,
    qj: f64,
    r0_value: f64,
    cni0: f64,
    cnj0: f64,
    sw: Option<SmoothCutoff>,
) -> Result<Local2<3>> {
    let r = Local2::<3>::variable(r0_value, 0);
    let cni = Local2::<3>::variable(cni0, 1);
    let cnj = Local2::<3>::variable(cnj0, 2);
    let switch = if let Some(s) = sw {
        let value = smooth_switch_local(s, r0_value, &r);
        if value.value <= 0.0 {
            return Ok(Local2::<3>::constant(0.0));
        }
        Some(value)
    } else {
        None
    };
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let s8 = model.params.required_global("s8")?;
    let c6_deriv = d4_reference::d4_c6_with_cn_derivatives2(zi, zj, qi, qj, cni0, cnj0)?;
    let c6 = d4_c6_local_from_derivatives(&cni, &cnj, &c6_deriv);
    let r4r2_i = d4_reference::d4_r4r2_atom(zi)?;
    let r4r2_j = d4_reference::d4_r4r2_atom(zj)?;
    let r2r4 = (r4r2_i * r4r2_j).sqrt().max(0.5);
    let c8_scale = 3.0 * r2r4 * r2r4;
    let r0 = a1 * c8_scale.sqrt() + a2;
    let r2 = r.mul(&r);
    let r4 = r2.mul(&r2);
    let r6 = r4.mul(&r2);
    let r8 = r4.mul(&r4);
    let denom6 = r6.add_const(r0.powi(6));
    let denom8 = r8.add_const(r0.powi(8));
    let factor = denom6
        .recip()
        .scale(-1.0)
        .add(&denom8.recip().scale(-s8 * c8_scale));
    let mut contrib = c6.mul(&factor);
    if let Some(switch) = switch {
        contrib = switch.mul(&contrib);
    }
    Ok(contrib)
}

fn add_d4_atm_energy_chain(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    d4: D4Options,
    cn: &[Jet2],
    energy: &mut f64,
    hessian: &mut [f64],
) -> Result<()> {
    let s9 = model.params.required_global("s9")?;
    if s9.abs() <= 1.0e-16 {
        return Ok(());
    }
    let cutoff = d4_atm_hessian_cutoff(d4.atm_cutoff);
    let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
    if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "D4 analytic Hessian ATM cutoff must be positive and finite for periodic systems"
                .to_string(),
        ));
    }
    let smoothing = d4.atm_smoothing.max(0.0);
    let sw = if no_cutoff_molecule || smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let cutoff2 = if no_cutoff_molecule {
        f64::INFINITY
    } else {
        cutoff * cutoff
    };
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let alp3 = d4.atm_damping_exponent / 3.0;
    let all_neigh = all_center_neighbors(system, cutoff)?;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if hessian.len() != ndim * ndim {
        return Err(Gfn2Error::InvalidInput(
            "D4 ATM Hessian storage dimension mismatch".to_string(),
        ));
    }
    let mut r0_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            let ri = d4_reference::d4_r4r2_atom(system.atoms[i].z)?;
            let rj = d4_reference::d4_r4r2_atom(system.atoms[j].z)?;
            r0_pair[i * nat + j] = a1 * (3.0 * ri * rj).sqrt() + a2;
        }
    }
    let mut hmat = Matrix::from_vec(ndim, ndim, hessian.to_vec())?;
    let mut cn_first = vec![0.0_f64; nat];
    let mut cn_second = vec![0.0_f64; nat * nat];
    let mut cn_cross = vec![0.0_f64; ndim * nat];
    let mut cn_cross_t = vec![0.0_f64; nat * ndim];
    let c6_cache = precompute_d4_c6_cn_derivatives(system, charges, cn)?;
    let c6_root_cache = precompute_d4_atm_c6_root_derivatives(nat, &c6_cache, cn);
    let ctx = D4AtmHessianContext {
        s9,
        alp3,
        cutoff2,
        sw,
        nat,
        ndim,
        all_neigh: &all_neigh,
        r0_pair: &r0_pair,
        c6_root_cache: &c6_root_cache,
    };
    let workers = d4_atm_hessian_worker_count(d4.atm_workers, nat);
    crate::profile::event("hessian.d4.atm_hessian_workers", workers);
    let mut chunks: Vec<Result<D4AtmHessianChunk>> = Vec::new();
    if workers <= 1 {
        chunks.push(d4_atm_hessian_center_range(&ctx, 0, nat));
    } else {
        let chunk_size = (nat + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_index_chunks`); ranges
        // come back in order, so the merge below is unchanged.
        let ctx_ref = &ctx;
        chunks = crate::defaults::map_index_chunks(nat, chunk_size, |start, end| {
            d4_atm_hessian_center_range(ctx_ref, start, end)
        });
    }
    for chunk in chunks {
        let chunk = chunk?;
        *energy += chunk.energy;
        for (dst, src) in hmat.as_mut_slice().iter_mut().zip(chunk.hessian.iter()) {
            *dst += *src;
        }
        for (dst, src) in cn_first.iter_mut().zip(chunk.cn_first.iter()) {
            *dst += *src;
        }
        for (dst, src) in cn_second.iter_mut().zip(chunk.cn_second.iter()) {
            *dst += *src;
        }
        for (dst, src) in cn_cross.iter_mut().zip(chunk.cn_cross.iter()) {
            *dst += *src;
        }
        for (dst, src) in cn_cross_t.iter_mut().zip(chunk.cn_cross_t.iter()) {
            *dst += *src;
        }
    }
    for atom in 0..nat {
        let scale = cn_first[atom];
        if scale.abs() > 1.0e-30 {
            add_scaled_hessian_slice(&mut hmat, &cn[atom].hess, scale)?;
        }
    }
    for a in 0..nat {
        for b in 0..nat {
            let scale = cn_second[a * nat + b];
            if scale.abs() > 1.0e-30 {
                add_dense_outer(&mut hmat, &cn[a].grad, &cn[b].grad, scale);
            }
        }
    }
    add_cn_cross_outer_terms(&mut hmat, &cn_cross, &cn_cross_t, cn, nat, ndim);
    hessian.copy_from_slice(hmat.as_slice());
    Ok(())
}

struct D4AtmHessianContext<'a> {
    s9: f64,
    alp3: f64,
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    nat: usize,
    ndim: usize,
    all_neigh: &'a [Vec<crate::cutoff::CenterNeighbor>],
    r0_pair: &'a [f64],
    c6_root_cache: &'a [Local2<3>],
}

struct D4AtmHessianChunk {
    energy: f64,
    hessian: Vec<f64>,
    cn_first: Vec<f64>,
    cn_second: Vec<f64>,
    cn_cross: Vec<f64>,
    cn_cross_t: Vec<f64>,
}

fn d4_atm_hessian_center_range(
    ctx: &D4AtmHessianContext<'_>,
    start: usize,
    end: usize,
) -> Result<D4AtmHessianChunk> {
    let mut energy = 0.0;
    let mut hmat = Matrix::zeros(ctx.ndim, ctx.ndim);
    let mut cn_first = vec![0.0_f64; ctx.nat];
    let mut cn_second = vec![0.0_f64; ctx.nat * ctx.nat];
    let mut cn_cross = vec![0.0_f64; ctx.ndim * ctx.nat];
    let mut cn_cross_t = vec![0.0_f64; ctx.nat * ctx.ndim];
    for i in start..end {
        let mut neigh = Vec::new();
        for n in &ctx.all_neigh[i] {
            if n.r2 > ctx.cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            let swij = ctx.sw.map(|s| s.value(n.r)).unwrap_or(1.0);
            if swij <= 0.0 {
                continue;
            }
            neigh.push(*n);
        }
        for a_idx in 0..neigh.len() {
            let n_j = neigh[a_idx];
            for n_k in neigh.iter().skip(a_idx + 1) {
                if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
                    continue;
                }
                let vjk_base = n_k.dr - n_j.dr;
                let r2jk = vjk_base.norm2();
                if r2jk > ctx.cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let rjk_base = r2jk.sqrt();
                let swjk_base = ctx.sw.map(|s| s.value(rjk_base)).unwrap_or(1.0);
                if swjk_base <= 0.0 {
                    continue;
                }
                let root_index = (i * ctx.nat + n_j.atom) * ctx.nat + n_k.atom;
                let local = d4_atm_local_energy_derivatives(
                    ctx.s9,
                    ctx.alp3,
                    ctx.r0_pair[i * ctx.nat + n_j.atom],
                    ctx.r0_pair[i * ctx.nat + n_k.atom],
                    ctx.r0_pair[n_j.atom * ctx.nat + n_k.atom],
                    n_j.r,
                    n_k.r,
                    rjk_base,
                    ctx.sw,
                    &ctx.c6_root_cache[root_index],
                );
                if local.value.abs() <= 1.0e-30
                    && local.grad.iter().all(|v| v.abs() <= 1.0e-30)
                    && local.hess.iter().flatten().all(|v| v.abs() <= 1.0e-30)
                {
                    continue;
                }
                energy += local.value;
                add_d4_atm_distance_chain_terms(
                    &mut hmat,
                    &local,
                    [
                        ChainVar::Distance {
                            i,
                            j: n_j.atom,
                            dr: n_j.dr,
                            r: n_j.r,
                        },
                        ChainVar::Distance {
                            i,
                            j: n_k.atom,
                            dr: n_k.dr,
                            r: n_k.r,
                        },
                        ChainVar::Distance {
                            i: n_j.atom,
                            j: n_k.atom,
                            dr: vjk_base,
                            r: rjk_base,
                        },
                        ChainVar::Coordination { atom: i },
                        ChainVar::Coordination { atom: n_j.atom },
                        ChainVar::Coordination { atom: n_k.atom },
                    ],
                    &mut cn_cross,
                    &mut cn_cross_t,
                    ctx.nat,
                    ctx.ndim,
                );
                let cn_atoms = [i, n_j.atom, n_k.atom];
                for a in 0..3 {
                    cn_first[cn_atoms[a]] += local.grad[3 + a];
                    for b in 0..3 {
                        cn_second[cn_atoms[a] * ctx.nat + cn_atoms[b]] += local.hess[3 + a][3 + b];
                    }
                }
            }
        }
    }
    Ok(D4AtmHessianChunk {
        energy,
        hessian: hmat.as_slice().to_vec(),
        cn_first,
        cn_second,
        cn_cross,
        cn_cross_t,
    })
}

fn d4_atm_hessian_worker_count(requested: usize, ncenters: usize) -> usize {
    if ncenters < 2 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    let workers = if requested > 0 {
        requested
    } else {
        static PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *PARALLELISM.get_or_init(|| {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(32)
        })
    };
    workers.max(1).min(ncenters)
}

fn precompute_d4_c6_cn_derivatives(
    system: &PeriodicSystem,
    charges: &[f64],
    cn: &[Jet2],
) -> Result<Vec<d4_reference::D4C6CnDerivatives>> {
    let nat = system.atoms.len();
    let mut out = Vec::with_capacity(nat * nat);
    for i in 0..nat {
        for j in 0..nat {
            out.push(d4_reference::d4_c6_with_cn_derivatives2(
                system.atoms[i].z,
                system.atoms[j].z,
                charges[i],
                charges[j],
                cn[i].value,
                cn[j].value,
            )?);
        }
    }
    Ok(out)
}

fn precompute_d4_atm_c6_root_derivatives(
    nat: usize,
    c6_cache: &[d4_reference::D4C6CnDerivatives],
    cn: &[Jet2],
) -> Vec<Local2<3>> {
    let mut out = Vec::with_capacity(nat * nat * nat);
    for i in 0..nat {
        for j in 0..nat {
            for k in 0..nat {
                out.push(d4_atm_c6_root_derivatives(
                    &c6_cache[i * nat + j],
                    &c6_cache[i * nat + k],
                    &c6_cache[j * nat + k],
                    cn[i].value,
                    cn[j].value,
                    cn[k].value,
                ));
            }
        }
    }
    out
}

fn d4_atm_local_energy_derivatives(
    s9: f64,
    alp3: f64,
    r0ij: f64,
    r0ik: f64,
    r0jk: f64,
    rij0: f64,
    rik0: f64,
    rjk0: f64,
    sw: Option<SmoothCutoff>,
    root: &Local2<3>,
) -> Local2<6> {
    let distance =
        d4_atm_distance_factor_derivatives(s9, alp3, r0ij, r0ik, r0jk, rij0, rik0, rjk0, sw);
    if root.value <= 1.0e-30 {
        return Local2::<6>::constant(0.0);
    }
    combine_d4_atm_distance_cn_factors(&distance, root)
}

// pub(crate) for the module split
pub(crate) fn d4_atm_distance_factor_derivatives(
    s9: f64,
    alp3: f64,
    r0ij: f64,
    r0ik: f64,
    r0jk: f64,
    rij0: f64,
    rik0: f64,
    rjk0: f64,
    sw: Option<SmoothCutoff>,
) -> Local2<3> {
    let rij = Local2::<3>::variable(rij0, 0);
    let rik = Local2::<3>::variable(rik0, 1);
    let rjk = Local2::<3>::variable(rjk0, 2);
    let smooth = sw.map(|s| {
        smooth_switch_local(s, rij0, &rij)
            .mul(&smooth_switch_local(s, rik0, &rik))
            .mul(&smooth_switch_local(s, rjk0, &rjk))
    });
    let r1 = rij.mul(&rik).mul(&rjk);
    let x = rij.mul(&rij);
    let y = rik.mul(&rik);
    let z = rjk.mul(&rjk);
    let a = x.add(&z).sub(&y);
    let b = x.sub(&z).add(&y);
    let c = x.scale(-1.0).add(&z).add(&y);
    let p = a.mul(&b).mul(&c);
    let inv_r1 = r1.recip();
    let inv_r3 = inv_r1.powf(3.0);
    let inv_r5 = inv_r1.powf(5.0);
    let angular = p.mul(&inv_r5).scale(0.375).add(&inv_r3);
    let damp_pow = Local2::<3>::constant(r0ij * r0ik * r0jk)
        .mul(&inv_r1)
        .powf(alp3);
    let fdmp = damp_pow.scale(6.0).add_const(1.0).recip();
    let mut contrib = angular.mul(&fdmp).scale(s9 / 3.0);
    if let Some(smooth) = smooth {
        contrib = contrib.mul(&smooth);
    }
    contrib
}

fn d4_atm_c6_root_derivatives(
    c6ij_deriv: &d4_reference::D4C6CnDerivatives,
    c6ik_deriv: &d4_reference::D4C6CnDerivatives,
    c6jk_deriv: &d4_reference::D4C6CnDerivatives,
    cni0: f64,
    cnj0: f64,
    cnk0: f64,
) -> Local2<3> {
    let cni = Local2::<3>::variable(cni0, 0);
    let cnj = Local2::<3>::variable(cnj0, 1);
    let cnk = Local2::<3>::variable(cnk0, 2);
    let c6ij = d4_c6_local_from_derivatives(&cni, &cnj, c6ij_deriv);
    let c6ik = d4_c6_local_from_derivatives(&cni, &cnk, c6ik_deriv);
    let c6jk = d4_c6_local_from_derivatives(&cnj, &cnk, c6jk_deriv);
    c6ij.mul(&c6ik).mul(&c6jk).sqrt()
}

fn combine_d4_atm_distance_cn_factors(distance: &Local2<3>, root: &Local2<3>) -> Local2<6> {
    let mut out = Local2::<6>::constant(distance.value * root.value);
    for p in 0..3 {
        out.grad[p] = root.value * distance.grad[p];
        out.grad[3 + p] = distance.value * root.grad[p];
    }
    for p in 0..3 {
        for q in 0..3 {
            out.hess[p][q] = root.value * distance.hess[p][q];
            out.hess[3 + p][3 + q] = distance.value * root.hess[p][q];
            let cross = distance.grad[p] * root.grad[q];
            out.hess[p][3 + q] = cross;
            out.hess[3 + q][p] = cross;
        }
    }
    out
}

#[derive(Clone, Copy)]
enum ChainVar {
    Distance {
        i: usize,
        j: usize,
        dr: Vec3,
        r: f64,
    },
    Coordination {
        atom: usize,
    },
}

#[derive(Clone, Copy)]
struct SparseGrad {
    entries: [(usize, f64); 6],
    len: usize,
}

impl SparseGrad {
    fn new() -> Self {
        Self {
            entries: [(0, 0.0); 6],
            len: 0,
        }
    }

    fn push_or_accumulate(&mut self, idx: usize, value: f64) {
        for entry in &mut self.entries[..self.len] {
            if entry.0 == idx {
                entry.1 += value;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = (idx, value);
            self.len += 1;
        }
    }

    fn retain_nonzero(&mut self) {
        let mut out = 0;
        for idx in 0..self.len {
            let entry = self.entries[idx];
            if entry.1.abs() > 1.0e-30 {
                self.entries[out] = entry;
                out += 1;
            }
        }
        self.len = out;
    }

    fn iter(&self) -> impl Iterator<Item = &(usize, f64)> {
        self.entries[..self.len].iter()
    }
}

fn distance_gradient_entries(i: usize, j: usize, dr: Vec3, r: f64) -> SparseGrad {
    let mut out = SparseGrad::new();
    if r <= DIST_EPS {
        return out;
    }
    let u = dr * (1.0 / r);
    let v = u.to_array();
    for a in 0..3 {
        out.push_or_accumulate(3 * i + a, -v[a]);
        out.push_or_accumulate(3 * j + a, v[a]);
    }
    out.retain_nonzero();
    out
}

/// Fold the distance-block chain terms of one ATM triple into the Hessian.
///
/// `vars` carries the FIXED layout the single caller builds: slots `0..3` are
/// the three `ChainVar::Distance` pair separations of the triple and slots
/// `3..6` are the three `ChainVar::Coordination` variables of its atoms. The
/// `expect`s below name that invariant rather than silently dropping a term if
/// the layout is ever changed at the call site.
fn add_d4_atm_distance_chain_terms(
    hessian: &mut Matrix,
    local: &Local2<6>,
    vars: [ChainVar; 6],
    cn_cross: &mut [f64],
    cn_cross_t: &mut [f64],
    nat: usize,
    ndim: usize,
) {
    let mut distance_grads = [SparseGrad::new(); 3];
    for p in 0..3 {
        if let ChainVar::Distance { i, j, dr, r } = vars[p] {
            distance_grads[p] = distance_gradient_entries(i, j, dr, r);
        }
    }

    for (p, var) in vars.iter().take(3).enumerate() {
        let scale = local.grad[p];
        if scale.abs() <= 1.0e-30 {
            continue;
        }
        match *var {
            ChainVar::Distance { i, j, dr, r } => {
                if i != j {
                    add_central_pair_block(hessian, i, j, dr, r, scale, 0.0);
                }
            }
            ChainVar::Coordination { .. } => {
                unreachable!("ATM chain slots 0..3 are the triple's pair distances")
            }
        }
    }

    for p in 0..3 {
        for q in 0..3 {
            let scale = local.hess[p][q];
            if scale.abs() <= 1.0e-30 {
                continue;
            }
            add_sparse_outer(hessian, &distance_grads[p], &distance_grads[q], scale);
        }
    }

    for p in 0..3 {
        for q in 3..6 {
            let ChainVar::Coordination { atom } = vars[q] else {
                unreachable!("ATM chain slots 3..6 are the triple's coordination numbers")
            };
            let scale_pq = local.hess[p][q];
            if scale_pq.abs() > 1.0e-30 {
                for &(row, gr) in distance_grads[p].iter() {
                    cn_cross[row * nat + atom] += scale_pq * gr;
                }
            }
            let scale_qp = local.hess[q][p];
            if scale_qp.abs() > 1.0e-30 {
                for &(col, gc) in distance_grads[p].iter() {
                    cn_cross_t[atom * ndim + col] += scale_qp * gc;
                }
            }
        }
    }
}

fn add_cn_cross_outer_terms(
    hessian: &mut Matrix,
    cn_cross: &[f64],
    cn_cross_t: &[f64],
    cn: &[Jet2],
    nat: usize,
    ndim: usize,
) {
    for row in 0..ndim {
        for atom in 0..nat {
            let scale = cn_cross[row * nat + atom];
            if scale.abs() <= 1.0e-30 {
                continue;
            }
            for (col, &gc) in cn[atom].grad.iter().enumerate() {
                if gc.abs() > 1.0e-30 {
                    hessian[(row, col)] += scale * gc;
                }
            }
        }
    }
    for atom in 0..nat {
        for col in 0..ndim {
            let scale = cn_cross_t[atom * ndim + col];
            if scale.abs() <= 1.0e-30 {
                continue;
            }
            for (row, &gr) in cn[atom].grad.iter().enumerate() {
                if gr.abs() > 1.0e-30 {
                    hessian[(row, col)] += gr * scale;
                }
            }
        }
    }
}

fn add_sparse_outer(hessian: &mut Matrix, rows: &SparseGrad, cols: &SparseGrad, scale: f64) {
    for &(row, gr) in rows.iter() {
        let row_scale = scale * gr;
        for &(col, gc) in cols.iter() {
            hessian[(row, col)] += row_scale * gc;
        }
    }
}

fn add_sparse_dense_outer(hessian: &mut Matrix, rows: &SparseGrad, cols: &[f64], scale: f64) {
    for &(row, gr) in rows.iter() {
        let row_scale = scale * gr;
        if row_scale.abs() <= 1.0e-30 {
            continue;
        }
        for (col, &gc) in cols.iter().enumerate() {
            if gc.abs() > 1.0e-30 {
                hessian[(row, col)] += row_scale * gc;
            }
        }
    }
}

fn add_dense_sparse_outer(hessian: &mut Matrix, rows: &[f64], cols: &SparseGrad, scale: f64) {
    for (row, &gr) in rows.iter().enumerate() {
        let row_scale = scale * gr;
        if row_scale.abs() <= 1.0e-30 {
            continue;
        }
        for &(col, gc) in cols.iter() {
            hessian[(row, col)] += row_scale * gc;
        }
    }
}

fn add_dense_outer(hessian: &mut Matrix, rows: &[f64], cols: &[f64], scale: f64) {
    for (row, &gr) in rows.iter().enumerate() {
        let row_scale = scale * gr;
        if row_scale.abs() <= 1.0e-30 {
            continue;
        }
        for (col, &gc) in cols.iter().enumerate() {
            if gc.abs() > 1.0e-30 {
                hessian[(row, col)] += row_scale * gc;
            }
        }
    }
}

// pub(crate) for the module split
pub(crate) fn add_scaled_hessian_slice(
    hessian: &mut Matrix,
    src: &[f64],
    scale: f64,
) -> Result<()> {
    if src.len() != hessian.rows() * hessian.cols() {
        return Err(Gfn2Error::InvalidInput(
            "scaled Hessian slice dimension mismatch".to_string(),
        ));
    }
    for (dst, &s) in hessian.as_mut_slice().iter_mut().zip(src.iter()) {
        *dst += scale * s;
    }
    Ok(())
}

fn displacement_component_gradient_entries(i: usize, j: usize, axis: usize) -> SparseGrad {
    let mut out = SparseGrad::new();
    out.push_or_accumulate(3 * i + axis, 1.0);
    out.push_or_accumulate(3 * j + axis, -1.0);
    out.retain_nonzero();
    out
}

fn displacement_gradient_entries(i: usize, j: usize) -> [SparseGrad; 3] {
    [
        displacement_component_gradient_entries(i, j, 0),
        displacement_component_gradient_entries(i, j, 1),
        displacement_component_gradient_entries(i, j, 2),
    ]
}

// pub(crate) for the module split
pub(crate) fn add_aes_displacement_local_chain_terms(
    hessian: &mut Matrix,
    local: &Local2<3>,
    i: usize,
    j: usize,
) {
    let grads = displacement_gradient_entries(i, j);
    for p in 0..3 {
        for q in 0..3 {
            let scale = local.hess[p][q];
            if scale.abs() > 1.0e-30 {
                add_sparse_outer(hessian, &grads[p], &grads[q], scale);
            }
        }
    }
}

// pub(crate) for the module split
pub(crate) fn add_aes_damping_local_chain_terms(
    hessian: &mut Matrix,
    local: &Local2<5>,
    i: usize,
    j: usize,
    radius_i: &Jet2,
    radius_j: &Jet2,
) -> Result<()> {
    let grads = displacement_gradient_entries(i, j);
    if local.grad[3].abs() > 1.0e-30 {
        add_scaled_hessian_slice(hessian, &radius_i.hess, local.grad[3])?;
    }
    if local.grad[4].abs() > 1.0e-30 {
        add_scaled_hessian_slice(hessian, &radius_j.hess, local.grad[4])?;
    }
    for p in 0..5 {
        for q in 0..5 {
            let scale = local.hess[p][q];
            if scale.abs() <= 1.0e-30 {
                continue;
            }
            match (p < 3, q < 3) {
                (true, true) => add_sparse_outer(hessian, &grads[p], &grads[q], scale),
                (true, false) => {
                    let radius_grad = if q == 3 {
                        &radius_i.grad
                    } else {
                        &radius_j.grad
                    };
                    add_sparse_dense_outer(hessian, &grads[p], radius_grad, scale);
                }
                (false, true) => {
                    let radius_grad = if p == 3 {
                        &radius_i.grad
                    } else {
                        &radius_j.grad
                    };
                    add_dense_sparse_outer(hessian, radius_grad, &grads[q], scale);
                }
                (false, false) => {
                    let row_grad = if p == 3 {
                        &radius_i.grad
                    } else {
                        &radius_j.grad
                    };
                    let col_grad = if q == 3 {
                        &radius_i.grad
                    } else {
                        &radius_j.grad
                    };
                    add_dense_outer(hessian, row_grad, col_grad, scale);
                }
            }
        }
    }
    Ok(())
}

/// DFT-D4 covalent CN with full second derivatives (Jet2). Uses the error-function
/// counting + EN weighting (the CN the D4 reference C6 are keyed to), NOT the GFN2
/// H0 `dexp` CN used by `coordination_jets`. Mixing the two makes the analytic D4
/// Hessian inconsistent with the production (covCN) D4 energy.
fn d4_coordination_jets(
    system: &PeriodicSystem,
    coords: &[[Jet2; 3]],
    d4: D4Options,
) -> Result<Vec<Jet2>> {
    let _profile = crate::profile::scope("hessian.d4_coordination_jets");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cutoff = d4.cn_cutoff;
    let smooth_width = d4.cn_smoothing.max(0.0);
    let effective_cutoff = if system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite()) {
        cutoff
    } else {
        cutoff.max(1.0)
    };
    let no_cutoff_molecule =
        system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite());
    let sw = if no_cutoff_molecule || smooth_width <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(effective_cutoff, smooth_width.max(0.0))?)
    };
    let mut cn = (0..nat)
        .map(|_| Jet2::constant(0.0, ndim))
        .collect::<Vec<_>>();
    let radii = system
        .atoms
        .iter()
        .map(|atom| covalent_radius_d3_bohr(atom.z))
        .collect::<Result<Vec<_>>>()?;
    let en = system
        .atoms
        .iter()
        .map(|atom| crate::data_tables::pauling_en(atom.z))
        .collect::<Result<Vec<_>>>()?;
    for pair in unique_short_range_pairs(system, effective_cutoff)? {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS {
            continue;
        }
        let ef = crate::coordination::d4_covcn_en_factor(en[pair.i], en[pair.j]);
        let r = jet_distance(coords, pair.i, pair.j, pair.translation);
        let raw = d4_covcn_count_jet(&r, rc, ef);
        let value = if let Some(s) = sw {
            let switch = smooth_switch_jet(s, pair.r, &r);
            if switch.value <= 0.0 {
                continue;
            }
            switch.mul(&raw)
        } else {
            raw
        };
        if pair.i == pair.j {
            cn[pair.i] = cn[pair.i].add(&value.scale(2.0));
        } else {
            cn[pair.i] = cn[pair.i].add(&value);
            cn[pair.j] = cn[pair.j].add(&value);
        }
    }
    Ok(cn)
}

/// Jet2 (value/grad/Hessian) of the DFT-D4 erf counting function times its
/// geometry-independent EN factor: `ef * 0.5 (1 + erf(-kcn (r - rc)/rc^norm_exp))`.
fn d4_covcn_count_jet(r: &Jet2, rc: f64, en_factor: f64) -> Jet2 {
    let kcn = crate::coordination::D4_COVCN_KCN;
    let rcn = rc.powf(crate::coordination::D4_COVCN_NORM_EXP);
    let sqrtpi = std::f64::consts::PI.sqrt();
    r.unary(
        |v| {
            let arg = kcn * (v - rc) / rcn;
            en_factor * 0.5 * (1.0 + crate::math::erf(-arg))
        },
        |v| {
            let arg = kcn * (v - rc) / rcn;
            en_factor * (-(kcn / (sqrtpi * rcn)) * (-arg * arg).exp())
        },
        |v| {
            let arg = kcn * (v - rc) / rcn;
            en_factor * (2.0 * kcn * kcn * arg / (sqrtpi * rcn * rcn) * (-arg * arg).exp())
        },
    )
}

/// GFN2 `dexp` coordination number with full second derivatives (Jet2) - the
/// CN the H0 diagonal and the AES damping radii are built from, NOT the D4
/// covCN of [`d4_coordination_jets`].
///
/// Takes `params` because the counting radius is LEARNABLE (`atom.rcov`): it
/// must come from `Gfn2Parameters::cn_radius_for_atom`, which returns the
/// frozen table when no overlay is present. Reading
/// `data_tables::covalent_radius_d3_bohr` here instead made the analytic
/// Hessian's H0-CN and AES blocks silently ignore a radius overlay that every
/// energy, gradient and potential path honours.
// pub(crate) for the module split
pub(crate) fn coordination_jets(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
    coords: &[[Jet2; 3]],
    cutoff: f64,
    smooth_width: f64,
    steepness: f64,
) -> Result<Vec<Jet2>> {
    let _profile = crate::profile::scope("hessian.coordination_jets");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if steepness <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "coordination steepness must be positive".to_string(),
        ));
    }
    let effective_cutoff = if system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite()) {
        cutoff
    } else {
        cutoff.max(1.0)
    };
    let no_cutoff_molecule =
        system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite());
    let sw = if no_cutoff_molecule || smooth_width <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(effective_cutoff, smooth_width.max(0.0))?)
    };
    let mut cn = (0..nat)
        .map(|_| Jet2::constant(0.0, ndim))
        .collect::<Vec<_>>();
    let radii = crate::coordination::cn_radii_for_system(params, system)?;
    for pair in unique_short_range_pairs(system, effective_cutoff)? {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS {
            continue;
        }
        let r = jet_distance(coords, pair.i, pair.j, pair.translation);
        let raw = dexp_count_jet(&r, rc);
        let value = if let Some(s) = sw {
            let switch = smooth_switch_jet(s, pair.r, &r);
            if switch.value <= 0.0 {
                continue;
            }
            switch.mul(&raw)
        } else {
            raw
        };
        if pair.i == pair.j {
            cn[pair.i] = cn[pair.i].add(&value.scale(2.0));
        } else {
            cn[pair.i] = cn[pair.i].add(&value);
            cn[pair.j] = cn[pair.j].add(&value);
        }
    }
    Ok(cn)
}

fn dexp_count_jet(r: &Jet2, rc: f64) -> Jet2 {
    exp_count_jet(r, DEXP_KA, rc).mul(&exp_count_jet(r, DEXP_KB, rc + DEXP_R_SHIFT_BOHR))
}

fn d4_c6_local_from_derivatives<const N: usize>(
    cni: &Local2<N>,
    cnj: &Local2<N>,
    d: &d4_reference::D4C6CnDerivatives,
) -> Local2<N> {
    Local2::lift2(
        cni,
        cnj,
        d.c6,
        d.dc6_dcni,
        d.dc6_dcnj,
        d.d2c6_dcni2,
        d.d2c6_dcni_dcnj,
        d.d2c6_dcnj2,
    )
}

// pub(crate) for the module split
pub(crate) fn jet_positions(system: &PeriodicSystem) -> Vec<[Jet2; 3]> {
    let ndim = 3 * system.atoms.len();
    system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            [
                Jet2::variable(atom.position.x, 3 * i, ndim),
                Jet2::variable(atom.position.y, 3 * i + 1, ndim),
                Jet2::variable(atom.position.z, 3 * i + 2, ndim),
            ]
        })
        .collect()
}

fn jet_distance(coords: &[[Jet2; 3]], i: usize, j: usize, translation: Vec3) -> Jet2 {
    jet_neighbor_distance(coords, i, Vec3::zero(), j, translation)
}

fn jet_neighbor_distance(
    coords: &[[Jet2; 3]],
    i: usize,
    trans_i: Vec3,
    j: usize,
    trans_j: Vec3,
) -> Jet2 {
    let dx = coords[j][0]
        .add_const(trans_j.x)
        .sub(&coords[i][0].add_const(trans_i.x));
    let dy = coords[j][1]
        .add_const(trans_j.y)
        .sub(&coords[i][1].add_const(trans_i.y));
    let dz = coords[j][2]
        .add_const(trans_j.z)
        .sub(&coords[i][2].add_const(trans_i.z));
    dx.mul(&dx).add(&dy.mul(&dy)).add(&dz.mul(&dz)).sqrt()
}

fn exp_count_jet(r: &Jet2, k: f64, r0: f64) -> Jet2 {
    r.unary(
        |v| {
            let arg = (-k * (r0 / v - 1.0)).clamp(-80.0, 80.0);
            1.0 / (1.0 + arg.exp())
        },
        |v| {
            let raw_arg = -k * (r0 / v - 1.0);
            if !(-80.0..=80.0).contains(&raw_arg) {
                0.0
            } else {
                let expterm = raw_arg.exp();
                -k * r0 * expterm / (v * v * (1.0 + expterm) * (1.0 + expterm))
            }
        },
        |v| {
            let raw_arg = -k * (r0 / v - 1.0);
            if !(-80.0..=80.0).contains(&raw_arg) {
                0.0
            } else {
                let expterm = raw_arg.exp();
                let denom = 1.0 + expterm;
                let kr0 = k * r0;
                2.0 * kr0 * expterm / (v * v * v * denom * denom)
                    - kr0 * kr0 * expterm * (1.0 - expterm)
                        / (v * v * v * v * denom * denom * denom)
            }
        },
    )
}

fn smooth_switch_jet(sw: SmoothCutoff, base_r: f64, r: &Jet2) -> Jet2 {
    if base_r >= sw.cutoff {
        return Jet2::constant(0.0, r.n);
    }
    if sw.width <= 0.0 || base_r <= sw.cutoff - sw.width {
        return Jet2::constant(1.0, r.n);
    }
    let t = r.add_const(-(sw.cutoff - sw.width)).scale(1.0 / sw.width);
    let t2 = t.mul(&t);
    let t3 = t2.mul(&t);
    let t4 = t2.mul(&t2);
    let t5 = t4.mul(&t);
    let t6 = t3.mul(&t3);
    let t7 = t6.mul(&t);
    Jet2::constant(1.0, r.n)
        .sub(&t4.scale(35.0))
        .add(&t5.scale(84.0))
        .sub(&t6.scale(70.0))
        .add(&t7.scale(20.0))
}

// pub(crate) for the module split
pub(crate) fn smooth_switch_local<const N: usize>(
    sw: SmoothCutoff,
    base_r: f64,
    r: &Local2<N>,
) -> Local2<N> {
    if base_r >= sw.cutoff {
        return Local2::constant(0.0);
    }
    if sw.width <= 0.0 || base_r <= sw.cutoff - sw.width {
        return Local2::constant(1.0);
    }
    let t = r.add_const(-(sw.cutoff - sw.width)).scale(1.0 / sw.width);
    let t2 = t.mul(&t);
    let t3 = t2.mul(&t);
    let t4 = t2.mul(&t2);
    let t5 = t4.mul(&t);
    let t6 = t3.mul(&t3);
    let t7 = t6.mul(&t);
    Local2::constant(1.0)
        .sub(&t4.scale(35.0))
        .add(&t5.scale(84.0))
        .sub(&t6.scale(70.0))
        .add(&t7.scale(20.0))
}

// pub(crate) for the module split
#[derive(Clone, Copy, Debug)]
pub(crate) struct Local2<const N: usize> {
    pub(crate) value: f64,
    pub(crate) grad: [f64; N],
    pub(crate) hess: [[f64; N]; N],
}

impl<const N: usize> Local2<N> {
    pub(crate) fn constant(value: f64) -> Self {
        Self {
            value,
            grad: [0.0; N],
            hess: [[0.0; N]; N],
        }
    }

    pub(crate) fn variable(value: f64, index: usize) -> Self {
        let mut out = Self::constant(value);
        if index < N {
            out.grad[index] = 1.0;
        }
        out
    }

    pub(crate) fn lift2(
        x: &Self,
        y: &Self,
        value: f64,
        fx: f64,
        fy: f64,
        fxx: f64,
        fxy: f64,
        fyy: f64,
    ) -> Self {
        let mut out = Self::constant(value);
        for i in 0..N {
            out.grad[i] = fx * x.grad[i] + fy * y.grad[i];
            for j in 0..N {
                out.hess[i][j] = fx * x.hess[i][j]
                    + fy * y.hess[i][j]
                    + fxx * x.grad[i] * x.grad[j]
                    + fxy * (x.grad[i] * y.grad[j] + y.grad[i] * x.grad[j])
                    + fyy * y.grad[i] * y.grad[j];
            }
        }
        out
    }

    pub(crate) fn unary<F, G, H>(&self, f: F, fp: G, fpp: H) -> Self
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
        H: Fn(f64) -> f64,
    {
        let value = f(self.value);
        let first = fp(self.value);
        let second = fpp(self.value);
        let mut out = Self::constant(value);
        for i in 0..N {
            out.grad[i] = first * self.grad[i];
            for j in 0..N {
                out.hess[i][j] = first * self.hess[i][j] + second * self.grad[i] * self.grad[j];
            }
        }
        out
    }

    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value + rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] + rhs.grad[i];
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] + rhs.hess[i][j];
            }
        }
        out
    }

    pub(crate) fn add_const(&self, rhs: f64) -> Self {
        let mut out = *self;
        out.value += rhs;
        out
    }

    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value - rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] - rhs.grad[i];
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] - rhs.hess[i][j];
            }
        }
        out
    }

    pub(crate) fn scale(&self, rhs: f64) -> Self {
        let mut out = Self::constant(self.value * rhs);
        for i in 0..N {
            out.grad[i] = self.grad[i] * rhs;
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] * rhs;
            }
        }
        out
    }

    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value * rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] * rhs.value + self.value * rhs.grad[i];
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] * rhs.value
                    + self.value * rhs.hess[i][j]
                    + self.grad[i] * rhs.grad[j]
                    + rhs.grad[i] * self.grad[j];
            }
        }
        out
    }

    pub(crate) fn recip(&self) -> Self {
        self.unary(|x| 1.0 / x, |x| -1.0 / (x * x), |x| 2.0 / (x * x * x))
    }

    pub(crate) fn powf(&self, p: f64) -> Self {
        self.unary(
            |x| x.powf(p),
            |x| p * x.powf(p - 1.0),
            |x| p * (p - 1.0) * x.powf(p - 2.0),
        )
    }

    pub(crate) fn exp(&self) -> Self {
        self.unary(|x| x.exp(), |x| x.exp(), |x| x.exp())
    }

    pub(crate) fn erfc_scaled(&self, alpha: f64) -> Self {
        if alpha == 0.0 {
            return Self::constant(1.0);
        }
        self.unary(
            |x| crate::math::erfc(alpha * x),
            |x| {
                let ax = alpha * x;
                -2.0 * alpha / PI.sqrt() * (-(ax * ax)).exp()
            },
            |x| {
                let ax = alpha * x;
                4.0 * alpha.powi(3) * x / PI.sqrt() * (-(ax * ax)).exp()
            },
        )
    }

    pub(crate) fn sqrt(&self) -> Self {
        self.powf(0.5)
    }
}

// pub(crate) for the module split
#[derive(Clone, Debug)]
pub(crate) struct Jet2 {
    pub(crate) value: f64,
    pub(crate) grad: Vec<f64>,
    pub(crate) hess: Vec<f64>,
    pub(crate) n: usize,
}

impl Jet2 {
    pub(crate) fn constant(value: f64, n: usize) -> Self {
        Self {
            value,
            grad: vec![0.0; n],
            hess: vec![0.0; n * n],
            n,
        }
    }

    pub(crate) fn variable(value: f64, index: usize, n: usize) -> Self {
        let mut out = Self::constant(value, n);
        out.grad[index] = 1.0;
        out
    }

    pub(crate) fn lift2(
        x: &Self,
        y: &Self,
        value: f64,
        fx: f64,
        fy: f64,
        fxx: f64,
        fxy: f64,
        fyy: f64,
    ) -> Self {
        let mut out = Self::constant(value, x.n);
        for i in 0..x.n {
            out.grad[i] = fx * x.grad[i] + fy * y.grad[i];
            for j in 0..x.n {
                out.hess[i * x.n + j] = fx * x.hess[i * x.n + j]
                    + fy * y.hess[i * x.n + j]
                    + fxx * x.grad[i] * x.grad[j]
                    + fxy * (x.grad[i] * y.grad[j] + y.grad[i] * x.grad[j])
                    + fyy * y.grad[i] * y.grad[j];
            }
        }
        out
    }

    pub(crate) fn unary<F, G, H>(&self, f: F, fp: G, fpp: H) -> Self
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
        H: Fn(f64) -> f64,
    {
        let value = f(self.value);
        let first = fp(self.value);
        let second = fpp(self.value);
        let mut out = Self::constant(value, self.n);
        for i in 0..self.n {
            out.grad[i] = first * self.grad[i];
            for j in 0..self.n {
                out.hess[i * self.n + j] =
                    first * self.hess[i * self.n + j] + second * self.grad[i] * self.grad[j];
            }
        }
        out
    }

    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value + rhs.value, self.n);
        for i in 0..self.n {
            out.grad[i] = self.grad[i] + rhs.grad[i];
        }
        for i in 0..self.hess.len() {
            out.hess[i] = self.hess[i] + rhs.hess[i];
        }
        out
    }

    pub(crate) fn add_const(&self, rhs: f64) -> Self {
        let mut out = self.clone();
        out.value += rhs;
        out
    }

    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value - rhs.value, self.n);
        for i in 0..self.n {
            out.grad[i] = self.grad[i] - rhs.grad[i];
        }
        for i in 0..self.hess.len() {
            out.hess[i] = self.hess[i] - rhs.hess[i];
        }
        out
    }

    pub(crate) fn scale(&self, rhs: f64) -> Self {
        let mut out = Self::constant(self.value * rhs, self.n);
        for i in 0..self.n {
            out.grad[i] = self.grad[i] * rhs;
        }
        for i in 0..self.hess.len() {
            out.hess[i] = self.hess[i] * rhs;
        }
        out
    }

    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value * rhs.value, self.n);
        for i in 0..self.n {
            out.grad[i] = self.grad[i] * rhs.value + self.value * rhs.grad[i];
            for j in 0..self.n {
                out.hess[i * self.n + j] = self.hess[i * self.n + j] * rhs.value
                    + self.value * rhs.hess[i * self.n + j]
                    + self.grad[i] * rhs.grad[j]
                    + rhs.grad[i] * self.grad[j];
            }
        }
        out
    }

    pub(crate) fn recip(&self) -> Self {
        self.unary(|x| 1.0 / x, |x| -1.0 / (x * x), |x| 2.0 / (x * x * x))
    }

    pub(crate) fn powf(&self, p: f64) -> Self {
        self.unary(
            |x| x.powf(p),
            |x| p * x.powf(p - 1.0),
            |x| p * (p - 1.0) * x.powf(p - 2.0),
        )
    }

    pub(crate) fn exp(&self) -> Self {
        self.unary(|x| x.exp(), |x| x.exp(), |x| x.exp())
    }

    pub(crate) fn sqrt(&self) -> Self {
        self.powf(0.5)
    }
}
