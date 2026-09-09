// SPDX-License-Identifier: GPL-3.0-or-later
//! The fixed-density ("skeleton") force constants at wavevector `q`: the
//! second derivative of the energy at frozen density, energy-weighted density,
//! shell charges and shell potential, Fourier transformed with `e^{iq.L}`.
//!
//! # One rule for every block
//!
//! Every term of the fixed-density energy is a function of a finite cluster of
//! SITES `(atom, cell)`. Translation invariance lets every cluster be placed
//! with one chosen site in the home cell, and then the force constants at `q`
//! are the cluster's Hessian scattered with the RELATIVE phase
//!
//! ```text
//! C(q)_{atom(X), atom(Y)} += d^2 E_cluster / d r_X d r_Y  *  e^{iq.(cell_Y - cell_X)}
//! ```
//!
//! for every ordered pair of cluster sites `(X, Y)`. For a pair term that is
//! am1-rs's "four cases": the two diagonal blocks unphased, the cross blocks
//! with `e^{+-iq.T}`; a self-image pair, which cancels to nothing at `q = 0`,
//! contributes `2 h (1 - cos q.T)` away from it. For the coordination-number
//! chain the cluster is a task pair plus a CN neighbour, and the same rule
//! applies with three sites.
//!
//! # The three blocks
//!
//! * repulsion - the phased twin of [`crate::hessian::repulsion_hessian`];
//! * the fixed-charge shell IES - the phased twin of
//!   [`crate::hessian::shell_resolved_ies_hessian`], written with the kernel
//!   Hessians of [`super::kernel`] as `delta_ab sum_c q q H_0 - q q H_q`;
//! * the fixed-density AO block - the phased twin of
//!   `hessian_pulay::direct_pulay_hessian_kpoints`, task for task, with the
//!   CN chain re-derived per site.
//!
//! Each twin is pinned against its `q = 0` original and against the folded
//! supercell block in `q_tests`.

use std::collections::HashMap;

use crate::basis::BasisSet;
use crate::electronic::{h0_scaling, slater_exponent_scale, ElectronicResult, KPointGradientBands};
use crate::error::{Gfn2Error, Result};
use crate::hessian::{h0_prefactor_second, shell_poly_factor_second};
use crate::integrals::{
    contracted_pair_bound, contracted_pair_with_derivatives,
    contracted_pair_with_second_derivatives, IntegralOptions,
};
use crate::kpoints::KPoint;
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::pairlist::for_each_unique_short_range_pair;
use crate::system::PeriodicSystem;

use super::cn::CnGeometry;
use super::complex::{C64, CMat};
use super::kernel::{q_phase, IesKernelAtQ};
use super::perturbation::{cn_hdiag_derivative, derivative_tasks};

const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
enum Center {
    Bra,
    Ket,
}

fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn first(d_bra: Vec3, d_ket: Vec3, center: Center, axis: usize) -> f64 {
    match center {
        Center::Bra => component(d_bra, axis),
        Center::Ket => component(d_ket, axis),
    }
}

fn second(
    h_bra_bra: &[[f64; 3]; 3],
    h_bra_ket: &[[f64; 3]; 3],
    h_ket_ket: &[[f64; 3]; 3],
    row_center: Center,
    col_center: Center,
    row_axis: usize,
    col_axis: usize,
) -> f64 {
    match (row_center, col_center) {
        (Center::Bra, Center::Bra) => h_bra_bra[row_axis][col_axis],
        (Center::Bra, Center::Ket) => h_bra_ket[row_axis][col_axis],
        (Center::Ket, Center::Bra) => h_bra_ket[col_axis][row_axis],
        (Center::Ket, Center::Ket) => h_ket_ket[row_axis][col_axis],
    }
}

/// `d2 e e^T + (d1 / r)(I - e e^T)` for a radial pair function.
fn radial_pair_block(dr: Vec3, r: f64, d1: f64, d2: f64) -> [[f64; 3]; 3] {
    let e = [dr.x / r, dr.y / r, dr.z / r];
    let tangential = d1 / r;
    let mut block = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            block[a][b] = d2 * e[a] * e[b] + tangential * (delta - e[a] * e[b]);
        }
    }
    block
}

/// `C[(3i+a, 3j+b)] += phase * block[a][b]`.
fn add_block(c: &mut CMat, i: usize, j: usize, block: &[[f64; 3]; 3], phase: C64) {
    for a in 0..3 {
        for b in 0..3 {
            c.add_at(3 * i + a, 3 * j + b, phase.scale(block[a][b]));
        }
    }
}

/// The four cases of a pair term between site `i` (home cell) and site `j`
/// (cell `T`, phase `e^{iq.T}` given): `(i,i) += B`, `(j,j) += B`,
/// `(i,j) -= B e^{iq.T}`, `(j,i) -= B e^{-iq.T}`. With `i = j` the four
/// collapse to `B (2 - 2 cos q.T)` on their own.
fn add_pair_blocks(c: &mut CMat, i: usize, j: usize, block: &[[f64; 3]; 3], phase: C64) {
    let one = C64::real(1.0);
    add_block(c, i, i, block, one);
    add_block(c, j, j, block, one);
    add_block(c, i, j, block, phase.scale(-1.0));
    add_block(c, j, i, block, phase.conj().scale(-1.0));
}

fn repulsion_pair_derivatives(
    model: &Gfn2PbcModel,
    ia: usize,
    za: u8,
    ib: usize,
    zb: u8,
    r: f64,
) -> Result<(f64, f64, f64)> {
    if r <= DIST_EPS {
        return Err(Gfn2Error::InvalidInput(
            "repulsion force constants requested for coincident atoms".to_string(),
        ));
    }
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
    let log_d1 = -alpha * kexp * r.powf(kexp - 1.0) - 1.0 / r;
    let log_d2 = -alpha * kexp * (kexp - 1.0) * r.powf(kexp - 2.0) + 1.0 / (r * r);
    let d1 = value * log_d1;
    let d2 = value * (log_d1 * log_d1 + log_d2);
    Ok((value, d1, d2))
}

/// The repulsion force constants at `q`.
pub(crate) fn repulsion_at_q(system: &PeriodicSystem, model: &Gfn2PbcModel, q: KPoint) -> Result<CMat> {
    let ndim = 3 * system.atoms.len();
    let mut c = CMat::zeros(ndim, ndim);
    for_each_unique_short_range_pair(system, model.cutoffs.repulsion, |pair| {
        let za = system.atoms[pair.i].z;
        let zb = system.atoms[pair.j].z;
        let (_, d1, d2) = repulsion_pair_derivatives(model, pair.i, za, pair.j, zb, pair.r)?;
        let block = radial_pair_block(pair.dr, pair.r, d1, d2);
        add_pair_blocks(
            &mut c,
            pair.i,
            pair.j,
            &block,
            C64::from_angle(q_phase(q, pair.offset)),
        );
        Ok(())
    })?;
    Ok(c)
}

/// The fixed-charge shell IES force constants at `q`:
/// `C_ab = delta_ab sum_{s in a} sum_t q_s q_t H_0[s,t] - sum_{s in a, t in b} q_s q_t H_q[s,t]`.
pub(crate) fn shell_ies_at_q(
    basis: &BasisSet,
    shell_charges: &[f64],
    kernel: &IesKernelAtQ,
    nat: usize,
) -> Result<CMat> {
    let nshell = basis.shells.len();
    if shell_charges.len() != nshell || kernel.nshell != nshell {
        return Err(Gfn2Error::InvalidInput(
            "DFPT shell IES force constants: shell count mismatch".to_string(),
        ));
    }
    let ndim = 3 * nat;
    let mut c = CMat::zeros(ndim, ndim);
    for (s, shell_s) in basis.shells.iter().enumerate() {
        let a = shell_s.atom_index;
        for (t, shell_t) in basis.shells.iter().enumerate() {
            let b = shell_t.atom_index;
            let w = shell_charges[s] * shell_charges[t];
            if w.abs() <= 1.0e-30 {
                continue;
            }
            let idx = kernel.at(s, t);
            for i in 0..3 {
                for j in 0..3 {
                    c.add_at(3 * a + i, 3 * a + j, C64::real(w * kernel.hess_0[idx][i][j]));
                    c.add_at(3 * a + i, 3 * b + j, kernel.hess_q[idx][i][j].scale(-w));
                }
            }
        }
    }
    Ok(c)
}

/// The fixed-density AO force constants at `q`: `Tr[P F^{xy}] - Tr[W S^{xy}]`
/// with the frozen scalar shift and the coordination-number chain, task for
/// task the phased twin of `direct_pulay_hessian_kpoints`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fixed_density_at_q(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    mesh: &KPointGradientBands,
    cn: &CnGeometry,
    q: KPoint,
    ao_scalar_potential: &[f64],
    integral: IntegralOptions,
) -> Result<CMat> {
    let basis = &electronic.basis;
    let params = &model.params;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if ao_scalar_potential.len() != basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "DFPT fixed-density block: AO scalar potential length mismatch".to_string(),
        ));
    }
    let mut c = CMat::zeros(ndim, ndim);
    let tasks = derivative_tasks(system, basis, integral.cutoff)?;
    let screening = integral.screening_threshold.max(0.0);
    let cutoff2 = integral.cutoff * integral.cutoff;
    // Coordination-number chain accumulators: the coefficient of each atom's
    // CN Hessian, and per centre atom the `d b / d r_X` sums keyed by the
    // task site `X` relative to the centre's cell.
    let mut cn_hess_scale = vec![0.0_f64; nat];
    let mut dsite: Vec<HashMap<(usize, [i32; 3]), [f64; 3]>> = vec![HashMap::new(); nat];
    let mut push_site = |centre: usize, atom: usize, cell: [i32; 3], value: Vec3| {
        if value.norm2() <= 0.0 {
            return;
        }
        let entry = dsite[centre].entry((atom, cell)).or_insert([0.0; 3]);
        let v = value.to_array();
        for axis in 0..3 {
            entry[axis] += v[axis];
        }
    };
    for task in &tasks {
        let ao_mu = &basis.aos[task.mu];
        let ao_nu = &basis.aos[task.nu];
        let a = ao_mu.atom_index;
        let b = ao_nu.atom_index;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position + task.translation;
        if (rnu - rmu).norm2() > cutoff2 {
            continue;
        }
        let contraction = mesh.pair_contraction(task.mu, task.nu, task.offset);
        let p = contraction.density;
        let w = contraction.energy_weighted;
        let phase = C64::from_angle(q_phase(q, task.offset));
        let diagonal_self = task.mu == task.nu && task.offset.is_origin();

        // ---- the AO second-derivative block ----
        if p.abs().max(w.abs()) >= 1.0e-18
            && !(screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening)
        {
            let pair = contracted_pair_with_second_derivatives(ao_mu, ao_nu, rmu, rnu);
            if pair.moments.iter().map(|x| x.abs()).fold(0.0, f64::max) >= 1.0e-18 {
                let h0 = h0_prefactor_second(
                    params,
                    system,
                    basis,
                    task.mu,
                    task.nu,
                    task.offset,
                    &electronic.coordination_numbers,
                )?;
                let h_overlap_coeff = if diagonal_self { 0.0 } else { h0.value };
                let scalar_shift =
                    0.5 * (ao_scalar_potential[task.mu] + ao_scalar_potential[task.nu]);
                let overlap_coeff = p * (h_overlap_coeff - scalar_shift) - w;
                for row_center in [Center::Bra, Center::Ket] {
                    for col_center in [Center::Bra, Center::Ket] {
                        let row_atom = match row_center {
                            Center::Bra => a,
                            Center::Ket => b,
                        };
                        let col_atom = match col_center {
                            Center::Bra => a,
                            Center::Ket => b,
                        };
                        // Relative cell of the column site to the row site.
                        let block_phase = match (row_center, col_center) {
                            (Center::Bra, Center::Ket) => phase,
                            (Center::Ket, Center::Bra) => phase.conj(),
                            _ => C64::real(1.0),
                        };
                        for row_axis in 0..3 {
                            for col_axis in 0..3 {
                                let d2s = second(
                                    &pair.h_bra_bra[0],
                                    &pair.h_bra_ket[0],
                                    &pair.h_ket_ket[0],
                                    row_center,
                                    col_center,
                                    row_axis,
                                    col_axis,
                                );
                                let ds_row = first(pair.d_bra[0], pair.d_ket[0], row_center, row_axis);
                                let ds_col = first(pair.d_bra[0], pair.d_ket[0], col_center, col_axis);
                                let dh_row = first(h0.d_bra, h0.d_ket, row_center, row_axis);
                                let dh_col = first(h0.d_bra, h0.d_ket, col_center, col_axis);
                                let d2h = second(
                                    &h0.h_bra_bra,
                                    &h0.h_bra_ket,
                                    &h0.h_ket_ket,
                                    row_center,
                                    col_center,
                                    row_axis,
                                    col_axis,
                                );
                                let value = overlap_coeff * d2s
                                    + p * (dh_col * ds_row + ds_col * dh_row + pair.moments[0] * d2h);
                                c.add_at(
                                    3 * row_atom + row_axis,
                                    3 * col_atom + col_axis,
                                    block_phase.scale(value),
                                );
                            }
                        }
                    }
                }
            }
        }

        // ---- the coordination-number chain (mirrors cn_h0_hessian_with_density) ----
        if p.abs() <= 1.0e-18 {
            continue;
        }
        let dhi = cn_hdiag_derivative(ao_mu.kcn_raw);
        let dhj = cn_hdiag_derivative(ao_nu.kcn_raw);
        if dhi.abs().max(dhj.abs()) <= 1.0e-30 {
            continue;
        }
        if diagonal_self {
            cn_hess_scale[a] += p * dhi;
            continue;
        }
        if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 1) < screening {
            continue;
        }
        let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let overlap = moments[0];
        let max_d_overlap = d_bra[0]
            .to_array()
            .iter()
            .chain(d_ket[0].to_array().iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if overlap.abs() <= 1.0e-18 && max_d_overlap <= 1.0e-18 {
            continue;
        }
        let si = basis.shell_of_ao(task.mu);
        let sj = basis.shell_of_ao(task.nu);
        let k = h0_scaling(
            params,
            si.atom_index,
            si.z,
            sj.atom_index,
            sj.z,
            si.angular,
            sj.angular,
            si.is_valence,
            sj.is_valence,
        )?;
        let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
        let poly = shell_poly_factor_second(
            params,
            system,
            si.atom_index,
            sj.atom_index,
            si.z,
            sj.z,
            si.poly_raw,
            sj.poly_raw,
            task.offset,
        )?;
        let prefactor = 0.5 * k * zeta_scale;
        let b_value = prefactor * poly.value * overlap;
        if b_value.abs() > 1.0e-30 {
            cn_hess_scale[a] += p * b_value * dhi;
            cn_hess_scale[b] += p * b_value * dhj;
        }
        let b_grad_bra = (poly.d_bra * overlap + d_bra[0] * poly.value) * prefactor;
        let b_grad_ket = (poly.d_ket * overlap + d_ket[0] * poly.value) * prefactor;
        let t = task.offset.n;
        let neg_t = [-t[0], -t[1], -t[2]];
        // Bra CN (centre `a` in the home cell): the task sites relative to it.
        if dhi != 0.0 {
            push_site(a, a, [0, 0, 0], b_grad_bra * (p * dhi));
            push_site(a, b, t, b_grad_ket * (p * dhi));
        }
        // Ket CN (centre `b` in cell `T`, re-centred): the bra sits at `-T`.
        if dhj != 0.0 {
            push_site(b, b, [0, 0, 0], b_grad_ket * (p * dhj));
            push_site(b, a, neg_t, b_grad_bra * (p * dhj));
        }
    }

    // CN Hessian term: `A_a * d2 CN_a`, one pair term per neighbour site.
    for a in 0..nat {
        let scale = cn_hess_scale[a];
        if scale.abs() <= 1.0e-30 {
            continue;
        }
        for nb in &cn.neighbors[a] {
            let mut block = nb.pair_hessian();
            for row in &mut block {
                for value in row {
                    *value *= scale;
                }
            }
            add_pair_blocks(
                &mut c,
                a,
                nb.atom,
                &block,
                C64::from_angle(q_phase(q, nb.offset)),
            );
        }
    }
    // Mixed term: `d b / d r_X (x) d CN_a / d r_Y` and its transpose, both
    // sites relative to the centre `a`.
    for a in 0..nat {
        let mut cn_sites: Vec<(usize, [i32; 3], [f64; 3])> = Vec::with_capacity(cn.neighbors[a].len() + 1);
        cn_sites.push((a, [0, 0, 0], cn.self_gradient(a).to_array()));
        for nb in &cn.neighbors[a] {
            cn_sites.push((nb.atom, nb.offset.n, nb.gradient().to_array()));
        }
        for (&(x, cx), d) in &dsite[a] {
            for &(y, cy, g) in &cn_sites {
                let rel = ImageOffset {
                    n: [cy[0] - cx[0], cy[1] - cx[1], cy[2] - cx[2]],
                };
                let ph = C64::from_angle(q_phase(q, rel));
                let mut block = [[0.0_f64; 3]; 3];
                let mut block_t = [[0.0_f64; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        block[i][j] = d[i] * g[j];
                        block_t[j][i] = d[i] * g[j];
                    }
                }
                add_block(&mut c, x, y, &block, ph);
                add_block(&mut c, y, x, &block_t, ph.conj());
            }
        }
    }
    Ok(c)
}
