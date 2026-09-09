// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-density AO/Pulay Hessian blocks.
//!
//! This module intentionally mirrors the image-resolved AO algebra used by
//! `native_gradient` instead of rebuilding dense moment matrices first.  The
//! ket-centred AES moments and periodic Gamma image sums depend on the image
//! origin, so the second derivatives have to be accumulated per ordered
//! `(mu,nu,T)` contribution.

use crate::aes::AesPotentials;
use crate::basis::{BasisSet, EV_TO_HARTREE};
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::electronic::{ElectronicResult, KPointGradientBands};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{
    contracted_pair_bound, contracted_pair_with_derivatives,
    contracted_pair_with_second_derivatives, ContractedPairSecondDerivatives, IntegralOptions,
};
use crate::lattice::ImageOffset;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::native_ao_scalar_potentials;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::{env, mem, thread};

const DIST_EPS: f64 = 1.0e-12;
const H0_WEXP: f64 = 0.5;
const CN_HESSIAN_LOCAL_MEMORY_LIMIT_MB: usize = 128;

#[derive(Clone, Copy, Debug)]
struct PulayAoTask {
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    translation: Vec3,
}

#[derive(Clone, Copy, Debug)]
enum Center {
    Bra,
    Ket,
}

/// The H0 pair prefactor `0.5 k (h_ii + h_jj) zeta poly(r)` with its first and
/// second derivatives in the two AO centres.
///
/// `pub(crate)`: the wavevector-resolved force-constant assembly in `dfpt`
/// differentiates the SAME fixed-density energy this module does, per ordered
/// `(mu, nu, T)` task, and must use the very same prefactor jets so the two
/// cannot disagree at `q = 0`.
#[derive(Clone, Debug)]
pub(crate) struct ShellPolySecond {
    pub(crate) value: f64,
    pub(crate) d_bra: Vec3,
    pub(crate) d_ket: Vec3,
    pub(crate) h_bra_bra: [[f64; 3]; 3],
    pub(crate) h_bra_ket: [[f64; 3]; 3],
    pub(crate) h_ket_ket: [[f64; 3]; 3],
}

/// Fixed-density direct Pulay Hessian for Gamma-point GFN2 references.
///
/// The returned block differentiates the AO overlap/H0, scalar SCC/third-order/
/// D4 Fock shifts, and fixed AES moment projection with the final density and
/// energy-weighted density held fixed.  CPHF response is assembled separately by
/// `hessian::compute_hessian`.
pub(crate) fn direct_pulay_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4_scalar_shift: bool,
    include_aes_projection: bool,
    integral_options: IntegralOptions,
) -> Result<Matrix> {
    let _profile = crate::profile::scope("hessian.direct_pulay.total");
    let basis = &electronic.basis;
    validate_gamma_fixed_density(electronic)?;
    let ao_scalar_potential = {
        let _profile = crate::profile::scope("hessian.direct_pulay.scalar_potentials");
        let d4_shift = d4_atomic_potential(system, model, electronic, include_d4_scalar_shift)?;
        native_ao_scalar_potentials(
            system,
            model,
            basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &d4_shift,
            model.cutoffs.scc_short_range,
        )?
    };
    let aes = if include_aes_projection {
        validate_aes_potential(system, &electronic.aes_potential)?;
        Some(&electronic.aes_potential)
    } else {
        None
    };
    let tasks = {
        let _profile = crate::profile::scope("hessian.direct_pulay.tasks");
        pulay_tasks(system, basis, integral_options)?
    };
    crate::profile::event("hessian.direct_pulay_ao_tasks", tasks.len());

    let nat = system.atoms.len();
    let mut hessian = accumulate_tasks(
        system,
        model,
        electronic,
        &ao_scalar_potential,
        aes,
        integral_options,
        &tasks,
        3 * nat,
    )?;
    let cn_hessian = cn_h0_hessian_with_density(
        system,
        model,
        basis,
        &electronic.coordination_numbers,
        integral_options,
        |mu, nu, _offset| electronic.density[(mu, nu)],
    )?;
    add_matrix(&mut hessian, &cn_hessian)?;
    symmetrize_average(&mut hessian);
    Ok(hessian)
}

fn add_matrix(dst: &mut Matrix, src: &Matrix) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "direct Pulay Hessian block dimension mismatch".to_string(),
        ));
    }
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
        *d += *s;
    }
    Ok(())
}

fn cn_h0_hessian_with_density<F>(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    reference_cn: &[f64],
    integral_options: IntegralOptions,
    density: F,
) -> Result<Matrix>
where
    F: Fn(usize, usize, ImageOffset) -> f64 + Sync,
{
    let _profile = crate::profile::scope("hessian.direct_pulay.cn_h0");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if reference_cn.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "CN-H0 Hessian reference CN dimension mismatch".to_string(),
        ));
    }
    let coords = super::jet_positions(system);
    let cn = super::coordination_jets(
        &model.params,
        system,
        &coords,
        model.cutoffs.coordination,
        0.0,
        16.0,
    )?;
    if cn.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "CN-H0 Hessian CN jet dimension mismatch".to_string(),
        ));
    }
    let tasks = pulay_tasks(system, basis, integral_options)?;
    crate::profile::event("hessian.direct_pulay_cn_h0_ao_tasks", tasks.len());
    crate::profile::event(
        "hessian.direct_pulay_cn_h0_local_matrix_bytes",
        cn_hessian_local_matrix_bytes(ndim),
    );
    let mut hessian = Matrix::zeros(ndim, ndim);
    let mut cn_hess_scale = vec![0.0_f64; nat];

    let accumulate =
        |task: PulayAoTask, hessian: &mut Matrix, cn_hess_scale: &mut [f64]| -> Result<()> {
            let p = density(task.mu, task.nu, task.offset);
            if p.abs() <= 1.0e-18 {
                return Ok(());
            }
            let ao_mu = &basis.aos[task.mu];
            let ao_nu = &basis.aos[task.nu];
            let atom_mu = ao_mu.atom_index;
            let atom_nu = ao_nu.atom_index;
            let dhi = cn_hdiag_derivative(ao_mu.kcn_raw);
            let dhj = cn_hdiag_derivative(ao_nu.kcn_raw);
            if dhi.abs().max(dhj.abs()) <= 1.0e-30 {
                return Ok(());
            }

            if task.mu == task.nu && task.offset.is_origin() {
                cn_hess_scale[atom_mu] += p * dhi;
                return Ok(());
            }

            let rmu = system.atoms[atom_mu].position;
            let rnu = system.atoms[atom_nu].position + task.translation;
            if integral_options.cutoff > 0.0
                && (rnu - rmu).norm2() > integral_options.cutoff * integral_options.cutoff
            {
                return Ok(());
            }
            if integral_options.screening_threshold > 0.0
                && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 1)
                    < integral_options.screening_threshold
            {
                return Ok(());
            }
            let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            let overlap = moments[0];
            // The pair contributes through TWO channels with different
            // smallness conditions: `cn_hess_scale` is proportional to the
            // overlap `S`, but the mixed cross term `b_grad (x) grad CN` is
            // proportional to the overlap GRADIENT `dS`. Screening on `S`
            // alone silently dropped the cross term for every pair whose
            // overlap vanishes by SYMMETRY while its gradient does not — an
            // s-p pair separated along an axis perpendicular to the p lobe
            // has `S = 0` exactly and `|dS|` of order 0.1. On a water dimer
            // six such pairs exist and the resulting defect was 3.3e-6
            // Eh/bohr^2 in the fixed-density block (found by the third
            // derivative work: its frozen-density double-FD shadow landed at
            // 1.2e-8 while `direct_pulay_hessian` sat at 3.3e-6, and solving
            // the difference for the implied `b_grad` weight reproduced it to
            // 2.8e-15 and singled out exactly one AO pair).
            let max_d_overlap = d_bra[0]
                .to_array()
                .iter()
                .chain(d_ket[0].to_array().iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if overlap.abs() <= 1.0e-18 && max_d_overlap <= 1.0e-18 {
                return Ok(());
            }
            let si = basis.shell_of_ao(task.mu);
            let sj = basis.shell_of_ao(task.nu);
            let k = h0_scaling(
                &model.params,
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
                &model.params,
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
            // Same split as the screening above: a vanishing `b_value` kills
            // only the `cn_hess_scale` channel, never the `b_grad` cross term
            // assembled below.
            if b_value.abs() > 1.0e-30 {
                cn_hess_scale[atom_mu] += p * b_value * dhi;
                cn_hess_scale[atom_nu] += p * b_value * dhj;
            }

            let mut b_grad = Vec::<(usize, f64)>::with_capacity(6);
            for axis in 0..3 {
                push_sparse_entry(
                    &mut b_grad,
                    3 * atom_mu + axis,
                    prefactor
                        * (component(poly.d_bra, axis) * overlap
                            + poly.value * component(d_bra[0], axis)),
                );
                push_sparse_entry(
                    &mut b_grad,
                    3 * atom_nu + axis,
                    prefactor
                        * (component(poly.d_ket, axis) * overlap
                            + poly.value * component(d_ket[0], axis)),
                );
            }
            if !b_grad.is_empty() {
                // Mixed CN cross term of the exact fixed-density second derivative.
                // With b(R) = pref*poly*S and h(CN) linear in CN, the product rule on
                // Tr(P b(R) h(CN(R))) gives BOTH orderings at full weight:
                //     d2E/dx dy |_P  ⊃  p*dh * ( b_x (x) grad(CN)_y + grad(CN)_x (x) b_y ).
                // `add_sparse_dense_symmetric` deposits both orderings per call, so the
                // full-weight cross term needs scale p*dh (NOT p*dh/2). The historical
                // 1/2 weight reproduced sym(FD of the frozen force) — a convention in
                // which the CN fold enters the force once — but the relaxed-Hessian
                // assembly contracts the CPHF density response against the FULL
                // dH0/dR (CN chain included), so the frozen block must carry the full
                // d2E/dxdy|_P. The half weight was a systematic ~1.9e-4 Eh/bohr^2
                // defect that partially cancelled the (also fixed) missing CN chain in
                // the CPHF derivative matrices, leaving the historical ~9e-5 residual.
                // With both fixes the water no-AES analytic/semi-numerical deviation
                // is FD-limited (5.9e-8 at step 1e-4, 4.6e-7 at 1e-3).
                add_sparse_dense_symmetric(hessian, &b_grad, &cn[atom_mu].grad, p * dhi);
                add_sparse_dense_symmetric(hessian, &b_grad, &cn[atom_nu].grad, p * dhj);
            }
            Ok(())
        };

    let workers = cn_hessian_worker_count(tasks.len(), ndim);
    crate::profile::event("hessian.direct_pulay_cn_h0_workers", workers);
    if workers <= 1 {
        for &task in &tasks {
            accumulate(task, &mut hessian, &mut cn_hess_scale)?;
        }
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        let accumulate_ref = &accumulate;
        // rayon's persistent pool rather than `std::thread::scope`: this runs
        // once per Hessian, and the frequency-loss items call it constantly
        // across a rayon pool. Spawning a fresh set of OS threads each time
        // serializes concurrent callers on the OS's process-wide
        // thread-creation locks (see the measurements at the equivalent site
        // in `electronic::scc_common::precompute_ao_image_integral_pairs`).
        // Same chunking and the same in-order merge, so bit-identical.
        let partials: Vec<Result<(Matrix, Vec<f64>)>> = {
            use rayon::prelude::*;
            tasks
                .par_chunks(chunk_size)
                .map(|chunk| -> Result<(Matrix, Vec<f64>)> {
                    let mut local_hessian = Matrix::zeros(ndim, ndim);
                    let mut local_cn_hess_scale = vec![0.0_f64; nat];
                    for &task in chunk {
                        accumulate_ref(task, &mut local_hessian, &mut local_cn_hess_scale)?;
                    }
                    Ok((local_hessian, local_cn_hess_scale))
                })
                .collect()
        };
        for part in partials {
            let (local_hessian, local_cn_hess_scale) = part?;
            add_matrix(&mut hessian, &local_hessian)?;
            for (dst, src) in cn_hess_scale.iter_mut().zip(local_cn_hess_scale.iter()) {
                *dst += *src;
            }
        }
    }

    for atom in 0..nat {
        let scale = cn_hess_scale[atom];
        if scale.abs() > 1.0e-30 {
            super::add_scaled_hessian_slice(&mut hessian, &cn[atom].hess, scale)?;
        }
    }
    Ok(hessian)
}

fn cn_hessian_worker_count(ntasks: usize, ndim: usize) -> usize {
    let base = direct_pulay_worker_count(ntasks);
    if base <= 1 {
        return base;
    }
    let bytes_per_worker = cn_hessian_local_matrix_bytes(ndim);
    if bytes_per_worker == 0 || bytes_per_worker == usize::MAX {
        return 1;
    }
    let limit_mb = env::var("GFN2_HESSIAN_CN_LOCAL_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(CN_HESSIAN_LOCAL_MEMORY_LIMIT_MB);
    let limit_bytes = limit_mb.saturating_mul(1024 * 1024);
    let by_memory = (limit_bytes / bytes_per_worker).max(1);
    base.min(by_memory)
}

fn cn_hessian_local_matrix_bytes(ndim: usize) -> usize {
    ndim.checked_mul(ndim)
        .and_then(|n| n.checked_mul(mem::size_of::<f64>()))
        .unwrap_or(usize::MAX)
}

fn cn_hdiag_derivative(kcn_raw: Option<f64>) -> f64 {
    -0.1 * kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE
}

fn push_sparse_entry(entries: &mut Vec<(usize, f64)>, index: usize, value: f64) {
    if value.abs() <= 1.0e-30 {
        return;
    }
    if let Some((_, existing)) = entries.iter_mut().find(|(idx, _)| *idx == index) {
        *existing += value;
    } else {
        entries.push((index, value));
    }
    entries.retain(|(_, v)| v.abs() > 1.0e-30);
}

fn add_sparse_dense_symmetric(
    hessian: &mut Matrix,
    sparse: &[(usize, f64)],
    dense: &[f64],
    scale: f64,
) {
    if scale.abs() <= 1.0e-30 {
        return;
    }
    for &(row, row_value) in sparse {
        let row_scale = scale * row_value;
        if row_scale.abs() <= 1.0e-30 {
            continue;
        }
        for (col, &col_value) in dense.iter().enumerate() {
            let value = row_scale * col_value;
            if value.abs() > 1.0e-30 {
                hessian[(row, col)] += value;
                hessian[(col, row)] += value;
            }
        }
    }
}

/// Fixed-density direct Pulay Hessian for explicit non-Gamma Bloch references.
///
/// This is intentionally separate from `direct_pulay_hessian`: the Gamma path
/// contracts real home-cell density matrices, while this path contracts
/// image-resolved Bloch density and energy-weighted density from k-resolved
/// bands.  The AO second-derivative kernel is shared algebraically, but the
/// density source remains complex/k-point aware.
pub(crate) fn direct_pulay_hessian_kpoints(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    bands: &KPointGradientBands,
    include_d4_scalar_shift: bool,
    include_aes_projection: bool,
    integral_options: IntegralOptions,
) -> Result<Matrix> {
    let _profile = crate::profile::scope("hessian.direct_pulay.kpoint.total");
    validate_kpoint_fixed_density(electronic, bands)?;
    let basis = &electronic.basis;
    let ao_scalar_potential = {
        let _profile = crate::profile::scope("hessian.direct_pulay.kpoint.scalar_potentials");
        let d4_shift = d4_atomic_potential(system, model, electronic, include_d4_scalar_shift)?;
        native_ao_scalar_potentials(
            system,
            model,
            basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &d4_shift,
            model.cutoffs.scc_short_range,
        )?
    };
    let aes = if include_aes_projection {
        validate_aes_potential(system, &electronic.aes_potential)?;
        Some(&electronic.aes_potential)
    } else {
        None
    };
    let tasks = {
        let _profile = crate::profile::scope("hessian.direct_pulay.kpoint.tasks");
        pulay_tasks(system, basis, integral_options)?
    };
    crate::profile::event("hessian.direct_pulay_kpoint_ao_tasks", tasks.len());

    let nat = system.atoms.len();
    let mut hessian = accumulate_kpoint_tasks(
        system,
        model,
        electronic,
        bands,
        &ao_scalar_potential,
        aes,
        integral_options,
        &tasks,
        3 * nat,
    )?;
    let cn_hessian = cn_h0_hessian_with_density(
        system,
        model,
        basis,
        &electronic.coordination_numbers,
        integral_options,
        |mu, nu, offset| bands.pair_contraction(mu, nu, offset).density,
    )?;
    add_matrix(&mut hessian, &cn_hessian)?;
    symmetrize_average(&mut hessian);
    Ok(hessian)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tasks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    ao_scalar_potential: &[f64],
    aes: Option<&AesPotentials>,
    integral_options: IntegralOptions,
    tasks: &[PulayAoTask],
    ndim: usize,
) -> Result<Matrix> {
    let workers = direct_pulay_worker_count(tasks.len());
    crate::profile::event("hessian.direct_pulay_workers", workers);
    if workers <= 1 {
        let mut hessian = Matrix::zeros(ndim, ndim);
        for &task in tasks {
            accumulate_task(
                system,
                model,
                electronic,
                ao_scalar_potential,
                aes,
                integral_options,
                task,
                &mut hessian,
            )?;
        }
        return Ok(hessian);
    }

    let chunk_size = (tasks.len() + workers - 1) / workers;
    // rayon's persistent pool; see the note on the CN-H0 walker above.
    let partials: Vec<Result<Vec<f64>>> = {
        use rayon::prelude::*;
        tasks
            .par_chunks(chunk_size)
            .map(|chunk| -> Result<Vec<f64>> {
                let mut local = Matrix::zeros(ndim, ndim);
                for &task in chunk {
                    accumulate_task(
                        system,
                        model,
                        electronic,
                        ao_scalar_potential,
                        aes,
                        integral_options,
                        task,
                        &mut local,
                    )?;
                }
                Ok(local.as_slice().to_vec())
            })
            .collect()
    };
    let partials = partials.into_iter().collect::<Result<Vec<_>>>()?;

    let mut hessian = Matrix::zeros(ndim, ndim);
    for partial in partials {
        for (dst, src) in hessian.as_mut_slice().iter_mut().zip(partial) {
            *dst += src;
        }
    }
    Ok(hessian)
}

fn direct_pulay_worker_count(ntasks: usize) -> usize {
    if ntasks < 64 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    static PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *PARALLELISM.get_or_init(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    n.min(32).min(ntasks).max(1)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_kpoint_tasks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    bands: &KPointGradientBands,
    ao_scalar_potential: &[f64],
    aes: Option<&AesPotentials>,
    integral_options: IntegralOptions,
    tasks: &[PulayAoTask],
    ndim: usize,
) -> Result<Matrix> {
    let workers = direct_pulay_worker_count(tasks.len());
    crate::profile::event("hessian.direct_pulay_kpoint_workers", workers);
    if workers <= 1 {
        let mut hessian = Matrix::zeros(ndim, ndim);
        for &task in tasks {
            accumulate_kpoint_task(
                system,
                model,
                electronic,
                bands,
                ao_scalar_potential,
                aes,
                integral_options,
                task,
                &mut hessian,
            )?;
        }
        return Ok(hessian);
    }

    let chunk_size = (tasks.len() + workers - 1) / workers;
    // rayon's persistent pool; see the note on the CN-H0 walker above.
    let partials: Vec<Result<Vec<f64>>> = {
        use rayon::prelude::*;
        tasks
            .par_chunks(chunk_size)
            .map(|chunk| -> Result<Vec<f64>> {
                let mut local = Matrix::zeros(ndim, ndim);
                for &task in chunk {
                    accumulate_kpoint_task(
                        system,
                        model,
                        electronic,
                        bands,
                        ao_scalar_potential,
                        aes,
                        integral_options,
                        task,
                        &mut local,
                    )?;
                }
                Ok(local.as_slice().to_vec())
            })
            .collect()
    };
    let partials = partials.into_iter().collect::<Result<Vec<_>>>()?;

    let mut hessian = Matrix::zeros(ndim, ndim);
    for partial in partials {
        for (dst, src) in hessian.as_mut_slice().iter_mut().zip(partial) {
            *dst += src;
        }
    }
    Ok(hessian)
}

fn validate_gamma_fixed_density(electronic: &ElectronicResult) -> Result<()> {
    let n = electronic.basis.len();
    // Open-shell references are FINE for the fixed-density blocks: every
    // contraction here uses the spin-summed density and energy-weighted
    // density, which the open-shell SCF stores correctly. (The spin-specific
    // fixed blocks and the two-channel response live in
    // `hessian::spin_response`.)
    //
    // Fractional occupations are fine too, and used to be rejected here for an
    // open-shell reference only. That guard's stated reason - "the frozen-kernel
    // terms assume a fixed integer reference" - does not survive reading the
    // walk: occupations are touched NOWHERE in it except the length check
    // below, and the whole block contracts `density` and
    // `energy_weighted_density`, which carry fractional occupations perfectly
    // well. A closed-shell smeared reference already took this exact route,
    // since the guard only fired when `unpaired_electrons != 0`. It was a
    // belt-and-braces rejection at the layer where the open-shell x smeared
    // combination first became reachable, not a property of these terms; the
    // reachable case is now pinned by the smeared open-shell
    // Hessian-vs-gradient-FD acceptance in `hessian::spin_response`.
    if electronic.occupations.len() != n || electronic.orbital_energies.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "Gamma direct Pulay Hessian route requires a Gamma-point electronic result".to_string(),
        ));
    }
    if electronic.density.rows() != n
        || electronic.density.cols() != n
        || electronic.energy_weighted_density.rows() != n
        || electronic.energy_weighted_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "direct Pulay Hessian density matrix shape mismatch".to_string(),
        ));
    }
    Ok(())
}

fn validate_kpoint_fixed_density(
    electronic: &ElectronicResult,
    bands: &KPointGradientBands,
) -> Result<()> {
    let n = electronic.basis.len();
    // OPEN SHELL is fine here, for the same reason the Gamma fixed-density
    // blocks are: every density this walk consumes arrives through
    // `KPointGradientBands::pair_contraction`, which already SUMS the two
    // channels when `beta` is present. The guard that used to sit here rejected
    // `unpaired_electrons != 0 || bands.beta.is_some()` outright; nothing in
    // the walk justified it, and the reachable case is now pinned by
    // `pbc_kpoint_open_shell_relaxed_hessian_matches_gradient_fd`.
    if bands.closed_or_common.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "k-point direct Pulay Hessian requires at least one Bloch point".to_string(),
        ));
    }
    // Both channels are validated: they share the SCF's `KScfMatrices`, but a
    // mismatched beta list would still corrupt the spin-summed contraction.
    let channels = std::iter::once((false, &bands.closed_or_common))
        .chain(bands.beta.iter().map(|beta| (true, beta)));
    for (is_beta, points) in channels {
        let label = if is_beta { "beta " } else { "" };
        if is_beta && points.len() != bands.closed_or_common.len() {
            return Err(Gfn2Error::InvalidInput(
                "k-point direct Pulay Hessian: the beta channel has a different point count"
                    .to_string(),
            ));
        }
        for (idx, point) in points.iter().enumerate() {
            if point.bands.is_empty() {
                return Err(Gfn2Error::InvalidInput(format!(
                    "k-point direct Pulay Hessian {label}point {idx} has no bands"
                )));
            }
            if point.matrices.overlap.re.rows() != n || point.matrices.overlap.re.cols() != n {
                return Err(Gfn2Error::InvalidInput(format!(
                    "k-point direct Pulay Hessian {label}point {idx} matrix shape mismatch"
                )));
            }
        }
    }
    Ok(())
}

fn d4_atomic_potential(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
) -> Result<Vec<f64>> {
    if !include_d4 {
        return Ok(vec![0.0; system.atoms.len()]);
    }
    if electronic.d4_atomic_potential.len() == system.atoms.len() {
        return Ok(electronic.d4_atomic_potential.clone());
    }
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    Ok(D4SelfConsistent::new(d4_opts)
        .energy_and_potential_with_cn(
            system,
            &model.params,
            &electronic.atomic_charges,
            &electronic.coordination_numbers,
        )?
        .atomic_potential)
}

fn validate_aes_potential(system: &PeriodicSystem, aes: &AesPotentials) -> Result<()> {
    let nat = system.atoms.len();
    if aes.scalar.len() != nat || aes.dipole.len() != nat || aes.quadrupole.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "direct Pulay Hessian AES potential atom dimension mismatch".to_string(),
        ));
    }
    Ok(())
}

fn pulay_tasks(
    system: &PeriodicSystem,
    basis: &BasisSet,
    options: IntegralOptions,
) -> Result<Vec<PulayAoTask>> {
    if system.lattice.is_some() && !(options.cutoff > 0.0 && options.cutoff.is_finite()) {
        return Err(Gfn2Error::InvalidInput(
            "direct Pulay Hessian for periodic AO sums requires a positive integral cutoff"
                .to_string(),
        ));
    }
    let mut tasks = Vec::new();
    if options.cutoff > 0.0 && options.cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    tasks.push(PulayAoTask {
                        mu,
                        nu,
                        offset: ImageOffset::origin(),
                        translation: Vec3::zero(),
                    });
                }
            }
        }
        for_each_directed_short_range_pair(system, options.cutoff, |pair| {
            for &mu in &ao_by_atom[pair.i] {
                for &nu in &ao_by_atom[pair.j] {
                    tasks.push(PulayAoTask {
                        mu,
                        nu,
                        offset: pair.offset,
                        translation: pair.translation,
                    });
                }
            }
            Ok(())
        })?;
    } else {
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                tasks.push(PulayAoTask {
                    mu,
                    nu,
                    offset: ImageOffset::origin(),
                    translation: Vec3::zero(),
                });
            }
        }
    }
    Ok(tasks)
}

fn accumulate_task(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    ao_scalar_potential: &[f64],
    aes: Option<&AesPotentials>,
    integral_options: IntegralOptions,
    task: PulayAoTask,
    hessian: &mut Matrix,
) -> Result<()> {
    let basis = &electronic.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let a = ao_mu.atom_index;
    let b = ao_nu.atom_index;
    let rmu = system.atoms[a].position;
    let rnu = system.atoms[b].position + task.translation;
    if integral_options.cutoff > 0.0
        && (rnu - rmu).norm2() > integral_options.cutoff * integral_options.cutoff
    {
        return Ok(());
    }
    let p = electronic.density[(task.mu, task.nu)];
    let w = electronic.energy_weighted_density[(task.mu, task.nu)];
    if p.abs().max(w.abs()) < 1.0e-18 {
        return Ok(());
    }
    if integral_options.screening_threshold > 0.0
        && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < integral_options.screening_threshold
    {
        return Ok(());
    }
    let pair = contracted_pair_with_second_derivatives(ao_mu, ao_nu, rmu, rnu);
    if pair.moments.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let diagonal_self = task.mu == task.nu && task.offset.is_origin();
    let h0 = h0_prefactor_second(
        &model.params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        &electronic.coordination_numbers,
    )?;
    let h_overlap_coeff = if diagonal_self { 0.0 } else { h0.value };
    let scalar_shift = 0.5 * (ao_scalar_potential[task.mu] + ao_scalar_potential[task.nu]);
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
                    let ds_row = first(&pair.d_bra[0], &pair.d_ket[0], row_center, row_axis);
                    let ds_col = first(&pair.d_bra[0], &pair.d_ket[0], col_center, col_axis);
                    let dh_row = first_vec(h0.d_bra, h0.d_ket, row_center, row_axis);
                    let dh_col = first_vec(h0.d_bra, h0.d_ket, col_center, col_axis);
                    let d2h = second(
                        &h0.h_bra_bra,
                        &h0.h_bra_ket,
                        &h0.h_ket_ket,
                        row_center,
                        col_center,
                        row_axis,
                        col_axis,
                    );
                    let mut value = overlap_coeff * d2s
                        + p * (dh_col * ds_row + ds_col * dh_row + pair.moments[0] * d2h);
                    if let Some(aes) = aes {
                        value -= p * density_multipole_second_projection(
                            aes, b, &pair, row_center, col_center, row_axis, col_axis,
                        );
                    }
                    hessian[(3 * row_atom + row_axis, 3 * col_atom + col_axis)] += value;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_kpoint_task(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    bands: &KPointGradientBands,
    ao_scalar_potential: &[f64],
    aes: Option<&AesPotentials>,
    integral_options: IntegralOptions,
    task: PulayAoTask,
    hessian: &mut Matrix,
) -> Result<()> {
    let basis = &electronic.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let a = ao_mu.atom_index;
    let b = ao_nu.atom_index;
    let rmu = system.atoms[a].position;
    let rnu = system.atoms[b].position + task.translation;
    if integral_options.cutoff > 0.0
        && (rnu - rmu).norm2() > integral_options.cutoff * integral_options.cutoff
    {
        return Ok(());
    }
    let contraction = bands.pair_contraction(task.mu, task.nu, task.offset);
    let p = contraction.density;
    let w = contraction.energy_weighted;
    if p.abs().max(w.abs()) < 1.0e-18 {
        return Ok(());
    }
    if integral_options.screening_threshold > 0.0
        && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < integral_options.screening_threshold
    {
        return Ok(());
    }
    let pair = contracted_pair_with_second_derivatives(ao_mu, ao_nu, rmu, rnu);
    if pair.moments.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let diagonal_self = task.mu == task.nu && task.offset.is_origin();
    let h0 = h0_prefactor_second(
        &model.params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        &electronic.coordination_numbers,
    )?;
    let h_overlap_coeff = if diagonal_self { 0.0 } else { h0.value };
    let scalar_shift = 0.5 * (ao_scalar_potential[task.mu] + ao_scalar_potential[task.nu]);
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
                    let ds_row = first(&pair.d_bra[0], &pair.d_ket[0], row_center, row_axis);
                    let ds_col = first(&pair.d_bra[0], &pair.d_ket[0], col_center, col_axis);
                    let dh_row = first_vec(h0.d_bra, h0.d_ket, row_center, row_axis);
                    let dh_col = first_vec(h0.d_bra, h0.d_ket, col_center, col_axis);
                    let d2h = second(
                        &h0.h_bra_bra,
                        &h0.h_bra_ket,
                        &h0.h_ket_ket,
                        row_center,
                        col_center,
                        row_axis,
                        col_axis,
                    );
                    let mut value = overlap_coeff * d2s
                        + p * (dh_col * ds_row + ds_col * dh_row + pair.moments[0] * d2h);
                    if let Some(aes) = aes {
                        // Ket-referenced CAMM moments project with the ket atom `b`
                        // (matches the validated Gamma `accumulate_task`); was the
                        // bra atom `a`, consistent with the old bra-assigned CAMM.
                        value -= p * density_multipole_second_projection(
                            aes, b, &pair, row_center, col_center, row_axis, col_axis,
                        );
                    }
                    hessian[(3 * row_atom + row_axis, 3 * col_atom + col_axis)] += value;
                }
            }
        }
    }
    Ok(())
}

// pub(crate): shared with the `q != 0` force-constant assembly (see
// `ShellPolySecond`).
pub(crate) fn h0_prefactor_second(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    cn: &[f64],
) -> Result<ShellPolySecond> {
    if mu == nu && offset.is_origin() {
        return Ok(ShellPolySecond {
            value: basis.aos[mu].hdiag_ha,
            d_bra: Vec3::zero(),
            d_ket: Vec3::zero(),
            h_bra_bra: [[0.0; 3]; 3],
            h_bra_ket: [[0.0; 3]; 3],
            h_ket_ket: [[0.0; 3]; 3],
        });
    }
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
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
    let hii = ao_hdiag_with_cn(basis, mu, cn)?;
    let hjj = ao_hdiag_with_cn(basis, nu, cn)?;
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
        offset,
    )?;
    let base = 0.5 * k * (hii + hjj) * zeta_scale;
    Ok(ShellPolySecond {
        value: base * poly.value,
        d_bra: poly.d_bra * base,
        d_ket: poly.d_ket * base,
        h_bra_bra: scale_3x3(poly.h_bra_bra, base),
        h_bra_ket: scale_3x3(poly.h_bra_ket, base),
        h_ket_ket: scale_3x3(poly.h_ket_ket, base),
    })
}

// pub(crate): the `q != 0` force-constant assembly needs the bare polynomial
// jet (without the `h_ii + h_jj` factor) for its CN chain, exactly as
// `cn_h0_hessian_with_density` below does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shell_poly_factor_second(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
    offset: ImageOffset,
) -> Result<ShellPolySecond> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(ShellPolySecond::constant(1.0));
    }
    let translation = system
        .lattice
        .as_ref()
        .map(|lat| lat.translation(offset))
        .unwrap_or(Vec3::zero());
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok(ShellPolySecond::constant(1.0));
    }
    // Per-atom `atom.arad` overlay when installed, else the table.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    let ai_scale = 0.01 * ipoly;
    let aj_scale = 0.01 * jpoly;
    let fi = 1.0 + ai_scale * scaled;
    let fj = 1.0 + aj_scale * scaled;
    let value = fi * fj;
    let dscaled_dr = 0.5 / (rr * scaled.max(1.0e-16));
    let d2scaled_dr2 = -0.25 / (rr * rr * scaled.max(1.0e-16).powi(3));
    let linear = ai_scale * fj + aj_scale * fi;
    let dpoly_dr = linear * dscaled_dr;
    let d2poly_dr2 = 2.0 * ai_scale * aj_scale * dscaled_dr * dscaled_dr + linear * d2scaled_dr2;
    let u = dr / r;
    let u_arr = u.to_array();
    let mut radial = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let uu = u_arr[a] * u_arr[b];
            let delta = if a == b { 1.0 } else { 0.0 };
            radial[a][b] = d2poly_dr2 * uu + (dpoly_dr / r) * (delta - uu);
        }
    }
    Ok(ShellPolySecond {
        value,
        d_bra: u * (-dpoly_dr),
        d_ket: u * dpoly_dr,
        h_bra_bra: radial,
        h_bra_ket: scale_3x3(radial, -1.0),
        h_ket_ket: radial,
    })
}

impl ShellPolySecond {
    fn constant(value: f64) -> Self {
        Self {
            value,
            d_bra: Vec3::zero(),
            d_ket: Vec3::zero(),
            h_bra_bra: [[0.0; 3]; 3],
            h_bra_ket: [[0.0; 3]; 3],
            h_ket_ket: [[0.0; 3]; 3],
        }
    }
}

fn density_multipole_second_projection(
    aes: &AesPotentials,
    atom: usize,
    pair: &ContractedPairSecondDerivatives,
    row_center: Center,
    col_center: Center,
    row_axis: usize,
    col_axis: usize,
) -> f64 {
    aes.scalar[atom]
        * second(
            &pair.h_bra_bra[0],
            &pair.h_bra_ket[0],
            &pair.h_ket_ket[0],
            row_center,
            col_center,
            row_axis,
            col_axis,
        )
        + aes_second_moment_projection(aes, atom, pair, row_center, col_center, row_axis, col_axis)
}

fn aes_second_moment_projection(
    aes: &AesPotentials,
    atom: usize,
    pair: &ContractedPairSecondDerivatives,
    row_center: Center,
    col_center: Center,
    row_axis: usize,
    col_axis: usize,
) -> f64 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    dip.x
        * second(
            &pair.h_bra_bra[1],
            &pair.h_bra_ket[1],
            &pair.h_ket_ket[1],
            row_center,
            col_center,
            row_axis,
            col_axis,
        )
        + dip.y
            * second(
                &pair.h_bra_bra[2],
                &pair.h_bra_ket[2],
                &pair.h_ket_ket[2],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + dip.z
            * second(
                &pair.h_bra_bra[3],
                &pair.h_bra_ket[3],
                &pair.h_ket_ket[3],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.xx
            * second(
                &pair.h_bra_bra[4],
                &pair.h_bra_ket[4],
                &pair.h_ket_ket[4],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.xy
            * second(
                &pair.h_bra_bra[5],
                &pair.h_bra_ket[5],
                &pair.h_ket_ket[5],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.yy
            * second(
                &pair.h_bra_bra[6],
                &pair.h_bra_ket[6],
                &pair.h_ket_ket[6],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.xz
            * second(
                &pair.h_bra_bra[7],
                &pair.h_bra_ket[7],
                &pair.h_ket_ket[7],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.yz
            * second(
                &pair.h_bra_bra[8],
                &pair.h_bra_ket[8],
                &pair.h_ket_ket[8],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
        + q.zz
            * second(
                &pair.h_bra_bra[9],
                &pair.h_bra_ket[9],
                &pair.h_ket_ket[9],
                row_center,
                col_center,
                row_axis,
                col_axis,
            )
}

fn first(d_bra: &Vec3, d_ket: &Vec3, center: Center, axis: usize) -> f64 {
    first_vec(*d_bra, *d_ket, center, axis)
}

fn first_vec(d_bra: Vec3, d_ket: Vec3, center: Center, axis: usize) -> f64 {
    let v = match center {
        Center::Bra => d_bra,
        Center::Ket => d_ket,
    };
    component(v, axis)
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

fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => 0.0,
    }
}

fn scale_3x3(mut m: [[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    for row in &mut m {
        for value in row {
            *value *= scale;
        }
    }
    m
}

fn ao_indices_by_atom(natoms: usize, basis: &BasisSet) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); natoms];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= natoms {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but system has {natoms} atoms",
                ao.atom_index
            )));
        }
        out[ao.atom_index].push(idx);
    }
    Ok(out)
}

fn symmetrize_average(h: &mut Matrix) {
    let n = h.rows();
    for i in 0..n {
        for j in 0..i {
            let value = 0.5 * (h[(i, j)] + h[(j, i)]);
            h[(i, j)] = value;
            h[(j, i)] = value;
        }
    }
}

fn ao_hdiag_with_cn(basis: &BasisSet, ao: usize, cn: &[f64]) -> Result<f64> {
    let base = basis.aos[ao].hdiag_ha;
    let atom = basis.aos[ao].atom_index;
    if atom >= cn.len() {
        return Err(Gfn2Error::InvalidInput(
            "coordination-number vector length mismatch in direct Pulay Hessian".to_string(),
        ));
    }
    let kcn_ev = 0.1 * basis.aos[ao].kcn_raw.unwrap_or(0.0);
    Ok(base - kcn_ev * cn[atom] * EV_TO_HARTREE)
}

// Shared with every other path (carries the NN-xTB per-atom EN overlay).
use crate::electronic::h0_scaling;

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}
