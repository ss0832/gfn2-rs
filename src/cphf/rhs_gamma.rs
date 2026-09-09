// SPDX-License-Identifier: GPL-3.0-or-later
//! Gamma-point Cartesian AO-derivative matrices and CPHF right-hand-side
//! vectors, including the AES potential-derivative plumbing.

use crate::aes::AesPotentials;
use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_bound, contracted_pair_with_derivatives};
use crate::lattice::ImageOffset;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::thread;

use super::{
    aes_fock_pair_from_moments, ao_indices_by_atom, component, h0_cn_derivative_coefficients,
    h0_prefactor_and_derivatives, symmetrize_real_matrix, AesCphfPair, AoDerivativeMatrices,
    AoDerivativeOptions, AoDerivativeTask, BlochAoDerivativeMatrices, CphfDerivativePotential,
    CphfSpace,
};

pub fn gamma_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    atom_index: usize,
    axis: usize,
    options: AoDerivativeOptions,
) -> Result<AoDerivativeMatrices> {
    if atom_index >= system.atoms.len() || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "AO derivative coordinate is outside the system".to_string(),
        ));
    }
    let n = basis.len();
    let mut h0_deriv = Matrix::zeros(n, n);
    let mut overlap_deriv = Matrix::zeros(n, n);
    let cutoff = options.cutoff;
    let screening = options.screening_threshold.max(0.0);
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO derivative matrices require a positive integral cutoff".to_string(),
        ));
    }

    let mut process_pair =
        |mu: usize, nu: usize, offset: ImageOffset, translation: Vec3| -> Result<()> {
            let ao_mu = &basis.aos[mu];
            let ao_nu = &basis.aos[nu];
            let bra_atom = ao_mu.atom_index;
            let ket_atom = ao_nu.atom_index;
            let rmu = system.atoms[bra_atom].position;
            let rnu = system.atoms[ket_atom].position + translation;
            if cutoff > 0.0 && (rnu - rmu).norm2() > cutoff * cutoff {
                return Ok(());
            }
            if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
                return Ok(());
            }
            let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
                return Ok(());
            }
            let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
                params,
                system,
                basis,
                mu,
                nu,
                offset,
                coordination_numbers,
            )?;
            let diagonal_self = mu == nu && offset == ImageOffset::origin();
            let mut ds = 0.0;
            let mut dhpref = 0.0;
            if bra_atom == atom_index {
                ds += component(d_bra[0], axis);
                dhpref += component(dhpref_bra, axis);
            }
            if ket_atom == atom_index {
                ds += component(d_ket[0], axis);
                dhpref += component(dhpref_ket, axis);
            }
            let dh = if diagonal_self {
                h_pref * ds
            } else {
                h_pref * ds + moments[0] * dhpref
            };
            overlap_deriv[(mu, nu)] += ds;
            h0_deriv[(mu, nu)] += dh;
            Ok(())
        };

    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    process_pair(mu, nu, ImageOffset::origin(), Vec3::zero())?;
                }
            }
        }
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            for &mu in &ao_by_atom[pair.i] {
                for &nu in &ao_by_atom[pair.j] {
                    process_pair(mu, nu, pair.offset, pair.translation)?;
                }
            }
            Ok(())
        })?;
    } else {
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                process_pair(mu, nu, ImageOffset::origin(), Vec3::zero())?;
            }
        }
    }
    symmetrize_real_matrix(&mut overlap_deriv);
    symmetrize_real_matrix(&mut h0_deriv);
    Ok(AoDerivativeMatrices {
        h0_deriv,
        overlap_deriv,
    })
}

// pub(crate) for the module split
pub(crate) fn gamma_cartesian_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<Vec<AoDerivativeMatrices>> {
    let ndim = 3 * system.atoms.len();
    let n = basis.len();
    let cutoff = options.cutoff;
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO derivative matrices require a positive integral cutoff".to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, basis, cutoff)?;
    crate::profile::event("cphf.gamma_cartesian_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.gamma_cartesian_ao_workers", workers);

    let mut out = if workers <= 1 {
        let mut out = zero_ao_derivative_matrices(ndim, n);
        for &task in &tasks {
            accumulate_cartesian_ao_derivative_task(
                &mut out,
                system,
                params,
                basis,
                coordination_numbers,
                options,
                derivative_potential,
                task,
            )?;
        }
        out
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(
            &tasks,
            chunk_size,
            |chunk| -> Result<Vec<AoDerivativeMatrices>> {
                let mut local = zero_ao_derivative_matrices(ndim, n);
                for &task in chunk {
                    accumulate_cartesian_ao_derivative_task(
                        &mut local,
                        system,
                        params,
                        basis,
                        coordination_numbers,
                        options,
                        derivative_potential,
                        task,
                    )?;
                }
                Ok(local)
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        combine_ao_derivative_partials(ndim, n, partials)
    };

    add_all_coordinate_aes_potential_derivative_matrices(
        &mut out,
        system,
        basis,
        options,
        derivative_potential,
        &tasks,
    )?;

    for matrices in &mut out {
        symmetrize_real_matrix(&mut matrices.overlap_deriv);
        symmetrize_real_matrix(&mut matrices.h0_deriv);
    }
    Ok(out)
}

fn add_all_coordinate_aes_potential_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    basis: &BasisSet,
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    tasks: &[AoDerivativeTask],
) -> Result<()> {
    use rayon::prelude::*;
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return Ok(());
    };
    if aes_derivatives.len() != out.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES-potential derivative coordinate count mismatch".to_string(),
        ));
    }
    let _profile = crate::profile::scope("cphf.gamma_cartesian.aes_potential_deriv_matrices");
    let screening = options.screening_threshold.max(0.0);
    // Pass 1 — the surviving AO pairs and their forward/reverse moment
    // integrals. These are a property of the frozen geometry, NOT of the
    // perturbation column, but the old single loop evaluated them inside the
    // `3N`-deep fold, serially. Build them once, in parallel.
    let pairs: Vec<AesCphfPair> = tasks
        .par_iter()
        .filter_map(|&task| {
            let ao_mu = &basis.aos[task.mu];
            let ao_nu = &basis.aos[task.nu];
            let bra_atom = ao_mu.atom_index;
            let ket_atom = ao_nu.atom_index;
            let rmu = system.atoms[bra_atom].position;
            let rnu = system.atoms[ket_atom].position + task.translation;
            if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
                return None;
            }
            if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
                return None;
            }
            let (moments, _, _) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
                return None;
            }
            let (reverse_moments, _, _) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
            Some(AesCphfPair {
                mu: task.mu,
                nu: task.nu,
                bra_atom,
                ket_atom,
                offset: task.offset,
                moments,
                reverse_moments,
            })
        })
        .collect();
    // Pass 2 — fold each column's AES potential derivative against those
    // moments. Columns own disjoint matrices and each still walks `pairs` in the
    // original task order, so this is the same accumulation, just spread across
    // cores.
    out.par_iter_mut()
        .zip(aes_derivatives.par_iter())
        .for_each(|(matrices, aes_deriv)| {
            for pair in &pairs {
                matrices.h0_deriv[(pair.mu, pair.nu)] -=
                    aes_fock_pair_from_moments(aes_deriv, pair);
            }
        });
    Ok(())
}

fn zero_ao_derivative_matrices(ndim: usize, n: usize) -> Vec<AoDerivativeMatrices> {
    (0..ndim)
        .map(|_| AoDerivativeMatrices {
            h0_deriv: Matrix::zeros(n, n),
            overlap_deriv: Matrix::zeros(n, n),
        })
        .collect()
}

fn combine_ao_derivative_partials(
    ndim: usize,
    n: usize,
    partials: Vec<Vec<AoDerivativeMatrices>>,
) -> Vec<AoDerivativeMatrices> {
    let mut out = zero_ao_derivative_matrices(ndim, n);
    for partial in partials {
        for (dst, src) in out.iter_mut().zip(partial.iter()) {
            for (d, s) in dst
                .overlap_deriv
                .as_mut_slice()
                .iter_mut()
                .zip(src.overlap_deriv.as_slice().iter())
            {
                *d += *s;
            }
            for (d, s) in dst
                .h0_deriv
                .as_mut_slice()
                .iter_mut()
                .zip(src.h0_deriv.as_slice().iter())
            {
                *d += *s;
            }
        }
    }
    out
}

// pub(crate) for the module split
pub(crate) fn zero_bloch_ao_derivative_matrices(
    ndim: usize,
    npoints: usize,
    n: usize,
) -> Vec<Vec<BlochAoDerivativeMatrices>> {
    (0..ndim)
        .map(|_| {
            (0..npoints)
                .map(|_| BlochAoDerivativeMatrices {
                    h0_deriv_re: Matrix::zeros(n, n),
                    h0_deriv_im: Matrix::zeros(n, n),
                    overlap_deriv_re: Matrix::zeros(n, n),
                    overlap_deriv_im: Matrix::zeros(n, n),
                })
                .collect()
        })
        .collect()
}

// pub(crate) for the module split
pub(crate) fn combine_bloch_ao_derivative_partials(
    ndim: usize,
    npoints: usize,
    n: usize,
    partials: Vec<Vec<Vec<BlochAoDerivativeMatrices>>>,
) -> Vec<Vec<BlochAoDerivativeMatrices>> {
    let mut out = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
    for partial in partials {
        for (dst_coord, src_coord) in out.iter_mut().zip(partial.iter()) {
            for (dst, src) in dst_coord.iter_mut().zip(src_coord.iter()) {
                for (d, s) in dst
                    .overlap_deriv_re
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.overlap_deriv_re.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .overlap_deriv_im
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.overlap_deriv_im.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .h0_deriv_re
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.h0_deriv_re.as_slice().iter())
                {
                    *d += *s;
                }
                for (d, s) in dst
                    .h0_deriv_im
                    .as_mut_slice()
                    .iter_mut()
                    .zip(src.h0_deriv_im.as_slice().iter())
                {
                    *d += *s;
                }
            }
        }
    }
    out
}

// pub(crate) for the module split
pub(crate) fn ao_derivative_worker_count(ntasks: usize) -> usize {
    if ntasks < 64 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    machine_parallelism().min(ntasks).max(1)
}

/// Cached logical-core count. `available_parallelism` is a syscall and these
/// worker counts are consulted once per calculation on every worker.
fn machine_parallelism() -> usize {
    static PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARALLELISM.get_or_init(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32)
    })
}

/// Worker count for the per-perturbation-column CPHF loops (metric-AES RHS, the
/// linear solves, response-density reconstruction). Unlike
/// [`ao_derivative_worker_count`], there is no large minimum-task threshold: each
/// column carries an `O(N_basis^2)` response build/solve, so even the handful of
/// columns of a small metal complex (where `N_basis` is large from the d shells)
/// is worth spreading across cores.
// pub(crate) for the module split
pub(crate) fn cphf_column_worker_count(ndim: usize) -> usize {
    if ndim < 2 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    machine_parallelism().min(ndim).max(1)
}

// pub(crate) for the module split
pub(crate) fn ao_derivative_tasks(
    system: &PeriodicSystem,
    basis: &BasisSet,
    cutoff: f64,
) -> Result<Vec<AoDerivativeTask>> {
    let mut tasks = Vec::new();
    if cutoff > 0.0 && cutoff.is_finite() {
        let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
        for atom in 0..system.atoms.len() {
            for &mu in &ao_by_atom[atom] {
                for &nu in &ao_by_atom[atom] {
                    tasks.push(AoDerivativeTask {
                        mu,
                        nu,
                        offset: ImageOffset::origin(),
                        translation: Vec3::zero(),
                    });
                }
            }
        }
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            for &mu in &ao_by_atom[pair.i] {
                for &nu in &ao_by_atom[pair.j] {
                    tasks.push(AoDerivativeTask {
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
                tasks.push(AoDerivativeTask {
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

fn accumulate_cartesian_ao_derivative_task(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        (
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_center_derivative(
        out,
        bra_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
    );
    add_center_derivative(
        out,
        ket_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
    );
    add_all_coordinate_scalar_derivative_matrices(
        out,
        task.mu,
        task.nu,
        moments[0],
        derivative_potential,
    );
    add_all_coordinate_cn_h0_derivative_matrices(
        out,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        basis,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
// pub(crate) for the module split
pub(crate) fn gamma_cartesian_cphf_rhs_vectors(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    orbital_energies: &[f64],
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    space: &CphfSpace,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let npairs = space.len();
    let cutoff = options.cutoff;
    if system.lattice.is_some() && !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "periodic CPHF RHS derivatives require a positive integral cutoff".to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, basis, cutoff)?;
    crate::profile::event("cphf.gamma_cartesian_rhs_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.gamma_cartesian_rhs_workers", workers);
    let rhs = if workers <= 1 {
        let mut rhs = zero_rhs_vectors(ndim, npairs);
        for &task in &tasks {
            accumulate_cartesian_cphf_rhs_task(
                &mut rhs,
                system,
                params,
                basis,
                mos,
                orbital_energies,
                coordination_numbers,
                options,
                derivative_potential,
                space,
                task,
            )?;
        }
        rhs
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(
            &tasks,
            chunk_size,
            |chunk| -> Result<Vec<Vec<f64>>> {
                let mut local = zero_rhs_vectors(ndim, npairs);
                for &task in chunk {
                    accumulate_cartesian_cphf_rhs_task(
                        &mut local,
                        system,
                        params,
                        basis,
                        mos,
                        orbital_energies,
                        coordination_numbers,
                        options,
                        derivative_potential,
                        space,
                        task,
                    )?;
                }
                Ok(local)
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        combine_rhs_partials(ndim, npairs, partials)
    };
    Ok(rhs)
}

// pub(crate) for the module split
pub(crate) fn zero_rhs_vectors(ndim: usize, npairs: usize) -> Vec<Vec<f64>> {
    (0..ndim).map(|_| vec![0.0; npairs]).collect()
}

// pub(crate) for the module split
pub(crate) fn combine_rhs_partials(
    ndim: usize,
    npairs: usize,
    partials: Vec<Vec<Vec<f64>>>,
) -> Vec<Vec<f64>> {
    let mut out = zero_rhs_vectors(ndim, npairs);
    for partial in partials {
        for (dst, src) in out.iter_mut().zip(partial.iter()) {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += *s;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn accumulate_cartesian_cphf_rhs_task(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    orbital_energies: &[f64],
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    space: &CphfSpace,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
        (
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_rhs_center_derivative(
        rhs,
        bra_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        mos,
        orbital_energies,
        space,
    );
    add_rhs_center_derivative(
        rhs,
        ket_atom,
        task.mu,
        task.nu,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        mos,
        orbital_energies,
        space,
    );
    add_all_coordinate_scalar_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        moments[0],
        derivative_potential,
        mos,
        orbital_energies,
        space,
    );
    add_all_coordinate_cn_h0_derivative_rhs(
        rhs,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        basis,
        mos,
        space,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_rhs_center_derivative(
    rhs: &mut [Vec<f64>],
    atom: usize,
    mu: usize,
    nu: usize,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    mos: &Matrix,
    orbital_energies: &[f64],
    space: &CphfSpace,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs[coord][pair_idx] += sym_mo * (-fock_deriv + orbital_energies[i] * ds[axis]);
        }
    }
}

fn aes_fock_pair_projection_derivative(
    aes: &AesPotentials,
    bra_atom: usize,
    ket_atom: usize,
    d_forward: &[Vec3; 10],
    d_reverse: &[Vec3; 10],
) -> Vec3 {
    d_forward[0] * (0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]))
        + (aes_moment_projection_derivative(aes, ket_atom, d_forward)
            + aes_moment_projection_derivative(aes, bra_atom, d_reverse))
            * 0.5
}

// pub(crate) for the module split
pub(crate) fn bloch_aes_fock_pair_projection_derivative(
    aes: &AesPotentials,
    bra_atom: usize,
    ket_atom: usize,
    d_forward: &[Vec3; 10],
    d_reverse: &[Vec3; 10],
) -> Vec3 {
    d_forward[0] * (0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]))
        + (aes_moment_projection_derivative(aes, ket_atom, d_forward)
            + aes_moment_projection_derivative(aes, bra_atom, d_reverse))
            * 0.5
}

fn aes_moment_projection_derivative(aes: &AesPotentials, atom: usize, d: &[Vec3; 10]) -> Vec3 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d[1] * dip.x
        + d[2] * dip.y
        + d[3] * dip.z
        + d[4] * q.xx
        + d[5] * q.xy
        + d[6] * q.yy
        + d[7] * q.xz
        + d[8] * q.yz
        + d[9] * q.zz
}

#[allow(clippy::too_many_arguments)]
fn add_center_derivative(
    out: &mut [AoDerivativeMatrices],
    atom: usize,
    mu: usize,
    nu: usize,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        out[coord].overlap_deriv[(mu, nu)] += ds[axis];
        out[coord].h0_deriv[(mu, nu)] += fock_deriv;
    }
}

fn add_all_coordinate_scalar_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    mu: usize,
    nu: usize,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, matrices) in out.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() > 1.0e-30 {
            matrices.h0_deriv[(mu, nu)] -= dscalar * overlap;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_cn_h0_derivative_matrices(
    out: &mut [AoDerivativeMatrices],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    basis: &BasisSet,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, matrices) in out.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() > 1.0e-30 {
            matrices.h0_deriv[(mu, nu)] += dh0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_scalar_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    mos: &Matrix,
    _orbital_energies: &[f64],
    space: &CphfSpace,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let rhs_factor = dscalar * overlap;
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs_coord[pair_idx] += sym_mo * rhs_factor;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_cn_h0_derivative_rhs(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    basis: &BasisSet,
    mos: &Matrix,
    space: &CphfSpace,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
            let sym_mo = 0.5 * (mos[(mu, i)] * mos[(nu, a)] + mos[(nu, i)] * mos[(mu, a)]);
            rhs_coord[pair_idx] += sym_mo * (-dh0);
        }
    }
    Ok(())
}
