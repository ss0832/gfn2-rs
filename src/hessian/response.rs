// SPDX-License-Identifier: GPL-3.0-or-later
//! Response kernels shared by the Gamma-point and Bloch CPHF Hessian
//! assemblies: shell-charge and multipole response projections, the AES
//! response potentials/Fock and cross terms, and the finite-difference
//! potential-derivative helpers the response solvers consume.

use crate::aes::ewald_aes_explicit_gradient;
use crate::basis::BasisSet;
// Only the (test-only) D4 potential-derivative FD oracle below still builds a
// D4 model here; production D4 potential derivatives are analytic and live in
// `super::d4_potential_deriv`.
#[cfg(test)]
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::electronic::{AoImageIntegralPair, ElectronicResult, KPointGradientBands};
use crate::error::{Gfn2Error, Result};
use crate::integrals::contracted_pair_with_derivatives;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, Gfn2PbcModel};
use crate::multipole::AtomicMultipole;
use crate::native_gradient::shell_resolved_ies_gradient_stress;
use crate::system::PeriodicSystem;

use super::symmetrize_matrix;
#[cfg(test)]
use super::DEFAULT_FD_STEP;

/// Cartesian derivatives of ONE image pair's ten GFN2 moment integrals.
///
/// `d_bra[k] = d <mu| r^k |nu> / dR_bra` and `d_ket[k] = d <mu| r^k |nu> /
/// dR_ket` (the ket-referenced moment centre moves with the ket atom), i.e.
/// exactly the second and third components of
/// [`contracted_pair_with_derivatives`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AoPairMomentDerivatives {
    pub(crate) d_bra: [Vec3; 10],
    pub(crate) d_ket: [Vec3; 10],
}

/// Build [`AoPairMomentDerivatives`] for every image pair, once.
///
/// These integrals are a property of the FROZEN geometry, not of the
/// perturbation column, yet every per-column response walk
/// (`gamma_response_shell_charges_from_image_pairs`,
/// `gamma_ao_scalar_derivative_ground_density_gradient`,
/// `gamma_aes_potential_ground_moment_gradient`,
/// `gamma_response_multipoles_from_image_pairs`) used to rebuild them from
/// scratch for each of the `3N` columns. That made the contracted-Gaussian
/// moment-derivative evaluation 窶・by far the most expensive thing in those
/// loops 窶・the dominant cost of the whole relaxed Hessian, at
/// `O(3N * N_pair * integral)`.
///
/// Evaluating them once drops that to `O(N_pair * integral)` plus a pure
/// `O(3N * N_pair)` contraction. The consumers read the cached values into the
/// very expressions they used to feed the freshly computed ones, in the same
/// order, so the assembled Hessian is bit-identical.
///
/// Memory is `O(N_pair)` (60 f64 per pair), shared read-only by the parallel
/// column workers.
pub(crate) fn precompute_gamma_pair_moment_derivatives(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
) -> Result<Vec<AoPairMomentDerivatives>> {
    use rayon::prelude::*;
    let _profile = crate::profile::scope("hessian.pair_moment_derivatives");
    let n = basis.len();
    let nat = system.atoms.len();
    for pair in image_pairs {
        if pair.mu >= n || pair.nu >= n || pair.bra_atom >= nat || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "AO pair moment-derivative image-pair index mismatch".to_string(),
            ));
        }
    }
    Ok(image_pairs
        .par_iter()
        .map(|pair| {
            let ao_mu = &basis.aos[pair.mu];
            let ao_nu = &basis.aos[pair.nu];
            let rmu = system.atoms[pair.bra_atom].position;
            let rnu = system.atoms[pair.ket_atom].position
                + system
                    .lattice
                    .as_ref()
                    .map(|lat| lat.translation(pair.offset))
                    .unwrap_or_else(Vec3::zero);
            let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            AoPairMomentDerivatives { d_bra, d_ket }
        })
        .collect())
}

/// Fetch pair `idx`'s moment derivatives from the shared cache, or rebuild them
/// (the pre-cache behaviour) when no cache was supplied.
fn pair_moment_derivatives(
    cache: Option<&[AoPairMomentDerivatives]>,
    idx: usize,
    system: &PeriodicSystem,
    basis: &BasisSet,
    pair: &AoImageIntegralPair,
) -> ([Vec3; 10], [Vec3; 10]) {
    if let Some(cache) = cache {
        let entry = cache[idx];
        return (entry.d_bra, entry.d_ket);
    }
    let ao_mu = &basis.aos[pair.mu];
    let ao_nu = &basis.aos[pair.nu];
    let rmu = system.atoms[pair.bra_atom].position;
    let rnu = system.atoms[pair.ket_atom].position
        + system
            .lattice
            .as_ref()
            .map(|lat| lat.translation(pair.offset))
            .unwrap_or_else(Vec3::zero);
    let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    (d_bra, d_ket)
}

/// Guard that a supplied moment-derivative cache matches the pair list.
fn validate_pair_derivative_cache(
    cache: Option<&[AoPairMomentDerivatives]>,
    image_pairs: &[AoImageIntegralPair],
) -> Result<()> {
    if let Some(cache) = cache {
        if cache.len() != image_pairs.len() {
            return Err(Gfn2Error::InvalidInput(
                "AO pair moment-derivative cache length mismatch".to_string(),
            ));
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn shell_kernel_product(kernel: &Matrix, shell_response: &[f64]) -> Result<Vec<f64>> {
    if kernel.rows() != shell_response.len() || kernel.cols() != shell_response.len() {
        return Err(Gfn2Error::InvalidInput(
            "SCC response kernel/vector dimension mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; shell_response.len()];
    for i in 0..kernel.rows() {
        for j in 0..kernel.cols() {
            out[i] += kernel[(i, j)] * shell_response[j];
        }
    }
    Ok(out)
}

// pub(crate) for the module split
#[cfg(test)]
pub(crate) fn gamma_response_shell_charges(
    basis: &crate::basis::BasisSet,
    overlap: &Matrix,
    density_response: &Matrix,
    ground_density: &Matrix,
    overlap_deriv: &Matrix,
) -> Result<Vec<f64>> {
    let n = basis.len();
    if overlap.rows() != n
        || overlap.cols() != n
        || density_response.rows() != n
        || density_response.cols() != n
        || ground_density.rows() != n
        || ground_density.cols() != n
        || overlap_deriv.rows() != n
        || overlap_deriv.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma CPHF shell response matrix shape mismatch".to_string(),
        ));
    }
    let mut shell_charges = vec![0.0_f64; basis.shells.len()];
    for nu in 0..n {
        let mut population = 0.0;
        for kappa in 0..n {
            population += density_response[(nu, kappa)] * overlap[(kappa, nu)];
        }
        shell_charges[basis.aos[nu].shell_index] -= population;
    }
    add_overlap_population_shell_response(
        basis,
        ground_density,
        overlap_deriv,
        &mut shell_charges,
    )?;
    Ok(shell_charges)
}

// pub(crate) for the module split
pub(crate) fn gamma_response_shell_charges_from_image_pairs(
    system: &PeriodicSystem,
    basis: &crate::basis::BasisSet,
    image_pairs: &[AoImageIntegralPair],
    coord: usize,
    density_response: &Matrix,
    ground_density: &Matrix,
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]). `None` keeps the
    // self-contained per-pair recompute for cold callers.
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<f64>> {
    let n = basis.len();
    if density_response.rows() != n
        || density_response.cols() != n
        || ground_density.rows() != n
        || ground_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma image-pair shell response matrix shape mismatch".to_string(),
        ));
    }
    validate_pair_derivative_cache(pair_derivs, image_pairs)?;
    let atom = coord / 3;
    let axis = coord % 3;
    if atom >= system.atoms.len() || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Gamma image-pair shell response coordinate out of range".to_string(),
        ));
    }
    let mut shell_charges = vec![0.0_f64; basis.shells.len()];
    for (idx, pair) in image_pairs.iter().enumerate() {
        let mu = pair.mu;
        let nu = pair.nu;
        if mu >= n || nu >= n || pair.ket_shell >= shell_charges.len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma image-pair shell response index mismatch".to_string(),
            ));
        }
        let density_pop = density_response[(nu, mu)] * pair.moments[0];
        // A pair that does not touch the perturbed atom contributes `d_overlap
        // = 0` 窶・the two `if`s below are both skipped 窶・so its (expensive)
        // moment-derivative integral is never read. Guarding the fetch leaves
        // the arithmetic below byte-for-byte unchanged and drops the per-column
        // integral work from every pair to only the pairs on the moving atom.
        let mut d_overlap = 0.0_f64;
        if pair.bra_atom == atom || pair.ket_atom == atom {
            let (d_bra, d_ket) = pair_moment_derivatives(pair_derivs, idx, system, basis, pair);
            if pair.bra_atom == atom {
                d_overlap += d_bra[0].to_array()[axis];
            }
            if pair.ket_atom == atom {
                d_overlap += d_ket[0].to_array()[axis];
            }
        }
        let metric_pop = ground_density[(nu, mu)] * d_overlap;
        shell_charges[pair.ket_shell] -= density_pop + metric_pop;
    }
    Ok(shell_charges)
}

// pub(crate) for the module split
pub(crate) fn gamma_response_multipoles_from_image_pairs(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    coord: usize,
    density_response: &Matrix,
    ground_density: &Matrix,
    // Precomputed explicit ground-density AO-multipole derivative term for this
    // column (see `precompute_gamma_aes_explicit_dm`). When `Some`, the per-column
    // `contracted_pair_with_derivatives` recompute is skipped and this is folded in
    // instead. `None` keeps the original self-contained recompute (cold callers).
    explicit_dm: Option<&[AtomicMultipole]>,
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]); only consulted on the
    // `explicit_dm.is_none()` route that still needs them.
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<AtomicMultipole>> {
    let _profile = crate::profile::scope("hess.evalcol.aes.multipoles");
    let n = basis.len();
    if density_response.rows() != n
        || density_response.cols() != n
        || ground_density.rows() != n
        || ground_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma image-pair AES response matrix shape mismatch".to_string(),
        ));
    }
    validate_pair_derivative_cache(pair_derivs, image_pairs)?;
    let nat = system.atoms.len();
    let atom = coord / 3;
    let axis = coord % 3;
    if atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Gamma image-pair AES response coordinate out of range".to_string(),
        ));
    }
    let mut multipoles = vec![AtomicMultipole::default(); nat];
    // Hoisted out of the pair loop: the diagnostic gate is a process-global env
    // read whose value cannot change inside one walk.
    let explicit_dm_disabled = std::env::var("GFN2_DIAG_NO_GAMMA_AES_EXPLICIT_DM").is_ok();
    for (idx, pair) in image_pairs.iter().enumerate() {
        let mu = pair.mu;
        let nu = pair.nu;
        if mu >= n || nu >= n || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "Gamma image-pair AES response index mismatch".to_string(),
            ));
        }
        let rho_response = density_response[(nu, mu)];
        accumulate_aes_response_moment(
            &mut multipoles,
            pair.ket_atom,
            rho_response,
            &pair.moments,
        )?;

        if explicit_dm.is_none()
            && !explicit_dm_disabled
            && (pair.bra_atom == atom || pair.ket_atom == atom)
        {
            let (d_bra, d_ket) = pair_moment_derivatives(pair_derivs, idx, system, basis, pair);
            let mut moments = [0.0_f64; 10];
            if pair.bra_atom == atom {
                for idx in 0..10 {
                    moments[idx] += vec_component(d_bra[idx], axis);
                }
            }
            if pair.ket_atom == atom {
                for idx in 0..10 {
                    moments[idx] += vec_component(d_ket[idx], axis);
                }
            }
            let rho_ground = ground_density[(nu, mu)];
            accumulate_aes_response_moment(&mut multipoles, pair.ket_atom, rho_ground, &moments)?;
        }
    }
    if let Some(edm) = explicit_dm {
        if edm.len() != nat {
            return Err(Gfn2Error::InvalidInput(
                "precomputed AES explicit-DM length mismatch".to_string(),
            ));
        }
        for (m, e) in multipoles.iter_mut().zip(edm.iter()) {
            *m = add_atomic_multipoles(*m, *e);
        }
    }
    for multipole in &mut multipoles {
        multipole.quadrupole = multipole.quadrupole.gfn2_traceless();
    }
    Ok(multipoles)
}

// pub(crate) for the module split
/// Precompute the explicit ground-density AO-multipole derivative contribution to
/// the Gamma AES response multipoles for every Cartesian perturbation column.
///
/// This term is `Sum_pairs(touching the perturbed atom) rho_ground * dM/dR`, which
/// depends only on the frozen geometry and ground-state density 窶・NOT on the
/// per-column density response. Evaluating it once removes the per-column
/// `contracted_pair_with_derivatives` recompute (each pair's integral derivatives
/// were otherwise recomputed once per touching column, ~6x). The returned
/// multipoles are NOT yet GFN2-traceless; `gamma_response_multipoles_from_image_pairs`
/// folds them in before tracelessing. Memory is `O(ndim * nat)`.
pub(crate) fn precompute_gamma_aes_explicit_dm(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_density: &Matrix,
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]).
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<Vec<AtomicMultipole>>> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut out = vec![vec![AtomicMultipole::default(); nat]; ndim];
    if std::env::var("GFN2_DIAG_NO_GAMMA_AES_EXPLICIT_DM").is_ok() {
        return Ok(out);
    }
    validate_pair_derivative_cache(pair_derivs, image_pairs)?;
    let n = basis.len();
    for (idx, pair) in image_pairs.iter().enumerate() {
        let mu = pair.mu;
        let nu = pair.nu;
        if mu >= n || nu >= n || pair.ket_atom >= nat || pair.bra_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "Gamma AES explicit-DM image-pair index mismatch".to_string(),
            ));
        }
        let rho_ground = ground_density[(nu, mu)];
        if rho_ground.abs() <= 1.0e-30 {
            continue;
        }
        let (d_bra, d_ket) = pair_moment_derivatives(pair_derivs, idx, system, basis, pair);
        for axis in 0..3 {
            accumulate_aes_response_moment_derivative(
                &mut out[pair.bra_atom * 3 + axis],
                pair.ket_atom,
                rho_ground,
                &d_bra,
                axis,
            )?;
            accumulate_aes_response_moment_derivative(
                &mut out[pair.ket_atom * 3 + axis],
                pair.ket_atom,
                rho_ground,
                &d_ket,
                axis,
            )?;
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn gamma_aes_response_fock_matrix_from_image_pairs(
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    aes: &crate::aes::AesPotentials,
) -> Result<Matrix> {
    let _profile = crate::profile::scope("hess.evalcol.aes.fock");
    let n = basis.len();
    let mut fock = Matrix::zeros(n, n);
    for pair in image_pairs {
        if pair.mu >= n || pair.nu >= n {
            return Err(Gfn2Error::InvalidInput(
                "Gamma AES response-Fock image-pair index mismatch".to_string(),
            ));
        }
        fock[(pair.mu, pair.nu)] -= aes_fock_pair_projection_value(aes, pair);
    }
    symmetrize_matrix(&mut fock);
    Ok(fock)
}

// pub(crate) for the module split
pub(crate) fn add_gamma_response_fock_energy_weighted(
    w_response: &mut Matrix,
    mos: &Matrix,
    occupations: &[f64],
    response_fock: &Matrix,
) -> Result<()> {
    let n = mos.rows();
    if mos.cols() != occupations.len()
        || w_response.rows() != n
        || w_response.cols() != n
        || response_fock.rows() != n
        || response_fock.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES response-Fock dW dimension mismatch".to_string(),
        ));
    }
    let occupied: Vec<usize> = (0..occupations.len())
        .filter(|&i| occupations[i] > 1.0e-8)
        .collect();
    if occupied.is_empty() {
        return Ok(());
    }
    // Occupied block of the MO coefficients, then the fold as two matrix
    // products. The element-wise form this replaces did one `O(nao^2)` MO
    // transform AND one `O(nao^2)` rank-one update per occupied pair, i.e.
    // `O(nocc^2 * nao^2)`. It was the single largest term of the 48-atom
    // Hessian (33.4 s of 41 s of column-worker time). This is the same sum with
    // the products grouped differently, so it agrees to floating-point
    // round-off rather than bit-for-bit.
    let mut c_occ = Matrix::zeros(n, occupied.len());
    for (col, &i) in occupied.iter().enumerate() {
        for mu in 0..n {
            c_occ[(mu, col)] = mos[(mu, i)];
        }
    }
    let c_occ_t = c_occ.transpose();
    let f_mo = c_occ_t.matmul(&response_fock.matmul(&c_occ)?)?;
    let nocc = occupied.len();
    let mut weights = Matrix::zeros(nocc, nocc);
    for (a, &i) in occupied.iter().enumerate() {
        for (b, &j) in occupied.iter().enumerate() {
            weights[(a, b)] = 0.5 * (occupations[i] + occupations[j]) * f_mo[(a, b)];
        }
    }
    let product = c_occ.matmul(&weights)?.matmul(&c_occ_t)?;
    for (dst, src) in w_response
        .as_mut_slice()
        .iter_mut()
        .zip(product.as_slice().iter())
    {
        *dst += *src;
    }
    Ok(())
}

/// Single MO matrix element `c_left^T A c_right`.
///
/// Production folds now build the whole occupied-occupied MO block with one
/// pair of matrix products (see `add_gamma_response_fock_energy_weighted`), so
/// this per-element form survives only as the straightforward reference the
/// CPHF regression tests check those blocks against.
#[cfg(test)]
pub(crate) fn gamma_mo_matrix_element(
    mos: &Matrix,
    operator: &Matrix,
    left: usize,
    right: usize,
) -> f64 {
    let n = mos.rows();
    let mut value = 0.0_f64;
    for mu in 0..n {
        for nu in 0..n {
            value += mos[(mu, left)] * operator[(mu, nu)] * mos[(nu, right)];
        }
    }
    value
}

// pub(crate) for the module split
#[cfg(test)]
pub(crate) fn add_overlap_population_shell_response(
    basis: &crate::basis::BasisSet,
    ground_density: &Matrix,
    overlap_deriv: &Matrix,
    shell_response: &mut [f64],
) -> Result<()> {
    let n = basis.len();
    if ground_density.rows() != n
        || ground_density.cols() != n
        || overlap_deriv.rows() != n
        || overlap_deriv.cols() != n
        || shell_response.len() != basis.shells.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "overlap-population shell response dimension mismatch".to_string(),
        ));
    }
    for nu in 0..n {
        let mut population_deriv = 0.0;
        for kappa in 0..n {
            population_deriv += ground_density[(nu, kappa)] * overlap_deriv[(kappa, nu)];
        }
        // q = q_ref - P S, so the metric part of dq is -P dS.
        shell_response[basis.aos[nu].shell_index] -= population_deriv;
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn shell_ies_cross_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    shell_response: &[f64],
    // The frozen-charge IES gradient `g(q)`, independent of `shell_response`. A
    // caller looping over the `3N` response columns builds it once with
    // [`shell_ies_base_gradient`]; the value is the same call with the same
    // arguments.
    base_gradient: Option<&[Vec3]>,
) -> Result<Vec<Vec3>> {
    if shell_response.len() != electronic.shell_charges.len() {
        return Err(Gfn2Error::InvalidInput(
            "SCC response shell charge dimension mismatch".to_string(),
        ));
    }
    if let Some(g) = base_gradient {
        if g.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "SCC response base-gradient atom count mismatch".to_string(),
            ));
        }
    }
    let base = &electronic.shell_charges;
    let combined = base
        .iter()
        .zip(shell_response.iter())
        .map(|(&q, &dq)| q + dq)
        .collect::<Vec<_>>();
    let g_combined = shell_resolved_ies_gradient_stress(
        system,
        model,
        &electronic.basis,
        &combined,
        model.cutoffs.scc_short_range,
    )?
    .gradient;
    let g_base = match base_gradient {
        Some(g) => g.to_vec(),
        None => shell_ies_base_gradient(system, model, electronic)?,
    };
    let g_response = shell_resolved_ies_gradient_stress(
        system,
        model,
        &electronic.basis,
        shell_response,
        model.cutoffs.scc_short_range,
    )?
    .gradient;
    let mut out = g_combined;
    for atom in 0..out.len() {
        out[atom] -= g_base[atom];
        out[atom] -= g_response[atom];
    }
    Ok(out)
}

/// The frozen (column-independent) half of [`shell_ies_cross_gradient`]: the
/// shell-resolved IES gradient of the converged reference charges alone.
// pub(crate) for the module split
pub(crate) fn shell_ies_base_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<Vec<Vec3>> {
    Ok(shell_resolved_ies_gradient_stress(
        system,
        model,
        &electronic.basis,
        &electronic.shell_charges,
        model.cutoffs.scc_short_range,
    )?
    .gradient)
}

/// D4 analogue of [`shell_ies_cross_gradient`]: the cross term between a CPHF
/// charge response `dq` and the geometry derivative of the D4 atomic potential,
///
/// ```text
///     sum_A dq_A * dV_A / dR ,        V_A = dE_D4 / dq_A .
/// ```
///
/// D4 is a charge-dependent AND geometry-dependent energy term with exactly the
/// same structure as the isotropic SCC, so the relaxed Hessian needs this cross
/// gradient for it too. It used to be missing: the response assembly called
/// [`shell_ies_cross_gradient`] (the IES half) but had no D4 counterpart, while
/// [`cphf_ao_scalar_potential_derivatives`] contributed only the TRANSPOSED
/// pairing `dV^D4_A/dR_col * dq_A/dR_row|_P`. Because the fixed-density block
/// holds the scalar potentials frozen (`hessian_pulay::direct_pulay_hessian`),
/// nothing else supplied `dV^D4_A/dR * dq_A`, so the deficit was a
/// step-INDEPENDENT (structural, not FD-truncation) residual against the central
/// FD of the analytic gradient: 2.00e-6 Eh/bohr^2 on
/// `examples/water_dimer_distorted.xyz`, and 6.2e-8 / 3.7e-7 / 7.0e-8 on
/// water / CO2 / NH3, where it had been mistaken for the FD floor. All four
/// PLATEAUED as the step shrank (dimer: 1.62e-6 at h=1e-3, 2.00e-6 at 1e-4,
/// 2.01e-6 at 3e-5), which is the fingerprint that identified it. With this term
/// the dimer is 1.77e-8 at 1e-4 and 1.59e-9 at 3e-5 窶・clean h^2 truncation down
/// to the roundoff floor 窶・and water/CO2/NH3 drop by an order of magnitude too.
/// The dimer showed it worst because the term scales with NON-BONDED dispersion.
///
/// `potential_derivatives` is
/// [`super::d4_potential_deriv::d4_atomic_potential_derivatives`] in its
/// `[coord][atom]` layout (`d V_atom / d R_coord` at frozen charges, covCN chain
/// included) 窶・the same quantity the CPHF right-hand side already consumes.
pub(crate) fn d4_potential_cross_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    potential_derivatives: &[Vec<f64>],
    shell_response: &[f64],
) -> Result<Vec<Vec3>> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if shell_response.len() != basis.shells.len() || potential_derivatives.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "D4 response cross-gradient dimension mismatch".to_string(),
        ));
    }
    // The D4 potential is atom-resolved and q_A is the sum over the shells of
    // atom A, so the shell-resolved response couples through its atom sum.
    let mut atom_response = vec![0.0_f64; nat];
    for (idx, shell) in basis.shells.iter().enumerate() {
        atom_response[shell.atom_index] += shell_response[idx];
    }
    let mut gradient = vec![Vec3::zero(); nat];
    for (atom, out) in gradient.iter_mut().enumerate() {
        let mut comps = [0.0_f64; 3];
        for (axis, comp) in comps.iter_mut().enumerate() {
            let row = &potential_derivatives[3 * atom + axis];
            if row.len() != nat {
                return Err(Gfn2Error::InvalidInput(
                    "D4 response cross-gradient atom count mismatch".to_string(),
                ));
            }
            *comp = atom_response
                .iter()
                .zip(row.iter())
                .map(|(dq, dv)| dq * dv)
                .sum();
        }
        *out = Vec3::new(comps[0], comps[1], comps[2]);
    }
    Ok(gradient)
}

// pub(crate) for the module split.
//
// Dead in a non-test build and live in a test one: the only caller is
// `hessian::tests`, which uses it as the partner-FD arbiter for the shell
// response. The `allow` says so rather than leaving a bare suppression that
// reads like an oversight.
#[allow(dead_code)]
pub(crate) fn scc_response_potential_ground_density_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_bands: &KPointGradientBands,
    shell_potential: &[f64],
) -> Result<Vec<Vec3>> {
    if shell_potential.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "SCC response-potential shell dimension mismatch".to_string(),
        ));
    }
    let mut gradient = vec![Vec3::zero(); system.atoms.len()];
    for pair in image_pairs {
        let rho = ground_bands
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        let ao_mu = &basis.aos[pair.mu];
        let ao_nu = &basis.aos[pair.nu];
        let a = pair.bra_atom;
        let b = pair.ket_atom;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let scalar = 0.5 * (shell_potential[pair.bra_shell] + shell_potential[pair.ket_shell]);
        gradient[a] -= d_bra[0] * (rho * scalar);
        gradient[b] -= d_ket[0] * (rho * scalar);
    }
    Ok(gradient)
}

// pub(crate) for the module split
pub(crate) fn ao_scalar_derivative_ground_density_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_bands: &KPointGradientBands,
    ao_scalar_derivative: &[f64],
) -> Result<Vec<Vec3>> {
    if ao_scalar_derivative.len() != basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "AO scalar-derivative dimension mismatch".to_string(),
        ));
    }
    let mut gradient = vec![Vec3::zero(); system.atoms.len()];
    for pair in image_pairs {
        let rho = ground_bands
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        let ao_mu = &basis.aos[pair.mu];
        let ao_nu = &basis.aos[pair.nu];
        let a = pair.bra_atom;
        let b = pair.ket_atom;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let scalar = 0.5 * (ao_scalar_derivative[pair.mu] + ao_scalar_derivative[pair.nu]);
        gradient[a] -= d_bra[0] * (rho * scalar);
        gradient[b] -= d_ket[0] * (rho * scalar);
    }
    Ok(gradient)
}

pub(crate) fn gamma_ao_scalar_derivative_ground_density_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_density: &Matrix,
    ao_scalar_derivative: &[f64],
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]).
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<Vec3>> {
    if ground_density.rows() != basis.len() || ground_density.cols() != basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma ground density dimension mismatch".to_string(),
        ));
    }
    if ao_scalar_derivative.len() != basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AO scalar-derivative dimension mismatch".to_string(),
        ));
    }
    validate_pair_derivative_cache(pair_derivs, image_pairs)?;
    let mut gradient = vec![Vec3::zero(); system.atoms.len()];
    for (idx, pair) in image_pairs.iter().enumerate() {
        let rho = ground_density[(pair.mu, pair.nu)];
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        let a = pair.bra_atom;
        let b = pair.ket_atom;
        let (d_bra, d_ket) = pair_moment_derivatives(pair_derivs, idx, system, basis, pair);
        let scalar = 0.5 * (ao_scalar_derivative[pair.mu] + ao_scalar_derivative[pair.nu]);
        gradient[a] -= d_bra[0] * (rho * scalar);
        gradient[b] -= d_ket[0] * (rho * scalar);
    }
    Ok(gradient)
}

// Two routines were removed here rather than kept behind an unexplained
// `#[allow(dead_code)]`: `scalar_derivative_direct_pulay_hessian_kpoints` (a
// column-by-column k-point Hessian assembly) and `scc_shell_response_gradient_fd`
// (a central-difference oracle for the SCC shell-response gradient). The
// compiler had proven neither had a single caller anywhere in the crate,
// including its tests, so removing them cannot change any result. An FD oracle
// that no test drives is not an oracle - it is unexercised code that rots
// against the routine it was written to check.

// pub(crate) for the module split
pub(crate) fn add_bloch_explicit_aes_moment_response(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_bands: &KPointGradientBands,
    coord: usize,
    multipoles: &mut [AtomicMultipole],
) -> Result<()> {
    let nat = system.atoms.len();
    if multipoles.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "AES explicit moment response atom count mismatch".to_string(),
        ));
    }
    let mut explicit = vec![AtomicMultipole::default(); nat];
    let atom = coord / 3;
    let axis = coord % 3;
    if atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "AES multipole response coordinate out of range".to_string(),
        ));
    }
    for pair in image_pairs {
        let rho = ground_bands
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        if pair.bra_atom != atom && pair.ket_atom != atom {
            continue;
        }
        let ao_mu = &basis.aos[pair.mu];
        let ao_nu = &basis.aos[pair.nu];
        let rmu = system.atoms[pair.bra_atom].position;
        let rnu = system.atoms[pair.ket_atom].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        // Ket-referenced CAMM moments assign to the ket atom: both the bra- and
        // ket-position derivatives of the moment contribute to the ket atom's
        // multipole (matches the Gamma `pair.ket_atom` convention); was bra_atom.
        if pair.bra_atom == atom {
            accumulate_aes_response_moment_derivative(
                &mut explicit,
                pair.ket_atom,
                rho,
                &d_bra,
                axis,
            )?;
        }
        if pair.ket_atom == atom {
            accumulate_aes_response_moment_derivative(
                &mut explicit,
                pair.ket_atom,
                rho,
                &d_ket,
                axis,
            )?;
        }
    }
    for (dst, mut add) in multipoles.iter_mut().zip(explicit.into_iter()) {
        add.quadrupole = add.quadrupole.gfn2_traceless();
        *dst = add_atomic_multipoles(*dst, add);
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn accumulate_aes_response_moment(
    multipoles: &mut [AtomicMultipole],
    atom: usize,
    rho: f64,
    moments: &[f64; 10],
) -> Result<()> {
    if atom >= multipoles.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES response multipole atom index out of range".to_string(),
        ));
    }
    if rho.abs() <= 1.0e-30 {
        return Ok(());
    }
    multipoles[atom].charge -= rho * moments[0];
    multipoles[atom].dipole.x -= rho * moments[1];
    multipoles[atom].dipole.y -= rho * moments[2];
    multipoles[atom].dipole.z -= rho * moments[3];
    multipoles[atom].quadrupole.xx -= rho * moments[4];
    multipoles[atom].quadrupole.xy -= rho * moments[5];
    multipoles[atom].quadrupole.yy -= rho * moments[6];
    multipoles[atom].quadrupole.xz -= rho * moments[7];
    multipoles[atom].quadrupole.yz -= rho * moments[8];
    multipoles[atom].quadrupole.zz -= rho * moments[9];
    Ok(())
}

fn accumulate_aes_response_moment_derivative(
    multipoles: &mut [AtomicMultipole],
    atom: usize,
    rho: f64,
    derivs: &[Vec3; 10],
    axis: usize,
) -> Result<()> {
    let mut moments = [0.0_f64; 10];
    for idx in 0..10 {
        moments[idx] = vec_component(derivs[idx], axis);
    }
    accumulate_aes_response_moment(multipoles, atom, rho, &moments)
}

fn vec_component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => unreachable!(),
    }
}

// pub(crate) for the module split
pub(crate) fn aes_multipole_cross_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    base: &[AtomicMultipole],
    response: &[AtomicMultipole],
    // The frozen-multipole gradient `g(base)`, which does not depend on
    // `response`. A caller that loops over the `3N` response columns should
    // build it once with [`aes_base_multipole_gradient`] and pass it here
    // instead of paying a third of this function's cost per column; the value
    // is the same call with the same arguments, so nothing moves.
    base_gradient: Option<&[Vec3]>,
) -> Result<Vec<Vec3>> {
    if base.len() != system.atoms.len() || response.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES multipole cross-gradient atom count mismatch".to_string(),
        ));
    }
    if let Some(g) = base_gradient {
        if g.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "AES multipole cross-gradient base-gradient atom count mismatch".to_string(),
            ));
        }
    }
    let combined = base
        .iter()
        .zip(response.iter())
        .map(|(&a, &b)| add_atomic_multipoles(a, b))
        .collect::<Vec<_>>();
    let combined_charged_cell = aes_cross_charged_cell(system, model, &combined);
    let g_combined = ewald_aes_explicit_gradient(
        system,
        &model.params,
        &combined,
        model.ewald,
        combined_charged_cell,
        model.cutoffs.aes,
    )?;
    let g_base = match base_gradient {
        Some(g) => g.to_vec(),
        None => aes_base_multipole_gradient(system, model, base)?,
    };
    let charged_cell = aes_cross_charged_cell(system, model, response);
    let g_response = ewald_aes_explicit_gradient(
        system,
        &model.params,
        response,
        model.ewald,
        charged_cell,
        model.cutoffs.aes,
    )?;
    let mut out = g_combined;
    for atom in 0..out.len() {
        out[atom] -= g_base[atom];
        out[atom] -= g_response[atom];
    }
    Ok(out)
}

/// The frozen (column-independent) half of [`aes_multipole_cross_gradient`]:
/// the explicit AES gradient of the reference multipoles alone.
// pub(crate) for the module split
pub(crate) fn aes_base_multipole_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    base: &[AtomicMultipole],
) -> Result<Vec<Vec3>> {
    ewald_aes_explicit_gradient(
        system,
        &model.params,
        base,
        model.ewald,
        model.pbc_electrostatics.charged_cell,
        model.cutoffs.aes,
    )
}

// pub(crate) for the module split
/// The direct `E(a+b) - E(a) - E(b)` cross energy: three Ewald AES sums.
///
/// Where a whole `ndim x ndim` block of these is needed, contract against a
/// single potential set instead ([`aes_cross_energy_from_potentials`]): that
/// is `O(N^3)` where filling a block with this is `O(N^4)`. One-off cross
/// energies still use this form, and it is the independent reference the fast
/// path is checked against.
pub(crate) fn aes_multipole_cross_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    a: &[AtomicMultipole],
    b: &[AtomicMultipole],
) -> Result<f64> {
    if a.len() != system.atoms.len() || b.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES multipole cross-energy atom count mismatch".to_string(),
        ));
    }
    let combined = a
        .iter()
        .zip(b.iter())
        .map(|(&left, &right)| add_atomic_multipoles(left, right))
        .collect::<Vec<_>>();
    let e_combined = crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        &combined,
        model.ewald,
        aes_cross_charged_cell(system, model, &combined),
        model.cutoffs.aes,
    )?
    .energy;
    let e_a = crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        a,
        model.ewald,
        aes_cross_charged_cell(system, model, a),
        model.cutoffs.aes,
    )?
    .energy;
    let e_b = crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        b,
        model.ewald,
        aes_cross_charged_cell(system, model, b),
        model.cutoffs.aes,
    )?
    .energy;
    Ok(e_combined - e_a - e_b)
}

/// The AES multipole potentials of one moment set - `T b` for the quadratic
/// form `E(M) = 1/2 M^T T M` that [`aes_multipole_cross_energy`] takes the
/// cross term of.
pub(crate) fn aes_multipole_potentials(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    moments: &[AtomicMultipole],
) -> Result<crate::aes::AesPotentials> {
    crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        moments,
        model.ewald,
        aes_cross_charged_cell(system, model, moments),
        model.cutoffs.aes,
    )
}

/// `a^T T b` from `a` and the potentials of `b`, i.e. the same number
/// [`aes_multipole_cross_energy`] returns - but without the three Ewald sums.
///
/// The AES energy is a quadratic form in the moments and its potentials are
/// `dE/dM`, so `E(a+b) - E(a) - E(b) = a . (T b) = a . pot_b`. Callers that
/// need a whole `ndim x ndim` block of cross energies therefore build `ndim`
/// potential sets and contract, instead of running `3 ndim^2` Ewald
/// evaluations: that is the difference between `O(N^4)` and `O(N^3)`.
///
/// Which moment basis to pair against is the whole subtlety here, and it is
/// not the one the caller holds. `AesPotentials::finish` runs the quadrupoles
/// through `gfn2_traceless`, so what comes back is `dE/dM_raw` - the gradient
/// with respect to the ten RAW AO moment components, before the xTB CAMM
/// projection `theta = 1.5 Q - 0.5 tr(Q) I`. That is the basis
/// `nn::hessian_exp_family::aes_component` pairs raw responses against, and
/// `aes_potentials_are_the_raw_moment_gradient` pins it slot by slot against a
/// finite difference. A caller's `AtomicMultipole` is already projected, so
/// contracting it directly would pair a theta with a raw-basis gradient.
///
/// The pre-image is what fixes it. `gfn2_traceless` is `1.5 * Id` on traceless
/// quadrupoles (its own trace term vanishes there), and every moment set that
/// reaches the AES kernel is traceless by construction, so `(2/3) theta` is the
/// raw moment whose projection is `theta`. Contracting that pre-image with the
/// raw-basis potential is the same plain packed sum production uses:
/// `aes_potential_basis_pre_image_is_two_thirds` pins the identity itself, and
/// `aes_cross_energy_from_potentials_matches_the_ewald_triple` pins the result.
///
/// Scalar and dipole slots need no correction - `finish` leaves them alone.
pub(crate) fn aes_cross_energy_from_potentials(
    a: &[AtomicMultipole],
    pot_b: &crate::aes::AesPotentials,
) -> f64 {
    // `gfn2_traceless` scales a traceless quadrupole by 3/2; undo it to land in
    // the raw basis the potentials are expressed in.
    const RAW_PRE_IMAGE: f64 = 2.0 / 3.0;
    let mut acc = 0.0;
    for (atom, m) in a.iter().enumerate() {
        acc += m.charge * pot_b.scalar[atom];
        acc += m.dipole.x * pot_b.dipole[atom].x
            + m.dipole.y * pot_b.dipole[atom].y
            + m.dipole.z * pot_b.dipole[atom].z;
        let (q, p) = (m.quadrupole, pot_b.quadrupole[atom]);
        acc += RAW_PRE_IMAGE
            * (q.xx * p.xx
                + q.xy * p.xy
                + q.yy * p.yy
                + q.xz * p.xz
                + q.yz * p.yz
                + q.zz * p.zz);
    }
    acc
}

// pub(crate) for the module split
pub(crate) fn gamma_aes_response_potential_ground_moment_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_density: &Matrix,
    model: &Gfn2PbcModel,
    response: &[AtomicMultipole],
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]).
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<Vec3>> {
    let n = basis.len();
    if ground_density.rows() != n || ground_density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES response-potential density shape mismatch".to_string(),
        ));
    }
    let potentials = crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        response,
        model.ewald,
        aes_cross_charged_cell(system, model, response),
        model.cutoffs.aes,
    )?;
    gamma_aes_potential_ground_moment_gradient(
        system,
        basis,
        image_pairs,
        ground_density,
        &potentials,
        pair_derivs,
    )
}

// pub(crate) for the module split
pub(crate) fn gamma_aes_pulay_potential_cross_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_density: &Matrix,
    base_multipoles: &[AtomicMultipole],
) -> Result<Matrix> {
    let ndim = 3 * system.atoms.len();
    let n = basis.len();
    if ground_density.rows() != n || ground_density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES Pulay cross Hessian density shape mismatch".to_string(),
        ));
    }
    if base_multipoles.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES Pulay cross Hessian multipole count mismatch".to_string(),
        ));
    }
    let zero_density = Matrix::zeros(n, n);
    let mut out = Matrix::zeros(ndim, ndim);
    // The moment derivatives below are geometry-only; build them once instead of
    // once per row (this walk is `3N x N_pair`).
    let pair_derivs = precompute_gamma_pair_moment_derivatives(system, basis, image_pairs)?;
    // Frozen half of the cross gradient 窶・one evaluation instead of 3N.
    let base_gradient = aes_base_multipole_gradient(system, model, base_multipoles)?;
    for row in 0..ndim {
        let metric_multipoles = gamma_response_multipoles_from_image_pairs(
            system,
            basis,
            image_pairs,
            row,
            &zero_density,
            ground_density,
            None,
            Some(&pair_derivs),
        )?;
        let gradient = aes_multipole_cross_gradient(
            system,
            model,
            base_multipoles,
            &metric_multipoles,
            Some(&base_gradient),
        )?;
        for atom in 0..system.atoms.len() {
            let comps = gradient[atom].to_array();
            for axis in 0..3 {
                out[(row, 3 * atom + axis)] = comps[axis];
            }
        }
    }
    symmetrize_matrix(&mut out);
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn bloch_aes_pulay_potential_cross_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_bands: &KPointGradientBands,
    base_multipoles: &[AtomicMultipole],
) -> Result<Matrix> {
    let ndim = 3 * system.atoms.len();
    if base_multipoles.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AES Pulay cross Hessian multipole count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    // Frozen half of the cross gradient 窶・one evaluation instead of 3N.
    let base_gradient = aes_base_multipole_gradient(system, model, base_multipoles)?;
    for row in 0..ndim {
        let mut metric_multipoles = vec![AtomicMultipole::default(); system.atoms.len()];
        add_bloch_explicit_aes_moment_response(
            system,
            basis,
            image_pairs,
            ground_bands,
            row,
            &mut metric_multipoles,
        )?;
        let gradient = aes_multipole_cross_gradient(
            system,
            model,
            base_multipoles,
            &metric_multipoles,
            Some(&base_gradient),
        )?;
        for atom in 0..system.atoms.len() {
            let comps = gradient[atom].to_array();
            for axis in 0..3 {
                // +comps (matching the validated Gamma path); the legacy -comps
                // is reachable via GFN2_DIAG_FLIP_BLOCH_AES_DIRECT_CROSS at the
                // call site.
                out[(row, 3 * atom + axis)] = comps[axis];
            }
        }
    }
    symmetrize_matrix(&mut out);
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn hermitize_complex_for_hessian(re: &mut Matrix, im: &mut Matrix) -> Result<()> {
    if re.rows() != re.cols() || im.rows() != im.cols() || re.rows() != im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex Hessian helper matrix shape mismatch".to_string(),
        ));
    }
    let n = re.rows();
    for i in 0..n {
        im[(i, i)] = 0.0;
        for j in (i + 1)..n {
            let r = 0.5 * (re[(i, j)] + re[(j, i)]);
            let z = 0.5 * (im[(i, j)] - im[(j, i)]);
            re[(i, j)] = r;
            re[(j, i)] = r;
            im[(i, j)] = z;
            im[(j, i)] = -z;
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn complex_trace_product(
    a_re: &Matrix,
    a_im: &Matrix,
    b_re: &Matrix,
    b_im: &Matrix,
) -> Result<f64> {
    if a_re.rows() != a_im.rows()
        || a_re.cols() != a_im.cols()
        || b_re.rows() != b_im.rows()
        || b_re.cols() != b_im.cols()
        || a_re.rows() != b_re.cols()
        || a_re.cols() != b_re.rows()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex Hessian trace-product matrix shape mismatch".to_string(),
        ));
    }
    let mut value = 0.0_f64;
    for i in 0..a_re.rows() {
        for j in 0..a_re.cols() {
            value += a_re[(i, j)] * b_re[(j, i)] - a_im[(i, j)] * b_im[(j, i)];
        }
    }
    Ok(value)
}

// pub(crate) for the module split
pub(crate) fn bloch_phase(kpoint: crate::kpoints::KPoint, offset: crate::lattice::ImageOffset) -> f64 {
    2.0 * std::f64::consts::PI
        * (kpoint.fractional[0] * offset.n[0] as f64
            + kpoint.fractional[1] * offset.n[1] as f64
            + kpoint.fractional[2] * offset.n[2] as f64)
}

fn gamma_aes_potential_ground_moment_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_density: &Matrix,
    potentials: &crate::aes::AesPotentials,
    // Shared geometry-only moment derivatives (see
    // [`precompute_gamma_pair_moment_derivatives`]).
    pair_derivs: Option<&[AoPairMomentDerivatives]>,
) -> Result<Vec<Vec3>> {
    let n = basis.len();
    if ground_density.rows() != n || ground_density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Gamma AES potential density shape mismatch".to_string(),
        ));
    }
    validate_pair_derivative_cache(pair_derivs, image_pairs)?;
    let mut gradient = vec![Vec3::zero(); system.atoms.len()];
    for (idx, pair) in image_pairs.iter().enumerate() {
        let rho = ground_density[(pair.nu, pair.mu)];
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        let a = pair.bra_atom;
        let b = pair.ket_atom;
        let (d_bra, d_ket) = pair_moment_derivatives(pair_derivs, idx, system, basis, pair);
        let aes_bra = density_multipole_projection_derivative(potentials, b, &d_bra);
        let aes_ket = density_multipole_projection_derivative(potentials, b, &d_ket);
        gradient[a] -= aes_bra * rho;
        gradient[b] -= aes_ket * rho;
    }
    Ok(gradient)
}

// pub(crate) for the module split
pub(crate) fn aes_response_potential_ground_moment_gradient(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_pairs: &[AoImageIntegralPair],
    ground_bands: &KPointGradientBands,
    model: &Gfn2PbcModel,
    response: &[AtomicMultipole],
) -> Result<Vec<Vec3>> {
    let potentials = crate::aes::ewald_aes_potentials(
        system,
        &model.params,
        response,
        model.ewald,
        aes_cross_charged_cell(system, model, response),
        model.cutoffs.aes,
    )?;
    let mut gradient = vec![Vec3::zero(); system.atoms.len()];
    for pair in image_pairs {
        let rho = ground_bands
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        if rho.abs() <= 1.0e-30 {
            continue;
        }
        let ao_mu = &basis.aos[pair.mu];
        let ao_nu = &basis.aos[pair.nu];
        let a = pair.bra_atom;
        let b = pair.ket_atom;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let (aes_bra, aes_ket) = if std::env::var("GFN2_DIAG_BLOCH_AES_PARTNER_FOCK_DERIV").is_ok()
        {
            let (_, d_rev_bra, d_rev_ket) =
                contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
            (
                bloch_aes_fock_pair_projection_derivative(&potentials, a, b, &d_bra, &d_rev_ket),
                bloch_aes_fock_pair_projection_derivative(&potentials, a, b, &d_ket, &d_rev_bra),
            )
        } else {
            // Ket-referenced CAMM moments project with the ket atom `b`
            // (matches the fixed Gamma-convention Bloch CAMM); was `a`.
            (
                density_multipole_projection_derivative(&potentials, b, &d_bra),
                density_multipole_projection_derivative(&potentials, b, &d_ket),
            )
        };
        gradient[a] -= aes_bra * rho;
        gradient[b] -= aes_ket * rho;
    }
    Ok(gradient)
}

fn aes_fock_pair_projection_value(
    aes: &crate::aes::AesPotentials,
    pair: &AoImageIntegralPair,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[pair.bra_atom] + aes.scalar[pair.ket_atom]) * pair.moments[0];
    let forward = aes_moment_projection_value(aes, pair.ket_atom, pair.moments);
    let reverse = aes_moment_projection_value(aes, pair.bra_atom, pair.reverse_moments);
    scalar + 0.5 * (forward + reverse)
}

// pub(crate) for the module split
pub(crate) fn bloch_aes_fock_pair_projection_value(
    aes: &crate::aes::AesPotentials,
    pair: &AoImageIntegralPair,
) -> f64 {
    // Ket-referenced CAMM convention (matches the validated Gamma
    // `aes_fock_pair_projection_value`): the forward (ket-referenced) moments
    // project with the ket atom and the reverse (bra-referenced) moments with the
    // bra atom.  Was forward->bra / reverse->ket for the old bra-assigned CAMM.
    let scalar = 0.5 * (aes.scalar[pair.bra_atom] + aes.scalar[pair.ket_atom]) * pair.moments[0];
    let forward = aes_moment_projection_value(aes, pair.ket_atom, pair.moments);
    let reverse = aes_moment_projection_value(aes, pair.bra_atom, pair.reverse_moments);
    scalar + 0.5 * (forward + reverse)
}

fn aes_moment_projection_value(
    aes: &crate::aes::AesPotentials,
    atom: usize,
    moments: [f64; 10],
) -> f64 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    dip.x * moments[1]
        + dip.y * moments[2]
        + dip.z * moments[3]
        + q.xx * moments[4]
        + q.xy * moments[5]
        + q.yy * moments[6]
        + q.xz * moments[7]
        + q.yz * moments[8]
        + q.zz * moments[9]
}

fn bloch_aes_fock_pair_projection_derivative(
    aes: &crate::aes::AesPotentials,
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
pub(crate) fn density_multipole_projection_derivative(
    aes: &crate::aes::AesPotentials,
    atom: usize,
    d: &[Vec3; 10],
) -> Vec3 {
    d[0] * aes.scalar[atom] + aes_moment_projection_derivative(aes, atom, d)
}

fn aes_moment_projection_derivative(
    aes: &crate::aes::AesPotentials,
    atom: usize,
    d: &[Vec3; 10],
) -> Vec3 {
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

// pub(crate) for the module split
pub(crate) fn aes_cross_charged_cell(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
) -> ChargedCellTreatment {
    if multipoles.iter().map(|m| m.charge).sum::<f64>().abs() > 1.0e-8
        && model.pbc_electrostatics.charged_cell == ChargedCellTreatment::Reject
        && system.lattice.is_some()
    {
        ChargedCellTreatment::UniformNeutralizingBackground
    } else {
        model.pbc_electrostatics.charged_cell
    }
}

fn add_atomic_multipoles(a: AtomicMultipole, b: AtomicMultipole) -> AtomicMultipole {
    let mut out = a;
    out.charge += b.charge;
    out.dipole += b.dipole;
    out.quadrupole.xx += b.quadrupole.xx;
    out.quadrupole.xy += b.quadrupole.xy;
    out.quadrupole.yy += b.quadrupole.yy;
    out.quadrupole.xz += b.quadrupole.xz;
    out.quadrupole.yz += b.quadrupole.yz;
    out.quadrupole.zz += b.quadrupole.zz;
    out
}

// pub(crate) for the module split
pub(crate) fn subtract_atomic_multipoles(a: AtomicMultipole, b: AtomicMultipole) -> AtomicMultipole {
    let mut out = a;
    out.charge -= b.charge;
    out.dipole -= b.dipole;
    out.quadrupole.xx -= b.quadrupole.xx;
    out.quadrupole.xy -= b.quadrupole.xy;
    out.quadrupole.yy -= b.quadrupole.yy;
    out.quadrupole.xz -= b.quadrupole.xz;
    out.quadrupole.yz -= b.quadrupole.yz;
    out.quadrupole.zz -= b.quadrupole.zz;
    out
}

pub(crate) fn cphf_ao_scalar_potential_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let nao = electronic.basis.len();
    let nshell = electronic.basis.shells.len();
    let mut out = vec![vec![0.0_f64; nao]; ndim];
    let mut unit_shell = vec![0.0_f64; nshell];
    let mut charged_model;
    let derivative_model = if system.lattice.is_some()
        && model.pbc_electrostatics.charged_cell == ChargedCellTreatment::Reject
    {
        charged_model = model.clone();
        charged_model.pbc_electrostatics.charged_cell =
            ChargedCellTreatment::UniformNeutralizingBackground;
        &charged_model
    } else {
        model
    };
    for shell_idx in 0..nshell {
        unit_shell.fill(0.0);
        unit_shell[shell_idx] = 1.0;
        let grad =
            shell_ies_cross_gradient(system, derivative_model, electronic, &unit_shell, None)?;
        let shell = &electronic.basis.shells[shell_idx];
        for (atom, g) in grad.iter().enumerate() {
            let comps = g.to_array();
            for axis in 0..3 {
                let coord = 3 * atom + axis;
                for ao in shell.first_ao..(shell.first_ao + shell.nao) {
                    out[coord][ao] = comps[axis];
                }
            }
        }
    }
    if include_d4 {
        // Fully analytic d^2 E_D4 / dq dR (molecular and periodic); see
        // `super::d4_potential_deriv`.
        let d4_derivatives =
            super::d4_potential_deriv::d4_atomic_potential_derivatives(system, model, electronic)?;
        for coord in 0..ndim {
            for (ao_idx, ao) in electronic.basis.aos.iter().enumerate() {
                out[coord][ao_idx] += d4_derivatives[coord][ao.atom_index];
            }
        }
    }
    Ok(out)
}

pub(crate) fn cphf_aes_potential_derivatives_fd(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    multipoles: &[AtomicMultipole],
    step: f64,
) -> Result<Vec<crate::aes::AesPotentials>> {
    if !(step.is_finite() && step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "AES potential derivative FD step must be positive".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    let mut out = Vec::with_capacity(ndim);
    for coord in 0..ndim {
        let eval = |delta: f64| -> Result<crate::aes::AesPotentials> {
            let mut displaced = system.clone();
            shift_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            crate::aes::ewald_aes_potentials(
                &displaced,
                &model.params,
                multipoles,
                model.ewald,
                aes_cross_charged_cell(&displaced, model, multipoles),
                model.cutoffs.aes,
            )
        };
        let p2 = eval(2.0 * step)?;
        let p1 = eval(step)?;
        let m1 = eval(-step)?;
        let m2 = eval(-2.0 * step)?;
        out.push(aes_potential_five_point(&p2, &p1, &m1, &m2, step)?);
    }
    Ok(out)
}

fn aes_potential_five_point(
    p2: &crate::aes::AesPotentials,
    p1: &crate::aes::AesPotentials,
    m1: &crate::aes::AesPotentials,
    m2: &crate::aes::AesPotentials,
    step: f64,
) -> Result<crate::aes::AesPotentials> {
    if p2.scalar.len() != p1.scalar.len()
        || p2.scalar.len() != m1.scalar.len()
        || p2.scalar.len() != m2.scalar.len()
        || p2.dipole.len() != p1.dipole.len()
        || p2.dipole.len() != m1.dipole.len()
        || p2.dipole.len() != m2.dipole.len()
        || p2.quadrupole.len() != p1.quadrupole.len()
        || p2.quadrupole.len() != m1.quadrupole.len()
        || p2.quadrupole.len() != m2.quadrupole.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "AES potential derivative dimension mismatch".to_string(),
        ));
    }
    let scale = 1.0 / (12.0 * step);
    let nat = p2.scalar.len();
    let mut out = crate::aes::AesPotentials::zeros(nat);
    for atom in 0..nat {
        out.scalar[atom] = (-p2.scalar[atom] + 8.0 * p1.scalar[atom] - 8.0 * m1.scalar[atom]
            + m2.scalar[atom])
            * scale;
        out.dipole[atom] = (p2.dipole[atom] * -1.0 + p1.dipole[atom] * 8.0 - m1.dipole[atom] * 8.0
            + m2.dipole[atom])
            * scale;
        out.quadrupole[atom].xx = (-p2.quadrupole[atom].xx + 8.0 * p1.quadrupole[atom].xx
            - 8.0 * m1.quadrupole[atom].xx
            + m2.quadrupole[atom].xx)
            * scale;
        out.quadrupole[atom].xy = (-p2.quadrupole[atom].xy + 8.0 * p1.quadrupole[atom].xy
            - 8.0 * m1.quadrupole[atom].xy
            + m2.quadrupole[atom].xy)
            * scale;
        out.quadrupole[atom].yy = (-p2.quadrupole[atom].yy + 8.0 * p1.quadrupole[atom].yy
            - 8.0 * m1.quadrupole[atom].yy
            + m2.quadrupole[atom].yy)
            * scale;
        out.quadrupole[atom].xz = (-p2.quadrupole[atom].xz + 8.0 * p1.quadrupole[atom].xz
            - 8.0 * m1.quadrupole[atom].xz
            + m2.quadrupole[atom].xz)
            * scale;
        out.quadrupole[atom].yz = (-p2.quadrupole[atom].yz + 8.0 * p1.quadrupole[atom].yz
            - 8.0 * m1.quadrupole[atom].yz
            + m2.quadrupole[atom].yz)
            * scale;
        out.quadrupole[atom].zz = (-p2.quadrupole[atom].zz + 8.0 * p1.quadrupole[atom].zz
            - 8.0 * m1.quadrupole[atom].zz
            + m2.quadrupole[atom].zz)
            * scale;
    }
    out.energy = (-p2.energy + 8.0 * p1.energy - 8.0 * m1.energy + m2.energy) * scale;
    out.pair_energy =
        (-p2.pair_energy + 8.0 * p1.pair_energy - 8.0 * m1.pair_energy + m2.pair_energy) * scale;
    out.onsite_polarization_energy = (-p2.onsite_polarization_energy
        + 8.0 * p1.onsite_polarization_energy
        - 8.0 * m1.onsite_polarization_energy
        + m2.onsite_polarization_energy)
        * scale;
    Ok(out)
}

/// Five-point finite difference of the D4 atomic potential. Superseded in
/// production by the analytic [`super::d4_potential_deriv`] path (molecular and
/// periodic alike) and kept as its validation oracle.
#[cfg(test)]
pub(crate) fn d4_atomic_potential_derivatives_fd(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let nat = system.atoms.len();
    let step = DEFAULT_FD_STEP;
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    let d4 = D4SelfConsistent::new(d4_opts);
    let mut out = vec![vec![0.0_f64; nat]; ndim];
    for coord in 0..ndim {
        let eval = |delta: f64| -> Result<Vec<f64>> {
            let mut displaced = system.clone();
            shift_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            Ok(d4
                .energy_and_potential(&displaced, &model.params, &electronic.atomic_charges)?
                .atomic_potential)
        };
        let p2 = eval(2.0 * step)?;
        let p1 = eval(step)?;
        let m1 = eval(-step)?;
        let m2 = eval(-2.0 * step)?;
        for atom in 0..nat {
            out[coord][atom] =
                (-p2[atom] + 8.0 * p1[atom] - 8.0 * m1[atom] + m2[atom]) / (12.0 * step);
        }
    }
    Ok(out)
}

fn shift_axis(v: &mut Vec3, axis: usize, delta: f64) {
    match axis {
        0 => v.x += delta,
        1 => v.y += delta,
        2 => v.z += delta,
        _ => unreachable!(),
    }
}
