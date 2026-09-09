// SPDX-License-Identifier: GPL-3.0-or-later
//! Pieces shared by every SCC path: the AO image-pair integral cache, the
//! shell-resolved SCC kernel and its energies/potentials, the H0 and Fock
//! builders, Mulliken/CAMM extraction, level shifting, and the charge-space
//! DIIS/Broyden/trust-region mixing helpers.

use crate::aes::AesPotentials;
#[cfg(test)]
use crate::basis::BasisOptions;
use crate::basis::{BasisSet, BasisShell, EV_TO_HARTREE};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair, contracted_pair_bound, IntegralMatrices, IntegralOptions};
use crate::lattice::ImageOffset;
use crate::linalg::{column_weighted_gram, matrix_vector_product, row_gram, Matrix};
use crate::math::Vec3;
#[cfg(test)]
use crate::model::Gfn2PbcModel;
use crate::model::{
    klopman_ohno_gamma, ChargedCellTreatment, ElectrostaticBoundary, PeriodicElectrostatics,
};
use crate::multipole::{AtomicMultipole, Quadrupole};
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::system::{PeriodicSystem, ANGSTROM_TO_BOHR};
use std::thread;

use super::{ElectronicOptions, MullikenAnalysis, DIST_EPS, H0_WEXP, NEUTRAL_EPS};

#[derive(Clone, Copy, Debug)]
pub(crate) struct AoImageIntegralPair {
    pub(crate) mu: usize,
    pub(crate) nu: usize,
    pub(crate) bra_atom: usize,
    pub(crate) ket_atom: usize,
    pub(crate) bra_shell: usize,
    pub(crate) ket_shell: usize,
    pub(crate) offset: ImageOffset,
    pub(crate) moments: [f64; 10],
    pub(crate) reverse_moments: [f64; 10],
    /// Precomputed image-resolved H0 factor.  For a diagonal home-cell AO this is
    /// the overlap multiplier of H_・趣ｽｼ・趣ｽｼ; otherwise H0 = h0_prefactor*(H_・趣ｽｼ・趣ｽｼ+H_・趣ｽｽ・趣ｽｽ).
    pub(crate) h0_prefactor: f64,
    pub(crate) h0_diagonal_home: bool,
}

impl AoImageIntegralPair {
    #[inline]
    // pub(crate) for the module split
    pub(crate) fn h0_pair(self, hdiag: &[f64]) -> f64 {
        if self.h0_diagonal_home {
            self.h0_prefactor * hdiag[self.mu]
        } else {
            self.h0_prefactor * (hdiag[self.mu] + hdiag[self.nu])
        }
    }
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct ShellSccKernel {
    pub(crate) matrix: Matrix,
    neutral_total_required: bool,
    /// Per-shell reference-atom column of the FULL Ewald geometry matrix
    /// (`M_full[atom(shell)][reference]`), present only for the 3D neutral kernel.
    /// The neutral-difference kernel matrix equals `M_full[i][j] - M_full[i][ref]`,
    /// so for a charged cell `kernel*q` is short by `M_full[i][ref]*sum(q)` plus the
    /// uniform neutralizing background. Recovering those two terms keeps the neutral
    /// kernel matrix (and hence every neutral-cell result) bit-for-bit unchanged while
    /// letting charged cells reuse the fast O(n^2) kernel.
    charged_correction: Option<Vec<f64>>,
    volume: f64,
    alpha: f64,
    pbc: PeriodicElectrostatics,
}

impl ShellSccKernel {
    fn try_apply(&self, shell_charges: &[f64]) -> Option<Result<Vec<f64>>> {
        if self.matrix.rows() != shell_charges.len() || self.matrix.cols() != shell_charges.len() {
            return Some(Err(Gfn2Error::InvalidInput(
                "shell SCC kernel dimension mismatch".to_string(),
            )));
        }
        let total: f64 = shell_charges.iter().sum();
        if self.neutral_total_required && total.abs() > NEUTRAL_EPS {
            // Charged periodic cell. Only the uniform neutralizing-background policy
            // has the closed-form correction below; any other policy (e.g. Reject)
            // must take the validating direct path, so fall through to `None`.
            let refcol = match self.charged_correction.as_ref() {
                Some(c) if c.len() == shell_charges.len() => c,
                _ => return None,
            };
            let bg =
                crate::ko_ewald::background_potential(total, self.volume, self.alpha, self.pbc);
            if bg == 0.0 {
                return None;
            }
            let mut pot = match matrix_vector_product(&self.matrix, shell_charges) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            for (v, &rc) in pot.iter_mut().zip(refcol.iter()) {
                *v += rc * total + bg;
            }
            return Some(Ok(pot));
        }
        Some(matrix_vector_product(&self.matrix, shell_charges))
    }

    fn try_energy(&self, shell_charges: &[f64]) -> Option<Result<f64>> {
        let pot = match self.try_apply(shell_charges)? {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        Some(Ok(0.5
            * shell_charges
                .iter()
                .zip(pot.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>()))
    }
}

fn tuple_to_array(pair: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)) -> [f64; 10] {
    [
        pair.0, pair.1, pair.2, pair.3, pair.4, pair.5, pair.6, pair.7, pair.8, pair.9,
    ]
}

// pub(crate) for the module split
pub(crate) fn array_to_tuple(pair: [f64; 10]) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    (
        pair[0], pair[1], pair[2], pair[3], pair[4], pair[5], pair[6], pair[7], pair[8], pair[9],
    )
}

fn moment_array_norm(pair: &[f64; 10]) -> f64 {
    pair.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// Image-resolved AO overlap and ket-centered moment integrals.
///
/// The gamma-point Hamiltonian cannot be reconstructed exactly by multiplying a
/// summed overlap matrix with a single minimum-image H0 prefactor: the GFN2 H0
/// polynomial and CN-dependent diagonal terms are applied per AO image pair.
/// This cache therefore stores every retained AO/image contribution once and is
/// reused for gamma and k-point SCF builds.
pub(crate) fn precompute_ao_image_integral_pairs(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    options: IntegralOptions,
) -> Result<Vec<AoImageIntegralPair>> {
    let cutoff = options.cutoff;
    if system.lattice.is_some() && (cutoff <= 0.0 || !cutoff.is_finite()) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO image integral build requires a positive finite --integral-cutoff"
                .to_string(),
        ));
    }
    let screening_threshold = options.screening_threshold.max(0.0);
    let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
    let mut pairs = Vec::new();

    // On-site AO blocks in the home cell are always required.  A pure atom-pair
    // list intentionally skips origin self-pairs, so these blocks have to be
    // added explicitly before enumerating inter-site and periodic self-image
    // blocks.
    for atom in 0..system.atoms.len() {
        push_ao_image_block(
            system,
            params,
            basis,
            &ao_by_atom[atom],
            &ao_by_atom[atom],
            ImageOffset::origin(),
            Vec3::zero(),
            screening_threshold,
            &mut pairs,
        )?;
    }

    // The previous implementation tested every AO pair against every retained
    // image. That was exact but scaled as O(Nao^2 Nimage). The cutoff is a
    // centre-distance criterion, so enumerating atom/image pairs first and then
    // expanding only the corresponding AO blocks is algebraically identical to
    // the old filter while avoiding most rejected AO pairs in large cells.
    // Collect the directed atom/image pairs first, then build their AO integral
    // blocks in parallel. Each block is independent; for a small unit cell with a
    // large integral cutoff this enumeration dominates the SCF setup (and is paid
    // once per k-point in the non-Gamma path), so threading it is a direct win.
    let mut directed: Vec<(usize, usize, ImageOffset, Vec3)> = Vec::new();
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        directed.push((pair.i, pair.j, pair.offset, pair.translation));
        Ok(())
    })?;
    let workers = kpoint_pulay_worker_count(directed.len());
    if workers <= 1 {
        for &(i, j, offset, translation) in &directed {
            push_ao_image_block(
                system,
                params,
                basis,
                &ao_by_atom[i],
                &ao_by_atom[j],
                offset,
                translation,
                screening_threshold,
                &mut pairs,
            )?;
        }
    } else {
        let chunk = (directed.len() + workers - 1) / workers;
        let ao_by_atom_ref = &ao_by_atom;
        // rayon's PERSISTENT pool, not `std::thread::scope`.
        //
        // This runs once per structure evaluation, and the worker count kicks
        // in at 64 directed pairs - roughly any molecule of eight atoms or
        // more. Spawning a fresh set of OS threads that often is not merely
        // wasteful: thread creation and teardown take process-wide locks in
        // the OS, so concurrent callers serialize on them. With many small
        // structures in flight (the NN trainer evaluating a dataset across a
        // rayon pool) that alone made the workload run SLOWER at four threads
        // than at one. Measured on the prenormalize energies phase, 500 items:
        // 67.2 s at one thread, 76.5 s at four, 99.9 s at eight - while the
        // same work as four separate single-threaded PROCESSES ran at nearly
        // four times the throughput, which is what pinned the cost to the
        // process rather than the machine.
        //
        // Same chunking and the same in-order merge as before (rayon's
        // `collect` preserves order), so the pair list is bit-identical.
        let partials: Vec<Result<Vec<AoImageIntegralPair>>> = {
            use rayon::prelude::*;
            directed
                .par_chunks(chunk)
                .map(|part| -> Result<Vec<AoImageIntegralPair>> {
                    let mut local = Vec::new();
                    for &(i, j, offset, translation) in part {
                        push_ao_image_block(
                            system,
                            params,
                            basis,
                            &ao_by_atom_ref[i],
                            &ao_by_atom_ref[j],
                            offset,
                            translation,
                            screening_threshold,
                            &mut local,
                        )?;
                    }
                    Ok(local)
                })
                .collect()
        };
        for part in partials {
            pairs.extend(part?);
        }
    }

    pairs.sort_by(|a, b| {
        a.offset
            .n
            .cmp(&b.offset.n)
            .then_with(|| a.mu.cmp(&b.mu))
            .then_with(|| a.nu.cmp(&b.nu))
    });
    Ok(pairs)
}

fn ao_indices_by_atom(natoms: usize, basis: &BasisSet) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); natoms];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= natoms {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but the system has {natoms} atoms",
                ao.atom_index
            )));
        }
        out[ao.atom_index].push(idx);
    }
    Ok(out)
}

fn push_ao_image_block(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mu_list: &[usize],
    nu_list: &[usize],
    offset: ImageOffset,
    translation: Vec3,
    screening_threshold: f64,
    out: &mut Vec<AoImageIntegralPair>,
) -> Result<()> {
    for &mu in mu_list {
        let rmu = system.atoms[basis.aos[mu].atom_index].position;
        for &nu in nu_list {
            let rnu = system.atoms[basis.aos[nu].atom_index].position + translation;
            if screening_threshold > 0.0
                && contracted_pair_bound(&basis.aos[mu], &basis.aos[nu], rmu, rnu, 2)
                    < screening_threshold
            {
                continue;
            }
            let moments = tuple_to_array(contracted_pair(&basis.aos[mu], &basis.aos[nu], rmu, rnu));
            if moment_array_norm(&moments) < 1.0e-18 {
                continue;
            }
            let reverse_moments = reverse_moments_from_forward(moments, rnu - rmu);
            let (h0_prefactor, h0_diagonal_home) =
                h0_prefactor_for_image_pair(params, system, basis, mu, nu, offset, moments[0])?;
            out.push(AoImageIntegralPair {
                mu,
                nu,
                bra_atom: basis.aos[mu].atom_index,
                ket_atom: basis.aos[nu].atom_index,
                bra_shell: basis.aos[mu].shell_index,
                ket_shell: basis.aos[nu].shell_index,
                offset,
                moments,
                reverse_moments,
                h0_prefactor,
                h0_diagonal_home,
            });
        }
    }
    Ok(())
}

#[inline]
fn reverse_moments_from_forward(m: [f64; 10], delta: Vec3) -> [f64; 10] {
    // `contracted_pair(mu,nu,R_mu,R_nu)` stores ket-centered moments around R_nu.
    // The reverse AES projection needs <nu|(r-R_mu)^n|mu>, which is the same real
    // integral recentered from R_nu to R_mu.  Recentring is exact and avoids a
    // second contracted Gaussian moment evaluation for every retained AO/image pair.
    let s = m[0];
    let dx = m[1];
    let dy = m[2];
    let dz = m[3];
    let ax = delta.x;
    let ay = delta.y;
    let az = delta.z;
    [
        s,
        dx + ax * s,
        dy + ay * s,
        dz + az * s,
        m[4] + 2.0 * ax * dx + ax * ax * s,
        m[5] + ax * dy + ay * dx + ax * ay * s,
        m[6] + 2.0 * ay * dy + ay * ay * s,
        m[7] + ax * dz + az * dx + ax * az * s,
        m[8] + ay * dz + az * dy + ay * az * s,
        m[9] + 2.0 * az * dz + az * az * s,
    ]
}

// pub(crate) for the module split
pub(crate) fn integral_matrices_from_image_pairs(n: usize, pairs: &[AoImageIntegralPair]) -> IntegralMatrices {
    let mut out = IntegralMatrices {
        overlap: Matrix::zeros(n, n),
        dipole_x: Matrix::zeros(n, n),
        dipole_y: Matrix::zeros(n, n),
        dipole_z: Matrix::zeros(n, n),
        quad_xx: Matrix::zeros(n, n),
        quad_xy: Matrix::zeros(n, n),
        quad_yy: Matrix::zeros(n, n),
        quad_xz: Matrix::zeros(n, n),
        quad_yz: Matrix::zeros(n, n),
        quad_zz: Matrix::zeros(n, n),
    };
    for p in pairs {
        let mu = p.mu;
        let nu = p.nu;
        let m = p.moments;
        out.overlap[(mu, nu)] += m[0];
        out.dipole_x[(mu, nu)] += m[1];
        out.dipole_y[(mu, nu)] += m[2];
        out.dipole_z[(mu, nu)] += m[3];
        out.quad_xx[(mu, nu)] += m[4];
        out.quad_xy[(mu, nu)] += m[5];
        out.quad_yy[(mu, nu)] += m[6];
        out.quad_xz[(mu, nu)] += m[7];
        out.quad_yz[(mu, nu)] += m[8];
        out.quad_zz[(mu, nu)] += m[9];
    }
    out
}

// pub(crate) for the module split
pub(crate) fn build_h0_gamma_with_cn_from_image_pairs(
    basis: &BasisSet,
    pairs: &[AoImageIntegralPair],
    coordination: Option<&[f64]>,
) -> Result<Matrix> {
    let n = basis.len();
    let mut h = Matrix::zeros(n, n);
    let hdiag = ao_hdiag_values_with_cn(basis, coordination)?;
    for p in pairs {
        h[(p.mu, p.nu)] += p.h0_pair(&hdiag);
    }
    symmetrize_real_matrix(&mut h);
    Ok(h)
}

fn symmetrize_real_matrix(m: &mut Matrix) {
    let n = m.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
    }
}

fn h0_prefactor_for_image_pair(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
) -> Result<(f64, bool)> {
    if mu == nu && offset.is_origin() {
        return Ok((overlap, true));
    }
    let smu = basis.shell_of_ao(mu);
    let snu = basis.shell_of_ao(nu);
    let k = h0_scaling(
        params,
        smu.atom_index,
        smu.z,
        snu.atom_index,
        snu.z,
        smu.angular,
        snu.angular,
        smu.is_valence,
        snu.is_valence,
    )?;
    let zeta_scale = slater_exponent_scale(smu.slater, snu.slater);
    let poly = shell_poly_factor_with_offset(
        params,
        system,
        smu.atom_index,
        snu.atom_index,
        smu.z,
        snu.z,
        smu.poly_raw,
        snu.poly_raw,
        offset,
    )?;
    Ok((0.5 * k * zeta_scale * poly * overlap, false))
}

/// Recompute only the H0 prefactor of an existing image-pair list for a new
/// parameter set.
///
/// The moment integrals of an [`AoImageIntegralPair`] depend on the geometry
/// and the basis (Slater exponents) alone, while `h0_prefactor` additionally
/// carries the Wolfsberg scalings, the electronegativity factor and
/// `shell.poly`. A parameter scan that leaves the exponents alone can
/// therefore keep the (expensive) contracted Gaussian moments and refresh just
/// this scalar, which reproduces a full rebuild BIT-FOR-BIT because it calls
/// the very same prefactor routine on the very same overlap value.
///
/// `basis` must be the one the pairs were built from (same AO ordering); only
/// its parameter-derived fields may differ.
pub(crate) fn refresh_h0_prefactors(
    pairs: &mut [AoImageIntegralPair],
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
) -> Result<()> {
    for pair in pairs.iter_mut() {
        let (prefactor, diagonal_home) = h0_prefactor_for_image_pair(
            params,
            system,
            basis,
            pair.mu,
            pair.nu,
            pair.offset,
            pair.moments[0],
        )?;
        pair.h0_prefactor = prefactor;
        pair.h0_diagonal_home = diagonal_home;
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn ao_hdiag_values_with_cn(basis: &BasisSet, coordination: Option<&[f64]>) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(basis.len());
    for ao in 0..basis.len() {
        out.push(ao_hdiag_with_cn(basis, ao, coordination)?);
    }
    Ok(out)
}

fn shell_poly_factor_with_offset(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
    offset: ImageOffset,
) -> Result<f64> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(1.0);
    }
    let translation = system
        .lattice
        .as_ref()
        .map(|lat| lat.translation(offset))
        .unwrap_or_else(Vec3::zero);
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok(1.0);
    }
    // Per-atom H0 polynomial-scaling radii: the NN-xTB `atom.arad` overlay
    // when installed, else the table bit-identically.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    Ok((1.0 + 0.01 * ipoly * scaled) * (1.0 + 0.01 * jpoly * scaled))
}

/// Positive contraction of AES potential shifts with one AO image-pair.
///
/// GFN2 dipole and quadrupole moment integrals are ket-centered.  The ket atom
/// potential therefore multiplies the forward `(mu,nu)` integral, and the bra
/// atom potential multiplies the explicitly transposed `(nu,mu)` integral.
/// Averaging atom multipole potentials is not operator-equivalent.
/// The caller subtracts this value when forming the Bloch Fock matrix.
fn aes_fock_pair_from_moments(
    aes: &AesPotentials,
    forward: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    reverse: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    bra_atom: usize,
    ket_atom: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]) * forward.0;
    let forward_mp = aes_pair_moment_projection(aes, ket_atom, forward);
    let reverse_mp = aes_pair_moment_projection(aes, bra_atom, reverse);
    scalar + 0.5 * (forward_mp + reverse_mp)
}

/// Positive contraction of AES potential shifts with one k-point AO image-pair.
///
/// The Bloch CAMM (`kpoint_mulliken_and_multipoles`) now uses the same
/// convention as the Gamma path: the forward (ket-referenced) moments are
/// assigned to the **ket** atom and the reverse (bra-referenced) moments to the
/// **bra** atom. The Hermitian Fock derivative must contract with the matching
/// atom potentials, so this is identical to `aes_fock_pair_from_moments`.
/// (Previously the forward/reverse projections were swapped to be consistent
/// with the old bra-assigned CAMM, which disagreed with the validated Gamma
/// CAMM and made the on-site AES energy k-dependent.)
// pub(crate) for the module split
pub(crate) fn kpoint_aes_fock_pair_from_moments(
    aes: &AesPotentials,
    forward: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    reverse: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    bra_atom: usize,
    ket_atom: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]) * forward.0;
    let forward_mp = aes_pair_moment_projection(aes, ket_atom, forward);
    let reverse_mp = aes_pair_moment_projection(aes, bra_atom, reverse);
    scalar + 0.5 * (forward_mp + reverse_mp)
}

#[inline]
fn aes_pair_moment_projection(
    aes: &AesPotentials,
    atom: usize,
    pair: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
) -> f64 {
    let d = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d.x * pair.1
        + d.y * pair.2
        + d.z * pair.3
        + quadrupole_packed_dot(&q, pair.4, pair.5, pair.6, pair.7, pair.8, pair.9)
}

#[inline]
fn quadrupole_packed_dot(
    q: &Quadrupole,
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    zz: f64,
) -> f64 {
    // q is already the adjoint-projected conjugate potential for raw AO
    // quadrupole integrals. AesPotentials::finish maps the potential from the
    // xTB CAMM theta convention back to raw packed Q, so this contraction is a
    // plain packed dot product matching xTB's qpint(l)*vq(l) loop.
    q.xx * xx + q.xy * xy + q.yy * yy + q.xz * xz + q.yz * yz + q.zz * zz
}

// pub(crate) for the module split
pub(crate) fn kpoint_pulay_worker_count(ntasks: usize) -> usize {
    if ntasks < 64 || crate::defaults::run_inner_sections_serially() {
        return 1;
    }
    // Cached: `available_parallelism` is a syscall and this is consulted once
    // per structure evaluation on every worker.
    static PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *PARALLELISM.get_or_init(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    n.min(32).min(ntasks).max(1)
}

pub fn build_h0(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    overlap: &Matrix,
) -> Result<Matrix> {
    build_h0_with_cn(params, system, basis, overlap, None)
}

pub fn build_h0_with_cn(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    overlap: &Matrix,
    coordination: Option<&[f64]>,
) -> Result<Matrix> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput("build_h0_with_cn(overlap) is molecule-only; periodic gamma H0 must be built from image-resolved AO contributions because H0 prefactors depend on the translated AO pair".to_string()));
    }
    let n = basis.len();
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        h[(i, i)] = ao_hdiag_with_cn(basis, i, coordination)?;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let si = basis.shell_of_ao(i);
            let sj = basis.shell_of_ao(j);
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
            let poly = shell_poly_factor(
                params,
                system,
                si.atom_index,
                sj.atom_index,
                si.z,
                sj.z,
                si.poly_raw,
                sj.poly_raw,
            )?;
            let hii = ao_hdiag_with_cn(basis, i, coordination)?;
            let hjj = ao_hdiag_with_cn(basis, j, coordination)?;
            let value = 0.5 * k * (hii + hjj) * zeta_scale * poly * overlap[(i, j)];
            h[(i, j)] = value;
            h[(j, i)] = value;
        }
    }
    Ok(h)
}

fn ao_hdiag_with_cn(basis: &BasisSet, ao: usize, coordination: Option<&[f64]>) -> Result<f64> {
    let base = basis.aos[ao].hdiag_ha;
    let Some(cn) = coordination else {
        return Ok(base);
    };
    let atom = basis.aos[ao].atom_index;
    if atom >= cn.len() {
        return Err(Gfn2Error::InvalidInput(
            "coordination-number vector length mismatch".to_string(),
        ));
    }
    // Text parameter files store KCN* in tenths of eV. Keep the raw value
    // parsed at runtime, but convert it before applying the CN self-energy shift.
    //
    // The conversion MUST be `basis::EV_TO_HARTREE` (the legacy xtb/tblite
    // constant), the same factor `base` itself was built with in
    // `basis::hdiag_ha`. Using CODATA here made this one function mix two eV
    // constants: the level and its CN shift landed on scales 4.4e-8 apart, and
    // every derivative path (gradient, CPHF, Pulay/Hessian, third derivatives,
    // k-point) differentiated a slightly different H0 than the SCF built.
    let kcn_ev = 0.1 * basis.aos[ao].kcn_raw.unwrap_or(0.0);
    Ok(base - kcn_ev * cn[atom] * EV_TO_HARTREE)
}

// pub(crate) for the module split. The SINGLE H0 Wolfsberg/EN scaling shared
// by every path (SCF, gradient, CPHF, k-point, Pulay); the atom indices route
// the NN-xTB per-atom electronegativity overlay into the `enscale` factor
// (without an overlay they are inert and the table EN is used).
#[allow(clippy::too_many_arguments)]
pub(crate) fn h0_scaling(
    params: &Gfn2Parameters,
    atom_a: usize,
    za: u8,
    atom_b: usize,
    zb: u8,
    la: AngularMomentum,
    lb: AngularMomentum,
    val_a: bool,
    val_b: bool,
) -> Result<f64> {
    let kdiff = params.required_global("kdiff")?;
    Ok(match (val_a, val_b) {
        (true, true) => {
            let base = valence_k_scale(params, la, lb)?;
            let den = (params.pauling_en_for_atom(atom_a, za)?
                - params.pauling_en_for_atom(atom_b, zb)?)
            .powi(2);
            // In legacy GFN2 data `enscale` is a shell-independent global. xTB
            // constructs 0.005*(enshell_l+enshell_l'), hence 0.01*enscale here.
            let en_scale = 0.01 * params.required_global("enscale")?;
            let en_scale4 = params.global("enscale4", 0.0);
            let en_poly = 1.0 + en_scale * den * (1.0 + en_scale4 * den);
            base * en_poly * params.pair_scaling(za, zb)
        }
        (false, false) => kdiff,
        (false, true) => 0.5 * (valence_k_scale(params, lb, lb)? + kdiff),
        (true, false) => 0.5 * (valence_k_scale(params, la, la)? + kdiff),
    })
}

fn valence_k_scale(
    params: &Gfn2Parameters,
    la: AngularMomentum,
    lb: AngularMomentum,
) -> Result<f64> {
    use AngularMomentum::*;
    Ok(match (la, lb) {
        (S, D) | (D, S) => params.required_global("ksd")?,
        (P, D) | (D, P) => params.required_global("kpd")?,
        _ => 0.5 * (angular_k(params, la)? + angular_k(params, lb)?),
    })
}

fn angular_k(params: &Gfn2Parameters, l: AngularMomentum) -> Result<f64> {
    match l {
        AngularMomentum::S => params.required_global("ks"),
        AngularMomentum::P => params.required_global("kp"),
        AngularMomentum::D | AngularMomentum::F | AngularMomentum::G => {
            params.required_global("kd")
        }
    }
}

// pub(crate) for the module split
pub(crate) fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

/// Logarithmic Slater-exponent partials of [`slater_exponent_scale`]:
/// `(d ln scale / d za, d ln scale / d zb)`.
pub(crate) fn slater_exponent_scale_dln(za: f64, zb: f64) -> (f64, f64) {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return (0.0, 0.0);
    }
    (
        H0_WEXP * (0.5 / za - 1.0 / denom),
        H0_WEXP * (0.5 / zb - 1.0 / denom),
    )
}

fn shell_poly_factor(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
) -> Result<f64> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(1.0);
    }
    let mut dr = system.atoms[aj].position - system.atoms[ai].position;
    if let Some(lat) = &system.lattice {
        dr = lat.minimum_image(dr);
    }
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok(1.0);
    }
    // Per-atom H0 polynomial-scaling radii: the NN-xTB `atom.arad` overlay
    // when installed, else the table bit-identically.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    Ok((1.0 + 0.01 * ipoly * scaled) * (1.0 + 0.01 * jpoly * scaled))
}

/// Gamma-point Fock builder using the same image-resolved AO contributions as
/// the density and CAMM multipole construction.
///
/// The dense-matrix builder below is exact for non-periodic molecules, but for
/// periodic Gamma calculations it collapses all image contributions before the
/// ket-centred AES projection is applied.  That is not variational with the
/// image-resolved `density_multipoles` map: `(mu,nu,T)` and the reverse
/// `(nu,mu,-T)` carry different ket origins even though their summed dense
/// moment matrices share the same AO indices.  Building the Fock directly from
/// `AoImageIntegralPair` keeps H0, scalar SCC/IXC/D4 shifts, and AES CAMM
/// projections on the same image-resolved algebra as the gradient.
// pub(crate) for the module split
pub(crate) fn build_fock_gamma_from_image_pairs(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    h0: &Matrix,
    image_integral_pairs: &[AoImageIntegralPair],
    _coordination: Option<&[f64]>,
    shell_charges: &[f64],
    shell_scc_kernel: Option<&ShellSccKernel>,
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Matrix> {
    let scc_shell_potential = shell_resolved_scc_potential_from_kernel_or_direct(
        shell_scc_kernel,
        system,
        params,
        basis,
        shell_charges,
        cutoff,
        ewald,
        pbc,
    )?;
    if let Some(extra) = extra_atom_potential {
        if extra.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "extra atom potential length mismatch".to_string(),
            ));
        }
    }
    if let Some(aes) = aes_potential {
        if aes.scalar.len() != system.atoms.len()
            || aes.dipole.len() != system.atoms.len()
            || aes.quadrupole.len() != system.atoms.len()
        {
            return Err(Gfn2Error::InvalidInput(
                "AES potential atom dimension mismatch".to_string(),
            ));
        }
    }
    let third_order_potential = third_order_shell_potentials(params, basis, shell_charges)?;
    let n = basis.len();
    if h0.rows() != n || h0.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "gamma Fock H0 matrix dimension mismatch".to_string(),
        ));
    }

    let mut ao_scalar_potential = vec![0.0_f64; n];
    for mu in 0..n {
        let atom = basis.aos[mu].atom_index;
        let shell = basis.aos[mu].shell_index;
        ao_scalar_potential[mu] = scc_shell_potential[shell]
            + third_order_potential[shell]
            + extra_atom_potential.map(|v| v[atom]).unwrap_or(0.0);
    }

    let mut f = h0.clone();
    let fdata = f.as_mut_slice();
    for p in image_integral_pairs {
        let mut value =
            0.5 * (ao_scalar_potential[p.mu] + ao_scalar_potential[p.nu]) * p.moments[0];
        if let Some(aes) = aes_potential {
            value += aes_fock_pair_from_moments(
                aes,
                array_to_tuple(p.moments),
                array_to_tuple(p.reverse_moments),
                p.bra_atom,
                p.ket_atom,
            );
        }
        fdata[p.mu * n + p.nu] -= value;
    }
    symmetrize_real_matrix(&mut f);
    Ok(f)
}

// pub(crate) for the module split
pub(crate) fn build_fock(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    integrals: &IntegralMatrices,
    h0: &Matrix,
    shell_charges: &[f64],
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Matrix> {
    let scc_shell_potential =
        shell_resolved_scc_potentials(system, params, basis, shell_charges, cutoff, ewald, pbc)?;
    if let Some(extra) = extra_atom_potential {
        if extra.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "extra atom potential length mismatch".to_string(),
            ));
        }
    }
    if let Some(aes) = aes_potential {
        if aes.scalar.len() != system.atoms.len()
            || aes.dipole.len() != system.atoms.len()
            || aes.quadrupole.len() != system.atoms.len()
        {
            return Err(Gfn2Error::InvalidInput(
                "AES potential atom dimension mismatch".to_string(),
            ));
        }
    }
    let third_order_potential = third_order_shell_potentials(params, basis, shell_charges)?;
    let n = basis.len();
    let mut f = h0.clone();
    let overlap = &integrals.overlap;

    // Gamma-point Fock is Hermitian.  Earlier versions updated every AO pair
    // independently, which doubled the work and allowed tiny numerical
    // anti-symmetric noise from ket-centered AES projections to leak into the
    // generalized eigensolver.  Build the upper triangle from the same
    // ket-centered expression and mirror it explicitly.
    let mut ao_scalar_potential = vec![0.0_f64; n];
    for mu in 0..n {
        let atom = basis.aos[mu].atom_index;
        let shell = basis.aos[mu].shell_index;
        ao_scalar_potential[mu] = scc_shell_potential[shell]
            + third_order_potential[shell]
            + extra_atom_potential.map(|v| v[atom]).unwrap_or(0.0);
    }

    for mu in 0..n {
        let a = basis.aos[mu].atom_index;
        for nu in mu..n {
            let b = basis.aos[nu].atom_index;
            let mut value = h0[(mu, nu)]
                - 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]) * overlap[(mu, nu)];
            if let Some(aes) = aes_potential {
                value -= aes_fock_matrix_element(aes, integrals, mu, nu, a, b);
            }
            f[(mu, nu)] = value;
            if mu != nu {
                f[(nu, mu)] = value;
            }
        }
    }
    Ok(f)
}

#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct FixedGammaFock {
    pub(crate) integrals: IntegralMatrices,
    pub(crate) fock: Matrix,
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn fixed_gamma_fock_from_shell_charges(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    shell_charges: &[f64],
    coordination: Option<&[f64]>,
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
) -> Result<FixedGammaFock> {
    let basis = BasisSet::build(
        system,
        &model.params,
        BasisOptions {
            nprim: options.nprim,
        },
    )?;
    let integral_cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        &basis,
        IntegralOptions {
            cutoff: integral_cutoff,
            screening_threshold: options.integral_screening,
        },
    )?;
    let integrals = integral_matrices_from_image_pairs(basis.len(), &image_integral_pairs);
    let h0 = build_h0_gamma_with_cn_from_image_pairs(&basis, &image_integral_pairs, coordination)?;
    let shell_scc_kernel = build_shell_scc_kernel(
        system,
        &model.params,
        &basis,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let fock = build_fock_gamma_from_image_pairs(
        system,
        &model.params,
        &basis,
        &h0,
        &image_integral_pairs,
        coordination,
        shell_charges,
        Some(&shell_scc_kernel),
        extra_atom_potential,
        aes_potential,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    Ok(FixedGammaFock { integrals, fock })
}

/// Positive contraction of AES potential shifts with S/D/Q integrals.
///
/// The scalar term is symmetrized with the overlap integral.  Multipole terms
/// use the ket-centered convention: column atom potential with `(mu,nu)` and row
/// atom potential with `(nu,mu)`.
///
/// The caller subtracts this value from the Hamiltonian because q, mu and theta
/// shifts are conjugate to charge/moment populations, i.e. with the opposite
/// sign of density-matrix potentials.
fn aes_fock_matrix_element(
    aes: &AesPotentials,
    integrals: &IntegralMatrices,
    mu: usize,
    nu: usize,
    a: usize,
    b: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[a] + aes.scalar[b]) * integrals.overlap[(mu, nu)];
    let forward = aes_integral_moment_projection(aes, b, integrals, mu, nu);
    let reverse = aes_integral_moment_projection(aes, a, integrals, nu, mu);
    scalar + 0.5 * (forward + reverse)
}

#[inline]
fn aes_integral_moment_projection(
    aes: &AesPotentials,
    atom: usize,
    integrals: &IntegralMatrices,
    row: usize,
    col: usize,
) -> f64 {
    let d = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d.x * integrals.dipole_x[(row, col)]
        + d.y * integrals.dipole_y[(row, col)]
        + d.z * integrals.dipole_z[(row, col)]
        + quadrupole_packed_dot(
            &q,
            integrals.quad_xx[(row, col)],
            integrals.quad_xy[(row, col)],
            integrals.quad_yy[(row, col)],
            integrals.quad_xz[(row, col)],
            integrals.quad_yz[(row, col)],
            integrals.quad_zz[(row, col)],
        )
}

// pub(crate) for the module split
pub(crate) fn third_order_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "third-order shell charge length mismatch".to_string(),
        ));
    }
    let c4 = fourth_order_coefficient();
    let mut energy = 0.0;
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        let gamma = third_order_shell_gamma(params, shell.atom_index, shell.z, shell.angular)?;
        energy += gamma * q * q * q / 3.0;
        if c4 != 0.0 {
            // Experimental on-site quartic: E4 = (1/4) gamma4 q^4,
            // gamma4 = C * kappa^2 / eta (dimensionally [Eh/e^4]).
            let g4 = fourth_order_shell_gamma(params, shell, c4)?;
            energy += g4 * q * q * q * q / 4.0;
        }
    }
    Ok(energy)
}

// pub(crate) for the module split
pub(crate) fn third_order_shell_potentials(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "third-order shell charge length mismatch".to_string(),
        ));
    }
    let c4 = fourth_order_coefficient();
    let mut out = vec![0.0; basis.shells.len()];
    for (i, shell) in basis.shells.iter().enumerate() {
        let gamma = third_order_shell_gamma(params, shell.atom_index, shell.z, shell.angular)?;
        let q = shell_charges[i];
        out[i] = gamma * q * q;
        if c4 != 0.0 {
            // dE4/dq = gamma4 q^3 (self-consistent on-site potential).
            let g4 = fourth_order_shell_gamma(params, shell, c4)?;
            out[i] += g4 * q * q * q;
        }
    }
    Ok(out)
}

/// Process-global storage for the experimental 4th-order coefficient `C`,
/// bridged from [`ElectronicOptions::fourth_order_coefficient`] at each SCF /
/// gradient / Hessian entry. Stored as the raw `f64` bits (0 bits == `0.0`).
static FOURTH_ORDER_C_GLOBAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Install the process-global experimental 4th-order coefficient `C`. This is
/// what the Rust/Python `fourth_order_coefficient` option ultimately drives; it
/// is applied automatically at each SCF/gradient/Hessian entry, so callers
/// rarely need it directly. The `GFN2_FOURTH_ORDER_C` environment variable, when
/// present, overrides it. Process-global: concurrent calculations that need
/// *different* `C` are not supported (this is an experimental knob).
pub fn set_fourth_order_coefficient(c: f64) {
    FOURTH_ORDER_C_GLOBAL.store(c.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Apply `options.fourth_order_coefficient` to the process-global store. Called
/// at each public entry that consumes [`ElectronicOptions`] so the API field
/// reaches the leaf SCC routines without threading it through every signature.
pub(crate) fn apply_fourth_order_coefficient(options: &ElectronicOptions) {
    set_fourth_order_coefficient(options.fourth_order_coefficient);
}

/// Effective experimental on-site 4th-order coefficient `C` (default 0 =
/// standard GFN2). Reads `GFN2_FOURTH_ORDER_C` if set (power-user override,
/// following the crate's `GFN2_*` toggle convention; the CLI `--q4 C` flag sets
/// it), otherwise the value installed by [`set_fourth_order_coefficient`] from
/// the API option. The per-shell quartic coefficient is then
/// `gamma4 = C * kappa^2 / eta` (see [`fourth_order_shell_gamma`]).
pub fn fourth_order_coefficient() -> f64 {
    // The env override is read ONCE. `std::env::var` takes a process-wide
    // lock (a critical section around the environment block on Windows) and
    // allocates, and this function is called per SCC iteration from
    // `third_order_shell_energy` / `third_order_shell_potentials` - so an
    // uncached read put a global serialization point inside the SCC loop of
    // every rayon worker, which is exactly the shape of the trainer's
    // negative thread scaling. The value is a process-level power-user knob
    // that no supported usage changes mid-run (the API path is
    // `set_fourth_order_coefficient`), so caching it costs no expressiveness.
    static ENV_OVERRIDE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    if let Some(c) = *ENV_OVERRIDE.get_or_init(|| {
        std::env::var("GFN2_FOURTH_ORDER_C")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
    }) {
        return c;
    }
    f64::from_bits(FOURTH_ORDER_C_GLOBAL.load(std::sync::atomic::Ordering::Relaxed))
}

/// Per-shell 4th-order coefficient derived parameter-free from the GFN2 2nd-order
/// hardness `eta` (`shell_hardness`, [Eh/e^2]) and 3rd-order `kappa`
/// (`third_order_shell_gamma`, [Eh/e^3]) by dimensional analysis:
/// `gamma4 = C * kappa^2 / eta`, the unique `[Eh/e^4]` combination.
// pub(crate) for the module split
pub(crate) fn fourth_order_shell_gamma(
    params: &Gfn2Parameters,
    shell: &BasisShell,
    c4: f64,
) -> Result<f64> {
    if c4 == 0.0 {
        return Ok(0.0);
    }
    let eta = shell_hardness(params, shell)?;
    if eta.abs() <= 1.0e-12 {
        return Ok(0.0);
    }
    let kappa = third_order_shell_gamma(params, shell.atom_index, shell.z, shell.angular)?;
    Ok(c4 * kappa * kappa / eta)
}

// pub(crate) for the module split
pub(crate) fn third_order_shell_gamma(
    params: &Gfn2Parameters,
    atom_index: usize,
    z: u8,
    l: AngularMomentum,
) -> Result<f64> {
    let element = params.element_for_atom(atom_index, z)?;
    let atom = element.gam3_model();
    let scale = match l {
        AngularMomentum::S => params.required_global("gam3s")?,
        AngularMomentum::P => params.required_global("gam3p")?,
        AngularMomentum::D => {
            if gfn2_kind(z) == 1 {
                params.required_global("gam3d1")?
            } else {
                params.required_global("gam3d2")?
            }
        }
        AngularMomentum::F | AngularMomentum::G => {
            if gfn2_kind(z) == 1 {
                params.required_global("gam3d1")?
            } else {
                params.required_global("gam3d2")?
            }
        }
    };
    // NN-xTB learnable K_{a,l}: 1.0 unless a per-atom overlay shifts it.
    Ok(atom * scale * element.third_order_scale_for(l))
}

fn gfn2_kind(z: u8) -> u8 {
    GFN2_KIND.get(z as usize).copied().unwrap_or(1)
}

/// On-site curvature of the SCC energy in each shell charge:
/// `d^2 E / dq_s^2 = eta_s + 2 gamma3_s q_s`, plus `3 gamma4_s q_s^2` when the
/// experimental quartic is switched on.
///
/// # Why this is worth having
///
/// The isotropic second-order term contributes the shell hardness `eta_s > 0`,
/// and that is what makes the SCC a well-posed minimisation in the charges.
/// The third-order term contributes `2 gamma3_s q_s`, which is NEGATIVE
/// wherever a shell has gained charge and grows without bound as `q_s` does:
/// `E3` goes as `q^3`, so it is unbounded below on the negative side. Where the
/// sum turns negative the converged charges are a MAXIMUM of the energy along
/// that coordinate rather than a minimum, and the expansion the term came from
/// has stopped being a small correction.
///
/// This is a local stability test in the charge coordinates, derived from the
/// model's own parameters rather than tuned. It costs one multiply per shell,
/// so it can run after every SCC. See `docs/measurements.md` for the case it
/// was written for: a titanium halide where the default accelerator converges,
/// and reports success, on a solution with `q(Ti) = -6.44` whose curvature is
/// about -22 Eh/e^2.
pub(crate) fn shell_charge_curvature(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "charge-curvature shell charge length mismatch".to_string(),
        ));
    }
    let c4 = fourth_order_coefficient();
    let mut out = Vec::with_capacity(basis.shells.len());
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        let eta = shell_hardness(params, shell)?;
        let gamma3 = third_order_shell_gamma(params, shell.atom_index, shell.z, shell.angular)?;
        let mut curvature = eta + 2.0 * gamma3 * q;
        if c4 != 0.0 {
            curvature += 3.0 * fourth_order_shell_gamma(params, shell, c4)? * q * q;
        }
        out.push(curvature);
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn shell_hardness(params: &Gfn2Parameters, shell: &BasisShell) -> Result<f64> {
    // Shell hardness is atomic hardness times an angular shell offset. The
    // parameter file stores LPAR* in the raw text scale; the Hamiltonian uses
    // the 0.1-scaled value.
    let angular_offset = 0.1 * shell.lpar_raw.unwrap_or(0.0);
    Ok(params.element_for_atom(shell.atom_index, shell.z)?.gam * (1.0 + angular_offset))
}

fn shell_gamma(params: &Gfn2Parameters, si: &BasisShell, sj: &BasisShell, r: f64) -> Result<f64> {
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let gexp = params.required_global("alphaj")?;
    Ok(klopman_ohno_gamma(eta_i, eta_j, r, gexp))
}

fn atom_charges_from_shells(
    system: &PeriodicSystem,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} shell charges for {} shells",
            shell_charges.len(),
            basis.shells.len()
        )));
    }
    let mut atom_charges = vec![0.0; system.atoms.len()];
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        if shell.atom_index >= atom_charges.len() {
            return Err(Gfn2Error::InvalidInput(
                "basis shell atom index out of range".to_string(),
            ));
        }
        atom_charges[shell.atom_index] += q;
    }
    Ok(atom_charges)
}

// pub(crate) for the module split
pub(crate) fn build_shell_scc_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<ShellSccKernel> {
    let n = basis.shells.len();
    let mut matrix = Matrix::zeros(n, n);
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    add_onsite_shell_scc_kernel(params, basis, &mut matrix)?;
    let mut neutral_total_required = false;
    let mut charged_correction: Option<Vec<f64>> = None;

    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            add_neutral_atom_ewald_kernel(system, basis, &atom_shells, ewald, pbc, &mut matrix)?;
            neutral_total_required = true;
            // Reference-atom column of the full Ewald geometry matrix, mapped to
            // shells. Lets charged cells reuse this kernel (see ShellSccKernel docs);
            // the neutral kernel matrix above is left untouched (neutral cells stay
            // bit-for-bit identical). Reference atom is 0, matching the kernel build.
            charged_correction = Some(charged_kernel_reference_column_3d(
                system, basis, ewald, pbc,
            )?);
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            add_shell_ko_short_range_residual_kernel(
                system,
                params,
                basis,
                &atom_shells,
                cutoff,
                subtract_r3,
                &mut matrix,
            )?;
            if subtract_r3 {
                add_shell_r3_long_range_kernel_3d(system, params, basis, ewald, &mut matrix)?;
            }
        }
        // A wire and a slab take the same route: the Coulomb part is summed
        // exactly by `ko_ewald` (Yeh--Berkowitz for the slab, the closed-form
        // lattice sum for the wire) and the r^-3 tail stays in real space.
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. }
        | crate::ko_ewald::PeriodicDimensionality::OneD { .. } => {
            add_neutral_atom_ewald_kernel(system, basis, &atom_shells, ewald, pbc, &mut matrix)?;
            neutral_total_required = true;
            add_shell_ko_short_range_residual_kernel(
                system,
                params,
                basis,
                &atom_shells,
                cutoff,
                false,
                &mut matrix,
            )?;
        }
        _ => {
            add_direct_shell_scc_kernel(system, params, basis, &atom_shells, cutoff, &mut matrix)?;
        }
    }
    Ok(ShellSccKernel {
        matrix,
        neutral_total_required,
        charged_correction,
        volume: system.lattice.as_ref().map(|l| l.volume()).unwrap_or(0.0),
        alpha: ewald.alpha.max(1.0e-12),
        pbc,
    })
}

/// Per-shell reference-atom (atom 0) column of the full 3D Ewald geometry matrix,
/// used to extend the neutral SCC kernel to charged cells without changing the
/// neutral kernel matrix. See `ShellSccKernel::charged_correction`.
fn charged_kernel_reference_column_3d(
    system: &PeriodicSystem,
    basis: &BasisSet,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    let full = crate::ko_ewald::ewald_coulomb_geometry_matrix_3d(system, ewald, pbc)?;
    let reference = 0usize;
    let mut column = vec![0.0_f64; basis.shells.len()];
    for (ish, shell) in basis.shells.iter().enumerate() {
        column[ish] = full[shell.atom_index][reference];
    }
    Ok(column)
}

fn add_onsite_shell_scc_kernel(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    matrix: &mut Matrix,
) -> Result<()> {
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                matrix[(i, j)] += shell_gamma(params, si, sj, 0.0)?;
            }
        }
    }
    Ok(())
}

fn add_neutral_atom_ewald_kernel(
    system: &PeriodicSystem,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
    matrix: &mut Matrix,
) -> Result<()> {
    let nat = system.atoms.len();
    if nat <= 1 {
        return Ok(());
    }
    let reference = 0usize;
    let atom_kernel =
        crate::ko_ewald::ewald_coulomb_neutral_difference_matrix(system, ewald, pbc, reference)?;
    for atom_j in 0..nat {
        if atom_j == reference {
            continue;
        }
        for (ish, shell_i) in basis.shells.iter().enumerate() {
            let ai = shell_i.atom_index;
            let v = atom_kernel[ai][atom_j];
            if v == 0.0 {
                continue;
            }
            for &jsh in &atom_shells[atom_j] {
                matrix[(ish, jsh)] += v;
            }
        }
    }
    Ok(())
}

fn add_shell_ko_short_range_residual_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    subtract_r3_tail: bool,
    matrix: &mut Matrix,
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                matrix[(i, j)] +=
                    shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })
}

fn add_direct_shell_scc_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    matrix: &mut Matrix,
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                matrix[(i, j)] += shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })
}

fn add_shell_r3_long_range_kernel_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    ewald: crate::model::EwaldOptions,
    matrix: &mut Matrix,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("shell r^-3 SCC kernel requested without lattice".to_string())
    })?;
    let n = basis.shells.len();
    if n == 0 {
        return Ok(());
    }
    let positions = system
        .atoms
        .iter()
        .map(|atom| atom.position)
        .collect::<Vec<_>>();
    let geometry = crate::ko_ewald::r3_pair_ewald_geometry_matrix_3d(lattice, &positions, ewald)?;
    // `geometry[a][a]` is the tail summed over the images `L != 0` only: the
    // r = 0 correction is already in it. Two shells on one atom sit at r = 0
    // too, so they take the very same value -- the on-site interaction is
    // supplied separately by `add_onsite_shell_scc_kernel` as `gamma_ij(0)`.
    // Undoing the correction here (as this did before v0.5.0) would hand the
    // pair `f_lr(0) = 4 alpha^3 / (3 sqrt(pi))`, the smooth half of a divergent
    // interaction, and with it an alpha-dependent term worth ~8e-3 Eh on water
    // in a 14 bohr cube.
    for i in 0..n {
        let si = &basis.shells[i];
        let ai = si.atom_index;
        for j in 0..n {
            let sj = &basis.shells[j];
            let aj = sj.atom_index;
            matrix[(i, j)] += shell_r3_coefficient(params, si, sj)? * geometry[ai][aj];
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn shell_resolved_scc_potential_from_kernel_or_direct(
    kernel: Option<&ShellSccKernel>,
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    if let Some(kernel) = kernel {
        if let Some(result) = kernel.try_apply(shell_charges) {
            return result;
        }
    }
    shell_resolved_scc_potentials(system, params, basis, shell_charges, cutoff, ewald, pbc)
}

// pub(crate) for the module split
pub(crate) fn shell_resolved_scc_energy_from_kernel_or_direct(
    kernel: Option<&ShellSccKernel>,
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    if let Some(kernel) = kernel {
        if let Some(result) = kernel.try_energy(shell_charges) {
            return result;
        }
    }
    shell_resolved_scc_energy(system, params, basis, shell_charges, cutoff, ewald, pbc)
}

// pub(crate) for the module split
pub(crate) fn shell_resolved_scc_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    let atom_charges = atom_charges_from_shells(system, basis, shell_charges)?;
    let total_charge: f64 = atom_charges.iter().sum();
    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let coul =
                crate::ko_ewald::ewald_coulomb_energy(system, &atom_charges, ewald, pbc)?.total;
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            let residual = shell_ko_short_range_residual_energy(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                subtract_r3,
            )?;
            let r3 = if subtract_r3 {
                shell_r3_long_range_energy_3d(system, params, basis, shell_charges, ewald)?
            } else {
                0.0
            };
            Ok(coul + onsite_shell_scc_energy(params, basis, shell_charges)? + residual + r3)
        }
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. }
        | crate::ko_ewald::PeriodicDimensionality::OneD { .. } => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let coul =
                crate::ko_ewald::ewald_coulomb_energy(system, &atom_charges, ewald, pbc)?.total;
            // The exact 2D generalized r^-3 Ewald tail is routed separately; keep the
            // KO residual in real space after adding the improved slab Coulomb term.
            // A wire needs no such tail at all: summed along one axis r^-3
            // converges absolutely, so the residual's own cutoff handles it.
            Ok(coul
                + onsite_shell_scc_energy(params, basis, shell_charges)?
                + shell_ko_short_range_residual_energy(
                    system,
                    params,
                    basis,
                    shell_charges,
                    cutoff,
                    false,
                )?)
        }
        _ => direct_shell_scc_energy(system, params, basis, shell_charges, cutoff),
    }
}

// pub(crate) for the module split
pub(crate) fn shell_resolved_scc_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    let atom_charges = atom_charges_from_shells(system, basis, shell_charges)?;
    let total_charge: f64 = atom_charges.iter().sum();
    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let atom_potential =
                crate::ko_ewald::ewald_coulomb_potential(system, &atom_charges, ewald, pbc)?;
            let mut pot = atom_potential_to_shells(basis, &atom_potential);
            add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            add_shell_ko_short_range_residual_potential(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                subtract_r3,
                &mut pot,
            )?;
            if subtract_r3 {
                add_shell_r3_long_range_potential_3d(
                    system,
                    params,
                    basis,
                    shell_charges,
                    ewald,
                    &mut pot,
                )?;
            }
            Ok(pot)
        }
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. }
        | crate::ko_ewald::PeriodicDimensionality::OneD { .. } => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let atom_potential =
                crate::ko_ewald::ewald_coulomb_potential(system, &atom_charges, ewald, pbc)?;
            let mut pot = atom_potential_to_shells(basis, &atom_potential);
            add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
            add_shell_ko_short_range_residual_potential(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                false,
                &mut pot,
            )?;
            Ok(pot)
        }
        _ => direct_shell_scc_potential(system, params, basis, shell_charges, cutoff),
    }
}

fn atom_potential_to_shells(basis: &BasisSet, atom_potential: &[f64]) -> Vec<f64> {
    let mut pot = vec![0.0; basis.shells.len()];
    for (ish, shell) in basis.shells.iter().enumerate() {
        pot[ish] = atom_potential[shell.atom_index];
    }
    pot
}

fn onsite_shell_scc_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    let mut energy = 0.0;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index != sj.atom_index {
                continue;
            }
            energy += 0.5 * shell_charges[i] * shell_charges[j] * shell_gamma(params, si, sj, 0.0)?;
        }
    }
    Ok(energy)
}

fn add_onsite_shell_scc_potential(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    pot: &mut [f64],
) -> Result<()> {
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index != sj.atom_index {
                continue;
            }
            pot[i] += shell_charges[j] * shell_gamma(params, si, sj, 0.0)?;
        }
    }
    Ok(())
}

fn shell_ko_short_range_residual_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    subtract_r3_tail: bool,
) -> Result<f64> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut energy = 0.0;
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                energy += shell_charges[i]
                    * shell_charges[j]
                    * shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })?;
    Ok(energy)
}

fn add_shell_ko_short_range_residual_potential(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    subtract_r3_tail: bool,
    pot: &mut [f64],
) -> Result<()> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                pot[i] += shell_charges[j]
                    * shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })?;
    Ok(())
}

fn shell_ko_short_residual_kernel(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
    r: f64,
    subtract_r3_tail: bool,
) -> Result<f64> {
    let gamma = shell_gamma(params, si, sj, r)?;
    let mut long = 1.0 / r;
    if subtract_r3_tail {
        long += shell_r3_coefficient(params, si, sj)? / (r * r * r);
    }
    Ok(gamma - long)
}

fn shell_r3_tail_is_supported(params: &Gfn2Parameters) -> Result<bool> {
    Ok((params.required_global("alphaj")? - 2.0).abs() <= 1.0e-10)
}

fn shell_r3_coefficient(params: &Gfn2Parameters, si: &BasisShell, sj: &BasisShell) -> Result<f64> {
    let gexp = params.required_global("alphaj")?;
    if (gexp - 2.0).abs() > 1.0e-10 {
        return Ok(0.0);
    }
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let fav = 0.5 * (eta_i + eta_j);
    if fav <= DIST_EPS {
        Ok(0.0)
    } else {
        Ok(-0.5 * fav.powf(-2.0))
    }
}

fn shell_positions(system: &PeriodicSystem, basis: &BasisSet) -> Vec<Vec3> {
    basis
        .shells
        .iter()
        .map(|s| system.atoms[s.atom_index].position)
        .collect()
}

fn shells_by_atom(basis: &BasisSet, nat: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); nat];
    for (ish, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < nat {
            out[shell.atom_index].push(ish);
        }
    }
    out
}

fn shell_r3_long_range_energy_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    ewald: crate::model::EwaldOptions,
) -> Result<f64> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("r^-3 shell Ewald requested without lattice".to_string())
    })?;
    let positions = shell_positions(system, basis);
    Ok(crate::ko_ewald::r3_pair_ewald_energy_3d_with_coeff(
        lattice,
        &positions,
        shell_charges,
        |i, j| shell_r3_coefficient(params, &basis.shells[i], &basis.shells[j]),
        ewald,
    )?
    .total)
}

fn add_shell_r3_long_range_potential_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    ewald: crate::model::EwaldOptions,
    pot: &mut [f64],
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("r^-3 shell Ewald potential requested without lattice".to_string())
    })?;
    let positions = shell_positions(system, basis);
    let r3pot = crate::ko_ewald::r3_pair_ewald_potentials_3d_with_coeff(
        lattice,
        &positions,
        shell_charges,
        |i, j| shell_r3_coefficient(params, &basis.shells[i], &basis.shells[j]),
        ewald,
    )?;
    for (v, dv) in pot.iter_mut().zip(r3pot.iter()) {
        *v += *dv;
    }
    Ok(())
}

fn direct_shell_scc_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<f64> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut energy = onsite_shell_scc_energy(params, basis, shell_charges)?;
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                energy +=
                    shell_charges[i] * shell_charges[j] * shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })?;
    Ok(energy)
}

fn direct_shell_scc_potential(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<Vec<f64>> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut pot = vec![0.0; basis.shells.len()];
    add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                pot[i] += shell_charges[j] * shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })?;
    Ok(pot)
}

fn validate_periodic_charge_policy(total_charge: f64, pbc: PeriodicElectrostatics) -> Result<()> {
    if total_charge.abs() <= NEUTRAL_EPS {
        return Ok(());
    }
    match pbc.charged_cell {
        ChargedCellTreatment::Reject => Err(Gfn2Error::InvalidInput(format!(
            "3D periodic shell SCC Ewald needs neutral shell charges unless charged-cell background handling is enabled; total = {total_charge:.8e}"
        ))),
        ChargedCellTreatment::UniformNeutralizingBackground => {
            if pbc.boundary == ElectrostaticBoundary::VacuumSphere {
                Err(Gfn2Error::InvalidInput("vacuum-sphere surface correction is origin-dependent for charged shell charges; use conducting boundary".to_string()))
            } else {
                Ok(())
            }
        }
    }
}

// pub(crate) for the module split
pub(crate) fn density_from_coefficients(c: &Matrix, occ: &[f64]) -> Result<Matrix> {
    if c.cols() != occ.len() {
        return Err(Gfn2Error::InvalidInput(
            "occupation vector length mismatch".to_string(),
        ));
    }
    column_weighted_gram(c, occ)
}

// pub(crate) for the module split
pub(crate) fn energy_weighted_density_from_coefficients(
    c: &Matrix,
    occ: &[f64],
    eps: &[f64],
) -> Result<Matrix> {
    if c.cols() != occ.len() || eps.len() != occ.len() {
        return Err(Gfn2Error::InvalidInput(
            "energy-weighted density dimension mismatch".to_string(),
        ));
    }
    let weights = occ
        .iter()
        .zip(eps.iter())
        .map(|(&f, &e)| f * e)
        .collect::<Vec<_>>();
    column_weighted_gram(c, &weights)
}

// pub(crate) for the module split
pub(crate) fn normalized_level_shift(shift: f64) -> f64 {
    if shift.is_finite() && shift > 0.0 {
        shift
    } else {
        0.0
    }
}

/// Virtual-orbital level shift (Hartree) automatically engaged when the SCC
/// residual grows, even if no static shift was requested.  Damps charge
/// sloshing for hard (small-gap / strongly polarizable) references.
const AUTO_LEVEL_SHIFT_ON_DIVERGENCE: f64 = 0.1;
/// Upper bound on the auto-engaged level shift.
const MAX_AUTO_LEVEL_SHIFT: f64 = 1.0;
/// Trust-region cap (in electrons) on the largest per-iteration atomic/shell
/// charge change.  When the SCC residual grows, a DIIS/Broyden/mixing step whose
/// max charge change exceeds this is scaled back along its own direction,
/// preventing the runaway charge swings that defeat small-gap / metallic SCF.
// pub(crate) for the module split
pub(crate) const SCC_TRUST_RADIUS: f64 = 0.5;

/// Scale an accepted SCC update back toward the pre-update state so the largest
/// charge change does not exceed `max_step`.  Keeps the step direction; only its
/// length is limited.  No-op when the step is already within the radius.
// pub(crate) for the module split
pub(crate) fn apply_scc_trust_region(
    charges: &mut [f64],
    shell_charges: &mut [f64],
    multipoles: &mut [AtomicMultipole],
    pre_charges: &[f64],
    pre_shell: &[f64],
    pre_multipoles: &[AtomicMultipole],
    max_step: f64,
) {
    let mut max_delta = 0.0_f64;
    for (n, o) in charges.iter().zip(pre_charges.iter()) {
        max_delta = max_delta.max((n - o).abs());
    }
    for (n, o) in shell_charges.iter().zip(pre_shell.iter()) {
        max_delta = max_delta.max((n - o).abs());
    }
    if !(max_delta > max_step) || max_step <= 0.0 {
        return;
    }
    let scale = max_step / max_delta;
    for (c, p) in charges.iter_mut().zip(pre_charges.iter()) {
        *c = p + scale * (*c - p);
    }
    for (s, p) in shell_charges.iter_mut().zip(pre_shell.iter()) {
        *s = p + scale * (*s - p);
    }
    // multipoles = (1 - scale) * pre + scale * current.
    mix_multipoles(multipoles, pre_multipoles, 1.0 - scale);
}

/// Practical SCC convergence-acceptance tolerance (max charge residual).  A
/// `1e-6` charge residual already yields a production-accurate density; hard
/// small-gap references (e.g. CO2) plateau here long before the strict
/// requested tolerance, so accepting at this level avoids spurious
/// non-convergence while references that *can* reach the strict tolerance still
/// do (preserving the tight density used for finite-difference validation).
// pub(crate) for the module split
pub(crate) const SCC_ACCEPT_TOL: f64 = 1.0e-6;
/// Companion energy-residual acceptance (Hartree): the SCC is accepted as
/// converged only when the per-iteration electronic free-energy change is also
/// below this, matching xTB's dual energy+charge convergence test.  Guards
/// against accepting a state whose charge residual looks small but whose energy
/// is still drifting.
// pub(crate) for the module split
pub(crate) const SCC_ENERGY_ACCEPT_TOL: f64 = 1.0e-6;
/// Maximum Newton-Jacobian rescue iterations for a stalled SCC.
// pub(crate) for the module split
pub(crate) const SCC_NEWTON_MAX_ITERS: usize = 8;
/// A fixed-point iterate is "stalled" once the best residual has failed to
/// improve for this many consecutive iterations (after a warm-up), at which
/// point the Newton-Jacobian rescue takes over.
// pub(crate) for the module split
pub(crate) const SCC_STALL_WINDOW: usize = 30;
/// Minimum iterations before stall detection can trigger the Newton rescue.
// pub(crate) for the module split
pub(crate) const SCC_STALL_MIN_ITER: usize = 40;

/// Solve `A x = b` (`A` is `n x n`, row-major, consumed) by Gaussian elimination
/// with partial pivoting and a small ridge for near-singular systems.  Returns
/// `None` when the system is too singular to solve.
fn solve_dense_gauss(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    if a.len() != n * n || b.len() != n || n == 0 {
        return None;
    }
    for i in 0..n {
        a[i * n + i] += 1.0e-9;
    }
    for col in 0..n {
        let mut pivot = col;
        let mut pmax = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > pmax {
                pmax = v;
                pivot = row;
            }
        }
        if pmax < 1.0e-14 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in (col + 1)..n {
            s -= a[col * n + k] * x[k];
        }
        let diag = a[col * n + col];
        if diag.abs() < 1.0e-300 {
            return None;
        }
        x[col] = s / diag;
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Newton-Jacobian rescue for a stalled SCC fixed point `q = g(q)`: builds the
/// numerical Jacobian `dg/dq` of the packed charge map and Newton-steps
/// `(I - dg/dq) dq = g(q) - q` to convergence.  For hard, small-gap references
/// (e.g. CO2) where the accelerated fixed-point iteration sloshes, the quadratic
/// Newton step breaks through.  `g_map` evaluates one SCC pass (input charges ->
/// output charges/shell-charges/multipoles).  Returns whether it converged.
// pub(crate) for the module split
pub(crate) fn newton_scc_rescue<F>(
    charges: &mut [f64],
    shell_charges: &mut [f64],
    multipoles: &mut [AtomicMultipole],
    charge_tolerance: f64,
    max_newton: usize,
    g_map: F,
) -> Result<bool>
where
    F: Fn(&[f64], &[f64], &[AtomicMultipole]) -> Result<(Vec<f64>, Vec<f64>, Vec<AtomicMultipole>)>,
{
    let h = 1.0e-4;
    for _ in 0..max_newton {
        let current = pack_scc_state(charges, shell_charges, None, multipoles);
        let n = current.len();
        // g_map can fail (e.g. a perturbed state); treat any failure as "give up
        // gracefully" so the rescue never errors out the whole calculation.
        let (gc, gs, gm) = match g_map(charges, shell_charges, multipoles) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        let g0 = pack_scc_state(&gc, &gs, None, &gm);
        let resid = g0
            .iter()
            .zip(current.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if resid < charge_tolerance {
            apply_scc_state(&g0, charges, shell_charges, None, multipoles);
            return Ok(true);
        }
        // Numerical Jacobian of g, assembled directly into the system (I - dg/dq).
        let mut amat = vec![0.0_f64; n * n];
        let mut cj = charges.to_vec();
        let mut sj = shell_charges.to_vec();
        let mut mj = multipoles.to_vec();
        for col in 0..n {
            let mut xp = current.clone();
            xp[col] += h;
            if !apply_scc_state(&xp, &mut cj, &mut sj, None, &mut mj) {
                amat[col * n + col] = 1.0;
                continue;
            }
            let (pc, ps, pm) = match g_map(&cj, &sj, &mj) {
                Ok(v) => v,
                // Column failed (e.g. perturbation tripped a guard): treat this
                // direction as having no response (identity column).
                Err(_) => {
                    amat[col * n + col] = 1.0;
                    continue;
                }
            };
            let gj = pack_scc_state(&pc, &ps, None, &pm);
            for row in 0..n {
                let jac = (gj[row] - g0[row]) / h;
                amat[row * n + col] = if row == col { 1.0 - jac } else { -jac };
            }
        }
        let rhs: Vec<f64> = g0.iter().zip(current.iter()).map(|(g, c)| g - c).collect();
        let Some(delta) = solve_dense_gauss(amat, rhs, n) else {
            return Ok(false);
        };
        let new_state: Vec<f64> = current
            .iter()
            .zip(delta.iter())
            .map(|(c, d)| c + d)
            .collect();
        if !apply_scc_state(&new_state, charges, shell_charges, None, multipoles) {
            return Ok(false);
        }
    }
    Ok(false)
}

// pub(crate) for the module split
pub(crate) fn update_active_level_shift(
    active: f64,
    decay: f64,
    previous_residual: Option<f64>,
    residual: f64,
) -> f64 {
    if !residual.is_finite() {
        return active;
    }
    let Some(prev) = previous_residual else {
        return active;
    };
    if !prev.is_finite() || prev <= 0.0 {
        return active;
    }
    // Diverging: engage (or strengthen) the virtual level shift to break the
    // oscillation.  A shift acts only on the virtual subspace, so it never moves
    // the self-consistent density or the occupied orbital energies -- the
    // converged answer (and every monotonically-converging reference, including
    // the regression tests) is unaffected; only the path is stabilized.
    if residual > 1.20 * prev {
        let engaged = if active > 0.0 {
            active * 2.0
        } else {
            AUTO_LEVEL_SHIFT_ON_DIVERGENCE
        };
        return engaged.min(MAX_AUTO_LEVEL_SHIFT);
    }
    // Converging: decay the shift back toward zero (unchanged behavior).
    if active <= 0.0 || residual >= 0.9 * prev {
        return active;
    }
    let fac = if decay.is_finite() && decay > 0.0 && decay < 1.0 {
        decay
    } else {
        0.5
    };
    let next = active * fac;
    if active > 1.0e-3 {
        next.max(1.0e-3)
    } else {
        next
    }
}

// pub(crate) for the module split
pub(crate) fn apply_mo_level_shift(
    fock: &mut Matrix,
    overlap: &Matrix,
    coeff: &Matrix,
    occupations: &[f64],
    shift: f64,
) -> Result<()> {
    if shift <= 0.0 {
        return Ok(());
    }
    let n = fock.rows();
    if fock.cols() != n || overlap.rows() != n || overlap.cols() != n || coeff.rows() != n {
        return Err(Gfn2Error::InvalidInput(
            "MO level-shift matrix dimension mismatch".to_string(),
        ));
    }
    if coeff.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "MO level-shift occupation dimension mismatch".to_string(),
        ));
    }
    let max_occ = occupations.iter().copied().fold(0.0_f64, f64::max);
    let spin_channel = max_occ <= 1.0 + 1.0e-10;
    let mut sc = Matrix::zeros(n, coeff.cols());
    for mu in 0..n {
        for mo in 0..coeff.cols() {
            let mut value = 0.0;
            for nu in 0..n {
                value += overlap[(mu, nu)] * coeff[(nu, mo)];
            }
            sc[(mu, mo)] = value;
        }
    }
    for mu in 0..n {
        for nu in 0..=mu {
            let mut value = 0.0;
            for mo in 0..coeff.cols() {
                let occ = occupations[mo];
                let factor = if spin_channel {
                    1.0 - 2.0 * occ
                } else {
                    1.0 - occ
                };
                value += sc[(mu, mo)] * shift * factor * sc[(nu, mo)];
            }
            fock[(mu, nu)] += value;
            if mu != nu {
                fock[(nu, mu)] += value;
            }
        }
    }
    Ok(())
}

pub fn mulliken_atomic_charges(
    basis: &BasisSet,
    overlap: &Matrix,
    density: &Matrix,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let analysis = mulliken_analysis(basis, overlap, density)?;
    Ok((analysis.atomic_populations, analysis.atomic_charges))
}

pub fn mulliken_analysis(
    basis: &BasisSet,
    overlap: &Matrix,
    density: &Matrix,
) -> Result<MullikenAnalysis> {
    let n = basis.len();
    if overlap.rows() != n || overlap.cols() != n || density.rows() != n || density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Mulliken analysis matrix shape mismatch".to_string(),
        ));
    }
    let nat = basis.reference_electrons.len();
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let p = density.as_slice();
    let s = overlap.as_slice();

    for nu in 0..n {
        let mut pop_nu = 0.0;
        let prow = nu * n;
        for kappa in 0..n {
            pop_nu += p[prow + kappa] * s[kappa * n + nu];
        }
        ao_populations[nu] = pop_nu;
        ao_charges[nu] = basis.aos[nu].reference_occ - pop_nu;
        let atom = basis.aos[nu].atom_index;
        let shell = basis.aos[nu].shell_index;
        atomic_populations[atom] += pop_nu;
        shell_charges[shell] += ao_charges[nu];
    }

    let atomic_charges = atomic_populations
        .iter()
        .enumerate()
        .map(|(i, &pop)| basis.reference_electrons[i] - pop)
        .collect();
    Ok(MullikenAnalysis {
        ao_populations,
        ao_charges,
        shell_charges,
        atomic_populations,
        atomic_charges,
    })
}

pub fn density_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    ints: &IntegralMatrices,
    density: &Matrix,
    charges: &[f64],
) -> Result<Vec<AtomicMultipole>> {
    let nat = system.atoms.len();
    if charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "charge length mismatch in multipole construction".to_string(),
        ));
    }
    let n = basis.len();
    let p = density.as_slice();
    let dx = ints.dipole_x.as_slice();
    let dy = ints.dipole_y.as_slice();
    let dz = ints.dipole_z.as_slice();
    let qxx = ints.quad_xx.as_slice();
    let qxy = ints.quad_xy.as_slice();
    let qyy = ints.quad_yy.as_slice();
    let qxz = ints.quad_xz.as_slice();
    let qyz = ints.quad_yz.as_slice();
    let qzz = ints.quad_zz.as_slice();
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    for nu in 0..n {
        let a = basis.aos[nu].atom_index;
        for kappa in 0..n {
            let idx_p = nu * n + kappa;
            let idx_m = kappa * n + nu;
            let rho = p[idx_p];
            if rho == 0.0 {
                continue;
            }
            dip[a].x -= rho * dx[idx_m];
            dip[a].y -= rho * dy[idx_m];
            dip[a].z -= rho * dz[idx_m];
            quad[a].xx -= rho * qxx[idx_m];
            quad[a].xy -= rho * qxy[idx_m];
            quad[a].yy -= rho * qyy[idx_m];
            quad[a].xz -= rho * qxz[idx_m];
            quad[a].yz -= rho * qyz[idx_m];
            quad[a].zz -= rho * qzz[idx_m];
        }
    }
    Ok((0..nat)
        .map(|a| AtomicMultipole::new(charges[a], dip[a], quad[a].gfn2_traceless()))
        .collect())
}

// pub(crate) for the module split
pub(crate) fn mulliken_and_multipoles_from_image_pairs(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_integral_pairs: &[AoImageIntegralPair],
    density: &Matrix,
) -> Result<(MullikenAnalysis, Vec<AtomicMultipole>)> {
    let n = basis.len();
    if density.rows() != n || density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Mulliken/CAMM density shape mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    if basis.reference_electrons.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "basis/system atom count mismatch in Mulliken/CAMM analysis".to_string(),
        ));
    }
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    let p = density.as_slice();

    for pair in image_integral_pairs {
        let mu = pair.mu;
        let nu = pair.nu;
        if mu >= n || nu >= n || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "AO image-pair index mismatch in Mulliken/CAMM analysis".to_string(),
            ));
        }
        let rho = p[nu * n + mu];
        if rho == 0.0 {
            continue;
        }
        let m = pair.moments;
        ao_populations[nu] += rho * m[0];
        let atom = pair.ket_atom;
        atomic_populations[atom] += rho * m[0];
        dip[atom].x -= rho * m[1];
        dip[atom].y -= rho * m[2];
        dip[atom].z -= rho * m[3];
        quad[atom].xx -= rho * m[4];
        quad[atom].xy -= rho * m[5];
        quad[atom].yy -= rho * m[6];
        quad[atom].xz -= rho * m[7];
        quad[atom].yz -= rho * m[8];
        quad[atom].zz -= rho * m[9];
    }

    for nu in 0..n {
        ao_charges[nu] = basis.aos[nu].reference_occ - ao_populations[nu];
        shell_charges[basis.aos[nu].shell_index] += ao_charges[nu];
    }
    let atomic_charges = atomic_populations
        .iter()
        .enumerate()
        .map(|(i, &pop)| basis.reference_electrons[i] - pop)
        .collect::<Vec<_>>();
    let multipoles = (0..nat)
        .map(|a| AtomicMultipole::new(atomic_charges[a], dip[a], quad[a].gfn2_traceless()))
        .collect::<Vec<_>>();
    Ok((
        MullikenAnalysis {
            ao_populations,
            ao_charges,
            shell_charges,
            atomic_populations,
            atomic_charges,
        },
        multipoles,
    ))
}

// pub(crate) for the module split
pub(crate) fn max_multipole_delta(a: &[AtomicMultipole], b: &[AtomicMultipole]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dq = (x.charge - y.charge).abs();
            let dm = (x.dipole - y.dipole).norm();
            let qt = (x.quadrupole.xx - y.quadrupole.xx)
                .abs()
                .max((x.quadrupole.xy - y.quadrupole.xy).abs())
                .max((x.quadrupole.yy - y.quadrupole.yy).abs())
                .max((x.quadrupole.xz - y.quadrupole.xz).abs())
                .max((x.quadrupole.yz - y.quadrupole.yz).abs())
                .max((x.quadrupole.zz - y.quadrupole.zz).abs());
            dq.max(dm).max(qt)
        })
        .fold(0.0, f64::max)
}

// pub(crate) for the module split
/// Starting atomic charges for the SCC: an explicit guess when the caller gave
/// one, otherwise the one [`ElectronicOptions::initial_guess`] asks for.
///
/// # Why the default is not zero
///
/// Zero charges are the wrong basin for a polar reference. The first
/// iterations then have to move a large amount of charge at once, and that is
/// exactly when a third-order term that goes as `q^3` — unbounded below for
/// `q < 0` — can be overshot into. Measured against tblite, starting from zero
/// is what lets a titanium halide converge, reporting success, onto a solution
/// whose titanium carries -6.44 e and which is several Hartree from the answer
/// every other route gives (`docs/measurements.md`). Both reference
/// implementations start from a superposition of atomic densities instead;
/// this starts from the EEQ-BC charges, which are the same idea with the
/// electronegativity equilibration this crate already carries for D4.
///
/// EEQ-BC is molecular-only, so a periodic system falls back to zero, as does
/// any structure the charge model refuses.
pub(crate) fn initial_atomic_charges_for(
    system: &crate::system::PeriodicSystem,
    options: &crate::electronic::ElectronicOptions,
) -> Vec<f64> {
    let nat = system.atoms.len();
    if options.initial_atomic_charges.is_some() {
        return initial_f64_or_zeros(&options.initial_atomic_charges, nat);
    }
    match options.initial_guess {
        crate::electronic::InitialGuess::Zero => vec![0.0; nat],
        crate::electronic::InitialGuess::Eeq => {
            match crate::eeqbc::eeqbc_charges(system, options.charge) {
                Ok(eeq) if eeq.q.len() == nat => eeq.q,
                _ => vec![0.0; nat],
            }
        }
    }
}

pub(crate) fn initial_f64_or_zeros(initial: &Option<Vec<f64>>, len: usize) -> Vec<f64> {
    match initial {
        Some(values) if values.len() == len => values.clone(),
        Some(values) => {
            // A warm start of the wrong length is a caller bug (typically a reused
            // calculator whose atom/shell count changed). Falling back to zeros is
            // still correct, but doing it silently hid the mistake.
            eprintln!(
                "warning: ignoring SCF warm-start data with wrong length {} (expected {})",
                values.len(),
                len
            );
            vec![0.0; len]
        }
        None => vec![0.0; len],
    }
}

// pub(crate) for the module split
pub(crate) fn initial_multipoles_or_default(
    initial: &Option<Vec<AtomicMultipole>>,
    len: usize,
) -> Vec<AtomicMultipole> {
    match initial {
        Some(values) if values.len() == len => values.clone(),
        _ => vec![AtomicMultipole::default(); len],
    }
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct SccDiisHistory {
    max_size: usize,
    targets: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
}

impl SccDiisHistory {
    // pub(crate) for the module split
    pub(crate) fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(2),
            targets: Vec::new(),
            residuals: Vec::new(),
        }
    }

    // pub(crate) for the module split
    pub(crate) fn clear(&mut self) {
        self.targets.clear();
        self.residuals.clear();
    }

    fn push(&mut self, target: Vec<f64>, residual: Vec<f64>) {
        if target.len() != residual.len() || target.is_empty() {
            return;
        }
        if self.targets.len() == self.max_size {
            self.targets.remove(0);
            self.residuals.remove(0);
        }
        self.targets.push(target);
        self.residuals.push(residual);
    }

    fn extrapolate(&self) -> Option<Vec<f64>> {
        let m = self.targets.len();
        if m < 2 || self.residuals.len() != m {
            return None;
        }
        let nvar = self.targets[0].len();
        if nvar == 0
            || self.targets.iter().any(|v| v.len() != nvar)
            || self.residuals.iter().any(|v| v.len() != nvar)
        {
            return None;
        }
        let dim = m + 1;
        let mut a = vec![vec![0.0_f64; dim]; dim];
        let mut b = vec![0.0_f64; dim];
        let mut scale = 0.0_f64;
        let mut gram_diagonal_min = f64::INFINITY;
        let gram = row_gram(&self.residuals).ok()?;
        for i in 0..m {
            for j in 0..m {
                let dot = gram[(i, j)];
                a[i][j] = dot;
                scale = scale.max(dot.abs());
                if i == j && dot.is_finite() {
                    gram_diagonal_min = gram_diagonal_min.min(dot.abs());
                }
            }
            a[i][m] = -1.0;
            a[m][i] = -1.0;
        }
        // Small Tikhonov regularization makes the Pulay B-matrix robust when
        // several SCC residuals become nearly linearly dependent.  This is a
        // metric-only safeguard; the extrapolated fixed point is unchanged as
        // the residuals leave the singular subspace.
        let cond_est = scale / (gram_diagonal_min + 1.0e-100);
        let reg_strength = if cond_est.is_finite() && cond_est > 1.0e10 {
            1.0e-8
        } else {
            1.0e-12
        };
        let reg = reg_strength * scale.max(1.0);
        for i in 0..m {
            a[i][i] += reg;
        }
        b[m] = -1.0;
        let coeff = solve_small_linear_system(a, b)?;
        let mut out = vec![0.0_f64; nvar];
        for i in 0..m {
            let c = coeff[i];
            if !c.is_finite() || c.abs() > 20.0 {
                return None;
            }
            for k in 0..nvar {
                out[k] += c * self.targets[i][k];
            }
        }
        if out.iter().all(|x| x.is_finite()) {
            Some(out)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct SccBroydenHistory {
    max_updates: usize,
    updates: usize,
    previous_x: Option<Vec<f64>>,
    previous_f: Option<Vec<f64>>,
    inverse_jacobian: Option<Vec<f64>>,
}

impl SccBroydenHistory {
    // pub(crate) for the module split
    pub(crate) fn new(max_updates: usize) -> Self {
        Self {
            max_updates: max_updates.max(1),
            updates: 0,
            previous_x: None,
            previous_f: None,
            inverse_jacobian: None,
        }
    }

    // pub(crate) for the module split
    pub(crate) fn clear(&mut self) {
        self.updates = 0;
        self.previous_x = None;
        self.previous_f = None;
        self.inverse_jacobian = None;
    }

    fn extrapolate(&mut self, x: &[f64], f: &[f64]) -> Option<Vec<f64>> {
        if x.len() != f.len()
            || x.is_empty()
            || x.len() > 2048
            || x.iter().chain(f.iter()).any(|v| !v.is_finite())
        {
            self.clear();
            return None;
        }
        let n = x.len();
        if self.inverse_jacobian.as_ref().map(|h| h.len()) != Some(n * n) {
            let mut h = vec![0.0_f64; n * n];
            for i in 0..n {
                h[i * n + i] = -1.0;
            }
            self.inverse_jacobian = Some(h);
            self.updates = 0;
        }
        if self.previous_x.is_none() || self.previous_f.is_none() {
            self.previous_x = Some(x.to_vec());
            self.previous_f = Some(f.to_vec());
            return None;
        }
        if let (Some(prev_x), Some(prev_f), Some(h)) = (
            self.previous_x.as_ref(),
            self.previous_f.as_ref(),
            self.inverse_jacobian.as_mut(),
        ) {
            if prev_x.len() == n && prev_f.len() == n {
                let dx = x
                    .iter()
                    .zip(prev_x.iter())
                    .map(|(&a, &b)| a - b)
                    .collect::<Vec<_>>();
                let df = f
                    .iter()
                    .zip(prev_f.iter())
                    .map(|(&a, &b)| a - b)
                    .collect::<Vec<_>>();
                let denom = dot_slice(&df, &df);
                if denom.is_finite() && denom > 1.0e-24 {
                    let hdf = dense_matvec_raw(h, n, &df);
                    for row in 0..n {
                        let corr = (dx[row] - hdf[row]) / denom;
                        for col in 0..n {
                            h[row * n + col] += corr * df[col];
                        }
                    }
                    self.updates += 1;
                    if self.updates > self.max_updates {
                        self.clear();
                        return None;
                    }
                }
            }
        }
        let h = self.inverse_jacobian.as_ref()?;
        let hf = dense_matvec_raw(h, n, f);
        let out = x
            .iter()
            .zip(hf.iter())
            .map(|(&xi, &hfi)| xi - hfi)
            .collect::<Vec<_>>();
        self.previous_x = Some(x.to_vec());
        self.previous_f = Some(f.to_vec());
        if out.iter().all(|v| v.is_finite()) {
            Some(out)
        } else {
            self.clear();
            None
        }
    }
}

fn dense_matvec_raw(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; n];
    for row in 0..n {
        let mut value = 0.0;
        for col in 0..n {
            value += a[row * n + col] * x[col];
        }
        out[row] = value;
    }
    out
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn solve_small_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > pivot_abs {
                pivot = row;
                pivot_abs = v;
            }
        }
        if pivot_abs < 1.0e-24 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let diag = a[col][col];
        for j in col..n {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    if b.iter().all(|x| x.is_finite()) {
        Some(b)
    } else {
        None
    }
}

// pub(crate) for the module split
pub(crate) fn pack_scc_state(
    charges: &[f64],
    shell_charges: &[f64],
    spin_shell_magnetizations: Option<&[f64]>,
    multipoles: &[AtomicMultipole],
) -> Vec<f64> {
    let spin_len = spin_shell_magnetizations.map(|s| s.len()).unwrap_or(0);
    let mut out =
        Vec::with_capacity(charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len());
    out.extend_from_slice(charges);
    out.extend_from_slice(shell_charges);
    if let Some(spin) = spin_shell_magnetizations {
        out.extend_from_slice(spin);
    }
    for m in multipoles {
        out.push(m.charge);
        out.push(m.dipole.x);
        out.push(m.dipole.y);
        out.push(m.dipole.z);
        out.push(m.quadrupole.xx);
        out.push(m.quadrupole.xy);
        out.push(m.quadrupole.yy);
        out.push(m.quadrupole.xz);
        out.push(m.quadrupole.yz);
        out.push(m.quadrupole.zz);
    }
    out
}

fn apply_scc_state(
    state: &[f64],
    charges: &mut [f64],
    shell_charges: &mut [f64],
    mut spin_shell_magnetizations: Option<&mut [f64]>,
    multipoles: &mut [AtomicMultipole],
) -> bool {
    let spin_len = spin_shell_magnetizations
        .as_ref()
        .map(|s| s.len())
        .unwrap_or(0);
    let expected = charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len();
    if state.len() != expected || state.iter().any(|x| !x.is_finite() || x.abs() > 1.0e4) {
        return false;
    }
    let mut k = 0usize;
    for x in charges.iter_mut() {
        *x = state[k];
        k += 1;
    }
    for x in shell_charges.iter_mut() {
        *x = state[k];
        k += 1;
    }
    if let Some(spin) = spin_shell_magnetizations.as_deref_mut() {
        for x in spin.iter_mut() {
            *x = state[k];
            k += 1;
        }
    }
    for m in multipoles.iter_mut() {
        m.charge = state[k];
        k += 1;
        m.dipole.x = state[k];
        k += 1;
        m.dipole.y = state[k];
        k += 1;
        m.dipole.z = state[k];
        k += 1;
        m.quadrupole.xx = state[k];
        k += 1;
        m.quadrupole.xy = state[k];
        k += 1;
        m.quadrupole.yy = state[k];
        k += 1;
        m.quadrupole.xz = state[k];
        k += 1;
        m.quadrupole.yz = state[k];
        k += 1;
        m.quadrupole.zz = state[k];
        k += 1;
    }
    true
}

// pub(crate) for the module split
pub(crate) fn apply_scc_state_trusted(
    state: &[f64],
    reference: &[f64],
    charges: &mut [f64],
    shell_charges: &mut [f64],
    spin_shell_magnetizations: Option<&mut [f64]>,
    multipoles: &mut [AtomicMultipole],
) -> bool {
    let spin_len = spin_shell_magnetizations
        .as_ref()
        .map(|s| s.len())
        .unwrap_or(0);
    if !scc_state_step_is_trusted(
        state,
        reference,
        charges.len(),
        shell_charges.len(),
        spin_len,
        multipoles.len(),
    ) {
        return false;
    }
    apply_scc_state(
        state,
        charges,
        shell_charges,
        spin_shell_magnetizations,
        multipoles,
    )
}

fn scc_state_step_is_trusted(
    state: &[f64],
    reference: &[f64],
    natomic: usize,
    nshell: usize,
    nspin: usize,
    nmultipole: usize,
) -> bool {
    let expected = natomic + nshell + nspin + 10 * nmultipole;
    if state.len() != expected
        || reference.len() != expected
        || state.iter().any(|x| !x.is_finite())
        || reference.iter().any(|x| !x.is_finite())
    {
        return false;
    }

    let mut k = 0usize;
    for _ in 0..natomic {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nshell {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nspin {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nmultipole {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
        for _ in 0..3 {
            if (state[k] - reference[k]).abs() > 2.0 {
                return false;
            }
            k += 1;
        }
        for _ in 0..6 {
            if (state[k] - reference[k]).abs() > 4.0 {
                return false;
            }
            k += 1;
        }
    }
    true
}

// pub(crate) for the module split
pub(crate) fn pack_scc_diis_weights(
    charges: &[f64],
    shell_charges: &[f64],
    spin_shell_magnetizations: Option<&[f64]>,
    multipoles: &[AtomicMultipole],
) -> Vec<f64> {
    // The physical SCC vector mixes dimensionless charges with dipoles and
    // quadrupoles in bohr/bohr^2 units.  A raw Euclidean residual lets the CAMM
    // blocks dominate the Pulay metric for transition-metal systems.  Scale only
    // the residual metric; the extrapolated SCC state itself stays in unscaled
    // physical units.
    let spin_len = spin_shell_magnetizations.map(|s| s.len()).unwrap_or(0);
    let mut w =
        Vec::with_capacity(charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len());
    w.extend(std::iter::repeat(1.0).take(charges.len()));
    w.extend(std::iter::repeat(1.0).take(shell_charges.len()));
    w.extend(std::iter::repeat(1.0).take(spin_len));
    let dip_weight = 1.0 / ANGSTROM_TO_BOHR;
    let quad_weight = dip_weight * dip_weight;
    for _ in multipoles {
        w.push(1.0); // atomic CAMM charge
        w.push(dip_weight); // dipole x
        w.push(dip_weight); // dipole y
        w.push(dip_weight); // dipole z
        w.push(quad_weight); // quadrupole xx
        w.push(quad_weight); // quadrupole xy
        w.push(quad_weight); // quadrupole yy
        w.push(quad_weight); // quadrupole xz
        w.push(quad_weight); // quadrupole yz
        w.push(quad_weight); // quadrupole zz
    }
    w
}

fn vector_difference_weighted(a: &[f64], b: &[f64], weights: &[f64]) -> Option<Vec<f64>> {
    if a.len() != b.len() || a.len() != weights.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b.iter())
            .zip(weights.iter())
            .map(|((x, y), w)| (x - y) * w)
            .collect(),
    )
}

// pub(crate) for the module split
pub(crate) fn vector_difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

// pub(crate) for the module split
pub(crate) fn try_diis_scc_update(
    options: &ElectronicOptions,
    iter: usize,
    current_state: Vec<f64>,
    target_state: Vec<f64>,
    metric_weights: &[f64],
    history: &mut SccDiisHistory,
) -> Option<Vec<f64>> {
    let residual = vector_difference_weighted(&target_state, &current_state, metric_weights)?;
    history.push(target_state, residual);
    if !options.scf_diis || iter < options.scf_diis_start.max(2) {
        return None;
    }
    let period = options.scf_diis_period.max(1);
    if period > 1 && (iter % period) != 0 {
        return None;
    }
    history.extrapolate()
}

// pub(crate) for the module split
pub(crate) fn try_broyden_scc_update(
    options: &ElectronicOptions,
    current_state: &[f64],
    residual: &[f64],
    history: &mut SccBroydenHistory,
) -> Option<Vec<f64>> {
    if !options.scf_broyden {
        history.clear();
        return None;
    }
    history.extrapolate(current_state, residual)
}

// pub(crate) for the module split
pub(crate) fn adaptive_scf_mixing(
    options: &ElectronicOptions,
    current_mixing: f64,
    previous_residual: Option<f64>,
    residual: f64,
) -> f64 {
    if !options.scf_adaptive_mixing || !residual.is_finite() || options.mixing <= 0.0 {
        return options.mixing;
    }
    let min_mix = options
        .scf_min_mixing
        .max(1.0e-4)
        .min(options.mixing.max(1.0e-4));
    let max_mix = options.scf_max_mixing.max(min_mix).min(1.0);
    let mut next = current_mixing.clamp(min_mix, max_mix);
    if let Some(prev) = previous_residual {
        if prev.is_finite() && prev > 0.0 {
            if residual > 1.20 * prev {
                next = (0.5 * next).max(min_mix);
            } else if residual < 0.70 * prev {
                next = (1.10 * next).min(max_mix);
            }
        }
    }
    next
}

// pub(crate) for the module split
pub(crate) fn mix_multipoles(old: &mut [AtomicMultipole], new_values: &[AtomicMultipole], mixing: f64) {
    let keep = 1.0 - mixing;
    for (dst, src) in old.iter_mut().zip(new_values.iter()) {
        dst.charge = mixing * src.charge + keep * dst.charge;
        dst.dipole = src.dipole * mixing + dst.dipole * keep;
        dst.quadrupole.xx = mixing * src.quadrupole.xx + keep * dst.quadrupole.xx;
        dst.quadrupole.xy = mixing * src.quadrupole.xy + keep * dst.quadrupole.xy;
        dst.quadrupole.yy = mixing * src.quadrupole.yy + keep * dst.quadrupole.yy;
        dst.quadrupole.xz = mixing * src.quadrupole.xz + keep * dst.quadrupole.xz;
        dst.quadrupole.yz = mixing * src.quadrupole.yz + keep * dst.quadrupole.yz;
        dst.quadrupole.zz = mixing * src.quadrupole.zz + keep * dst.quadrupole.zz;
    }
}

// pub(crate) for the module split
pub(crate) fn one_electron_energy(density: &Matrix, h0: &Matrix) -> f64 {
    let n = density.rows();
    let mut e = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            e += density[(mu, nu)] * h0[(mu, nu)];
        }
    }
    e
}

// GFN2 element kind used for the d-shell third-order scaling selector. This
// support table is not present in `param_gfn2-xtb.txt`.
const GFN2_KIND: [u8; 87] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
];
