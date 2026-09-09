// SPDX-License-Identifier: GPL-3.0-or-later
use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair, contracted_pair_bound};
use crate::lattice::ImageOffset;
use crate::linalg::{lowdin_solve_generalized, matrix_vector_product, EigenDecomposition, Matrix};
use crate::math::Vec3;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::collections::HashMap;
use std::f64::consts::PI;

const H0_WEXP: f64 = 0.5;
#[derive(Clone, Copy, Debug)]
pub struct KPoint {
    pub fractional: [f64; 3],
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct KPointGrid {
    pub mesh: [usize; 3],
    pub shifted: bool,
}

impl KPointGrid {
    pub fn gamma() -> Self {
        Self {
            mesh: [1, 1, 1],
            shifted: false,
        }
    }
    pub fn monkhorst_pack(mesh: [usize; 3], shifted: bool) -> Result<Vec<KPoint>> {
        if mesh.contains(&0) {
            return Err(Gfn2Error::InvalidInput(
                "k-point mesh dimensions must be >= 1".to_string(),
            ));
        }
        let n_total = (mesh[0] * mesh[1] * mesh[2]) as f64;
        let mut out = Vec::with_capacity(n_total as usize);
        for i in 0..mesh[0] {
            for j in 0..mesh[1] {
                for k in 0..mesh[2] {
                    let frac = [
                        mp_coord(i, mesh[0], shifted),
                        mp_coord(j, mesh[1], shifted),
                        mp_coord(k, mesh[2], shifted),
                    ];
                    out.push(KPoint {
                        fractional: frac,
                        weight: 1.0 / n_total,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn monkhorst_pack_with_time_reversal(
        mesh: [usize; 3],
        shifted: bool,
    ) -> Result<Vec<KPoint>> {
        monkhorst_pack_with_time_reversal(mesh, shifted)
    }
}

pub fn monkhorst_pack_with_time_reversal(mesh: [usize; 3], shifted: bool) -> Result<Vec<KPoint>> {
    let full = KPointGrid::monkhorst_pack(mesh, shifted)?;
    let mut reduced: Vec<KPoint> = Vec::new();
    let mut by_key: HashMap<[i64; 3], usize> = HashMap::new();
    for kp in full {
        let key = canonical_kpoint_key(kp.fractional);
        let neg = canonical_kpoint_key([-kp.fractional[0], -kp.fractional[1], -kp.fractional[2]]);
        if let Some(&idx) = by_key.get(&neg) {
            reduced[idx].weight += kp.weight;
        } else {
            by_key.insert(key, reduced.len());
            reduced.push(kp);
        }
    }
    Ok(reduced)
}

fn canonical_kpoint_key(frac: [f64; 3]) -> [i64; 3] {
    [
        canonical_kpoint_component(frac[0]),
        canonical_kpoint_component(frac[1]),
        canonical_kpoint_component(frac[2]),
    ]
}

fn canonical_kpoint_component(x: f64) -> i64 {
    let mut y = x - x.round();
    if y >= 0.5 {
        y -= 1.0;
    }
    if y < -0.5 {
        y += 1.0;
    }
    (y * 1.0e10).round() as i64
}

#[derive(Clone, Debug)]
pub struct BlochMatrices {
    pub h_re: Matrix,
    pub h_im: Matrix,
    pub s_re: Matrix,
    pub s_im: Matrix,
}

#[derive(Clone, Debug)]
pub struct KPointSolution {
    pub kpoint: KPoint,
    /// Physical complex bands after compacting the doubled realified spectrum.
    pub eigenvalues: Vec<f64>,
    /// Raw doubled spectrum of the realified generalized eigenproblem.
    pub eigenvalues_realified: Vec<f64>,
    pub eigenvectors_realified: Matrix,
}

pub fn solve_kpoint_bloch(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    kpoint: KPoint,
    cutoff: f64,
    eigen_tolerance: f64,
) -> Result<KPointSolution> {
    solve_kpoint_bloch_with_screening(system, params, basis, kpoint, cutoff, 0.0, eigen_tolerance)
}

pub fn solve_kpoint_bloch_with_screening(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    kpoint: KPoint,
    cutoff: f64,
    screening_threshold: f64,
    eigen_tolerance: f64,
) -> Result<KPointSolution> {
    let matrices = build_bloch_matrices_with_screening(
        system,
        params,
        basis,
        kpoint,
        cutoff,
        screening_threshold,
    )?;
    let (h, s) = matrices.realified()?;
    let eig = lowdin_solve_generalized(&h, &s, eigen_tolerance)?;
    let eigenvalues = compact_complex_eigenvalues_with_metric(&eig, &s, basis.len())?;
    Ok(KPointSolution {
        kpoint,
        eigenvalues,
        eigenvalues_realified: eig.values,
        eigenvectors_realified: eig.vectors,
    })
}

pub fn solve_kpoint_grid(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    grid: KPointGrid,
    cutoff: f64,
    eigen_tolerance: f64,
) -> Result<Vec<KPointSolution>> {
    solve_kpoint_grid_with_screening(system, params, basis, grid, cutoff, 0.0, eigen_tolerance)
}

pub fn solve_kpoint_grid_with_screening(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    grid: KPointGrid,
    cutoff: f64,
    screening_threshold: f64,
    eigen_tolerance: f64,
) -> Result<Vec<KPointSolution>> {
    validate_kpoint_grid_against_pbc(system, grid.mesh)?;
    KPointGrid::monkhorst_pack(grid.mesh, grid.shifted)?
        .into_iter()
        .map(|kp| {
            solve_kpoint_bloch_with_screening(
                system,
                params,
                basis,
                kp,
                cutoff,
                screening_threshold,
                eigen_tolerance,
            )
        })
        .collect()
}

pub fn build_bloch_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    kpoint: KPoint,
    cutoff: f64,
) -> Result<BlochMatrices> {
    build_bloch_matrices_with_screening(system, params, basis, kpoint, cutoff, 0.0)
}

pub fn build_bloch_matrices_with_screening(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    kpoint: KPoint,
    cutoff: f64,
    screening_threshold: f64,
) -> Result<BlochMatrices> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("Bloch k-points require a lattice".to_string()))?;
    validate_kpoint_against_pbc(lattice.periodic, kpoint)?;
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch matrix construction requires a positive finite --integral-cutoff".to_string(),
        ));
    }

    let n = basis.len();
    let mut h_re = Matrix::zeros(n, n);
    let mut h_im = Matrix::zeros(n, n);
    let mut s_re = Matrix::zeros(n, n);
    let mut s_im = Matrix::zeros(n, n);
    let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
    let screening_threshold = screening_threshold.max(0.0);

    // The Bloch diagnostic path used to scan every AO pair for every image and
    // then reject most entries by the atom-centre cutoff.  The cutoff criterion
    // is purely atom/image based, so enumerate the directed atom-image list first
    // and expand only retained AO blocks.  Home-cell on-site AO blocks are added
    // explicitly because the directed pair list skips origin self-pairs.
    for atom in 0..system.atoms.len() {
        accumulate_bloch_ao_block(
            system,
            params,
            basis,
            kpoint,
            ImageOffset::origin(),
            Vec3::zero(),
            &ao_by_atom[atom],
            &ao_by_atom[atom],
            screening_threshold,
            &mut h_re,
            &mut h_im,
            &mut s_re,
            &mut s_im,
        )?;
    }
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        accumulate_bloch_ao_block(
            system,
            params,
            basis,
            kpoint,
            pair.offset,
            pair.translation,
            &ao_by_atom[pair.i],
            &ao_by_atom[pair.j],
            screening_threshold,
            &mut h_re,
            &mut h_im,
            &mut s_re,
            &mut s_im,
        )
    })?;

    hermitize_complex_pair(&mut h_re, &mut h_im)?;
    hermitize_complex_pair(&mut s_re, &mut s_im)?;
    Ok(BlochMatrices {
        h_re,
        h_im,
        s_re,
        s_im,
    })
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

#[allow(clippy::too_many_arguments)]
fn accumulate_bloch_ao_block(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    kpoint: KPoint,
    offset: ImageOffset,
    translation: Vec3,
    mu_list: &[usize],
    nu_list: &[usize],
    screening_threshold: f64,
    h_re: &mut Matrix,
    h_im: &mut Matrix,
    s_re: &mut Matrix,
    s_im: &mut Matrix,
) -> Result<()> {
    let phase = bloch_phase(kpoint, offset);
    let c = phase.cos();
    let s = phase.sin();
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
            let pair = contracted_pair(&basis.aos[mu], &basis.aos[nu], rmu, rnu);
            let overlap = pair.0;
            let hpair = h0_pair(params, system, basis, mu, nu, offset, overlap)?;
            s_re[(mu, nu)] += overlap * c;
            s_im[(mu, nu)] += overlap * s;
            h_re[(mu, nu)] += hpair * c;
            h_im[(mu, nu)] += hpair * s;
        }
    }
    Ok(())
}

fn hermitize_complex_pair(re: &mut Matrix, im: &mut Matrix) -> Result<()> {
    if re.rows() != re.cols() || im.rows() != im.cols() || re.rows() != im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex Hermitian symmetrization shape mismatch".to_string(),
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

impl BlochMatrices {
    pub fn realified(&self) -> Result<(Matrix, Matrix)> {
        Ok((
            realify_hermitian(&self.h_re, &self.h_im)?,
            realify_hermitian(&self.s_re, &self.s_im)?,
        ))
    }
}

pub fn compact_complex_eigenvalues(realified: &EigenDecomposition, norb: usize) -> Vec<f64> {
    // Backward-compatible fallback for callers that do not have the overlap metric.
    // Prefer `compact_complex_eigenvalues_with_metric`: adjacent-pair averaging is
    // not reliable when distinct physical bands are degenerate.
    let mut out = Vec::with_capacity(norb);
    for band in 0..norb {
        let i = 2 * band;
        if i + 1 < realified.values.len() {
            out.push(0.5 * (realified.values[i] + realified.values[i + 1]));
        } else if i < realified.values.len() {
            out.push(realified.values[i]);
        } else {
            break;
        }
    }
    out
}

pub fn compact_complex_eigenvalues_with_metric(
    realified: &EigenDecomposition,
    metric: &Matrix,
    norb: usize,
) -> Result<Vec<f64>> {
    let dim = 2 * norb;
    if realified.vectors.rows() != dim
        || realified.vectors.cols() < dim
        || realified.values.len() < dim
        || metric.rows() != dim
        || metric.cols() != dim
    {
        return Err(Gfn2Error::InvalidInput(
            "realified complex eigensystem dimension mismatch".to_string(),
        ));
    }
    let mut used = vec![false; dim];
    let mut out = Vec::with_capacity(norb);
    for seed in 0..dim {
        if used[seed] {
            continue;
        }
        let metric_j_seed = realified_j_metric_vector(&realified.vectors, metric, seed, norb)?;
        let mut best: Option<(usize, f64)> = None;
        for cand in 0..dim {
            if cand == seed || used[cand] {
                continue;
            }
            let score =
                realified_partner_overlap_from_metric(&realified.vectors, cand, &metric_j_seed)
                    .abs();
            match best {
                Some((_, current)) if current >= score => {}
                _ => best = Some((cand, score)),
            }
        }
        let partner = match best {
            Some((idx, score)) if score > 1.0e-6 => idx,
            _ => nearest_unused_energy_partner(&realified.values, &used, seed, dim).ok_or_else(
                || {
                    Gfn2Error::InvalidInput(
                        "could not pair realified complex eigenvalue".to_string(),
                    )
                },
            )?,
        };
        let split = (realified.values[partner] - realified.values[seed]).abs();
        let scale = realified.values[partner]
            .abs()
            .max(realified.values[seed].abs())
            .max(1.0);
        if split > 1.0e-5 * scale {
            return Err(Gfn2Error::InvalidInput(format!("realified complex eigenvalue pair split is too large: roots {seed}/{partner}, split {split:.3e}")));
        }
        used[seed] = true;
        used[partner] = true;
        out.push(0.5 * (realified.values[seed] + realified.values[partner]));
        if out.len() == norb {
            break;
        }
    }
    if out.len() != norb {
        return Err(Gfn2Error::InvalidInput(format!(
            "realified complex compaction produced {} bands, expected {norb}",
            out.len()
        )));
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

fn realified_j_metric_vector(
    vectors: &Matrix,
    metric: &Matrix,
    seed: usize,
    norb: usize,
) -> Result<Vec<f64>> {
    let dim = 2 * norb;
    let mut j_seed = vec![0.0; dim];
    for col in 0..dim {
        j_seed[col] = if col < norb {
            -vectors[(col + norb, seed)]
        } else {
            vectors[(col - norb, seed)]
        };
    }
    matrix_vector_product(metric, &j_seed)
}

fn realified_partner_overlap_from_metric(
    vectors: &Matrix,
    cand: usize,
    metric_j_seed: &[f64],
) -> f64 {
    let mut dot = 0.0;
    for row in 0..metric_j_seed.len() {
        dot += vectors[(row, cand)] * metric_j_seed[row];
    }
    dot
}

fn nearest_unused_energy_partner(
    values: &[f64],
    used: &[bool],
    seed: usize,
    dim: usize,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for cand in 0..dim {
        if cand == seed || used[cand] {
            continue;
        }
        let score = (values[cand] - values[seed]).abs();
        match best {
            Some((_, current)) if current <= score => {}
            _ => best = Some((cand, score)),
        }
    }
    best.map(|(idx, _)| idx)
}

fn validate_kpoint_grid_against_pbc(system: &PeriodicSystem, mesh: [usize; 3]) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("Bloch k-point grids require a lattice".to_string())
    })?;
    for axis in 0..3 {
        if !lattice.periodic[axis] && mesh[axis] != 1 {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point mesh along non-periodic axis {axis} must be 1, got {}",
                mesh[axis]
            )));
        }
    }
    Ok(())
}

fn validate_kpoint_against_pbc(periodic: [bool; 3], kpoint: KPoint) -> Result<()> {
    for axis in 0..3 {
        if !periodic[axis] && kpoint.fractional[axis].abs() > 1.0e-12 {
            return Err(Gfn2Error::InvalidInput(format!(
                "non-periodic axis {axis} requires Gamma k component, got {}",
                kpoint.fractional[axis]
            )));
        }
    }
    Ok(())
}

fn h0_pair(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
) -> Result<f64> {
    let smu = basis.shell_of_ao(mu);
    let snu = basis.shell_of_ao(nu);
    if mu == nu && offset.is_origin() {
        return Ok(basis.aos[mu].hdiag_ha * overlap);
    }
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
    let poly = shell_poly_factor(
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
    Ok(0.5 * k * (basis.aos[mu].hdiag_ha + basis.aos[nu].hdiag_ha) * zeta_scale * poly * overlap)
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

#[allow(clippy::too_many_arguments)]
fn shell_poly_factor(
    params: &crate::params::Gfn2Parameters,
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
        .unwrap_or_else(|| crate::math::Vec3::zero());
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= 1.0e-12 {
        return Ok(1.0);
    }
    // Per-atom `atom.arad` overlay when installed, else the table.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    Ok((1.0 + 0.01 * ipoly * scaled) * (1.0 + 0.01 * jpoly * scaled))
}

fn bloch_phase(kpoint: KPoint, offset: ImageOffset) -> f64 {
    2.0 * PI
        * (kpoint.fractional[0] * offset.n[0] as f64
            + kpoint.fractional[1] * offset.n[1] as f64
            + kpoint.fractional[2] * offset.n[2] as f64)
}

/// Mesh coordinate `i` of `n` along one axis, folded into `[-1/2, 1/2)`.
///
/// The default (`shifted == false`) is the GAMMA-CENTRED mesh `i/n`. Every
/// coordinate is a multiple of `1/n` for every `n`, which is what makes the
/// mesh closed under the point group of ANY lattice, and what makes it the
/// fold of an `n1 x n2 x n3` supercell's Gamma point.
///
/// The previous default was `i/n - 1/2`. That is the same SET for even `n`,
/// but for odd `n` it is not: `n = 3` gave `{-1/2, -1/6, 1/6}`, which is not a
/// subset of `(1/3)Z`. For a lattice whose point group mixes the primitive
/// reciprocal axes - fcc is the everyday case - such a mesh is not closed
/// under the point group, and the symmetry it breaks is visible in the
/// answers: a cubic crystal came out with its triply degenerate optical
/// phonons split. `the_default_mesh_is_closed_under_the_fcc_point_group` pins
/// the property, and `the_old_default_was_not_closed_for_odd_meshes` keeps a
/// record of what it is protecting against.
///
/// With `shifted == true` this is the textbook Monkhorst-Pack prescription
/// `(2r - n - 1)/(2n)`, which offsets the mesh by half a step for even `n` and
/// coincides with the Gamma-centred mesh for odd `n`.
fn mp_coord(i: usize, n: usize, shifted: bool) -> f64 {
    if n == 1 {
        return 0.0;
    }
    if shifted {
        return (i as f64 + 0.5) / n as f64 - 0.5;
    }
    let u = i as f64 / n as f64;
    if u >= 0.5 {
        u - 1.0
    } else {
        u
    }
}

fn realify_hermitian(re: &Matrix, im: &Matrix) -> Result<Matrix> {
    if re.rows() != re.cols() || im.rows() != im.cols() || re.rows() != im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex matrix realification shape mismatch".to_string(),
        ));
    }
    let n = re.rows();
    let mut out = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = re[(i, j)];
            out[(i, j + n)] = -im[(i, j)];
            out[(i + n, j)] = im[(i, j)];
            out[(i + n, j + n)] = re[(i, j)];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod mesh_tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::math::Mat3;

    /// The face-centred cubic primitive cell, whose point group mixes all
    /// three primitive reciprocal axes. That mixing is what makes a mesh's
    /// closure a real constraint rather than a formality.
    fn fcc(a: f64) -> Lattice {
        Lattice::new(
            Mat3::from_columns(
                Vec3::new(0.0, a / 2.0, a / 2.0),
                Vec3::new(a / 2.0, 0.0, a / 2.0),
                Vec3::new(a / 2.0, a / 2.0, 0.0),
            ),
            [true, true, true],
        )
        .expect("fcc cell is non-singular")
    }

    /// Fractional reciprocal coordinates of `f` after the Cartesian rotation
    /// `r`: build the Cartesian wavevector, rotate it, and project back onto
    /// the direct lattice vectors.
    fn rotated_fractional(lattice: &Lattice, f: [f64; 3], r: [[f64; 3]; 3]) -> [f64; 3] {
        let b = lattice.reciprocal_vectors_2pi();
        let k = b[0] * f[0] + b[1] * f[1] + b[2] * f[2];
        let ka = k.to_array();
        let rotated = Vec3::new(
            r[0][0] * ka[0] + r[0][1] * ka[1] + r[0][2] * ka[2],
            r[1][0] * ka[0] + r[1][1] * ka[1] + r[1][2] * ka[2],
            r[2][0] * ka[0] + r[2][1] * ka[1] + r[2][2] * ka[2],
        );
        let two_pi = 2.0 * PI;
        [
            rotated.dot(lattice.cell.col[0]) / two_pi,
            rotated.dot(lattice.cell.col[1]) / two_pi,
            rotated.dot(lattice.cell.col[2]) / two_pi,
        ]
    }

    fn contains_modulo_one(mesh: &[KPoint], f: [f64; 3]) -> bool {
        mesh.iter().any(|kp| {
            (0..3).all(|c| {
                let d = f[c] - kp.fractional[c];
                (d - d.round()).abs() < 1.0e-9
            })
        })
    }

    /// A 90 degree rotation about z and a 3-fold about [111]: between them
    /// they generate enough of the cubic group to expose any axis mixing.
    fn cubic_generators() -> [[[f64; 3]; 3]; 2] {
        [
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    }

    #[test]
    fn the_default_mesh_is_gamma_centred_for_every_n() {
        for n in 1..=8_usize {
            let mesh = KPointGrid::monkhorst_pack([n, n, n], false).expect("mesh");
            assert_eq!(mesh.len(), n * n * n);
            assert!(
                mesh.iter()
                    .any(|kp| kp.fractional.iter().all(|c| c.abs() < 1.0e-12)),
                "n = {n}: the mesh does not contain Gamma"
            );
            for kp in &mesh {
                for c in kp.fractional {
                    let m = c * n as f64;
                    assert!(
                        (m - m.round()).abs() < 1.0e-9,
                        "n = {n}: coordinate {c} is not a multiple of 1/n"
                    );
                    assert!((-0.5..0.5).contains(&c), "n = {n}: {c} is outside [-1/2, 1/2)");
                }
            }
        }
    }

    #[test]
    fn the_default_mesh_is_closed_under_the_fcc_point_group() {
        // The property the phonon spectrum of a cubic crystal depends on: if
        // the sampled set is not mapped onto itself, the sampled energy is not
        // cubic, and degenerate modes come out split.
        let lattice = fcc(6.74);
        for n in 1..=6_usize {
            let mesh = KPointGrid::monkhorst_pack([n, n, n], false).expect("mesh");
            for r in cubic_generators() {
                for kp in &mesh {
                    let image = rotated_fractional(&lattice, kp.fractional, r);
                    assert!(
                        contains_modulo_one(&mesh, image),
                        "n = {n}: {:?} leaves the mesh under a cubic rotation",
                        kp.fractional
                    );
                }
            }
        }
    }

    #[test]
    fn the_old_default_was_not_closed_for_odd_meshes() {
        // Kept as the record of the defect: `i/n - 1/2` is fine for even `n`
        // and broken for odd `n`, which is why the fix could leave every even
        // mesh alone.
        let lattice = fcc(6.74);
        let old = |i: usize, n: usize| i as f64 / n as f64 - 0.5;
        for n in 2..=6_usize {
            let mesh: Vec<KPoint> = (0..n)
                .flat_map(|i| {
                    (0..n).flat_map(move |j| {
                        (0..n).map(move |k| KPoint {
                            fractional: [old(i, n), old(j, n), old(k, n)],
                            weight: 1.0 / (n * n * n) as f64,
                        })
                    })
                })
                .collect();
            let closed = cubic_generators().iter().all(|r| {
                mesh.iter()
                    .all(|kp| contains_modulo_one(&mesh, rotated_fractional(&lattice, kp.fractional, *r)))
            });
            assert_eq!(
                closed,
                n % 2 == 0,
                "n = {n}: the old mesh's closure was expected to hold only for even n"
            );
        }
    }

    #[test]
    fn even_meshes_are_the_same_set_as_before_the_fix() {
        // The fix had to leave every even mesh alone, because those were
        // already the Gamma-centred set under a different enumeration order.
        for n in [2_usize, 4, 6, 8] {
            let mesh = KPointGrid::monkhorst_pack([n, 1, 1], false).expect("mesh");
            let mut got: Vec<f64> = mesh.iter().map(|kp| kp.fractional[0]).collect();
            let mut want: Vec<f64> = (0..n).map(|i| i as f64 / n as f64 - 0.5).collect();
            got.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            want.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() < 1.0e-15, "n = {n}: {got:?} vs {want:?}");
            }
        }
    }

    #[test]
    fn the_shifted_mesh_is_the_textbook_monkhorst_pack() {
        // u_r = (2r - n - 1)/(2n), r = 1..n.
        for n in 1..=6_usize {
            let mesh = KPointGrid::monkhorst_pack([n, 1, 1], true).expect("mesh");
            for (i, kp) in mesh.iter().enumerate() {
                let want = if n == 1 {
                    0.0
                } else {
                    (2.0 * (i as f64 + 1.0) - n as f64 - 1.0) / (2.0 * n as f64)
                };
                assert!(
                    (kp.fractional[0] - want).abs() < 1.0e-15,
                    "n = {n}, i = {i}: {} vs {want}",
                    kp.fractional[0]
                );
            }
        }
    }
}
