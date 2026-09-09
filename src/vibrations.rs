// SPDX-License-Identifier: GPL-3.0-or-later
//! Vibrational analysis shared by the CLI (`--freq`), the NN-xTB trainer's
//! frequency loss and the DFPT Gamma-point path: the rigid-body (Eckart)
//! subspace, an orthonormal basis of its complement, and the internal normal
//! modes obtained by diagonalising the mass-weighted Hessian INSIDE that
//! complement.
//!
//! # Why a complement basis instead of a projector plus a selection step
//!
//! The previous implementation projected the mass-weighted Hessian with
//! `P = I - sum q qᵀ` and then diagonalised the full `3N x 3N` matrix, which
//! leaves `n` eigenpairs of numerically zero eigenvalue in the spectrum. Two
//! copies of that code (`nn::freq_modes` and the CLI) then disagreed about
//! what to do with them: one discarded the `n` eigenpairs of smallest
//! `|lambda|` — i.e. it ASSUMED the smallest-magnitude modes were the
//! projected ones, which is false exactly when an internal mode is flat or
//! when the rank of the rigid-body set was mis-decided (a quasi-linear
//! molecule) — and the other printed all `3N` values as if the residues were
//! vibrations. Here the projected-out subspace is KNOWN, so the Hessian is
//! transformed into an orthonormal basis `B` of its orthogonal complement and
//! the `(3N - n) x (3N - n)` block `Bᵀ H B` is diagonalised. Exactly `3N - n`
//! modes come out and there is no selection step at all.
//!
//! # Which rigid motions are zero modes
//!
//! A rigid motion is a zero mode of the fixed-cell Hessian when it is a
//! symmetry of the whole (possibly infinite) structure:
//!
//! * translations along any axis — always (3);
//! * rotations about the centre of mass — only when every periodic lattice
//!   vector is mapped onto itself, i.e. the axis is parallel to all of them.
//!   A molecule keeps 3 (2 when linear, 0 for a single atom); a 1D-periodic
//!   wire keeps the one rotation about its periodic axis (none when every
//!   atom lies on that axis, because the generator is then a translation); a
//!   2D slab and a 3D crystal keep none, since rotating the atoms of the home
//!   cell about the slab normal does not rotate their images.
//!
//! The linearity decision uses [`collinear_axis`] with [`LINEAR_TOL_BOHR`],
//! the SAME predicate the dataset loader uses to decide whether a
//! `frequencies_cm=` record carries `3N - 5` or `3N - 6` values, so the
//! trainer's mode count agrees with the reference count by construction.

use crate::error::{Gfn2Error, Result};
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::linalg::{symmetric_eigen_jacobi, Matrix};
use crate::math::Vec3;
use crate::system::PeriodicSystem;

/// `cm^-1` per `sqrt(Eh / (bohr^2 amu))`: `sqrt(E_h / (a_0^2 u)) / (2 pi c)`.
/// The only definition in the crate; `nn::freq_modes`, `dfpt` and the CLI
/// re-export it.
pub const CM_PER_SQRT_AU: f64 = 5140.4848;

/// Largest perpendicular distance (bohr) from the axis through the two most
/// distant atoms at which a structure still counts as linear. Genuinely bent
/// molecules deviate by >= 0.1 bohr, so the value is not delicate; it is
/// shared with the dataset loader so both sides count modes the same way.
pub const LINEAR_TOL_BOHR: f64 = 1.0e-3;

/// Numerical rank threshold for a rigid-body vector after Gram-Schmidt
/// against the vectors already accepted. The rank is decided GEOMETRICALLY
/// before this is reached; a smaller residual means the geometric decision
/// and the vectors disagree, which is an error rather than a silent drop.
const RIGID_BODY_RANK_TOL: f64 = 1.0e-8;

/// Acceptance threshold for a Cartesian unit vector as a complement-basis
/// column after Gram-Schmidt. The unit vectors span everything, so with `n`
/// rigid-body vectors at most `n` of them fail this test.
const COMPLEMENT_ACCEPT_TOL: f64 = 1.0e-3;

fn sub3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm3(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn perpendicular_distance(point: &[f64; 3], origin: &[f64; 3], axis_hat: &[f64; 3]) -> f64 {
    let r = sub3(point, origin);
    let along = r[0] * axis_hat[0] + r[1] * axis_hat[1] + r[2] * axis_hat[2];
    norm3(&[
        r[0] - along * axis_hat[0],
        r[1] - along * axis_hat[1],
        r[2] - along * axis_hat[2],
    ])
}

/// Unit axis of the line through the two most distant atoms if every atom
/// lies within `tol` of it, else `None`.
///
/// Zero, one or two atoms are always collinear (`Some`, with an arbitrary
/// axis when there is no direction to name); so is a set of coincident atoms.
/// The predicate is exactly the dataset loader's former
/// `positions_are_collinear`, which now delegates here.
pub fn collinear_axis(positions_bohr: &[[f64; 3]], tol: f64) -> Option<[f64; 3]> {
    let n = positions_bohr.len();
    if n < 2 {
        return Some([0.0, 0.0, 1.0]);
    }
    let mut best = (0usize, 1usize, 0.0_f64);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = norm3(&sub3(&positions_bohr[i], &positions_bohr[j]));
            if d > best.2 {
                best = (i, j, d);
            }
        }
    }
    if best.2 <= 0.0 {
        return Some([0.0, 0.0, 1.0]);
    }
    let origin = positions_bohr[best.0];
    let axis = sub3(&positions_bohr[best.1], &origin);
    let axis_hat = [axis[0] / best.2, axis[1] / best.2, axis[2] / best.2];
    if positions_bohr
        .iter()
        .all(|p| perpendicular_distance(p, &origin, &axis_hat) < tol)
    {
        Some(axis_hat)
    } else {
        None
    }
}

/// Two-pass (CGS2) Gram-Schmidt of `v` against `basis`; returns the norm of
/// the remainder and leaves `v` normalised when that norm is non-zero.
fn orthogonalize_twice(v: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    for _pass in 0..2 {
        for q in basis {
            let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for (vi, qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * qi;
            }
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for vi in v.iter_mut() {
            *vi /= norm;
        }
    }
    norm
}

/// The mass-weighted rigid-body subspace of a structure: orthonormal
/// translation vectors followed by the rotation vectors that are zero modes
/// of the fixed-cell Hessian (see the module documentation).
#[derive(Clone, Debug)]
pub struct RigidBodySubspace {
    /// Orthonormal, mass-weighted (`sqrt(m_a)` per atom) vectors of length
    /// `3N`: translations first, then rotations.
    pub vectors: Vec<Vec<f64>>,
    /// Always 3 for one or more atoms.
    pub n_translations: usize,
    /// 0..=3, by the periodic dimensionality and the linearity of the structure.
    pub n_rotations: usize,
}

impl RigidBodySubspace {
    /// Number of rigid-body vectors (`3N - len()` internal modes remain).
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether the subspace is empty (never, for a non-empty structure).
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }
}

/// Rotation axes (unit vectors) whose rigid rotation about the centre of mass
/// is a zero mode, by periodic dimensionality and geometry.
fn rotation_axes(system: &PeriodicSystem, positions: &[[f64; 3]], com: Vec3) -> Vec<Vec3> {
    let n = positions.len();
    match periodic_dimensionality(system.lattice.as_ref()) {
        PeriodicDimensionality::ZeroD => {
            if n <= 1 {
                return Vec::new();
            }
            match collinear_axis(positions, LINEAR_TOL_BOHR) {
                Some(u) => {
                    // Two axes perpendicular to the molecular axis, built from
                    // the Cartesian axis least aligned with it.
                    let u = Vec3::new(u[0], u[1], u[2]);
                    let seeds = [
                        Vec3::new(1.0, 0.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                    ];
                    let seed = seeds
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            a.dot(u)
                                .abs()
                                .partial_cmp(&b.dot(u).abs())
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap_or(seeds[0]);
                    let e1 = u.cross(seed);
                    let e1 = e1 / e1.norm();
                    let e2 = u.cross(e1);
                    let e2 = e2 / e2.norm();
                    vec![e1, e2]
                }
                None => vec![
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ],
            }
        }
        PeriodicDimensionality::OneD { periodic_axis } => {
            let lattice = system
                .lattice
                .as_ref()
                .expect("OneD dimensionality implies a lattice");
            let u = lattice.cell.col[periodic_axis];
            let u = u / u.norm();
            let u_arr = [u.x, u.y, u.z];
            let com_arr = [com.x, com.y, com.z];
            // Every atom on the wire axis: the rotation generator is a
            // translation, already in the subspace.
            let on_axis = positions
                .iter()
                .all(|p| perpendicular_distance(p, &com_arr, &u_arr) < LINEAR_TOL_BOHR);
            if on_axis {
                Vec::new()
            } else {
                vec![u]
            }
        }
        PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => Vec::new(),
    }
}

/// Build the mass-weighted rigid-body subspace of `system` (masses in amu,
/// one per atom).
pub fn rigid_body_subspace(system: &PeriodicSystem, masses: &[f64]) -> Result<RigidBodySubspace> {
    let n = system.atoms.len();
    if n == 0 {
        return Err(Gfn2Error::InvalidInput(
            "rigid-body subspace: the structure has no atoms".to_string(),
        ));
    }
    if masses.len() != n {
        return Err(Gfn2Error::InvalidInput(format!(
            "rigid-body subspace: {} masses for {n} atoms",
            masses.len()
        )));
    }
    if masses.iter().any(|&m| !(m > 0.0)) {
        return Err(Gfn2Error::InvalidInput(
            "rigid-body subspace: every atom needs a positive mass".to_string(),
        ));
    }
    let ndim = 3 * n;
    let msqrt: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let total_mass: f64 = masses.iter().sum();
    let mut com = Vec3::zero();
    for (a, atom) in system.atoms.iter().enumerate() {
        com += atom.position * masses[a];
    }
    com = com / total_mass;
    let positions: Vec<[f64; 3]> = system
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();

    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(6);
    // Translations: disjoint support per axis, hence orthonormal after the
    // 1/sqrt(M) normalisation; run them through the same Gram-Schmidt anyway
    // so every accepted vector is treated alike.
    for axis in 0..3 {
        let mut t = vec![0.0; ndim];
        for a in 0..n {
            t[3 * a + axis] = msqrt[a];
        }
        let norm = orthogonalize_twice(&mut t, &vectors);
        if norm <= RIGID_BODY_RANK_TOL {
            return Err(Gfn2Error::InvalidInput(format!(
                "rigid-body subspace: translation along axis {axis} is degenerate"
            )));
        }
        vectors.push(t);
    }
    let axes = rotation_axes(system, &positions, com);
    let n_rotations = axes.len();
    for (k, u) in axes.iter().enumerate() {
        let mut r = vec![0.0; ndim];
        for (a, atom) in system.atoms.iter().enumerate() {
            let d = u.cross(atom.position - com);
            r[3 * a] = msqrt[a] * d.x;
            r[3 * a + 1] = msqrt[a] * d.y;
            r[3 * a + 2] = msqrt[a] * d.z;
        }
        let norm = orthogonalize_twice(&mut r, &vectors);
        if norm <= RIGID_BODY_RANK_TOL {
            return Err(Gfn2Error::InvalidInput(format!(
                "rigid-body subspace: rotation {k} about ({:.3}, {:.3}, {:.3}) has no \
                 independent component (residual norm {norm:.2e}); the geometric rank \
                 decision disagrees with the geometry",
                u.x, u.y, u.z
            )));
        }
        vectors.push(r);
    }
    Ok(RigidBodySubspace {
        vectors,
        n_translations: 3,
        n_rotations,
    })
}

/// An orthonormal basis (as `ndim x (ndim - n)` columns) of the orthogonal
/// complement of `subspace`.
///
/// Built deterministically by pivoted two-pass Gram-Schmidt of the `ndim`
/// Cartesian unit vectors: they are visited in ascending order of their
/// overlap `sum_k q_k[i]^2` with the subspace (ties by index), each is
/// orthogonalised against the subspace and the columns accepted so far, and
/// accepted when its remainder has norm at least [`COMPLEMENT_ACCEPT_TOL`].
/// The process stops after `ndim - n` columns. Visiting the least-overlapping
/// unit vectors first means the dropped ones are those the rigid-body set
/// already covers best, which keeps the basis well conditioned; because the
/// unit vectors span everything, the construction always terminates with a
/// full basis even when that ordering is degenerate.
pub fn internal_complement_basis(subspace: &RigidBodySubspace, ndim: usize) -> Result<Matrix> {
    let n = subspace.len();
    if subspace.vectors.iter().any(|q| q.len() != ndim) {
        return Err(Gfn2Error::InvalidInput(
            "complement basis: rigid-body vector length does not match the dimension".to_string(),
        ));
    }
    if n > ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "complement basis: {n} rigid-body vectors in a {ndim}-dimensional space"
        )));
    }
    let m = ndim - n;
    let overlap: Vec<f64> = (0..ndim)
        .map(|i| subspace.vectors.iter().map(|q| q[i] * q[i]).sum())
        .collect();
    let mut order: Vec<usize> = (0..ndim).collect();
    order.sort_by(|&a, &b| {
        overlap[a]
            .partial_cmp(&overlap[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut accepted: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut against: Vec<Vec<f64>> = subspace.vectors.clone();
    for &i in &order {
        if accepted.len() == m {
            break;
        }
        let mut e = vec![0.0; ndim];
        e[i] = 1.0;
        let norm = orthogonalize_twice(&mut e, &against);
        if norm >= COMPLEMENT_ACCEPT_TOL {
            against.push(e.clone());
            accepted.push(e);
        }
    }
    if accepted.len() != m {
        return Err(Gfn2Error::InvalidInput(format!(
            "complement basis: found only {} of {m} independent directions",
            accepted.len()
        )));
    }
    let mut basis = Matrix::zeros(ndim, m);
    for (col, e) in accepted.iter().enumerate() {
        for (row, value) in e.iter().enumerate() {
            basis[(row, col)] = *value;
        }
    }
    Ok(basis)
}

/// Internal normal modes of a structure, in ascending order of the
/// mass-weighted eigenvalue.
#[derive(Clone, Debug)]
pub struct VibrationalModes {
    /// Signed harmonic wavenumbers in `cm^-1` (negative = imaginary).
    pub frequencies_cm: Vec<f64>,
    /// Mass-weighted eigenvalues `lambda_i` in `Eh / (bohr^2 amu)`, same order.
    pub lambdas: Vec<f64>,
    /// Unit-norm Cartesian displacement directions `d_i = v_i / |v_i|` with
    /// `v_i = M^{-1/2} q_i`, same order.
    pub cart_directions: Vec<Vec<f64>>,
    /// `|v_i|^2` in `amu^-1`, same order: the factor converting the
    /// unit-direction curvature `d_iᵀ H d_i` back to `lambda_i = v_iᵀ H v_i`.
    pub vnorm2: Vec<f64>,
    /// Number of projected translations (3).
    pub n_translations: usize,
    /// Number of projected rotations (0..=3).
    pub n_rotations: usize,
}

impl VibrationalModes {
    /// Number of projected rigid-body motions, `3N - len(frequencies_cm)`.
    pub fn n_projected(&self) -> usize {
        self.n_translations + self.n_rotations
    }
}

/// Internal modes of an already mass-weighted, symmetric matrix `hmw`
/// (`Eh / (bohr^2 amu)`) with an explicit rigid-body subspace. `masses` (amu,
/// one per atom) are needed to map the mass-weighted eigenvectors back to
/// Cartesian displacements.
pub fn internal_modes_mass_weighted(
    hmw: &Matrix,
    masses: &[f64],
    subspace: &RigidBodySubspace,
) -> Result<VibrationalModes> {
    let ndim = hmw.rows();
    if hmw.cols() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "internal modes: the mass-weighted Hessian is not square".to_string(),
        ));
    }
    if 3 * masses.len() != ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "internal modes: {} masses for a {ndim}-dimensional Hessian",
            masses.len()
        )));
    }
    let n_rigid = subspace.len();
    if n_rigid >= ndim {
        return Err(Gfn2Error::InvalidInput(
            "vibrational modes: no internal degrees of freedom".to_string(),
        ));
    }
    let m = ndim - n_rigid;
    let basis = internal_complement_basis(subspace, ndim)?;
    let basis_t = basis.transpose();
    let mut h_int = basis_t.matmul(hmw)?.matmul(&basis)?;
    for i in 0..m {
        for j in (i + 1)..m {
            let s = 0.5 * (h_int[(i, j)] + h_int[(j, i)]);
            h_int[(i, j)] = s;
            h_int[(j, i)] = s;
        }
    }
    let eig = symmetric_eigen_jacobi(&h_int, 1.0e-12, 100)?;
    let msqrt: Vec<f64> = (0..ndim).map(|i| masses[i / 3].sqrt()).collect();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        eig.values[a]
            .partial_cmp(&eig.values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut frequencies_cm = Vec::with_capacity(m);
    let mut lambdas = Vec::with_capacity(m);
    let mut cart_directions = Vec::with_capacity(m);
    let mut vnorm2 = Vec::with_capacity(m);
    for &k in &order {
        let lam = eig.values[k];
        frequencies_cm.push(lam.signum() * lam.abs().sqrt() * CM_PER_SQRT_AU);
        lambdas.push(lam);
        // q = B y (unit norm, orthogonal to the rigid-body set by construction),
        // v = M^{-1/2} q.
        let mut v = vec![0.0_f64; ndim];
        let mut norm2 = 0.0;
        for i in 0..ndim {
            let mut q = 0.0;
            for c in 0..m {
                q += basis[(i, c)] * eig.vectors[(c, k)];
            }
            let val = q / msqrt[i];
            v[i] = val;
            norm2 += val * val;
        }
        let norm = norm2.sqrt();
        for val in v.iter_mut() {
            *val /= norm;
        }
        cart_directions.push(v);
        vnorm2.push(norm2);
    }
    Ok(VibrationalModes {
        frequencies_cm,
        lambdas,
        cart_directions,
        vnorm2,
        n_translations: subspace.n_translations,
        n_rotations: subspace.n_rotations,
    })
}

/// Atomic masses (amu) of a structure from the crate's mass table.
pub fn atomic_masses(system: &PeriodicSystem) -> Result<Vec<f64>> {
    let masses: Vec<f64> = system
        .atoms
        .iter()
        .map(|a| crate::data_tables::relative_atomic_mass(a.z))
        .collect();
    if let Some(bad) = masses.iter().position(|m| !(*m > 0.0)) {
        return Err(Gfn2Error::InvalidInput(format!(
            "vibrational modes: atom {bad} (Z = {}) has no positive relative atomic mass",
            system.atoms[bad].z
        )));
    }
    Ok(masses)
}

/// Mass-weight and symmetrise a Cartesian Hessian (`Eh/bohr^2`) into
/// `Eh / (bohr^2 amu)`.
pub fn mass_weighted_hessian(hessian: &Matrix, masses: &[f64]) -> Result<Matrix> {
    let ndim = 3 * masses.len();
    if hessian.rows() != ndim || hessian.cols() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "vibrational modes: Hessian dimension does not match the atom count".to_string(),
        ));
    }
    let msqrt: Vec<f64> = (0..ndim).map(|i| masses[i / 3].sqrt()).collect();
    let mut hmw = Matrix::zeros(ndim, ndim);
    for i in 0..ndim {
        for j in 0..ndim {
            let v = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            hmw[(i, j)] = v / (msqrt[i] * msqrt[j]);
        }
    }
    Ok(hmw)
}

/// Internal normal modes of a Cartesian Hessian (`Eh/bohr^2`): mass-weight,
/// build the rigid-body subspace of the structure, and diagonalise inside its
/// complement. Exactly `3N - n` modes are returned, `n` being 6 for a bent
/// molecule, 5 for a linear one, 4 for a 1D wire (3 if every atom is on the
/// wire axis) and 3 for a slab or a crystal.
pub fn internal_modes(system: &PeriodicSystem, hessian: &Matrix) -> Result<VibrationalModes> {
    let masses = atomic_masses(system)?;
    let hmw = mass_weighted_hessian(hessian, &masses)?;
    let subspace = rigid_body_subspace(system, &masses)?;
    internal_modes_mass_weighted(&hmw, &masses, &subspace)
}

/// Translational-invariance (acoustic sum rule) residual of a Cartesian
/// Hessian: `max_{row, beta} |sum_b H[row, 3b + beta]|`, which is zero for an
/// exact Hessian because translating every atom together costs no energy.
pub fn acoustic_sum_rule_residual(hessian: &Matrix) -> f64 {
    let nat = hessian.rows() / 3;
    let mut max_abs = 0.0_f64;
    for row in 0..hessian.rows() {
        for beta in 0..3 {
            let mut sum = 0.0;
            for atom_b in 0..nat {
                sum += hessian[(row, 3 * atom_b + beta)];
            }
            max_abs = max_abs.max(sum.abs());
        }
    }
    max_abs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::hessian::{compute_hessian, HessianMode, HessianOptions, HESSIAN_CPHF_DEFAULTS};
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    const BOHR: f64 = 1.8897259886;

    fn atom(z: u8, x: f64, y: f64, zc: f64) -> Atom {
        Atom {
            z,
            position: Vec3::new(x, y, zc),
        }
    }

    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                atom(8, 0.0, -0.0024138852 * BOHR, 0.0),
                atom(1, 0.7620624543 * BOHR, 0.5872069426 * BOHR, 0.0),
                atom(1, -0.7620624543 * BOHR, 0.5872069426 * BOHR, 0.0),
            ],
            None,
        )
    }

    /// The xtb oracle water geometry (bohr), NOT a stationary point of GFN2.
    fn water_oracle() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                atom(8, 0.0, 0.0, -0.735_785_861_095_51),
                atom(1, 1.441_831_528_684_59, 0.0, 0.367_892_930_547_75),
                atom(1, -1.441_831_528_684_59, 0.0, 0.367_892_930_547_75),
            ],
            None,
        )
    }

    fn co2(oy_offset_bohr: f64) -> PeriodicSystem {
        let d = 1.1626 * BOHR;
        PeriodicSystem::new(
            vec![
                atom(6, 0.0, 0.0, 0.0),
                atom(8, d, oy_offset_bohr, 0.0),
                atom(8, -d, 0.0, 0.0),
            ],
            None,
        )
    }

    fn h2_along(axis: usize, lattice: Option<Lattice>) -> PeriodicSystem {
        let mut a = Vec3::zero();
        let mut b = Vec3::zero();
        match axis {
            0 => {
                a.x = -0.7;
                b.x = 0.7;
            }
            1 => {
                a.y = -0.7;
                b.y = 0.7;
            }
            _ => {
                a.z = -0.7;
                b.z = 0.7;
            }
        }
        let shift = Vec3::new(6.0, 6.0, 6.0);
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: a + shift,
                },
                Atom {
                    z: 1,
                    position: b + shift,
                },
            ],
            lattice,
        )
    }

    fn cube(periodic: [bool; 3]) -> Lattice {
        Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            periodic,
        )
        .unwrap()
    }

    fn synthetic_hessian(ndim: usize) -> Matrix {
        let mut h = Matrix::zeros(ndim, ndim);
        for i in 0..ndim {
            for j in 0..ndim {
                h[(i, j)] = if i == j { 1.0 } else { 0.0 } + 0.01 * (i + j) as f64 / ndim as f64;
            }
        }
        h
    }

    fn gfn2_hessian(system: &PeriodicSystem, cphf_tol: f64) -> Matrix {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut eo = ElectronicOptions::default();
        eo.charge_tolerance = 1.0e-12;
        let electronic = run_electronic_core(system, &model, eo.clone()).unwrap();
        let mut cphf = HESSIAN_CPHF_DEFAULTS;
        cphf.tol = cphf_tol;
        compute_hessian(
            system,
            &model,
            &electronic,
            HessianOptions {
                include_fixed_charge: true,
                include_d4: true,
                include_aes_frozen: true,
                include_cphf_response: true,
                include_direct_pulay: true,
                mode: HessianMode::Analytic,
                finite_difference_step: 1.0e-4,
                electronic_options: Some(eo),
                cphf,
            },
        )
        .unwrap()
        .hessian
    }

    /// The legacy algorithm (projector + smallest-|lambda| selection), kept
    /// here verbatim as the reference the new route must reproduce on a
    /// well-behaved molecule.
    fn legacy_modes(system: &PeriodicSystem, hessian: &Matrix) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let masses = atomic_masses(system).unwrap();
        let ndim = 3 * masses.len();
        let msqrt: Vec<f64> = (0..ndim).map(|i| masses[i / 3].sqrt()).collect();
        let hmw = mass_weighted_hessian(hessian, &masses).unwrap();
        let total_mass: f64 = masses.iter().sum();
        let mut com = Vec3::zero();
        for (a, atom) in system.atoms.iter().enumerate() {
            com += atom.position * masses[a];
        }
        com = com / total_mass;
        let push = |mut v: Vec<f64>, basis: &mut Vec<Vec<f64>>| {
            for q in basis.iter() {
                let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for (vi, qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
            let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1.0e-8 {
                for vi in v.iter_mut() {
                    *vi /= norm;
                }
                basis.push(v);
            }
        };
        let mut eckart: Vec<Vec<f64>> = Vec::new();
        for axis in 0..3 {
            let mut t = vec![0.0; ndim];
            for a in 0..masses.len() {
                t[3 * a + axis] = msqrt[3 * a];
            }
            push(t, &mut eckart);
        }
        for axis in 0..3 {
            let mut r = vec![0.0; ndim];
            for (a, atom) in system.atoms.iter().enumerate() {
                let p = atom.position - com;
                let d = match axis {
                    0 => Vec3::new(0.0, -p.z, p.y),
                    1 => Vec3::new(p.z, 0.0, -p.x),
                    _ => Vec3::new(-p.y, p.x, 0.0),
                };
                r[3 * a] = msqrt[3 * a] * d.x;
                r[3 * a + 1] = msqrt[3 * a] * d.y;
                r[3 * a + 2] = msqrt[3 * a] * d.z;
            }
            push(r, &mut eckart);
        }
        let n_eckart = eckart.len();
        let mut p = Matrix::identity(ndim);
        for q in &eckart {
            for i in 0..ndim {
                for j in 0..ndim {
                    p[(i, j)] -= q[i] * q[j];
                }
            }
        }
        let hp = p.matmul(&hmw).unwrap().matmul(&p).unwrap();
        let eig = symmetric_eigen_jacobi(&hp, 1.0e-12, 100).unwrap();
        let mut order: Vec<usize> = (0..ndim).collect();
        order.sort_by(|&a, &b| eig.values[a].abs().partial_cmp(&eig.values[b].abs()).unwrap());
        let mut internal: Vec<usize> = order[n_eckart..].to_vec();
        internal.sort_by(|&a, &b| eig.values[a].partial_cmp(&eig.values[b]).unwrap());
        let mut lambdas = Vec::new();
        let mut dirs = Vec::new();
        let mut vn2 = Vec::new();
        for &k in &internal {
            lambdas.push(eig.values[k]);
            let mut v = vec![0.0; ndim];
            let mut norm2 = 0.0;
            for i in 0..ndim {
                v[i] = eig.vectors[(i, k)] / msqrt[i];
                norm2 += v[i] * v[i];
            }
            let norm = norm2.sqrt();
            for x in v.iter_mut() {
                *x /= norm;
            }
            dirs.push(v);
            vn2.push(norm2);
        }
        (lambdas, dirs, vn2)
    }

    fn counts(system: &PeriodicSystem) -> (usize, usize, usize) {
        let masses = atomic_masses(system).unwrap();
        let sub = rigid_body_subspace(system, &masses).unwrap();
        let modes = internal_modes(system, &synthetic_hessian(3 * masses.len())).unwrap();
        (sub.n_translations, sub.n_rotations, modes.frequencies_cm.len())
    }

    #[test]
    fn wavenumber_constant_is_sqrt_hartree_per_bohr2_amu_over_two_pi_c() {
        // CODATA 2018: E_h = 4.3597447222071e-18 J, a_0 = 5.29177210903e-11 m,
        // u = 1.66053906660e-27 kg, c = 2.99792458e10 cm/s.
        let eh = 4.3597447222071e-18_f64;
        let a0 = 5.29177210903e-11_f64;
        let amu = 1.66053906660e-27_f64;
        let c_cm = 2.99792458e10_f64;
        let expected = (eh / (a0 * a0 * amu)).sqrt() / (2.0 * std::f64::consts::PI * c_cm);
        assert!(
            ((expected - CM_PER_SQRT_AU) / expected).abs() < 1.0e-6,
            "CM_PER_SQRT_AU {CM_PER_SQRT_AU} vs CODATA {expected}"
        );
    }

    #[test]
    fn rigid_body_counts_follow_periodic_dimensionality() {
        assert_eq!(counts(&water()), (3, 3, 3));
        assert_eq!(counts(&co2(0.0)), (3, 2, 4));
        assert_eq!(counts(&h2_along(0, None)), (3, 2, 1));
        // A single atom has no internal degrees of freedom at all.
        let single = PeriodicSystem::new(vec![atom(10, 0.0, 0.0, 0.0)], None);
        let masses = atomic_masses(&single).unwrap();
        let sub = rigid_body_subspace(&single, &masses).unwrap();
        assert_eq!((sub.n_translations, sub.n_rotations), (3, 0));
        assert!(internal_modes(&single, &synthetic_hessian(3)).is_err());
        // Crystal and slab: translations only.
        assert_eq!(counts(&h2_along(0, Some(cube([true, true, true])))), (3, 0, 3));
        assert_eq!(counts(&h2_along(0, Some(cube([true, true, false])))), (3, 0, 3));
        // Wire along z: a perpendicular H2 keeps the rotation about z, an
        // H2 lying on the axis does not (its generator is a translation).
        assert_eq!(counts(&h2_along(0, Some(cube([false, false, true])))), (3, 1, 2));
        assert_eq!(counts(&h2_along(2, Some(cube([false, false, true])))), (3, 0, 3));
    }

    #[test]
    fn subspace_and_complement_are_orthonormal() {
        for system in [
            water(),
            co2(0.0),
            h2_along(0, None),
            h2_along(0, Some(cube([false, false, true]))),
            h2_along(1, Some(cube([true, true, true]))),
        ] {
            let masses = atomic_masses(&system).unwrap();
            let ndim = 3 * masses.len();
            let sub = rigid_body_subspace(&system, &masses).unwrap();
            for (a, qa) in sub.vectors.iter().enumerate() {
                for (b, qb) in sub.vectors.iter().enumerate() {
                    let dot: f64 = qa.iter().zip(qb).map(|(x, y)| x * y).sum();
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1.0e-13, "Q^T Q [{a},{b}] = {dot}");
                }
            }
            let basis = internal_complement_basis(&sub, ndim).unwrap();
            assert_eq!(basis.cols(), ndim - sub.len());
            for a in 0..basis.cols() {
                for b in 0..basis.cols() {
                    let mut dot = 0.0;
                    for i in 0..ndim {
                        dot += basis[(i, a)] * basis[(i, b)];
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1.0e-13, "B^T B [{a},{b}] = {dot}");
                }
                for q in &sub.vectors {
                    let mut dot = 0.0;
                    for i in 0..ndim {
                        dot += basis[(i, a)] * q[i];
                    }
                    assert!(dot.abs() < 1.0e-13, "B^T Q leak {dot}");
                }
            }
        }
    }

    #[test]
    fn complement_drop_choice_is_the_largest_overlaps_and_is_deterministic() {
        let system = water();
        let masses = atomic_masses(&system).unwrap();
        let ndim = 9;
        let sub = rigid_body_subspace(&system, &masses).unwrap();
        let b1 = internal_complement_basis(&sub, ndim).unwrap();
        let b2 = internal_complement_basis(&sub, ndim).unwrap();
        for i in 0..ndim {
            for c in 0..b1.cols() {
                assert_eq!(b1[(i, c)].to_bits(), b2[(i, c)].to_bits());
            }
        }
        // The columns are the Gram-Schmidt remainders of unit vectors taken in
        // ascending overlap order; the first accepted column therefore points
        // mostly along the least-overlapping unit vector.
        let overlap: Vec<f64> = (0..ndim)
            .map(|i| sub.vectors.iter().map(|q| q[i] * q[i]).sum())
            .collect();
        let least = (0..ndim)
            .min_by(|&a, &b| overlap[a].partial_cmp(&overlap[b]).unwrap().then(a.cmp(&b)))
            .unwrap();
        let col0: Vec<f64> = (0..ndim).map(|i| b1[(i, 0)]).collect();
        let dominant = (0..ndim)
            .max_by(|&a, &b| col0[a].abs().partial_cmp(&col0[b].abs()).unwrap())
            .unwrap();
        assert_eq!(dominant, least);
    }

    #[test]
    fn internal_modes_reproduce_the_legacy_projection_on_water() {
        let system = water();
        let hessian = gfn2_hessian(&system, HESSIAN_CPHF_DEFAULTS.tol);
        let modes = internal_modes(&system, &hessian).unwrap();
        let (lam_old, dir_old, vn2_old) = legacy_modes(&system, &hessian);
        assert_eq!(modes.frequencies_cm.len(), 3);
        assert_eq!(lam_old.len(), 3);
        for i in 0..3 {
            let scale = lam_old[i].abs().max(1.0);
            assert!(
                (modes.lambdas[i] - lam_old[i]).abs() <= 1.0e-10 * scale,
                "lambda {i}: {} vs legacy {}",
                modes.lambdas[i],
                lam_old[i]
            );
            let w_old = lam_old[i].signum() * lam_old[i].abs().sqrt() * CM_PER_SQRT_AU;
            assert!((modes.frequencies_cm[i] - w_old).abs() < 1.0e-6);
            let dot: f64 = modes.cart_directions[i].iter().zip(&dir_old[i]).map(|(a, b)| a * b).sum();
            assert!((dot.abs() - 1.0).abs() < 1.0e-8, "direction {i} overlap {dot}");
            assert!(((modes.vnorm2[i] - vn2_old[i]) / vn2_old[i]).abs() < 1.0e-10);
        }
    }

    /// At a non-stationary geometry the rotational block of the mass-weighted
    /// Hessian is NOT zero (`H (omega x r) = omega x g`), and one of its
    /// eigenvalues is negative: the legacy CLI printed this water as having an
    /// imaginary mode at -150.66 cm^-1. Inside the complement it is gone.
    #[test]
    fn non_stationary_water_rotational_block_is_projected_not_reported() {
        let system = water_oracle();
        let hessian = gfn2_hessian(&system, 1.0e-12);
        let modes = internal_modes(&system, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 3);
        for &f in &modes.frequencies_cm {
            assert!(f > 0.0, "internal mode reported imaginary: {f}");
        }
        for (f, want) in modes.frequencies_cm.iter().zip([1561.18, 3623.05, 3629.71]) {
            assert!((f - want).abs() < 5.0, "mode {f} vs recorded {want}");
        }
        // The full mass-weighted spectrum still has the rotational residues,
        // and its most negative eigenvector lies in the rigid-body subspace.
        let masses = atomic_masses(&system).unwrap();
        let hmw = mass_weighted_hessian(&hessian, &masses).unwrap();
        let eig = symmetric_eigen_jacobi(&hmw, 1.0e-12, 100).unwrap();
        let k = (0..9)
            .min_by(|&a, &b| eig.values[a].partial_cmp(&eig.values[b]).unwrap())
            .unwrap();
        let w = eig.values[k].signum() * eig.values[k].abs().sqrt() * CM_PER_SQRT_AU;
        assert!(w < -100.0, "expected the -150 cm^-1 rotational residue, got {w}");
        let sub = rigid_body_subspace(&system, &masses).unwrap();
        let weight: f64 = sub
            .vectors
            .iter()
            .map(|q| (0..9).map(|i| q[i] * eig.vectors[(i, k)]).sum::<f64>().powi(2))
            .sum();
        assert!(weight > 0.9, "the negative mode is not rigid-body: weight {weight}");
    }

    /// A flat internal mode (lambda = 0 exactly) must survive with its
    /// direction. The legacy magnitude sort had seven ~1e-16 candidates here
    /// and kept an arbitrary one.
    #[test]
    fn a_flat_internal_mode_survives_with_its_direction() {
        let system = water();
        let masses = atomic_masses(&system).unwrap();
        let ndim = 9;
        let sub = rigid_body_subspace(&system, &masses).unwrap();
        let basis = internal_complement_basis(&sub, ndim).unwrap();
        for target in [[0.0, 0.05, 0.4], [-2.5e-3, 0.05, 0.4]] {
            let mut hmw = Matrix::zeros(ndim, ndim);
            for (c, lam) in target.iter().enumerate() {
                for i in 0..ndim {
                    for j in 0..ndim {
                        hmw[(i, j)] += lam * basis[(i, c)] * basis[(j, c)];
                    }
                }
            }
            for (k, q) in sub.vectors.iter().enumerate() {
                let mu = 0.1 + 0.1 * k as f64;
                for i in 0..ndim {
                    for j in 0..ndim {
                        hmw[(i, j)] += mu * q[i] * q[j];
                    }
                }
            }
            let modes = internal_modes_mass_weighted(&hmw, &masses, &sub).unwrap();
            assert_eq!(modes.lambdas.len(), 3);
            for (got, want) in modes.lambdas.iter().zip(target) {
                assert!((got - want).abs() < 1.0e-13, "lambda {got} vs {want}");
            }
            if target[0] < 0.0 {
                assert!(modes.frequencies_cm[0] < -250.0 && modes.frequencies_cm[0] > -265.0);
            }
            // Mass-weighted q_0 = M^{1/2} v_0 is the flat direction b_0 and every
            // returned q is orthogonal to the rigid-body vectors.
            for (i, d) in modes.cart_directions.iter().enumerate() {
                let mut q: Vec<f64> = (0..ndim).map(|r| d[r] * masses[r / 3].sqrt()).collect();
                let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in q.iter_mut() {
                    *x /= norm;
                }
                if i == 0 {
                    let dot: f64 = (0..ndim).map(|r| q[r] * basis[(r, 0)]).sum();
                    assert!((dot.abs() - 1.0).abs() < 1.0e-10, "flat mode direction lost: {dot}");
                }
                for rb in &sub.vectors {
                    let dot: f64 = q.iter().zip(rb).map(|(a, b)| a * b).sum();
                    assert!(dot.abs() < 1.0e-12, "rigid-body leak {dot}");
                }
            }
        }
    }

    #[test]
    fn linear_co2_has_four_modes_with_a_degenerate_bend() {
        let system = co2(0.0);
        let hessian = gfn2_hessian(&system, HESSIAN_CPHF_DEFAULTS.tol);
        let modes = internal_modes(&system, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 4);
        assert!((modes.frequencies_cm[0] - modes.frequencies_cm[1]).abs() < 1.0e-6);
        assert!(modes.frequencies_cm.iter().all(|f| *f > 0.0));
    }

    /// Within the linearity tolerance the dataset says 3N-5; the projection
    /// must agree instead of treating the molecule as bent (which projects
    /// one bend out and leaves the other).
    #[test]
    fn quasi_linear_co2_within_tolerance_keeps_both_bends() {
        let bent = co2(1.0e-5);
        let hessian = gfn2_hessian(&bent, HESSIAN_CPHF_DEFAULTS.tol);
        let modes = internal_modes(&bent, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 4);
        assert!((modes.frequencies_cm[0] - modes.frequencies_cm[1]).abs() < 0.1);
        let positions: Vec<[f64; 3]> = bent.atoms.iter().map(|a| [a.position.x, a.position.y, a.position.z]).collect();
        assert!(collinear_axis(&positions, LINEAR_TOL_BOHR).is_some());
        let really_bent = co2(0.2 * BOHR);
        let hessian = gfn2_hessian(&really_bent, HESSIAN_CPHF_DEFAULTS.tol);
        let modes = internal_modes(&really_bent, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 3);
        let positions: Vec<[f64; 3]> = really_bent.atoms.iter().map(|a| [a.position.x, a.position.y, a.position.z]).collect();
        assert!(collinear_axis(&positions, LINEAR_TOL_BOHR).is_none());
    }

    #[test]
    fn acoustic_sum_rule_residual_is_zero_for_a_translation_invariant_matrix() {
        let system = water();
        let hessian = gfn2_hessian(&system, 1.0e-12);
        assert!(acoustic_sum_rule_residual(&hessian) < 1.0e-9);
        let mut broken = hessian.clone();
        broken[(0, 0)] += 1.0e-3;
        assert!((acoustic_sum_rule_residual(&broken) - 1.0e-3).abs() < 1.0e-9);
    }
}
