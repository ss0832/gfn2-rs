// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** divide-and-conquer (DC) density construction for the
//! GFN2-xTB SCC energy path — molecular, Gamma-periodic and k-point (Bloch)
//! references alike.
//!
//! The DC step replaces only the eigen-solve + density-build half of an SCC
//! iteration.  The Hamiltonian, overlap, isotropic/third-order SCC kernels,
//! AES, D4 and the Ewald long-range electrostatics stay exact and full-system
//! on every iteration, so the DC approximation is confined to the one-particle
//! density matrix.
//!
//! Each subsystem owns a disjoint set of *core* atoms plus a *buffer* shell of
//! every atom within `buffer_radius` of a core atom.  The subsystem block of
//! the current H/S is diagonalized on its own; a single common Fermi level ties
//! all subsystem spectra together, and the density is reassembled with
//! normalized Yang-Lee partition weights.
//!
//! Divide-and-conquer applied to extended tight-binding follows M. Nishida,
//! K. Fujiwara, T. Taketsugu, M. Kobayashi, "Divide-And-Conquer Extended
//! Tight-Binding Molecular Dynamics: A General-Purpose, Very Large-Scale
//! Quantum Molecular Dynamics Method", *J. Comput. Chem.* **46**, e70255
//! (2025), DOI [10.1002/jcc.70255](https://doi.org/10.1002/jcc.70255) (this
//! module is an independent implementation of the DC-xTB idea on this crate's
//! SCC machinery; the DC density partition itself goes back to Yang & Lee's
//! divide-and-conquer density-matrix formulation).
//!
//! # Analytic nuclear gradient (fixed partition)
//!
//! [`crate::native_gradient::native_analytic_gradient`] with `dc_enabled` set
//! differentiates the DC **Mermin free energy** (`total_free`, the value the DC
//! energy path reports as `total_energy`, *including* the partition-weighted
//! `-T*S` entropy term) at **fixed partition**: the atom-to-core assignment and
//! the buffer lists are treated as geometry-independent during the
//! differentiation.  No DC-specific contraction code is needed; the standard
//! gradient machinery runs with the DC matrices stored on the result:
//!
//! * `P_DC = sum_a p^a o (C^a 2f C^aT)` and the energy-weighted
//!   `W_DC = sum_a p^a o (C^a 2f eps C^aT)` built by [`dc_density_step`]
//!   (`o` = Hadamard weight, `p^a` = normalized Yang-Lee pair weights) replace
//!   the exact `P`/`W` in the band/Pulay, SCC/D4 scalar-fold, AES and CN
//!   contractions.  Every energy term is a plain functional of `P_DC`, so all
//!   explicit-geometry and potential-fold terms are exact for *any* density;
//!   only the density-response part `Tr(F dP_DC) + d(-T S)` needs the DC
//!   eigen-structure.
//! * Expanding `dP_DC` with first-order perturbation theory of each exact
//!   subsystem problem `H^a C = S^a C eps`, the response splits into (i) the
//!   orthonormality (Pulay) part, (ii) occupation shifts
//!   `df_i = f'(eps_i)(d eps_i - d mu)`, and (iii) off-diagonal rotations
//!   weighted by `h_ij := C_i^T (p^a o H^a) C_j`.  In the **saturated-buffer
//!   regime** (every subsystem covers every atom, so `sum_a p^a = 1` on all AO
//!   pairs and all subsystems share one spectrum) the identities
//!   `sum_a h^a_ij = eps_j delta_ij` and `sum_a n^a_i = 1` make (i) collapse to
//!   exactly `-Tr(W_DC dS)`, make (iii) vanish, and reduce the `df` coefficient
//!   to `2 mu sum_i d(n_i f_i) = mu dN = 0` at fixed electron count (the
//!   common-Fermi-level constraint `sum_{a,i} n^a_i f_i = N/2`; the mu-shift
//!   cancellation is asserted numerically by the gradient tests, not assumed).
//!   The DC gradient is then *exact* for the DC free energy, which is what the
//!   1e-6 FD acceptance tests below verify on multi-subsystem partitions.
//! * With **truncated buffers** the DC state is genuinely non-variational: the
//!   off-diagonal `h_ij` rotations (energy-denominator response driven by the
//!   `(1 - p) o H` boundary blocks), the entropy chain through `dn^a_i`, and
//!   the incomplete mu cancellation survive.  These are true partition-boundary
//!   response terms of the fixed-partition functional (a coupled-perturbed DC
//!   equation would be required to evaluate them); they are *not* part of the
//!   implemented contraction.  Their magnitude scales with the AO tails cut by
//!   the buffer sphere and decays with the buffer radius exactly like the DC
//!   energy error itself; `dc_truncated_buffer_gradient_residual_decays`
//!   quantifies the honest residual (24-atom water cluster: 5.5e-5 Eh/Bohr at
//!   6-Bohr buffers, at the ~1.5e-9 FD noise floor by 10 Bohr).
//!
//! ## Periodic (Gamma-point) references
//!
//! The derivation above is written for the **Gamma-folded** matrices, and that
//! is precisely what makes it carry over to a lattice unchanged.  Every DC
//! subsystem block is cut out of the folded `H^Gamma_{mu,nu} = sum_T H_{mu 0,
//! nu T}` and `S^Gamma` by `solve_subsystem` — the buffer bookkeeping in
//! [`DcBufferAtom`] chooses *membership*, but the block entries are folded image
//! sums, never single-image integrals.  Consequently:
//!
//! * The subsystem eigen-stationarity `H^a C = S^a C eps` is a statement about
//!   the folded blocks, so its Pulay contraction is
//!   `-sum_{mu,nu} W_DC_{mu,nu} d(sum_T S_{mu 0, nu T})`.  That image sum is
//!   *exactly* the loop the periodic Pulay walker already runs
//!   (`native_gradient::electronic_pulay_gradient_stress`: one directed
//!   `(mu, nu, offset)` task per image pair, each weighted by the same folded
//!   `P`/`W` element).  No image-resolved DC term is missing, and no separate
//!   periodic contraction is needed: `P_DC`/`W_DC` drop straight into the
//!   existing periodic band/Pulay, Ewald-IES, periodic-D4/AES and CN chains.
//! * The **Gamma-folding guard** in `check_gamma_folding` (called from
//!   [`build_partition`]) is what keeps the folded block a faithful stand-in
//!   for the cluster block: with the smallest
//!   cell perpendicular width above `2 * (R_buf + max core diameter)`, two
//!   images of one buffer atom can never both reach the same core (any nonzero
//!   lattice vector is at least one plane height long), so the buffer image is
//!   unique.  The price is structural and worth stating plainly: a *saturating*
//!   buffer must be as wide as the whole cluster, so the guard then demands a
//!   cell wider than roughly twice the cluster.  A periodic DC partition can be
//!   dense-and-truncated or sparse-and-saturated, never both.
//! * FD acceptance (all against central FD of the DC energy at fixed partition,
//!   with the buffer *lattice images* asserted stable at every FD point):
//!   periodic single-subsystem DC reproduces the exact periodic native gradient
//!   to 8.2e-16 in a 10-Bohr cell — the tightest the guard allows for water, so
//!   the image AO shell carries real weight; a periodic water dimer in a
//!   24-Bohr cell (2 subsystems, saturating 8-Bohr buffers) matches to 1.6e-9;
//!   the 24-atom water cluster in a 42-Bohr cell (4 subsystems, saturating
//!   13-Bohr buffers) matches to 2.2e-9 on every one of its 72 Cartesian
//!   components.  Each of the three additionally asserts that the lattice
//!   *moves* the gradient (5.8e-3 / 4.8e-3 / 4.6e-3 Eh/Bohr against the same
//!   geometry with no cell), so none of them can pass by silently running the
//!   molecular path.  The truncated-buffer residual behaves exactly like the
//!   molecular one — 5.4e-5 Eh/Bohr at 6-Bohr buffers, 1.9e-9 (FD floor) at
//!   10 Bohr — confirming that the surviving error is the partition-boundary
//!   response, not a periodic convention.
//! ## k-point (Bloch) references
//!
//! [`dc_kpoint_density_step`] runs the same partition per k-point: every
//! subsystem block is cut out of the complex Hermitian `H(k)`/`S(k)` (the
//! k-phased image sums), solved through the realified generalized eigensolver,
//! and reassembled with the same (k-independent, real) Yang-Lee pair weights
//! into a complex `P_DC(k)` and `W_DC(k)`.  One **global** Fermi level couples
//! every subsystem of every k-point through the bisection constraint
//! `sum_k w_k sum_{a,i} n^a_i(k) f((eps - mu)/kT) = N/2` with the
//! partition-weighted Mulliken norms `n^a_i(k) = Re[c_i^H (p^a o S(k)) c_i]`.
//! The partition itself is built once from the reference-cell geometry
//! (k-independent), so the fixed-partition gradient contract is unchanged.
//!
//! The analytic k-point DC gradient feeds the Fourier-summed real-space
//! contractions `sum_k w_k Re(P_DC(k)_{mu,nu} e^{-i k . T})` (and the same for
//! `W_DC`) into the standard k-point Pulay/CN walker
//! (`electronic::bloch::kpoint_pulay_gradient_stress_from_contractions`) --
//! precisely the walker the exact k-point gradient uses, with the band
//! contraction swapped for the DC one.  The saturated-buffer derivation of the
//! Gamma section applies verbatim at each k (the subsystem eigen-stationarity
//! `H^a(k) C = S^a(k) C eps` is a statement about the k-phased folded blocks),
//! and the `mu_F` occupation-shift term again collapses to `mu dN = 0`: the
//! constraint is now the **global** electron count over all k-points and
//! subsystems (`sum_k w_k sum_{a,i} n^a_i f_i = N/2` with fixed quadrature
//! weights `w_k`), so a single global `mu_F` shift cancels exactly as at Gamma.
//!
//! ## Homogeneous-strain stress (fixed-partition virial)
//!
//! The DC stress is the strain derivative of the same fixed-partition
//! functional: the atom-to-core assignment, the buffer membership and the
//! lattice image every buffer atom resolved to are all held fixed while the
//! cell and the atoms deform affinely.  Under that contract every energy term
//! is a plain functional of `P_DC`(k) built from the folded (strain-dependent)
//! `H`/`S`, so the virial is exactly what the standard strain accumulators
//! produce with `P_DC`/`W_DC` substituted -- the Gamma Pulay walker and the
//! k-point walker both accumulate `sum r (x) dE/dr` per AO image pair, with
//! the image translation strained along with the cell.  What the contract
//! **excludes** is the partition-boundary strain response: a real strain also
//! moves the buffer spheres (and can discretely re-resolve buffer images),
//! and that response is not part of the contraction.  It is the strain
//! analogue of the truncated-buffer gradient residual: zero in the
//! saturated-buffer regime, and otherwise a cutoff-control-style small term
//! that decays with the buffer radius exactly like the DC energy error.  The
//! acceptance tests therefore compare against a strain FD of the DC energy
//! with the partition **asserted frozen** at every FD point
//! (`dc_energy_checked`-style fingerprints), which samples exactly the
//! functional the analytic virial differentiates.

use crate::basis::BasisSet;
use crate::electronic::{compact_kpoint_bands, realify_complex_hermitian, ComplexMatrixBlock};
use crate::error::{Gfn2Error, Result};
use crate::kpoints::KPoint;
use crate::lattice::ImageOffset;
use crate::linalg::{column_weighted_gram, lowdin_solve_generalized, Matrix};
use crate::math::Vec3;
use crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
use crate::pairlist::directed_short_range_pairs;
use crate::system::PeriodicSystem;

/// Bisection iterations for the common DC Fermi level. The bracket is the full
/// pooled spectrum widened by 100 kT, so this is far past f64 resolution.
const DC_FERMI_MAX_BISECTIONS: usize = 300;
/// Electron-count residual that terminates the common-Fermi-level bisection.
const DC_FERMI_TOLERANCE: f64 = 1.0e-10;

/// Default target core size of [`DcPartitionScheme::SpatialBoxes`].
///
/// Shared with the front ends so the `--dc-core-atoms` / `dc_core_atoms`
/// defaults cannot drift away from [`DcPartitionScheme::default`].
pub const DEFAULT_DC_TARGET_CORE_ATOMS: usize = 64;

/// Default divide-and-conquer buffer radius in Bohr, used by
/// [`crate::electronic::ElectronicOptions::default`] and the front ends.
pub const DEFAULT_DC_BUFFER_RADIUS: f64 = 12.0;

/// **EXPERIMENTAL**: how [`build_partition`] carves the system into DC cores.
#[derive(Clone, Debug, PartialEq)]
pub enum DcPartitionScheme {
    /// Recursive median bisection of the atom bounding box until every box
    /// holds at most `target_atoms_per_core` atoms.
    SpatialBoxes { target_atoms_per_core: usize },
    /// Explicit core lists. Must be disjoint, non-empty and cover every atom.
    Fragments(Vec<Vec<usize>>),
}

impl Default for DcPartitionScheme {
    fn default() -> Self {
        Self::SpatialBoxes {
            target_atoms_per_core: DEFAULT_DC_TARGET_CORE_ATOMS,
        }
    }
}

/// **EXPERIMENTAL**: one buffer atom of a DC subsystem, resolved to the lattice
/// image that actually sits inside the buffer sphere.
#[derive(Clone, Copy, Debug)]
pub struct DcBufferAtom {
    /// Reference-cell atom index.
    pub atom: usize,
    /// Lattice image the buffer copy lives in. Always the origin without a lattice.
    pub offset: ImageOffset,
    /// Cartesian lattice translation of `offset`.
    pub translation: Vec3,
    /// Distance in Bohr to the nearest core atom of the owning subsystem.
    pub distance_to_core: f64,
}

/// **EXPERIMENTAL**: one DC subsystem: a disjoint core plus its buffer shell,
/// with the AO index map and the normalized Yang-Lee pair weights.
#[derive(Clone, Debug)]
pub struct DcSubsystem {
    /// Core atoms, ascending. Every atom of the system is a core atom of
    /// exactly one subsystem.
    pub core_atoms: Vec<usize>,
    /// Buffer atoms, ascending by reference-cell atom index.
    pub buffer_atoms: Vec<DcBufferAtom>,
    /// All reference-cell atoms covered by the subsystem (core and buffer), ascending.
    pub atoms: Vec<usize>,
    /// Full-basis AO indices covered by the subsystem, ascending.
    pub ao_indices: Vec<usize>,
    /// Owning atom of each entry of `ao_indices`.
    pub ao_atoms: Vec<usize>,
    /// Whether each entry of `ao_indices` sits on a core atom.
    pub ao_is_core: Vec<bool>,
    /// Normalized Yang-Lee partition weights `p^alpha_{mu,nu}`, row-major over
    /// `ao_indices`. The sum of this weight over all subsystems is exactly 1
    /// for every AO pair that any subsystem covers with a non-zero weight.
    pub pair_weights: Vec<f64>,
    /// Largest core-core distance in Bohr (minimum image).
    pub core_diameter: f64,
}

impl DcSubsystem {
    /// Number of AOs in the subsystem block.
    pub fn len(&self) -> usize {
        self.ao_indices.len()
    }

    /// True when the subsystem carries no AOs.
    pub fn is_empty(&self) -> bool {
        self.ao_indices.is_empty()
    }

    /// Normalized partition weight for the block indices `(a, b)`.
    pub fn weight(&self, a: usize, b: usize) -> f64 {
        self.pair_weights[a * self.ao_indices.len() + b]
    }
}

/// **EXPERIMENTAL**: eigen solution of one DC subsystem for the current H/S.
#[derive(Clone, Debug)]
pub struct DcSubsystemSolution {
    /// Subsystem eigenvalues in Hartree, ascending.
    pub eigenvalues: Vec<f64>,
    /// Subsystem MO coefficients, AO block rows by MO columns.
    pub vectors: Matrix,
    /// Partition-weighted Mulliken norm `n^alpha_i` of every subsystem level.
    pub level_weights: Vec<f64>,
    /// Spin-channel occupation fraction of every level at the common Fermi level.
    pub occupations: Vec<f64>,
}

/// **EXPERIMENTAL**: output of one [`dc_density_step`].
#[derive(Clone, Debug)]
pub struct DcDensityStep {
    /// Reassembled full-basis AO density matrix (spin-summed).
    pub density: Matrix,
    /// Energy-weighted density `W`, present only when requested.
    pub energy_weighted_density: Option<Matrix>,
    /// Common Fermi level in Hartree.
    pub fermi_level: f64,
    /// Mermin electronic entropy term `-T S` in Hartree (spin-summed).
    pub entropy_term: f64,
    /// All subsystem eigenvalues pooled and sorted ascending.
    pub pooled_eigenvalues: Vec<f64>,
    /// Spin-summed occupations `2 f_i` of `pooled_eigenvalues`.
    pub pooled_occupations: Vec<f64>,
    /// Partition-weighted norms `n^alpha_i` of `pooled_eigenvalues`.
    pub pooled_level_weights: Vec<f64>,
    /// Per-subsystem eigen solutions, in partition order.
    pub subsystems: Vec<DcSubsystemSolution>,
}

/// **EXPERIMENTAL**: DC bookkeeping carried on a finished
/// [`crate::electronic::ElectronicResult`], for analytic DC gradients.
#[derive(Clone, Debug)]
pub struct DcResultData {
    /// Partition the converged density was built from.
    pub partition: Vec<DcSubsystem>,
    /// Per-subsystem eigen solutions of the final DC step on the
    /// molecular/Gamma path. Empty on the k-point path, whose per-k solutions
    /// are rebuilt on demand from the converged potentials (mirroring the
    /// standard k-point gradient's band reconstruction).
    pub subsystems: Vec<DcSubsystemSolution>,
    /// Common Fermi level of the final DC step.
    pub fermi_level: f64,
    /// Buffer radius in Bohr the partition was built with.
    pub buffer_radius: f64,
}

/// **EXPERIMENTAL**: build the DC partition for `system`/`basis`.
///
/// Every atom ends up in exactly one core. Buffer atoms are all atoms (with
/// periodic images resolved through the standard short-range pair list) within
/// `buffer_radius_bohr` of any core atom of the subsystem. With a lattice
/// present the Gamma-folding guard rejects cells too narrow for the requested
/// buffer, because a folded AO block cannot separate two images of one atom.
pub fn build_partition(
    system: &PeriodicSystem,
    basis: &BasisSet,
    scheme: &DcPartitionScheme,
    buffer_radius_bohr: f64,
) -> Result<Vec<DcSubsystem>> {
    let nat = system.atoms.len();
    if nat == 0 {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer partition requires at least one atom".to_string(),
        ));
    }
    if !buffer_radius_bohr.is_finite() || buffer_radius_bohr <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "divide-and-conquer buffer radius must be positive and finite, got {buffer_radius_bohr}"
        )));
    }
    let cores = match scheme {
        DcPartitionScheme::Fragments(fragments) => validate_fragment_cores(fragments, nat)?,
        DcPartitionScheme::SpatialBoxes {
            target_atoms_per_core,
        } => spatial_box_cores(system, *target_atoms_per_core)?,
    };

    let mut core_owner = vec![usize::MAX; nat];
    for (index, core) in cores.iter().enumerate() {
        for &atom in core {
            core_owner[atom] = index;
        }
    }
    // Contract of the whole scheme: the partition weights only sum to one when
    // every atom is the core of exactly one subsystem.
    assert!(
        core_owner.iter().all(|&owner| owner != usize::MAX),
        "divide-and-conquer cores must cover every atom exactly once"
    );

    let core_diameters = cores
        .iter()
        .map(|core| core_diameter(system, core))
        .collect::<Vec<_>>();
    check_gamma_folding(system, buffer_radius_bohr, &core_diameters)?;
    let buffers = collect_buffer_atoms(system, &cores, &core_owner, buffer_radius_bohr)?;

    let atom_aos = atom_ao_map(basis, nat)?;
    let mut atom_sets = Vec::with_capacity(cores.len());
    for (core, buffer) in cores.iter().zip(buffers.iter()) {
        let mut atoms = core.clone();
        atoms.extend(buffer.iter().map(|b| b.atom));
        atoms.sort_unstable();
        atoms.dedup();
        atom_sets.push(atoms);
    }

    let mut out = Vec::with_capacity(cores.len());
    for (index, core) in cores.iter().enumerate() {
        let atoms = &atom_sets[index];
        let mut ao_indices = Vec::new();
        let mut ao_atoms = Vec::new();
        let mut ao_is_core = Vec::new();
        for &atom in atoms {
            let is_core = core_owner[atom] == index;
            for &ao in &atom_aos[atom] {
                ao_indices.push(ao);
                ao_atoms.push(atom);
                ao_is_core.push(is_core);
            }
        }
        // `atom_aos` is ascending per atom and atoms are ascending, but AO
        // blocks of different atoms are contiguous, so the concatenation is
        // already ascending. Sorting jointly keeps that an invariant.
        let mut order: Vec<usize> = (0..ao_indices.len()).collect();
        order.sort_by_key(|&k| ao_indices[k]);
        let ao_indices = order.iter().map(|&k| ao_indices[k]).collect::<Vec<_>>();
        let ao_atoms = order.iter().map(|&k| ao_atoms[k]).collect::<Vec<_>>();
        let ao_is_core = order.iter().map(|&k| ao_is_core[k]).collect::<Vec<_>>();

        let n = ao_indices.len();
        let mut pair_weights = vec![0.0; n * n];
        // Atom-resolved weights first: every AO pair on the same atom pair
        // shares one value.
        let mut atom_weights = vec![0.0; atoms.len() * atoms.len()];
        for (ai, &atom_a) in atoms.iter().enumerate() {
            let core_a = core_owner[atom_a] == index;
            for (bi, &atom_b) in atoms.iter().enumerate() {
                let core_b = core_owner[atom_b] == index;
                let raw = match (core_a, core_b) {
                    (true, true) => 1.0,
                    (true, false) | (false, true) => 0.5,
                    (false, false) => 0.0,
                };
                if raw == 0.0 {
                    continue;
                }
                let total = total_pair_weight(atom_a, atom_b, &core_owner, &atom_sets);
                atom_weights[ai * atoms.len() + bi] = raw / total;
            }
        }
        let atom_slot = |atom: usize| -> usize {
            atoms
                .binary_search(&atom)
                .expect("subsystem AO atom is a subsystem atom")
        };
        for a in 0..n {
            let slot_a = atom_slot(ao_atoms[a]);
            for b in 0..n {
                let slot_b = atom_slot(ao_atoms[b]);
                pair_weights[a * n + b] = atom_weights[slot_a * atoms.len() + slot_b];
            }
        }

        out.push(DcSubsystem {
            core_atoms: core.clone(),
            buffer_atoms: buffers[index].clone(),
            atoms: atoms.clone(),
            ao_indices,
            ao_atoms,
            ao_is_core,
            pair_weights,
            core_diameter: core_diameters[index],
        });
    }
    Ok(out)
}

/// **EXPERIMENTAL**: one DC eigen-solve + density-build step.
///
/// `fock` and `overlap` are the exact full-system matrices of the current SCC
/// iteration. A finite `electronic_temperature_kelvin` is required: the common
/// Fermi level is what couples the independent subsystem spectra, and it is
/// only well defined with Fermi smearing.
pub fn dc_density_step(
    partition: &[DcSubsystem],
    fock: &Matrix,
    overlap: &Matrix,
    nelec: f64,
    electronic_temperature_kelvin: f64,
    eigen_tolerance: f64,
    with_energy_weighted_density: bool,
) -> Result<DcDensityStep> {
    use rayon::prelude::*;

    if partition.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer density step requires a non-empty partition".to_string(),
        ));
    }
    let nao = fock.rows();
    if fock.cols() != nao || overlap.rows() != nao || overlap.cols() != nao {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer density step needs square same-size F and S".to_string(),
        ));
    }
    if electronic_temperature_kelvin <= 0.0 || !electronic_temperature_kelvin.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC requires a positive electronic temperature: the common \
             Fermi level that couples the subsystem spectra is undefined at etemp = 0 (the \
             default 300 K works)"
                .to_string(),
        ));
    }
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "divide-and-conquer density step needs a positive electron count, got {nelec}"
        )));
    }
    let kt = electronic_temperature_kelvin * BOLTZMANN_HARTREE_PER_KELVIN;

    let mut solutions = partition
        .par_iter()
        .map(|sub| solve_subsystem(sub, fock, overlap, eigen_tolerance))
        .collect::<Result<Vec<_>>>()?;

    let capacity: f64 = solutions
        .iter()
        .flat_map(|s| s.level_weights.iter())
        .sum::<f64>();
    let n_spin = 0.5 * nelec;
    if n_spin > capacity + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{n_spin} spin-channel electrons do not fit in the divide-and-conquer capacity \
             {capacity:.8}; enlarge the cores or the buffer radius"
        )));
    }

    let fermi_level = solve_common_fermi_level(&solutions, n_spin, kt);

    let mut entropy = 0.0;
    for solution in &mut solutions {
        solution.occupations = solution
            .eigenvalues
            .iter()
            .map(|&eps| fermi_fraction(eps, fermi_level, kt))
            .collect();
        for (&f, &weight) in solution.occupations.iter().zip(solution.level_weights.iter()) {
            if f > 1.0e-14 && f < 1.0 - 1.0e-14 {
                entropy += weight * (-(f * f.ln() + (1.0 - f) * (1.0 - f).ln()));
            }
        }
    }
    // Mirror `finite_temperature_occupations`: the spin-channel entropy term is
    // -kT * S, and the closed-shell total doubles it.
    let entropy_term = 2.0 * (-kt * entropy);

    let blocks = solutions
        .par_iter()
        .map(|solution| {
            let occ = solution
                .occupations
                .iter()
                .map(|&f| 2.0 * f)
                .collect::<Vec<_>>();
            let density = column_weighted_gram(&solution.vectors, &occ)?;
            let energy_weighted = if with_energy_weighted_density {
                let weights = occ
                    .iter()
                    .zip(solution.eigenvalues.iter())
                    .map(|(&f, &eps)| f * eps)
                    .collect::<Vec<_>>();
                Some(column_weighted_gram(&solution.vectors, &weights)?)
            } else {
                None
            };
            Ok((density, energy_weighted))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut density = Matrix::zeros(nao, nao);
    let mut energy_weighted_density = if with_energy_weighted_density {
        Some(Matrix::zeros(nao, nao))
    } else {
        None
    };
    for (sub, (block, weighted_block)) in partition.iter().zip(blocks.iter()) {
        let n = sub.ao_indices.len();
        for a in 0..n {
            let mu = sub.ao_indices[a];
            for b in 0..n {
                let p = sub.pair_weights[a * n + b];
                if p == 0.0 {
                    continue;
                }
                let nu = sub.ao_indices[b];
                density[(mu, nu)] += p * block[(a, b)];
                if let (Some(out), Some(w)) =
                    (energy_weighted_density.as_mut(), weighted_block.as_ref())
                {
                    out[(mu, nu)] += p * w[(a, b)];
                }
            }
        }
    }

    let mut pooled: Vec<(f64, f64, f64)> = Vec::new();
    for solution in &solutions {
        for i in 0..solution.eigenvalues.len() {
            pooled.push((
                solution.eigenvalues[i],
                2.0 * solution.occupations[i],
                solution.level_weights[i],
            ));
        }
    }
    pooled.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    Ok(DcDensityStep {
        density,
        energy_weighted_density,
        fermi_level,
        entropy_term,
        pooled_eigenvalues: pooled.iter().map(|p| p.0).collect(),
        pooled_occupations: pooled.iter().map(|p| p.1).collect(),
        pooled_level_weights: pooled.iter().map(|p| p.2).collect(),
        subsystems: solutions,
    })
}

/// **EXPERIMENTAL**: reject option combinations the DC energy path does not
/// implement. Called by the SCC entry point before any work is done.
/// k-point meshes are accepted: the Bloch driver runs the per-k DC step
/// ([`dc_kpoint_density_step`]) with one global Fermi level.
pub fn validate_dc_options(
    lc_active: bool,
    spin_polarized: bool,
    unpaired_electrons: Option<usize>,
    multiplicity: Option<usize>,
    electronic_temperature: f64,
) -> Result<()> {
    if lc_active {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC is not implemented for the experimental LC / one-center-d \
             path; disable range separation and the one-center d correction"
                .to_string(),
        ));
    }
    if spin_polarized {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC is not implemented for spin-polarized SCC; disable the \
             spin-polarization kernel"
                .to_string(),
        ));
    }
    if unpaired_electrons.is_some_and(|u| u != 0) || multiplicity.is_some_and(|m| m != 1) {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC is implemented for closed-shell references only; \
             unpaired electrons must be 0 (multiplicity 1)"
                .to_string(),
        ));
    }
    if electronic_temperature <= 0.0 || !electronic_temperature.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC requires a positive electronic temperature: the common \
             Fermi level that couples the subsystem spectra is undefined at etemp = 0 (the \
             default 300 K works)"
                .to_string(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-k divide-and-conquer (Bloch) machinery
// ---------------------------------------------------------------------------

/// **EXPERIMENTAL**: one Bloch k-point's exact SCC matrices handed to
/// [`dc_kpoint_density_step`]: the complex Hermitian Fock and overlap blocks
/// of the current SCC iteration at this k-point.
pub(crate) struct DcKpointBlockInput<'a> {
    pub(crate) kpoint: KPoint,
    pub(crate) fock: &'a ComplexMatrixBlock,
    pub(crate) overlap: &'a ComplexMatrixBlock,
}

/// **EXPERIMENTAL**: eigen solution of one DC subsystem at one k-point.
#[derive(Clone, Debug)]
pub(crate) struct DcKpointSubsystemSolution {
    /// Subsystem Bloch band energies in Hartree, ascending.
    pub(crate) eigenvalues: Vec<f64>,
    /// Real part of the subsystem band coefficients (AO block rows x bands).
    pub(crate) vectors_re: Matrix,
    /// Imaginary part of the subsystem band coefficients.
    pub(crate) vectors_im: Matrix,
    /// Partition-weighted Mulliken norms
    /// `n^alpha_i(k) = Re[c_i^H (p^alpha o S(k)) c_i]`.
    pub(crate) level_weights: Vec<f64>,
    /// Spin-channel occupation fraction at the global Fermi level.
    pub(crate) occupations: Vec<f64>,
}

/// **EXPERIMENTAL**: the reassembled complex DC density (and optional
/// energy-weighted density) at one k-point:
/// `P_DC(k) = sum_a p^a o (C^a(k) 2f C^a(k)^H)`.
#[derive(Clone, Debug)]
pub(crate) struct DcKpointDensity {
    pub(crate) kpoint: KPoint,
    pub(crate) p_re: Matrix,
    pub(crate) p_im: Matrix,
    pub(crate) w_re: Option<Matrix>,
    pub(crate) w_im: Option<Matrix>,
}

impl DcKpointDensity {
    /// Real-space contraction of this k-point's DC density with the Bloch
    /// phase of an image offset: `w_k * Re(P(k)_{mu,nu} e^{-i theta})` with
    /// `theta = 2 pi k . n`. Matches the band-based
    /// `electronic::bloch::kpoint_pair_density_energy` convention exactly.
    pub(crate) fn density_contraction(&self, mu: usize, nu: usize, cos_t: f64, sin_t: f64) -> f64 {
        self.kpoint.weight * (self.p_re[(mu, nu)] * cos_t + self.p_im[(mu, nu)] * sin_t)
    }

    /// Same contraction for the energy-weighted density `W_DC(k)`.
    /// Panics if the step was built without `with_energy_weighted_density`.
    pub(crate) fn energy_weighted_contraction(
        &self,
        mu: usize,
        nu: usize,
        cos_t: f64,
        sin_t: f64,
    ) -> f64 {
        let w_re = self
            .w_re
            .as_ref()
            .expect("DC k-point step was built without the energy-weighted density");
        let w_im = self
            .w_im
            .as_ref()
            .expect("DC k-point step was built without the energy-weighted density");
        self.kpoint.weight * (w_re[(mu, nu)] * cos_t + w_im[(mu, nu)] * sin_t)
    }
}

/// **EXPERIMENTAL**: output of one [`dc_kpoint_density_step`].
pub(crate) struct DcKpointStep {
    /// Global Fermi level in Hartree, shared by all k-points and subsystems.
    pub(crate) fermi_level: f64,
    /// Mermin electronic entropy term `-T S` in Hartree (spin-summed,
    /// k-weighted, partition-weighted).
    pub(crate) entropy_term: f64,
    /// All (k, subsystem) eigenvalues pooled and sorted ascending.
    pub(crate) pooled_eigenvalues: Vec<f64>,
    /// Spin-summed occupations `2 f_i` of `pooled_eigenvalues`.
    pub(crate) pooled_occupations: Vec<f64>,
    /// k-weighted partition norms `w_k n^alpha_i(k)` of `pooled_eigenvalues`.
    pub(crate) pooled_level_weights: Vec<f64>,
    /// Per-k-point reassembled complex DC densities, in input `blocks` order.
    pub(crate) densities: Vec<DcKpointDensity>,
}

impl DcKpointStep {
    /// Partition-weighted, k-weighted electron count
    /// `sum_k w_k sum_{a,i} n^a_i(k) f_i` of the spin channel. The common-
    /// Fermi-level bisection constrains this to `N/2`; the analytic gradient's
    /// `mu_F` cancellation rests on exactly that constraint, so callers verify
    /// it numerically instead of assuming it.
    pub(crate) fn weighted_electron_count(&self) -> f64 {
        self.pooled_level_weights
            .iter()
            .zip(self.pooled_occupations.iter())
            .map(|(&weight, &occ2)| weight * 0.5 * occ2)
            .sum()
    }
}

/// **EXPERIMENTAL**: one per-k DC eigen-solve + density-build step.
///
/// The Bloch analogue of [`dc_density_step`]: every subsystem block is cut out
/// of the complex Hermitian `F(k)`/`S(k)` of every k-point, solved through the
/// realified generalized eigensolver, and reassembled with the (k-independent,
/// real) normalized Yang-Lee pair weights into a complex `P_DC(k)` per
/// k-point. A single **global** Fermi level couples all subsystem spectra of
/// all k-points through the k-weighted electron-count constraint
/// `sum_k w_k sum_{a,i} n^a_i(k) f_i = N/2`, which is what makes the `mu_F`
/// occupation-shift term of the analytic gradient collapse to `mu dN = 0`
/// exactly as on the Gamma path (see the module docs). A positive electronic
/// temperature is required for the same reason as at Gamma.
pub(crate) fn dc_kpoint_density_step(
    partition: &[DcSubsystem],
    blocks: &[DcKpointBlockInput],
    nelec: f64,
    electronic_temperature_kelvin: f64,
    eigen_tolerance: f64,
    with_energy_weighted_density: bool,
) -> Result<DcKpointStep> {
    use rayon::prelude::*;

    if partition.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer density step requires a non-empty partition".to_string(),
        ));
    }
    if blocks.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer k-point density step requires at least one k-point".to_string(),
        ));
    }
    let nao = blocks[0].fock.re.rows();
    for block in blocks {
        for m in [
            &block.fock.re,
            &block.fock.im,
            &block.overlap.re,
            &block.overlap.im,
        ] {
            if m.rows() != nao || m.cols() != nao {
                return Err(Gfn2Error::InvalidInput(
                    "divide-and-conquer k-point density step needs square same-size F(k) and S(k)"
                        .to_string(),
                ));
            }
        }
        if !block.kpoint.weight.is_finite() || block.kpoint.weight <= 0.0 {
            return Err(Gfn2Error::InvalidInput(
                "divide-and-conquer k-point density step needs positive k-point weights"
                    .to_string(),
            ));
        }
    }
    if electronic_temperature_kelvin <= 0.0 || !electronic_temperature_kelvin.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC requires a positive electronic temperature: the common \
             Fermi level that couples the subsystem spectra is undefined at etemp = 0 (the \
             default 300 K works)"
                .to_string(),
        ));
    }
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "divide-and-conquer density step needs a positive electron count, got {nelec}"
        )));
    }
    let kt = electronic_temperature_kelvin * BOLTZMANN_HARTREE_PER_KELVIN;

    // Independent (k, subsystem) eigen solves.
    let tasks: Vec<(usize, usize)> = (0..blocks.len())
        .flat_map(|ki| (0..partition.len()).map(move |si| (ki, si)))
        .collect();
    let solved = tasks
        .par_iter()
        .map(|&(ki, si)| {
            solve_kpoint_subsystem(&partition[si], &blocks[ki], nao, eigen_tolerance)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut subsystems: Vec<Vec<DcKpointSubsystemSolution>> = blocks
        .iter()
        .map(|_| Vec::with_capacity(partition.len()))
        .collect();
    for (&(ki, _si), solution) in tasks.iter().zip(solved) {
        subsystems[ki].push(solution);
    }

    let capacity: f64 = blocks
        .iter()
        .zip(subsystems.iter())
        .map(|(block, subs)| {
            block.kpoint.weight
                * subs
                    .iter()
                    .flat_map(|s| s.level_weights.iter())
                    .sum::<f64>()
        })
        .sum();
    let n_spin = 0.5 * nelec;
    if n_spin > capacity + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{n_spin} spin-channel electrons do not fit in the divide-and-conquer k-point \
             capacity {capacity:.8}; enlarge the cores or the buffer radius"
        )));
    }

    // Global Fermi level over all k-points and subsystems: the level weight of
    // (k, a, i) is w_k * n^a_i(k).
    let pooled_levels: Vec<(f64, f64)> = blocks
        .iter()
        .zip(subsystems.iter())
        .flat_map(|(block, subs)| {
            let wk = block.kpoint.weight;
            subs.iter().flat_map(move |s| {
                s.eigenvalues
                    .iter()
                    .copied()
                    .zip(s.level_weights.iter().map(move |&n| wk * n))
            })
        })
        .collect();
    let fermi_level = solve_pooled_fermi_level(&pooled_levels, n_spin, kt);

    // Occupations and the k-weighted, partition-weighted Mermin entropy.
    let mut entropy = 0.0;
    for (block, subs) in blocks.iter().zip(subsystems.iter_mut()) {
        let wk = block.kpoint.weight;
        for solution in subs.iter_mut() {
            solution.occupations = solution
                .eigenvalues
                .iter()
                .map(|&eps| fermi_fraction(eps, fermi_level, kt))
                .collect();
            for (&f, &weight) in solution
                .occupations
                .iter()
                .zip(solution.level_weights.iter())
            {
                if f > 1.0e-14 && f < 1.0 - 1.0e-14 {
                    entropy += wk * weight * (-(f * f.ln() + (1.0 - f) * (1.0 - f).ln()));
                }
            }
        }
    }
    // Mirror the weighted-occupation convention: spin-channel entropy is
    // -kT * S, and the closed-shell total doubles it.
    let entropy_term = 2.0 * (-kt * entropy);

    // Reassemble the complex per-k densities.
    let densities = blocks
        .par_iter()
        .zip(subsystems.par_iter())
        .map(|(block, subs)| {
            assemble_kpoint_dc_density(
                partition,
                subs,
                block.kpoint,
                nao,
                with_energy_weighted_density,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut pooled: Vec<(f64, f64, f64)> = Vec::new();
    for (block, subs) in blocks.iter().zip(subsystems.iter()) {
        let wk = block.kpoint.weight;
        for solution in subs {
            for i in 0..solution.eigenvalues.len() {
                pooled.push((
                    solution.eigenvalues[i],
                    2.0 * solution.occupations[i],
                    wk * solution.level_weights[i],
                ));
            }
        }
    }
    pooled.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    Ok(DcKpointStep {
        fermi_level,
        entropy_term,
        pooled_eigenvalues: pooled.iter().map(|p| p.0).collect(),
        pooled_occupations: pooled.iter().map(|p| p.1).collect(),
        pooled_level_weights: pooled.iter().map(|p| p.2).collect(),
        densities,
    })
}

/// Solve one DC subsystem block at one k-point: cut the complex Hermitian
/// sub-blocks out of `F(k)`/`S(k)`, realify, run the generalized eigensolver,
/// compact the doubled spectrum back to physical complex bands, and take the
/// partition-restricted Mulliken norm of every band.
fn solve_kpoint_subsystem(
    sub: &DcSubsystem,
    block: &DcKpointBlockInput,
    nao: usize,
    eigen_tolerance: f64,
) -> Result<DcKpointSubsystemSolution> {
    let n = sub.ao_indices.len();
    if n == 0 {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer subsystem carries no AOs".to_string(),
        ));
    }
    let mut h = ComplexMatrixBlock {
        re: Matrix::zeros(n, n),
        im: Matrix::zeros(n, n),
    };
    let mut s = ComplexMatrixBlock {
        re: Matrix::zeros(n, n),
        im: Matrix::zeros(n, n),
    };
    for (a, &mu) in sub.ao_indices.iter().enumerate() {
        if mu >= nao {
            return Err(Gfn2Error::InvalidInput(
                "divide-and-conquer AO index outside the full basis".to_string(),
            ));
        }
        for (b, &nu) in sub.ao_indices.iter().enumerate() {
            h.re[(a, b)] = block.fock.re[(mu, nu)];
            h.im[(a, b)] = block.fock.im[(mu, nu)];
            s.re[(a, b)] = block.overlap.re[(mu, nu)];
            s.im[(a, b)] = block.overlap.im[(mu, nu)];
        }
    }
    let h_real = realify_complex_hermitian(&h)?;
    let s_real = realify_complex_hermitian(&s)?;
    let eig = lowdin_solve_generalized(&h_real, &s_real, eigen_tolerance)?;
    let bands = compact_kpoint_bands(&eig.values, &eig.vectors, &s_real, n)?;

    // n^alpha_i(k) = Re[c_i^H (p^alpha o S(k)) c_i] with c = x + i y:
    // sum_ab p_ab [ S_re_ab (x_a x_b + y_a y_b) - S_im_ab (x_a y_b - y_a x_b) ].
    let mut eigenvalues = Vec::with_capacity(n);
    let mut vectors_re = Matrix::zeros(n, n);
    let mut vectors_im = Matrix::zeros(n, n);
    let mut level_weights = Vec::with_capacity(n);
    for (i, band) in bands.iter().enumerate() {
        eigenvalues.push(band.energy);
        let x = &band.coeff_re;
        let y = &band.coeff_im;
        let mut acc = 0.0;
        for a in 0..n {
            for b in 0..n {
                let p = sub.pair_weights[a * n + b];
                if p == 0.0 {
                    continue;
                }
                acc += p
                    * (s.re[(a, b)] * (x[a] * x[b] + y[a] * y[b])
                        - s.im[(a, b)] * (x[a] * y[b] - y[a] * x[b]));
            }
        }
        level_weights.push(acc);
        for a in 0..n {
            vectors_re[(a, i)] = x[a];
            vectors_im[(a, i)] = y[a];
        }
    }
    Ok(DcKpointSubsystemSolution {
        eigenvalues,
        vectors_re,
        vectors_im,
        level_weights,
        occupations: vec![0.0; n],
    })
}

/// Reassemble one k-point's complex DC density (and optionally `W_DC(k)`) from
/// the per-subsystem band solutions with the normalized Yang-Lee pair weights.
fn assemble_kpoint_dc_density(
    partition: &[DcSubsystem],
    solutions: &[DcKpointSubsystemSolution],
    kpoint: KPoint,
    nao: usize,
    with_energy_weighted_density: bool,
) -> Result<DcKpointDensity> {
    if partition.len() != solutions.len() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer k-point density assembly: partition/solution length mismatch"
                .to_string(),
        ));
    }
    let mut p_re = Matrix::zeros(nao, nao);
    let mut p_im = Matrix::zeros(nao, nao);
    let mut w_re = with_energy_weighted_density.then(|| Matrix::zeros(nao, nao));
    let mut w_im = with_energy_weighted_density.then(|| Matrix::zeros(nao, nao));
    for (sub, solution) in partition.iter().zip(solutions.iter()) {
        let n = sub.ao_indices.len();
        // Subsystem block density P^a_{ab} = sum_i occ_i c_a conj(c_b) with
        // occ_i = 2 f_i (and occ_i eps_i for W).
        let mut block_p_re = Matrix::zeros(n, n);
        let mut block_p_im = Matrix::zeros(n, n);
        let mut block_w_re = with_energy_weighted_density.then(|| Matrix::zeros(n, n));
        let mut block_w_im = with_energy_weighted_density.then(|| Matrix::zeros(n, n));
        for i in 0..solution.eigenvalues.len() {
            let occ = 2.0 * solution.occupations[i];
            if occ.abs() <= 1.0e-16 {
                continue;
            }
            let wocc = occ * solution.eigenvalues[i];
            for a in 0..n {
                let xa = solution.vectors_re[(a, i)];
                let ya = solution.vectors_im[(a, i)];
                for b in 0..n {
                    let xb = solution.vectors_re[(b, i)];
                    let yb = solution.vectors_im[(b, i)];
                    // c_a conj(c_b) = (x_a x_b + y_a y_b) + i (y_a x_b - x_a y_b)
                    let re = xa * xb + ya * yb;
                    let im = ya * xb - xa * yb;
                    block_p_re[(a, b)] += occ * re;
                    block_p_im[(a, b)] += occ * im;
                    if let (Some(wr), Some(wi)) = (block_w_re.as_mut(), block_w_im.as_mut()) {
                        wr[(a, b)] += wocc * re;
                        wi[(a, b)] += wocc * im;
                    }
                }
            }
        }
        for a in 0..n {
            let mu = sub.ao_indices[a];
            for b in 0..n {
                let p = sub.pair_weights[a * n + b];
                if p == 0.0 {
                    continue;
                }
                let nu = sub.ao_indices[b];
                p_re[(mu, nu)] += p * block_p_re[(a, b)];
                p_im[(mu, nu)] += p * block_p_im[(a, b)];
                if let (Some(wr), Some(wi)) = (w_re.as_mut(), w_im.as_mut()) {
                    wr[(mu, nu)] += p
                        * block_w_re
                            .as_ref()
                            .expect("W block allocated with W output")[(a, b)];
                    wi[(mu, nu)] += p
                        * block_w_im
                            .as_ref()
                            .expect("W block allocated with W output")[(a, b)];
                }
            }
        }
    }
    Ok(DcKpointDensity {
        kpoint,
        p_re,
        p_im,
        w_re,
        w_im,
    })
}

fn solve_subsystem(
    sub: &DcSubsystem,
    fock: &Matrix,
    overlap: &Matrix,
    eigen_tolerance: f64,
) -> Result<DcSubsystemSolution> {
    let n = sub.ao_indices.len();
    if n == 0 {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer subsystem carries no AOs".to_string(),
        ));
    }
    let nao = fock.rows();
    let mut h = Matrix::zeros(n, n);
    let mut s = Matrix::zeros(n, n);
    for (a, &mu) in sub.ao_indices.iter().enumerate() {
        if mu >= nao {
            return Err(Gfn2Error::InvalidInput(
                "divide-and-conquer AO index outside the full basis".to_string(),
            ));
        }
        for (b, &nu) in sub.ao_indices.iter().enumerate() {
            h[(a, b)] = fock[(mu, nu)];
            s[(a, b)] = overlap[(mu, nu)];
        }
    }
    let eig = lowdin_solve_generalized(&h, &s, eigen_tolerance)?;

    // n^alpha_i = C_i^T (p^alpha . S) C_i, the partition-restricted Mulliken
    // population of subsystem level i.
    let mut metric = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            metric[(a, b)] = sub.pair_weights[a * n + b] * s[(a, b)];
        }
    }
    let projected = metric.matmul(&eig.vectors)?;
    let mut level_weights = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for a in 0..n {
            acc += eig.vectors[(a, i)] * projected[(a, i)];
        }
        level_weights[i] = acc;
    }
    Ok(DcSubsystemSolution {
        eigenvalues: eig.values,
        vectors: eig.vectors,
        level_weights,
        occupations: vec![0.0; n],
    })
}

fn solve_common_fermi_level(solutions: &[DcSubsystemSolution], n_spin: f64, kt: f64) -> f64 {
    let pooled: Vec<(f64, f64)> = solutions
        .iter()
        .flat_map(|solution| {
            solution
                .eigenvalues
                .iter()
                .copied()
                .zip(solution.level_weights.iter().copied())
        })
        .collect();
    solve_pooled_fermi_level(&pooled, n_spin, kt)
}

/// Bisection for the common DC Fermi level over pooled `(eigenvalue, weight)`
/// levels. The weight of a level is its partition-weighted Mulliken norm
/// `n^alpha_i`, multiplied by the k-point quadrature weight on the Bloch path.
fn solve_pooled_fermi_level(levels: &[(f64, f64)], n_spin: f64, kt: f64) -> f64 {
    let mut emin = f64::INFINITY;
    let mut emax = f64::NEG_INFINITY;
    for &(eps, _) in levels {
        emin = emin.min(eps);
        emax = emax.max(eps);
    }
    let mut lo = emin - 100.0 * kt - 10.0;
    let mut hi = emax + 100.0 * kt + 10.0;
    let mut mid = 0.5 * (lo + hi);
    for _ in 0..DC_FERMI_MAX_BISECTIONS {
        mid = 0.5 * (lo + hi);
        let mut n = 0.0;
        for &(eps, weight) in levels {
            n += weight * fermi_fraction(eps, mid, kt);
        }
        if (n - n_spin).abs() < DC_FERMI_TOLERANCE {
            break;
        }
        if n < n_spin {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    mid
}

fn fermi_fraction(eps: f64, mu: f64, kt: f64) -> f64 {
    let x = ((eps - mu) / kt).clamp(-80.0, 80.0);
    1.0 / (1.0 + x.exp())
}

fn total_pair_weight(
    atom_a: usize,
    atom_b: usize,
    core_owner: &[usize],
    atom_sets: &[Vec<usize>],
) -> f64 {
    let owner_a = core_owner[atom_a];
    let owner_b = core_owner[atom_b];
    if owner_a == owner_b {
        return 1.0;
    }
    let mut total = 0.0;
    if atom_sets[owner_a].binary_search(&atom_b).is_ok() {
        total += 0.5;
    }
    if atom_sets[owner_b].binary_search(&atom_a).is_ok() {
        total += 0.5;
    }
    total
}

fn validate_fragment_cores(fragments: &[Vec<usize>], nat: usize) -> Result<Vec<Vec<usize>>> {
    if fragments.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer fragment scheme needs at least one fragment".to_string(),
        ));
    }
    let mut seen = vec![false; nat];
    let mut cores = Vec::with_capacity(fragments.len());
    for (index, fragment) in fragments.iter().enumerate() {
        if fragment.is_empty() {
            return Err(Gfn2Error::InvalidInput(format!(
                "divide-and-conquer fragment {index} is empty"
            )));
        }
        let mut core = fragment.clone();
        core.sort_unstable();
        for &atom in &core {
            if atom >= nat {
                return Err(Gfn2Error::InvalidInput(format!(
                    "divide-and-conquer fragment {index} references atom {atom} but the system \
                     has {nat} atoms"
                )));
            }
            if seen[atom] {
                return Err(Gfn2Error::InvalidInput(format!(
                    "divide-and-conquer fragments overlap on atom {atom}"
                )));
            }
            seen[atom] = true;
        }
        core.dedup();
        cores.push(core);
    }
    if let Some(missing) = seen.iter().position(|&s| !s) {
        return Err(Gfn2Error::InvalidInput(format!(
            "divide-and-conquer fragments do not cover atom {missing}"
        )));
    }
    Ok(cores)
}

fn spatial_box_cores(system: &PeriodicSystem, target: usize) -> Result<Vec<Vec<usize>>> {
    if target == 0 {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer target_atoms_per_core must be >= 1".to_string(),
        ));
    }
    let positions = system
        .atoms
        .iter()
        .map(|atom| atom.position)
        .collect::<Vec<_>>();
    let mut cores = Vec::new();
    let all = (0..positions.len()).collect::<Vec<_>>();
    bisect_box(&positions, all, target, &mut cores);
    for core in &mut cores {
        core.sort_unstable();
    }
    cores.sort_by_key(|core| core[0]);
    Ok(cores)
}

fn bisect_box(
    positions: &[Vec3],
    atoms: Vec<usize>,
    target: usize,
    out: &mut Vec<Vec<usize>>,
) {
    if atoms.len() <= target {
        out.push(atoms);
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &atom in &atoms {
        let p = positions[atom].to_array();
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    let mut axis = 0;
    for candidate in 1..3 {
        if hi[candidate] - lo[candidate] > hi[axis] - lo[axis] {
            axis = candidate;
        }
    }
    let mut sorted = atoms;
    // Stable ordering keyed by the atom index breaks coordinate ties, so a
    // degenerate box still splits into two non-empty halves.
    sorted.sort_by(|&a, &b| {
        positions[a].to_array()[axis]
            .partial_cmp(&positions[b].to_array()[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let half = sorted.len() / 2;
    let right = sorted.split_off(half);
    bisect_box(positions, sorted, target, out);
    bisect_box(positions, right, target, out);
}

fn collect_buffer_atoms(
    system: &PeriodicSystem,
    cores: &[Vec<usize>],
    core_owner: &[usize],
    buffer_radius_bohr: f64,
) -> Result<Vec<Vec<DcBufferAtom>>> {
    let mut nearest: Vec<std::collections::HashMap<usize, DcBufferAtom>> =
        vec![std::collections::HashMap::new(); cores.len()];
    for pair in directed_short_range_pairs(system, buffer_radius_bohr)? {
        let owner = core_owner[pair.i];
        if core_owner[pair.j] == owner {
            // Already a core atom of this subsystem; its other images cannot be
            // separated in the Gamma-folded AO block (see `check_gamma_folding`).
            continue;
        }
        let entry = nearest[owner].entry(pair.j).or_insert(DcBufferAtom {
            atom: pair.j,
            offset: pair.offset,
            translation: pair.translation,
            distance_to_core: f64::INFINITY,
        });
        if pair.r < entry.distance_to_core {
            entry.offset = pair.offset;
            entry.translation = pair.translation;
            entry.distance_to_core = pair.r;
        }
    }
    Ok(nearest
        .into_iter()
        .map(|map| {
            let mut buffer = map.into_values().collect::<Vec<_>>();
            buffer.sort_by_key(|b| b.atom);
            buffer
        })
        .collect())
}

fn core_diameter(system: &PeriodicSystem, core: &[usize]) -> f64 {
    let mut diameter: f64 = 0.0;
    for (index, &i) in core.iter().enumerate() {
        for &j in &core[index + 1..] {
            let delta = system.atoms[j].position - system.atoms[i].position;
            let r = match system.lattice.as_ref() {
                Some(lattice) => lattice.minimum_image(delta).norm(),
                None => delta.norm(),
            };
            diameter = diameter.max(r);
        }
    }
    diameter
}

fn check_gamma_folding(
    system: &PeriodicSystem,
    buffer_radius_bohr: f64,
    core_diameters: &[f64],
) -> Result<()> {
    let Some(lattice) = system.lattice.as_ref() else {
        return Ok(());
    };
    let max_diameter = core_diameters.iter().copied().fold(0.0, f64::max);
    let mut min_width = f64::INFINITY;
    for axis in 0..3 {
        if lattice.periodic[axis] {
            min_width = min_width.min(lattice.plane_height(axis));
        }
    }
    if !min_width.is_finite() {
        return Ok(());
    }
    let required = 2.0 * (buffer_radius_bohr + max_diameter);
    if min_width <= required {
        return Err(Gfn2Error::InvalidInput(format!(
            "divide-and-conquer buffer is ambiguous at the Gamma point: the smallest cell \
             perpendicular width is {min_width:.3} Bohr but the buffer radius {buffer_radius_bohr:.3} \
             Bohr plus the largest core diameter {max_diameter:.3} Bohr needs more than \
             {required:.3} Bohr. Use a larger supercell, a smaller buffer radius, or smaller cores."
        )));
    }
    Ok(())
}

fn atom_ao_map(basis: &BasisSet, nat: usize) -> Result<Vec<Vec<usize>>> {
    let mut map = vec![Vec::new(); nat];
    for (index, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= nat {
            return Err(Gfn2Error::InvalidInput(
                "basis AO references an atom outside the system".to_string(),
            ));
        }
        map[ao.atom_index].push(index);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisOptions;
    use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::scc_accel::SccAccelerator;
    use crate::system::{Atom, PeriodicSystem};

    /// Equilibrium GFN2 water in Bohr, the geometry the rest of the crate uses.
    const WATER_BOHR: [(u8, [f64; 3]); 3] = [
        (8, [0.0, 0.0, 0.0]),
        (1, [0.0, 1.43, 1.11]),
        (1, [0.0, -1.43, 1.11]),
    ];

    fn water(lattice: Option<Lattice>) -> PeriodicSystem {
        PeriodicSystem::new(
            WATER_BOHR
                .iter()
                .map(|&(z, p)| Atom {
                    z,
                    position: Vec3::new(p[0], p[1], p[2]),
                })
                .collect(),
            lattice,
        )
    }

    /// Compact 8-water cluster: the reference monomer replicated on a jittered
    /// 2x2x2 grid with 5.6 Bohr spacing.
    fn water_cluster_8() -> PeriodicSystem {
        const SPACING: f64 = 5.6;
        // Deterministic sub-Bohr jitter so no two monomers are symmetry related
        // and the spatial bisection cannot hit a coordinate tie.
        const JITTER: [[f64; 3]; 8] = [
            [0.00, 0.00, 0.00],
            [0.21, -0.13, 0.07],
            [-0.17, 0.24, -0.11],
            [0.09, 0.18, 0.22],
            [-0.23, -0.09, 0.14],
            [0.13, -0.21, -0.18],
            [-0.11, 0.07, 0.19],
            [0.19, 0.11, -0.24],
        ];
        let mut atoms = Vec::with_capacity(24);
        for (cell, jitter) in JITTER.iter().enumerate() {
            let origin = Vec3::new(
                (cell & 1) as f64 * SPACING + jitter[0],
                ((cell >> 1) & 1) as f64 * SPACING + jitter[1],
                ((cell >> 2) & 1) as f64 * SPACING + jitter[2],
            );
            for &(z, p) in WATER_BOHR.iter() {
                atoms.push(Atom {
                    z,
                    position: origin + Vec3::new(p[0], p[1], p[2]),
                });
            }
        }
        PeriodicSystem::new(atoms, None)
    }

    /// Cubic lattice of edge `a` Bohr, periodic on all three axes.
    fn cubic(a: f64) -> Lattice {
        Lattice::new(
            Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap()
    }

    /// [`water_cluster_8`] placed in a cubic cell of edge `a` Bohr.
    fn periodic_water_cluster_8(a: f64) -> PeriodicSystem {
        let molecular = water_cluster_8();
        PeriodicSystem::new(molecular.atoms, Some(cubic(a)))
    }

    fn model() -> Gfn2PbcModel {
        Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap())
    }

    fn basis_of(system: &PeriodicSystem, model: &Gfn2PbcModel) -> BasisSet {
        BasisSet::build(system, &model.params, BasisOptions::default()).unwrap()
    }

    fn scc_options() -> ElectronicOptions {
        ElectronicOptions {
            charge_tolerance: 1.0e-9,
            max_scf: 300,
            final_polish_iterations: 16,
            // The DC step falls back to charge-space acceleration; pin both
            // sides of every comparison to the same accelerator.
            scf_accelerator: SccAccelerator::ChargeSpace,
            ..Default::default()
        }
    }

    fn run(system: &PeriodicSystem, options: ElectronicOptions) -> ElectronicResult {
        run_electronic_core(system, &model(), options).unwrap()
    }

    #[test]
    fn partition_unity() {
        let model = model();
        let system = water_cluster_8();
        let basis = basis_of(&system, &model);
        let buffer_radius = 7.0;
        let partition = build_partition(
            &system,
            &basis,
            &DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 6,
            },
            buffer_radius,
        )
        .unwrap();
        assert!(partition.len() > 1, "expected several DC subsystems");

        // Every atom is the core of exactly one subsystem.
        let mut core_count = vec![0usize; system.atoms.len()];
        for sub in &partition {
            for &atom in &sub.core_atoms {
                core_count[atom] += 1;
            }
        }
        assert!(
            core_count.iter().all(|&c| c == 1),
            "core coverage is not a partition: {core_count:?}"
        );

        // Weights sum to exactly one on every covered AO pair.
        let nao = basis.len();
        let mut total = vec![0.0_f64; nao * nao];
        for sub in &partition {
            let n = sub.ao_indices.len();
            for a in 0..n {
                for b in 0..n {
                    total[sub.ao_indices[a] * nao + sub.ao_indices[b]] += sub.pair_weights[a * n + b];
                }
            }
        }
        for (index, &value) in total.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            assert!(
                (value - 1.0).abs() < 1.0e-12,
                "AO pair ({}, {}) has partition weight {value}",
                index / nao,
                index % nao
            );
        }

        // Every AO pair on atoms inside the buffer radius is covered.
        for mu in 0..nao {
            for nu in 0..nao {
                let a = basis.aos[mu].atom_index;
                let b = basis.aos[nu].atom_index;
                let r = (system.atoms[b].position - system.atoms[a].position).norm();
                if r > buffer_radius {
                    continue;
                }
                assert!(
                    (total[mu * nao + nu] - 1.0).abs() < 1.0e-12,
                    "AO pair ({mu}, {nu}) at {r:.3} Bohr is not covered"
                );
            }
        }
    }

    #[test]
    fn single_subsystem_dc_is_exact() {
        let system = water(None);
        let reference = run(&system, scc_options());
        let dc_options = ElectronicOptions {
            dc_enabled: true,
            dc_scheme: DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]),
            dc_buffer_radius: 60.0,
            ..scc_options()
        };
        let dc = run(&system, dc_options);
        assert!(dc.used_dc && dc.dc.is_some());
        assert!(reference.converged && dc.converged);
        assert!(
            (dc.total_energy - reference.total_energy).abs() < 1.0e-12,
            "single-subsystem DC total {} != exact {}",
            dc.total_energy,
            reference.total_energy
        );
        for (a, b) in reference
            .atomic_charges
            .iter()
            .zip(dc.atomic_charges.iter())
        {
            assert!((a - b).abs() < 1.0e-12, "charge {b} != exact {a}");
        }
    }

    fn water_cluster_dc_error(
        system: &PeriodicSystem,
        reference: &ElectronicResult,
        buffer_radius: f64,
    ) -> (f64, f64) {
        let dc = run(
            system,
            ElectronicOptions {
                dc_enabled: true,
                dc_scheme: DcPartitionScheme::SpatialBoxes {
                    target_atoms_per_core: 6,
                },
                dc_buffer_radius: buffer_radius,
                ..scc_options()
            },
        );
        assert!(dc.used_dc && dc.converged, "DC SCC did not converge");
        let nat = system.atoms.len() as f64;
        let subsystems = dc.dc.as_ref().expect("DC result data").partition.len();
        println!("R = {buffer_radius} Bohr: {subsystems} subsystems");
        let energy_error = (dc.total_energy - reference.total_energy).abs() / nat;
        let charge_error = reference
            .atomic_charges
            .iter()
            .zip(dc.atomic_charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        (energy_error, charge_error)
    }

    #[test]
    fn water_cluster_buffer_convergence() {
        // Round-off floor of the comparison: once a subsystem's buffer already
        // reaches every atom of the cluster the DC density is the exact one, so
        // further rungs cannot improve beyond f64 noise.
        const FLOOR: f64 = 1.0e-14;
        let system = water_cluster_8();
        let reference = run(&system, scc_options());
        assert!(reference.converged);
        let (e6, _) = water_cluster_dc_error(&system, &reference, 6.0);
        let (e10, _) = water_cluster_dc_error(&system, &reference, 10.0);
        let (e14, q14) = water_cluster_dc_error(&system, &reference, 14.0);
        println!(
            "DC |dE|/atom: R=6 {e6:.3e}, R=10 {e10:.3e}, R=14 {e14:.3e}; max |dq| at R=14 {q14:.3e}"
        );
        assert!(
            e10 < e6,
            "DC error did not improve from R=6 ({e6:.3e}) to R=10 ({e10:.3e})"
        );
        assert!(
            e14 <= e10.max(FLOOR),
            "DC error grew from R=10 ({e10:.3e}) to R=14 ({e14:.3e})"
        );
        assert!(e14 < 1.0e-6, "DC energy error at R=14 is {e14:.3e} Eh/atom");
        assert!(q14 < 1.0e-4, "DC charge error at R=14 is {q14:.3e} e");
    }

    #[test]
    fn dc_rejects_zero_electronic_temperature() {
        let system = water(None);
        let options = ElectronicOptions {
            dc_enabled: true,
            electronic_temperature: 0.0,
            ..scc_options()
        };
        let message = run_electronic_core(&system, &model(), options)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("electronic temperature"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn dc_rejects_spin_polarization() {
        let system = water(None);
        let mut options = scc_options();
        options.dc_enabled = true;
        options.spin_polarization.enabled = true;
        let message = run_electronic_core(&system, &model(), options)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("spin-polarized"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn dc_rejects_open_shell() {
        let system = water(None);
        let options = ElectronicOptions {
            dc_enabled: true,
            unpaired_electrons: Some(2),
            ..scc_options()
        };
        let message = run_electronic_core(&system, &model(), options)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("closed-shell"),
            "unexpected error: {message}"
        );
    }

    /// Per-k DC with a single subsystem covering every atom is the exact
    /// k-point SCC: every subsystem block IS the full F(k)/S(k), the pair
    /// weights are identically 1 and the level weights c^H S c = 1, so the
    /// global Fermi bisection reproduces the standard smeared occupations.
    #[test]
    fn dc_kpoint_energy_single_subsystem_matches_exact() {
        let system = water(Some(cubic(10.0)));
        let exact_options = ElectronicOptions {
            kpoint_grid: Some([2, 1, 1]),
            ..scc_options()
        };
        let reference = run(&system, exact_options.clone());
        assert!(reference.converged);
        let dc_options = ElectronicOptions {
            dc_enabled: true,
            dc_scheme: DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]),
            // A single core covers every atom, so no buffer atom exists and the
            // radius only has to clear the folding guard in the 10 Bohr cell.
            dc_buffer_radius: 1.0,
            ..exact_options
        };
        let dc = run(&system, dc_options);
        assert!(dc.used_dc && dc.dc.is_some());
        assert!(dc.converged);
        let de = (dc.total_energy - reference.total_energy).abs();
        println!("single-subsystem k-point DC vs exact k-point energy: |dE| {de:.3e}");
        assert!(
            de < 1.0e-9,
            "single-subsystem k-point DC total {} != exact {}",
            dc.total_energy,
            reference.total_energy
        );
        for (a, b) in reference
            .atomic_charges
            .iter()
            .zip(dc.atomic_charges.iter())
        {
            assert!((a - b).abs() < 1.0e-8, "k-point DC charge {b} != exact {a}");
        }
        // The mesh must be doing real work, or the agreement above would also
        // hold for a silently-Gamma path.
        let gamma = run(
            &system,
            ElectronicOptions {
                kpoint_grid: None,
                ..scc_options()
            },
        );
        let shift = (reference.total_energy - gamma.total_energy).abs();
        println!("kgrid [2,1,1] shifts the exact total energy by {shift:.3e} Eh");
        assert!(
            shift > 1.0e-8,
            "the [2,1,1] mesh only shifts the energy by {shift:.3e} Eh; this test would not \
             be exercising the k-point path"
        );
    }

    #[test]
    fn dc_rejects_lc_path() {
        let system = water(None);
        let mut options = scc_options();
        options.dc_enabled = true;
        options.range_separation = Some(crate::range_separation::RangeSeparationOptions {
            enabled: true,
            ..Default::default()
        });
        let message = run_electronic_core(&system, &model(), options)
            .unwrap_err()
            .to_string();
        assert!(message.contains("LC"), "unexpected error: {message}");
    }

    #[test]
    fn dc_rejects_narrow_periodic_cell() {
        let cell = Mat3::from_columns(
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::new(0.0, 0.0, 8.0),
        );
        let system = water(Some(Lattice::new(cell, [true, true, true]).unwrap()));
        let options = ElectronicOptions {
            dc_enabled: true,
            dc_buffer_radius: 12.0,
            ..scc_options()
        };
        let message = run_electronic_core(&system, &model(), options)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("Gamma point") && message.contains("perpendicular width"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn dc_rejects_overlapping_and_incomplete_fragments() {
        let model = model();
        let system = water(None);
        let basis = basis_of(&system, &model);
        let overlapping = build_partition(
            &system,
            &basis,
            &DcPartitionScheme::Fragments(vec![vec![0, 1], vec![1, 2]]),
            10.0,
        )
        .unwrap_err()
        .to_string();
        assert!(overlapping.contains("overlap"), "unexpected: {overlapping}");

        let incomplete = build_partition(
            &system,
            &basis,
            &DcPartitionScheme::Fragments(vec![vec![0, 1]]),
            10.0,
        )
        .unwrap_err()
        .to_string();
        assert!(
            incomplete.contains("do not cover"),
            "unexpected: {incomplete}"
        );

        let empty = build_partition(
            &system,
            &basis,
            &DcPartitionScheme::Fragments(vec![vec![0, 1, 2], vec![]]),
            10.0,
        )
        .unwrap_err()
        .to_string();
        assert!(empty.contains("is empty"), "unexpected: {empty}");
    }

    /// Rigid-monomer water cluster at `offsets` with a distinct per-atom jitter
    /// so no two coordinates tie along any axis: the spatial-box bisection then
    /// assigns identical cores for every geometry the FD oracle visits.
    fn jittered_water_cluster(offsets: &[[f64; 3]], jitter: &[[f64; 3]]) -> PeriodicSystem {
        assert_eq!(jitter.len(), 3 * offsets.len());
        let mut atoms = Vec::with_capacity(3 * offsets.len());
        for (m, offset) in offsets.iter().enumerate() {
            for (k, &(z, p)) in WATER_BOHR.iter().enumerate() {
                let j = jitter[3 * m + k];
                atoms.push(Atom {
                    z,
                    position: Vec3::new(
                        p[0] + offset[0] + j[0],
                        p[1] + offset[1] + j[1],
                        p[2] + offset[2] + j[2],
                    ),
                });
            }
        }
        PeriodicSystem::new(atoms, None)
    }

    /// Water dimer along +x (5.7 Bohr O-O). Max interatomic distance ~7.5 Bohr,
    /// so a 12 Bohr buffer saturates both subsystems.
    fn water_dimer() -> PeriodicSystem {
        jittered_water_cluster(
            &[[0.0, 0.0, 0.0], [5.7, 0.31, 0.22]],
            &[
                [0.00, 0.00, 0.00],
                [0.06, -0.04, 0.03],
                [-0.05, 0.07, -0.02],
                [0.04, 0.05, -0.06],
                [-0.03, -0.06, 0.05],
                [0.07, 0.02, 0.04],
            ],
        )
    }

    /// Bent water trimer. Max interatomic distance ~8.2 Bohr, so a 12 Bohr
    /// buffer saturates all subsystems; target 3 atoms/core gives 4 cores.
    fn water_trimer() -> PeriodicSystem {
        jittered_water_cluster(
            &[[0.0, 0.0, 0.0], [5.6, 0.4, -0.3], [2.8, 4.9, 0.35]],
            &[
                [0.00, 0.00, 0.00],
                [0.06, -0.04, 0.03],
                [-0.05, 0.07, -0.02],
                [0.04, 0.05, -0.06],
                [-0.03, -0.06, 0.05],
                [0.07, 0.02, 0.04],
                [-0.06, 0.03, -0.05],
                [0.05, -0.07, 0.02],
                [0.02, 0.06, -0.04],
            ],
        )
    }

    fn shift_atom(system: &mut PeriodicSystem, atom: usize, dir: usize, delta: f64) {
        let p = &mut system.atoms[atom].position;
        match dir {
            0 => p.x += delta,
            1 => p.y += delta,
            _ => p.z += delta,
        }
    }

    fn vec3_component(v: Vec3, dir: usize) -> f64 {
        match dir {
            0 => v.x,
            1 => v.y,
            _ => v.z,
        }
    }

    fn dc_gradient_test_options(scheme: DcPartitionScheme, buffer_radius: f64) -> ElectronicOptions {
        ElectronicOptions {
            dc_enabled: true,
            dc_scheme: scheme,
            dc_buffer_radius: buffer_radius,
            charge_tolerance: 1.0e-11,
            max_scf: 400,
            ..scc_options()
        }
    }

    /// DC gradient options for the periodic tests.
    ///
    /// The AO/CN/D4/AES real-space cutoffs are pulled well below the huge cells
    /// the Gamma-folding guard forces on a saturated-buffer partition: the
    /// analytic gradient and the FD oracle differentiate the *same* cutoff-ed
    /// functional (all cutoffs are smoothly switched), and the trimmed image
    /// shells carry no physics at 40+ Bohr separation, but they cost real wall
    /// time on the 144 FD points.
    fn periodic_dc_gradient_options(
        scheme: DcPartitionScheme,
        buffer_radius: f64,
    ) -> ElectronicOptions {
        ElectronicOptions {
            integral_cutoff: 22.0,
            coordination_cutoff: 22.0,
            d4_cutoff: 22.0,
            d4_atm_cutoff: 22.0,
            d4_cn_cutoff: 22.0,
            aes_cutoff: 22.0,
            ..dc_gradient_test_options(scheme, buffer_radius)
        }
    }

    fn native_gradient_options(
        electronic: &ElectronicOptions,
    ) -> crate::native_gradient::NativeAnalyticGradientOptions {
        crate::native_gradient::NativeAnalyticGradientOptions {
            electronic: electronic.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-11,
            compute_stress: false,
        }
    }

    /// The geometric identity of one rebuilt partition: cores, covered atoms and
    /// -- for periodic references -- the lattice image every buffer atom
    /// resolved to. All three must survive an FD displacement, or the finite
    /// difference would sample a different fixed-partition functional than the
    /// analytic gradient.
    type PartitionFingerprint = (
        Vec<Vec<usize>>,
        Vec<Vec<usize>>,
        Vec<Vec<(usize, [i32; 3])>>,
    );

    fn partition_fingerprint(partition: &[DcSubsystem]) -> PartitionFingerprint {
        (
            partition.iter().map(|s| s.core_atoms.clone()).collect(),
            partition.iter().map(|s| s.atoms.clone()).collect(),
            partition
                .iter()
                .map(|s| {
                    s.buffer_atoms
                        .iter()
                        .map(|b| (b.atom, b.offset.n))
                        .collect()
                })
                .collect(),
        )
    }

    /// One FD energy point: run the DC SCC and assert that the geometric
    /// partition rebuild reproduced the reference cores, buffer atom sets and
    /// buffer lattice images, so the finite difference really samples the
    /// FIXED-partition functional the analytic gradient differentiates.
    fn dc_energy_checked(
        system: &PeriodicSystem,
        options: &ElectronicOptions,
        reference: &PartitionFingerprint,
    ) -> f64 {
        let result = run_electronic_core(system, &model(), options.clone()).unwrap();
        assert!(result.used_dc, "FD point did not use the DC path");
        assert!(result.converged, "FD point did not converge");
        let dc = result.dc.as_ref().expect("DC result data");
        let point = partition_fingerprint(&dc.partition);
        assert_eq!(
            point.0, reference.0,
            "DC cores changed under an FD displacement"
        );
        assert_eq!(
            point.1, reference.1,
            "DC buffers changed under an FD displacement"
        );
        assert_eq!(
            point.2, reference.2,
            "DC buffer lattice images changed under an FD displacement"
        );
        result.total_energy
    }

    /// Analytic DC gradient vs central FD (step 1e-4, warm-started charges) of
    /// the DC Mermin free energy at fixed partition. Returns the worst sampled
    /// per-component |analytic - FD| in Eh/Bohr.
    fn dc_gradient_fd_deviation(
        system: &PeriodicSystem,
        options: &ElectronicOptions,
        samples: Option<&[(usize, usize)]>,
        min_subsystems: usize,
        require_saturated_buffers: bool,
    ) -> f64 {
        let grad = crate::native_gradient::native_analytic_gradient(
            system,
            &model(),
            native_gradient_options(options),
        )
        .unwrap();
        let result = &grad.electronic_result;
        assert!(result.used_dc && result.converged, "analytic DC run failed");
        let dc = result.dc.as_ref().expect("DC result data");
        assert!(
            dc.partition.len() >= min_subsystems,
            "expected >= {min_subsystems} DC subsystems, got {}",
            dc.partition.len()
        );
        if require_saturated_buffers {
            for sub in &dc.partition {
                assert_eq!(
                    sub.atoms.len(),
                    system.atoms.len(),
                    "test geometry no longer saturates the buffer"
                );
            }
        }
        // Verify (not assume) the constraint behind the mu-shift cancellation:
        // the partition-weighted Mulliken electron count of the converged state
        // reproduces the spin-channel electron number, so a displacement moves
        // occupations only along the fixed-N constraint surface.
        if dc.subsystems.is_empty() {
            // k-point DC results carry no per-k solutions on the result (they
            // are rebuilt on demand); the k-point DC gradient verifies the
            // same electron-count constraint internally with a hard error.
            assert!(
                options.kpoint_grid.is_some(),
                "only k-point DC results may omit the stored subsystem solutions"
            );
        } else {
            let weighted_count: f64 = dc
                .subsystems
                .iter()
                .flat_map(|s| s.level_weights.iter().zip(s.occupations.iter()))
                .map(|(&n, &f)| n * f)
                .sum();
            assert!(
                (weighted_count - 0.5 * result.nelec).abs() < 1.0e-8,
                "partition-weighted electron count {weighted_count} != {}",
                0.5 * result.nelec
            );
        }

        let reference = partition_fingerprint(&dc.partition);

        let mut warm = options.clone();
        warm.initial_atomic_charges = Some(result.atomic_charges.clone());
        warm.initial_shell_charges = Some(result.shell_charges.clone());
        warm.initial_multipoles = Some(result.multipoles.clone());

        let step = 1.0e-4;
        let all: Vec<(usize, usize)> = (0..system.atoms.len())
            .flat_map(|a| (0..3).map(move |c| (a, c)))
            .collect();
        let mut worst = 0.0_f64;
        for &(atom, dir) in samples.unwrap_or(&all) {
            let mut sp = system.clone();
            let mut sm = system.clone();
            shift_atom(&mut sp, atom, dir, step);
            shift_atom(&mut sm, atom, dir, -step);
            let fd = (dc_energy_checked(&sp, &warm, &reference)
                - dc_energy_checked(&sm, &warm, &reference))
                / (2.0 * step);
            let an = vec3_component(grad.gradient[atom], dir);
            let err = (an - fd).abs();
            if err > worst {
                worst = err;
            }
            println!("DC gradient atom {atom} dir {dir}: analytic {an:.12e} fd {fd:.12e} |diff| {err:.3e}");
        }
        worst
    }

    #[test]
    fn dc_single_subsystem_gradient_matches_exact_native() {
        let system = water(None);
        let mut exact = scc_options();
        exact.charge_tolerance = 1.0e-11;
        exact.max_scf = 400;
        let mut dc = exact.clone();
        dc.dc_enabled = true;
        dc.dc_scheme = DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]);
        dc.dc_buffer_radius = 60.0;
        let g_exact = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&exact),
        )
        .unwrap();
        let g_dc = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&dc),
        )
        .unwrap();
        assert!(!g_exact.electronic_result.used_dc);
        assert!(g_dc.electronic_result.used_dc);
        let mut worst = 0.0_f64;
        for (a, b) in g_exact.gradient.iter().zip(g_dc.gradient.iter()) {
            for dir in 0..3 {
                worst = worst.max((vec3_component(*a, dir) - vec3_component(*b, dir)).abs());
            }
        }
        println!("single-subsystem DC vs exact analytic gradient: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-9,
            "single-subsystem DC gradient deviates from the exact native gradient by {worst:.3e}"
        );
    }

    /// (a) Periodic single-subsystem DC gradient == exact periodic gradient.
    ///
    /// The 10-Bohr cell is deliberately the *tightest* the Gamma-folding guard
    /// allows for this molecule (`2 * (buffer + core diameter) = 9.26 Bohr`), so
    /// the periodic AO image shell is genuinely populated: the Pulay walker
    /// visits `sum_T dS_{mu 0, nu T}` image pairs, which is exactly the folded
    /// derivative the subsystem eigen-stationarity argument needs.
    #[test]
    fn dc_periodic_single_subsystem_gradient_matches_exact_native() {
        let system = water(Some(cubic(10.0)));
        let mut exact = scc_options();
        exact.charge_tolerance = 1.0e-11;
        exact.max_scf = 400;
        let mut dc = exact.clone();
        dc.dc_enabled = true;
        dc.dc_scheme = DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]);
        // A single core covers every atom, so no buffer atom exists at all and
        // the radius only has to clear the Gamma-folding guard.
        dc.dc_buffer_radius = 1.0;
        let g_exact = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&exact),
        )
        .unwrap();
        let g_dc = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&dc),
        )
        .unwrap();
        assert!(!g_exact.electronic_result.used_dc);
        assert!(g_dc.electronic_result.used_dc);
        let partition = &g_dc.electronic_result.dc.as_ref().unwrap().partition;
        assert_eq!(partition.len(), 1);
        assert!(partition[0].buffer_atoms.is_empty());
        let mut worst = 0.0_f64;
        for (a, b) in g_exact.gradient.iter().zip(g_dc.gradient.iter()) {
            for dir in 0..3 {
                worst = worst.max((vec3_component(*a, dir) - vec3_component(*b, dir)).abs());
            }
        }
        println!(
            "periodic single-subsystem DC vs exact analytic gradient: worst |diff| {worst:.3e}"
        );
        assert!(
            worst < 1.0e-9,
            "periodic single-subsystem DC gradient deviates from the exact periodic native \
             gradient by {worst:.3e}"
        );
        // The lattice must be doing real work, or the agreement above would say
        // nothing about the periodic path.
        let shift = periodic_gradient_shift(&system, &dc);
        println!("periodic single-subsystem DC: lattice shifts the gradient by {shift:.3e}");
        assert!(
            shift > 1.0e-4,
            "the 10-Bohr cell only shifts the DC gradient by {shift:.3e} Eh/Bohr; this test \
             would not be exercising the periodic path"
        );
    }

    /// Worst per-component |periodic gradient - same-geometry molecular
    /// gradient| in Eh/Bohr, for the same electronic options. Used to prove the
    /// periodic DC tests are not silently running a molecular calculation.
    fn periodic_gradient_shift(system: &PeriodicSystem, options: &ElectronicOptions) -> f64 {
        assert!(system.lattice.is_some());
        let molecular = PeriodicSystem::new(system.atoms.clone(), None);
        let g_pbc = crate::native_gradient::native_analytic_gradient(
            system,
            &model(),
            native_gradient_options(options),
        )
        .unwrap();
        // A k-point mesh needs a lattice; the molecular reference of a k-point
        // periodic run is the Gamma molecular gradient.
        let mut molecular_options = options.clone();
        molecular_options.kpoint_grid = None;
        let g_mol = crate::native_gradient::native_analytic_gradient(
            &molecular,
            &model(),
            native_gradient_options(&molecular_options),
        )
        .unwrap();
        let mut worst = 0.0_f64;
        for (a, b) in g_pbc.gradient.iter().zip(g_mol.gradient.iter()) {
            for dir in 0..3 {
                worst = worst.max((vec3_component(*a, dir) - vec3_component(*b, dir)).abs());
            }
        }
        worst
    }

    /// (b, small) Periodic 2-subsystem DC gradient vs FD of the DC energy.
    ///
    /// The 24-Bohr cell is the tightest that satisfies the Gamma-folding guard
    /// for an 8-Bohr saturating buffer around 3-atom cores, so this is the
    /// densest *multi-subsystem* periodic partition the guard permits. The
    /// nearest image contact sits at ~16.5 Bohr, inside the 30-Bohr default AO
    /// cutoff, so the image AO pairs are enumerated and weighted by
    /// `P_DC`/`W_DC`; the dominant periodic content at that separation is the
    /// Ewald IES / periodic AES / periodic D4 lattice sums, and the
    /// `periodic_gradient_shift` assertion below pins that it is real.
    #[test]
    fn dc_periodic_two_subsystem_gradient_matches_fd() {
        let molecular = water_dimer();
        let system = PeriodicSystem::new(molecular.atoms, Some(cubic(24.0)));
        let options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            8.0,
        );
        let shift = periodic_gradient_shift(&system, &options);
        println!("periodic water-dimer DC: lattice shifts the gradient by {shift:.3e}");
        assert!(
            shift > 1.0e-4,
            "the 24-Bohr cell only shifts the DC gradient by {shift:.3e} Eh/Bohr"
        );
        let worst = dc_gradient_fd_deviation(&system, &options, None, 2, true);
        println!("periodic water-dimer 2-subsystem DC gradient vs FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "periodic DC water-dimer gradient vs FD worst |diff| {worst:.3e} Eh/Bohr"
        );
    }

    /// (b) Periodic 8-water / 24-atom cluster, 4 subsystems, saturating 13-Bohr
    /// buffers, analytic DC gradient vs central FD of the DC energy on every
    /// Cartesian component.
    ///
    /// The Gamma-folding guard forces the 42-Bohr cell: a saturating buffer is
    /// as wide as the cluster (12.03 Bohr) and the widest core spans 6.67 Bohr,
    /// so the cell must exceed `2 * (13 + 6.67) = 39.3` Bohr.  The periodic
    /// content this test carries is therefore the *electrostatic* one -- Ewald
    /// IES on the `P_DC` Mulliken shell charges, periodic AES and periodic D4 --
    /// while the image AO shell is covered by the two tests above.
    #[test]
    fn dc_periodic_multi_subsystem_gradient_matches_fd_water_cluster() {
        let system = periodic_water_cluster_8(42.0);
        let options = periodic_dc_gradient_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 6,
            },
            13.0,
        );
        let shift = periodic_gradient_shift(&system, &options);
        println!("periodic 8-water DC: lattice shifts the gradient by {shift:.3e}");
        assert!(
            shift > 1.0e-5,
            "the 42-Bohr cell only shifts the DC gradient by {shift:.3e} Eh/Bohr"
        );
        let worst = dc_gradient_fd_deviation(&system, &options, None, 4, true);
        println!(
            "periodic 8-water 4-subsystem DC gradient vs FD: worst |diff| {worst:.3e} Eh/Bohr"
        );
        assert!(
            worst < 1.0e-6,
            "periodic DC water-cluster gradient vs FD worst |diff| {worst:.3e} Eh/Bohr"
        );
    }

    #[test]
    fn dc_two_subsystem_gradient_matches_fd() {
        let system = water_dimer();
        let options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            12.0,
        );
        let worst = dc_gradient_fd_deviation(&system, &options, None, 2, true);
        println!("water-dimer 2-subsystem DC gradient vs FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "DC water-dimer gradient vs FD worst |diff| {worst:.3e} Eh/Bohr"
        );
    }

    #[test]
    fn dc_multi_subsystem_gradient_matches_fd_water_trimer() {
        let system = water_trimer();
        let options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            12.0,
        );
        let worst = dc_gradient_fd_deviation(&system, &options, None, 3, true);
        println!("water-trimer multi-subsystem DC gradient vs FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "DC water-trimer gradient vs FD worst |diff| {worst:.3e} Eh/Bohr"
        );
    }

    #[test]
    fn dc_truncated_buffer_gradient_residual_decays() {
        // With truncated buffers the DC state is genuinely non-variational (see
        // the module docs): the partition-boundary response terms are absent
        // from the analytic contraction, so a residual against FD of the DC
        // energy survives. This test quantifies it honestly and pins its decay
        // with the buffer radius; it is NOT gated at the saturated-buffer 1e-6.
        let system = water_cluster_8();
        // No interatomic distance may sit on a buffer sphere, or the +/-1e-4 FD
        // displacements would flip buffer membership (a genuine discontinuity
        // of the geometric partition rebuild, not of the fixed partition).
        for &radius in &[6.0_f64, 10.0] {
            for i in 0..system.atoms.len() {
                for j in (i + 1)..system.atoms.len() {
                    let r = (system.atoms[j].position - system.atoms[i].position).norm();
                    assert!(
                        (r - radius).abs() > 1.0e-3,
                        "pair ({i},{j}) at {r:.6} Bohr sits on the {radius:.1} Bohr buffer sphere"
                    );
                }
            }
        }
        let samples = [(0_usize, 0_usize), (4, 1), (13, 2)];
        let scheme = || DcPartitionScheme::SpatialBoxes {
            target_atoms_per_core: 6,
        };
        let r6 = dc_gradient_fd_deviation(
            &system,
            &dc_gradient_test_options(scheme(), 6.0),
            Some(&samples),
            2,
            false,
        );
        let r10 = dc_gradient_fd_deviation(
            &system,
            &dc_gradient_test_options(scheme(), 10.0),
            Some(&samples),
            2,
            false,
        );
        println!("truncated-buffer DC gradient residual: R=6 {r6:.3e}, R=10 {r10:.3e} Eh/Bohr");
        assert!(
            r10 < r6,
            "DC gradient residual did not decay with the buffer: R=6 {r6:.3e}, R=10 {r10:.3e}"
        );
        // Measured envelopes (2026-08): 5.5e-5 at R=6 where the buffer sphere
        // cuts through bonded-scale AO tails, already down to the ~1.5e-9 FD
        // noise floor at R=10. Gates carry ~4x headroom.
        assert!(
            r6 < 2.0e-4,
            "R=6 truncated-buffer DC gradient residual {r6:.3e} exceeds the documented envelope"
        );
        assert!(
            r10 < 1.0e-7,
            "R=10 truncated-buffer DC gradient residual {r10:.3e} exceeds the documented envelope"
        );
    }

    /// (c) The truncated-buffer residual in the PERIODIC setting.
    ///
    /// Same story as the molecular `dc_truncated_buffer_gradient_residual_decays`:
    /// with buffers that do not reach every atom the DC state is genuinely
    /// non-variational and a partition-boundary response term survives outside
    /// the implemented contraction. The 34-Bohr cell is the tightest the
    /// Gamma-folding guard allows for the wider (10-Bohr) rung, so the nearest
    /// image contact sits at ~22 Bohr and the default 30-Bohr AO cutoff keeps
    /// the image shell alive in the Pulay walker.
    #[test]
    fn dc_periodic_truncated_buffer_gradient_residual_decays() {
        let system = periodic_water_cluster_8(34.0);
        let lattice = system.lattice.as_ref().unwrap();
        // No minimum-image interatomic distance may sit on a buffer sphere, or
        // the +/-1e-4 FD displacements would flip buffer membership (a genuine
        // discontinuity of the geometric partition rebuild, not of the fixed
        // partition).
        for &radius in &[6.0_f64, 10.0] {
            for i in 0..system.atoms.len() {
                for j in (i + 1)..system.atoms.len() {
                    let r = lattice
                        .minimum_image(system.atoms[j].position - system.atoms[i].position)
                        .norm();
                    assert!(
                        (r - radius).abs() > 1.0e-3,
                        "pair ({i},{j}) at {r:.6} Bohr sits on the {radius:.1} Bohr buffer sphere"
                    );
                }
            }
        }
        let samples = [(0_usize, 0_usize), (4, 1), (13, 2)];
        let scheme = || DcPartitionScheme::SpatialBoxes {
            target_atoms_per_core: 6,
        };
        let r6 = dc_gradient_fd_deviation(
            &system,
            &dc_gradient_test_options(scheme(), 6.0),
            Some(&samples),
            2,
            false,
        );
        let r10 = dc_gradient_fd_deviation(
            &system,
            &dc_gradient_test_options(scheme(), 10.0),
            Some(&samples),
            2,
            false,
        );
        println!(
            "periodic truncated-buffer DC gradient residual: R=6 {r6:.3e}, R=10 {r10:.3e} Eh/Bohr"
        );
        assert!(
            r10 < r6,
            "periodic DC gradient residual did not decay with the buffer: R=6 {r6:.3e}, \
             R=10 {r10:.3e}"
        );
        assert!(
            r6 < 2.0e-4,
            "R=6 periodic truncated-buffer DC gradient residual {r6:.3e} exceeds the \
             documented envelope"
        );
        assert!(
            r10 < 1.0e-7,
            "R=10 periodic truncated-buffer DC gradient residual {r10:.3e} exceeds the \
             documented envelope"
        );
    }

    /// (k a) k-point single-subsystem DC gradient == exact k-point gradient
    /// (DC = exact in the single-core limit), on the tightest cell the folding
    /// guard allows so the image AO shell (and hence the Bloch phases in the
    /// Pulay walker) carries real weight.
    #[test]
    fn dc_kpoint_single_subsystem_gradient_matches_exact_native() {
        let system = water(Some(cubic(10.0)));
        let mut exact = scc_options();
        exact.charge_tolerance = 1.0e-11;
        exact.max_scf = 400;
        exact.kpoint_grid = Some([2, 1, 1]);
        let mut dc = exact.clone();
        dc.dc_enabled = true;
        dc.dc_scheme = DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]);
        dc.dc_buffer_radius = 1.0;
        let g_exact = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&exact),
        )
        .unwrap();
        let g_dc = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&dc),
        )
        .unwrap();
        assert!(!g_exact.electronic_result.used_dc);
        assert!(g_dc.electronic_result.used_dc);
        let mut worst = 0.0_f64;
        for (a, b) in g_exact.gradient.iter().zip(g_dc.gradient.iter()) {
            for dir in 0..3 {
                worst = worst.max((vec3_component(*a, dir) - vec3_component(*b, dir)).abs());
            }
        }
        println!("k-point single-subsystem DC vs exact k-point gradient: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-9,
            "k-point single-subsystem DC gradient deviates from the exact k-point native \
             gradient by {worst:.3e}"
        );
        // The mesh must be doing real work: the same DC reference at Gamma has
        // to give a measurably different gradient, or this test would also pass
        // for a silently-Gamma DC path.
        let mut dc_gamma = dc.clone();
        dc_gamma.kpoint_grid = None;
        let g_gamma = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&dc_gamma),
        )
        .unwrap();
        let mut shift = 0.0_f64;
        for (a, b) in g_dc.gradient.iter().zip(g_gamma.gradient.iter()) {
            for dir in 0..3 {
                shift = shift.max((vec3_component(*a, dir) - vec3_component(*b, dir)).abs());
            }
        }
        println!("kgrid [2,1,1] shifts the DC gradient by {shift:.3e} Eh/Bohr");
        assert!(
            shift > 1.0e-8,
            "the [2,1,1] mesh only shifts the DC gradient by {shift:.3e} Eh/Bohr; this test \
             would not be exercising the per-k DC path"
        );
    }

    /// (k b) k-point water-supercell multi-subsystem DC gradient vs central FD
    /// of the per-k DC energy on every Cartesian component (acceptance
    /// <= 1e-6 Eh/Bohr). The 24-Bohr cell with kgrid [2,1,1] reuses the
    /// densest multi-subsystem periodic fixture the folding guard permits
    /// (see `dc_periodic_two_subsystem_gradient_matches_fd`); the per-k DC
    /// structure is pinned by the pooled level count (2 subsystems x nao
    /// levels x 2 k-points).
    #[test]
    fn dc_kpoint_multi_subsystem_gradient_matches_fd() {
        let molecular = water_dimer();
        let system = PeriodicSystem::new(molecular.atoms, Some(cubic(24.0)));
        let mut options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            8.0,
        );
        options.kpoint_grid = Some([2, 1, 1]);
        let shift = periodic_gradient_shift(&system, &options);
        println!("k-point water-dimer DC: lattice shifts the gradient by {shift:.3e}");
        assert!(
            shift > 1.0e-4,
            "the 24-Bohr cell only shifts the k-point DC gradient by {shift:.3e} Eh/Bohr"
        );
        let grad = crate::native_gradient::native_analytic_gradient(
            &system,
            &model(),
            native_gradient_options(&options),
        )
        .unwrap();
        // Structural pin that the per-k DC step really ran: 2 saturated
        // subsystems each contribute nao levels per k-point, on 2 k-points.
        assert_eq!(
            grad.electronic_result.orbital_energies.len(),
            2 * 2 * grad.electronic_result.basis.len(),
            "pooled DC level count does not match 2 subsystems x 2 k-points"
        );
        let worst = dc_gradient_fd_deviation(&system, &options, None, 2, true);
        println!("k-point water-dimer 2-subsystem DC gradient vs FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "k-point DC water-dimer gradient vs FD worst |diff| {worst:.3e} Eh/Bohr"
        );
    }

    /// Homogeneous strain of the `stress_check` convention: positions and cell
    /// columns both deform by `F = 1 + h e_b (x) e_a`.
    fn strained_system(system: &PeriodicSystem, a: usize, b: usize, h: f64) -> PeriodicSystem {
        fn strained_vec(v: Vec3, a: usize, b: usize, h: f64) -> Vec3 {
            let mut arr = v.to_array();
            arr[b] += h * arr[a];
            Vec3::new(arr[0], arr[1], arr[2])
        }
        let mut out = system.clone();
        for atom in &mut out.atoms {
            atom.position = strained_vec(atom.position, a, b, h);
        }
        let lattice = system.lattice.as_ref().expect("strain needs a lattice");
        let cell = Mat3::from_columns(
            strained_vec(lattice.cell.col[0], a, b, h),
            strained_vec(lattice.cell.col[1], a, b, h),
            strained_vec(lattice.cell.col[2], a, b, h),
        );
        out.lattice = Some(Lattice::new(cell, lattice.periodic).unwrap());
        out
    }

    /// Analytic DC stress vs central strain FD of the FROZEN-partition DC
    /// energy: every FD point asserts the geometric partition rebuild
    /// reproduced the reference cores, buffers and buffer lattice images, so
    /// the finite difference samples exactly the fixed-partition functional
    /// the analytic virial differentiates (the excluded partition-boundary
    /// strain response is zero for these saturated-buffer fixtures). Returns
    /// the worst |analytic - FD| over all 9 components in Eh/Bohr^3.
    fn dc_stress_fd_deviation(system: &PeriodicSystem, options: &ElectronicOptions) -> f64 {
        let mut grad_options = native_gradient_options(options);
        grad_options.compute_stress = true;
        let grad =
            crate::native_gradient::native_analytic_gradient(system, &model(), grad_options)
                .unwrap();
        let result = &grad.electronic_result;
        assert!(result.used_dc && result.converged, "analytic DC stress run failed");
        let dc = result.dc.as_ref().expect("DC result data");
        assert!(
            dc.partition.len() >= 2,
            "expected a multi-subsystem partition, got {}",
            dc.partition.len()
        );
        for sub in &dc.partition {
            assert_eq!(
                sub.atoms.len(),
                system.atoms.len(),
                "stress fixture no longer saturates the buffer"
            );
        }
        let reference = partition_fingerprint(&dc.partition);
        let volume = system
            .lattice
            .as_ref()
            .expect("DC stress FD needs a lattice")
            .volume();

        let mut warm = options.clone();
        warm.initial_atomic_charges = Some(result.atomic_charges.clone());
        warm.initial_shell_charges = Some(result.shell_charges.clone());
        warm.initial_multipoles = Some(result.multipoles.clone());

        let h = 1.0e-4;
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                let sp = strained_system(system, a, b, h);
                let sm = strained_system(system, a, b, -h);
                let fd = (dc_energy_checked(&sp, &warm, &reference)
                    - dc_energy_checked(&sm, &warm, &reference))
                    / (2.0 * h * volume);
                let an = grad.stress[a][b];
                let err = (an - fd).abs();
                worst = worst.max(err);
                println!(
                    "DC stress [{a}][{b}]: analytic {an:.12e} fd {fd:.12e} |diff| {err:.3e}"
                );
            }
        }
        worst
    }

    /// (stress a) Single-subsystem DC stress == exact native stress, at Gamma
    /// and on a [2,1,1] mesh (DC = exact in the single-core limit). The
    /// 10-Bohr cell keeps the image AO shell genuinely populated.
    #[test]
    fn dc_single_subsystem_stress_matches_exact_native() {
        let system = water(Some(cubic(10.0)));
        let mut exact = scc_options();
        exact.charge_tolerance = 1.0e-11;
        exact.max_scf = 400;
        let mut dc = exact.clone();
        dc.dc_enabled = true;
        dc.dc_scheme = DcPartitionScheme::Fragments(vec![(0..system.atoms.len()).collect()]);
        dc.dc_buffer_radius = 1.0;
        for kgrid in [None, Some([2usize, 1, 1])] {
            let mut exact_k = exact.clone();
            exact_k.kpoint_grid = kgrid;
            let mut dc_k = dc.clone();
            dc_k.kpoint_grid = kgrid;
            let mut go_exact = native_gradient_options(&exact_k);
            go_exact.compute_stress = true;
            let mut go_dc = native_gradient_options(&dc_k);
            go_dc.compute_stress = true;
            let s_exact = crate::native_gradient::native_analytic_gradient(
                &system,
                &model(),
                go_exact,
            )
            .unwrap();
            let s_dc =
                crate::native_gradient::native_analytic_gradient(&system, &model(), go_dc)
                    .unwrap();
            assert!(!s_exact.electronic_result.used_dc);
            assert!(s_dc.electronic_result.used_dc);
            let mut worst = 0.0_f64;
            let mut scale = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    worst = worst.max((s_exact.stress[a][b] - s_dc.stress[a][b]).abs());
                    scale = scale.max(s_exact.stress[a][b].abs());
                }
            }
            println!(
                "single-subsystem DC vs exact stress (kgrid {kgrid:?}): worst |diff| {worst:.3e}, \
                 largest exact component {scale:.3e}"
            );
            assert!(
                scale > 1.0e-6,
                "exact stress is numerically empty ({scale:.3e}); the comparison would be vacuous"
            );
            assert!(
                worst < 1.0e-9,
                "single-subsystem DC stress deviates from the exact native stress by {worst:.3e} \
                 (kgrid {kgrid:?})"
            );
        }
    }

    /// (stress b) Gamma-periodic multi-subsystem fixed-partition DC stress vs
    /// strain FD of the frozen-partition DC energy (acceptance <= 1e-6).
    #[test]
    fn dc_periodic_multi_subsystem_stress_matches_fd() {
        let molecular = water_dimer();
        let system = PeriodicSystem::new(molecular.atoms, Some(cubic(24.0)));
        let options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            8.0,
        );
        let worst = dc_stress_fd_deviation(&system, &options);
        println!("Gamma water-dimer 2-subsystem DC stress vs strain FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "Gamma DC water-dimer stress vs strain FD worst |diff| {worst:.3e} Eh/Bohr^3"
        );
    }

    /// (stress c) k-point multi-subsystem fixed-partition DC stress vs strain
    /// FD of the frozen-partition per-k DC energy (acceptance <= 1e-6).
    #[test]
    fn dc_kpoint_multi_subsystem_stress_matches_fd() {
        let molecular = water_dimer();
        let system = PeriodicSystem::new(molecular.atoms, Some(cubic(24.0)));
        let mut options = dc_gradient_test_options(
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 3,
            },
            8.0,
        );
        options.kpoint_grid = Some([2, 1, 1]);
        let worst = dc_stress_fd_deviation(&system, &options);
        println!("k-point water-dimer 2-subsystem DC stress vs strain FD: worst |diff| {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "k-point DC water-dimer stress vs strain FD worst |diff| {worst:.3e} Eh/Bohr^3"
        );
    }

    /// The geometric budget the Gamma-folding guard imposes on a periodic DC
    /// partition, pinned so the cell edges chosen by the tests above stay
    /// justified: a *saturating* buffer is as wide as the whole cluster, and the
    /// guard then needs a cell wider than twice that plus the widest core.
    #[test]
    fn periodic_partition_geometry_budget() {
        let model = model();
        let system = water_cluster_8();
        let basis = basis_of(&system, &model);
        let mut diameter = 0.0_f64;
        for i in 0..system.atoms.len() {
            for j in (i + 1)..system.atoms.len() {
                diameter =
                    diameter.max((system.atoms[j].position - system.atoms[i].position).norm());
            }
        }
        // 12.03 Bohr: the 13-Bohr buffer of the saturated-buffer test clears it.
        assert!(
            (12.0..13.0).contains(&diameter),
            "water_cluster_8 diameter {diameter:.4} Bohr"
        );
        let partition = build_partition(
            &system,
            &basis,
            &DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 6,
            },
            4.0,
        )
        .unwrap();
        let max_core = partition.iter().map(|s| s.core_diameter).fold(0.0, f64::max);
        assert_eq!(partition.len(), 4);
        assert!(
            (6.0..7.0).contains(&max_core),
            "widest 6-atom core spans {max_core:.4} Bohr"
        );
        // The 42-Bohr cell of `dc_periodic_multi_subsystem_gradient_matches_fd_
        // water_cluster` and the 34-Bohr cell of the truncated-buffer test are
        // the smallest round edges above their guard thresholds.
        assert!(2.0 * (13.0 + max_core) < 42.0);
        assert!(2.0 * (10.0 + max_core) < 34.0);
        assert!(2.0 * (13.0 + max_core) > 34.0);
    }

    #[test]
    fn spatial_boxes_split_to_the_requested_size() {
        let model = model();
        let system = water_cluster_8();
        let basis = basis_of(&system, &model);
        for target in [3_usize, 6, 12] {
            let partition = build_partition(
                &system,
                &basis,
                &DcPartitionScheme::SpatialBoxes {
                    target_atoms_per_core: target,
                },
                6.0,
            )
            .unwrap();
            let mut covered = 0;
            for sub in &partition {
                assert!(
                    sub.core_atoms.len() <= target,
                    "core of {} atoms exceeds target {target}",
                    sub.core_atoms.len()
                );
                assert!(!sub.core_atoms.is_empty());
                covered += sub.core_atoms.len();
            }
            assert_eq!(covered, system.atoms.len());
        }
    }
}
