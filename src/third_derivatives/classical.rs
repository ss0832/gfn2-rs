// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** analytic Cartesian THIRD derivatives (`E^xyz`) of the
//! classical GFN2 energy terms: nuclear repulsion and DFT-D4 dispersion
//! (two-body pair + ATM three-body) at FROZEN atomic charges.
//!
//! Scope and conventions
//! --------------------
//! * **Molecular only, by design.** The analytic third-derivative
//!   implementation is defined for molecular systems and is NOT a staging step
//!   towards a periodic version: periodic (lattice-image / Ewald) third
//!   derivatives are permanently out of scope. A system carrying a lattice is
//!   rejected with an explicit error rather than silently dropping the image
//!   sums.
//! * **Frozen charges.** Exactly the block the analytic classical Hessian
//!   (`hessian::classical::classical_hessian` with `include_d4`) covers: the
//!   D4 charges are inputs, the D4 *coordination numbers* are geometry
//!   dependent and carried through the full chain rule.
//! * **Same enumeration as the Hessian.** Repulsion uses
//!   `for_each_unique_short_range_pair` at `model.cutoffs.repulsion`; the D4
//!   pair term uses `unique_short_range_pairs` at `d4.cutoff`; the ATM term
//!   uses `all_center_neighbors` at
//!   `hessian::d4_atm_hessian_cutoff(d4.atm_cutoff)` - the same 20 bohr cap
//!   the analytic Hessian applies. Matching that cap matters: it is what makes
//!   this tensor the exact derivative of the Hessian the crate actually
//!   returns.
//!
//! Kernel provenance
//! -----------------
//! Every scalar kernel below is a one-order-higher transcription of the
//! `Local2`-based second-derivative kernel it mirrors, and the mirrored
//! function is named in the doc comment:
//!
//! | third-derivative kernel        | second-derivative source                        |
//! |--------------------------------|-------------------------------------------------|
//! | `repulsion_kernel`             | `hessian::classical::repulsion_pair_derivatives` |
//! | `d4_pair_kernel`               | `hessian::d4::d4_pair_local_energy_derivatives`  |
//! | `d4_atm_distance_factor`       | `hessian::d4::d4_atm_distance_factor_derivatives`|
//! | `d4_atm_c6_root`               | `hessian::d4::d4_atm_c6_root_derivatives`        |
//! | `d4_covcn_count_local3`        | `hessian::d4::d4_covcn_count_jet`                |
//! | `smooth_switch_local3`         | `hessian::d4::smooth_switch_local`               |
//!
//! Chain rule
//! ----------
//! Each term is `E = f(u_1, .., u_M)` with the internal coordinates `u` being
//! interatomic distances (local: at most 9 Cartesian slots) and coordination
//! numbers (global: dense over all `3N` slots). With
//!
//! ```text
//! E_abc = sum_p f_p u^p_abc
//!       + sum_pq f_pq ( u^p_ab u^q_c + u^p_ac u^q_b + u^p_bc u^q_a )
//!       + sum_pqr f_pqr u^p_a u^q_b u^r_c
//! ```
//!
//! the assembly splits every sum by how many of the participating internal
//! coordinates are coordination numbers:
//!
//! * **0 CN** - assembled directly from a second evaluation of the *same*
//!   kernel with the distances seeded as `Local3<6>`/`Local3<9>` functions of
//!   the Cartesian coordinates and the CNs held constant. That evaluation is
//!   by construction the CN-frozen part of all three sums at once.
//! * **1 CN** - accumulated into a per-atom symmetric matrix `G2` and emitted
//!   once as `g_c G2_ab + g_b G2_ac + g_a G2_bc`.
//! * **CN Hessian slot** - accumulated into a per-atom vector `HW` and emitted
//!   as `HW_c H_ab + HW_b H_ac + HW_a H_bc` against the dense CN Hessian.
//! * **2 CN** / **3 CN** - accumulated into small `3N x nat x nat` and
//!   `nat^3` coefficient tensors and transformed by the dense CN gradients.
//! * `sum_p f_p u^p_abc` for a CN `p` multiplies the sparse per-pair
//!   `d^3 CN / dR^3` blocks.

use crate::coordination::{d4_covcn_en_factor, D4_COVCN_KCN, D4_COVCN_NORM_EXP};
use crate::cutoff::{all_center_neighbors, SmoothCutoff};
use crate::d4_reference::{self, D4C6CnThirdDerivatives};
use crate::data_tables::{covalent_radius_d3_bohr, pauling_en};
use crate::dispersion::D4Options;
use crate::error::{Gfn2Error, Result};
use crate::hessian::d4_atm_hessian_cutoff;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::pairlist::{for_each_unique_short_range_pair, unique_short_range_pairs};
use crate::system::PeriodicSystem;

use super::jet3::{packed_third_len, third_index, Local3};
use super::{
    ClassicalThirdDerivativeOptions, ThirdDerivativeRequest, ThirdDerivativeResult,
    MAX_FULL_TENSOR_NDIM,
};

const DIST_EPS: f64 = 1.0e-12;
/// Drop threshold shared with the analytic Hessian's chain assembly.
const TINY: f64 = 1.0e-30;
/// Largest number of internal DISTANCE coordinates any term here carries (the
/// three-body triple); sizes the scratch of [`compose_distance_third`].
const MAX_INTERNAL_DISTANCES: usize = 3;
/// Ceiling on the `nat * (3 nat)^2` working buffer of the D4 chain assembly.
const MAX_CHAIN_BUFFER: usize = 200_000_000;

// ---------------------------------------------------------------------------
// Output sink
// ---------------------------------------------------------------------------

/// Where assembled contributions land. Both variants receive the *same*
/// structured updates, so the contracted path never materializes `3N^3`.
///
/// `pub(crate)`: the electronic block (`third_derivatives::response3`) writes
/// into the SAME sink so a combined tensor is one accumulation, not a sum of
/// two independently packed stores.
pub(crate) enum Sink {
    Full {
        ndim: usize,
        packed: Vec<f64>,
    },
    Modes {
        ndim: usize,
        vectors: Vec<Vec<f64>>,
        /// One row-major `ndim x ndim` matrix per vector.
        matrices: Vec<Vec<f64>>,
    },
}

/// The distinct ordered index triples that are permutations of `(a, b, c)`.
fn unique_permutations(a: usize, b: usize, c: usize) -> ([(usize, usize, usize); 6], usize) {
    let all = [
        (a, b, c),
        (a, c, b),
        (b, a, c),
        (b, c, a),
        (c, a, b),
        (c, b, a),
    ];
    let mut out = [(0usize, 0usize, 0usize); 6];
    let mut len = 0;
    for t in all {
        if !out[..len].contains(&t) {
            out[len] = t;
            len += 1;
        }
    }
    (out, len)
}

/// Byte cost of the two `dense`-form stores at `3N = ndim`, formatted for the
/// size-cap error. `u128` because the whole point is to quote a number that
/// does not fit in the buffers being refused.
fn full_tensor_cost(ndim: usize) -> (String, String) {
    let n = ndim as u128;
    let packed = n * (n + 1) * (n + 2) / 6;
    (human_bytes(packed * 8), human_bytes(n * n * n * 8))
}

fn human_bytes(bytes: u128) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

impl Sink {
    pub(crate) fn new(ndim: usize, request: &ThirdDerivativeRequest) -> Result<Self> {
        match request {
            ThirdDerivativeRequest::FullTensor => {
                if ndim > MAX_FULL_TENSOR_NDIM {
                    let (packed_bytes, dense_bytes) = full_tensor_cost(ndim);
                    return Err(Gfn2Error::InvalidInput(format!(
                        "the dense third-derivative form is capped at 3N = {MAX_FULL_TENSOR_NDIM} \
                         (got {ndim}): the symmetric-packed store alone would need {packed_bytes} \
                         and materializing it as a plain 3N^3 tensor another {dense_bytes}. Use \
                         the block form (ThirdDerivativeRequest::block, symmetric 3N x 3N slices \
                         E_abc at fixed c) or the vec form \
                         (ThirdDerivativeRequest::vec, sum_c E_abc v_c); neither materializes 3N^3"
                    )));
                }
                Ok(Sink::Full {
                    ndim,
                    packed: vec![0.0; packed_third_len(ndim)],
                })
            }
            // The block form IS the mode form contracted against the Cartesian
            // unit vectors `e_c`, so it reuses `Sink::Modes` verbatim rather
            // than getting a parallel accumulation path that could drift from
            // it. `sum_r value * (e_c)_r` is exact, so `block(c)` and
            // `vec(e_c)` come out bit-identical.
            ThirdDerivativeRequest::CoordinateBlocks { coordinates } => {
                if coordinates.is_empty() {
                    return Err(Gfn2Error::InvalidInput(
                        "ThirdDerivativeRequest::CoordinateBlocks needs at least one coordinate"
                            .to_string(),
                    ));
                }
                for (slot, &c) in coordinates.iter().enumerate() {
                    if c >= ndim {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "third-derivative block coordinate {c} (entry {slot}) is out of range \
                             for 3N = {ndim}"
                        )));
                    }
                    if coordinates[..slot].contains(&c) {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "third-derivative block coordinate {c} is requested twice (entry \
                             {slot}); each coordinate may appear once"
                        )));
                    }
                }
                let vectors: Vec<Vec<f64>> = coordinates
                    .iter()
                    .map(|&c| {
                        let mut v = vec![0.0_f64; ndim];
                        v[c] = 1.0;
                        v
                    })
                    .collect();
                Ok(Sink::Modes {
                    ndim,
                    matrices: vec![vec![0.0; ndim * ndim]; vectors.len()],
                    vectors,
                })
            }
            ThirdDerivativeRequest::ModeContractions { vectors } => {
                if vectors.is_empty() {
                    return Err(Gfn2Error::InvalidInput(
                        "ThirdDerivativeRequest::ModeContractions needs at least one vector"
                            .to_string(),
                    ));
                }
                for (m, v) in vectors.iter().enumerate() {
                    if v.len() != ndim {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "mode contraction vector {m} has length {} but 3N = {ndim}",
                            v.len()
                        )));
                    }
                }
                Ok(Sink::Modes {
                    ndim,
                    matrices: vec![vec![0.0; ndim * ndim]; vectors.len()],
                    vectors: vectors.clone(),
                })
            }
        }
    }

    /// Add `value` to the symmetric tensor entry `(a, b, c)`; every index
    /// permutation shares that entry.
    pub(crate) fn add_sym(&mut self, a: usize, b: usize, c: usize, value: f64) {
        if value == 0.0 {
            return;
        }
        match self {
            Sink::Full { ndim, packed } => packed[third_index(*ndim, a, b, c)] += value,
            Sink::Modes {
                ndim,
                vectors,
                matrices,
            } => {
                let n = *ndim;
                let (perms, len) = unique_permutations(a, b, c);
                for (vector, matrix) in vectors.iter().zip(matrices.iter_mut()) {
                    for &(p, q, r) in &perms[..len] {
                        matrix[p * n + q] += value * vector[r];
                    }
                }
            }
        }
    }

    /// Add `w_c M_ab + w_b M_ac + w_a M_bc` for a symmetric row-major `M`.
    pub(crate) fn add_vec_mat_sym(&mut self, w: &[f64], m: &[f64]) {
        match self {
            Sink::Full { ndim, packed } => {
                let n = *ndim;
                for a in 0..n {
                    for b in a..n {
                        let mab = m[a * n + b];
                        for c in b..n {
                            let v = w[c] * mab + w[b] * m[a * n + c] + w[a] * m[b * n + c];
                            if v != 0.0 {
                                packed[third_index(n, a, b, c)] += v;
                            }
                        }
                    }
                }
            }
            Sink::Modes {
                ndim,
                vectors,
                matrices,
            } => {
                let n = *ndim;
                for (vector, matrix) in vectors.iter().zip(matrices.iter_mut()) {
                    // sum_c v_c (w_c M_ab + w_b M_ac + w_a M_bc)
                    //   = (w.v) M_ab + w_b (M v)_a + w_a (M v)_b
                    let wv: f64 = w.iter().zip(vector.iter()).map(|(x, y)| x * y).sum();
                    let mut mv = vec![0.0_f64; n];
                    for (x, slot) in mv.iter_mut().enumerate() {
                        *slot = m[x * n..x * n + n]
                            .iter()
                            .zip(vector.iter())
                            .map(|(p, q)| p * q)
                            .sum();
                    }
                    for a in 0..n {
                        for b in 0..n {
                            matrix[a * n + b] += wv * m[a * n + b] + w[b] * mv[a] + w[a] * mv[b];
                        }
                    }
                }
            }
        }
    }

    /// One distance-derived index and two CN-derived indices.
    ///
    /// `s[x * nat * nat + q * nat + r]` is `sum_{p in distances} f_pqr u^p_x`
    /// (symmetric in `q, r`), and the emitted tensor is
    /// `R(a;b,c) + R(b;a,c) + R(c;a,b)` with
    /// `R(x;y,z) = sum_qr s[x][q][r] g[q][y] g[r][z]`.
    fn add_dist_cn2(&mut self, s: &[f64], g: &[Vec<f64>]) {
        let nat = g.len();
        if nat == 0 || s.iter().all(|v| v.abs() <= TINY) {
            return;
        }
        match self {
            Sink::Full { ndim, packed } => {
                let n = *ndim;
                // p[x][q][z] = sum_r s[x][q][r] g[r][z]
                let mut p = vec![0.0_f64; n * nat * n];
                for x in 0..n {
                    for q in 0..nat {
                        let base = (x * nat + q) * nat;
                        let dst = (x * nat + q) * n;
                        for r in 0..nat {
                            let w = s[base + r];
                            if w == 0.0 {
                                continue;
                            }
                            for (z, &gz) in g[r].iter().enumerate() {
                                p[dst + z] += w * gz;
                            }
                        }
                    }
                }
                let rfun = |x: usize, y: usize, z: usize| -> f64 {
                    let mut acc = 0.0;
                    for q in 0..nat {
                        acc += p[(x * nat + q) * n + z] * g[q][y];
                    }
                    acc
                };
                for a in 0..n {
                    for b in a..n {
                        for c in b..n {
                            let v = rfun(a, b, c) + rfun(b, a, c) + rfun(c, a, b);
                            if v != 0.0 {
                                packed[third_index(n, a, b, c)] += v;
                            }
                        }
                    }
                }
            }
            Sink::Modes {
                ndim,
                vectors,
                matrices,
            } => {
                let n = *ndim;
                for (vector, matrix) in vectors.iter().zip(matrices.iter_mut()) {
                    let gv: Vec<f64> = g
                        .iter()
                        .map(|row| row.iter().zip(vector.iter()).map(|(x, y)| x * y).sum())
                        .collect();
                    // a[x][q] = sum_r s[x][q][r] gv[r]
                    let mut a_xq = vec![0.0_f64; n * nat];
                    // sv[q][r] = sum_z s[z][q][r] v_z
                    let mut sv = vec![0.0_f64; nat * nat];
                    for x in 0..n {
                        for q in 0..nat {
                            let base = (x * nat + q) * nat;
                            let mut acc = 0.0;
                            for r in 0..nat {
                                let w = s[base + r];
                                acc += w * gv[r];
                                sv[q * nat + r] += w * vector[x];
                            }
                            a_xq[x * nat + q] = acc;
                        }
                    }
                    for x in 0..n {
                        for y in 0..n {
                            let mut acc = 0.0;
                            for q in 0..nat {
                                acc += a_xq[x * nat + q] * g[q][y];
                                acc += a_xq[y * nat + q] * g[q][x];
                            }
                            for q in 0..nat {
                                let gqx = g[q][x];
                                if gqx == 0.0 {
                                    continue;
                                }
                                for r in 0..nat {
                                    acc += sv[q * nat + r] * gqx * g[r][y];
                                }
                            }
                            matrix[x * n + y] += acc;
                        }
                    }
                }
            }
        }
    }

    /// Three CN-derived indices: `k[p * nat * nat + q * nat + r]` fully
    /// symmetric, emitted as `sum_pqr k[p][q][r] g[p][a] g[q][b] g[r][c]`.
    fn add_cn3(&mut self, k: &[f64], g: &[Vec<f64>]) {
        let nat = g.len();
        if nat == 0 || k.iter().all(|v| v.abs() <= TINY) {
            return;
        }
        match self {
            Sink::Full { ndim, packed } => {
                let n = *ndim;
                // a[p][q][c] = sum_r k[p][q][r] g[r][c]
                let mut a_pqc = vec![0.0_f64; nat * nat * n];
                for p in 0..nat {
                    for q in 0..nat {
                        let base = (p * nat + q) * nat;
                        let dst = (p * nat + q) * n;
                        for r in 0..nat {
                            let w = k[base + r];
                            if w == 0.0 {
                                continue;
                            }
                            for (c, &gc) in g[r].iter().enumerate() {
                                a_pqc[dst + c] += w * gc;
                            }
                        }
                    }
                }
                // b[p][b][c] = sum_q a[p][q][c] g[q][b]
                let mut b_pbc = vec![0.0_f64; nat * n * n];
                for p in 0..nat {
                    for q in 0..nat {
                        let src = (p * nat + q) * n;
                        for b in 0..n {
                            let gqb = g[q][b];
                            if gqb == 0.0 {
                                continue;
                            }
                            let dst = (p * n + b) * n;
                            for c in 0..n {
                                b_pbc[dst + c] += a_pqc[src + c] * gqb;
                            }
                        }
                    }
                }
                for a in 0..n {
                    for b in a..n {
                        for c in b..n {
                            let mut v = 0.0;
                            for p in 0..nat {
                                v += b_pbc[(p * n + b) * n + c] * g[p][a];
                            }
                            if v != 0.0 {
                                packed[third_index(n, a, b, c)] += v;
                            }
                        }
                    }
                }
            }
            Sink::Modes {
                ndim,
                vectors,
                matrices,
            } => {
                let n = *ndim;
                for (vector, matrix) in vectors.iter().zip(matrices.iter_mut()) {
                    let gv: Vec<f64> = g
                        .iter()
                        .map(|row| row.iter().zip(vector.iter()).map(|(x, y)| x * y).sum())
                        .collect();
                    let mut k2 = vec![0.0_f64; nat * nat];
                    for p in 0..nat {
                        for q in 0..nat {
                            let base = (p * nat + q) * nat;
                            let mut acc = 0.0;
                            for r in 0..nat {
                                acc += k[base + r] * gv[r];
                            }
                            k2[p * nat + q] = acc;
                        }
                    }
                    for p in 0..nat {
                        for q in 0..nat {
                            let w = k2[p * nat + q];
                            if w == 0.0 {
                                continue;
                            }
                            for x in 0..n {
                                let gpx = w * g[p][x];
                                if gpx == 0.0 {
                                    continue;
                                }
                                for y in 0..n {
                                    matrix[x * n + y] += gpx * g[q][y];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn finish(self) -> (Option<Vec<f64>>, Vec<Matrix>) {
        match self {
            Sink::Full { packed, .. } => (Some(packed), Vec::new()),
            Sink::Modes { ndim, matrices, .. } => (
                None,
                matrices
                    .into_iter()
                    .map(|m| {
                        Matrix::from_vec(ndim, ndim, m)
                            .expect("mode contraction matrix dimensions are consistent")
                    })
                    .collect(),
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// **EXPERIMENTAL** driver behind
/// [`super::compute_classical_third_derivatives_with_options`].
pub(super) fn assemble_classical_third_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalThirdDerivativeOptions,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    // Before the sink, so the molecular-only rejection is identical for the
    // dense, block and vec forms instead of being masked by a size cap.
    reject_periodic(system)?;
    let ndim = 3 * system.atoms.len();
    let mut sink = Sink::new(ndim, request)?;
    let (repulsion_energy, d4_energy) =
        add_classical_terms(system, model, charges, options, &mut sink)?;
    Ok(ThirdDerivativeResult::from_sink(
        ndim,
        request,
        sink,
        repulsion_energy,
        d4_energy,
        0.0,
    ))
}

/// Rejects periodic input. `pub(super)` so every third-derivative entry point
/// applies the same molecular-only guard before touching a sink.
pub(super) fn reject_periodic(system: &PeriodicSystem) -> Result<()> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "analytic third derivatives are molecular only by design (periodic third \
             derivatives are out of scope); a system with a lattice was supplied"
                .to_string(),
        ));
    }
    Ok(())
}

/// Accumulate the classical terms into an EXISTING sink and return
/// `(repulsion_energy, d4_energy)`. Shared with the combined
/// classical + electronic driver in [`super::compute_third_derivatives`].
pub(super) fn add_classical_terms(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalThirdDerivativeOptions,
    sink: &mut Sink,
) -> Result<(f64, f64)> {
    let _profile = crate::profile::scope("third_derivatives.classical.total");
    reject_periodic(system)?;
    let nat = system.atoms.len();
    let mut repulsion_energy = 0.0;
    let mut d4_energy = 0.0;

    if options.include_repulsion {
        let _profile = crate::profile::scope("third_derivatives.classical.repulsion");
        repulsion_energy = add_repulsion_third(system, model, sink)?;
    }

    if options.include_d4 && options.d4.enabled && nat > 0 {
        let charges = charges.ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "D4 third derivatives need the frozen atomic charges".to_string(),
            )
        })?;
        if charges.len() != nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} D4 charges for {nat} atoms",
                charges.len()
            )));
        }
        let _profile = crate::profile::scope("third_derivatives.classical.d4");
        d4_energy = add_d4_third(system, model, charges, options.d4, sink)?;
    }

    Ok((repulsion_energy, d4_energy))
}

// ---------------------------------------------------------------------------
// Repulsion
// ---------------------------------------------------------------------------

/// `zeff * exp(-alpha r^kexp) / r`, the kernel differentiated in closed form by
/// `hessian::classical::repulsion_pair_derivatives` (`value`, `d1`, `d2`).
fn repulsion_kernel<const N: usize>(
    r: &Local3<N>,
    alpha: f64,
    zeff: f64,
    kexp: f64,
) -> Local3<N> {
    r.powf(kexp).scale(-alpha).exp().scale(zeff).div(r)
}

fn add_repulsion_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    sink: &mut Sink,
) -> Result<f64> {
    let mut energy = 0.0;
    let kexp = model.params.required_global("kexp")?;
    let kexp_light = model
        .params
        .required_global("kexplight")
        .unwrap_or(kexp);
    for_each_unique_short_range_pair(system, model.cutoffs.repulsion, |pair| {
        if pair.i == pair.j {
            return Ok(());
        }
        if pair.r <= DIST_EPS {
            return Err(Gfn2Error::InvalidInput(
                "repulsion third derivative requested for coincident atoms".to_string(),
            ));
        }
        let za = system.atoms[pair.i].z;
        let zb = system.atoms[pair.j].z;
        let a = model.params.element_for_atom(pair.i, za)?;
        let b = model.params.element_for_atom(pair.j, zb)?;
        let alpha = (a.repa * b.repa).sqrt();
        let zeff = a.repb * b.repb;
        let k = if za <= 2 && zb <= 2 { kexp_light } else { kexp };
        let r = distance_local3::<6>(
            system.atoms[pair.i].position,
            system.atoms[pair.j].position,
            0,
            3,
        );
        let local = repulsion_kernel(&r, alpha, zeff, k);
        energy += local.value;
        let slots = atom_pair_slots(pair.i, pair.j);
        add_local_third(sink, &local, &slots);
        Ok(())
    })?;
    Ok(energy)
}

// ---------------------------------------------------------------------------
// D4: coordination numbers to third order
// ---------------------------------------------------------------------------

/// Per-pair `Local3<6>` block of the DFT-D4 covalent counting function; the two
/// atoms of the pair receive an identical contribution.
struct CnPairBlock {
    i: usize,
    j: usize,
    local: Local3<6>,
}

/// Dense CN gradients / Hessians plus the sparse third-derivative blocks.
// pub(super): the D4 charge-response third derivatives
// (`response3::add_response_third` with `include_d4`) consume the SAME dense
// covCN chains this block builds, so the counting function, EN factor,
// cutoff switch and accumulation conventions can never drift apart.
pub(super) struct CnThirdData {
    pub(super) values: Vec<f64>,
    /// `grad[atom][coord]`
    pub(super) grad: Vec<Vec<f64>>,
    /// `hess[atom][row * ndim + col]`
    pub(super) hess: Vec<Vec<f64>>,
    /// Sparse per-pair jets, consumed by `finalize_d4` for
    /// `sum_p f_p d^3 CN_p / dR^3`. (This carried an `#[allow(dead_code)]`
    /// that was simply stale: the field is read in production, so the
    /// attribute suppressed nothing and only made the field look abandoned.)
    blocks: Vec<CnPairBlock>,
}

/// `ef * 0.5 (1 + erf(-kcn (r - rc) / rc^norm_exp))`, one order above
/// `hessian::d4::d4_covcn_count_jet`.
fn d4_covcn_count_local3<const N: usize>(r: &Local3<N>, rc: f64, en_factor: f64) -> Local3<N> {
    let rcn = rc.powf(D4_COVCN_NORM_EXP);
    r.add_const(-rc)
        .scale(-D4_COVCN_KCN / rcn)
        .erf()
        .add_const(1.0)
        .scale(0.5 * en_factor)
}

/// Septic C3 switch of [`SmoothCutoff`] carried to third order; `base_r`
/// selects the branch exactly as `hessian::d4::smooth_switch_local` does.
// pub(super): shared with the D4 charge-response third derivatives.
pub(super) fn smooth_switch_local3<const N: usize>(
    sw: SmoothCutoff,
    base_r: f64,
    r: &Local3<N>,
) -> Local3<N> {
    if base_r >= sw.cutoff {
        return Local3::constant(0.0);
    }
    if sw.width <= 0.0 || base_r <= sw.cutoff - sw.width {
        return Local3::constant(1.0);
    }
    let t = r.add_const(-(sw.cutoff - sw.width)).scale(1.0 / sw.width);
    let t2 = t.mul(&t);
    let t3 = t2.mul(&t);
    let t4 = t2.mul(&t2);
    let t5 = t4.mul(&t);
    let t6 = t3.mul(&t3);
    let t7 = t6.mul(&t);
    Local3::constant(1.0)
        .sub(&t4.scale(35.0))
        .add(&t5.scale(84.0))
        .sub(&t6.scale(70.0))
        .add(&t7.scale(20.0))
}

/// DFT-D4 covalent CN with first, second and third Cartesian derivatives.
/// Mirrors `hessian::d4::d4_coordination_jets` pair for pair.
// pub(super): shared with the D4 charge-response third derivatives.
pub(super) fn d4_coordination_third(system: &PeriodicSystem, d4: D4Options) -> Result<CnThirdData> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cutoff = d4.cn_cutoff;
    let smooth_width = d4.cn_smoothing.max(0.0);
    let effective_cutoff = if cutoff <= 0.0 || !cutoff.is_finite() {
        cutoff
    } else {
        cutoff.max(1.0)
    };
    let no_cutoff_molecule = effective_cutoff <= 0.0 || !effective_cutoff.is_finite();
    let sw = if no_cutoff_molecule || smooth_width <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(effective_cutoff, smooth_width)?)
    };
    let radii = system
        .atoms
        .iter()
        .map(|atom| covalent_radius_d3_bohr(atom.z))
        .collect::<Result<Vec<_>>>()?;
    let en = system
        .atoms
        .iter()
        .map(|atom| pauling_en(atom.z))
        .collect::<Result<Vec<_>>>()?;
    let mut out = CnThirdData {
        values: vec![0.0; nat],
        grad: vec![vec![0.0; ndim]; nat],
        hess: vec![vec![0.0; ndim * ndim]; nat],
        blocks: Vec::new(),
    };
    for pair in unique_short_range_pairs(system, effective_cutoff)? {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS || pair.i == pair.j {
            continue;
        }
        let ef = d4_covcn_en_factor(en[pair.i], en[pair.j]);
        let r = distance_local3::<6>(
            system.atoms[pair.i].position,
            system.atoms[pair.j].position,
            0,
            3,
        );
        let raw = d4_covcn_count_local3(&r, rc, ef);
        let local = if let Some(s) = sw {
            let switch = smooth_switch_local3(s, pair.r, &r);
            if switch.value <= 0.0 {
                continue;
            }
            switch.mul(&raw)
        } else {
            raw
        };
        let slots = atom_pair_slots(pair.i, pair.j);
        for &atom in &[pair.i, pair.j] {
            out.values[atom] += local.value;
            let grad = &mut out.grad[atom];
            for (a, &ga) in slots.iter().enumerate() {
                grad[ga] += local.grad[a];
            }
            let hess = &mut out.hess[atom];
            for (a, &ga) in slots.iter().enumerate() {
                for (b, &gb) in slots.iter().enumerate() {
                    hess[ga * ndim + gb] += local.hess[a][b];
                }
            }
        }
        out.blocks.push(CnPairBlock {
            i: pair.i,
            j: pair.j,
            local,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// D4: chain-rule accumulators
// ---------------------------------------------------------------------------

/// Coefficient tensors of the mixed distance/CN chain terms; see the module
/// documentation for what each one contracts against.
struct D4Accumulators {
    nat: usize,
    ndim: usize,
    /// `sum_terms f_p` for a CN internal coordinate `p`.
    w_cn: Vec<f64>,
    /// `[atom * ndim + coord]`, multiplies the dense CN Hessian of `atom`.
    hw: Vec<f64>,
    /// `[p * nat + q]`, folded into `hw` at the end.
    vcc: Vec<f64>,
    /// `[atom * ndim * ndim + a * ndim + b]`, multiplies the CN gradient.
    g2: Vec<f64>,
    /// `[coord * nat * nat + q * nat + r]`.
    s_dcc: Vec<f64>,
    /// `[(p * nat + q) * nat + r]`.
    k_ccc: Vec<f64>,
}

impl D4Accumulators {
    fn new(nat: usize, ndim: usize) -> Result<Self> {
        let g2_len = nat
            .checked_mul(ndim)
            .and_then(|v| v.checked_mul(ndim))
            .ok_or_else(|| {
                Gfn2Error::InvalidInput("D4 third-derivative buffer overflow".to_string())
            })?;
        if g2_len > MAX_CHAIN_BUFFER {
            return Err(Gfn2Error::InvalidInput(format!(
                "D4 third-derivative chain buffer needs {g2_len} doubles \
                 (nat = {nat}); the experimental assembly caps it at {MAX_CHAIN_BUFFER}"
            )));
        }
        Ok(Self {
            nat,
            ndim,
            w_cn: vec![0.0; nat],
            hw: vec![0.0; nat * ndim],
            vcc: vec![0.0; nat * nat],
            g2: vec![0.0; g2_len],
            s_dcc: vec![0.0; ndim * nat * nat],
            k_ccc: vec![0.0; nat * nat * nat],
        })
    }
}

/// Accumulate one term `E = f(u_1, .., u_M)`.
///
/// * `slots` - global Cartesian index of each of the `L` local slots.
/// * `cart` - the same kernel evaluated with the distances seeded on the local
///   Cartesian slots and every CN frozen: the "0 CN" part of all three chain
///   sums at once.
/// * `dist` - the `nd` distance internal coordinates as `Local3<L>`.
/// * `internal` - the kernel in internal coordinates; `hess`/`third` supply
///   `f_pq` / `f_pqr`.
/// * `cn_atoms` - the atoms owning internal coordinates `nd .. M`.
fn accumulate_term<const L: usize, const M: usize>(
    ws: &mut D4Accumulators,
    sink: &mut Sink,
    slots: &[usize; L],
    cart: &Local3<L>,
    dist: &[&Local3<L>],
    internal: &Local3<M>,
    cn_atoms: &[usize],
) {
    let nd = dist.len();
    let nat = ws.nat;
    let ndim = ws.ndim;

    // (0 CN) every sum restricted to the distance coordinates.
    for a in 0..L {
        for b in a..L {
            for c in b..L {
                let v = cart.third[a][b][c];
                if v != 0.0 {
                    sink.add_sym(slots[a], slots[b], slots[c], v);
                }
            }
        }
    }

    // f_p for a CN p: weight of the sparse d^3 CN / dR^3 blocks.
    for (idx, &atom) in cn_atoms.iter().enumerate() {
        ws.w_cn[atom] += internal.grad[nd + idx];
    }

    // Exactly one CN, appearing in a gradient slot.
    for (qi, &atom) in cn_atoms.iter().enumerate() {
        let q = nd + qi;
        let base = atom * ndim * ndim;
        for a in 0..L {
            for b in 0..L {
                let mut acc = 0.0;
                for (p, dp) in dist.iter().enumerate() {
                    let c2 = internal.hess[p][q];
                    if c2 != 0.0 {
                        acc += c2 * dp.hess[a][b];
                    }
                    for (p2, dp2) in dist.iter().enumerate() {
                        let c3 = internal.third[p][p2][q];
                        if c3 != 0.0 {
                            acc += c3 * dp.grad[a] * dp2.grad[b];
                        }
                    }
                }
                if acc != 0.0 {
                    ws.g2[base + slots[a] * ndim + slots[b]] += acc;
                }
            }
        }
    }

    // A CN in the second-derivative slot of the middle sum.
    for (pi, &atom) in cn_atoms.iter().enumerate() {
        let p = nd + pi;
        for (qd, dq) in dist.iter().enumerate() {
            let c2 = internal.hess[p][qd];
            if c2 == 0.0 {
                continue;
            }
            for a in 0..L {
                let g = dq.grad[a];
                if g != 0.0 {
                    ws.hw[atom * ndim + slots[a]] += c2 * g;
                }
            }
        }
        for (qi, &atom_q) in cn_atoms.iter().enumerate() {
            let c2 = internal.hess[p][nd + qi];
            if c2 != 0.0 {
                ws.vcc[atom * nat + atom_q] += c2;
            }
        }
    }

    // Exactly two CN in the third sum.
    for (qi, &aq) in cn_atoms.iter().enumerate() {
        for (ri, &ar) in cn_atoms.iter().enumerate() {
            for (p, dp) in dist.iter().enumerate() {
                let c3 = internal.third[p][nd + qi][nd + ri];
                if c3 == 0.0 {
                    continue;
                }
                for a in 0..L {
                    let g = dp.grad[a];
                    if g != 0.0 {
                        ws.s_dcc[(slots[a] * nat + aq) * nat + ar] += c3 * g;
                    }
                }
            }
        }
    }

    // Three CN in the third sum.
    for (pi, &ap) in cn_atoms.iter().enumerate() {
        for (qi, &aq) in cn_atoms.iter().enumerate() {
            for (ri, &ar) in cn_atoms.iter().enumerate() {
                let c3 = internal.third[nd + pi][nd + qi][nd + ri];
                if c3 != 0.0 {
                    ws.k_ccc[(ap * nat + aq) * nat + ar] += c3;
                }
            }
        }
    }
}

fn finalize_d4(ws: &D4Accumulators, cn: &CnThirdData, sink: &mut Sink) {
    let nat = ws.nat;
    let ndim = ws.ndim;

    // sum_p f_p d^3 CN_p / dR^3, from the sparse per-pair blocks.
    for block in &cn.blocks {
        let weight = ws.w_cn[block.i] + ws.w_cn[block.j];
        if weight.abs() <= TINY {
            continue;
        }
        let slots = atom_pair_slots(block.i, block.j);
        for a in 0..6 {
            for b in a..6 {
                for c in b..6 {
                    let v = weight * block.local.third[a][b][c];
                    if v != 0.0 {
                        sink.add_sym(slots[a], slots[b], slots[c], v);
                    }
                }
            }
        }
    }

    // CN-Hessian slot: fold the CN/CN coefficients into the same vector the
    // CN/distance coefficients already populated.
    let mut hw = ws.hw.clone();
    for p in 0..nat {
        for q in 0..nat {
            let s = ws.vcc[p * nat + q];
            if s.abs() <= TINY {
                continue;
            }
            let (dst, src) = (p * ndim, &cn.grad[q]);
            for (c, &gc) in src.iter().enumerate() {
                hw[dst + c] += s * gc;
            }
        }
    }
    for p in 0..nat {
        let row = &hw[p * ndim..(p + 1) * ndim];
        if row.iter().all(|v| v.abs() <= TINY) {
            continue;
        }
        sink.add_vec_mat_sym(row, &cn.hess[p]);
    }

    for p in 0..nat {
        let block = &ws.g2[p * ndim * ndim..(p + 1) * ndim * ndim];
        if block.iter().all(|v| v.abs() <= TINY) {
            continue;
        }
        sink.add_vec_mat_sym(&cn.grad[p], block);
    }

    sink.add_dist_cn2(&ws.s_dcc, &cn.grad);
    sink.add_cn3(&ws.k_ccc, &cn.grad);
}

// ---------------------------------------------------------------------------
// D4 kernels
// ---------------------------------------------------------------------------

/// Third-order truncated Taylor polynomial of a tabulated bivariate function
/// around `(x.value, y.value)`.
///
/// Composing the polynomial out of `Local3` operations (instead of writing the
/// bivariate Faa di Bruno terms by hand) keeps the symmetrized writes of
/// [`Local3::mul`], so the result is bitwise symmetric; the polynomial is exact
/// through the third derivative because everything above it is truncated.
#[allow(clippy::too_many_arguments)]
fn local3_taylor2<const N: usize>(
    x: &Local3<N>,
    y: &Local3<N>,
    v: f64,
    fx: f64,
    fy: f64,
    fxx: f64,
    fxy: f64,
    fyy: f64,
    fxxx: f64,
    fxxy: f64,
    fxyy: f64,
    fyyy: f64,
) -> Local3<N> {
    let du = x.add_const(-x.value);
    let dv = y.add_const(-y.value);
    let du2 = du.mul(&du);
    let dv2 = dv.mul(&dv);
    let duv = du.mul(&dv);
    Local3::constant(v)
        .add(&du.scale(fx))
        .add(&dv.scale(fy))
        .add(&du2.scale(0.5 * fxx))
        .add(&duv.scale(fxy))
        .add(&dv2.scale(0.5 * fyy))
        .add(&du2.mul(&du).scale(fxxx / 6.0))
        .add(&du2.mul(&dv).scale(fxxy / 2.0))
        .add(&du.mul(&dv2).scale(fxyy / 2.0))
        .add(&dv2.mul(&dv).scale(fyyy / 6.0))
}

/// C6 as a function of the two coordination numbers; the third-order analogue
/// of `hessian::d4::d4_c6_local_from_derivatives` (`Local2::lift2`).
fn d4_c6_local3<const N: usize>(
    cni: &Local3<N>,
    cnj: &Local3<N>,
    d: &D4C6CnThirdDerivatives,
) -> Local3<N> {
    local3_taylor2(
        cni,
        cnj,
        d.c6,
        d.dc6_dcni,
        d.dc6_dcnj,
        d.d2c6_dcni2,
        d.d2c6_dcni_dcnj,
        d.d2c6_dcnj2,
        d.d3c6_dcni3,
        d.d3c6_dcni2_dcnj,
        d.d3c6_dcni_dcnj2,
        d.d3c6_dcnj3,
    )
}

/// Becke-Johnson damped two-body D4 pair energy.
///
/// One order above `hessian::d4::d4_pair_local_energy_derivatives`; the
/// expression tree below is the same sequence of operations.
// pub(super): the D4 charge-response third derivatives evaluate the SAME
// expression tree with a unit C6 to obtain the bare radial factor.
#[allow(clippy::too_many_arguments)]
pub(super) fn d4_pair_kernel<const N: usize>(
    r: &Local3<N>,
    cni: &Local3<N>,
    cnj: &Local3<N>,
    c6_deriv: &D4C6CnThirdDerivatives,
    s8: f64,
    r0: f64,
    c8_scale: f64,
    switch: Option<&Local3<N>>,
) -> Local3<N> {
    let c6 = d4_c6_local3(cni, cnj, c6_deriv);
    let r2 = r.mul(r);
    let r4 = r2.mul(&r2);
    let r6 = r4.mul(&r2);
    let r8 = r4.mul(&r4);
    let denom6 = r6.add_const(r0.powi(6));
    let denom8 = r8.add_const(r0.powi(8));
    let factor = denom6
        .recip()
        .scale(-1.0)
        .add(&denom8.recip().scale(-s8 * c8_scale));
    let contrib = c6.mul(&factor);
    match switch {
        Some(sw) => sw.mul(&contrib),
        None => contrib,
    }
}

/// Axilrod-Teller-Muto geometry factor; one order above
/// `hessian::d4::d4_atm_distance_factor_derivatives`.
///
/// This is the whole geometric factor `W` of the three-body energy
/// `E = W C9`, so the ATM CHARGE-RESPONSE third derivatives
/// (`response3::add_d4_atm_charge_response`) evaluate the SAME expression tree
/// to get `W`, its gradient and its Hessian; hence `pub(super)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn d4_atm_distance_factor<const N: usize>(
    s9: f64,
    alp3: f64,
    r0ij: f64,
    r0ik: f64,
    r0jk: f64,
    rij: &Local3<N>,
    rik: &Local3<N>,
    rjk: &Local3<N>,
    smooth: Option<&Local3<N>>,
) -> Local3<N> {
    let r1 = rij.mul(rik).mul(rjk);
    let x = rij.mul(rij);
    let y = rik.mul(rik);
    let z = rjk.mul(rjk);
    let a = x.add(&z).sub(&y);
    let b = x.sub(&z).add(&y);
    let c = x.scale(-1.0).add(&z).add(&y);
    let p = a.mul(&b).mul(&c);
    let inv_r1 = r1.recip();
    let inv_r3 = inv_r1.powf(3.0);
    let inv_r5 = inv_r1.powf(5.0);
    let angular = p.mul(&inv_r5).scale(0.375).add(&inv_r3);
    let damp_pow = Local3::<N>::constant(r0ij * r0ik * r0jk)
        .mul(&inv_r1)
        .powf(alp3);
    let fdmp = damp_pow.scale(6.0).add_const(1.0).recip();
    let contrib = angular.mul(&fdmp).scale(s9 / 3.0);
    match smooth {
        Some(sm) => contrib.mul(sm),
        None => contrib,
    }
}

/// `sqrt(C6_ij C6_ik C6_jk)`; one order above
/// `hessian::d4::d4_atm_c6_root_derivatives`.
fn d4_atm_c6_root<const N: usize>(
    cni: &Local3<N>,
    cnj: &Local3<N>,
    cnk: &Local3<N>,
    dij: &D4C6CnThirdDerivatives,
    dik: &D4C6CnThirdDerivatives,
    djk: &D4C6CnThirdDerivatives,
) -> Local3<N> {
    let c6ij = d4_c6_local3(cni, cnj, dij);
    let c6ik = d4_c6_local3(cni, cnk, dik);
    let c6jk = d4_c6_local3(cnj, cnk, djk);
    c6ij.mul(&c6ik).mul(&c6jk).sqrt()
}

// ---------------------------------------------------------------------------
// D4 assembly
// ---------------------------------------------------------------------------

fn add_d4_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    d4: D4Options,
    sink: &mut Sink,
) -> Result<f64> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cn = d4_coordination_third(system, d4)?;
    let mut ws = D4Accumulators::new(nat, ndim)?;
    let mut energy = 0.0;

    // Pair C6 reference derivatives at the frozen charges and the current CN.
    let mut c6_cache = Vec::with_capacity(nat * nat);
    for i in 0..nat {
        for j in 0..nat {
            c6_cache.push(d4_reference::d4_c6_with_cn_derivatives3(
                system.atoms[i].z,
                system.atoms[j].z,
                charges[i],
                charges[j],
                cn.values[i],
                cn.values[j],
            )?);
        }
    }

    energy += add_d4_pair_third(system, model, d4, &cn, &c6_cache, &mut ws, sink)?;
    if d4.atm_enabled {
        energy += add_d4_atm_third(system, model, d4, &cn, &c6_cache, &mut ws, sink)?;
    }
    finalize_d4(&ws, &cn, sink);
    Ok(energy)
}

fn add_d4_pair_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4: D4Options,
    cn: &CnThirdData,
    c6_cache: &[D4C6CnThirdDerivatives],
    ws: &mut D4Accumulators,
    sink: &mut Sink,
) -> Result<f64> {
    let nat = system.atoms.len();
    let cutoff = d4.cutoff;
    let no_cutoff_molecule = cutoff <= 0.0 || !cutoff.is_finite();
    let smoothing = d4.cutoff_smoothing.max(0.0);
    let sw = if no_cutoff_molecule || smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let s8 = model.params.required_global("s8")?;
    let mut energy = 0.0;
    for pair in unique_short_range_pairs(system, cutoff)? {
        if pair.i == pair.j || pair.r <= DIST_EPS {
            continue;
        }
        let (i, j) = (pair.i, pair.j);
        let r4r2_i = d4_reference::d4_r4r2_atom(system.atoms[i].z)?;
        let r4r2_j = d4_reference::d4_r4r2_atom(system.atoms[j].z)?;
        let r2r4 = (r4r2_i * r4r2_j).sqrt().max(0.5);
        let c8_scale = 3.0 * r2r4 * r2r4;
        let r0 = a1 * c8_scale.sqrt() + a2;
        let c6_deriv = &c6_cache[i * nat + j];

        // Internal coordinates: (r, CN_i, CN_j).
        let r_int = Local3::<3>::var(0, pair.r);
        let cni_int = Local3::<3>::var(1, cn.values[i]);
        let cnj_int = Local3::<3>::var(2, cn.values[j]);
        let switch_int = match sw {
            Some(s) => {
                let value = smooth_switch_local3(s, pair.r, &r_int);
                if value.value <= 0.0 {
                    continue;
                }
                Some(value)
            }
            None => None,
        };
        let internal = d4_pair_kernel(
            &r_int,
            &cni_int,
            &cnj_int,
            c6_deriv,
            s8,
            r0,
            c8_scale,
            switch_int.as_ref(),
        );
        if negligible3(&internal) {
            continue;
        }
        energy += internal.value;

        // Cartesian coordinates of the two atoms, CN frozen.
        let r_cart = distance_local3::<6>(
            system.atoms[i].position,
            system.atoms[j].position,
            0,
            3,
        );
        let switch_cart = sw.map(|s| smooth_switch_local3(s, pair.r, &r_cart));
        let cart = d4_pair_kernel(
            &r_cart,
            &Local3::<6>::constant(cn.values[i]),
            &Local3::<6>::constant(cn.values[j]),
            c6_deriv,
            s8,
            r0,
            c8_scale,
            switch_cart.as_ref(),
        );
        let slots = atom_pair_slots(i, j);
        accumulate_term(ws, sink, &slots, &cart, &[&r_cart], &internal, &[i, j]);
    }
    Ok(energy)
}

fn add_d4_atm_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4: D4Options,
    cn: &CnThirdData,
    c6_cache: &[D4C6CnThirdDerivatives],
    ws: &mut D4Accumulators,
    sink: &mut Sink,
) -> Result<f64> {
    let s9 = model.params.required_global("s9")?;
    if s9.abs() <= 1.0e-16 {
        return Ok(0.0);
    }
    let nat = system.atoms.len();
    let cutoff = d4_atm_hessian_cutoff(d4.atm_cutoff);
    let no_cutoff_molecule = cutoff <= 0.0 || !cutoff.is_finite();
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
    let mut r0_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        let ri = d4_reference::d4_r4r2_atom(system.atoms[i].z)?;
        for j in 0..nat {
            let rj = d4_reference::d4_r4r2_atom(system.atoms[j].z)?;
            r0_pair[i * nat + j] = a1 * (3.0 * ri * rj).sqrt() + a2;
        }
    }
    let mut energy = 0.0;
    for i in 0..nat {
        let mut neigh = Vec::new();
        for n in &all_neigh[i] {
            if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            if sw.map(|s| s.value(n.r)).unwrap_or(1.0) <= 0.0 {
                continue;
            }
            neigh.push(*n);
        }
        for a_idx in 0..neigh.len() {
            let n_j = neigh[a_idx];
            for n_k in neigh.iter().skip(a_idx + 1) {
                if n_j.atom == n_k.atom {
                    continue;
                }
                let vjk = n_k.dr - n_j.dr;
                let r2jk = vjk.norm2();
                if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let rjk = r2jk.sqrt();
                if sw.map(|s| s.value(rjk)).unwrap_or(1.0) <= 0.0 {
                    continue;
                }
                let (j, k) = (n_j.atom, n_k.atom);
                let r0ij = r0_pair[i * nat + j];
                let r0ik = r0_pair[i * nat + k];
                let r0jk = r0_pair[j * nat + k];

                // Internal coordinates: (r_ij, r_ik, r_jk) and (CN_i, CN_j,
                // CN_k). The two groups are evaluated in SEPARATE three-wide
                // jets and multiplied together at the end: the kernel factors
                // as (geometry) x (C6 root), so nothing couples them, and a
                // `Local3<3>` op moves 39 doubles where a `Local3<6>` one
                // moves 258.
                let cni_int = Local3::<3>::var(0, cn.values[i]);
                let cnj_int = Local3::<3>::var(1, cn.values[j]);
                let cnk_int = Local3::<3>::var(2, cn.values[k]);
                let root_int = d4_atm_c6_root(
                    &cni_int,
                    &cnj_int,
                    &cnk_int,
                    &c6_cache[i * nat + j],
                    &c6_cache[i * nat + k],
                    &c6_cache[j * nat + k],
                );
                if root_int.value <= TINY {
                    continue;
                }
                let rij_int = Local3::<3>::var(0, n_j.r);
                let rik_int = Local3::<3>::var(1, n_k.r);
                let rjk_int = Local3::<3>::var(2, rjk);
                let smooth_int = sw.map(|s| {
                    smooth_switch_local3(s, n_j.r, &rij_int)
                        .mul(&smooth_switch_local3(s, n_k.r, &rik_int))
                        .mul(&smooth_switch_local3(s, rjk, &rjk_int))
                });
                let distance_int = d4_atm_distance_factor(
                    s9,
                    alp3,
                    r0ij,
                    r0ik,
                    r0jk,
                    &rij_int,
                    &rik_int,
                    &rjk_int,
                    smooth_int.as_ref(),
                );
                let internal = distance_cn_product(&distance_int, &root_int);
                if negligible3(&internal) {
                    continue;
                }
                energy += internal.value;

                // Cartesian coordinates of the three atoms, CN frozen: the
                // distance block of `internal` composed with the closed-form
                // distance jets, instead of a SECOND evaluation of the kernel
                // in the nine-wide Cartesian space.
                let pi = system.atoms[i].position;
                let pj = system.atoms[j].position;
                let pk = system.atoms[k].position;
                let rij_cart = distance_local3::<9>(pi, pj, 0, 3);
                let rik_cart = distance_local3::<9>(pi, pk, 0, 6);
                let rjk_cart = distance_local3::<9>(pj, pk, 3, 6);
                let cart =
                    compose_distance_third(&internal, &[&rij_cart, &rik_cart, &rjk_cart]);
                let slots = atom_triple_slots(i, j, k);
                accumulate_term(
                    ws,
                    sink,
                    &slots,
                    &cart,
                    &[&rij_cart, &rik_cart, &rjk_cart],
                    &internal,
                    &[i, j, k],
                );
            }
        }
    }
    Ok(energy)
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn atom_pair_slots(i: usize, j: usize) -> [usize; 6] {
    [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
}

fn atom_triple_slots(i: usize, j: usize, k: usize) -> [usize; 9] {
    [
        3 * i,
        3 * i + 1,
        3 * i + 2,
        3 * j,
        3 * j + 1,
        3 * j + 2,
        3 * k,
        3 * k + 1,
        3 * k + 2,
    ]
}

/// `|q - p|` with the two positions seeded at local slots `base_p` and
/// `base_q`, filled from the CLOSED-FORM distance derivatives instead of from
/// an expression tree.
///
/// With `d = q - p`, `r = |d|` and `u = d / r`,
///
/// ```text
/// r_i   = u_i
/// r_ij  = (delta_ij - u_i u_j) / r
/// r_ijk = (3 u_i u_j u_k - delta_ij u_k - delta_ik u_j - delta_jk u_i) / r^2
/// ```
///
/// in `d`; an index on `p` flips the sign, so an n-th derivative carries
/// `(-1)^(number of p indices)`. Only the `6^3` entries of the two atoms are
/// non-zero, so this writes 216 numbers where the expression tree moved
/// eight full `Local3<N>` objects (`N = 9`: 6.5 kB each).
// pub(super): the ATM charge-response third derivatives seed their triple the
// same way, so the two walks cannot drift apart.
pub(super) fn distance_local3<const N: usize>(
    p: Vec3,
    q: Vec3,
    base_p: usize,
    base_q: usize,
) -> Local3<N> {
    let d = q - p;
    let r = d.norm();
    let mut out = Local3::<N>::constant(r);
    let u = (d / r).to_array();
    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    let slots = [base_p, base_p + 1, base_p + 2, base_q, base_q + 1, base_q + 2];
    for a in 0..6 {
        let ia = a % 3;
        let sa = if a < 3 { -1.0 } else { 1.0 };
        out.grad[slots[a]] = sa * u[ia];
        for b in 0..6 {
            let ib = b % 3;
            let sab = sa * if b < 3 { -1.0 } else { 1.0 };
            let dab = if ia == ib { 1.0 } else { 0.0 };
            out.hess[slots[a]][slots[b]] = sab * (dab - u[ia] * u[ib]) * inv_r;
            for c in 0..6 {
                let ic = c % 3;
                let sabc = sab * if c < 3 { -1.0 } else { 1.0 };
                let dac = if ia == ic { 1.0 } else { 0.0 };
                let dbc = if ib == ic { 1.0 } else { 0.0 };
                out.third[slots[a]][slots[b]][slots[c]] = sabc
                    * (3.0 * u[ia] * u[ib] * u[ic]
                        - dab * u[ic]
                        - dac * u[ib]
                        - dbc * u[ia])
                    * inv_r2;
            }
        }
    }
    out
}

/// A scalar with its Cartesian FIRST and SECOND derivatives over `N` slots —
/// [`Local3`] without the third-order block, for the consumers that never need
/// one (the ATM charge response, whose third derivative comes from the
/// charge/covCN side of the product).
pub(super) struct Local2Cart<const N: usize> {
    pub(super) value: f64,
    pub(super) grad: [f64; N],
    pub(super) hess: [[f64; N]; N],
}

/// [`distance_local3`] truncated at second order.
pub(super) fn distance_cart2<const N: usize>(
    p: Vec3,
    q: Vec3,
    base_p: usize,
    base_q: usize,
) -> Local2Cart<N> {
    let d = q - p;
    let r = d.norm();
    let u = (d / r).to_array();
    let inv_r = 1.0 / r;
    let slots = [base_p, base_p + 1, base_p + 2, base_q, base_q + 1, base_q + 2];
    let mut out = Local2Cart {
        value: r,
        grad: [0.0; N],
        hess: [[0.0; N]; N],
    };
    for a in 0..6 {
        let ia = a % 3;
        let sa = if a < 3 { -1.0 } else { 1.0 };
        out.grad[slots[a]] = sa * u[ia];
        for b in 0..6 {
            let ib = b % 3;
            let sab = sa * if b < 3 { -1.0 } else { 1.0 };
            let dab = if ia == ib { 1.0 } else { 0.0 };
            out.hess[slots[a]][slots[b]] = sab * (dab - u[ia] * u[ib]) * inv_r;
        }
    }
    out
}

/// [`compose_distance_third`] truncated at SECOND order:
///
/// ```text
/// F_a  = sum_p F_p r^p_a
/// F_ab = sum_p F_p r^p_ab + sum_pq F_pq r^p_a r^q_b
/// ```
pub(super) fn compose_distance_hess<const N: usize, const M: usize>(
    internal: &Local3<M>,
    dist: &[&Local2Cart<N>],
) -> Local2Cart<N> {
    let nd = dist.len();
    let mut out = Local2Cart {
        value: internal.value,
        grad: [0.0; N],
        hess: [[0.0; N]; N],
    };
    for a in 0..N {
        let mut ga = 0.0;
        for p in 0..nd {
            ga += internal.grad[p] * dist[p].grad[a];
        }
        out.grad[a] = ga;
        for b in 0..N {
            let mut hab = 0.0;
            for p in 0..nd {
                hab += internal.grad[p] * dist[p].hess[a][b];
                for q in 0..nd {
                    hab += internal.hess[p][q] * dist[p].grad[a] * dist[q].grad[b];
                }
            }
            out.hess[a][b] = hab;
        }
    }
    out
}

/// Compose a function of `nd` internal DISTANCES, carried as the first `nd`
/// variables of `internal`, with the Cartesian jets of those distances:
///
/// ```text
/// F_a   = sum_p F_p r^p_a
/// F_ab  = sum_p F_p r^p_ab + sum_pq F_pq r^p_a r^q_b
/// F_abc = sum_p F_p r^p_abc
///       + sum_pq F_pq (r^p_ab r^q_c + r^p_ac r^q_b + r^p_bc r^q_a)
///       + sum_pqr F_pqr r^p_a r^q_b r^r_c
/// ```
///
/// This is the "0 CN" Cartesian block [`accumulate_term`] consumes, and it is
/// mathematically identical to re-evaluating the kernel with Cartesian-seeded
/// jets — but it evaluates the kernel ONCE, in the `nd`-wide internal space,
/// instead of a second time in the `N`-wide Cartesian one.
fn compose_distance_third<const N: usize, const M: usize>(
    internal: &Local3<M>,
    dist: &[&Local3<N>],
) -> Local3<N> {
    let nd = dist.len();
    debug_assert!(
        nd <= MAX_INTERNAL_DISTANCES,
        "the composition's per-(a, b) scratch is sized for at most \
         {MAX_INTERNAL_DISTANCES} internal distances"
    );
    let mut out = Local3::<N>::constant(internal.value);
    // d[p][b] = sum_q F_pq r^q_b — the contraction the two "mixed" Hessian
    // terms both reuse. Fixed-size (no per-triple heap traffic).
    let mut mixed = [[0.0_f64; N]; MAX_INTERNAL_DISTANCES];
    for (p, row) in mixed.iter_mut().enumerate().take(nd) {
        for (b, slot) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for q in 0..nd {
                acc += internal.hess[p][q] * dist[q].grad[b];
            }
            *slot = acc;
        }
    }
    for a in 0..N {
        let mut ga = 0.0;
        for p in 0..nd {
            ga += internal.grad[p] * dist[p].grad[a];
        }
        out.grad[a] = ga;
        for b in 0..N {
            let mut hab = 0.0;
            for p in 0..nd {
                hab += internal.grad[p] * dist[p].hess[a][b] + mixed[p][b] * dist[p].grad[a];
            }
            out.hess[a][b] = hab;
            // e[r] multiplies r^r_c: the third-order term contracted on (a, b)
            // plus the `r^p_ab r^q_c` half of the mixed term.
            let mut e = [0.0_f64; MAX_INTERNAL_DISTANCES];
            for (r, slot) in e.iter_mut().enumerate().take(nd) {
                let mut acc = 0.0;
                for p in 0..nd {
                    acc += internal.hess[p][r] * dist[p].hess[a][b];
                    for q in 0..nd {
                        acc += internal.third[p][q][r] * dist[p].grad[a] * dist[q].grad[b];
                    }
                }
                *slot = acc;
            }
            for c in 0..N {
                let mut t = 0.0;
                for p in 0..nd {
                    t += internal.grad[p] * dist[p].third[a][b][c]
                        + e[p] * dist[p].grad[c]
                        + mixed[p][b] * dist[p].hess[a][c]
                        + mixed[p][a] * dist[p].hess[b][c];
                }
                out.third[a][b][c] = t;
            }
        }
    }
    out
}

/// Assemble the `(distances, coordination numbers)` jet of a product whose
/// two factors depend on DISJOINT variable groups: `d` on the three distances
/// (internal slots 0..3) and `c` on the three coordination numbers (slots
/// 3..6).
///
/// Bit-identical to multiplying two `Local3<6>` objects that carry the same
/// factors — every term the general product rule adds is zero here — at a
/// fraction of the cost, because both factors are evaluated three variables
/// wide instead of six.
fn distance_cn_product(d: &Local3<3>, c: &Local3<3>) -> Local3<6> {
    let mut out = Local3::<6>::constant(d.value * c.value);
    // Index map: 0..3 are the distances (from `d`), 3..6 the CNs (from `c`).
    let pick = |v: usize| -> (bool, usize) { (v < 3, v % 3) };
    for a in 0..6 {
        let (ad, ai) = pick(a);
        out.grad[a] = if ad {
            d.grad[ai] * c.value
        } else {
            d.value * c.grad[ai]
        };
        for b in 0..6 {
            let (bd, bi) = pick(b);
            out.hess[a][b] = match (ad, bd) {
                (true, true) => d.hess[ai][bi] * c.value,
                (false, false) => d.value * c.hess[ai][bi],
                (true, false) => d.grad[ai] * c.grad[bi],
                (false, true) => d.grad[bi] * c.grad[ai],
            };
            for e in 0..6 {
                let (ed, ei) = pick(e);
                out.third[a][b][e] = match (ad, bd, ed) {
                    (true, true, true) => d.third[ai][bi][ei] * c.value,
                    (false, false, false) => d.value * c.third[ai][bi][ei],
                    (true, true, false) => d.hess[ai][bi] * c.grad[ei],
                    (true, false, true) => d.hess[ai][ei] * c.grad[bi],
                    (false, true, true) => d.hess[bi][ei] * c.grad[ai],
                    (true, false, false) => d.grad[ai] * c.hess[bi][ei],
                    (false, true, false) => d.grad[bi] * c.hess[ai][ei],
                    (false, false, true) => d.grad[ei] * c.hess[ai][bi],
                };
            }
        }
    }
    out
}

fn add_local_third<const L: usize>(sink: &mut Sink, local: &Local3<L>, slots: &[usize; L]) {
    for a in 0..L {
        for b in a..L {
            for c in b..L {
                let v = local.third[a][b][c];
                if v != 0.0 {
                    sink.add_sym(slots[a], slots[b], slots[c], v);
                }
            }
        }
    }
}

/// Mirrors the analytic Hessian's "everything under 1e-30" term skip, extended
/// to the third-derivative block.
fn negligible3<const N: usize>(local: &Local3<N>) -> bool {
    local.value.abs() <= TINY
        && local.grad.iter().all(|v| v.abs() <= TINY)
        && local.hess.iter().flatten().all(|v| v.abs() <= TINY)
        && local
            .third
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.abs() <= TINY)
}

/// Contract a packed tensor with `v` on the last index (test/diagnostic helper).
pub fn contract_packed_third(packed: &[f64], ndim: usize, v: &[f64]) -> Matrix {
    let mut out = Matrix::zeros(ndim, ndim);
    for a in 0..ndim {
        for b in 0..ndim {
            let mut acc = 0.0;
            for (c, &vc) in v.iter().enumerate().take(ndim) {
                acc += packed[third_index(ndim, a, b, c)] * vc;
            }
            out[(a, b)] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests;
