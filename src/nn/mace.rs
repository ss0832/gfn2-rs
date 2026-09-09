// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** MACE-type E(3)-equivariant encoder for NN-xTB.
//!
//! Follows the architecture adopted by Xia et al. (Nat. Commun. 17:7302,
//! 2026): edges within `r_cut`, Bessel radial basis with a polynomial cutoff
//! envelope, real spherical harmonics up to `l_max`, Clebsch-Gordan product
//! correlations up to `nu_max`, `T` message-passing layers with per-`L`
//! block-diagonal node updates, and an invariant per-atom readout
//! `z_a = h_a^(T)(L = 0)` (pooled descriptor `z = sum_a z_a`).
//!
//! Documented divergences from the paper's e3nn/PyTorch implementation (the
//! design review already scopes these - exact e3nn numerical parity is NOT
//! claimed; equivariance is what the tests pin):
//! * product-basis (`nu >= 1`) path weights are per-channel vectors, not
//!   per-element tensors;
//! * the element(Z)-dependence of the Eq. 16 update enters through the
//!   initial embedding, and per-layer/per-`L` *diagonal* residual gains
//!   `V_L[z]` alongside a shared dense channel mix `U_L` - a parameter-count
//!   compromise (full per-element `ch x ch` updates would be ~0.5 GB at
//!   256 channels).
//!
//! All learnable tensors live in a [`ParamSet`] with deterministic names, so
//! serialization, optimizers and transfer/distillation tooling can address
//! them without positional assumptions.
//!
//! # References
//!
//! The architecture is not this project's; only the reimplementation is. In
//! the order the pieces above appear:
//!
//! 1. **MACE.** I. Batatia, D. P. Kovacs, G. N. C. Simm, C. Ortner,
//!    G. Csanyi, "MACE: Higher Order Equivariant Message Passing Neural
//!    Networks for Fast and Accurate Force Fields", *Advances in Neural
//!    Information Processing Systems* **35** (NeurIPS 2022),
//!    arXiv:`2206.07697`. The message-passing layer, the product-basis
//!    correlation order `nu`, and the per-`L` node update this module
//!    implements.
//! 2. **The equivariant design space.** I. Batatia, S. Batzner,
//!    D. P. Kovacs, A. Musaelian, G. N. C. Simm, R. Drautz, C. Ortner,
//!    B. Kozinsky, G. Csanyi, "The Design Space of E(3)-Equivariant
//!    Atom-Centred Interatomic Potentials", arXiv:`2205.06643`. The notation
//!    the equation numbers quoted in this file (Eq. 16, and Eq. 20-21 in
//!    [`crate::nn::heads`]) refer to.
//! 3. **Atomic cluster expansion**, the many-body basis the `nu` expansion
//!    comes from. R. Drautz, "Atomic cluster expansion for accurate and
//!    transferable interatomic potentials", *Phys. Rev. B* **99**, 014104
//!    (2019), DOI `10.1103/PhysRevB.99.014104`.
//! 4. **Radial basis and cutoff envelope.** J. Gasteiger, J. Gross,
//!    S. Gunnemann, "Directional Message Passing for Molecular Graphs"
//!    (DimeNet), *ICLR* 2020, arXiv:`2003.03123` - the Bessel basis and the
//!    smooth polynomial envelope reimplemented in [`crate::nn::radial`].
//! 5. **NN-xTB**, the method this encoder feeds: Xia et al.,
//!    *Nat. Commun.* **17**:7302 (2026). Every "the NN-xTB paper" in this
//!    crate is that one.
//!
//! `e3nn` (Geiger and Smidt) is the reference PyTorch implementation of the
//! equivariant algebra; this module does not use it and does not claim
//! numerical parity with it — see the divergences listed above.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::nn::cg::real_cg_triples;
use crate::nn::paramset::ParamSet;
use crate::nn::radial::RadialBasis;
use crate::nn::rng::Pcg32;
use crate::nn::spherical::{
    real_sh_and_grad, real_sh_poly_hessians, real_sh_poly_thirds, sh_len, unit_vector_chain,
    unit_vector_chain_second_tangent, unit_vector_chain_tangent,
};
use crate::nn::tape::{CgTable, NodeId, Tape};
use std::collections::HashMap;
use std::sync::Arc;

/// Runtime-configurable encoder hyperparameters (nothing is hard-coded; the
/// unified NN-xTB model uses `layers = 4, l_max = 3, nu_max = 3,
/// channels = 256, n_radial = 8, r_cut = 5 A in bohr, envelope_p = 6,
/// n_elements = 86`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaceConfig {
    pub layers: usize,
    pub l_max: usize,
    pub nu_max: usize,
    pub channels: usize,
    pub n_radial: usize,
    /// Edge cutoff in bohr.
    pub r_cut: f64,
    pub envelope_p: usize,
    pub n_elements: usize,
}

impl MaceConfig {
    pub fn validate(&self) -> Result<()> {
        if self.layers == 0
            || self.l_max > 3
            || !(1..=3).contains(&self.nu_max)
            || self.channels == 0
            || self.n_radial == 0
            || !(self.r_cut.is_finite() && self.r_cut > 0.0)
            || self.envelope_p < 2
            || self.n_elements == 0
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "invalid MACE config: {self:?}"
            )));
        }
        Ok(())
    }

    /// Small test configuration (fast, exercises every code path).
    pub fn tiny() -> Self {
        Self {
            layers: 2,
            l_max: 2,
            nu_max: 3,
            channels: 6,
            n_radial: 4,
            r_cut: 8.0,
            envelope_p: 6,
            n_elements: 86,
        }
    }
}

/// The four adjoint fields of one feature leaf that the third-order position
/// chain consumes, straight from [`Tape::backward_with_two_tangents`]: the
/// adjoint and its derivatives along two displacement directions and along
/// both.
#[derive(Clone, Copy)]
pub struct LeafAdjoints4<'a> {
    pub g: &'a Matrix,
    pub gu: &'a Matrix,
    pub gv: &'a Matrix,
    pub guv: &'a Matrix,
}

/// Geometry-dependent, parameter-independent featurized graph: directed edges
/// within the cutoff, their radial features and real-SH values, and the
/// closed-form position Jacobians of both (consumed by the exact-force chain
/// in [`MaceEncoder::position_gradient`]).
pub struct EncoderGraph {
    pub n_atoms: usize,
    /// Per-atom element row (z - 1), bounds-checked against `n_elements`.
    pub element_row: Vec<usize>,
    /// Directed edges: messages flow `dst -> src` (receiver first).
    pub edge_src: Vec<usize>,
    pub edge_dst: Vec<usize>,
    /// Radial feature values, `(n_edges, n_radial)`.
    pub radial: Matrix,
    /// `d radial / d r`, `(n_edges, n_radial)`.
    pub radial_dr: Matrix,
    /// Real-SH values of the edge unit vectors, `(n_edges * n_sh, 1)`.
    pub sh: Matrix,
    /// `d Y / d position(dst)` per SH row (negate for `src`).
    pub sh_jacobian: Vec<Vec3>,
    /// Edge unit vectors (dst - src, normalized) and lengths.
    pub edge_unit: Vec<Vec3>,
    pub edge_len: Vec<f64>,
    n_sh: usize,
}

impl EncoderGraph {
    /// Build the featurized neighbor graph. `numbers` are atomic numbers,
    /// `positions` in bohr. All pairs within `r_cut` produce two directed
    /// edges. With `lattice = Some(..)` every periodic image within `r_cut`
    /// becomes its own directed edge (including SELF-images `i == i` at
    /// nonzero offsets, whose edge vector is a constant lattice translation:
    /// they contribute to the descriptor but exactly cancel in the atomic
    /// position chain, as they must). The molecular branch keeps the
    /// historical double-loop enumeration order so existing trained models
    /// evaluate bit-identically.
    pub fn build(
        config: &MaceConfig,
        numbers: &[u8],
        positions: &[Vec3],
        lattice: Option<&crate::lattice::Lattice>,
    ) -> Result<Self> {
        config.validate()?;
        if numbers.len() != positions.len() {
            return Err(Gfn2Error::InvalidInput(
                "encoder graph: numbers/positions length mismatch".to_string(),
            ));
        }
        let n_atoms = numbers.len();
        let mut element_row = Vec::with_capacity(n_atoms);
        for &z in numbers {
            if z == 0 || z as usize > config.n_elements {
                return Err(Gfn2Error::InvalidInput(format!(
                    "encoder graph: element Z = {z} outside embedding range 1..={}",
                    config.n_elements
                )));
            }
            element_row.push(z as usize - 1);
        }
        let basis = RadialBasis::new(config.n_radial, config.r_cut, config.envelope_p)?;
        let n_sh = sh_len(config.l_max);
        let mut edge_src = Vec::new();
        let mut edge_dst = Vec::new();
        let mut radial_rows = Vec::new();
        let mut radial_dr_rows = Vec::new();
        let mut sh_vals = Vec::new();
        let mut sh_jacobian = Vec::new();
        let mut edge_unit = Vec::new();
        let mut edge_len = Vec::new();
        let mut push_edge = |i: usize, j: usize, dv: Vec3, r: f64| {
            let unit = dv * (1.0 / r);
            let (rv, rd) = basis.values_and_derivatives(r);
            let (y, ypoly) = real_sh_and_grad(unit);
            edge_src.push(i);
            edge_dst.push(j);
            radial_rows.extend_from_slice(&rv);
            radial_dr_rows.extend_from_slice(&rd);
            for idx in 0..n_sh {
                sh_vals.push(y[idx]);
                sh_jacobian.push(unit_vector_chain(ypoly[idx], unit, r));
            }
            edge_unit.push(unit);
            edge_len.push(r);
        };
        if let Some(lattice) = lattice {
            let system = crate::system::PeriodicSystem::new(
                numbers
                    .iter()
                    .zip(positions.iter())
                    .map(|(&z, &position)| crate::system::Atom { z, position })
                    .collect(),
                Some(lattice.clone()),
            );
            crate::pairlist::for_each_directed_short_range_pair(
                &system,
                config.r_cut,
                |pair| {
                    if !(pair.r > 1.0e-10) {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "encoder graph: atoms {} and {} (image {:?}) coincide",
                            pair.i, pair.j, pair.offset
                        )));
                    }
                    if pair.r < config.r_cut {
                        push_edge(pair.i, pair.j, pair.dr, pair.r);
                    }
                    Ok(())
                },
            )?;
        } else {
            for i in 0..n_atoms {
                for j in 0..n_atoms {
                    if i == j {
                        continue;
                    }
                    let dv = positions[j] - positions[i];
                    let r = dv.norm();
                    if !(r > 1.0e-10) {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "encoder graph: atoms {i} and {j} coincide"
                        )));
                    }
                    if r >= config.r_cut {
                        continue;
                    }
                    push_edge(i, j, dv, r);
                }
            }
        }
        let n_edges = edge_src.len();
        Ok(Self {
            n_atoms,
            element_row,
            edge_src,
            edge_dst,
            radial: Matrix::from_vec(n_edges, config.n_radial, radial_rows)?,
            radial_dr: Matrix::from_vec(n_edges, config.n_radial, radial_dr_rows)?,
            sh: Matrix::from_vec(n_edges * n_sh, 1, sh_vals)?,
            sh_jacobian,
            edge_unit,
            edge_len,
            n_sh,
        })
    }

    pub fn n_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// Coupling paths `(l1_edge_sh, l2_node_feat, l_out)` for the one-particle
/// (A) basis, deterministically ordered.
fn a_paths(l_max: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for l1 in 0..=l_max {
        for l2 in 0..=l_max {
            for l in l1.abs_diff(l2)..=(l1 + l2).min(l_max) {
                out.push((l1, l2, l));
            }
        }
    }
    out
}

/// Pair-product paths `(la, lb, l12)` with `la <= lb`, deterministically
/// ordered. Used directly for `nu = 2` and as the left factor for `nu = 3`.
fn pair_paths(l_max: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for la in 0..=l_max {
        for lb in la..=l_max {
            for l12 in lb.abs_diff(la)..=(la + lb).min(l_max) {
                out.push((la, lb, l12));
            }
        }
    }
    out
}

/// `nu = 3` completion paths `((la, lb, l12), lc, l_out)`.
fn nu3_paths(l_max: usize) -> Vec<((usize, usize, usize), usize, usize)> {
    let mut out = Vec::new();
    for &(la, lb, l12) in &pair_paths(l_max) {
        for lc in 0..=l_max {
            for l in l12.abs_diff(lc)..=(l12 + lc).min(l_max) {
                out.push(((la, lb, l12), lc, l));
            }
        }
    }
    out
}

/// Build the per-edge coupling table `(Y block l1) x (feat block l2) -> l3`,
/// with compact block-local operand rows (`edge * (2l+1) + m`).
fn edge_coupling_table(n_edges: usize, l1: usize, l2: usize, l3: usize) -> Result<CgTable> {
    let base = real_cg_triples(l1, l2, l3)?;
    let (na, nb, no) = (2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1);
    let mut triples = Vec::with_capacity(base.len() * n_edges);
    for e in 0..n_edges {
        for &(m3, m1, m2, w) in &base {
            triples.push((
                (e * no + m3) as u32,
                (e * na + m1) as u32,
                (e * nb + m2) as u32,
                w,
            ));
        }
    }
    Ok(CgTable {
        out_rows: n_edges * no,
        a_rows: n_edges * na,
        b_rows: n_edges * nb,
        triples,
    })
}

/// Per-atom coupling table for the product (B) basis, block-local rows.
fn atom_coupling_table(n_atoms: usize, l1: usize, l2: usize, l3: usize) -> Result<CgTable> {
    let base = real_cg_triples(l1, l2, l3)?;
    let (na, nb, no) = (2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1);
    let mut triples = Vec::with_capacity(base.len() * n_atoms);
    for a in 0..n_atoms {
        for &(m3, m1, m2, w) in &base {
            triples.push((
                (a * no + m3) as u32,
                (a * na + m1) as u32,
                (a * nb + m2) as u32,
                w,
            ));
        }
    }
    Ok(CgTable {
        out_rows: n_atoms * no,
        a_rows: n_atoms * na,
        b_rows: n_atoms * nb,
        triples,
    })
}

/// Handles into the tape after [`MaceEncoder::forward`].
pub struct EncodeHandles {
    /// `(n_atoms, channels)` invariant per-atom descriptors.
    pub z_atom: NodeId,
    /// Radial feature leaf `(n_edges, n_radial)`.
    pub radial_leaf: NodeId,
    /// Spherical-harmonic leaf `(n_edges * n_sh, 1)`.
    pub sh_leaf: NodeId,
    /// Parameter leaves, parallel to the `ParamSet` entry order.
    pub param_leaves: Vec<NodeId>,
}

/// The MACE encoder. Owns no parameters - construction enumerates the
/// parameter *schema* into a [`ParamSet`] (see [`MaceEncoder::init_params`])
/// and `forward` binds any compatible set to a fresh tape.
pub struct MaceEncoder {
    pub config: MaceConfig,
}

impl MaceEncoder {
    pub fn new(config: MaceConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Number of invariant descriptor channels per atom.
    pub fn descriptor_dim(&self) -> usize {
        self.config.channels
    }

    /// Enumerate and initialize every learnable tensor. Deterministic given
    /// the RNG state: embedding and mixing weights are `N(0, s)` with
    /// `1/sqrt(fan_in)`-style scales; product-path gains start at small
    /// values so deep correlation orders begin near-linear.
    pub fn init_params(&self, rng: &mut Pcg32) -> Result<ParamSet> {
        let c = &self.config;
        let ch = c.channels;
        let mut p = ParamSet::new();
        p.add_normal("embed", c.n_elements, ch, 1.0, rng)?;
        let radial_scale = 1.0 / (c.n_radial as f64).sqrt();
        let mix_scale = 1.0 / (ch as f64).sqrt();
        for t in 0..c.layers {
            for &(l1, l2, l) in &a_paths(c.l_max) {
                p.add_normal(
                    format!("t{t}.radial.{l1}{l2}{l}"),
                    c.n_radial,
                    ch,
                    radial_scale,
                    rng,
                )?;
            }
            for l in 0..=c.l_max {
                p.add_normal(format!("t{t}.msg_gain.nu1.{l}"), 1, ch, 1.0, rng)?;
            }
            if c.nu_max >= 2 {
                for &(la, lb, l12) in &pair_paths(c.l_max) {
                    p.add_normal(
                        format!("t{t}.msg_gain.nu2.{la}{lb}{l12}"),
                        1,
                        ch,
                        0.1,
                        rng,
                    )?;
                }
            }
            if c.nu_max >= 3 {
                for &((la, lb, l12), lc, l) in &nu3_paths(c.l_max) {
                    p.add_normal(
                        format!("t{t}.msg_gain.nu3.{la}{lb}{l12}.{lc}{l}"),
                        1,
                        ch,
                        0.01,
                        rng,
                    )?;
                }
            }
            for l in 0..=c.l_max {
                p.add_normal(format!("t{t}.update.U{l}"), ch, ch, mix_scale, rng)?;
                p.add_normal(format!("t{t}.vgain{l}"), c.n_elements, ch, 0.5, rng)?;
            }
        }
        Ok(p)
    }

    /// Row indices of the `l` block inside an `(entities * n_sh)`-row feature
    /// matrix.
    fn block_rows(n_entities: usize, n_sh: usize, l: usize) -> Arc<Vec<usize>> {
        let mut rows = Vec::with_capacity(n_entities * (2 * l + 1));
        for e in 0..n_entities {
            for m in 0..(2 * l + 1) {
                rows.push(e * n_sh + l * l + m);
            }
        }
        Arc::new(rows)
    }

    /// Full forward pass on a fresh tape. `params` must come from
    /// [`MaceEncoder::init_params`] (or a loaded file with the same schema).
    pub fn forward(
        &self,
        tape: &mut Tape,
        graph: &EncoderGraph,
        params: &ParamSet,
    ) -> Result<EncodeHandles> {
        let _scope = crate::profile::scope("nn::encoder_forward");
        let c = &self.config;
        let n_sh = graph.n_sh;
        let n_atoms = graph.n_atoms;
        let n_edges = graph.n_edges();
        let param_leaves = {
            let _s = crate::profile::scope("nn::enc_param_leaves");
            params.leaves(tape)
        };
        let leaf =
            |name: &str| -> Result<NodeId> {
                params.position(name).map(|i| param_leaves[i]).ok_or_else(|| {
                    Gfn2Error::InvalidInput(format!("missing encoder parameter {name:?}"))
                })
            };
        let radial_leaf = tape.leaf(graph.radial.clone());
        let sh_leaf = tape.leaf(graph.sh.clone());

        // Per-atom element gather index and initial features: L=0 block holds
        // the element embedding, all higher blocks are zero.
        let elem_of_atom = Arc::new(graph.element_row.clone());
        let embed_rows = tape.gather(leaf("embed")?, elem_of_atom.clone())?; // (n_atoms, ch)
        let l0_targets: Arc<Vec<usize>> = Arc::new(
            (0..n_atoms).map(|a| a * n_sh).collect(),
        );
        let mut h = tape.segment_sum(embed_rows, l0_targets, n_atoms * n_sh)?;

        // ---- geometry-only index sets and coupling tables -----------------
        // Every gather index, scatter target and Clebsch-Gordan table below
        // depends on the GRAPH and the angular path only, never on the layer,
        // so building them once and sharing the `Arc`s across all `layers`
        // passes removes the repeated `O(n_edges * triples)` table expansion
        // (and the index-vector churn) from the inner loop without changing a
        // single tape operation.
        let a_path_list = a_paths(c.l_max);
        let pair_path_list = pair_paths(c.l_max);
        let nu3_path_list = nu3_paths(c.l_max);
        let atom_block_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| Self::block_rows(n_atoms, n_sh, l))
            .collect();
        let edge_sh_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| Self::block_rows(n_edges, n_sh, l))
            .collect();
        // neighbour (dst) feature rows laid out per edge, per L
        let edge_dst_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| {
                let mut rows = Vec::with_capacity(n_edges * (2 * l + 1));
                for e in 0..n_edges {
                    let base = graph.edge_dst[e] * n_sh + l * l;
                    for m in 0..(2 * l + 1) {
                        rows.push(base + m);
                    }
                }
                Arc::new(rows)
            })
            .collect();
        // per-edge radial weight broadcast index, per L
        let edge_weight_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| {
                let mut rows = Vec::with_capacity(n_edges * (2 * l + 1));
                for e in 0..n_edges {
                    for _ in 0..(2 * l + 1) {
                        rows.push(e);
                    }
                }
                Arc::new(rows)
            })
            .collect();
        // receiver (src) scatter targets, per L
        let edge_src_targets: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| {
                let mut rows = Vec::with_capacity(n_edges * (2 * l + 1));
                for e in 0..n_edges {
                    let base = graph.edge_src[e] * n_sh + l * l;
                    for m in 0..(2 * l + 1) {
                        rows.push(base + m);
                    }
                }
                Arc::new(rows)
            })
            .collect();
        // all-zero gather index for the (1, ch) gain broadcast, per L
        let atom_zero_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| Arc::new(vec![0usize; n_atoms * (2 * l + 1)]))
            .collect();
        // per-atom element rows for the residual gain, per L
        let vgain_rows: Vec<Arc<Vec<usize>>> = (0..=c.l_max)
            .map(|l| {
                let mut idx = Vec::with_capacity(n_atoms * (2 * l + 1));
                for a in 0..n_atoms {
                    for _ in 0..(2 * l + 1) {
                        idx.push(graph.element_row[a]);
                    }
                }
                Arc::new(idx)
            })
            .collect();
        let (edge_tables, atom_tables) = {
            let _s = crate::profile::scope("nn::enc_cg_table");
            let mut edge_tables: HashMap<(usize, usize, usize), Arc<CgTable>> = HashMap::new();
            for &(l1, l2, l) in &a_path_list {
                if let std::collections::hash_map::Entry::Vacant(e) =
                    edge_tables.entry((l1, l2, l))
                {
                    e.insert(Arc::new(edge_coupling_table(n_edges, l1, l2, l)?));
                }
            }
            let mut atom_tables: HashMap<(usize, usize, usize), Arc<CgTable>> = HashMap::new();
            if c.nu_max >= 2 {
                for &(la, lb, l12) in &pair_path_list {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        atom_tables.entry((la, lb, l12))
                    {
                        e.insert(Arc::new(atom_coupling_table(n_atoms, la, lb, l12)?));
                    }
                }
            }
            if c.nu_max >= 3 {
                for &((_, _, l12), lc, l) in &nu3_path_list {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        atom_tables.entry((l12, lc, l))
                    {
                        e.insert(Arc::new(atom_coupling_table(n_atoms, l12, lc, l)?));
                    }
                }
            }
            (edge_tables, atom_tables)
        };
        let missing_table =
            || Gfn2Error::InvalidInput("MACE forward: missing coupling table".to_string());

        for t in 0..c.layers {
            // ---- A basis -------------------------------------------------
            let a_scope = crate::profile::scope("nn::enc_a_basis");
            let mut a_feat: Option<NodeId> = None;
            for &(l1, l2, l) in &a_path_list {
                // rw = radial (n_edges, n_radial) . W (n_radial, ch)
                let w = leaf(&format!("t{t}.radial.{l1}{l2}{l}"))?;
                let rw = tape.matmul(radial_leaf, w)?;
                // Y block, compact (n_edges * (2l1+1), 1)
                let y_block = tape.gather(sh_leaf, edge_sh_rows[l1].clone())?;
                // neighbor features: rows of h for the DST atom's l2 block,
                // laid out per edge: (n_edges * (2l2+1), ch)
                let h_block = tape.gather(h, edge_dst_rows[l2].clone())?;
                let table = edge_tables.get(&(l1, l2, l)).ok_or_else(missing_table)?;
                let coupled = tape.cg_contract(y_block, h_block, table.clone())?;
                // per-edge radial weight broadcast to the (2l+1) block rows
                let rw_rows = tape.gather(rw, edge_weight_rows[l].clone())?;
                let weighted = tape.hadamard(coupled, rw_rows)?;
                // scatter into the atom x n_sh layout at the receiver
                let scattered =
                    tape.segment_sum(weighted, edge_src_targets[l].clone(), n_atoms * n_sh)?;
                a_feat = Some(match a_feat {
                    Some(prev) => tape.add(prev, scattered)?,
                    None => scattered,
                });
            }
            let a_feat = a_feat.ok_or_else(|| {
                Gfn2Error::InvalidInput("MACE forward: no A-basis paths".to_string())
            })?;
            drop(a_scope);
            let msg_scope = crate::profile::scope("nn::enc_messages");

            // ---- messages (nu = 1..nu_max) -------------------------------
            let gain_rows = |tape: &mut Tape, gain: NodeId, l: usize| -> Result<NodeId> {
                // broadcast a (1, ch) gain to the l-block rows of the full
                // layout: gather row 0 repeatedly, scatter into block rows.
                let expanded = tape.gather(gain, atom_zero_rows[l].clone())?;
                tape.segment_sum(expanded, atom_block_rows[l].clone(), n_atoms * n_sh)
            };
            // nu = 1: gated copy of A
            let mut message: Option<NodeId> = None;
            for l in 0..=c.l_max {
                let gain = leaf(&format!("t{t}.msg_gain.nu1.{l}"))?;
                let gmat = gain_rows(tape, gain, l)?;
                let contrib = tape.hadamard(a_feat, gmat)?;
                message = Some(match message {
                    Some(prev) => tape.add(prev, contrib)?,
                    None => contrib,
                });
            }
            // intermediates for nu = 2 (also reused as the left factor of nu = 3)
            let mut pair_nodes: Vec<((usize, usize, usize), NodeId)> = Vec::new();
            if c.nu_max >= 2 {
                for &(la, lb, l12) in &pair_path_list {
                    let a_block = tape.gather(a_feat, atom_block_rows[la].clone())?;
                    let b_block = tape.gather(a_feat, atom_block_rows[lb].clone())?;
                    let table = atom_tables.get(&(la, lb, l12)).ok_or_else(missing_table)?;
                    let coupled = tape.cg_contract(a_block, b_block, table.clone())?;
                    pair_nodes.push(((la, lb, l12), coupled));
                    // message contribution
                    let gain = leaf(&format!("t{t}.msg_gain.nu2.{la}{lb}{l12}"))?;
                    let g_exp = tape.gather(gain, atom_zero_rows[l12].clone())?;
                    let gated = tape.hadamard(coupled, g_exp)?;
                    let scattered = tape.segment_sum(
                        gated,
                        atom_block_rows[l12].clone(),
                        n_atoms * n_sh,
                    )?;
                    message = Some(match message {
                        Some(prev) => tape.add(prev, scattered)?,
                        None => scattered,
                    });
                }
            }
            if c.nu_max >= 3 {
                for &((la, lb, l12), lc, l) in &nu3_path_list {
                    let left = pair_nodes
                        .iter()
                        .find(|(p, _)| *p == (la, lb, l12))
                        .map(|(_, id)| *id)
                        .ok_or_else(|| {
                            Gfn2Error::InvalidInput("missing nu2 intermediate".to_string())
                        })?;
                    let c_block = tape.gather(a_feat, atom_block_rows[lc].clone())?;
                    let table = atom_tables.get(&(l12, lc, l)).ok_or_else(missing_table)?;
                    let coupled = tape.cg_contract(left, c_block, table.clone())?;
                    let gain = leaf(&format!("t{t}.msg_gain.nu3.{la}{lb}{l12}.{lc}{l}"))?;
                    let g_exp = tape.gather(gain, atom_zero_rows[l].clone())?;
                    let gated = tape.hadamard(coupled, g_exp)?;
                    let scattered =
                        tape.segment_sum(gated, atom_block_rows[l].clone(), n_atoms * n_sh)?;
                    message = Some(match message {
                        Some(prev) => tape.add(prev, scattered)?,
                        None => scattered,
                    });
                }
            }
            let message = message.expect("at least nu=1 contributes");
            drop(msg_scope);
            let _update_scope = crate::profile::scope("nn::enc_update");

            // ---- per-L update: h' = scatter(U_L . m_L) + V[z] o h --------
            let mut updated: Option<NodeId> = None;
            for l in 0..=c.l_max {
                let m_block = tape.gather(message, atom_block_rows[l].clone())?;
                let u = leaf(&format!("t{t}.update.U{l}"))?;
                let mixed = tape.matmul(m_block, u)?;
                let scattered =
                    tape.segment_sum(mixed, atom_block_rows[l].clone(), n_atoms * n_sh)?;
                updated = Some(match updated {
                    Some(prev) => tape.add(prev, scattered)?,
                    None => scattered,
                });
            }
            let mut resid_gain: Option<NodeId> = None;
            for l in 0..=c.l_max {
                let v = leaf(&format!("t{t}.vgain{l}"))?;
                let rows = tape.gather(v, vgain_rows[l].clone())?;
                let scattered =
                    tape.segment_sum(rows, atom_block_rows[l].clone(), n_atoms * n_sh)?;
                resid_gain = Some(match resid_gain {
                    Some(prev) => tape.add(prev, scattered)?,
                    None => scattered,
                });
            }
            let resid = tape.hadamard(h, resid_gain.expect("l=0 always present"))?;
            h = tape.add(updated.expect("l=0 always present"), resid)?;
        }

        // Invariant readout: the L = 0 row of each atom.
        let l0_rows: Arc<Vec<usize>> = Arc::new((0..n_atoms).map(|a| a * n_sh).collect());
        let z_atom = tape.gather(h, l0_rows)?;
        Ok(EncodeHandles {
            z_atom,
            radial_leaf,
            sh_leaf,
            param_leaves,
        })
    }

    /// Chain adjoints on the geometric feature leaves down to Cartesian
    /// position gradients: given `d L / d radial` and `d L / d Y` from a
    /// [`Tape::backward`] call, return `d L / d position_a`.
    pub fn position_gradient(
        &self,
        graph: &EncoderGraph,
        radial_grad: &Matrix,
        sh_grad: &Matrix,
    ) -> Result<Vec<Vec3>> {
        let n_edges = graph.n_edges();
        let n_sh = graph.n_sh;
        if radial_grad.rows() != n_edges
            || radial_grad.cols() != self.config.n_radial
            || sh_grad.rows() != n_edges * n_sh
            || sh_grad.cols() != 1
        {
            return Err(Gfn2Error::InvalidInput(
                "position_gradient: adjoint shape mismatch".to_string(),
            ));
        }
        let mut out = vec![Vec3::zero(); graph.n_atoms];
        for e in 0..n_edges {
            let (i, j) = (graph.edge_src[e], graph.edge_dst[e]);
            // radial chain: dL/dr * unit (edge vector j - i)
            let mut dl_dr = 0.0;
            for n in 0..self.config.n_radial {
                dl_dr += radial_grad[(e, n)] * graph.radial_dr[(e, n)];
            }
            let radial_force = graph.edge_unit[e] * dl_dr;
            out[j] += radial_force;
            out[i] -= radial_force;
            // spherical chain: precomputed dY/d(pos_j)
            let mut sh_force = Vec3::zero();
            for idx in 0..n_sh {
                let row = e * n_sh + idx;
                sh_force += graph.sh_jacobian[row] * sh_grad[(row, 0)];
            }
            out[j] += sh_force;
            out[i] -= sh_force;
        }
        Ok(out)
    }

    /// Directional tangents of the geometric feature leaves along a Cartesian
    /// displacement field `direction` (one [`Vec3`] per atom): returns
    /// `(radial_tangent, sh_tangent)` shaped like the leaves. Feed these into
    /// [`Tape::forward_tangent`] to propagate a position perturbation through
    /// the network (the head-output tangent is then one `d p / d R` column).
    pub fn leaf_tangents(
        &self,
        graph: &EncoderGraph,
        direction: &[Vec3],
    ) -> Result<(Matrix, Matrix)> {
        if direction.len() != graph.n_atoms {
            return Err(Gfn2Error::InvalidInput(
                "leaf_tangents: direction length mismatch".to_string(),
            ));
        }
        let n_edges = graph.n_edges();
        let n_sh = graph.n_sh;
        let mut radial_dot = Matrix::zeros(n_edges, self.config.n_radial);
        let mut sh_dot = Matrix::zeros(n_edges * n_sh, 1);
        for e in 0..n_edges {
            let (i, j) = (graph.edge_src[e], graph.edge_dst[e]);
            let d_v = direction[j] - direction[i];
            let r_dot = graph.edge_unit[e].dot(d_v);
            for n in 0..self.config.n_radial {
                radial_dot[(e, n)] = graph.radial_dr[(e, n)] * r_dot;
            }
            for idx in 0..n_sh {
                let row = e * n_sh + idx;
                sh_dot[(row, 0)] = graph.sh_jacobian[row].dot(d_v);
            }
        }
        Ok((radial_dot, sh_dot))
    }

    /// MIXED second tangents of the geometric feature leaves along two
    /// Cartesian displacement fields — the `seeds_uv` argument of
    /// [`Tape::forward_tangent2`].
    ///
    /// The tape sees the radial and spherical-harmonic values as LEAVES, so
    /// their geometric curvature cannot be derived inside it and has to be
    /// supplied here, exactly as [`Self::leaf_tangents`] supplies the
    /// first-order part. Writing `rdot_w = u.d_w` and
    /// `udot_w = (d_w - u rdot_w)/rho`:
    ///
    /// ```text
    /// d^2 R_n / du dv = R''_n rdot_u rdot_v + R'_n rddot_uv
    /// d^2 Y   / du dv = udot_u^T H udot_v + G . uddot_uv
    /// ```
    pub fn leaf_second_tangents(
        &self,
        graph: &EncoderGraph,
        dir_u: &[Vec3],
        dir_v: &[Vec3],
    ) -> Result<(Matrix, Matrix)> {
        if dir_u.len() != graph.n_atoms || dir_v.len() != graph.n_atoms {
            return Err(Gfn2Error::InvalidInput(
                "leaf_second_tangents: direction length mismatch".to_string(),
            ));
        }
        let n_edges = graph.n_edges();
        let n_sh = graph.n_sh;
        let n_radial = self.config.n_radial;
        let basis = RadialBasis::new(n_radial, self.config.r_cut, self.config.envelope_p)?;
        let mut radial_ddot = Matrix::zeros(n_edges, n_radial);
        let mut sh_ddot = Matrix::zeros(n_edges * n_sh, 1);
        for e in 0..n_edges {
            let (i, j) = (graph.edge_src[e], graph.edge_dst[e]);
            let u = graph.edge_unit[e];
            let r = graph.edge_len[e];
            let inv_r = 1.0 / r;
            let (da, db) = (dir_u[j] - dir_u[i], dir_v[j] - dir_v[i]);
            let (ra, rb) = (u.dot(da), u.dot(db));
            let ua = (da - u * ra) * inv_r;
            let ub = (db - u * rb) * inv_r;
            let rab = ua.dot(db);
            let uab = (ua * rb + ub * ra + u * rab) * (-inv_r);
            let (_, _, d2r) = basis.values_and_two_derivatives(r);
            for n in 0..n_radial {
                radial_ddot[(e, n)] = d2r[n] * ra * rb + graph.radial_dr[(e, n)] * rab;
            }
            let (_, ypoly) = real_sh_and_grad(u);
            let yhess = real_sh_poly_hessians(u);
            for idx in 0..n_sh {
                let row = e * n_sh + idx;
                sh_ddot[(row, 0)] = ua.dot(yhess[idx].mul_vec(ub)) + ypoly[idx].dot(uab);
            }
        }
        Ok((radial_ddot, sh_ddot))
    }

    /// Second directional derivative of [`Self::position_gradient`] — the
    /// encoder side of `E^xyz` group (7),
    /// `sum_th G_th d^3 theta_th / dR_a dR_b dR_c`.
    ///
    /// `radial` and `sh` carry the leaf adjoint and its two first and one
    /// mixed derivative, straight from
    /// [`Tape::backward_with_two_tangents`]. The featurization's own second
    /// and third derivatives are added here in closed form, the same division
    /// of labour [`Self::position_gradient_tangent`] uses one order down.
    pub fn position_gradient_second_tangent(
        &self,
        graph: &EncoderGraph,
        dir_u: &[Vec3],
        dir_v: &[Vec3],
        radial: LeafAdjoints4<'_>,
        sh: LeafAdjoints4<'_>,
    ) -> Result<Vec<Vec3>> {
        let n_edges = graph.n_edges();
        let n_sh = graph.n_sh;
        let n_radial = self.config.n_radial;
        if dir_u.len() != graph.n_atoms || dir_v.len() != graph.n_atoms {
            return Err(Gfn2Error::InvalidInput(
                "position_gradient_second_tangent: direction length mismatch".to_string(),
            ));
        }
        for m in [radial.g, radial.gu, radial.gv, radial.guv] {
            if m.rows() != n_edges || m.cols() != n_radial {
                return Err(Gfn2Error::InvalidInput(
                    "position_gradient_second_tangent: radial adjoint shape mismatch".to_string(),
                ));
            }
        }
        for m in [sh.g, sh.gu, sh.gv, sh.guv] {
            if m.rows() != n_edges * n_sh || m.cols() != 1 {
                return Err(Gfn2Error::InvalidInput(
                    "position_gradient_second_tangent: SH adjoint shape mismatch".to_string(),
                ));
            }
        }
        let basis = RadialBasis::new(n_radial, self.config.r_cut, self.config.envelope_p)?;
        let thirds = real_sh_poly_thirds();
        let mut out = vec![Vec3::zero(); graph.n_atoms];
        for e in 0..n_edges {
            let (i, j) = (graph.edge_src[e], graph.edge_dst[e]);
            let u = graph.edge_unit[e];
            let r = graph.edge_len[e];
            let inv_r = 1.0 / r;
            let (da, db) = (dir_u[j] - dir_u[i], dir_v[j] - dir_v[i]);
            let (ra, rb) = (u.dot(da), u.dot(db));
            let ua = (da - u * ra) * inv_r;
            let ub = (db - u * rb) * inv_r;
            let rab = ua.dot(db);
            let uab = (ua * rb + ub * ra + u * rab) * (-inv_r);

            // Radial chain. `s` is the scalar `sum_n gbar_n R'_n`; the force
            // is `u s`, so its second derivative is the full product rule of a
            // vector times a scalar, each factor differentiated twice.
            let (_, _, d2r, d3r) = basis.values_and_three_derivatives(r);
            let (mut s, mut sa, mut sb, mut sab) = (0.0, 0.0, 0.0, 0.0);
            for n in 0..n_radial {
                let dr = graph.radial_dr[(e, n)];
                let (g, gu, gv, guv) = (
                    radial.g[(e, n)],
                    radial.gu[(e, n)],
                    radial.gv[(e, n)],
                    radial.guv[(e, n)],
                );
                s += g * dr;
                sa += gu * dr + g * d2r[n] * ra;
                sb += gv * dr + g * d2r[n] * rb;
                sab += guv * dr
                    + gu * d2r[n] * rb
                    + gv * d2r[n] * ra
                    + g * (d3r[n] * ra * rb + d2r[n] * rab);
            }
            let radial_force = uab * s + ua * sb + ub * sa + u * sab;
            out[j] += radial_force;
            out[i] -= radial_force;

            // Spherical chain, same product rule with `J_row` in place of `u`
            // and the projector's own two derivatives.
            let (_, ypoly) = real_sh_and_grad(u);
            let yhess = real_sh_poly_hessians(u);
            let mut sh_force = Vec3::zero();
            for idx in 0..n_sh {
                let row = e * n_sh + idx;
                let jrow = graph.sh_jacobian[row];
                let ja = unit_vector_chain_tangent(ypoly[idx], &yhess[idx], u, r, da);
                let jb = unit_vector_chain_tangent(ypoly[idx], &yhess[idx], u, r, db);
                let jab = unit_vector_chain_second_tangent(
                    ypoly[idx],
                    &yhess[idx],
                    &thirds[idx],
                    u,
                    r,
                    da,
                    db,
                );
                sh_force += jab * sh.g[(row, 0)]
                    + ja * sh.gv[(row, 0)]
                    + jb * sh.gu[(row, 0)]
                    + jrow * sh.guv[(row, 0)];
            }
            out[j] += sh_force;
            out[i] -= sh_force;
        }
        Ok(out)
    }

    /// Directional derivative of [`Self::position_gradient`] along the
    /// displacement field `direction` - the encoder side of a position
    /// Hessian-vector product. `radial_grad`/`sh_grad` are the leaf adjoints
    /// at the base geometry and `radial_grad_dot`/`sh_grad_dot` their tangents
    /// from [`Tape::backward_with_tangent`] (seeded with the same adjoint
    /// seeds plus the [`Self::leaf_tangents`] value tangents). The result is
    /// `d/d eps [d phi / d R](R + eps * direction)`, which combines the
    /// adjoint tangents with the closed-form curvature of the featurization
    /// (second radial derivatives and spherical-harmonic chain tangents).
    #[allow(clippy::too_many_arguments)]
    pub fn position_gradient_tangent(
        &self,
        graph: &EncoderGraph,
        direction: &[Vec3],
        radial_grad: &Matrix,
        sh_grad: &Matrix,
        radial_grad_dot: &Matrix,
        sh_grad_dot: &Matrix,
    ) -> Result<Vec<Vec3>> {
        let n_edges = graph.n_edges();
        let n_sh = graph.n_sh;
        if direction.len() != graph.n_atoms {
            return Err(Gfn2Error::InvalidInput(
                "position_gradient_tangent: direction length mismatch".to_string(),
            ));
        }
        for m in [radial_grad, radial_grad_dot] {
            if m.rows() != n_edges || m.cols() != self.config.n_radial {
                return Err(Gfn2Error::InvalidInput(
                    "position_gradient_tangent: radial adjoint shape mismatch".to_string(),
                ));
            }
        }
        for m in [sh_grad, sh_grad_dot] {
            if m.rows() != n_edges * n_sh || m.cols() != 1 {
                return Err(Gfn2Error::InvalidInput(
                    "position_gradient_tangent: SH adjoint shape mismatch".to_string(),
                ));
            }
        }
        let basis = RadialBasis::new(
            self.config.n_radial,
            self.config.r_cut,
            self.config.envelope_p,
        )?;
        let mut out = vec![Vec3::zero(); graph.n_atoms];
        for e in 0..n_edges {
            let (i, j) = (graph.edge_src[e], graph.edge_dst[e]);
            let u = graph.edge_unit[e];
            let r = graph.edge_len[e];
            let d_v = direction[j] - direction[i];
            let r_dot = u.dot(d_v);
            let u_dot = (d_v - u * r_dot) * (1.0 / r);
            // Radial chain tangent: d/de [ u * sum_n gbar_n dR_n/dr ].
            let (_, _, radial_d2r) = basis.values_and_two_derivatives(r);
            let mut dl_dr = 0.0;
            let mut dl_dr_dot = 0.0;
            for n in 0..self.config.n_radial {
                dl_dr += radial_grad[(e, n)] * graph.radial_dr[(e, n)];
                dl_dr_dot += radial_grad_dot[(e, n)] * graph.radial_dr[(e, n)]
                    + radial_grad[(e, n)] * radial_d2r[n] * r_dot;
            }
            let radial_force_dot = u_dot * dl_dr + u * dl_dr_dot;
            out[j] += radial_force_dot;
            out[i] -= radial_force_dot;
            // Spherical chain tangent: d/de [ J_row * gbar_row ] with the
            // closed-form tangent of the projector chain.
            let (_, ypoly) = real_sh_and_grad(u);
            let yhess = real_sh_poly_hessians(u);
            let mut sh_force_dot = Vec3::zero();
            for idx in 0..n_sh {
                let row = e * n_sh + idx;
                let j_dot = unit_vector_chain_tangent(ypoly[idx], &yhess[idx], u, r, d_v);
                sh_force_dot += j_dot * sh_grad[(row, 0)]
                    + graph.sh_jacobian[row] * sh_grad_dot[(row, 0)];
            }
            out[j] += sh_force_dot;
            out[i] -= sh_force_dot;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_molecule() -> (Vec<u8>, Vec<Vec3>) {
        (
            vec![8, 1, 1, 6],
            vec![
                Vec3::new(0.0, 0.1, 0.0),
                Vec3::new(1.7, 1.2, 0.0),
                Vec3::new(-1.5, 1.1, 0.4),
                Vec3::new(0.4, -2.3, 1.1),
            ],
        )
    }

    fn rotate(axis: Vec3, angle: f64, v: Vec3) -> Vec3 {
        let u = axis * (1.0 / axis.norm());
        let (s, c) = angle.sin_cos();
        v * c + u.cross(v) * s + u * (u.dot(v) * (1.0 - c))
    }

    fn encode_z(encoder: &MaceEncoder, params: &ParamSet, numbers: &[u8], pos: &[Vec3]) -> Matrix {
        let graph = EncoderGraph::build(&encoder.config, numbers, pos, None).unwrap();
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, params).unwrap();
        tape.value(handles.z_atom).clone()
    }

    #[test]
    fn readout_is_rotation_and_translation_invariant() {
        let encoder = MaceEncoder::new(MaceConfig::tiny()).unwrap();
        let mut rng = Pcg32::new(11, 1);
        let params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let base = encode_z(&encoder, &params, &numbers, &pos);
        let axis = Vec3::new(0.3, -0.8, 1.1);
        let shift = Vec3::new(3.7, -2.2, 0.9);
        let moved: Vec<Vec3> = pos
            .iter()
            .map(|&p| rotate(axis, 1.9123, p) + shift)
            .collect();
        let rotated = encode_z(&encoder, &params, &numbers, &moved);
        let diff = base.max_abs_diff(&rotated);
        assert!(
            diff < 1.0e-10,
            "invariant readout changed under rigid motion: {diff:.3e}"
        );
        // and it is NOT trivially constant: a genuine distortion must change it
        let mut distorted = pos.clone();
        distorted[1].x += 0.3;
        let changed = encode_z(&encoder, &params, &numbers, &distorted);
        assert!(base.max_abs_diff(&changed) > 1.0e-6);
    }

    #[test]
    fn permutation_equivariance() {
        let encoder = MaceEncoder::new(MaceConfig::tiny()).unwrap();
        let mut rng = Pcg32::new(12, 1);
        let params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let base = encode_z(&encoder, &params, &numbers, &pos);
        let perm = [2usize, 0, 3, 1];
        let pn: Vec<u8> = perm.iter().map(|&i| numbers[i]).collect();
        let pp: Vec<Vec3> = perm.iter().map(|&i| pos[i]).collect();
        let permuted = encode_z(&encoder, &params, &pn, &pp);
        for (new_row, &old_row) in perm.iter().enumerate() {
            for c in 0..encoder.config.channels {
                assert!(
                    (permuted[(new_row, c)] - base[(old_row, c)]).abs() < 1.0e-11,
                    "permutation equivariance broken at atom {old_row}"
                );
            }
        }
    }

    #[test]
    fn parameter_gradcheck_on_pooled_descriptor() {
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 2;
        config.layers = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(13, 1);
        let mut params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let graph = EncoderGraph::build(&encoder.config, &numbers, &pos, None).unwrap();
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
        let pooled = tape.sum(handles.z_atom);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(pooled, one)]).unwrap();
        // Spot-check a few parameters of different kinds against FD.
        let step = 1.0e-6;
        let picks = [
            ("embed", 7usize),
            ("t0.radial.011", 3),
            ("t0.msg_gain.nu2.112", 1),
            ("t1.update.U1", 5),
            ("t1.vgain0", 8),
        ];
        for (name, flat_idx) in picks {
            let pos_in_set = params.position(name).unwrap_or_else(|| {
                panic!("parameter {name} missing from schema");
            });
            let analytic = grads[handles.param_leaves[pos_in_set]]
                .as_ref()
                .map(|m| m.as_slice()[flat_idx])
                .unwrap_or(0.0);
            let eval = |p: &ParamSet| {
                let mut t = Tape::new();
                let h = encoder.forward(&mut t, &graph, p).unwrap();
                let s = t.sum(h.z_atom);
                t.value(s)[(0, 0)]
            };
            params.get_mut(name).unwrap().as_mut_slice()[flat_idx] += step;
            let fp = eval(&params);
            params.get_mut(name).unwrap().as_mut_slice()[flat_idx] -= 2.0 * step;
            let fm = eval(&params);
            params.get_mut(name).unwrap().as_mut_slice()[flat_idx] += step;
            let fd = (fp - fm) / (2.0 * step);
            assert!(
                (fd - analytic).abs() < 5.0e-6 * (1.0 + fd.abs().max(analytic.abs())),
                "{name}[{flat_idx}]: analytic {analytic:.9e} vs FD {fd:.9e}"
            );
        }
    }

    #[test]
    fn position_gradient_matches_finite_difference() {
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(14, 1);
        let params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let graph = EncoderGraph::build(&encoder.config, &numbers, &pos, None).unwrap();
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
        let pooled = tape.sum(handles.z_atom);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(pooled, one)]).unwrap();
        let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
        let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
        let radial_grad = grads[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sh_grad = grads[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let forces = encoder
            .position_gradient(&graph, radial_grad, sh_grad)
            .unwrap();
        let eval = |p: &[Vec3]| {
            let g = EncoderGraph::build(&encoder.config, &numbers, p, None).unwrap();
            let mut t = Tape::new();
            let h = encoder.forward(&mut t, &g, &params).unwrap();
            let s = t.sum(h.z_atom);
            t.value(s)[(0, 0)]
        };
        let step = 1.0e-6;
        for a in 0..numbers.len() {
            for axis in 0..3 {
                let mut plus = pos.clone();
                let mut minus = pos.clone();
                match axis {
                    0 => {
                        plus[a].x += step;
                        minus[a].x -= step;
                    }
                    1 => {
                        plus[a].y += step;
                        minus[a].y -= step;
                    }
                    _ => {
                        plus[a].z += step;
                        minus[a].z -= step;
                    }
                }
                let fd = (eval(&plus) - eval(&minus)) / (2.0 * step);
                let ana = match axis {
                    0 => forces[a].x,
                    1 => forces[a].y,
                    _ => forces[a].z,
                };
                assert!(
                    (fd - ana).abs() < 1.0e-6 * (1.0 + fd.abs().max(ana.abs())),
                    "atom {a} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e}"
                );
            }
        }
        // Rigid-motion invariance of the pooled-descriptor gradient: the sum
        // of position gradients must vanish (translation invariance).
        let mut total = Vec3::zero();
        for f in &forces {
            total += *f;
        }
        assert!(
            total.norm() < 1.0e-12,
            "position gradients do not sum to zero: {total:?}"
        );
    }

    /// Full composite check of the encoder's THIRD position derivative:
    /// forward-over-forward-over-reverse through the tape, plus the
    /// closed-form featurization curvature to third order, against the central
    /// finite difference of the analytic Hessian-vector product.
    ///
    /// This is the whole of `E^xyz` group (7)'s encoder half at once — the
    /// tape's `backward_with_two_tangents`, the radial `R'''`, the SH
    /// third-derivative table and the projector's second tangent. Any one of
    /// them wrong shows up here, and nothing is compared against itself: the
    /// reference is the second-order path, which has its own FD acceptance
    /// test against the FIRST-order path.
    #[test]
    fn position_third_derivative_matches_finite_difference_of_the_hvp() {
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(17, 3);
        let params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let n_atoms = numbers.len();
        let seed_w = {
            let mut vals = Vec::with_capacity(n_atoms * encoder.config.channels);
            for _ in 0..n_atoms * encoder.config.channels {
                vals.push(rng.normal());
            }
            Matrix::from_vec(n_atoms, encoder.config.channels, vals).unwrap()
        };
        let dir_u: Vec<Vec3> = (0..n_atoms)
            .map(|_| Vec3::new(rng.normal(), rng.normal(), rng.normal()))
            .collect();
        let dir_v: Vec<Vec3> = (0..n_atoms)
            .map(|_| Vec3::new(rng.normal(), rng.normal(), rng.normal()))
            .collect();

        // The SECOND-order path at an arbitrary geometry: the reference.
        let hvp_at = |p: &[Vec3]| -> Vec<Vec3> {
            let graph = EncoderGraph::build(&encoder.config, &numbers, p, None).unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            let (rd, sd) = encoder.leaf_tangents(&graph, &dir_u).unwrap();
            let vt = tape
                .forward_tangent(&[(handles.radial_leaf, rd), (handles.sh_leaf, sd)])
                .unwrap();
            let (g, gd) = tape
                .backward_with_tangent(&[(handles.z_atom, seed_w.clone())], &[], &vt)
                .unwrap();
            let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
            let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
            encoder
                .position_gradient_tangent(
                    &graph,
                    &dir_u,
                    g[handles.radial_leaf].as_ref().unwrap_or(&zero_r),
                    g[handles.sh_leaf].as_ref().unwrap_or(&zero_y),
                    gd[handles.radial_leaf].as_ref().unwrap_or(&zero_r),
                    gd[handles.sh_leaf].as_ref().unwrap_or(&zero_y),
                )
                .unwrap()
        };

        // The THIRD-order path at the base geometry.
        let graph = EncoderGraph::build(&encoder.config, &numbers, &pos, None).unwrap();
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
        let (ru, su) = encoder.leaf_tangents(&graph, &dir_u).unwrap();
        let (rv, sv) = encoder.leaf_tangents(&graph, &dir_v).unwrap();
        let (ruv, suv) = encoder.leaf_second_tangents(&graph, &dir_u, &dir_v).unwrap();
        let dot_u = tape
            .forward_tangent(&[(handles.radial_leaf, ru), (handles.sh_leaf, su)])
            .unwrap();
        let dot_v = tape
            .forward_tangent(&[(handles.radial_leaf, rv), (handles.sh_leaf, sv)])
            .unwrap();
        let ddot = tape
            .forward_tangent2(
                &dot_u,
                &dot_v,
                &[(handles.radial_leaf, ruv), (handles.sh_leaf, suv)],
            )
            .unwrap();
        let (g, gu, gv, guv) = tape
            .backward_with_two_tangents(
                &[(handles.z_atom, seed_w.clone())],
                &dot_u,
                &dot_v,
                &ddot,
            )
            .unwrap();
        let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
        let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
        let rg = g[handles.radial_leaf].clone().unwrap_or_else(|| zero_r.clone());
        let sg = g[handles.sh_leaf].clone().unwrap_or_else(|| zero_y.clone());
        let rgu = gu[handles.radial_leaf].clone().unwrap_or_else(|| zero_r.clone());
        let sgu = gu[handles.sh_leaf].clone().unwrap_or_else(|| zero_y.clone());
        let rgv = gv[handles.radial_leaf].clone().unwrap_or_else(|| zero_r.clone());
        let sgv = gv[handles.sh_leaf].clone().unwrap_or_else(|| zero_y.clone());
        let rguv = guv[handles.radial_leaf].clone().unwrap_or_else(|| zero_r.clone());
        let sguv = guv[handles.sh_leaf].clone().unwrap_or_else(|| zero_y.clone());
        let third = encoder
            .position_gradient_second_tangent(
                &graph,
                &dir_u,
                &dir_v,
                LeafAdjoints4 {
                    g: &rg,
                    gu: &rgu,
                    gv: &rgv,
                    guv: &rguv,
                },
                LeafAdjoints4 {
                    g: &sg,
                    gu: &sgu,
                    gv: &sgv,
                    guv: &sguv,
                },
            )
            .unwrap();

        let eps = 1.0e-5;
        let plus: Vec<Vec3> = pos.iter().zip(&dir_v).map(|(&p, &v)| p + v * eps).collect();
        let minus: Vec<Vec3> = pos.iter().zip(&dir_v).map(|(&p, &v)| p - v * eps).collect();
        let hp = hvp_at(&plus);
        let hm = hvp_at(&minus);
        let mut max_scale = 0.0_f64;
        let mut worst = 0.0_f64;
        for a in 0..n_atoms {
            let fd = (hp[a] - hm[a]) * (1.0 / (2.0 * eps));
            max_scale = max_scale.max(fd.norm());
            worst = worst.max((third[a] - fd).norm() / (1.0 + fd.norm()));
        }
        println!(
            "encoder third derivative: worst relative {worst:.3e}, |d3|max {max_scale:.3e}"
        );
        assert!(worst < 1.0e-5, "worst relative deviation {worst:.3e}");
        assert!(max_scale > 1.0e-4, "test degenerate: {max_scale:.3e}");

        // A rigid shift in EITHER direction annihilates the third derivative,
        // for the same reason it annihilates the gradient and the HVP: the
        // featurization only ever sees edge differences.
        let rigid = vec![Vec3::new(0.37, -0.81, 0.55); n_atoms];
        let (rr, sr) = encoder.leaf_tangents(&graph, &rigid).unwrap();
        assert!(rr.as_slice().iter().all(|&x| x.abs() < 1.0e-14));
        assert!(sr.as_slice().iter().all(|&x| x.abs() < 1.0e-14));
        let (rru, sru) = encoder.leaf_second_tangents(&graph, &rigid, &dir_v).unwrap();
        assert!(rru.as_slice().iter().all(|&x| x.abs() < 1.0e-12));
        assert!(sru.as_slice().iter().all(|&x| x.abs() < 1.0e-12));
    }

    #[test]
    fn position_hvp_matches_finite_difference_of_gradient() {
        // Full composite check of the encoder position Hessian-vector
        // product: forward-over-reverse through the tape (adjoint tangents)
        // plus the closed-form featurization curvature, against central FD of
        // the analytic position gradient along a random direction field.
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(17, 3);
        let params = encoder.init_params(&mut rng).unwrap();
        let (numbers, pos) = test_molecule();
        let n_atoms = numbers.len();
        // Fixed random adjoint seed W on the per-atom descriptors:
        // phi = sum_{a,c} W[a,c] z[a,c].
        let seed_w = {
            let mut vals = Vec::with_capacity(n_atoms * encoder.config.channels);
            for _ in 0..n_atoms * encoder.config.channels {
                vals.push(rng.normal());
            }
            Matrix::from_vec(n_atoms, encoder.config.channels, vals).unwrap()
        };
        let direction: Vec<Vec3> = (0..n_atoms)
            .map(|_| Vec3::new(rng.normal(), rng.normal(), rng.normal()))
            .collect();
        // Analytic position gradient of phi at an arbitrary geometry.
        let grad_at = |p: &[Vec3]| -> Vec<Vec3> {
            let graph = EncoderGraph::build(&encoder.config, &numbers, p, None).unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            let grads = tape.backward(&[(handles.z_atom, seed_w.clone())]).unwrap();
            let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
            let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
            let radial_grad = grads[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
            let sh_grad = grads[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
            encoder
                .position_gradient(&graph, radial_grad, sh_grad)
                .unwrap()
        };
        // Analytic HVP at the base geometry.
        let graph = EncoderGraph::build(&encoder.config, &numbers, &pos, None).unwrap();
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
        let (radial_dot, sh_dot) = encoder.leaf_tangents(&graph, &direction).unwrap();
        let value_tangents = tape
            .forward_tangent(&[
                (handles.radial_leaf, radial_dot),
                (handles.sh_leaf, sh_dot),
            ])
            .unwrap();
        let (grads, gdots) = tape
            .backward_with_tangent(&[(handles.z_atom, seed_w.clone())], &[], &value_tangents)
            .unwrap();
        let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
        let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
        let radial_grad = grads[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sh_grad = grads[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let radial_gdot = gdots[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sh_gdot = gdots[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let hvp = encoder
            .position_gradient_tangent(
                &graph,
                &direction,
                radial_grad,
                sh_grad,
                radial_gdot,
                sh_gdot,
            )
            .unwrap();
        // Central FD of the analytic gradient along the direction field.
        let eps = 1.0e-5;
        let plus: Vec<Vec3> = pos
            .iter()
            .zip(&direction)
            .map(|(&p, &v)| p + v * eps)
            .collect();
        let minus: Vec<Vec3> = pos
            .iter()
            .zip(&direction)
            .map(|(&p, &v)| p - v * eps)
            .collect();
        let gp = grad_at(&plus);
        let gm = grad_at(&minus);
        let mut max_scale = 0.0_f64;
        for a in 0..n_atoms {
            let fd = (gp[a] - gm[a]) * (1.0 / (2.0 * eps));
            max_scale = max_scale.max(fd.norm());
            let diff = (hvp[a] - fd).norm();
            assert!(
                diff < 5.0e-6 * (1.0 + fd.norm()),
                "atom {a}: HVP {:?} vs FD {fd:?} (|diff| = {diff:.3e})",
                hvp[a]
            );
        }
        // Guard against a trivially-zero comparison.
        assert!(max_scale > 1.0e-4, "HVP test degenerate: {max_scale:.3e}");
        // Translation invariance: a rigid shift direction gives zero HVP.
        let rigid = vec![Vec3::new(0.37, -0.81, 0.55); n_atoms];
        let (rd, sd) = encoder.leaf_tangents(&graph, &rigid).unwrap();
        assert!(rd.as_slice().iter().all(|&x| x.abs() < 1.0e-14));
        assert!(sd.as_slice().iter().all(|&x| x.abs() < 1.0e-14));
        let vt = tape
            .forward_tangent(&[(handles.radial_leaf, rd), (handles.sh_leaf, sd)])
            .unwrap();
        let (g2, gd2) = tape
            .backward_with_tangent(&[(handles.z_atom, seed_w)], &[], &vt)
            .unwrap();
        let rg = g2[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sg = g2[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let rgd = gd2[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sgd = gd2[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let hvp_rigid = encoder
            .position_gradient_tangent(&graph, &rigid, rg, sg, rgd, sgd)
            .unwrap();
        for (a, h) in hvp_rigid.iter().enumerate() {
            assert!(
                h.norm() < 1.0e-10,
                "rigid-shift HVP not zero at atom {a}: {h:?}"
            );
        }
    }

    fn cubic_lattice(a: f64) -> crate::lattice::Lattice {
        crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap()
    }

    /// Periodic descriptor acceptance: every atom of a 2x1x1 supercell must
    /// carry EXACTLY the unit cell's per-atom descriptor (same crystal, same
    /// atomic environments), and a lattice translation of one atom must leave
    /// the descriptors invariant.
    #[test]
    fn periodic_supercell_descriptor_consistency() {
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.r_cut = 7.0;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(21, 4);
        let params = encoder.init_params(&mut rng).unwrap();
        let a = 6.0;
        let numbers = vec![1u8, 8];
        let pos = vec![Vec3::new(0.3, 0.2, 0.1), Vec3::new(1.7, 0.4, 0.3)];
        let unit_z = {
            let graph =
                EncoderGraph::build(&encoder.config, &numbers, &pos, Some(&cubic_lattice(a)))
                    .unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            tape.value(handles.z_atom).clone()
        };
        // 2x1x1 supercell: lattice (2a, a, a), atoms duplicated at +a x-hat.
        let super_lattice = crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(2.0 * a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        let super_numbers = vec![1u8, 8, 1, 8];
        let super_pos = vec![
            pos[0],
            pos[1],
            pos[0] + Vec3::new(a, 0.0, 0.0),
            pos[1] + Vec3::new(a, 0.0, 0.0),
        ];
        let super_z = {
            let graph = EncoderGraph::build(
                &encoder.config,
                &super_numbers,
                &super_pos,
                Some(&super_lattice),
            )
            .unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            tape.value(handles.z_atom).clone()
        };
        for copy in 0..2 {
            for atom in 0..2 {
                for c in 0..encoder.config.channels {
                    let diff =
                        (super_z[(2 * copy + atom, c)] - unit_z[(atom, c)]).abs();
                    assert!(
                        diff < 1.0e-10,
                        "supercell copy {copy} atom {atom} channel {c}: {diff:.3e}"
                    );
                }
            }
        }
        // Lattice-translation invariance of one atom.
        let mut shifted = pos.clone();
        shifted[0] += Vec3::new(0.0, a, 0.0);
        let shifted_z = {
            let graph = EncoderGraph::build(
                &encoder.config,
                &numbers,
                &shifted,
                Some(&cubic_lattice(a)),
            )
            .unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            tape.value(handles.z_atom).clone()
        };
        assert!(unit_z.max_abs_diff(&shifted_z) < 1.0e-10);
    }

    /// Periodic exact-force chain: the analytic position gradient of the
    /// pooled descriptor through image edges vs central FD, plus exact-zero
    /// forces for a single atom whose ONLY edges are its own images.
    #[test]
    fn periodic_position_gradient_matches_fd() {
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.r_cut = 7.0;
        let encoder = MaceEncoder::new(config).unwrap();
        let mut rng = Pcg32::new(23, 9);
        let params = encoder.init_params(&mut rng).unwrap();
        let lattice = cubic_lattice(6.0);
        let numbers = vec![1u8, 8];
        let pos = vec![Vec3::new(0.3, 0.2, 0.1), Vec3::new(1.9, 0.6, 0.4)];
        let eval = |p: &[Vec3]| -> (f64, Vec<Vec3>) {
            let graph =
                EncoderGraph::build(&encoder.config, &numbers, p, Some(&lattice)).unwrap();
            let mut tape = Tape::new();
            let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
            let pooled = tape.sum(handles.z_atom);
            let value = tape.value(pooled)[(0, 0)];
            let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
            let grads = tape.backward(&[(pooled, one)]).unwrap();
            let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
            let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
            let radial_grad = grads[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
            let sh_grad = grads[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
            let forces = encoder
                .position_gradient(&graph, radial_grad, sh_grad)
                .unwrap();
            (value, forces)
        };
        let (_, analytic) = eval(&pos);
        let step = 1.0e-6;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut plus = pos.clone();
                let mut minus = pos.clone();
                match axis {
                    0 => {
                        plus[atom].x += step;
                        minus[atom].x -= step;
                    }
                    1 => {
                        plus[atom].y += step;
                        minus[atom].y -= step;
                    }
                    _ => {
                        plus[atom].z += step;
                        minus[atom].z -= step;
                    }
                }
                let fd = (eval(&plus).0 - eval(&minus).0) / (2.0 * step);
                let ana = match axis {
                    0 => analytic[atom].x,
                    1 => analytic[atom].y,
                    _ => analytic[atom].z,
                };
                assert!(
                    (fd - ana).abs() < 1.0e-6 * (1.0 + fd.abs().max(ana.abs())),
                    "atom {atom} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e}"
                );
            }
        }
        // Single atom in a small cell: every edge is a self-image with a
        // CONSTANT lattice edge vector, so the position gradient is exactly 0
        // while the descriptor still sees the periodic neighborhood.
        let solo_numbers = vec![6u8];
        let solo_pos = vec![Vec3::new(0.5, 0.4, 0.3)];
        let solo_lattice = cubic_lattice(4.0);
        let graph = EncoderGraph::build(
            &encoder.config,
            &solo_numbers,
            &solo_pos,
            Some(&solo_lattice),
        )
        .unwrap();
        assert!(graph.n_edges() > 0, "self-image edges expected");
        let mut tape = Tape::new();
        let handles = encoder.forward(&mut tape, &graph, &params).unwrap();
        let pooled = tape.sum(handles.z_atom);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(pooled, one)]).unwrap();
        let zero_r = Matrix::zeros(graph.n_edges(), encoder.config.n_radial);
        let zero_y = Matrix::zeros(graph.n_edges() * sh_len(encoder.config.l_max), 1);
        let radial_grad = grads[handles.radial_leaf].as_ref().unwrap_or(&zero_r);
        let sh_grad = grads[handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let forces = encoder
            .position_gradient(&graph, radial_grad, sh_grad)
            .unwrap();
        assert!(
            forces[0].norm() == 0.0,
            "self-image forces must cancel exactly: {:?}",
            forces[0]
        );
    }

    #[test]
    fn parameter_schema_is_deterministic_and_sized() {
        let encoder = MaceEncoder::new(MaceConfig::tiny()).unwrap();
        let mut r1 = Pcg32::new(5, 5);
        let mut r2 = Pcg32::new(5, 5);
        let p1 = encoder.init_params(&mut r1).unwrap();
        let p2 = encoder.init_params(&mut r2).unwrap();
        assert_eq!(p1.len(), p2.len());
        for ((n1, m1), (n2, m2)) in p1.iter().zip(p2.iter()) {
            assert_eq!(n1, n2);
            assert_eq!(m1.as_slice(), m2.as_slice());
        }
        assert!(p1.n_scalars() > 0);
    }
}
