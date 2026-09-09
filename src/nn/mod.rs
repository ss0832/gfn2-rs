// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB: a MACE-type E(3)-equivariant parameter-shift
//! network on top of the GFN2-xTB baseline, following
//! Xia et al., *Nat. Commun.* **17**:7302 (2026), DOI
//! 10.1038/s41467-026-73184-z. The design this module follows (exact forces
//! via one reverse pass of `grad_R [g^T Delta-p(R)]`, staged fully-analytic
//! Hessian via encoder Hessian-vector products, additive bounded shifts with
//! `Delta-p == 0` at zero-initialized heads) and its deliberate divergences
//! from the paper are recorded in `docs/nn-xtb.md`
//! (section "NN-xTB: paper/capsule divergence record").
//!
//! Everything under this module is experimental: file formats, APIs and
//! trained-weight compatibility may change between releases.

pub mod calculator;
pub mod cg;
pub mod dataset;
pub mod distill;
pub(crate) mod force_adjoint;
pub(crate) mod freq_modes;
pub mod heads;
pub mod hessian_analytic;
pub(crate) mod hessian_aes_family;
pub(crate) mod hessian_d4_family;
pub(crate) mod hessian_exp_family;
pub mod mace;
pub mod model_io;
pub mod optim;
pub mod overlay;
pub mod param_grad;
pub mod paramset;
pub mod radial;
pub mod rng;
pub mod spherical;
pub mod tape;
pub mod tda_gradient;
pub mod third_derivative;
pub(crate) mod third_repulsion;
pub mod train;
