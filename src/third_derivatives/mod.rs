// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** analytic third energy derivatives.
//!
//! Foundation layer:
//!
//! * [`jet3`] - third-order forward-mode AD (`Local3`, `Jet3`), one order above
//!   the `Local2`/`Jet2` pair used by the analytic Hessian.
//! * [`h0_pref3`] - third derivatives of the GFN2 `dexp` coordination number
//!   that feeds the H0 shell prefactors.
//!
//! Assembled blocks:
//!
//! * [`classical`] - molecular, frozen-charge `E^xyz` of nuclear repulsion and
//!   DFT-D4 dispersion (two-body pair + ATM three-body, full coordination-number
//!   chain), reachable through [`compute_classical_third_derivatives`].
//! * [`response3`] - molecular ELECTRONIC `E^xyz`: the FIXED-DENSITY block
//!   (`Tr(P H0^xyz) - Tr(W S^xyz)`, the SCC Pulay `-Tr(P Vbar S^xyz)` fold,
//!   the H0 coordination-number chains, the frozen-charge shell IES
//!   `gamma^xyz`) plus the **`2n+1` CPHF response cross terms**
//!   (`include_response`, SCC-only references: the relaxed `E^xyz` matches
//!   the five-point FD of the relaxed analytic Hessian at the FD floor,
//!   H2 3.3e-11 / water 1.8e-11 Eh/bohr^3; first-order responses built and
//!   convention-pinned by `cphf3`) and the **D4 charge-response cross
//!   terms** (`include_d4`, COMPLETE: the two-body pair term AND the
//!   three-body ATM term — water 1.8e-11 / water dimer 9.8e-9 vs the
//!   D4-relaxed Hessian FD); see [`ElectronicThirdDerivativeOptions`] for the
//!   `include_d4` reference-SCF contract.
//! * `aes3` - molecular FROZEN-MULTIPOLE AES `E^xyz` (`include_aes`): the
//!   exact third derivative of the energy `hessian::aes_frozen_multipole_hessian`
//!   is the second derivative of (damped multipole kernels + the logistic
//!   damping-radius CN chain, CAMM multipoles frozen). Combined with the
//!   classical block by [`compute_third_derivatives`].
//! * `aes_response3` - the AES moment-RESPONSE cross terms (`include_aes`
//!   together with `include_response`), which turn the frozen block into the
//!   RELAXED AES `E^xyz`: CAMM Pulay folds of the second and third
//!   moment-integral derivatives, the AES kernel contracted with one and two
//!   multipole responses, the second density variation against the AES
//!   response Fock, and the geometry-independent onsite-polarization channel.
//!
//! # Getting the tensor out: three output forms
//!
//! [`ThirdDerivativeRequest`] picks one of three representations, and all three
//! accumulate into the SAME sink ([`classical`]`::Sink`), so they agree to
//! round-off wherever they overlap and the guards below fire identically for
//! each:
//!
//! | form | request | result payload | memory |
//! |---|---|---|---|
//! | `dense` | [`ThirdDerivativeRequest::dense`] | [`ThirdDerivativeResult::tensor`] (symmetric-packed) and [`ThirdDerivativeResult::dense_tensor`] (plain row-major `3N x 3N x 3N`) | `3N^3 / 6` packed doubles, `+ 3N^3` if materialized; capped at [`MAX_FULL_TENSOR_NDIM`] |
//! | `block` | [`ThirdDerivativeRequest::block`] | [`ThirdDerivativeResult::coordinate_blocks`], `M^(c)_ab = E_abc` | `k * 3N^2` for `k` coordinates; never materializes `3N^3`, no cap — but note `k = 3N` costs the same `3N^3` doubles the `dense` cap refuses |
//! | `vec` | [`ThirdDerivativeRequest::vec`] | [`ThirdDerivativeResult::mode_contractions`], `M^(m)_ab = sum_c E_abc v^(m)_c` | `m * 3N^2` for `m` vectors; never materializes `3N^3`, no cap |
//!
//! `dense` is for small systems and validation, `block` is the slice a cubic
//! force field / anharmonic consumer wants (the derivative of the Hessian with
//! respect to one Cartesian coordinate), and `vec` is the primary large-system
//! API. `tests::the_three_output_forms_agree_where_they_overlap` pins
//! `dense[a][b][c] == block(c)[(a, b)] == vec(e_c)[(a, b)]`.
//!
//! **Scope: molecular systems only, by design.** The analytic third-derivative
//! implementation is defined for molecular systems; periodic (lattice-image /
//! Ewald) third derivatives are permanently out of scope, not deferred work.
//! A system carrying a lattice is rejected with an explicit error, in every
//! output form. The electronic block is likewise closed-shell and
//! integer-occupation only, guarded the same way for every form.
//!
//! Nothing is staged: SCC, the D4 charge response (two-body pair AND
//! three-body ATM) and AES (frozen and response) are all assembled.
//! [`ElectronicThirdDerivativeOptions`] and [`response3`]'s own docs carry the
//! `include_d4` reference-SCF contract — in short, `enable_d4 = true`, with
//! `enable_d4_atm` free, and a classical block whose `d4.atm_enabled` matches
//! the Hessian being differentiated (which always has it on).
//!
//! Nothing here reads or mutates SCF state.

pub(crate) mod aes3;
pub(crate) mod aes_response3;
pub mod classical;
pub(crate) mod cphf3;
pub mod h0_pref3;
pub mod jet3;
pub mod response3;

#[cfg(test)]
mod tests;

pub use h0_pref3::{
    cn_third_derivatives, dexp_count_third_derivative, radial_to_cartesian_third,
    CoordinationPairThirdDerivative, CoordinationThirdDerivatives,
};
pub use jet3::{
    dense_third_index, dense_third_len, hess_index, jet3_positions, local3_position,
    packed_hess_len, packed_third_len, third_index, Jet3, Local3,
};
pub use response3::{ElectronicThirdDerivativeEnergies, ElectronicThirdDerivativeOptions};

use crate::dispersion::D4Options;
use crate::electronic::ElectronicResult;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

/// Largest `3N` for which the `dense` form ([`ThirdDerivativeRequest::FullTensor`])
/// is accepted.
///
/// The symmetric-packed store holds `n (n+1) (n+2) / 6` doubles, which is
/// 573 800 (4.4 MiB) at the cap; materializing it with
/// [`ThirdDerivativeResult::dense_tensor`] costs another `3N^3` doubles, which
/// is 3 375 000 (25.7 MiB) at the cap. Above it, ask for the `block` form
/// ([`ThirdDerivativeRequest::CoordinateBlocks`]) or the `vec` form
/// ([`ThirdDerivativeRequest::ModeContractions`]); neither ever materializes the
/// `3N^3` object.
pub const MAX_FULL_TENSOR_NDIM: usize = 150;

/// **EXPERIMENTAL** the molecular-only guard every third-derivative entry point
/// applies, exposed so a front end can refuse a periodic system BEFORE paying
/// for the reference SCF — with the identical error message.
///
/// Periodic (lattice-image / Ewald) third derivatives are permanently out of
/// scope by design, not deferred work.
pub fn reject_periodic_third_derivatives(system: &PeriodicSystem) -> Result<()> {
    classical::reject_periodic(system)
}

/// **EXPERIMENTAL** which of the three output forms a request selects.
///
/// The short names are the ones the `cubic_check --form` flag and the Python
/// `Calculator.third_derivatives(form=...)` keyword accept, so the Rust enum,
/// the CLI and the Python surface all spell the three forms the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThirdDerivativeForm {
    /// `dense` — the whole `E^xyz`.
    Dense,
    /// `block` — symmetric `3N x 3N` slices at fixed third index.
    Block,
    /// `vec` — symmetric `3N x 3N` contractions against supplied vectors.
    Vec,
}

impl ThirdDerivativeForm {
    /// The three accepted spellings, in the order they are documented.
    pub const NAMES: [&'static str; 3] = ["dense", "block", "vec"];

    /// The keyword spelling of this form.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Block => "block",
            Self::Vec => "vec",
        }
    }

    /// Parse a keyword spelling; the inverse of [`Self::as_str`].
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "dense" => Ok(Self::Dense),
            "block" => Ok(Self::Block),
            "vec" => Ok(Self::Vec),
            other => Err(crate::error::Gfn2Error::InvalidInput(format!(
                "unknown third-derivative form `{other}` (expected dense, block or vec)"
            ))),
        }
    }
}

/// **EXPERIMENTAL** output representation requested from the third-derivative
/// assembly.
///
/// All three forms accumulate into the SAME sink
/// ([`classical::Sink`](crate::third_derivatives::classical)), so they agree to
/// round-off wherever they overlap:
/// `dense[a][b][c] == block(c)[(a, b)] == vec(e_c)[(a, b)]`. The
/// molecular-only, closed-shell and integer-occupation guards are identical for
/// every form as well — the form only changes what is stored, never what is
/// assembled.
///
/// | form | variant | memory | use it for |
/// |---|---|---|---|
/// | `dense` | [`Self::FullTensor`] | `3N^3 / 6` packed (+ `3N^3` if materialized) | small systems, validation |
/// | `block` | [`Self::CoordinateBlocks`] | `k * 3N^2` for `k` coordinates | cubic force fields / anharmonic consumers |
/// | `vec` | [`Self::ModeContractions`] | `m * 3N^2` for `m` vectors | large systems, normal-mode anharmonicity |
#[derive(Clone, Debug)]
pub enum ThirdDerivativeRequest {
    /// **`dense`** — the full fully-symmetric `E^xyz`, stored in the packed
    /// sorted-triple order of [`third_index`] and readable either through
    /// [`ThirdDerivativeResult::tensor_at`] or, as a plain row-major
    /// `3N x 3N x 3N` buffer, through
    /// [`ThirdDerivativeResult::dense_tensor`].
    ///
    /// Rejected above [`MAX_FULL_TENSOR_NDIM`]; the error states the byte cost
    /// of both stores. Build it with [`ThirdDerivativeRequest::dense`].
    FullTensor,
    /// **`block`** — one symmetric `3N x 3N` matrix per requested coordinate
    /// `c`: `M^(c)_ab = E_abc`, i.e. the derivative of the Hessian with respect
    /// to that one Cartesian coordinate. This is the slice a cubic-force-field
    /// / anharmonic consumer wants, and it never materializes `3N^3`.
    ///
    /// `coordinates` are 0-based `3N` indices (`3 * atom + axis`), must be
    /// in range, must be non-empty, and must not repeat. Build it with
    /// [`ThirdDerivativeRequest::block`].
    CoordinateBlocks { coordinates: Vec<usize> },
    /// **`vec`** — one symmetric `3N x 3N` matrix per supplied `3N`-long
    /// vector: `M^(m)_ab = sum_c E_abc v^(m)_c`, the derivative of the Hessian
    /// along mode `v^(m)`. The primary large-system API: it never materializes
    /// `3N^3` and has no size cap.
    ///
    /// Build it with [`ThirdDerivativeRequest::vec`].
    ModeContractions { vectors: Vec<Vec<f64>> },
}

impl ThirdDerivativeRequest {
    /// The `dense` form: the whole `E^xyz`.
    pub fn dense() -> Self {
        Self::FullTensor
    }

    /// The `block` form: `M^(c)_ab = E_abc` for each supplied coordinate `c`.
    pub fn block(coordinates: impl Into<Vec<usize>>) -> Self {
        Self::CoordinateBlocks {
            coordinates: coordinates.into(),
        }
    }

    /// The `block` form over every coordinate of an `ndim`-dimensional system.
    ///
    /// Convenience for a full cubic force field; the cost is `3N` matrices of
    /// `3N x 3N`, i.e. the same `3N^3` doubles the dense form holds — ask for
    /// the coordinates you actually need when that matters.
    pub fn all_blocks(ndim: usize) -> Self {
        Self::block((0..ndim).collect::<Vec<_>>())
    }

    /// The `vec` form: `M^(m)_ab = sum_c E_abc v^(m)_c` for each supplied
    /// vector.
    pub fn vec(vectors: Vec<Vec<f64>>) -> Self {
        Self::ModeContractions { vectors }
    }

    /// Which of the three forms this request selects.
    pub fn form(&self) -> ThirdDerivativeForm {
        match self {
            Self::FullTensor => ThirdDerivativeForm::Dense,
            Self::CoordinateBlocks { .. } => ThirdDerivativeForm::Block,
            Self::ModeContractions { .. } => ThirdDerivativeForm::Vec,
        }
    }
}

/// **EXPERIMENTAL** result of [`compute_classical_third_derivatives`] and
/// [`compute_third_derivatives`].
///
/// Exactly one of the three payloads is populated, selected by the
/// [`ThirdDerivativeRequest`] that was passed in and reported by [`Self::form`].
#[derive(Clone, Debug)]
pub struct ThirdDerivativeResult {
    /// `3N`.
    pub ndim: usize,
    /// Which output form was produced.
    pub form: ThirdDerivativeForm,
    /// Sum of the assembled term energies, a consistency check against the
    /// matching Hessian call, not the total GFN2 energy.
    pub energy: f64,
    pub repulsion_energy: f64,
    pub d4_energy: f64,
    /// Fixed-density electronic energy assembled by
    /// [`compute_third_derivatives`]; zero on the classical-only entry points.
    pub electronic_energy: f64,
    /// `dense` form only: the SYMMETRIC-PACKED `E^xyz`, in the sorted-triple
    /// order of [`third_index`]. Present exactly for
    /// [`ThirdDerivativeRequest::FullTensor`].
    ///
    /// Use [`Self::tensor_at`] to read one entry and [`Self::dense_tensor`] to
    /// materialize the plain row-major `3N x 3N x 3N` buffer.
    pub tensor: Option<Vec<f64>>,
    /// `block` form only: one symmetric `3N x 3N` matrix `M^(c)_ab = E_abc` per
    /// requested coordinate, in the order the coordinates were supplied.
    /// Present exactly for [`ThirdDerivativeRequest::CoordinateBlocks`].
    pub coordinate_blocks: Vec<Matrix>,
    /// `block` form only: the coordinates [`Self::coordinate_blocks`] belongs
    /// to, in the same order. Use [`Self::block`] to look one up.
    pub block_coordinates: Vec<usize>,
    /// `vec` form only: one symmetric `3N x 3N` matrix per supplied vector, in
    /// the order the vectors were supplied. Present exactly for
    /// [`ThirdDerivativeRequest::ModeContractions`].
    pub mode_contractions: Vec<Matrix>,
}

impl ThirdDerivativeResult {
    /// `E^xyz_abc` from the packed store.
    ///
    /// `None` if the `dense` form was not requested, or if any index is `>= 3N`.
    /// The bound is checked here rather than left to [`third_index`], whose
    /// range assertion is `debug_assert!` only — an out-of-range triple sorts
    /// into a slot that is usually still *inside* the packed store, so without
    /// this check a release build would return a different entry's value
    /// instead of failing.
    pub fn tensor_at(&self, a: usize, b: usize, c: usize) -> Option<f64> {
        let n = self.ndim;
        if a >= n || b >= n || c >= n {
            return None;
        }
        self.tensor
            .as_ref()
            .map(|packed| packed[third_index(n, a, b, c)])
    }

    /// Materialize the packed store as a plain DENSE, row-major, fully
    /// symmetric `3N x 3N x 3N` buffer indexed by
    /// [`dense_third_index`] (`(a * 3N + b) * 3N + c`).
    ///
    /// `None` unless the `dense` form was requested. This allocates `3N^3`
    /// doubles on top of the packed store — 27 MB at
    /// [`MAX_FULL_TENSOR_NDIM`] — which is why the packed store stays the
    /// default; the point of this method is that a caller never has to
    /// hand-compute [`third_index`].
    pub fn dense_tensor(&self) -> Option<Vec<f64>> {
        let packed = self.tensor.as_ref()?;
        let n = self.ndim;
        let mut dense = vec![0.0_f64; dense_third_len(n)];
        for a in 0..n {
            for b in a..n {
                for c in b..n {
                    let v = packed[third_index(n, a, b, c)];
                    // Write every distinct permutation; the tensor is fully
                    // symmetric, so the six slots share one value.
                    for (p, q, r) in [
                        (a, b, c),
                        (a, c, b),
                        (b, a, c),
                        (b, c, a),
                        (c, a, b),
                        (c, b, a),
                    ] {
                        dense[dense_third_index(n, p, q, r)] = v;
                    }
                }
            }
        }
        Some(dense)
    }

    /// The `block` form's symmetric `M^(c)_ab = E_abc` for coordinate `c`;
    /// `None` if `c` was not among the requested coordinates.
    pub fn block(&self, coordinate: usize) -> Option<&Matrix> {
        let slot = self
            .block_coordinates
            .iter()
            .position(|&c| c == coordinate)?;
        self.coordinate_blocks.get(slot)
    }

    /// Assemble the result of one accumulation sink, routing its output into
    /// the payload the request selected.
    pub(crate) fn from_sink(
        ndim: usize,
        request: &ThirdDerivativeRequest,
        sink: classical::Sink,
        repulsion_energy: f64,
        d4_energy: f64,
        electronic_energy: f64,
    ) -> Self {
        let (tensor, matrices) = sink.finish();
        let (coordinate_blocks, block_coordinates, mode_contractions) = match request {
            ThirdDerivativeRequest::FullTensor => (Vec::new(), Vec::new(), Vec::new()),
            ThirdDerivativeRequest::CoordinateBlocks { coordinates } => {
                (matrices, coordinates.clone(), Vec::new())
            }
            ThirdDerivativeRequest::ModeContractions { .. } => (Vec::new(), Vec::new(), matrices),
        };
        Self {
            ndim,
            form: request.form(),
            energy: repulsion_energy + d4_energy + electronic_energy,
            repulsion_energy,
            d4_energy,
            electronic_energy,
            tensor,
            coordinate_blocks,
            block_coordinates,
            mode_contractions,
        }
    }
}

/// **EXPERIMENTAL** term selection, mirroring
/// [`crate::hessian::ClassicalHessianOptions`]. `include_d4` requires the
/// frozen atomic charges, so it is off by default exactly as it is there.
#[derive(Clone, Copy, Debug)]
pub struct ClassicalThirdDerivativeOptions {
    pub include_repulsion: bool,
    pub include_d4: bool,
    pub d4: D4Options,
}

impl Default for ClassicalThirdDerivativeOptions {
    fn default() -> Self {
        Self {
            include_repulsion: true,
            include_d4: false,
            d4: D4Options::default(),
        }
    }
}

/// **EXPERIMENTAL** analytic classical `E^xyz` with the default term selection
/// (nuclear repulsion only - D4 needs the frozen charges, so use
/// [`compute_classical_third_derivatives_with_options`] for it).
///
/// Molecular systems only by design; a lattice is rejected with an explicit
/// error (periodic third derivatives are out of scope).
pub fn compute_classical_third_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    compute_classical_third_derivatives_with_options(
        system,
        model,
        None,
        ClassicalThirdDerivativeOptions::default(),
        request,
    )
}

/// **EXPERIMENTAL** analytic classical `E^xyz` for the selected terms.
///
/// `charges` are the FROZEN atomic charges the D4 block is evaluated at - the
/// same convention as [`crate::hessian::classical_hessian`], whose analytic
/// Hessian this tensor is the exact derivative of.
///
/// Molecular systems only by design; a lattice is rejected with an explicit
/// error (periodic third derivatives are out of scope).
pub fn compute_classical_third_derivatives_with_options(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalThirdDerivativeOptions,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    classical::assemble_classical_third_derivatives(system, model, charges, options, request)
}

/// **EXPERIMENTAL** term selection of the combined
/// [`compute_third_derivatives`] driver.
#[derive(Clone, Copy, Debug)]
pub struct ThirdDerivativeOptions {
    /// Classical (nuclear repulsion, DFT-D4) block, assembled by
    /// [`classical`]. `include_classical` gates the whole block so the
    /// electronic term can be checked on its own.
    pub include_classical: bool,
    pub classical: ClassicalThirdDerivativeOptions,
    /// Electronic block, assembled by [`response3`].
    pub include_electronic: bool,
    pub electronic: ElectronicThirdDerivativeOptions,
}

impl Default for ThirdDerivativeOptions {
    fn default() -> Self {
        Self::all_available()
    }
}

impl ThirdDerivativeOptions {
    /// Both blocks on with their own defaults (repulsion + fixed-density
    /// electronic; D4/AES stay off, see the module docs). `include_response`
    /// also defaults to off — NOT because it is unfinished (it is exact for
    /// SCC-only references) but because it requires the reference SCF to have
    /// run without D4/AES, which the caller must guarantee by construction.
    pub fn all_available() -> Self {
        Self {
            include_classical: true,
            classical: ClassicalThirdDerivativeOptions::default(),
            include_electronic: true,
            electronic: ElectronicThirdDerivativeOptions::default(),
        }
    }

    /// Electronic block only.
    pub fn electronic_only() -> Self {
        Self {
            include_classical: false,
            classical: ClassicalThirdDerivativeOptions::default(),
            include_electronic: true,
            electronic: ElectronicThirdDerivativeOptions::default(),
        }
    }
}

/// **EXPERIMENTAL** combined classical + electronic analytic `E^xyz`.
///
/// Both blocks accumulate into ONE sink, and so do all three output forms
/// (`dense`, `block`, `vec`), so the total is exact in every form and the
/// `block` / `vec` paths never materialize `3N^3`. See
/// [`ThirdDerivativeRequest`] for the form table.
///
/// `electronic` must be the converged Gamma-point closed-shell result the
/// tensor is expanded around; the electronic block is the derivative of the
/// analytic Hessian evaluated with that same reference.
///
/// Molecular systems only by design; a lattice is rejected with an explicit
/// error (periodic third derivatives are out of scope).
pub fn compute_third_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: ThirdDerivativeOptions,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    classical::reject_periodic(system)?;
    let ndim = 3 * system.atoms.len();
    let mut sink = classical::Sink::new(ndim, request)?;
    let mut repulsion_energy = 0.0;
    let mut d4_energy = 0.0;
    if options.include_classical {
        let (repulsion, d4) = classical::add_classical_terms(
            system,
            model,
            Some(&electronic.atomic_charges),
            options.classical,
            &mut sink,
        )?;
        repulsion_energy = repulsion;
        d4_energy = d4;
    }
    let mut electronic_energy = 0.0;
    if options.include_electronic {
        electronic_energy = response3::electronic_third_derivatives(
            system,
            model,
            electronic,
            options.electronic,
            &mut sink,
        )?
        .total();
    }
    Ok(ThirdDerivativeResult::from_sink(
        ndim,
        request,
        sink,
        repulsion_energy,
        d4_energy,
        electronic_energy,
    ))
}
