// SPDX-License-Identifier: GPL-3.0-or-later
//! Validation of the EXPERIMENTAL third-derivative PUBLIC API surface: the
//! three output forms and the guards they share.
//!
//! The physics of `E^xyz` is validated against finite differences in
//! `third_derivatives::classical::tests` and
//! `third_derivatives::response3::tests`. What is pinned here is that the three
//! ways of getting the tensor out are the SAME tensor:
//!
//! ```text
//! dense[a][b][c] == block(c)[(a, b)] == vec(e_c)[(a, b)]
//! ```
//!
//! That holds by construction rather than by luck, because all three forms
//! accumulate into one `classical::Sink`; `block` is literally `vec` contracted
//! against the Cartesian unit vectors, so those two are bit-identical, and
//! `dense` differs only in the order the identical terms are summed.

use super::*;
use crate::electronic::{run_electronic_core, ElectronicOptions};
use crate::lattice::Lattice;
use crate::math::{Mat3, Vec3};
use crate::params::Gfn2Parameters;
use crate::system::Atom;
use std::path::PathBuf;

fn param_path() -> PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn test_model() -> Gfn2PbcModel {
    Gfn2PbcModel::new(Gfn2Parameters::from_file(param_path()).unwrap())
}

/// Bent water, deliberately off-axis so every Cartesian index is exercised
/// (the same geometry the classical and electronic batches use).
fn water() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(1.78, 0.10, -0.05),
            },
            Atom {
                z: 1,
                position: Vec3::new(-0.55, 1.70, 0.08),
            },
        ],
        None,
    )
}

/// SCC-only reference (no D4, no AES in the SCF), which is what the electronic
/// block's default term selection contracts for.
fn scc_only_reference(system: &PeriodicSystem, model: &Gfn2PbcModel) -> ElectronicResult {
    let mut options = ElectronicOptions::default();
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = false;
    run_electronic_core(system, model, options).unwrap()
}

/// Every sink method has to be exercised, not just `add_sym`: the classical D4
/// block routes through `add_vec_mat_sym`, `add_dist_cn2` and `add_cn3`, and
/// the electronic fixed-density / frozen-gamma blocks add their own paths.
fn all_blocks_options() -> ThirdDerivativeOptions {
    ThirdDerivativeOptions {
        include_classical: true,
        classical: ClassicalThirdDerivativeOptions {
            include_repulsion: true,
            include_d4: true,
            d4: D4Options::default(),
        },
        include_electronic: true,
        electronic: ElectronicThirdDerivativeOptions::default(),
    }
}

fn unit_vectors(ndim: usize) -> Vec<Vec<f64>> {
    (0..ndim)
        .map(|c| {
            let mut v = vec![0.0_f64; ndim];
            v[c] = 1.0;
            v
        })
        .collect()
}

// ------------------------------------------------------- form equivalence

#[test]
fn the_three_output_forms_agree_where_they_overlap() {
    let model = test_model();
    let system = water();
    let electronic = scc_only_reference(&system, &model);
    assert!(electronic.converged, "the reference SCF must converge");
    let options = all_blocks_options();
    let ndim = 3 * system.atoms.len();

    let dense_result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        options,
        &ThirdDerivativeRequest::dense(),
    )
    .unwrap();
    let block_result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        options,
        &ThirdDerivativeRequest::all_blocks(ndim),
    )
    .unwrap();
    let vec_result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        options,
        &ThirdDerivativeRequest::vec(unit_vectors(ndim)),
    )
    .unwrap();

    // Each form populates exactly its own payload.
    assert_eq!(dense_result.form, ThirdDerivativeForm::Dense);
    assert_eq!(block_result.form, ThirdDerivativeForm::Block);
    assert_eq!(vec_result.form, ThirdDerivativeForm::Vec);
    assert!(dense_result.tensor.is_some());
    assert!(dense_result.coordinate_blocks.is_empty());
    assert!(dense_result.mode_contractions.is_empty());
    assert!(block_result.tensor.is_none());
    assert_eq!(block_result.coordinate_blocks.len(), ndim);
    assert!(block_result.mode_contractions.is_empty());
    assert!(vec_result.tensor.is_none());
    assert!(vec_result.coordinate_blocks.is_empty());
    assert_eq!(vec_result.mode_contractions.len(), ndim);

    // The assembled energies are form-independent too.
    for other in [&block_result, &vec_result] {
        assert_eq!(other.energy, dense_result.energy);
        assert_eq!(other.repulsion_energy, dense_result.repulsion_energy);
        assert_eq!(other.d4_energy, dense_result.d4_energy);
        assert_eq!(other.electronic_energy, dense_result.electronic_energy);
    }

    let packed = dense_result.tensor.as_ref().unwrap();
    let dense = dense_result.dense_tensor().unwrap();
    assert_eq!(dense.len(), dense_third_len(ndim));

    let scale = packed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(scale > 1.0e-3, "the test tensor must be non-trivial");
    let tol = 1.0e-14 * scale;

    let mut worst_dense_vs_packed = 0.0_f64;
    let mut worst_dense_vs_block = 0.0_f64;
    let mut worst_block_vs_vec = 0.0_f64;
    for c in 0..ndim {
        let block = block_result.block(c).expect("every coordinate requested");
        let mode = &vec_result.mode_contractions[c];
        for a in 0..ndim {
            for b in 0..ndim {
                let from_packed = packed[third_index(ndim, a, b, c)];
                let from_dense = dense[dense_third_index(ndim, a, b, c)];
                worst_dense_vs_packed =
                    worst_dense_vs_packed.max((from_dense - from_packed).abs());
                worst_dense_vs_block = worst_dense_vs_block.max((from_dense - block[(a, b)]).abs());
                worst_block_vs_vec = worst_block_vs_vec.max((block[(a, b)] - mode[(a, b)]).abs());
            }
        }
    }

    println!("max |E^xyz| = {scale:.6e} Eh/bohr^3");
    println!("dense_tensor vs packed store  {worst_dense_vs_packed:.3e}");
    println!("dense vs block                {worst_dense_vs_block:.3e}");
    println!("block vs vec(e_c)             {worst_block_vs_vec:.3e}");

    // `dense_tensor` only re-lays-out the packed store: bit-identical.
    assert_eq!(
        worst_dense_vs_packed, 0.0,
        "dense_tensor must reproduce the packed store exactly"
    );
    // `block` IS `vec` against the unit vectors, through the same sink: bit-identical.
    assert_eq!(
        worst_block_vs_vec, 0.0,
        "the block form must be bit-identical to vec(e_c)"
    );
    // `dense` sums the same terms in a different order, so only round-off apart.
    assert!(
        worst_dense_vs_block <= tol,
        "dense and block disagree by {worst_dense_vs_block:.3e} (tolerance {tol:.3e})"
    );
}

#[test]
fn a_block_is_the_derivative_of_the_hessian_along_one_coordinate() {
    // A subset request must return exactly the slices of the full tensor it
    // names, in the order it names them, and must NOT be a full-tensor build in
    // disguise.
    let model = test_model();
    let system = water();
    let electronic = scc_only_reference(&system, &model);
    let options = all_blocks_options();
    let ndim = 3 * system.atoms.len();
    let wanted = vec![7usize, 0, 4];

    let dense_result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        options,
        &ThirdDerivativeRequest::dense(),
    )
    .unwrap();
    let packed = dense_result.tensor.as_ref().unwrap();
    let scale = packed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

    let blocks = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        options,
        &ThirdDerivativeRequest::block(wanted.clone()),
    )
    .unwrap();
    assert_eq!(blocks.block_coordinates, wanted);
    assert_eq!(blocks.coordinate_blocks.len(), wanted.len());
    assert!(blocks.block(2).is_none(), "unrequested coordinate");

    let mut worst = 0.0_f64;
    // `E_abc` is symmetric in `(a, b)` for fixed `c`, but the sink reaches the
    // two slots by different summation orders, so this is a round-off check,
    // not a bitwise one.
    let mut worst_asymmetry = 0.0_f64;
    for (slot, &c) in wanted.iter().enumerate() {
        let m = &blocks.coordinate_blocks[slot];
        assert_eq!(m.rows(), ndim);
        assert_eq!(m.cols(), ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                worst = worst.max((m[(a, b)] - packed[third_index(ndim, a, b, c)]).abs());
                worst_asymmetry = worst_asymmetry.max((m[(a, b)] - m[(b, a)]).abs());
            }
        }
    }
    println!("block subset vs full tensor {worst:.3e}");
    println!("block (a,b) asymmetry       {worst_asymmetry:.3e}");
    assert!(worst <= 1.0e-14 * scale, "block subset mismatch {worst:.3e}");
    assert!(
        worst_asymmetry <= 1.0e-14 * scale,
        "block matrices must be symmetric in (a, b): {worst_asymmetry:.3e}"
    );
}

// ------------------------------------------------------------- API guards

/// One request of each form, so a guard can be checked to fire identically for
/// all three.
fn every_form(ndim: usize) -> Vec<ThirdDerivativeRequest> {
    vec![
        ThirdDerivativeRequest::dense(),
        ThirdDerivativeRequest::block(vec![0usize]),
        ThirdDerivativeRequest::vec(vec![vec![1.0; ndim]]),
    ]
}

#[test]
fn the_molecular_only_guard_fires_identically_for_every_form() {
    let model = test_model();
    let system = water();
    let electronic = scc_only_reference(&system, &model);
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(9.0, 0.0, 0.0),
            Vec3::new(0.0, 9.0, 0.0),
            Vec3::new(0.0, 0.0, 9.0),
        ),
        [true, true, true],
    )
    .unwrap();
    let periodic = PeriodicSystem::new(system.atoms.clone(), Some(lattice));
    let ndim = 3 * periodic.atoms.len();

    let mut messages: Vec<String> = Vec::new();
    for request in every_form(ndim) {
        let form = request.form();
        let combined = compute_third_derivatives(
            &periodic,
            &model,
            &electronic,
            all_blocks_options(),
            &request,
        )
        .expect_err("a lattice must be rejected, whatever the output form");
        let classical = compute_classical_third_derivatives_with_options(
            &periodic,
            &model,
            None,
            ClassicalThirdDerivativeOptions::default(),
            &request,
        )
        .expect_err("a lattice must be rejected on the classical entry point too");
        assert_eq!(
            combined.to_string(),
            classical.to_string(),
            "the {} form must give the same molecular-only error on both entry points",
            form.as_str()
        );
        assert!(
            combined.to_string().contains("molecular only by design"),
            "unexpected message for the {} form: {combined}",
            form.as_str()
        );
        messages.push(combined.to_string());
    }
    assert!(
        messages.windows(2).all(|w| w[0] == w[1]),
        "the molecular-only error must not depend on the output form: {messages:?}"
    );
}

#[test]
fn the_closed_shell_and_integer_occupation_guards_fire_identically_for_every_form() {
    let model = test_model();
    let system = water();
    let reference = scc_only_reference(&system, &model);
    let ndim = 3 * system.atoms.len();

    let mut fractional = reference.clone();
    fractional.occupations[0] -= 0.25;
    let mut open_shell = reference.clone();
    open_shell.unpaired_electrons = 2;

    for (label, broken, needle) in [
        (
            "fractional occupations",
            &fractional,
            "require integer occupations",
        ),
        ("open shell", &open_shell, "closed-shell only"),
    ] {
        let mut messages: Vec<String> = Vec::new();
        for request in every_form(ndim) {
            let form = request.form();
            let err = compute_third_derivatives(
                &system,
                &model,
                broken,
                ThirdDerivativeOptions::electronic_only(),
                &request,
            )
            .expect_err("guard must fire");
            assert!(
                err.to_string().contains(needle),
                "unexpected {label} message for the {} form: {err}",
                form.as_str()
            );
            messages.push(err.to_string());
        }
        assert!(
            messages.windows(2).all(|w| w[0] == w[1]),
            "the {label} error must not depend on the output form: {messages:?}"
        );
    }
}

#[test]
fn the_dense_cap_is_stated_in_bytes_and_the_other_forms_have_none() {
    let model = test_model();
    let big = PeriodicSystem::new(
        (0..(MAX_FULL_TENSOR_NDIM / 3 + 1))
            .map(|i| Atom {
                z: 1,
                position: Vec3::new(4.0 * i as f64, 0.0, 0.0),
            })
            .collect(),
        None,
    );
    let ndim = 3 * big.atoms.len();
    assert!(ndim > MAX_FULL_TENSOR_NDIM);

    let err = compute_classical_third_derivatives_with_options(
        &big,
        &model,
        None,
        ClassicalThirdDerivativeOptions::default(),
        &ThirdDerivativeRequest::dense(),
    )
    .expect_err("3N above the cap must be rejected")
    .to_string();
    println!("cap error: {err}");
    // The whole point of the message is that it quotes the actual cost.
    assert!(err.contains("MiB"), "the cap error must quote bytes: {err}");
    assert!(err.contains("block form"), "and name the alternatives: {err}");
    assert!(err.contains("vec form"), "and name the alternatives: {err}");

    // Neither of the other two forms is capped: they are `3N x 3N` per entry.
    for request in [
        ThirdDerivativeRequest::block(vec![0usize, ndim - 1]),
        ThirdDerivativeRequest::vec(vec![vec![1.0; ndim]]),
    ] {
        let form = request.form();
        let result = compute_classical_third_derivatives_with_options(
            &big,
            &model,
            None,
            ClassicalThirdDerivativeOptions::default(),
            &request,
        )
        .unwrap_or_else(|e| panic!("the {} form must have no size cap: {e}", form.as_str()));
        assert_eq!(result.ndim, ndim);
    }
}

#[test]
fn malformed_block_and_vec_requests_are_rejected() {
    let model = test_model();
    let system = water();
    let ndim = 3 * system.atoms.len();
    let run = |request: ThirdDerivativeRequest| {
        compute_classical_third_derivatives_with_options(
            &system,
            &model,
            None,
            ClassicalThirdDerivativeOptions::default(),
            &request,
        )
    };
    assert!(
        run(ThirdDerivativeRequest::block(Vec::<usize>::new()))
            .unwrap_err()
            .to_string()
            .contains("at least one coordinate"),
        "an empty block request must be rejected"
    );
    assert!(
        run(ThirdDerivativeRequest::block(vec![ndim]))
            .unwrap_err()
            .to_string()
            .contains("out of range"),
        "an out-of-range block coordinate must be rejected"
    );
    assert!(
        run(ThirdDerivativeRequest::block(vec![1usize, 1]))
            .unwrap_err()
            .to_string()
            .contains("twice"),
        "a repeated block coordinate must be rejected"
    );
    assert!(
        run(ThirdDerivativeRequest::vec(Vec::new()))
            .unwrap_err()
            .to_string()
            .contains("at least one vector"),
        "an empty vec request must be rejected"
    );
    assert!(
        run(ThirdDerivativeRequest::vec(vec![vec![1.0; ndim + 1]]))
            .unwrap_err()
            .to_string()
            .contains("but 3N"),
        "a wrong-length mode vector must be rejected"
    );
}

#[test]
fn the_form_keyword_spellings_round_trip() {
    for name in ThirdDerivativeForm::NAMES {
        assert_eq!(ThirdDerivativeForm::parse(name).unwrap().as_str(), name);
    }
    assert!(ThirdDerivativeForm::parse("full").is_err());
    assert_eq!(
        ThirdDerivativeRequest::dense().form(),
        ThirdDerivativeForm::Dense
    );
    assert_eq!(
        ThirdDerivativeRequest::block(vec![0usize]).form(),
        ThirdDerivativeForm::Block
    );
    assert_eq!(
        ThirdDerivativeRequest::vec(vec![vec![0.0]]).form(),
        ThirdDerivativeForm::Vec
    );
}
