// SPDX-License-Identifier: GPL-3.0-or-later
//! Opt-in performance measurements for the relaxed (CPHF-response) Hessian.
//!
//! These are `#[ignore]`d benchmarks, not correctness gates: they exist so that
//! every optimization of `compute_hessian` has a reproducible before/after
//! number and a measured scaling exponent attached to it. Run them with
//!
//! ```text
//! cargo test --release --lib hessian::perf -- --ignored --nocapture --test-threads=1
//! ```
//!
//! and add `GFN2_PROFILE=1` to get the per-scope breakdown printed after every
//! system (the benchmark resets the profile registry between systems so each
//! table is that system's own).

use super::*;
use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::params::Gfn2Parameters;
use crate::system::Atom;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn param_path() -> PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

/// Cubic lattice of well-separated water molecules — the same generator the NN
/// analytic-Hessian scaling test uses, so the two measurements are comparable.
fn water_cluster(n: usize) -> PeriodicSystem {
    let mut atoms = Vec::new();
    let side = (n as f64).cbrt().ceil() as usize;
    let spacing = 5.6_f64;
    for k in 0..n {
        let (ix, iy, iz) = (k % side, (k / side) % side, k / (side * side));
        let o = Vec3::new(
            ix as f64 * spacing,
            iy as f64 * spacing,
            iz as f64 * spacing,
        );
        atoms.push(Atom { z: 8, position: o });
        atoms.push(Atom {
            z: 1,
            position: o + Vec3::new(1.78, 0.10, -0.05),
        });
        atoms.push(Atom {
            z: 1,
            position: o + Vec3::new(-0.55, 1.70, 0.08),
        });
    }
    PeriodicSystem::new(atoms, None)
}

fn bench_electronic_options() -> ElectronicOptions {
    let mut options = ElectronicOptions::default();
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    options
}

/// The exact `HessianOptions` the fully-analytic NN-xTB Hessian drives
/// `compute_hessian` with (`nn::hessian_analytic::fixed_parameter_hessian`).
fn bench_hessian_options(options: &ElectronicOptions) -> HessianOptions {
    HessianOptions {
        include_fixed_charge: true,
        include_d4: options.enable_d4,
        include_aes_frozen: options.enable_aes_scf,
        include_cphf_response: true,
        include_direct_pulay: true,
        mode: HessianMode::Analytic,
        electronic_options: Some(options.clone()),
        ..HessianOptions::default()
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1.0e3
}

struct BenchPoint {
    nat: usize,
    nao: usize,
    hessian_ms: f64,
}

/// Reproducible fingerprint of a Hessian, printed at full `f64` precision so a
/// before/after run of this benchmark shows immediately whether an optimization
/// moved any number and, if so, by how much.
fn fingerprint(hessian: &Matrix) -> (f64, f64, f64) {
    let mut sum = 0.0_f64;
    let mut frobenius = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for &v in hessian.as_slice() {
        sum += v;
        frobenius += v * v;
        max_abs = max_abs.max(v.abs());
    }
    (sum, frobenius.sqrt(), max_abs)
}

fn run_one(n_water: usize) -> Option<BenchPoint> {
    let params = Gfn2Parameters::from_file(param_path()).ok()?;
    let model = Gfn2PbcModel::new(params);
    let system = water_cluster(n_water);
    let electronic_options = bench_electronic_options();
    let electronic: ElectronicResult =
        run_electronic_core(&system, &model, electronic_options.clone()).ok()?;
    let hessian_options = bench_hessian_options(&electronic_options);
    // One untimed warm-up so lazily-initialized global tables (D4 reference
    // data, parameter caches) are not charged to the measurement.
    let warm = compute_hessian(
        &system,
        &model,
        &electronic,
        hessian_options.clone(),
    )
    .ok()?;
    assert!(matches!(warm.mode_used, HessianMode::Analytic));
    crate::profile::reset();
    let t0 = Instant::now();
    let measured = compute_hessian(&system, &model, &electronic, hessian_options).ok()?;
    let elapsed = t0.elapsed();
    let point = BenchPoint {
        nat: system.atoms.len(),
        nao: electronic.basis.len(),
        hessian_ms: ms(elapsed),
    };
    let (sum, frobenius, max_abs) = fingerprint(&measured.hessian);
    println!(
        "{:>4} atoms | {:>4} AO | compute_hessian(include_cphf_response) {:10.1} ms",
        point.nat, point.nao, point.hessian_ms
    );
    println!(
        "     fingerprint: sum={sum:+.17e} frobenius={frobenius:.17e} max_abs={max_abs:.17e}"
    );
    crate::profile::report();
    Some(point)
}

/// Log-log slope of `y` against the atom count between consecutive points.
fn fit_exponents(points: &[(usize, f64)]) -> Vec<(usize, usize, f64)> {
    points
        .windows(2)
        .map(|pair| {
            let (nat_a, y_a) = pair[0];
            let (nat_b, y_b) = pair[1];
            let slope = (y_b / y_a).ln() / (nat_b as f64 / nat_a as f64).ln();
            (nat_a, nat_b, slope)
        })
        .collect()
}

/// Scaling of the RELAXED analytic third derivatives — the `include_response`
/// path, which is where the CPHF machinery this module optimizes is actually
/// dominant (the fixed-density default has the response off entirely and is a
/// different, much cheaper calculation).
///
/// This lives here, next to the Hessian benchmark, because both drive the same
/// Gamma CPHF response: `third_derivatives::cphf3::Cphf3Context::build` solves
/// the identical `3N`-column system `compute_hessian` solves, so anything that
/// speeds up one speeds up the other, and the duplicate solve between them is
/// visible only when both are measured together.
///
/// Timed in-process (not process wall time) so SCF setup and binary startup are
/// excluded. SCC-only reference, as the `include_response` contract requires.
#[test]
#[ignore]
fn relaxed_third_derivative_scaling() {
    let Ok(params) = Gfn2Parameters::from_file(param_path()) else {
        println!("parameter file unavailable, skipped");
        return;
    };
    let model = Gfn2PbcModel::new(params);
    let mut points: Vec<(usize, f64)> = Vec::new();
    // 48 atoms (16 waters) is deliberately absent: at the measured exponent the
    // relaxed third derivative does not finish in a benchmark-sized budget
    // there, which is itself the headline result.
    for n_water in [1usize, 2, 4, 8] {
        let system = water_cluster(n_water);
        // `include_response` requires a reference SCF without D4/AES.
        let mut electronic_options = bench_electronic_options();
        electronic_options.enable_d4 = false;
        electronic_options.enable_d4_atm = false;
        electronic_options.enable_aes_scf = false;
        let Ok(electronic) = run_electronic_core(&system, &model, electronic_options) else {
            println!("{n_water} water: SCF failed, skipped");
            return;
        };
        let mut options = crate::third_derivatives::ThirdDerivativeOptions::electronic_only();
        options.electronic.include_response = true;
        let request = crate::third_derivatives::ThirdDerivativeRequest::dense();
        crate::profile::reset();
        let t0 = Instant::now();
        let Ok(_) = crate::third_derivatives::compute_third_derivatives(
            &system,
            &model,
            &electronic,
            options,
            &request,
        ) else {
            println!("{} atoms: third derivatives failed", system.atoms.len());
            return;
        };
        let elapsed = ms(t0.elapsed());
        println!(
            "{:>4} atoms | {:>4} AO | relaxed third derivatives {:12.1} ms",
            system.atoms.len(),
            electronic.basis.len(),
            elapsed
        );
        // Per-system breakdown, so it is visible how much of this is the Gamma
        // CPHF machinery shared with `compute_hessian` (`cphf.gamma_cartesian.*`)
        // versus the third-derivative assembly's own terms.
        crate::profile::report();
        points.push((system.atoms.len(), elapsed));
    }
    println!();
    println!("measured scaling of the relaxed third derivatives:");
    for (nat_a, nat_b, slope) in fit_exponents(&points) {
        println!("  {nat_a:>3} -> {nat_b:>3} atoms : exponent {slope:.2}");
    }
}

/// Scaling of the analytic D4 Hessian block on its own (pair chain, three-body
/// ATM chain, and the coordination jets they share).
///
/// The three-body ATM second derivative is the one structurally quartic piece
/// of the Hessian: the triple loop is `O(N * n_neigh^2)`, and with a fixed
/// cutoff `n_neigh` itself grows with the density of the system, so this is
/// where an `N^4` would show up. The Hessian path caps the ATM cutoff at
/// [`D4_ATM_HESSIAN_CUTOFF`] (20 bohr, versus the 40 bohr the energy/gradient
/// use), which is what keeps it affordable; this benchmark is the measurement
/// that justifies the cap.
#[test]
#[ignore]
fn d4_hessian_block_scaling() {
    let Ok(params) = Gfn2Parameters::from_file(param_path()) else {
        println!("parameter file unavailable, skipped");
        return;
    };
    let model = Gfn2PbcModel::new(params);
    let mut points: Vec<(usize, f64, f64)> = Vec::new();
    // The D4 block alone is cheap enough to push to 48 atoms, which is where a
    // quartic term starts to separate from a cubic one.
    for n_water in [1usize, 4, 8, 16] {
        let system = water_cluster(n_water);
        let electronic_options = bench_electronic_options();
        let Ok(electronic) = run_electronic_core(&system, &model, electronic_options) else {
            println!("{n_water} water: SCF failed, skipped");
            return;
        };
        let mut d4_options = crate::dispersion::default_d4_options_from_system(&system);
        d4_options.enabled = true;
        d4_options.native_reference_enabled = true;
        // Exactly what `classical_hessian` hands the block on the analytic path.
        d4_options.atm_cutoff = d4_atm_hessian_cutoff(d4_options.atm_cutoff);
        // Warm-up so the D4 reference tables are not charged to the measurement.
        let _ = d4_hessian_analytic(&system, &model, &electronic.atomic_charges, d4_options);
        let mut with_atm = d4_options;
        with_atm.atm_enabled = true;
        let mut without_atm = d4_options;
        without_atm.atm_enabled = false;
        let t0 = Instant::now();
        let _ = d4_hessian_analytic(&system, &model, &electronic.atomic_charges, with_atm).unwrap();
        let total = ms(t0.elapsed());
        let t1 = Instant::now();
        let _ =
            d4_hessian_analytic(&system, &model, &electronic.atomic_charges, without_atm).unwrap();
        let pair_only = ms(t1.elapsed());
        println!(
            "{:>4} atoms | D4 Hessian total {:9.2} ms | pair+CN {:9.2} ms | ATM {:9.2} ms",
            system.atoms.len(),
            total,
            pair_only,
            total - pair_only
        );
        points.push((system.atoms.len(), total, (total - pair_only).max(1.0e-6)));
    }
    println!();
    println!("measured D4 Hessian scaling (log-log slope in the atom count):");
    for pair in points.windows(2) {
        let (nat_a, total_a, atm_a) = pair[0];
        let (nat_b, total_b, atm_b) = pair[1];
        let ratio = (nat_b as f64 / nat_a as f64).ln();
        println!(
            "  {:>3} -> {:>3} atoms : total exponent {:.2} | ATM exponent {:.2}",
            nat_a,
            nat_b,
            (total_b / total_a).ln() / ratio,
            (atm_b / atm_a).ln() / ratio
        );
    }
}

/// Wall-clock cost and measured scaling exponent of the fully-analytic relaxed
/// Hessian on water, a 12-atom water cluster and a 24-atom water cluster.
///
/// The exponent is the local log-log slope between consecutive sizes; a value
/// above 3 means the step grows faster than the O(N^3) diagonalization the rest
/// of the code is bounded by, which is what matters for the large training
/// molecules.
#[test]
#[ignore]
fn relaxed_hessian_scaling() {
    let mut points = Vec::new();
    // 6 / 12 / 24 / 48 atoms: the grid the training set's molecule sizes sit
    // on, and wide enough for a fitted exponent to separate a quartic term from
    // the cubic bulk.
    for n_water in [1usize, 2, 4, 8, 16] {
        match run_one(n_water) {
            Some(point) => points.push(point),
            None => {
                println!("{n_water} water: setup failed (missing parameter file?), skipped");
                return;
            }
        }
    }
    println!();
    println!("measured scaling of compute_hessian (log-log slope in the atom count):");
    for pair in points.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let slope = (b.hessian_ms / a.hessian_ms).ln() / (b.nat as f64 / a.nat as f64).ln();
        println!(
            "  {:>3} -> {:>3} atoms : {:8.1} ms -> {:8.1} ms   exponent {:.2}",
            a.nat, b.nat, a.hessian_ms, b.hessian_ms, slope
        );
    }
}
