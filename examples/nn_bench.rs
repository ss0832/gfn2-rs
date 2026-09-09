// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB performance harness.
//!
//! Times the NN-xTB hot paths (`evaluate`, `head_gradients`, `gradient`) on a
//! small molecular reference, a mid-sized molecular reference and a periodic
//! reference, so an optimization can be reported as a measured before/after
//! instead of a guess. See `docs/nn_performance.md`.
//!
//! ```text
//! cargo run --release --example nn_bench -- --preset small --reps 5
//! GFN2_PROFILE=1 cargo run --release --example nn_bench -- --preset small --reps 1
//! ```
use gfn2_rs_core::electronic::ElectronicOptions;
use gfn2_rs_core::lattice::Lattice;
use gfn2_rs_core::math::{Mat3, Vec3};
use gfn2_rs_core::model::Gfn2PbcModel;
use gfn2_rs_core::native_gradient::NativeAnalyticGradientOptions;
use gfn2_rs_core::nn::calculator::NnCalculator;
use gfn2_rs_core::nn::heads::HeadStack;
use gfn2_rs_core::nn::mace::{MaceConfig, MaceEncoder};
use gfn2_rs_core::nn::overlay::LearnSchema;
use gfn2_rs_core::nn::rng::Pcg32;
use gfn2_rs_core::params::Gfn2Parameters;
use gfn2_rs_core::system::{Atom, PeriodicSystem};
use std::time::Instant;

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

fn preset(name: &str) -> MaceConfig {
    match name {
        "unified" => MaceConfig {
            layers: 4,
            l_max: 3,
            nu_max: 3,
            channels: 256,
            n_radial: 8,
            r_cut: 5.0 * ANGSTROM_TO_BOHR,
            envelope_p: 6,
            n_elements: 86,
        },
        "small" => MaceConfig {
            layers: 3,
            l_max: 2,
            nu_max: 3,
            channels: 64,
            n_radial: 8,
            r_cut: 5.0 * ANGSTROM_TO_BOHR,
            envelope_p: 6,
            n_elements: 86,
        },
        _ => MaceConfig::tiny(),
    }
}

/// A calculator with genuinely nonzero (but unsaturated) shifts, built
/// deterministically so timings are comparable across runs.
fn calculator(config: MaceConfig) -> NnCalculator {
    let base = Gfn2Parameters::bundled_gfn2().unwrap();
    let encoder = MaceEncoder::new(config).unwrap();
    let schema = LearnSchema::default_v050();
    let heads = HeadStack::new(encoder.descriptor_dim(), 128, schema.head_specs()).unwrap();
    let scales = schema.denorm_scales(&base).unwrap();
    let mut rng = Pcg32::new(20_260_822, 5);
    let mut weights = encoder.init_params(&mut rng).unwrap();
    heads.init_params(&mut weights, &mut rng).unwrap();
    let names: Vec<String> = weights
        .iter()
        .map(|(n, _)| n.to_string())
        .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
        .collect();
    for name in names {
        for v in weights.get_mut(&name).unwrap().as_mut_slice() {
            *v = rng.normal() * 0.05;
        }
    }
    NnCalculator {
        encoder,
        heads,
        schema,
        scales,
        weights,
        base,
        train_elements: None,
    }
}

fn molecule(spec: &[(u8, [f64; 3])]) -> PeriodicSystem {
    PeriodicSystem::new(
        spec.iter()
            .map(|&(z, p)| Atom {
                z,
                position: Vec3::new(
                    p[0] * ANGSTROM_TO_BOHR,
                    p[1] * ANGSTROM_TO_BOHR,
                    p[2] * ANGSTROM_TO_BOHR,
                ),
            })
            .collect(),
        None,
    )
}

fn water() -> PeriodicSystem {
    molecule(&[
        (8, [0.0, 0.0, 0.0]),
        (1, [0.9575, 0.0, 0.0]),
        (1, [-0.2399, 0.9273, 0.0]),
    ])
}

/// Ethanol dimer-ish 21-atom organic (two ethanols + a water), a
/// representative "~20 atoms" molecular reference.
fn medium() -> PeriodicSystem {
    let mut spec: Vec<(u8, [f64; 3])> = Vec::new();
    // n-butane backbone with explicit hydrogens plus an OH terminus: 20 atoms.
    let cc = 1.53_f64;
    let ch = 1.09_f64;
    for i in 0..5 {
        let x = i as f64 * cc * 0.866;
        let y = if i % 2 == 0 { 0.0 } else { cc * 0.5 };
        spec.push((6, [x, y, 0.0]));
        spec.push((1, [x, y + ch * 0.6, ch * 0.8]));
        spec.push((1, [x, y + ch * 0.6, -ch * 0.8]));
    }
    // terminal OH on the last carbon
    let x = 4.0 * cc * 0.866;
    let y = cc * 0.5;
    spec.push((8, [x + 1.41, y, 0.0]));
    spec.push((1, [x + 1.41 + 0.62, y + 0.78, 0.0]));
    // cap the first carbon
    spec.push((1, [-ch, 0.0, 0.0]));
    spec.push((1, [-0.4, -ch * 0.9, 0.0]));
    molecule(&spec)
}

/// A periodic Gamma reference: four H2 molecules in a cubic cell.
fn periodic() -> PeriodicSystem {
    let a = 7.0_f64 * ANGSTROM_TO_BOHR;
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.0, a, 0.0),
            Vec3::new(0.0, 0.0, a),
        ),
        [true, true, true],
    )
    .unwrap();
    let d = 0.74 * ANGSTROM_TO_BOHR;
    let mut atoms = Vec::new();
    for &(x, y, z) in &[
        (0.1, 0.1, 0.1),
        (0.6, 0.1, 0.4),
        (0.1, 0.6, 0.4),
        (0.6, 0.6, 0.1),
    ] {
        let base = Vec3::new(x * a, y * a, z * a);
        atoms.push(Atom { z: 1, position: base });
        atoms.push(Atom {
            z: 1,
            position: base + Vec3::new(d, 0.0, 0.0),
        });
    }
    PeriodicSystem::new(atoms, Some(lattice))
}

fn molecular_options() -> ElectronicOptions {
    let mut options = ElectronicOptions::default();
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    options.max_scf = 300;
    options
}

fn periodic_options() -> ElectronicOptions {
    let mut options = molecular_options();
    options.integral_cutoff = 20.0;
    options
}

fn grad_options(options: &ElectronicOptions) -> NativeAnalyticGradientOptions {
    NativeAnalyticGradientOptions {
        electronic: options.clone(),
        include_repulsion: true,
        include_scc: true,
        include_d4: options.enable_d4,
        include_aes: options.enable_aes_scf,
        scf_tolerance_cap: 1.0e-10,
        compute_stress: false,
    }
}

fn stats(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = v[0];
    let median = v[v.len() / 2];
    (min, median)
}

fn bench_case(label: &str, calc: &NnCalculator, system: &PeriodicSystem, reps: usize) {
    let template = Gfn2PbcModel::new(calc.base.clone());
    let options = if system.lattice.is_some() {
        periodic_options()
    } else {
        molecular_options()
    };
    let go = grad_options(&options);
    let mut t_eval = Vec::new();
    let mut t_head = Vec::new();
    let mut t_grad = Vec::new();
    let mut checksum = 0.0_f64;
    for _ in 0..reps {
        let t0 = Instant::now();
        let eval = match calc.evaluate(system, &template, &options) {
            Ok(e) => e,
            Err(e) => {
                println!("{label}: evaluate failed: {e}");
                return;
            }
        };
        t_eval.push(t0.elapsed().as_secs_f64() * 1e3);
        let t1 = Instant::now();
        let g = match calc.head_gradients(system, &template, &options, &eval) {
            Ok(g) => g,
            Err(e) => {
                println!("{label}: head_gradients failed: {e}");
                return;
            }
        };
        t_head.push(t1.elapsed().as_secs_f64() * 1e3);
        let t2 = Instant::now();
        let grad = match calc.gradient_with_head_gradients(system, &options, &eval, &go, &g) {
            Ok(v) => v,
            Err(e) => {
                println!("{label}: gradient failed: {e}");
                return;
            }
        };
        t_grad.push(t2.elapsed().as_secs_f64() * 1e3);
        checksum = eval.electronic.total_free;
        for v in &grad {
            checksum += v.x + v.y + v.z;
        }
    }
    let (e_min, e_med) = stats(t_eval);
    let (h_min, h_med) = stats(t_head);
    let (g_min, g_med) = stats(t_grad);
    println!(
        "{label:<22} natoms {:>3}  evaluate {:>9.2}/{:<9.2} head_grad {:>9.2}/{:<9.2} \
         gradient {:>9.2}/{:<9.2} ms (min/median)   checksum {:.12e}",
        system.atoms.len(),
        e_min,
        e_med,
        h_min,
        h_med,
        g_min,
        g_med,
        checksum
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut preset_name = "small".to_string();
    let mut reps = 5usize;
    let mut only: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                preset_name = args[i + 1].clone();
                i += 1;
            }
            "--reps" => {
                reps = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--only" => {
                only = Some(args[i + 1].clone());
                i += 1;
            }
            other => panic!("unknown argument {other:?}"),
        }
        i += 1;
    }
    let want = |name: &str| only.as_deref().is_none_or(|o| o == name);
    let _guard = gfn2_rs_core::profile::report_on_drop();
    let calc = calculator(preset(&preset_name));
    println!(
        "nn_bench: preset {preset_name} ({} tensors, {} scalars), reps {reps}",
        calc.weights.len(),
        calc.weights.n_scalars()
    );
    if want("water") {
        bench_case("water(molecular)", &calc, &water(), reps);
    }
    if want("c5oh") {
        bench_case("c5oh(molecular)", &calc, &medium(), reps);
    }
    if want("periodic") {
        bench_case("h2x4(periodic)", &calc, &periodic(), reps);
    }
}
