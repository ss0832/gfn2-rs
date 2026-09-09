// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::{
    native_analytic_gradient, run_electronic_core, Cutoffs, ElectronicOptions, ElectronicResult,
    EwaldOptions, Gfn2Error, Gfn2Parameters, Gfn2PbcModel, NativeAnalyticGradientOptions,
    PeriodicSystem, Result, Vec3, AUTO_NPRIM, GFN2_PARAM_ENV,
};
use std::{env, fs};

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;
const BOHR_TO_ANGSTROM: f64 = 1.0 / ANGSTROM_TO_BOHR;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse(env::args().skip(1).collect())?;
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let params = Gfn2Parameters::load(param_arg)?;
    let mut system = PeriodicSystem::from_xyz_file(&cli.xyz_path)?;
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }

    let model = build_model(params, &cli, &system);
    let is_pbc_input = system.lattice.is_some();
    let use_line_search = cli.line_search.unwrap_or(!is_pbc_input);
    let mut electronic = electronic_options(&cli, is_pbc_input);

    let mut trace = String::from(
        "iter\ttotal_Eh\tdE_Eh\tgrad_rms_Eh_per_bohr\tgrad_max_component_Eh_per_bohr\tgrad_max_norm_Eh_per_bohr\taccepted_step_bohr\tline_search_trials\tscf_iterations\tscf_converged\n",
    );
    println!("# water_cluster_opt native analytic gradient");
    println!("iter total_Eh dE_Eh grad_rms grad_max_component grad_max_norm accepted_step_bohr ls_trials scf_iterations scf_converged");
    println!("# optimizer {} project_translation={} line_search={} adaptive_step={} armijo={:.3e} scf_diis={} diis_size={} diis_period={} gradient_polish={} gradient_scf_tol={:.3e} line_search_polish={} line_search_scf_tol={:.3e}", if cli.cg { "PR+CG" } else { "steepest-descent" }, cli.project_translation, use_line_search, cli.adaptive_step, cli.armijo, cli.scf_diis, cli.diis_size, cli.diis_period, cli.gradient_polish, cli.gradient_scf_tol, cli.line_search_polish, cli.line_search_scf_tol);
    println!("# pbc_fast_profile={} d4_atm={} d4_atm_workers={} cutoffs(rep/scc/cn/d4/aes/int)=({:.3},{:.3},{:.3},{:.3},{:.3},{:.3}) ewald(alpha/real/recip)=({:.6},{:.3},{:.3})",
        cli.fast_pbc && system.lattice.is_some(),
        effective_d4_atm_enabled(&cli),
        effective_d4_atm_workers(&cli, system.lattice.is_some()),
        model.cutoffs.repulsion, model.cutoffs.scc_short_range, model.cutoffs.coordination, model.cutoffs.d4, model.cutoffs.aes, model.cutoffs.integral,
        model.ewald.alpha, model.ewald.real_cutoff, model.ewald.reciprocal_cutoff);
    println!(
        "# integral_screening={:.3e} pbc_energy_guess_reuse={} accepted_trial_guess_reuse={}",
        electronic.integral_screening, cli.reuse_scf_guess, cli.reuse_scf_guess
    );

    let mut previous_energy = None;
    let mut previous_opt_gradient: Option<Vec<Vec3>> = None;
    let mut previous_direction: Option<Vec<Vec3>> = None;
    let mut last = None;
    let mut current_max_displ = cli.max_displ;
    for iter in 0..=cli.max_iter {
        let ng = native_analytic_gradient(
            &system,
            &model,
            NativeAnalyticGradientOptions {
                electronic: electronic.clone(),
                include_repulsion: true,
                include_scc: true,
                include_d4: cli.d4,
                include_aes: cli.aes,
                scf_tolerance_cap: cli.gradient_scf_tol,
                compute_stress: false,
            },
        )?;
        let (grad_rms, grad_max_norm) = gradient_stats(&ng.gradient);
        let de = previous_energy
            .map(|e0| ng.total_energy - e0)
            .unwrap_or(0.0);
        let scf_iter = ng.electronic_result.iterations;
        let scf_converged = ng.electronic_result.converged;
        if cli.adaptive_step && !use_line_search && iter > 0 {
            if de > 0.0 {
                current_max_displ = (0.5 * current_max_displ).max(cli.min_displ);
                previous_direction = None;
            } else if de < -1.0e-5 {
                current_max_displ = (1.15 * current_max_displ).min(cli.max_displ);
            }
        }
        if cli.reuse_scf_guess {
            electronic.initial_atomic_charges = Some(ng.electronic_result.atomic_charges.clone());
            electronic.initial_shell_charges = Some(ng.electronic_result.shell_charges.clone());
            electronic.initial_multipoles = Some(ng.electronic_result.multipoles.clone());
            electronic.initial_spin_shell_magnetizations =
                Some(ng.electronic_result.spin_shell_magnetizations.clone());
        }

        if ng.max_gradient <= cli.grad_tol || iter == cli.max_iter {
            print_trace_row(
                iter,
                ng.total_energy,
                de,
                grad_rms,
                ng.max_gradient,
                grad_max_norm,
                0.0,
                0,
                scf_iter,
                scf_converged,
            );
            push_trace_row(
                &mut trace,
                iter,
                ng.total_energy,
                de,
                grad_rms,
                ng.max_gradient,
                grad_max_norm,
                0.0,
                0,
                scf_iter,
                scf_converged,
            );
            last = Some((
                ng.total_energy,
                grad_rms,
                ng.max_gradient,
                grad_max_norm,
                scf_iter,
                scf_converged,
            ));
            if ng.max_gradient <= cli.grad_tol {
                println!(
                    "# converged: grad_max_component <= {:.6e} Eh/bohr",
                    cli.grad_tol
                );
            } else {
                println!("# stopped: reached max_iter={}", cli.max_iter);
            }
            break;
        }

        let opt_gradient = if cli.project_translation {
            remove_translation_component(&ng.gradient)
        } else {
            ng.gradient.clone()
        };
        let direction = if cli.cg {
            conjugate_gradient_direction(
                &opt_gradient,
                previous_opt_gradient.as_deref(),
                previous_direction.as_deref(),
                cli.cg_beta_max,
            )
        } else {
            steepest_descent_direction(&opt_gradient)
        };
        let line = if use_line_search {
            line_search_direction(
                &system,
                &model,
                &electronic,
                ng.total_energy,
                &opt_gradient,
                &direction,
                current_max_displ,
                cli.min_displ,
                cli.armijo,
                cli.max_line_search,
                cli.line_search_scf_tol,
                cli.line_search_polish,
            )?
        } else {
            fixed_step_direction(&system, &opt_gradient, &direction, current_max_displ)?
        };
        if cli.reuse_scf_guess {
            if let Some(ref accepted_result) = line.electronic_result {
                update_electronic_guess(&mut electronic, accepted_result);
            }
        }
        print_trace_row(
            iter,
            ng.total_energy,
            de,
            grad_rms,
            ng.max_gradient,
            grad_max_norm,
            line.accepted_step,
            line.trials,
            scf_iter,
            scf_converged,
        );
        push_trace_row(
            &mut trace,
            iter,
            ng.total_energy,
            de,
            grad_rms,
            ng.max_gradient,
            grad_max_norm,
            line.accepted_step,
            line.trials,
            scf_iter,
            scf_converged,
        );
        previous_energy = Some(ng.total_energy);
        previous_opt_gradient = Some(opt_gradient);
        previous_direction = Some(direction);
        system = line.system;
    }

    if let Some(parent) = std::path::Path::new(&cli.out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if let Some(parent) = std::path::Path::new(&cli.trace_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let (energy, grad_rms, grad_max_component, grad_max_norm, scf_iter, scf_converged) = last
        .ok_or_else(|| {
            Gfn2Error::InvalidInput("optimization did not evaluate any structure".to_string())
        })?;
    write_xyz_angstrom(
        &cli.out_path,
        &system,
        energy,
        grad_rms,
        grad_max_component,
        grad_max_norm,
        scf_iter,
        scf_converged,
    )?;
    fs::write(&cli.trace_path, trace)?;
    print_distances_angstrom(&system);
    println!("# wrote final_xyz {}", cli.out_path);
    println!("# wrote trace {}", cli.trace_path);
    Ok(())
}

fn electronic_options(cli: &Cli, is_pbc: bool) -> ElectronicOptions {
    let mut opts = ElectronicOptions::default();
    opts.charge = cli.charge;
    opts.unpaired_electrons = Some(cli.uhf);
    opts.max_scf = cli.max_scf.max(80);
    opts.charge_tolerance = cli.scf_tol;
    opts.final_polish_iterations = cli.gradient_polish;
    opts.mixing = cli.mix;
    opts.scf_adaptive_mixing = cli.adaptive_scf;
    opts.scf_min_mixing = cli.min_mix;
    opts.scf_max_mixing = cli.max_mix;
    opts.scf_diis = cli.scf_diis;
    opts.scf_diis_start = cli.diis_start;
    opts.scf_diis_size = cli.diis_size;
    opts.scf_diis_period = cli.diis_period;
    opts.scf_diis_restart_factor = cli.diis_restart_factor;
    opts.nprim = AUTO_NPRIM;
    opts.allow_native_d4_reference = true;
    opts.enable_d4 = cli.d4;
    opts.enable_d4_atm = effective_d4_atm_enabled(cli);
    opts.d4_atm_workers = effective_d4_atm_workers(cli, is_pbc);
    opts.enable_aes_scf = cli.aes;
    let pbc_fast = cli.fast_pbc && is_pbc;
    opts.integral_screening = cli.integral_screening;
    opts.integral_cutoff = cli
        .integral_cutoff
        .unwrap_or(if pbc_fast { 18.0 } else { 30.0 });
    opts.coordination_cutoff =
        cli.coordination_cutoff
            .unwrap_or(if pbc_fast { 20.0 } else { 30.0 });
    opts.d4_cutoff = cli.d4_cutoff.unwrap_or(if pbc_fast { 25.0 } else { 0.0 });
    opts.d4_atm_cutoff = cli.d4_atm_cutoff.unwrap_or(0.0);
    opts.d4_cn_cutoff = cli.d4_cn_cutoff.unwrap_or(opts.coordination_cutoff);
    opts.aes_cutoff = cli.aes_cutoff.unwrap_or(if pbc_fast { 20.0 } else { 0.0 });
    opts
}

fn build_model(params: Gfn2Parameters, cli: &Cli, system: &PeriodicSystem) -> Gfn2PbcModel {
    let is_pbc = system.lattice.is_some();
    let pbc_fast = cli.fast_pbc && is_pbc;
    let mut cutoffs = Cutoffs::default();
    if pbc_fast {
        cutoffs.repulsion = 25.0;
        cutoffs.scc_short_range = 20.0;
        cutoffs.coordination = 20.0;
        cutoffs.d4 = 25.0;
        cutoffs.aes = 20.0;
        cutoffs.integral = 18.0;
    }
    if let Some(v) = cli.repulsion_cutoff {
        cutoffs.repulsion = v;
    }
    if let Some(v) = cli.scc_cutoff {
        cutoffs.scc_short_range = v;
    }
    if let Some(v) = cli.coordination_cutoff {
        cutoffs.coordination = v;
    }
    if let Some(v) = cli.d4_cutoff {
        cutoffs.d4 = v;
    }
    if let Some(v) = cli.aes_cutoff {
        cutoffs.aes = v;
    }
    if let Some(v) = cli.integral_cutoff {
        cutoffs.integral = v;
    }
    let mut model = Gfn2PbcModel::new(params).with_cutoffs(cutoffs);
    if let Some(real) = cli.ewald_real_cutoff {
        let accuracy = cli
            .ewald_accuracy
            .unwrap_or(if pbc_fast { 1.0e-8 } else { 1.0e-12 });
        model = model.with_ewald(EwaldOptions::from_accuracy(real, accuracy));
    } else if pbc_fast {
        model = model.with_ewald(EwaldOptions::from_accuracy(
            cutoffs.scc_short_range.max(12.0),
            cli.ewald_accuracy.unwrap_or(1.0e-8),
        ));
    } else if let Some(accuracy) = cli.ewald_accuracy {
        model = model.with_ewald(EwaldOptions::from_accuracy(
            cutoffs.scc_short_range,
            accuracy,
        ));
    }
    model
}

fn effective_d4_atm_enabled(cli: &Cli) -> bool {
    cli.d4_atm.unwrap_or(true)
}

fn effective_d4_atm_workers(cli: &Cli, is_pbc: bool) -> usize {
    if let Some(v) = cli.d4_atm_workers {
        return v;
    }
    if !is_pbc {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(8).max(1))
        .unwrap_or(1)
}

#[derive(Clone, Debug)]
struct LineSearchResult {
    system: PeriodicSystem,
    accepted_step: f64,
    trials: usize,
    electronic_result: Option<ElectronicResult>,
}

fn line_search_direction(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicOptions,
    energy: f64,
    gradient: &[Vec3],
    direction: &[Vec3],
    max_displ: f64,
    min_displ: f64,
    armijo: f64,
    max_trials: usize,
    line_search_scf_tol: f64,
    line_search_polish: usize,
) -> Result<LineSearchResult> {
    if gradient.len() != direction.len() || gradient.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "optimizer gradient/direction dimension mismatch".to_string(),
        ));
    }
    let dir_max_norm = vector_max_norm(direction);
    if dir_max_norm <= 0.0 {
        let mut opts = electronic.clone();
        opts.final_polish_iterations = line_search_polish.max(1);
        let electronic_result = run_electronic_core(system, model, opts)?;
        return Ok(LineSearchResult {
            system: system.clone(),
            accepted_step: 0.0,
            trials: 0,
            electronic_result: Some(electronic_result),
        });
    }
    let mut scaled_direction = direction.to_vec();
    let scale = max_displ / dir_max_norm;
    for d in &mut scaled_direction {
        *d = *d * scale;
    }
    let mut directional_derivative = vector_dot(gradient, &scaled_direction);
    if directional_derivative >= 0.0 {
        // Numerical loss of conjugacy or a bad previous direction.  Reset to steepest descent.
        scaled_direction = steepest_descent_direction(gradient);
        let sd_max = vector_max_norm(&scaled_direction);
        if sd_max <= 0.0 {
            let mut opts = electronic.clone();
            opts.final_polish_iterations = line_search_polish.max(1);
            let electronic_result = run_electronic_core(system, model, opts)?;
            return Ok(LineSearchResult {
                system: system.clone(),
                accepted_step: 0.0,
                trials: 0,
                electronic_result: Some(electronic_result),
            });
        }
        let sd_scale = max_displ / sd_max;
        for d in &mut scaled_direction {
            *d = *d * sd_scale;
        }
        directional_derivative = vector_dot(gradient, &scaled_direction);
    }
    if directional_derivative >= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "optimizer direction is not downhill".to_string(),
        ));
    }

    let c1 = armijo.clamp(1.0e-8, 1.0e-2);
    let mut alpha = 1.0_f64;
    for trial_idx in 0..max_trials.max(1) {
        let accepted_step = max_displ * alpha;
        if accepted_step < min_displ {
            break;
        }
        let mut trial = system.clone();
        for (atom, step) in trial.atoms.iter_mut().zip(scaled_direction.iter()) {
            atom.position += *step * alpha;
        }
        let trial_result = evaluate_energy_result(
            &trial,
            model,
            electronic,
            line_search_scf_tol,
            line_search_polish,
        )?;
        if trial_result.total_energy <= energy + c1 * alpha * directional_derivative {
            return Ok(LineSearchResult {
                system: trial,
                accepted_step,
                trials: trial_idx + 1,
                electronic_result: Some(trial_result),
            });
        }
        alpha *= 0.5;
    }
    Err(Gfn2Error::InvalidInput(format!(
        "line search failed to lower energy below {:.12} Eh with min_displ {:.3e} bohr",
        energy, min_displ
    )))
}

fn fixed_step_direction(
    system: &PeriodicSystem,
    gradient: &[Vec3],
    direction: &[Vec3],
    max_displ: f64,
) -> Result<LineSearchResult> {
    if gradient.len() != direction.len() || gradient.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "optimizer gradient/direction dimension mismatch".to_string(),
        ));
    }
    let mut scaled_direction = direction.to_vec();
    if vector_dot(gradient, &scaled_direction) >= 0.0 {
        scaled_direction = steepest_descent_direction(gradient);
    }
    let dir_max_norm = vector_max_norm(&scaled_direction);
    if dir_max_norm <= 0.0 {
        return Ok(LineSearchResult {
            system: system.clone(),
            accepted_step: 0.0,
            trials: 0,
            electronic_result: None,
        });
    }
    let scale = max_displ / dir_max_norm;
    let mut trial = system.clone();
    for (atom, step) in trial.atoms.iter_mut().zip(scaled_direction.iter()) {
        atom.position += *step * scale;
    }
    Ok(LineSearchResult {
        system: trial,
        accepted_step: max_displ,
        trials: 0,
        electronic_result: None,
    })
}

fn steepest_descent_direction(gradient: &[Vec3]) -> Vec<Vec3> {
    gradient.iter().map(|&g| -g).collect()
}

fn conjugate_gradient_direction(
    gradient: &[Vec3],
    previous_gradient: Option<&[Vec3]>,
    previous_direction: Option<&[Vec3]>,
    beta_max: f64,
) -> Vec<Vec3> {
    let mut direction = steepest_descent_direction(gradient);
    if let (Some(g0), Some(d0)) = (previous_gradient, previous_direction) {
        if g0.len() == gradient.len() && d0.len() == gradient.len() {
            let gg0 = vector_dot(g0, g0);
            if gg0 > 1.0e-30 {
                let mut gy = 0.0;
                for (g, old) in gradient.iter().zip(g0.iter()) {
                    gy += g.dot(*g - *old);
                }
                let beta = (gy / gg0).max(0.0).min(beta_max.max(0.0));
                for (d, old_d) in direction.iter_mut().zip(d0.iter()) {
                    *d += *old_d * beta;
                }
                let gd = vector_dot(gradient, &direction);
                let gn = vector_dot(gradient, gradient).sqrt();
                let dn = vector_dot(&direction, &direction).sqrt();
                if gd >= -1.0e-12 * gn.max(1.0) * dn.max(1.0) {
                    direction = steepest_descent_direction(gradient);
                }
            }
        }
    }
    direction
}

fn remove_translation_component(gradient: &[Vec3]) -> Vec<Vec3> {
    if gradient.is_empty() {
        return Vec::new();
    }
    let mut mean = Vec3::zero();
    for &g in gradient {
        mean += g;
    }
    mean = mean / gradient.len() as f64;
    gradient.iter().map(|&g| g - mean).collect()
}

fn vector_dot(a: &[Vec3], b: &[Vec3]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x.dot(y)).sum()
}

fn vector_max_norm(v: &[Vec3]) -> f64 {
    v.iter().map(|x| x.norm()).fold(0.0, f64::max)
}

fn evaluate_energy_result(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicOptions,
    line_search_scf_tol: f64,
    line_search_polish: usize,
) -> Result<ElectronicResult> {
    let mut opts = electronic.clone();
    if line_search_scf_tol.is_finite() && line_search_scf_tol > 0.0 {
        opts.charge_tolerance = opts.charge_tolerance.max(line_search_scf_tol);
    }
    opts.final_polish_iterations = line_search_polish.max(1);
    run_electronic_core(system, model, opts)
}

fn update_electronic_guess(electronic: &mut ElectronicOptions, result: &ElectronicResult) {
    electronic.initial_atomic_charges = Some(result.atomic_charges.clone());
    electronic.initial_shell_charges = Some(result.shell_charges.clone());
    electronic.initial_multipoles = Some(result.multipoles.clone());
    electronic.initial_spin_shell_magnetizations = Some(result.spin_shell_magnetizations.clone());
}

fn gradient_stats(gradient: &[Vec3]) -> (f64, f64) {
    if gradient.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut max_norm = 0.0;
    for g in gradient {
        let norm = g.norm();
        sum += norm * norm;
        if norm > max_norm {
            max_norm = norm;
        }
    }
    ((sum / gradient.len() as f64).sqrt(), max_norm)
}

fn print_trace_row(
    iter: usize,
    energy: f64,
    de: f64,
    grad_rms: f64,
    grad_max_component: f64,
    grad_max_norm: f64,
    step: f64,
    line_search_trials: usize,
    scf_iter: usize,
    scf_converged: bool,
) {
    println!(
        "{iter:>4} {energy:>18.12} {de:>14.6e} {grad_rms:>14.6e} {grad_max_component:>14.6e} {grad_max_norm:>14.6e} {step:>14.6e} {line_search_trials:>3} {scf_iter:>5} {scf_converged}",
    );
}

fn push_trace_row(
    trace: &mut String,
    iter: usize,
    energy: f64,
    de: f64,
    grad_rms: f64,
    grad_max_component: f64,
    grad_max_norm: f64,
    step: f64,
    line_search_trials: usize,
    scf_iter: usize,
    scf_converged: bool,
) {
    trace.push_str(&format!(
        "{iter}\t{energy:.12}\t{de:.6e}\t{grad_rms:.6e}\t{grad_max_component:.6e}\t{grad_max_norm:.6e}\t{step:.6e}\t{line_search_trials}\t{scf_iter}\t{scf_converged}\n",
    ));
}

fn print_distances_angstrom(system: &PeriodicSystem) {
    println!("# final_distances_angstrom");
    for i in 0..system.atoms.len() {
        for j in (i + 1)..system.atoms.len() {
            let zi = system.atoms[i].z;
            let zj = system.atoms[j].z;
            if zi == 8 || zj == 8 {
                let r =
                    (system.atoms[i].position - system.atoms[j].position).norm() * BOHR_TO_ANGSTROM;
                if r < 3.5 {
                    println!("# pair {:>2}-{:>2} Z{}-Z{} {:.6}", i + 1, j + 1, zi, zj, r);
                }
            }
        }
    }
}

#[inline]
fn pbc_token(v: bool) -> &'static str {
    if v {
        "T"
    } else {
        "F"
    }
}

fn write_xyz_angstrom(
    path: &str,
    system: &PeriodicSystem,
    energy: f64,
    grad_rms: f64,
    grad_max_component: f64,
    grad_max_norm: f64,
    scf_iter: usize,
    scf_converged: bool,
) -> Result<()> {
    let mut out = String::new();
    out.push_str(&format!("{}\n", system.atoms.len()));
    if let Some(lattice) = &system.lattice {
        let a = lattice.cell.col[0] * BOHR_TO_ANGSTROM;
        let b = lattice.cell.col[1] * BOHR_TO_ANGSTROM;
        let c = lattice.cell.col[2] * BOHR_TO_ANGSTROM;
        out.push_str(&format!(
            "Lattice=\"{:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}\" pbc=\"{} {} {}\" native_analytic_gradient total_Eh={energy:.12} grad_rms={grad_rms:.6e} grad_max_component={grad_max_component:.6e} grad_max_norm={grad_max_norm:.6e} scf_iterations={scf_iter} scf_converged={scf_converged}\n",
            a.x, a.y, a.z,
            b.x, b.y, b.z,
            c.x, c.y, c.z,
            pbc_token(lattice.periodic[0]),
            pbc_token(lattice.periodic[1]),
            pbc_token(lattice.periodic[2]),
        ));
    } else {
        out.push_str(&format!(
            "native_analytic_gradient total_Eh={energy:.12} grad_rms={grad_rms:.6e} grad_max_component={grad_max_component:.6e} grad_max_norm={grad_max_norm:.6e} scf_iterations={scf_iter} scf_converged={scf_converged}\n"
        ));
    }
    for atom in &system.atoms {
        let sym = gfn2_rs::z_to_symbol(atom.z).unwrap_or("X");
        let p = atom.position * BOHR_TO_ANGSTROM;
        out.push_str(&format!(
            "{sym:<2} {:>14.8} {:>14.8} {:>14.8}\n",
            p.x, p.y, p.z
        ));
    }
    fs::write(path, out)?;
    Ok(())
}

#[derive(Clone, Debug)]
struct Cli {
    param_path: String,
    xyz_path: String,
    out_path: String,
    trace_path: String,
    angstrom: bool,
    charge: f64,
    uhf: usize,
    max_scf: usize,
    scf_tol: f64,
    mix: f64,
    min_mix: f64,
    max_mix: f64,
    adaptive_scf: bool,
    scf_diis: bool,
    diis_start: usize,
    diis_size: usize,
    diis_period: usize,
    diis_restart_factor: f64,
    gradient_polish: usize,
    gradient_scf_tol: f64,
    line_search_scf_tol: f64,
    line_search_polish: usize,
    reuse_scf_guess: bool,
    max_iter: usize,
    max_displ: f64,
    min_displ: f64,
    grad_tol: f64,
    d4: bool,
    d4_atm: Option<bool>,
    d4_atm_workers: Option<usize>,
    aes: bool,
    fast_pbc: bool,
    repulsion_cutoff: Option<f64>,
    scc_cutoff: Option<f64>,
    coordination_cutoff: Option<f64>,
    integral_cutoff: Option<f64>,
    integral_screening: f64,
    aes_cutoff: Option<f64>,
    d4_cutoff: Option<f64>,
    d4_atm_cutoff: Option<f64>,
    d4_cn_cutoff: Option<f64>,
    ewald_real_cutoff: Option<f64>,
    ewald_accuracy: Option<f64>,
    cg: bool,
    cg_beta_max: f64,
    armijo: f64,
    max_line_search: usize,
    line_search: Option<bool>,
    project_translation: bool,
    adaptive_step: bool,
}

impl Cli {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut cli = Self {
            param_path: String::new(),
            xyz_path: "examples/water_dimer_distorted.xyz".to_string(),
            out_path: "results/water_dimer_optimized_native_gradient.xyz".to_string(),
            trace_path: "results/water_dimer_optimization_native_gradient.tsv".to_string(),
            angstrom: true,
            charge: 0.0,
            uhf: 0,
            max_scf: 200,
            scf_tol: 1.0e-8,
            mix: 0.35,
            min_mix: 0.05,
            max_mix: 0.50,
            adaptive_scf: true,
            scf_diis: true,
            diis_start: 2,
            diis_size: 12,
            diis_period: 1,
            diis_restart_factor: 6.0,
            gradient_polish: 2,
            gradient_scf_tol: 1.0e-8,
            line_search_scf_tol: 1.0e-7,
            line_search_polish: 1,
            reuse_scf_guess: true,
            max_iter: 24,
            max_displ: 0.04,
            min_displ: 1.0e-5,
            grad_tol: 5.0e-4,
            d4: true,
            d4_atm: None,
            d4_atm_workers: None,
            aes: true,
            fast_pbc: false,
            repulsion_cutoff: None,
            scc_cutoff: None,
            coordination_cutoff: None,
            integral_cutoff: None,
            integral_screening: 1.0e-14,
            aes_cutoff: None,
            d4_cutoff: None,
            d4_atm_cutoff: None,
            d4_cn_cutoff: None,
            ewald_real_cutoff: None,
            ewald_accuracy: None,
            cg: true,
            cg_beta_max: 2.0,
            armijo: 1.0e-4,
            max_line_search: 24,
            line_search: None,
            project_translation: true,
            adaptive_step: true,
        };
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--param" => {
                    i += 1;
                    cli.param_path = take_arg(&args, i, "--param")?;
                }
                "--xyz" => {
                    i += 1;
                    cli.xyz_path = take_arg(&args, i, "--xyz")?;
                }
                "--out" => {
                    i += 1;
                    cli.out_path = take_arg(&args, i, "--out")?;
                }
                "--trace" => {
                    i += 1;
                    cli.trace_path = take_arg(&args, i, "--trace")?;
                }
                "--angstrom" => cli.angstrom = true,
                "--bohr" => cli.angstrom = false,
                "--charge" | "--chrg" | "-c" => {
                    i += 1;
                    cli.charge = parse_f64(&take_arg(&args, i, "--charge")?, "--charge")?;
                }
                "--uhf" | "-u" => {
                    i += 1;
                    cli.uhf = parse_usize(&take_arg(&args, i, "--uhf")?, "--uhf")?;
                }
                "--max-scf" => {
                    i += 1;
                    cli.max_scf = parse_usize(&take_arg(&args, i, "--max-scf")?, "--max-scf")?;
                }
                "--scf-tol" => {
                    i += 1;
                    cli.scf_tol = parse_f64(&take_arg(&args, i, "--scf-tol")?, "--scf-tol")?;
                }
                "--mix" => {
                    i += 1;
                    cli.mix = parse_f64(&take_arg(&args, i, "--mix")?, "--mix")?;
                }
                "--min-mix" => {
                    i += 1;
                    cli.min_mix = parse_f64(&take_arg(&args, i, "--min-mix")?, "--min-mix")?;
                }
                "--max-mix" => {
                    i += 1;
                    cli.max_mix = parse_f64(&take_arg(&args, i, "--max-mix")?, "--max-mix")?;
                }
                "--adaptive-scf" => cli.adaptive_scf = true,
                "--no-adaptive-scf" => cli.adaptive_scf = false,
                "--scf-diis" => cli.scf_diis = true,
                "--no-scf-diis" => cli.scf_diis = false,
                "--diis-start" => {
                    i += 1;
                    cli.diis_start =
                        parse_usize(&take_arg(&args, i, "--diis-start")?, "--diis-start")?;
                }
                "--diis-size" => {
                    i += 1;
                    cli.diis_size =
                        parse_usize(&take_arg(&args, i, "--diis-size")?, "--diis-size")?;
                }
                "--diis-period" => {
                    i += 1;
                    cli.diis_period =
                        parse_usize(&take_arg(&args, i, "--diis-period")?, "--diis-period")?;
                }
                "--diis-restart-factor" => {
                    i += 1;
                    cli.diis_restart_factor = parse_positive_f64(
                        &take_arg(&args, i, "--diis-restart-factor")?,
                        "--diis-restart-factor",
                    )?;
                }
                "--gradient-polish" => {
                    i += 1;
                    cli.gradient_polish = parse_usize(
                        &take_arg(&args, i, "--gradient-polish")?,
                        "--gradient-polish",
                    )?;
                }
                "--gradient-scf-tol" => {
                    i += 1;
                    cli.gradient_scf_tol = parse_positive_f64(
                        &take_arg(&args, i, "--gradient-scf-tol")?,
                        "--gradient-scf-tol",
                    )?;
                }
                "--line-search-scf-tol" => {
                    i += 1;
                    cli.line_search_scf_tol = parse_f64(
                        &take_arg(&args, i, "--line-search-scf-tol")?,
                        "--line-search-scf-tol",
                    )?;
                }
                "--line-search-polish" => {
                    i += 1;
                    cli.line_search_polish = parse_usize(
                        &take_arg(&args, i, "--line-search-polish")?,
                        "--line-search-polish",
                    )?;
                }
                "--reuse-scf-guess" => cli.reuse_scf_guess = true,
                "--no-scf-guess-reuse" | "--no-reuse-scf-guess" => cli.reuse_scf_guess = false,
                "--max-iter" => {
                    i += 1;
                    cli.max_iter = parse_usize(&take_arg(&args, i, "--max-iter")?, "--max-iter")?;
                }
                "--max-displ" => {
                    i += 1;
                    cli.max_displ = parse_f64(&take_arg(&args, i, "--max-displ")?, "--max-displ")?;
                }
                "--min-displ" => {
                    i += 1;
                    cli.min_displ = parse_f64(&take_arg(&args, i, "--min-displ")?, "--min-displ")?;
                }
                "--grad-tol" => {
                    i += 1;
                    cli.grad_tol = parse_f64(&take_arg(&args, i, "--grad-tol")?, "--grad-tol")?;
                }
                "--no-d4" => cli.d4 = false,
                "--d4-atm" => cli.d4_atm = Some(true),
                "--no-d4-atm" => cli.d4_atm = Some(false),
                "--d4-atm-workers" | "--d4-workers" => {
                    i += 1;
                    cli.d4_atm_workers = Some(parse_usize(
                        &take_arg(&args, i, "--d4-atm-workers")?,
                        "--d4-atm-workers",
                    )?);
                }
                "--no-aes" | "--no-aes-scf" => cli.aes = false,
                "--fast-pbc" | "--pbc-fast" => cli.fast_pbc = true,
                "--strict-pbc" | "--no-fast-pbc" => cli.fast_pbc = false,
                "--repulsion-cutoff" => {
                    i += 1;
                    cli.repulsion_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--repulsion-cutoff")?,
                        "--repulsion-cutoff",
                    )?);
                }
                "--scc-cutoff" => {
                    i += 1;
                    cli.scc_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--scc-cutoff")?,
                        "--scc-cutoff",
                    )?);
                }
                "--coordination-cutoff" | "--cn-cutoff" => {
                    i += 1;
                    cli.coordination_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--coordination-cutoff")?,
                        "--coordination-cutoff",
                    )?);
                }
                "--integral-cutoff" => {
                    i += 1;
                    cli.integral_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--integral-cutoff")?,
                        "--integral-cutoff",
                    )?);
                }
                "--integral-screening" => {
                    i += 1;
                    cli.integral_screening = parse_nonnegative_f64(
                        &take_arg(&args, i, "--integral-screening")?,
                        "--integral-screening",
                    )?;
                }
                "--no-integral-screening" => cli.integral_screening = 0.0,
                "--aes-cutoff" => {
                    i += 1;
                    cli.aes_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--aes-cutoff")?,
                        "--aes-cutoff",
                    )?);
                }
                "--d4-cutoff" => {
                    i += 1;
                    cli.d4_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--d4-cutoff")?,
                        "--d4-cutoff",
                    )?);
                }
                "--d4-atm-cutoff" => {
                    i += 1;
                    cli.d4_atm_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--d4-atm-cutoff")?,
                        "--d4-atm-cutoff",
                    )?);
                }
                "--d4-cn-cutoff" => {
                    i += 1;
                    cli.d4_cn_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--d4-cn-cutoff")?,
                        "--d4-cn-cutoff",
                    )?);
                }
                "--ewald-real-cutoff" => {
                    i += 1;
                    cli.ewald_real_cutoff = Some(parse_positive_f64(
                        &take_arg(&args, i, "--ewald-real-cutoff")?,
                        "--ewald-real-cutoff",
                    )?);
                }
                "--ewald-accuracy" => {
                    i += 1;
                    cli.ewald_accuracy = Some(parse_positive_f64(
                        &take_arg(&args, i, "--ewald-accuracy")?,
                        "--ewald-accuracy",
                    )?);
                }
                "--steepest-descent" | "--sd" => cli.cg = false,
                "--conjugate-gradient" | "--cg" => cli.cg = true,
                "--cg-beta-max" => {
                    i += 1;
                    cli.cg_beta_max =
                        parse_f64(&take_arg(&args, i, "--cg-beta-max")?, "--cg-beta-max")?;
                }
                "--armijo" => {
                    i += 1;
                    cli.armijo = parse_f64(&take_arg(&args, i, "--armijo")?, "--armijo")?;
                }
                "--max-line-search" => {
                    i += 1;
                    cli.max_line_search = parse_usize(
                        &take_arg(&args, i, "--max-line-search")?,
                        "--max-line-search",
                    )?;
                }
                "--line-search" => cli.line_search = Some(true),
                "--no-line-search" | "--trust-step" => cli.line_search = Some(false),
                "--no-project-translation" => cli.project_translation = false,
                "--project-translation" => cli.project_translation = true,
                "--adaptive-step" => cli.adaptive_step = true,
                "--no-adaptive-step" => cli.adaptive_step = false,
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "unknown argument: {other}"
                    )))
                }
            }
            i += 1;
        }
        if cli.armijo <= 0.0 || cli.armijo >= 1.0 {
            return Err(Gfn2Error::InvalidInput(
                "--armijo must be in (0,1)".to_string(),
            ));
        }
        if cli.max_line_search == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--max-line-search must be positive".to_string(),
            ));
        }
        if cli.diis_size < 2 {
            return Err(Gfn2Error::InvalidInput(
                "--diis-size must be at least 2".to_string(),
            ));
        }
        if cli.diis_period == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--diis-period must be at least 1".to_string(),
            ));
        }
        if cli.diis_restart_factor <= 1.0 || !cli.diis_restart_factor.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "--diis-restart-factor must be finite and > 1".to_string(),
            ));
        }
        if cli.gradient_polish == 0 || cli.line_search_polish == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--gradient-polish and --line-search-polish must be positive".to_string(),
            ));
        }
        if cli.gradient_scf_tol <= 0.0 || !cli.gradient_scf_tol.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "--gradient-scf-tol must be positive and finite".to_string(),
            ));
        }
        if cli.line_search_scf_tol <= 0.0 || !cli.line_search_scf_tol.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "--line-search-scf-tol must be positive and finite".to_string(),
            ));
        }
        if cli.min_mix <= 0.0 || cli.max_mix <= 0.0 || cli.min_mix > cli.max_mix {
            return Err(Gfn2Error::InvalidInput(
                "--min-mix/--max-mix must satisfy 0 < min <= max".to_string(),
            ));
        }
        if cli.integral_screening < 0.0 || !cli.integral_screening.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "--integral-screening must be non-negative and finite".to_string(),
            ));
        }
        if cli.max_displ <= 0.0 || cli.min_displ <= 0.0 {
            return Err(Gfn2Error::InvalidInput(
                "max-displ and min-displ must be positive".to_string(),
            ));
        }
        Ok(cli)
    }
}

fn take_arg(args: &[String], idx: usize, flag: &str) -> Result<String> {
    args.get(idx)
        .cloned()
        .ok_or_else(|| Gfn2Error::InvalidInput(format!("{flag} needs a value")))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a number")))
}

fn parse_positive_f64(s: &str, flag: &str) -> Result<f64> {
    let value = parse_f64(s, flag)?;
    if value <= 0.0 || !value.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{flag} must be positive and finite"
        )));
    }
    Ok(value)
}

fn parse_nonnegative_f64(s: &str, flag: &str) -> Result<f64> {
    let value = parse_f64(s, flag)?;
    if value < 0.0 || !value.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{flag} must be non-negative and finite"
        )));
    }
    Ok(value)
}

fn parse_usize(s: &str, flag: &str) -> Result<usize> {
    s.parse::<usize>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a non-negative integer")))
}

fn print_usage() {
    eprintln!(
        "water_cluster_opt [--param FILE] [--xyz FILE] [--out FILE] [--trace FILE] [--max-iter N]\n\
         if --param is omitted, {GFN2_PARAM_ENV} is used; if that is unset too, the bundled param_gfn2-xtb.txt is used\n\
         [--max-displ BOHR] [--min-displ BOHR] [--grad-tol TOL]\n\
         [--mix X] [--min-mix X] [--max-mix X] [--adaptive-scf|--no-adaptive-scf]\n\
         [--scf-diis|--no-scf-diis] [--diis-start N] [--diis-size N] [--diis-period N] [--diis-restart-factor X]\n\
         [--gradient-polish N] [--gradient-scf-tol TOL] [--line-search-polish N] [--line-search-scf-tol TOL]\n\
         [--reuse-scf-guess|--no-scf-guess-reuse]\n\
         [--fast-pbc|--strict-pbc] [--d4-atm|--no-d4-atm] [--d4-atm-workers N]\n\
         [--integral-cutoff R] [--integral-screening EPS|--no-integral-screening]\n\
         [--scc-cutoff R] [--d4-cutoff R] [--d4-atm-cutoff R]\n\
         [--aes-cutoff R] [--ewald-real-cutoff R]\n\
         [--conjugate-gradient|--steepest-descent] [--line-search|--no-line-search] [--armijo C1]\n\
         [--project-translation|--no-project-translation] [--adaptive-step|--no-adaptive-step]"
    );
}
