// SPDX-License-Identifier: GPL-3.0-or-later
//! Native geometry optimization driven by the analytical GFN2-RS gradient.

use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{
    native_analytic_gradient, NativeAnalyticGradientOptions, NativeAnalyticGradientResult,
};
use crate::system::PeriodicSystem;
use crate::tda::{td_gfn2_excited_state_gradient, TdGfn2GradientOptions};

/// What the L-BFGS optimizer minimizes at each geometry.
#[derive(Clone, Debug)]
pub enum OptObjective {
    /// Ground-state energy via the native analytical gradient.
    GroundState,
    /// A TD-GFN2 excited state: the geometry is relaxed on the excited-state
    /// potential energy surface using the analytical excited-state gradient
    /// (`state_index` is 0-based). The `.gradient` field is overridden every step
    /// with the optimizer's SCF-guess-seeded gradient options.
    ExcitedState(Box<TdGfn2GradientOptions>),
}

#[derive(Clone, Debug)]
pub struct LbfgsOptions {
    pub max_iter: usize,
    pub gradient_tolerance: f64,
    pub history_size: usize,
    pub initial_step: f64,
    pub max_step: f64,
    pub min_step: f64,
    pub armijo: f64,
    pub max_line_search: usize,
    pub project_translation: bool,
    pub wrap_positions: bool,
    pub reuse_scf_guess: bool,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            gradient_tolerance: 1.0e-4,
            history_size: 8,
            initial_step: 1.0,
            max_step: 0.25,
            min_step: 1.0e-6,
            armijo: 1.0e-4,
            max_line_search: 20,
            project_translation: true,
            wrap_positions: false,
            reuse_scf_guess: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LbfgsIteration {
    pub iteration: usize,
    pub energy: f64,
    pub delta_energy: f64,
    pub gradient_rms: f64,
    pub gradient_max: f64,
    pub accepted_step: f64,
    pub line_search_trials: usize,
    pub scf_iterations: usize,
    pub scf_converged: bool,
}

#[derive(Clone, Debug)]
pub struct LbfgsResult {
    pub system: PeriodicSystem,
    pub energy: f64,
    pub gradient: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    pub max_gradient: f64,
    pub iterations: usize,
    pub converged: bool,
    pub scf_iterations: usize,
    pub scf_converged: bool,
    pub electronic_result: ElectronicResult,
    pub history: Vec<LbfgsIteration>,
}

#[derive(Clone, Debug)]
struct LbfgsPair {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}

#[derive(Clone, Debug)]
struct GeometryEval {
    system: PeriodicSystem,
    result: NativeAnalyticGradientResult,
    opt_gradient: Vec<f64>,
    gradient_rms: f64,
    gradient_max: f64,
}

pub fn lbfgs_optimize(
    initial_system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    gradient_options: NativeAnalyticGradientOptions,
    options: LbfgsOptions,
) -> Result<LbfgsResult> {
    lbfgs_optimize_with_observer(initial_system, model, gradient_options, options, |_, _| {})
}

/// Like [`lbfgs_optimize`], but invokes `observer(system, iteration_record)` once
/// per optimization step (including the initial and final geometries). This lets a
/// caller stream a trajectory and/or flush a crash-safe checkpoint of the current
/// geometry without the optimizer itself performing any I/O.
/// Ground-state L-BFGS geometry optimization with a per-step observer.
pub fn lbfgs_optimize_with_observer<F>(
    initial_system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    gradient_options: NativeAnalyticGradientOptions,
    options: LbfgsOptions,
    observer: F,
) -> Result<LbfgsResult>
where
    F: FnMut(&PeriodicSystem, &LbfgsIteration),
{
    lbfgs_run(
        initial_system,
        model,
        gradient_options,
        options,
        OptObjective::GroundState,
        observer,
    )
}

/// L-BFGS geometry optimization on a TD-GFN2 excited-state surface, using the
/// analytical excited-state gradient each step (`td_options.state_index`, 0-based).
pub fn lbfgs_optimize_excited_state_with_observer<F>(
    initial_system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    td_options: TdGfn2GradientOptions,
    options: LbfgsOptions,
    observer: F,
) -> Result<LbfgsResult>
where
    F: FnMut(&PeriodicSystem, &LbfgsIteration),
{
    let gradient_options = td_options.gradient.clone();
    lbfgs_run(
        initial_system,
        model,
        gradient_options,
        options,
        OptObjective::ExcitedState(Box::new(td_options)),
        observer,
    )
}

fn lbfgs_run<F>(
    initial_system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut gradient_options: NativeAnalyticGradientOptions,
    options: LbfgsOptions,
    objective: OptObjective,
    mut observer: F,
) -> Result<LbfgsResult>
where
    F: FnMut(&PeriodicSystem, &LbfgsIteration),
{
    validate_options(&options)?;
    gradient_options.compute_stress = false;

    let mut current = evaluate(
        initial_system.clone(),
        model,
        &gradient_options,
        options.project_translation,
        &objective,
    )?;
    if options.reuse_scf_guess {
        seed_scf_guess(&mut gradient_options, &current.result.electronic_result);
    }

    let mut pairs: Vec<LbfgsPair> = Vec::new();
    let mut history = Vec::new();
    let mut previous_energy = current.result.total_energy;
    let mut converged = false;

    for iteration in 0..=options.max_iter {
        let delta_energy = if iteration == 0 {
            0.0
        } else {
            current.result.total_energy - previous_energy
        };
        if current.gradient_max <= options.gradient_tolerance || iteration == options.max_iter {
            history.push(iteration_row(iteration, &current, delta_energy, 0.0, 0));
            observer(&current.system, history.last().expect("row just pushed"));
            converged = current.gradient_max <= options.gradient_tolerance;
            break;
        }

        let coords = flatten_positions(&current.system);
        let mut direction = lbfgs_direction(&current.opt_gradient, &pairs);
        if dot(&direction, &current.opt_gradient) >= 0.0 || !all_finite(&direction) {
            direction = current.opt_gradient.iter().map(|&g| -g).collect();
        }
        scale_direction_to_max_step(&mut direction, options.initial_step, options.max_step);

        let line = line_search(
            &current,
            model,
            &gradient_options,
            &direction,
            &options,
            &objective,
        )?;
        history.push(iteration_row(
            iteration,
            &current,
            delta_energy,
            line.accepted_step,
            line.trials,
        ));
        observer(&current.system, history.last().expect("row just pushed"));

        let next = line.eval;
        let next_coords = flatten_positions(&next.system);
        let s = subtract(&next_coords, &coords);
        let y = subtract(&next.opt_gradient, &current.opt_gradient);
        push_lbfgs_pair(&mut pairs, s, y, options.history_size);

        previous_energy = current.result.total_energy;
        current = next;
        if options.reuse_scf_guess {
            seed_scf_guess(&mut gradient_options, &current.result.electronic_result);
        }
    }

    Ok(LbfgsResult {
        system: current.system,
        energy: current.result.total_energy,
        gradient: current.result.gradient.clone(),
        forces: current.result.forces.clone(),
        max_gradient: current.gradient_max,
        iterations: history.last().map(|row| row.iteration).unwrap_or(0),
        converged,
        scf_iterations: current.result.electronic_result.iterations,
        scf_converged: current.result.electronic_result.converged,
        electronic_result: current.result.electronic_result,
        history,
    })
}

#[derive(Clone, Debug)]
struct LineSearchResult {
    eval: GeometryEval,
    accepted_step: f64,
    trials: usize,
}

fn line_search(
    current: &GeometryEval,
    model: &Gfn2PbcModel,
    gradient_options: &NativeAnalyticGradientOptions,
    direction: &[f64],
    options: &LbfgsOptions,
    objective: &OptObjective,
) -> Result<LineSearchResult> {
    let directional_derivative = dot(&current.opt_gradient, direction);
    if !(directional_derivative.is_finite() && directional_derivative < 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS search direction is not downhill".to_string(),
        ));
    }
    let mut scale = 1.0;
    let mut best: Option<LineSearchResult> = None;
    for trial in 1..=options.max_line_search {
        let step_direction = direction.iter().map(|&v| scale * v).collect::<Vec<_>>();
        let accepted_step = max_atom_displacement(&step_direction);
        if accepted_step < options.min_step {
            break;
        }
        let mut trial_system = displaced_system(&current.system, &step_direction)?;
        if options.wrap_positions {
            trial_system.wrap_positions();
        }
        let eval = evaluate(
            trial_system,
            model,
            gradient_options,
            options.project_translation,
            objective,
        )?;
        let sufficient_decrease =
            current.result.total_energy + options.armijo * scale * directional_derivative;
        if best
            .as_ref()
            .map(|b| eval.result.total_energy < b.eval.result.total_energy)
            .unwrap_or(true)
        {
            best = Some(LineSearchResult {
                eval: eval.clone(),
                accepted_step,
                trials: trial,
            });
        }
        if eval.result.total_energy <= sufficient_decrease {
            return Ok(LineSearchResult {
                eval,
                accepted_step,
                trials: trial,
            });
        }
        scale *= 0.5;
    }
    if let Some(best) = best {
        if best.eval.result.total_energy < current.result.total_energy {
            return Ok(best);
        }
    }
    Err(Gfn2Error::InvalidInput(
        "L-BFGS line search failed to lower the energy".to_string(),
    ))
}

fn evaluate(
    system: PeriodicSystem,
    model: &Gfn2PbcModel,
    gradient_options: &NativeAnalyticGradientOptions,
    project_translation: bool,
    objective: &OptObjective,
) -> Result<GeometryEval> {
    let result = match objective {
        OptObjective::GroundState => {
            native_analytic_gradient(&system, model, gradient_options.clone())?
        }
        OptObjective::ExcitedState(td_options) => {
            // Reuse the optimizer's (SCF-guess-seeded) gradient options so the
            // excited-state ground SCF benefits from the previous step's density.
            let mut opts = (**td_options).clone();
            opts.gradient = gradient_options.clone();
            let td = td_gfn2_excited_state_gradient(&system, model, opts)?;
            let mut result = td.ground_state;
            result.total_energy = td.total_energy;
            result.gradient = td.gradient;
            result.forces = td.forces;
            result.max_gradient = td.max_gradient;
            result
        }
    };
    let opt_gradient_vec = if project_translation {
        project_out_translation(&result.gradient)
    } else {
        result.gradient.clone()
    };
    let opt_gradient = flatten_vec3(&opt_gradient_vec);
    let gradient_rms = rms(&opt_gradient);
    let gradient_max = max_abs(&opt_gradient);
    Ok(GeometryEval {
        system,
        result,
        opt_gradient,
        gradient_rms,
        gradient_max,
    })
}

fn lbfgs_direction(gradient: &[f64], pairs: &[LbfgsPair]) -> Vec<f64> {
    if pairs.is_empty() {
        return gradient.iter().map(|&g| -g).collect();
    }
    let mut q = gradient.to_vec();
    let mut alpha = vec![0.0; pairs.len()];
    for (idx, pair) in pairs.iter().enumerate().rev() {
        alpha[idx] = pair.rho * dot(&pair.s, &q);
        axpy(&mut q, &pair.y, -alpha[idx]);
    }
    let last = pairs.last().expect("non-empty checked");
    let yy = dot(&last.y, &last.y);
    let ys = dot(&last.y, &last.s);
    let gamma = if yy > 0.0 { ys / yy } else { 1.0 };
    let mut r = q.iter().map(|&v| gamma * v).collect::<Vec<_>>();
    for (idx, pair) in pairs.iter().enumerate() {
        let beta = pair.rho * dot(&pair.y, &r);
        axpy(&mut r, &pair.s, alpha[idx] - beta);
    }
    r.iter().map(|&v| -v).collect()
}

fn push_lbfgs_pair(pairs: &mut Vec<LbfgsPair>, s: Vec<f64>, y: Vec<f64>, max_history: usize) {
    if max_history == 0 {
        return;
    }
    let ys = dot(&y, &s);
    let sn = dot(&s, &s).sqrt();
    let yn = dot(&y, &y).sqrt();
    if !(ys.is_finite() && ys > 1.0e-12 * sn.max(1.0) * yn.max(1.0)) {
        return;
    }
    pairs.push(LbfgsPair {
        s,
        y,
        rho: 1.0 / ys,
    });
    while pairs.len() > max_history {
        pairs.remove(0);
    }
}

fn iteration_row(
    iteration: usize,
    eval: &GeometryEval,
    delta_energy: f64,
    accepted_step: f64,
    line_search_trials: usize,
) -> LbfgsIteration {
    LbfgsIteration {
        iteration,
        energy: eval.result.total_energy,
        delta_energy,
        gradient_rms: eval.gradient_rms,
        gradient_max: eval.gradient_max,
        accepted_step,
        line_search_trials,
        scf_iterations: eval.result.electronic_result.iterations,
        scf_converged: eval.result.electronic_result.converged,
    }
}

fn validate_options(options: &LbfgsOptions) -> Result<()> {
    if !(options.gradient_tolerance.is_finite() && options.gradient_tolerance > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS gradient_tolerance must be positive and finite".to_string(),
        ));
    }
    if !(options.initial_step.is_finite() && options.initial_step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS initial_step must be positive and finite".to_string(),
        ));
    }
    if !(options.max_step.is_finite() && options.max_step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS max_step must be positive and finite".to_string(),
        ));
    }
    if !(options.min_step.is_finite() && options.min_step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS min_step must be positive and finite".to_string(),
        ));
    }
    if options.min_step > options.max_step {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS min_step must be <= max_step".to_string(),
        ));
    }
    if !(options.armijo.is_finite() && options.armijo > 0.0 && options.armijo < 1.0) {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS armijo must be finite and in (0, 1)".to_string(),
        ));
    }
    if options.max_line_search == 0 {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS max_line_search must be positive".to_string(),
        ));
    }
    Ok(())
}

fn seed_scf_guess(options: &mut NativeAnalyticGradientOptions, result: &ElectronicResult) {
    options.electronic.initial_atomic_charges = Some(result.atomic_charges.clone());
    options.electronic.initial_shell_charges = Some(result.shell_charges.clone());
    options.electronic.initial_multipoles = Some(result.multipoles.clone());
    options.electronic.initial_spin_shell_magnetizations =
        Some(result.spin_shell_magnetizations.clone());
}

fn flatten_positions(system: &PeriodicSystem) -> Vec<f64> {
    flatten_vec3(
        &system
            .atoms
            .iter()
            .map(|atom| atom.position)
            .collect::<Vec<_>>(),
    )
}

fn flatten_vec3(values: &[Vec3]) -> Vec<f64> {
    let mut out = Vec::with_capacity(3 * values.len());
    for v in values {
        out.push(v.x);
        out.push(v.y);
        out.push(v.z);
    }
    out
}

fn displaced_system(system: &PeriodicSystem, displacement: &[f64]) -> Result<PeriodicSystem> {
    if displacement.len() != 3 * system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "optimizer displacement length mismatch".to_string(),
        ));
    }
    let mut out = system.clone();
    for (idx, atom) in out.atoms.iter_mut().enumerate() {
        atom.position.x += displacement[3 * idx];
        atom.position.y += displacement[3 * idx + 1];
        atom.position.z += displacement[3 * idx + 2];
    }
    Ok(out)
}

fn project_out_translation(gradient: &[Vec3]) -> Vec<Vec3> {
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

fn scale_direction_to_max_step(direction: &mut [f64], initial_step: f64, max_step: f64) {
    for value in direction.iter_mut() {
        *value *= initial_step;
    }
    let max_disp = max_atom_displacement(direction);
    if max_disp > max_step && max_disp > 0.0 {
        let scale = max_step / max_disp;
        for value in direction {
            *value *= scale;
        }
    }
}

fn max_atom_displacement(displacement: &[f64]) -> f64 {
    displacement
        .chunks_exact(3)
        .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
        .fold(0.0, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn axpy(y: &mut [f64], x: &[f64], alpha: f64) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

fn subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}
