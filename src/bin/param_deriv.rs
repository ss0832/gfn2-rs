// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::{
    native_analytic_gradient, run_electronic_core, ElectronicOptions, Gfn2Error, Gfn2Parameters,
    Gfn2PbcModel, NativeAnalyticGradientOptions, OneCenterDMode,
    OneCenterDOptions, ParameterTarget, PeriodicSystem, RangeSeparationOptions, Result, Vec3,
    GFN2_PARAM_ENV,
};
use std::{collections::BTreeSet, env, fs};

/// Experimental option-knob targets for finite-difference parameter derivatives,
/// distinct from the GFN2 [`ParameterTarget`]s (which live in `Gfn2Parameters`).
/// These perturb the `ElectronicOptions` (LC range-separation + 4th-order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OptionKnob {
    Omega,
    ExxSr,
    ExxLr,
    FourthC,
}

impl OptionKnob {
    fn label(self) -> &'static str {
        match self {
            OptionKnob::Omega => "lc_omega",
            OptionKnob::ExxSr => "lc_exx_sr",
            OptionKnob::ExxLr => "lc_exx_lr",
            OptionKnob::FourthC => "fourth_order_c",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "omega" | "lc-omega" => Some(OptionKnob::Omega),
            "exx-sr" | "lc-exx-sr" => Some(OptionKnob::ExxSr),
            "exx-lr" | "lc-exx-lr" => Some(OptionKnob::ExxLr),
            "q4" | "fourth-order" | "c" => Some(OptionKnob::FourthC),
            _ => None,
        }
    }

    fn base_value(self, cli: &Cli) -> f64 {
        match self {
            OptionKnob::Omega => cli.omega,
            OptionKnob::ExxSr => cli.exx_sr,
            OptionKnob::ExxLr => cli.exx_lr,
            OptionKnob::FourthC => cli.q4,
        }
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        eprintln!();
        print_usage();
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse(env::args().skip(1).collect())?;
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let mut params = Gfn2Parameters::load(param_arg)?;
    for assignment in &cli.assignments {
        assignment.target.set_value(&mut params, assignment.value)?;
    }
    if let Some(path) = cli.write_param.as_ref() {
        fs::write(path, params.to_param_file_string())?;
    }
    if cli.targets.is_empty() && cli.target_groups.is_empty() && cli.deriv_knobs.is_empty() {
        return Ok(());
    }
    let xyz_path = cli.xyz_path.as_deref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "--xyz is required when parameter derivatives are requested".to_string(),
        )
    })?;
    let mut system = PeriodicSystem::from_xyz_file(xyz_path)?;
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }
    let active_elements = cli
        .target_elements
        .clone()
        .unwrap_or_else(|| system_elements(&system));
    let mut targets = cli.targets.clone();
    for group in &cli.target_groups {
        targets.extend(expand_target_group(&params, &active_elements, *group)?);
    }
    dedup_targets(&mut targets);
    let total_targets = targets.len();
    targets = select_target_slice(targets, &cli)?;
    if targets.is_empty() && cli.deriv_knobs.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "selected parameter target list is empty".to_string(),
        ));
    }
    let base = evaluate_observables(&system, &params, &cli, None)?;
    let mut rows =
        String::from("target\tobservable\tindex\tvalue\tstep\tminus\tplus\tderivative\n");
    for target in &targets {
        let value = target.value(&params)?;
        let step = parameter_step(value, cli.step, cli.relative_step)?;
        let mut minus = params.clone();
        target.set_value(&mut minus, value - step)?;
        let mut plus = params.clone();
        target.set_value(&mut plus, value + step)?;
        let minus_obs = evaluate_observables(&system, &minus, &cli, None)?;
        let plus_obs = evaluate_observables(&system, &plus, &cli, None)?;
        append_derivative_rows(
            &mut rows,
            &target.label(),
            value,
            step,
            &minus_obs,
            &plus_obs,
            cli.gradients,
            cli.stress,
        );
    }
    // Finite-difference derivatives w.r.t. the experimental option knobs
    // (LC omega / c_SR / c_LR, 4th-order C) — these perturb ElectronicOptions.
    for &knob in &cli.deriv_knobs {
        let value = knob.base_value(&cli);
        let step = parameter_step(value.abs().max(1.0), cli.step, cli.relative_step)?;
        let minus = evaluate_observables(&system, &params, &cli, Some((knob, value - step)))?;
        let plus = evaluate_observables(&system, &params, &cli, Some((knob, value + step)))?;
        append_derivative_rows(
            &mut rows,
            knob.label(),
            value,
            step,
            &minus,
            &plus,
            cli.gradients,
            cli.stress,
        );
    }
    rows.push_str(&format!("# targets_total\t{total_targets}\n"));
    rows.push_str(&format!("# targets_evaluated\t{}\n", targets.len()));
    rows.push_str(&format!("# base_energy_Eh\t{:.16e}\n", base.energy));
    if cli.gradients {
        rows.push_str(&format!("# base_force_count\t{}\n", base.forces.len()));
    }
    if cli.stress {
        rows.push_str("# base_stress_order\txx yy zz yz xz xy\n");
    }
    if let Some(path) = cli.out_path.as_ref() {
        fs::write(path, rows)?;
    } else {
        print!("{rows}");
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Observables {
    energy: f64,
    forces: Vec<Vec3>,
    stress_voigt: [f64; 6],
}

fn evaluate_observables(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    cli: &Cli,
    knob_override: Option<(OptionKnob, f64)>,
) -> Result<Observables> {
    let mut options = ElectronicOptions::default();
    options.charge = cli.charge;
    options.unpaired_electrons = Some(cli.uhf);
    options.max_scf = cli.max_scf;
    options.charge_tolerance = cli.scf_tol;
    options.mixing = cli.mix;
    options.enable_d4 = cli.d4;
    options.enable_d4_atm = cli.d4_atm;
    options.enable_aes_scf = cli.aes;
    options.allow_native_d4_reference = true;
    options.electronic_temperature = cli.etemp;
    // Experimental LC range-separation + OFX + 4th-order base, then the FD knob.
    options.fourth_order_coefficient = cli.q4;
    if cli.lc {
        options.range_separation = Some(RangeSeparationOptions {
            enabled: true,
            omega: cli.omega,
            exx_short_range: cli.exx_sr,
            exx_long_range: cli.exx_lr,
            ..RangeSeparationOptions::default()
        });
    }
    options.one_center_d = OneCenterDOptions {
        enabled: cli.ofx_mode != OneCenterDMode::Off,
        mode: cli.ofx_mode,
        diagnostics: false,
    };
    if let Some((knob, v)) = knob_override {
        match knob {
            OptionKnob::Omega => {
                if let Some(rs) = options.range_separation.as_mut() {
                    rs.omega = v;
                }
            }
            OptionKnob::ExxSr => {
                if let Some(rs) = options.range_separation.as_mut() {
                    rs.exx_short_range = v;
                }
            }
            OptionKnob::ExxLr => {
                if let Some(rs) = options.range_separation.as_mut() {
                    rs.exx_long_range = v;
                }
            }
            OptionKnob::FourthC => options.fourth_order_coefficient = v,
        }
    }
    let model = Gfn2PbcModel::new(params.clone());
    if cli.gradients || cli.stress {
        let result = native_analytic_gradient(
            system,
            &model,
            NativeAnalyticGradientOptions {
                electronic: options,
                include_repulsion: true,
                include_scc: true,
                include_d4: cli.d4,
                include_aes: cli.aes,
                scf_tolerance_cap: cli.scf_tol,
                compute_stress: cli.stress,
            },
        )?;
        Ok(Observables {
            energy: result.total_energy,
            forces: result.forces,
            stress_voigt: stress_to_voigt(result.stress),
        })
    } else {
        Ok(Observables {
            energy: run_electronic_core(system, &model, options)?.total_energy,
            forces: Vec::new(),
            stress_voigt: [0.0; 6],
        })
    }
}

fn append_derivative_rows(
    rows: &mut String,
    label: &str,
    value: f64,
    step: f64,
    minus: &Observables,
    plus: &Observables,
    include_forces: bool,
    include_stress: bool,
) {
    rows.push_str(&format!(
        "{label}\tenergy_Eh\t0\t{value:.16e}\t{step:.16e}\t{:.16e}\t{:.16e}\t{:.16e}\n",
        minus.energy,
        plus.energy,
        (plus.energy - minus.energy) / (2.0 * step)
    ));
    if include_forces {
        for (atom_idx, (fm, fp)) in minus.forces.iter().zip(plus.forces.iter()).enumerate() {
            let data = [
                ("force_x_Eh_per_bohr", fm.x, fp.x),
                ("force_y_Eh_per_bohr", fm.y, fp.y),
                ("force_z_Eh_per_bohr", fm.z, fp.z),
            ];
            for (component, vm, vp) in data {
                rows.push_str(&format!(
                    "{label}\t{component}\t{}\t{value:.16e}\t{step:.16e}\t{vm:.16e}\t{vp:.16e}\t{:.16e}\n",
                    atom_idx + 1,
                    (vp - vm) / (2.0 * step)
                ));
            }
        }
    }
    if include_stress {
        for (idx, (vm, vp)) in minus
            .stress_voigt
            .iter()
            .zip(plus.stress_voigt.iter())
            .enumerate()
        {
            rows.push_str(&format!(
                "{label}\tstress_Eh_per_bohr3\t{idx}\t{value:.16e}\t{step:.16e}\t{vm:.16e}\t{vp:.16e}\t{:.16e}\n",
                (vp - vm) / (2.0 * step)
            ));
        }
    }
}

fn stress_to_voigt(stress: [[f64; 3]; 3]) -> [f64; 6] {
    [
        stress[0][0],
        stress[1][1],
        stress[2][2],
        stress[1][2],
        stress[0][2],
        stress[0][1],
    ]
}

fn parameter_step(value: f64, step: f64, relative: bool) -> Result<f64> {
    if !(step.is_finite() && step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "--step must be positive and finite".to_string(),
        ));
    }
    let actual = if relative {
        step * value.abs().max(1.0)
    } else {
        step
    };
    Ok(actual)
}

#[derive(Clone, Debug)]
struct Assignment {
    target: ParameterTarget,
    value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetGroup {
    Active,
    All,
    Global,
    Elements,
    Pairs,
}

#[derive(Clone, Debug)]
struct Cli {
    param_path: String,
    xyz_path: Option<String>,
    out_path: Option<String>,
    write_param: Option<String>,
    targets: Vec<ParameterTarget>,
    target_groups: Vec<TargetGroup>,
    target_elements: Option<Vec<u8>>,
    target_offset: usize,
    target_limit: Option<usize>,
    target_chunk: Option<(usize, usize)>,
    assignments: Vec<Assignment>,
    step: f64,
    relative_step: bool,
    angstrom: bool,
    charge: f64,
    uhf: usize,
    max_scf: usize,
    scf_tol: f64,
    mix: f64,
    d4: bool,
    d4_atm: bool,
    aes: bool,
    gradients: bool,
    stress: bool,
    // Experimental option-knob base values + finite-difference targets (v0.4.0).
    etemp: f64,
    lc: bool,
    omega: f64,
    exx_sr: f64,
    exx_lr: f64,
    q4: f64,
    ofx_mode: OneCenterDMode,
    deriv_knobs: Vec<OptionKnob>,
}

impl Cli {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut cli = Self {
            param_path: String::new(),
            xyz_path: None,
            out_path: None,
            write_param: None,
            targets: Vec::new(),
            target_groups: Vec::new(),
            target_elements: None,
            target_offset: 0,
            target_limit: None,
            target_chunk: None,
            assignments: Vec::new(),
            step: 1.0e-4,
            relative_step: false,
            angstrom: true,
            charge: 0.0,
            uhf: 0,
            max_scf: 200,
            scf_tol: 1.0e-8,
            mix: 0.35,
            d4: true,
            d4_atm: true,
            aes: true,
            gradients: false,
            stress: false,
            etemp: 300.0,
            lc: false,
            omega: 0.3,
            exx_sr: 0.0,
            exx_lr: 1.0,
            q4: 0.0,
            ofx_mode: OneCenterDMode::Off,
            deriv_knobs: Vec::new(),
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
                    cli.xyz_path = Some(take_arg(&args, i, "--xyz")?);
                }
                "--target" => {
                    i += 1;
                    cli.targets.push(take_arg(&args, i, "--target")?.parse()?);
                }
                "--target-group" => {
                    i += 1;
                    cli.target_groups.push(parse_target_group(&take_arg(
                        &args,
                        i,
                        "--target-group",
                    )?)?);
                }
                "--active-targets" | "--auto-targets" => {
                    cli.target_groups.push(TargetGroup::Active);
                }
                "--all-targets" => {
                    cli.target_groups.push(TargetGroup::All);
                }
                "--global-targets" => {
                    cli.target_groups.push(TargetGroup::Global);
                }
                "--element-targets" => {
                    cli.target_groups.push(TargetGroup::Elements);
                }
                "--pair-targets" => {
                    cli.target_groups.push(TargetGroup::Pairs);
                }
                "--targets" => {
                    i += 1;
                    for spec in take_arg(&args, i, "--targets")?.split(',') {
                        if !spec.trim().is_empty() {
                            cli.targets.push(spec.trim().parse()?);
                        }
                    }
                }
                "--elements" | "--target-elements" => {
                    i += 1;
                    cli.target_elements =
                        Some(parse_element_list(&take_arg(&args, i, "--elements")?)?);
                }
                "--target-offset" => {
                    i += 1;
                    cli.target_offset =
                        parse_usize(&take_arg(&args, i, "--target-offset")?, "--target-offset")?;
                }
                "--target-limit" => {
                    i += 1;
                    cli.target_limit = Some(parse_usize(
                        &take_arg(&args, i, "--target-limit")?,
                        "--target-limit",
                    )?);
                }
                "--target-chunk" => {
                    i += 1;
                    cli.target_chunk =
                        Some(parse_target_chunk(&take_arg(&args, i, "--target-chunk")?)?);
                }
                "--set" => {
                    i += 1;
                    cli.assignments
                        .push(parse_assignment(&take_arg(&args, i, "--set")?)?);
                }
                "--out" => {
                    i += 1;
                    cli.out_path = Some(take_arg(&args, i, "--out")?);
                }
                "--write-param" => {
                    i += 1;
                    cli.write_param = Some(take_arg(&args, i, "--write-param")?);
                }
                "--step" => {
                    i += 1;
                    cli.step = parse_f64(&take_arg(&args, i, "--step")?, "--step")?;
                }
                "--etemp" => {
                    i += 1;
                    cli.etemp = parse_f64(&take_arg(&args, i, "--etemp")?, "--etemp")?;
                }
                "--experimental-lc" => cli.lc = true,
                "--lc-omega" => {
                    i += 1;
                    cli.omega = parse_f64(&take_arg(&args, i, "--lc-omega")?, "--lc-omega")?;
                }
                "--lc-exx-sr" => {
                    i += 1;
                    cli.exx_sr = parse_f64(&take_arg(&args, i, "--lc-exx-sr")?, "--lc-exx-sr")?;
                }
                "--lc-exx-lr" => {
                    i += 1;
                    cli.exx_lr = parse_f64(&take_arg(&args, i, "--lc-exx-lr")?, "--lc-exx-lr")?;
                }
                "--q4" | "--fourth-order" => {
                    i += 1;
                    cli.q4 = parse_f64(&take_arg(&args, i, "--q4")?, "--q4")?;
                }
                "--lc-one-center-d" => {
                    i += 1;
                    let v = take_arg(&args, i, "--lc-one-center-d")?;
                    cli.ofx_mode = match v.as_str() {
                        "off" => OneCenterDMode::Off,
                        "orbital-only" => OneCenterDMode::OrbitalOnlyJK,
                        "d-only" => OneCenterDMode::DOnlyJk,
                        _ => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "--lc-one-center-d must be off|orbital-only|d-only, got {v}"
                            )))
                        }
                    };
                }
                "--deriv-option" => {
                    i += 1;
                    let v = take_arg(&args, i, "--deriv-option")?;
                    let k = OptionKnob::parse(&v).ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "--deriv-option must be omega|exx-sr|exx-lr|q4, got {v}"
                        ))
                    })?;
                    cli.deriv_knobs.push(k);
                }
                "--relative-step" => cli.relative_step = true,
                "--absolute-step" => cli.relative_step = false,
                "--angstrom" => cli.angstrom = true,
                "--bohr" => cli.angstrom = false,
                "--charge" | "-c" | "--chrg" => {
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
                "--no-d4" => cli.d4 = false,
                "--no-d4-atm" => cli.d4_atm = false,
                "--no-aes" | "--no-aes-scf" => cli.aes = false,
                "--gradients" | "--forces" => cli.gradients = true,
                "--stress" => {
                    cli.gradients = true;
                    cli.stress = true;
                }
                "--help" | "-h" => {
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
        Ok(cli)
    }
}

fn system_elements(system: &PeriodicSystem) -> Vec<u8> {
    system
        .atoms
        .iter()
        .map(|atom| atom.z)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn expand_target_group(
    params: &Gfn2Parameters,
    active_elements: &[u8],
    group: TargetGroup,
) -> Result<Vec<ParameterTarget>> {
    match group {
        TargetGroup::Active => {
            params.parameter_targets_for_elements(active_elements, true, true, true)
        }
        TargetGroup::All => Ok(params.all_parameter_targets()),
        TargetGroup::Global => Ok(params.global_parameter_targets()),
        TargetGroup::Elements => params.element_parameter_targets_for(active_elements),
        TargetGroup::Pairs => Ok(params.pair_parameter_targets_for(active_elements)),
    }
}

fn dedup_targets(targets: &mut Vec<ParameterTarget>) {
    let mut seen = BTreeSet::new();
    targets.retain(|target| seen.insert(target.label()));
}

fn select_target_slice(
    mut targets: Vec<ParameterTarget>,
    cli: &Cli,
) -> Result<Vec<ParameterTarget>> {
    if cli.target_chunk.is_some() && (cli.target_offset != 0 || cli.target_limit.is_some()) {
        return Err(Gfn2Error::InvalidInput(
            "--target-chunk cannot be combined with --target-offset or --target-limit".to_string(),
        ));
    }
    if let Some((chunk, chunks)) = cli.target_chunk {
        let len = targets.len();
        let chunk_size = len.div_ceil(chunks);
        let start = (chunk - 1) * chunk_size;
        if start >= len {
            return Ok(Vec::new());
        }
        let end = (start + chunk_size).min(len);
        return Ok(targets.drain(start..end).collect());
    }
    if cli.target_offset >= targets.len() {
        return Ok(Vec::new());
    }
    let end = match cli.target_limit {
        Some(limit) => (cli.target_offset + limit).min(targets.len()),
        None => targets.len(),
    };
    Ok(targets.drain(cli.target_offset..end).collect())
}

fn parse_target_group(text: &str) -> Result<TargetGroup> {
    match text.trim().to_ascii_lowercase().as_str() {
        "active" | "auto" => Ok(TargetGroup::Active),
        "all" => Ok(TargetGroup::All),
        "global" | "globals" => Ok(TargetGroup::Global),
        "element" | "elements" | "active-elements" => Ok(TargetGroup::Elements),
        "pair" | "pairs" | "active-pairs" => Ok(TargetGroup::Pairs),
        other => Err(Gfn2Error::InvalidInput(format!(
            "unknown target group `{other}`; use active, all, global, elements, or pairs"
        ))),
    }
}

fn parse_element_list(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for token in text.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(
            trimmed
                .parse::<u8>()
                .map_err(|_| Gfn2Error::InvalidInput(format!("invalid element `{trimmed}`")))?,
        );
    }
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--elements did not contain any atomic numbers".to_string(),
        ));
    }
    Ok(out)
}

fn parse_target_chunk(text: &str) -> Result<(usize, usize)> {
    let (chunk, chunks) = text.split_once('/').ok_or_else(|| {
        Gfn2Error::InvalidInput("--target-chunk expects K/N, for example 2/8".to_string())
    })?;
    let chunk = parse_usize(chunk, "--target-chunk")?;
    let chunks = parse_usize(chunks, "--target-chunk")?;
    if chunk == 0 || chunks == 0 || chunk > chunks {
        return Err(Gfn2Error::InvalidInput(
            "--target-chunk expects 1 <= K <= N".to_string(),
        ));
    }
    Ok((chunk, chunks))
}

fn parse_assignment(text: &str) -> Result<Assignment> {
    let (target, value) = text
        .split_once('=')
        .ok_or_else(|| Gfn2Error::InvalidInput("--set expects target=value".to_string()))?;
    Ok(Assignment {
        target: target.parse()?,
        value: parse_f64(value, "--set")?,
    })
}

fn take_arg(args: &[String], i: usize, flag: &str) -> Result<String> {
    args.get(i)
        .cloned()
        .ok_or_else(|| Gfn2Error::InvalidInput(format!("{flag} needs a value")))
}

fn parse_f64(text: &str, flag: &str) -> Result<f64> {
    text.parse::<f64>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} expects a float")))
}

fn parse_usize(text: &str, flag: &str) -> Result<usize> {
    text.parse::<usize>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} expects an integer")))
}

fn print_usage() {
    eprintln!(
        "Usage:
  param_deriv [--param FILE] --xyz structure.xyz --target glob:a1 [options]
  param_deriv [--param FILE] --set elem:8:REPA=1.2 --write-param fitted.txt

--param is optional: the parameter file is resolved as --param FILE, then
{GFN2_PARAM_ENV}, then the bundled param_gfn2-xtb.txt embedded in this binary.

Targets:
  glob:name
  elem:Z:KEY[:INDEX]
  pair:ZA:ZB

Options:
  --targets t1,t2
  --active-targets                  global + input-element + active-pair parameters
  --target-group active|all|global|elements|pairs
  --elements Z1,Z2                  override input elements for target-group expansion
  --target-chunk K/N                evaluate one 1-based chunk of the expanded target list
  --target-offset N --target-limit N
  --set target=value
  --out deriv.tsv
  --write-param FILE
  --step H --relative-step
  --gradients|--forces --stress
  --charge Q --uhf N --max-scf N --scf-tol X --mix X
  --etemp T                         electronic temperature in K (default 300, the GFN2 reference)
  --no-d4 --no-d4-atm --no-aes
  --angstrom --bohr

Experimental corrections (non-periodic only; same meaning as the main gfn2_rs CLI):
  --experimental-lc                 experimental range-separated exchange (LC-omega-xTB-style)
  --lc-omega W                      range-separation omega in bohr^-1 (default 0.3)
  --lc-exx-sr C --lc-exx-lr C       short-/long-range exact-exchange coefficients (default 0 / 1)
  --lc-one-center-d off|orbital-only|d-only
                                    experimental omega-independent onsite Fock exchange (OFX)
  --q4 C | --fourth-order C         experimental parameter-free on-site 4th-order charge term;
                                    gamma4 = C * kappa^2 / eta (C=0 default = standard GFN2)
  --deriv-option omega|exx-sr|exx-lr|q4
                                    also finite-difference the observables w.r.t. this
                                    non-parameter-file knob (repeatable)"
    );
}
