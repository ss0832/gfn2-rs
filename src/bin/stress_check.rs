// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::{
    native_analytic_gradient, run_electronic_core, ChargedCellTreatment, ElectronicOptions,
    Gfn2Error, Gfn2Parameters, Gfn2PbcModel, Lattice, NativeAnalyticGradientOptions,
    PeriodicSystem, Result, Vec3, AUTO_NPRIM, GFN2_PARAM_ENV,
};
use std::sync::{Arc, Mutex};
use std::thread;
use std::{env, fs};

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let _profile_guard = gfn2_rs::profile::report_on_drop();
    let cli = Cli::parse(env::args().skip(1).collect())?;
    cli.apply_aes_diagnostics();
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let params = Gfn2Parameters::load(param_arg)?;
    let mut system = PeriodicSystem::from_xyz_file(&cli.xyz_path)?;
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("stress_check requires a PBC extXYZ Lattice=... input".to_string())
    })?;
    let reference_volume = lattice.volume();
    let mut model = Gfn2PbcModel::new(params);
    model.pbc_electrostatics.charged_cell = cli.charged_pbc;
    let electronic = electronic_options(&cli);
    let analytic = native_analytic_gradient(
        &system,
        &model,
        NativeAnalyticGradientOptions {
            electronic: electronic.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: cli.d4,
            include_aes: cli.aes,
            scf_tolerance_cap: 1.0e-10,
            compute_stress: true,
        },
    )?;

    let jobs = cli
        .stress_components
        .clone()
        .unwrap_or_else(|| (0..9).collect::<Vec<_>>());
    let fd_values = finite_difference_stress_components(
        &system,
        &model,
        &electronic,
        cli.fd_step,
        cli.fd_workers,
        &jobs,
    )?;

    let mut rows = String::from(
        "component\tanalytic_Eh_per_bohr3\tfinite_difference_Eh_per_bohr3\tdiff_Eh_per_bohr3\tabs_diff_Eh_per_bohr3\n",
    );
    let mut sum2 = 0.0;
    let mut max_abs = 0.0;
    let mut max_label = String::new();
    let mut count = 0usize;
    for &job in &jobs {
        let a = job / 3;
        let b = job % 3;
        let fd = fd_values[job];
        let an = analytic.stress[a][b];
        let diff = an - fd;
        let abs = diff.abs();
        if abs > max_abs {
            max_abs = abs;
            max_label = stress_component_name(job).to_string();
        }
        sum2 += diff * diff;
        count += 1;
        rows.push_str(&format!(
            "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\n",
            stress_component_name(job),
            an,
            fd,
            diff,
            abs
        ));
    }
    let rms = (sum2 / count as f64).sqrt();
    let header = format!(
        "# xyz={}\n# total_Eh={:.12}\n# reference_volume_bohr3={:.12}\n# fd_step_strain={:.6e}\n# rms_abs_diff_Eh_per_bohr3={:.12e}\n# max_abs_diff_Eh_per_bohr3={:.12e}\n# max_abs_component={}\n",
        cli.xyz_path, analytic.total_energy, reference_volume, cli.fd_step, rms, max_abs, max_label
    );
    let output = format!("{header}{rows}");
    if let Some(parent) = std::path::Path::new(&cli.out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&cli.out_path, output)?;
    println!("stress_check xyz {}", cli.xyz_path);
    println!("total_Eh {:.12}", analytic.total_energy);
    println!("reference_volume_bohr3 {:.12}", reference_volume);
    println!("fd_step_strain {:.6e}", cli.fd_step);
    println!("rms_abs_diff_Eh_per_bohr3 {:.12e}", rms);
    println!("max_abs_diff_Eh_per_bohr3 {:.12e}", max_abs);
    println!("max_abs_component {}", max_label);
    println!("wrote {}", cli.out_path);
    Ok(())
}

fn finite_difference_stress_components(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicOptions,
    h: f64,
    workers: usize,
    selected_jobs: &[usize],
) -> Result<Vec<f64>> {
    for &job in selected_jobs {
        if job >= 9 {
            return Err(Gfn2Error::InvalidInput(format!(
                "stress component index {job} is outside 0..8"
            )));
        }
    }
    if workers <= 1 || selected_jobs.len() <= 1 {
        let mut out = vec![0.0; 9];
        for &job in selected_jobs {
            let a = job / 3;
            let b = job % 3;
            out[job] = finite_difference_stress_component(system, model, electronic, a, b, h)?;
        }
        return Ok(out);
    }

    let jobs = Arc::new(Mutex::new(selected_jobs.to_vec()));
    let results = Arc::new(Mutex::new(vec![0.0_f64; 9]));
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    let nworkers = workers.min(selected_jobs.len()).max(1);
    let mut handles = Vec::with_capacity(nworkers);
    for _ in 0..nworkers {
        let jobs = Arc::clone(&jobs);
        let results = Arc::clone(&results);
        let errors = Arc::clone(&errors);
        let system = system.clone();
        let model = model.clone();
        let electronic = electronic.clone();
        handles.push(thread::spawn(move || loop {
            let job = {
                let mut guard = jobs.lock().expect("stress_check job mutex poisoned");
                guard.pop()
            };
            let Some(job) = job else {
                break;
            };
            let a = job / 3;
            let b = job % 3;
            match finite_difference_stress_component(&system, &model, &electronic, a, b, h) {
                Ok(value) => {
                    let mut guard = results.lock().expect("stress_check result mutex poisoned");
                    guard[job] = value;
                }
                Err(err) => {
                    let mut guard = errors.lock().expect("stress_check error mutex poisoned");
                    guard.push(format!("{}: {err}", stress_component_name(job)));
                }
            }
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| Gfn2Error::InvalidInput("stress_check worker panicked".to_string()))?;
    }
    let error_message = {
        let errors = errors.lock().expect("stress_check error mutex poisoned");
        if errors.is_empty() {
            None
        } else {
            Some(errors.join("; "))
        }
    };
    if let Some(message) = error_message {
        return Err(Gfn2Error::InvalidInput(format!(
            "stress finite-difference worker errors: {message}"
        )));
    }
    let values = {
        let guard = results.lock().expect("stress_check result mutex poisoned");
        guard.clone()
    };
    Ok(values)
}

fn finite_difference_stress_component(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicOptions,
    a: usize,
    b: usize,
    h: f64,
) -> Result<f64> {
    let volume = system
        .lattice
        .as_ref()
        .ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "stress finite difference requested without lattice".to_string(),
            )
        })?
        .volume();
    let plus = strained_system(system, a, b, h)?;
    let e_plus = evaluate_energy(&plus, model, electronic)?;
    let minus = strained_system(system, a, b, -h)?;
    let e_minus = evaluate_energy(&minus, model, electronic)?;
    Ok((e_plus - e_minus) / (2.0 * h * volume))
}

fn strained_system(system: &PeriodicSystem, a: usize, b: usize, h: f64) -> Result<PeriodicSystem> {
    let mut out = system.clone();
    for atom in &mut out.atoms {
        atom.position = strained_vec(atom.position, a, b, h);
    }
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("stress_check requires a lattice".to_string()))?;
    let cell = gfn2_rs::Mat3::from_columns(
        strained_vec(lattice.cell.col[0], a, b, h),
        strained_vec(lattice.cell.col[1], a, b, h),
        strained_vec(lattice.cell.col[2], a, b, h),
    );
    out.lattice = Some(Lattice::new(cell, lattice.periodic)?);
    Ok(out)
}

fn strained_vec(v: Vec3, a: usize, b: usize, h: f64) -> Vec3 {
    let mut arr = v.to_array();
    let src = arr[a];
    arr[b] += h * src;
    Vec3::new(arr[0], arr[1], arr[2])
}

fn evaluate_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicOptions,
) -> Result<f64> {
    let result = run_electronic_core(system, model, electronic.clone())?;
    Ok(result.total_energy)
}

fn electronic_options(cli: &Cli) -> ElectronicOptions {
    let mut opts = ElectronicOptions::default();
    opts.charge = cli.charge;
    opts.unpaired_electrons = Some(cli.uhf);
    opts.max_scf = cli.max_scf.max(200);
    opts.charge_tolerance = cli.scf_tol.min(1.0e-10);
    opts.mixing = cli.mix;
    opts.electronic_temperature = cli.etemp;
    opts.nprim = AUTO_NPRIM;
    opts.allow_native_d4_reference = true;
    opts.enable_d4 = cli.d4;
    opts.enable_d4_atm = cli.d4_atm;
    opts.enable_aes_scf = cli.aes;
    opts.enable_cn_hamiltonian = cli.cn_hamiltonian;
    // A 1x1x1 mesh is the Gamma point; route it through the Gamma stress path.
    opts.kpoint_grid = match cli.kpoint_grid {
        Some([1, 1, 1]) => None,
        other => other,
    };
    opts.kpoint_shifted = cli.kpoint_shifted;
    opts
}

#[derive(Clone, Debug)]
struct Cli {
    param_path: String,
    xyz_path: String,
    out_path: String,
    angstrom: bool,
    fd_step: f64,
    charge: f64,
    uhf: usize,
    charged_pbc: ChargedCellTreatment,
    max_scf: usize,
    scf_tol: f64,
    mix: f64,
    etemp: f64,
    d4: bool,
    d4_atm: bool,
    aes: bool,
    cn_hamiltonian: bool,
    kpoint_grid: Option<[usize; 3]>,
    kpoint_shifted: bool,
    fd_workers: usize,
    stress_components: Option<Vec<usize>>,
    aes_components: Option<String>,
    aes_real_components: Option<String>,
    aes_recip_components: Option<String>,
    aes_damping_components: Option<String>,
    disable_aes_real: bool,
    disable_aes_recip: bool,
    disable_aes_damping: bool,
    disable_aes_surface: bool,
    disable_aes_self: bool,
    disable_aes_onsite: bool,
}

impl Cli {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut cli = Self {
            param_path: String::new(),
            xyz_path: "examples/water_dimer_pbc_16a.xyz".to_string(),
            out_path: "results/water_dimer_stress_check.tsv".to_string(),
            angstrom: true,
            fd_step: 1.0e-4,
            charge: 0.0,
            uhf: 0,
            charged_pbc: ChargedCellTreatment::Reject,
            max_scf: 200,
            scf_tol: 1.0e-10,
            mix: 0.35,
            etemp: 0.0,
            d4: true,
            d4_atm: true,
            aes: true,
            cn_hamiltonian: true,
            kpoint_grid: None,
            kpoint_shifted: false,
            fd_workers: 1,
            stress_components: None,
            aes_components: None,
            aes_real_components: None,
            aes_recip_components: None,
            aes_damping_components: None,
            disable_aes_real: false,
            disable_aes_recip: false,
            disable_aes_damping: false,
            disable_aes_surface: false,
            disable_aes_self: false,
            disable_aes_onsite: false,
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
                "--fd-step" | "--strain-step" => {
                    i += 1;
                    cli.fd_step = parse_f64(&take_arg(&args, i, "--fd-step")?, "--fd-step")?;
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
                "--charged-pbc" => {
                    i += 1;
                    cli.charged_pbc = parse_charged_pbc(&take_arg(&args, i, "--charged-pbc")?)?;
                }
                "--kgrid" => {
                    i += 1;
                    let nx = take_arg(&args, i, "--kgrid nx")?;
                    let ny = take_arg(&args, i + 1, "--kgrid ny")?;
                    let nz = take_arg(&args, i + 2, "--kgrid nz")?;
                    cli.kpoint_grid = Some([
                        parse_usize(&nx, "--kgrid nx")?,
                        parse_usize(&ny, "--kgrid ny")?,
                        parse_usize(&nz, "--kgrid nz")?,
                    ]);
                    i += 2;
                }
                "--shifted-k" => cli.kpoint_shifted = true,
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
                "--etemp" => {
                    i += 1;
                    cli.etemp = parse_f64(&take_arg(&args, i, "--etemp")?, "--etemp")?;
                }
                "--fd-workers" => {
                    i += 1;
                    cli.fd_workers =
                        parse_usize(&take_arg(&args, i, "--fd-workers")?, "--fd-workers")?.max(1);
                }
                "--stress-components" | "--strain-components" => {
                    i += 1;
                    cli.stress_components = Some(parse_stress_components(&take_arg(
                        &args,
                        i,
                        "--stress-components",
                    )?)?);
                }
                "--aes-components" => {
                    i += 1;
                    cli.aes_components = Some(take_arg(&args, i, "--aes-components")?);
                }
                "--aes-real-components" => {
                    i += 1;
                    cli.aes_real_components = Some(take_arg(&args, i, "--aes-real-components")?);
                }
                "--aes-recip-components" | "--aes-reciprocal-components" => {
                    i += 1;
                    cli.aes_recip_components = Some(take_arg(&args, i, "--aes-recip-components")?);
                }
                "--aes-damping-components" => {
                    i += 1;
                    cli.aes_damping_components =
                        Some(take_arg(&args, i, "--aes-damping-components")?);
                }
                "--disable-aes-real" => cli.disable_aes_real = true,
                "--disable-aes-recip" | "--disable-aes-reciprocal" => cli.disable_aes_recip = true,
                "--disable-aes-damping" => cli.disable_aes_damping = true,
                "--disable-aes-surface" => cli.disable_aes_surface = true,
                "--disable-aes-self" => cli.disable_aes_self = true,
                "--disable-aes-onsite" | "--disable-aes-axc" => cli.disable_aes_onsite = true,
                "--no-d4" => cli.d4 = false,
                "--no-d4-atm" => cli.d4_atm = false,
                "--no-aes" | "--no-aes-scf" => cli.aes = false,
                "--no-cn-hamiltonian" => cli.cn_hamiltonian = false,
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
        if cli.fd_step <= 0.0 {
            return Err(Gfn2Error::InvalidInput(
                "fd-step must be positive".to_string(),
            ));
        }
        Ok(cli)
    }

    fn apply_aes_diagnostics(&self) {
        if let Some(spec) = &self.aes_components {
            env::set_var("GFN2_AES_COMPONENTS", spec);
        }
        if let Some(spec) = &self.aes_real_components {
            env::set_var("GFN2_AES_REAL_COMPONENTS", spec);
        }
        if let Some(spec) = &self.aes_recip_components {
            env::set_var("GFN2_AES_RECIP_COMPONENTS", spec);
            env::set_var("GFN2_AES_RECIPROCAL_COMPONENTS", spec);
        }
        if let Some(spec) = &self.aes_damping_components {
            env::set_var("GFN2_AES_DAMPING_COMPONENTS", spec);
        }
        if self.disable_aes_real {
            env::set_var("GFN2_AES_DISABLE_REAL", "1");
        }
        if self.disable_aes_recip {
            env::set_var("GFN2_AES_DISABLE_RECIP", "1");
            env::set_var("GFN2_AES_DISABLE_RECIPROCAL", "1");
        }
        if self.disable_aes_damping {
            env::set_var("GFN2_AES_DISABLE_DAMPING", "1");
        }
        if self.disable_aes_surface {
            env::set_var("GFN2_AES_DISABLE_SURFACE", "1");
        }
        if self.disable_aes_self {
            env::set_var("GFN2_AES_DISABLE_SELF", "1");
        }
        if self.disable_aes_onsite {
            env::set_var("GFN2_AES_DISABLE_ONSITE", "1");
            env::set_var("GFN2_AES_DISABLE_AXC", "1");
        }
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

fn parse_usize(s: &str, flag: &str) -> Result<usize> {
    s.parse::<usize>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a non-negative integer")))
}

fn parse_charged_pbc(s: &str) -> Result<ChargedCellTreatment> {
    match s.to_ascii_lowercase().as_str() {
        "reject" | "error" | "neutral-only" => Ok(ChargedCellTreatment::Reject),
        "background" | "neutralizing-background" | "uniform-background" => {
            Ok(ChargedCellTreatment::UniformNeutralizingBackground)
        }
        other => Err(Gfn2Error::InvalidInput(format!(
            "--charged-pbc must be reject or background, got {other}"
        ))),
    }
}

fn parse_stress_components(spec: &str) -> Result<Vec<usize>> {
    let text = spec.trim().to_ascii_lowercase();
    let mut out = Vec::new();
    for raw in text.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        match token {
            "all" => out.extend(0..9),
            "diag" | "diagonal" => out.extend([0, 4, 8]),
            "upper" => out.extend([0, 1, 2, 4, 5, 8]),
            "lower" => out.extend([0, 3, 4, 6, 7, 8]),
            "sym" | "symmetric" => out.extend([0, 1, 2, 4, 5, 8]),
            _ => out.push(stress_component_index(token)?),
        }
    }
    if out.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--stress-components did not contain any components".to_string(),
        ));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn stress_component_index(token: &str) -> Result<usize> {
    let bytes = token.as_bytes();
    if bytes.len() != 2 {
        return Err(Gfn2Error::InvalidInput(format!(
            "invalid stress component '{token}', expected xx, xy, ..., zz"
        )));
    }
    let a = axis_index(bytes[0] as char).ok_or_else(|| {
        Gfn2Error::InvalidInput(format!("invalid first axis in stress component '{token}'"))
    })?;
    let b = axis_index(bytes[1] as char).ok_or_else(|| {
        Gfn2Error::InvalidInput(format!("invalid second axis in stress component '{token}'"))
    })?;
    Ok(a * 3 + b)
}

fn axis_index(c: char) -> Option<usize> {
    match c {
        'x' | 'X' => Some(0),
        'y' | 'Y' => Some(1),
        'z' | 'Z' => Some(2),
        _ => None,
    }
}

fn stress_component_name(job: usize) -> &'static str {
    match job {
        0 => "xx",
        1 => "xy",
        2 => "xz",
        3 => "yx",
        4 => "yy",
        5 => "yz",
        6 => "zx",
        7 => "zy",
        8 => "zz",
        _ => "??",
    }
}

fn print_usage() {
    eprintln!(
        "stress_check [--param FILE] [--xyz FILE] [--out FILE] [--angstrom|--bohr] [--charge Q] [--uhf N] [--charged-pbc reject|background] [--fd-step H] [--fd-workers N] [--stress-components xx,xy,zz]\n\
         --angstrom (default) converts the xyz coordinates to Bohr; --bohr takes them as Bohr already\n\
         if --param is omitted, {GFN2_PARAM_ENV} is used; if that is unset too, the bundled param_gfn2-xtb.txt is used\n\
         compares native analytical stress against central finite differences of homogeneous cell strain"
    );
}
