// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::hessian::HessianMode;
use gfn2_rs::multipole::{parse_multipoles_file, AtomicMultipole};
use gfn2_rs::{
    classical_gradients_stress, classical_hessian, compute_hessian, native_analytic_gradient,
    run_electronic_core, ChargedCellTreatment, ClassicalHessianOptions, D4Options,
    ElectronicOptions, Gfn2Error, Gfn2Parameters, Gfn2PbcModel, GradientOptions,
    HessianOptions, Matrix, NativeAnalyticGradientOptions, PeriodicDimensionality, PeriodicSystem,
    Result, Vec3, GFN2_PARAM_ENV,
};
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
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let params = Gfn2Parameters::load(param_arg)?;
    let mut system = PeriodicSystem::from_xyz_file(&cli.xyz_path)?;
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }
    let mut model = Gfn2PbcModel::new(params);
    model.pbc_electrostatics.charged_cell = cli.charged_pbc;
    if cli.relaxed {
        let mut electronic_options = ElectronicOptions {
            charge: cli.charge,
            enable_d4: cli.relaxed_d4,
            enable_aes_scf: cli.relaxed_aes,
            kpoint_grid: cli.kpoint_grid,
            kpoint_shifted: cli.kpoint_shifted,
            electronic_temperature: cli.etemp,
            enable_cn_hamiltonian: std::env::var("GFN2_DIAG_NO_CN").is_err(),
            max_scf: 500,
            charge_tolerance: 1.0e-12,
            final_polish_iterations: 40,
            ..ElectronicOptions::default()
        };
        if let Some(mesh) = electronic_options.kpoint_grid {
            if mesh == [1, 1, 1] {
                electronic_options.kpoint_grid = None;
            }
        }
        let electronic = {
            let _profile = gfn2_rs::profile::scope("hessian_check.relaxed_scf");
            run_electronic_core(&system, &model, electronic_options.clone())?
        };
        let result = {
            let _profile = gfn2_rs::profile::scope("hessian_check.relaxed_analytic");
            compute_hessian(
                &system,
                &model,
                &electronic,
                HessianOptions {
                    include_fixed_charge: cli.relaxed_fixed_charge,
                    include_d4: cli.relaxed_d4,
                    include_aes_frozen: cli.relaxed_aes,
                    include_cphf_response: cli.relaxed_cphf,
                    include_direct_pulay: cli.relaxed_direct_pulay,
                    mode: cli.hessian_mode,
                    finite_difference_step: cli.step,
                    electronic_options: Some(electronic_options.clone()),
                    cphf: cli.cphf_options(),
                },
            )?
        };
        println!("hessian_check xyz {}", cli.xyz_path);
        println!("relaxed true");
        println!("basis_functions {}", electronic.basis.len());
        println!("scf_iterations {}", electronic.iterations);
        println!("scf_converged {}", electronic.converged);
        println!("include_fixed_charge {}", cli.relaxed_fixed_charge);
        println!("include_d4 {}", cli.relaxed_d4);
        println!("include_aes_frozen {}", cli.relaxed_aes);
        println!("includes_direct_pulay {}", result.includes_direct_pulay);
        println!("includes_cphf_response {}", result.includes_cphf_response);
        // The strategy that actually ran; see `HessianResult::mode_used`.
        println!("hessian_mode_used {:?}", result.mode_used);
        println!(
            "acoustic_sum_rule_max_abs {:.12e}",
            max_acoustic_sum(&result.hessian)
        );
        if cli.analytic_only {
            if !cli.out_path.is_empty() {
                write_matrix(&cli.out_path, &result.hessian)?;
                println!("wrote {}", cli.out_path);
            }
            return Ok(());
        }
        let finite = {
            let _profile = gfn2_rs::profile::scope("hessian_check.relaxed_finite_difference");
            relaxed_finite_difference_hessian(
                &system,
                &model,
                &cli,
                &electronic_options,
                &electronic.atomic_charges,
                &electronic.shell_charges,
                &electronic.multipoles,
            )?
        };
        let max_abs = result.hessian.max_abs_diff(&finite);
        println!("fd_step_bohr {:.6e}", cli.step);
        println!("max_abs_diff_Eh_per_bohr2 {:.12e}", max_abs);
        println!("tolerance {:.12e}", cli.tol);
        if !cli.out_path.is_empty() {
            write_matrix_comparison(&cli.out_path, &result.hessian, &finite)?;
            println!("wrote {}", cli.out_path);
        }
        if max_abs > cli.tol {
            return Err(Gfn2Error::InvalidInput(format!(
                "relaxed Hessian finite-difference check failed: max_abs={max_abs:.3e} > tol={:.3e}",
                cli.tol
            )));
        }
        return Ok(());
    }
    let charges = if cli.charges_path.is_empty() {
        vec![0.0; system.atoms.len()]
    } else {
        gfn2_rs::system::parse_charges_file(&cli.charges_path, system.atoms.len())?
    };
    let multipoles = if cli.aes {
        if cli.multipoles_path.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "--aes/--aes-only requires --multipoles FILE".to_string(),
            ));
        }
        parse_multipoles_file(&cli.multipoles_path, system.atoms.len())?
    } else {
        Vec::new()
    };
    let analytic = {
        let _profile = gfn2_rs::profile::scope("hessian_check.analytic");
        let mut hessian = if cli.repulsion || cli.scc || cli.d4 {
            classical_hessian(
                &system,
                &model,
                Some(&charges),
                ClassicalHessianOptions {
                    include_repulsion: cli.repulsion,
                    include_scc: cli.scc,
                    include_d4: cli.d4,
                    d4: D4Options::default(),
                    finite_difference_step: cli.step,
                },
            )?
            .hessian
        } else {
            Matrix::zeros(3 * system.atoms.len(), 3 * system.atoms.len())
        };
        if cli.aes {
            let aes_hessian =
                gfn2_rs::hessian::aes_frozen_multipole_hessian(&system, &model, &multipoles)?;
            add_matrix(&mut hessian, &aes_hessian)?;
        }
        hessian
    };
    if cli.analytic_only {
        let asr = max_acoustic_sum(&analytic);
        println!("hessian_check xyz {}", cli.xyz_path);
        println!("analytic_only true");
        println!("acoustic_sum_rule_max_abs {:.12e}", asr);
        if !cli.out_path.is_empty() {
            write_matrix(&cli.out_path, &analytic)?;
            println!("wrote {}", cli.out_path);
        }
        return Ok(());
    }
    let finite = {
        let _profile = gfn2_rs::profile::scope("hessian_check.finite_difference");
        finite_difference_hessian(&system, &model, &charges, &multipoles, &cli)?
    };
    let max_abs = analytic.max_abs_diff(&finite);
    let asr = max_acoustic_sum(&analytic);
    println!("hessian_check xyz {}", cli.xyz_path);
    println!("fd_step_bohr {:.6e}", cli.step);
    println!("max_abs_diff_Eh_per_bohr2 {:.12e}", max_abs);
    println!("acoustic_sum_rule_max_abs {:.12e}", asr);
    println!("tolerance {:.12e}", cli.tol);
    if !cli.out_path.is_empty() {
        write_matrix_comparison(&cli.out_path, &analytic, &finite)?;
        println!("wrote {}", cli.out_path);
    }
    if max_abs > cli.tol {
        return Err(Gfn2Error::InvalidInput(format!(
            "Hessian finite-difference check failed: max_abs={max_abs:.3e} > tol={:.3e}",
            cli.tol
        )));
    }
    Ok(())
}

fn finite_difference_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    multipoles: &[AtomicMultipole],
    cli: &Cli,
) -> Result<Matrix> {
    let ndim = 3 * system.atoms.len();
    let mut out = Matrix::zeros(ndim, ndim);
    for col in 0..ndim {
        let atom = col / 3;
        let axis = col % 3;
        let mut plus = system.clone();
        add_axis(&mut plus.atoms[atom].position, axis, cli.step);
        let gp = fixed_charge_gradient(&plus, model, charges, multipoles, cli)?;
        let mut minus = system.clone();
        add_axis(&mut minus.atoms[atom].position, axis, -cli.step);
        let gm = fixed_charge_gradient(&minus, model, charges, multipoles, cli)?;
        for row in 0..ndim {
            out[(row, col)] = (gp[row] - gm[row]) / (2.0 * cli.step);
        }
    }
    Ok(out)
}

fn relaxed_finite_difference_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    cli: &Cli,
    electronic_options: &ElectronicOptions,
    seed_charges: &[f64],
    seed_shell_charges: &[f64],
    seed_multipoles: &[AtomicMultipole],
) -> Result<Matrix> {
    let ndim = 3 * system.atoms.len();
    let mut out = Matrix::zeros(ndim, ndim);
    for col in 0..ndim {
        let atom = col / 3;
        let axis = col % 3;
        let mut plus = system.clone();
        add_axis(&mut plus.atoms[atom].position, axis, cli.step);
        let gp = relaxed_gradient(
            &plus,
            model,
            cli,
            electronic_options,
            seed_charges,
            seed_shell_charges,
            seed_multipoles,
        )?;
        let mut minus = system.clone();
        add_axis(&mut minus.atoms[atom].position, axis, -cli.step);
        let gm = relaxed_gradient(
            &minus,
            model,
            cli,
            electronic_options,
            seed_charges,
            seed_shell_charges,
            seed_multipoles,
        )?;
        for row in 0..ndim {
            out[(row, col)] = (gp[row] - gm[row]) / (2.0 * cli.step);
        }
    }
    Ok(out)
}

fn relaxed_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    cli: &Cli,
    electronic_options: &ElectronicOptions,
    seed_charges: &[f64],
    seed_shell_charges: &[f64],
    seed_multipoles: &[AtomicMultipole],
) -> Result<Vec<f64>> {
    // Seed each displaced SCF from the reference geometry's converged charges, so
    // it starts near the fixed point (few iterations, no from-zero sloshing).
    // The converged density is guess-independent, so the FD reference is exact.
    let mut seeded = electronic_options.clone();
    seeded.initial_atomic_charges = Some(seed_charges.to_vec());
    seeded.initial_shell_charges = Some(seed_shell_charges.to_vec());
    seeded.initial_multipoles = Some(seed_multipoles.to_vec());
    let result = native_analytic_gradient(
        system,
        model,
        NativeAnalyticGradientOptions {
            electronic: seeded,
            include_repulsion: cli.relaxed_fixed_charge,
            include_scc: cli.relaxed_fixed_charge,
            include_d4: cli.relaxed_d4,
            include_aes: cli.relaxed_aes,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        },
    )?;
    let mut out = Vec::with_capacity(3 * result.gradient.len());
    for g in result.gradient {
        out.push(g.x);
        out.push(g.y);
        out.push(g.z);
    }
    Ok(out)
}

fn fixed_charge_gradient(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    multipoles: &[AtomicMultipole],
    cli: &Cli,
) -> Result<Vec<f64>> {
    let nat = system.atoms.len();
    let mut gradient = vec![Vec3::zero(); nat];
    if cli.repulsion || cli.scc || cli.d4 {
        let mut options = GradientOptions::default();
        options.include_repulsion = cli.repulsion;
        options.include_scc = cli.scc;
        options.include_d4 = cli.d4;
        options.d4 = D4Options::default();
        options.compute_stress = false;
        let result = classical_gradients_stress(system, model, Some(charges), options)?;
        for (dst, src) in gradient.iter_mut().zip(result.gradient.iter()) {
            *dst += *src;
        }
    }
    if cli.aes {
        let aes_gradient = match gfn2_rs::periodic_dimensionality(system.lattice.as_ref()) {
            PeriodicDimensionality::ZeroD | PeriodicDimensionality::OneD { .. } => {
                gfn2_rs::aes::direct_aes_explicit_gradient(
                    system,
                    &model.params,
                    multipoles,
                    model.cutoffs.aes,
                )?
            }
            PeriodicDimensionality::TwoD { .. } | PeriodicDimensionality::ThreeD => {
                gfn2_rs::aes::ewald_aes_explicit_gradient(
                    system,
                    &model.params,
                    multipoles,
                    model.ewald,
                    model.pbc_electrostatics.charged_cell,
                    model.cutoffs.aes,
                )?
            }
        };
        for (dst, src) in gradient.iter_mut().zip(aes_gradient.iter()) {
            *dst += *src;
        }
    }
    let mut out = Vec::with_capacity(3 * nat);
    for g in gradient {
        out.push(g.x);
        out.push(g.y);
        out.push(g.z);
    }
    Ok(out)
}

fn add_matrix(dst: &mut Matrix, src: &Matrix) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "Hessian matrix shape mismatch".to_string(),
        ));
    }
    for i in 0..dst.rows() {
        for j in 0..dst.cols() {
            dst[(i, j)] += src[(i, j)];
        }
    }
    Ok(())
}

fn write_matrix_comparison(path: &str, analytic: &Matrix, finite: &Matrix) -> Result<()> {
    let mut text = String::from("row\tcol\tanalytic\tfinite_difference\tdiff\tabs_diff\n");
    for row in 0..analytic.rows() {
        for col in 0..analytic.cols() {
            let a = analytic[(row, col)];
            let f = finite[(row, col)];
            let d = a - f;
            text.push_str(&format!(
                "{row}\t{col}\t{a:.12e}\t{f:.12e}\t{d:.12e}\t{:.12e}\n",
                d.abs()
            ));
        }
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, text)?;
    Ok(())
}

fn write_matrix(path: &str, matrix: &Matrix) -> Result<()> {
    let mut text = String::from("row\tcol\tvalue\n");
    for row in 0..matrix.rows() {
        for col in 0..matrix.cols() {
            text.push_str(&format!("{row}\t{col}\t{:.12e}\n", matrix[(row, col)]));
        }
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, text)?;
    Ok(())
}

fn add_axis(v: &mut Vec3, axis: usize, delta: f64) {
    match axis {
        0 => v.x += delta,
        1 => v.y += delta,
        2 => v.z += delta,
        _ => unreachable!(),
    }
}

fn max_acoustic_sum(hessian: &Matrix) -> f64 {
    let nat = hessian.rows() / 3;
    let mut max_abs = 0.0_f64;
    for atom_a in 0..nat {
        for alpha in 0..3 {
            let row = 3 * atom_a + alpha;
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom_b in 0..nat {
                    sum += hessian[(row, 3 * atom_b + beta)];
                }
                max_abs = max_abs.max(sum.abs());
            }
        }
    }
    max_abs
}

#[derive(Clone, Debug)]
struct Cli {
    param_path: String,
    xyz_path: String,
    charges_path: String,
    multipoles_path: String,
    out_path: String,
    angstrom: bool,
    step: f64,
    tol: f64,
    repulsion: bool,
    scc: bool,
    d4: bool,
    aes: bool,
    analytic_only: bool,
    relaxed: bool,
    relaxed_fixed_charge: bool,
    relaxed_d4: bool,
    relaxed_aes: bool,
    relaxed_direct_pulay: bool,
    relaxed_cphf: bool,
    hessian_mode: HessianMode,
    charge: f64,
    etemp: f64,
    kpoint_grid: Option<[usize; 3]>,
    kpoint_shifted: bool,
    charged_pbc: ChargedCellTreatment,
    /// CPHF residual tolerance; `None` keeps [`HESSIAN_CPHF_DEFAULTS`].
    ///
    /// Worth having on THIS binary in particular: the relaxed Hessian is
    /// first order in the CPHF solution error, so a residual that looks
    /// structural at the default `1e-8` can simply be the iterative solver's
    /// stopping point. Tightening it is how one tells the two apart, and
    /// before this flag existed that required editing the source.
    cphf_tol: Option<f64>,
    cphf_max_iter: usize,
}

impl Cli {
    fn cphf_options(&self) -> gfn2_rs::CphfOptions {
        gfn2_rs::CphfOptions {
            tol: self
                .cphf_tol
                .unwrap_or(gfn2_rs::hessian::HESSIAN_CPHF_DEFAULTS.tol),
            max_iter: self.cphf_max_iter,
        }
    }
}

impl Cli {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut cli = Self {
            param_path: String::new(),
            xyz_path: "examples/h2.xyz".to_string(),
            charges_path: String::new(),
            multipoles_path: String::new(),
            out_path: String::new(),
            angstrom: true,
            step: 1.0e-4,
            tol: 1.0e-5,
            repulsion: true,
            scc: true,
            d4: false,
            aes: false,
            analytic_only: false,
            relaxed: false,
            relaxed_fixed_charge: true,
            relaxed_d4: true,
            relaxed_aes: true,
            relaxed_direct_pulay: true,
            relaxed_cphf: true,
            hessian_mode: HessianMode::Analytic,
            charge: 0.0,
            etemp: 0.0,
            kpoint_grid: None,
            kpoint_shifted: false,
            charged_pbc: ChargedCellTreatment::Reject,
            cphf_tol: None,
            cphf_max_iter: gfn2_rs::hessian::HESSIAN_CPHF_DEFAULTS.max_iter,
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
                "--charges" => {
                    i += 1;
                    cli.charges_path = take_arg(&args, i, "--charges")?;
                }
                "--multipoles" => {
                    i += 1;
                    cli.multipoles_path = take_arg(&args, i, "--multipoles")?;
                }
                "--out" => {
                    i += 1;
                    cli.out_path = take_arg(&args, i, "--out")?;
                }
                "--step" => {
                    i += 1;
                    cli.step = parse_positive_f64(&take_arg(&args, i, "--step")?, "--step")?;
                }
                "--tol" => {
                    i += 1;
                    cli.tol = parse_positive_f64(&take_arg(&args, i, "--tol")?, "--tol")?;
                }
                "--charge" => {
                    i += 1;
                    cli.charge = take_arg(&args, i, "--charge")?
                        .parse::<f64>()
                        .map_err(|_| {
                            Gfn2Error::InvalidInput("--charge must be a number".to_string())
                        })?;
                }
                "--kgrid" => {
                    let nx = take_arg(&args, i + 1, "--kgrid nx")?;
                    let ny = take_arg(&args, i + 2, "--kgrid ny")?;
                    let nz = take_arg(&args, i + 3, "--kgrid nz")?;
                    cli.kpoint_grid = Some([
                        parse_positive_usize(&nx, "--kgrid nx")?,
                        parse_positive_usize(&ny, "--kgrid ny")?,
                        parse_positive_usize(&nz, "--kgrid nz")?,
                    ]);
                    i += 3;
                }
                "--etemp" => {
                    i += 1;
                    cli.etemp = parse_positive_f64(&take_arg(&args, i, "--etemp")?, "--etemp")?;
                }
                "--shifted-k" => cli.kpoint_shifted = true,
                "--cphf-tol" => {
                    i += 1;
                    let raw = args.get(i).ok_or_else(|| {
                        Gfn2Error::InvalidInput("--cphf-tol needs a value".to_string())
                    })?;
                    let value: f64 = raw.parse().map_err(|_| {
                        Gfn2Error::InvalidInput(format!("invalid --cphf-tol value {raw:?}"))
                    })?;
                    if !(value.is_finite() && value > 0.0) {
                        return Err(Gfn2Error::InvalidInput(
                            "--cphf-tol must be positive and finite".to_string(),
                        ));
                    }
                    cli.cphf_tol = Some(value);
                }
                "--cphf-max-iter" => {
                    i += 1;
                    let raw = args.get(i).ok_or_else(|| {
                        Gfn2Error::InvalidInput("--cphf-max-iter needs a value".to_string())
                    })?;
                    let value: usize = raw.parse().map_err(|_| {
                        Gfn2Error::InvalidInput(format!("invalid --cphf-max-iter value {raw:?}"))
                    })?;
                    if value == 0 {
                        return Err(Gfn2Error::InvalidInput(
                            "--cphf-max-iter must be positive".to_string(),
                        ));
                    }
                    cli.cphf_max_iter = value;
                }
                "--charged-pbc" => {
                    i += 1;
                    cli.charged_pbc =
                        parse_charged_pbc(&take_arg(args.as_slice(), i, "--charged-pbc")?)?;
                }
                "--angstrom" => cli.angstrom = true,
                "--bohr" => cli.angstrom = false,
                "--repulsion-only" => {
                    cli.repulsion = true;
                    cli.scc = false;
                    cli.d4 = false;
                    cli.aes = false;
                }
                "--scc-only" => {
                    cli.repulsion = false;
                    cli.scc = true;
                    cli.d4 = false;
                    cli.aes = false;
                }
                "--d4-only" => {
                    cli.repulsion = false;
                    cli.scc = false;
                    cli.d4 = true;
                    cli.aes = false;
                }
                "--aes-only" => {
                    cli.repulsion = false;
                    cli.scc = false;
                    cli.d4 = false;
                    cli.aes = true;
                }
                "--d4" => {
                    cli.d4 = true;
                }
                "--aes" => cli.aes = true,
                "--analytic-only" => cli.analytic_only = true,
                "--relaxed" => cli.relaxed = true,
                "--no-fixed-charge" => cli.relaxed_fixed_charge = false,
                "--no-d4" => {
                    cli.d4 = false;
                    cli.relaxed_d4 = false;
                }
                "--no-aes" => {
                    cli.aes = false;
                    cli.relaxed_aes = false;
                }
                "--no-direct-pulay" => cli.relaxed_direct_pulay = false,
                "--no-cphf-response" => cli.relaxed_cphf = false,
                "--hessian-mode" => {
                    i += 1;
                    cli.hessian_mode = parse_hessian_mode(&take_arg(&args, i, "--hessian-mode")?)?;
                }
                "--no-scc" => cli.scc = false,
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
        if !cli.relaxed && !cli.repulsion && !cli.scc && !cli.d4 && !cli.aes {
            return Err(Gfn2Error::InvalidInput(
                "at least one Hessian term must be enabled".to_string(),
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

fn parse_positive_f64(s: &str, flag: &str) -> Result<f64> {
    let value = s
        .parse::<f64>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a number")))?;
    if !(value.is_finite() && value > 0.0) {
        return Err(Gfn2Error::InvalidInput(format!(
            "{flag} must be positive and finite"
        )));
    }
    Ok(value)
}

fn parse_positive_usize(s: &str, flag: &str) -> Result<usize> {
    let value = s
        .parse::<usize>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be an integer")))?;
    if value == 0 {
        return Err(Gfn2Error::InvalidInput(format!("{flag} must be >= 1")));
    }
    Ok(value)
}

fn parse_charged_pbc(s: &str) -> Result<ChargedCellTreatment> {
    match s.to_ascii_lowercase().as_str() {
        "reject" | "none" => Ok(ChargedCellTreatment::Reject),
        "background" | "uniform" | "uniform-background" => {
            Ok(ChargedCellTreatment::UniformNeutralizingBackground)
        }
        other => Err(Gfn2Error::InvalidInput(format!(
            "--charged-pbc must be reject or background, got {other}"
        ))),
    }
}

fn parse_hessian_mode(s: &str) -> Result<HessianMode> {
    match s.to_ascii_lowercase().as_str() {
        "analytic" => Ok(HessianMode::Analytic),
        "semi-numerical" => Ok(HessianMode::SemiNumerical),
        "fd" => Ok(HessianMode::FiniteDifference),
        other => Err(Gfn2Error::InvalidInput(format!(
            "--hessian-mode must be analytic, semi-numerical or fd, got {other}"
        ))),
    }
}

fn print_usage() {
    println!(
        "usage: hessian_check [--param FILE] [--xyz FILE] [--charges FILE] [--multipoles FILE] [--angstrom|--bohr] \\
         [--step H] [--tol TOL] [--out TSV] [--analytic-only] [--repulsion-only|--scc-only|--d4-only|--aes-only|--d4|--aes|--no-scc]\n\
         hessian_check --relaxed [--charge Q] [--kgrid NX NY NZ] [--shifted-k] [--charged-pbc reject|background] [--no-fixed-charge] [--no-d4] [--no-aes] [--no-direct-pulay] [--no-cphf-response]\n\
  --cphf-tol X --cphf-max-iter N   CPHF response solver controls (default 1e-8, 200).\n\
  \x20                    The relaxed Hessian is FIRST ORDER in the CPHF solution error, so\n\
  \x20                    tightening the tolerance is how one tells an iterative stopping\n\
  \x20                    point from a structural residual.\n\
         --hessian-mode MODE      relaxed Hessian strategy: analytic (default) | semi-numerical | fd\n\
         If --param is omitted, {GFN2_PARAM_ENV} is used; if that is unset too, the bundled param_gfn2-xtb.txt is used."
    );
}
