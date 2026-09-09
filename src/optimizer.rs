// SPDX-License-Identifier: GPL-3.0-or-later
//! Native geometry optimization driven by the analytical GFN2-RS gradient.

use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::lattice::Lattice;
use crate::math::{Mat3, Vec3};
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{
    native_analytic_gradient, NativeAnalyticGradientOptions, NativeAnalyticGradientResult,
};
use crate::system::{Atom, PeriodicSystem};
use crate::tda::{td_gfn2_excited_state_gradient, TdGfn2GradientOptions};

/// How much of the unit cell the optimizer may change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CellRelaxation {
    /// Atoms only. The default, and the only meaning a molecule has.
    #[default]
    Fixed,
    /// Shape may change, volume may not. Needs a fully periodic cell: with a
    /// vacuum axis the cell volume is whatever thickness the input chose, and
    /// holding it fixed constrains nothing physical.
    FixedVolume,
    /// Shape and volume both free, on the periodic axes.
    Full,
}

impl CellRelaxation {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::FixedVolume => "volume",
            Self::Full => "full",
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "fixed" | "none" | "off" => Ok(Self::Fixed),
            "volume" | "fixed-volume" | "fixed_volume" | "shape" => Ok(Self::FixedVolume),
            "full" | "all" | "on" => Ok(Self::Full),
            other => Err(Gfn2Error::InvalidInput(format!(
                "--opt-cell expects fixed|volume|full, got {other:?}"
            ))),
        }
    }

    fn relaxes_cell(self) -> bool {
        !matches!(self, Self::Fixed)
    }
}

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
    /// How much of the cell may relax alongside the atoms.
    pub cell_relaxation: CellRelaxation,
    /// Convergence threshold on the free stress components, in Eh/bohr^3.
    /// Ignored unless the cell is relaxing.
    pub stress_tolerance: f64,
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
            cell_relaxation: CellRelaxation::Fixed,
            stress_tolerance: 1.0e-6,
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
    /// Largest free stress component, Eh/bohr^3. Zero when the cell is fixed.
    pub stress_max: f64,
    /// Cell volume in bohr^3, or zero for a molecule.
    pub volume: f64,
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
    /// What the cell was allowed to do.
    pub cell_relaxation: CellRelaxation,
    /// Stress at the final geometry, Eh/bohr^3, unmasked. Zero when the cell
    /// was fixed, because the stress is then not computed.
    pub stress: [[f64; 3]; 3],
    /// Largest free stress component at the final geometry.
    pub max_stress: f64,
}

#[derive(Clone, Debug)]
struct LbfgsPair {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}

// ---------------------------------------------------------------------------
// The coordinates the optimizer steps in
// ---------------------------------------------------------------------------

/// Voigt slot to strain-tensor index, in ASE's order: xx, yy, zz, yz, xz, xy.
/// Tensor convention, not engineering: slot 3 is `eps_yz`, not `2 eps_yz`.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// The parameters the L-BFGS iteration owns.
///
/// Cartesian is the historical space and stays bit-identical: the parameters
/// are the atomic positions, and a step is added to them one component at a
/// time exactly as before.
///
/// The cell space adds six strain parameters on top of *reference* positions.
/// Writing it that way, rather than as "cell vectors plus Cartesian
/// positions", is what makes the two blocks commensurate: a step in the strain
/// moves the atoms with the cell, so the L-BFGS curvature estimate sees one
/// consistent quadratic model instead of two coupled ones.
#[derive(Clone, Debug)]
enum OptSpace {
    Cartesian,
    Cell(CellReference),
}

/// What the strain parameters are measured against.
#[derive(Clone, Debug)]
struct CellReference {
    mode: CellRelaxation,
    /// The cell the strain deforms. Fixed for the whole optimization: the
    /// parameters ARE the deformation, so a moving reference would make the
    /// L-BFGS history refer to coordinates that no longer exist.
    cell0: Mat3,
    periodic: [bool; 3],
    /// Which Voigt slots are free. A slot is free only when both its axes are
    /// periodic: straining a vacuum direction is not a degree of freedom.
    mask: [bool; 6],
    /// Multiplies the dimensionless strain to give the stored parameter, so
    /// that a unit of strain parameter and a unit of atomic displacement are
    /// both lengths and one trust radius governs both. The longest cell vector.
    length_scale: f64,
}

impl OptSpace {
    fn new(system: &PeriodicSystem, mode: CellRelaxation) -> Result<Self> {
        if !mode.relaxes_cell() {
            return Ok(Self::Cartesian);
        }
        let lattice = system.lattice.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "--opt-cell needs a periodic cell; this input has no lattice".to_string(),
            )
        })?;
        let periodic = lattice.periodic;
        let n_periodic = periodic.iter().filter(|&&p| p).count();
        if n_periodic == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--opt-cell needs at least one periodic axis; every axis of this cell is \
                 switched off"
                    .to_string(),
            ));
        }
        if mode == CellRelaxation::FixedVolume && n_periodic != 3 {
            return Err(Gfn2Error::InvalidInput(format!(
                "--opt-cell volume needs all three axes periodic; this cell has {n_periodic}. \
                 The cell volume of a slab or a wire is set by the vacuum thickness the input \
                 chose, so holding it fixed constrains nothing physical. Use --opt-cell full."
            )));
        }
        let mut mask = [false; 6];
        for (slot, &(a, b)) in VOIGT.iter().enumerate() {
            mask[slot] = periodic[a] && periodic[b];
        }
        let length_scale = (0..3)
            .map(|k| lattice.cell.col[k].norm())
            .fold(0.0_f64, f64::max);
        if !(length_scale.is_finite() && length_scale > 0.0) {
            return Err(Gfn2Error::InvalidInput(
                "cell relaxation needs a cell with a finite, positive edge length".to_string(),
            ));
        }
        Ok(Self::Cell(CellReference {
            mode,
            cell0: lattice.cell,
            periodic,
            mask,
            length_scale,
        }))
    }

    fn relaxes_cell(&self) -> bool {
        matches!(self, Self::Cell(_))
    }

    /// The stress components this space is allowed to relax, or `None` on the
    /// Cartesian path.
    fn free_stress_mask(&self) -> Option<[bool; 6]> {
        match self {
            Self::Cartesian => None,
            Self::Cell(reference) => Some(reference.mask),
        }
    }

    /// Parameters describing `system` as it stands: the strain starts at zero
    /// because `cell0` is this system's own cell.
    fn initial_params(&self, system: &PeriodicSystem) -> Vec<f64> {
        let mut params = flatten_positions(system);
        if self.relaxes_cell() {
            params.extend_from_slice(&[0.0; 6]);
        }
        params
    }

    /// Build the system these parameters describe.
    fn apply(&self, params: &[f64], template: &PeriodicSystem) -> Result<PeriodicSystem> {
        match self {
            Self::Cartesian => {
                if params.len() != 3 * template.atoms.len() {
                    return Err(Gfn2Error::InvalidInput(
                        "optimizer parameter length mismatch".to_string(),
                    ));
                }
                let mut out = template.clone();
                for (index, atom) in out.atoms.iter_mut().enumerate() {
                    atom.position = Vec3::new(
                        params[3 * index],
                        params[3 * index + 1],
                        params[3 * index + 2],
                    );
                }
                Ok(out)
            }
            Self::Cell(reference) => {
                let n = template.atoms.len();
                if params.len() != 3 * n + 6 {
                    return Err(Gfn2Error::InvalidInput(
                        "optimizer parameter length mismatch".to_string(),
                    ));
                }
                let f = reference.deformation(&params[3 * n..])?;
                let cell = Mat3::from_columns(
                    mat_apply(f, reference.cell0.col[0]),
                    mat_apply(f, reference.cell0.col[1]),
                    mat_apply(f, reference.cell0.col[2]),
                );
                let lattice = Lattice::new(cell, reference.periodic)?;
                let atoms = (0..n)
                    .map(|index| Atom {
                        z: template.atoms[index].z,
                        position: mat_apply(
                            f,
                            Vec3::new(
                                params[3 * index],
                                params[3 * index + 1],
                                params[3 * index + 2],
                            ),
                        ),
                    })
                    .collect();
                Ok(PeriodicSystem::new(atoms, Some(lattice)))
            }
        }
    }

    /// The gradient with respect to the parameters.
    fn gradient(
        &self,
        params: &[f64],
        result: &NativeAnalyticGradientResult,
        project_translation: bool,
    ) -> Result<Vec<f64>> {
        let cartesian = if project_translation {
            project_out_translation(&result.gradient)
        } else {
            result.gradient.clone()
        };
        match self {
            Self::Cartesian => Ok(flatten_vec3(&cartesian)),
            Self::Cell(reference) => {
                let n = cartesian.len();
                let f = reference.deformation(&params[3 * n..])?;
                // dE/dr0_i = F^T dE/dr_i, because r_i = F r0_i.
                let mut out = Vec::with_capacity(3 * n + 6);
                for g in &cartesian {
                    let g0 = mat_transpose_apply(f, *g);
                    out.push(g0.x);
                    out.push(g0.y);
                    out.push(g0.z);
                }
                out.extend_from_slice(&reference.strain_gradient(result, &params[3 * n..])?);
                Ok(out)
            }
        }
    }

    /// The largest Cartesian distance this step moves anything: an atom, or the
    /// tip of a cell vector. A cell-only step has zero atomic displacement, and
    /// measuring it by the atoms alone would call it no step at all and stop.
    fn step_measure(&self, step: &[f64]) -> f64 {
        match self {
            Self::Cartesian => max_atom_displacement(step),
            Self::Cell(reference) => {
                let n = (step.len() - 6) / 3;
                let atoms = max_atom_displacement(&step[..3 * n]);
                let mut eps = [[0.0_f64; 3]; 3];
                for (slot, &(a, b)) in VOIGT.iter().enumerate() {
                    let value = step[3 * n + slot] / reference.length_scale;
                    eps[a][b] += value;
                    if a != b {
                        eps[b][a] += value;
                    }
                }
                let cell = (0..3)
                    .map(|k| mat_apply(eps, reference.cell0.col[k]).norm())
                    .fold(0.0_f64, f64::max);
                atoms.max(cell)
            }
        }
    }
}

impl CellReference {
    /// The deformation `F` these strain parameters describe.
    ///
    /// `F = I + eps` for [`CellRelaxation::Full`]. For
    /// [`CellRelaxation::FixedVolume`] it is rescaled by `det(I + eps)^(-1/3)`,
    /// which holds the volume at its reference value exactly rather than to
    /// first order in the strain.
    fn deformation(&self, strain: &[f64]) -> Result<[[f64; 3]; 3]> {
        let mut f = [[0.0_f64; 3]; 3];
        for (a, row) in f.iter_mut().enumerate() {
            row[a] = 1.0;
        }
        for (slot, &(a, b)) in VOIGT.iter().enumerate() {
            if !self.mask[slot] {
                continue;
            }
            let value = strain[slot] / self.length_scale;
            f[a][b] += value;
            if a != b {
                f[b][a] += value;
            }
        }
        if self.mode == CellRelaxation::FixedVolume {
            let det = mat_det(f);
            if !(det.is_finite() && det > 1.0e-8) {
                return Err(Gfn2Error::InvalidInput(format!(
                    "cell relaxation produced a degenerate or inverted deformation, det = {det:.3e}"
                )));
            }
            let scale = det.powf(-1.0 / 3.0);
            for row in f.iter_mut() {
                for value in row.iter_mut() {
                    *value *= scale;
                }
            }
        }
        Ok(f)
    }

    /// `dE/d(strain parameter)`, six Voigt slots.
    ///
    /// The crate's stress is `dE/d(applied strain) / V` at fixed fractional
    /// coordinates, and this parametrization keeps the fractional coordinates
    /// fixed by construction (`r = F r0` and `A = F A0` give
    /// `A^-1 r = A0^-1 r0`). A change `d` in the strain applies the strain
    /// `d F^-1` to the current configuration, so
    ///
    /// ```text
    /// dE/dF = G = V sigma F^-T
    /// ```
    ///
    /// For the fixed-volume mode `F = s(eps) M(eps)` with `s = det(M)^(-1/3)`,
    /// and the chain rule adds the term that makes the pure-dilation direction
    /// vanish identically, which is what "fixed volume" means as a constraint.
    fn strain_gradient(
        &self,
        result: &NativeAnalyticGradientResult,
        strain: &[f64],
    ) -> Result<[f64; 6]> {
        let f = self.deformation(strain)?;
        let volume = {
            let cell = Mat3::from_columns(
                mat_apply(f, self.cell0.col[0]),
                mat_apply(f, self.cell0.col[1]),
                mat_apply(f, self.cell0.col[2]),
            );
            cell.volume()
        };
        let f_inv = mat_inverse(f).ok_or_else(|| {
            Gfn2Error::InvalidInput("cell relaxation deformation is singular".to_string())
        })?;
        // G = V sigma F^-T
        let mut g = [[0.0_f64; 3]; 3];
        for (a, row) in g.iter_mut().enumerate() {
            for (c, entry) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for b in 0..3 {
                    sum += result.stress[a][b] * f_inv[c][b];
                }
                *entry = volume * sum;
            }
        }
        // d/d(eps) with the fixed-volume chain rule folded in.
        let (mut m, trace_term) = if self.mode == CellRelaxation::FixedVolume {
            let mut m = [[0.0_f64; 3]; 3];
            for (a, row) in m.iter_mut().enumerate() {
                row[a] = 1.0;
            }
            for (slot, &(a, b)) in VOIGT.iter().enumerate() {
                if !self.mask[slot] {
                    continue;
                }
                let value = strain[slot] / self.length_scale;
                m[a][b] += value;
                if a != b {
                    m[b][a] += value;
                }
            }
            let scale = mat_det(m).powf(-1.0 / 3.0);
            let m_inv = mat_inverse(m).ok_or_else(|| {
                Gfn2Error::InvalidInput("cell relaxation strain is singular".to_string())
            })?;
            let mut trace = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    trace += g[a][b] * m[a][b];
                }
            }
            (Some((scale, m_inv)), trace)
        } else {
            (None, 0.0)
        };
        let mut de_deps = [[0.0_f64; 3]; 3];
        for (a, row) in de_deps.iter_mut().enumerate() {
            for (b, entry) in row.iter_mut().enumerate() {
                *entry = match m.as_mut() {
                    Some((scale, m_inv)) => {
                        *scale * g[a][b] - (*scale / 3.0) * m_inv[b][a] * trace_term
                    }
                    None => g[a][b],
                };
            }
        }
        // Symmetric Voigt: an off-diagonal parameter drives both halves.
        let mut out = [0.0_f64; 6];
        for (slot, &(a, b)) in VOIGT.iter().enumerate() {
            if !self.mask[slot] {
                continue;
            }
            let value = if a == b {
                de_deps[a][b]
            } else {
                de_deps[a][b] + de_deps[b][a]
            };
            out[slot] = value / self.length_scale;
        }
        Ok(out)
    }
}

#[inline]
fn mat_apply(m: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn mat_transpose_apply(m: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
        m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
        m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
    )
}

fn mat_det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mat_inverse(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = mat_det(m);
    if !det.is_finite() || det.abs() < 1.0e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            // Cofactor of (b, a), transposed into (a, b): the adjugate.
            let (r0, r1) = ((b + 1) % 3, (b + 2) % 3);
            let (c0, c1) = ((a + 1) % 3, (a + 2) % 3);
            out[a][b] = (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) * inv_det;
        }
    }
    Some(out)
}

/// Largest magnitude among the stress components a space is free to relax.
///
/// Under a fixed-volume constraint the hydrostatic part cannot be relaxed and
/// is not a convergence failure, so the deviatoric part is what is measured.
fn free_stress_max(
    stress: [[f64; 3]; 3],
    mask: [bool; 6],
    mode: CellRelaxation,
) -> f64 {
    let mut working = stress;
    if mode == CellRelaxation::FixedVolume {
        let trace = (working[0][0] + working[1][1] + working[2][2]) / 3.0;
        for a in 0..3 {
            working[a][a] -= trace;
        }
    }
    let mut worst = 0.0_f64;
    for (slot, &(a, b)) in VOIGT.iter().enumerate() {
        if mask[slot] {
            worst = worst.max(working[a][b].abs());
        }
    }
    worst
}

#[derive(Clone, Debug)]
struct GeometryEval {
    /// The optimizer's own coordinates. On the Cartesian path these are read
    /// back off the system so that a `--wrap` step keeps its historical
    /// behaviour; on the cell path they are carried, so wrapping the evaluated
    /// geometry cannot put a discontinuity into the search direction.
    params: Vec<f64>,
    system: PeriodicSystem,
    result: NativeAnalyticGradientResult,
    opt_gradient: Vec<f64>,
    gradient_rms: f64,
    gradient_max: f64,
    /// Largest free stress component; zero on the Cartesian path.
    stress_max: f64,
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
    let space = OptSpace::new(initial_system, options.cell_relaxation)?;
    if space.relaxes_cell() && matches!(objective, OptObjective::ExcitedState(_)) {
        return Err(Gfn2Error::InvalidInput(
            "cell relaxation is not available on an excited-state surface: the analytic \
             excited-state gradient has no stress counterpart, so there is nothing to relax \
             the cell against"
                .to_string(),
        ));
    }
    // The stress is the cell block of the gradient, so it is computed only
    // when the cell is free.
    gradient_options.compute_stress = space.relaxes_cell();

    let mut current = evaluate(
        &space,
        space.initial_params(initial_system),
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
        // Both blocks must be relaxed: a converged force with an unrelaxed
        // stress is not a relaxed cell.
        let settled = current.gradient_max <= options.gradient_tolerance
            && current.stress_max <= options.stress_tolerance;
        if settled || iteration == options.max_iter {
            history.push(iteration_row(iteration, &current, delta_energy, 0.0, 0));
            observer(&current.system, history.last().expect("row just pushed"));
            converged = settled;
            break;
        }

        let coords = current.params.clone();
        let mut direction = lbfgs_direction(&current.opt_gradient, &pairs);
        if dot(&direction, &current.opt_gradient) >= 0.0 || !all_finite(&direction) {
            direction = current.opt_gradient.iter().map(|&g| -g).collect();
        }
        scale_direction_to_max_step(
            &space,
            &mut direction,
            options.initial_step,
            options.max_step,
        );

        let line = line_search(
            &space,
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
        let s = subtract(&next.params, &coords);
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
        cell_relaxation: options.cell_relaxation,
        stress: current.result.stress,
        max_stress: current.stress_max,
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
    space: &OptSpace,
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
        let accepted_step = space.step_measure(&step_direction);
        if accepted_step < options.min_step {
            break;
        }
        let trial_params = current
            .params
            .iter()
            .zip(step_direction.iter())
            .map(|(&p, &d)| p + d)
            .collect::<Vec<_>>();
        let mut trial_system = space.apply(&trial_params, &current.system)?;
        if options.wrap_positions {
            trial_system.wrap_positions();
        }
        let eval = evaluate(
            space,
            trial_params,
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
    space: &OptSpace,
    params: Vec<f64>,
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
    let opt_gradient = space.gradient(&params, &result, project_translation)?;
    // The reported force residuals stay the ATOMIC block in Eh/bohr, so a
    // `--opt-cell` run's `grad_max` means what it always meant and can be
    // compared with a fixed-cell run of the same system. The cell block has
    // its own residual, the stress.
    let n_atoms = result.gradient.len();
    let atomic = &opt_gradient[..3 * n_atoms];
    let gradient_rms = rms(atomic);
    let gradient_max = max_abs(atomic);
    let stress_max = match space.free_stress_mask() {
        Some(mask) => free_stress_max(
            result.stress,
            mask,
            match space {
                OptSpace::Cell(reference) => reference.mode,
                OptSpace::Cartesian => CellRelaxation::Fixed,
            },
        ),
        None => 0.0,
    };
    // The Cartesian path reads its parameters back off the system, so that a
    // `--wrap` step keeps changing them exactly as it did before this space
    // abstraction existed.
    let params = match space {
        OptSpace::Cartesian => flatten_positions(&system),
        OptSpace::Cell(_) => params,
    };
    Ok(GeometryEval {
        params,
        system,
        result,
        opt_gradient,
        gradient_rms,
        gradient_max,
        stress_max,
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
        stress_max: eval.stress_max,
        volume: eval
            .system
            .lattice
            .as_ref()
            .map(|l| l.volume())
            .unwrap_or(0.0),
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
    if options.cell_relaxation.relaxes_cell()
        && !(options.stress_tolerance.is_finite() && options.stress_tolerance > 0.0)
    {
        return Err(Gfn2Error::InvalidInput(
            "L-BFGS stress_tolerance must be positive and finite when the cell relaxes"
                .to_string(),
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

fn scale_direction_to_max_step(
    space: &OptSpace,
    direction: &mut [f64],
    initial_step: f64,
    max_step: f64,
) {
    for value in direction.iter_mut() {
        *value *= initial_step;
    }
    let max_disp = space.step_measure(direction);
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

#[cfg(test)]
mod cell_space_tests {
    use super::*;
    use crate::electronic::ElectronicOptions;
    use crate::params::Gfn2Parameters;

    fn model() -> Gfn2PbcModel {
        Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().expect("bundled parameters"))
    }

    fn grad_options(stress: bool) -> NativeAnalyticGradientOptions {
        NativeAnalyticGradientOptions {
            electronic: ElectronicOptions {
                charge_tolerance: 1.0e-12,
                max_scf: 400,
                final_polish_iterations: 30,
                ..ElectronicOptions::default()
            },
            scf_tolerance_cap: 1.0e-12,
            compute_stress: stress,
            ..NativeAnalyticGradientOptions::default()
        }
    }

    /// Two hydrogens in a genuinely triclinic cell.
    ///
    /// Triclinic on purpose: with an orthorhombic cell `F`, `F^-T` and `F^T`
    /// are all diagonal, so a transposed contraction in the strain gradient
    /// would pass unnoticed. The edge lengths avoid the round numbers that sit
    /// on a `ceil(cutoff / plane_height)` image-count boundary, where the
    /// energy has a step of ~1e-7 hartree that no finite difference can see
    /// through.
    fn triclinic_h2() -> PeriodicSystem {
        let lattice = Lattice::from_lengths_angles(
            9.37, 10.53, 11.71, 71.0, 83.0, 97.0, [true, true, true],
        )
        .expect("triclinic cell is non-singular");
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.21, 0.13, 0.07),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.51, 0.42, 0.31),
                },
            ],
            Some(lattice),
        )
    }

    fn energy_at(space: &OptSpace, params: &[f64], template: &PeriodicSystem) -> f64 {
        let system = space.apply(params, template).expect("apply parameters");
        let result = native_analytic_gradient(&system, &model(), grad_options(false))
            .expect("energy evaluation");
        assert!(
            result.electronic_result.converged,
            "the finite-difference reference SCC must converge"
        );
        result.total_energy
    }

    /// Every one of the `3N + 6` parameter derivatives against a central
    /// finite difference of the energy the very same `apply` produces.
    ///
    /// This is the test the cell gradient exists to pass: the strain block is
    /// `V sigma F^-T`, and both the inverse and the transpose in that
    /// expression are places where an index swap changes nothing on a cubic
    /// cell and everything on a triclinic one.
    fn assert_parameter_gradient_matches_fd(
        system: &PeriodicSystem,
        mode: CellRelaxation,
        strain0: [f64; 6],
        tolerance: f64,
    ) {
        let space = OptSpace::new(system, mode).expect("cell space");
        let n = system.atoms.len();
        let mut params = space.initial_params(system);
        // Away from zero strain: at eps = 0 the deformation is the identity
        // and F, F^T and F^-T all coincide.
        for (slot, value) in strain0.iter().enumerate() {
            params[3 * n + slot] = *value;
        }

        let deformed = space.apply(&params, system).expect("apply parameters");
        let result = native_analytic_gradient(&deformed, &model(), grad_options(true))
            .expect("analytic gradient");
        assert!(result.electronic_result.converged);
        let analytic = space
            .gradient(&params, &result, false)
            .expect("parameter gradient");
        assert_eq!(analytic.len(), 3 * n + 6);

        let mask = space.free_stress_mask().expect("cell space has a mask");
        let mut worst = 0.0_f64;
        let mut worst_index = 0usize;
        for index in 0..3 * n + 6 {
            if index >= 3 * n && !mask[index - 3 * n] {
                assert_eq!(
                    analytic[index], 0.0,
                    "a masked strain slot must carry exactly zero gradient, slot {}",
                    index - 3 * n
                );
                continue;
            }
            // Atomic parameters are lengths; strain parameters are scaled to
            // lengths too, so one step size serves both.
            let h = 1.0e-4;
            let mut plus = params.clone();
            let mut minus = params.clone();
            plus[index] += h;
            minus[index] -= h;
            let fd = (energy_at(&space, &plus, system) - energy_at(&space, &minus, system))
                / (2.0 * h);
            let diff = (analytic[index] - fd).abs();
            if diff > worst {
                worst = diff;
                worst_index = index;
            }
        }
        println!(
            "[opt] {:?} parameter gradient vs FD: worst {worst:.3e} at index {worst_index}",
            mode
        );
        assert!(
            worst < tolerance,
            "{mode:?}: analytic vs FD parameter gradient differs by {worst:.3e} at index \
             {worst_index} (tolerance {tolerance:.3e})"
        );
    }

    #[test]
    fn full_cell_parameter_gradient_matches_strain_fd() {
        assert_parameter_gradient_matches_fd(
            &triclinic_h2(),
            CellRelaxation::Full,
            [0.031, -0.019, 0.024, 0.013, -0.011, 0.017],
            1.0e-6,
        );
    }

    #[test]
    fn fixed_volume_parameter_gradient_matches_strain_fd() {
        assert_parameter_gradient_matches_fd(
            &triclinic_h2(),
            CellRelaxation::FixedVolume,
            [0.031, -0.019, 0.024, 0.013, -0.011, 0.017],
            1.0e-6,
        );
    }

    /// The fixed-volume deformation preserves the volume exactly, not to first
    /// order in the strain, and the pure-dilation direction of its gradient
    /// vanishes identically.
    #[test]
    fn fixed_volume_preserves_the_volume_and_kills_the_dilation_direction() {
        let system = triclinic_h2();
        let reference_volume = system
            .lattice
            .as_ref()
            .expect("periodic fixture")
            .volume();
        let space = OptSpace::new(&system, CellRelaxation::FixedVolume).expect("cell space");
        let n = system.atoms.len();
        for scale in [1.0e-3, 1.0e-2, 0.1, 0.4] {
            let mut params = space.initial_params(&system);
            for (slot, value) in [0.7, -0.3, 0.5, 0.21, -0.13, 0.09].iter().enumerate() {
                params[3 * n + slot] = scale * value;
            }
            let deformed = space.apply(&params, &system).expect("apply");
            let volume = deformed.lattice.as_ref().expect("cell").volume();
            let relative = (volume - reference_volume).abs() / reference_volume;
            assert!(
                relative < 1.0e-12,
                "fixed-volume strain of size {scale} changed the volume by {relative:.3e}"
            );
        }
        // A pure dilation is not a direction this mode can move in: the
        // deformation is invariant under it, so the energy is too.
        let mut dilated = space.initial_params(&system);
        for slot in 0..3 {
            dilated[3 * n + slot] = 0.05;
        }
        let a = space.apply(&space.initial_params(&system), &system).expect("apply");
        let b = space.apply(&dilated, &system).expect("apply");
        for k in 0..3 {
            let va = a.lattice.as_ref().unwrap().cell.col[k];
            let vb = b.lattice.as_ref().unwrap().cell.col[k];
            assert!(
                (va - vb).norm() < 1.0e-12,
                "a pure dilation must leave the fixed-volume cell unchanged, axis {k}"
            );
        }
    }

    /// A slab may relax only the strains that live in its periodic plane.
    #[test]
    fn a_slab_masks_every_strain_that_touches_the_vacuum_axis() {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(9.37, 0.0, 0.0),
                Vec3::new(0.61, 10.53, 0.0),
                Vec3::new(0.0, 0.0, 40.0),
            ),
            [true, true, false],
        )
        .expect("slab cell");
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.11, 0.07, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.51, 0.13, 0.05),
                },
            ],
            Some(lattice),
        );
        let space = OptSpace::new(&system, CellRelaxation::Full).expect("slab cell space");
        // Voigt order xx, yy, zz, yz, xz, xy: only xx, yy and xy survive.
        assert_eq!(
            space.free_stress_mask().expect("mask"),
            [true, true, false, false, false, true]
        );
        // A masked slot cannot deform the cell even when a step writes into it.
        let n = system.atoms.len();
        let mut params = space.initial_params(&system);
        for slot in [2, 3, 4] {
            params[3 * n + slot] = 0.5;
        }
        let deformed = space.apply(&params, &system).expect("apply");
        let before = system.lattice.as_ref().unwrap().cell;
        let after = deformed.lattice.as_ref().unwrap().cell;
        for k in 0..3 {
            assert!(
                (before.col[k] - after.col[k]).norm() < 1.0e-14,
                "masked strain slots must not move the cell, axis {k}"
            );
        }
        // ... and fixed-volume is refused outright on a slab.
        let err = OptSpace::new(&system, CellRelaxation::FixedVolume)
            .expect_err("fixed volume needs three periodic axes")
            .to_string();
        assert!(err.contains("all three axes periodic"), "{err}");
    }

    /// The step measure has to see a cell-only step, or the line search calls
    /// it smaller than `min_step` and stops before it has moved anything.
    #[test]
    fn the_step_measure_sees_a_cell_only_step() {
        let system = triclinic_h2();
        let space = OptSpace::new(&system, CellRelaxation::Full).expect("cell space");
        let n = system.atoms.len();
        let mut step = vec![0.0; 3 * n + 6];
        step[3 * n] = 0.01; // pure xx strain, no atomic displacement
        let measure = space.step_measure(&step);
        assert!(
            measure > 0.0,
            "a cell-only step must have a non-zero step measure"
        );
        // It is a length: the tip of the strained a-vector moves by
        // eps_xx * |a_x|, and the parameter carries the 1/length_scale.
        let a = system.lattice.as_ref().unwrap().cell.col[0];
        let expected = 0.01 / 11.71_f64.max(a.norm()) * a.x.abs();
        assert!(
            (measure - expected).abs() < 0.2 * expected,
            "step measure {measure:.3e} should be about {expected:.3e}"
        );
    }

    /// `Fixed` keeps the historical Cartesian space, with no strain block at
    /// all, and needs no lattice.
    #[test]
    fn the_fixed_mode_is_the_cartesian_space() {
        let molecule = PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.4, 0.0, 0.0),
                },
            ],
            None,
        );
        let space = OptSpace::new(&molecule, CellRelaxation::Fixed).expect("cartesian space");
        assert!(!space.relaxes_cell());
        assert_eq!(space.free_stress_mask(), None);
        assert_eq!(space.initial_params(&molecule).len(), 6);
        // A molecule cannot relax a cell it does not have, and says so.
        let err = OptSpace::new(&molecule, CellRelaxation::Full)
            .expect_err("no lattice")
            .to_string();
        assert!(err.contains("needs a periodic cell"), "{err}");
    }

    #[test]
    fn cell_relaxation_parses_its_spellings() {
        for (text, expected) in [
            ("fixed", CellRelaxation::Fixed),
            ("none", CellRelaxation::Fixed),
            ("volume", CellRelaxation::FixedVolume),
            ("fixed-volume", CellRelaxation::FixedVolume),
            ("full", CellRelaxation::Full),
            ("FULL", CellRelaxation::Full),
        ] {
            assert_eq!(CellRelaxation::parse(text).unwrap(), expected, "{text}");
        }
        assert!(CellRelaxation::parse("sometimes").is_err());
    }
}
