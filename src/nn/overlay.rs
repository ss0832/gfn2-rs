// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB parameter-shift application: maps bounded PSPN
//! head outputs onto a per-atom [`AtomOverlay`] plus shifted global scalings.
//!
//! The learnable set `I_learn` follows the NN-xTB paper (checked against its
//! Supplementary Note 1 once the SI was obtained; the mapping and deliberate
//! exclusions are recorded in `docs/nn-xtb.md`, section
//! "NN-xTB: paper/capsule divergence record"):
//! * atom-wise: `GAM` (eta), `GAM3` (Gamma), `REPA` (alpha), `REPB`
//!   (Z_eff), `DPOL`, `QPOL`;
//! * shell-wise (per shell slot): `lev` (H_{a,l}), `exp` (zeta), `KCN`,
//!   `POLY`, `LPAR`;
//! * global: Wolfsberg shell scalings and dispersion/damping prefactors.
//!
//! The paper's two extra learnable radii (`R_atom` = `rcov`, `R_cov` = `arad`)
//! are learnable too, and covered to second order: `arad` rides the H0 shell
//! polynomial's pair radius, `rcov` rides the coordination number into its two
//! consumers (the H0 onsite level and the AES damping radius).
//!
//! Shifts are ADDITIVE on the baseline: `p' = p + B(x) * s_type`, with the
//! bounded head output `B(x) in [-1/2, 1/2]` and a per-head denormalization
//! scale `s_type` frozen from the baseline parameter statistics. Zero head
//! output therefore reproduces plain GFN2 bit-identically, and shell slots
//! that are absent in the baseline (`None` couplings) stay absent.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::nn::heads::{HeadKind, HeadSpec};
use crate::params::{AtomOverlay, Gfn2Parameters};
use std::collections::HashMap;

/// Fixed number of shell slots per atom in the head layout (GFN2 elements
/// carry at most 3 shells; slot 3 is headroom and normally unused).
pub const MAX_SHELL_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomWiseKey {
    Gam,
    Gam3,
    Repa,
    Repb,
    Dpol,
    Qpol,
    /// Per-atom Pauling electronegativity for the H0 `enscale` factor (the
    /// NN-xTB learnable `en`): additive shift on the element-table value,
    /// carried by `AtomOverlay::per_atom_en` and consumed through
    /// `Gfn2Parameters::pauling_en_for_atom` at every H0 path.
    En,
    /// Per-atom GFN2 coordination-counting radius (SI `R_atom`, capsule
    /// `rcov`): additive shift on `covalent_radius_d3_bohr`, carried by
    /// `AtomOverlay::per_atom_cn_radius` and consumed through
    /// `Gfn2Parameters::cn_radius_for_atom` by every GFN2 CN builder and jet
    /// (the D4 covCN keeps its frozen radii).
    Rcov,
    /// Per-atom H0 polynomial-scaling radius (SI `R_cov`, capsule `arad`):
    /// additive shift on `atomic_radius_bohr`, consumed through
    /// `Gfn2Parameters::poly_radius_for_atom` by every `shell_poly_factor*`.
    Arad,
    /// Per-atom AES damping base radius (SI `R0`, capsule `mprad`): additive
    /// shift on `multipole_radius_bohr`, consumed through
    /// `Gfn2Parameters::multipole_radius_for_atom` by every damping-radius
    /// map and jet.
    Mprad,
    /// Per-atom AES damping valence CN (capsule `mpvcn`): additive shift on
    /// `multipole_valence_cn`, consumed through
    /// `Gfn2Parameters::multipole_valence_cn_for_atom`.
    Mpvcn,
}

impl AtomWiseKey {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gam => "gam",
            Self::Gam3 => "gam3",
            Self::Repa => "repa",
            Self::Repb => "repb",
            Self::Dpol => "dpol",
            Self::Qpol => "qpol",
            Self::En => "en",
            Self::Rcov => "rcov",
            Self::Arad => "arad",
            Self::Mprad => "mprad",
            Self::Mpvcn => "mpvcn",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellWiseKey {
    Lev,
    Exp,
    Kcn,
    Poly,
    Lpar,
    /// Shell-resolved third-order kernel multiplier `K_{a,l}` (the official
    /// NN-xTB `3rd_scale`): additive shift on the baseline value 1.0.
    Third,
}

impl ShellWiseKey {
    pub fn name(self) -> &'static str {
        match self {
            Self::Lev => "lev",
            Self::Exp => "exp",
            Self::Kcn => "kcn",
            Self::Poly => "poly",
            Self::Lpar => "lpar",
            Self::Third => "third",
        }
    }
}

/// The learnable parameter selection.
#[derive(Clone, Debug)]
pub struct LearnSchema {
    pub atomwise: Vec<AtomWiseKey>,
    pub shellwise: Vec<ShellWiseKey>,
    /// `$globpar` keys (lower-case).
    pub globals: Vec<String>,
}

impl LearnSchema {
    /// The v0.5.0 default `I_learn`, matched against the paper's
    /// Supplementary Note 1 (Tables I and II):
    /// * atom-wise (Table I): eta (GAM), Gamma (GAM3), alpha (REPA),
    ///   Y_eff (REPB), f-mu-XC (DPOL), f-Theta-XC (QPOL); shell-wise:
    ///   H_{a,l} (lev), zeta (exp), H_CN (KCN), k_poly (POLY),
    ///   kappa (LPAR).
    /// * global (Table II, restricted to keys that exist in the GFN2
    ///   parameter file and are actually read at runtime): the
    ///   Wolfsberg shell scalings (ks, kp, kd, ksd, kpd), the
    ///   polarization-function scaling (kdiff = the paper's k_pol), the
    ///   electronegativity scaling (enscale = k_EN), the repulsion
    ///   exponent (kexp = k_rep), the third-order per-l scalings
    ///   (gam3s/gam3p/gam3d1/gam3d2, the closest match to the paper's
    ///   K_s/K_p/K_d), the five AES multipole constants
    ///   (aesdmp3 = a3, aesdmp5 = a5, aesexp = k_exp,
    ///   aesshift = Delta_val, aesrmax = R_max), and the D4 damping and
    ///   scaling constants (a1, a2, s8, s9; s6 is fixed at 1 in GFN2 and
    ///   not present in the file).
    ///
    /// The shell-wise third-order scaling `K_{a,l}` (the official
    /// `3rd_scale`) IS learnable here as `shell.third` — an additive shift on
    /// the baseline multiplier 1.0. The per-atom electronegativity `en` IS
    /// learnable as `atom.en`: the historical `pauling_en(z)` H0-prefactor
    /// call sites were consolidated into the single shared
    /// `electronic::h0_scaling` (SCF, gradient, Hessian/CPHF, k-point, TD),
    /// which reads `Gfn2Parameters::pauling_en_for_atom`. The D4 covCN
    /// electronegativity weighting is a DIFFERENT constant set (mctc-lib
    /// covCN) and deliberately stays table-driven.
    ///
    /// The four RADIUS classes ARE learnable since this revision (user order
    /// 2026-08-27): `atom.rcov` (SI `R_atom`, the CN counting radius),
    /// `atom.arad` (SI `R_cov`, the H0 polynomial radius), `atom.mprad`
    /// (SI `R0`, the AES damping base radius) and `atom.mpvcn` (the AES
    /// damping valence CN) — each an additive per-atom shift on its table,
    /// materialized into `AtomOverlay::per_atom_*` and consumed through the
    /// `Gfn2Parameters::*_for_atom` accessors by every value AND derivative
    /// path (the D4 covCN keeps its frozen radii by design). Their `dE/dp`
    /// runs on the frozen-functional FD probe route (the CN is recomputed
    /// from the probe's radii there), and all four are covered to SECOND order
    /// as well, so the whole shipped schema takes the fully analytic NN
    /// Hessian rather than the semi-numerical route. Still not learnable: the
    /// dxtb-only W_exp (a compile-time constant here).
    pub fn default_v050() -> Self {
        Self {
            atomwise: vec![
                AtomWiseKey::Gam,
                AtomWiseKey::Gam3,
                AtomWiseKey::Repa,
                AtomWiseKey::Repb,
                AtomWiseKey::Dpol,
                AtomWiseKey::Qpol,
                AtomWiseKey::En,
                AtomWiseKey::Rcov,
                AtomWiseKey::Arad,
                AtomWiseKey::Mprad,
                AtomWiseKey::Mpvcn,
            ],
            shellwise: vec![
                ShellWiseKey::Lev,
                ShellWiseKey::Exp,
                ShellWiseKey::Kcn,
                ShellWiseKey::Poly,
                ShellWiseKey::Lpar,
                ShellWiseKey::Third,
            ],
            globals: [
                "ks", "kp", "kd", "ksd", "kpd", "kdiff", "enscale", "kexp", "gam3s", "gam3p",
                "gam3d1", "gam3d2", "aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax", "a1",
                "a2", "s8", "s9", "alphaj",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        }
    }

    /// Reconstruct the schema a trained model was built with from its header
    /// head names (`atom.<key>` / `shell.<key>` / `global.<key>`), so models
    /// trained before a schema extension keep loading: the calculator then
    /// only asks for the heads the model actually has.
    /// This schema without the named heads.
    ///
    /// For a consumer that covers only part of the schema. Nothing in the tree
    /// needs it today - the analytic NN Hessian's `IMPLEMENTED_HEADS` covers
    /// the shipped schema head for head as of the `atom.rcov` Eq. 25 families -
    /// but that guard rejects an uncovered head rather than dropping it, so
    /// this is how the NEXT head gets staged: extend the schema, restrict the
    /// second-derivative consumers, land the families, remove the restriction.
    ///
    /// Names that are not in the schema are ignored, so a caller that wants the
    /// removal to MEAN something should assert that the head count dropped.
    pub fn without_heads(&self, names: &[&str]) -> Self {
        let drop = |name: &str| names.contains(&name);
        Self {
            atomwise: self
                .atomwise
                .iter()
                .copied()
                .filter(|k| !drop(&format!("atom.{}", k.name())))
                .collect(),
            shellwise: self
                .shellwise
                .iter()
                .copied()
                .filter(|k| !drop(&format!("shell.{}", k.name())))
                .collect(),
            globals: self
                .globals
                .iter()
                .filter(|g| !drop(&format!("global.{g}")))
                .cloned()
                .collect(),
        }
    }

    pub fn from_head_names<'a, I: IntoIterator<Item = &'a str>>(names: I) -> Result<Self> {
        let mut atomwise = Vec::new();
        let mut shellwise = Vec::new();
        let mut globals = Vec::new();
        for name in names {
            if let Some(key) = name.strip_prefix("atom.") {
                let k = match key {
                    "gam" => AtomWiseKey::Gam,
                    "gam3" => AtomWiseKey::Gam3,
                    "repa" => AtomWiseKey::Repa,
                    "repb" => AtomWiseKey::Repb,
                    "dpol" => AtomWiseKey::Dpol,
                    "qpol" => AtomWiseKey::Qpol,
                    "en" => AtomWiseKey::En,
                    "rcov" => AtomWiseKey::Rcov,
                    "arad" => AtomWiseKey::Arad,
                    "mprad" => AtomWiseKey::Mprad,
                    "mpvcn" => AtomWiseKey::Mpvcn,
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "unknown atom-wise head {other:?} in model header"
                        )))
                    }
                };
                atomwise.push(k);
            } else if let Some(key) = name.strip_prefix("shell.") {
                let k = match key {
                    "lev" => ShellWiseKey::Lev,
                    "exp" => ShellWiseKey::Exp,
                    "kcn" => ShellWiseKey::Kcn,
                    "poly" => ShellWiseKey::Poly,
                    "lpar" => ShellWiseKey::Lpar,
                    "third" => ShellWiseKey::Third,
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "unknown shell-wise head {other:?} in model header"
                        )))
                    }
                };
                shellwise.push(k);
            } else if let Some(key) = name.strip_prefix("global.") {
                globals.push(key.to_string());
            } else {
                return Err(Gfn2Error::InvalidInput(format!(
                    "unrecognized head name {name:?} in model header"
                )));
            }
        }
        if atomwise.is_empty() && shellwise.is_empty() && globals.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "model header declares no heads".to_string(),
            ));
        }
        Ok(Self {
            atomwise,
            shellwise,
            globals,
        })
    }

    /// PSPN head declarations for this schema: one atom-wise head per
    /// atom-wise key (`atom.<key>`, 1 output), one atom-wise head per
    /// shell-wise key (`shell.<key>`, [`MAX_SHELL_SLOTS`] outputs — slot `k`
    /// addresses the atom's `k`-th shell), and one GLOBAL head per global key
    /// (`global.<key>`, 1 output) so every head carries a single
    /// denormalization scale.
    pub fn head_specs(&self) -> Vec<HeadSpec> {
        let mut out = Vec::new();
        for &k in &self.atomwise {
            out.push(HeadSpec {
                name: format!("atom.{}", k.name()),
                kind: HeadKind::AtomWise,
                n_out: 1,
            });
        }
        for &k in &self.shellwise {
            out.push(HeadSpec {
                name: format!("shell.{}", k.name()),
                kind: HeadKind::AtomWise,
                n_out: MAX_SHELL_SLOTS,
            });
        }
        for g in &self.globals {
            out.push(HeadSpec {
                name: format!("global.{g}"),
                kind: HeadKind::Global,
                n_out: 1,
            });
        }
        out
    }

    /// Per-head denormalization scales from the baseline parameter
    /// statistics: RMS of the baseline values over every parametrized
    /// element (and shell for shell-wise keys); globals use the absolute
    /// baseline value. Frozen into the model file at initialization.
    pub fn denorm_scales(&self, base: &Gfn2Parameters) -> Result<HashMap<String, f64>> {
        let mut out = HashMap::new();
        let mut elements: Vec<_> = base.elements.values().collect();
        elements.sort_by_key(|e| e.z);
        if elements.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "denorm_scales: empty parameter set".to_string(),
            ));
        }
        let rms = |values: &[f64]| -> f64 {
            if values.is_empty() {
                0.0
            } else {
                (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
            }
        };
        for &k in &self.atomwise {
            let values: Vec<f64> = elements
                .iter()
                .map(|e| match k {
                    AtomWiseKey::Gam => e.gam,
                    AtomWiseKey::Gam3 => e.gam3_raw,
                    AtomWiseKey::Repa => e.repa,
                    AtomWiseKey::Repb => e.repb,
                    AtomWiseKey::Dpol => e.dpol_raw,
                    AtomWiseKey::Qpol => e.qpol_raw,
                    AtomWiseKey::En => crate::data_tables::pauling_en(e.z).unwrap_or(0.0),
                    AtomWiseKey::Rcov => {
                        crate::data_tables::covalent_radius_d3_bohr(e.z).unwrap_or(0.0)
                    }
                    AtomWiseKey::Arad => {
                        crate::data_tables::atomic_radius_bohr(e.z).unwrap_or(0.0)
                    }
                    AtomWiseKey::Mprad => crate::data_tables::multipole_radius_bohr(e.z),
                    AtomWiseKey::Mpvcn => crate::data_tables::multipole_valence_cn(e.z),
                })
                .collect();
            out.insert(format!("atom.{}", k.name()), rms(&values));
        }
        for &k in &self.shellwise {
            let mut values = Vec::new();
            for e in &elements {
                for s in &e.shells {
                    match k {
                        ShellWiseKey::Lev => values.push(s.level_ev),
                        ShellWiseKey::Exp => values.push(s.slater),
                        ShellWiseKey::Kcn => {
                            if let Some(v) = s.kcn_raw {
                                values.push(v);
                            }
                        }
                        ShellWiseKey::Poly => {
                            if let Some(v) = s.poly_raw {
                                values.push(v);
                            }
                        }
                        ShellWiseKey::Lpar => {
                            if let Some(v) = s.lpar_raw {
                                values.push(v);
                            }
                        }
                        ShellWiseKey::Third => values.push(s.third_scale),
                    }
                }
            }
            out.insert(format!("shell.{}", k.name()), rms(&values));
        }
        for g in &self.globals {
            let v = base.required_global(g)?;
            // A zero baseline global would freeze the head; fall back to 1.
            let scale = if v.abs() > 1.0e-12 { v.abs() } else { 1.0 };
            out.insert(format!("global.{g}"), scale);
        }
        Ok(out)
    }
}

/// Physical floors applied after shifting: a bounded head output can still
/// walk a SMALL baseline into an unphysical region (a negative or vanishing
/// Slater exponent, hardness or repulsion alpha), because the shift is bounded
/// in absolute units while the baseline is not.
///
/// These are **clamps**, mirroring the `ClampSte` bound the head outputs
/// themselves carry: the network's parameter shift is already clamped to
/// `+-1/2` in bounded units, and the resulting PARAMETER gets the same
/// treatment rather than a different one. An earlier revision made them hard
/// errors on the argument that training should see instability rather than a
/// silent flat spot; in practice that killed whole items (and, through the
/// trainer's skip machinery, whole structures for an epoch) over a single
/// shell of a single atom. The flat spot is the lesser evil AND it is not
/// silent: every clamp is counted and reported by
/// [`overlay_clamp_events`], so a run that leans on them is visible.
const MIN_SLATER: f64 = 0.05;
const MIN_GAM: f64 = 1.0e-3;
const MIN_REPA: f64 = 1.0e-3;
/// Floor for the three learnable LENGTH radii (`rcov`/`arad`/`mprad`): a
/// non-positive counting or scaling radius makes its geometry chain singular
/// (`r/rr` and the logistic amplitude blow up), and 0.1 bohr is already far
/// below any physical covalent/atomic radius in the tables (H: ~0.6+ bohr).
const MIN_RADIUS: f64 = 0.1;

/// Number of physical-floor clamps applied since process start.
static OVERLAY_CLAMPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Whether the first clamp has already been announced.
static OVERLAY_CLAMP_ANNOUNCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// How many times a physical floor has been clamped. Non-zero means the
/// network is pushing at least one parameter out of its physical range; the
/// trainer's saturation monitor is the companion signal.
pub fn overlay_clamp_events() -> usize {
    OVERLAY_CLAMPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Clamp one shifted parameter at its physical floor, counting the event and
/// announcing the first one (a clamp is a flat spot in that parameter's
/// gradient, so it must never be silent).
fn clamp_floor(value: &mut f64, floor: f64, what: &str, atom: usize, z: u8) {
    if *value >= floor && value.is_finite() {
        return;
    }
    let before = *value;
    *value = floor;
    OVERLAY_CLAMPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !OVERLAY_CLAMP_ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "warning: the NN parameter shift drove {what} of atom {atom} (Z = {z}) to \
             {before:.3e}, below the physical floor {floor:.1e}; clamping. This is a flat \
             spot in that parameter's gradient - further clamps are counted silently, see \
             nn::overlay::overlay_clamp_events()."
        );
    }
}

/// Build a per-geometry overlaid parameter set: clones `base`, installs the
/// per-atom element blocks with the head shifts applied, and shifts the
/// selected globals. `head_outputs` maps head names (see
/// [`LearnSchema::head_specs`]) to their bounded output matrices — atom-wise
/// heads `(n_atoms, n_out)`, global heads `(1, 1)`.
pub fn build_overlaid_parameters(
    base: &Gfn2Parameters,
    numbers: &[u8],
    schema: &LearnSchema,
    head_outputs: &HashMap<String, Matrix>,
    scales: &HashMap<String, f64>,
) -> Result<Gfn2Parameters> {
    let n_atoms = numbers.len();
    let fetch = |name: &str, rows: usize, cols: usize| -> Result<&Matrix> {
        let m = head_outputs.get(name).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("missing head output {name:?}"))
        })?;
        if m.rows() != rows || m.cols() != cols {
            return Err(Gfn2Error::InvalidInput(format!(
                "head output {name:?} is {}x{}, expected {rows}x{cols}",
                m.rows(),
                m.cols()
            )));
        }
        Ok(m)
    };
    let scale_of = |name: &str| -> Result<f64> {
        scales.get(name).copied().ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("missing denormalization scale for {name:?}"))
        })
    };
    let schema_has_en = schema.atomwise.contains(&AtomWiseKey::En);
    let schema_has = |k: AtomWiseKey| schema.atomwise.contains(&k);
    let mut per_atom = Vec::with_capacity(n_atoms);
    let mut per_atom_en = if schema_has_en {
        Vec::with_capacity(n_atoms)
    } else {
        Vec::new()
    };
    let mut per_atom_cn_radius = if schema_has(AtomWiseKey::Rcov) {
        Vec::with_capacity(n_atoms)
    } else {
        Vec::new()
    };
    let mut per_atom_poly_radius = if schema_has(AtomWiseKey::Arad) {
        Vec::with_capacity(n_atoms)
    } else {
        Vec::new()
    };
    let mut per_atom_multipole_radius = if schema_has(AtomWiseKey::Mprad) {
        Vec::with_capacity(n_atoms)
    } else {
        Vec::new()
    };
    let mut per_atom_multipole_valence_cn = if schema_has(AtomWiseKey::Mpvcn) {
        Vec::with_capacity(n_atoms)
    } else {
        Vec::new()
    };
    for (a, &z) in numbers.iter().enumerate() {
        let mut elem = base.element(z)?.clone();
        let mut en_shift = 0.0_f64;
        let mut rcov_shift = 0.0_f64;
        let mut arad_shift = 0.0_f64;
        let mut mprad_shift = 0.0_f64;
        let mut mpvcn_shift = 0.0_f64;
        for &k in &schema.atomwise {
            let name = format!("atom.{}", k.name());
            let shift = fetch(&name, n_atoms, 1)?[(a, 0)] * scale_of(&name)?;
            match k {
                AtomWiseKey::Gam => elem.gam += shift,
                AtomWiseKey::Gam3 => elem.gam3_raw += shift,
                AtomWiseKey::Repa => elem.repa += shift,
                AtomWiseKey::Repb => elem.repb += shift,
                AtomWiseKey::Dpol => elem.dpol_raw += shift,
                AtomWiseKey::Qpol => elem.qpol_raw += shift,
                AtomWiseKey::En => en_shift = shift,
                AtomWiseKey::Rcov => rcov_shift = shift,
                AtomWiseKey::Arad => arad_shift = shift,
                AtomWiseKey::Mprad => mprad_shift = shift,
                AtomWiseKey::Mpvcn => mpvcn_shift = shift,
            }
        }
        if schema_has_en {
            // Table value + shift: a zero shift stays bit-identical to the
            // table through the accessor (x + 0.0 == x).
            per_atom_en.push(crate::data_tables::pauling_en(z)? + en_shift);
        }
        // Radii: table + shift, clamped at physical floors (a non-positive
        // counting/scaling radius makes the corresponding chain singular).
        if schema_has(AtomWiseKey::Rcov) {
            let mut v = crate::data_tables::covalent_radius_d3_bohr(z)? + rcov_shift;
            clamp_floor(&mut v, MIN_RADIUS, "CN radius (rcov)", a, z);
            per_atom_cn_radius.push(v);
        }
        if schema_has(AtomWiseKey::Arad) {
            let mut v = crate::data_tables::atomic_radius_bohr(z)? + arad_shift;
            clamp_floor(&mut v, MIN_RADIUS, "poly radius (arad)", a, z);
            per_atom_poly_radius.push(v);
        }
        if schema_has(AtomWiseKey::Mprad) {
            let mut v = crate::data_tables::multipole_radius_bohr(z) + mprad_shift;
            clamp_floor(&mut v, MIN_RADIUS, "AES damping base radius (mprad)", a, z);
            per_atom_multipole_radius.push(v);
        }
        if schema_has(AtomWiseKey::Mpvcn) {
            // The valence CN is a shift point of the logistic, not a length:
            // any finite value is well-defined, so only non-finite is clamped
            // (to the table value).
            let base_vcn = crate::data_tables::multipole_valence_cn(z);
            let mut v = base_vcn + mpvcn_shift;
            if !v.is_finite() {
                clamp_floor(&mut v, base_vcn, "AES valence CN (mpvcn)", a, z);
            }
            per_atom_multipole_valence_cn.push(v);
        }
        for &k in &schema.shellwise {
            let name = format!("shell.{}", k.name());
            let out = fetch(&name, n_atoms, MAX_SHELL_SLOTS)?;
            let scale = scale_of(&name)?;
            for (slot, shell) in elem.shells.iter_mut().enumerate() {
                if slot >= MAX_SHELL_SLOTS {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "element Z = {z} has more than {MAX_SHELL_SLOTS} shells"
                    )));
                }
                let shift = out[(a, slot)] * scale;
                match k {
                    ShellWiseKey::Lev => shell.level_ev += shift,
                    ShellWiseKey::Exp => shell.slater += shift,
                    // Baseline-None couplings stay None: the network cannot
                    // introduce interactions the baseline model lacks.
                    ShellWiseKey::Kcn => {
                        if let Some(v) = shell.kcn_raw.as_mut() {
                            *v += shift;
                        }
                    }
                    ShellWiseKey::Poly => {
                        if let Some(v) = shell.poly_raw.as_mut() {
                            *v += shift;
                        }
                    }
                    ShellWiseKey::Lpar => {
                        if let Some(v) = shell.lpar_raw.as_mut() {
                            *v += shift;
                        }
                    }
                    ShellWiseKey::Third => shell.third_scale += shift,
                }
            }
        }
        // Physical sanity floors, applied as CLAMPS (see the constants'
        // documentation for why this is a clamp and not a hard error).
        clamp_floor(&mut elem.gam, MIN_GAM, "GAM", a, z);
        clamp_floor(&mut elem.repa, MIN_REPA, "REPA", a, z);
        for s in &mut elem.shells {
            clamp_floor(&mut s.slater, MIN_SLATER, "Slater exponent", a, z);
        }
        per_atom.push(elem);
    }
    let mut out = base.clone();
    for g in &schema.globals {
        let name = format!("global.{g}");
        let shift = fetch(&name, 1, 1)?[(0, 0)] * scale_of(&name)?;
        let entry = out.globpar.get_mut(&g.to_ascii_lowercase()).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("global {g:?} missing from baseline"))
        })?;
        *entry += shift;
    }
    out.atom_overlay = Some(AtomOverlay {
        per_atom,
        per_atom_en,
        per_atom_cn_radius,
        per_atom_poly_radius,
        per_atom_multipole_radius,
        per_atom_multipole_valence_cn,
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_outputs_reproduce_baseline_values() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&base).unwrap();
        let numbers = [8u8, 1, 1];
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                HeadKind::AtomWise => numbers.len(),
                HeadKind::Global => 1,
            };
            outputs.insert(spec.name.clone(), Matrix::zeros(rows, spec.n_out));
        }
        let overlaid =
            build_overlaid_parameters(&base, &numbers, &schema, &outputs, &scales).unwrap();
        let overlay = overlaid.atom_overlay.as_ref().unwrap();
        assert_eq!(overlay.per_atom.len(), 3);
        for (a, &z) in numbers.iter().enumerate() {
            let baseline = base.element(z).unwrap();
            let ov = &overlay.per_atom[a];
            assert_eq!(ov.gam.to_bits(), baseline.gam.to_bits());
            assert_eq!(ov.repa.to_bits(), baseline.repa.to_bits());
            for (s0, s1) in baseline.shells.iter().zip(ov.shells.iter()) {
                assert_eq!(s0.level_ev.to_bits(), s1.level_ev.to_bits());
                assert_eq!(s0.slater.to_bits(), s1.slater.to_bits());
            }
        }
        for g in &schema.globals {
            assert_eq!(
                overlaid.required_global(g).unwrap().to_bits(),
                base.required_global(g).unwrap().to_bits()
            );
        }
    }

    #[test]
    fn shifts_apply_additively_and_respect_none_couplings() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&base).unwrap();
        let numbers = [8u8, 1];
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                HeadKind::AtomWise => numbers.len(),
                HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            if spec.name == "atom.gam" {
                m[(0, 0)] = 0.25; // shift only the oxygen
            }
            if spec.name == "global.ks" {
                m[(0, 0)] = -0.1;
            }
            outputs.insert(spec.name.clone(), m);
        }
        let overlaid =
            build_overlaid_parameters(&base, &numbers, &schema, &outputs, &scales).unwrap();
        let overlay = overlaid.atom_overlay.as_ref().unwrap();
        let expected =
            base.element(8).unwrap().gam + 0.25 * scales["atom.gam"];
        assert!((overlay.per_atom[0].gam - expected).abs() < 1.0e-15);
        assert_eq!(
            overlay.per_atom[1].gam.to_bits(),
            base.element(1).unwrap().gam.to_bits()
        );
        let ks_expected = base.required_global("ks").unwrap() - 0.1 * scales["global.ks"];
        assert!((overlaid.required_global("ks").unwrap() - ks_expected).abs() < 1.0e-15);
        // Hydrogen has no d shell and some shells carry None couplings in the
        // baseline; verify a None stays None across the overlay.
        for (s0, s1) in base
            .element(1)
            .unwrap()
            .shells
            .iter()
            .zip(overlay.per_atom[1].shells.iter())
        {
            assert_eq!(s0.kcn_raw.is_some(), s1.kcn_raw.is_some());
            assert_eq!(s0.poly_raw.is_some(), s1.poly_raw.is_some());
        }
    }

    #[test]
    fn unphysical_shift_is_clamped_at_the_physical_floor() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = LearnSchema::default_v050();
        let mut scales = schema.denorm_scales(&base).unwrap();
        // exaggerate the gam scale so a half-bound shift goes negative
        *scales.get_mut("atom.gam").unwrap() = 100.0;
        let numbers = [1u8];
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                HeadKind::AtomWise => 1,
                HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            if spec.name == "atom.gam" {
                m[(0, 0)] = -0.5;
            }
            outputs.insert(spec.name.clone(), m);
        }
        // A shift this large drives GAM far negative. It must NOT kill the
        // evaluation (that used to take out the whole item, and through the
        // trainer's skip machinery the whole structure for an epoch); it is
        // clamped at the physical floor and counted, mirroring the `ClampSte`
        // bound the head outputs themselves carry.
        let before = overlay_clamp_events();
        let overlaid = build_overlaid_parameters(&base, &numbers, &schema, &outputs, &scales)
            .expect("an unphysical shift must be clamped, not rejected");
        let elem = overlaid.element_for_atom(0, 1).unwrap();
        assert!(
            (elem.gam - MIN_GAM).abs() < 1.0e-15,
            "GAM must sit exactly on the floor, got {}",
            elem.gam
        );
        assert!(
            overlay_clamp_events() > before,
            "the clamp must be counted, never silent"
        );
        // A shift that stays physical must leave the counter alone.
        let quiet = overlay_clamp_events();
        let mut sane = HashMap::new();
        for spec in schema.head_specs() {
            sane.insert(spec.name.clone(), Matrix::zeros(1, spec.n_out));
        }
        let scales_ok = schema.denorm_scales(&base).unwrap();
        build_overlaid_parameters(&base, &numbers, &schema, &sane, &scales_ok).unwrap();
        assert_eq!(
            overlay_clamp_events(),
            quiet,
            "a zero shift must not trip any floor"
        );
    }

    #[test]
    fn head_specs_and_scales_cover_the_schema() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = LearnSchema::default_v050();
        let specs = schema.head_specs();
        let scales = schema.denorm_scales(&base).unwrap();
        assert_eq!(
            specs.len(),
            schema.atomwise.len() + schema.shellwise.len() + schema.globals.len()
        );
        for spec in &specs {
            let s = scales[&spec.name];
            assert!(s.is_finite() && s > 0.0, "scale for {} is {s}", spec.name);
        }
    }

    /// `without_heads` is the staging tool for a head whose second-derivative
    /// families have not landed yet, so it has to remove EXACTLY what it is
    /// asked for and silently tolerate a name that is not there.
    #[test]
    fn without_heads_removes_only_the_named_heads() {
        let full = LearnSchema::default_v050();
        let cut = full.without_heads(&["atom.rcov", "shell.kcn"]);
        let names = |s: &LearnSchema| -> Vec<String> {
            s.head_specs().iter().map(|h| h.name.clone()).collect()
        };
        let before = names(&full);
        let after = names(&cut);
        assert!(
            before.iter().any(|n| n == "atom.rcov") && before.iter().any(|n| n == "shell.kcn"),
            "the shipped schema must contain the heads this test removes"
        );
        assert!(!after.iter().any(|n| n == "atom.rcov" || n == "shell.kcn"));
        let kept: Vec<&String> = before
            .iter()
            .filter(|n| *n != "atom.rcov" && *n != "shell.kcn")
            .collect();
        assert_eq!(
            after.iter().collect::<Vec<_>>(),
            kept,
            "without_heads must leave every other head, in order"
        );
        // A name that is not in the schema is ignored, not an error - which is
        // why callers assert the count actually dropped.
        assert_eq!(names(&full.without_heads(&["atom.notahead"])), before);
    }
}
