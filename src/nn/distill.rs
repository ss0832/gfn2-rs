// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB parameter distillation: collapse a trained,
//! environment-dependent parameter-shift network into ONE static GFN2
//! parameter file, and quantify what that costs.
//!
//! The NN-xTB overlay ([`crate::nn::overlay`]) produces a *per-atom*
//! `Delta-p(environment)`. A static parameter file can only carry ONE value
//! per element (and per element shell), so distillation is a lossy projection:
//! for every learnable key it aggregates the observed shifts over a dataset
//! and keeps a single representative statistic.
//!
//! Everything the projection throws away is the *spread* of the per-atom
//! shifts, so this module reports mean / median / standard deviation / range /
//! sample count for every bucket and flags any key whose standard deviation
//! exceeds [`SPREAD_FLAG_FRACTION`] of the mean absolute shift. A flagged key
//! is one the network was genuinely using environment-dependently; freezing it
//! is where the accuracy goes.
//!
//! Two learnable keys of the v0.5.0 schema have **no column in a GFN2
//! parameter file** and therefore cannot be distilled into one at all:
//!
//! * `atom.en` — the per-atom Pauling electronegativity of the H0 `enscale`
//!   prefactor lives in [`crate::data_tables::pauling_en`], not in the
//!   `$Z=` blocks;
//! * `shell.third` — the shell-resolved third-order multiplier `K_{a,l}` is
//!   1.0 in every parameter file and has no key at all.
//!
//! Their aggregated shifts are still measured and written to the statistics
//! table, but they are reported as DROPPED and do not reach the emitted file.
//! That loss is part of the honest answer to "is the distilled file usable".

use crate::error::{Gfn2Error, Result};
use crate::nn::overlay::{AtomWiseKey, LearnSchema, ShellWiseKey};
use crate::params::Gfn2Parameters;
use std::collections::{BTreeMap, BTreeSet};

/// A key is flagged as environment-dependent when its sample standard
/// deviation exceeds this fraction of the mean absolute shift.
pub const SPREAD_FLAG_FRACTION: f64 = 0.25;

/// Which single number represents a bucket of observed shifts in the emitted
/// parameter file. The median is the default: a handful of saturated atoms in
/// an unusual environment must not drag the whole element's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistillStat {
    Mean,
    Median,
}

impl DistillStat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Median => "median",
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mean" | "avg" | "average" => Ok(Self::Mean),
            "median" | "med" => Ok(Self::Median),
            other => Err(Gfn2Error::InvalidInput(format!(
                "unknown --distill-stat {other:?}; use `mean` or `median`"
            ))),
        }
    }
}

/// One aggregation bucket: the finest granularity a *static* parameter file
/// can still distinguish.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShiftKey {
    /// Atom-wise key of one element (`gam`, `repa`, ...).
    Atom { z: u8, key: &'static str },
    /// Shell-wise key of one shell slot of one element (`lev`, `exp`, ...).
    Shell {
        z: u8,
        slot: usize,
        key: &'static str,
    },
    /// A `$globpar` scaling. Globals are already element-independent, so the
    /// aggregated value carries straight through.
    Global { key: String },
}

impl ShiftKey {
    /// `atom` / `shell` / `global`.
    pub fn scope(&self) -> &'static str {
        match self {
            Self::Atom { .. } => "atom",
            Self::Shell { .. } => "shell",
            Self::Global { .. } => "global",
        }
    }

    pub fn key_name(&self) -> &str {
        match self {
            Self::Atom { key, .. } | Self::Shell { key, .. } => key,
            Self::Global { key } => key,
        }
    }

    /// `atom.gam[C]`, `shell.lev[O/1]`, `global.ks`.
    pub fn label(&self) -> String {
        match self {
            Self::Atom { z, key } => format!("atom.{key}[{}]", symbol(*z)),
            Self::Shell { z, slot, key } => format!("shell.{key}[{}/{slot}]", symbol(*z)),
            Self::Global { key } => format!("global.{key}"),
        }
    }

    /// `false` for the two learnable keys that have no representation in a
    /// GFN2 parameter file (`atom.en`, `shell.third`) — see the module docs.
    pub fn is_representable(&self) -> bool {
        !matches!(
            self,
            // `en`, `third` and the four RADIUS classes live in data tables
            // (Pauling EN, D3 covalent/atomic radii, multipole damping
            // base/valence CN), not in the `$Z=` element blocks — a GFN2
            // parameter file has no field for them, so their aggregated
            // shifts are reported as DROPPED rather than silently lost.
            Self::Atom {
                key: "en" | "rcov" | "arad" | "mprad" | "mpvcn",
                ..
            } | Self::Shell { key: "third", .. }
        )
    }
}

fn symbol(z: u8) -> String {
    crate::system::z_to_symbol(z)
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("Z{z}"))
}

/// Summary of the shifts observed for one [`ShiftKey`].
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyStats {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    /// Sample standard deviation (`n-1`); `0.0` for a single sample.
    pub std: f64,
    pub min: f64,
    pub max: f64,
}

impl KeyStats {
    /// Aggregate a sample list. `samples` is sorted in place.
    pub fn from_samples(samples: &mut [f64]) -> Self {
        let n = samples.len();
        if n == 0 {
            return Self::default();
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean = samples.iter().sum::<f64>() / n as f64;
        let median = if n % 2 == 1 {
            samples[n / 2]
        } else {
            0.5 * (samples[n / 2 - 1] + samples[n / 2])
        };
        let std = if n > 1 {
            (samples.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1) as f64).sqrt()
        } else {
            0.0
        };
        Self {
            count: n,
            mean,
            median,
            std,
            min: samples[0],
            max: samples[n - 1],
        }
    }

    pub fn value(&self, stat: DistillStat) -> f64 {
        match stat {
            DistillStat::Mean => self.mean,
            DistillStat::Median => self.median,
        }
    }

    /// `std / |mean|`; `f64::INFINITY` when the mean cancels but the spread
    /// does not (the worst case for distillation), `0.0` when both vanish.
    pub fn spread_ratio(&self) -> f64 {
        if self.mean.abs() > 0.0 {
            self.std / self.mean.abs()
        } else if self.std > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    }

    /// `true` when the shift was genuinely environment-dependent: the spread
    /// exceeds [`SPREAD_FLAG_FRACTION`] of the mean absolute shift.
    pub fn flagged(&self) -> bool {
        self.count >= 2 && self.std > SPREAD_FLAG_FRACTION * self.mean.abs()
    }
}

/// Collects per-atom `Delta-p` samples across a set of geometries.
#[derive(Clone, Debug)]
pub struct DistillAccumulator {
    schema: LearnSchema,
    samples: BTreeMap<ShiftKey, Vec<f64>>,
    n_structures: usize,
    n_atoms: usize,
}

impl DistillAccumulator {
    pub fn new(schema: &LearnSchema) -> Self {
        Self {
            schema: schema.clone(),
            samples: BTreeMap::new(),
            n_structures: 0,
            n_atoms: 0,
        }
    }

    fn push(&mut self, key: ShiftKey, value: f64) {
        self.samples.entry(key).or_default().push(value);
    }

    /// Record one geometry: every atom's overlaid parameter block minus its
    /// element baseline, plus the (per-geometry) global shifts.
    ///
    /// `overlaid` must carry an [`crate::params::AtomOverlay`] — i.e. it must
    /// come from a NON-fallback [`crate::nn::calculator::NnEvaluation`]. A
    /// fallback evaluation has `Delta-p == 0` by construction and carries no
    /// overlay; feeding one here would silently bias every bucket towards
    /// zero, so it is rejected instead.
    pub fn accumulate(
        &mut self,
        base: &Gfn2Parameters,
        numbers: &[u8],
        overlaid: &Gfn2Parameters,
    ) -> Result<()> {
        let overlay = overlaid.atom_overlay.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "distillation needs an overlaid parameter set (this evaluation carried no \
                 AtomOverlay — a fallback evaluation must be skipped, not accumulated)"
                    .to_string(),
            )
        })?;
        if overlay.per_atom.len() != numbers.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "atom overlay has {} blocks but the geometry has {} atoms",
                overlay.per_atom.len(),
                numbers.len()
            )));
        }
        // The schema key lists are tiny; take them out of `self` so the
        // sample map can be borrowed mutably inside the loops.
        let atomwise = self.schema.atomwise.clone();
        let shellwise = self.schema.shellwise.clone();
        let globals = self.schema.globals.clone();
        for (a, &z) in numbers.iter().enumerate() {
            let baseline = base.element(z)?;
            let ov = &overlay.per_atom[a];
            for &k in &atomwise {
                let delta = match k {
                    AtomWiseKey::Gam => ov.gam - baseline.gam,
                    AtomWiseKey::Gam3 => ov.gam3_raw - baseline.gam3_raw,
                    AtomWiseKey::Repa => ov.repa - baseline.repa,
                    AtomWiseKey::Repb => ov.repb - baseline.repb,
                    AtomWiseKey::Dpol => ov.dpol_raw - baseline.dpol_raw,
                    AtomWiseKey::Qpol => ov.qpol_raw - baseline.qpol_raw,
                    AtomWiseKey::En => {
                        if overlay.per_atom_en.is_empty() {
                            continue;
                        }
                        overlay.per_atom_en[a] - crate::data_tables::pauling_en(z)?
                    }
                    // Radius classes: materialized per-atom vectors, table
                    // baseline — same empty-means-absent contract as `en`.
                    AtomWiseKey::Rcov => {
                        if overlay.per_atom_cn_radius.is_empty() {
                            continue;
                        }
                        overlay.per_atom_cn_radius[a]
                            - crate::data_tables::covalent_radius_d3_bohr(z)?
                    }
                    AtomWiseKey::Arad => {
                        if overlay.per_atom_poly_radius.is_empty() {
                            continue;
                        }
                        overlay.per_atom_poly_radius[a]
                            - crate::data_tables::atomic_radius_bohr(z)?
                    }
                    AtomWiseKey::Mprad => {
                        if overlay.per_atom_multipole_radius.is_empty() {
                            continue;
                        }
                        overlay.per_atom_multipole_radius[a]
                            - crate::data_tables::multipole_radius_bohr(z)
                    }
                    AtomWiseKey::Mpvcn => {
                        if overlay.per_atom_multipole_valence_cn.is_empty() {
                            continue;
                        }
                        overlay.per_atom_multipole_valence_cn[a]
                            - crate::data_tables::multipole_valence_cn(z)
                    }
                };
                self.push(ShiftKey::Atom { z, key: k.name() }, delta);
            }
            for &k in &shellwise {
                for (slot, (bs, os)) in baseline.shells.iter().zip(ov.shells.iter()).enumerate() {
                    let delta = match k {
                        ShellWiseKey::Lev => os.level_ev - bs.level_ev,
                        ShellWiseKey::Exp => os.slater - bs.slater,
                        ShellWiseKey::Third => os.third_scale - bs.third_scale,
                        // A baseline-`None` coupling stays `None` through the
                        // overlay: there is no shift to record.
                        ShellWiseKey::Kcn => match (bs.kcn_raw, os.kcn_raw) {
                            (Some(b), Some(o)) => o - b,
                            _ => continue,
                        },
                        ShellWiseKey::Poly => match (bs.poly_raw, os.poly_raw) {
                            (Some(b), Some(o)) => o - b,
                            _ => continue,
                        },
                        ShellWiseKey::Lpar => match (bs.lpar_raw, os.lpar_raw) {
                            (Some(b), Some(o)) => o - b,
                            _ => continue,
                        },
                    };
                    self.push(
                        ShiftKey::Shell {
                            z,
                            slot,
                            key: k.name(),
                        },
                        delta,
                    );
                }
            }
        }
        for g in &globals {
            let key = g.to_ascii_lowercase();
            let delta = overlaid.required_global(&key)? - base.required_global(&key)?;
            self.push(ShiftKey::Global { key }, delta);
        }
        self.n_structures += 1;
        self.n_atoms += numbers.len();
        Ok(())
    }

    /// Aggregate every bucket.
    pub fn finish(mut self) -> DistillReport {
        let stats = self
            .samples
            .iter_mut()
            .map(|(k, v)| (k.clone(), KeyStats::from_samples(v)))
            .collect();
        DistillReport {
            stats,
            n_structures: self.n_structures,
            n_atoms: self.n_atoms,
        }
    }
}

/// The aggregated per-key shift statistics over a dataset.
#[derive(Clone, Debug, Default)]
pub struct DistillReport {
    pub stats: BTreeMap<ShiftKey, KeyStats>,
    /// Geometries that contributed samples.
    pub n_structures: usize,
    /// Atoms that contributed samples.
    pub n_atoms: usize,
}

impl DistillReport {
    /// Keys whose spread exceeds [`SPREAD_FLAG_FRACTION`] of the mean absolute
    /// shift, worst first.
    pub fn flagged(&self) -> Vec<(&ShiftKey, &KeyStats)> {
        let mut out: Vec<_> = self
            .stats
            .iter()
            .filter(|(_, s)| s.flagged())
            .map(|(k, s)| (k, s))
            .collect();
        out.sort_by(|a, b| {
            b.1.spread_ratio()
                .partial_cmp(&a.1.spread_ratio())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    /// Tab-separated statistics table (the `.stats.tsv` companion file).
    pub fn stats_tsv(&self, stat: DistillStat) -> String {
        let mut out = String::new();
        out.push_str(
            "scope\tkey\telement_z\telement\tshell_slot\tcount\tmean\tmedian\tstd\tmin\tmax\t\
             std_over_abs_mean\tflagged\trepresentable\tapplied_shift\n",
        );
        for (key, s) in &self.stats {
            let (z, sym, slot) = match key {
                ShiftKey::Atom { z, .. } => (z.to_string(), symbol(*z), String::new()),
                ShiftKey::Shell { z, slot, .. } => (z.to_string(), symbol(*z), slot.to_string()),
                ShiftKey::Global { .. } => (String::new(), String::new(), String::new()),
            };
            let applied = if key.is_representable() {
                format!("{:.12e}", s.value(stat))
            } else {
                "DROPPED".to_string()
            };
            out.push_str(&format!(
                "{}\t{}\t{z}\t{sym}\t{slot}\t{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t\
                 {:.6}\t{}\t{}\t{applied}\n",
                key.scope(),
                key.key_name(),
                s.count,
                s.mean,
                s.median,
                s.std,
                s.min,
                s.max,
                s.spread_ratio(),
                if s.flagged() { "YES" } else { "no" },
                if key.is_representable() { "yes" } else { "NO" },
            ));
        }
        out
    }
}

/// The result of projecting a [`DistillReport`] onto a static parameter set.
#[derive(Clone, Debug)]
pub struct DistilledParameters {
    /// The baseline with the aggregated shifts applied. Both the parsed
    /// fields and the `raw` tables are updated, so
    /// [`Gfn2Parameters::to_param_file_string`] round-trips it.
    pub params: Gfn2Parameters,
    /// Number of buckets written into the parameter file.
    pub applied: usize,
    /// Buckets that could not be represented in a GFN2 parameter file
    /// (`atom.en`, `shell.third`) together with the shift that was lost.
    pub dropped: Vec<(ShiftKey, f64)>,
    /// Non-fatal notes (e.g. a shell slot whose per-`l` file key was already
    /// claimed by an earlier slot of the same element).
    pub warnings: Vec<String>,
}

/// Physical sanity floors, mirroring [`crate::nn::overlay`]: a distilled shift
/// that walks a baseline into an unphysical region is a hard error, not a
/// silent clamp.
const MIN_SLATER: f64 = 0.05;
const MIN_GAM: f64 = 1.0e-3;
const MIN_REPA: f64 = 1.0e-3;

/// Apply the aggregated shifts of `report` to `base` and return a parameter
/// set ready to be written with [`Gfn2Parameters::to_param_file_string`].
///
/// Shifts that are exactly zero are NOT written, so a model with zero head
/// outputs distils to a file byte-identical to the baseline.
pub fn build_distilled_parameters(
    base: &Gfn2Parameters,
    report: &DistillReport,
    stat: DistillStat,
) -> Result<DistilledParameters> {
    let mut params = base.clone();
    // The distilled file is a plain element-wise parameter set; any per-atom
    // overlay riding on the baseline would be meaningless in it.
    params.atom_overlay = None;
    let mut applied = 0usize;
    let mut dropped = Vec::new();
    let mut warnings = Vec::new();
    let mut claimed: BTreeSet<(u8, String)> = BTreeSet::new();
    let mut touched: BTreeSet<u8> = BTreeSet::new();

    for (key, s) in &report.stats {
        let shift = s.value(stat);
        if !key.is_representable() {
            if shift != 0.0 {
                dropped.push((key.clone(), shift));
            }
            continue;
        }
        if shift == 0.0 {
            continue;
        }
        match key {
            ShiftKey::Global { key } => {
                let current = params.required_global(key)?;
                params.set_global(key, current + shift);
                applied += 1;
            }
            ShiftKey::Atom { z, key } => {
                let file_key = match *key {
                    "gam" => "GAM",
                    "gam3" => "GAM3",
                    "repa" => "REPA",
                    "repb" => "REPB",
                    "dpol" => "DPOL",
                    "qpol" => "QPOL",
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "atom-wise key {other:?} has no GFN2 parameter-file column"
                        )))
                    }
                };
                let current = params.get_element_value(*z, file_key, 0)?;
                params.set_element_value(*z, file_key, 0, current + shift)?;
                touched.insert(*z);
                applied += 1;
            }
            ShiftKey::Shell { z, slot, key } => {
                let l = params
                    .element(*z)?
                    .shells
                    .get(*slot)
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "element Z={z} has no shell slot {slot} for key {key:?}"
                        ))
                    })?
                    .l;
                // `LEV`/`EXP` are per-shell arrays indexed by slot; the
                // coupling keys are resolved by angular momentum in the file
                // format and therefore carry no slot index.
                let (file_key, index) = match *key {
                    "lev" => ("LEV".to_string(), *slot),
                    "exp" => ("EXP".to_string(), *slot),
                    "kcn" => (format!("KCN{}", l.key_suffix()), 0),
                    "poly" => (format!("POLY{}", l.key_suffix()), 0),
                    "lpar" => (format!("LPAR{}", l.key_suffix()), 0),
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "shell-wise key {other:?} has no GFN2 parameter-file column"
                        )))
                    }
                };
                if index == 0 && !matches!(*key, "lev" | "exp") {
                    // No GFN2 element has two shells of the same `l`, but a
                    // custom parameter file could; the file cannot express two
                    // different values, so the first slot wins and the clash is
                    // reported rather than silently overwritten.
                    if !claimed.insert((*z, file_key.clone())) {
                        warnings.push(format!(
                            "element Z={z}: shell slot {slot} also maps to file key `{file_key}` \
                             (angular momentum {:?} occurs twice); its distilled shift {shift:+.6e} \
                             was NOT applied — the earlier slot's value stands",
                            l
                        ));
                        continue;
                    }
                }
                let current = params.get_element_value(*z, &file_key, index)?;
                params.set_element_value(*z, &file_key, index, current + shift)?;
                touched.insert(*z);
                applied += 1;
            }
        }
    }

    for z in touched {
        let e = params.element(z)?;
        if e.gam < MIN_GAM {
            return Err(Gfn2Error::InvalidInput(format!(
                "distilled GAM of element Z={z} is {:.3e} (< {MIN_GAM}); the aggregated shift is \
                 unphysical and the parameter file was not written",
                e.gam
            )));
        }
        if e.repa < MIN_REPA {
            return Err(Gfn2Error::InvalidInput(format!(
                "distilled REPA of element Z={z} is {:.3e} (< {MIN_REPA}); the aggregated shift is \
                 unphysical and the parameter file was not written",
                e.repa
            )));
        }
        for (slot, s) in e.shells.iter().enumerate() {
            if s.slater < MIN_SLATER {
                return Err(Gfn2Error::InvalidInput(format!(
                    "distilled Slater exponent of element Z={z} shell {slot} is {:.3e} \
                     (< {MIN_SLATER}); the aggregated shift is unphysical and the parameter file \
                     was not written",
                    s.slater
                )));
            }
        }
    }

    Ok(DistilledParameters {
        params,
        applied,
        dropped,
        warnings,
    })
}

/// A `$info` provenance stamp for the emitted file. Kept free of timestamps so
/// two distillations of the same model and dataset produce identical bytes.
/// Record what a distilled file is, and what it is derived FROM, inside the
/// file itself.
///
/// A distilled parameter file leaves this repository as a single text file and
/// is then on its own: it is a MODIFIED copy of the GFN2-xTB parameter values,
/// which come from grimme-lab/xtb under LGPL-3.0-or-later, and the upstream
/// file carries no licence header of its own (the attribution lives in this
/// repository's `NOTICE`). Without a stamp, a distilled file hands its holder
/// modified LGPL data with nothing on it saying so. The `$info` block is
/// re-serialized verbatim by `Gfn2Parameters::to_string`, so these keys travel
/// with the file wherever it goes.
///
/// `stamped_parameters_name_their_upstream` pins that the keys are written and
/// survive a write/read round trip.
pub fn stamp_info(params: &mut Gfn2Parameters, model: &str, dataset: &str, stat: DistillStat) {
    params.info.insert(
        "nn_distill".to_string(),
        format!(
            "EXPERIMENTAL static distillation of NN-xTB model `{model}` over dataset `{dataset}` \
             (statistic: {}); environment dependence of the learned shifts is DISCARDED - see the \
             companion .stats.tsv",
            stat.name()
        ),
    );
    params.info.insert(
        "nn_distill_derived_from".to_string(),
        "MODIFIED GFN2-xTB parameters. Base values: grimme-lab/xtb, tag `bleed`, commit \
         2b5cd4829290775e575807daee21560f851ff7e1, file param_gfn2-xtb.txt, copied verbatim \
         into gfn2-rs as data/param_gfn2-xtb.txt and altered here by the distillation above."
            .to_string(),
    );
    params.info.insert(
        "nn_distill_license".to_string(),
        "Base parameters LGPL-3.0-or-later (xtb is dual-licensed LGPL-3.0-or-later / \
         GPL-3.0-or-later); this file is a derivative of them. Full texts and the verbatim \
         upstream notice: run `gfn2_rs --licenses`, or see NOTICE and LICENSES/ in the gfn2-rs \
         source repository."
            .to_string(),
    );
}

/// Shell label (`1s`, `2p`, …) of one slot, for human-readable reports.
pub fn shell_label(base: &Gfn2Parameters, z: u8, slot: usize) -> String {
    match base.element(z).ok().and_then(|e| e.shells.get(slot)) {
        Some(s) => s.label.clone(),
        None => format!("slot{slot}"),
    }
}

#[cfg(test)]
mod attribution_tests {
    use super::*;
    use crate::params::Gfn2Parameters;

    /// A distilled file leaves the repository alone; what it says about its own
    /// origin has to be inside it.
    ///
    /// The base values are a MODIFIED copy of grimme-lab/xtb's GFN2 parameter
    /// file, which carries no licence header of its own, so without this stamp
    /// the holder of a distilled file has modified LGPL data and no way to know
    /// it. The round trip matters as much as the write: `$info` is
    /// re-serialized by `to_param_file_string`, and a value that did not
    /// survive parsing back would be a stamp only the writer ever saw.
    #[test]
    fn stamped_parameters_name_their_upstream() {
        let mut params = Gfn2Parameters::bundled_gfn2().expect("bundled parameters must parse");
        stamp_info(
            &mut params,
            "models/nnxtb-v0.6.0-provisional.gfn2nn",
            "my/set",
            DistillStat::Median,
        );
        let text = params.to_param_file_string();
        let reparsed = Gfn2Parameters::from_str(&text).expect("stamped file must re-parse");

        for (key, needles) in [
            (
                "nn_distill",
                vec!["nnxtb-v0.6.0-provisional.gfn2nn", "median", "DISCARDED"],
            ),
            (
                "nn_distill_derived_from",
                vec![
                    "MODIFIED",
                    "grimme-lab/xtb",
                    "2b5cd4829290775e575807daee21560f851ff7e1",
                    "param_gfn2-xtb.txt",
                ],
            ),
            (
                "nn_distill_license",
                vec!["LGPL-3.0-or-later", "derivative", "--licenses", "NOTICE"],
            ),
        ] {
            let value = reparsed
                .info
                .get(key)
                .unwrap_or_else(|| panic!("stamped file lost the `{key}` info key"));
            for needle in needles {
                assert!(
                    value.contains(needle),
                    "`{key}` does not mention {needle:?}: {value}"
                );
            }
        }

        // The scientific citation the upstream file already carries must not be
        // displaced by the licensing keys.
        assert_eq!(reparsed.info.get("name").map(String::as_str), Some("GFN2-xTB"));
        assert!(reparsed
            .info
            .get("doi")
            .is_some_and(|d| d.contains("10.1021/acs.jctc.8b01176")));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Matrix;
    use crate::nn::heads::HeadKind;
    use crate::nn::overlay::{build_overlaid_parameters, MAX_SHELL_SLOTS};
    use std::collections::HashMap;

    fn schema() -> LearnSchema {
        LearnSchema::default_v050()
    }

    /// Overlaid parameters for `numbers` with every head output set by `f`.
    fn overlay_for(
        base: &Gfn2Parameters,
        schema: &LearnSchema,
        numbers: &[u8],
        f: impl Fn(&str, usize, usize) -> f64,
    ) -> Gfn2Parameters {
        let scales = schema.denorm_scales(base).unwrap();
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                HeadKind::AtomWise => numbers.len(),
                HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            for r in 0..rows {
                for c in 0..spec.n_out {
                    m[(r, c)] = f(&spec.name, r, c);
                }
            }
            outputs.insert(spec.name.clone(), m);
        }
        build_overlaid_parameters(base, numbers, schema, &outputs, &scales).unwrap()
    }

    #[test]
    fn key_stats_mean_median_and_spread() {
        let mut s = [1.0, 2.0, 3.0, 100.0];
        let k = KeyStats::from_samples(&mut s);
        assert_eq!(k.count, 4);
        assert!((k.mean - 26.5).abs() < 1e-12);
        assert!((k.median - 2.5).abs() < 1e-12);
        assert_eq!(k.min, 1.0);
        assert_eq!(k.max, 100.0);
        assert!(k.std > 40.0);
        assert!(k.flagged(), "a 1..100 spread must be flagged");

        let mut tight = [1.0, 1.0, 1.0];
        let t = KeyStats::from_samples(&mut tight);
        assert_eq!(t.std, 0.0);
        assert!(!t.flagged());

        // Mean cancels, spread does not: the worst case for a static value.
        let mut cancel = [-1.0, 1.0];
        let c = KeyStats::from_samples(&mut cancel);
        assert_eq!(c.mean, 0.0);
        assert!(c.spread_ratio().is_infinite());
        assert!(c.flagged());
    }

    /// A synthetic "model" with known, environment-dependent head outputs:
    /// the distilled file must parse back and reproduce exactly the aggregated
    /// values (baseline + statistic), for both `mean` and `median`.
    #[test]
    fn synthetic_model_round_trips_through_the_parameter_file() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = schema();
        let numbers = [8u8, 1, 1, 6, 6];
        let mut acc = DistillAccumulator::new(&schema);
        // Three geometries with different (deterministic) head outputs, so
        // every bucket sees a real spread.
        for (g, amp) in [(0usize, 0.05_f64), (1, -0.20), (2, 0.35)] {
            let overlaid = overlay_for(&base, &schema, &numbers, |name, r, c| {
                let h = (name.len() * 7 + r * 3 + c + g * 11) % 13;
                amp * (h as f64 / 13.0)
            });
            acc.accumulate(&base, &numbers, &overlaid).unwrap();
        }
        let report = acc.finish();
        assert_eq!(report.n_structures, 3);
        assert_eq!(report.n_atoms, 15);
        assert!(report.stats.contains_key(&ShiftKey::Atom { z: 8, key: "gam" }));
        assert!(report.stats.contains_key(&ShiftKey::Global {
            key: "ks".to_string()
        }));

        for stat in [DistillStat::Mean, DistillStat::Median] {
            let d = build_distilled_parameters(&base, &report, stat).unwrap();
            assert!(d.applied > 50, "expected many applied keys, got {}", d.applied);
            let text = d.params.to_param_file_string();
            let reparsed = Gfn2Parameters::from_str(&text).unwrap();
            let mut checked = 0usize;
            for (key, s) in &report.stats {
                if !key.is_representable() {
                    continue;
                }
                let expect_shift = s.value(stat);
                match key {
                    ShiftKey::Global { key } => {
                        let got = reparsed.required_global(key).unwrap();
                        let want = base.required_global(key).unwrap() + expect_shift;
                        assert!(
                            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                            "global {key}: {got} != {want}"
                        );
                    }
                    ShiftKey::Atom { z, key } => {
                        let fk = match *key {
                            "gam" => "GAM",
                            "gam3" => "GAM3",
                            "repa" => "REPA",
                            "repb" => "REPB",
                            "dpol" => "DPOL",
                            "qpol" => "QPOL",
                            _ => continue,
                        };
                        let got = reparsed.get_element_value(*z, fk, 0).unwrap();
                        let want = base.get_element_value(*z, fk, 0).unwrap() + expect_shift;
                        assert!(
                            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                            "elem {z} {fk}: {got} != {want}"
                        );
                    }
                    ShiftKey::Shell { z, slot, key } => {
                        let l = base.element(*z).unwrap().shells[*slot].l;
                        let (fk, idx) = match *key {
                            "lev" => ("LEV".to_string(), *slot),
                            "exp" => ("EXP".to_string(), *slot),
                            "kcn" => (format!("KCN{}", l.key_suffix()), 0),
                            "poly" => (format!("POLY{}", l.key_suffix()), 0),
                            "lpar" => (format!("LPAR{}", l.key_suffix()), 0),
                            _ => continue,
                        };
                        let got = reparsed.get_element_value(*z, &fk, idx).unwrap();
                        let want = base.get_element_value(*z, &fk, idx).unwrap() + expect_shift;
                        assert!(
                            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                            "elem {z} {fk}[{idx}]: {got} != {want}"
                        );
                    }
                }
                checked += 1;
            }
            assert!(checked > 50, "round trip checked only {checked} keys");
            // The two non-representable keys must be reported, not silently
            // folded into the file.
            assert!(
                d.dropped
                    .iter()
                    .any(|(k, _)| matches!(k, ShiftKey::Atom { key: "en", .. })),
                "atom.en must be reported as dropped"
            );
            assert!(
                d.dropped
                    .iter()
                    .any(|(k, _)| matches!(k, ShiftKey::Shell { key: "third", .. })),
                "shell.third must be reported as dropped"
            );
            assert!(d.warnings.is_empty(), "unexpected warnings: {:?}", d.warnings);
        }
    }

    /// A model whose heads output zero produces `Delta-p == 0` everywhere, so
    /// the distilled parameter file must be textually identical to the
    /// baseline (no last-bit drift from adding zeros).
    #[test]
    fn zero_shift_model_distils_to_the_baseline_file() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = schema();
        let numbers = [1u8, 6, 7, 8, 16];
        let mut acc = DistillAccumulator::new(&schema);
        for _ in 0..3 {
            let overlaid = overlay_for(&base, &schema, &numbers, |_, _, _| 0.0);
            acc.accumulate(&base, &numbers, &overlaid).unwrap();
        }
        let report = acc.finish();
        for (key, s) in &report.stats {
            assert_eq!(s.mean, 0.0, "{} mean is not zero", key.label());
            assert_eq!(s.std, 0.0, "{} std is not zero", key.label());
            assert!(!s.flagged());
        }
        for stat in [DistillStat::Mean, DistillStat::Median] {
            let d = build_distilled_parameters(&base, &report, stat).unwrap();
            assert_eq!(d.applied, 0);
            assert!(d.dropped.is_empty());
            assert_eq!(
                d.params.to_param_file_string(),
                base.to_param_file_string(),
                "a zero-shift model must distil to the baseline parameter file verbatim"
            );
        }
    }

    #[test]
    fn shell_slots_beyond_the_baseline_are_never_sampled() {
        // Hydrogen has one shell; the head layout has MAX_SHELL_SLOTS. The
        // accumulator must only ever sample real shells.
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = schema();
        assert!(MAX_SHELL_SLOTS >= 3);
        let numbers = [1u8];
        let mut acc = DistillAccumulator::new(&schema);
        let overlaid = overlay_for(&base, &schema, &numbers, |_, _, _| 0.1);
        acc.accumulate(&base, &numbers, &overlaid).unwrap();
        let report = acc.finish();
        assert!(report
            .stats
            .contains_key(&ShiftKey::Shell { z: 1, slot: 0, key: "lev" }));
        assert!(!report
            .stats
            .contains_key(&ShiftKey::Shell { z: 1, slot: 1, key: "lev" }));
        // Hydrogen has no LPARS coupling in the baseline, so no sample either.
        assert!(!report
            .stats
            .contains_key(&ShiftKey::Shell { z: 1, slot: 0, key: "lpar" }));
    }

    #[test]
    fn fallback_evaluations_are_rejected_not_silently_zeroed() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = schema();
        let mut acc = DistillAccumulator::new(&schema);
        // No `atom_overlay` == a fallback (plain GFN2) evaluation.
        let err = acc.accumulate(&base, &[1u8], &base);
        assert!(err.is_err());
    }

    #[test]
    fn stats_tsv_has_a_row_per_bucket_and_marks_dropped_keys() {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let schema = schema();
        let numbers = [8u8, 1];
        let mut acc = DistillAccumulator::new(&schema);
        let overlaid = overlay_for(&base, &schema, &numbers, |name, r, _| {
            if name == "atom.gam" && r == 0 {
                0.3
            } else {
                0.0
            }
        });
        acc.accumulate(&base, &numbers, &overlaid).unwrap();
        let tsv = acc.finish().stats_tsv(DistillStat::Median);
        let mut lines = tsv.lines();
        let header = lines.next().unwrap();
        assert_eq!(header.split('\t').count(), 15);
        let mut rows = 0usize;
        for line in lines {
            assert_eq!(line.split('\t').count(), 15, "ragged row: {line}");
            rows += 1;
        }
        assert!(rows > 20);
        assert!(tsv.contains("\tDROPPED\n") || tsv.contains("\tNO\t"));
    }

    /// End-to-end: a real (tiny) [`NnCalculator`] evaluated over three small
    /// geometries, distilled, written, re-parsed, and finally used as an
    /// ordinary GFN2 parameter set for an SCC.
    #[test]
    fn end_to_end_distillation_over_three_structures() {
        use crate::electronic::{run_electronic_core, ElectronicOptions};
        use crate::math::Vec3;
        use crate::model::Gfn2PbcModel;
        use crate::nn::calculator::NnCalculator;
        use crate::nn::heads::HeadStack;
        use crate::nn::mace::{MaceConfig, MaceEncoder};
        use crate::nn::rng::Pcg32;
        use crate::system::{Atom, PeriodicSystem};

        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let learn = schema();
        let heads = HeadStack::new(encoder.descriptor_dim(), 8, learn.head_specs()).unwrap();
        let scales = learn.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(20_260_822, 7);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
        // The final head layer is zero-initialized (the `Delta-p == 0`
        // guarantee), which would make this test a duplicate of the zero-shift
        // one. Wake it with a small deterministic pattern so the shifts are
        // non-trivial and environment dependent, but stay far from the clamp.
        for spec in &heads.specs {
            let w3 = weights.get_mut(&format!("head.{}.w3", spec.name)).unwrap();
            for r in 0..w3.rows() {
                for c in 0..w3.cols() {
                    w3[(r, c)] = 0.01 * (((r * 3 + c) % 5) as f64 - 2.0);
                }
            }
        }
        let calc = NnCalculator {
            encoder,
            heads,
            schema: learn,
            scales,
            weights,
            base: base.clone(),
            train_elements: None,
        };
        let template = Gfn2PbcModel::new(base.clone());
        let options = ElectronicOptions::default();

        let build = |numbers: &[u8], coords: &[[f64; 3]]| -> PeriodicSystem {
            PeriodicSystem::new(
                numbers
                    .iter()
                    .zip(coords)
                    .map(|(&z, p)| Atom {
                        z,
                        position: Vec3::new(p[0], p[1], p[2]),
                    })
                    .collect(),
                None,
            )
        };
        // Coordinates in bohr.
        let cases: Vec<(Vec<u8>, PeriodicSystem)> = vec![
            (
                vec![8, 1, 1],
                build(
                    &[8, 1, 1],
                    &[[0.0, 0.0, 0.0], [1.44, 1.11, 0.0], [-1.44, 1.11, 0.0]],
                ),
            ),
            (vec![1, 1], build(&[1, 1], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])),
            (
                vec![7, 1, 1, 1],
                build(
                    &[7, 1, 1, 1],
                    &[
                        [0.0, 0.0, 0.0],
                        [1.83, 0.0, -0.5],
                        [-0.915, 1.585, -0.5],
                        [-0.915, -1.585, -0.5],
                    ],
                ),
            ),
        ];

        let mut acc = DistillAccumulator::new(&calc.schema);
        for (numbers, system) in &cases {
            let eval = calc.evaluate(system, &template, &options).unwrap();
            assert!(
                eval.saturation_fraction() < 0.9,
                "test heads saturated ({}); lower the w3 pattern",
                eval.saturation_fraction()
            );
            acc.accumulate(&base, numbers, &eval.overlaid_model.params)
                .unwrap();
        }
        let report = acc.finish();
        assert_eq!(report.n_structures, 3);
        assert_eq!(report.n_atoms, 9);

        // Hydrogen appears in all three geometries (2 + 2 + 3 = 7 atoms),
        // oxygen in one.
        let h_gam = report.stats[&ShiftKey::Atom { z: 1, key: "gam" }];
        assert_eq!(h_gam.count, 7);
        assert!(h_gam.std > 0.0, "H shifts must vary between environments");
        let o_gam = report.stats[&ShiftKey::Atom { z: 8, key: "gam" }];
        assert_eq!(o_gam.count, 1);
        assert_eq!(o_gam.std, 0.0);

        let d = build_distilled_parameters(&base, &report, DistillStat::Median).unwrap();
        assert!(d.applied > 0);
        let text = d.params.to_param_file_string();
        let reparsed = Gfn2Parameters::from_str(&text).unwrap();

        // The written file carries exactly the aggregated shift.
        for (z, key, file_key) in [(1u8, "gam", "GAM"), (8, "repb", "REPB"), (7, "gam3", "GAM3")] {
            let s = report.stats[&ShiftKey::Atom { z, key }];
            let want = base.get_element_value(z, file_key, 0).unwrap() + s.median;
            let got = reparsed.get_element_value(z, file_key, 0).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "Z={z} {file_key}: {got} != {want}"
            );
        }
        // Shell-resolved levels too.
        let s = report.stats[&ShiftKey::Shell {
            z: 8,
            slot: 1,
            key: "lev",
        }];
        let want = base.get_element_value(8, "LEV", 1).unwrap() + s.median;
        assert!((reparsed.get_element_value(8, "LEV", 1).unwrap() - want).abs() < 1e-12);

        // Finally: the distilled set is a usable GFN2 parameter set — no
        // network involved.
        let distilled_model = Gfn2PbcModel::new(reparsed);
        let r = run_electronic_core(&cases[0].1, &distilled_model, options).unwrap();
        assert!(r.converged, "distilled parameters must still converge");
        assert!(r.total_free.is_finite());
    }

    #[test]
    fn distill_stat_parses_and_names() {
        assert_eq!(DistillStat::parse("mean").unwrap(), DistillStat::Mean);
        assert_eq!(DistillStat::parse(" MEDIAN ").unwrap(), DistillStat::Median);
        assert!(DistillStat::parse("mode").is_err());
        assert_eq!(DistillStat::Median.name(), "median");
    }
}
