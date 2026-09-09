// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB training-dataset reader for the line-oriented
//! `*.gfn2ds` text format. Training data is supplied by the caller; none
//! ships with this crate. The format and a worked training procedure are in
//! `docs/nn-xtb.md` of the source repository.
//!
//! The format carries exactly two record types, each opened by a `$`-keyword
//! line and terminated by `$end`:
//!
//! * `$structure` 窶・a molecular geometry plus the per-structure reference
//!   targets (`zero_force`, `dipole_debye`) it is trained against.
//! * `$reaction` 窶・a stoichiometric combination of *structure names* with a
//!   reference reaction energy in kcal/mol.
//!
//! Inside a record, `key= value` lines may appear in any order; whole-line
//! `#` comments and blank lines are ignored anywhere. In a `$structure`
//! record the key lines are followed by one `element x y z` line per atom.
//!
//! Two properties of the format drive the shape of this loader:
//!
//! * **Structure names are global across a whole load.** A `$reaction` in
//!   `atomization.gfn2ds` legitimately references a `$structure` defined in
//!   `equilibrium.gfn2ds`, so every `*.gfn2ds` file of every requested source
//!   窶・a source is either a single file or a directory of them, see
//!   [`Dataset::load_paths`] 窶・is parsed into one namespace *before* any
//!   `species=` entry is resolved. Duplicate structure (or reaction) names
//!   anywhere in that namespace are a hard error, across sources included.
//! * **`dipole_debye=` has two arities.** The specification allows either
//!   three components `mu_x mu_y mu_z` in the same Cartesian frame as the
//!   coordinates of that record, or a single value that is the magnitude
//!   `|mu|` only. The parser branches on the token count and keeps the
//!   distinction in [`DipoleRef`]; it never fabricates the missing
//!   components. Every entry in the currently shipped release uses the
//!   single-value magnitude form, because the reference data are experimental
//!   gas-phase dipole *magnitudes*.
//!
//! Project policy: a record without a non-empty `provenance=` is rejected.
//! Untraceable reference data must not enter training.
//!
//! Coordinates are converted to bohr on load using the crate-wide
//! [`crate::system::ANGSTROM_TO_BOHR`], and element symbols are resolved with
//! the crate-wide [`crate::system::symbol_to_z`], so this module cannot drift
//! away from the xyz reader. `excitations_ev=` is converted to hartree the
//! same way, for the same reason: every downstream consumer works in atomic
//! units and no caller should have to remember which field is which unit 窶・the
//! FIELD name carries the stored unit ([`DatasetStructure::excitations_eh`]),
//! the KEY carries the file's. The module depends on `std` only.
//!
//! Everything here is experimental: the file format, the API and the shipped
//! data may change between releases.

use crate::error::{Gfn2Error, Result};
use crate::system::{symbol_to_z, z_to_symbol, ANGSTROM_TO_BOHR};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// File extension of an NN-xTB dataset file, matched case-insensitively.
const DATASET_EXTENSION: &str = "gfn2ds";

/// Absolute tolerance for the element- and charge-balance residual of a
/// reaction. Coefficients are exact small integers in every shipped record,
/// so anything above rounding noise is a genuine stoichiometry error.
const BALANCE_TOL: f64 = 1.0e-9;

/// Keys accepted inside a `$structure` record.
const STRUCTURE_KEYS: &[&str] = &[
    "name",
    "provenance",
    "ref_method",
    "charge",
    "uhf",
    "unit",
    "zero_force",
    "forces_eh_bohr",
    "dipole_debye",
    "frequencies_cm",
    "excitations_ev",
    "weight",
];

/// Keys accepted inside a `$reaction` record.
const REACTION_KEYS: &[&str] = &[
    "name",
    "provenance",
    "ref_method",
    "species",
    "energy_kcal",
    "weight",
];

/// **EXPERIMENTAL** (NN-xTB) Reference dipole moment of a `$structure`, in
/// Debye.
///
/// The two variants are *not* interchangeable and the loader never converts
/// one into the other: a source that only publishes the magnitude gives no
/// information about the orientation in this record's Cartesian frame, so a
/// [`DipoleRef::Magnitude`] target must be trained against `||mu_calc||`
/// while a [`DipoleRef::Vector`] target can be trained componentwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DipoleRef {
    /// Three components `[mu_x, mu_y, mu_z]` in the same Cartesian frame as
    /// the structure's coordinates, in Debye.
    Vector([f64; 3]),
    /// The magnitude `|mu|` only, in Debye; the orientation is unknown.
    Magnitude(f64),
}

impl DipoleRef {
    /// **EXPERIMENTAL** (NN-xTB) Reference dipole magnitude in Debye, which
    /// is the quantity both variants can be compared against.
    pub fn magnitude(&self) -> f64 {
        match self {
            Self::Vector(mu) => (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt(),
            Self::Magnitude(mu) => *mu,
        }
    }
}

/// **EXPERIMENTAL** (NN-xTB) One `$structure` record: a geometry plus the
/// reference targets attached to it.
#[derive(Clone, Debug)]
pub struct DatasetStructure {
    /// Globally unique name; `$reaction.species` entries refer to this.
    pub name: String,
    /// Where this geometry (and any target on it) was obtained; never empty.
    pub provenance: String,
    /// Level of theory of the geometry and of the reference targets.
    pub ref_method: String,
    /// Total molecular charge in elementary charges.
    pub charge: i32,
    /// Number of unpaired electrons (2S, i.e. multiplicity - 1).
    pub uhf: usize,
    /// Atomic numbers, one per atom, in file order.
    pub numbers: Vec<u8>,
    /// Cartesian coordinates in **bohr**, converted on load from the record's
    /// `unit=` (angstrom or bohr).
    pub positions_bohr: Vec<[f64; 3]>,
    /// `true` when the record is a genuine equilibrium structure at its
    /// `ref_method`, i.e. the training target is `||F|| -> 0`.
    pub zero_force: bool,
    /// Optional per-atom REFERENCE FORCES in Hartree/bohr, `3N` values in
    /// coordinate-line order, sign convention `F = -dE/dR`.
    ///
    /// This is the non-equilibrium force target: `zero_force` is the special
    /// case of an all-zero reference at a minimum, and the two are mutually
    /// exclusive. Reference forces normally come from a different level of
    /// theory than the GFN2 baseline, so the fit has an irreducible floor 窶・
    /// see `docs/nn-xtb.md`.
    pub forces_eh_bohr: Option<Vec<f64>>,
    /// Optional reference dipole in Debye; see [`DipoleRef`] for the two
    /// arities the format allows.
    pub dipole_debye: Option<DipoleRef>,
    /// Optional HARMONIC vibrational frequency references in cm^-1,
    /// ascending, exactly `3N - 6` values (`3N - 5` for a geometrically
    /// linear molecule). Feeds the frequency (Hessian) loss term; harmonic
    /// values only 窶・anharmonic fundamentals must not be mixed in.
    pub frequencies_cm: Option<Vec<f64>>,
    /// Optional VERTICAL excitation-energy references in **hartree**,
    /// ascending, written in the file as `excitations_ev=` in **eV** and
    /// converted on load exactly the way [`Self::positions_bohr`] is.
    ///
    /// Format choice, and why:
    /// * **eV in the file, hartree in the field.** Every published TD
    ///   reference (experiment, TD-DFT, CC2, ADC(2)) quotes eV, so that is what
    ///   a record's author types; every consumer of this field 窶・the TDA solver
    ///   and [`crate::TdaState::excitation_energy`] 窶・works in hartree, so that
    ///   is what is stored. The two names differ on purpose so no reader has to
    ///   guess which side of the conversion a value is on.
    /// * **A list, not a scalar.** The `k`-th value is the reference for the
    ///   `k`-th TDA root of that structure counted from the lowest, so a record
    ///   may pin an entire low-lying band rather than only S1. Values are
    ///   required ascending, which is the order the eigensolver returns roots
    ///   in; a record whose references are not ascending would silently compare
    ///   state `k` against a different state's reference.
    /// * **Closed shell only.** The TD-GFN2/TDA machinery this target trains
    ///   against is closed-shell single-reference, so `excitations_ev=` on a
    ///   record with `uhf= != 0` is rejected at load rather than skipped
    ///   silently every epoch for the life of the dataset.
    pub excitations_eh: Option<Vec<f64>>,
    /// Loss weight; `1.0` when the record carries no `weight=`.
    pub weight: f64,
}

/// **EXPERIMENTAL** (NN-xTB) One `$reaction` record: a stoichiometric
/// combination of structures with a reference energy.
///
/// The sign convention is `energy_kcal == sum_i coeff_i * E(species_i)`.
#[derive(Clone, Debug)]
pub struct DatasetReaction {
    /// Globally unique name of the reaction.
    pub name: String,
    /// Where the reference energy was obtained; never empty.
    pub provenance: String,
    /// Level of theory of the reference energy.
    pub ref_method: String,
    /// `(structure name, stoichiometric coefficient)` in file order. Every
    /// name is guaranteed to resolve against the owning [`Dataset`].
    pub species: Vec<(String, f64)>,
    /// Reference value of `sum_i coeff_i * E(species_i)` in kcal/mol.
    pub energy_kcal: f64,
    /// Loss weight; `1.0` when the record carries no `weight=`.
    pub weight: f64,
}

/// **EXPERIMENTAL** (NN-xTB) A whole training dataset: every `$structure`
/// and every `$reaction` of a `.gfn2ds` directory, in one namespace.
#[derive(Clone, Debug, Default)]
pub struct Dataset {
    /// All structures, in (file name, then file) order.
    pub structures: Vec<DatasetStructure>,
    /// All reactions, in (file name, then file) order.
    pub reactions: Vec<DatasetReaction>,
}

impl Dataset {
    /// **EXPERIMENTAL** (NN-xTB) Load every `*.gfn2ds` file in `dir` into one
    /// global namespace.
    ///
    /// The single-directory spelling of [`Dataset::load_paths`], which it
    /// delegates to unchanged: files are read in sorted path order so the
    /// resulting record order is reproducible regardless of the
    /// directory-iteration order of the host filesystem, and all structures of
    /// all files are collected before any `species=` entry is resolved,
    /// because names are global across the directory.
    ///
    /// # Errors
    ///
    /// Fails when the directory cannot be read or holds no `*.gfn2ds` file,
    /// when any record is malformed or lacks a non-empty `provenance=`, when
    /// a structure or reaction name occurs twice, or when a `species=` entry
    /// names a structure that does not exist. Every message names the source
    /// file and the offending record.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_paths(&[dir.as_ref()])
    }

    /// **EXPERIMENTAL** (NN-xTB) Load an arbitrary mix of dataset FILES and
    /// dataset DIRECTORIES into ONE global namespace.
    ///
    /// Each entry of `paths` is a *source*:
    ///
    /// * a **directory** contributes every `*.gfn2ds` file directly inside it
    ///   (matched case-insensitively, **no recursion** into subdirectories),
    ///   read in sorted path order 窶・exactly what [`Dataset::load_dir`] has
    ///   always done for a single directory;
    /// * any other existing path is taken as **one dataset file**, verbatim
    ///   and regardless of its extension: an explicitly named file is a
    ///   deliberate choice by the caller, not something to filter.
    ///
    /// Sources are visited in the given order, so the record order of the
    /// resulting dataset is `(source order, then sorted path within a
    /// directory, then file order)`. A path that resolves to a file already
    /// collected 窶・naming a file explicitly *and* the directory holding it 窶・
    /// contributes once, not twice.
    ///
    /// Crucially the whole set shares ONE structure-name namespace: a
    /// `$reaction` in one source may name `species=` defined in any other,
    /// because every file is parsed before any name is resolved. The flip side
    /// is that a structure (or reaction) name defined by two different sources
    /// is a hard error, just as it is inside one directory.
    ///
    /// # Errors
    ///
    /// Fails when `paths` is empty, when a source does not exist or cannot be
    /// read, when a *directory* source holds no `*.gfn2ds` file, when any
    /// record is malformed or lacks a non-empty `provenance=`, when a
    /// structure or reaction name occurs twice anywhere in the load, or when a
    /// `species=` entry names a structure that no source defines. Every
    /// message names the source file and the offending record.
    pub fn load_paths<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        if paths.is_empty() {
            return Err(Gfn2Error::InvalidInput(format!(
                "no NN-xTB dataset source given (expected at least one *.{DATASET_EXTENSION} \
                 file or a directory holding them)"
            )));
        }

        // Expand the sources first, so a later unreadable path is reported
        // before any file is parsed.
        let mut files: Vec<PathBuf> = Vec::new();
        let mut seen: HashSet<PathBuf> = HashSet::new();
        for source in paths {
            let source = source.as_ref();
            let meta = std::fs::metadata(source).map_err(|err| {
                Gfn2Error::InvalidInput(format!(
                    "cannot read NN-xTB dataset source {}: {err}",
                    source.display()
                ))
            })?;
            if meta.is_dir() {
                for path in dataset_files_in_dir(source)? {
                    push_source(&mut files, &mut seen, path);
                }
            } else {
                push_source(&mut files, &mut seen, source.to_path_buf());
            }
        }

        let mut sources: Vec<(String, String)> = Vec::with_capacity(files.len());
        for path in files {
            let text = std::fs::read_to_string(&path).map_err(|err| {
                Gfn2Error::InvalidInput(format!(
                    "cannot read NN-xTB dataset file {}: {err}",
                    path.display()
                ))
            })?;
            sources.push((path.display().to_string(), text));
        }
        let borrowed: Vec<(&str, &str)> = sources
            .iter()
            .map(|(label, text)| (label.as_str(), text.as_str()))
            .collect();
        Self::from_sources(&borrowed)
    }

    /// **EXPERIMENTAL** (NN-xTB) Look a structure up by its global name.
    pub fn structure(&self, name: &str) -> Option<&DatasetStructure> {
        self.structures.iter().find(|s| s.name == name)
    }

    /// **EXPERIMENTAL** (NN-xTB) Check every reaction for mass and charge
    /// balance.
    ///
    /// For each reaction the loader re-resolves every `species=` entry and
    /// accumulates `sum_i coeff_i * n_element(species_i)` per element as well
    /// as `sum_i coeff_i * charge(species_i)`. Both must vanish: a nonzero
    /// residual means a wrong coefficient or a mismatched species, which
    /// would otherwise train the model against a meaningless energy
    /// difference.
    ///
    /// # Errors
    ///
    /// Fails on the first reaction whose species cannot be resolved or whose
    /// element or charge sum does not vanish, naming the reaction, the
    /// element and the residual.
    pub fn validate_balance(&self) -> Result<()> {
        let index: HashMap<&str, &DatasetStructure> = self
            .structures
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
        for reaction in &self.reactions {
            // Keyed by atomic number; the sum is over the reaction's species.
            let mut element_residual: Vec<(u8, f64)> = Vec::new();
            let mut charge_residual = 0.0_f64;
            for (name, coeff) in &reaction.species {
                let structure = index.get(name.as_str()).ok_or_else(|| {
                    Gfn2Error::InvalidInput(format!(
                        "NN-xTB reaction '{}' references unknown species '{name}'",
                        reaction.name
                    ))
                })?;
                for &z in &structure.numbers {
                    match element_residual.iter_mut().find(|(zi, _)| *zi == z) {
                        Some((_, acc)) => *acc += coeff,
                        None => element_residual.push((z, *coeff)),
                    }
                }
                charge_residual += coeff * f64::from(structure.charge);
            }
            element_residual.sort_by_key(|(z, _)| *z);
            for (z, residual) in element_residual {
                if residual.abs() > BALANCE_TOL {
                    let symbol = z_to_symbol(z).unwrap_or("?");
                    return Err(Gfn2Error::InvalidInput(format!(
                        "NN-xTB reaction '{}' does not balance: element {symbol} (Z={z}) has \
                         residual {residual:+} atoms in sum_i coeff_i * n_i",
                        reaction.name
                    )));
                }
            }
            if charge_residual.abs() > BALANCE_TOL {
                return Err(Gfn2Error::InvalidInput(format!(
                    "NN-xTB reaction '{}' does not balance: total charge residual \
                     {charge_residual:+} in sum_i coeff_i * q_i",
                    reaction.name
                )));
            }
        }
        Ok(())
    }

    /// Assemble a dataset from already-loaded `(source label, text)` pairs.
    ///
    /// This is the filesystem-free core of [`Dataset::load_dir`]: it parses
    /// every source into the shared namespace, rejects duplicate names, and
    /// resolves every `species=` entry against the *complete* structure map.
    fn from_sources(sources: &[(&str, &str)]) -> Result<Self> {
        let mut dataset = Self::default();
        // name -> source label, used both for duplicate detection and to name
        // the offending file in the error message.
        let mut structure_origin: HashMap<String, String> = HashMap::new();
        let mut reaction_origin: HashMap<String, String> = HashMap::new();

        for (label, text) in sources {
            let mut structures = Vec::new();
            let mut reactions = Vec::new();
            parse_text(text, label, &mut structures, &mut reactions)?;
            for structure in structures {
                if let Some(first) = structure_origin.get(&structure.name) {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "duplicate NN-xTB structure name '{}': defined in {first} and again in \
                         {label}; structure names are global across every source of one load",
                        structure.name
                    )));
                }
                structure_origin.insert(structure.name.clone(), (*label).to_string());
                dataset.structures.push(structure);
            }
            for reaction in reactions {
                if let Some(first) = reaction_origin.get(&reaction.name) {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "duplicate NN-xTB reaction name '{}': defined in {first} and again in \
                         {label}",
                        reaction.name
                    )));
                }
                reaction_origin.insert(reaction.name.clone(), (*label).to_string());
                dataset.reactions.push(reaction);
            }
        }

        // Names are global, so species can only be resolved once every file
        // has contributed its structures.
        for reaction in &dataset.reactions {
            for (name, _) in &reaction.species {
                if !structure_origin.contains_key(name) {
                    let label = reaction_origin
                        .get(&reaction.name)
                        .map(String::as_str)
                        .unwrap_or("<unknown source>");
                    return Err(Gfn2Error::InvalidInput(format!(
                        "NN-xTB reaction '{}' ({label}) references species '{name}', which is \
                         not defined by any $structure record in the dataset",
                        reaction.name
                    )));
                }
            }
        }
        Ok(dataset)
    }
}

/// The `*.gfn2ds` files directly inside `dir`, sorted by path.
///
/// Deliberately NOT recursive: a dataset directory is a flat set of files, and
/// silently pulling in a nested `backup/` or `rejected/` subtree would train on
/// data the caller did not name. Sorting makes the record order independent of
/// the host filesystem's directory-iteration order.
fn dataset_files_in_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir).map_err(|err| {
        Gfn2Error::InvalidInput(format!(
            "cannot read NN-xTB dataset directory {}: {err}",
            dir.display()
        ))
    })?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| {
            Gfn2Error::InvalidInput(format!(
                "cannot enumerate NN-xTB dataset directory {}: {err}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        let is_dataset = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case(DATASET_EXTENSION));
        if is_dataset && path.is_file() {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "no *.{DATASET_EXTENSION} files found in NN-xTB dataset directory {}",
            dir.display()
        )));
    }
    Ok(paths)
}

/// Append `path` to the load list unless the same file is already on it.
///
/// The identity is the canonicalized path where the OS can produce one, so
/// naming a file explicitly *and* the directory that holds it loads it once
/// instead of failing with a duplicate-name error against itself. Canonical
/// form is only ever a de-duplication key: the path kept in `files` 窶・and thus
/// the label every error message carries 窶・is the one the caller wrote.
fn push_source(files: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>, path: PathBuf) {
    let key = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if seen.insert(key) {
        files.push(path);
    }
}

/// Which of the two record types is currently open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordKind {
    Structure,
    Reaction,
}

impl RecordKind {
    /// The `$`-keyword that opens this record type, as it appears in a file.
    fn keyword(self) -> &'static str {
        match self {
            Self::Structure => "$structure",
            Self::Reaction => "$reaction",
        }
    }

    /// Keys this record type accepts.
    fn allowed_keys(self) -> &'static [&'static str] {
        match self {
            Self::Structure => STRUCTURE_KEYS,
            Self::Reaction => REACTION_KEYS,
        }
    }
}

/// Coordinate unit of a `$structure` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordUnit {
    Angstrom,
    Bohr,
}

impl CoordUnit {
    /// Factor that takes a coordinate in this unit to bohr.
    fn to_bohr(self) -> f64 {
        match self {
            Self::Angstrom => ANGSTROM_TO_BOHR,
            Self::Bohr => 1.0,
        }
    }
}

/// A record being accumulated between its `$`-keyword line and its `$end`.
struct OpenRecord {
    kind: RecordKind,
    start_line: usize,
    /// `(key, value, line number)` in file order.
    fields: Vec<(String, String, usize)>,
    /// `(atomic number, coordinates in the record's unit)`, structures only.
    atoms: Vec<(u8, [f64; 3])>,
}

impl OpenRecord {
    fn new(kind: RecordKind, start_line: usize) -> Self {
        Self {
            kind,
            start_line,
            fields: Vec::new(),
            atoms: Vec::new(),
        }
    }

    /// Value and line number of `key`, if the record carries it.
    fn get(&self, key: &str) -> Option<(&str, usize)> {
        self.fields
            .iter()
            .find(|(k, _, _)| k == key)
            .map(|(_, v, line)| (v.as_str(), *line))
    }

    /// Value and line number of a mandatory `key`.
    fn require(&self, key: &str, source_label: &str, desc: &str) -> Result<(&str, usize)> {
        self.get(key).ok_or_else(|| Gfn2Error::Parse {
            line: self.start_line,
            message: format!("{source_label}: {desc} is missing the required '{key}=' line"),
        })
    }
}

/// Build a parse error that names the source file.
fn parse_err(source_label: &str, line: usize, message: impl std::fmt::Display) -> Gfn2Error {
    Gfn2Error::Parse {
        line,
        message: format!("{source_label}: {message}"),
    }
}

/// Split a `key= value` line. Returns `None` when the line is not a key line
/// (an atom line has no `=`), so the caller can fall through to the atom
/// parser. Only the *first* `=` separates key from value: provenance values
/// are URLs and routinely contain further `=` characters.
fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let eq = line.find('=')?;
    let key = line[..eq].trim();
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((key, line[eq + 1..].trim()))
}

/// Parse one `element x y z` atom line into an atomic number and coordinates
/// in the record's own unit.
fn parse_atom_line(line: &str, line_no: usize, source_label: &str, desc: &str) -> Result<(u8, [f64; 3])> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() != 4 {
        return Err(parse_err(
            source_label,
            line_no,
            format!(
                "{desc}: atom line must be 'element x y z' (4 fields), found {}: '{line}'",
                tokens.len()
            ),
        ));
    }
    let z = symbol_to_z(tokens[0]).filter(|z| *z > 0).ok_or_else(|| {
        parse_err(
            source_label,
            line_no,
            format!("{desc}: unknown element symbol '{}'", tokens[0]),
        )
    })?;
    let mut xyz = [0.0_f64; 3];
    for (slot, token) in xyz.iter_mut().zip(&tokens[1..]) {
        *slot = token.parse::<f64>().map_err(|_| {
            parse_err(
                source_label,
                line_no,
                format!("{desc}: invalid coordinate '{token}'"),
            )
        })?;
    }
    Ok((z, xyz))
}

/// Parse an `f64` field, rejecting non-finite values.
fn parse_finite(value: &str, line: usize, source_label: &str, desc: &str, key: &str) -> Result<f64> {
    let parsed = value.parse::<f64>().map_err(|_| {
        parse_err(
            source_label,
            line,
            format!("{desc}: '{key}=' is not a number: '{value}'"),
        )
    })?;
    if !parsed.is_finite() {
        return Err(parse_err(
            source_label,
            line,
            format!("{desc}: '{key}=' must be finite, found '{value}'"),
        ));
    }
    Ok(parsed)
}

/// Parse an optional `weight=` field, defaulting to `1.0`.
fn parse_weight(record: &OpenRecord, source_label: &str, desc: &str) -> Result<f64> {
    let Some((value, line)) = record.get("weight") else {
        return Ok(1.0);
    };
    let weight = parse_finite(value, line, source_label, desc, "weight")?;
    if weight < 0.0 {
        return Err(parse_err(
            source_label,
            line,
            format!("{desc}: 'weight=' must not be negative, found '{value}'"),
        ));
    }
    Ok(weight)
}

/// Read the mandatory, non-empty `name=` of a record.
fn parse_name(record: &OpenRecord, source_label: &str) -> Result<String> {
    let desc = format!(
        "{} record opened at line {}",
        record.kind.keyword(),
        record.start_line
    );
    let (name, line) = record.require("name", source_label, &desc)?;
    if name.is_empty() {
        return Err(parse_err(
            source_label,
            line,
            format!("{desc}: 'name=' must not be empty"),
        ));
    }
    Ok(name.to_string())
}

/// Read the mandatory, non-empty `provenance=` of a record.
///
/// Project policy: data whose origin is not recorded is rejected outright
/// rather than silently trained on.
fn parse_provenance(record: &OpenRecord, source_label: &str, desc: &str) -> Result<String> {
    let (provenance, line) = record.require("provenance", source_label, desc)?;
    if provenance.is_empty() {
        return Err(parse_err(
            source_label,
            line,
            format!(
                "{desc}: 'provenance=' must not be empty; NN-xTB training data without a \
                 recorded source is rejected"
            ),
        ));
    }
    Ok(provenance.to_string())
}

/// Turn a finished `$structure` record into a [`DatasetStructure`].
fn finish_structure(record: OpenRecord, source_label: &str) -> Result<DatasetStructure> {
    let name = parse_name(&record, source_label)?;
    let desc = format!("$structure '{name}'");
    let provenance = parse_provenance(&record, source_label, &desc)?;
    let (ref_method, _) = record.require("ref_method", source_label, &desc)?;
    let ref_method = ref_method.to_string();

    let (charge_value, charge_line) = record.require("charge", source_label, &desc)?;
    let charge = charge_value.parse::<i32>().map_err(|_| {
        parse_err(
            source_label,
            charge_line,
            format!("{desc}: 'charge=' is not an integer: '{charge_value}'"),
        )
    })?;

    let (uhf_value, uhf_line) = record.require("uhf", source_label, &desc)?;
    let uhf = uhf_value.parse::<usize>().map_err(|_| {
        parse_err(
            source_label,
            uhf_line,
            format!(
                "{desc}: 'uhf=' is not a non-negative integer (number of unpaired \
                 electrons): '{uhf_value}'"
            ),
        )
    })?;

    let (unit_value, unit_line) = record.require("unit", source_label, &desc)?;
    let unit = match unit_value.to_ascii_lowercase().as_str() {
        "angstrom" => CoordUnit::Angstrom,
        "bohr" => CoordUnit::Bohr,
        other => {
            return Err(parse_err(
                source_label,
                unit_line,
                format!("{desc}: 'unit=' must be 'angstrom' or 'bohr', found '{other}'"),
            ))
        }
    };

    let zero_force = match record.get("zero_force") {
        None => false,
        Some((value, line)) => match value.to_ascii_lowercase().as_str() {
            "true" => true,
            "false" => false,
            other => {
                return Err(parse_err(
                    source_label,
                    line,
                    format!("{desc}: 'zero_force=' must be 'true' or 'false', found '{other}'"),
                ))
            }
        },
    };

    // Both arities are legal; branch on the token count and never invent the
    // components the source did not publish.
    let dipole_debye = match record.get("dipole_debye") {
        None => None,
        Some((value, line)) => {
            let tokens: Vec<&str> = value.split_whitespace().collect();
            let mut parsed = Vec::with_capacity(tokens.len());
            for token in &tokens {
                parsed.push(parse_finite(
                    token,
                    line,
                    source_label,
                    &desc,
                    "dipole_debye",
                )?);
            }
            match parsed.len() {
                1 => Some(DipoleRef::Magnitude(parsed[0])),
                3 => Some(DipoleRef::Vector([parsed[0], parsed[1], parsed[2]])),
                n => {
                    return Err(parse_err(
                        source_label,
                        line,
                        format!(
                            "{desc}: 'dipole_debye=' must carry either 3 values \
                             (mu_x mu_y mu_z) or 1 value (the magnitude |mu|), found {n}"
                        ),
                    ))
                }
            }
        }
    };

    let weight = parse_weight(&record, source_label, &desc)?;

    if record.atoms.is_empty() {
        return Err(parse_err(
            source_label,
            record.start_line,
            format!("{desc}: structure has no atom lines"),
        ));
    }

    let scale = unit.to_bohr();
    let mut numbers = Vec::with_capacity(record.atoms.len());
    let mut positions_bohr = Vec::with_capacity(record.atoms.len());
    for (z, xyz) in &record.atoms {
        numbers.push(*z);
        positions_bohr.push([xyz[0] * scale, xyz[1] * scale, xyz[2] * scale]);
    }

    let forces_eh_bohr = match record.get("forces_eh_bohr") {
        None => None,
        Some((value, line)) => {
            if zero_force {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'forces_eh_bohr=' and 'zero_force= true' are mutually \
                         exclusive (zero_force IS the all-zero reference)"
                    ),
                ));
            }
            let mut parsed = Vec::new();
            for token in value.split_whitespace() {
                parsed.push(parse_finite(
                    token,
                    line,
                    source_label,
                    &desc,
                    "forces_eh_bohr",
                )?);
            }
            let expected = 3 * numbers.len();
            if parsed.len() != expected {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'forces_eh_bohr=' must carry exactly {expected} values \
                         (3 per atom, coordinate-line order), found {}",
                        parsed.len()
                    ),
                ));
            }
            Some(parsed)
        }
    };

    let frequencies_cm = match record.get("frequencies_cm") {
        None => None,
        Some((value, line)) => {
            let mut parsed = Vec::new();
            for token in value.split_whitespace() {
                parsed.push(parse_finite(
                    token,
                    line,
                    source_label,
                    &desc,
                    "frequencies_cm",
                )?);
            }
            let n = numbers.len();
            if n < 2 {
                return Err(parse_err(
                    source_label,
                    line,
                    format!("{desc}: 'frequencies_cm=' is meaningless for a single atom"),
                ));
            }
            let expected = if positions_are_collinear(&positions_bohr) {
                3 * n - 5
            } else {
                3 * n - 6
            };
            if parsed.len() != expected {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'frequencies_cm=' must carry exactly {expected} harmonic \
                         frequencies for this geometry (3N-6, or 3N-5 for a linear molecule), \
                         found {}",
                        parsed.len()
                    ),
                ));
            }
            for pair in parsed.windows(2) {
                if pair[1] < pair[0] {
                    return Err(parse_err(
                        source_label,
                        line,
                        format!("{desc}: 'frequencies_cm=' values must be ascending"),
                    ));
                }
            }
            if parsed.iter().any(|&f| f <= 0.0) {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'frequencies_cm=' values must be positive (equilibrium \
                         harmonic references only)"
                    ),
                ));
            }
            Some(parsed)
        }
    };

    let excitations_eh = match record.get("excitations_ev") {
        None => None,
        Some((value, line)) => {
            // Closed-shell single-reference TD-GFN2 has no spin-pure
            // single-excitation subspace for an open-shell reference, so an
            // `uhf= != 0` record can never feed this target. Rejecting it here
            // is the same class of rule as `forces_eh_bohr=` vs
            // `zero_force= true`: a combination the trainer would have to skip
            // on every single epoch is a defect in the record, not a runtime
            // condition.
            if uhf != 0 {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'excitations_ev=' and 'uhf= {uhf}' are mutually exclusive; \
                         the TD-GFN2/TDA excitation target is closed-shell single-reference"
                    ),
                ));
            }
            let mut parsed = Vec::new();
            for token in value.split_whitespace() {
                parsed.push(parse_finite(
                    token,
                    line,
                    source_label,
                    &desc,
                    "excitations_ev",
                )?);
            }
            if parsed.is_empty() {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'excitations_ev=' must carry at least one vertical excitation \
                         energy in eV (value k is the reference for TDA root k, counted from \
                         the lowest)"
                    ),
                ));
            }
            for pair in parsed.windows(2) {
                if pair[1] < pair[0] {
                    return Err(parse_err(
                        source_label,
                        line,
                        format!(
                            "{desc}: 'excitations_ev=' values must be ascending (root k is the \
                             k-th LOWEST excitation, so a descending list would train state k \
                             against another state's reference)"
                        ),
                    ));
                }
            }
            if parsed.iter().any(|&e| e <= 0.0) {
                return Err(parse_err(
                    source_label,
                    line,
                    format!(
                        "{desc}: 'excitations_ev=' values must be positive (a vertical \
                         excitation energy of a bound ground state)"
                    ),
                ));
            }
            // eV -> hartree, the crate-wide CODATA 2018 relationship, so this
            // loader cannot drift away from the eV the CLI orbital report and
            // the Python bindings print.
            Some(
                parsed
                    .into_iter()
                    .map(|e| e / crate::system::HARTREE_TO_EV)
                    .collect(),
            )
        }
    };

    Ok(DatasetStructure {
        name,
        provenance,
        ref_method,
        charge,
        uhf,
        numbers,
        positions_bohr,
        zero_force,
        forces_eh_bohr,
        dipole_debye,
        frequencies_cm,
        excitations_eh,
        weight,
    })
}

/// Geometric collinearity test for the `frequencies_cm` mode count: a
/// molecule is treated as linear when every atom lies within
/// [`crate::vibrations::LINEAR_TOL_BOHR`] of the line through the two most
/// distant atoms. Genuinely bent molecules deviate by >= 0.1 bohr, so the
/// threshold is not delicate. Delegates to the crate-wide predicate so the
/// trainer's rigid-body projection counts modes exactly as this loader does.
fn positions_are_collinear(positions_bohr: &[[f64; 3]]) -> bool {
    crate::vibrations::collinear_axis(positions_bohr, crate::vibrations::LINEAR_TOL_BOHR).is_some()
}

/// Turn a finished `$reaction` record into a [`DatasetReaction`].
///
/// Species names are only recorded here; they are resolved against the global
/// structure namespace in [`Dataset::from_sources`], once every file has been
/// parsed.
fn finish_reaction(record: OpenRecord, source_label: &str) -> Result<DatasetReaction> {
    let name = parse_name(&record, source_label)?;
    let desc = format!("$reaction '{name}'");
    let provenance = parse_provenance(&record, source_label, &desc)?;
    let (ref_method, _) = record.require("ref_method", source_label, &desc)?;
    let ref_method = ref_method.to_string();

    let (species_value, species_line) = record.require("species", source_label, &desc)?;
    let mut species: Vec<(String, f64)> = Vec::new();
    for entry in species_value.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err(parse_err(
                source_label,
                species_line,
                format!("{desc}: 'species=' has an empty entry: '{species_value}'"),
            ));
        }
        // Split at the last ':' so a name may itself contain one.
        let Some((species_name, coeff_token)) = entry.rsplit_once(':') else {
            return Err(parse_err(
                source_label,
                species_line,
                format!("{desc}: species entry '{entry}' is not of the form 'name:coeff'"),
            ));
        };
        let species_name = species_name.trim();
        if species_name.is_empty() {
            return Err(parse_err(
                source_label,
                species_line,
                format!("{desc}: species entry '{entry}' has an empty structure name"),
            ));
        }
        let coeff = parse_finite(
            coeff_token.trim(),
            species_line,
            source_label,
            &desc,
            "species",
        )?;
        species.push((species_name.to_string(), coeff));
    }
    if species.is_empty() {
        return Err(parse_err(
            source_label,
            species_line,
            format!("{desc}: 'species=' lists no species"),
        ));
    }

    let (energy_value, energy_line) = record.require("energy_kcal", source_label, &desc)?;
    let energy_kcal = parse_finite(
        energy_value,
        energy_line,
        source_label,
        &desc,
        "energy_kcal",
    )?;
    let weight = parse_weight(&record, source_label, &desc)?;

    Ok(DatasetReaction {
        name,
        provenance,
        ref_method,
        species,
        energy_kcal,
        weight,
    })
}

/// Parse the full text of one `*.gfn2ds` source, appending its records to
/// `structures` and `reactions`.
///
/// `source_label` is the file path (or, in tests, any label) that every error
/// message is prefixed with. Names are *not* resolved here: `species=`
/// entries may reference structures defined in a different file, so
/// resolution happens only after all sources are parsed.
fn parse_text(
    text: &str,
    source_label: &str,
    structures: &mut Vec<DatasetStructure>,
    reactions: &mut Vec<DatasetReaction>,
) -> Result<()> {
    let mut open: Option<OpenRecord> = None;
    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "$structure" | "$reaction" => {
                if let Some(pending) = &open {
                    return Err(parse_err(
                        source_label,
                        line_no,
                        format!(
                            "'{line}' opens a new record while the {} record opened at line {} \
                             is still missing its '$end'",
                            pending.kind.keyword(),
                            pending.start_line
                        ),
                    ));
                }
                let kind = if line == "$structure" {
                    RecordKind::Structure
                } else {
                    RecordKind::Reaction
                };
                open = Some(OpenRecord::new(kind, line_no));
            }
            "$end" => {
                let Some(record) = open.take() else {
                    return Err(parse_err(
                        source_label,
                        line_no,
                        "stray '$end' outside of any record",
                    ));
                };
                match record.kind {
                    RecordKind::Structure => {
                        structures.push(finish_structure(record, source_label)?)
                    }
                    RecordKind::Reaction => reactions.push(finish_reaction(record, source_label)?),
                }
            }
            _ => {
                let Some(record) = open.as_mut() else {
                    return Err(parse_err(
                        source_label,
                        line_no,
                        format!("content outside of any record: '{line}'"),
                    ));
                };
                let desc = format!(
                    "{} record opened at line {}",
                    record.kind.keyword(),
                    record.start_line
                );
                if let Some((key, value)) = split_key_value(line) {
                    if !record.kind.allowed_keys().contains(&key) {
                        return Err(parse_err(
                            source_label,
                            line_no,
                            format!(
                                "{desc}: unknown key '{key}='; accepted keys are {:?}",
                                record.kind.allowed_keys()
                            ),
                        ));
                    }
                    if record.fields.iter().any(|(k, _, _)| k == key) {
                        return Err(parse_err(
                            source_label,
                            line_no,
                            format!("{desc}: duplicate key '{key}='"),
                        ));
                    }
                    record
                        .fields
                        .push((key.to_string(), value.to_string(), line_no));
                } else {
                    if record.kind != RecordKind::Structure {
                        return Err(parse_err(
                            source_label,
                            line_no,
                            format!("{desc}: expected a 'key= value' line, found '{line}'"),
                        ));
                    }
                    let atom = parse_atom_line(line, line_no, source_label, &desc)?;
                    record.atoms.push(atom);
                }
            }
        }
    }
    if let Some(pending) = open {
        return Err(parse_err(
            source_label,
            pending.start_line,
            format!(
                "{} record opened at line {} is never terminated by '$end'",
                pending.kind.keyword(),
                pending.start_line
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Directory of `.gfn2ds` files for the four tests that need a real
    /// corpus, named by the `GFN2_NN_DATASET` environment variable.
    ///
    /// There is no compiled-in location. The trainer takes its data from the
    /// caller and so do these tests: no corpus ships with this crate, so a
    /// hard-coded path would only ever be right on one machine.
    fn corpus_dir() -> Option<PathBuf> {
        std::env::var_os("GFN2_NN_DATASET").map(PathBuf::from)
    }

    fn load_corpus() -> Dataset {
        let dir = corpus_dir().expect("GFN2_NN_DATASET must name a .gfn2ds directory");
        Dataset::load_dir(dir).expect("the NN-xTB corpus must load")
    }

    /// `true` when no corpus was supplied, after saying so out loud.
    ///
    /// It prints rather than passing quietly, because a silently-skipped test
    /// looks exactly like a passing one in the summary line.
    fn dataset_unavailable(test: &str) -> bool {
        if corpus_dir().is_some_and(|d| d.is_dir()) {
            return false;
        }
        eprintln!(
            "SKIPPED {test}: set GFN2_NN_DATASET to a directory of .gfn2ds files \
             to run the corpus tests. No training data ships with this crate."
        );
        true
    }

    /// A minimal, self-contained `$structure` used by the negative tests.
    const H2_STRUCTURE: &str = "\
$structure
name= t_h2
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
H  0.0  0.0  0.0
H  0.0  0.0  0.74
$end
";

    /// One free hydrogen atom, so a multi-source reaction has something that
    /// actually balances.
    const H_ATOM_STRUCTURE: &str = "\
$structure
name= t_h_atom
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 1
unit= angstrom
H  0.0  0.0  0.0
$end
";

    /// [`H2_STRUCTURE`] under a different global name.
    fn h2_named(name: &str) -> String {
        H2_STRUCTURE.replace("t_h2", name)
    }

    /// [`H_ATOM_STRUCTURE`] under a different global name.
    fn h_atom_named(name: &str) -> String {
        H_ATOM_STRUCTURE.replace("t_h_atom", name)
    }

    /// A `$reaction` record over an arbitrary `species=` list.
    fn reaction_named(name: &str, species: &str) -> String {
        format!(
            "$reaction\nname= {name}\nprovenance= inline test fixture\nref_method= none\n\
             species= {species}\nenergy_kcal= 104.2\n$end\n"
        )
    }

    /// Self-deleting temporary directory tree: concurrent runs of the suite
    /// and failed assertions never leave litter behind.
    struct TempTree(PathBuf);

    impl TempTree {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let root = std::env::temp_dir()
                .join(format!("gfn2ds_{tag}_{}_{nanos}_{n}", std::process::id()));
            std::fs::create_dir_all(&root).expect("temp root must be creatable");
            Self(root)
        }

        /// `<root>/<rel>`, one `/`-separated component at a time so the
        /// result uses the host's own separator: the tests compare these
        /// paths against the labels the loader builds from `read_dir`, and on
        /// Windows a joined `"a/b"` would keep its forward slash.
        fn path(&self, rel: &str) -> PathBuf {
            let mut path = self.0.clone();
            for part in rel.split('/') {
                path.push(part);
            }
            path
        }

        /// `<root>/<rel>` as a directory, created.
        fn dir(&self, rel: &str) -> PathBuf {
            let path = self.path(rel);
            std::fs::create_dir_all(&path).expect("fixture directory must be creatable");
            path
        }

        /// `<root>/<rel>` as a file holding `text`, parents created.
        fn write(&self, rel: &str, text: &str) -> PathBuf {
            let path = self.path(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("fixture directory must be creatable");
            }
            std::fs::write(&path, text).expect("fixture file must be writable");
            path
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn corpus_dataset_loads() {
        if dataset_unavailable("corpus_dataset_loads") {
            return;
        }
        let dataset = load_corpus();
        let atoms: usize = dataset.structures.iter().map(|s| s.numbers.len()).sum();
        println!(
            "NN-xTB corpus: {} structures, {} reactions, {atoms} atoms",
            dataset.structures.len(),
            dataset.reactions.len()
        );
        // The 2026-08-24 bulk expansion (user order: >= 5000 items at
        // energy : force : frequency ~ 3 : 3 : 1): GMTKN55 v1 subsets
        // (gmtkn55_more), the S66x8/S22x5/NBC10/HBC6 dissociation curves,
        // the W4-17 extension, the remaining MOR41 reactions, and the BOTNet
        // force families grown to the mandated 2150 force structures
        // (forces2). Update these pins deliberately when the set changes.
        // v0.6.0 added `rmd17_conformers.gfn2ds`: 515 relative-energy reactions
        // over ethanol force frames that were ALREADY in the set, so the
        // reaction count moves and the structure and atom counts deliberately
        // do NOT 窶・the file introduces no geometry, only the reference energies
        // those records were carrying unused.
        assert_eq!(dataset.structures.len(), 6391);
        assert_eq!(dataset.reactions.len(), 2227 + 515);
        assert_eq!(atoms, 88344);

        for structure in &dataset.structures {
            assert!(
                !structure.provenance.trim().is_empty(),
                "structure '{}' has an empty provenance",
                structure.name
            );
            assert!(
                !structure.numbers.is_empty(),
                "structure '{}' has no atoms",
                structure.name
            );
            assert_eq!(structure.numbers.len(), structure.positions_bohr.len());
            assert!(structure.weight.is_finite() && structure.weight >= 0.0);
        }
        for reaction in &dataset.reactions {
            assert!(
                !reaction.provenance.trim().is_empty(),
                "reaction '{}' has an empty provenance",
                reaction.name
            );
            assert!(!reaction.species.is_empty());
            for (name, _) in &reaction.species {
                assert!(
                    dataset.structure(name).is_some(),
                    "reaction '{}' references unresolved species '{name}'",
                    reaction.name
                );
            }
        }

        // Optional fields: 505 zero-force structures, 2150 explicit
        // reference-force structures (the user-mandated force volume,
        // forces.gfn2ds + forces2.gfn2ds), 8 dipole targets, 720
        // harmonic-frequency targets (16 legacy + frequencies_extra), and the
        // down-weighted organometallic subset.
        //
        // 505 = the 16 original equilibria plus the 489 flagged for the v0.6.1
        // model: 124 in w411_full, 74 in w417_extra and 291 in
        // frequencies_extra, all of them geometries the dataset already
        // describes as CCSD(T) equilibria. `docs/nn-xtb.md` has the
        // reasoning and the list of what was deliberately NOT flagged.
        assert_eq!(
            dataset.structures.iter().filter(|s| s.zero_force).count(),
            505
        );
        // The non-equilibrium force families. Every record carries 3N values
        // and none of them also claims zero_force -- the parser rejects that
        // combination, so reaching here proves the exclusion holds on the
        // shipped bytes as well.
        let with_forces: Vec<&DatasetStructure> = dataset
            .structures
            .iter()
            .filter(|s| s.forces_eh_bohr.is_some())
            .collect();
        assert_eq!(with_forces.len(), 2150);
        for structure in &with_forces {
            assert!(!structure.zero_force, "'{}' claims both", structure.name);
            assert_eq!(
                structure.forces_eh_bohr.as_ref().unwrap().len(),
                3 * structure.numbers.len(),
                "structure '{}' has a 3N mismatch",
                structure.name
            );
        }
        assert_eq!(
            dataset
                .structures
                .iter()
                .filter(|s| s.frequencies_cm.is_some())
                .count(),
            720
        );
        assert_eq!(
            dataset
                .structures
                .iter()
                .filter(|s| s.dipole_debye.is_some())
                .count(),
            8
        );
        // The down-weighted organometallic subset: 8 original + 30 from
        // organometallic2.gfn2ds (the remaining trainable MOR41 reactions).
        assert_eq!(
            dataset
                .reactions
                .iter()
                .filter(|r| (r.weight - 0.5).abs() < 1.0e-12)
                .count(),
            38
        );

        // Spot checks against the shipped bytes.
        let water = dataset
            .structure("w411_h2o")
            .expect("w411_h2o must be present");
        assert_eq!(water.numbers, vec![8_u8, 1, 1]);
        assert!(water.zero_force);
        assert_eq!(water.charge, 0);
        assert_eq!(water.uhf, 0);
        // A record without 'weight=' defaults to 1.0.
        let dimer = dataset
            .structure("s22_01_dimer")
            .expect("s22_01_dimer must be present");
        assert_eq!(dimer.numbers.len(), 8);
        assert!((dimer.weight - 1.0).abs() < 1.0e-12);
        // Free atoms carry an open-shell uhf.
        assert_eq!(dataset.structure("w411_atom_n").unwrap().uhf, 3);
        // Records contributed by the S66, full-W4-11 and conformer subsets.
        assert_eq!(
            dataset.structure("s66_01_dimer").unwrap().numbers.len(),
            6
        );
        assert_eq!(dataset.structure("w411_alh3").unwrap().numbers.len(), 4);
        assert_eq!(dataset.structure("sconf_G1").unwrap().numbers.len(), 24);
    }

    /// The harmonic-frequency references, as shipped: the 16 legacy
    /// CCSD(T)/cc-pVTZ-on-W4-11-geometry records (which also carry
    /// zero_force) plus the 704 CCCBDB same-level cohorts of
    /// frequencies_extra.gfn2ds (which deliberately do NOT set zero_force 窶・
    /// the force-structure count is pinned at the user-mandated 2150).
    #[test]
    fn corpus_frequency_targets() {
        if dataset_unavailable("corpus_frequency_targets") {
            return;
        }
        let dataset = load_corpus();
        let with_freq: Vec<&DatasetStructure> = dataset
            .structures
            .iter()
            .filter(|s| s.frequencies_cm.is_some())
            .collect();
        assert_eq!(with_freq.len(), 720);
        // 16 legacy equilibria plus the 291 CCSD(T)/cc-pVTZ geometries of
        // frequencies_extra; the 413 B3LYP/6-31G* ones are deliberately left
        // unflagged, so this number is also what pins that exclusion.
        let zero_force_freq = with_freq.iter().filter(|s| s.zero_force).count();
        assert_eq!(zero_force_freq, 307);
        for structure in &with_freq {
            let freqs = structure.frequencies_cm.as_ref().unwrap();
            let n = structure.numbers.len();
            assert!(
                freqs.len() == 3 * n - 6 || freqs.len() == 3 * n - 5,
                "structure '{}': {} frequencies for {n} atoms",
                structure.name,
                freqs.len()
            );
            assert!(freqs.windows(2).all(|w| w[0] <= w[1]));
            assert!(freqs.iter().all(|f| *f > 0.0));
        }
        // Bent triatomic: 3N-6 = 3 modes.
        assert_eq!(
            dataset.structure("w411_h2o").unwrap().frequencies_cm,
            Some(vec![1668.0, 3840.0, 3945.0])
        );
        // Linear triatomic: 3N-5 = 4 modes, the bend doubly degenerate.
        assert_eq!(
            dataset.structure("w411_co2").unwrap().frequencies_cm,
            Some(vec![661.0, 661.0, 1346.0, 2396.0])
        );
        // Diatomic: a single stretch.
        assert_eq!(
            dataset.structure("w411_n2").unwrap().frequencies_cm,
            Some(vec![2346.0])
        );
    }

    /// A linear molecule needs 3N-5 values; the loader must detect linearity
    /// from the coordinates alone.
    #[test]
    fn accepts_linear_molecule_frequencies() {
        let co2 = "\
$structure
name= t_co2
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
frequencies_cm= 661 661 1346 2396
C   0.0  0.0  0.0
O   1.1626  0.0  0.0
O  -1.1626  0.0  0.0
$end
";
        let dataset = Dataset::from_sources(&[("inline_linear", co2)])
            .expect("a linear triatomic takes 3N-5 = 4 frequencies");
        assert_eq!(
            dataset.structure("t_co2").unwrap().frequencies_cm,
            Some(vec![661.0, 661.0, 1346.0, 2396.0])
        );

        // The same molecule bent by 0.2 A out of the axis is no longer
        // linear and then needs 3N-6 = 3 values, so the 4-value record must
        // be rejected.
        let bent = co2.replace("O   1.1626  0.0  0.0", "O   1.1626  0.2  0.0");
        let message = Dataset::from_sources(&[("inline_bent", bent.as_str())])
            .expect_err("a bent triatomic must not accept 4 frequencies")
            .to_string();
        assert!(message.contains("exactly 3"), "{message}");
        assert!(message.contains("t_co2"), "{message}");
    }

    #[test]
    fn rejects_bad_frequency_count() {
        let source = "\
$structure
name= t_bad_freq_count
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
frequencies_cm= 1668 3840
O   0.0  0.0  0.0
H   0.757 0.586 0.0
H  -0.757 0.586 0.0
$end
";
        let message = Dataset::from_sources(&[("inline_freq_count", source)])
            .expect_err("water needs exactly 3 harmonic frequencies")
            .to_string();
        assert!(message.contains("frequencies_cm"), "{message}");
        assert!(message.contains("t_bad_freq_count"), "{message}");
        assert!(message.contains("inline_freq_count"), "{message}");
    }

    #[test]
    fn rejects_unsorted_or_nonpositive_frequencies() {
        let unsorted = "\
$structure
name= t_unsorted_freq
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
frequencies_cm= 3840 1668 3945
O   0.0  0.0  0.0
H   0.757 0.586 0.0
H  -0.757 0.586 0.0
$end
";
        let message = Dataset::from_sources(&[("inline_unsorted", unsorted)])
            .expect_err("frequencies must be ascending")
            .to_string();
        assert!(message.contains("ascending"), "{message}");
        assert!(message.contains("t_unsorted_freq"), "{message}");

        // An imaginary mode arrives as a negative number: this is not an
        // equilibrium structure and must not become a training target.
        let imaginary = unsorted
            .replace("t_unsorted_freq", "t_imaginary_freq")
            .replace("frequencies_cm= 3840 1668 3945", "frequencies_cm= -1200 1668 3945");
        let message = Dataset::from_sources(&[("inline_imaginary", imaginary.as_str())])
            .expect_err("a negative (imaginary) mode must be rejected")
            .to_string();
        assert!(message.contains("positive"), "{message}");
        assert!(message.contains("t_imaginary_freq"), "{message}");
    }

    /// `excitations_ev=` round trip: eV in the file, HARTREE in the field,
    /// several roots per record, and the shipped dataset carries none of them
    /// (so the pinned target counts of `corpus_dataset_loads` are unaffected).
    #[test]
    fn parses_excitation_references_in_ev() {
        let source = "\
$structure
name= t_excited
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
excitations_ev= 7.4 9.1 9.7
O   0.0  0.0  0.0
H   0.757 0.586 0.0
H  -0.757 0.586 0.0
$end
";
        let ds = Dataset::from_sources(&[("inline_excitations", source)])
            .expect("a three-root excitation record must parse");
        let refs = ds
            .structure("t_excited")
            .unwrap()
            .excitations_eh
            .as_ref()
            .expect("excitation references must be present");
        assert_eq!(refs.len(), 3);
        for (got, ev) in refs.iter().zip([7.4_f64, 9.1, 9.7]) {
            assert!(
                (got - ev / crate::system::HARTREE_TO_EV).abs() < 1.0e-15,
                "stored {got} is not {ev} eV in hartree"
            );
        }
        // The stored values really are ~0.27 Eh, not ~7.4: the conversion is
        // not a no-op and a future rename cannot quietly drop it.
        assert!(refs[0] > 0.25 && refs[0] < 0.30, "{}", refs[0]);

        // A record without the key keeps `None` - the shipped dataset's shape.
        let plain = source.replace("excitations_ev= 7.4 9.1 9.7\n", "");
        let ds = Dataset::from_sources(&[("inline_plain", plain.as_str())]).unwrap();
        assert_eq!(ds.structures[0].excitations_eh, None);
    }

    #[test]
    fn rejects_bad_excitation_references() {
        let good = "\
$structure
name= t_bad_excited
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
excitations_ev= 7.4 9.1
O   0.0  0.0  0.0
H   0.757 0.586 0.0
H  -0.757 0.586 0.0
$end
";
        // Descending: root k must be the k-th LOWEST root.
        let unsorted = good.replace("excitations_ev= 7.4 9.1", "excitations_ev= 9.1 7.4");
        let msg = Dataset::from_sources(&[("inline_unsorted_exc", unsorted.as_str())])
            .expect_err("descending excitation references must be rejected")
            .to_string();
        assert!(msg.contains("ascending"), "{msg}");
        assert!(msg.contains("t_bad_excited"), "{msg}");

        // Non-positive.
        let negative = good.replace("excitations_ev= 7.4 9.1", "excitations_ev= -1.0 9.1");
        let msg = Dataset::from_sources(&[("inline_negative_exc", negative.as_str())])
            .expect_err("a non-positive excitation energy must be rejected")
            .to_string();
        assert!(msg.contains("positive"), "{msg}");

        // Empty list.
        let empty = good.replace("excitations_ev= 7.4 9.1", "excitations_ev=");
        let msg = Dataset::from_sources(&[("inline_empty_exc", empty.as_str())])
            .expect_err("an empty excitation list must be rejected")
            .to_string();
        assert!(msg.contains("at least one"), "{msg}");
        assert!(msg.contains("inline_empty_exc"), "{msg}");

        // Open shell: out of the closed-shell TDA's domain, rejected at load
        // rather than skipped every epoch.
        let open = good.replace("uhf= 0", "uhf= 2");
        let msg = Dataset::from_sources(&[("inline_open_exc", open.as_str())])
            .expect_err("an open-shell excitation record must be rejected")
            .to_string();
        assert!(msg.contains("mutually exclusive"), "{msg}");
        assert!(msg.contains("closed-shell"), "{msg}");
    }

    /// The shipped dataset carries NO excitation references, so adding the
    /// optional field cannot have moved any of the pinned target counts.
    #[test]
    fn corpus_dataset_has_no_excitation_targets() {
        if dataset_unavailable("corpus_dataset_has_no_excitation_targets") {
            return;
        }
        let dataset = load_corpus();
        assert_eq!(
            dataset
                .structures
                .iter()
                .filter(|s| s.excitations_eh.is_some())
                .count(),
            0
        );
    }

    #[test]
    fn corpus_dataset_balances() {
        if dataset_unavailable("corpus_dataset_balances") {
            return;
        }
        load_corpus()
            .validate_balance()
            .expect("every reaction in the corpus must balance");
    }

    #[test]
    fn dipole_arities_both_present() {
        if dataset_unavailable("dipole_arities_both_present") {
            return;
        }
        let dataset = load_corpus();
        let mut magnitudes = 0_usize;
        let mut vectors = 0_usize;
        for structure in &dataset.structures {
            match structure.dipole_debye {
                Some(DipoleRef::Magnitude(_)) => magnitudes += 1,
                Some(DipoleRef::Vector(_)) => vectors += 1,
                None => {}
            }
        }
        println!("corpus dipole targets: {magnitudes} magnitude, {vectors} vector");
        assert_eq!(magnitudes, 8, "the shipped CCCBDB targets are magnitudes");
        // The shipped release deliberately publishes no dipole vectors (no
        // source gives the orientation in these Cartesian frames), so the
        // vector branch is pinned with a synthetic record instead.
        assert_eq!(vectors, 0);

        let vector_source = "\
$structure
name= t_vector_dipole
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
dipole_debye= 0.0 -1.5 2.0
O  0.0  0.0  0.0
$end
";
        let synthetic = Dataset::from_sources(&[("inline_vector", vector_source)])
            .expect("synthetic vector-dipole record must parse");
        let dipole = synthetic.structures[0]
            .dipole_debye
            .expect("dipole must be present");
        assert_eq!(dipole, DipoleRef::Vector([0.0, -1.5, 2.0]));
        assert!((dipole.magnitude() - 2.5).abs() < 1.0e-12);

        let magnitude = dataset
            .structure("w411_h2o")
            .unwrap()
            .dipole_debye
            .expect("water carries a dipole target");
        assert_eq!(magnitude, DipoleRef::Magnitude(1.857));
        assert!((magnitude.magnitude() - 1.857).abs() < 1.0e-12);
    }

    #[test]
    fn rejects_bad_dipole_arity() {
        let source = "\
$structure
name= t_bad_dipole
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= angstrom
dipole_debye= 1.0 2.0
O  0.0  0.0  0.0
$end
";
        let message = Dataset::from_sources(&[("inline_bad_dipole", source)])
            .expect_err("a two-component dipole must be rejected")
            .to_string();
        assert!(message.contains("dipole_debye"), "{message}");
        assert!(message.contains("t_bad_dipole"), "{message}");
        assert!(message.contains("inline_bad_dipole"), "{message}");
    }

    #[test]
    fn parses_reference_forces_and_rejects_bad_ones() {
        let good = "\
$structure
name= t_forces
provenance= synthetic
ref_method= test
charge= 0
uhf= 0
unit= angstrom
forces_eh_bohr= 0.01 -0.02 0.03 -0.01 0.02 -0.03
O  0.0  0.0  0.0
H  0.0  0.0  0.96
$end
";
        let ds = Dataset::from_sources(&[("inline_forces", good)]).expect("must parse");
        let f = ds.structures[0]
            .forces_eh_bohr
            .as_ref()
            .expect("forces must be present");
        assert_eq!(f.len(), 6);
        assert!((f[0] - 0.01).abs() < 1.0e-15 && (f[5] + 0.03).abs() < 1.0e-15);
        assert!(!ds.structures[0].zero_force);

        // Wrong count.
        let short = good.replace(
            "forces_eh_bohr= 0.01 -0.02 0.03 -0.01 0.02 -0.03",
            "forces_eh_bohr= 0.01 -0.02 0.03",
        );
        let msg = Dataset::from_sources(&[("inline_short", short.as_str())])
            .expect_err("a short force list must be rejected")
            .to_string();
        assert!(msg.contains("forces_eh_bohr") && msg.contains("6"), "{msg}");

        // Mutually exclusive with zero_force.
        let both = good.replace(
            "forces_eh_bohr=",
            "zero_force= true\nforces_eh_bohr=",
        );
        let msg = Dataset::from_sources(&[("inline_both", both.as_str())])
            .expect_err("zero_force + forces must be rejected")
            .to_string();
        assert!(msg.contains("mutually exclusive"), "{msg}");
    }

    #[test]
    fn rejects_missing_provenance() {
        let missing = "\
$structure
name= t_no_provenance
ref_method= none
charge= 0
uhf= 0
unit= angstrom
H  0.0  0.0  0.0
$end
";
        let message = Dataset::from_sources(&[("inline_missing", missing)])
            .expect_err("a record without provenance must be rejected")
            .to_string();
        assert!(message.contains("provenance"), "{message}");
        assert!(message.contains("t_no_provenance"), "{message}");
        assert!(message.contains("inline_missing"), "{message}");

        let empty = "\
$reaction
name= t_empty_provenance
provenance=
ref_method= none
species= t_h2:+1
energy_kcal= 1.0
$end
";
        let text = format!("{H2_STRUCTURE}\n{empty}");
        let message = Dataset::from_sources(&[("inline_empty", text.as_str())])
            .expect_err("an empty provenance must be rejected")
            .to_string();
        assert!(message.contains("provenance"), "{message}");
        assert!(message.contains("t_empty_provenance"), "{message}");
    }

    #[test]
    fn rejects_unknown_species() {
        let reaction = "\
$reaction
name= t_bad_reaction
provenance= inline test fixture
ref_method= none
species= t_h2:+1, t_nowhere:-1
energy_kcal= 12.5
$end
";
        let text = format!("{H2_STRUCTURE}\n{reaction}");
        let message = Dataset::from_sources(&[("inline_species", text.as_str())])
            .expect_err("an unresolvable species must be rejected")
            .to_string();
        assert!(message.contains("t_nowhere"), "{message}");
        assert!(message.contains("t_bad_reaction"), "{message}");
    }

    #[test]
    fn rejects_duplicate_names() {
        // Same name twice inside one source ...
        let text = format!("{H2_STRUCTURE}\n{H2_STRUCTURE}");
        let message = Dataset::from_sources(&[("inline_one_file", text.as_str())])
            .expect_err("a duplicate structure name must be rejected")
            .to_string();
        assert!(message.contains("t_h2"), "{message}");
        assert!(message.contains("duplicate"), "{message}");

        // ... and across two sources, because the namespace is global.
        let message = Dataset::from_sources(&[
            ("inline_file_a", H2_STRUCTURE),
            ("inline_file_b", H2_STRUCTURE),
        ])
        .expect_err("a duplicate structure name across files must be rejected")
        .to_string();
        assert!(message.contains("t_h2"), "{message}");
        assert!(message.contains("inline_file_a"), "{message}");
        assert!(message.contains("inline_file_b"), "{message}");
    }

    #[test]
    fn detects_unbalanced_reaction() {
        // H2 -> 1 H is deliberately short one hydrogen.
        let source = "\
$structure
name= t_atom_h
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 1
unit= angstrom
H  0.0  0.0  0.0
$end

$reaction
name= t_unbalanced
provenance= inline test fixture
ref_method= none
species= t_atom_h:+1, t_h2:-1
energy_kcal= 100.0
$end
";
        let text = format!("{H2_STRUCTURE}\n{source}");
        let dataset = Dataset::from_sources(&[("inline_balance", text.as_str())])
            .expect("the record itself is well formed");
        let message = dataset
            .validate_balance()
            .expect_err("an unbalanced reaction must be rejected")
            .to_string();
        assert!(message.contains("t_unbalanced"), "{message}");
        assert!(message.contains("does not balance"), "{message}");
        assert!(message.contains("Z=1"), "{message}");
    }

    #[test]
    fn unit_conversion() {
        let angstrom = "\
$structure
name= t_angstrom
provenance= inline test fixture
ref_method= none
charge= -1
uhf= 2
unit= angstrom
O   1.0  -2.0   0.5
$end
";
        let bohr = "\
$structure
name= t_bohr
provenance= inline test fixture
ref_method= none
charge= 0
uhf= 0
unit= bohr
O   1.0  -2.0   0.5
$end
";
        let dataset = Dataset::from_sources(&[("inline_units", angstrom), ("inline_bohr", bohr)])
            .expect("both unit spellings must parse");

        let converted = dataset.structure("t_angstrom").unwrap();
        let expected = [
            1.0 * ANGSTROM_TO_BOHR,
            -2.0 * ANGSTROM_TO_BOHR,
            0.5 * ANGSTROM_TO_BOHR,
        ];
        for (got, want) in converted.positions_bohr[0].iter().zip(&expected) {
            assert!((got - want).abs() < 1.0e-14, "{got} vs {want}");
        }
        assert_eq!(converted.charge, -1);
        assert_eq!(converted.uhf, 2);
        assert_eq!(converted.numbers, vec![8_u8]);
        assert!(!converted.zero_force);
        assert!((converted.weight - 1.0).abs() < 1.0e-12);

        // A bohr record is stored verbatim.
        let native = dataset.structure("t_bohr").unwrap();
        assert_eq!(native.positions_bohr[0], [1.0, -2.0, 0.5]);
    }

    /// Two directories plus one explicitly named file load into one dataset,
    /// in source order, without recursing and without touching the files the
    /// caller did not name.
    #[test]
    fn load_paths_mixes_directories_and_files() {
        let tree = TempTree::new("mixed");
        let dir_a = tree.dir("dir_a");
        tree.write("dir_a/first.gfn2ds", &h2_named("t_multi_a"));
        // Neither of these may be picked up: the extension filter and the
        // no-recursion rule are both load-bearing.
        tree.write("dir_a/notes.txt", "this is not a dataset file\n");
        tree.write("dir_a/nested/deep.gfn2ds", &h2_named("t_multi_nested"));
        let dir_b = tree.dir("dir_b");
        tree.write("dir_b/second.gfn2ds", &h2_named("t_multi_b"));
        // Only the named file of this directory is requested; its sibling
        // proves that naming a file does NOT pull in the whole directory.
        let loose = tree.write("loose/third.gfn2ds", &h2_named("t_multi_c"));
        tree.write("loose/ignored.gfn2ds", &h2_named("t_multi_ignored"));

        let dataset = Dataset::load_paths(&[dir_a.clone(), dir_b.clone(), loose.clone()])
            .expect("a mix of directories and files must load");
        let names: Vec<&str> = dataset.structures.iter().map(|s| s.name.as_str()).collect();
        // Source order, then sorted path inside a directory.
        assert_eq!(names, vec!["t_multi_a", "t_multi_b", "t_multi_c"]);
        assert!(dataset.reactions.is_empty());

        // The single-directory entry point still means exactly one directory.
        let only_a = Dataset::load_dir(&dir_a).expect("load_dir must still work");
        assert_eq!(only_a.structures.len(), 1);
        assert_eq!(only_a.structures[0].name, "t_multi_a");

        // Naming a file AND the directory holding it loads it once, rather
        // than colliding with itself.
        let overlapping = Dataset::load_paths(&[dir_b.clone(), dir_b.join("second.gfn2ds")])
            .expect("the same file named twice must not be a duplicate-name error");
        assert_eq!(overlapping.structures.len(), 1);

        // A directory with no dataset file, and a source that does not exist
        // at all, are both hard errors that name the offending path.
        let empty_dir = tree.dir("empty");
        let message = Dataset::load_paths(&[dir_a.clone(), empty_dir.clone()])
            .expect_err("an empty dataset directory must be rejected")
            .to_string();
        assert!(message.contains("no *.gfn2ds files"), "{message}");
        assert!(
            message.contains(&empty_dir.display().to_string()),
            "{message}"
        );
        let missing = tree.0.join("does_not_exist.gfn2ds");
        let message = Dataset::load_paths(std::slice::from_ref(&missing))
            .expect_err("a missing source must be rejected")
            .to_string();
        assert!(message.contains(&missing.display().to_string()), "{message}");

        let none: [PathBuf; 0] = [];
        let message = Dataset::load_paths(&none)
            .expect_err("an empty source list must be rejected")
            .to_string();
        assert!(message.contains("no NN-xTB dataset source"), "{message}");
    }

    /// The structure-name namespace is global across *sources*, not merely
    /// across the files of one directory: a `$reaction` resolves species that
    /// live in two other files, even when its own file is parsed first.
    #[test]
    fn load_paths_resolves_species_across_sources() {
        let tree = TempTree::new("crossfile");
        // The reaction is deliberately the FIRST source: resolution must
        // happen after every file has contributed its structures.
        let reactions = tree.write(
            "rxn/atomization.gfn2ds",
            &reaction_named("t_cross_rxn", "t_cross_atom_h:+2, t_cross_h2:-1"),
        );
        let atoms = tree.write("atoms/free.gfn2ds", &h_atom_named("t_cross_atom_h"));
        let molecules = tree.dir("molecules");
        tree.write("molecules/equilibrium.gfn2ds", &h2_named("t_cross_h2"));

        let dataset = Dataset::load_paths(&[reactions.clone(), atoms.clone(), molecules.clone()])
            .expect("species defined in sibling sources must resolve");
        assert_eq!(dataset.structures.len(), 2);
        assert_eq!(dataset.reactions.len(), 1);
        let reaction = &dataset.reactions[0];
        assert_eq!(reaction.name, "t_cross_rxn");
        for (name, _) in &reaction.species {
            assert!(
                dataset.structure(name).is_some(),
                "species '{name}' did not resolve across sources"
            );
        }
        // 2 H (atoms) - 2 H (H2) = 0, charge 0.
        dataset
            .validate_balance()
            .expect("the cross-source reaction must balance");

        // Drop the source that defines one of the species and the same
        // reaction is rejected, naming it.
        let message = Dataset::load_paths(&[reactions.clone(), molecules.clone()])
            .expect_err("an unresolvable species must be rejected")
            .to_string();
        assert!(message.contains("t_cross_atom_h"), "{message}");
        assert!(message.contains("t_cross_rxn"), "{message}");
    }

    /// One namespace means one chance at every name: the same structure name
    /// contributed by two different sources is a hard error naming both files.
    #[test]
    fn load_paths_rejects_duplicate_names_across_sources() {
        let tree = TempTree::new("dup");
        let dir_a = tree.dir("dup_a");
        let file_a = tree.write("dup_a/one.gfn2ds", &h2_named("t_dup_structure"));
        let dir_b = tree.dir("dup_b");
        let file_b = tree.write("dup_b/other.gfn2ds", &h2_named("t_dup_structure"));

        // Directory + directory ...
        let message = Dataset::load_paths(&[dir_a.clone(), dir_b.clone()])
            .expect_err("a duplicate structure name across sources must be rejected")
            .to_string();
        assert!(message.contains("duplicate"), "{message}");
        assert!(message.contains("t_dup_structure"), "{message}");
        assert!(message.contains(&file_a.display().to_string()), "{message}");
        assert!(message.contains(&file_b.display().to_string()), "{message}");

        // ... and directory + explicitly named file.
        let message = Dataset::load_paths(&[dir_a.clone(), file_b.clone()])
            .expect_err("a duplicate against an explicit file must be rejected too")
            .to_string();
        assert!(message.contains("t_dup_structure"), "{message}");

        // Reaction names share the same rule.
        let rxn = reaction_named("t_dup_reaction", "t_dup_structure:+1");
        let rxn_a = tree.write("rxn_a/r.gfn2ds", &rxn);
        let rxn_b = tree.write("rxn_b/r.gfn2ds", &rxn);
        let message = Dataset::load_paths(&[file_a.clone(), rxn_a.clone(), rxn_b.clone()])
            .expect_err("a duplicate reaction name across sources must be rejected")
            .to_string();
        assert!(message.contains("duplicate"), "{message}");
        assert!(message.contains("t_dup_reaction"), "{message}");
    }
}
