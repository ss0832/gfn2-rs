// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** `.gfn2nn` model container: one self-describing file
//! holding the encoder hyperparameters, the head declarations (with their
//! frozen de-normalization scales) and every learnable tensor of an NN-xTB
//! model.
//!
//! Everything in this module is experimental: the layout below may change
//! between releases, and when it does the [`FORMAT_VERSION`] is bumped so old
//! readers reject new files instead of misreading them.
//!
//! # Design goals
//!
//! * **Bit-exact round trip.** Trained weights must survive save/load without
//!   a single mantissa bit changing; a re-loaded model has to reproduce the
//!   reported energies exactly. The binary form stores raw IEEE-754 little
//!   endian bytes, and the text form uses `{:.17e}` (18 significant decimal
//!   digits), which round-trips every finite `f64` including subnormals and
//!   negative zero. (The text form does *not* preserve NaN payloads — a NaN
//!   comes back as some NaN, not necessarily the same one. Weight files
//!   should never contain NaN in the first place.)
//! * **Self-description.** A file states the architecture it belongs to, so a
//!   loader can refuse a mismatched model instead of failing later with a
//!   shape error deep inside the encoder.
//! * **Forward compatibility of the header.** Unknown `key = value` lines are
//!   skipped and collected into [`ModelHeader::unknown_keys`] rather than
//!   being an error, so a trainer may record extra provenance that older
//!   builds simply ignore.
//! * **Corruption detection.** A truncated or bit-rotted file is a hard error,
//!   never a silently wrong model.
//!
//! # Binary layout (`write_model` / `read_model`)
//!
//! All integers little endian; all floats IEEE-754 binary64 little endian.
//!
//! ```text
//! offset  size      contents
//! 0       7         magic "GFN2NN\0"
//! 7       4         u32 format version (currently 1)
//! 11      8         u64 header text length in bytes, H
//! 19      H         UTF-8 header text: `key = value` lines, '\n' separated
//! 19+H    8         u64 tensor count, N
//!         ...       N tensor records, each:
//!                       2       u16 name length in bytes, L
//!                       L       UTF-8 tensor name
//!                       8       u64 rows
//!                       8       u64 cols
//!                       8*r*c   f64 values, row-major
//! end-8   8         u64 FNV-1a 64 checksum of every preceding byte
//! ```
//!
//! The checksum covers the magic, the version, the header and the whole
//! tensor table -- everything except the checksum field itself. It is
//! verified *before* anything is parsed, so a corrupted file reports
//! corruption rather than a confusing parse error.
//!
//! # Header keys
//!
//! Required: `arch`, the eight [`MaceConfig`] fields (`layers`, `l_max`,
//! `nu_max`, `channels`, `n_radial`, `r_cut`, `envelope_p`, `n_elements`),
//! `descriptor_dim`, `head_hidden`, `seed`, `optimizer`, `provenance`.
//! Repeated: `head = <name> <atomwise|global> <n_out> <denorm_scale>`, one per
//! head, order preserving. Blank lines and lines starting with `#` are
//! ignored; the value is everything after the *first* `=`, trimmed, so
//! free-text values may themselves contain `=`. Unknown keys land in
//! [`ModelHeader::unknown_keys`].
//!
//! The de-normalization scales are the per-head physical factors the trainer
//! freezes into the model (the RMS of the targeted parameter type over the
//! element baseline). They are carried here even though the overlay stage is
//! what multiplies by them, because a weight file without them is not a
//! complete model.
//!
//! # Text layout (`write_model_text` / `read_model_text`)
//!
//! The same header lines, then one block per tensor:
//!
//! ```text
//! tensor <name> <rows> <cols>
//! <cols values, whitespace separated>     x rows lines
//! ```
//!
//! Intended for small hand-written fixtures and for eyeballing diffs; it
//! carries no magic bytes and no checksum. Values are read with the standard
//! `f64` parser, so a fixture may write `1.5` where the writer would emit
//! `1.50000000000000000e0`.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::nn::heads::{HeadKind, HeadSpec, ShiftBound};
use crate::nn::mace::MaceConfig;
use crate::nn::paramset::ParamSet;
use std::path::Path;

/// Magic bytes at offset 0 of every binary `.gfn2nn` file.
pub const MAGIC: [u8; 7] = *b"GFN2NN\0";

/// Container format version written (and accepted) by this build.
pub const FORMAT_VERSION: u32 = 1;

/// Magic + version + header length + tensor count + checksum: the size of a
/// binary file with an empty header and no tensors.
const MIN_BINARY_LEN: usize = 7 + 4 + 8 + 8 + 8;

/// FNV-1a 64-bit offset basis and prime (Fowler-Noll-Vo, 1991).
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// **EXPERIMENTAL** FNV-1a 64-bit hash, the `.gfn2nn` integrity checksum.
///
/// Chosen because it is three lines of `u64` arithmetic with no dependency and
/// no lookup table, and because it detects every single-byte change: the
/// per-byte step (xor with a constant, multiply by an odd prime modulo 2^64)
/// is a bijection, so two streams differing in one byte cannot collide. It is
/// *not* a cryptographic hash and is not meant to detect deliberate tampering.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// **EXPERIMENTAL** everything a `.gfn2nn` file records besides the tensors
/// themselves.
#[derive(Clone, Debug)]
pub struct ModelHeader {
    /// Encoder identifier, e.g. `"mace"`. The loader does not interpret it;
    /// consumers check it with [`require_arch`].
    pub arch: String,
    /// Encoder hyperparameters.
    pub config: MaceConfig,
    /// Width of the invariant per-atom descriptor consumed by the heads.
    pub descriptor_dim: usize,
    /// Hidden width of every head MLP.
    pub head_hidden: usize,
    /// Head declarations paired with their frozen de-normalization scale.
    pub heads: Vec<(HeadSpec, f64)>,
    /// Training seed (see [`crate::nn::rng::RngStreams`]).
    pub seed: u64,
    /// Free-form optimizer description (algorithm, learning rate, schedule).
    pub optimizer: String,
    /// Free-form provenance string (dataset, commit, date, ...).
    pub provenance: String,
    /// Bounded map that closes every head, from the optional shift_bound
    /// key. Absent means [ShiftBound::Clamp], the paper's map and what every
    /// file written before the option carries — the weights of a model trained
    /// under one bound do not transfer to the other in the saturating regime,
    /// so this travels with the file rather than being a run-time flag.
    pub shift_bound: ShiftBound,
    /// Atomic numbers present in the TRAINING data, ascending.
    ///
    /// Empty when the file does not record them — every model written before
    /// v0.6.0, and any writer that leaves it unset. Consumers must read empty
    /// as UNKNOWN, never as "no elements": the difference is whether the
    /// out-of-domain element check can run at all, and treating a silent file
    /// as a pass would be exactly the false reassurance the check exists to
    /// remove.
    ///
    /// The key is optional on read, so this addition needs no
    /// [`FORMAT_VERSION`] bump: an older build skips it into
    /// [`ModelHeader::unknown_keys`].
    pub train_elements: Vec<u8>,
    /// Header keys this build did not recognize. Not an error -- they are
    /// skipped for forward compatibility and reported here so the caller can
    /// warn.
    pub unknown_keys: Vec<String>,
}

/// **EXPERIMENTAL** check that a loaded model was produced by the encoder the
/// caller implements.
///
/// [`read_model`] stays deliberately generic and loads any `arch`, so tooling
/// can inspect a foreign file; running one is what requires a match.
pub fn require_arch(header: &ModelHeader, expected: &str) -> Result<()> {
    if header.arch == expected {
        Ok(())
    } else {
        Err(Gfn2Error::InvalidInput(format!(
            "model architecture mismatch: file declares arch {:?}, this code implements {:?}",
            header.arch, expected
        )))
    }
}

// ---------------------------------------------------------------------------
// header text
// ---------------------------------------------------------------------------

fn kind_token(kind: HeadKind) -> &'static str {
    match kind {
        HeadKind::AtomWise => "atomwise",
        HeadKind::Global => "global",
    }
}

/// 18 significant decimal digits: enough to round-trip every finite `f64`.
fn fmt_f64(value: f64) -> String {
    format!("{value:.17e}")
}

/// Reject values that would break the one-value-per-line structure.
fn check_free_text(field: &str, value: &str) -> Result<()> {
    if value.contains('\n') || value.contains('\r') {
        return Err(Gfn2Error::InvalidInput(format!(
            "model header field {field} must not contain a line break"
        )));
    }
    Ok(())
}

/// Reject values that would break whitespace-separated parsing.
fn check_token(field: &str, value: &str) -> Result<()> {
    if value.is_empty() || value.chars().any(char::is_whitespace) {
        return Err(Gfn2Error::InvalidInput(format!(
            "model header field {field} must be a non-empty token without whitespace, got {value:?}"
        )));
    }
    Ok(())
}

/// Render the header as the UTF-8 `key = value` block shared by both forms.
fn header_text(header: &ModelHeader) -> Result<String> {
    header.config.validate()?;
    check_token("arch", &header.arch)?;
    check_free_text("optimizer", &header.optimizer)?;
    check_free_text("provenance", &header.provenance)?;
    let c = &header.config;
    let mut out = String::new();
    out.push_str(&format!("arch = {}\n", header.arch));
    out.push_str(&format!("layers = {}\n", c.layers));
    out.push_str(&format!("l_max = {}\n", c.l_max));
    out.push_str(&format!("nu_max = {}\n", c.nu_max));
    out.push_str(&format!("channels = {}\n", c.channels));
    out.push_str(&format!("n_radial = {}\n", c.n_radial));
    out.push_str(&format!("r_cut = {}\n", fmt_f64(c.r_cut)));
    out.push_str(&format!("envelope_p = {}\n", c.envelope_p));
    out.push_str(&format!("n_elements = {}\n", c.n_elements));
    out.push_str(&format!("descriptor_dim = {}\n", header.descriptor_dim));
    out.push_str(&format!("head_hidden = {}\n", header.head_hidden));
    out.push_str(&format!("seed = {}\n", header.seed));
    out.push_str(&format!("optimizer = {}\n", header.optimizer.trim()));
    out.push_str(&format!("provenance = {}\n", header.provenance.trim()));
    if header.shift_bound != ShiftBound::Clamp {
        out.push_str(&format!("shift_bound = {}\n", header.shift_bound.as_str()));
    }
    if !header.train_elements.is_empty() {
        let list: Vec<String> = header.train_elements.iter().map(|z| z.to_string()).collect();
        out.push_str(&format!("train_elements = {}\n", list.join(" ")));
    }
    for (spec, scale) in &header.heads {
        check_token("head name", &spec.name)?;
        if spec.n_out == 0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "head {:?} declares zero outputs",
                spec.name
            )));
        }
        if !scale.is_finite() {
            return Err(Gfn2Error::InvalidInput(format!(
                "head {:?} has a non-finite de-normalization scale {scale}",
                spec.name
            )));
        }
        out.push_str(&format!(
            "head = {} {} {} {}\n",
            spec.name,
            kind_token(spec.kind),
            spec.n_out,
            fmt_f64(*scale)
        ));
    }
    Ok(out)
}

fn parse_usize(what: &str, value: &str, line: usize) -> Result<usize> {
    value.parse::<usize>().map_err(|err| Gfn2Error::Parse {
        line,
        message: format!("{what}: {value:?} is not a non-negative integer ({err})"),
    })
}

fn parse_u64(what: &str, value: &str, line: usize) -> Result<u64> {
    value.parse::<u64>().map_err(|err| Gfn2Error::Parse {
        line,
        message: format!("{what}: {value:?} is not a non-negative integer ({err})"),
    })
}

fn parse_f64(what: &str, value: &str, line: usize) -> Result<f64> {
    value.parse::<f64>().map_err(|err| Gfn2Error::Parse {
        line,
        message: format!("{what}: {value:?} is not a floating-point number ({err})"),
    })
}

fn parse_kind(value: &str, line: usize) -> Result<HeadKind> {
    match value {
        "atomwise" => Ok(HeadKind::AtomWise),
        "global" => Ok(HeadKind::Global),
        other => Err(Gfn2Error::Parse {
            line,
            message: format!("unknown head kind {other:?} (expected `atomwise` or `global`)"),
        }),
    }
}

fn require_key<T>(value: Option<T>, key: &str) -> Result<T> {
    value.ok_or_else(|| {
        Gfn2Error::InvalidInput(format!("model header is missing required key `{key}`"))
    })
}

/// Parse the `key = value` block. `lines` carries 1-based line numbers so that
/// errors point into the original file in both container forms.
fn parse_header_lines(lines: &[(usize, &str)]) -> Result<ModelHeader> {
    let mut arch = None;
    let mut layers = None;
    let mut l_max = None;
    let mut nu_max = None;
    let mut channels = None;
    let mut n_radial = None;
    let mut r_cut = None;
    let mut envelope_p = None;
    let mut n_elements = None;
    let mut descriptor_dim = None;
    let mut head_hidden = None;
    let mut seed = None;
    let mut optimizer = None;
    let mut provenance = None;
    let mut heads: Vec<(HeadSpec, f64)> = Vec::new();
    let mut unknown_keys: Vec<String> = Vec::new();
    // OPTIONAL: absent means "this file does not say", not "no elements".
    let mut train_elements: Vec<u8> = Vec::new();
    // OPTIONAL: absent means the paper's clamp, which is what every file
    // written before the option used.
    let mut shift_bound = ShiftBound::Clamp;

    for &(no, raw) in lines {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let split = match line.find('=') {
            Some(pos) => pos,
            None => {
                return Err(Gfn2Error::Parse {
                    line: no,
                    message: format!("header line is not `key = value`: {line:?}"),
                })
            }
        };
        let key = line[..split].trim();
        let value = line[split + 1..].trim();
        match key {
            "arch" => arch = Some(value.to_string()),
            "layers" => layers = Some(parse_usize(key, value, no)?),
            "l_max" => l_max = Some(parse_usize(key, value, no)?),
            "nu_max" => nu_max = Some(parse_usize(key, value, no)?),
            "channels" => channels = Some(parse_usize(key, value, no)?),
            "n_radial" => n_radial = Some(parse_usize(key, value, no)?),
            "r_cut" => r_cut = Some(parse_f64(key, value, no)?),
            "envelope_p" => envelope_p = Some(parse_usize(key, value, no)?),
            "n_elements" => n_elements = Some(parse_usize(key, value, no)?),
            "descriptor_dim" => descriptor_dim = Some(parse_usize(key, value, no)?),
            "head_hidden" => head_hidden = Some(parse_usize(key, value, no)?),
            "seed" => seed = Some(parse_u64(key, value, no)?),
            "optimizer" => optimizer = Some(value.to_string()),
            "provenance" => provenance = Some(value.to_string()),
            "shift_bound" => {
                shift_bound = ShiftBound::parse(value).map_err(|e| Gfn2Error::Parse {
                    line: no,
                    message: e.to_string(),
                })?
            }
            "train_elements" => {
                let mut zs: Vec<u8> = Vec::new();
                for tok in value.split_whitespace() {
                    zs.push(tok.parse::<u8>().map_err(|_| Gfn2Error::Parse {
                        line: no,
                        message: format!("train_elements: {tok:?} is not an atomic number"),
                    })?);
                }
                zs.sort_unstable();
                zs.dedup();
                train_elements = zs;
            }
            "head" => {
                let fields: Vec<&str> = value.split_whitespace().collect();
                if fields.len() != 4 {
                    return Err(Gfn2Error::Parse {
                        line: no,
                        message: format!(
                            "head line needs 4 fields `<name> <atomwise|global> <n_out> <denorm_scale>`, found {}",
                            fields.len()
                        ),
                    });
                }
                let spec = HeadSpec {
                    name: fields[0].to_string(),
                    kind: parse_kind(fields[1], no)?,
                    n_out: parse_usize("head n_out", fields[2], no)?,
                };
                heads.push((spec, parse_f64("head denorm_scale", fields[3], no)?));
            }
            other => unknown_keys.push(other.to_string()),
        }
    }

    let config = MaceConfig {
        layers: require_key(layers, "layers")?,
        l_max: require_key(l_max, "l_max")?,
        nu_max: require_key(nu_max, "nu_max")?,
        channels: require_key(channels, "channels")?,
        n_radial: require_key(n_radial, "n_radial")?,
        r_cut: require_key(r_cut, "r_cut")?,
        envelope_p: require_key(envelope_p, "envelope_p")?,
        n_elements: require_key(n_elements, "n_elements")?,
    };
    Ok(ModelHeader {
        arch: require_key(arch, "arch")?,
        config,
        descriptor_dim: require_key(descriptor_dim, "descriptor_dim")?,
        head_hidden: require_key(head_hidden, "head_hidden")?,
        heads,
        seed: require_key(seed, "seed")?,
        optimizer: require_key(optimizer, "optimizer")?,
        provenance: require_key(provenance, "provenance")?,
        shift_bound,
        train_elements,
        unknown_keys,
    })
}

// ---------------------------------------------------------------------------
// binary form
// ---------------------------------------------------------------------------

/// **EXPERIMENTAL** write the binary `.gfn2nn` container.
///
/// The whole file is assembled in memory first so that the checksum can cover
/// the finished byte stream, and so a failed write cannot leave a half-written
/// model that still looks structurally plausible.
pub fn write_model(path: &Path, header: &ModelHeader, params: &ParamSet) -> Result<()> {
    let text = header_text(header)?;
    let text_bytes = text.as_bytes();
    let mut buf: Vec<u8> = Vec::with_capacity(MIN_BINARY_LEN + text_bytes.len() + 8 * params.n_scalars());
    buf.extend_from_slice(&MAGIC);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(text_bytes);
    buf.extend_from_slice(&(params.len() as u64).to_le_bytes());
    for (name, tensor) in params.iter() {
        let name_bytes = name.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() > usize::from(u16::MAX) {
            return Err(Gfn2Error::InvalidInput(format!(
                "tensor name {name:?} must be 1..={} bytes long",
                u16::MAX
            )));
        }
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(&(tensor.rows() as u64).to_le_bytes());
        buf.extend_from_slice(&(tensor.cols() as u64).to_le_bytes());
        for &value in tensor.as_slice() {
            buf.extend_from_slice(&value.to_le_bytes());
        }
    }
    buf.extend_from_slice(&fnv1a64(&buf).to_le_bytes());
    std::fs::write(path, &buf)?;
    Ok(())
}

/// **EXPERIMENTAL** read the binary `.gfn2nn` container.
///
/// The checksum is verified before any field is interpreted, so corruption is
/// always reported as corruption. An unknown `arch` is *not* an error here --
/// check it with [`require_arch`] once you know which encoder you want.
pub fn read_model(path: &Path) -> Result<(ModelHeader, ParamSet)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < MIN_BINARY_LEN {
        return Err(Gfn2Error::InvalidInput(format!(
            "{}: truncated model file, {} bytes is shorter than the {MIN_BINARY_LEN}-byte minimum container",
            path.display(),
            bytes.len()
        )));
    }
    let split = bytes.len() - 8;
    let body = &bytes[..split];
    let mut stored = [0u8; 8];
    stored.copy_from_slice(&bytes[split..]);
    let stored = u64::from_le_bytes(stored);
    let actual = fnv1a64(body);
    if actual != stored {
        return Err(Gfn2Error::InvalidInput(format!(
            "{}: checksum mismatch (file records {stored:#018x}, contents hash to {actual:#018x}) -- the model file is corrupted or truncated",
            path.display()
        )));
    }
    parse_binary(body).map_err(|err| match err {
        Gfn2Error::InvalidInput(message) => {
            Gfn2Error::InvalidInput(format!("{}: {message}", path.display()))
        }
        other => other,
    })
}

/// Bounds-checked cursor over the checksummed body.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(Gfn2Error::InvalidInput(format!(
                "truncated model file: need {n} bytes for {what} at offset {}, only {} remain",
                self.pos,
                self.remaining()
            )));
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u16(&mut self, what: &str) -> Result<u16> {
        let mut raw = [0u8; 2];
        raw.copy_from_slice(self.take(2, what)?);
        Ok(u16::from_le_bytes(raw))
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        let mut raw = [0u8; 4];
        raw.copy_from_slice(self.take(4, what)?);
        Ok(u32::from_le_bytes(raw))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(self.take(8, what)?);
        Ok(u64::from_le_bytes(raw))
    }
}

fn to_usize(value: u64, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Gfn2Error::InvalidInput(format!(
            "{what} = {value} does not fit this platform's address space"
        ))
    })
}

fn parse_binary(body: &[u8]) -> Result<(ModelHeader, ParamSet)> {
    let mut reader = Reader { buf: body, pos: 0 };
    let magic = reader.take(MAGIC.len(), "magic bytes")?;
    if magic != MAGIC {
        return Err(Gfn2Error::InvalidInput(format!(
            "not a .gfn2nn model file (magic bytes are {magic:02x?}, expected {MAGIC:02x?})"
        )));
    }
    let version = reader.u32("format version")?;
    if version != FORMAT_VERSION {
        return Err(Gfn2Error::InvalidInput(format!(
            "unsupported .gfn2nn format version {version}; this build reads version {FORMAT_VERSION}"
        )));
    }
    let text_len = to_usize(reader.u64("header length")?, "header length")?;
    let text_bytes = reader.take(text_len, "header text")?;
    let text = std::str::from_utf8(text_bytes)
        .map_err(|err| Gfn2Error::InvalidInput(format!("header text is not valid UTF-8: {err}")))?;
    let lines: Vec<(usize, &str)> = text.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    let header = parse_header_lines(&lines)?;

    let count = reader.u64("tensor count")?;
    let mut params = ParamSet::new();
    for index in 0..count {
        let name_len = usize::from(reader.u16("tensor name length")?);
        let name_bytes = reader.take(name_len, "tensor name")?;
        let name = std::str::from_utf8(name_bytes).map_err(|err| {
            Gfn2Error::InvalidInput(format!("tensor {index} name is not valid UTF-8: {err}"))
        })?;
        let rows = reader.u64("tensor rows")?;
        let cols = reader.u64("tensor cols")?;
        let n_values = rows.checked_mul(cols).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!(
                "tensor {name:?} declares an impossible shape {rows}x{cols}"
            ))
        })?;
        let n_bytes = n_values.checked_mul(8).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!(
                "tensor {name:?} declares an impossible shape {rows}x{cols}"
            ))
        })?;
        if n_bytes > reader.remaining() as u64 {
            return Err(Gfn2Error::InvalidInput(format!(
                "truncated model file: tensor {name:?} claims {rows}x{cols} ({n_bytes} bytes) but only {} remain",
                reader.remaining()
            )));
        }
        let rows = to_usize(rows, "tensor rows")?;
        let cols = to_usize(cols, "tensor cols")?;
        let n_values = to_usize(n_values, "tensor element count")?;
        let raw = reader.take(n_values * 8, "tensor values")?;
        let mut data = Vec::with_capacity(n_values);
        for chunk in raw.chunks_exact(8) {
            let mut value = [0u8; 8];
            value.copy_from_slice(chunk);
            data.push(f64::from_le_bytes(value));
        }
        let name = name.to_string();
        params.add(name, Matrix::from_vec(rows, cols, data)?)?;
    }
    if reader.remaining() != 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{} unexpected trailing bytes after the tensor table",
            reader.remaining()
        )));
    }
    Ok((header, params))
}

// ---------------------------------------------------------------------------
// text form
// ---------------------------------------------------------------------------

fn is_tensor_line(line: &str) -> bool {
    line.split_whitespace().next() == Some("tensor")
}

/// **EXPERIMENTAL** write the human-readable text form.
///
/// Same header, tensors as `tensor <name> <rows> <cols>` plus one line per
/// row. No magic bytes and no checksum: this form exists for tiny fixtures
/// that a human writes or reviews, not for shipping trained weights.
pub fn write_model_text(path: &Path, header: &ModelHeader, params: &ParamSet) -> Result<()> {
    let mut out = String::new();
    out.push_str(&format!(
        "# gfn2nn text form, format version {FORMAT_VERSION} (no checksum)\n"
    ));
    out.push_str(&header_text(header)?);
    for (name, tensor) in params.iter() {
        check_token("tensor name", name)?;
        let (rows, cols) = (tensor.rows(), tensor.cols());
        out.push_str(&format!("tensor {name} {rows} {cols}\n"));
        if cols == 0 {
            continue;
        }
        let values = tensor.as_slice();
        for r in 0..rows {
            let mut line = String::new();
            for c in 0..cols {
                if c > 0 {
                    line.push(' ');
                }
                line.push_str(&fmt_f64(values[r * cols + c]));
            }
            line.push('\n');
            out.push_str(&line);
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// **EXPERIMENTAL** read the human-readable text form.
///
/// Line breaks are `\n` or `\r\n`; blank lines and `#` comments are ignored
/// everywhere except inside a tensor body, where exactly `rows` lines of
/// `cols` values must follow the declaration.
pub fn read_model_text(path: &Path) -> Result<(ModelHeader, ParamSet)> {
    let text = std::fs::read_to_string(path)?;
    let lines: Vec<(usize, &str)> = text.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    let split = lines
        .iter()
        .position(|(_, line)| is_tensor_line(line))
        .unwrap_or(lines.len());
    let header = parse_header_lines(&lines[..split])?;

    let mut params = ParamSet::new();
    let mut i = split;
    while i < lines.len() {
        let (no, raw) = lines[i];
        let line = raw.trim();
        i += 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 || fields[0] != "tensor" {
            return Err(Gfn2Error::Parse {
                line: no,
                message: format!("expected `tensor <name> <rows> <cols>`, found {line:?}"),
            });
        }
        let name = fields[1];
        let rows = parse_usize("tensor rows", fields[2], no)?;
        let cols = parse_usize("tensor cols", fields[3], no)?;
        let n_values = rows.checked_mul(cols).ok_or_else(|| Gfn2Error::Parse {
            line: no,
            message: format!("tensor {name:?} declares an impossible shape {rows}x{cols}"),
        })?;
        let mut data: Vec<f64> = Vec::new();
        if cols > 0 {
            for r in 0..rows {
                if i >= lines.len() {
                    return Err(Gfn2Error::Parse {
                        line: no,
                        message: format!(
                            "tensor {name:?}: expected {rows} data rows, file ends after {r}"
                        ),
                    });
                }
                let (data_no, data_raw) = lines[i];
                i += 1;
                let values: Vec<&str> = data_raw.split_whitespace().collect();
                if values.len() != cols {
                    return Err(Gfn2Error::Parse {
                        line: data_no,
                        message: format!(
                            "tensor {name:?} row {r}: expected {cols} values, found {}",
                            values.len()
                        ),
                    });
                }
                for value in values {
                    data.push(parse_f64("tensor value", value, data_no)?);
                }
            }
        }
        debug_assert_eq!(data.len(), n_values);
        params.add(name.to_string(), Matrix::from_vec(rows, cols, data)?)?;
    }
    Ok((header, params))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rng::Pcg32;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temporary path that deletes itself, so concurrent runs of the
    /// suite (and failed assertions) never leave litter behind.
    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let name = format!("gfn2nn_{tag}_{}_{nanos}_{n}.tmp", std::process::id());
            Self(std::env::temp_dir().join(name))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Values chosen to break a naive round trip: negative zero, subnormals
    /// down to the smallest representable f64, the extremes of the range, and
    /// irrational-looking bit patterns from the training RNG.
    fn awkward_values() -> Vec<f64> {
        vec![
            -0.0,
            0.0,
            1.0e-310,
            -1.0e-310,
            f64::MIN_POSITIVE,
            5.0e-324,
            -5.0e-324,
            f64::MAX,
            f64::MIN,
            1.0 / 3.0,
            -std::f64::consts::PI,
            2.220_446_049_250_313e-16,
        ]
    }

    fn sample_params() -> ParamSet {
        let mut rng = Pcg32::new(2026, 7);
        let mut params = ParamSet::new();
        params
            .add(
                "embed",
                Matrix::from_vec(3, 4, (0..12).map(|_| rng.normal()).collect()).unwrap(),
            )
            .unwrap();
        params
            .add(
                "t0.update.U0",
                Matrix::from_vec(2, 6, awkward_values()).unwrap(),
            )
            .unwrap();
        params
            .add(
                "head.gam.w3",
                Matrix::from_vec(4, 3, (0..12).map(|_| rng.normal() * 1.0e-7).collect()).unwrap(),
            )
            .unwrap();
        params
            .add("head.gam.b3", Matrix::from_vec(1, 1, vec![rng.normal()]).unwrap())
            .unwrap();
        params
    }

    fn sample_header() -> ModelHeader {
        let mut config = MaceConfig::tiny();
        // Not a short decimal: exercises the %.17e round trip in the header.
        config.r_cut = 9.448_630_622_825_437;
        ModelHeader {
            arch: "mace".to_string(),
            config,
            shift_bound: ShiftBound::Clamp,
            descriptor_dim: 6,
            head_hidden: 8,
            heads: vec![
                (
                    HeadSpec {
                        name: "gam".to_string(),
                        kind: HeadKind::AtomWise,
                        n_out: 1,
                    },
                    0.123_456_789_012_345_67,
                ),
                (
                    HeadSpec {
                        name: "kss".to_string(),
                        kind: HeadKind::Global,
                        n_out: 3,
                    },
                    7.0 / 3.0,
                ),
            ],
            seed: 0xdead_beef_0123_4567,
            optimizer: "adamw(lr=1e-3, wd=1e-2)".to_string(),
            provenance: "unit test fixture 2026-08".to_string(),
            train_elements: Vec::new(),
            unknown_keys: Vec::new(),
        }
    }

    fn assert_params_bit_equal(want: &ParamSet, got: &ParamSet) {
        assert_eq!(want.len(), got.len(), "tensor count");
        for ((wn, wm), (gn, gm)) in want.iter().zip(got.iter()) {
            assert_eq!(wn, gn, "tensor order/name");
            assert_eq!((wm.rows(), wm.cols()), (gm.rows(), gm.cols()), "{wn} shape");
            for (i, (&a, &b)) in wm.as_slice().iter().zip(gm.as_slice()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{wn}[{i}]: {a:.17e} ({:#018x}) came back as {b:.17e} ({:#018x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }

    fn assert_header_equal(want: &ModelHeader, got: &ModelHeader) {
        assert_eq!(want.arch, got.arch);
        assert_eq!(want.config.layers, got.config.layers);
        assert_eq!(want.config.l_max, got.config.l_max);
        assert_eq!(want.config.nu_max, got.config.nu_max);
        assert_eq!(want.config.channels, got.config.channels);
        assert_eq!(want.config.n_radial, got.config.n_radial);
        assert_eq!(
            want.config.r_cut.to_bits(),
            got.config.r_cut.to_bits(),
            "r_cut not bit-exact: {:.17e} vs {:.17e}",
            want.config.r_cut,
            got.config.r_cut
        );
        assert_eq!(want.config.envelope_p, got.config.envelope_p);
        assert_eq!(want.config.n_elements, got.config.n_elements);
        assert_eq!(want.descriptor_dim, got.descriptor_dim);
        assert_eq!(want.head_hidden, got.head_hidden);
        assert_eq!(want.seed, got.seed);
        assert_eq!(want.optimizer, got.optimizer);
        assert_eq!(want.provenance, got.provenance);
        assert_eq!(want.heads.len(), got.heads.len(), "head count");
        for ((ws, wk), (gs, gk)) in want.heads.iter().zip(got.heads.iter()) {
            assert_eq!(ws.name, gs.name);
            assert_eq!(ws.kind, gs.kind);
            assert_eq!(ws.n_out, gs.n_out);
            assert_eq!(
                wk.to_bits(),
                gk.to_bits(),
                "head {} denorm scale not bit-exact: {wk:.17e} vs {gk:.17e}",
                ws.name
            );
        }
    }

    /// The head bound travels with the model, and its ABSENCE means the
    /// paper's clamp.
    ///
    /// Both halves matter. A model trained under `tanh` evaluated under
    /// `clamp` (or the reverse) is a different function wherever a head
    /// approaches the bound, and nothing else in the file would reveal the
    /// swap — the weights have the same names and shapes either way. And
    /// every model written before this key exists must keep reading as
    /// `clamp`, or the option would silently reinterpret them.
    #[test]
    fn the_head_bound_travels_with_the_model_and_defaults_to_clamp() {
        let file = TempFile::new("shift_bound");
        let mut header = sample_header();
        header.shift_bound = ShiftBound::Tanh;
        let params = sample_params();
        write_model(file.path(), &header, &params).unwrap();
        let (got, _) = read_model(file.path()).unwrap();
        assert_eq!(got.shift_bound, ShiftBound::Tanh);
        assert!(got.unknown_keys.is_empty(), "{:?}", got.unknown_keys);

        // The clamp is the default AND is written implicitly: a clamp model's
        // header text carries no `shift_bound` line at all, so files written
        // before the option are byte-identical to files written after it.
        let clamp = TempFile::new("shift_bound_clamp");
        let header = sample_header();
        assert_eq!(header.shift_bound, ShiftBound::Clamp);
        write_model(clamp.path(), &header, &params).unwrap();
        let text = header_text(&header).unwrap();
        assert!(
            !text.contains("shift_bound"),
            "a clamp model must not gain a header line: {text}"
        );
        let (got, _) = read_model(clamp.path()).unwrap();
        assert_eq!(got.shift_bound, ShiftBound::Clamp);

        // An unparseable value is an error, not a silent fallback to clamp:
        // the one thing worse than the wrong bound is the wrong bound applied
        // quietly.
        assert!(ShiftBound::parse("Tanh").is_err());
        assert!(ShiftBound::parse("").is_err());
    }

    #[test]
    fn binary_roundtrip_bit_exact() {
        let file = TempFile::new("binary_roundtrip");
        let header = sample_header();
        let params = sample_params();
        write_model(file.path(), &header, &params).unwrap();

        let raw = std::fs::read(file.path()).unwrap();
        assert_eq!(&raw[..7], &MAGIC, "magic bytes");
        assert_eq!(
            u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
            FORMAT_VERSION
        );

        let (got_header, got_params) = read_model(file.path()).unwrap();
        assert_header_equal(&header, &got_header);
        assert!(
            got_header.unknown_keys.is_empty(),
            "unexpected unknown keys: {:?}",
            got_header.unknown_keys
        );
        assert_params_bit_equal(&params, &got_params);
        require_arch(&got_header, "mace").unwrap();
    }

    #[test]
    fn text_roundtrip_bit_exact() {
        let file = TempFile::new("text_roundtrip");
        let header = sample_header();
        let params = sample_params();
        write_model_text(file.path(), &header, &params).unwrap();
        let (got_header, got_params) = read_model_text(file.path()).unwrap();
        assert_header_equal(&header, &got_header);
        assert!(got_header.unknown_keys.is_empty());
        assert_params_bit_equal(&params, &got_params);
    }

    #[test]
    fn checksum_detects_corruption() {
        let file = TempFile::new("corruption");
        write_model(file.path(), &sample_header(), &sample_params()).unwrap();
        let mut raw = std::fs::read(file.path()).unwrap();
        let middle = raw.len() / 2;
        raw[middle] ^= 0xff;
        std::fs::write(file.path(), &raw).unwrap();

        let err = read_model(file.path()).expect_err("corrupted file must not load");
        let message = err.to_string();
        assert!(
            message.contains("checksum") && message.contains("corrupted"),
            "error should name the checksum: {message}"
        );
    }

    #[test]
    fn unknown_header_keys_are_skipped() {
        let file = TempFile::new("unknown_keys");
        // Hand-written fixture: proves the text form is human-writable, that
        // values need not be in %.17e form, that a value may contain '=', and
        // that a key from a future release is skipped rather than fatal.
        let fixture = "\
# hand-written fixture
arch = mace
layers = 2
l_max = 2
nu_max = 3
channels = 6
n_radial = 4
r_cut = 8.0
envelope_p = 6
n_elements = 86
descriptor_dim = 6
head_hidden = 8
seed = 4242
optimizer = adam(lr=1e-3)
provenance = handwritten
future_field = 42
head = gam atomwise 1 0.25
tensor head.gam.b3 1 2
1.5 -2.5
";
        std::fs::write(file.path(), fixture).unwrap();
        let (header, params) = read_model_text(file.path()).unwrap();
        assert_eq!(header.unknown_keys, vec!["future_field".to_string()]);
        assert_eq!(header.arch, "mace");
        assert_eq!(header.seed, 4242);
        assert_eq!(header.optimizer, "adam(lr=1e-3)");
        assert_eq!(header.config.r_cut, 8.0);
        assert_eq!(header.heads.len(), 1);
        assert_eq!(header.heads[0].0.kind, HeadKind::AtomWise);
        assert_eq!(header.heads[0].1, 0.25);
        assert_eq!(params.len(), 1);
        assert_eq!(params.get("head.gam.b3").unwrap().as_slice(), &[1.5, -2.5]);
    }

    #[test]
    fn truncated_file_fails_cleanly() {
        let file = TempFile::new("truncated");
        write_model(file.path(), &sample_header(), &sample_params()).unwrap();
        let raw = std::fs::read(file.path()).unwrap();

        // Cut inside the tensor table.
        std::fs::write(file.path(), &raw[..raw.len() * 2 / 3]).unwrap();
        let err = read_model(file.path()).expect_err("truncated file must not load");
        assert!(!err.to_string().is_empty());

        // Cut shorter than the magic bytes.
        std::fs::write(file.path(), &raw[..3]).unwrap();
        let err = read_model(file.path()).expect_err("stub file must not load");
        assert!(
            err.to_string().contains("truncated"),
            "unexpected error: {err}"
        );

        // Empty file.
        std::fs::write(file.path(), b"").unwrap();
        read_model(file.path()).expect_err("empty file must not load");
    }

    #[test]
    fn require_arch_mismatch() {
        let header = sample_header();
        assert_eq!(header.arch, "mace");
        let err = require_arch(&header, "other").expect_err("arch mismatch must be an error");
        let message = err.to_string();
        assert!(
            message.contains("mace") && message.contains("other"),
            "error should name both architectures: {message}"
        );
        require_arch(&header, "mace").unwrap();
    }
}
