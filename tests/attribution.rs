// SPDX-License-Identifier: GPL-3.0-or-later
//! Attribution and licence-bundling regression tests.
//!
//! Why this exists. The released binaries (`_native` wheel module, `gfn2_rs`,
//! `nn_train`, `nn_eval`) embed LGPL-3.0 data (xtb parameters, tblite spin
//! constants, dftd4 tables), Apache-2.0 data (multicharge, mctc-lib) and
//! statically link dozens of MIT / Apache-2.0 Rust crates. Until v0.6.1 the
//! wheel's `dist-info/licenses/` carried only this project's own GPL text, the
//! embedded-data modules paraphrased the upstream notices instead of retaining
//! them, and no crate notice shipped anywhere. Those are the obligations of
//! Apache-2.0 § 4(a)/(b), LGPL-3.0 § 4 and MIT ("include ... in all copies or
//! substantial portions"). Every check here pins one of the artefacts that
//! closes that gap, so it cannot silently rot: a new source file without an
//! SPDX header, an `include_str!` without a notice, a dependency bump without
//! regenerating `THIRD_PARTY_LICENSES_RUST.md`, or a `license-files` edit that
//! drops a document all fail here.
//!
//! These tests read the repository from `CARGO_MANIFEST_DIR`. Since v0.6.1 the
//! crate's `include` whitelist carries `tests/` and every file they read, so
//! they run from an unpacked published crate as well as from a checkout.

extern crate gfn2_rs_core as gfn2_rs;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// Recursively collect files under `dir` with one of `exts`, skipping build,
/// environment and cache directories.
fn walk(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let skip = ["target", ".venv", "__pycache__", ".pytest_cache", "results", "node_modules"];
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if !skip.contains(&name.as_str()) {
                walk(&path, exts, out);
            }
        } else if exts.iter().any(|e| name.ends_with(e)) {
            out.push(path);
        }
    }
}

fn first_lines(path: &Path, n: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    text.lines().take(n).collect::<Vec<_>>().join("\n")
}

#[test]
fn every_source_file_carries_an_spdx_header() {
    let mut files = Vec::new();
    for dir in ["src", "python", "scripts", "tests", "examples"] {
        walk(&root().join(dir), &[".rs", ".py"], &mut files);
    }
    assert!(files.len() > 100, "walked only {} source files; wrong root?", files.len());
    let missing: Vec<String> = files
        .iter()
        .filter(|p| !first_lines(p, 5).contains("SPDX-License-Identifier: GPL-3.0-or-later"))
        .map(|p| p.strip_prefix(root()).unwrap().display().to_string())
        .collect();
    assert!(
        missing.is_empty(),
        "source files without an SPDX header in their first 5 lines:\n{}",
        missing.join("\n")
    );
    // Markdown that documents third-party data carries the header as an HTML comment.
    for md in ["tests/ORACLE_NOTES.md"] {
        assert!(
            first_lines(&root().join(md), 3).contains("SPDX-License-Identifier: GPL-3.0-or-later"),
            "{md} lacks the SPDX comment"
        );
    }
}

/// Every file that is compiled into the binary through `include_str!` /
/// `include_bytes!` must be named in `THIRD_PARTY_NOTICES.md` and in
/// `NOTICE`, so its licence travels with the binary.
#[test]
fn every_embedded_file_is_listed_in_the_notices() {
    let mut sources = Vec::new();
    walk(&root().join("src"), &[".rs"], &mut sources);
    let mut embedded = BTreeSet::new();
    for path in &sources {
        let text = fs::read_to_string(path).unwrap();
        for needle in ["include_str!(\"", "include_bytes!(\""] {
            let mut rest = text.as_str();
            while let Some(i) = rest.find(needle) {
                rest = &rest[i + needle.len()..];
                let end = rest.find('"').expect("unterminated include path");
                let rel = rest[..end].trim_start_matches("../").to_string();
                // The licence documents are embedded too (see `--licenses`);
                // they are the notices themselves, not third-party data.
                let is_notice_doc = rel.starts_with("LICENSES/")
                    || matches!(
                        rel.as_str(),
                        "NOTICE" | "LICENSE" | "THIRD_PARTY_NOTICES.md" | "THIRD_PARTY_LICENSES_RUST.md"
                    );
                // A test that reads this project's OWN source to check itself
                // is not embedding third-party data. `src/cli/main_cli.rs`
                // includes its own text so the parser and the help string can
                // be compared mechanically; the path has no "../" prefix,
                // which is what distinguishes a sibling source file from the
                // repository-root data files above.
                let is_own_source = rel.ends_with(".rs") && !rel.contains('/');
                if !is_notice_doc && !is_own_source {
                    embedded.insert(rel);
                }
            }
        }
    }
    assert!(
        embedded.contains("data/param_gfn2-xtb.txt") && embedded.contains("data/param_spin_gfn2.txt"),
        "expected the two bundled parameter files to be include_str!-ed, found {embedded:?}"
    );
    let notices = read("THIRD_PARTY_NOTICES.md");
    let notice = read("NOTICE");
    for rel in &embedded {
        assert!(notices.contains(rel.as_str()), "{rel} is embedded but not named in THIRD_PARTY_NOTICES.md");
        assert!(notice.contains(rel.as_str()), "{rel} is embedded but not named in NOTICE");
    }
}

/// The verbatim upstream notice must be retained in the module that carries
/// the data (Apache-2.0 § 4(b); LGPL/GPL § 4 "keep intact all notices").
#[test]
fn embedded_data_modules_retain_the_upstream_notice_verbatim() {
    let cases = [
        ("src/params.rs", "! This file is part of xtb.", "! Copyright (C) 2019-2020 Sebastian Ehlert"),
        ("src/spin.rs", "! This file is part of tblite.", "! SPDX-Identifier: LGPL-3.0-or-later"),
        ("src/d4_reference.rs", "! This file is part of dftd4.", "! SPDX-Identifier: LGPL-3.0-or-later"),
        ("src/eeqbc_params.rs", "! This file is part of multicharge.", "! SPDX-Identifier: Apache-2.0"),
        ("src/eeqbc_mctc_data.rs", "! This file is part of mctc-lib.", "! Licensed under the Apache License, Version 2.0"),
        ("src/eeqbc.rs", "! This file is part of multicharge.", "! This file is part of mctc-lib."),
    ];
    let apache_body = "! Unless required by applicable law or agreed to in writing, software";
    let lgpl_body = "! You should have received a copy of the GNU Lesser General Public License";
    for (file, first, second) in cases {
        let text = read(file);
        assert!(text.contains(first), "{file} lacks the upstream notice line {first:?}");
        assert!(text.contains(second), "{file} lacks the upstream notice line {second:?}");
        assert!(
            text.contains(apache_body) || text.contains(lgpl_body),
            "{file} lacks the body of the upstream licence notice"
        );
    }
    let notice = read("NOTICE");
    for (_, first, _) in cases {
        assert!(notice.contains(first), "NOTICE lacks {first:?}");
    }
    for pin in [
        "2b5cd4829290775e575807daee21560f851ff7e1",
        "66175172f1e80b899fd67f79128ee27b2be8dafa",
        "6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf",
        "aa89d4bf5c0076fbf169b59eeb9e30185db0e5a5",
    ] {
        assert!(notice.contains(pin), "NOTICE lacks the pinned upstream commit {pin}");
    }
}

/// Every non-GPL licence named in the provenance table must have its full
/// text under `LICENSES/`, and the text must be the licence it claims to be.
#[test]
fn licenses_directory_carries_every_referenced_licence_text() {
    let expected: [(&str, &str); 10] = [
        ("GPL-3.0-or-later", "GNU GENERAL PUBLIC LICENSE"),
        ("LGPL-3.0-or-later", "GNU LESSER GENERAL PUBLIC LICENSE"),
        ("Apache-2.0", "Apache License"),
        ("MIT", "MIT License"),
        ("CC-BY-4.0", "Creative Commons Attribution 4.0 International"),
        ("MPL-2.0", "Mozilla Public License Version 2.0"),
        ("BSD-3-Clause", "Redistribution and use in source and binary forms"),
        ("Zlib", "zlib License"),
        ("Unicode-3.0", "UNICODE LICENSE V3"),
        ("LLVM-exception", "LLVM Exceptions to the Apache 2.0 License"),
    ];
    for (id, marker) in expected {
        let text = read(&format!("LICENSES/{id}.txt"));
        assert!(text.contains(marker), "LICENSES/{id}.txt does not look like {id}: missing {marker:?}");
    }
    // The GPL copy must be byte-identical (modulo line endings) to the root LICENSE.
    let a = read("LICENSE").replace("\r\n", "\n");
    let b = read("LICENSES/GPL-3.0-or-later.txt").replace("\r\n", "\n");
    assert_eq!(a, b, "LICENSES/GPL-3.0-or-later.txt drifted from LICENSE");
    // Every SPDX id used in the provenance table is covered.
    let table = read("THIRD_PARTY_NOTICES.md");
    for id in ["LGPL-3.0-or-later", "Apache-2.0", "MIT", "CC-BY-4.0"] {
        assert!(table.contains(id), "THIRD_PARTY_NOTICES.md no longer mentions {id}; update this test");
    }
}

/// PEP 639 `license-files` decides what lands in the wheel's
/// `dist-info/licenses/`; the binary module must carry all four documents
/// plus the licence texts.
#[test]
fn pyproject_ships_the_notice_documents_in_the_wheel() {
    let toml = read("pyproject.toml");
    let start = toml.find("license-files").expect("pyproject.toml has no license-files");
    let block = &toml[start..toml[start..].find(']').map(|i| start + i).unwrap()];
    for needed in [
        "\"LICENSE\"",
        "\"NOTICE\"",
        "\"THIRD_PARTY_NOTICES.md\"",
        "\"THIRD_PARTY_LICENSES_RUST.md\"",
        "\"LICENSES/*\"",
    ] {
        assert!(block.contains(needed), "pyproject.toml license-files lacks {needed}");
    }
    // And Cargo's package list must carry them into the sdist and the crate.
    // That list is a WHITELIST (`include`), so the check is that each document
    // is named rather than that it is absent from an exclude list: a whitelist
    // drops a file by omission, which is exactly the failure this guards.
    let cargo = read("Cargo.toml");
    let incl_start = cargo
        .find("include = [")
        .expect("Cargo.toml has no `include` list; an exclude list cannot guarantee these ship");
    let incl = &cargo[incl_start..cargo[incl_start..].find(']').map(|i| incl_start + i).unwrap()];
    for needed in [
        "\"/LICENSE\"",
        "\"/LICENSES/*.txt\"",
        "\"/NOTICE\"",
        "\"/THIRD_PARTY_NOTICES.md\"",
        "\"/THIRD_PARTY_LICENSES_RUST.md\"",
        "\"/README.md\"",
        "\"/docs/**/*.md\"",
    ] {
        assert!(incl.contains(needed), "Cargo.toml include list lacks {needed}");
    }
}

fn lock_sha256() -> String {
    // LF-normalised bytes: the release zip is LF and a Windows checkout may be
    // CRLF; `scripts/collect_rust_licenses.py` normalises the same way.
    sha256_hex(&read("Cargo.lock").replace("\r\n", "\n").into_bytes())
}

/// Tiny SHA-256 (FIPS 180-4, straight from the standard) so this test needs
/// no extra crate.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(v);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[test]
fn sha256_helper_matches_the_standard_test_vectors() {
    // FIPS 180-4 / NIST example vectors: the empty message, "abc", and the
    // two-block 56-byte message (exercises the padding boundary).
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

/// `THIRD_PARTY_LICENSES_RUST.md` is generated from `Cargo.lock`; a dependency
/// change without regeneration must fail loudly, and every locked crate must
/// have its own section.
#[test]
fn rust_crate_notices_match_the_lock_file() {
    let doc = read("THIRD_PARTY_LICENSES_RUST.md");
    let marker = "<!-- cargo-lock-sha256: ";
    let i = doc.find(marker).expect("generated file lacks the cargo-lock-sha256 marker");
    let recorded = &doc[i + marker.len()..i + marker.len() + 64];
    assert_eq!(
        recorded,
        lock_sha256(),
        "THIRD_PARTY_LICENSES_RUST.md was generated from a different Cargo.lock; \
         run `python scripts/collect_rust_licenses.py`"
    );
    let lock = read("Cargo.lock");
    let mut missing = Vec::new();
    let mut count = 0;
    let mut lines = lock.lines().peekable();
    while let Some(line) = lines.next() {
        if line.trim() != "[[package]]" {
            continue;
        }
        let name = lines.next().and_then(|l| l.strip_prefix("name = ")).map(|s| s.trim_matches('"').to_string());
        let version = lines.next().and_then(|l| l.strip_prefix("version = ")).map(|s| s.trim_matches('"').to_string());
        let (Some(name), Some(version)) = (name, version) else { continue };
        if name == "gfn2-rs" {
            continue;
        }
        count += 1;
        if !doc.contains(&format!("## {name} {version}")) {
            missing.push(format!("{name} {version}"));
        }
    }
    assert!(count > 50, "parsed only {count} packages from Cargo.lock");
    assert!(missing.is_empty(), "crates in Cargo.lock without a notice section: {missing:?}");
    // faer's bundled Eigen / LAPACK / SuiteSparse notices must be carried.
    for f in [
        "COPYING.EIGEN.MPL2",
        "COPYING.LAPACK.BSD",
        "COPYING.SUITE_SPARSE.AMD.BSD",
        "COPYING.SUITE_SPARSE.COLAMD.BSD",
    ] {
        assert!(doc.contains(&format!("### `{f}`")), "faer notice {f} missing");
    }
}

/// The notices are reachable from a bare copied binary: `--licenses` prints
/// them, and the library exposes the same text for the Python wrapper.
#[test]
fn licenses_flag_prints_every_notice_document() {
    let text = gfn2_rs::licenses::third_party_licenses();
    for needle in [
        "! This file is part of multicharge.",
        "! Copyright (C) 2019-2020 Sebastian Ehlert",
        "## faer 0.24.0",
        "## pyo3 0.23.5",
        "GNU LESSER GENERAL PUBLIC LICENSE",
        "Apache License",
        "MIT License",
    ] {
        assert!(text.contains(needle), "--licenses text lacks {needle:?}");
    }
    let args = vec!["--licenses".to_string()];
    assert_eq!(gfn2_rs::cli::main_cli::cli_main(&args), 0);
    assert_eq!(gfn2_rs::cli::nn_train_cli::cli_main(&args), 0);
    assert_eq!(gfn2_rs::cli::nn_eval_cli::cli_main(&args), 0);
}

/// The name `python/gfn2_rs/__init__.py` advertises as the bundled model.
/// Parsed rather than duplicated so this file cannot drift from the Python
/// constant that callers actually get from `gfn2_rs.BUNDLED_MODEL_NAME`.
fn bundled_model_name() -> String {
    let init = read("python/gfn2_rs/__init__.py");
    let line = init
        .lines()
        .find(|l| l.starts_with("BUNDLED_MODEL_NAME"))
        .expect("python/gfn2_rs/__init__.py no longer defines BUNDLED_MODEL_NAME");
    line.split('"')
        .nth(1)
        .expect("BUNDLED_MODEL_NAME is not a double-quoted literal")
        .to_string()
}

/// The trained model exists twice on purpose: `models/` is what the release
/// archive and a checkout use, and `python/gfn2_rs/models/` is what `maturin`
/// copies into the wheel so a `pip install` can answer
/// `gfn2_rs.bundled_model_path()`. Two copies is a synchronisation hazard, so
/// it is pinned: a release that refreshes one and forgets the other fails here
/// rather than shipping two different potential-energy surfaces under one
/// version number.
#[test]
fn the_bundled_wheel_model_is_byte_identical_to_the_release_copy() {
    let name = bundled_model_name();
    let package = root().join("python/gfn2_rs/models").join(&name);
    assert!(
        package.is_file(),
        "python/gfn2_rs/models/{name} is missing: BUNDLED_MODEL_NAME names a file the wheel \
         would not carry, so gfn2_rs.bundled_model_path() would raise for every pip user"
    );
    let release = root().join("models").join(&name);
    if !release.is_file() {
        // An unpacked crate: `Cargo.toml` ships `models/README.md` only, and
        // the package copy above is the one the sdist carries. Nothing to
        // compare against, and nothing wrong.
        return;
    }
    let from_package = fs::read(&package).expect("read the wheel-payload model");
    let from_release = fs::read(&release).expect("read the release-archive model");
    assert_eq!(
        sha256_hex(&from_package),
        sha256_hex(&from_release),
        "models/{name} and python/gfn2_rs/models/{name} differ; copy the intended one over the \
         other so every channel ships the same weights"
    );
}

/// `Cargo.toml` is a whitelist, so the wheel-payload model ships only if it is
/// named. Without it a `pip install --no-binary` builds a wheel with no model
/// in it, and the failure surfaces as a `FileNotFoundError` at the user's call
/// site rather than at release time.
#[test]
fn the_sdist_carries_the_wheel_payload_model() {
    let cargo = read("Cargo.toml");
    let start = cargo.find("include = [").expect("Cargo.toml has no `include` list");
    let incl = &cargo[start..cargo[start..].find(']').map(|i| start + i).unwrap()];
    assert!(
        incl.contains("\"/python/gfn2_rs/models/*.gfn2nn\""),
        "Cargo.toml include list lacks the wheel-payload model glob"
    );
    // And the wheel must not be trimmed back down by a maturin exclusion.
    let pyproject = read("pyproject.toml");
    let excl_start = pyproject.find("exclude = [").expect("pyproject.toml has no maturin exclude");
    let excl = &pyproject
        [excl_start..pyproject[excl_start..].find(']').map(|i| excl_start + i).unwrap()];
    assert!(
        !excl.contains("models"),
        "pyproject.toml excludes something under python/gfn2_rs/models/, so the wheel would \
         ship without the model that gfn2_rs.bundled_model_path() promises"
    );
}