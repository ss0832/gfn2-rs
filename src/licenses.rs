// SPDX-License-Identifier: GPL-3.0-or-later
//! Licence and attribution notices, embedded so that a bare copied binary can
//! reproduce them.
//!
//! Why this exists. The released binaries embed LGPL-3.0 parameter data (xtb,
//! tblite, dftd4), Apache-2.0 data (multicharge, mctc-lib) and statically link
//! dozens of MIT / Apache-2.0 Rust crates. Those licences require the licence
//! text and the copyright / attribution notices to accompany every copy or
//! substantial portion of the work (Apache-2.0 § 4(a)-(b), LGPL-3.0 § 4, MIT).
//! The wheel carries the documents in `dist-info/licenses/`, but an executable
//! or extension module copied out of its package carries nothing, so the same
//! documents are compiled in here and printed by `--licenses` on every CLI and
//! returned by `gfn2_rs.third_party_licenses()` in Python.
//!
//! The texts are the repository files themselves (`include_str!`), so they
//! cannot drift from what ships in the source archive; `tests/attribution.rs`
//! pins their contents and the `Cargo.lock` hash recorded in the generated
//! crate-notice file.

/// This project's own licence (GPL-3.0-or-later).
pub const LICENSE_TEXT: &str = include_str!("../LICENSE");
/// Verbatim upstream notices of the third-party data compiled into the binary.
pub const NOTICE_TEXT: &str = include_str!("../NOTICE");
/// Provenance record of every third-party artefact in the repository.
pub const THIRD_PARTY_NOTICES_TEXT: &str = include_str!("../THIRD_PARTY_NOTICES.md");
/// Generated per-crate licence notices of the statically linked Rust crates
/// (`scripts/collect_rust_licenses.py`).
pub const THIRD_PARTY_LICENSES_RUST_TEXT: &str = include_str!("../THIRD_PARTY_LICENSES_RUST.md");
/// Full licence texts referenced by SPDX identifier from the notices above.
pub const LICENSE_TEXTS: &[(&str, &str)] = &[
    ("GPL-3.0-or-later", include_str!("../LICENSES/GPL-3.0-or-later.txt")),
    ("LGPL-3.0-or-later", include_str!("../LICENSES/LGPL-3.0-or-later.txt")),
    ("Apache-2.0", include_str!("../LICENSES/Apache-2.0.txt")),
    ("LLVM-exception", include_str!("../LICENSES/LLVM-exception.txt")),
    ("MIT", include_str!("../LICENSES/MIT.txt")),
    ("BSD-3-Clause", include_str!("../LICENSES/BSD-3-Clause.txt")),
    ("MPL-2.0", include_str!("../LICENSES/MPL-2.0.txt")),
    ("Zlib", include_str!("../LICENSES/Zlib.txt")),
    ("Unicode-3.0", include_str!("../LICENSES/Unicode-3.0.txt")),
    ("CC-BY-4.0", include_str!("../LICENSES/CC-BY-4.0.txt")),
];

fn rule(title: &str) -> String {
    let bar = "=".repeat(78);
    format!("\n{bar}\n{title}\n{bar}\n\n")
}

/// Every notice document concatenated in reading order: this project's
/// licence, the verbatim upstream notices, the provenance record, the
/// per-crate notices, and finally the full licence texts. This is what
/// `--licenses` prints.
pub fn third_party_licenses() -> String {
    let mut out = String::with_capacity(
        LICENSE_TEXT.len()
            + NOTICE_TEXT.len()
            + THIRD_PARTY_NOTICES_TEXT.len()
            + THIRD_PARTY_LICENSES_RUST_TEXT.len()
            + LICENSE_TEXTS.iter().map(|(_, t)| t.len() + 128).sum::<usize>(),
    );
    out.push_str(&rule("gfn2-rs: LICENSE (this project, GPL-3.0-or-later)"));
    out.push_str(LICENSE_TEXT);
    out.push_str(&rule("NOTICE: third-party data compiled into this binary"));
    out.push_str(NOTICE_TEXT);
    out.push_str(&rule("THIRD_PARTY_NOTICES.md: provenance of every third-party artefact"));
    out.push_str(THIRD_PARTY_NOTICES_TEXT);
    out.push_str(&rule("THIRD_PARTY_LICENSES_RUST.md: statically linked Rust crates"));
    out.push_str(THIRD_PARTY_LICENSES_RUST_TEXT);
    for (id, text) in LICENSE_TEXTS {
        out.push_str(&rule(&format!("LICENSES/{id}.txt")));
        out.push_str(text);
    }
    out
}

/// Print [`third_party_licenses`] to stdout. Shared by the three CLIs'
/// `--licenses` flag; returns the exit code (0).
pub fn print_licenses() -> i32 {
    use std::io::Write;
    let text = third_party_licenses();
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    // A closed pipe (`| head`) is not an error worth a non-zero exit.
    let _ = lock.write_all(text.as_bytes());
    let _ = lock.flush();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenation_contains_every_document_once_in_order() {
        let text = third_party_licenses();
        // Match the SECTION BANNERS, not the bare titles: the documents cite
        // each other by name (`NOTICE` names `LICENSES/GPL-3.0-or-later.txt`,
        // for instance), so a bare-title search finds a citation rather than
        // the section it belongs to.
        let banners = [
            rule("gfn2-rs: LICENSE (this project, GPL-3.0-or-later)"),
            rule("NOTICE: third-party data compiled into this binary"),
            rule("THIRD_PARTY_NOTICES.md: provenance of every third-party artefact"),
            rule("THIRD_PARTY_LICENSES_RUST.md: statically linked Rust crates"),
            rule("LICENSES/GPL-3.0-or-later.txt"),
            rule("LICENSES/CC-BY-4.0.txt"),
        ];
        let positions: Vec<usize> = banners
            .iter()
            .map(|needle| {
                assert_eq!(
                    text.matches(needle.as_str()).count(),
                    1,
                    "banner {needle:?} does not appear exactly once"
                );
                text.find(needle.as_str()).expect("banner present")
            })
            .collect();
        assert!(positions.windows(2).all(|w| w[0] < w[1]), "documents out of order");
        // The verbatim upstream notices survive the concatenation.
        for needle in [
            "! This file is part of multicharge.",
            "! Copyright (C) 2019-2020 Sebastian Ehlert",
        ] {
            assert!(text.contains(needle), "missing upstream notice {needle:?}");
        }
        assert!(LICENSE_TEXTS.iter().all(|(_, t)| !t.trim().is_empty()));
    }
}
