#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate `THIRD_PARTY_LICENSES_RUST.md`: the licence notices of every Rust
crate that is compiled into this project's binaries.

Why this exists
---------------
`_native.pyd` (the PyPI wheel), `gfn2_rs.exe`, `nn_train.exe` and `nn_eval.exe`
statically link every crate that `cargo tree -e normal` resolves. Those crates
are MIT and/or Apache-2.0 (plus a few special cases: `target-lexicon` is
`Apache-2.0 WITH LLVM-exception`, `unicode-ident` adds `Unicode-3.0`, and `faer`
ships `COPYING.*` notices for its Eigen/LAPACK/SuiteSparse-derived code). MIT
requires "the above copyright notice and this permission notice" to be included
"in all copies or substantial portions of the Software"; a linked binary is a
substantial portion. Until v0.6.1 none of those notices shipped anywhere.

This script reads the crate sources that cargo already has on disk (the
registry cache under `~/.cargo/registry/src`) and copies every
`LICENSE*` / `LICENCE*` / `COPYING*` / `NOTICE*` / `AUTHORS*` file **verbatim**
into one Markdown document, keyed by the SHA-256 of `Cargo.lock` so that
`tests/attribution.rs` can fail the build when the dependency set changes and
the document was not regenerated.

The output is deterministic (no timestamps): the same `Cargo.lock` and the same
registry contents produce the same bytes, so `--check` can compare.

Usage::

    python scripts/collect_rust_licenses.py            # regenerate in place
    python scripts/collect_rust_licenses.py --check    # exit 1 if stale

Requirements: `cargo` on PATH and the dependency sources present in the
registry cache (any prior `cargo build` puts them there).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

NOTICE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")
OUTPUT_NAME = "THIRD_PARTY_LICENSES_RUST.md"
DEFAULT_FEATURES = "python"


def lock_hash(root: pathlib.Path) -> str:
    """SHA-256 of Cargo.lock with CRLF normalised to LF (the release zip is LF,
    a Windows checkout may be CRLF; the bytes that matter are the same)."""
    data = (root / "Cargo.lock").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def cargo_metadata(root: pathlib.Path, features: str) -> dict:
    cmd = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--locked",
        "--manifest-path",
        str(root / "Cargo.toml"),
    ]
    if features:
        cmd += ["--features", features]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout)


def classify_linkage(meta: dict) -> dict[str, str]:
    """Map package id -> 'static' | 'compile-time only'.

    Walk the resolved graph from the root along NORMAL dependency edges. A
    proc-macro crate, a build-dependency, and everything reachable only through
    them, is compile-time only: it runs inside rustc and is not linked into the
    produced binaries. Everything else on a normal path is linked statically.
    """
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    linkage: dict[str, str] = {}

    def is_proc_macro(pid: str) -> bool:
        return any("proc-macro" in t.get("kind", []) for t in packages[pid]["targets"])

    # First pass: static reachability through normal, non-proc-macro edges.
    stack = [root]
    linkage[root] = "root"
    while stack:
        pid = stack.pop()
        for dep in nodes[pid]["deps"]:
            kinds = {k.get("kind") for k in dep["dep_kinds"]}
            if None not in kinds:
                continue  # dev/build only
            did = dep["pkg"]
            if did in linkage:
                continue
            if is_proc_macro(did):
                linkage[did] = "compile-time only"
                continue
            linkage[did] = "static"
            stack.append(did)
    # Second pass: everything else reachable through build edges or through
    # proc-macro crates is compile-time only.
    stack = [root]
    seen = {root}
    while stack:
        pid = stack.pop()
        for dep in nodes[pid]["deps"]:
            kinds = {k.get("kind") for k in dep["dep_kinds"]}
            if "dev" in kinds and kinds == {"dev"}:
                continue
            did = dep["pkg"]
            if did not in linkage:
                linkage[did] = "compile-time only"
            if did not in seen:
                seen.add(did)
                stack.append(did)
    return linkage


def notice_files(pkg_dir: pathlib.Path) -> list[pathlib.Path]:
    found = []
    for entry in sorted(pkg_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.name.upper().startswith(NOTICE_PREFIXES):
            found.append(entry)
    return found


def fence(text: str) -> str:
    """Fence `text` in a code block that cannot be closed by its own content."""
    longest = 3
    run = 0
    for ch in text:
        if ch == "`":
            run += 1
            longest = max(longest, run + 1)
        else:
            run = 0
    bar = "`" * longest
    if not text.endswith("\n"):
        text += "\n"
    return f"{bar}text\n{text}{bar}\n"


def render(meta: dict, root: pathlib.Path, features: str) -> str:
    linkage = classify_linkage(meta)
    packages = {p["id"]: p for p in meta["packages"]}
    crates = [packages[pid] for pid, kind in linkage.items() if kind != "root"]
    crates.sort(key=lambda p: (p["name"], p["version"]))
    root_pkg = packages[meta["resolve"]["root"]]

    lines: list[str] = []
    w = lines.append
    w("# Third-party Rust crate licences")
    w("")
    w("<!-- GENERATED FILE: do not edit by hand. Regenerate with")
    w("     python scripts/collect_rust_licenses.py -->")
    w(f"<!-- cargo-lock-sha256: {lock_hash(root)} -->")
    w("")
    w(
        f"This document collects, **verbatim**, the licence and notice files of every Rust "
        f"crate resolved by `cargo metadata --features {features or '(none)'}` for "
        f"`{root_pkg['name']} {root_pkg['version']}`. Crates marked **static** are compiled "
        f"into the released binaries (`_native` Python extension module, `gfn2_rs`, `nn_train`, "
        f"`nn_eval`); crates marked **compile-time only** run inside the Rust compiler "
        f"(procedural macros and build scripts) and contribute no code to the binaries, but are "
        f"listed for completeness."
    )
    w("")
    w(
        "These crates keep their own licences; they are **not** relicensed under this project's "
        "`GPL-3.0-or-later` grant. Where a crate is offered under a choice of licences "
        "(e.g. `MIT OR Apache-2.0`) this project uses it under the **MIT** terms, and where "
        "a crate is MIT-only the MIT notice below applies. The full licence texts referenced by "
        "SPDX identifier are in `LICENSES/`."
    )
    w("")
    w(
        f"Crates: {len(crates)}. `cargo metadata` resolves the dependency graph for **every** "
        f"target platform at once, so platform-conditional crates (e.g. `hermit-abi`, `sysctl`, "
        f"`byteorder`) are listed even though a binary built for one platform links only its own "
        f"subset; listing them is the conservative choice. Source of the texts: the cargo registry "
        f"cache on the machine that ran the script."
    )
    w("")
    w("| crate | version | licence (SPDX) | linkage | notice files |")
    w("| --- | --- | --- | --- | --- |")
    missing: list[str] = []
    bodies: list[str] = []
    for pkg in crates:
        pkg_dir = pathlib.Path(pkg["manifest_path"]).parent
        files = notice_files(pkg_dir) if pkg_dir.is_dir() else []
        kind = linkage[pkg["id"]]
        names = ", ".join(f.name for f in files) if files else "*(none in package)*"
        w(f"| `{pkg['name']}` | {pkg['version']} | `{pkg.get('license') or '?'}` | {kind} | {names} |")
        b: list[str] = []
        b.append(f"## {pkg['name']} {pkg['version']}")
        b.append("")
        b.append(f"* licence (SPDX): `{pkg.get('license') or '?'}`")
        if pkg.get("license_file"):
            b.append(f"* licence file declared in Cargo.toml: `{pkg['license_file']}`")
        if pkg.get("authors"):
            b.append(f"* authors: {', '.join(pkg['authors'])}")
        if pkg.get("repository"):
            b.append(f"* repository: <{pkg['repository']}>")
        b.append(f"* linkage: {kind}")
        b.append("")
        if not files:
            missing.append(f"`{pkg['name']} {pkg['version']}`")
            b.append(
                "No licence or notice file is included in the published crate package. The "
                f"declared licence `{pkg.get('license') or '?'}` applies; its text is in "
                "`LICENSES/`, and the copyright holders are the authors listed above."
            )
            b.append("")
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            b.append(f"### `{f.name}`")
            b.append("")
            b.append(fence(text))
        bodies.append("\n".join(b))
    w("")
    if missing:
        w(
            "Crates whose published package carries **no** licence file (their SPDX declaration "
            "and the texts in `LICENSES/` are the notice): " + ", ".join(missing) + "."
        )
        w("")
    lines.extend(bodies)
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="repository root (default: parent of scripts/)")
    ap.add_argument("--features", default=DEFAULT_FEATURES, help=f"cargo features (default: {DEFAULT_FEATURES})")
    ap.add_argument("-o", "--out", default=None, help=f"output path (default: <root>/{OUTPUT_NAME})")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if the existing file is stale")
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parent.parent
    if not (root / "Cargo.toml").exists():
        print(f"error: {root} has no Cargo.toml", file=sys.stderr)
        return 1
    out = pathlib.Path(args.out).resolve() if args.out else root / OUTPUT_NAME
    text = render(cargo_metadata(root, args.features), root, args.features)
    if args.check:
        current = out.read_text(encoding="utf-8").replace("\r\n", "\n") if out.exists() else ""
        if current != text:
            print(f"{out} is stale; regenerate with scripts/collect_rust_licenses.py", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
