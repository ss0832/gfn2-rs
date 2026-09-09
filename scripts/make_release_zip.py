#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a source release zip of this repository.

Why a script and not a one-liner: the exclusion list is the interesting part,
and it has to be reviewable and repeatable. A zip built by hand once will
silently pick up a 10 MB compiled `.pyd`, a stray scratch `.xyz`, or somebody's
`__pycache__` the next time.

What is EXCLUDED, and why:

* ``target/``, ``.venv/``, ``results/`` — build and environment output.
* ``__pycache__/``, ``.pytest_cache/``, ``*.pyc``, ``*.pdb`` — caches and debug
  symbols.
* ``*.pyd``, ``*.so``, ``*.dll`` — COMPILED extension modules. `python/gfn2_rs/`
  holds a locally built `_native.cp314-win_amd64.pyd`; shipping it would pin the
  archive to one Python ABI and one OS while looking like source.
* ``nnxtb_model.gfn2nn`` at the repository ROOT — the `nn_train --out` default,
  i.e. whatever was trained last. Models that are meant to ship live in
  ``models/`` and are documented there.
* scratch geometry left by manual runs (``scratch_*.xyz``) and every optimizer
  output (``*.traj.xyz``, ``*_opt.xyz``, ``*_opt.trace.tsv``). `--optimize`
  derives those names from the input file's stem, so any run leaves a set
  behind; they are matched by pattern rather than by name so a run on a new
  structure cannot slip past.
* the NN-xTB training records. **Since v0.6.1 the source archive does not carry
  them either**, matching what `Cargo.toml` and `pyproject.toml` already
  excluded from the crates.io and PyPI packages. They are read from disk at run
  time and never compiled in, so nothing in the shipped code needs them:
  `--dataset` is required and names data the caller supplies, and
  `docs/nn-xtb.md` carries the `.gfn2ds` format.
  The two parameter files under ``data/`` that ARE compiled in
  (``param_gfn2-xtb.txt``, ``param_spin_gfn2.txt``) stay.

Everything else is included.

Usage::

    python scripts/make_release_zip.py -o ../gfn2-rs-0.6.1.zip
    python scripts/make_release_zip.py --lf -o ../gfn2-rs-0.6.1.zip

``--lf`` rewrites text files with LF line endings and no byte-order mark as they
go into the archive, without touching the working tree. A Windows checkout picks
up CRLF (and, occasionally, a stray BOM) from editors; the archive is read on
every platform, and `cargo`/`maturin` hash the bytes.
"""

from __future__ import annotations

import argparse
import codecs
import fnmatch
import pathlib
import sys
import time
import zipfile

EXCLUDE_DIRS = {"target", ".venv", "results", "__pycache__", ".pytest_cache", ".git"}
EXCLUDE_GLOBS = (
    "*.pyd",
    "*.so",
    "*.dll",
    "*.pyc",
    "*.pdb",
    "scratch_*.xyz",
    # Optimizer output. `gfn2_rs --optimize` derives its default paths from the
    # input file's stem, so every run leaves `<stem>_opt.xyz`,
    # `<stem>_opt.traj.xyz` and `<stem>_opt.trace.tsv` in the working
    # directory. Matched by pattern rather than by name: the next run on a
    # different structure would otherwise slip past a hand-maintained list.
    "*.traj.xyz",
    "*_opt.xyz",
    "*_opt.trace.tsv",
)
EXCLUDE_ROOT_FILES = {"nnxtb_model.gfn2nn"}

# NOTE: `python/gfn2_rs/models/*.gfn2nn` is a byte-identical copy of the model
# in `models/`, and it is NOT de-duplicated out of this archive even though
# ~7 MB of the same bytes ships twice. An earlier version of this script did
# drop it, on the reasoning that the archive has a root directory so its readers
# use `models/`. That reasoning was wrong, and the failure was silent: the
# wheel's payload comes from the `python-source` tree, so an archive without
# that copy builds a wheel with NO model in it, and `bundled_model_path()`
# raises for everyone who installs from it. `Cargo.toml`'s include whitelist
# names the same path, so `cargo package` from such an archive produced an sdist
# missing a file its own manifest asked for.
#
# The invariant to keep: the archive is a SUPERSET of every other channel, so
# every artefact can be rebuilt from it. Do not add a rule that drops a file
# another packaging manifest names.

# The archive is a WHITELIST: a file ships only if it is under one of these
# trees, is one of the two compiled-in parameter files, or is a named root
# file. The globs above then still apply inside a listed tree, so a stray
# `.pyd` under `python/` or a `__pycache__` under `tests/` is dropped too.
#
# It is a whitelist because a blacklist has to anticipate every artefact the
# working tree can grow, and it will eventually miss one: the equivalent list
# in `Cargo.toml` was publishing an 11.8 MB compiled extension, its debug
# symbols and the last-trained model before it was inverted. A whitelist fails
# the other way - a new kind of file is simply not listed - which is the safe
# direction for something whose job is to decide what leaves the machine.
INCLUDE_TREES = (
    "src/",
    "docs/",
    "tests/",
    "examples/",
    "scripts/",
    "models/",
    "python/",
    "LICENSES/",
)
# `data/` ships exactly these two, both `include_str!`-compiled into the binary
# and both under an explicitly GPL-compatible licence. Nothing else under
# `data/` leaves the machine.
INCLUDE_FILES = (
    "data/param_gfn2-xtb.txt",
    "data/param_spin_gfn2.txt",
)
INCLUDE_ROOT_FILES = {
    ".gitignore",
    "CHANGELOG.md",
    "Cargo.lock",
    "Cargo.toml",
    "LICENSE",
    "NOTICE",
    "README.md",
    "THIRD_PARTY_LICENSES_RUST.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
}

# Files rewritten with LF endings and no BOM under ``--lf``. Everything else is
# copied byte for byte, which is what keeps the trained models, the wheels' own
# binaries and any future binary fixture intact.
TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".gfn2ds",
    ".ini",
    ".json",
    ".lock",
    ".md",
    ".py",
    ".rs",
    ".toml",
    ".tsv",
    ".txt",
    ".xyz",
    ".yaml",
    ".yml",
}
TEXT_NAMES = {".gitignore", "LICENSE", "NOTICE"}


def excluded(rel: pathlib.PurePosixPath) -> str | None:
    text = str(rel)
    on_the_list = (
        any(text.startswith(tree) for tree in INCLUDE_TREES)
        or text in INCLUDE_FILES
        or (len(rel.parts) == 1 and rel.name in INCLUDE_ROOT_FILES)
    )
    if not on_the_list:
        return "not on the include list"
    for part in rel.parts[:-1]:
        if part in EXCLUDE_DIRS:
            return f"directory {part}/"
    if len(rel.parts) == 1 and rel.name in EXCLUDE_ROOT_FILES:
        return "root-level trained model (see models/)"
    for pattern in EXCLUDE_GLOBS:
        if fnmatch.fnmatch(rel.name, pattern):
            return f"pattern {pattern}"
    return None


def is_text(rel: pathlib.PurePosixPath) -> bool:
    return rel.suffix in TEXT_SUFFIXES or rel.name in TEXT_NAMES


def normalized_bytes(path: pathlib.Path) -> bytes:
    """File contents with a UTF-8 BOM stripped and CRLF collapsed to LF."""
    data = path.read_bytes()
    if data.startswith(codecs.BOM_UTF8):
        data = data[len(codecs.BOM_UTF8) :]
    return data.replace(b"\r\n", b"\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="repository root (default: cwd)")
    ap.add_argument("--prefix", default=None,
                    help="top-level directory inside the zip (default: the root's name)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--list-excluded", action="store_true",
                    help="print what was skipped and why, then still build")
    ap.add_argument("--lf", action="store_true",
                    help="write text files with LF endings and no BOM (the working tree is not touched)")
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    if not (root / "Cargo.toml").exists():
        print(f"error: {root} has no Cargo.toml — is that the repository root?", file=sys.stderr)
        return 1
    prefix = args.prefix or root.name
    out = pathlib.Path(args.out).resolve()

    included, skipped, total, normalized = 0, [], 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            rel = pathlib.PurePosixPath(path.relative_to(root).as_posix())
            why = excluded(rel)
            if why:
                skipped.append((rel, why))
                continue
            if args.lf and is_text(rel):
                data = normalized_bytes(path)
                info = zipfile.ZipInfo(
                    f"{prefix}/{rel}",
                    date_time=time.localtime(path.stat().st_mtime)[:6],
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                z.writestr(info, data)
                total += len(data)
                normalized += 1
            else:
                z.write(path, f"{prefix}/{rel}")
                total += path.stat().st_size
            included += 1

    if args.list_excluded:
        for rel, why in skipped:
            print(f"  skip {rel}  ({why})")
    print(f"{included} files, {total / 1e6:.1f} MB uncompressed, {len(skipped)} skipped")
    if args.lf:
        print(f"{normalized} text files rewritten with LF endings and no BOM")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
