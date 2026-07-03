# Third-party notices

This project is licensed as `GPL-3.0-or-later`.

The Slater-to-Gaussian expansion uses Stewart small-Gaussian expansion tables.

The native D4 reference-state interpolation tables and formulas in `src/d4_reference.rs` are derived from dftd4 project source data under LGPL-3.0-or-later. This crate is GPL-3.0-or-later, which is compatible with incorporating LGPL-3.0-or-later material.

The experimental EEQ-BC charge model (`src/eeqbc.rs`, opt-in as a D4 dispersion charge source) uses parameters and an algorithm derived from the grimme-lab `multicharge` project (Apache-2.0), commit `6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf` (tag v0.5.0). The nine element parameter arrays in `src/eeqbc_params.rs` are extracted from `multicharge` `param/eeqbc2025.f90`. Method reference: S. Froitzheim, M. Müller, A. Hansen, S. Grimme, *J. Chem. Phys.* **162**, 214109 (2025), DOI `10.1063/5.0268978`.

The auxiliary data in `src/eeqbc_mctc_data.rs` (Pauling electronegativities and pairwise van der Waals radii used by the EEQ-BC model) is derived from the grimme-lab `mctc-lib` project (Apache-2.0), commit `aa89d4bf5c0076fbf169b59eeb9e30185db0e5a5` (tag v0.5.1).

Apache-2.0 is one-way compatible with GPL-3.0-or-later: Apache-2.0-licensed material may be incorporated into this GPL-3.0-or-later crate with attribution (provided above and in the respective file headers).

Values available from `param_gfn2-xtb.txt` are parsed at runtime and are not duplicated as Rust constants.
