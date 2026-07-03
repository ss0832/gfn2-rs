# SPDX-License-Identifier: GPL-3.0-or-later
from ase import Atoms
from gfn2_rs.ase import GFN2RSCalculator

atoms = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.758, 0.0, 0.504], [-0.758, 0.0, 0.504]])
atoms.calc = GFN2RSCalculator(charge=0.0, uhf=0)

print("energy / eV", atoms.get_potential_energy())
print("forces / eV A^-1")
print(atoms.get_forces())

