#!/usr/bin/env python
"""PDBFixer cleanup script - run with openmm env python."""
import sys
from pdbfixer import PDBFixer
from openmm.app import PDBFile

def clean_pdb(input_path, output_path):
    fixer = PDBFixer(filename=input_path)
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(True)  # keep water=True, but remove other heterogens
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    with open(output_path, "w") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)
    print(f"Cleaned PDB written to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: pdbfixer_clean.py input.pdb output.pdb")
        sys.exit(1)
    clean_pdb(sys.argv[1], sys.argv[2])
