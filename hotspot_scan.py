#!/usr/bin/env python
"""
PPI Hot-Spot Scanner — Computational Alanine Scanning on Protein-Protein Interfaces.

Uses PyRosetta for mutant modeling and scoring.
PDBFixer (via subprocess to openmm env) for PDB cleanup.

Usage:
    python hotspot_scan.py complex.pdb --chain-a A --chain-b B --output hotspot_report/
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pyrosetta
from pyrosetta import Pose, pose_from_pdb
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import (
    RestrictToRepacking,
    PreventRepacking,
)
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PDBFIXER_PYTHON = os.path.expanduser("~/miniforge3/envs/openmm/bin/python")
PDBFIXER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdbfixer_clean.py")
INTERFACE_DIST_CUTOFF = 5.0  # Angstroms
DDG_HOT = 4.0      # kcal/mol  (|ddG| >= 4 => hot spot)
DDG_WARM = 2.0     # kcal/mol  (2 <= |ddG| < 4 => warm spot)


# ---------------------------------------------------------------------------
# PDBFixer cleanup
# ---------------------------------------------------------------------------
def run_pdbfixer(input_pdb: str, output_pdb: str) -> str:
    """Run PDBFixer via subprocess using the openmm environment."""
    result = subprocess.run(
        [PDBFIXER_PYTHON, PDBFIXER_SCRIPT, input_pdb, output_pdb],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PDBFixer failed:\n{result.stderr}")
    return output_pdb


def _get_chain_ids(pdb_path: str) -> list:
    """Extract ordered unique chain IDs from a PDB file."""
    chains = []
    seen = set()
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                ch = line[21]
                if ch not in seen:
                    seen.add(ch)
                    chains.append(ch)
    return chains


def _build_chain_map(original_pdb: str, cleaned_pdb: str) -> dict:
    """
    Build a mapping from original chain IDs to cleaned chain IDs.
    PDBFixer can renumber chains; we map by order of appearance.
    """
    orig_chains = _get_chain_ids(original_pdb)
    clean_chains = _get_chain_ids(cleaned_pdb)
    mapping = {}
    for o, c in zip(orig_chains, clean_chains):
        mapping[o] = c
    return mapping


# ---------------------------------------------------------------------------
# Interface residue detection
# ---------------------------------------------------------------------------
def find_interface_residues(pose: Pose, chain_a: str, chain_b: str,
                            cutoff: float = INTERFACE_DIST_CUTOFF) -> list:
    """
    Return list of (pose_resnum, chain_id, pdb_resnum, resname) for residues
    at the interface (within cutoff of the other chain). Excludes GLY and ALA.
    """
    pdb_info = pose.pdb_info()
    # Collect residue indices per chain
    chain_a_res = []
    chain_b_res = []
    for i in range(1, pose.total_residue() + 1):
        ch = pdb_info.chain(i)
        if ch == chain_a:
            chain_a_res.append(i)
        elif ch == chain_b:
            chain_b_res.append(i)

    if not chain_a_res or not chain_b_res:
        raise ValueError(f"Could not find residues for chains {chain_a}/{chain_b}")

    interface = []
    seen = set()

    for ri in chain_a_res + chain_b_res:
        if ri in seen:
            continue
        res_i = pose.residue(ri)
        resname = res_i.name3().strip()
        # Skip glycine (no sidechain) and alanine (already ALA)
        if resname in ("GLY", "ALA"):
            continue
        # Check if any heavy atom is within cutoff of any heavy atom on opposite chain
        partner = chain_b_res if pdb_info.chain(ri) == chain_a else chain_a_res
        is_interface = False
        for ai in range(1, res_i.natoms() + 1):
            if res_i.atom_type(ai).is_hydrogen():
                continue
            xyz_i = res_i.xyz(ai)
            for rj in partner:
                res_j = pose.residue(rj)
                for aj in range(1, res_j.natoms() + 1):
                    if res_j.atom_type(aj).is_hydrogen():
                        continue
                    dist = xyz_i.distance(res_j.xyz(aj))
                    if dist <= cutoff:
                        is_interface = True
                        break
                if is_interface:
                    break
            if is_interface:
                break
        if is_interface:
            seen.add(ri)
            interface.append((
                ri,
                pdb_info.chain(ri),
                pdb_info.number(ri),
                resname,
            ))

    return interface


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _init_worker():
    """Initialize PyRosetta in each worker process."""
    pyrosetta.init("-mute all", extra_options="-out:levels all:warning")


def _score_pose(pose: Pose) -> float:
    sfxn = ScoreFunctionFactory.create_score_function("ref2015")
    return sfxn(pose)


def _fast_relax_around(pose: Pose, center_resnum: int, shell: float = 8.0):
    """FastRelax residues within shell of center_resnum, repack only."""
    sfxn = ScoreFunctionFactory.create_score_function("ref2015")
    fr = FastRelax()
    fr.set_scorefxn(sfxn)
    fr.max_iter(200)

    tf = TaskFactory()
    tf.push_back(RestrictToRepacking())
    movemap = pyrosetta.MoveMap()
    movemap.set_bb(False)
    movemap.set_chi(False)

    center_res = pose.residue(center_resnum)
    center_ca = center_res.xyz("CA")

    for i in range(1, pose.total_residue() + 1):
        try:
            ca = pose.residue(i).xyz("CA")
        except Exception:
            continue
        if center_ca.distance(ca) <= shell:
            movemap.set_chi(i, True)
            movemap.set_bb(i, True)

    fr.set_movemap(movemap)
    fr.apply(pose)
    return pose


def compute_ddg_single(args):
    """
    Compute ddG for a single mutation. Designed to run in a worker process.

    args: (pdb_path, pose_resnum, chain, pdb_resnum, resname)
    Returns: (pose_resnum, chain, pdb_resnum, resname, ddg)
    """
    pdb_path, pose_resnum, chain, pdb_resnum, resname = args
    try:
        pose_wt = pose_from_pdb(pdb_path)
        sfxn = ScoreFunctionFactory.create_score_function("ref2015")

        # Score WT (with local relax)
        pose_wt_relax = pose_wt.clone()
        _fast_relax_around(pose_wt_relax, pose_resnum)
        score_wt = sfxn(pose_wt_relax)

        # Create mutant
        pose_mut = pose_wt.clone()
        mutator = MutateResidue(pose_resnum, "ALA")
        mutator.apply(pose_mut)
        _fast_relax_around(pose_mut, pose_resnum)
        score_mut = sfxn(pose_mut)

        ddg = score_mut - score_wt
        return (pose_resnum, chain, pdb_resnum, resname, ddg)
    except Exception as e:
        print(f"  [WARN] Failed for res {chain}{pdb_resnum} ({resname}): {e}",
              file=sys.stderr)
        return (pose_resnum, chain, pdb_resnum, resname, float("nan"))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def classify(ddg: float) -> str:
    absddg = abs(ddg)
    if absddg >= DDG_HOT:
        return "hot"
    elif absddg >= DDG_WARM:
        return "warm"
    return "neutral"


# ---------------------------------------------------------------------------
# Output: colored PDB with B-factor = ddG
# ---------------------------------------------------------------------------
def write_colored_pdb(pose: Pose, ddg_map: dict, output_path: str):
    """Write PDB with B-factor column replaced by ddG values."""
    pdb_info = pose.pdb_info()
    # Set B-factors
    for i in range(1, pose.total_residue() + 1):
        ddg_val = ddg_map.get(i, 0.0)
        for j in range(1, pose.residue(i).natoms() + 1):
            pdb_info.bfactor(i, j, ddg_val)
    pose.dump_pdb(output_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(input_pdb: str, chain_a: str, chain_b: str,
                 output_dir: str, n_workers: int = 0,
                 max_residues: int = 0):
    """
    Full alanine scanning pipeline.

    Parameters
    ----------
    max_residues : int
        If > 0, only scan the first N interface residues (useful for testing).
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. PDBFixer cleanup
    print("[1/5] Running PDBFixer cleanup ...")
    cleaned_pdb = os.path.join(output_dir, "cleaned.pdb")
    run_pdbfixer(input_pdb, cleaned_pdb)

    # 1b. Map chain IDs (PDBFixer may rename chains)
    chain_map = _build_chain_map(input_pdb, cleaned_pdb)
    mapped_a = chain_map.get(chain_a, chain_a)
    mapped_b = chain_map.get(chain_b, chain_b)
    if mapped_a != chain_a or mapped_b != chain_b:
        print(f"       Chain mapping: {chain_a}->{mapped_a}, {chain_b}->{mapped_b}")

    # 2. Load into PyRosetta
    print("[2/5] Loading structure into PyRosetta ...")
    pyrosetta.init("-mute all", extra_options="-out:levels all:warning")
    pose = pose_from_pdb(cleaned_pdb)

    # 3. Find interface residues
    print("[3/5] Detecting interface residues ...")
    interface = find_interface_residues(pose, mapped_a, mapped_b)
    if max_residues > 0:
        interface = interface[:max_residues]
    print(f"       Found {len(interface)} interface residues to scan.")

    # 4. Compute ddG in parallel
    if n_workers <= 0:
        n_workers = min(cpu_count(), len(interface), 4)
    print(f"[4/5] Computing ddG ({n_workers} workers) ...")

    tasks = [
        (cleaned_pdb, pres, ch, pdbnum, rname)
        for pres, ch, pdbnum, rname in interface
    ]

    with Pool(processes=n_workers, initializer=_init_worker) as pool:
        results = pool.map(compute_ddg_single, tasks)

    # Sort by |ddG| descending
    results.sort(key=lambda x: abs(x[4]) if x[4] == x[4] else 0, reverse=True)

    # 5. Write outputs
    print("[5/5] Writing outputs ...")
    # CSV
    csv_path = os.path.join(output_dir, "ddg_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["residue", "chain", "pdb_resnum", "resname", "ddG", "classification"])
        for pres, ch, pdbnum, rname, ddg in results:
            writer.writerow([f"{ch}{pdbnum}{rname}", ch, pdbnum, rname, f"{ddg:.3f}", classify(ddg)])

    # Colored PDB
    ddg_map = {pres: ddg for pres, ch, pdbnum, rname, ddg in results}
    colored_path = os.path.join(output_dir, "colored.pdb")
    write_colored_pdb(pose, ddg_map, colored_path)

    print(f"\nDone! Results in {output_dir}/")
    print(f"  - {csv_path}")
    print(f"  - {colored_path}")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="PPI Hot-Spot Scanner — Computational Alanine Scanning"
    )
    parser.add_argument("pdb", help="Input PDB file of the complex")
    parser.add_argument("--chain-a", required=True, help="Chain ID for partner A")
    parser.add_argument("--chain-b", required=True, help="Chain ID for partner B")
    parser.add_argument("--output", default="hotspot_report/",
                        help="Output directory (default: hotspot_report/)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0=auto)")
    parser.add_argument("--max-residues", type=int, default=0,
                        help="Limit number of residues to scan (0=all, for testing)")
    args = parser.parse_args()

    run_pipeline(args.pdb, args.chain_a, args.chain_b,
                 args.output, args.workers, args.max_residues)


if __name__ == "__main__":
    main()
