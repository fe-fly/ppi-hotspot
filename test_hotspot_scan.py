#!/usr/bin/env python
"""
Tests for PPI hot-spot scanner using 1PPF (trypsin-BPTI complex).

Fetches 1PPF from the PDB, scans 3 interface residues, and validates output.
"""

import csv
import os
import tempfile
import urllib.request

import pytest

# Ensure PyRosetta is importable
import pyrosetta

from hotspot_scan import run_pipeline, find_interface_residues, classify


PDB_URL = "https://files.rcsb.org/download/1PPF.pdb"
CHAIN_A = "E"  # trypsin (enzyme)
CHAIN_B = "I"  # BPTI (inhibitor)


@pytest.fixture(scope="module")
def pdb_file(tmp_path_factory):
    """Download 1PPF.pdb to a temporary location."""
    tmp = tmp_path_factory.mktemp("pdb")
    pdb_path = str(tmp / "1PPF.pdb")
    urllib.request.urlretrieve(PDB_URL, pdb_path)
    assert os.path.exists(pdb_path)
    return pdb_path


@pytest.fixture(scope="module")
def scan_results(pdb_file, tmp_path_factory):
    """Run the pipeline on 3 interface residues and return (output_dir, results)."""
    outdir = str(tmp_path_factory.mktemp("report"))
    results = run_pipeline(
        pdb_file,
        chain_a=CHAIN_A,
        chain_b=CHAIN_B,
        output_dir=outdir,
        n_workers=2,
        max_residues=3,
    )
    return outdir, results


def test_csv_exists(scan_results):
    outdir, _ = scan_results
    csv_path = os.path.join(outdir, "ddg_table.csv")
    assert os.path.exists(csv_path), "ddg_table.csv should exist"


def test_csv_columns(scan_results):
    outdir, _ = scan_results
    csv_path = os.path.join(outdir, "ddg_table.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
    expected = {"residue", "chain", "pdb_resnum", "resname", "ddG", "classification"}
    assert set(columns) == expected, f"Expected columns {expected}, got {columns}"


def test_csv_row_count(scan_results):
    outdir, _ = scan_results
    csv_path = os.path.join(outdir, "ddg_table.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"


def test_classification_values(scan_results):
    outdir, _ = scan_results
    csv_path = os.path.join(outdir, "ddg_table.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            assert row["classification"] in ("hot", "warm", "neutral"), \
                f"Invalid classification: {row['classification']}"


def test_colored_pdb_exists(scan_results):
    outdir, _ = scan_results
    assert os.path.exists(os.path.join(outdir, "colored.pdb"))


def test_ddg_values_are_numeric(scan_results):
    _, results = scan_results
    for _, _, _, _, ddg in results:
        assert isinstance(ddg, float), f"ddG should be float, got {type(ddg)}"


def test_classify_function():
    assert classify(5.0) == "hot"
    assert classify(-4.5) == "hot"
    assert classify(3.0) == "warm"
    assert classify(-2.1) == "warm"
    assert classify(1.0) == "neutral"
    assert classify(0.0) == "neutral"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
