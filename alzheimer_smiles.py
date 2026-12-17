"""Compute degree-based topological indices for FDA/EMA-approved dementia drugs.

This script retrieves molecular structures from PubChem by compound name,
builds the hydrogen-suppressed molecular graph of each compound, and computes
26 degree-based topological indices together with a set of RDKit
physicochemical descriptors. The result is written to a single CSV file that
serves as the input of ``alzheimer_regression.py``.

Monoclonal antibodies used in dementia (lecanemab, donanemab, aducanumab) are
proteins, have no SMILES representation in PubChem, and are therefore excluded.

Running
-------
Open the file in an editor and press Run. All settings live in the CONFIGURATION
block below; no command-line arguments are used.

Requirements
------------
rdkit

Output columns
--------------
``drug``, ``cid``, the 26 index columns listed in ``INDEX_NAMES``, and the
descriptor columns listed in ``DESCRIPTOR_NAMES``.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from math import sqrt
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# =============================================================================
# CONFIGURATION — edit this block only
# =============================================================================

OUTPUT_CSV = "alzheimer_drugs.csv"

#: Small-molecule active substances approved for dementia by the FDA or EMA.
DRUG_NAMES = [
    "donepezil",
    "rivastigmine",
    "galantamine",
    "memantine",
    "brexpiprazole",
    "tacrine",             # withdrawn in 2013 (hepatotoxicity)
    "ergoloid mesylates",  # a mixture of three mesylate salts
]

#: 3D conformer generation is slow (~1 s per molecule); disable to skip MolVolume.
COMPUTE_MOLECULAR_VOLUME = True

#: Random seed for ETKDG conformer embedding, so volumes are reproducible.
CONFORMER_SEED = 42

#: PubChem allows at most 5 requests per second.
REQUEST_DELAY_SECONDS = 0.25

# =============================================================================

PUBCHEM_REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

#: Index keys in the order they are written to the CSV.
#:
#: Note on naming: ``R`` is the sum of square roots of degree products and
#: ``RR`` its reciprocal form. Part of the literature assigns these two names
#: the other way round, so the formulas in ``edge_based_indices`` — not the
#: labels — are binding.
INDEX_NAMES = [
    "M1", "M2", "mM2", "F", "ISI", "H", "SC", "HZ", "ReM3", "AZ", "SDD",
    "Sombor", "Red. Sombor", "Mod. Sombor", "Red. Mod. Sombor",
    "BSO1", "BSO2", "Elliptic Sombor", "Euler Sombor",
    "GA", "R", "RR", "ABC", "N", "RRR", "RM2",
]

DESCRIPTOR_NAMES = [
    "MolWt", "ExactMolWt", "HeavyAtomCount", "MolLogP", "MolMR", "TPSA",
    "LabuteASA", "MolVolume", "HBD", "HBA", "NumRotatableBonds", "RingCount",
    "NumAromaticRings", "FractionCSP3", "NumHeteroatoms",
]


# -----------------------------------------------------------------------------
# PubChem retrieval
# -----------------------------------------------------------------------------

def pubchem_request(url: str, attempts: int = 3) -> dict | None:
    """Issue a GET request against the PubChem PUG REST API.

    Transient server errors (HTTP 500/503) and network failures are retried
    with a linear backoff. A 404 means the compound is not present and returns
    ``None`` rather than raising.

    Parameters
    ----------
    url : str
        Fully-formed PUG REST URL.
    attempts : int
        Maximum number of attempts before the error is propagated.

    Returns
    -------
    dict or None
        Parsed JSON response, or ``None`` if the compound was not found.
    """
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code in (500, 503) and attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
        except urllib.error.URLError:
            if attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    return None


def fetch_smiles(drug_name: str) -> tuple[int, str] | None:
    """Look up a compound by name and return its PubChem CID and SMILES.

    PubChem renamed the ``IsomericSMILES`` property to ``SMILES`` in 2025;
    both spellings are attempted so the script works against either version of
    the API. When a name matches several compounds the first record is used and
    a warning is printed.

    Parameters
    ----------
    drug_name : str
        Compound name as it appears in PubChem.

    Returns
    -------
    tuple of (int, str), or None
        ``(cid, smiles)`` on success, ``None`` if the name was not found.
    """
    quoted = urllib.parse.quote(drug_name)
    for property_name in ("SMILES", "IsomericSMILES"):
        url = f"{PUBCHEM_REST}/compound/name/{quoted}/property/{property_name}/JSON"
        try:
            payload = pubchem_request(url)
        except urllib.error.HTTPError:
            continue
        if payload is None:
            return None
        records = payload.get("PropertyTable", {}).get("Properties", [])
        if not records:
            return None
        if len(records) > 1:
            print(f"  [warning] {drug_name}: {len(records)} matches, "
                  f"using the first (CID {records[0].get('CID')})")
        record = records[0]
        return record.get("CID"), record.get("SMILES") or record.get("IsomericSMILES")
    return None


# -----------------------------------------------------------------------------
# Molecular graph and topological indices
# -----------------------------------------------------------------------------

def prepare_molecule(smiles: str):
    """Parse a SMILES string and reduce salts or mixtures to their main fragment.

    Several approved drugs are supplied as salts (for example ergoloid
    mesylates). Only the largest organic fragment carries the pharmacophore, so
    counter-ions are discarded before any index is computed.

    Parameters
    ----------
    smiles : str
        SMILES representation, possibly containing several disconnected parts.

    Returns
    -------
    rdkit.Chem.Mol or None
        The largest fragment, or ``None`` if the SMILES could not be parsed.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return rdMolStandardize.LargestFragmentChooser().choose(molecule)


def edge_based_indices(edges: list[tuple[int, int]], degrees: dict[int, int]) -> dict[str, float]:
    """Compute 26 degree-based topological indices over the edges of a graph.

    Each index is a sum over the edge set of a function of the two endpoint
    degrees. Writing ``d(u)`` and ``d(v)`` for those degrees, the definitions
    implemented here are:

    ===================== ==================================================
    Index                 Definition
    ===================== ==================================================
    M1                    sum of d(u) + d(v)
    M2                    sum of d(u)*d(v)
    mM2                   sum of 1 / (d(u)*d(v))
    F                     sum of d(u)^2 + d(v)^2
    ISI                   sum of d(u)*d(v) / (d(u) + d(v))
    H                     sum of 2 / (d(u) + d(v))
    SC                    sum of 1 / sqrt(d(u) + d(v))
    HZ                    sum of (d(u) + d(v))^2
    ReM3                  sum of d(u)*d(v)*(d(u) + d(v))
    AZ                    sum of (d(u)*d(v) / (d(u) + d(v) - 2))^3
    SDD                   sum of d(u)/d(v) + d(v)/d(u)
    Sombor                sum of sqrt(d(u)^2 + d(v)^2)
    Red. Sombor           sum of sqrt((d(u)-1)^2 + (d(v)-1)^2)
    Mod. Sombor           sum of 1 / sqrt(d(u)^2 + d(v)^2)
    Red. Mod. Sombor      sum of 1 / sqrt((d(u)-1)^2 + (d(v)-1)^2)
    BSO1                  sum of sqrt(d(u)^2 + d(v)^2) / (d(u)*d(v))
    BSO2                  sum of d(u)*d(v) / sqrt(d(u)^2 + d(v)^2)
    Elliptic Sombor       sum of (d(u) + d(v))*sqrt(d(u)^2 + d(v)^2)
    Euler Sombor          sum of sqrt(d(u)^2 + d(v)^2 + d(u)*d(v))
    GA                    sum of 2*sqrt(d(u)*d(v)) / (d(u) + d(v))
    R                     sum of sqrt(d(u)*d(v))
    RR                    sum of 1 / sqrt(d(u)*d(v))
    ABC                   sum of sqrt((d(u) + d(v) - 2) / (d(u)*d(v)))
    N                     sum of sqrt(d(u) + d(v))      (Nirmala index)
    RRR                   sum of sqrt((d(u)-1)*(d(v)-1))
    RM2                   sum of (d(u)-1)*(d(v)-1)
    ===================== ==================================================

    Two terms are undefined on particular edges and contribute zero there:
    the augmented Zagreb index when d(u) + d(v) = 2, and the reduced modified
    Sombor index when both endpoints have degree one. Neither case occurs in
    the dementia-drug dataset.

    Parameters
    ----------
    edges : list of (int, int)
        Edge list of the hydrogen-suppressed molecular graph.
    degrees : dict
        Mapping from atom index to vertex degree.

    Returns
    -------
    dict
        Index name to value, with one entry per name in ``INDEX_NAMES``.
    """
    indices = {name: 0.0 for name in INDEX_NAMES}

    for u, v in edges:
        du, dv = degrees[u], degrees[v]

        indices["M1"] += du + dv
        indices["M2"] += du * dv
        indices["mM2"] += 1 / (du * dv)
        indices["F"] += du**2 + dv**2
        indices["ISI"] += (du * dv) / (du + dv)
        indices["H"] += 2 / (du + dv)
        indices["SC"] += sqrt(1 / (du + dv))
        indices["HZ"] += (du + dv) ** 2
        indices["ReM3"] += du * dv * (du + dv)

        # AZ is undefined on an edge joining two degree-one vertices.
        if du + dv != 2:
            indices["AZ"] += ((du * dv) / (du + dv - 2)) ** 3

        indices["SDD"] += du / dv + dv / du
        indices["Sombor"] += sqrt(du**2 + dv**2)
        indices["Red. Sombor"] += sqrt((du - 1) ** 2 + (dv - 1) ** 2)
        indices["Mod. Sombor"] += sqrt(1 / (du**2 + dv**2))

        # Reduced modified Sombor is undefined when both degrees equal one.
        reduced_denominator = (du - 1) ** 2 + (dv - 1) ** 2
        if reduced_denominator != 0:
            indices["Red. Mod. Sombor"] += sqrt(1 / reduced_denominator)

        indices["BSO1"] += sqrt(du**2 + dv**2) / (du * dv)
        indices["BSO2"] += (du * dv) / sqrt(du**2 + dv**2)
        indices["Elliptic Sombor"] += (du + dv) * sqrt(du**2 + dv**2)
        indices["Euler Sombor"] += sqrt(du**2 + dv**2 + du * dv)
        indices["GA"] += (2 * sqrt(du * dv)) / (du + dv)
        indices["R"] += sqrt(du * dv)
        indices["RR"] += 1 / sqrt(du * dv)
        indices["ABC"] += sqrt((du + dv - 2) / (du * dv))
        indices["N"] += sqrt(du + dv)
        indices["RRR"] += sqrt((du - 1) * (dv - 1))
        indices["RM2"] += (du - 1) * (dv - 1)

    return indices


def molecular_graph(molecule) -> tuple[list[tuple[int, int]], dict[int, int]]:
    """Extract the hydrogen-suppressed molecular graph of an RDKit molecule.

    Vertices are heavy atoms and edges are chemical bonds; bond order is
    ignored, since every index used here depends on connectivity alone.

    Parameters
    ----------
    molecule : rdkit.Chem.Mol
        Molecule to convert.

    Returns
    -------
    tuple
        ``(edges, degrees)`` as expected by :func:`edge_based_indices`.
    """
    molecule = Chem.RemoveHs(molecule)
    degrees = {atom.GetIdx(): atom.GetDegree() for atom in molecule.GetAtoms()}
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
             for bond in molecule.GetBonds()]
    return edges, degrees


# -----------------------------------------------------------------------------
# Physicochemical descriptors
# -----------------------------------------------------------------------------

def molecular_volume(molecule, seed: int = CONFORMER_SEED) -> float:
    """Estimate van der Waals volume from an optimised 3D conformer.

    A conformer is generated with ETKDGv3 and relaxed with MMFF94, falling back
    to UFF when MMFF parameters are unavailable. The value depends on the
    conformer, so the embedding seed is fixed for reproducibility.

    Parameters
    ----------
    molecule : rdkit.Chem.Mol
        Molecule with implicit hydrogens.
    seed : int
        Random seed passed to the embedding algorithm.

    Returns
    -------
    float
        Volume in cubic angstroms, or NaN if embedding failed.
    """
    try:
        with_hydrogens = Chem.AddHs(molecule)
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = seed
        if AllChem.EmbedMolecule(with_hydrogens, parameters) != 0:
            return float("nan")
        if AllChem.MMFFHasAllMoleculeParams(with_hydrogens):
            AllChem.MMFFOptimizeMolecule(with_hydrogens)
        else:
            AllChem.UFFOptimizeMolecule(with_hydrogens)
        return AllChem.ComputeMolVolume(with_hydrogens)
    except Exception:
        return float("nan")


def rdkit_descriptors(molecule) -> dict[str, float]:
    """Compute the physicochemical descriptors used as regression targets.

    All six targets of the study are computed here. Note that none of them is
    an experimental measurement: molar refractivity and logP come from the
    Wildman-Crippen atomic contribution model, TPSA from the Ertl fragment
    model, LabuteASA from Labute's approximation, and MolVolume from a single
    optimised conformer.

    Parameters
    ----------
    molecule : rdkit.Chem.Mol
        Molecule to describe.

    Returns
    -------
    dict
        Descriptor name to value, with one entry per name in
        ``DESCRIPTOR_NAMES``.
    """
    return {
        "MolWt": Descriptors.MolWt(molecule),
        "ExactMolWt": Descriptors.ExactMolWt(molecule),
        "HeavyAtomCount": molecule.GetNumHeavyAtoms(),
        "MolLogP": Crippen.MolLogP(molecule),
        "MolMR": Crippen.MolMR(molecule),
        "TPSA": rdMolDescriptors.CalcTPSA(molecule),
        "LabuteASA": rdMolDescriptors.CalcLabuteASA(molecule),
        "MolVolume": molecular_volume(molecule) if COMPUTE_MOLECULAR_VOLUME else float("nan"),
        "HBD": Lipinski.NumHDonors(molecule),
        "HBA": Lipinski.NumHAcceptors(molecule),
        "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(molecule),
        "RingCount": rdMolDescriptors.CalcNumRings(molecule),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(molecule),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(molecule),
        "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms(molecule),
    }


# -----------------------------------------------------------------------------
# Self-test
# -----------------------------------------------------------------------------

def _self_test() -> None:
    """Verify the index formulas on graphs whose values can be derived by hand.

    Three cases are checked: the path on three vertices, the triangle, and the
    single edge on which AZ and the reduced modified Sombor index are
    undefined. An ``AssertionError`` here means the implementation drifted from
    the definitions documented in :func:`edge_based_indices`.
    """
    path = edge_based_indices([(0, 1), (1, 2)], {0: 1, 1: 2, 2: 1})
    assert (path["M1"], path["M2"], path["F"], path["RM2"]) == (6, 4, 10, 0)

    triangle = edge_based_indices([(0, 1), (1, 2), (2, 0)], {0: 2, 1: 2, 2: 2})
    assert (triangle["M1"], triangle["M2"], triangle["F"], triangle["H"]) == (12, 12, 24, 1.5)

    single_edge = edge_based_indices([(0, 1)], {0: 1, 1: 1})
    assert single_edge["AZ"] == 0 and single_edge["Red. Mod. Sombor"] == 0


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    """Fetch every configured drug, compute its features, and write the CSV."""
    _self_test()
    print("Index formulas verified against hand-computed graphs.\n")

    records = []
    for drug_name in DRUG_NAMES:
        try:
            lookup = fetch_smiles(drug_name)
        except Exception as error:  # network failure, malformed response
            print(f"[error] {drug_name}: {error}", file=sys.stderr)
            lookup = None
        time.sleep(REQUEST_DELAY_SECONDS)

        if not lookup or not lookup[1]:
            print(f"[not found] {drug_name}")
            continue

        cid, smiles = lookup
        molecule = prepare_molecule(smiles)
        if molecule is None:
            print(f"[error] {drug_name}: SMILES could not be parsed by RDKit")
            continue

        edges, degrees = molecular_graph(molecule)
        record = {"drug": drug_name, "cid": cid}
        record.update(edge_based_indices(edges, degrees))
        record.update(rdkit_descriptors(molecule))
        records.append(record)
        print(f"[ok] {drug_name} (CID {cid})")

    if not records:
        print("No compound could be processed; nothing was written.", file=sys.stderr)
        return

    output_path = Path(__file__).parent / OUTPUT_CSV
    columns = ["drug", "cid"] + INDEX_NAMES + DESCRIPTOR_NAMES
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({
                key: (round(value, 6) if isinstance(value, float) else value)
                for key, value in record.items()
            })

    print(f"\n{len(records)} molecules written to {output_path}")


if __name__ == "__main__":
    main()
