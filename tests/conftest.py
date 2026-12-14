"""Shared fixtures: a synthetic PDB entry and an offline fake RCSB/ChEMBL client."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from opendenovo.structure.rcsb import LookupFailed

_TOLUENE_SMILES = "Cc1ccccc1"


def _atom(rec, serial, name, res, chain, seq, x, y, z, element, altloc=" ") -> str:
    return (
        f"{rec:<6}{serial:>5} {name:<4}{altloc}{res:>3} {chain}{seq:>4}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 20.00          {element:>2}"
    )


def build_synthetic_pdb(with_second_ligand_copy: bool = False) -> str:
    """Toluene (resname TOL) buried in a cage of protein atoms on chain A.

    Decoys: water, sulfate, glycerol, a far-away ligand with no protein contacts, an
    altloc-B atom, a selenomethionine residue and a second protein chain far away.
    """
    lines: list[str] = []
    serial = 1
    # Protein cage: 12 atoms 4.0 A from the z-axis, above and below the ring plane.
    for i in range(12):
        ang = 2 * math.pi * i / 6
        z = 3.4 if i < 6 else -3.4
        lines.append(
            _atom(
                "ATOM",
                serial,
                "CA",
                "ALA",
                "A",
                i + 1,
                4.0 * math.cos(ang),
                4.0 * math.sin(ang),
                z,
                "C",
            )
        )
        serial += 1
    # Altloc B copy of the first residue (must be dropped) and a hydrogen.
    lines.append(_atom("ATOM", serial, "CB", "ALA", "A", 1, 5, 0, 3.4, "C", altloc="B"))
    serial += 1
    lines.append(_atom("ATOM", serial, "HA", "ALA", "A", 1, 4, 1, 3.4, "H"))
    serial += 1
    # Selenomethionine on chain A.
    lines.append(_atom("HETATM", serial, "SE", "MSE", "A", 13, 0, 4.2, 3.4, "SE"))
    serial += 1
    # Toluene ligand: ring of 6 carbons (1.4 A radius) plus a methyl.
    for i in range(6):
        ang = math.pi * i / 3
        lines.append(
            _atom(
                "HETATM",
                serial,
                f"C{i + 1}",
                "TOL",
                "A",
                100,
                1.4 * math.cos(ang),
                1.4 * math.sin(ang),
                0.0,
                "C",
            )
        )
        serial += 1
    lines.append(_atom("HETATM", serial, "C7", "TOL", "A", 100, 2.9, 0.0, 0.0, "C"))
    serial += 1
    if with_second_ligand_copy:  # Symmetric copy in chain B, marginally better.
        for i in range(12):
            ang = 2 * math.pi * i / 6
            z = 3.4 if i < 6 else -3.4
            lines.append(
                _atom(
                    "ATOM",
                    serial,
                    "CA",
                    "ALA",
                    "B",
                    i + 1,
                    50 + 4.0 * math.cos(ang),
                    4.0 * math.sin(ang),
                    z,
                    "C",
                )
            )
            serial += 1
        for i in range(6):
            ang = math.pi * i / 3
            lines.append(
                _atom(
                    "HETATM",
                    serial,
                    f"C{i + 1}",
                    "TOL",
                    "B",
                    100,
                    50 + 1.4 * math.cos(ang),
                    1.4 * math.sin(ang),
                    0.0,
                    "C",
                )
            )
            serial += 1
        lines.append(_atom("HETATM", serial, "C7", "TOL", "B", 100, 52.9, 0, 0, "C"))
        serial += 1
    # Decoys that must never be selected.
    lines.append(_atom("HETATM", serial, "O", "HOH", "A", 200, 1.0, 1.0, 1.0, "O"))
    serial += 1
    for i in range(7):  # Large far-away "detergent": heavy atoms but no contacts.
        lines.append(
            _atom("HETATM", serial, f"C{i}", "DET", "A", 300, 40 + i, 40, 40, "C")
        )
        serial += 1
    for i in range(6):  # Glycerol is a known additive even if it is in contact.
        lines.append(
            _atom("HETATM", serial, f"C{i}", "GOL", "A", 400, 0.3 * i, 0, 1.0, "C")
        )
        serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


@pytest.fixture
def synthetic_pdb_text() -> str:
    return build_synthetic_pdb()


@pytest.fixture
def synthetic_pdb_file(tmp_path: Path) -> Path:
    path = tmp_path / "1ABC.pdb"
    path.write_text(build_synthetic_pdb(), encoding="utf-8")
    return path


class FakeHttp:
    """Offline stand-in for RCSB + ChEMBL; records every URL requested."""

    def __init__(self, fail_chembl: bool = False, pdb_text: str | None = None) -> None:
        self.urls: list[str] = []
        self.fail_chembl = fail_chembl
        self.pdb_text = pdb_text or build_synthetic_pdb()

    def get(self, url: str) -> bytes:
        self.urls.append(url)
        if url.endswith(".pdb"):
            return self.pdb_text.encode()
        if "/entry/" in url:
            return json.dumps(
                {"struct": {"title": "SYNTHETIC TOLUENE COMPLEX"}}
            ).encode()
        if "/chemcomp/TOL" in url:
            return json.dumps(
                {
                    # Capitalisation as served by the real RCSB Data API.
                    "rcsb_chem_comp_descriptor": {
                        "SMILES": _TOLUENE_SMILES,
                        "SMILES_stereo": _TOLUENE_SMILES,
                    }
                }
            ).encode()
        if "/polymer_entity/1ABC/1" in url:
            return json.dumps(
                {
                    "rcsb_polymer_entity_container_identifiers": {
                        "reference_sequence_identifiers": [
                            {"database_name": "UniProt", "database_accession": "P00001"}
                        ]
                    }
                }
            ).encode()
        if "polymer_entity" in url:
            raise LookupFailed("HTTP 404")
        if "chembl" in url:
            if self.fail_chembl:
                raise LookupFailed("chembl down")
            if "/target.json" in url:
                return json.dumps(
                    {
                        "targets": [
                            {
                                "target_chembl_id": "CHEMBL1",
                                "target_type": "SINGLE PROTEIN",
                            }
                        ]
                    }
                ).encode()
            acts = [
                ("CCc1ccccc1O", 8.5, "CHEMBL10"),
                ("COc1ccc(C)cc1", 7.9, "CHEMBL11"),
                ("Cc1ccc(Cl)cc1", 7.2, "CHEMBL12"),
                ("Cc1ccccc1", 7.0, "CHEMBL13"),
                ("CCc1ccccc1O", 6.9, "CHEMBL10"),  # Duplicate molecule, lower value.
            ]
            return json.dumps(
                {
                    "activities": [
                        {
                            "canonical_smiles": s,
                            "pchembl_value": str(v),
                            "molecule_chembl_id": c,
                        }
                        for s, v, c in acts
                    ]
                    + [{"canonical_smiles": "not_a_smiles", "pchembl_value": "9"}],
                    "page_meta": {"next": None},
                }
            ).encode()
        raise LookupFailed(f"unexpected url {url}")


@pytest.fixture
def fake_http() -> FakeHttp:
    return FakeHttp()
