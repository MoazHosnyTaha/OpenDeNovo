from pathlib import Path

import pytest
from rdkit import Chem
from tests.conftest import FakeHttp, build_synthetic_pdb

from opendenovo.structure.prepare import (
    StructureError,
    compute_box,
    find_ligand_sites,
    normalize_pdb_id,
    parse_pdb,
    prepare_target,
    select_chains,
    select_ligand_site,
    write_receptor_pdb,
)
from opendenovo.structure.rcsb import (
    LookupFailed,
    fetch_chembl_actives,
    fetch_ligand_smiles,
    fetch_pdb_text,
    fetch_uniprot_ids,
)

MISSING_TOOL = "definitely-not-installed-obabel"


@pytest.mark.parametrize("value", ["1aq1", " 5DS3 ", "3LN1"])
def test_normalize_pdb_id_accepts_valid(value: str) -> None:
    assert normalize_pdb_id(value) == value.strip().upper()


@pytest.mark.parametrize("value", ["", "ABCD", "12345", "1A", "1AQ!", "../etc"])
def test_normalize_pdb_id_rejects_invalid(value: str) -> None:
    with pytest.raises(StructureError):
        normalize_pdb_id(value)


def test_parse_pdb_reads_only_first_model() -> None:
    text = (
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00           C\n"  # noqa: E501
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      2  CA  ALA A   1       9.000   9.000   9.000  1.00 20.00           C\n"  # noqa: E501
        "ENDMDL\n"
    )
    atoms = parse_pdb(text)
    assert len(atoms) == 1 and atoms[0].xyz == (1.0, 2.0, 3.0)


def test_site_detection_ignores_additives_and_unbound_ligands(
    synthetic_pdb_text: str,
) -> None:
    sites = find_ligand_sites(parse_pdb(synthetic_pdb_text))
    names = {s.resname for s in sites}
    # Buried toluene found; water, glycerol (additive) and the contact-free
    # "detergent" are not binding sites.
    assert names == {"TOL"}
    site = sites[0]
    assert site.heavy_atoms == 7
    assert site.contacts >= 8
    assert site.key == "TOL:A:100"


def _with_extra_het(resname: str, coords: list[tuple[float, float, float]]) -> str:
    from tests.conftest import _atom

    extra = "".join(
        _atom("HETATM", 900 + i, f"C{i}", resname, "A", 500, x, y, z, "C") + "\n"
        for i, (x, y, z) in enumerate(coords)
    )
    return build_synthetic_pdb().replace("END\n", extra + "END\n")


def test_atom_count_alone_never_wins() -> None:
    # A 30-atom molecule dangling outside the pocket (almost no protein contact)
    # must be rejected even though it is far larger than the buried toluene.
    surface = [(6.5 + 0.5 * i, 0.0, 3.4) for i in range(30)]
    sites = find_ligand_sites(parse_pdb(_with_extra_het("BIG", surface)))
    assert [s.resname for s in sites] == ["TOL"]


def test_cofactor_is_deprioritised() -> None:
    # 40-atom heme-like cofactor inside the cage: well engaged, but a cofactor.
    inside = [
        (2.2 * ((i % 8) / 8.0 + 0.2), 0.3 * (i // 8), -1.0 + 0.5 * (i % 4))
        for i in range(40)
    ]
    sites = find_ligand_sites(parse_pdb(_with_extra_het("HEM", inside)))
    hem = next(s for s in sites if s.resname == "HEM")
    assert hem.is_cofactor and hem.heavy_atoms == 40
    assert select_ligand_site(sites).resname == "TOL"  # Not the bigger cofactor.
    assert select_ligand_site(sites, ligand="HEM").resname == "HEM"  # Explicit wins.
    assert select_ligand_site([hem]).resname == "HEM"  # Only option: still usable.


def test_explicit_ligand_not_found_lists_available(synthetic_pdb_text: str) -> None:
    sites = find_ligand_sites(parse_pdb(synthetic_pdb_text))
    with pytest.raises(StructureError, match="Available: TOL:A:100"):
        select_ligand_site(sites, ligand="XYZ")
    assert select_ligand_site(sites, ligand="tol:a:100").resname == "TOL"


def test_no_ligand_is_a_clear_error() -> None:
    with pytest.raises(StructureError, match="No drug-like"):
        select_ligand_site([])


def test_symmetric_copies_pick_first_chain_deterministically() -> None:
    sites = find_ligand_sites(
        parse_pdb(build_synthetic_pdb(with_second_ligand_copy=True))
    )
    assert {s.chain for s in sites} == {"A", "B"}
    assert select_ligand_site(sites).chain == "A"


def test_compute_box_pads_and_clamps(synthetic_pdb_text: str) -> None:
    site = find_ligand_sites(parse_pdb(synthetic_pdb_text))[0]
    center, size = compute_box(site, padding=6.0, min_size=18.0, max_size=32.0)
    assert center == pytest.approx(tuple(round(c, 3) for c in site.centroid))
    assert all(18.0 <= s <= 32.0 for s in size)
    _, tiny = compute_box(site, padding=0.0, min_size=18.0)
    assert tiny == (18.0, 18.0, 18.0)
    _, huge = compute_box(site, padding=50.0, max_size=30.0)
    assert huge == (30.0, 30.0, 30.0)


def test_chain_selection_includes_only_lining_chains(synthetic_pdb_text: str) -> None:
    atoms = parse_pdb(build_synthetic_pdb(with_second_ligand_copy=True))
    site = find_ligand_sites(atoms)[0]
    assert select_chains(atoms, site) == ["A"]  # Chain B is 50 A away.
    with pytest.raises(StructureError, match="no protein atoms"):
        select_chains(atoms, site, chain="Z")


def test_receptor_cleaning(synthetic_pdb_text: str, tmp_path: Path) -> None:
    atoms = parse_pdb(synthetic_pdb_text)
    site = find_ligand_sites(atoms)[0]
    out = tmp_path / "rec.pdb"
    stats = write_receptor_pdb(atoms, ["A"], out, site=site)
    text = out.read_text()
    assert "HOH" not in text and "TOL" not in text and "GOL" not in text
    assert " HA " not in text  # Hydrogens dropped.
    assert " CB " not in text  # Altloc B dropped.
    assert "MSE" not in text and "MET" in text  # Selenomethionine converted.
    assert " SE" not in text.replace("SEQ", "")
    assert text.rstrip().endswith("END")
    assert any("selenomethionine" in w for w in stats["warnings"])
    assert stats["residues"] == 13


def test_prepare_target_with_template(synthetic_pdb_text: str, tmp_path: Path) -> None:
    target = prepare_target(
        synthetic_pdb_text,
        tmp_path / "t",
        pdb_id="1ABC",
        template_smiles={"TOL": "Cc1ccccc1"},
        obabel_executable=MISSING_TOOL,
    )
    assert target.ligand["key"] == "TOL:A:100"
    assert target.reference_method == "template"
    assert Chem.CanonSmiles(target.reference_smiles) == Chem.CanonSmiles("Cc1ccccc1")
    mol = next(iter(Chem.SDMolSupplier(str(target.reference_sdf), removeHs=False)))
    assert mol.GetNumConformers() == 1
    assert mol.GetNumAtoms() == 7 + 8  # Heavy atoms plus added hydrogens.
    # No Open Babel: PDBQT missing, with an explicit warning instead of a crash.
    assert target.receptor_pdbqt is None
    assert any("Open Babel" in w for w in target.warnings)
    assert target.receptor_pdb.is_file()
    assert target.to_dict()["box_size"] == list(target.box_size)


def test_prepare_target_rejects_ligand_free_structure(tmp_path: Path) -> None:
    only_protein = "\n".join(
        line for line in build_synthetic_pdb().splitlines() if line.startswith("ATOM")
    )
    with pytest.raises(StructureError, match="No drug-like"):
        prepare_target(only_protein + "\nEND\n", tmp_path, "1ABC")
    with pytest.raises(StructureError, match="no protein atoms"):
        prepare_target(
            "HETATM    1  C   LIG A   1       0.0   0.0   0.0\n", tmp_path, "1ABC"
        )


# --------------------------------------------------------------------- RCSB / ChEMBL
def test_fetch_pdb_text_downloads_then_serves_from_cache(
    fake_http: FakeHttp, tmp_path: Path
) -> None:
    text, source = fetch_pdb_text("1abc", cache_dir=tmp_path, client=fake_http)
    assert "TOL" in text and source.endswith("1ABC.pdb")
    again, source2 = fetch_pdb_text("1ABC", cache_dir=tmp_path, client=fake_http)
    assert again == text and source2.startswith("cache:")
    assert len([u for u in fake_http.urls if u.endswith(".pdb")]) == 1


def test_fetch_pdb_text_failure_is_structure_error(tmp_path: Path) -> None:
    class Down:
        def get(self, url: str) -> bytes:
            raise LookupFailed("offline")

    with pytest.raises(StructureError, match="Could not download"):
        fetch_pdb_text("1ABC", cache_dir=tmp_path, client=Down())
    with pytest.raises(StructureError, match="not a valid PDB ID"):
        fetch_pdb_text("nope", client=Down())


def test_ligand_smiles_uniprot_and_chembl(fake_http: FakeHttp) -> None:
    assert fetch_ligand_smiles("TOL", fake_http) == "Cc1ccccc1"
    assert fetch_uniprot_ids("1ABC", fake_http) == ["P00001"]
    actives = fetch_chembl_actives("P00001", min_pchembl=6.5, client=fake_http)
    smiles = [a.smiles for a in actives]
    assert smiles == sorted(
        smiles, key=lambda s: -next(a.pchembl for a in actives if a.smiles == s)
    )
    assert len(smiles) == len(set(smiles)) == 4  # Deduplicated; invalid SMILES dropped.
    assert actives[0].pchembl == 8.5  # Best value kept for the duplicate.


def test_chembl_failure_raises_lookup_failed() -> None:
    with pytest.raises(LookupFailed):
        fetch_chembl_actives("P00001", client=FakeHttp(fail_chembl=True))


class _Chemcomp:
    def __init__(self, descriptor: dict[str, str]) -> None:
        self.descriptor = descriptor

    def get(self, url: str) -> bytes:
        import json

        return json.dumps({"rcsb_chem_comp_descriptor": self.descriptor}).encode()


def test_chemcomp_smiles_matches_real_api_capitalisation_and_prefers_stereo() -> None:
    both = _Chemcomp({"SMILES": "CC(N)C(=O)O", "SMILES_stereo": "C[C@H](N)C(=O)O"})
    assert fetch_ligand_smiles("ALA", both) == "C[C@H](N)C(=O)O"
    assert fetch_ligand_smiles("ALA", _Chemcomp({"SMILES": "CCO"})) == "CCO"
    # Lower-case spelling keeps working.
    assert fetch_ligand_smiles("ALA", _Chemcomp({"smiles": "CCO"})) == "CCO"


def test_chemcomp_without_a_valid_smiles_raises_lookup_failed() -> None:
    with pytest.raises(LookupFailed):
        fetch_ligand_smiles("XXX", _Chemcomp({"InChI": "InChI=1S/..."}))
    with pytest.raises(LookupFailed):
        fetch_ligand_smiles("XXX", _Chemcomp({"SMILES": "not_a_smiles"}))
