"""Network lookups: RCSB PDB structures/metadata and ChEMBL known actives.

All functions go through an :class:`HttpClient` so tests (and offline mode) can inject
a fake. Failures of *optional* lookups raise :class:`LookupFailed`, which callers turn
into warnings; only the structure download itself is fatal.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rdkit import Chem, rdBase

from opendenovo.structure.prepare import StructureError, normalize_pdb_id

logger = logging.getLogger(__name__)

RCSB_FILES = "https://files.rcsb.org/download"
RCSB_DATA = "https://data.rcsb.org/rest/v1/core"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
USER_AGENT = "opendenovo"


class LookupFailed(RuntimeError):
    """An optional remote lookup failed (network down, unknown ID, bad payload)."""


class HttpClient(Protocol):
    def get(self, url: str) -> bytes: ...


class UrllibClient:
    """Minimal HTTP GET with timeout and bounded retries."""

    def __init__(self, timeout: float = 30.0, retries: int = 2) -> None:
        self.timeout = timeout
        self.retries = retries

    def get(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 401, 403, 404):  # Retrying cannot help.
                    raise LookupFailed(f"HTTP {exc.code} for {url}") from exc
                last = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
            time.sleep(min(2.0, 0.5 * (attempt + 1)))
        raise LookupFailed(f"Request failed for {url}: {last}")


def _get_json(client: HttpClient, url: str) -> Any:
    try:
        return json.loads(client.get(url))
    except json.JSONDecodeError as exc:
        raise LookupFailed(f"Invalid JSON from {url}") from exc


def fetch_pdb_text(
    pdb_id: str,
    cache_dir: Path | None = None,
    client: HttpClient | None = None,
) -> tuple[str, str]:
    """Download (or read from cache) a PDB file. Returns ``(text, source)``.

    Raises :class:`StructureError` when the entry cannot be obtained, because nothing
    useful can happen without the structure.
    """
    pdb_id = normalize_pdb_id(pdb_id)
    cached = (cache_dir / f"{pdb_id}.pdb") if cache_dir is not None else None
    if cached is not None and cached.is_file() and cached.stat().st_size > 0:
        return cached.read_text(encoding="utf-8", errors="ignore"), f"cache:{cached}"

    http = client or UrllibClient()
    url = f"{RCSB_FILES}/{pdb_id}.pdb"
    try:
        text = http.get(url).decode("utf-8", errors="ignore")
    except LookupFailed as exc:
        raise StructureError(
            f"Could not download {pdb_id} from RCSB ({exc}). Check the ID and your "
            "network connection, or pass a local PDB file instead."
        ) from exc
    if "ATOM" not in text:
        raise StructureError(f"RCSB returned no coordinates for {pdb_id}.")
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    return text, url


def fetch_entry_title(pdb_id: str, client: HttpClient | None = None) -> str:
    data = _get_json(client or UrllibClient(), f"{RCSB_DATA}/entry/{pdb_id.upper()}")
    return str(data.get("struct", {}).get("title", "")).strip()


def fetch_ligand_smiles(comp_id: str, client: HttpClient | None = None) -> str:
    """Chemical-component SMILES (bond orders) for a PDB ligand residue name."""
    data = _get_json(
        client or UrllibClient(), f"{RCSB_DATA}/chemcomp/{comp_id.upper()}"
    )
    # RCSB spells these keys "SMILES" / "SMILES_stereo"; match case-insensitively so a
    # change of capitalisation on their side cannot silently disable the lookup.
    raw = data.get("rcsb_chem_comp_descriptor", {}) or {}
    descriptors = {str(k).lower(): v for k, v in raw.items()}
    for key in ("smiles_stereo", "smiles"):
        value = descriptors.get(key)
        if value:
            with rdBase.BlockLogs():
                valid = Chem.MolFromSmiles(str(value)) is not None
            if valid:
                return str(value)
    raise LookupFailed(f"No usable SMILES for component {comp_id}")


def fetch_uniprot_ids(
    pdb_id: str, client: HttpClient | None = None, max_entities: int = 8
) -> list[str]:
    """UniProt accessions of the polymer entities in an entry."""
    http = client or UrllibClient()
    pdb_id = pdb_id.upper()
    accessions: list[str] = []
    for entity in range(1, max_entities + 1):
        try:
            data = _get_json(http, f"{RCSB_DATA}/polymer_entity/{pdb_id}/{entity}")
        except LookupFailed:
            break  # Past the last entity.
        ids = data.get("rcsb_polymer_entity_container_identifiers", {}) or {}
        for ref in ids.get("reference_sequence_identifiers", []) or []:
            if ref.get("database_name") == "UniProt":
                acc = ref.get("database_accession")
                if acc and acc not in accessions:
                    accessions.append(str(acc))
    if not accessions:
        raise LookupFailed(f"No UniProt mapping found for {pdb_id}")
    return accessions


@dataclass(slots=True)
class KnownActive:
    smiles: str
    pchembl: float
    chembl_id: str


def fetch_chembl_actives(
    uniprot_id: str,
    min_pchembl: float = 6.5,
    max_compounds: int = 200,
    client: HttpClient | None = None,
) -> list[KnownActive]:
    """Potent measured actives for a UniProt target from ChEMBL (best pChEMBL first)."""
    http = client or UrllibClient(timeout=60.0)
    target_url = f"{CHEMBL_API}/target.json?" + urllib.parse.urlencode(
        {"target_components__accession": uniprot_id, "limit": 20}
    )
    targets = _get_json(http, target_url).get("targets", [])
    single = [t for t in targets if t.get("target_type") == "SINGLE PROTEIN"]
    if not (single or targets):
        raise LookupFailed(f"No ChEMBL target for UniProt {uniprot_id}")
    target_id = (single or targets)[0]["target_chembl_id"]

    best: dict[str, KnownActive] = {}
    url: str | None = f"{CHEMBL_API}/activity.json?" + urllib.parse.urlencode(
        {
            "target_chembl_id": target_id,
            "pchembl_value__gte": min_pchembl,
            "limit": 1000,
        }
    )
    pages = 0
    while url and pages < 5:
        payload = _get_json(http, url)
        for act in payload.get("activities", []):
            smi = act.get("canonical_smiles")
            pchembl = act.get("pchembl_value")
            if not smi or pchembl is None:
                continue
            with rdBase.BlockLogs():  # ChEMBL contains unparsable SMILES; skip quietly.
                mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol)
            value = float(pchembl)
            known = best.get(canonical)
            if known is None or value > known.pchembl:
                best[canonical] = KnownActive(
                    canonical, value, str(act.get("molecule_chembl_id", ""))
                )
        nxt = (payload.get("page_meta") or {}).get("next")
        url = f"https://www.ebi.ac.uk{nxt}" if nxt else None
        pages += 1

    ranked = sorted(best.values(), key=lambda a: a.pchembl, reverse=True)
    if not ranked:
        raise LookupFailed(f"No activities >= pChEMBL {min_pchembl} for {uniprot_id}")
    return ranked[:max_compounds]
