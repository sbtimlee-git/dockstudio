"""RCSB PDB Search API v2, Data API metadata lookup, and structure downloader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import httpx

from dockstudio.core.models import PDBHit

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_DATA_CHEMCOMP_URL = "https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}"
RCSB_FILES_URL = "https://files.rcsb.org/download/{pdb_id}.{ext}"

_TIMEOUT = 20.0

_GQL_ENTRIES_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct { title }
    rcsb_entry_info { resolution_combined }
    exptl { method }
    rcsb_accession_info { initial_release_date }
    nonpolymer_entities {
      nonpolymer_comp { chem_comp { id } }
    }
  }
}
"""


def _fetch_entries_batch(client: httpx.Client, pdb_ids: List[str]) -> List[PDBHit]:
    if not pdb_ids:
        return []
    resp = client.post(
        RCSB_GRAPHQL_URL,
        json={"query": _GQL_ENTRIES_QUERY, "variables": {"ids": [p.upper() for p in pdb_ids]}},
    )
    resp.raise_for_status()
    entries = resp.json().get("data", {}).get("entries") or []
    hits_by_id: Dict[str, PDBHit] = {}
    for entry in entries:
        if not entry:
            continue
        pid = entry.get("rcsb_id", "").upper()
        info = entry.get("rcsb_entry_info") or {}
        res_list = info.get("resolution_combined") or []
        resolution = round(float(res_list[0]), 2) if res_list else None
        exptl = entry.get("exptl") or []
        method = exptl[0].get("method", "") if exptl else ""
        rel_date = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        ligs: List[str] = []
        for np_ent in entry.get("nonpolymer_entities") or []:
            cid = ((np_ent.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id")
            if cid and cid not in ligs:
                ligs.append(cid)
        hits_by_id[pid] = PDBHit(
            pdb_id=pid,
            title=(entry.get("struct") or {}).get("title", ""),
            resolution=resolution,
            experimental_method=method,
            release_date=rel_date,
            ligands=ligs,
        )
    return [hits_by_id[p.upper()] for p in pdb_ids if p.upper() in hits_by_id]


def search_pdb(
    query: str,
    max_results: int = 15,
    max_resolution: Optional[float] = None,
) -> List[PDBHit]:
    """Search RCSB PDB by free-text keyword or exact 4-letter PDB ID."""
    q = query.strip()
    if not q:
        return []

    if len(q) == 4 and q.isalnum():
        hit = fetch_pdb_metadata(q.upper())
        if hit is not None:
            return [hit]

    nodes: List[Dict[str, Any]] = [
        {
            "type": "terminal",
            "service": "full_text",
            "parameters": {"value": q},
        }
    ]
    if max_resolution is not None:
        nodes.append(
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": float(max_resolution),
                },
            }
        )

    payload: Dict[str, Any] = {
        "query": (
            nodes[0]
            if len(nodes) == 1
            else {
                "type": "group",
                "logical_operator": "and",
                "nodes": nodes,
            }
        ),
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": max_results},
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "score", "direction": "desc"}],
        },
    }

    with httpx.Client(timeout=_TIMEOUT) as client:
        resp = client.post(RCSB_SEARCH_URL, json=payload)
        if resp.status_code == 204:
            return []
        resp.raise_for_status()
        data = resp.json()
        pdb_ids = [item["identifier"] for item in data.get("result_set", [])]
        return _fetch_entries_batch(client, pdb_ids)


def fetch_pdb_metadata(pdb_id: str) -> Optional[PDBHit]:
    """Fetch summary metadata for a single PDB entry."""
    with httpx.Client(timeout=_TIMEOUT) as client:
        hits = _fetch_entries_batch(client, [pdb_id.upper()])
        return hits[0] if hits else None


def fetch_ccd_ligand_info(comp_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (canonical_smiles, chemical_name) for an RCSB Chemical Component ID (e.g. 'MK1')."""
    url = RCSB_DATA_CHEMCOMP_URL.format(comp_id=comp_id.upper())
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return None, None
            data = resp.json()
    except Exception:
        return None, None

    name = data.get("chem_comp", {}).get("name")
    desc = data.get("rcsb_chem_comp_descriptor", {})
    smiles = (
        desc.get("SMILES_stereo")
        or desc.get("SMILES")
        or desc.get("smilesstereo")
        or desc.get("smiles")
    )
    return smiles, name


def download_structure(
    pdb_id: str,
    output_dir: str | Path,
    fmt: str = "pdb",
) -> Path:
    """Download a PDB (.pdb) or mmCIF (.cif) file from RCSB PDB (with caching)."""
    pid = pdb_id.strip().upper()
    ext = fmt.lower().lstrip(".")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pid}.{ext}"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    url = RCSB_FILES_URL.format(pdb_id=pid, ext=ext)
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(url)
        if resp.status_code == 404 and ext == "pdb":
            # Large structures may only exist as mmCIF
            ext = "cif"
            out_path = out_dir / f"{pid}.cif"
            resp = client.get(RCSB_FILES_URL.format(pdb_id=pid, ext="cif"))
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
    return out_path
