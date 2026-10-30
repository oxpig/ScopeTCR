"""
scopetcr/provenance.py
----------------------
Map 9-mer peptides back to the human proteins they occur in.

ScopeTCR reports peptides, not where they came from. A 9-mer is just a sliding
window over a protein sequence, so the source can always be recovered by
scanning the proteome, regardless of how the peptide set was originally built.

The bundled proteome is the canonical reviewed human set from UniProt
(SwissProt, 20,418 entries, no isoforms). Scanning it costs about a second and
is dominated by reading the file rather than by the number of peptides looked
up, so annotation happens at output time and needs no precomputed table.

Most peptides resolve to exactly one protein. A small tail occurs in several
members of a paralog family (olfactory receptors, protocadherins, zinc
fingers), so the summary columns are semicolon-joined and a long-form mapping
is written alongside for the cases that need detail.
"""

from __future__ import annotations

import gzip
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

# Shipped inside the package, so provenance does not depend on the artifact
# bundle being present or on network access.
DEFAULT_PROTEOME = Path(__file__).parent / "data" / "human_proteome.fasta.gz"

PEPTIDE_LEN = 9

# Columns added to candidate tables, in output order.
PROVENANCE_COLUMNS = [
    "source_gene",
    "source_uniprot",
    "source_position",
    "n_source_proteins",
    "proteome_match",
]

_ACCESSION_RE = re.compile(r"\|([A-Za-z0-9_.-]+)\|")
_GENE_RE = re.compile(r"\bGN=(\S+)")


def _open_maybe_gzip(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "r")


def parse_proteome(path=None) -> list[tuple[str, str, str]]:
    """
    Read a UniProt FASTA into (accession, gene, sequence) triples.

    Accession and gene are taken from the header; either falls back to an empty
    string when the header does not carry it.
    """
    path = Path(path) if path is not None else DEFAULT_PROTEOME
    if not path.exists():
        raise FileNotFoundError(f"Proteome FASTA not found: {path}")

    proteins: list[tuple[str, str, str]] = []
    header: str | None = None
    chunks: list[str] = []

    def _flush():
        if header is None:
            return
        acc = _ACCESSION_RE.search(header)
        gene = _GENE_RE.search(header)
        proteins.append((
            acc.group(1) if acc else "",
            gene.group(1) if gene else "",
            "".join(chunks),
        ))

    with _open_maybe_gzip(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                _flush()
                header, chunks = line[1:], []
            elif line:
                chunks.append(line)
    _flush()
    return proteins


@lru_cache(maxsize=2)
def _cached_proteome(path_str: str) -> tuple[tuple[str, str, str], ...]:
    """Parsed proteome, cached so repeated runs in one process reparse nothing."""
    return tuple(parse_proteome(Path(path_str)))


def find_source_proteins(peptides, proteome_path=None) -> dict[str, list[dict]]:
    """
    Locate each peptide in the proteome.

    Returns {peptide: [{"uniprot", "gene", "position"}, ...]} holding every
    occurrence, including repeats within one protein. Peptides absent from the
    proteome are simply missing from the mapping.

    Cost is dominated by reading the FASTA, so looking up one peptide costs
    about the same as looking up every peptide in the training set.
    """
    wanted = {str(p) for p in peptides if isinstance(p, str) or p is not None}
    wanted = {p for p in wanted if len(p) == PEPTIDE_LEN}
    if not wanted:
        return {}

    path = Path(proteome_path) if proteome_path is not None else DEFAULT_PROTEOME
    hits: dict[str, list[dict]] = {}

    for accession, gene, sequence in _cached_proteome(str(path)):
        for i in range(len(sequence) - PEPTIDE_LEN + 1):
            window = sequence[i: i + PEPTIDE_LEN]
            if window in wanted:
                hits.setdefault(window, []).append(
                    {"uniprot": accession, "gene": gene, "position": i + 1}
                )
    return hits


def _summarise(occurrences: list[dict]) -> dict:
    """
    Collapse a peptide's occurrences into one row.

    A peptide can appear more than once inside a single protein, so entries are
    reduced to one per distinct accession at its first position. Ordering is by
    accession, which keeps the three list-valued columns aligned and the output
    reproducible.
    """
    first_by_accession: dict[str, dict] = {}
    for occ in occurrences:
        existing = first_by_accession.get(occ["uniprot"])
        if existing is None or occ["position"] < existing["position"]:
            first_by_accession[occ["uniprot"]] = occ

    ordered = [first_by_accession[a] for a in sorted(first_by_accession)]
    return {
        "source_gene": ";".join(o["gene"] for o in ordered),
        "source_uniprot": ";".join(o["uniprot"] for o in ordered),
        "source_position": ";".join(str(o["position"]) for o in ordered),
        "n_source_proteins": len(ordered),
        "proteome_match": "yes",
    }


_NO_MATCH = {
    "source_gene": "",
    "source_uniprot": "",
    "source_position": "",
    "n_source_proteins": 0,
    "proteome_match": "no",
}


def annotate_peptides(df: pd.DataFrame, seq_col: str = "train_sequence",
                      proteome_path=None) -> pd.DataFrame:
    """
    Add source-protein columns to a candidate table, in place.

    Adds the columns in PROVENANCE_COLUMNS. Peptides with no match get empty
    identifiers, a count of zero and proteome_match "no".

    A peptide absent from the canonical reviewed proteome is not proof that it
    is foreign: it may be an isoform, a polymorphism, a post-translationally
    modified form, or an unreviewed entry. The column records the lookup result
    and deliberately does not assert self versus non-self.
    """
    if seq_col not in df.columns:
        raise KeyError(f"{seq_col!r} not in dataframe columns")

    hits = find_source_proteins(df[seq_col].unique(), proteome_path=proteome_path)
    summaries = {pep: _summarise(occ) for pep, occ in hits.items()}

    for column in PROVENANCE_COLUMNS:
        df[column] = [
            summaries.get(seq, _NO_MATCH)[column] for seq in df[seq_col]
        ]
    return df


def peptide_protein_map(peptides, proteome_path=None) -> pd.DataFrame:
    """
    Long-form mapping with one row per peptide/protein occurrence.

    Complements the summary columns for the minority of peptides that occur in
    several proteins, or more than once within one protein.
    """
    hits = find_source_proteins(peptides, proteome_path=proteome_path)
    rows = [
        {
            "peptide": peptide,
            "uniprot": occ["uniprot"],
            "gene": occ["gene"],
            "position": occ["position"],
        }
        for peptide in sorted(hits)
        for occ in sorted(hits[peptide], key=lambda o: (o["uniprot"], o["position"]))
    ]
    return pd.DataFrame(rows, columns=["peptide", "uniprot", "gene", "position"])
