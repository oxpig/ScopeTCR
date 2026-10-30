"""
Tests for source-protein annotation.

These use the proteome bundled in the package, so they need no artifacts and
no files outside the repository.
"""

import pandas as pd
import pytest

from scopetcr.provenance import (
    DEFAULT_PROTEOME,
    PROVENANCE_COLUMNS,
    annotate_peptides,
    find_source_proteins,
    parse_proteome,
    peptide_protein_map,
)

# Reference peptides with known provenance.
MART1   = "AAGIGILTV"   # MLANA, one protein
NYESO   = "SLLMWITQC"   # CTAG1A, one protein
OLFACT  = "MLNPLIYSL"   # dozens of olfactory receptor paralogs
REPEATS = "RLCEQEERL"   # occurs several times inside single proteins
TAX     = "LLFGYPVYV"   # HTLV-1 Tax, absent from the human proteome

ALL_PEPTIDES = [MART1, NYESO, OLFACT, REPEATS, TAX]


@pytest.fixture(scope="module")
def annotated():
    """Annotate every reference peptide in one scan."""
    return annotate_peptides(pd.DataFrame({"train_sequence": ALL_PEPTIDES}))


@pytest.fixture(scope="module")
def row(annotated):
    return lambda pep: annotated.loc[
        annotated.train_sequence == pep
    ].iloc[0]


# ------------------------------------------------------------------ #
# Proteome file
# ------------------------------------------------------------------ #

def test_proteome_ships_with_the_package():
    assert DEFAULT_PROTEOME.exists(), "bundled proteome missing from the package"


def test_parse_proteome_reads_gzip():
    proteins = parse_proteome()
    assert len(proteins) == 20418
    accession, gene, sequence = proteins[0]
    assert accession and gene and sequence
    assert set(sequence) <= set("ACDEFGHIKLMNPQRSTVWYXBZUO")


# ------------------------------------------------------------------ #
# Lookup
# ------------------------------------------------------------------ #

def test_known_peptide_maps_to_expected_protein():
    hits = find_source_proteins([MART1])[MART1]
    assert len(hits) == 1
    assert hits[0]["gene"] == "MLANA"
    assert hits[0]["uniprot"] == "Q16655"
    assert hits[0]["position"] == 27


def test_position_is_one_based_and_correct():
    """The reported position must actually contain the peptide."""
    proteins = {a: s for a, _, s in parse_proteome()}
    hit = find_source_proteins([NYESO])[NYESO][0]
    seq = proteins[hit["uniprot"]]
    start = hit["position"] - 1
    assert seq[start: start + 9] == NYESO


def test_absent_peptide_is_simply_missing():
    assert TAX not in find_source_proteins([TAX])


def test_non_9mers_are_ignored():
    assert find_source_proteins(["SHORT", "WAYTOOLONGPEPTIDE", ""]) == {}


def test_empty_input_returns_empty():
    assert find_source_proteins([]) == {}


# ------------------------------------------------------------------ #
# Annotation columns
# ------------------------------------------------------------------ #

def test_all_columns_added(annotated):
    for column in PROVENANCE_COLUMNS:
        assert column in annotated.columns


def test_single_protein_peptide(row):
    r = row(MART1)
    assert r.source_gene == "MLANA"
    assert r.source_uniprot == "Q16655"
    assert r.source_position == "27"
    assert r.n_source_proteins == 1
    assert r.proteome_match == "yes"


def test_multi_protein_peptide(row):
    r = row(OLFACT)
    assert r.n_source_proteins > 1
    assert r.proteome_match == "yes"
    assert all(g.startswith("OR") for g in r.source_gene.split(";"))


def test_list_columns_stay_aligned(row):
    """Gene, accession and position lists must be parallel."""
    for pep in (MART1, OLFACT, REPEATS):
        r = row(pep)
        n = r.n_source_proteins
        assert len(r.source_gene.split(";")) == n
        assert len(r.source_uniprot.split(";")) == n
        assert len(r.source_position.split(";")) == n


def test_repeats_collapse_to_distinct_proteins(row):
    """
    A peptide occurring several times in one protein is reported once per
    protein, so n_source_proteins counts proteins and not occurrences.
    """
    occurrences = find_source_proteins([REPEATS])[REPEATS]
    distinct = {o["uniprot"] for o in occurrences}
    assert len(occurrences) > len(distinct), "fixture no longer has intra-protein repeats"
    assert row(REPEATS).n_source_proteins == len(distinct)


def test_unmatched_peptide_is_reported_not_dropped(row):
    r = row(TAX)
    assert r.proteome_match == "no"
    assert r.n_source_proteins == 0
    assert r.source_gene == ""
    assert r.source_uniprot == ""


def test_annotation_preserves_row_count_and_order(annotated):
    assert list(annotated.train_sequence) == ALL_PEPTIDES


def test_missing_sequence_column_raises():
    with pytest.raises(KeyError):
        annotate_peptides(pd.DataFrame({"other": ["AAGIGILTV"]}))


def test_custom_sequence_column_name():
    df = annotate_peptides(pd.DataFrame({"pep": [MART1]}), seq_col="pep")
    assert df.loc[0, "source_gene"] == "MLANA"


# ------------------------------------------------------------------ #
# Long-form map
# ------------------------------------------------------------------ #

def test_long_form_map_has_one_row_per_occurrence():
    hits = find_source_proteins([MART1, OLFACT, REPEATS])
    expected = sum(len(v) for v in hits.values())
    mapping = peptide_protein_map([MART1, OLFACT, REPEATS])
    assert len(mapping) == expected
    assert list(mapping.columns) == ["peptide", "uniprot", "gene", "position"]


def test_long_form_map_excludes_unmatched():
    mapping = peptide_protein_map([MART1, TAX])
    assert TAX not in set(mapping.peptide)
    assert MART1 in set(mapping.peptide)


def test_long_form_map_is_deterministic():
    a = peptide_protein_map([OLFACT, MART1])
    b = peptide_protein_map([MART1, OLFACT])
    pd.testing.assert_frame_equal(a, b)
