"""
End-to-end tests for scopetcr.score_custom.

These need no training artifacts: score_custom works purely from the supplied
PDB structures, which makes it cheap enough to run on every CI push.
"""

from pathlib import Path

import numpy as np
import pytest

import scopetcr.utils as _utils
from scopetcr.score_custom import (
    build_candidate_table,
    collect_pdbs,
    parse_peptide,
    score_custom,
)

FIXTURES = Path(__file__).parent / "fixtures"
TARGET   = FIXTURES / "AAGIGILTV.pdb"
CANDS    = [FIXTURES / n for n in ("FLIGWTSSV.pdb", "ILTEEGLLL.pdb", "LLVDQPFTL.pdb")]

pytestmark = pytest.mark.skipif(
    not TARGET.exists(), reason="PDB fixtures not available"
)


# ------------------------------------------------------------------ #
# Structure parsing
# ------------------------------------------------------------------ #

def test_parse_peptide_extracts_sequence_and_angles():
    p = parse_peptide(TARGET)
    assert p["seq"] == "AAGIGILTV"
    assert p["phi"].shape == (9,)
    assert p["psi"].shape == (9,)
    assert p["cb_dir"].shape == (9, 3)
    assert p["cb_valid"].shape == (9,)


def test_parse_peptide_glycine_gets_pseudo_cb():
    """AAGIGILTV has Gly at P3 and P5; both must still yield a CB direction."""
    p = parse_peptide(TARGET)
    assert p["seq"][2] == "G" and p["seq"][4] == "G"
    assert p["cb_valid"][2] and p["cb_valid"][4]
    assert p["cb_valid"].all()


def test_cb_directions_are_unit_vectors():
    p = parse_peptide(TARGET)
    norms = np.linalg.norm(p["cb_dir"][p["cb_valid"]], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_parse_peptide_rejects_missing_file():
    with pytest.raises(Exception):
        parse_peptide(FIXTURES / "does_not_exist.pdb")


def test_collect_pdbs_expands_directory_and_files():
    from_dir = collect_pdbs([FIXTURES])
    assert len(from_dir) == 4
    from_files = collect_pdbs(CANDS)
    assert len(from_files) == 3
    assert all(p.suffix == ".pdb" for p in from_dir)


# ------------------------------------------------------------------ #
# Candidate table
# ------------------------------------------------------------------ #

def test_target_always_present_as_self_comparison():
    target = parse_peptide(TARGET)
    cands  = [parse_peptide(p) for p in CANDS]
    df = build_candidate_table(target, cands)

    assert len(df) == len(cands) + 1
    assert df["is_target"].sum() == 1

    row = df[df["is_target"]].iloc[0]
    assert row["train_sequence"] == "AAGIGILTV"
    assert row["angular_dist_to_query"] == pytest.approx(0.0, abs=1e-9)


def test_candidate_angular_distances_are_positive_and_finite():
    target = parse_peptide(TARGET)
    cands  = [parse_peptide(p) for p in CANDS]
    df = build_candidate_table(target, cands)
    other = df[~df["is_target"]]["angular_dist_to_query"]
    assert np.isfinite(other).all()
    assert (other > 0).all()


def test_self_comparison_has_maximal_cb_similarity():
    target = parse_peptide(TARGET)
    cands  = [parse_peptide(p) for p in CANDS]
    df = build_candidate_table(target, cands)
    self_sim  = df[df["is_target"]]["cb_sim"].iloc[0]
    other_max = df[~df["is_target"]]["cb_sim"].max()
    assert self_sim == pytest.approx(1.0, abs=1e-5)
    assert self_sim >= other_max


# ------------------------------------------------------------------ #
# End to end
# ------------------------------------------------------------------ #

@pytest.fixture
def standard_run(tmp_path):
    return score_custom(
        target_pdb=TARGET,
        candidate_paths=[str(p) for p in CANDS],
        output_dir=tmp_path,
        blosum_scheme="standard",
        plot_dpi=50,
    )


def test_score_custom_summary(standard_run):
    assert standard_run["target_sequence"] == "AAGIGILTV"
    assert standard_run["n_candidates"] == 3
    assert standard_run["skipped"] == []


def test_score_custom_writes_exactly_five_regions(tmp_path):
    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    region_dir = (tmp_path / "candidates_pareto_blosum"
                  / "region_split_with_plots" / TARGET.stem)
    written = sorted(p.stem for p in region_dir.glob("*.csv"))
    assert written == sorted(_utils.REGION_NAMES)


def test_score_custom_writes_plot(tmp_path):
    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    plot = (tmp_path / "candidates_pareto_blosum" / "region_split_with_plots"
            / "plots" / f"mimic_prioritisation_{TARGET.stem}.png")
    assert plot.exists() and plot.stat().st_size > 0


def test_target_lands_in_high_priority(tmp_path):
    """The target scores against itself, so it must be High_Priority."""
    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    import pandas as pd
    hp = pd.read_csv(tmp_path / "candidates_pareto_blosum"
                     / "region_split_with_plots" / TARGET.stem / "High_Priority.csv")
    assert "AAGIGILTV" in hp["train_sequence"].values


def test_every_candidate_assigned_exactly_one_region(tmp_path):
    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    import pandas as pd
    region_dir = (tmp_path / "candidates_pareto_blosum"
                  / "region_split_with_plots" / TARGET.stem)
    total = sum(len(pd.read_csv(region_dir / f"{r}.csv"))
                for r in _utils.REGION_NAMES)
    assert total == len(CANDS) + 1   # candidates plus the target row


def test_all_schemes_run(tmp_path):
    res = score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                       output_dir=tmp_path, blosum_scheme="all", plot_dpi=50)
    assert set(res["results"]) == {"standard", "tcr", "sasa", "physchem"}


def test_scheme_set_accepted_like_run(tmp_path):
    res = score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                       output_dir=tmp_path, blosum_scheme={"standard", "tcr"},
                       plot_dpi=50)
    assert set(res["results"]) == {"standard", "tcr"}


def test_unknown_scheme_rejected(tmp_path):
    with pytest.raises(ValueError):
        score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                     output_dir=tmp_path, blosum_scheme="nonsense")


def test_no_candidates_rejected(tmp_path):
    with pytest.raises(ValueError):
        score_custom(target_pdb=TARGET, candidate_paths=[str(tmp_path)],
                     output_dir=tmp_path / "out", blosum_scheme="standard")


def test_custom_angular_threshold_changes_assignment(tmp_path):
    """A threshold of 0 pushes every real candidate out of the <=AT regions."""
    orig = _utils.REGION_ANGULAR_THRESH
    try:
        score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                     output_dir=tmp_path, blosum_scheme="standard",
                     angular_thresh=0.0, plot_dpi=50)
        import pandas as pd
        region_dir = (tmp_path / "candidates_pareto_blosum"
                      / "region_split_with_plots" / TARGET.stem)
        # Only the target sits at angular distance 0, so nothing else can be
        # High_Priority, Sequence_Divergent or Chemically_Weak.
        near = sum(len(pd.read_csv(region_dir / f"{r}.csv"))
                   for r in ("High_Priority", "Sequence_Divergent", "Chemically_Weak"))
        assert near == 1
    finally:
        _utils.REGION_ANGULAR_THRESH = orig


# ------------------------------------------------------------------ #
# Source-protein annotation reaching the output
# ------------------------------------------------------------------ #

def test_provenance_columns_reach_region_csvs(tmp_path):
    """Annotation is applied once upstream, so every region CSV must carry it."""
    import pandas as pd
    from scopetcr.provenance import PROVENANCE_COLUMNS

    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    region_dir = (tmp_path / "candidates_pareto_blosum"
                  / "region_split_with_plots" / TARGET.stem)
    for region in _utils.REGION_NAMES:
        cols = pd.read_csv(region_dir / f"{region}.csv").columns
        for column in PROVENANCE_COLUMNS:
            assert column in cols, f"{column} missing from {region}.csv"


def test_provenance_columns_reach_every_scheme(tmp_path):
    import pandas as pd
    from scopetcr.provenance import PROVENANCE_COLUMNS

    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="all", plot_dpi=50)

    for subdir in tmp_path.glob("candidates_pareto_*"):
        csv = subdir / f"{TARGET.stem}_candidates.csv"
        cols = pd.read_csv(csv).columns
        for column in PROVENANCE_COLUMNS:
            assert column in cols, f"{column} missing from {subdir.name}"


def test_target_annotated_with_its_source_protein(tmp_path):
    """AAGIGILTV is the MART-1 epitope and must resolve to MLANA."""
    import pandas as pd

    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    df = pd.read_csv(tmp_path / "candidates_pareto_blosum"
                     / f"{TARGET.stem}_candidates.csv")
    target_row = df[df.train_sequence == "AAGIGILTV"].iloc[0]
    assert target_row.source_gene == "MLANA"
    assert target_row.source_uniprot == "Q16655"
    assert target_row.proteome_match == "yes"


def test_side_mapping_file_written(tmp_path):
    import pandas as pd

    score_custom(target_pdb=TARGET, candidate_paths=[str(p) for p in CANDS],
                 output_dir=tmp_path, blosum_scheme="standard", plot_dpi=50)

    mapping = tmp_path / f"{TARGET.stem}_peptide_protein_map.csv"
    assert mapping.exists()
    df = pd.read_csv(mapping)
    assert list(df.columns) == ["peptide", "uniprot", "gene", "position"]
    assert "AAGIGILTV" in set(df.peptide)
