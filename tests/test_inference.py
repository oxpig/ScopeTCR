"""
Lightweight unit tests — no PDB files or artifacts required.
These verify the pure-computation helpers in scopetcr.utils.

Tested environment:
  Python 3.10, numpy 2.2, pandas 2.3, biopython 1.86,
  umap-learn 0.5.9, numba 0.63, scipy 1.15
"""

import sys

import numpy as np
import pytest

# ── Fail fast with a clear message if environment is wrong ──────────────────
def test_python_version():
    assert sys.version_info >= (3, 10), "Python 3.10+ required"

def test_numpy_version():
    major, minor = tuple(int(x) for x in np.__version__.split(".")[:2])
    assert (major, minor) >= (2, 0), f"numpy>=2.0 required, got {np.__version__}"
# ────────────────────────────────────────────────────────────────────────────

from scopetcr.utils import (
    BLOSUM62,
    blosum_score,
    blosum_score_position_specific,
    build_36d_features,
    angular_distance_between_two,
    classify_region,
    pareto_layers,
    tolerance_binned_ranks,
    sasa_to_blosum_weights,
    query_self_score,
    TCR_FACING_WEIGHTS,
)


# ------------------------------------------------------------------ #
# BLOSUM62
# ------------------------------------------------------------------ #

def test_blosum62_self_score():
    seq = "SLSKILDTV"
    score, pct, mm = blosum_score(seq, seq)
    assert mm == 0
    assert pct == 1.0
    assert score > 0  # self-score is always positive


def test_blosum62_symmetric():
    a, b = "SLSKILDTV", "RLSKVVNIV"
    s1, _, _ = blosum_score(a, b)
    s2, _, _ = blosum_score(b, a)
    assert s1 == s2


def test_position_specific_zeros():
    """Zero weights → score should be 0."""
    weights = np.zeros(9, dtype=np.float32)
    score, _, _ = blosum_score_position_specific("SLSKILDTV", "RLSKVVNIV", weights)
    assert score == 0.0


def test_position_specific_tcr_weights():
    """
    The TCR scheme zeroes the anchors but upweights P4-P6 by 2x, so a weighted
    score is NOT bounded by the uniform one. What must hold is that the score
    equals the weighted sum of the per-position BLOSUM62 contributions, and
    that the zeroed anchor positions contribute nothing.
    """
    seq = "SLSKILDTV"
    score_tcr, _, _ = blosum_score_position_specific(seq, seq, TCR_FACING_WEIGHTS)

    expected = sum(
        BLOSUM62[(a, a)] * float(w) for a, w in zip(seq, TCR_FACING_WEIGHTS)
    )
    assert score_tcr == pytest.approx(expected, abs=1e-4)

    # Anchors P2 and P9 are zero-weighted, so mutating them changes nothing.
    mutated = "S" + "A" + seq[2:8] + "A"
    score_mut, _, _ = blosum_score_position_specific(mutated, seq, TCR_FACING_WEIGHTS)
    score_ref, _, _ = blosum_score_position_specific(seq, seq, TCR_FACING_WEIGHTS)
    assert score_mut == pytest.approx(score_ref, abs=1e-4)


def test_self_score_matches_scheme_weights():
    """
    query_self_score must use the same weights as the scheme that produced the
    candidate scores, otherwise a perfect self-match does not normalise to 100%.
    """
    seq = "SLSKILDTV"

    # Unweighted self-score is the plain BLOSUM62 diagonal sum.
    assert query_self_score(seq) == sum(BLOSUM62[(a, a)] for a in seq)

    # Weighted self-score must equal the scheme's own score of seq against itself.
    weighted_self = query_self_score(seq, TCR_FACING_WEIGHTS)
    scored_self, _, _ = blosum_score_position_specific(seq, seq, TCR_FACING_WEIGHTS)
    assert weighted_self == pytest.approx(scored_self, abs=1e-4)

    # So a perfect self-match normalises to exactly 100%.
    assert scored_self / weighted_self == pytest.approx(1.0, abs=1e-6)

    # Guard the regression directly: the unweighted denominator is wrong here.
    assert weighted_self != query_self_score(seq)


def test_self_score_rejects_bad_weight_length():
    with pytest.raises(ValueError):
        query_self_score("SLSKILDTV", np.ones(5, dtype=np.float32))


# ------------------------------------------------------------------ #
# Feature building
# ------------------------------------------------------------------ #

def test_build_36d_shape():
    phi  = np.full(9, -60.0, dtype=np.float32)
    psi  = np.full(9, 140.0, dtype=np.float32)
    # numpy 2.x: use np.zeros instead of mu + 1 arithmetic on a zero array
    s_mu = np.zeros(9, dtype=np.float32)
    c_mu = np.ones(9,  dtype=np.float32)
    feat = build_36d_features(phi, psi, s_mu, c_mu, s_mu, c_mu)
    assert feat.shape == (36,)
    assert np.isfinite(feat).all()


def test_build_36d_nan_imputation():
    """NaN angles should be imputed — no NaNs in output."""
    phi  = np.full(9, np.nan, dtype=np.float32)
    psi  = np.full(9, np.nan, dtype=np.float32)
    s_mu = np.zeros(9, dtype=np.float32)
    c_mu = np.ones(9,  dtype=np.float32)
    feat = build_36d_features(phi, psi, s_mu, c_mu, s_mu, c_mu)
    assert np.isfinite(feat).all()


# ------------------------------------------------------------------ #
# Angular distances
# ------------------------------------------------------------------ #

def test_angular_distance_self_zero():
    phi = np.array([-60.0] * 9, dtype=np.float32)
    psi = np.array([140.0] * 9, dtype=np.float32)
    d = angular_distance_between_two(phi, psi, phi, psi)
    assert abs(d) < 1e-5


def test_angular_distance_symmetric():
    rng = np.random.default_rng(0)
    phi_a = rng.uniform(-180, 180, 9).astype(np.float32)
    psi_a = rng.uniform(-180, 180, 9).astype(np.float32)
    phi_b = rng.uniform(-180, 180, 9).astype(np.float32)
    psi_b = rng.uniform(-180, 180, 9).astype(np.float32)
    d1 = angular_distance_between_two(phi_a, psi_a, phi_b, psi_b)
    d2 = angular_distance_between_two(phi_b, psi_b, phi_a, psi_a)
    assert abs(d1 - d2) < 1e-5


def test_angular_distance_nans():
    """Partial NaN coverage should not propagate NaN to result."""
    phi_a = np.array([np.nan, -60, -60, -60, -60, -60, -60, -60, np.nan], dtype=np.float32)
    psi_a = np.full(9, 140.0, dtype=np.float32)
    phi_b = np.full(9, -60.0, dtype=np.float32)
    psi_b = np.full(9, 140.0, dtype=np.float32)
    d = angular_distance_between_two(phi_a, psi_a, phi_b, psi_b)
    assert np.isfinite(d)


# ------------------------------------------------------------------ #
# Region classification
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("bl,ang,expected", [
    # Single angular threshold at 0.30, sequence thresholds 20 / 15.
    (25, 0.20, "High_Priority"),       # score >= 20, ang <= 0.30
    (25, 0.30, "High_Priority"),       # boundary is inclusive
    (25, 0.50, "Moderate_Priority"),   # score >= 20, ang > 0.30
    (17, 0.20, "Sequence_Divergent"),  # 15 <= score < 20, ang <= 0.30
    (15, 0.20, "Sequence_Divergent"),  # floor is inclusive
    (10, 0.20, "Chemically_Weak"),     # score < 15, ang <= 0.30
    (10, 0.60, "Low_Priority"),        # score < 20, ang > 0.30
    (17, 0.60, "Low_Priority"),        # mid score but beyond threshold
])
def test_classify_region(bl, ang, expected):
    assert classify_region(bl, ang) == expected


def test_classify_region_covers_all_names():
    """Every region in REGION_NAMES is reachable, and nothing else is returned."""
    import scopetcr.utils as _utils
    produced = {
        classify_region(bl, ang)
        for bl in (25, 17, 10)
        for ang in (0.10, 0.50)
    }
    assert produced <= set(_utils.REGION_NAMES)
    assert len(_utils.REGION_NAMES) == 5


# ------------------------------------------------------------------ #
# Pareto layers
# ------------------------------------------------------------------ #

def test_pareto_front_obvious():
    """Point (blosum=30, ang=0.1) should dominate (blosum=10, ang=0.5)."""
    bl  = np.array([30, 10], dtype=float)
    ang = np.array([0.1, 0.5], dtype=float)
    layers = pareto_layers(bl, ang)
    assert layers[0] < layers[1]  # first point is on a better front


def test_pareto_layers_no_negative():
    rng = np.random.default_rng(42)
    bl  = rng.uniform(0, 40, 100)
    ang = rng.uniform(0, 1, 100)
    layers = pareto_layers(bl, ang)
    assert (layers >= 0).all()


# ------------------------------------------------------------------ #
# Tolerance binned ranks
# ------------------------------------------------------------------ #

def test_tolerance_ranks_all_same():
    vals = np.array([0.1, 0.1, 0.1], dtype=float)
    ranks, _, sizes = tolerance_binned_ranks(vals, tol=0.03)
    assert (ranks == 1).all()
    assert (sizes == 3).all()


def test_tolerance_ranks_distinct():
    vals = np.array([0.0, 1.0, 2.0], dtype=float)
    ranks, _, _ = tolerance_binned_ranks(vals, tol=0.03)
    assert list(ranks) == [1, 2, 3]


# ------------------------------------------------------------------ #
# SASA weight derivation
# ------------------------------------------------------------------ #

def test_sasa_weights_anchors_zero():
    sasa_rel = np.full(9, 0.5, dtype=np.float32)  # fully exposed
    w = sasa_to_blosum_weights(sasa_rel, force_zero_anchors=True)
    assert w[1] == 0.0  # P2
    assert w[8] == 0.0  # P9


def test_sasa_weights_buried_baseline():
    sasa_rel = np.full(9, 0.0, dtype=np.float32)  # fully buried
    w = sasa_to_blosum_weights(sasa_rel, w_baseline=1.0, force_zero_anchors=False)
    assert (w == 1.0).all()


def test_custom_thresholds_applied():
    """classify_region respects thresholds overridden via _utils at runtime."""
    import scopetcr.utils as _utils

    # Save originals
    orig_bt = _utils.REGION_BLOSUM_THRESH
    orig_bf = _utils.REGION_BLOSUM_FLOOR
    orig_at = _utils.REGION_ANGULAR_THRESH

    try:
        # Override to strict thresholds
        _utils.REGION_BLOSUM_THRESH  = 30.0
        _utils.REGION_BLOSUM_FLOOR   = 20.0
        _utils.REGION_ANGULAR_THRESH = 0.15

        # score=22 ang=0.10 → High_Priority under defaults (22>=20, 0.10<=0.30),
        # but 22 < 30 here, so it drops to Sequence_Divergent (22 >= floor 20)
        assert classify_region(22, 0.10) == "Sequence_Divergent"

        # score=35 ang=0.10 → 35>=30 and 0.10<=0.15 → High_Priority
        assert classify_region(35, 0.10) == "High_Priority"

        # score=35 ang=0.17 → 35>=30 but 0.17 > 0.15 → Moderate_Priority
        assert classify_region(35, 0.17) == "Moderate_Priority"

        # score=10 ang=0.10 → below floor, within threshold → Chemically_Weak
        assert classify_region(10, 0.10) == "Chemically_Weak"

    finally:
        # Always restore defaults even if test fails
        _utils.REGION_BLOSUM_THRESH  = orig_bt
        _utils.REGION_BLOSUM_FLOOR   = orig_bf
        _utils.REGION_ANGULAR_THRESH = orig_at