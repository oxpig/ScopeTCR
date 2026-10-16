"""
scopetcr/utils.py
-----------------
Pure computation helpers: geometry, BLOSUM scoring, SASA/HSE weighting,
Pareto ranking, region classification, and miscellaneous utilities.
Nothing in this file does I/O or plotting.
"""

from bisect import bisect_right
from math import degrees

import numpy as np


# ============================================================
# BLOSUM62
# ============================================================

_BLOSUM62_RAW = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _parse_blosum62(raw: str) -> dict:
    lines = [l.strip() for l in raw.strip().splitlines()]
    header = lines[0].split()
    mat = {}
    for row in lines[1:]:
        parts = row.split()
        a = parts[0]
        for b, s in zip(header, map(int, parts[1:])):
            mat[(a, b)] = s
    return mat


BLOSUM62: dict = _parse_blosum62(_BLOSUM62_RAW)

# ── Vectorised BLOSUM scoring ────────────────────────────────────────────────
# Build a 26×26 numpy matrix indexed by uppercase ASCII offset (A=0 … Z=25).
# Unknown amino acids fall back to score -4.
_ORD_A = ord("A")
BLOSUM62_MATRIX = np.full((26, 26), -4, dtype=np.int32)
for (_a, _b), _s in BLOSUM62.items():
    BLOSUM62_MATRIX[ord(_a) - _ORD_A, ord(_b) - _ORD_A] = _s


def seqs_to_idx(seqs) -> np.ndarray:
    """Convert an iterable of equal-length AA strings to a (N, L) int32 array."""
    arr = np.frombuffer(
        b"".join(s.upper().encode("ascii") for s in seqs), dtype=np.uint8
    ).reshape(len(seqs), -1)
    return (arr - _ORD_A).astype(np.int32)


def blosum_score_batch(query_seq: str, train_idx: np.ndarray) -> np.ndarray:
    """
    Vectorised BLOSUM62 score of *query_seq* against N pre-indexed sequences.

    Parameters
    ----------
    query_seq  : str           9-mer query sequence.
    train_idx  : (N, 9) int32  Pre-computed AA index array from seqs_to_idx().

    Returns
    -------
    (N,) int32 array of scores.
    """
    q_idx = np.frombuffer(query_seq.upper().encode("ascii"), dtype=np.uint8) - _ORD_A
    return BLOSUM62_MATRIX[q_idx, train_idx].sum(axis=1)


def blosum_score_position_specific_batch(
    query_seq: str, train_idx: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """
    Vectorised position-weighted BLOSUM62 score.

    Parameters
    ----------
    query_seq  : str             9-mer query sequence.
    train_idx  : (N, 9) int32    Pre-computed AA index array.
    weights    : (9,) float32    Per-position weights.

    Returns
    -------
    (N,) float32 array of weighted scores.
    """
    q_idx = np.frombuffer(query_seq.upper().encode("ascii"), dtype=np.uint8) - _ORD_A
    raw = BLOSUM62_MATRIX[q_idx, train_idx].astype(np.float32)
    return (raw * weights[np.newaxis, :]).sum(axis=1)

# TCR-facing position weights (P1-P9; anchors zeroed)
# Default based on general HLA-A*02:01 TCR contact literature.
# Users can override these via --tcr_weights in the CLI.
TCR_FACING_WEIGHTS = np.array(
    [0.0, 0.0, 0.4, 2.0, 2.0, 2.0, 1.5, 0.8, 0.0], dtype=np.float32
)


# ============================================================
# Atchley physicochemical factors
# ============================================================
# Five principal components of 494 physicochemical AA properties.
# Source: Atchley et al. (2005) PNAS 102(18):6395-6400.
# F1: polarity / charge; F2: secondary structure propensity;
# F3: molecular volume; F4: codon diversity; F5: electrostatic charge.
_ATCHLEY_RAW = {
    "A": (-0.591, -1.302, -0.733,  1.570, -0.146),
    "C": (-1.343,  0.465, -0.862, -1.020, -0.255),
    "D": ( 1.050,  0.302, -3.656, -0.259, -1.771),
    "E": ( 1.357, -1.453,  1.477,  0.113, -0.837),
    "F": (-1.006, -0.590,  1.891, -0.397,  0.412),
    "G": (-0.384,  1.652,  1.330,  1.045,  2.064),
    "H": ( 0.336, -0.417, -1.673, -1.474, -0.078),
    "I": (-1.239, -0.547,  2.131,  0.393,  0.816),
    "K": ( 1.831, -0.561,  0.533, -0.277,  1.648),
    "L": (-1.019, -0.987, -1.505,  1.266, -0.912),
    "M": (-0.663, -1.524,  2.219, -1.005,  1.212),
    "N": ( 0.945,  0.828,  1.299, -0.169,  0.933),
    "P": ( 0.189,  2.081, -1.628,  0.421, -1.392),
    "Q": ( 0.931, -0.179, -3.005, -0.503, -1.853),
    "R": ( 1.538, -0.055,  1.502,  0.440,  2.897),
    "S": (-0.228,  1.399, -4.760,  0.670, -2.647),
    "T": (-0.032,  0.326,  2.213,  0.908,  1.313),
    "V": (-1.337, -0.279, -0.544,  1.242, -1.262),
    "W": (-0.595,  0.009,  0.672, -2.128, -0.184),
    "Y": ( 0.260,  0.830,  3.097, -0.838,  1.512),
}

# (26, 5) float32 — indexed by uppercase ASCII offset; unknowns → zeros
ATCHLEY_MATRIX = np.zeros((26, 5), dtype=np.float32)
for _aa, _fac in _ATCHLEY_RAW.items():
    ATCHLEY_MATRIX[ord(_aa) - _ORD_A] = _fac

# (26, 26) float32 — precomputed pairwise Euclidean distances in Atchley space
_diff = ATCHLEY_MATRIX[:, None, :] - ATCHLEY_MATRIX[None, :, :]   # (26,26,5)
ATCHLEY_DIST_MATRIX = np.sqrt((_diff ** 2).sum(axis=-1)).astype(np.float32)

# Scaling constants: map distance → score so that identical AAs score ~5
# (close to median BLOSUM62 diagonal) and max-distance AAs score ~ -4.
_ATCHLEY_MAX_DIST = float(ATCHLEY_DIST_MATRIX.max())
ATCHLEY_SCORE_OFFSET = 5.0
ATCHLEY_SCORE_SCALE  = 9.0 / max(_ATCHLEY_MAX_DIST, 1e-6)   # ~1.3


def physicochemical_score_batch(
    query_seq: str, train_idx: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """
    Vectorised position-weighted physicochemical similarity score using
    Atchley (2005) 5-factor representation.

    Per-position score = ATCHLEY_SCORE_OFFSET - ATCHLEY_SCORE_SCALE * d(a, b),
    where d is the Euclidean distance in 5-D Atchley space.
    Identical residues score ~5; maximally different residues score ~ -4.

    Parameters
    ----------
    query_seq  : str             9-mer query sequence.
    train_idx  : (N, 9) int32    Pre-computed AA index array from seqs_to_idx().
    weights    : (9,) float32    Per-position weights (same convention as BLOSUM schemes).

    Returns
    -------
    (N,) float32 array of weighted physicochemical scores.
    """
    q_idx = np.frombuffer(query_seq.upper().encode("ascii"), dtype=np.uint8) - _ORD_A
    dist  = ATCHLEY_DIST_MATRIX[q_idx, train_idx]                  # (N, 9)
    raw   = ATCHLEY_SCORE_OFFSET - ATCHLEY_SCORE_SCALE * dist      # (N, 9)
    return (raw * weights[np.newaxis, :]).sum(axis=1).astype(np.float32)

# Max accessible surface area per AA (Tien et al. 2013, GXG tripeptide)
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# 3-letter → 1-letter residue map
RES3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}

# Known cross-reactive peptides per target (experimental literature)
KNOWN_XR_MAP = {
    "YIGEVLVSV": ["SVGSVLLTV"],
    "SLFLGILSV": ["GLFLGIITA", "SIFLGVITV", "WLFFGITGL"],
    "FMNKFIYEI": ["ILNKFIPDI"],
    "KVAELVHFL": ["KMAELVHFL", "KMVELVHFL", "KVAKLVHFL"],
    "RMFPNAPYL": ["KILPTLEAV", "KLFAGLVHV", "KLHGVNINV", "KLYGKPIRV",
                  "KVYGPVFTV", "RLLGLETNV", "RLWGEPVNL", "RVPPPPQSV"],
    "AAGIGILTV": ["ALGIGILTV", "LAGIGILTV"],
    "SLSKILDTV": ["RLSKVVNIV", "SLSKITTTV", "SLSKTLEQV", "SLTKALSTV",
                  "TLLKTLNAV", "TLSKILDAL"],
    "SLLMWITQC": ["MLAQWCTQA", "NVLLWITAL", "QVNLWLAQI", "TLLLWLCQA"],
    "YLEPGPVTA": ["FLEPGNVTM", "FLEPGQVTT", "HLESGNVTV", "IMDPGEVPL",
                  "YLEPGKISV", "YLNAGGVTV", "YLNSGYITA", "YMHPGQVGA"],
}

# Region classification thresholds
REGION_BLOSUM_THRESH      = 20
REGION_ANGULAR_THRESH     = 0.30
REGION_BLOSUM_FLOOR       = 15

# Physchem (Atchley) score thresholds — range is ~-28 to +35 (7 active positions × [-4, +5])
REGION_PHYSCHEM_THRESH    = 20
REGION_PHYSCHEM_FLOOR     = 10


# ============================================================
# BLOSUM scoring
# ============================================================

def query_self_score(query_seq: str) -> int:
    """Sum of BLOSUM62 diagonal scores for each residue in query_seq (maximum possible raw score)."""
    return sum(BLOSUM62.get((aa.upper(), aa.upper()), 0) for aa in query_seq)


def blosum_score(seq1: str, seq2: str):
    """Standard (unweighted) BLOSUM62 score between two equal-length sequences."""
    score, matches, mismatches = 0, 0, 0
    for a, b in zip(seq1.upper(), seq2.upper()):
        if a == b:
            matches += 1
        else:
            mismatches += 1
        score += BLOSUM62.get((a, b), -4)
    pct_id = matches / len(seq1)
    return score, pct_id, mismatches


def blosum_score_position_specific(seq1: str, seq2: str, weights: np.ndarray):
    """Position-weighted BLOSUM62 score."""
    score, matches, mismatches = 0.0, 0, 0
    for i, (a, b) in enumerate(zip(seq1.upper(), seq2.upper())):
        if a == b:
            matches += 1
        else:
            mismatches += 1
        score += weights[i] * BLOSUM62.get((a, b), -4)
    pct_id = matches / len(seq1)
    return score, pct_id, mismatches


# ============================================================
# Geometry helpers
# ============================================================

def _dihedral(p1, p2, p3, p4) -> float:
    b0 = (p2 - p1).astype(np.float32)
    b1 = (p3 - p2).astype(np.float32)
    b2 = (p4 - p3).astype(np.float32)
    b0xb1 = np.cross(b0, b1)
    b1xb2 = np.cross(b1, b2)
    n1 = np.linalg.norm(b0xb1)
    n2 = np.linalg.norm(b1xb2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cos_t = np.clip(np.dot(b0xb1, b1xb2) / (n1 * n2), -1.0, 1.0)
    theta = np.arccos(cos_t)
    sign = np.sign(np.dot(np.cross(b0xb1, b1xb2), b1))
    return degrees(theta * sign)


def _unit(v, eps: float = 1e-12):
    n = np.linalg.norm(v)
    return None if n < eps else v / n


def _pseudo_cb_gly(n_xyz, ca_xyz, c_xyz):
    a_u = _unit(ca_xyz - n_xyz)
    b_u = _unit(c_xyz - ca_xyz)
    if a_u is None or b_u is None:
        return None
    c_u = _unit(np.cross(a_u, b_u))
    if c_u is None:
        return None
    return ca_xyz + (-0.58273431) * a_u + (0.56802827) * b_u + (-0.54067466) * c_u


def _cb_dir_in_local_frame(residue):
    """CA→CB unit vector expressed in the local backbone frame (N,CA,C)."""
    if residue is None:
        return np.zeros(3, dtype=np.float32), False
    if not all(residue.has_id(a) for a in ("N", "CA", "C")):
        return np.zeros(3, dtype=np.float32), False

    N  = residue["N"].coord.astype(np.float32)
    CA = residue["CA"].coord.astype(np.float32)
    C  = residue["C"].coord.astype(np.float32)

    e1 = _unit(C - CA)
    t  = _unit(N - CA)
    if e1 is None or t is None:
        return np.zeros(3, dtype=np.float32), False

    e3 = _unit(np.cross(e1, t))
    if e3 is None:
        return np.zeros(3, dtype=np.float32), False
    e2 = _unit(np.cross(e3, e1))
    if e2 is None:
        return np.zeros(3, dtype=np.float32), False

    if residue.has_id("CB"):
        CB = residue["CB"].coord.astype(np.float32)
    elif residue.get_resname() == "GLY":
        CB = _pseudo_cb_gly(N, CA, C)
        if CB is None:
            return np.zeros(3, dtype=np.float32), False
        CB = CB.astype(np.float32)
    else:
        return np.zeros(3, dtype=np.float32), False

    v = _unit(CB - CA)
    if v is None:
        return np.zeros(3, dtype=np.float32), False

    u_local = np.array([np.dot(v, e1), np.dot(v, e2), np.dot(v, e3)], dtype=np.float32)
    return u_local, True


def _select_peptide_chain(structure) -> list:
    """Pick the most likely peptide chain from a pMHC structure."""
    aa = {
        "ALA","CYS","ASP","GLU","PHE","GLY","HIS","ILE","LYS","LEU",
        "MET","ASN","PRO","GLN","ARG","SER","THR","VAL","TRP","TYR",
    }
    chains = []
    for chain in structure[0]:
        res = [r for r in chain.get_residues() if r.id[0] == " " and r.get_resname() in aa]
        res.sort(key=lambda x: x.id[1])
        if res:
            chains.append((chain.id, res))
    if not chains:
        return []
    candidates = [(cid, r) for cid, r in chains if 8 <= len(r) <= 15]
    if candidates:
        candidates.sort(key=lambda t: (abs(len(t[1]) - 9), len(t[1]), t[0]))
        return candidates[0][1]
    chains.sort(key=lambda t: (len(t[1]), t[0]))
    return chains[0][1]


def _phi_psi_9_positions(residues, target_len: int = 9):
    n = len(residues)
    phi = np.full(target_len, np.nan, dtype=np.float32)
    psi = np.full(target_len, np.nan, dtype=np.float32)

    if n >= target_len:
        start = (n - target_len) // 2
        window = residues[start: start + target_len]
    else:
        pad = (target_len - n) // 2
        window = [None] * pad + residues + [None] * (target_len - n - pad)

    for i in range(target_len):
        if window[i] is None:
            continue
        if i > 0 and window[i - 1] is not None:
            pr, cr = window[i - 1], window[i]
            if all(pr.has_id(a) for a in ("C",)) and all(cr.has_id(a) for a in ("N","CA","C")):
                phi[i] = _dihedral(pr["C"].coord, cr["N"].coord, cr["CA"].coord, cr["C"].coord)
        if i < target_len - 1 and window[i + 1] is not None:
            cr, nr = window[i], window[i + 1]
            if all(cr.has_id(a) for a in ("N","CA","C")) and nr.has_id("N"):
                psi[i] = _dihedral(cr["N"].coord, cr["CA"].coord, cr["C"].coord, nr["N"].coord)
    return phi, psi


def _extract_9mer_sequence(residues, target_len: int = 9) -> str:
    n = len(residues)
    if n >= target_len:
        start = (n - target_len) // 2
        window = residues[start: start + target_len]
    else:
        pad = (target_len - n) // 2
        window = [None] * pad + residues + [None] * (target_len - n - pad)
    return "".join(RES3_TO_1.get((r.get_resname() or "").upper(), "X") if r else "X"
                   for r in window) or "UNK"


# ============================================================
# Feature building & angular distances
# ============================================================

def build_36d_features(phi_deg, psi_deg, phi_s_mu, phi_c_mu, psi_s_mu, psi_c_mu):
    """36-D sin/cos feature vector with circular imputation + pair unit-norm."""
    def _sc(A):
        R = np.deg2rad(A)
        return np.sin(R), np.cos(R)

    def _imp(S, C, Sm, Cm):
        Si = np.where(np.isnan(S), Sm, S)
        Ci = np.where(np.isnan(C), Cm, C)
        n = np.sqrt(Si**2 + Ci**2) + 1e-12
        return (Si / n).astype(np.float32), (Ci / n).astype(np.float32)

    phi_s, phi_c = _sc(phi_deg)
    psi_s, psi_c = _sc(psi_deg)
    phi_si, phi_ci = _imp(phi_s, phi_c, phi_s_mu, phi_c_mu)
    psi_si, psi_ci = _imp(psi_s, psi_c, psi_s_mu, psi_c_mu)

    feats = []
    for i in range(9):
        feats.extend([phi_si[i], phi_ci[i], psi_si[i], psi_ci[i]])
    return np.array(feats, dtype=np.float32)


def angular_distance_to_medoids(phi, psi, medoids_phi, medoids_psi) -> np.ndarray:
    """Angular distance from one peptide to each row of medoids arrays. Returns [K]."""
    dphi = np.deg2rad(medoids_phi - phi[None, :])
    dpsi = np.deg2rad(medoids_psi - psi[None, :])
    t_phi = 2.0 * (1.0 - np.cos(dphi))
    t_psi = 2.0 * (1.0 - np.cos(dpsi))
    vphi = ~np.isnan(dphi)
    vpsi = ~np.isnan(dpsi)
    num = np.nansum(t_phi * vphi, axis=1) + np.nansum(t_psi * vpsi, axis=1)
    den = np.maximum(np.sum(vphi, axis=1) + np.sum(vpsi, axis=1), 1.0)
    return np.sqrt(num / den).astype(np.float32)


def angular_distance_between_two(phi_a, psi_a, phi_b, psi_b) -> float:
    """Scalar angular distance between two peptides."""
    dphi = np.deg2rad(phi_a - phi_b)
    dpsi = np.deg2rad(psi_a - psi_b)
    vphi = ~np.isnan(dphi)
    vpsi = ~np.isnan(dpsi)
    num = np.nansum(2.0 * (1.0 - np.cos(dphi))[vphi]) + np.nansum(2.0 * (1.0 - np.cos(dpsi))[vpsi])
    den = float(np.sum(vphi) + np.sum(vpsi))
    return float("nan") if den <= 0 else float(np.sqrt(num / den))


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = a.astype(np.float32); b = b.astype(np.float32)
    a /= np.linalg.norm(a) + eps
    b /= np.linalg.norm(b) + eps
    return float(np.dot(a, b))


# ============================================================
# SASA helpers
# ============================================================

def compute_peptide_sasa(structure, peptide_residues, target_len: int = 9) -> np.ndarray:
    """Absolute SASA per position, computed on the full pMHC complex."""
    from Bio.PDB.SASA import ShrakeRupley
    sr = ShrakeRupley()
    sr.compute(structure[0], level="R")

    n = len(peptide_residues)
    if n >= target_len:
        start = (n - target_len) // 2
        window = peptide_residues[start: start + target_len]
    else:
        pad = (target_len - n) // 2
        window = [None] * pad + peptide_residues + [None] * (target_len - n - pad)

    sasa = np.full(target_len, np.nan, dtype=np.float32)
    for i, r in enumerate(window):
        if r is not None and hasattr(r, "sasa"):
            sasa[i] = float(r.sasa)
    return sasa


def compute_relative_sasa(sasa_abs: np.ndarray, sequence: str, target_len: int = 9) -> np.ndarray:
    sasa_rel = np.full(target_len, np.nan, dtype=np.float32)
    for i in range(min(len(sequence), target_len)):
        aa = sequence[i].upper()
        max_asa = MAX_ASA.get(aa)
        if max_asa and not np.isnan(sasa_abs[i]):
            sasa_rel[i] = sasa_abs[i] / max_asa
    return sasa_rel


def sasa_to_blosum_weights(
    sasa_rel: np.ndarray,
    exposed_threshold: float = 0.25,
    w_exposed: float = 2.0,
    w_baseline: float = 1.0,
    force_zero_anchors: bool = True,
) -> np.ndarray:
    weights = np.where(
        np.isnan(sasa_rel), w_baseline,
        np.where(sasa_rel >= exposed_threshold, w_exposed, w_baseline)
    ).astype(np.float32)
    if force_zero_anchors and len(weights) >= 9:
        weights[1] = 0.0
        weights[8] = 0.0
    return weights


# ============================================================
# HSE helpers
# ============================================================

def compute_peptide_hse(structure, peptide_residues, target_len: int = 9):
    """HSE-up and HSE-down per position, computed on the full pMHC complex."""
    from Bio.PDB.HSExposure import HSExposureCB
    HSExposureCB(structure[0], radius=13)

    n = len(peptide_residues)
    if n >= target_len:
        start = (n - target_len) // 2
        window = peptide_residues[start: start + target_len]
    else:
        pad = (target_len - n) // 2
        window = [None] * pad + peptide_residues + [None] * (target_len - n - pad)

    hse_up   = np.full(target_len, np.nan, dtype=np.float32)
    hse_down = np.full(target_len, np.nan, dtype=np.float32)
    for i, r in enumerate(window):
        if r is None:
            continue
        if "EXP_HSE_B_U" in r.xtra:
            hse_up[i]   = float(r.xtra["EXP_HSE_B_U"])
        if "EXP_HSE_B_D" in r.xtra:
            hse_down[i] = float(r.xtra["EXP_HSE_B_D"])
    return hse_up, hse_down


def hse_to_blosum_weights(
    hse_up: np.ndarray,
    exposed_threshold: int = 13,
    w_exposed: float = 2.0,
    w_baseline: float = 1.0,
    force_zero_anchors: bool = True,
) -> np.ndarray:
    """Low HSE-up = exposed (inverted relative to SASA logic)."""
    weights = np.where(
        np.isnan(hse_up), w_baseline,
        np.where(hse_up <= exposed_threshold, w_exposed, w_baseline)
    ).astype(np.float32)
    if force_zero_anchors and len(weights) >= 9:
        weights[1] = 0.0
        weights[8] = 0.0
    return weights


# ============================================================
# Pareto ranking
# ============================================================

def pareto_layers(blosum, ang, ang_tol: float = 0.0) -> np.ndarray:
    """
    2-D non-dominated sorting: maximise BLOSUM, minimise angular distance.
    Returns integer layer array (0 = Pareto front).
    """
    bl = np.asarray(blosum, dtype=float)
    ag = np.asarray(ang, dtype=float)
    if ang_tol > 0:
        ag = np.round(ag / ang_tol) * ang_tol

    order = np.lexsort((ag, -bl))
    layers = np.empty(len(bl), dtype=int)
    pile_tops = []

    for idx in order:
        a = ag[idx]
        j = bisect_right(pile_tops, a)
        if j == len(pile_tops):
            pile_tops.append(a)
        else:
            pile_tops[j] = a
        layers[idx] = j
    return layers


def tolerance_binned_ranks(values, tol: float = 0.03):
    """Assign tolerance-binned ranks; values within `tol` share a rank."""
    vals = np.asarray(values, dtype=float)
    order = np.argsort(vals)
    ranks = np.zeros(len(vals), dtype=int)
    anchors = np.zeros(len(vals), dtype=float)
    sizes = np.zeros(len(vals), dtype=int)

    rank = 1
    anchor = vals[order[0]]
    group = [order[0]]

    def _flush(grp, r, anc):
        for gi in grp:
            ranks[gi] = r
            anchors[gi] = anc
            sizes[gi] = len(grp)

    for idx in order[1:]:
        if abs(vals[idx] - anchor) <= tol:
            group.append(idx)
        else:
            _flush(group, rank, anchor)
            rank += 1
            anchor = vals[idx]
            group = [idx]
    _flush(group, rank, anchor)
    return ranks, anchors, sizes


# ============================================================
# Region classification
# ============================================================

# Canonical region order, used for CSV output and plot legends.
REGION_NAMES = [
    "High_Priority",
    "Moderate_Priority",
    "Sequence_Divergent",
    "Chemically_Weak",
    "Low_Priority",
]


def classify_region(score: float, angular: float,
                    score_thresh: float = None, score_floor: float = None) -> str:
    """
    Assign a candidate to one of five plausibility regions using a single
    angular threshold.

      High_Priority       score >= thresh,          angular <= AT   (green)
      Moderate_Priority   score >= thresh,          angular >  AT   (orange)
      Sequence_Divergent  floor <= score < thresh,  angular <= AT   (blue)
      Chemically_Weak     score <  floor,           angular <= AT   (red)
      Low_Priority        score <  thresh,          angular >  AT   (grey)
    """
    st = REGION_BLOSUM_THRESH if score_thresh is None else score_thresh
    sf = REGION_BLOSUM_FLOOR  if score_floor  is None else score_floor
    at = REGION_ANGULAR_THRESH

    if score >= st:
        return "High_Priority" if angular <= at else "Moderate_Priority"
    if angular > at:
        return "Low_Priority"
    return "Sequence_Divergent" if score >= sf else "Chemically_Weak"


def best_angular_known(df, known_xr: list):
    """For each known XR sequence, keep only the row with lowest angular distance."""
    k = df[df["train_sequence"].isin(known_xr)].copy()
    if k.empty:
        return k
    return k.loc[k.groupby("train_sequence")["angular_dist_to_query"].idxmin()].reset_index(drop=True)


# ============================================================
# Colour / display utilities
# ============================================================

_PALETTE = [
    "#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd",
    "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf",
    "#aec7e8","#ffbb78","#98df8a","#ff9896","#c5b0d5",
    "#c49c94","#f7b6d2","#c7c7c7","#dbdb8d","#9edae5",
    "#393b79","#637939","#8c6d31","#843c39","#7b4173",
    "#5254a3","#8ca252","#bd9e39","#ad494a","#a55194",
]


def get_cluster_color(cluster_id: int) -> str:
    return _PALETTE[int(cluster_id) % len(_PALETTE)]


def truncate_text(text: str, max_len: int = 40) -> str:
    return text if len(text) <= max_len else text[: max_len - 3] + "..."