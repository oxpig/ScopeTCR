"""
scopetcr/score_custom.py
------------------------
Score a user-supplied set of candidate peptide structures directly against a
target peptide structure, bypassing peptidome retrieval entirely.

Unlike scopetcr.inference.run(), this mode needs no training artifacts. Every
quantity (phi/psi angular distance, CB direction similarity, sequence score)
is computed pairwise from the supplied PDBs, so a user can bring their own
crystal or predicted structures and place them on the same 2-D plausibility
map used for peptidome screens.

Entry point:  scopetcr.score_custom.score_custom()   (library usage)
              scopetcr.score_custom.main()           (CLI)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from Bio import PDB

import scopetcr.utils as utils
from scopetcr.utils import (
    TCR_FACING_WEIGHTS,
    angular_distance_between_two,
    blosum_score_batch,
    blosum_score_position_specific_batch,
    physicochemical_score_batch,
    _cb_dir_in_local_frame,
    compute_peptide_hse,
    compute_peptide_sasa,
    compute_relative_sasa,
    hse_to_blosum_weights,
    _extract_9mer_sequence,
    _phi_psi_9_positions,
    query_self_score,
    _select_peptide_chain,
    sasa_to_blosum_weights,
    seqs_to_idx,
)
from scopetcr.inference import (
    BLOSUM_FLOOR,
    BLOSUM_SCHEMES,
    _BLOSUM_INDIVIDUAL,
    _run_pareto_pipeline,
)

_PARSER = PDB.PDBParser(QUIET=True)

# Same position weights as the peptidome screen (inference.run)
_CB_POS_WEIGHTS   = np.array([0.25, 0.0, 0.25, 1.0, 1.0, 1.0, 1.0, 0.75, 0.0],
                             dtype=np.float32)
_PHYSCHEM_WEIGHTS = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                             dtype=np.float32)

PDB_SUFFIXES = (".pdb", ".ent")


# ============================================================
# Structure parsing
# ============================================================

def _window_9(residues):
    """Central 9-residue window, padded with None if the chain is shorter."""
    n = len(residues)
    if n >= 9:
        start = (n - 9) // 2
        return residues[start: start + 9]
    pad = (9 - n) // 2
    return [None] * pad + residues + [None] * (9 - n - pad)


def _cb_dirs(residues):
    """CA->CB unit vectors in the local backbone frame for the 9-mer window."""
    dirs  = np.zeros((9, 3), dtype=np.float32)
    valid = np.zeros(9, dtype=bool)
    for i, r in enumerate(_window_9(residues)):
        dirs[i], valid[i] = _cb_dir_in_local_frame(r)
    return dirs, valid


def parse_peptide(pdb_path):
    """Parse one pMHC PDB into the quantities ScopeTCR scores on."""
    pdb_path  = Path(pdb_path)
    structure = _PARSER.get_structure(pdb_path.stem, str(pdb_path))
    residues  = _select_peptide_chain(structure)
    if not residues:
        raise ValueError(f"No peptide chain found in {pdb_path.name}")

    phi, psi         = _phi_psi_9_positions(residues)
    cb_dir, cb_valid = _cb_dirs(residues)
    return {
        "id":        pdb_path.stem,
        "path":      pdb_path,
        "structure": structure,
        "residues":  residues,
        "phi":       phi,
        "psi":       psi,
        "seq":       _extract_9mer_sequence(residues),
        "cb_dir":    cb_dir,
        "cb_valid":  cb_valid,
    }


def _cb_similarity(target, cand):
    """Weighted cosine similarity of CB directions. Returns (sim, weight_overlap)."""
    overlap = (target["cb_valid"] & cand["cb_valid"]).astype(np.float32)
    denom   = float(np.sum(_CB_POS_WEIGHTS * overlap))
    if denom < 2.0:
        return np.nan, denom
    dots = np.clip(np.sum(target["cb_dir"] * cand["cb_dir"], axis=1), -1.0, 1.0)
    return float(np.sum(_CB_POS_WEIGHTS * overlap * dots) / denom), denom


def collect_pdbs(paths):
    """Expand a mix of files and directories into a sorted list of PDB paths."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.extend(sorted(q for q in p.iterdir()
                              if q.suffix.lower() in PDB_SUFFIXES))
        elif p.suffix.lower() in PDB_SUFFIXES:
            out.append(p)
    return out


# ============================================================
# Scoring
# ============================================================

def build_candidate_table(target, candidates, include_target: bool = True):
    """
    Build the dataframe the Pareto/region machinery expects.

    Column names mirror the peptidome screen (train_structure / train_sequence)
    so the existing ranking, region-split and plotting code can be reused
    unchanged.
    """
    rows = []

    if include_target:
        sim, denom = _cb_similarity(target, target)
        rows.append({
            "train_structure":       target["id"],
            "train_sequence":        target["seq"],
            "angular_dist_to_query": 0.0,
            "cb_sim":                sim,
            "cb_dist":               1.0 - sim,
            "weight_overlap":        denom,
            "is_target":             True,
        })

    for cand in candidates:
        sim, denom = _cb_similarity(target, cand)
        rows.append({
            "train_structure":       cand["id"],
            "train_sequence":        cand["seq"],
            "angular_dist_to_query": angular_distance_between_two(
                cand["phi"], cand["psi"], target["phi"], target["psi"]),
            "cb_sim":                sim,
            "cb_dist":               1.0 - sim,
            "weight_overlap":        denom,
            "is_target":             False,
        })

    df = pd.DataFrame(rows)
    return df[np.isfinite(df["angular_dist_to_query"])].reset_index(drop=True)


def _scheme_weights(target, scheme, tcr_weights=None):
    """Per-position sequence-scoring weights derived from the target structure."""
    if scheme == "tcr":
        return (TCR_FACING_WEIGHTS if tcr_weights is None
                else np.asarray(tcr_weights, dtype=np.float32))
    if scheme == "physchem":
        return _PHYSCHEM_WEIGHTS
    if scheme == "sasa":
        sasa_abs = compute_peptide_sasa(target["structure"], target["residues"])
        return sasa_to_blosum_weights(compute_relative_sasa(sasa_abs, target["seq"]))
    if scheme == "hse":
        hse_up, _ = compute_peptide_hse(target["structure"], target["residues"])
        return hse_to_blosum_weights(hse_up)
    return None


_SCHEME_SPEC = {
    "standard": ("blosum_score",          "candidates_pareto_blosum",          "pareto_front_gated"),
    "tcr":      ("blosum_tcr_weighted",   "candidates_pareto_tcr_weighted",    "pareto_front_tcr_gated"),
    "sasa":     ("blosum_sasa_weighted",  "candidates_pareto_sasa_weighted",   "pareto_front_sasa_gated"),
    "hse":      ("blosum_hse_weighted",   "candidates_pareto_hse_weighted",    "pareto_front_hse_gated"),
    "physchem": ("physchem_score",        "candidates_pareto_physchem",        "pareto_front_physchem_gated"),
}


def score_custom(target_pdb, candidate_paths, output_dir,
                 blosum_scheme="all",
                 include_target: bool = True,
                 known_xr=None, plot_dpi=None,
                 score_thresh=None, score_floor=None,
                 tcr_weights=None, progress_cb=None) -> dict:
    """
    Score user-supplied candidate structures against a target structure.

    Parameters
    ----------
    target_pdb      : path to the target pMHC PDB.
    candidate_paths : list of PDB files and/or directories of PDBs.
    output_dir      : directory for CSVs and plots.
    blosum_scheme   : one of BLOSUM_SCHEMES ('standard', 'tcr', 'sasa',
                      'hse', 'physchem', 'all').
    include_target  : add the target as a self-comparison row (angular 0,
                      self-score) so it is drawn as the star on the plot.
    known_xr        : sequences to ring as known cross-reactive peptides.
    """
    def _progress(frac, msg):
        if progress_cb:
            progress_cb(frac, msg)
        print(f"  [{frac:4.0%}] {msg}")

    # Accept either a single scheme name or an iterable of them, matching
    # the contract of scopetcr.inference.run().
    if isinstance(blosum_scheme, str):
        if blosum_scheme not in BLOSUM_SCHEMES:
            raise ValueError(
                f"Unknown scheme '{blosum_scheme}'. "
                f"Choose from: {', '.join(BLOSUM_SCHEMES)}")
        schemes = (sorted(_BLOSUM_INDIVIDUAL) if blosum_scheme == "all"
                   else [blosum_scheme])
    else:
        schemes = sorted(s.lower() for s in blosum_scheme)
        invalid = set(schemes) - _BLOSUM_INDIVIDUAL
        if invalid:
            raise ValueError(
                f"Unknown scheme(s): {', '.join(sorted(invalid))}. "
                f"Choose from: {', '.join(sorted(_BLOSUM_INDIVIDUAL))}")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    _progress(0.05, f"Parsing target {Path(target_pdb).name}")
    target     = parse_peptide(target_pdb)
    self_score = query_self_score(target["seq"])
    sid        = target["id"]
    print(f"  Target sequence: {target['seq']}  self-score: {self_score}")

    pdbs = collect_pdbs(candidate_paths)
    if not pdbs:
        raise ValueError("No candidate PDB files found")

    _progress(0.15, f"Parsing {len(pdbs)} candidate structures")
    candidates, skipped = [], []
    for p in pdbs:
        try:
            candidates.append(parse_peptide(p))
        except Exception as exc:              # unparseable / no peptide chain
            skipped.append((p.name, str(exc)))
    for name, why in skipped:
        print(f"    skipped {name}: {why}")
    if not candidates:
        raise ValueError("No candidate structures could be parsed")

    _progress(0.35, "Computing angular distances and CB similarity")
    df_base   = build_candidate_table(target, candidates, include_target)
    cand_idx  = seqs_to_idx(df_base["train_sequence"].tolist())

    # User candidates are not basin-filtered, so they can sit well beyond the
    # 0.8 default used for peptidome screens. Widen the axis to fit them.
    _ang_max = float(df_base["angular_dist_to_query"].max())
    x_lim    = (0.0, max(0.8, np.ceil(_ang_max * 10 + 1) / 10))
    print(f"  Scored {len(df_base)} structures "
          f"({len(skipped)} skipped, {len(df_base.train_sequence.unique())} unique sequences)")

    results = {}
    for i, scheme in enumerate(schemes):
        score_col, subdir, pareto_key = _SCHEME_SPEC[scheme]
        _progress(0.40 + 0.55 * i / len(schemes), f"Scoring scheme: {scheme}")

        df = df_base.copy()
        if scheme == "standard":
            df[score_col] = blosum_score_batch(target["seq"], cand_idx)
        elif scheme == "physchem":
            df[score_col] = physicochemical_score_batch(
                target["seq"], cand_idx, _scheme_weights(target, scheme))
        else:
            df[score_col] = blosum_score_position_specific_batch(
                target["seq"], cand_idx,
                _scheme_weights(target, scheme, tcr_weights))

        floor = (utils.REGION_PHYSCHEM_FLOOR if scheme == "physchem"
                 else (BLOSUM_FLOOR if score_floor is None else score_floor))

        results[scheme] = _run_pareto_pipeline(
            df, target["seq"], sid, out_root, known_xr or [],
            score_col=score_col, floor=floor,
            output_subdir=subdir, pareto_key=pareto_key,
            plot_dpi=plot_dpi, score_thresh=score_thresh,
            score_floor=score_floor, self_score=self_score, x_lim=x_lim,
        )

    _progress(1.0, "Done")
    return {
        "target_sequence": target["seq"],
        "self_score":      self_score,
        "n_candidates":    len(df_base) - (1 if include_target else 0),
        "skipped":         skipped,
        "results":         results,
    }


# ============================================================
# CLI
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser(
        prog="scopetcr-score",
        description="Score your own candidate peptide structures against a "
                    "target peptide structure. No training artifacts required.",
    )
    ap.add_argument("--target", required=True, metavar="PDB",
                    help="Target pMHC PDB file.")
    ap.add_argument("--candidates", required=True, nargs="+", metavar="PATH",
                    help="Candidate PDB files and/or directories of PDBs.")
    ap.add_argument("--output_dir", required=True, metavar="DIR",
                    help="Directory for CSVs and plots.")
    ap.add_argument("--blosum", default="all", choices=BLOSUM_SCHEMES,
                    help="Scoring scheme. Default: all")
    ap.add_argument("--known_xr", nargs="*", default=None, metavar="SEQ",
                    help="Known cross-reactive sequences to highlight.")
    ap.add_argument("--no_target_point", action="store_true",
                    help="Do not plot the target as a self-comparison point.")
    ap.add_argument("--score_thresh", type=float, default=None, metavar="FLOAT",
                    help="High Priority Mimic sequence-score threshold.")
    ap.add_argument("--score_floor", type=float, default=None, metavar="FLOAT",
                    help="Sequence-score floor for Pareto entry.")
    ap.add_argument("--plot_dpi", type=int, default=None, metavar="INT",
                    help="Plot resolution. Default: 400")
    args = ap.parse_args()

    score_custom(
        target_pdb=args.target,
        candidate_paths=args.candidates,
        output_dir=args.output_dir,
        blosum_scheme=args.blosum,
        include_target=not args.no_target_point,
        known_xr=args.known_xr,
        plot_dpi=args.plot_dpi,
        score_thresh=args.score_thresh,
        score_floor=args.score_floor,
    )


if __name__ == "__main__":
    main()
