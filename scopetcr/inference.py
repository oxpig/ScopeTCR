"""
scopetcr/inference.py
---------------------
Core inference logic: assign new 9-mer peptides to clusters, screen for
cross-reactive candidates, and write all output CSVs + plots.

Entry point:  scopetcr.inference.run()   (library usage)
              scopetcr.inference.main()  (CLI)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import PDB

from scopetcr.artifacts import get_artifacts, load_umap, version_banner
import scopetcr.utils as utils
from scopetcr.utils import (
    KNOWN_XR_MAP,
    TCR_FACING_WEIGHTS,
    angular_distance_between_two,
    angular_distance_to_medoids,
    best_angular_known,
    blosum_score_batch,
    blosum_score_position_specific_batch,
    physicochemical_score_batch,
    build_36d_features,
    _cb_dir_in_local_frame,
    classify_region,
    compute_peptide_hse,
    compute_peptide_sasa,
    compute_relative_sasa,
    cosine_similarity,
    _extract_9mer_sequence,
    get_cluster_color,
    hse_to_blosum_weights,
    MAX_ASA,
    pareto_layers,
    _phi_psi_9_positions,
    query_self_score,
    _select_peptide_chain,
    sasa_to_blosum_weights,
    seqs_to_idx,
    tolerance_binned_ranks,
)
from scopetcr.visualize import (
    plot_mimic_prioritisation,
    plot_umap_publication,
)

ANG_TOL        = 1e-3   # angular tolerance for Pareto tie-breaking
T_BASIN        = 0.45   # backbone-similarity basin radius (for candidate selection)
MIN_CLUSTERS   = 5
MAX_CLUSTERS   = 15
BLOSUM_FLOOR   = 15     # gate for standard / TCR / SASA / HSE / physchem Pareto

# Valid scoring scheme names (used in CLI --blosum flag)
BLOSUM_SCHEMES = ("standard", "tcr", "sasa", "hse", "physchem", "all")
_BLOSUM_INDIVIDUAL = frozenset(("standard", "tcr", "sasa", "hse", "physchem"))
BLOSUM_SCHEME_HELP = (
    "Which scoring scheme to use for candidate ranking. "
    "Choices: "
    "'standard'  — uniform BLOSUM62; "
    "'tcr'       — TCR-facing position weights (P4-P6 upweighted, anchors zeroed); "
    "'sasa'      — per-structure SASA-relative weights (exposed positions upweighted); "
    "'hse'       — half-sphere exposure weights (low HSE-up = exposed = upweighted); "
    "'physchem'  — Atchley (2005) 5-factor physicochemical similarity, SASA-weighted; "
    "'all'       — run all five schemes. "
    "Default: all"
)


# ============================================================
# Helpers
# ============================================================

def _project_medoids(umap_model, medoids_phi, medoids_psi,
                     phi_s_mu, phi_c_mu, psi_s_mu, psi_c_mu):
    feat_list = [
        build_36d_features(medoids_phi[i], medoids_psi[i],
                           phi_s_mu, phi_c_mu, psi_s_mu, psi_c_mu)
        for i in range(medoids_phi.shape[0])
    ]
    return umap_model.transform(np.vstack(feat_list))


def _save_region_csvs(df_pareto, query_seq, sid, out_root,
                      known_xr, blosum_col, output_subdir, plot_dpi=None,
                      score_thresh=None, score_floor=None, y_lim=None,
                      self_score=None, x_lim=None):
    """Write per-region CSVs and the mimic prioritisation scatter plot."""
    df = df_pareto.copy()
    df["region"] = df.apply(
        lambda r: classify_region(r[blosum_col], r["angular_dist_to_query"],
                                  score_thresh=score_thresh, score_floor=score_floor), axis=1
    )

    keep = [c for c in [
        "train_structure", "train_sequence", "train_cluster_1based",
        "angular_dist_to_query", blosum_col, "pareto_front_1based", "region"
    ] if c in df.columns]

    region_dir = out_root / output_subdir / sid
    region_dir.mkdir(parents=True, exist_ok=True)

    for rname in utils.REGION_NAMES:
        sub = df[df["region"] == rname][keep].reset_index(drop=True)
        sub.to_csv(region_dir / f"{rname}.csv", index=False)
        print(f"    {rname}: {len(sub)}")

    plot_dir = out_root / output_subdir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_mimic_prioritisation(
        df=df, query_seq=query_seq, sid=sid,
        blosum_col=blosum_col, known_xr=known_xr,
        out_path=plot_dir / f"mimic_prioritisation_{sid}.png",
        dpi=plot_dpi,
        score_thresh=score_thresh, score_floor=score_floor, y_lim=y_lim,
        x_lim=x_lim,
    )
    if self_score is not None and self_score > 0:
        plot_mimic_prioritisation(
            df=df, query_seq=query_seq, sid=sid,
            blosum_col=blosum_col, known_xr=known_xr,
            out_path=plot_dir / f"mimic_prioritisation_{sid}_normalised.png",
            dpi=plot_dpi,
            score_thresh=score_thresh, score_floor=score_floor, y_lim=y_lim,
            x_lim=x_lim, score_normalise=self_score,
        )

    # Console summary for known XR
    if known_xr:
        print(f"\n  Known XR zone classification:")
        for xr in known_xr:
            rows = df[df["train_sequence"] == xr]
            if rows.empty:
                print(f"    {xr}: NOT FOUND")
                continue
            best = rows.loc[rows["angular_dist_to_query"].idxmin()]
            zone = classify_region(best[blosum_col], best["angular_dist_to_query"],
                                   score_thresh=score_thresh, score_floor=score_floor)
            print(f"    {xr:12s}  score={best[blosum_col]:.2f}  "
                  f"ang={best['angular_dist_to_query']:.4f}  → {zone}")

    print(f"  ✓ Region CSVs  → {region_dir}")
    print(f"  ✓ Plot         → {plot_dir / f'mimic_prioritisation_{sid}.png'}")
    return df


def _run_pareto_pipeline(df_all, seq, sid, out_root, known_xr,
                         score_col, floor, output_subdir, pareto_key, plot_dpi=None,
                         score_thresh=None, score_floor=None, y_lim=None,
                         self_score=None, x_lim=None):
    """Generic Pareto ranking + region split for any scoring variant."""
    passes = df_all[score_col] >= floor
    df_pass = df_all[passes].copy()
    df_fail = df_all[~passes].copy()

    if len(df_pass) > 0:
        layers = pareto_layers(df_pass[score_col].to_numpy(),
                               df_pass["angular_dist_to_query"].to_numpy(),
                               ang_tol=ANG_TOL)
        df_pass[pareto_key] = layers
        df_pass["pareto_front_1based"] = layers + 1
    else:
        df_pass[pareto_key] = pd.array([], dtype=int)
        df_pass["pareto_front_1based"] = pd.array([], dtype=int)

    max_front = int(df_pass[pareto_key].max()) + 1 if len(df_pass) > 0 else 0
    df_fail[pareto_key] = max_front
    df_fail["pareto_front_1based"] = max_front + 1

    combined = pd.concat([df_pass, df_fail], ignore_index=True)
    combined["region"] = combined.apply(
        lambda r: classify_region(r[score_col], r["angular_dist_to_query"],
                                  score_thresh=score_thresh, score_floor=score_floor), axis=1
    )
    sorted_df = combined.sort_values(
        [pareto_key, score_col, "angular_dist_to_query", "cb_dist", "weight_overlap"],
        ascending=[True, False, True, True, False],
    ).reset_index(drop=True)

    out_dir = out_root / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ["train_structure","train_sequence","train_cluster_1based",
                        "angular_dist_to_query", score_col,"pareto_front_1based","region"]
            if c in sorted_df.columns]
    sorted_df[keep].to_csv(out_dir / f"{sid}_candidates.csv", index=False)

    n_tp = (sorted_df["region"] == "High_Priority").sum()
    n_fn = (sorted_df["region"] == "Sequence_Divergent").sum()
    print(f"  ✓ {output_subdir}/{sid}_candidates.csv")
    print(f"    Passed gate: {passes.sum()} | High_Priority: {n_tp} | Sequence_Divergent: {n_fn}")

    _save_region_csvs(sorted_df, seq, sid, out_root, known_xr,
                      score_col, f"{output_subdir}/region_split_with_plots", plot_dpi=plot_dpi,
                      score_thresh=score_thresh, score_floor=score_floor, y_lim=y_lim,
                      self_score=self_score, x_lim=x_lim)
    return sorted_df


# ============================================================
# Artifact loading (separable from inference for caching)
# ============================================================

def load_artifacts(artifacts_dir) -> dict:
    """
    Load all training artifacts into memory and return as a dict.

    Separating loading from inference allows callers (e.g. a web server) to
    cache the result and avoid reloading from disk on every prediction.
    """
    artifacts = Path(artifacts_dir)

    medoids_phi  = np.load(artifacts / "medoids_phi.npy")
    medoids_psi  = np.load(artifacts / "medoids_psi.npy")
    medoids_feat = np.load(artifacts / "medoids_features_36d.npy")

    cb_dir_train   = np.load(artifacts / "cb_dir.npy")
    cb_valid_train = np.load(artifacts / "cb_valid.npy")
    train_ids      = np.load(artifacts / "train_structure_ids.npy", allow_pickle=True)
    train_seqs     = np.load(artifacts / "train_sequences.npy",      allow_pickle=True)
    train_labels   = np.load(artifacts / "cluster_labels.npy")
    train_phi      = np.load(artifacts / "train_phi.npy")
    train_psi      = np.load(artifacts / "train_psi.npy")

    medoid_seqs = None
    midx_path = artifacts / "medoid_indices.npy"
    if midx_path.exists():
        medoid_seqs = train_seqs[np.load(midx_path)]

    circ     = artifacts / "circ_means"
    phi_s_mu = np.load(circ / "phi_s_mu.npy")
    phi_c_mu = np.load(circ / "phi_c_mu.npy")
    psi_s_mu = np.load(circ / "psi_s_mu.npy")
    psi_c_mu = np.load(circ / "psi_c_mu.npy")

    train_stats_path = artifacts / "train_stats.json"
    train_stats = json.loads(train_stats_path.read_text()) if train_stats_path.exists() else {}

    train_umap = None
    tu_path = artifacts / "train_umap_embedding.npy"
    if tu_path.exists():
        train_umap = np.load(tu_path)
        print(f"[ScopeTCR] Training UMAP: {train_umap.shape}")

    umap_model = None
    try:
        umap_model = load_umap(artifacts, verbose=True)
    except Exception as e:
        print(f"[ScopeTCR] UMAP unavailable: {e}")

    medoids_xy = None
    if umap_model is not None:
        try:
            medoids_xy = _project_medoids(umap_model, medoids_phi, medoids_psi,
                                          phi_s_mu, phi_c_mu, psi_s_mu, psi_c_mu)
        except Exception as e:
            print(f"[ScopeTCR] Could not project medoids: {e}")

    return {
        "medoids_phi":    medoids_phi,
        "medoids_psi":    medoids_psi,
        "medoids_feat":   medoids_feat,
        "medoids_xy":     medoids_xy,
        "medoid_seqs":    medoid_seqs,
        "cb_dir_train":   cb_dir_train,
        "cb_valid_train": cb_valid_train,
        "train_ids":      train_ids,
        "train_seqs":     train_seqs,
        "train_labels":   train_labels,
        "train_phi":      train_phi,
        "train_psi":      train_psi,
        "phi_s_mu":       phi_s_mu,
        "phi_c_mu":       phi_c_mu,
        "psi_s_mu":       psi_s_mu,
        "psi_c_mu":       psi_c_mu,
        "train_stats":    train_stats,
        "train_umap":     train_umap,
        "umap_model":     umap_model,
        "train_seqs_idx": seqs_to_idx(train_seqs),
    }


# ============================================================
# Main inference function (library API)
# ============================================================

def run(input_dir, artifacts_dir, output_dir, blosum_scheme: str = "all",
        blosum_thresh: float = 20.0, blosum_floor: float = 15.0,
        angular_thresh: float = 0.30,
        tcr_weights: np.ndarray = None,
        _preloaded: dict = None, plot_dpi: int = None,
        progress_callback=None):
    """
    Run full ScopeTCR inference pipeline.

    Parameters
    ----------
    input_dir       : str | Path    Directory containing new 9-mer PDB files.
    artifacts_dir   : str | Path    Training artifacts directory.
    output_dir      : str | Path    Root directory for all outputs.
    blosum_scheme   : str | set     One of 'standard', 'tcr', 'sasa', 'hse', 'physchem', 'all',
                                    or a set/list of individual scheme names to run selectively.
    tcr_weights     : (9,) float32  Per-position weights for TCR scheme.
                                    Defaults to TCR_FACING_WEIGHTS if None.
    """
    def _progress(frac: float, msg: str):
        if progress_callback is not None:
            progress_callback(frac, msg)

    # Region boundaries are read from module-level constants by classify_region
    # and the plotter, so apply the caller's thresholds there.
    utils.REGION_BLOSUM_THRESH  = blosum_thresh
    utils.REGION_BLOSUM_FLOOR   = blosum_floor
    utils.REGION_ANGULAR_THRESH = angular_thresh

    # Normalise blosum_scheme to a frozenset of individual scheme names.
    if isinstance(blosum_scheme, str):
        blosum_scheme = blosum_scheme.lower()
        if blosum_scheme not in BLOSUM_SCHEMES:
            raise ValueError(
                f"Unknown --blosum scheme '{blosum_scheme}'. "
                f"Choose from: {', '.join(BLOSUM_SCHEMES)}"
            )
        _schemes = _BLOSUM_INDIVIDUAL if blosum_scheme == "all" else frozenset((blosum_scheme,))
    else:
        _schemes = frozenset(s.lower() for s in blosum_scheme)
        invalid = _schemes - _BLOSUM_INDIVIDUAL
        if invalid:
            raise ValueError(
                f"Unknown scheme(s): {', '.join(sorted(invalid))}. "
                f"Choose from: {', '.join(sorted(_BLOSUM_INDIVIDUAL))}"
            )

    _tcr_weights = TCR_FACING_WEIGHTS if tcr_weights is None else np.asarray(tcr_weights, dtype=np.float32)
    if _tcr_weights.shape != (9,):
        raise ValueError(f"tcr_weights must have exactly 9 elements, got {_tcr_weights.shape}")

    run_standard = "standard" in _schemes
    run_tcr      = "tcr"      in _schemes
    run_sasa     = "sasa"     in _schemes
    run_hse      = "hse"      in _schemes
    run_physchem = "physchem" in _schemes

    print(f"[ScopeTCR] Schemes: {', '.join(sorted(_schemes))}")
    artifacts = Path(artifacts_dir)
    out_root  = Path(output_dir)
    plots_dir = out_root / "umap_plots"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ScopeTCR] Outputs → {out_root}")
    version_banner()

    # ------------------------------------------------------------------
    # Load artifacts (or use pre-loaded cache)
    # ------------------------------------------------------------------
    _progress(0.05, "Loading artifacts…")
    if _preloaded is not None:
        print("[ScopeTCR] Using pre-loaded artifacts (cached)")
        a = _preloaded
    else:
        a = load_artifacts(artifacts)

    medoids_phi    = a["medoids_phi"]
    medoids_psi    = a["medoids_psi"]
    medoids_feat   = a["medoids_feat"]
    medoids_xy     = a["medoids_xy"]
    medoid_seqs    = a["medoid_seqs"]
    cb_dir_train   = a["cb_dir_train"]
    cb_valid_train = a["cb_valid_train"]
    train_ids      = a["train_ids"]
    train_seqs     = a["train_seqs"]
    train_labels   = a["train_labels"]
    train_phi      = a["train_phi"]
    train_psi      = a["train_psi"]
    phi_s_mu       = a["phi_s_mu"]
    phi_c_mu       = a["phi_c_mu"]
    psi_s_mu       = a["psi_s_mu"]
    psi_c_mu       = a["psi_c_mu"]
    train_stats    = a["train_stats"]
    train_umap     = a["train_umap"]
    umap_model     = a["umap_model"]
    train_seqs_idx = a["train_seqs_idx"]

    # ------------------------------------------------------------------
    # Process new PDB files
    # ------------------------------------------------------------------
    _progress(0.10, "Parsing PDB file…")
    parser = PDB.PDBParser(QUIET=True)
    records    = []
    umap_rows  = []
    dist_stack = []

    for pdb_file in sorted(Path(input_dir).glob("*.pdb")):
        sid = pdb_file.stem
        print(f"\n[ScopeTCR] Processing: {sid}")
        try:
            structure = parser.get_structure(sid, str(pdb_file))
            residues  = _select_peptide_chain(structure)
            if not residues:
                print(f"  ! No peptide chain found — skipping")
                continue

            phi, psi   = _phi_psi_9_positions(residues)
            seq        = _extract_9mer_sequence(residues)
            self_score = query_self_score(seq)
            _progress(0.20, f"Extracted sequence: {seq}  self-score: {self_score}")

            # CB directions for new peptide
            n = len(residues)
            if n >= 9:
                win = residues[(n - 9) // 2: (n - 9) // 2 + 9]
            else:
                pad = (9 - n) // 2
                win = [None] * pad + residues + [None] * (9 - n - pad)

            cb_dir_new   = np.zeros((9, 3), dtype=np.float32)
            cb_valid_new = np.zeros(9, dtype=bool)
            for i, r in enumerate(win):
                u, ok = _cb_dir_in_local_frame(r)
                cb_dir_new[i]   = u
                cb_valid_new[i] = ok

            _progress(0.30, "Computing angular distances to cluster medoids…")
            feat36 = build_36d_features(phi, psi, phi_s_mu, phi_c_mu, psi_s_mu, psi_c_mu)
            dists  = angular_distance_to_medoids(phi, psi, medoids_phi, medoids_psi)
            dist_stack.append(dists)

            order_d  = np.argsort(dists)
            best_idx = int(order_d[0])
            best_d   = float(dists[best_idx])
            second_d = float(dists[order_d[1]]) if len(dists) > 1 else float("nan")
            margin   = float(second_d - best_d)
            chosen2  = int(order_d[1]) if len(dists) > 1 else -1

            _progress(0.40, f"Assigned to cluster {best_idx + 1} — selecting candidates…")
            # Multi-cluster candidate selection
            within = order_d[dists[order_d] <= T_BASIN]
            cand_clusters = (within[:MAX_CLUSTERS] if len(within) >= MIN_CLUSTERS
                             else order_d[:MIN_CLUSTERS])

            cl_mask = np.isin(train_labels, cand_clusters)
            idxs    = np.where(cl_mask)[0]
            cand_labels = train_labels[idxs]

            # CB similarity
            pos_w   = np.array([0.25,0.0,0.25,1.0,1.0,1.0,1.0,0.75,0.0], dtype=np.float32)
            w       = pos_w[None, :]
            U       = cb_dir_train[idxs]
            M       = cb_valid_train[idxs]
            dots    = np.clip(np.einsum("pd,mpd->mp", cb_dir_new, U), -1.0, 1.0)
            overlap = (cb_valid_new[None, :] & M).astype(np.float32)
            denom   = np.sum(w * overlap, axis=1)
            valid   = denom >= 2.0
            numer   = np.sum((w * overlap) * dots, axis=1)
            sim     = np.full(len(idxs), -np.inf, dtype=np.float32)
            sim[valid] = numer[valid] / denom[valid]

            # Angular distance of each candidate to query peptide
            ang_to_query = np.array(
                [angular_distance_between_two(train_phi[i], train_psi[i], phi, psi) for i in idxs],
                dtype=np.float32,
            )

            df_all = pd.DataFrame({
                "train_structure":      train_ids[idxs],
                "train_sequence":       train_seqs[idxs],
                "train_cluster":        cand_labels,
                "train_cluster_1based": cand_labels + 1,
                "angular_dist_to_query": ang_to_query,
                "cb_sim":               sim,
                "cb_dist":              1.0 - sim,
                "weight_overlap":       denom,
            })
            df_all = df_all[np.isfinite(df_all["cb_sim"])].copy()

            known_xr = KNOWN_XR_MAP.get(seq, [])
            print(f"  Sequence: {seq}  Assigned cluster: {best_idx+1}  "
                  f"Known XR: {len(known_xr)}")

            # Initialise scored dataframes to None — only set if scheme runs
            df_bl   = None
            df_tcr  = None
            df_sasa = None
            df_hse  = None

            # ==============================================================
            # 1. Angular-distance sorted
            # ==============================================================
            _progress(0.50, "Ranking candidates by angular distance…")
            ang_dir = out_root / "candidates_by_angular_distance"
            ang_dir.mkdir(parents=True, exist_ok=True)
            df_ang = df_all.sort_values(
                ["angular_dist_to_query","cb_dist","weight_overlap"],
                ascending=[True, True, False]
            ).reset_index(drop=True)
            tr, ta, ts = tolerance_binned_ranks(df_ang["angular_dist_to_query"].to_numpy(), tol=0.03)
            df_ang["angular_rank_tol03"] = tr
            df_ang["angular_group_anchor"] = ta
            df_ang["angular_group_size"]   = ts
            df_ang.to_csv(ang_dir / f"{sid}_candidates.csv", index=False)

            # ==============================================================
            # 2. Standard BLOSUM Pareto-gated
            # ==============================================================
            if run_standard:
                _progress(0.58, "Scoring with standard BLOSUM62…")
                df_bl = df_all.copy()
                df_bl["blosum_score"] = blosum_score_batch(seq, train_seqs_idx[idxs])

                df_bl = _run_pareto_pipeline(
                    df_bl, seq, sid, out_root, known_xr,
                    score_col="blosum_score", floor=blosum_floor,
                    output_subdir="candidates_pareto_blosum",
                    pareto_key="pareto_front_gated",
                    plot_dpi=plot_dpi, self_score=self_score,
                )
            else:
                df_bl = df_all.copy()   # still needed for zoomed UMAP below

            # ==============================================================
            # 3. TCR-facing weighted BLOSUM
            # ==============================================================
            if run_tcr:
                _progress(0.66, "Scoring with TCR-facing weighted BLOSUM…")
                df_tcr = df_all.copy()
                df_tcr["blosum_tcr_weighted"] = blosum_score_position_specific_batch(
                    seq, train_seqs_idx[idxs], _tcr_weights
                )

                _run_pareto_pipeline(
                    df_tcr, seq, sid, out_root, known_xr,
                    score_col="blosum_tcr_weighted", floor=blosum_floor,
                    output_subdir="candidates_pareto_tcr_weighted",
                    pareto_key="pareto_front_tcr_gated",
                    plot_dpi=plot_dpi, self_score=self_score,
                )

            if run_sasa:
                _progress(0.74, "Scoring with SASA-weighted BLOSUM…")
                try:
                    sasa_abs = compute_peptide_sasa(structure, residues)
                except Exception as e:
                    print(f"  ⚠ SASA failed ({e}) — uniform weights")
                    sasa_abs = np.full(9, np.nan, dtype=np.float32)

                sasa_rel = compute_relative_sasa(sasa_abs, seq)
                sasa_w   = sasa_to_blosum_weights(sasa_rel)

                df_sasa = df_all.copy()
                df_sasa["blosum_sasa_weighted"] = blosum_score_position_specific_batch(
                    seq, train_seqs_idx[idxs], sasa_w
                )

                sasa_dir = out_root / "candidates_pareto_sasa_weighted"
                sasa_dir.mkdir(parents=True, exist_ok=True)
                json.dump({
                    "query_sequence": seq, "structure_id": sid,
                    "sasa_absolute": [float(v) if not np.isnan(v) else None for v in sasa_abs],
                    "sasa_relative": [float(v) if not np.isnan(v) else None for v in sasa_rel],
                    "derived_weights": sasa_w.tolist(),
                }, open(sasa_dir / f"{sid}_sasa_weights.json", "w"), indent=2)

                _run_pareto_pipeline(
                    df_sasa, seq, sid, out_root, known_xr,
                    score_col="blosum_sasa_weighted", floor=blosum_floor,
                    output_subdir="candidates_pareto_sasa_weighted",
                    pareto_key="pareto_front_sasa_gated",
                    plot_dpi=plot_dpi, self_score=self_score,
                )

            if run_hse:
                _progress(0.82, "Scoring with HSE-weighted BLOSUM…")
                try:
                    hse_up, hse_down = compute_peptide_hse(structure, residues)
                except Exception as e:
                    print(f"  ⚠ HSE failed ({e}) — uniform weights")
                    hse_up   = np.full(9, np.nan, dtype=np.float32)
                    hse_down = np.full(9, np.nan, dtype=np.float32)

                hse_w = hse_to_blosum_weights(hse_up)

                df_hse = df_all.copy()
                df_hse["blosum_hse_weighted"] = blosum_score_position_specific_batch(
                    seq, train_seqs_idx[idxs], hse_w
                )

                hse_dir = out_root / "candidates_pareto_hse_weighted"
                hse_dir.mkdir(parents=True, exist_ok=True)
                json.dump({
                    "query_sequence": seq, "structure_id": sid,
                    "hse_up": [float(v) if not np.isnan(v) else None for v in hse_up],
                    "derived_weights": hse_w.tolist(),
                }, open(hse_dir / f"{sid}_hse_weights.json", "w"), indent=2)

                _run_pareto_pipeline(
                    df_hse, seq, sid, out_root, known_xr,
                    score_col="blosum_hse_weighted", floor=blosum_floor,
                    output_subdir="candidates_pareto_hse_weighted",
                    pareto_key="pareto_front_hse_gated",
                    plot_dpi=plot_dpi, self_score=self_score,
                )

            # ==============================================================
            # 5. Physicochemical (Atchley factor) scoring — anchor-zeroed uniform
            # ==============================================================
            if run_physchem:
                _progress(0.87, "Scoring with Atchley physicochemical factors…")
                # Fixed weights: uniform across all positions except HLA anchors
                # P2 and P9 (index 1, 8) zeroed — they are buried in the MHC groove
                # and do not contact the TCR.
                _PHYSCHEM_WEIGHTS = np.array(
                    [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32
                )

                df_physchem = df_all.copy()
                df_physchem["physchem_score"] = physicochemical_score_batch(
                    seq, train_seqs_idx[idxs], _PHYSCHEM_WEIGHTS
                )

                _run_pareto_pipeline(
                    df_physchem, seq, sid, out_root, known_xr,
                    score_col="physchem_score",
                    floor=utils.REGION_PHYSCHEM_FLOOR,
                    output_subdir="candidates_pareto_physchem",
                    pareto_key="pareto_front_physchem_gated",
                    plot_dpi=plot_dpi,
                    score_thresh=utils.REGION_PHYSCHEM_THRESH,
                    score_floor=utils.REGION_PHYSCHEM_FLOOR,
                    y_lim=(-30, 38),
                    # physchem uses Atchley factors, not BLOSUM self-score — no normalisation
                )

            # ==============================================================
            # Cluster assignment record
            # ==============================================================
            cos = cosine_similarity(feat36, medoids_feat[best_idx])
            conf = float("nan")
            ts_key = str(best_idx)
            if ts_key in train_stats:
                p50 = train_stats[ts_key].get("p50")
                p95 = train_stats[ts_key].get("p95")
                if p50 is not None and p95 is not None and p95 > p50:
                    if best_d <= p50:
                        conf = 1.0
                    elif best_d >= p95:
                        conf = 0.0
                    else:
                        conf = float(np.clip(1.0 - (best_d - p50) / (p95 - p50), 0.0, 1.0))

            umap_xy = np.array([np.nan, np.nan])
            if umap_model is not None:
                try:
                    umap_xy = umap_model.transform(feat36.reshape(1, -1)).ravel()
                except Exception:
                    pass
            umap_rows.append(umap_xy)

            records.append({
                "structure_id":              sid,
                "sequence":                  seq,
                "assigned_cluster":          best_idx,
                "assigned_cluster_1based":   best_idx + 1,
                "angular_distance_to_medoid": best_d,
                "second_best_cluster":       chosen2,
                "second_best_dist":          second_d,
                "distance_margin":           margin,
                "cosine_to_medoid_36d":      cos,
                "confidence":               conf,
                "umap_x":                   float(umap_xy[0]),
                "umap_y":                   float(umap_xy[1]),
            })

        except Exception as e:
            print(f"  ! Error processing {pdb_file.name}: {e}")
            import traceback; traceback.print_exc()

    if not records:
        raise RuntimeError("No peptides processed — check --input_dir")

    # ------------------------------------------------------------------
    # Write main output CSVs
    # ------------------------------------------------------------------
    out_df = pd.DataFrame(records)
    out_df.to_csv(out_root / "new_assignments.csv", index=False)
    out_df[["structure_id","umap_x","umap_y"]].to_csv(
        out_root / "new_umap_coords.csv", index=False
    )
    print(f"\n[ScopeTCR] Assignments → {out_root / 'new_assignments.csv'}")

    # ------------------------------------------------------------------
    # Overview plots
    # ------------------------------------------------------------------
    _progress(0.90, "Generating UMAP plot…")
    umap_arr = out_df[["umap_x","umap_y"]].to_numpy(dtype=float)

    if train_umap is not None and np.isfinite(umap_arr).any():
        plot_umap_publication(
            out_df=out_df, train_umap=train_umap, umap_rows=umap_arr,
            medoids_xy=medoids_xy, medoid_seqs=medoid_seqs,
            out_path=plots_dir / "umap_overview.png",
            dpi=plot_dpi,
        )

    _progress(1.0, "Done!")
    print("\n[ScopeTCR] Done!")
    return out_df


# ============================================================
# CLI entry point
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser(
        prog="scopetcr",
        description="ScopeTCR: conformational cross-reactivity screening for 9-mer pMHC peptides",
    )
    ap.add_argument("--input_dir", required=True,
                    help="Directory containing new 9-mer PDB files")
    ap.add_argument("--artifacts", default=None,
                    help="Artifacts dir (default: auto-download to ~/.scopetcr/artifacts)")
    ap.add_argument("--output_dir", required=True,
                    help="Root directory for all outputs")
    ap.add_argument(
        "--blosum",
        default="all",
        choices=BLOSUM_SCHEMES,
        metavar="SCHEME",
        help=BLOSUM_SCHEME_HELP,
    )
    ap.add_argument("--blosum_thresh",      type=float, default=20.0, metavar="FLOAT",
                    help="Min sequence score for the High_Priority region (default: 20.0)")
    ap.add_argument("--blosum_floor",       type=float, default=15.0, metavar="FLOAT",
                    help="Min sequence score to enter Pareto ranking (default: 15.0)")
    ap.add_argument("--angular_thresh",     type=float, default=0.30, metavar="FLOAT",
                    help="Angular distance boundary separating the High_Priority and "
                         "Moderate_Priority regions (default: 0.30)")
    ap.add_argument(
        "--tcr_weights",
        default=None,
        metavar="W1,W2,...,W9",
        help=(
            "Comma-separated per-position weights (9 values) for the TCR scoring scheme. "
            "P2 and P9 are anchor positions and are typically set to 0. "
            "Default: 0.0,0.0,0.4,2.0,2.0,2.0,1.5,0.8,0.0"
        ),
    )
    ap.add_argument("--download_artifacts", action="store_true",
                    help="Force re-download of artifacts even if they exist")
    args = ap.parse_args()

    tcr_weights = None
    if args.tcr_weights is not None:
        try:
            parsed = [float(x) for x in args.tcr_weights.split(",")]
        except ValueError:
            ap.error("--tcr_weights must be 9 comma-separated floats, e.g. 0,0,0.4,2,2,2,1.5,0.8,0")
        if len(parsed) != 9:
            ap.error(f"--tcr_weights expects exactly 9 values, got {len(parsed)}")
        tcr_weights = np.array(parsed, dtype=np.float32)

    artifacts_dir = get_artifacts(
        artifacts_dir=args.artifacts,
        force_download=args.download_artifacts,
    )
    run(input_dir=args.input_dir, artifacts_dir=artifacts_dir,
        output_dir=args.output_dir, blosum_scheme=args.blosum,
        blosum_thresh=args.blosum_thresh, blosum_floor=args.blosum_floor,
        angular_thresh=args.angular_thresh,
        tcr_weights=tcr_weights)


if __name__ == "__main__":
    main()