"""
scopetcr/visualize.py
---------------------
All plotting functions.  Pure output — no CSV writing, no clustering logic.
"""

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Import module so threshold constants are read dynamically at call time
# (not copied at import time — allows run-time overrides to take effect)
import scopetcr.utils as _utils
from scopetcr.utils import (
    best_angular_known,
    get_cluster_color,
    truncate_text,
)


# ============================================================
# UMAP overview (standard)
# ============================================================

def plot_umap_overview(
    out_df: pd.DataFrame,
    train_umap: np.ndarray,
    umap_rows: np.ndarray,
    medoids_xy=None,
    out_path: Path = None,
):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("white")

    ax.scatter(train_umap[:, 0], train_umap[:, 1],
               s=8, alpha=0.12, linewidths=0, color="#7f7f7f", zorder=1)

    finite = np.isfinite(umap_rows).all(axis=1)
    xy = umap_rows[finite]
    df = out_df.loc[finite].copy()

    if not df.empty:
        uniq = sorted(df["assigned_cluster"].unique())
        c2col = {c: get_cluster_color(c) for c in uniq}
        handles, labels = [], []

        for c in uniq:
            mask = (df["assigned_cluster"] == c).values
            ax.scatter(xy[mask, 0], xy[mask, 1],
                       s=60, alpha=0.95, edgecolors="white", linewidths=0.6,
                       c=c2col[c], zorder=3)
            for (x, y), sid in zip(xy[mask], df.loc[mask, "structure_id"]):
                ax.text(x, y, str(sid), fontsize=8, ha="left", va="bottom",
                        alpha=0.9, zorder=4)

            entries = [f"{sid} ({seq})" for sid, seq in
                       zip(df.loc[mask, "structure_id"], df.loc[mask, "sequence"])]
            if len(entries) > 3:
                leg = f"Cluster {int(c)+1} ({entries[0]}, +{len(entries)-1} more)"
            else:
                leg = f"Cluster {int(c)+1} (" + ", ".join(entries) + ")"
            handles.append(Line2D([0], [0], marker="o", linestyle="",
                                  markersize=8, markerfacecolor=c2col[c],
                                  markeredgecolor="white"))
            labels.append(truncate_text(leg, 80))

        if medoids_xy is not None:
            for c in uniq:
                try:
                    x, y = medoids_xy[int(c)]
                    ax.scatter([x], [y], s=90, marker="*",
                               facecolors="white", edgecolors="black",
                               linewidths=1.2, zorder=5)
                except Exception:
                    pass
            handles.append(Line2D([0], [0], marker="*", linestyle="",
                                  markersize=10, markeredgecolor="black",
                                  markerfacecolor="white"))
            labels.append("Cluster medoid")

        ax.legend(handles, labels, loc="best", frameon=True, framealpha=0.96, fontsize=7)

    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    ax.set_title("UMAP: New peptides over training landscape")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# Publication-quality UMAP
# ============================================================

def plot_umap_publication(
    out_df: pd.DataFrame,
    train_umap: np.ndarray,
    umap_rows: np.ndarray,
    medoids_xy=None,
    medoid_seqs=None,
    out_path: Path = None,
    dpi: int = None,
):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.linewidth": 2.2,
        "font.size": 18,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "legend.fontsize": 10,
    })

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(train_umap[:, 0], train_umap[:, 1],
               s=12, alpha=0.12, color="gray", zorder=1)

    finite = np.isfinite(umap_rows).all(axis=1)
    xy = umap_rows[finite]
    df = out_df.loc[finite].copy()

    handles, labels = [], []
    for c in sorted(df["assigned_cluster"].unique()):
        sub = df[df["assigned_cluster"] == c]
        color = get_cluster_color(c)

        ax.scatter(sub["umap_x"], sub["umap_y"],
                   s=300, color=color, edgecolors="black", linewidths=2, zorder=4)

        medoid_seq_str = ""
        if medoid_seqs is not None:
            try:
                medoid_seq_str = f"  Medoid: {medoid_seqs[int(c)]}\n"
            except (IndexError, KeyError):
                pass

        entries = [
            f"{row.sequence} | C{int(row.assigned_cluster)+1} | "
            f"ang:{row.angular_distance_to_medoid:.2f} | cos:{row.cosine_to_medoid_36d:.2f}"
            for _, row in sub.iterrows()
        ]
        lines = []
        for i in range(0, len(entries), 2):
            lines.append(", ".join(entries[i: i + 2]))
        label_text = f"Cluster {c+1}:\n{medoid_seq_str}  " + "\n  ".join(lines)

        handles.append(Line2D([0], [0], marker="o", linestyle="",
                               markersize=12, markerfacecolor=color,
                               markeredgecolor="white", markeredgewidth=2))
        labels.append(label_text)

    if medoids_xy is not None:
        for c in sorted(df["assigned_cluster"].unique()):
            try:
                x, y = medoids_xy[int(c)]
                ax.scatter(x, y, s=400, marker="D",
                           facecolors=get_cluster_color(c), edgecolors="black",
                           linewidths=2, alpha=0.9, zorder=5)
            except Exception:
                pass
        handles.append(Line2D([0], [0], marker="D", linestyle="",
                               markersize=12, markerfacecolor="gray",
                               markeredgecolor="black", markeredgewidth=2))
        labels.append("Cluster medoid")

    ax.set_xlabel("UMAP 1", fontsize=26)
    ax.set_ylabel("UMAP 2", fontsize=26)
    ax.set_title("Inferred peptides on training conformational landscape",
                 fontsize=20, pad=20)
    ax.tick_params(labelsize=20, width=2.2, length=7)
    for spine in ax.spines.values():
        spine.set_linewidth(2.2)

    legend = ax.legend(handles, labels, loc="upper right",
                       frameon=True, framealpha=0.96, fontsize=14,
                       edgecolor="black", fancybox=True,
                       handlelength=1.2, handletextpad=0.6,
                       labelspacing=0.6, borderpad=0.8)
    for t in legend.get_texts():
        t.set_fontweight("bold")

    ax.grid(False)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=dpi if dpi is not None else 600)
    plt.close()
    plt.rcParams.update(plt.rcParamsDefault)
    if out_path:
        print(f"[Plot] Saved publication UMAP → {out_path}")


# ============================================================
# Zoomed cluster UMAP (Pareto-gated)
# ============================================================

def plot_umap_zoom_pareto(
    train_umap, train_labels, train_ids, train_seqs,
    new_xy, new_seq,
    best_idx, top_train_idxs,
    top_blosum_scores, top_ang_dist, top_pareto_front,
    out_path=None,
):
    fig, ax = plt.subplots(figsize=(6, 6))
    mask = train_labels == best_idx
    ax.scatter(train_umap[mask, 0], train_umap[mask, 1],
               s=18, alpha=0.15, color="gray", zorder=1)

    handles, labels = [], []
    for i, idx in enumerate(top_train_idxs, start=1):
        x, y = train_umap[idx]
        ax.scatter(x, y, s=200, color="#d62728", edgecolors="black",
                   linewidths=1, zorder=3)
        ax.text(x, y, str(i), fontsize=13, fontweight="bold",
                ha="center", va="center", zorder=4)

        seq = train_seqs[idx]
        handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=8,
                               markerfacecolor="#d62728", markeredgecolor="black"))
        labels.append(
            f"{i}: {seq} | C{int(train_labels[idx])+1} "
            f"| PF{int(top_pareto_front[i-1])+1} "
            f"| B:{int(top_blosum_scores[i-1])} "
            f"| ang:{top_ang_dist[i-1]:.2f}"
        )

    color = get_cluster_color(best_idx)
    if new_xy is not None:
        ax.scatter(new_xy[0, 0], new_xy[0, 1], s=320, marker="*",
                   color=color, edgecolors="black", linewidths=2, zorder=5)
        handles.insert(0, Line2D([0], [0], marker="*", linestyle="",
                                  markersize=14, markerfacecolor=color,
                                  markeredgecolor="black"))
        labels.insert(0, f"Target: {new_seq} | assigned C{best_idx+1}")

    ax.legend(handles, labels, loc="best", frameon=True, framealpha=0.95,
              fontsize=8, edgecolor="black")
    ax.set_xlabel("UMAP 1", fontweight="bold")
    ax.set_ylabel("UMAP 2", fontweight="bold")
    ax.set_title(f"Pareto-gated mimicry — Cluster {best_idx+1}",
                 fontsize=16, fontweight="bold")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# Mimic prioritisation scatter (region classification)
# ============================================================

def plot_mimic_prioritisation(
    df: pd.DataFrame,
    query_seq: str,
    sid: str,
    blosum_col: str = "blosum_score",
    known_xr: list = None,
    out_path: Path = None,
    dpi: int = None,
    score_thresh: float = None,
    score_floor: float = None,
    y_lim: tuple = None,
    x_lim: tuple = None,
    score_normalise: float = None,
):
    if known_xr is None:
        known_xr = []

    BT  = _utils.REGION_BLOSUM_THRESH if score_thresh is None else score_thresh
    BF  = _utils.REGION_BLOSUM_FLOOR  if score_floor  is None else score_floor
    AT  = _utils.REGION_ANGULAR_THRESH
    AB  = _utils.REGION_ANGULAR_BORDERLINE

    ang = df["angular_dist_to_query"].values
    bl  = df[blosum_col].values

    # Optional normalisation: express scores as % of query self-score
    _norm = score_normalise if (score_normalise is not None and score_normalise > 0) else None
    if _norm is not None:
        bl  = bl  / _norm * 100.0
        BT  = BT  / _norm * 100.0
        BF  = BF  / _norm * 100.0
        if y_lim is not None:
            y_lim = (y_lim[0] / _norm * 100.0,
                     y_lim[1] / _norm * 100.0)
        else:
            y_lim = (-45, 110)  # sensible default for normalised axis

    q1  = (bl >= BT) & (ang <= AT)
    qB  = (bl >= BT) & (ang >  AT) & (ang <= AB)
    q2  = (bl >= BT) & (ang >  AB)
    fnp = (bl <  BT) & (bl >= BF)  & (ang <= AT)
    fnu = (bl <  BF) & (ang <= AT)
    q4  = (bl <  BT) & (ang >  AT)

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.linewidth": 2.0, "font.size": 18,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
    })

    fig, ax = plt.subplots(figsize=(13, 10))

    # Low Priority is deliberately faint on peptidome screens, where it is tens
    # of thousands of points. On a small hand-picked candidate set every point
    # matters, so scale it up rather than rendering an apparently empty plot.
    _sparse = len(ang) < 500
    ax.scatter(ang[q4],  bl[q4],
               s=55 if _sparse else 28,
               alpha=0.65 if _sparse else 0.20,
               color="#bfbfbf",
               edgecolors="white" if _sparse else "none",
               linewidths=0.4 if _sparse else 0.0, zorder=1,
               label=f"Low Priority Candidate (n={q4.sum()})")
    ax.scatter(ang[qB],  bl[qB],  s=55,  alpha=0.70, color="#9467bd", edgecolors="white", linewidths=0.4, zorder=2,
               label=f"Moderate Priority Mimic (n={qB.sum()})")
    ax.scatter(ang[q2],  bl[q2],  s=45,  alpha=0.55, color="#ff7f0e", edgecolors="none", zorder=3,
               label=f"Seq Similar / Structure Divergent (n={q2.sum()})")
    ax.scatter(ang[fnu], bl[fnu], s=55,  alpha=0.60, color="#e07070", edgecolors="white", linewidths=0.4, zorder=4,
               label=f"Structure Similar / Chemically Weak (n={fnu.sum()})")
    ax.scatter(ang[fnp], bl[fnp], s=65,  alpha=0.75, color="#1f77b4", edgecolors="white", linewidths=0.5, zorder=5,
               label=f"Structure Similar / Seq Divergent (n={fnp.sum()})")
    ax.scatter(ang[q1],  bl[q1],  s=65,  alpha=0.85, color="#2ca02c", edgecolors="black", linewidths=0.5, zorder=6,
               label=f"High Priority Mimic (n={q1.sum()})")

    # Shaded zones (use dynamic y limits so they scale with normalisation)
    _y_top = (y_lim[1] if y_lim is not None else 50)
    _y_bot = (y_lim[0] if y_lim is not None else -20)
    _x_right = (x_lim[1] if x_lim is not None else 0.8)
    ax.fill_between([0, AT],        BT, _y_top, color="#2ca02c", alpha=0.05, zorder=0)
    ax.fill_between([AT, AB],       BT, _y_top, color="#9467bd", alpha=0.04, zorder=0)
    ax.fill_between([AB, _x_right], BT, _y_top, color="#ff7f0e", alpha=0.04, zorder=0)
    ax.fill_between([0, AT],   BF, BT,     color="#1f77b4", alpha=0.06, zorder=0)
    ax.fill_between([0, AT],   _y_bot, BF, color="#e07070", alpha=0.06, zorder=0)

    # Threshold lines
    ax.axhline(BT, color="black",    ls="--", lw=1.5, alpha=0.4)
    ax.axvline(AT, color="black",    ls="--", lw=1.5, alpha=0.4)
    ax.axvline(AB, color="#9467bd",  ls=":",  lw=2.0, alpha=0.75,
               label=f"Moderate Priority Mimic boundary ({AB})")
    ax.axhline(BF, color="#e07070",  ls=":",  lw=2,   alpha=0.6,
               label=f"Sequence score floor ({BF:.1f})")

    # Known XR overlay
    def _norm_y(val):
        return val / _norm * 100.0 if _norm is not None else val

    if known_xr:
        all_k = df[df["train_sequence"].isin(known_xr)]
        if not all_k.empty:
            ax.scatter(all_k["angular_dist_to_query"], all_k[blosum_col].map(_norm_y),
                       s=120, marker="D", facecolors="none", edgecolors="#d62728",
                       linewidths=1.2, alpha=0.25, zorder=10)

        best_k = best_angular_known(df, known_xr)
        if not best_k.empty:
            ax.scatter(best_k["angular_dist_to_query"], best_k[blosum_col].map(_norm_y),
                       s=220, marker="D", facecolors="none", edgecolors="#d62728",
                       linewidths=2.5, zorder=15, label="Known XR (best angular)")
            for _, r in best_k.iterrows():
                ax.annotate(r["train_sequence"],
                            xy=(r["angular_dist_to_query"], _norm_y(r[blosum_col])),
                            xytext=(8, 8), textcoords="offset points",
                            fontsize=8, fontweight="bold", color="black",
                            arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                            zorder=20)

    # Target peptide
    tr = df[df["train_sequence"] == query_seq]
    if not tr.empty:
        bt = tr.loc[tr["angular_dist_to_query"].idxmin()]
        ax.scatter(bt["angular_dist_to_query"], _norm_y(bt[blosum_col]),
                   s=300, marker="*", color="gold", edgecolors="black",
                   linewidths=1.5, zorder=25, label=f"Target: {query_seq}")

    _norm_suffix = " (% of self-score)" if score_normalise is not None else ""
    blosum_label = (
        "Physicochemical Score (Atchley 5-factor)"                    if "physchem" in blosum_col.lower() else
        f"BLOSUM62 (SASA-weighted){_norm_suffix}"                     if "sasa"     in blosum_col.lower() else
        f"BLOSUM62 (TCR-weighted){_norm_suffix}"                      if "tcr"      in blosum_col.lower() else
        f"BLOSUM62 Score{_norm_suffix}"
    )

    _y_min, _y_max = y_lim if y_lim is not None else (-20, 50)
    _x_min, _x_max = x_lim if x_lim is not None else (0, 0.8)
    ax.set_xlim(_x_min, _x_max)
    ax.set_ylim(_y_min, _y_max)
    ax.set_xticks(np.arange(0, _x_max + 1e-9, 0.1))
    ax.set_yticks(np.arange(_y_min, _y_max + 1, 10))
    ax.set_xlabel("Angular Distance to Query", fontsize=16)
    ax.set_ylabel(blosum_label, fontsize=16)
    # On a sparse candidate set the fixed lower-right legend can sit directly on
    # top of the points; let matplotlib choose a location that avoids the data.
    ax.legend(fontsize=15, loc="best" if _sparse else "lower right", framealpha=0.95)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(2)

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=dpi if dpi is not None else 400)
    plt.close()
    plt.rcParams.update(plt.rcParamsDefault)