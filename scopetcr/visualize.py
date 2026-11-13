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
)


# ============================================================
# UMAP overview (publication-quality rendering)
# ============================================================

def plot_umap_overview(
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
        print(f"[Plot] Saved UMAP overview → {out_path}")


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

    q1  = (bl >= BT) & (ang <= AT)                  # High Priority        (green)
    q2  = (bl >= BT) & (ang >  AT)                  # Moderate Priority    (orange)
    fnp = (bl <  BT) & (bl >= BF) & (ang <= AT)     # Sequence Divergent   (blue)
    fnu = (bl <  BF) & (ang <= AT)                  # Chemically Weak      (red)
    q4  = (bl <  BT) & (ang >  AT)                  # Low Priority         (grey)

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
               label=f"Low Priority (n={q4.sum()})")
    ax.scatter(ang[q2],  bl[q2],  s=45,  alpha=0.55, color="#ff7f0e", edgecolors="none", zorder=3,
               label=f"Moderate Priority (n={q2.sum()})")
    ax.scatter(ang[fnu], bl[fnu], s=55,  alpha=0.60, color="#e07070", edgecolors="white", linewidths=0.4, zorder=4,
               label=f"Chemically Weak (n={fnu.sum()})")
    ax.scatter(ang[fnp], bl[fnp], s=65,  alpha=0.75, color="#1f77b4", edgecolors="white", linewidths=0.5, zorder=5,
               label=f"Sequence Divergent (n={fnp.sum()})")
    ax.scatter(ang[q1],  bl[q1],  s=65,  alpha=0.85, color="#2ca02c", edgecolors="black", linewidths=0.5, zorder=6,
               label=f"High Priority (n={q1.sum()})")

    # Shaded zones (use dynamic y limits so they scale with normalisation)
    _y_top = (y_lim[1] if y_lim is not None else 50)
    _y_bot = (y_lim[0] if y_lim is not None else -20)
    _x_right = (x_lim[1] if x_lim is not None else 0.8)
    _x_left  = (x_lim[0] if x_lim is not None else 0.0)
    ax.fill_between([_x_left, AT],  BT, _y_top, color="#2ca02c", alpha=0.05, zorder=0)
    ax.fill_between([AT, _x_right], BT, _y_top, color="#ff7f0e", alpha=0.04, zorder=0)
    ax.fill_between([_x_left, AT],  BF, BT,     color="#1f77b4", alpha=0.06, zorder=0)
    ax.fill_between([_x_left, AT],  _y_bot, BF, color="#e07070", alpha=0.06, zorder=0)
    ax.fill_between([AT, _x_right], _y_bot, BT, color="#bfbfbf", alpha=0.05, zorder=0)

    # Threshold lines
    ax.axhline(BT, color="black",    ls="--", lw=1.5, alpha=0.4)
    ax.axvline(AT, color="black",    ls="--", lw=1.5, alpha=0.4,
               label=f"Angular threshold ({AT})")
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
        f"BLOSUM62 (SASA-weighted){_norm_suffix}"                     if "sasa"     in blosum_col.lower() else
        f"BLOSUM62 (TCR-weighted){_norm_suffix}"                      if "tcr"      in blosum_col.lower() else
        f"BLOSUM62 Score{_norm_suffix}"
    )

    _y_min, _y_max = y_lim if y_lim is not None else (-20, 50)
    # Pad left of zero so the target star at x=0 does not sit on the y-axis.
    _x_min, _x_max = x_lim if x_lim is not None else (-0.02, 0.8)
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

# ============================================================
# Region sequence logos (High Priority / Sequence Divergent)
# ============================================================

# Letters are coloured by side-chain chemistry, never by region: the regions are
# identified by the panel frame instead, so the logo keeps its one real
# affordance — reading chemistry at a glance.
#
# Glycine and proline are pulled out of the usual "small/hydrophobic" bucket and
# given their own colour. They are the residues that dictate backbone
# conformation, so if the Sequence_Divergent region really is structure-driven
# they are what should stand out there; burying them in graphite would hide the
# signal the panel exists to show.
_AA_COLOURS = {}
for _residues, _colour in (
    ("GP",    "#d9880b"),   # conformational
    ("AVLIM", "#343a40"),   # hydrophobic
    ("FWY",   "#6a4c93"),   # aromatic
    ("STNQC", "#0f766e"),   # polar
    ("DE",    "#b3382c"),   # acidic
    ("KRH",   "#2b6cb0"),   # basic
):
    for _a in _residues:
        _AA_COLOURS[_a] = _colour

_REGION_PANELS = [
    ("High_Priority",      "#2ca02c", "High Priority"),
    ("Sequence_Divergent", "#1f77b4", "Sequence Divergent"),
]

_LOGO_MIN_SEQUENCES = 10
_PEPTIDE_LENGTH = 9


def _letter_patch(letter, x, y, width, height, colour):
    """A single glyph stretched to fill (x, y, width, height)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    tp = TextPath((0, 0), letter, size=1,
                  prop=FontProperties(family="DejaVu Sans", weight="bold"))
    bb = tp.get_extents()
    if bb.width <= 0 or bb.height <= 0:
        return None
    tr = (Affine2D()
          .translate(-bb.x0, -bb.y0)
          .scale(width / bb.width, height / bb.height)
          .translate(x, y))
    return PathPatch(tr.transform_path(tp), facecolor=colour, edgecolor="none")


def _information_content(column):
    """
    Shannon information in bits for one alignment column, with the usual
    small-sample correction. Returns (bits, [(residue, fraction), ...]).

    The correction e_n = 19 / (2 n ln2) matters here because a region can hold
    a few dozen peptides, where raw entropy is biased upward and the logo would
    overstate conservation.
    """
    n = len(column)
    if n == 0:
        return 0.0, []
    counts = {}
    for aa in column:
        counts[aa] = counts.get(aa, 0) + 1
    freqs = {aa: c / n for aa, c in counts.items()}
    entropy = -sum(p * np.log2(p) for p in freqs.values() if p > 0)
    correction = 19.0 / (2.0 * n * np.log(2.0))
    bits = max(np.log2(20) - (entropy + correction), 0.0)
    return bits, sorted(freqs.items(), key=lambda kv: kv[1])


def _draw_logo_panel(ax, sequences, colour, label, y_max):
    """One logo panel. Returns True if a logo was drawn."""
    n = len(sequences)
    ax.set_xlim(0, _PEPTIDE_LENGTH)
    ax.set_ylim(0, y_max)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(2.0)
        ax.spines[side].set_color(colour)

    ax.set_title(f"{label}   n = {n}", fontsize=15, fontweight="bold",
                 color=colour, loc="left", pad=8)

    if n < _LOGO_MIN_SEQUENCES:
        # Below this, Shannon information is mostly sampling noise; say so
        # rather than drawing a logo a reader would over-interpret.
        msg = ("no peptides in this region" if n == 0 else
               f"only {n} peptide{'s' if n > 1 else ''}\ntoo few for a logo")
        ax.text(_PEPTIDE_LENGTH / 2, y_max / 2, msg,
                ha="center", va="center", fontsize=13, color="#6b7280")
        ax.set_yticks([])
        return False

    # Residues contributing less than this are dropped: at a few hundred
    # sequences the tail is dozens of sub-pixel slivers that read as a smear
    # along the baseline and hide the letters that matter.
    min_height = 0.012 * y_max

    for i in range(_PEPTIDE_LENGTH):
        bits, freqs = _information_content([s[i] for s in sequences])
        y = 0.0
        for aa, frac in freqs:                       # smallest first, tallest on top
            h = frac * bits
            if h < min_height:
                continue
            patch = _letter_patch(aa, i + 0.08, y, 0.84, h,
                                  _AA_COLOURS.get(aa, "#343a40"))
            if patch is not None:
                ax.add_patch(patch)
            y += h

    ax.set_ylabel("bits", fontsize=13)
    ax.set_yticks(np.arange(0, y_max + 0.01, 1.0))
    ax.tick_params(labelsize=12)
    return True


def plot_region_logos(df: pd.DataFrame, query_seq: str, out_path=None,
                      dpi: int | None = None):
    """
    Stacked 9-mer sequence logos for the High Priority (green) and Sequence
    Divergent (blue) regions, with the target sequence aligned above them.

    The two regions share the angular gate and differ only on the sequence
    threshold, so reading one against the other isolates what the sequence axis
    adds once backbone similarity is held constant.

    ``df`` must already carry a ``region`` column (as written by
    ``_save_region_csvs``). Sequences are de-duplicated per region, because a
    peptide with several predicted structures would otherwise be counted once
    per structure and bias the logo.
    """
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 13,
    })

    by_region = {}
    for region, _colour, _label in _REGION_PANELS:
        seqs = df.loc[df["region"] == region, "train_sequence"]
        seqs = [s for s in dict.fromkeys(seqs.astype(str))
                if len(s) == _PEPTIDE_LENGTH]
        by_region[region] = seqs

    # A shared y scale, so stack heights are comparable between the panels.
    y_max = 1.0
    for region, _c, _l in _REGION_PANELS:
        seqs = by_region[region]
        if len(seqs) >= _LOGO_MIN_SEQUENCES:
            for i in range(_PEPTIDE_LENGTH):
                bits, _ = _information_content([s[i] for s in seqs])
                y_max = max(y_max, bits)
    y_max = float(np.ceil(y_max))

    # Aspect matches plot_mimic_prioritisation (13:10) so the two figures line
    # up when shown side by side.
    fig = plt.figure(figsize=(9, 7))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.22, 1, 1], hspace=0.30)
    ax_target = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[1]), fig.add_subplot(gs[2])]

    # Target sequence, aligned to the logo columns
    ax_target.set_xlim(0, _PEPTIDE_LENGTH)
    ax_target.set_ylim(0, 1)
    ax_target.axis("off")
    ax_target.text(-0.02, 0.5, "Target", ha="right", va="center",
                   fontsize=13, color="#6b7280", transform=ax_target.transAxes)
    for i, ch in enumerate(str(query_seq)[:_PEPTIDE_LENGTH]):
        ax_target.text(i + 0.5, 0.45, ch, ha="center", va="center",
                       fontsize=22, fontweight="bold", family="monospace",
                       color=_AA_COLOURS.get(ch, "#343a40"))

    for ax, (region, colour, label) in zip(axes, _REGION_PANELS):
        _draw_logo_panel(ax, by_region[region], colour, label, y_max)

    for ax in axes:
        ax.set_xticks(np.arange(_PEPTIDE_LENGTH) + 0.5)
    axes[0].set_xticklabels([])
    axes[1].set_xticklabels([f"P{i+1}" for i in range(_PEPTIDE_LENGTH)],
                            fontsize=12)

    if out_path:
        plt.savefig(out_path, dpi=dpi if dpi is not None else 300,
                    bbox_inches="tight")
    plt.close()
    plt.rcParams.update(plt.rcParamsDefault)
