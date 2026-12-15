"""
ScopeTCR Web App
----------------
Streamlit interface for uploading a 9-mer pMHC PDB, running ScopeTCR inference,
and viewing/downloading results.
"""

import os
# Must be set before numba/umap are imported — Streamlit is multi-threaded and
# Numba's default workqueue threading layer is not thread-safe in that context.
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import base64
import io
import shutil
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st
from Bio import PDB

import numpy as np
import scopetcr.utils as _utils
from scopetcr.artifacts import get_artifacts
from scopetcr.inference import run as scopetcr_run, load_artifacts as _load_artifacts
from scopetcr.score_custom import score_custom
from scopetcr.utils import _select_peptide_chain, _extract_9mer_sequence

# ──────────────────────────────────────────────────────────────────────────────
# Cached artifact loading + Numba pre-warm (runs once at server startup)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading artifacts and warming up model…")
def _load_artifacts_cached(artifacts_dir: str) -> dict:
    data = _load_artifacts(artifacts_dir)
    if data["umap_model"] is not None:
        try:
            data["umap_model"].transform(np.zeros((1, 36), dtype=np.float32))
        except Exception:
            pass
    return data


# Pre-load default artifacts at server startup so first Run click is instant
try:
    _load_artifacts_cached(str(get_artifacts()))
except Exception:
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────

_ICON = Path(__file__).resolve().parent / "assets" / "icon3.png"

# Pass a decoded image rather than a path string: Streamlit interprets a bare
# string as an emoji / Material icon first, and silently keeps its own favicon.
try:
    from PIL import Image as _PILImage
    _PAGE_ICON = _PILImage.open(_ICON) if _ICON.exists() else "🎯"
except Exception:
    _PAGE_ICON = str(_ICON) if _ICON.exists() else "🎯"

st.set_page_config(
    page_title="SCoPETCR",
    page_icon=_PAGE_ICON,
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — parameters
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Parameters")

    st.subheader("Artifacts")
    artifacts_input = st.text_input(
        "Artifacts directory",
        value="",
        placeholder="e.g. /path/to/artifacts",
        help="Path to the training artifacts directory (medoids, UMAP model, etc.).",
    )
    artifacts_path_override = Path(artifacts_input.strip()) if artifacts_input.strip() else None
    if artifacts_path_override is not None:
        if not artifacts_path_override.exists():
            st.error(f"Path not found: {artifacts_path_override}")
            artifacts_path_override = None
        elif not (artifacts_path_override / "medoids_phi.npy").exists():
            st.error("Directory found but missing artifact files (e.g. medoids_phi.npy).")
            artifacts_path_override = None
        else:
            st.success("Using local artifacts")

    st.subheader("Sequence Scoring Scheme")
    _seq_scheme = st.selectbox(
        "Scheme",
        options=["Standard", "TCR facing weighted", "SASA"],
        index=0,
        help=(
            "**Standard**: uniform BLOSUM62\n\n"
            "**TCR facing weighted**: P4–P7 upweighted, anchor positions zeroed\n\n"
            "**SASA**: solvent-exposure weighted (needs full pMHC complex)"
        ),
    )
    # Kept as a list so the downstream result collection and display code,
    # which iterates over schemes, works unchanged.
    seq_schemes = [_seq_scheme]

    if "SASA" in seq_schemes:
        st.info(
            "SASA scheme works best with the full pMHC complex (all chains). "
            "Peptide-only PDBs will fall back to uniform weights.",
        )

    # TCR per-position weights (only shown when TCR scheme is active)
    _TCR_WEIGHT_DEFAULTS = "0.0,0.0,0.4,2.0,2.0,2.0,1.5,0.8,0.0"
    tcr_weights_arr = None
    if "TCR facing weighted" in seq_schemes:
        tcr_weights_raw = st.text_input(
            "TCR per-position weights (P1–P9)",
            value=_TCR_WEIGHT_DEFAULTS,
            help=(
                "Nine comma-separated weights for the TCR-facing scheme. "
                "Anchor positions (P2, P9) should be 0. "
                f"Default: {_TCR_WEIGHT_DEFAULTS}"
            ),
            key="tcr_weights_input",
        )
        try:
            _parsed = [float(x) for x in tcr_weights_raw.split(",")]
            if len(_parsed) != 9:
                st.error("TCR weights must have exactly 9 comma-separated values.")
            else:
                tcr_weights_arr = np.array(_parsed, dtype=np.float32)
        except ValueError:
            st.error("TCR weights must be numbers, e.g. 0,0,0.4,2,2,2,1.5,0.8,0")

    # Build the set of internal scheme names to pass to scopetcr_run().
    _SEQ_SCHEME_INTERNAL = {
        "Standard":            "standard",
        "TCR facing weighted": "tcr",
        "SASA":                "sasa",
    }
    _selected_internal = {_SEQ_SCHEME_INTERNAL[s] for s in seq_schemes}
    blosum_scheme_internal = _selected_internal if _selected_internal else {"standard"}

    _BLOSUM_DEFAULTS = {"blosum_thresh": 20.0, "blosum_floor": 15.0}
    _ANGULAR_DEFAULTS = {"angular_thresh": 0.30}

    col_b1, col_b2 = st.columns([3, 1])
    with col_b1:
        st.subheader("Sequence Thresholds")
    with col_b2:
        st.write("")
        if st.button("Reset", key="reset_blosum"):
            for k, v in _BLOSUM_DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()

    blosum_thresh = st.number_input(
        "High Priority threshold",
        value=_BLOSUM_DEFAULTS["blosum_thresh"],
        min_value=0.0,
        step=1.0,
        key="blosum_thresh",
        help="Minimum sequence score for a candidate to enter the High Priority region.",
    )
    blosum_floor = st.number_input(
        "Sequence score floor",
        value=_BLOSUM_DEFAULTS["blosum_floor"],
        min_value=0.0,
        step=1.0,
        key="blosum_floor",
        help="Minimum sequence score to be included in Pareto ranking at all.",
    )
    if blosum_floor > blosum_thresh:
        st.error(
            "Sequence score floor cannot be higher than the High Priority threshold."
        )

    col_a1, col_a2 = st.columns([3, 1])
    with col_a1:
        st.subheader("Angular Threshold")
    with col_a2:
        st.write("")
        if st.button("Reset", key="reset_angular"):
            for k, v in _ANGULAR_DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()

    angular_thresh = st.number_input(
        "Angular threshold",
        value=_ANGULAR_DEFAULTS["angular_thresh"],
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        format="%.2f",
        key="angular_thresh",
        help=(
            "Single angular distance boundary. At or below it a candidate is "
            "High Priority, Sequence Divergent or Chemically Weak depending on "
            "its sequence score. Above it a candidate is Moderate Priority or "
            "Low Priority."
        ),
    )

    st.markdown("---")
    st.caption("Pre-trained artifacts are auto-downloaded on first run (~/.scopetcr/artifacts).")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

_PARSER = PDB.PDBParser(QUIET=True)

REGION_LABELS = list(_utils.REGION_NAMES)

REGION_COLOUR_LABELS = {
    "High_Priority":      "High Priority (Green)",
    "Moderate_Priority":  "Moderate Priority (Orange)",
    "Sequence_Divergent": "Sequence Divergent (Blue)",
    "Chemically_Weak":    "Chemically Weak (Red)",
    "Low_Priority":       "Low Priority (Grey)",
}

SCHEME_SUBDIRS = {
    "Standard":            "candidates_pareto_blosum",
    "TCR facing weighted": "candidates_pareto_tcr_weighted",
    "SASA":                "candidates_pareto_sasa_weighted",
}


def _render_results(fallback_sid: str, default_schemes: list):
    """Render plots, downloads and log from st.session_state. Shared by both modes."""
    results = st.session_state.get("results", {})
    log     = st.session_state.get("log", "")
    display_sid = st.session_state.get("sid", fallback_sid)

    if not results:
        st.warning("No results to display.")
        st.stop()

    st.markdown("---")
    st.header("Results")

    # ── Mimic prioritisation plots ─────────────────────────────────────────
    scheme_keys = st.session_state.get("display_schemes", default_schemes)
    scheme_plot_keys = [s for s in scheme_keys if f"mimic_prioritisation_{s}" in results["plots"]]

    if scheme_plot_keys:
        st.subheader("Mimic Prioritisation")

        has_normalised = any(
            f"mimic_prioritisation_{s}_normalised" in results["plots"]
            for s in scheme_plot_keys
        )
        if has_normalised:
            score_display = st.radio(
                "Score display",
                options=["Raw score", "Normalised (% of self-score)"],
                horizontal=True,
                help=(
                    "**Raw score**: sum of BLOSUM62 substitution scores across 9 positions.  \n"
                    "**Normalised**: raw score expressed as a percentage of the query's self-score "
                    "(i.e. score if compared to itself). Makes thresholds comparable across "
                    "different query peptides."
                ),
            )
            use_normalised = score_display == "Normalised (% of self-score)"
        else:
            use_normalised = False

        # One scheme per row: its prioritisation scatter on the left, the region
        # logos for that same scheme on the right. The regions are defined per
        # scheme, so a logo only means anything beside the plot it came from.
        for s in scheme_plot_keys:
            label = f"{s} BLOSUM62"
            norm_key = f"mimic_prioritisation_{s}_normalised"
            raw_key  = f"mimic_prioritisation_{s}"
            if use_normalised and norm_key in results["plots"]:
                img_key, caption = norm_key, f"{label} (normalised)"
            else:
                img_key, caption = raw_key, label

            cols = st.columns(2)
            if img_key in results["plots"]:
                cols[0].image(results["plots"][img_key], caption=caption,
                              use_container_width=True)
            logo_key = f"region_logos_{s}"
            if logo_key in results["plots"]:
                cols[1].image(
                    results["plots"][logo_key],
                    caption=f"{label}: sequence logos for the High Priority "
                            f"and Sequence Divergent regions",
                    use_container_width=True,
                )

    # ── UMAP plot (peptidome screen only) ──────────────────────────────────
    # Rendered in one half of a two-column row so it matches the width of a
    # single mimic prioritisation plot above; full width made it dominate the
    # page. The two figures are 12x9 and 13x10, so the heights line up too.
    if "umap_overview.png" in results["plots"]:
        st.subheader("UMAP Cluster Assignment")
        umap_cols = st.columns(2)
        umap_cols[0].image(
            results["plots"]["umap_overview.png"],
            caption="Query peptides on the training conformational landscape",
            use_container_width=True,
        )

    # ── CSV downloads ──────────────────────────────────────────────────────
    st.subheader("Download Results")

    if results.get("assignments"):
        st.download_button(
            "⬇ Download cluster assignments (new_assignments.csv)",
            data=results["assignments"],
            file_name=f"{display_sid}_assignments.csv",
            mime="text/csv",
        )

    if "angular" in results.get("csvs", {}):
        st.download_button(
            "⬇ Download candidates by angular distance",
            data=results["csvs"]["angular"],
            file_name=f"{display_sid}_by_angular_distance.csv",
            mime="text/csv",
        )

    if "peptide_protein_map" in results.get("csvs", {}):
        st.download_button(
            "⬇ Download peptide to source-protein map",
            data=results["csvs"]["peptide_protein_map"],
            file_name=f"{display_sid}_peptide_protein_map.csv",
            mime="text/csv",
            help="One row per peptide/protein occurrence, for peptides found in "
                 "more than one protein.",
        )

    for s in scheme_keys:
        if s not in results.get("csvs", {}):
            continue
        scheme_csvs = results["csvs"][s]
        if not scheme_csvs:
            continue
        scheme_label = f"{s.upper()} BLOSUM62"
        st.markdown(f"**{scheme_label}:**")

        all_key = f"{s}_all"
        if all_key in results.get("csvs", {}):
            st.download_button(
                f"⬇ All candidates, {scheme_label} (Pareto-ranked, all regions)",
                data=results["csvs"][all_key],
                file_name=f"{display_sid}_{s}_all_candidates.csv",
                mime="text/csv",
                key=f"dl_{s}_all",
            )

        region_cols = st.columns(3)
        for idx, region in enumerate(REGION_LABELS):
            if region in scheme_csvs:
                region_cols[idx % 3].download_button(
                    f"⬇ {REGION_COLOUR_LABELS[region]}",
                    data=scheme_csvs[region],
                    file_name=f"{display_sid}_{s}_{region}.csv",
                    mime="text/csv",
                    key=f"dl_{s}_{region}",
                )

    if log:
        with st.expander("Run log"):
            st.code(log, language=None)


def _validate_pdb(pdb_bytes: bytes) -> tuple[bool, str, str]:
    """
    Parse PDB bytes and check for a valid 9-mer peptide chain.

    Returns (ok, sequence, error_message).
    """
    try:
        handle = io.StringIO(pdb_bytes.decode("utf-8", errors="replace"))
        structure = _PARSER.get_structure("query", handle)
    except Exception as exc:
        return False, "", f"Could not parse PDB file: {exc}"

    residues = _select_peptide_chain(structure)
    if not residues:
        return False, "", (
            "No valid peptide chain found. The PDB must contain at least one chain "
            "with 8–15 standard amino acid residues."
        )

    n = len(residues)
    if n != 9:
        seq = _extract_9mer_sequence(residues)
        return False, seq, (
            f"Peptide chain has {n} residue(s). ScopeTCR requires exactly 9. "
            f"Detected sequence: {seq}"
        )

    seq = _extract_9mer_sequence(residues)
    if "X" in seq:
        return False, seq, (
            f"Peptide chain contains non-standard residues (sequence: {seq}). "
            "Please provide a PDB with only standard amino acids."
        )

    return True, seq, ""


def _patch_thresholds(bt, bf, at):
    _utils.REGION_BLOSUM_THRESH  = bt
    _utils.REGION_BLOSUM_FLOOR   = bf
    _utils.REGION_ANGULAR_THRESH = at


def _restore_thresholds():
    _utils.REGION_BLOSUM_THRESH  = 20
    _utils.REGION_BLOSUM_FLOOR   = 15
    _utils.REGION_ANGULAR_THRESH = 0.30


def _collect_results(out_root: Path, sid: str, schemes: list) -> dict:
    """Collect all output files for display and download."""
    results = {"plots": {}, "csvs": {}, "assignments": None}

    # UMAP plot (written by the peptidome screen only)
    p = out_root / "umap_plots" / "umap_overview.png"
    if p.exists():
        results["plots"]["umap_overview.png"] = p.read_bytes()

    # Per-scheme mimic prioritisation plots + region CSVs
    schemes_to_collect = schemes
    for s in schemes_to_collect:
        subdir = SCHEME_SUBDIRS[s]
        plot_path = out_root / subdir / "region_split_with_plots" / "plots" / f"mimic_prioritisation_{sid}.png"
        if plot_path.exists():
            results["plots"][f"mimic_prioritisation_{s}"] = plot_path.read_bytes()
        logo_path = out_root / subdir / "region_split_with_plots" / "plots" / f"region_logos_{sid}.png"
        if logo_path.exists():
            results["plots"][f"region_logos_{s}"] = logo_path.read_bytes()
        norm_path = out_root / subdir / "region_split_with_plots" / "plots" / f"mimic_prioritisation_{sid}_normalised.png"
        if norm_path.exists():
            results["plots"][f"mimic_prioritisation_{s}_normalised"] = norm_path.read_bytes()

        region_dir = out_root / subdir / "region_split_with_plots" / sid
        if region_dir.exists():
            results["csvs"][s] = {}
            for region in REGION_LABELS:
                csv_path = region_dir / f"{region}.csv"
                if csv_path.exists():
                    results["csvs"][s][region] = csv_path.read_bytes()

        # All candidates combined (pre-region-split, Pareto-ranked)
        all_csv = out_root / subdir / f"{sid}_candidates.csv"
        if all_csv.exists():
            results["csvs"][f"{s}_all"] = all_csv.read_bytes()

    # Angular distance CSV
    ang_csv = out_root / "candidates_by_angular_distance" / f"{sid}_candidates.csv"
    if ang_csv.exists():
        results["csvs"]["angular"] = ang_csv.read_bytes()

    # Assignments CSV
    asgn = out_root / "new_assignments.csv"
    if asgn.exists():
        results["assignments"] = asgn.read_bytes()

    # Peptide to source-protein map (one row per occurrence)
    prov = out_root / f"{sid}_peptide_protein_map.csv"
    if prov.exists():
        results["csvs"]["peptide_protein_map"] = prov.read_bytes()

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Wordmark
# ──────────────────────────────────────────────────────────────────────────────

_ASSETS = Path(__file__).resolve().parent / "assets"
_WORDMARK_PX = 340          # rendered width; the art is 1000 px wide for retina
_WORDMARK_RATIO = "1000 / 212"
_OPIG_PX = 150              # footer logo; the art is 1219 px wide
_OPIG_RATIO = "1219 / 447"


@st.cache_data(show_spinner=False)
def _data_uri(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _wordmark_html() -> str:
    """The lettermark, standing in for the page heading.

    The mark is drawn in near-black and would vanish against a dark theme, but
    neither signal available here can say which theme is painted: the browser's
    prefers-color-scheme misses a theme picked from Streamlit's own menu, and
    Streamlit does not rerun the script on that change, so st.context.theme
    goes stale too. Both were tried and both got it wrong.

    So the colour is not chosen at all. The letterforms are an alpha mask
    filled with currentColor, which is whatever Streamlit is already using for
    text, and the ribbons inside the scope are a separate overlay that keeps
    their own colours. A theme change repaints the text colour, and the mark
    follows it in the same frame. The art is inlined because the app is served
    without static file hosting.
    """
    ink = _ASSETS / "wordmark_ink.png"
    struct = _ASSETS / "wordmark_struct.png"
    if not (ink.exists() and struct.exists()):
        return "<h1>SCoPE<sup>TCR</sup></h1>"
    mask = f'url("{_data_uri(str(ink))}")'
    # !important throughout: Streamlit pads every h1 generously and sets a
    # line-height on it, which under artwork left a lopsided gap (20 px above
    # the mark, 68 px below) plus a 53 px empty line box after the last child.
    return f"""
<style>
  .scope-wordmark {{ margin: 0 !important; padding: 0.3rem 0 1rem !important;
                     line-height: 0 !important; }}
  .scope-wordmark .wm {{ position: relative; display: block;
                         width: {_WORDMARK_PX}px; max-width: 100%;
                         aspect-ratio: {_WORDMARK_RATIO}; }}
  .scope-wordmark .wm-struct {{ position: absolute; inset: 0; display: block;
                                width: 100%; height: 100%; }}
  .scope-wordmark .wm-ink {{ position: absolute; inset: 0;
                             background-color: currentColor;
                             -webkit-mask-image: {mask}; mask-image: {mask};
                             -webkit-mask-size: 100% 100%; mask-size: 100% 100%;
                             -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; }}
</style>
<h1 class="scope-wordmark" aria-label="SCoPE TCR"><span class="wm"
  ><img class="wm-struct" src="{_data_uri(str(struct))}" alt=""
  ><span class="wm-ink"></span></span></h1>
"""


def _opig_logo_html() -> str:
    """The group logo, drawn the same way as the wordmark above.

    The art is dark navy on transparent and would disappear against a dark
    theme. Rather than detect the theme -- which neither prefers-color-scheme
    nor st.context.theme can do reliably here, for the reasons set out in
    _wordmark_html -- the logo's alpha channel is used as a mask filled with
    currentColor. It therefore inherits whatever colour Streamlit is already
    painting text in, and follows a theme change in the same frame without a
    rerun. Inlined as a data URI because the app is served without static
    file hosting.
    """
    logo = _ASSETS / "opig_logo_blue.png"
    if not logo.exists():
        return ""
    mask = f'url("{_data_uri(str(logo))}")'
    return f"""
<style>
  .opig-logo {{ display: block; width: {_OPIG_PX}px; max-width: 55%;
                aspect-ratio: {_OPIG_RATIO};
                background-color: currentColor;
                -webkit-mask-image: {mask}; mask-image: {mask};
                -webkit-mask-size: 100% 100%; mask-size: 100% 100%;
                -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
                opacity: 0.70; margin: 0.25rem 0 0.75rem; }}
</style>
<span class="opig-logo" role="img"
      aria-label="Oxford Protein Informatics Group"></span>
"""


def _render_footer() -> None:
    """Citation and group logo at the foot of the page.

    Called last, so it is skipped on the paths that end in st.stop() (an
    invalid PDB, or a run that errored). That is deliberate: those pages have
    already said what went wrong and a citation under an error reads oddly.
    """
    st.markdown("---")
    st.caption(
        "If you use SCoPE<sup>TCR</sup> in your research, please cite:  \n"
        "Ifashe K, Greenshields-Watson A, Barnbrook K, Fernandes RA, "
        "Harper S, Deane CM, Cagiada M. *Fast and Accurate Peptidome-Wide "
        "Prediction of TCR Cross-Reactive HLA-Presented Peptides with "
        "SCoPE<sup>TCR</sup>.* Manuscript under review.",
        unsafe_allow_html=True,
    )
    st.markdown(_opig_logo_html(), unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────────────────────────────────────

st.markdown(_wordmark_html(), unsafe_allow_html=True)
st.markdown(
    "**Structure-Based Classifier of Peptide Epitopes for T Cell Receptor Cross-reactivity Screening.**  \n"
    "Configure parameters in the sidebar, then choose a mode below."
)

MODE_SCREEN = "Screen the peptidome"
MODE_CUSTOM = "Score my own candidates"

mode = st.radio(
    "Mode",
    options=[MODE_SCREEN, MODE_CUSTOM],
    horizontal=True,
    help=(
        f"**{MODE_SCREEN}**: upload one target pMHC PDB and screen the full "
        "HLA-A*02:01 peptidome for structurally similar candidates.\n\n"
        f"**{MODE_CUSTOM}**: upload a target plus your own candidate structures "
        "and score only those against the target. Needs no training artifacts."
    ),
)

# Any mode switch invalidates the previous run's results
if st.session_state.get("last_mode") != mode:
    for _k in ("results", "log", "sid", "display_schemes", "last_file_id"):
        st.session_state.pop(_k, None)
    st.session_state["last_mode"] = mode

uploaded = st.file_uploader(
    "Upload PDB file",
    type=["pdb"],
    help="Must contain a 9-mer peptide in an HLA-A*02:01 pMHC complex.",
) if mode == MODE_SCREEN else None

# Clear previous results as soon as the uploaded file changes
current_file_id = uploaded.file_id if uploaded is not None else None
if st.session_state.get("last_file_id") != current_file_id:
    st.session_state.pop("results", None)
    st.session_state.pop("log", None)
    st.session_state.pop("sid", None)
    st.session_state["last_file_id"] = current_file_id

if uploaded is not None:
    pdb_bytes = uploaded.read()
    sid = Path(uploaded.name).stem

    ok, seq, err = _validate_pdb(pdb_bytes)
    if not ok:
        st.error(f"**Invalid PDB:** {err}")
        st.stop()

    st.success(f"Valid 9-mer detected. sequence: **{seq}**")

    thresholds_valid = blosum_floor <= blosum_thresh
    schemes_valid = bool(seq_schemes)
    run_btn = st.button("Run ScopeTCR", type="primary", use_container_width=True,
                        disabled=not (thresholds_valid and schemes_valid))

    if run_btn or "results" in st.session_state:
        if run_btn:
            # Clear any cached results from a previous run
            st.session_state.pop("results", None)
            st.session_state.pop("log", None)

            tmpdir = tempfile.mkdtemp(prefix="scopetcr_")
            try:
                input_dir  = Path(tmpdir) / "input"
                output_dir = Path(tmpdir) / "output"
                input_dir.mkdir()
                (input_dir / uploaded.name).write_bytes(pdb_bytes)

                _patch_thresholds(blosum_thresh, blosum_floor, angular_thresh)

                log_buf = io.StringIO()
                try:
                    if artifacts_path_override:
                        artifacts_dir = artifacts_path_override
                    else:
                        artifacts_dir = get_artifacts()
                    preloaded = _load_artifacts_cached(str(artifacts_dir))

                    progress_bar = st.progress(0, text="Starting…")
                    status_text  = st.empty()

                    def _on_progress(frac: float, msg: str):
                        pct = int(frac * 100)
                        progress_bar.progress(frac, text=f"{pct}%  {msg}")
                        status_text.caption(msg)

                    with redirect_stdout(log_buf):
                        scopetcr_run(
                            input_dir=str(input_dir),
                            artifacts_dir=str(artifacts_dir),
                            output_dir=str(output_dir),
                            blosum_scheme=blosum_scheme_internal,
                            blosum_thresh=blosum_thresh,
                            blosum_floor=blosum_floor,
                            angular_thresh=angular_thresh,
                            tcr_weights=tcr_weights_arr,
                            _preloaded=preloaded,
                            plot_dpi=150,
                            progress_callback=_on_progress,
                        )

                    progress_bar.empty()
                    status_text.empty()
                    _display_schemes = list(seq_schemes)
                    st.session_state["results"] = _collect_results(output_dir, sid, _display_schemes)
                    st.session_state["display_schemes"] = _display_schemes
                    st.session_state["log"]     = log_buf.getvalue()
                    st.session_state["sid"]     = sid
                except Exception as exc:
                    _restore_thresholds()
                    shutil.rmtree(tmpdir, ignore_errors=True)
                    st.error(f"**ScopeTCR error:** {exc}")
                    st.stop()

            finally:
                _restore_thresholds()
                shutil.rmtree(tmpdir, ignore_errors=True)

        # ── Display results ────────────────────────────────────────────────────
        _render_results(sid, list(seq_schemes))


# ──────────────────────────────────────────────────────────────────────────────
# Mode: score user-supplied candidate structures
# ──────────────────────────────────────────────────────────────────────────────

if mode == MODE_CUSTOM:
    st.caption(
        "Scores only the structures you upload, so no peptidome retrieval and no "
        "training artifacts are needed. Every candidate needs its own crystal or "
        "predicted structure."
    )

    target_file = st.file_uploader(
        "Target PDB",
        type=["pdb"],
        key="custom_target",
        help="The reference 9-mer pMHC everything is scored against.",
    )
    # The round counter is part of the uploader key, so bumping it rebuilds the
    # widget empty. That is the only way to clear a multi-file uploader.
    _cand_round = st.session_state.get("cand_round", 0)
    candidate_files = st.file_uploader(
        "Candidate PDBs",
        type=["pdb"],
        accept_multiple_files=True,
        key=f"custom_candidates_{_cand_round}",
        help="One PDB per candidate peptide. Each must contain a 9-mer peptide chain.",
    )

    if candidate_files:
        _c1, _c2 = st.columns([1, 3])
        with _c1:
            if st.button("Clear all candidates", use_container_width=True):
                st.session_state["cand_round"] = _cand_round + 1
                for _k in ("results", "log", "sid", "display_schemes", "last_custom_id"):
                    st.session_state.pop(_k, None)
                st.rerun()
        with _c2:
            st.caption(
                f"{len(candidate_files)} file(s) loaded. Remove one with its ✕, "
                "or clear them all."
            )

    # Invalidate cached results when either selection changes
    _custom_id = (
        (target_file.file_id if target_file else None),
        tuple(f.file_id for f in (candidate_files or [])),
    )
    if st.session_state.get("last_custom_id") != _custom_id:
        for _k in ("results", "log", "sid", "display_schemes"):
            st.session_state.pop(_k, None)
        st.session_state["last_custom_id"] = _custom_id

    if target_file is not None and candidate_files:
        target_bytes = target_file.read()
        sid = Path(target_file.name).stem

        ok, seq, err = _validate_pdb(target_bytes)
        if not ok:
            st.error(f"**Invalid target PDB:** {err}")
            st.stop()
        st.success(f"Target 9-mer detected. sequence: **{seq}**  ·  "
                   f"{len(candidate_files)} candidate structure(s) uploaded")

        st.caption(
            "The target is always scored against itself and drawn as the star at "
            "angular distance 0."
        )

        thresholds_valid = blosum_floor <= blosum_thresh
        schemes_valid = bool(seq_schemes)
        run_btn = st.button("Score candidates", type="primary", use_container_width=True,
                            disabled=not (thresholds_valid and schemes_valid))

        if run_btn or "results" in st.session_state:
            if run_btn:
                st.session_state.pop("results", None)
                st.session_state.pop("log", None)

                tmpdir = tempfile.mkdtemp(prefix="scopetcr_custom_")
                try:
                    target_dir = Path(tmpdir) / "target"
                    cand_dir   = Path(tmpdir) / "candidates"
                    output_dir = Path(tmpdir) / "output"
                    target_dir.mkdir()
                    cand_dir.mkdir()

                    target_path = target_dir / target_file.name
                    target_path.write_bytes(target_bytes)
                    for f in candidate_files:
                        (cand_dir / f.name).write_bytes(f.read())

                    _patch_thresholds(blosum_thresh, blosum_floor, angular_thresh)

                    log_buf = io.StringIO()
                    try:
                        progress_bar = st.progress(0, text="Starting…")
                        status_text  = st.empty()

                        def _on_progress(frac: float, msg: str):
                            progress_bar.progress(frac, text=f"{int(frac * 100)}%  {msg}")
                            status_text.caption(msg)

                        with redirect_stdout(log_buf):
                            score_custom(
                                target_pdb=str(target_path),
                                candidate_paths=[str(cand_dir)],
                                output_dir=str(output_dir),
                                blosum_scheme=blosum_scheme_internal,
                                score_thresh=blosum_thresh,
                                score_floor=blosum_floor,
                                angular_thresh=angular_thresh,
                                tcr_weights=tcr_weights_arr,
                                plot_dpi=150,
                                progress_cb=_on_progress,
                            )

                        progress_bar.empty()
                        status_text.empty()
                        _display_schemes = list(seq_schemes)
                        st.session_state["results"] = _collect_results(output_dir, sid, _display_schemes)
                        st.session_state["display_schemes"] = _display_schemes
                        st.session_state["log"] = log_buf.getvalue()
                        st.session_state["sid"] = sid
                    except Exception as exc:
                        _restore_thresholds()
                        shutil.rmtree(tmpdir, ignore_errors=True)
                        st.error(f"**ScopeTCR error:** {exc}")
                        st.stop()

                finally:
                    _restore_thresholds()
                    shutil.rmtree(tmpdir, ignore_errors=True)

            _render_results(sid, list(seq_schemes))


_render_footer()
