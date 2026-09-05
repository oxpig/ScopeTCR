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

st.set_page_config(
    page_title="ScopeTCR",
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
    seq_scheme = st.selectbox(
        "Scheme",
        options=["All sequence schemes", "Standard", "TCR facing weighted", "SASA"],
        index=0,
        help=(
            "**Standard** — uniform BLOSUM62\n\n"
            "**TCR facing weighted** — P4–P7 upweighted, anchor positions zeroed\n\n"
            "**SASA** — solvent-exposure weighted (needs full pMHC complex)\n\n"
            "**All sequence schemes** — run Standard, TCR facing weighted, and SASA together"
        ),
    )
    if seq_scheme in ("SASA", "All sequence schemes"):
        st.info(
            "SASA scheme works best with the full pMHC complex (all chains). "
            "Peptide-only PDBs will fall back to uniform weights.",
        )

    # TCR per-position weights (only shown when TCR scheme is active)
    _TCR_WEIGHT_DEFAULTS = "0.0,0.0,0.4,2.0,2.0,2.0,1.5,0.8,0.0"
    tcr_weights_arr = None
    if seq_scheme in ("TCR facing weighted", "All sequence schemes"):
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

    st.subheader("Physicochemical Scoring")
    run_physchem = st.checkbox(
        "Run Physchem scoring (experimental)",
        value=False,
        help=(
            "Atchley 5-factor physicochemical similarity, SASA-weighted. "
            "Scores chemical distance in property space rather than evolutionary substitution rates. "
            "Needs the full pMHC complex for SASA weighting."
        ),
    )
    if run_physchem:
        st.info(
            "Physchem uses SASA-derived position weights and works best with "
            "the full pMHC complex (all chains).",
        )

    # Determine the internal blosum_scheme value passed to scopetcr_run()
    _SEQ_SCHEME_INTERNAL = {
        "All sequence schemes": "all",
        "Standard":             "standard",
        "TCR facing weighted":  "tcr",
        "SASA":                 "sasa",
    }
    # When physchem is on we run "all" so that both sequence and physchem results are produced.
    # When seq_scheme is "All sequence schemes" without physchem we also use "all" (runs standard+tcr+sasa).
    blosum_scheme_internal = _SEQ_SCHEME_INTERNAL[seq_scheme]
    if run_physchem:
        blosum_scheme_internal = "all"

    _BLOSUM_DEFAULTS = {"blosum_thresh": 20.0, "blosum_floor": 15.0}
    _ANGULAR_DEFAULTS = {"angular_thresh": 0.25, "angular_borderline": 0.30}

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
        "High Priority Mimic threshold",
        value=_BLOSUM_DEFAULTS["blosum_thresh"],
        min_value=0.0,
        step=1.0,
        key="blosum_thresh",
        help="Minimum sequence score for a candidate to enter the High Priority Mimic region.",
    )
    blosum_floor = st.number_input(
        "Pareto gate (minimum sequence score)",
        value=_BLOSUM_DEFAULTS["blosum_floor"],
        min_value=0.0,
        step=1.0,
        key="blosum_floor",
        help="Minimum sequence score to be considered in the Pareto ranking at all.",
    )
    if blosum_floor > blosum_thresh:
        st.error(
            "Pareto gate cannot be higher than the High Priority Mimic threshold. "
            "The floor must be less than or equal to the threshold."
        )

    col_a1, col_a2 = st.columns([3, 1])
    with col_a1:
        st.subheader("Angular Thresholds")
    with col_a2:
        st.write("")
        if st.button("Reset", key="reset_angular"):
            for k, v in _ANGULAR_DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()

    angular_thresh = st.number_input(
        "High Priority Mimic angular threshold",
        value=_ANGULAR_DEFAULTS["angular_thresh"],
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        format="%.2f",
        key="angular_thresh",
        help="Maximum angular distance for a candidate to enter the High Priority Mimic region.",
    )
    angular_borderline = st.number_input(
        "Moderate Priority Mimic angular threshold",
        value=_ANGULAR_DEFAULTS["angular_borderline"],
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        format="%.2f",
        key="angular_borderline",
        help="Angular distance upper bound for the Moderate Priority Mimic region.",
    )
    if angular_thresh > angular_borderline:
        st.error(
            "High Priority Mimic threshold cannot exceed the Moderate Priority Mimic threshold."
        )

    st.markdown("---")
    st.caption("Pre-trained artifacts are auto-downloaded on first run (~/.scopetcr/artifacts).")

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

_PARSER = PDB.PDBParser(QUIET=True)

REGION_LABELS = [
    "High_Priority_Mimic",
    "Moderate_Priority_Mimic",
    "Seq_Similar_Structure_Divergent",
    "Structure_Similar_Seq_Divergent",
    "Structure_Similar_Chemically_Weak",
    "Low_Priority_Candidate",
]

REGION_COLOUR_LABELS = {
    "High_Priority_Mimic":               "High Priority Mimic (Green)",
    "Moderate_Priority_Mimic":           "Moderate Priority Mimic (Purple)",
    "Seq_Similar_Structure_Divergent":   "Seq Similar / Structure Divergent (Orange)",
    "Structure_Similar_Seq_Divergent":   "Structure Similar / Sequence Divergent (Blue)",
    "Structure_Similar_Chemically_Weak": "Structure Similar, Chemically Weak (Red)",
    "Low_Priority_Candidate":            "Low Priority Candidate (Grey)",
}

SCHEME_SUBDIRS = {
    "Standard":            "candidates_pareto_blosum",
    "TCR facing weighted": "candidates_pareto_tcr_weighted",
    "SASA":                "candidates_pareto_sasa_weighted",
    "Physchem":            "candidates_pareto_physchem",
}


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
            f"Peptide chain has {n} residue(s) — ScopeTCR requires exactly 9. "
            f"Detected sequence: {seq}"
        )

    seq = _extract_9mer_sequence(residues)
    if "X" in seq:
        return False, seq, (
            f"Peptide chain contains non-standard residues (sequence: {seq}). "
            "Please provide a PDB with only standard amino acids."
        )

    return True, seq, ""


def _patch_thresholds(bt, bf, at, ab):
    _utils.REGION_BLOSUM_THRESH      = bt
    _utils.REGION_BLOSUM_FLOOR       = bf
    _utils.REGION_ANGULAR_THRESH     = at
    _utils.REGION_ANGULAR_BORDERLINE = ab


def _restore_thresholds():
    _utils.REGION_BLOSUM_THRESH      = 20
    _utils.REGION_BLOSUM_FLOOR       = 15
    _utils.REGION_ANGULAR_THRESH     = 0.25
    _utils.REGION_ANGULAR_BORDERLINE = 0.30


def _collect_results(out_root: Path, sid: str, scheme: str) -> dict:
    """Collect all output files for display and download."""
    results = {"plots": {}, "csvs": {}, "assignments": None}

    # UMAP plots
    for name in ("umap_overview.png", "umap_publication.png"):
        p = out_root / "umap_plots" / name
        if p.exists():
            results["plots"][name] = p.read_bytes()

    # Per-scheme plausibility plots + region CSVs
    schemes_to_collect = (
        ["Standard", "TCR facing weighted", "SASA", "Physchem"] if scheme == "All"
        else [scheme]
    )
    for s in schemes_to_collect:
        subdir = SCHEME_SUBDIRS[s]
        plot_path = out_root / subdir / "region_split_with_plots" / "plots" / f"plausibility_{sid}.png"
        if plot_path.exists():
            results["plots"][f"plausibility_{s}"] = plot_path.read_bytes()

        region_dir = out_root / subdir / "region_split_with_plots" / sid
        if region_dir.exists():
            results["csvs"][s] = {}
            for region in REGION_LABELS:
                csv_path = region_dir / f"{region}.csv"
                if csv_path.exists():
                    results["csvs"][s][region] = csv_path.read_bytes()

    # Angular distance CSV
    ang_csv = out_root / "candidates_by_angular_distance" / f"{sid}_candidates.csv"
    if ang_csv.exists():
        results["csvs"]["angular"] = ang_csv.read_bytes()

    # Assignments CSV
    asgn = out_root / "new_assignments.csv"
    if asgn.exists():
        results["assignments"] = asgn.read_bytes()

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────────────────────────────────────

st.title("ScopeTCR")
st.markdown(
    "**Structural Clusterer of Peptide Epitopes for T Cell Receptor Cross-reactivity Screening.**  \n"
    "Upload a 9-mer peptide–MHC PDB, configure parameters in the sidebar, and run the analysis."
)

uploaded = st.file_uploader(
    "Upload PDB file",
    type=["pdb"],
    help="Must contain a 9-mer peptide in an HLA-A*02:01 pMHC complex.",
)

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

    thresholds_valid = blosum_floor <= blosum_thresh and angular_thresh <= angular_borderline
    run_btn = st.button("Run ScopeTCR", type="primary", use_container_width=True, disabled=not thresholds_valid)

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

                _patch_thresholds(blosum_thresh, blosum_floor, angular_thresh, angular_borderline)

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
                        progress_bar.progress(frac, text=f"{pct}% — {msg}")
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
                            angular_borderline=angular_borderline,
                            tcr_weights=tcr_weights_arr,
                            _preloaded=preloaded,
                            plot_dpi=150,
                            progress_callback=_on_progress,
                        )

                    progress_bar.empty()
                    status_text.empty()
                    collect_scheme = "All" if blosum_scheme_internal == "all" else seq_scheme
                    st.session_state["results"] = _collect_results(output_dir, sid, collect_scheme)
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
        results = st.session_state.get("results", {})
        log     = st.session_state.get("log", "")
        display_sid = st.session_state.get("sid", sid)

        if not results:
            st.warning("No results to display.")
            st.stop()

        st.markdown("---")
        st.header("Results")

        # ── UMAP plots ─────────────────────────────────────────────────────────
        st.subheader("UMAP Cluster Assignment")
        umap_cols = st.columns(2)
        if "umap_overview.png" in results["plots"]:
            umap_cols[0].image(results["plots"]["umap_overview.png"], caption="UMAP Overview", use_container_width=True)
        if "umap_publication.png" in results["plots"]:
            umap_cols[1].image(results["plots"]["umap_publication.png"], caption="UMAP Publication", use_container_width=True)

        # ── Plausibility plots ─────────────────────────────────────────────────
        # Build the list of schemes actually shown in results
        if blosum_scheme_internal == "all":
            _seq_keys = ["Standard", "TCR facing weighted", "SASA"]
            scheme_keys = _seq_keys + (["Physchem"] if run_physchem else [])
        else:
            scheme_keys = [seq_scheme] + (["Physchem"] if run_physchem else [])

        scheme_plot_keys = [s for s in scheme_keys if f"plausibility_{s}" in results["plots"]]

        if scheme_plot_keys:
            st.subheader("Plausibility Scatter Plots")
            for i in range(0, len(scheme_plot_keys), 2):
                cols = st.columns(2)
                for j, s in enumerate(scheme_plot_keys[i: i + 2]):
                    label = "Physicochemical (Physchem)" if s == "Physchem" else f"{s} — BLOSUM62"
                    cols[j].image(
                        results["plots"][f"plausibility_{s}"],
                        caption=f"Plausibility — {label}",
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

        for s in scheme_keys:
            if s not in results.get("csvs", {}):
                continue
            scheme_csvs = results["csvs"][s]
            if not scheme_csvs:
                continue
            scheme_label = "PHYSICOCHEMICAL (PHYSCHEM)" if s == "Physchem" else f"{s.upper()} — BLOSUM62"
            st.markdown(f"**{scheme_label}:**")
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

        # ── Log ────────────────────────────────────────────────────────────────
        if log:
            with st.expander("Run log"):
                st.code(log, language=None)
