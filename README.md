# SCoPE<sup>TCR</sup>

**Structural Clusterer of Peptide Epitopes for T Cell Receptor Cross-reactivity Screening.**

SCoPE<sup>TCR</sup> screens for peptides that could be mistaken for a target epitope by the same T-cell receptor. It combines backbone conformation, taken from crystal or predicted pMHC structures, with sequence compatibility, and ranks the result into interpretable priority regions for experimental follow-up.

---

## How it works

![SCoPE-TCR pipeline: conformational clustering, candidate retrieval, dual-axis scoring and priority regions](scopetcr_figure.png)

<sub>[Vector version (PDF)](scopetcr.pdf) · [full-resolution PNG](scopetcr.png) for print and figure reuse.</sub>

9-mer peptides from a curated HLA-A\*02:01 structure database are clustered by the angular distance between their φ/ψ backbone dihedral angles. Each cluster's medoid conformation, together with UMAP embeddings, is published as a set of *artifacts*.

At inference time a new peptide structure is:

1. **Assigned** to a cluster by comparing it to every cluster medoid.
2. **Retrieved against** every cluster whose medoid lies within a backbone-similarity basin of `T_basin = 0.45` of the query's own medoid, capped between 5 and 15 clusters. Every peptide in those clusters becomes a candidate.
3. **Scored** on two axes: angular distance to the query (backbone similarity) and a sequence score (BLOSUM62 by default).
4. **Ranked** by Pareto non-dominated sorting, maximising sequence score while minimising angular distance.
5. **Classified** into one of five cross reactive priority regions.

The region tells you whether to follow a candidate up; the Pareto front tells you in what order within that region.

---

## Two ways to use it

| Mode | Command | What it does | Needs artifacts |
|------|---------|--------------|-----------------|
| **Peptidome screen** | `scopetcr` | Screens the full HLA-A\*02:01 peptidome for candidates structurally similar to your target | Yes |
| **Score your own candidates** | `scopetcr-score` | Scores a set of structures you supply against a target, skipping retrieval entirely | No |

Use the screen to discover candidates. Use `scopetcr-score` when you already have a shortlist, for example peptides from an experimental assay, and want to place them on the same 2-D map. Both modes produce identical outputs: ranked CSVs, per-region CSVs and a priority plot.

---

## Scoring schemes

| Flag | Scheme | Description |
|------|--------|-------------|
| `--blosum standard` | Uniform BLOSUM62 | Every position weighted equally |
| `--blosum tcr` | TCR-facing weights | P4–P6 upweighted 2.0×, P7 1.5×, P8 0.8×, P3 0.4×, anchors P2/P9 zeroed |
| `--blosum sasa` | SASA-relative weights | Solvent-exposed positions upweighted 2.0×. Needs the full pMHC complex. |
| `--blosum all` | All three *(default)* | Runs every scheme, one output folder each |

**Which should I use?**
- Peptide-only PDB with no MHC: `--blosum standard` or `--blosum tcr`
- Full pMHC complex: `--blosum standard`, `--blosum tcr` or `--blosum sasa` adds structure-informed weighting
- Unsure: leave the default and compare across schemes

TCR weights are adjustable with `--tcr_weights` (nine comma-separated values).

---

## Priority regions

Every candidate falls into exactly one of five regions, split by a single angular threshold and two sequence-score thresholds.

| Region | Colour | Interpretation | Condition |
|--------|--------|---------------|-----------|
| **High Priority** | green | Strong sequence match on a similar backbone, the primary follow-up set | score ≥ 20, angular ≤ 0.30 |
| **Moderate Priority** | orange | Strong sequence match but a divergent backbone | score ≥ 20, angular > 0.30 |
| **Sequence Divergent** | blue | Similar backbone, only moderate sequence match | 15 ≤ score < 20, angular ≤ 0.30 |
| **Chemically Weak** | red | Similar backbone but poor sequence compatibility | score < 15, angular ≤ 0.30 |
| **Low Priority** | grey | Neither sequence nor backbone is similar | score < 20, angular > 0.30 |

The sequence-score floor of 15 gates entry into Pareto ranking, not entry into the output. Candidates below it are still written to the Chemically Weak and Low Priority CSVs so nothing is silently discarded, they are simply not competitively ranked.

---

## Source proteins

ScopeTCR reports peptides, so every candidate is also mapped back to the human
protein it comes from. A 9-mer is a sliding window over a protein sequence, so
the source is recovered by scanning the reviewed human proteome (UniProt
SwissProt, 20,418 entries) bundled inside the package. No artifacts and no
network access are needed, and the scan costs about a second per run.

Every candidate CSV gains five columns:

| Column | Example | Meaning |
|--------|---------|---------|
| `source_gene` | `MLANA` | Gene symbol, semicolon-joined if several |
| `source_uniprot` | `Q16655` | UniProt accession, in the same order |
| `source_position` | `27` | 1-based start in the protein, in the same order |
| `n_source_proteins` | `1` | Distinct proteins containing the peptide |
| `proteome_match` | `yes` | Whether the peptide was found at all |

About 96% of peptides come from exactly one protein. The rest occur across
members of a paralog family, for example olfactory receptors, protocadherins
or zinc fingers, and those rows carry a semicolon-joined list with
`n_source_proteins` above 1. A peptide can also occur more than once inside a
single protein, in which case it is reported once per protein at its first
position.

A companion file, `<sid>_peptide_protein_map.csv`, is written at the output
root with one row per peptide/protein occurrence, for cases where the joined
columns are not enough.

**On `proteome_match`.** A peptide absent from the canonical reviewed proteome
is not thereby proven foreign. It may be an isoform, a polymorphism, a
post-translationally modified form, or an unreviewed entry. The column records
the result of the lookup and deliberately stops short of asserting self versus
non-self. Treat `no` as a prompt to check the origin, not as a conclusion.

---

## Installation

```bash
pip install scopetcr
```

From source:

```bash
git clone https://github.com/KingIfashe/ScopeTCR.git
cd ScopeTCR
pip install -e .
```

---

## Quick start

### Screen the peptidome

```bash
# Minimal. Artifacts download automatically on first run (~/.scopetcr/artifacts)
scopetcr --input_dir path/to/pdbs/ --output_dir results/

# Supply your own artifacts
scopetcr --input_dir pdbs/ --artifacts path/to/artifacts/ --output_dir results/

# One scheme instead of all four
scopetcr --input_dir pdbs/ --output_dir results/ --blosum tcr

# Custom thresholds and TCR weights
scopetcr \
  --input_dir      pdbs/ \
  --output_dir     results/ \
  --blosum         tcr \
  --blosum_thresh  25 \
  --blosum_floor   12 \
  --angular_thresh 0.25 \
  --tcr_weights    0,0,0.4,2,2,2,1.5,0.8,0
```

### Score your own candidates

```bash
scopetcr-score \
  --target     target.pdb \
  --candidates my_structures/ \
  --output_dir results/

# Individual files, a specific scheme, and known cross-reactive peptides to ring
scopetcr-score \
  --target     target.pdb \
  --candidates a.pdb b.pdb c.pdb \
  --output_dir results/ \
  --blosum     standard \
  --known_xr   SLDTLMTYV KLDSLMTLL
```

The target is always scored against itself and drawn as the star at angular distance 0.

### Python API

```python
from scopetcr import run

run(
    input_dir="path/to/new_pdbs/",
    artifacts_dir=None,           # None downloads to ~/.scopetcr/artifacts
    output_dir="results/",
    blosum_scheme="tcr",          # or a set, e.g. {"standard", "tcr"}
    blosum_thresh=20.0,
    blosum_floor=15.0,
    angular_thresh=0.30,
)
```

```python
from scopetcr.score_custom import score_custom

score_custom(
    target_pdb="target.pdb",
    candidate_paths=["my_structures/"],
    output_dir="results/",
    blosum_scheme="all",
)
```

---

## CLI reference

### `scopetcr`

| Flag | Default | Description |
|------|---------|-------------|
| `--input_dir` | *(required)* | Directory of 9-mer pMHC PDB files |
| `--output_dir` | *(required)* | Root directory for all outputs |
| `--artifacts` | auto-download | Path to a training artifacts directory |
| `--blosum` | `all` | `standard`, `tcr`, `sasa` or `all` |
| `--blosum_thresh` | `20.0` | Min sequence score for the High Priority region |
| `--blosum_floor` | `15.0` | Min sequence score to enter Pareto ranking |
| `--angular_thresh` | `0.30` | Angular boundary between High and Moderate Priority |
| `--tcr_weights` | `0,0,0.4,2,2,2,1.5,0.8,0` | Nine per-position weights for the TCR scheme |
| `--download_artifacts` | `False` | Force re-download even if cached |

### `scopetcr-score`

| Flag | Default | Description |
|------|---------|-------------|
| `--target` | *(required)* | Target pMHC PDB |
| `--candidates` | *(required)* | Candidate PDB files and/or directories |
| `--output_dir` | *(required)* | Directory for CSVs and plots |
| `--blosum` | `all` | Same choices as above |
| `--known_xr` | none | Sequences to ring as known cross-reactive peptides |
| `--score_thresh` | `20.0` | Min sequence score for the High Priority region |
| `--score_floor` | `15.0` | Sequence-score floor for Pareto entry |
| `--angular_thresh` | `0.30` | Angular boundary between High and Moderate Priority |
| `--plot_dpi` | `400` | Plot resolution |

---

## Input

- **PDB files** containing a 9-mer peptide in an MHC-I complex.
- The peptide chain is detected automatically: among chains of 8–15 standard amino acids, the one closest in length to 9 is chosen.
- Glycine has no Cβ, so a pseudo-Cβ is constructed from the backbone frame. Peptides with glycine are handled normally.
- For SASA scoring the **full pMHC complex** (all chains) should be present. Peptide-only structures fall back to uniform weights.

---

## Output structure

```
results/
├── new_assignments.csv                    # Cluster assignment + confidence per peptide
├── new_umap_coords.csv                    # UMAP coordinates
├── <sid>_peptide_protein_map.csv          # One row per peptide/protein occurrence
│
├── candidates_by_angular_distance/        # Always written, ranked by backbone similarity
│   └── <sid>_candidates.csv
│
│   # One folder per scheme selected with --blosum
│
├── candidates_pareto_blosum/              # --blosum standard (or all)
│   ├── <sid>_candidates.csv               #   all candidates, Pareto-ranked
│   └── region_split_with_plots/
│       ├── <sid>/High_Priority.csv        #   one CSV per region, 5 total
│       ├── <sid>/Moderate_Priority.csv
│       ├── <sid>/Sequence_Divergent.csv
│       ├── <sid>/Chemically_Weak.csv
│       ├── <sid>/Low_Priority.csv
│       └── plots/
│           ├── mimic_prioritisation_<sid>.png
│           └── mimic_prioritisation_<sid>_normalised.png
│
├── candidates_pareto_tcr_weighted/        # --blosum tcr (or all)
├── candidates_pareto_sasa_weighted/       # --blosum sasa (or all)
│   └── <sid>_sasa_weights.json            #   per-position SASA values
│
└── umap_plots/
    └── umap_overview.png                   # Query projected onto the training UMAP
```

`scopetcr-score` writes the same per-scheme folders and the peptide/protein map, without the UMAP plot or cluster assignments. Every candidate CSV, including each region split, carries the source-protein columns.

The normalised plot expresses scores as a percentage of the query's self-score, using the weights of whichever scheme produced them, so a perfect self-match reads exactly 100%.

---

## Artifacts

Pre-trained artifacts, built from a curated HLA-A\*02:01 pMHC structure database, are on Zenodo:

> **[Zenodo 10.5281/zenodo.19069410](https://zenodo.org/records/19069410)**

They download automatically on first use to `~/.scopetcr/artifacts`. Override the location with `--artifacts` or the `SCOPETCR_ARTIFACTS_DIR` environment variable.

`scopetcr-score` needs no artifacts at all.

Loading the UMAP model generates `artifacts/umap_refitted.pkl` (~130 MB) on first use. It is cached, gitignored, and regenerates on demand.

---

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Tests run on every push and pull request across Python 3.10, 3.11 and 3.12. Most need no artifacts, since `score_custom` and the pure helpers work from structures alone. Interface tests are skipped unless the optional `web` extra is installed.

---

## Requirements

Python **3.10+**. All dependencies install automatically via pip.

| Package | Tested version |
|---------|---------------|
| numpy | 2.2 |
| pandas | 2.3 |
| biopython | 1.86 |
| scikit-learn | 1.7 |
| matplotlib | 3.10 |
| seaborn | 0.13 |
| joblib | 1.5 |
| umap-learn | 0.5.9 |
| numba | 0.63 |
| llvmlite | 0.46 |
| cloudpickle | 3.1 |
| pynndescent | 0.5 |
| scipy | 1.15 |
| tqdm | 4.67 |

> **conda users** — to reproduce the tested environment:
> ```bash
> conda create -n scopetcr python=3.10
> conda activate scopetcr
> conda install -c conda-forge umap-learn biopython numba scipy pandas matplotlib seaborn tqdm scikit-learn joblib
> pip install cloudpickle
> pip install scopetcr
> ```

---

## Citation

If you use SCoPE<sup>TCR</sup> in your research, please cite:

> Ifashe, K., Greenshields-Watson, A., Barnbrook, K., Fernandes, R. A.,
> Harper, S., Deane, C. M., and Cagiada, M.
> *Fast and Accurate Peptidome-Wide Prediction of TCR Cross-Reactive
> HLA-Presented Peptides with SCoPE<sup>TCR</sup>.*
> Manuscript under review.

```bibtex
@article{ifashe_scopetcr,
  title   = {Fast and Accurate Peptidome-Wide Prediction of {TCR}
             Cross-Reactive {HLA}-Presented Peptides with {SCoPE}$^{TCR}$},
  author  = {Ifashe, King and Greenshields-Watson, Alexander and
             Barnbrook, Keir and Fernandes, Ricardo A. and Harper, Stephen and
             Deane, Charlotte M. and Cagiada, Matteo},
  note    = {Manuscript under review},
}
```

Correspondence: matteo.cagiada@stats.ox.ac.uk

---

## License

MIT
