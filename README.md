# SCoPE<sup>TCR</sup>

**Structural Clusterer of Peptide Epitopes for T Cell Receptor Cross-reactivity Screening.**

SCoPE<sup>TCR</sup> assigns new peptide–MHC (pMHC) structures to backbone-conformation clusters and screens a training database for potential T-cell cross-reactive candidates using a combination of structural geometry and sequence scoring.

![image1](scope.png)

---

## How it works

1. **Backbone clustering** (training, `train_github.py`): 9-mer peptides are clustered by the angular distance between their φ/ψ dihedral angles. Medoid conformations and UMAP embeddings are saved as *artifacts*.

2. **Inference** (`scopetcr`): A new peptide PDB is:
   - Assigned to a cluster based on most simialr medioid.
   - Scored against all peptides in that cluster and nearby clusters by BLOSUM62 combined with angular distance
   - Ranked by BLOSUM62 scoring schemes combined with angular distance via **Pareto-front** ranking.

3. **Outputs**: Per-candidate CSVs, plausibility scatter plots, and UMAP overlays.

### `--blosum` scoring schemes

ScopeTCR ranks cross-reactivity candidates using BLOSUM62 combined with angular (backbone) distance via Pareto-front ranking. Four weighting schemes are available:

| Flag | Scheme | Description |
|------|--------|-------------|
| `--blosum standard` | Uniform BLOSUM62 | Every position weighted equally |
| `--blosum tcr` | TCR-facing weights | P4–P7 upweighted (2.0×), anchor positions P2/P9 zeroed — focuses scoring on residues that contact the TCR |
| `--blosum sasa` | SASA-relative weights | Per-structure: positions with relative SASA ≥ 25% (i.e. solvent-exposed in the pMHC complex) are upweighted (2.0×). Requires the full pMHC complex in the PDB. |
| `--blosum hse` | HSE weights | Per-structure: positions with low half-sphere exposure (HSE-up ≤ 13) are considered TCR-exposed and upweighted (2.0×). Also requires the full complex. |
| `--blosum all` | All four *(default)* | Runs all schemes and writes a separate output folder for each |

**Which should I use?**
- If you only have the peptide PDB (no MHC): use `--blosum standard` or `--blosum tcr`
- If you have the full pMHC complex: `--blosum sasa` or `--blosum hse` give structure-informed weights
- If unsure: omit the flag (`--blosum all`) and compare results across schemes

### Plausibility regions

Each candidate is classified into one of six regions based on BLOSUM score and angular distance to the query:

| Region | Interpretation |
|--------|---------------|
| **Likely True Positive (TP)** | High BLOSUM + close backbone → probable cross-reactive hit |
| **Borderline TP by Angular Distance** | High BLOSUM, slightly outside angular threshold |
| **False Positive (FP) by BLOSUM** | High BLOSUM but backbone too different |
| **Plausible False Negative (FN)** | Moderate BLOSUM + close backbone → weaker candidate |
| **Unlikely FN** | Low BLOSUM + close backbone |
| **Likely True Negative (TN)N** | Poor sequence AND structural match |

---

## Installation

```bash
pip install scopetcr
```

Or from source:

```bash
git clone git@github.com:KingIfashe/ScopeTCR.git
cd scopetcr
pip install -e .
```

---

## Quick start

### CLI

```bash
# Auto-downloads artifacts on first run (~/.scopetcr/artifacts)
scopetcr --input_dir path/to/new_pdbs/ --output_dir results/

# Supply your own artifacts
scopetcr \
  --input_dir    path/to/new_pdbs/ \
  --artifacts  path/to/artifacts/ \
  --output_dir results/

# Choose a specific BLOSUM scoring scheme (default: all)
scopetcr --input_dir pdbs/ --output_dir results/ --blosum standard
scopetcr --input_dir pdbs/ --output_dir results/ --blosum tcr
scopetcr --input_dir pdbs/ --output_dir results/ --blosum sasa
scopetcr --input_dir pdbs/ --output_dir results/ --blosum hse

# Force re-download of artifacts
scopetcr --input_dir pdbs/ --output_dir results/ --download_artifacts
```

### Python API

```python
from scopetcr import run

run(
    input_dir="path/to/new_pdbs/",
    artifacts_dir=None,          # None → auto-download to ~/.scopetcr/artifacts
    output_dir="results/",
    blosum_scheme="tcr",         # "standard" | "tcr" | "sasa" | "hse" | "all"
)
```

---

## Input

- One or more **PDB files** in `--input_dir`, each containing a 9-mer peptide in an MHC-I complex.  
- The peptide chain is identified automatically (shortest chain with 8–15 standard amino acids).  
- For SASA and HSE scoring, the **full pMHC complex** (all chains) should be present.

---

## Output structure

```
results/
├── new_assignments.csv                   # Cluster assignment + confidence per peptide
├── new_umap_coords.csv                   # UMAP coordinates
│
├── candidates_by_angular_distance/       # Always written — ranked by backbone similarity
│   └── <sid>_candidates.csv
│
│   # The folders below are only written for the scheme(s) selected with --blosum
│
├── candidates_pareto_blosum/             # --blosum standard (or all)
│   ├── <sid>_candidates.csv
│   └── region_split_with_plots/
│       ├── <sid>/Likely_TP.csv
│       ├── <sid>/Plausible_FN.csv
│       └── plots/plausibility_<sid>.png
│
├── candidates_pareto_tcr_weighted/       # --blosum tcr (or all)
├── candidates_pareto_sasa_weighted/      # --blosum sasa (or all)
│   └── <sid>_sasa_weights.json          #   (includes per-position SASA values)
├── candidates_pareto_hse_weighted/       # --blosum hse (or all)
│   └── <sid>_hse_weights.json           #   (includes per-position HSE-up counts)
│
└── umap_plots/
    ├── umap_overview.png
    └── umap_publication.png
```

---

## Artifacts

Pre-trained artifacts (trained on a curated HLA-A\*02:01 pMHC structure database) are hosted on Zenodo:

> **[Download artifacts — Zenodo 10.5281/zenodo.19069410](https://zenodo.org/record/19069410)**

They are downloaded automatically on first use (`~/.scopetcr/artifacts`).

To use your own artifacts (e.g. trained with `train_github.py`):

```bash
scopetcr --input_dir pdbs/ --artifacts my_artifacts/ --output_dir results/
```

---

## Training your own model

Use `train_github.py` (included in the repo under `scripts/`):

```bash
python scripts/train_github.py \
  --input_dir  training_pdbs/ \
  --output_dir training_output/ \
  --mode kcenter \
  --clusters 20 \
  --umap
```

Pass the resulting `artifacts/` folder to `--artifacts` at inference time.

---

## Requirements

- Python **3.10+**

Core dependencies (all installed automatically via pip):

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

> **conda users** — the easiest way to reproduce the exact tested environment:
> ```bash
> conda create -n scopetcr python=3.10
> conda activate scopetcr
> conda install -c conda-forge umap-learn biopython numba scipy pandas matplotlib seaborn tqdm scikit-learn joblib
> pip install cloudpickle
> pip install scopetcr
> ```

---

## Citation

If you use ScopeTCR in your research, please cite:

> [Your paper citation here]

---

## License

MIT