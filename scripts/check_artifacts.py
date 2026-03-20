#!/usr/bin/env python3
"""
Validate that an artifacts directory has all files required by ScopeTCR
and print a quick summary of the training set inside it.

Usage:
    python scripts/check_artifacts.py path/to/artifacts/

Examples:
    python scripts/check_artifacts.py ~/.scopetcr/artifacts/
    python scripts/check_artifacts.py /path/to/kcenter_k_20/artifacts/
"""
import sys
from pathlib import Path

import numpy as np

REQUIRED = [
    "medoids_phi.npy",
    "medoids_psi.npy",
    "medoids_features_36d.npy",
    "cluster_labels.npy",
    "medoid_indices.npy",
    "cb_dir.npy",
    "cb_valid.npy",
    "train_phi.npy",
    "train_psi.npy",
    "train_sequences.npy",
    "train_structure_ids.npy",
    "train_features_36d.npy",
    "train_umap_embedding.npy",
    "umap_params.json",
    "meta.json",
    "train_stats.json",
    "circ_means/phi_s_mu.npy",
    "circ_means/phi_c_mu.npy",
    "circ_means/psi_s_mu.npy",
    "circ_means/psi_c_mu.npy",
]


def check(artifacts_dir: str) -> None:
    a = Path(artifacts_dir)

    if not a.exists():
        print(f"✗ Directory not found: {a}")
        sys.exit(1)

    print(f"Checking: {a}\n")
    missing, ok = [], []

    for f in REQUIRED:
        if (a / f).exists():
            ok.append(f)
        else:
            missing.append(f)

    for f in ok:
        print(f"  ✓  {f}")
    for f in missing:
        print(f"  ✗  {f}  ← MISSING")

    if missing:
        print(f"\n{len(missing)} file(s) missing — artifacts incomplete.")
        sys.exit(1)

    # Summary from the arrays themselves
    labels  = np.load(a / "cluster_labels.npy")
    medoids = np.load(a / "medoids_phi.npy")
    seqs    = np.load(a / "train_sequences.npy", allow_pickle=True)
    ids     = np.load(a / "train_structure_ids.npy", allow_pickle=True)

    n_peptides  = len(labels)
    k           = len(medoids)
    uniq, counts = np.unique(labels, return_counts=True)

    print(f"\n✓ All files present")
    print(f"\n  Training peptides : {n_peptides}")
    print(f"  Clusters (k)      : {k}")
    print(f"  Cluster sizes     : min={counts.min()}  max={counts.max()}  mean={counts.mean():.1f}")
    print(f"\n  Cluster breakdown:")
    for c, n in zip(uniq, counts):
        print(f"    C{int(c)+1:>3d}  →  {n} peptides")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/check_artifacts.py path/to/artifacts/")
        sys.exit(1)
    check(sys.argv[1])