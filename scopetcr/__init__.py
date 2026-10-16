"""
ScopeTCR
--------
Conformational clustering and cross-reactivity screening for
HLA-A*02:01 9-mer peptides.

Quick start
-----------
Library usage::

    from scopetcr.inference import run
    run(
        input_dir="path/to/new_pdbs/",
        artifacts_dir="path/to/artifacts/",   # or None to auto-download
        output_dir="path/to/results/",
        blosum_scheme="tcr",   # 'standard' | 'tcr' | 'sasa' | 'physchem' | 'all'
    )

CLI usage (after ``pip install scopetcr``)::

    scopetcr --input_dir my_pdbs/ --output_dir results/

"""

__version__ = "0.1.0"
__author__  = "kingifashe"

from scopetcr.inference import run          # noqa: F401 — public API
from scopetcr.artifacts import get_artifacts  # noqa: F401

__all__ = ["run", "get_artifacts", "__version__"]