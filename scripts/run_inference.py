#!/usr/bin/env python3
"""
Thin wrapper around scopetcr.inference.main().

Identical to running the `scopetcr` shell command but useful if you
prefer calling a script directly, e.g. on a cluster via:

    python scripts/run_inference.py \
        --input_dir  my_pdbs/ \
        --output_dir results/ \
        --blosum     tcr
"""
from scopetcr.inference import main

if __name__ == "__main__":
    main()