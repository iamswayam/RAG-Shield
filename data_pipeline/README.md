# Data pipeline

These scripts document how the training data was prepared, audited, patched, and checked for safe retrieved chunks. The preparation workflow requires local raw files under `local_archive/raw/`, which are intentionally not included in the repository. Consequently, the pipeline is not runnable from a fresh clone without those local inputs.

Run the scripts from any working directory; paths are resolved relative to each script and the repository root.
