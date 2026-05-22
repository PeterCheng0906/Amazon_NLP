# Data Directory

This folder is intentionally lightweight in Git.

- `data/raw/`: immutable raw samples from HuggingFace streaming ingestion
- `data/interim/`: cleaned reviews and weak labels
- `data/processed/`: model-ready train/validation/test splits

The actual CSV files are excluded from version control to keep the repository small and reproducible.
