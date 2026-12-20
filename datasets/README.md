# DeepGuard-AI Datasets

Large raw and processed datasets are intentionally excluded from Git via `.gitignore` (`datasets/raw/` and `datasets/processed/`).

## Primary Dataset

* **Kaggle**: `manjilkarki/deepfake-and-real-images`
* **Download method**: Use `kagglehub` via:

```bash
python -m src.preprocessing.kaggle_downloader --config configs/default.yaml --mode copy
```

* **Authentication**: Configure credentials via `~/.kaggle/kaggle.json` or environment variables (`KAGGLE_USERNAME`, `KAGGLE_KEY`), or `kagglehub.login()` in Google Colab. Never store credentials inside the repository.

## External Cross-Dataset Targets (Phase 10)

Planned external evaluation benchmarks (subject to dataset licensing and access approvals):
* FaceForensics++ (FF++)
* Celeb-DF
* DFDC (Deepfake Detection Challenge)

## Data Leakage & Group-Aware Splitting Policy

1. When source video IDs or subject/identity metadata are available (e.g., extracted frames `<video_id>_frame_XXXXXX.jpg`, FF++, Celeb-DF, DFDC), splitting uses **group-aware partitioning** (`StratifiedGroupKFold` / `GroupShuffleSplit`) so all frames from a given video or identity reside strictly in a single split (`train`, `val`, or `test`).
2. When evaluating pre-extracted image datasets lacking source-video or identity metadata, `dataset_builder.py` explicitly records `group_split_used: false` in `manifest_summary.json` and runs cross-split exact (`SHA-256`) and perceptual (`dHash`) duplicate auditing to detect and optionally remove overlapping samples across splits.
