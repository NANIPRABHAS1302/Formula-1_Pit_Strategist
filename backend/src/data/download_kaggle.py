from __future__ import annotations

import logging
import shutil
from pathlib import Path

import kagglehub

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
KAGGLE_RAW_DIR = ROOT_DIR / "data" / "raw" / "kaggle"

DATASETS: dict[str, str] = {
    "f1_1950_2026": "samuelpombourcq/formula-1-world-championship-1950-2026",
    "race_events": "jtrotman/formula-1-race-events",
}


def sync_csv_files(source_dir: Path, target_dir: Path) -> list[Path]:
    """Copy all CSV/JSON/Parquet data files from kagglehub cache into gitignored local raw dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src_path in sorted(source_dir.rglob("*")):
        if src_path.is_file() and src_path.suffix.lower() in {".csv", ".json", ".parquet"}:
            dst_path = target_dir / src_path.name
            shutil.copy2(src_path, dst_path)
            copied.append(dst_path)
    return copied


def download_all_kaggle_datasets() -> dict[str, list[Path]]:
    """Download both Kaggle F1 datasets via kagglehub and sync CSVs into data/raw/kaggle/."""
    synced: dict[str, list[Path]] = {}
    for folder_name, handle in DATASETS.items():
        logger.info("Downloading Kaggle dataset '%s' via kagglehub...", handle)
        cached_path = Path(kagglehub.dataset_download(handle))
        target_dir = KAGGLE_RAW_DIR / folder_name
        files = sync_csv_files(cached_path, target_dir)
        synced[folder_name] = files
        logger.info("Synced %d files into %s", len(files), target_dir)
    return synced


if __name__ == "__main__":
    results = download_all_kaggle_datasets()
    for name, paths in results.items():
        print(f"[{name}] {len(paths)} files:")
        for p in paths:
            print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
