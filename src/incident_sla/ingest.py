"""
Download the raw Incident Event Log from Kaggle.

    python -m incident_sla.ingest --output-dir data/raw
"""

import argparse
from pathlib import Path

KAGGLE_DATASET = "vipulshinde/incident-response-log"
RAW_FILE_NAME = "incident_event_log.csv"


def ingest(output_dir: Path) -> Path:
    import kagglehub

    output_dir.mkdir(parents=True, exist_ok=True)
    kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(output_dir), force_download=True)
    raw_csv = output_dir / RAW_FILE_NAME
    if not raw_csv.exists():
        raise FileNotFoundError(f"Expected {RAW_FILE_NAME} in {output_dir}")
    print(f"Raw data saved to {raw_csv} ({raw_csv.stat().st_size / 1_048_576:.1f} MB)")
    return raw_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw incident event log")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    ingest(args.output_dir)


if __name__ == "__main__":
    main()
