"""
Clean the raw event log to one row per incident, add the target and write a
stratified train/test split.

    python -m incident_sla.preprocess --raw-data data/raw/incident_event_log.csv --output-dir data/processed
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATE_COLS = ["opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at"]
BOOL_COLS = ["active", "made_sla", "knowledge", "u_priority_confirmation"]
LEAKAGE_COLS = [
    "closed_at", "closed_code", "resolved_by", "incident_state",
    "active", "sys_mod_count", "sys_created_by", "sys_created_at",
    "sys_updated_by", "sys_updated_at",
]
MISSING_THRESHOLD_PCT = 60


def to_bool(col: pd.Series) -> pd.Series:
    """Parse True/False whether pandas read them as bools or as text."""
    if col.dtype == bool:
        return col
    return col.astype(str).str.strip().str.lower().map({"true": True, "false": False}).fillna(False).astype(bool)


def clean_incidents(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    print(f"Raw event log: {data.shape}")

    text_cols = data.select_dtypes(include=["object", "string"]).columns
    stripped = data[text_cols].apply(lambda c: c.str.strip())
    data[text_cols] = stripped.where(stripped != "?", np.nan)

    for c in DATE_COLS:
        data[c] = pd.to_datetime(data[c], format="%d/%m/%Y %H:%M", errors="coerce")
    for c in BOOL_COLS:
        data[c] = to_bool(data[c])

    data = data.drop_duplicates()
    data = data.sort_values(["number", "sys_updated_at", "sys_mod_count"])
    data = data.drop_duplicates(subset="number", keep="last").reset_index(drop=True)
    print(f"One row per incident: {data.shape}")

    missing_pct = data.isna().mean() * 100
    high_missing = missing_pct[missing_pct > MISSING_THRESHOLD_PCT].index.tolist()
    data = data.drop(columns=high_missing)
    print(f"Dropped for >{MISSING_THRESHOLD_PCT}% missing: {high_missing}")

    cat_cols = data.select_dtypes(include=["object", "string"]).columns.drop("number")
    data[cat_cols] = data[cat_cols].fillna("Unknown")
    data = data.dropna(subset=["opened_at", "resolved_at"]).reset_index(drop=True)

    hours = (data["resolved_at"] - data["opened_at"]).dt.total_seconds() / 3600
    data = data[hours >= 0].reset_index(drop=True)

    data = data.drop(columns=[c for c in LEAKAGE_COLS if c in data.columns])

    data["resolution_hours"] = (data["resolved_at"] - data["opened_at"]).dt.total_seconds() / 3600
    data["sla_breach"] = (~data["made_sla"]).astype(int)

    print(f"Clean incidents: {data.shape}")
    return data


def preprocess(raw_csv: Path, output_dir: Path, test_size: float, seed: int) -> None:
    clean = clean_incidents(pd.read_csv(raw_csv))
    train, test = train_test_split(clean, test_size=test_size, random_state=seed, stratify=clean["sla_breach"])

    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    summary = {
        "incidents": len(clean), "train_rows": len(train), "test_rows": len(test),
        "breach_rate_train": round(float(train["sla_breach"].mean()), 4),
        "breach_rate_test": round(float(test["sla_breach"].mean()), 4),
    }
    (output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Train: {train.shape}, Test: {test.shape} -> {output_dir}")


def find_csv(path: Path) -> Path:
    """Accept a CSV file or a folder containing one (Azure may pass either)."""
    if path.is_file():
        return path
    csvs = sorted(path.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {path}")
    return csvs[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the event log and split train/test")
    parser.add_argument("--raw-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    preprocess(find_csv(args.raw_data), args.output_dir, args.test_size, args.seed)


if __name__ == "__main__":
    main()
