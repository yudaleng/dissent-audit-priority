#!/usr/bin/env python3
"""Preprocess Collab-CXR (2025) into canonical cases.csv and traces.csv tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_PATHOLOGIES = {
    "2_airspace_opacity": "collab_cxr_airspace_opacity",
    "34_cardiomediastinal_abnormality": "collab_cxr_cardiomediastinal_abnormality",
}
REQUIRED_COLUMNS = [
    "treatment",
    "group_ground_truth",
    "level",
    "with_ai",
    "alg_pred",
    "probability",
    "gt_binary_simple_us",
    "patient_id",
    "pathology",
    "experiment_id",
    "experiment_session",
    "round",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-gz",
        type=Path,
        default=PROJECT_ROOT / "data/raw/collab_cxr/data_public.txt.gz",
        help="Path to upstream Collab-CXR data_public.txt.gz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/retrospective",
        help="Output directory for canonical cases.csv and traces.csv tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = args.input_gz.resolve()
    output_root = args.output_dir.resolve()

    frame = pd.read_csv(
        source_path,
        sep="\t",
        compression="gzip",
        usecols=REQUIRED_COLUMNS,
        low_memory=False,
    )
    frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.loc[frame["treatment"].astype(str) != "warmup"].copy()
    frame["group_ground_truth"] = pd.to_numeric(frame["group_ground_truth"], errors="coerce")
    frame = frame.loc[frame["group_ground_truth"] == 0].copy()
    frame["level"] = pd.to_numeric(frame["level"], errors="coerce")
    frame = frame.loc[frame["level"] == 0].copy()
    frame["pathology"] = frame["pathology"].astype(str).str.strip()
    frame = frame.loc[frame["pathology"].isin(PRIMARY_PATHOLOGIES)].copy()
    frame["with_ai"] = pd.to_numeric(frame["with_ai"], errors="coerce")
    frame = frame.loc[frame["with_ai"] == 1].copy()

    complete_cols = [
        "alg_pred",
        "probability",
        "gt_binary_simple_us",
        "patient_id",
        "pathology",
        "experiment_id",
        "experiment_session",
        "round",
    ]
    frame = frame.dropna(subset=complete_cols).copy()
    for col in ("alg_pred", "probability", "gt_binary_simple_us", "experiment_session", "round"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.loc[frame["alg_pred"] != 0.5].copy()
    for col in ("patient_id", "experiment_id", "pathology"):
        frame[col] = frame[col].astype(str).str.strip()

    frame = (
        frame.sort_values(
            ["pathology", "patient_id", "experiment_id", "experiment_session", "round", "_source_row"],
            kind="mergesort",
        )
        .drop_duplicates(["pathology", "patient_id", "experiment_id"], keep="first")
        .copy()
    )

    for pathology, setting_name in PRIMARY_PATHOLOGIES.items():
        subset = frame.loc[frame["pathology"] == pathology].copy()
        case_table = (
            subset[["patient_id", "alg_pred", "gt_binary_simple_us"]]
            .drop_duplicates("patient_id")
            .sort_values("patient_id", kind="mergesort")
        )
        ai_pred = (case_table["alg_pred"] > 0.5).astype(np.int8)
        cases = pd.DataFrame(
            {
                "case_id": case_table["patient_id"].astype(str),
                "ai_error": (ai_pred != case_table["gt_binary_simple_us"].astype(np.int8)).astype(np.int8),
                "ai_risk": (1.0 - np.abs(2.0 * case_table["alg_pred"].astype(np.float64) - 1.0)),
            }
        )
        row_ai = (subset["alg_pred"] > 0.5).astype(np.int8)
        row_human_opposes = np.where(
            row_ai == 1,
            subset["probability"] < 0.5,
            subset["probability"] > 0.5,
        ).astype(np.int8)
        traces = pd.DataFrame(
            {
                "case_id": subset["patient_id"].astype(str),
                "reader_id": subset["experiment_id"].astype(str),
                "trace_flag": row_human_opposes,
            }
        ).sort_values(["case_id", "reader_id"], kind="mergesort")

        target = output_root / setting_name
        target.mkdir(parents=True, exist_ok=True)
        cases.to_csv(target / "cases.csv", index=False)
        traces.to_csv(target / "traces.csv", index=False)
        print(f"wrote {target} ({len(cases)} cases, {len(traces)} traces)", flush=True)


if __name__ == "__main__":
    main()
