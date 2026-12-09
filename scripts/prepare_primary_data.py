#!/usr/bin/env python3
"""Preprocess Reverberi (2022) and Fogliato (2021) into cases.csv and traces.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reverberi-input",
        type=Path,
        default=PROJECT_ROOT / "data/raw/reverberi/dataset.csv",
        help="Path to upstream Reverberi dataset.csv.",
    )
    parser.add_argument(
        "--fogliato-input",
        type=Path,
        default=PROJECT_ROOT / "data/raw/fogliato/Predictions.csv",
        help="Path to upstream Fogliato Predictions.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/retrospective",
        help="Output directory for canonical cases.csv and traces.csv tables.",
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "reverberi", "fogliato"),
        default="all",
        help="Preprocess both sources or one selected source.",
    )
    return parser.parse_args()


def write_setting(
    output_root: Path,
    setting_name: str,
    cases: pd.DataFrame,
    traces: pd.DataFrame,
) -> Path:
    target = output_root / setting_name
    target.mkdir(parents=True, exist_ok=True)
    ordered_cases = cases.loc[:, ["case_id", "ai_error", "ai_risk"]].reset_index(drop=True)
    case_order = {case_id: idx for idx, case_id in enumerate(ordered_cases["case_id"])}
    ordered_traces = (
        traces.loc[:, ["case_id", "reader_id", "trace_flag"]]
        .assign(_case_ord=lambda df: df["case_id"].map(case_order))
        .sort_values(["_case_ord", "reader_id"], kind="mergesort")
        .drop(columns="_case_ord")
        .reset_index(drop=True)
    )
    ordered_cases.to_csv(target / "cases.csv", index=False)
    ordered_traces.to_csv(target / "traces.csv", index=False)
    return target


def encode_reverberi_judgment(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    output = np.full(array.shape, -99, dtype=np.int8)
    output[array == "non-adenoma"] = 0
    output[array == "adenoma"] = 1
    output[array == "uncertain"] = -1
    if np.any(output == -99):
        bad = sorted(set(str(value) for value in array[output == -99]))
        raise ValueError(f"unexpected human judgments: {bad}")
    return output


def prepare_reverberi(input_csv: Path, output_root: Path) -> list[Path]:
    raw = pd.read_csv(input_csv.resolve())
    case_common = ["AI_PREDICTION", "AI_CONFIDENCE", "HISTOLOGIC_EVALUATION"]
    cases = (
        raw[["LESION_ID", *case_common]]
        .drop_duplicates("LESION_ID")
        .sort_values("LESION_ID", kind="mergesort")
        .reset_index(drop=True)
    )
    cases = cases.loc[cases["AI_PREDICTION"] != "undefined"].reset_index(drop=True)
    label_map = {"non-adenoma": 0, "adenoma": 1}
    cases["a"] = cases["AI_PREDICTION"].map(label_map).astype(np.int8)
    cases["y"] = cases["HISTOLOGIC_EVALUATION"].map(label_map).astype(np.int8)
    cases["ai_error"] = (cases["a"] != cases["y"]).astype(np.int8)
    cases["ai_low_confidence"] = (cases["AI_CONFIDENCE"] == "low").astype(np.float64)

    canonical_cases = pd.DataFrame(
        {
            "case_id": cases["LESION_ID"].astype(str),
            "ai_error": cases["ai_error"].astype(np.int8),
            "ai_risk": cases["ai_low_confidence"].astype(np.float64),
        }
    )
    case_index = pd.Index(cases["LESION_ID"], name="LESION_ID")
    a = cases["a"].to_numpy(dtype=np.int8)[:, None]

    outputs: list[Path] = []
    for population, setting_name in (
        ("expert", "reverberi_expert"),
        ("non-expert", "reverberi_non_expert"),
    ):
        subset = raw[
            (raw["EXPERTISE"] == population) & raw["LESION_ID"].isin(case_index)
        ].copy()
        readers = sorted(subset["ENDOSCOPIST"].unique().tolist())
        pivot_s2 = subset.pivot(
            index="LESION_ID", columns="ENDOSCOPIST", values="HUMAN_JUDGMENT_S2"
        ).reindex(index=case_index, columns=readers)
        q1 = encode_reverberi_judgment(pivot_s2.to_numpy())
        flags = ((q1 >= 0) & (q1 != a)).astype(np.int8)

        trace_rows = [
            {
                "case_id": case_id,
                "reader_id": f"{population}-reader-{reader_index:02d}",
                "trace_flag": int(flags[case_index_i, reader_index]),
            }
            for case_index_i, case_id in enumerate(canonical_cases.case_id)
            for reader_index in range(flags.shape[1])
        ]
        outputs.append(
            write_setting(output_root, setting_name, canonical_cases, pd.DataFrame(trace_rows))
        )
    return outputs


def prepare_fogliato(input_csv: Path, output_root: Path) -> Path:
    raw = pd.read_csv(input_csv.resolve())
    filtered = raw[(raw.setting == "No anchor") & (raw.survey_part == 2)].copy()
    counts = filtered.groupby("index").size()
    filtered = filtered[filtered["index"].isin(counts[counts > 1].index)].copy()

    cases = (
        filtered[["index", "outcome", "qb_r", "qp_r"]]
        .drop_duplicates("index")
        .sort_values("index", kind="mergesort")
        .rename(columns={"index": "case_id", "outcome": "y", "qb_r": "a", "qp_r": "p1"})
        .reset_index(drop=True)
    )
    cases[["y", "a"]] = cases[["y", "a"]].astype(np.int8)
    cases["ai_error"] = (cases.a != cases.y).astype(np.int8)
    confidence_risk = np.where(cases.a == 1, 1.0 - cases.p1, cases.p1)
    canonical_cases = pd.DataFrame(
        {
            "case_id": cases["case_id"].astype(str),
            "ai_error": cases["ai_error"].astype(np.int8),
            "ai_risk": (2.0 * confidence_risk).astype(np.float64),
        }
    )

    ai_by_case = dict(zip(cases["case_id"], cases["a"]))
    trace_rows = [
        {
            "case_id": str(row.index),
            "reader_id": str(int(row.id)),
            "trace_flag": int(int(row.qb_hr) != int(ai_by_case[row.index])),
        }
        for row in filtered[["index", "id", "qb_hr"]].itertuples(index=False)
    ]
    return write_setting(output_root, "fogliato", canonical_cases, pd.DataFrame(trace_rows))


def main() -> None:
    args = parse_args()
    output_root = args.output_dir.resolve()
    written: list[Path] = []
    if args.dataset in {"all", "reverberi"}:
        written.extend(prepare_reverberi(args.reverberi_input, output_root))
    if args.dataset in {"all", "fogliato"}:
        written.append(prepare_fogliato(args.fogliato_input, output_root))
    for path in written:
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
