#!/usr/bin/env python3
"""Two-stage technician-record bootstrap L1/L2 evaluation for inpatient PSG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auditlog_l2 import (  # noqa: E402
    BUDGETS,
    METRICS,
    composite_gate,
    simultaneous_band,
)


FORMAL_BOOTSTRAPS = 10_000
SMOKE_BOOTSTRAPS = 200
BOOTSTRAP_SEED = 20260726241
MIN_VALID_FRACTION = 0.95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data/inpatient_psg",
        help="Directory containing cases.csv, traces.csv, and clusters.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/inpatient_psg",
        help="Directory to write results.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a reduced 200-replicate mechanical smoke check.",
    )
    return parser.parse_args()


def load_psg_scores(
    data_dir: Path,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, int]]:
    setting_dir = data_dir.resolve()
    cases = pd.read_csv(setting_dir / "cases.csv", dtype={"case_id": "string"})
    traces = pd.read_csv(
        setting_dir / "traces.csv",
        dtype={"case_id": "string", "reader_id": "string"},
    )
    clusters = pd.read_csv(
        setting_dir / "clusters.csv",
        dtype={"case_id": "string", "record_id": "string"},
    )
    if tuple(cases.columns) != ("case_id", "ai_error", "ai_risk"):
        raise ValueError("unexpected cases.csv columns")
    if tuple(traces.columns) != ("case_id", "reader_id", "trace_flag"):
        raise ValueError("unexpected traces.csv columns")
    if tuple(clusters.columns) != ("case_id", "record_id"):
        raise ValueError("unexpected clusters.csv columns")

    merged = (
        cases.merge(traces, on="case_id", how="inner", validate="one_to_one")
        .merge(clusters, on="case_id", how="inner", validate="one_to_one")
        .sort_values("case_id", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(merged) != len(cases) or len(merged) != len(traces) or len(merged) != len(clusters):
        raise ValueError("inconsistent case coverage across cases/traces/clusters")
    if not merged.groupby("record_id")["reader_id"].nunique().eq(1).all():
        raise ValueError("a record_id maps to more than one reader_id")

    record_to_reader = (
        merged[["record_id", "reader_id"]]
        .drop_duplicates()
        .set_index("record_id")["reader_id"]
        .astype(str)
        .to_dict()
    )
    frame = pd.DataFrame(
        {
            "record_key": merged["record_id"].astype(str),
            "ai_error": merged["ai_error"].astype(np.int8),
            "ai_risk": merged["ai_risk"].astype(np.float64),
            "trace_flag": merged["trace_flag"].astype(np.int8),
        }
    )
    counts = {
        "n_epochs": int(len(merged)),
        "n_records": int(merged["record_id"].nunique()),
        "n_readers": int(merged["reader_id"].nunique()),
        "n_ai_errors": int(merged["ai_error"].sum()),
        "n_risk_levels": int(merged["ai_risk"].nunique()),
    }
    return frame, record_to_reader, counts


def build_cluster_cells(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[str, ...]]:
    """Aggregate epoch counts by (record, risk_level, trace_flag, ai_error)."""
    records = tuple(sorted(frame["record_key"].astype(str).unique().tolist()))
    record_index = {record: index for index, record in enumerate(records)}
    cluster = frame["record_key"].astype(str).map(record_index).to_numpy(dtype=np.int64)
    risk = frame["ai_risk"].to_numpy(dtype=np.float64)
    risk_levels = np.unique(risk)
    risk_index = np.searchsorted(risk_levels, risk)
    trace = frame["trace_flag"].to_numpy(dtype=np.int64)
    label = frame["ai_error"].to_numpy(dtype=np.int64)

    cell_count = len(risk_levels) * 4
    cell = ((risk_index * 2 + trace) * 2 + label).astype(np.int64)
    cluster_cells = np.zeros((len(records), cell_count), dtype=np.int64)
    np.add.at(cluster_cells, (cluster, cell), 1)

    flat = np.arange(cell_count, dtype=np.int64)
    cell_label = (flat % 2).astype(np.int8)
    cell_trace = ((flat // 2) % 2).astype(np.int8)
    cell_risk = risk_levels[flat // 4]
    scores = {
        "risk": cell_risk,
        "trace": cell_trace.astype(np.float64),
        "fixed_additive": cell_risk + cell_trace,
    }
    level_maps = {
        name: np.unique(values, return_inverse=True)[1].astype(np.int64)
        for name, values in scores.items()
    }
    return cluster_cells, cell_label, level_maps, records


def weighted_metrics(
    cell_counts: np.ndarray,
    cell_label: np.ndarray,
    level_map: np.ndarray,
) -> np.ndarray:
    """Compute tie-aware AUROC and fractional-tie Capture from aggregated cell counts."""
    counts = np.asarray(cell_counts, dtype=np.float64)
    labels = np.asarray(cell_label, dtype=np.int8)
    levels = np.asarray(level_map, dtype=np.int64)
    level_count = int(levels.max()) + 1
    total_by_level = np.bincount(levels, weights=counts, minlength=level_count)
    positive_by_level = np.bincount(
        levels,
        weights=counts * labels,
        minlength=level_count,
    )
    negative_by_level = total_by_level - positive_by_level
    positives = float(positive_by_level.sum())
    negatives = float(negative_by_level.sum())
    if positives <= 0.0 or negatives <= 0.0:
        return np.full(len(METRICS), np.nan, dtype=np.float64)

    negative_below = np.cumsum(negative_by_level) - negative_by_level
    auc = float(
        np.sum(positive_by_level * (negative_below + 0.5 * negative_by_level))
        / (positives * negatives)
    )

    counts_desc = total_by_level[::-1]
    positives_desc = positive_by_level[::-1]
    nonempty = counts_desc > 0.0
    counts_desc = counts_desc[nonempty]
    positives_desc = positives_desc[nonempty]
    cumulative_counts = np.cumsum(counts_desc)
    cumulative_positives = np.cumsum(positives_desc)
    total = float(total_by_level.sum())
    captures = np.empty(len(BUDGETS), dtype=np.float64)
    for index, budget in enumerate(BUDGETS):
        capacity = float(budget * total)
        group = int(np.searchsorted(cumulative_counts, capacity, side="left"))
        group = min(group, len(counts_desc) - 1)
        count_before = float(cumulative_counts[group - 1]) if group > 0 else 0.0
        positive_before = float(cumulative_positives[group - 1]) if group > 0 else 0.0
        fraction = (capacity - count_before) / float(counts_desc[group])
        captures[index] = (
            positive_before + fraction * float(positives_desc[group])
        ) / positives
    return np.asarray([auc, *captures], dtype=np.float64)


def point_metrics(
    cluster_cells: np.ndarray,
    cell_label: np.ndarray,
    level_maps: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    observed = cluster_cells.sum(axis=0)
    methods = {
        method: weighted_metrics(observed, cell_label, level_map)
        for method, level_map in level_maps.items()
    }
    random_metrics = np.asarray([0.5, *BUDGETS], dtype=np.float64)
    contrasts = {
        "trace_minus_random": methods["trace"] - random_metrics,
        "fixed_additive_minus_risk": methods["fixed_additive"] - methods["risk"],
    }
    return methods, contrasts


def sample_two_stage_record_weights(
    rng: np.random.Generator,
    reader_records: list[np.ndarray],
    replicates: int,
) -> np.ndarray:
    n_readers = len(reader_records)
    n_records = int(sum(len(indices) for indices in reader_records))
    output = np.zeros((replicates, n_records), dtype=np.int64)
    reader_counts = rng.multinomial(
        n_readers,
        np.full(n_readers, 1.0 / n_readers, dtype=np.float64),
        size=replicates,
    )
    for replicate in range(replicates):
        for reader_index, record_indices in enumerate(reader_records):
            selected = int(reader_counts[replicate, reader_index])
            if selected == 0:
                continue
            probabilities = np.full(
                len(record_indices),
                1.0 / len(record_indices),
                dtype=np.float64,
            )
            local_weights = rng.multinomial(
                selected * len(record_indices),
                probabilities,
            )
            output[replicate, record_indices] = local_weights
    return output


def run_bootstrap(
    cluster_cells: np.ndarray,
    cell_label: np.ndarray,
    level_maps: dict[str, np.ndarray],
    reader_ids: np.ndarray,
    bootstraps: int,
) -> dict[str, np.ndarray]:
    readers = tuple(sorted(np.unique(reader_ids).tolist()))
    reader_records = [
        np.flatnonzero(reader_ids == reader).astype(np.int64)
        for reader in readers
    ]
    output = {
        method: np.full((bootstraps, len(METRICS)), np.nan, dtype=np.float64)
        for method in level_maps
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    batch_size = 64
    report_every = max(1, bootstraps // 10)
    processed = 0
    while processed < bootstraps:
        current = min(batch_size, bootstraps - processed)
        weights = sample_two_stage_record_weights(rng, reader_records, current)
        aggregate = weights @ cluster_cells
        for offset in range(current):
            for method, level_map in level_maps.items():
                output[method][processed + offset] = weighted_metrics(
                    aggregate[offset],
                    cell_label,
                    level_map,
                )
        processed += current
        if processed // report_every != (processed - current) // report_every:
            print(f"[inpatient_psg] bootstrap {processed:,}/{bootstraps:,}", flush=True)
    return output


def build_results(
    contrast_point: dict[str, np.ndarray],
    method_bootstrap: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    random_metrics = np.asarray([0.5, *BUDGETS], dtype=np.float64)
    contrast_bootstrap = {
        "trace_minus_random": method_bootstrap["trace"] - random_metrics[None, :],
        "fixed_additive_minus_risk": (
            method_bootstrap["fixed_additive"] - method_bootstrap["risk"]
        ),
    }
    rows: list[dict[str, Any]] = []
    intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for contrast, values in contrast_bootstrap.items():
        valid = np.isfinite(values)
        valid_fraction = valid.mean(axis=0)
        low = np.full(len(METRICS), np.nan, dtype=np.float64)
        high = np.full(len(METRICS), np.nan, dtype=np.float64)
        for metric_index in range(len(METRICS)):
            finite = values[:, metric_index][valid[:, metric_index]]
            if len(finite):
                low[metric_index], high[metric_index] = np.quantile(finite, [0.025, 0.975])
        intervals[contrast] = (low, high, valid_fraction)
        sim_low, sim_high, _ = simultaneous_band(
            contrast_point[contrast][1:],
            values[:, 1:],
        )
        for metric_index, metric in enumerate(METRICS):
            rows.append(
                {
                    "setting": "inpatient_psg",
                    "contrast": contrast,
                    "metric": metric,
                    "budget_fraction": (
                        float(BUDGETS[metric_index - 1]) if metric_index > 0 else np.nan
                    ),
                    "estimate": float(contrast_point[contrast][metric_index]),
                    "ci_low_pointwise": float(low[metric_index]),
                    "ci_high_pointwise": float(high[metric_index]),
                    "ci_low_simultaneous": (
                        float(sim_low[metric_index - 1]) if metric_index > 0 else np.nan
                    ),
                    "ci_high_simultaneous": (
                        float(sim_high[metric_index - 1]) if metric_index > 0 else np.nan
                    ),
                    "bootstrap_valid_fraction": float(valid_fraction[metric_index]),
                }
            )
    return pd.DataFrame(rows), intervals


def main() -> None:
    args = parse_args()
    started = time.time()
    frame, record_to_reader, counts = load_psg_scores(args.data_dir)
    cluster_cells, cell_label, level_maps, records = build_cluster_cells(frame)
    reader_ids = np.asarray([record_to_reader[record] for record in records], dtype=str)

    _, contrast_point = point_metrics(cluster_cells, cell_label, level_maps)
    bootstraps = SMOKE_BOOTSTRAPS if args.smoke else FORMAL_BOOTSTRAPS
    method_bootstrap = run_bootstrap(
        cluster_cells,
        cell_label,
        level_maps,
        reader_ids,
        bootstraps,
    )
    results, intervals = build_results(contrast_point, method_bootstrap)
    l2_low, l2_high, l2_valid = intervals["fixed_additive_minus_risk"]
    l2_status, _, _ = composite_gate(
        contrast_point["fixed_additive_minus_risk"],
        l2_low,
        l2_high,
        l2_valid,
    )
    if np.any(l2_valid < MIN_VALID_FRACTION):
        claim_status = "NOT_EVALUABLE"
    elif l2_status == "PASS":
        claim_status = "L2_POSITIVE"
    else:
        claim_status = "L2_NOT_SUPPORTED"

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "RESULTS.csv", index=False)
    np.savez_compressed(
        output / "BOOTSTRAP_VALUES.npz",
        **{f"method__{name}": values for name, values in method_bootstrap.items()},
    )
    metadata = {
        **counts,
        "formal": not args.smoke,
        "bootstraps": bootstraps,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "claim_status": claim_status,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (output / "RUN_METADATA.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"status={claim_status} readers={counts['n_readers']} "
        f"records={counts['n_records']} epochs={counts['n_epochs']} output={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
