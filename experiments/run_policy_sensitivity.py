#!/usr/bin/env python3
"""Frozen risk-topology and scale-free policy stress test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for search_path in (SCRIPT_DIR, PROJECT_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from auditlog_l2 import core as rav  # noqa: E402


FORMAL_DESIGN_DRAWS = 5_000
FORMAL_BOOTSTRAPS = 10_000
DESIGN_SEED = 20260722031
BOOTSTRAP_SEED = 20260722037
QUANTIZATION_LEVELS = (2, 4, 8, 16, 32)
METHODS = (
    "formal_fixed_additive",
    "risk_first_lexicographic",
    "dissent_first_lexicographic",
    "equal_rank_fusion",
)
MIN_VALID_FRACTION = 0.95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/policy_sensitivity")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def stable_seed(master: int, *tokens: object) -> int:
    payload = "|".join([str(master), *(str(token) for token in tokens)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def dense_rank(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    _, inverse = np.unique(array, return_inverse=True)
    return inverse.astype(np.int64)


def midrank_percentile(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("midrank input must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("midrank input must be finite")
    if len(array) <= 1:
        return np.zeros(len(array), dtype=np.float64)
    _, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
    before = np.cumsum(counts) - counts
    rank_zero_based = before + 0.5 * (counts - 1.0)
    return rank_zero_based[inverse] / float(len(array) - 1)


def midrank_numerator(values: np.ndarray) -> np.ndarray:
    """Return the integer numerator of twice the zero-based midrank."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("midrank input must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("midrank input must be finite")
    _, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
    before = np.cumsum(counts) - counts
    numerator = 2 * before + counts - 1
    return numerator[inverse].astype(np.int64)


def lexicographic_score(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    first = np.asarray(primary)
    second = np.asarray(secondary)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("lexicographic inputs must be aligned vectors")
    first_rank = dense_rank(first)
    second_rank = dense_rank(second)
    width = int(second_rank.max()) + 1 if len(second_rank) else 1
    return (first_rank * width + second_rank).astype(np.float64)


def coarsen_risk(risk: np.ndarray, levels: int) -> np.ndarray:
    values = np.asarray(risk, dtype=np.float64)
    if levels < 2:
        raise ValueError("risk levels must be at least two")
    if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("risk must lie in [0,1]")
    bins = np.minimum(np.floor(values * levels).astype(np.int64), levels - 1)
    return bins.astype(np.float64) / float(levels - 1)


def candidate_score(method: str, risk: np.ndarray, trace: np.ndarray) -> np.ndarray:
    if method == "formal_fixed_additive":
        return np.asarray(risk, dtype=np.float64) + np.asarray(trace, dtype=np.float64)
    if method == "risk_first_lexicographic":
        return lexicographic_score(risk, trace)
    if method == "dissent_first_lexicographic":
        return lexicographic_score(trace, risk)
    if method == "equal_rank_fusion":
        # The two ranks share the same denominator. Adding their integer doubled-midrank
        # numerators is order-equivalent to adding percentiles and preserves exact ties.
        return (midrank_numerator(risk) + midrank_numerator(trace)).astype(np.float64)
    raise ValueError(f"unknown method: {method}")


def risk_variants(risk: np.ndarray) -> list[tuple[str, np.ndarray, int | None]]:
    values = np.asarray(risk, dtype=np.float64)
    original_levels = int(np.unique(values).size)
    variants: list[tuple[str, np.ndarray, int | None]] = []
    requested: Iterable[int] = (2,) if original_levels <= 2 else QUANTIZATION_LEVELS
    for levels in requested:
        variants.append((f"k{levels:02d}", coarsen_risk(values, levels), levels))
    variants.append(("original", values.copy(), None))
    return variants


def tie_structure(values: np.ndarray) -> tuple[int, float, float]:
    _, counts = np.unique(np.asarray(values), return_counts=True)
    n = int(counts.sum())
    largest = float(counts.max() / n)
    if n <= 1:
        collision = float("nan")
    else:
        collision = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))
    return int(len(counts)), largest, collision


def mechanical_checks() -> dict[str, bool]:
    primary = np.asarray([0.0, 0.0, 0.5, 0.5, 1.0])
    secondary = np.asarray([0.0, 1.0, 0.0, 1.0, 0.0])
    lex = lexicographic_score(primary, secondary)
    lex_ok = bool(np.all(np.diff(lex) > 0.0))
    tie_ok = bool(
        lexicographic_score(
            np.asarray([0.5, 0.5, 0.5]), np.asarray([1.0, 1.0, 0.0])
        )[0]
        == lexicographic_score(
            np.asarray([0.5, 0.5, 0.5]), np.asarray([1.0, 1.0, 0.0])
        )[1]
    )
    values = np.asarray([0.1, 0.1, 0.4, 0.9])
    affine_ok = bool(
        np.allclose(midrank_percentile(values), midrank_percentile(3.0 * values + 7.0))
    )
    equal_rank_risk = np.asarray([0.0, 1.0, 0.0, 1.0])
    equal_rank_trace = np.asarray([0.0, 0.0, 1.0, 0.0])
    equal_rank_score = candidate_score(
        "equal_rank_fusion", equal_rank_risk, equal_rank_trace
    )
    equal_rank_tie_ok = bool(equal_rank_score[1] == equal_rank_score[2])
    coarsen_ok = all(
        np.unique(coarsen_risk(np.linspace(0.0, 1.0, 101), levels)).size <= levels
        for levels in QUANTIZATION_LEVELS
    )
    labels = np.asarray([1, 0, 1, 0], dtype=np.int8)
    scores = np.asarray([1.0, 1.0, 0.0, 0.0])
    capture = rav.metric_vector(labels, scores)[1]
    capture_ok = bool(
        math.isclose(float(capture), float(rav.BUDGETS[0]), rel_tol=0.0, abs_tol=1e-12)
    )
    checks = {
        "lexicographic_order": lex_ok,
        "lexicographic_exact_ties": tie_ok,
        "equal_rank_affine_invariance": affine_ok,
        "equal_rank_exact_ties": equal_rank_tie_ok,
        "coarsening_level_bound": bool(coarsen_ok),
        "fractional_capture_check": capture_ok,
    }
    if not all(checks.values()):
        raise RuntimeError(f"mechanical checks failed: {checks}")
    return checks


def structure_rows(setting: rav.Setting) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    setting_rows: list[dict[str, object]] = []
    variant_rows: list[dict[str, object]] = []
    levels, largest, collision = tie_structure(setting.risk)
    baseline = rav.metric_vector(setting.labels, setting.risk)
    setting_rows.append(
        {
            "setting": setting.name,
            "n_cases": setting.n_cases,
            "n_errors": int(setting.labels.sum()),
            "n_readers": setting.n_readers,
            "roster_min": int(setting.roster.min()),
            "roster_median": float(np.median(setting.roster)),
            "roster_max": int(setting.roster.max()),
            "risk_levels": levels,
            "largest_tie_fraction": largest,
            "pairwise_tie_probability": collision,
            **{f"baseline_{metric}": float(baseline[index]) for index, metric in enumerate(rav.METRICS)},
        }
    )
    for variant, risk, requested_levels in risk_variants(setting.risk):
        observed_levels, variant_largest, variant_collision = tie_structure(risk)
        metrics = rav.metric_vector(setting.labels, risk)
        variant_rows.append(
            {
                "setting": setting.name,
                "risk_variant": variant,
                "requested_levels": requested_levels,
                "observed_levels": observed_levels,
                "largest_tie_fraction": variant_largest,
                "pairwise_tie_probability": variant_collision,
                **{f"baseline_{metric}": float(metrics[index]) for index, metric in enumerate(rav.METRICS)},
            }
        )
    return setting_rows, variant_rows


def run_setting(
    setting: rav.Setting,
    design_draws: int,
    bootstraps: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = risk_variants(setting.risk)
    keys = [(name, method) for name, _, _ in variants for method in METHODS]
    design_sums = {key: np.zeros(len(rav.METRICS), dtype=np.float64) for key in keys}
    bootstrap_values = {
        key: np.full((bootstraps, len(rav.METRICS)), np.nan, dtype=np.float64)
        for key in keys
    }
    base_indices = np.arange(setting.n_cases, dtype=np.int64)

    design_rng = np.random.default_rng(stable_seed(DESIGN_SEED, setting.name))
    baseline_design = {
        name: rav.metric_vector(setting.labels, risk) for name, risk, _ in variants
    }
    design_report = max(1, design_draws // 10)
    for draw in range(design_draws):
        trace = rav.sample_uniform_trace(setting, base_indices, design_rng)
        for variant_name, risk, _ in variants:
            baseline = baseline_design[variant_name]
            for method in METHODS:
                metrics = rav.metric_vector(
                    setting.labels, candidate_score(method, risk, trace)
                )
                design_sums[(variant_name, method)] += metrics - baseline
        if (draw + 1) % design_report == 0 or draw + 1 == design_draws:
            print(
                f"[{setting.name}] design {draw + 1:,}/{design_draws:,}",
                flush=True,
            )

    bootstrap_rng = np.random.default_rng(stable_seed(BOOTSTRAP_SEED, setting.name))
    bootstrap_report = max(1, bootstraps // 10)
    for replicate in range(bootstraps):
        indices = bootstrap_rng.integers(
            0, setting.n_cases, size=setting.n_cases, dtype=np.int64
        )
        reader_weights = bootstrap_rng.exponential(1.0, size=setting.n_readers)
        trace = rav.sample_weighted_trace(setting, indices, reader_weights, bootstrap_rng)
        labels = setting.labels[indices]
        for variant_name, risk_all, _ in variants:
            risk = risk_all[indices]
            baseline = rav.metric_vector(labels, risk)
            for method in METHODS:
                metrics = rav.metric_vector(labels, candidate_score(method, risk, trace))
                bootstrap_values[(variant_name, method)][replicate] = metrics - baseline
        if (replicate + 1) % bootstrap_report == 0 or replicate + 1 == bootstraps:
            print(
                f"[{setting.name}] crossed bootstrap {replicate + 1:,}/{bootstraps:,}",
                flush=True,
            )

    rows: list[dict[str, object]] = []
    statuses: list[dict[str, object]] = []
    variant_lookup = {name: requested for name, _, requested in variants}
    for variant_name, method in keys:
        estimate = design_sums[(variant_name, method)] / float(design_draws)
        bootstrap = bootstrap_values[(variant_name, method)]
        metric_rows: dict[str, dict[str, object]] = {}
        for index, metric in enumerate(rav.METRICS):
            values = bootstrap[:, index]
            valid = np.isfinite(values)
            fraction = float(valid.mean())
            if valid.any():
                low, high = np.quantile(values[valid], [0.025, 0.975])
            else:
                low, high = np.nan, np.nan
            row = {
                "setting": setting.name,
                "risk_variant": variant_name,
                "requested_levels": variant_lookup[variant_name],
                "method": method,
                "metric": metric,
                "budget_fraction": float(rav.BUDGETS[index - 1]) if index > 0 else np.nan,
                "estimate": float(estimate[index]),
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_valid_fraction": fraction,
            }
            rows.append(row)
            metric_rows[metric] = row

        required = [metric_rows[metric] for metric in rav.METRICS]
        if any(float(row["bootstrap_valid_fraction"]) < MIN_VALID_FRACTION for row in required):
            status = "NOT_EVALUABLE"
        else:
            auc = metric_rows["auroc"]
            captures = [metric_rows[metric] for metric in rav.METRICS[1:]]
            positive = sum(float(row["ci_low"]) > 0.0 for row in captures)
            negative = sum(float(row["ci_high"]) < 0.0 for row in captures)
            if float(auc["ci_low"]) > 0.0 and positive >= 3:
                status = "BENEFIT_SUPPORTED"
            elif float(auc["ci_high"]) < 0.0 and negative >= 3:
                status = "POLICY_HARM_SUPPORTED"
            elif float(auc["ci_high"]) < 0.0:
                status = "NEGATIVE_DISCRIMINATION_SIGNAL"
            else:
                status = "INCONCLUSIVE"
        statuses.append(
            {
                "setting": setting.name,
                "risk_variant": variant_name,
                "requested_levels": variant_lookup[variant_name],
                "method": method,
                "status": status,
                "dauroc": float(metric_rows["auroc"]["estimate"]),
                "dauroc_ci_low": float(metric_rows["auroc"]["ci_low"]),
                "dauroc_ci_high": float(metric_rows["auroc"]["ci_high"]),
                "dcapture20": float(metric_rows["capture_20"]["estimate"]),
                "dcapture20_ci_low": float(metric_rows["capture_20"]["ci_low"]),
                "dcapture20_ci_high": float(metric_rows["capture_20"]["ci_high"]),
                "positive_capture_gates": int(
                    sum(float(metric_rows[metric]["ci_low"]) > 0.0 for metric in rav.METRICS[1:])
                ),
                "negative_capture_gates": int(
                    sum(float(metric_rows[metric]["ci_high"]) < 0.0 for metric in rav.METRICS[1:])
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(statuses)


def write_summary(
    output: Path,
    structures: pd.DataFrame,
    variant_baselines: pd.DataFrame,
    statuses: pd.DataFrame,
    metadata: dict[str, object],
) -> None:
    lines = [
        "# Risk-topology and policy stress test",
        "",
        f"Execution: `{'FORMAL' if metadata['formal'] else 'SMOKE_ONLY'}`",
        "",
        "## Original risk structure",
        "",
        "| setting | risk levels | largest tie | pairwise tie | risk AUROC | risk capture@20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in structures.itertuples(index=False):
        lines.append(
            f"| {row.setting} | {row.risk_levels} | {row.largest_tie_fraction:.3f} | "
            f"{row.pairwise_tie_probability:.3f} | {row.baseline_auroc:.3f} | "
            f"{row.baseline_capture_20:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Original-risk policy contrasts",
            "",
            "| setting | method | status | dAUROC [95% CI] | dCapture20 [95% CI] |",
            "|---|---|---|---:|---:|",
        ]
    )
    original = statuses[statuses.risk_variant == "original"]
    for row in original.itertuples(index=False):
        lines.append(
            f"| {row.setting} | {row.method} | {row.status} | "
            f"{row.dauroc:.4f} [{row.dauroc_ci_low:.4f},{row.dauroc_ci_high:.4f}] | "
            f"{row.dcapture20:.4f} [{row.dcapture20_ci_low:.4f},{row.dcapture20_ci_high:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Coarsening endpoints",
            "",
            "The table reports original versus K=2 dAUROC point estimates. Coarsened results are explanatory only and never replace original-risk evidence.",
            "",
            "| setting | method | original dAUROC | K=2 dAUROC | change |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for setting in structures.setting:
        for method in METHODS:
            original_row = statuses[
                (statuses.setting == setting)
                & (statuses.risk_variant == "original")
                & (statuses.method == method)
            ].iloc[0]
            k2_row = statuses[
                (statuses.setting == setting)
                & (statuses.risk_variant == "k02")
                & (statuses.method == method)
            ].iloc[0]
            change = float(k2_row.dauroc - original_row.dauroc)
            lines.append(
                f"| {setting} | {method} | {original_row.dauroc:.4f} | "
                f"{k2_row.dauroc:.4f} | {change:+.4f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This is a post-result explanatory stress test. It diagnoses risk-topology and policy sensitivity; it is not independent confirmation, does not select a replacement primary policy, and does not establish correction, deployment, or clinical utility.",
            "",
        ]
    )
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    checks = mechanical_checks()

    if args.smoke:
        design_draws = 40
        bootstraps = 80
    else:
        design_draws = FORMAL_DESIGN_DRAWS
        bootstraps = FORMAL_BOOTSTRAPS

    structure_frames: list[pd.DataFrame] = []
    baseline_frames: list[pd.DataFrame] = []
    result_frames: list[pd.DataFrame] = []
    status_frames: list[pd.DataFrame] = []

    for name, relative in rav.SETTING_PATHS.items():
        print(f"loading {name}", flush=True)
        setting = rav.load_setting(root, name, relative)
        setting_structure, variant_structure = structure_rows(setting)
        structure_frames.append(pd.DataFrame(setting_structure))
        baseline_frames.append(pd.DataFrame(variant_structure))
        results, statuses = run_setting(setting, design_draws, bootstraps)
        result_frames.append(results)
        status_frames.append(statuses)

    structures = pd.concat(structure_frames, ignore_index=True)
    variant_baselines = pd.concat(baseline_frames, ignore_index=True)
    results = pd.concat(result_frames, ignore_index=True)
    statuses = pd.concat(status_frames, ignore_index=True)

    structures.to_csv(output / "SETTING_STRUCTURE.csv", index=False)
    variant_baselines.to_csv(output / "RISK_VARIANT_BASELINES.csv", index=False)
    results.to_csv(output / "POLICY_RESULTS.csv", index=False)
    statuses.to_csv(output / "POLICY_STATUS.csv", index=False)
    (output / "MECHANICAL_CHECKS.json").write_text(
        json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    metadata: dict[str, object] = {
        "formal": not args.smoke,
        "design_draws": design_draws,
        "bootstraps": bootstraps,
        "design_seed": DESIGN_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "quantization_levels": list(QUANTIZATION_LEVELS),
        "methods": list(METHODS),
        "settings": list(rav.SETTING_PATHS),
        "mechanical_checks": checks,
        "elapsed_seconds": time.time() - started,
    }
    (output / "RUN_METADATA.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_summary(output, structures, variant_baselines, statuses, metadata)
    print(f"completed in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
