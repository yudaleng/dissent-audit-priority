#!/usr/bin/env python3
"""Estimand-aligned reader-aware inference for the paper's fixed evidence units."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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
import run_policy_sensitivity as rps  # noqa: E402


BUDGETS = rav.BUDGETS
CAPTURE_METRICS = tuple(f"capture_{int(round(100 * value)):02d}" for value in BUDGETS)
METHODS = rps.METHODS
CONTRASTS = ("trace_minus_random", "fixed_additive_minus_risk")

PRIMARY_PATHS = dict(rav.SETTING_PATHS)

POINT_INNER_DRAWS = 20_000
OUTER_BOOTSTRAPS = 10_000
BOOTSTRAP_INNER_DRAWS = 64
STABILITY_CHECKPOINTS = (4, 16, 64)
POINT_SEED = 20260725031
BOOTSTRAP_SEED = 20260725037


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/retrospective")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def stable_seed(master: int, *tokens: object) -> int:
    payload = "|".join([str(master), *(str(token) for token in tokens)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def observed_trace_probability(
    setting: rav.Setting,
    reader_weights: np.ndarray | None = None,
) -> np.ndarray:
    readers = setting.reader_matrix
    valid = readers >= 0
    if reader_weights is None:
        weights = valid.astype(np.float64)
    else:
        safe_readers = np.maximum(readers, 0)
        weights = np.where(valid, reader_weights[safe_readers], 0.0)
    trace = np.where(valid, setting.trace_matrix, 0).astype(np.float64)
    denominator = weights.sum(axis=1)
    if np.any(denominator <= 0.0):
        raise RuntimeError("reader multipliers lost all case support")
    return (weights * trace).sum(axis=1) / denominator


def weighted_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> float:
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    positive_total = float(w[y == 1].sum())
    negative_total = float(w[y == 0].sum())
    if positive_total <= 0.0 or negative_total <= 0.0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_y = y[order]
    sorted_w = w[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0.0) + 1]
    positive_by_level = np.add.reduceat(sorted_w * (sorted_y == 1), starts)
    negative_by_level = np.add.reduceat(sorted_w * (sorted_y == 0), starts)
    negative_below = np.cumsum(negative_by_level) - negative_by_level
    numerator = np.sum(
        positive_by_level * (negative_below + 0.5 * negative_by_level)
    )
    return float(numerator / (positive_total * negative_total))


def mixture_auc(
    labels: np.ndarray,
    score_zero: np.ndarray,
    score_one: np.ndarray,
    q: np.ndarray,
) -> float:
    labels_twice = np.concatenate([labels, labels])
    scores = np.concatenate([score_zero, score_one])
    weights = np.concatenate([1.0 - q, q])
    return weighted_auc(labels_twice, scores, weights)


def policy_score_states(
    method: str,
    risk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(risk, dtype=np.float64)
    n = len(values)
    if method == "formal_fixed_additive":
        return values, values + 1.0
    dense = rps.dense_rank(values).astype(np.float64)
    if method == "risk_first_lexicographic":
        return 2.0 * dense, 2.0 * dense + 1.0
    if method == "dissent_first_lexicographic":
        width = float(int(dense.max()) + 1 if n else 1)
        return dense, dense + width
    if method == "equal_rank_fusion":
        risk_midrank = rps.midrank_numerator(values).astype(np.float64)
        return risk_midrank, risk_midrank + float(n)
    raise ValueError(f"unknown method: {method}")


def exact_auc_contrasts(
    labels: np.ndarray,
    risk: np.ndarray,
    q: np.ndarray,
) -> dict[str, float]:
    baseline = float(rav.metric_vector(labels, risk)[0])
    trace_auc = mixture_auc(
        labels,
        np.zeros(len(labels), dtype=np.float64),
        np.ones(len(labels), dtype=np.float64),
        q,
    )
    output = {"trace_minus_random": trace_auc - 0.5}
    for method in METHODS:
        score_zero, score_one = policy_score_states(method, risk)
        output[method] = mixture_auc(labels, score_zero, score_one, q) - baseline
    return output


def fractional_capture_batch(
    labels: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(y):
        raise ValueError("scores must be draw-by-case")
    errors = float(y.sum())
    if errors <= 0.0 or errors >= len(y):
        return np.full((values.shape[0], len(BUDGETS)), np.nan, dtype=np.float64)
    sorted_scores = np.sort(values, axis=1)
    output = np.empty((values.shape[0], len(BUDGETS)), dtype=np.float64)
    for index, budget in enumerate(BUDGETS):
        capacity = float(budget * len(y))
        last_position = int(math.ceil(capacity) - 1)
        threshold = sorted_scores[:, len(y) - 1 - last_position]
        above = values > threshold[:, None]
        tied = values == threshold[:, None]
        count_above = above.sum(axis=1)
        count_tied = tied.sum(axis=1)
        fraction = (capacity - count_above) / count_tied
        captured = (
            (above * y[None, :]).sum(axis=1)
            + fraction * (tied * y[None, :]).sum(axis=1)
        )
        output[:, index] = captured / errors
    return output


def trace_capture_batch(labels: np.ndarray, trace: np.ndarray) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float64)
    values = np.asarray(trace, dtype=np.int8)
    errors = float(y.sum())
    if errors <= 0.0 or errors >= len(y):
        return np.full((values.shape[0], len(BUDGETS)), np.nan, dtype=np.float64)
    trace_count = values.sum(axis=1).astype(np.float64)
    trace_errors = values @ y
    output = np.empty((values.shape[0], len(BUDGETS)), dtype=np.float64)
    n = float(len(y))
    for index, budget in enumerate(BUDGETS):
        capacity = float(budget * n)
        within_trace = capacity <= trace_count
        captured = np.empty(values.shape[0], dtype=np.float64)
        positive_denominator = np.maximum(trace_count, 1.0)
        captured[within_trace] = (
            capacity
            * trace_errors[within_trace]
            / positive_denominator[within_trace]
        )
        remainder = n - trace_count
        negative_denominator = np.maximum(remainder, 1.0)
        captured[~within_trace] = (
            trace_errors[~within_trace]
            + (capacity - trace_count[~within_trace])
            * (errors - trace_errors[~within_trace])
            / negative_denominator[~within_trace]
        )
        output[:, index] = captured / errors
    return output


def nested_capture_draws(
    labels: np.ndarray,
    risk: np.ndarray,
    q: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    trace = (rng.random((draws, len(labels))) < q[None, :]).astype(np.int8)
    l1 = trace_capture_batch(labels, trace) - BUDGETS[None, :]
    candidate = risk[None, :] + trace
    baseline = rav.metric_vector(labels, risk)[1:]
    l2 = fractional_capture_batch(labels, candidate) - baseline[None, :]
    return {
        "trace_minus_random": l1,
        "fixed_additive_minus_risk": l2,
    }


def point_capture_estimate(
    setting: rav.Setting,
    q: np.ndarray,
    draws: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    sums = {contrast: np.zeros(len(BUDGETS), dtype=np.float64) for contrast in CONTRASTS}
    sums_sq = {
        contrast: np.zeros(len(BUDGETS), dtype=np.float64) for contrast in CONTRASTS
    }
    processed = 0
    batch_size = min(512, draws)
    while processed < draws:
        current = min(batch_size, draws - processed)
        values = nested_capture_draws(
            setting.labels,
            setting.risk,
            q,
            current,
            rng,
        )
        for contrast in CONTRASTS:
            sums[contrast] += np.nansum(values[contrast], axis=0)
            sums_sq[contrast] += np.nansum(values[contrast] ** 2, axis=0)
        processed += current
    estimates = {contrast: sums[contrast] / draws for contrast in CONTRASTS}
    mcse: dict[str, np.ndarray] = {}
    for contrast in CONTRASTS:
        variance = (
            sums_sq[contrast] - draws * estimates[contrast] ** 2
        ) / max(draws - 1, 1)
        mcse[contrast] = np.sqrt(np.maximum(variance, 0.0) / draws)
    return estimates, mcse


def simultaneous_band(
    estimate: np.ndarray,
    bootstrap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    valid_rows = np.all(np.isfinite(bootstrap), axis=1)
    values = bootstrap[valid_rows]
    if len(values) == 0:
        missing = np.full(len(estimate), np.nan)
        return missing, missing, float("nan")
    center = values.mean(axis=0)
    standard_error = values.std(axis=0, ddof=1)
    scale = np.where(standard_error > 0.0, standard_error, 1.0)
    standardized = np.abs((values - center[None, :]) / scale[None, :])
    standardized[:, standard_error == 0.0] = 0.0
    critical = float(np.quantile(np.max(standardized, axis=1), 0.95))
    return (
        estimate - critical * standard_error,
        estimate + critical * standard_error,
        critical,
    )


def bootstrap_setting(
    setting: rav.Setting,
    *,
    point_inner_draws: int,
    outer_bootstraps: int,
    inner_draws: int,
) -> dict[str, object]:
    started = time.time()
    observed_q = observed_trace_probability(setting)
    auc_point = exact_auc_contrasts(setting.labels, setting.risk, observed_q)
    capture_point, capture_point_mcse = point_capture_estimate(
        setting,
        observed_q,
        point_inner_draws,
        stable_seed(POINT_SEED, setting.name),
    )

    auc_keys = ("trace_minus_random", *METHODS)
    auc_bootstrap = {
        key: np.full(outer_bootstraps, np.nan, dtype=np.float64) for key in auc_keys
    }
    capture_bootstrap = {
        checkpoint: {
            contrast: np.full(
                (outer_bootstraps, len(BUDGETS)), np.nan, dtype=np.float64
            )
            for contrast in CONTRASTS
        }
        for checkpoint in STABILITY_CHECKPOINTS
        if checkpoint <= inner_draws
    }
    inner_mcse = {
        contrast: np.full(
            (outer_bootstraps, len(BUDGETS)), np.nan, dtype=np.float64
        )
        for contrast in CONTRASTS
    }

    rng = np.random.default_rng(stable_seed(BOOTSTRAP_SEED, setting.name))
    report_every = max(1, outer_bootstraps // 10)
    for replicate in range(outer_bootstraps):
        indices = rng.integers(
            0, setting.n_cases, size=setting.n_cases, dtype=np.int64
        )
        reader_weights = rng.exponential(1.0, size=setting.n_readers)
        weighted_q = observed_trace_probability(setting, reader_weights)[indices]
        labels = setting.labels[indices]
        risk = setting.risk[indices]
        if int(labels.sum()) == 0 or int(labels.sum()) == len(labels):
            continue
        auc_values = exact_auc_contrasts(labels, risk, weighted_q)
        for key in auc_keys:
            auc_bootstrap[key][replicate] = auc_values[key]
        nested = nested_capture_draws(labels, risk, weighted_q, inner_draws, rng)
        for contrast in CONTRASTS:
            values = nested[contrast]
            for checkpoint in capture_bootstrap:
                capture_bootstrap[checkpoint][contrast][replicate] = np.nanmean(
                    values[:checkpoint],
                    axis=0,
                )
            inner_mcse[contrast][replicate] = np.nanstd(
                values,
                axis=0,
                ddof=1,
            ) / math.sqrt(inner_draws)
        if (replicate + 1) % report_every == 0 or replicate + 1 == outer_bootstraps:
            print(
                f"[{setting.name}] aligned bootstrap "
                f"{replicate + 1:,}/{outer_bootstraps:,}",
                flush=True,
            )

    result_rows: list[dict[str, object]] = []
    for key in auc_keys:
        values = auc_bootstrap[key]
        valid = np.isfinite(values)
        low, high = np.quantile(values[valid], [0.025, 0.975])
        method = (
            "trace_only"
            if key == "trace_minus_random"
            else key
        )
        contrast = (
            key
            if key == "trace_minus_random"
            else f"{key}_minus_risk"
        )
        result_rows.append(
            {
                "setting": setting.name,
                "method": method,
                "contrast": contrast,
                "metric": "auroc",
                "budget_fraction": np.nan,
                "estimate": float(auc_point[key]),
                "ci_low_pointwise": float(low),
                "ci_high_pointwise": float(high),
                "ci_low_simultaneous": np.nan,
                "ci_high_simultaneous": np.nan,
                "simultaneous_critical_value": np.nan,
                "bootstrap_valid_fraction": float(valid.mean()),
                "point_inner_mcse": 0.0,
                "bootstrap_inner_mcse_median": 0.0,
                "bootstrap_inner_mcse_p95": 0.0,
                "bootstrap_inner_mcse_max": 0.0,
            }
        )

    final_checkpoint = max(capture_bootstrap)
    for contrast in CONTRASTS:
        estimate = capture_point[contrast]
        values = capture_bootstrap[final_checkpoint][contrast]
        simultaneous_low, simultaneous_high, critical = simultaneous_band(
            estimate,
            values,
        )
        mcse_values = inner_mcse[contrast]
        for index, metric in enumerate(CAPTURE_METRICS):
            valid = np.isfinite(values[:, index])
            low, high = np.quantile(values[valid, index], [0.025, 0.975])
            valid_mcse = mcse_values[np.isfinite(mcse_values[:, index]), index]
            result_rows.append(
                {
                    "setting": setting.name,
                    "method": (
                        "trace_only"
                        if contrast == "trace_minus_random"
                        else "formal_fixed_additive"
                    ),
                    "contrast": contrast,
                    "metric": metric,
                    "budget_fraction": float(BUDGETS[index]),
                    "estimate": float(estimate[index]),
                    "ci_low_pointwise": float(low),
                    "ci_high_pointwise": float(high),
                    "ci_low_simultaneous": float(simultaneous_low[index]),
                    "ci_high_simultaneous": float(simultaneous_high[index]),
                    "simultaneous_critical_value": critical,
                    "bootstrap_valid_fraction": float(valid.mean()),
                    "point_inner_mcse": float(capture_point_mcse[contrast][index]),
                    "bootstrap_inner_mcse_median": float(
                        np.quantile(valid_mcse, 0.50)
                    ),
                    "bootstrap_inner_mcse_p95": float(
                        np.quantile(valid_mcse, 0.95)
                    ),
                    "bootstrap_inner_mcse_max": float(np.max(valid_mcse)),
                }
            )

    stability_rows: list[dict[str, object]] = []
    final_values = capture_bootstrap[final_checkpoint]
    for checkpoint, contrast_map in capture_bootstrap.items():
        for contrast in CONTRASTS:
            pointwise_low = np.nanquantile(
                contrast_map[contrast], 0.025, axis=0
            )
            pointwise_high = np.nanquantile(
                contrast_map[contrast], 0.975, axis=0
            )
            sim_low, sim_high, critical = simultaneous_band(
                capture_point[contrast],
                contrast_map[contrast],
            )
            final_pointwise_low = np.nanquantile(
                final_values[contrast], 0.025, axis=0
            )
            final_pointwise_high = np.nanquantile(
                final_values[contrast], 0.975, axis=0
            )
            final_sim_low, final_sim_high, _ = simultaneous_band(
                capture_point[contrast],
                final_values[contrast],
            )
            for index, metric in enumerate(CAPTURE_METRICS):
                stability_rows.append(
                    {
                        "setting": setting.name,
                        "contrast": contrast,
                        "metric": metric,
                        "inner_draws": checkpoint,
                        "ci_low_pointwise": float(pointwise_low[index]),
                        "ci_high_pointwise": float(pointwise_high[index]),
                        "ci_low_simultaneous": float(sim_low[index]),
                        "ci_high_simultaneous": float(sim_high[index]),
                        "simultaneous_critical_value": critical,
                        "pointwise_endpoint_change_vs_final": float(
                            max(
                                abs(pointwise_low[index] - final_pointwise_low[index]),
                                abs(pointwise_high[index] - final_pointwise_high[index]),
                            )
                        ),
                        "simultaneous_endpoint_change_vs_final": float(
                            max(
                                abs(sim_low[index] - final_sim_low[index]),
                                abs(sim_high[index] - final_sim_high[index]),
                            )
                        ),
                    }
                )

    return {
        "setting": setting.name,
        "results": result_rows,
        "stability": stability_rows,
        "auc_bootstrap": auc_bootstrap,
        "capture_bootstrap": capture_bootstrap[final_checkpoint],
        "elapsed_seconds": time.time() - started,
        "n_cases": setting.n_cases,
        "n_errors": int(setting.labels.sum()),
        "n_readers": setting.n_readers,
        "risk_levels": int(np.unique(setting.risk).size),
    }


def evidence_tier(setting: str) -> str:
    if setting not in PRIMARY_PATHS:
        raise ValueError(f"unknown retrospective setting: {setting}")
    return "PRIMARY_RETROSPECTIVE"


def write_summary(
    output: Path,
    results: pd.DataFrame,
    setting_summary: pd.DataFrame,
    stability: pd.DataFrame,
    *,
    smoke: bool,
) -> None:
    lines = [
        "# Estimand-aligned reader-aware inference",
        "",
        f"Scale: `{'SMOKE_ONLY' if smoke else 'FORMAL_20000_10000x64'}`",
        "",
        "AUROC is the exact observed-roster expectation conditional on each original or "
        "bootstrap sample. Capture uses nested reader realizations; the reported simultaneous "
        "band covers the five prespecified budgets within each contrast.",
        "",
        "| setting | tier | L1 dAUROC [pointwise 95% CI] | "
        "L2 dAUROC [pointwise 95% CI] | "
        "L2 dCapture20 [pointwise 95% CI] | "
        "L2 dCapture20 [simultaneous 95% band] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    indexed = results.set_index(["setting", "contrast", "metric"])
    for row in setting_summary.itertuples(index=False):
        l1 = indexed.loc[(row.setting, "trace_minus_random", "auroc")]
        l2 = indexed.loc[
            (row.setting, "formal_fixed_additive_minus_risk", "auroc")
        ]
        capture = indexed.loc[
            (row.setting, "fixed_additive_minus_risk", "capture_20")
        ]
        lines.append(
            f"| {row.setting} | {row.evidence_tier} | "
            f"{l1.estimate:+.4f} [{l1.ci_low_pointwise:+.4f},"
            f"{l1.ci_high_pointwise:+.4f}] | "
            f"{l2.estimate:+.4f} [{l2.ci_low_pointwise:+.4f},"
            f"{l2.ci_high_pointwise:+.4f}] | "
            f"{100*capture.estimate:+.2f} [{100*capture.ci_low_pointwise:+.2f},"
            f"{100*capture.ci_high_pointwise:+.2f}] pp | "
            f"[{100*capture.ci_low_simultaneous:+.2f},"
            f"{100*capture.ci_high_simultaneous:+.2f}] pp |"
        )
    max_mcse = float(
        results.loc[
            results.metric.str.startswith("capture_"),
            "bootstrap_inner_mcse_p95",
        ].max()
    )
    final_inner_draws = int(stability.inner_draws.max())
    penultimate_inner_draws = int(
        stability.loc[
            stability.inner_draws < final_inner_draws,
            "inner_draws",
        ].max()
    )
    max_stability = float(
        stability.loc[
            stability.inner_draws < final_inner_draws,
            "simultaneous_endpoint_change_vs_final",
        ].max()
    )
    penultimate_stability = float(
        stability.loc[
            stability.inner_draws == penultimate_inner_draws,
            "simultaneous_endpoint_change_vs_final",
        ].max()
    )
    lines.extend(
        [
            "",
            f"- Maximum across-cell 95th-percentile inner MCSE: "
            f"{100*max_mcse:.3f} percentage points.",
            f"- Maximum simultaneous-band endpoint change before {final_inner_draws} "
            f"inner draws: "
            f"{100*max_stability:.3f} percentage points.",
            f"- Maximum endpoint change from {penultimate_inner_draws} to "
            f"{final_inner_draws} inner draws: "
            f"{100*penultimate_stability:.3f} percentage points.",
        ]
    )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    point_inner_draws = 512 if args.smoke else POINT_INNER_DRAWS
    outer_bootstraps = 100 if args.smoke else OUTER_BOOTSTRAPS
    inner_draws = 16 if args.smoke else BOOTSTRAP_INNER_DRAWS
    checkpoints = [value for value in STABILITY_CHECKPOINTS if value <= inner_draws]
    if not checkpoints:
        raise RuntimeError("inner draws do not reach any stability checkpoint")

    setting_paths = dict(PRIMARY_PATHS)
    settings: list[rav.Setting] = []
    for name, path in setting_paths.items():
        settings.append(rav.load_setting(root, name, path))

    outputs: list[dict[str, object]] = []
    jobs = max(1, min(args.jobs, len(settings)))
    if jobs == 1:
        for setting in settings:
            outputs.append(
                bootstrap_setting(
                    setting,
                    point_inner_draws=point_inner_draws,
                    outer_bootstraps=outer_bootstraps,
                    inner_draws=inner_draws,
                )
            )
    else:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as executor:
                futures = {
                    executor.submit(
                        bootstrap_setting,
                        setting,
                        point_inner_draws=point_inner_draws,
                        outer_bootstraps=outer_bootstraps,
                        inner_draws=inner_draws,
                    ): setting.name
                    for setting in settings
                }
                for future in as_completed(futures):
                    outputs.append(future.result())
        except PermissionError:
            print(
                "Process pools are unavailable in this runtime; "
                "falling back to deterministic threaded execution.",
                flush=True,
            )
            outputs.clear()
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                futures = {
                    executor.submit(
                        bootstrap_setting,
                        setting,
                        point_inner_draws=point_inner_draws,
                        outer_bootstraps=outer_bootstraps,
                        inner_draws=inner_draws,
                    ): setting.name
                    for setting in settings
                }
                for future in as_completed(futures):
                    outputs.append(future.result())

    order = {setting.name: index for index, setting in enumerate(settings)}
    outputs.sort(key=lambda value: order[str(value["setting"])])
    result_rows = [
        row
        for output_value in outputs
        for row in output_value["results"]  # type: ignore[index]
    ]
    results = pd.DataFrame(result_rows)
    results.insert(
        1,
        "evidence_tier",
        results.setting.map(evidence_tier),
    )
    results.to_csv(output / "RESULTS.csv", index=False)

    stability = pd.DataFrame(
        [
            row
            for output_value in outputs
            for row in output_value["stability"]  # type: ignore[index]
        ]
    )
    stability.to_csv(output / "NESTED_STABILITY.csv", index=False)

    setting_summary = pd.DataFrame(
        [
            {
                "setting": value["setting"],
                "evidence_tier": evidence_tier(str(value["setting"])),
                "n_cases": value["n_cases"],
                "n_errors": value["n_errors"],
                "n_readers": value["n_readers"],
                "risk_levels": value["risk_levels"],
                "elapsed_seconds": value["elapsed_seconds"],
            }
            for value in outputs
        ]
    )
    setting_summary.to_csv(output / "SETTING_SUMMARY.csv", index=False)

    arrays: dict[str, np.ndarray] = {}
    for value in outputs:
        setting = str(value["setting"])
        for key, array in value["auc_bootstrap"].items():  # type: ignore[union-attr]
            arrays[f"{setting}__auc__{key}"] = array
        for key, array in value["capture_bootstrap"].items():  # type: ignore[union-attr]
            arrays[f"{setting}__capture__{key}"] = array
    np.savez_compressed(output / "BOOTSTRAP_VALUES.npz", **arrays)

    metadata = {
        "analysis": "estimand_aligned_reader_inference",
        "smoke": bool(args.smoke),
        "point_inner_draws": point_inner_draws,
        "outer_bootstraps": outer_bootstraps,
        "bootstrap_inner_draws": inner_draws,
        "stability_checkpoints": checkpoints,
        "point_seed": POINT_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "settings": list(setting_paths),
        "auroc_estimator": "exact_observed_roster_two_state_mixture",
        "capture_estimator": "nested_reader_realization_mean",
        "simultaneous_band": "empirical_max_abs_t_across_five_capture_budgets",
    }
    (output / "RUN_METADATA.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_summary(
        output,
        results,
        setting_summary,
        stability,
        smoke=args.smoke,
    )
    print(f"Wrote retrospective L1/L2 outputs to {output}", flush=True)


if __name__ == "__main__":
    main()
