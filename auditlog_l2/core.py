"""Core tie-aware audit-queue metrics, dataset loaders, and reader sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


BUDGETS = np.asarray([0.05, 0.10, 0.20, 0.30, 0.40], dtype=np.float64)
METRICS = ("auroc", "capture_05", "capture_10", "capture_20", "capture_30", "capture_40")
MIN_VALID_BOOTSTRAP_FRACTION = 0.95

SETTING_PATHS = {
    "reverberi_expert": "data/retrospective/reverberi_expert",
    "reverberi_non_expert": "data/retrospective/reverberi_non_expert",
    "fogliato": "data/retrospective/fogliato",
    "collab_cxr_airspace_opacity": "data/retrospective/collab_cxr_airspace_opacity",
    "collab_cxr_cardiomediastinal_abnormality": "data/retrospective/collab_cxr_cardiomediastinal_abnormality",
}


@dataclass(frozen=True)
class Setting:
    """Canonical retrospective setting with observed case-reader incidence."""

    name: str
    labels: np.ndarray
    risk: np.ndarray
    reader_matrix: np.ndarray
    trace_matrix: np.ndarray
    roster: np.ndarray
    reader_names: tuple[str, ...]
    case_ids: tuple[str, ...]

    @property
    def n_cases(self) -> int:
        return int(len(self.labels))

    @property
    def n_readers(self) -> int:
        return int(len(self.reader_names))


def load_setting(root: Path, name: str, relative_path: str) -> Setting:
    """Load a canonical setting directory containing cases.csv and traces.csv."""
    directory = root / relative_path
    cases = pd.read_csv(directory / "cases.csv", dtype={"case_id": "string"})
    traces = pd.read_csv(
        directory / "traces.csv",
        dtype={"case_id": "string", "reader_id": "string"},
    )
    case_ids = tuple(cases["case_id"].astype(str).tolist())
    case_index = {case_id: index for index, case_id in enumerate(case_ids)}
    reader_names = tuple(sorted(traces["reader_id"].astype(str).unique().tolist()))
    reader_index = {reader: index for index, reader in enumerate(reader_names)}
    grouped = {
        str(case_id): frame.sort_values("reader_id", kind="mergesort")
        for case_id, frame in traces.groupby("case_id", sort=False)
    }
    roster = np.asarray([len(grouped[case_id]) for case_id in case_ids], dtype=np.int32)
    width = int(roster.max())
    reader_matrix = np.full((len(cases), width), -1, dtype=np.int32)
    trace_matrix = np.full((len(cases), width), -1, dtype=np.int8)
    for case_id, frame in grouped.items():
        row = case_index[case_id]
        count = len(frame)
        reader_matrix[row, :count] = [reader_index[str(value)] for value in frame.reader_id]
        trace_matrix[row, :count] = frame.trace_flag.to_numpy(dtype=np.int8)
    if np.any(reader_matrix[np.arange(len(cases)), roster - 1] < 0):
        raise RuntimeError(f"invalid reader incidence for {name}")
    return Setting(
        name=name,
        labels=cases.ai_error.to_numpy(dtype=np.int8),
        risk=cases.ai_risk.to_numpy(dtype=np.float64),
        reader_matrix=reader_matrix,
        trace_matrix=trace_matrix,
        roster=roster,
        reader_names=reader_names,
        case_ids=case_ids,
    )


def metric_vector(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Compute tie-aware AUROC and fractional-tie Capture across prespecified budgets."""
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives == 0 or negatives == 0:
        return np.full(1 + len(BUDGETS), np.nan, dtype=np.float64)

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_y = y[order].astype(np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0.0) + 1]
    counts = np.diff(np.r_[starts, len(y)]).astype(np.float64)
    positive_by_level = np.add.reduceat(sorted_y, starts)
    negative_by_level = counts - positive_by_level
    negative_below = np.cumsum(negative_by_level) - negative_by_level
    auc = float(
        np.sum(positive_by_level * (negative_below + 0.5 * negative_by_level))
        / (positives * negatives)
    )

    counts_desc = counts[::-1]
    positives_desc = positive_by_level[::-1]
    cumulative_counts = np.cumsum(counts_desc)
    cumulative_positives = np.cumsum(positives_desc)
    captures: list[float] = []
    for budget in BUDGETS:
        capacity = float(budget * len(y))
        group = int(np.searchsorted(cumulative_counts, capacity, side="left"))
        group = min(group, len(counts_desc) - 1)
        count_before = float(cumulative_counts[group - 1]) if group > 0 else 0.0
        positive_before = float(cumulative_positives[group - 1]) if group > 0 else 0.0
        fraction = (capacity - count_before) / float(counts_desc[group])
        captured = positive_before + fraction * float(positives_desc[group])
        captures.append(captured / positives)
    return np.asarray([auc, *captures], dtype=np.float64)


def sample_uniform_trace(
    setting: Setting,
    indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one observed decision maker uniformly per case."""
    roster = setting.roster[indices]
    positions = np.floor(rng.random(len(indices)) * roster).astype(np.int32)
    values = setting.trace_matrix[indices, positions]
    if np.any(values < 0):
        raise RuntimeError("uniform draw reached padding")
    return values.astype(np.float64)


def sample_weighted_trace(
    setting: Setting,
    indices: np.ndarray,
    reader_weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one observed decision maker per case proportional to reader weights."""
    readers = setting.reader_matrix[indices]
    valid = readers >= 0
    safe_readers = np.maximum(readers, 0)
    weights = reader_weights[safe_readers]
    weights = np.where(valid, weights, 0.0)
    cumulative = np.cumsum(weights, axis=1)
    totals = cumulative[:, -1]
    if np.any(totals <= 0.0):
        raise RuntimeError("reader multipliers lost all case support")
    targets = rng.random(len(indices)) * totals
    positions = np.sum(cumulative < targets[:, None], axis=1)
    positions = np.minimum(positions, setting.trace_matrix.shape[1] - 1)
    values = setting.trace_matrix[indices, positions]
    if np.any(values < 0):
        raise RuntimeError("weighted draw reached padding")
    return values.astype(np.float64)


def simultaneous_band(
    estimate: np.ndarray,
    bootstrap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Empirical max-|t| 95% simultaneous confidence band across audit budgets."""
    valid = np.all(np.isfinite(bootstrap), axis=1)
    values = bootstrap[valid]
    if len(values) == 0:
        missing = np.full(len(estimate), np.nan, dtype=np.float64)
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


def composite_gate(
    estimate: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    valid_fraction: np.ndarray,
) -> tuple[str, int, str]:
    """Evaluate the paper's positive-evidence decision rule."""
    del estimate, high
    if np.any(valid_fraction < MIN_VALID_BOOTSTRAP_FRACTION):
        return (
            "NOT_EVALUABLE",
            0,
            "fewer than 95% valid bootstrap replicates",
        )
    positive_capture_gates = int(np.sum(low[1:] > 0.0))
    passed = bool(low[0] > 0.0 and positive_capture_gates >= 3)
    return (
        "PASS" if passed else "FAIL",
        positive_capture_gates,
        (
            f"dAUROC interval lower={low[0]:.6f}; "
            f"positive capture gates={positive_capture_gates}/5"
        ),
    )
