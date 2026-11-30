"""Population drift monitoring: PSI and KS against the training reference.

The reference (bin edges, bin shares, quantiles, missing rate per column) is
fitted on the TRAINING split and saved as ``drift_reference.json``. Any later
batch of applications - a validation window or live traffic - is compared with
it column by column:

* PSI (population stability index) on the reference deciles:
  < 0.10 stable, 0.10-0.25 monitor, > 0.25 investigate.
* KS: the largest gap between the reference and current cumulative
  distributions (two-sample Kolmogorov-Smirnov statistic, from stored quantiles).
* Missing-rate change: a source outage shows up here before it shows in scores.

A high PSI says applicants no longer look like the people the model learned
from. It is a warning to re-validate before defaults rise, not proof of decay.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# Economy-wide inputs: one value per month for everyone, so any change of date
# moves the whole distribution. Reported as context, never as population drift.
CONTEXT_COLUMNS = ("macro_stress_index",)
PSI_MONITOR = 0.10
KS_CONTEXT_SHIFT = 0.10
PSI_INVESTIGATE = 0.25
N_BINS = 10
N_QUANTILES = 101


def _clean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


def fit_drift_reference(columns: dict[str, np.ndarray], version: str) -> dict[str, Any]:
    ref: dict[str, Any] = {"version": version, "columns": {}}
    for name, raw in columns.items():
        raw = np.asarray(raw, dtype=float)
        x = _clean(raw)
        if x.size == 0:
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))[1:-1]  # outer bins are open-ended
        # Move each edge to midway between distinct observed values. A discrete
        # feature (e.g. 83.333...) otherwise sits exactly on an edge, and the
        # 4-decimal rounding in engine output would push it into the wrong bin.
        xs = np.unique(x)
        idx = np.searchsorted(xs, edges, side="left")
        lower = np.where(idx > 0, xs[np.maximum(idx - 1, 0)], edges)
        inner = ((edges + lower) / 2.0).tolist()
        shares = np.histogram(x, [-np.inf, *inner, np.inf])[0] / x.size
        ref["columns"][name] = {
            "inner_edges": inner,
            "shares": shares.tolist(),
            "quantiles": np.quantile(x, np.linspace(0, 1, N_QUANTILES)).tolist(),
            "missing_rate": float(np.isnan(raw).mean()),
            "n": int(x.size),
        }
    return ref


def psi_from_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_from_quantiles(ref_quantiles: np.ndarray, current: np.ndarray) -> float:
    """sup |F_ref - F_cur|, F_ref interpolated from the stored quantiles."""
    q = np.asarray(ref_quantiles)
    probs = np.linspace(0, 1, len(q))
    cur = np.sort(current)
    grid = np.unique(np.concatenate([q, cur]))
    # Step CDF for the reference: share of the reference at or below each point.
    f_ref = np.interp(grid, q, probs, left=0.0, right=1.0)
    f_cur = np.searchsorted(cur, grid, side="right") / cur.size
    return float(np.max(np.abs(f_ref - f_cur)))


def status_of(psi: float, column: str = "") -> str:
    if column in CONTEXT_COLUMNS:
        return "context"
    if psi > PSI_INVESTIGATE:
        return "investigate"
    if psi >= PSI_MONITOR:
        return "monitor"
    return "stable"


def drift_report(reference: dict[str, Any], columns: dict[str, np.ndarray]) -> dict[str, Any]:
    rows = []
    for name, spec in reference["columns"].items():
        if name not in columns:
            continue
        raw = np.asarray(columns[name], dtype=float)
        x = _clean(raw)
        miss = float(np.isnan(raw).mean()) if raw.size else 1.0
        if x.size == 0:
            rows.append({"column": name, "n": 0, "psi": None, "ks": None, "missing_rate_ref": spec["missing_rate"],
                         "missing_rate_now": miss, "status": "investigate"})
            continue
        shares = np.histogram(x, [-np.inf, *spec["inner_edges"], np.inf])[0] / x.size
        psi = psi_from_shares(np.array(spec["shares"]), shares)
        rows.append(
            {
                "column": name,
                "n": int(x.size),
                "psi": round(psi, 4),
                "ks": round(ks_from_quantiles(np.array(spec["quantiles"]), x), 4),
                "missing_rate_ref": round(spec["missing_rate"], 4),
                "missing_rate_now": round(miss, 4),
                "status": status_of(psi, name),
            }
        )
    rows.sort(key=lambda r: -1 if r["psi"] is None else -r["psi"])
    return {
        "reference_version": reference["version"],
        "thresholds": {"psi_monitor": PSI_MONITOR, "psi_investigate": PSI_INVESTIGATE},
        "alerts": [r["column"] for r in rows if r["status"] == "investigate"],
        "watch": [r["column"] for r in rows if r["status"] == "monitor"],
        # Few distinct values can collapse PSI bins, so KS backs it up here.
        "context_shift": [r["column"] for r in rows if r["status"] == "context" and r["psi"] is not None
                          and (r["psi"] >= PSI_MONITOR or r["ks"] >= KS_CONTEXT_SHIFT)],
        "columns": rows,
    }


def save_reference(ref: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(ref))


def load_reference(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def assessment_columns(assessments: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Monitoring columns (features, score, PD) from a batch of engine outputs."""
    from . import config as C

    scored = [a for a in assessments if a.get("features")]
    cols: dict[str, np.ndarray] = {}
    for n in C.FEATURE_NAMES:
        cols[n] = np.array([np.nan if a["features"].get(n) is None else a["features"][n] for a in scored], dtype=float)
    # Scores are monitored per mode ("repayment_score@A"), matching the reference.
    for mode in sorted({a["score_mode"] for a in scored}):
        sub = [a for a in scored if a["score_mode"] == mode]
        for key in ("repayment_score", "probability_of_default"):
            cols[f"{key}@{mode}"] = np.array([np.nan if a[key] is None else a[key] for a in sub], dtype=float)
    return cols
