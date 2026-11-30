"""Validation metrics required by the spec's governance section."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from . import config as C

SCORE_BANDS = [(lo, hi) for _, lo, hi in reversed(C.score_bands())]  # PD-defined, shared by both modes


def ranking_metrics(y_repaid: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """ROC-AUC on the repay class, PR-AUC on the (minority) default class."""
    y_default = 1 - y_repaid
    return {
        "roc_auc": float(roc_auc_score(y_repaid, score)),
        "pr_auc_default": float(average_precision_score(y_default, -score)),
        "default_base_rate": float(y_default.mean()),
        "gini": float(2 * roc_auc_score(y_repaid, score) - 1),
        "ks": ks_statistic(y_repaid, score),
    }


def ks_statistic(y_repaid: np.ndarray, score: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation of repayers vs defaulters (max TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y_repaid, score)
    return float(np.max(tpr - fpr))


def kendalls_w(scores: np.ndarray) -> float:
    """Kendall's coefficient of concordance for m raters (rows) ranking n items (columns).

    1 = every rater ranks the items identically, 0 = no agreement. Ties get average ranks
    (no tie correction, which is conservative).
    """
    m, n = scores.shape
    if n < 2 or m < 2:
        return 1.0
    ranks = np.vstack([rankdata(r) for r in scores])
    total = ranks.sum(axis=0)
    s = float(((total - total.mean()) ** 2).sum())
    return 12.0 * s / (m**2 * (n**3 - n))


def explanation_stability(contribs_by_seed: list[np.ndarray], feature_names: list[str], top_k: int = 4) -> dict[str, Any]:
    """Do models trained with different seeds explain the same applicant the same way?

    contribs_by_seed: one (rows x features) SHAP matrix per seed, same rows.
    * per-applicant Kendall's W over the signed contributions (rank of every feature)
    * global Kendall's W over mean |SHAP| (feature importance ranking)
    * top-k adverse agreement: share of an applicant's k most negative features
      that every seed agrees on - what drives the reason codes they receive
    """
    stack = np.stack(contribs_by_seed)  # seeds x rows x features
    per_row = np.array([kendalls_w(stack[:, i, :]) for i in range(stack.shape[1])])
    glob = kendalls_w(np.abs(stack).mean(axis=1))
    agree = []
    for i in range(stack.shape[1]):
        sets = [set(np.argsort(stack[s, i, :])[:top_k]) for s in range(stack.shape[0])]
        agree.append(len(set.intersection(*sets)) / top_k)
    return {
        "n_seeds": int(stack.shape[0]),
        "n_applicants": int(stack.shape[1]),
        "per_applicant_w_mean": round(float(per_row.mean()), 4),
        "per_applicant_w_p10": round(float(np.quantile(per_row, 0.10)), 4),
        "share_applicants_w_ge_threshold": round(float((per_row >= EXPLANATION_W_MIN).mean()), 4),
        "global_importance_w": round(float(glob), 4),
        f"top{top_k}_adverse_agreement_mean": round(float(np.mean(agree)), 4),
        "threshold": EXPLANATION_W_MIN,
    }


EXPLANATION_W_MIN = 0.85


def calibration_metrics(y_repaid: np.ndarray, p_repay: np.ndarray, bins: int = 10) -> dict[str, Any]:
    brier = float(brier_score_loss(y_repaid, p_repay))
    edges = np.quantile(p_repay, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p_repay, side="right") - 1, 0, bins - 1)
    curve, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        pred, obs = float(p_repay[m].mean()), float(y_repaid[m].mean())
        ece += m.mean() * abs(pred - obs)
        curve.append({"bin": b, "n": int(m.sum()), "mean_predicted_repay": round(pred, 4), "observed_repay": round(obs, 4)})
    return {"brier": brier, "ece": float(ece), "curve": curve}


def by_score_band(y_repaid: np.ndarray, score: np.ndarray, p_repay: np.ndarray | None) -> list[dict[str, Any]]:
    rows = []
    for lo, hi in SCORE_BANDS:
        m = (score >= lo) & (score <= hi)
        row: dict[str, Any] = {"band": f"{lo}-{hi}", "n": int(m.sum())}
        if m.any():
            row["observed_default_rate"] = round(float(1 - y_repaid[m].mean()), 4)
            if p_repay is not None:
                row["mean_predicted_default"] = round(float(1 - p_repay[m].mean()), 4)
        rows.append(row)
    return rows


def threshold_metrics(y_repaid: np.ndarray, p_repay: np.ndarray) -> dict[str, Any]:
    """Outcomes at the PD cut-offs (before the non-score policy gates)."""
    y_default = 1 - y_repaid
    pd_ = 1 - p_repay
    auto = pd_ <= C.AUTO_APPROVAL_MAX_PD
    decline = pd_ > C.DECLINE_MIN_PD
    return {
        f"PD<={C.AUTO_APPROVAL_MAX_PD:.0%} (score>={C.min_score_for_pd(C.AUTO_APPROVAL_MAX_PD)})": {
            "share": round(float(auto.mean()), 4),
            "precision_repay": _safe_mean(y_repaid[auto]),
            "recall_repayers": round(float(auto[y_repaid == 1].mean()), 4),
            "default_rate": _safe_mean(y_default[auto]),
        },
        f"PD>{C.DECLINE_MIN_PD:.0%} decline (score<{C.min_score_for_pd(C.DECLINE_MIN_PD)})": {
            "share": round(float(decline.mean()), 4),
            "precision_default": _safe_mean(y_default[decline]),
            "recall_defaulters": round(float(decline[y_default == 1].mean()), 4) if y_default.any() else None,
        },
    }


def routing_outcomes(y_repaid: np.ndarray, routes: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for r in (C.ROUTE_AUTO, C.ROUTE_REVIEW, C.ROUTE_DECLINE):
        m = routes == r
        rows.append(
            {
                "routing": r,
                "n": int(m.sum()),
                "share": round(float(m.mean()), 4),
                "default_rate": _safe_mean(1 - y_repaid[m]),
                "share_of_all_defaults": round(float(m[y_repaid == 0].mean()), 4) if (y_repaid == 0).any() else None,
            }
        )
    return rows


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of a score distribution (expected = training)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def fairness_table(df: pd.DataFrame, group_col: str, score_col: str, route_col: str) -> list[dict[str, Any]]:
    """Audit-only group metrics. Groups are never decision features."""
    rows = []
    for g, sub in df.groupby(group_col):
        y = sub["y"].to_numpy()
        auto = (sub[route_col] == C.ROUTE_AUTO).to_numpy()
        rows.append(
            {
                group_col: g,
                "n": int(len(sub)),
                "observed_default_rate": round(float(1 - y.mean()), 4),
                "mean_score": round(float(sub[score_col].mean()), 1),
                "auto_approval_rate": round(float(auto.mean()), 4),
                "decline_rate": round(float((sub[route_col] == C.ROUTE_DECLINE).mean()), 4),
                "auto_rate_among_repayers": _safe_mean(auto[y == 1]),
                "default_rate_among_auto": _safe_mean(1 - y[auto]),
                "roc_auc": round(float(roc_auc_score(y, sub[score_col])), 4) if 0 < y.mean() < 1 else None,
            }
        )
    max_auto = max((r["auto_approval_rate"] for r in rows), default=0) or 1
    for r in rows:
        r["adverse_impact_ratio"] = round(r["auto_approval_rate"] / max_auto, 4)
    return rows


def _safe_mean(x: np.ndarray) -> float | None:
    return round(float(np.mean(x)), 4) if len(x) else None
