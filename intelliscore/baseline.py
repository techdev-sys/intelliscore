"""Mode A - deterministic, fully transparent baseline scorer.

Explanation reference: a neutral applicant whose every subscore is 50 with
perfect data quality scores 300 + 5.5 * 50 = 575. Every sub-feature's
contribution in score points is

    5.5 * quality_multiplier * pillar_weight * feature_weight * (subscore - 50)

and the data-quality adjustment is 5.5 * 50 * (quality_multiplier - 1).
These terms sum exactly to (unrounded score - 575), so positive and negative
factors reconcile to the score's difference from the reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config as C
from .explain import factor_reason
from .features import FeatureRecord
from .normalise import ReferenceProfile, clamp

POINTS_PER_UNIT = C.SCORE_SPAN / 100.0  # 5.5
REFERENCE_SCORE = C.SCORE_MIN + POINTS_PER_UNIT * C.NEUTRAL_SUBSCORE  # 575


@dataclass
class BaselineResult:
    pillars: dict[str, float | None]
    effective_pillar_weights: dict[str, float]
    weighted_pillar_score: float
    quality_multiplier: float
    adjusted_score_0_100: float
    repayment_score: int
    unrounded_score: float
    reference_score: float
    quality_adjustment_points: float
    factors: list[dict[str, Any]] = field(default_factory=list)
    subscores: dict[str, float] = field(default_factory=dict)
    imputed: list[str] = field(default_factory=list)

    @property
    def hunhu_available(self) -> bool:
        return self.pillars.get("hunhu") is not None


def quality_multiplier(source_completeness: float, conflict_rate: float) -> float:
    qm = C.QM_BASE + C.QM_COMPLETENESS_WEIGHT * (source_completeness / 100.0)
    qm -= min(C.QM_MAX_CONFLICT_PENALTY, conflict_rate / 100.0)
    return clamp(qm, C.QM_MIN, C.QM_MAX)


def _quality_status(record: FeatureRecord, source: str, imputed: bool) -> str:
    if imputed:
        return "imputed"
    meta = record.sources.get(source)
    if meta is None:
        return "derived"
    return "stale" if meta.stale else "verified"


def score_baseline(record: FeatureRecord, profile: ReferenceProfile) -> BaselineResult:
    values = record.values
    hunhu_available = all(values[f] is not None for f in C.HUNHU_FEATURES)

    subscores: dict[str, float] = {}
    imputed: list[str] = []
    raw_used: dict[str, float | None] = {}
    for spec in C.SUBSCORES:
        if spec.pillar == "hunhu" and not hunhu_available:
            continue  # pillar excluded and renormalised, never treated as zero
        x = values[spec.feature]
        if x is None:
            raw_used[spec.feature], subscores[spec.feature] = profile.impute(spec.feature)
            imputed.append(spec.feature)
        else:
            raw_used[spec.feature] = x
            subscores[spec.feature] = profile.subscore(spec.feature, x)

    pillars: dict[str, float | None] = {}
    for pillar in C.PILLARS:
        specs = [s for s in C.SUBSCORES if s.pillar == pillar]
        if pillar == "hunhu" and not hunhu_available:
            pillars[pillar] = None
            continue
        pillars[pillar] = sum(s.weight * subscores[s.feature] for s in specs)

    available = {p: w for p, w in C.PILLAR_WEIGHTS.items() if pillars[p] is not None}
    total_w = sum(available.values())
    eff_w = {p: w / total_w for p, w in available.items()}
    weighted = sum(eff_w[p] * pillars[p] for p in eff_w)  # type: ignore[operator]

    qm = quality_multiplier(values["source_completeness"] or 0.0, values["conflict_rate"] or 0.0)
    adjusted = clamp(weighted * qm, 0.0, 100.0)
    unrounded = C.SCORE_MIN + POINTS_PER_UNIT * adjusted
    score = int(clamp(round(unrounded), C.SCORE_MIN, C.SCORE_MAX))

    factors: list[dict[str, Any]] = []
    for spec in C.SUBSCORES:
        if spec.feature not in subscores:
            continue
        fs = C.FEATURE_BY_NAME[spec.feature]
        s = subscores[spec.feature]
        points = POINTS_PER_UNIT * qm * eff_w[spec.pillar] * spec.weight * (s - C.NEUTRAL_SUBSCORE)
        is_imputed = spec.feature in imputed
        factors.append(
            {
                "feature": spec.feature,
                "pillar": spec.pillar,
                "raw_value": None if is_imputed else _round(values[spec.feature]),
                "imputed_value": _round(raw_used[spec.feature]) if is_imputed else None,
                "normalised_value": round(s, 2),
                "contribution_points": round(points, 3),
                "source": fs.source,
                "observation_window": fs.window,
                "source_timestamp": _source_ts(record, fs.source),
                "quality_status": _quality_status(record, fs.source, is_imputed),
                "reason": factor_reason(spec.feature, values[spec.feature], points, imputed=is_imputed),
            }
        )

    quality_points = POINTS_PER_UNIT * C.NEUTRAL_SUBSCORE * (qm - 1.0)
    factors.append(
        {
            "feature": "data_quality_adjustment",
            "pillar": "data_quality",
            "raw_value": {
                "source_completeness": _round(values["source_completeness"]),
                "conflict_rate": _round(values["conflict_rate"]),
            },
            "normalised_value": round(qm, 4),
            "contribution_points": round(quality_points, 3),
            "source": "quality",
            "observation_window": "at application",
            "source_timestamp": record.application_timestamp,
            "quality_status": "derived",
            "reason": (
                f"Quality multiplier {qm:.3f} from {values['source_completeness']:.0f}% source completeness "
                f"and {values['conflict_rate']:.0f}% conflict rate"
                + (" - no deduction" if qm >= 1.0 else f" ({quality_points:+.1f} pts)")
            ),
        }
    )

    return BaselineResult(
        pillars={p: (round(v, 2) if v is not None else None) for p, v in pillars.items()},
        effective_pillar_weights={p: round(w, 4) for p, w in eff_w.items()},
        weighted_pillar_score=weighted,
        quality_multiplier=qm,
        adjusted_score_0_100=adjusted,
        repayment_score=score,
        unrounded_score=unrounded,
        reference_score=REFERENCE_SCORE,
        quality_adjustment_points=quality_points,
        factors=factors,
        subscores=subscores,
        imputed=imputed,
    )


def _round(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def _source_ts(record: FeatureRecord, source: str) -> str | None:
    meta = record.sources.get(source)
    if meta is not None:
        return meta.source_timestamp
    return record.application_timestamp
