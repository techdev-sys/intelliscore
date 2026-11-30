"""Bounded 0-100 normalisation and the reference profile used for imputation.

The reference profile holds per-feature normalisation bounds and the medians
used to impute missing non-critical features. It is fitted on training data
only and versioned with every score.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config as C


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def normalise_up(x: float, low: float, high: float) -> float:
    if high == low:
        raise ValueError("normalisation bounds must differ")
    return clamp(100.0 * (x - low) / (high - low), 0.0, 100.0)


def normalise_down(x: float, low: float, high: float) -> float:
    return 100.0 - normalise_up(x, low, high)


@dataclass
class ReferenceProfile:
    """Normalisation bounds plus imputation medians, fitted on training data."""

    version: str = "policy-defaults"
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {s.feature: (s.low, s.high) for s in C.SUBSCORES}
    )
    medians: dict[str, float] = field(default_factory=dict)

    def subscore(self, feature: str, x: float) -> float:
        spec = C.SUBSCORE_BY_FEATURE[feature]
        low, high = self.bounds.get(feature, (spec.low, spec.high))
        if spec.transform == "up":
            return normalise_up(x, low, high)
        if spec.transform == "down":
            return normalise_down(x, low, high)
        if spec.transform == "passthrough":
            return clamp(x, 0.0, 100.0)
        if spec.transform == "flag_good":
            return 100.0 if x >= 0.5 else 0.0
        if spec.transform == "flag_bad":
            return 0.0 if x >= 0.5 else 100.0
        raise ValueError(f"unknown transform {spec.transform}")

    def impute(self, feature: str) -> tuple[float | None, float]:
        """Conservative imputation for a missing non-critical feature.

        Returns (imputed raw value, subscore). The raw value is the training
        median; the subscore is capped at neutral (50) so that missing evidence
        can never score better than average. The missingness penalty itself is
        applied through source completeness (quality multiplier) and confidence.
        """
        median = self.medians.get(feature)
        if median is None:
            return None, C.NEUTRAL_SUBSCORE
        return median, min(self.subscore(feature, median), C.NEUTRAL_SUBSCORE)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "ReferenceProfile":
        data = json.loads(Path(path).read_text())
        return cls(
            version=data["version"],
            bounds={k: tuple(v) for k, v in data["bounds"].items()},
            medians=data["medians"],
        )


def fit_reference_profile(rows: list[dict[str, float | None]], version: str, learn_bounds: bool = False) -> ReferenceProfile:
    """Fit medians (and optionally p05/p95 bounds) from TRAINING feature rows only."""
    import numpy as np

    profile = ReferenceProfile(version=version)
    for spec in C.SUBSCORES:
        vals = np.array([r[spec.feature] for r in rows if r.get(spec.feature) is not None], dtype=float)
        if vals.size == 0:
            continue
        profile.medians[spec.feature] = float(np.median(vals))
        if learn_bounds and spec.transform in ("up", "down"):
            lo, hi = np.quantile(vals, [0.05, 0.95])
            if hi > lo:
                profile.bounds[spec.feature] = (float(lo), float(hi))
    return profile
