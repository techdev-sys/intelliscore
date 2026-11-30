"""Human-readable explanation helpers shared by Mode A and Mode B."""
from __future__ import annotations

from typing import Any

from . import config as C


def format_value(feature: str, value: float | None) -> str:
    if value is None:
        return "not verified"
    spec = C.FEATURE_BY_NAME.get(feature)
    unit = spec.unit if spec else ""
    if unit == "flag":
        return "yes" if value >= 0.5 else "no"
    if unit == "%":
        return f"{value:.0f}%"
    if unit == "/100":
        return f"{value:.0f}/100"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "ratio":
        return f"{value:.2f}"
    if unit == "months":
        return f"{value:.0f} months"
    if unit == "count":
        return f"{value:.0f}"
    if unit == "currency":
        return f"{value:,.2f}"
    return f"{value:.1f}"


def factor_reason(feature: str, value: float | None, points: float, imputed: bool = False) -> str:
    label = C.FEATURE_BY_NAME[feature].label if feature in C.FEATURE_BY_NAME else feature
    if imputed:
        return f"{label}: not verified - conservative neutral-or-lower value used ({points:+.1f} pts)"
    if abs(points) < 0.05:
        effect = "neutral"
    elif points > 0:
        effect = "supports repayment"
    else:
        effect = "weighs against repayment"
    return f"{label}: {format_value(feature, value)} - {effect} ({points:+.1f} pts)"


def top_factors(factors: list[dict[str, Any]], n: int = 5) -> tuple[list[dict], list[dict]]:
    pos = sorted((f for f in factors if f["contribution_points"] > 0), key=lambda f: -f["contribution_points"])
    neg = sorted((f for f in factors if f["contribution_points"] < 0), key=lambda f: f["contribution_points"])
    return pos[:n], neg[:n]
