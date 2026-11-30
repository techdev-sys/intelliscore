"""Adverse-action notice: reason codes an applicant can understand and act on.

Given to every scored applicant who is not auto-approved (referred or declined)
and to anyone whose automated scoring was stopped. Order of reasons:

1. Policy gates that set the outcome (affordability, identity, fraud, missing
   data), because those decide the case regardless of the score.
2. The factors that lowered the score most (Mode A additive points or Mode B
   TreeSHAP points), translated through ``config.REASON_CODES``.

A factor whose evidence was missing or imputed is reported as "could not be
verified", never as poor behaviour: absent data is not evidence of risk.
"""
from __future__ import annotations

from typing import Any

from . import config as C

# Routing-gate reason prefix -> the feature whose code explains it.
_GATE_FEATURE = (
    ("consent status", None),
    ("critical identity/consent fields missing", "kyc_match_score"),
    ("identity critical check failed", "kyc_match_score"),
    ("sanctions/watchlist", "watchlist_clear"),
    ("fraud risk", "duplicate_identity"),
    ("debt-to-income", "dti"),
    ("post-loan debt service", "dti"),
    ("exposure", "dti"),
    ("security check", "duplicate_identity"),
    ("affordability unverifiable", "source_completeness"),
    ("confidence", "source_completeness"),
    ("Hunhu evidence missing", "pillar_hunhu"),
)


def _entry(rc: C.ReasonCode, basis: str, **extra: Any) -> dict[str, Any]:
    return {"code": rc.code, "reason": rc.reason, "what_you_can_do": rc.action, "basis": basis, **extra}


def adverse_action(route: str, routing_reasons: list[str], factors: list[dict[str, Any]]) -> dict[str, Any] | None:
    if route == C.ROUTE_AUTO:
        return None
    codes: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(item: dict[str, Any]) -> None:
        if item["code"] not in seen and len(codes) < C.REASON_CODE_MAX:
            seen.add(item["code"])
            codes.append(item)

    for reason in routing_reasons:
        for prefix, feature in _GATE_FEATURE:
            if reason.startswith(prefix) and feature is not None:
                add(_entry(C.REASON_CODES[feature], "policy rule", detail=reason))

    for f in sorted(factors, key=lambda f: f["contribution_points"]):
        if f["contribution_points"] > -C.REASON_CODE_MIN_POINTS:
            break
        if f.get("quality_status") in ("imputed", "missing"):
            rc = C.REASON_CODES["source_completeness"]
            label = C.FEATURE_BY_NAME[f["feature"]].label if f["feature"] in C.FEATURE_BY_NAME else f["feature"]
            add(_entry(rc, "missing evidence", detail=f"{label}: not verified"))
            continue
        rc = C.REASON_CODES.get(f["feature"])
        if rc is not None:
            add(_entry(rc, "score factor", feature=f["feature"], points=round(f["contribution_points"], 1)))

    notice = {
        C.ROUTE_REVIEW: "Your application has been referred to a credit officer, who will review it before any decision.",
        C.ROUTE_DECLINE: "We are not able to approve this application automatically on the information available.",
        C.ROUTE_BLOCKED: "We cannot assess this application until you confirm your consent to use your data.",
    }.get(route, "Your application needs further review.")
    return {
        "outcome": route,
        "summary": notice,
        "reason_codes": codes,
        "consumer_rights": C.CONSUMER_RIGHTS_NOTICE,
    }
