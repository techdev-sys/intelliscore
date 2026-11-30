"""Plain-language pillar narratives for the officer-facing person report.

Turns an assessment (features + the raw counts behind each formula) into short
observations such as "Paid 10 of 11 utility bills on time". Each observation
carries a tone: "good", "neutral" or "concern".
"""
from __future__ import annotations

from typing import Any

from . import config as C

PILLAR_TITLES = {
    "stability": "Stability",
    "discipline": "Discipline",
    "identity": "Identity",
    "hunhu": "Hunhu (community)",
    "resilience": "Resilience",
}
PILLAR_QUESTIONS = {
    "stability": "Is their income and household life steady?",
    "discipline": "Do they pay and top up on time, every time?",
    "identity": "Are they who they say they are?",
    "hunhu": "Do they honour obligations in their community?",
    "resilience": "Can they absorb a shock and recover?",
}


def score_band(score: int | None, calibrated: bool = True) -> str:
    """Band label. Calibrated scores use the PD-defined bands shared by both modes."""
    if score is None:
        return "Not scored"
    if not calibrated:
        return "Uncalibrated index"
    for label, lo, _ in C.score_bands():
        if score >= lo:
            return label
    return "Poor"


def pillar_rating(value: float | None) -> str:
    if value is None:
        return "No evidence"
    if value >= 80:
        return "Strong"
    if value >= 65:
        return "Good"
    if value >= 50:
        return "Fair"
    if value >= 35:
        return "Weak"
    return "Poor"


def _obs(text: str, tone: str = "neutral") -> dict[str, str]:
    return {"text": text, "tone": tone}


def _money(x: float | None, cur: str) -> str:
    return "n/a" if x is None else f"{cur} {x:,.2f}"


def _stability(f: dict, r: dict, cur: str, repayment: float) -> list[dict]:
    out = []
    if f["utility_regularity"] is None:
        out.append(_obs("No verified utility account with enough billing history, so bill payment cannot be assessed", "concern"))
    else:
        tone = "good" if f["utility_regularity"] >= 90 else "concern" if f["utility_regularity"] < 75 else "neutral"
        out.append(_obs(f"Settled {r['utility_settled_cycles']} of {r['utility_eligible_cycles']} utility bills in the last 12 months ({f['utility_regularity']:.0f}%)", tone))
        months = r.get("utility_uninterrupted_months", 0)
        out.append(_obs(f"Utility account active for {months} consecutive months", "good" if months >= 10 else "neutral" if months >= 6 else "concern"))
    if f["inflow_month_coverage"] is None:
        out.append(_obs("No verified mobile-money or bank statement, so income cannot be confirmed", "concern"))
        return out
    obs, got = r["months_observed"], r["months_with_verified_inflow"]
    out.append(_obs(f"Received income in {got} of {obs} months", "good" if got == obs else "concern" if got / obs < 0.75 else "neutral"))
    cv = f["inflow_cv"]
    if cv < 0.25:
        out.append(_obs(f"Income is very steady from month to month (variability {cv:.2f})", "good"))
    elif cv < 0.5:
        out.append(_obs(f"Income varies moderately from month to month (variability {cv:.2f})", "neutral"))
    else:
        # Not a concern by itself: a harvest or trading season looks like this
        # too, and Mode A no longer scores it (proxy audit, policy-2026.11).
        out.append(_obs(
            f"Income swings a lot from month to month (variability {cv:.2f}). Officer: check whether it follows a "
            "seasonal pattern (harvest, school terms, festive trade) and whether peak months cover the lean ones",
            "neutral",
        ))
    ratio = f["income_floor_ratio"]
    out.append(
        _obs(
            f"Typical monthly income of {_money(r['median_monthly_inflow'], cur)} covers the proposed repayment of {_money(repayment, cur)} {ratio:.1f} times",
            "good" if ratio >= 3 else "concern" if ratio < 1.5 else "neutral",
        )
    )
    return out


def _discipline(f: dict, r: dict) -> list[dict]:
    out = []
    if f["utility_on_time_rate"] is not None:
        settled, on_time = r["utility_settled_cycles"], r["utility_on_time_cycles"]
        late = r["utility_missed_or_late_cycles"]
        out.append(_obs(f"Paid {on_time} of {settled} settled utility bills on time", "good" if f["utility_on_time_rate"] >= 90 else "concern" if f["utility_on_time_rate"] < 70 else "neutral"))
        if late:
            out.append(_obs(f"{late} bill(s) in the last year were missed or paid more than {C.UTILITY_GRACE_DAYS} days late", "concern" if late >= 3 else "neutral"))
    else:
        out.append(_obs("No utility bills to show on-time payment; judged on airtime and cash-flow behaviour instead", "neutral"))
    if f["airtime_active_weeks"] is not None:
        out.append(
            _obs(
                f"Bought airtime or data in {r['airtime_active_weeks']} of {r['airtime_eligible_weeks']} weeks ({f['airtime_active_weeks']:.0f}%)",
                "good" if f["airtime_active_weeks"] >= 80 else "concern" if f["airtime_active_weeks"] < 50 else "neutral",
            )
        )
    if f["airtime_cadence"] is not None:
        c = f["airtime_cadence"]
        text = "very regular" if c >= 60 else "fairly regular" if c >= 35 else "irregular"
        out.append(_obs(f"Top-up rhythm is {text} (cadence {c:.0f}/100)", "good" if c >= 60 else "concern" if c < 35 else "neutral"))
    if f["cashflow_stress_rate"] is not None:
        s, n = r["stressed_months"], r["months_observed"]
        out.append(
            _obs(
                f"{s} of {n} months showed cash-flow stress (spending well above income or a near-empty wallet)",
                "good" if s == 0 else "concern" if f["cashflow_stress_rate"] > 30 else "neutral",
            )
        )
    if f["recent_activity_flag"] is not None:
        last = r.get("last_qualifying_activity")
        if f["recent_activity_flag"] == 1:
            out.append(_obs(f"Active in the last 90 days (last activity {last})", "good"))
        else:
            out.append(_obs(f"No qualifying activity in the last 90 days{f' (last seen {last})' if last else ''}", "concern"))
    return out


def _identity(f: dict) -> list[dict]:
    out = []
    kyc = f["kyc_match_score"]
    if kyc is None:
        return [_obs("Identity could not be verified", "concern")]
    out.append(_obs(f"Identity match {kyc:.0f}/100 across name, national ID, document and biometric checks", "good" if kyc >= 90 else "concern" if kyc < C.KYC_CRITICAL_MIN else "neutral"))
    out.append(_obs("Clear of sanctions and watchlists", "good") if f["watchlist_clear"] == 1 else _obs("Watchlist or sanctions hit: needs compliance review", "concern"))
    if f["duplicate_identity"] == 1:
        out.append(_obs("This identity is linked to another active profile", "concern"))
    if f["duplicate_device"] == 1:
        out.append(_obs("This phone/device is linked to suspicious profiles", "concern"))
    if f["identity_conflict"] == 1:
        out.append(_obs("Official identity sources disagree with each other", "concern"))
    if not any(f[k] == 1 for k in ("duplicate_identity", "duplicate_device", "identity_conflict")):
        out.append(_obs("No duplicate identities, shared suspicious devices or conflicting records", "good"))
    return out


def _hunhu(f: dict, r: dict, groups: list[dict]) -> list[dict]:
    if f["network_reciprocity"] is None:
        return [
            _obs(
                "No consented community-group evidence (or too little to rely on). The pillar is left out and the other "
                "pillars are re-weighted, never scored as zero. The case goes to an officer for review.",
                "neutral",
            )
        ]
    out = [
        _obs(
            f"{r['hunhu_reciprocal_relationships']} of {r['hunhu_eligible_relationships']} community relationships are two-way and verified",
            "good" if f["network_reciprocity"] >= 60 else "concern" if f["network_reciprocity"] < 30 else "neutral",
        ),
        _obs(
            f"Honoured {r['hunhu_fulfilled_obligations']} of {r['hunhu_recorded_obligations']} recorded group obligations (e.g. mukando contributions)",
            "good" if f["network_reliability"] >= 90 else "concern" if f["network_reliability"] < 70 else "neutral",
        ),
    ]
    for g in groups[:3]:
        role = g.get("role")
        due, made = g.get("contributions_due"), g.get("contributions_made")
        detail = f": {made}/{due} contributions made" if due is not None and made is not None else ""
        out.append(_obs(f"Belongs to a {g.get('group_type', 'community group')}{f' as {role}' if role else ''}{detail}", "neutral"))
    st = f["network_stability"]
    out.append(_obs(f"Network stability {st:.0f}/100", "good" if st >= 70 else "concern" if st < 40 else "neutral"))
    if f["network_conflict_rate"] > 0:
        out.append(_obs(f"{r['hunhu_conflicting_links']} of {r['hunhu_links_checked']} links conflict with other records", "concern" if f["network_conflict_rate"] > C.NETWORK_CONFLICT_FLAG_PCT else "neutral"))
    return out


def _resilience(f: dict, r: dict, cur: str) -> list[dict]:
    out = []
    if f["income_recovery"] is not None:
        ev, rec = r["low_inflow_events"], r["recovery_after_low_inflow_events"]
        if ev == 0:
            out.append(_obs("No unusually low-income months in the last year", "good"))
        else:
            out.append(_obs(
                f"Bounced back within a month after {rec} of {ev} low-income months"
                + ("" if rec == ev else " (a seasonal off-period counts as a low month; not scored in Mode A)"),
                "good" if rec == ev else "neutral",
            ))
    if f["expense_buffer"] is not None:
        b = f["expense_buffer"]
        if b < 0:
            out.append(_obs(f"Typically spends more than they earn ({_money(r['disposable_income'], cur)} per month)", "concern"))
        else:
            out.append(_obs(f"Keeps about {b:.0f}% of income after spending ({_money(r['disposable_income'], cur)} per month)", "good" if b >= 20 else "concern" if b < 5 else "neutral"))
    if f["macro_adjusted_buffer"] is not None and f["macro_stress_index"] is not None:
        out.append(_obs(f"After allowing for current economic stress ({f['macro_stress_index']:.1f} pts) the buffer is {f['macro_adjusted_buffer']:.0f} pts", "concern" if f["macro_adjusted_buffer"] < 0 else "neutral"))
    if f["inflow_diversity"] is not None:
        n = int(f["inflow_diversity"])
        out.append(_obs(f"{n} independent, recurring income source{'s' if n != 1 else ''}", "good" if n >= 3 else "concern" if n <= 1 else "neutral"))
    if f["tenure_months"] is not None:
        t = f["tenure_months"]
        out.append(_obs(f"{t / 12:.1f} years of verified mobile-line / account history", "good" if t >= 36 else "concern" if t < 12 else "neutral"))
    return out


def build_narratives(assessment: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    f = assessment["features"]
    r = assessment.get("feature_formulas_raw") or {}
    app = evidence["application"]
    cur = app.get("currency") or ""
    repayment = f.get("monthly_repayment") or 0.0
    pillars = assessment.get("pillars") or {}
    weights = assessment.get("effective_pillar_weights") or {}
    points = (assessment.get("explanation") or {}).get("contributions_by_pillar", {})
    builders = {
        "stability": lambda: _stability(f, r, cur, repayment),
        "discipline": lambda: _discipline(f, r),
        "identity": lambda: _identity(f),
        "hunhu": lambda: _hunhu(f, r, assessment.get("hunhu_evidence") or []),
        "resilience": lambda: _resilience(f, r, cur),
    }
    cards = []
    if pillars:
        for p in C.PILLARS:
            observations = builders[p]()
            cards.append(
                {
                    "pillar": p,
                    "title": PILLAR_TITLES[p],
                    "question": PILLAR_QUESTIONS[p],
                    "score": pillars.get(p),
                    "rating": pillar_rating(pillars.get(p)),
                    "policy_weight": C.PILLAR_WEIGHTS[p],
                    "effective_weight": weights.get(p),
                    "contribution_points": round(points.get(p, 0.0), 1),
                    "observations": observations,
                }
            )

    score = assessment.get("repayment_score")
    calibrated = assessment.get("probability_of_repayment") is not None
    scored = [c for c in cards if c["score"] is not None]
    summary = None
    if score is not None and scored:
        best = max(scored, key=lambda c: c["score"])
        worst = min(scored, key=lambda c: c["score"])
        summary = (
            f"Scores {score} ({score_band(score, calibrated).lower()}). Strongest pillar: {best['title']} ({best['score']:.0f}/100). "
            f"Weakest: {worst['title']} ({worst['score']:.0f}/100)."
        )
    affordability = {
        "requested_amount": app.get("requested_amount"),
        "term_months": app.get("term_months"),
        "currency": cur,
        "monthly_repayment": round(repayment, 2) if repayment else None,
        "existing_monthly_obligations": app.get("existing_monthly_obligations"),
        "verified_monthly_income": r.get("median_monthly_inflow"),
        "declared_monthly_income": app.get("declared_monthly_income"),
        "dti": f.get("dti"),
        "loan_to_income": f.get("loan_to_income"),
    }
    return {"score_band": score_band(score, calibrated), "summary": summary, "pillars": cards, "affordability": affordability}
