"""Confidence (evidence certainty) and mandatory routing gates.

Confidence describes how certain the evidence/model is, not how creditworthy
the applicant is. Routing is a recommendation; a credit officer can override
it with an audited reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config as C
from .features import FeatureRecord
from .normalise import clamp


@dataclass
class Confidence:
    value: float
    missing_feature_percent: float
    conflict_rate: float
    stale_source_percent: float
    calibrated: bool

    def to_dict(self) -> dict:
        return {
            "value": round(self.value, 1),
            "missing_feature_percent": round(self.missing_feature_percent, 2),
            "conflict_rate": round(self.conflict_rate, 2),
            "stale_source_percent": round(self.stale_source_percent, 2),
            "labelled_calibration_available": self.calibrated,
        }


def compute_confidence(record: FeatureRecord, calibrated: bool) -> Confidence:
    missing_pct = record.missing_percent
    conflict = record.values.get("conflict_rate") or 0.0
    usable = [s for s, m in record.sources.items() if m.usable]
    stale_pct = (len(record.stale_sources) / len(usable) * 100.0) if usable else 100.0
    base = 100.0
    base -= C.CONF_MISSING_WEIGHT * missing_pct
    base -= C.CONF_CONFLICT_WEIGHT * conflict
    base -= C.CONF_STALE_WEIGHT * stale_pct
    if not calibrated:
        base -= C.CONF_NO_CALIBRATION_PENALTY
    return Confidence(clamp(base, 0.0, 100.0), missing_pct, conflict, stale_pct, calibrated)


def pd_band(p_default: float) -> tuple[str, str]:
    """(route, reason) for a calibrated probability of default.

    PD <= AUTO_APPROVAL_MAX_PD auto, <= DECLINE_MIN_PD referral, above it decline.
    """
    auto_s = C.min_score_for_pd(C.AUTO_APPROVAL_MAX_PD)
    dec_s = C.min_score_for_pd(C.DECLINE_MIN_PD)
    pd_txt = f"PD {p_default:.1%}"
    if p_default <= C.AUTO_APPROVAL_MAX_PD:
        return C.ROUTE_AUTO, f"{pd_txt} within auto-approval appetite {C.AUTO_APPROVAL_MAX_PD:.0%} (score >= {auto_s})"
    if p_default <= C.DECLINE_MIN_PD:
        return C.ROUTE_REVIEW, (f"{pd_txt} between auto-approval appetite {C.AUTO_APPROVAL_MAX_PD:.0%} and decline "
                                f"cut-off {C.DECLINE_MIN_PD:.0%}: referral for human-in-the-loop review")
    return C.ROUTE_DECLINE, (f"{pd_txt} above the {C.DECLINE_MIN_PD:.0%} decline cut-off (score < {dec_s}; "
                             f"break-even PD {C.BREAK_EVEN_PD:.0%})")


@dataclass
class RoutingDecision:
    status: str
    reasons: list[str] = field(default_factory=list)
    automated_scoring_stopped: bool = False


def route(
    record: FeatureRecord,
    repayment_score: int | None,
    confidence: float | None,
    hunhu_available: bool,
    p_default: float | None = None,
) -> RoutingDecision:
    """Apply the spec's gates in precedence order; record every triggered gate.

    The final band is set on the calibrated probability of default when one is
    available, so the decision is identical whichever mode produced it.
    """
    v = record.values
    reasons: list[str] = []
    status: str | None = None

    def hit(new_status: str, reason: str) -> None:
        nonlocal status
        reasons.append(reason)
        if status is None:
            status = new_status

    if record.consent_status != "confirmed":
        hit(C.ROUTE_BLOCKED, f"consent status is '{record.consent_status}', not 'confirmed'")
        return RoutingDecision(status, reasons, automated_scoring_stopped=True)
    if record.critical_missing:
        hit(C.ROUTE_REVIEW, "critical identity/consent fields missing: " + ", ".join(record.critical_missing))
        return RoutingDecision(status, reasons, automated_scoring_stopped=True)

    kyc = v.get("kyc_match_score")
    if kyc is not None and kyc < C.KYC_CRITICAL_MIN:
        hit(C.ROUTE_REVIEW, f"identity critical check failed: KYC match {kyc:.0f} < {C.KYC_CRITICAL_MIN:.0f}")
    matched = record.raw.get("identity_fields_matched", {})
    for fld, minimum in C.IDENTITY_FIELD_CRITICAL_MIN.items():
        if fld in matched and matched[fld] < minimum:
            hit(C.ROUTE_REVIEW, f"identity critical check failed: {fld} {matched[fld]:.2f} < {minimum:.2f}")
    if v.get("identity_conflict") == 1.0:
        hit(C.ROUTE_REVIEW, "identity critical check failed: authoritative sources disagree")
    if v.get("watchlist_clear") == 0.0:
        hit(C.ROUTE_REVIEW, "sanctions/watchlist hit")
    if v.get("duplicate_identity") == 1.0:
        hit(C.ROUTE_REVIEW, "fraud risk: identity linked to another active profile")
    if v.get("duplicate_device") == 1.0:
        hit(C.ROUTE_REVIEW, "fraud risk: device linked to suspicious profiles")
    tenure = v.get("tenure_months")
    if tenure is not None and tenure < C.MIN_TENURE_MONTHS:
        hit(C.ROUTE_REVIEW, "security check: newest verified mobile line/account is under 30 days old "
                            "(identity verification, not a credit judgement)")

    dti = v.get("dti")
    if dti is not None and dti > C.DTI_DECLINE_THRESHOLD:
        hit(C.ROUTE_DECLINE, f"debt-to-income {dti:.0f}% exceeds {C.DTI_DECLINE_THRESHOLD:.0f}%")
    if dti is None:
        hit(C.ROUTE_REVIEW, "affordability unverifiable: no verified income evidence")

    if confidence is not None and confidence < C.CONFIDENCE_REVIEW_THRESHOLD:
        hit(C.ROUTE_REVIEW, f"confidence {confidence:.1f} below {C.CONFIDENCE_REVIEW_THRESHOLD:.0f}")
    if not hunhu_available:
        hit(C.ROUTE_REVIEW, "Hunhu evidence missing; pillar weights renormalised")

    if p_default is not None:
        band = pd_band(p_default)
    elif repayment_score is not None:
        # Uncalibrated fallback only: no probability, so use the index score bands.
        if repayment_score >= C.AUTO_APPROVAL_SCORE:
            band = (C.ROUTE_AUTO, f"score {repayment_score} >= {C.AUTO_APPROVAL_SCORE}")
        elif repayment_score >= C.REVIEW_SCORE:
            band = (C.ROUTE_REVIEW, f"score {repayment_score} in review band {C.REVIEW_SCORE}-{C.AUTO_APPROVAL_SCORE - 1}")
        else:
            band = (C.ROUTE_DECLINE, f"score {repayment_score} < {C.REVIEW_SCORE}")
    else:
        band = None

    # Responsible-lending caps: never auto-approve a loan that takes total debt
    # service, or this loan's repayment against average inflow, above its cap.
    # They stop automation only and never decline; the officer is offered the
    # largest amount that satisfies every cap.
    raw = record.raw
    caps = []
    dsti = raw.get("post_loan_dsti")
    if dsti is not None and dsti > C.AUTO_APPROVAL_MAX_DSTI:
        caps.append((f"post-loan debt service {dsti:.0f}% of verified income exceeds the "
                     f"{C.AUTO_APPROVAL_MAX_DSTI:.0f}% auto-approval cap"))
    rti = raw.get("repayment_to_inflow")
    if rti is not None and rti > C.AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW:
        caps.append((f"exposure: this loan's repayment is {rti:.0f}% of average monthly wallet inflow, above the "
                     f"{C.AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW:.0f}% cap"))
    if caps and band is not None and band[0] == C.ROUTE_AUTO:
        band = (C.ROUTE_REVIEW, band[1])
    if band is not None:
        hit(*band)
    if caps:
        limits = [raw.get(k) for k in ("max_amount_within_dsti_cap", "max_amount_within_inflow_cap") if raw.get(k) is not None]
        offer = f"; reduce exposure to at most {max(0.0, min(limits)):,.0f} over this term" if limits else ""
        for i, reason in enumerate(caps):
            hit(C.ROUTE_REVIEW, reason + (offer if i == len(caps) - 1 else ""))
    return RoutingDecision(status or C.ROUTE_REVIEW, reasons)
