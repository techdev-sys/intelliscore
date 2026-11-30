"""Feature engineering: raw applicant evidence -> auditable feature record.

Every feature is computed from events dated on or before the application
timestamp. Events after it are dropped and counted in a warning, so
post-application information can never leak into a score.

Input format: see ``README.md`` ("Evidence JSON") or ``synthetic.py``.
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from . import config as C


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def parse_date(value: str | date | datetime | None) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value)).date()


def months_between(start: date, end: date) -> int:
    """Whole calendar months from ``start`` to ``end`` (>= 0)."""
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(months, 0)


def month_key(d: date) -> tuple[int, int]:
    return (d.year, d.month)


def shift_month(key: tuple[int, int], delta: int) -> tuple[int, int]:
    y, m = key
    idx = y * 12 + (m - 1) + delta
    return (idx // 12, idx % 12 + 1)


def ratio_pct(num: float, den: float) -> float | None:
    """num / den * 100, or None when the denominator is zero."""
    if den == 0:
        return None
    return num / den * 100.0


def amortised_repayment(amount: float, term_months: int, annual_rate: float = C.POLICY_ANNUAL_RATE) -> float:
    if term_months <= 0:
        raise ValueError("term_months must be positive")
    r = annual_rate / 12.0
    if r == 0:
        return amount / term_months
    return amount * r / (1.0 - (1.0 + r) ** (-term_months))


def amount_for_repayment(repayment: float, term_months: int, annual_rate: float = C.POLICY_ANNUAL_RATE) -> float:
    """Inverse of ``amortised_repayment``: the loan a monthly repayment pays off."""
    if repayment <= 0:
        return 0.0
    r = annual_rate / 12.0
    if r == 0:
        return repayment * term_months
    return repayment * (1.0 - (1.0 + r) ** (-term_months)) / r


def freshness_score(age_days: int) -> float:
    if age_days <= C.FRESH_DAYS:
        return 100.0
    span = C.FRESHNESS_ZERO_DAYS - C.FRESH_DAYS
    return max(0.0, 100.0 - (age_days - C.FRESH_DAYS) / span * 100.0)


def coefficient_of_variation(values: list[float]) -> float:
    mean = statistics.fmean(values)
    sd = statistics.pstdev(values)
    return sd / max(mean, C.EPSILON)


# --------------------------------------------------------------------------
# Feature record
# --------------------------------------------------------------------------
@dataclass
class SourceMeta:
    status: str
    source_timestamp: str | None
    age_days: int | None
    freshness: float
    stale: bool
    usable: bool


@dataclass
class FeatureRecord:
    application_id: str
    applicant_id: str | None
    household_id: str | None
    application_timestamp: str
    consent_status: str
    consent_timestamp: str | None
    currency: str | None
    values: dict[str, float | None]
    raw: dict[str, Any]  # intermediate counts behind each formula
    sources: dict[str, SourceMeta]
    missing_features: list[str]
    conflicts: list[dict[str, Any]]
    critical_missing: list[str]
    warnings: list[str] = field(default_factory=list)
    hunhu_evidence: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def stale_sources(self) -> list[str]:
        return [s for s, m in self.sources.items() if m.usable and m.stale]

    @property
    def missing_percent(self) -> float:
        return len(self.missing_features) / len(C.FEATURE_NAMES) * 100.0


# --------------------------------------------------------------------------
# Source blocks
# --------------------------------------------------------------------------
def _source_meta(name: str, block: dict | None, app_date: date, warnings: list[str]) -> SourceMeta:
    if not block:
        return SourceMeta("unavailable", None, None, 0.0, False, False)
    status = str(block.get("status", "unavailable"))
    ts_raw = block.get("source_timestamp") or block.get("as_of")
    ts = parse_date(ts_raw)
    age = (app_date - ts).days if ts else None
    if age is not None and age < 0:
        warnings.append(f"{name}: source timestamp is after the application; events after the application are ignored")
        age = 0
    fresh = freshness_score(age) if age is not None else 0.0
    stale = age is None or age > C.STALE_AFTER_DAYS[name]
    usable = status in C.VERIFIED_STATUSES
    if not usable:
        warnings.append(f"{name}: source status '{status}' - evidence not used")
    return SourceMeta(status, str(ts_raw) if ts_raw else None, age, fresh, stale, usable)


def _identity_features(block: dict, values: dict, raw: dict, critical: list[str]) -> None:
    weights = {"name_match": 0.25, "national_id_match": 0.35, "document_match": 0.20, "biometric_match": 0.20}
    present = {k: float(block[k]) for k in weights if block.get(k) is not None}
    for k in ("name_match", "national_id_match"):
        if k not in present:
            critical.append(f"identity.{k}")
    if present:
        total_w = sum(weights[k] for k in present)
        values["kyc_match_score"] = sum(weights[k] * min(max(v, 0.0), 1.0) for k, v in present.items()) / total_w * 100.0
    raw["identity_fields_matched"] = present
    for flag, key in (
        ("watchlist_clear", "watchlist_hit"),
        ("duplicate_identity", "duplicate_identity"),
        ("duplicate_device", "duplicate_device"),
        ("identity_conflict", "identity_conflict"),
    ):
        if block.get(key) is None:
            critical.append(f"identity.{key}")
            continue
        hit = bool(block[key])
        values[flag] = float(not hit) if flag == "watchlist_clear" else float(hit)


def _utility_features(block: dict, app_date: date, values: dict, raw: dict, warnings: list[str]) -> int:
    window_start = app_date - timedelta(days=C.BEHAVIOUR_WINDOW_DAYS)
    dropped = 0
    eligible = settled = on_time = 0
    months: set[tuple[int, int]] = set()
    for cyc in block.get("cycles", []):
        due = parse_date(cyc.get("due_date"))
        if due is None:
            continue
        if due > app_date:
            dropped += 1
            continue
        if due < window_start:
            continue
        eligible += 1
        months.add(month_key(due))
        paid_on = parse_date(cyc.get("settled_date"))
        if paid_on is not None and paid_on <= app_date:
            settled += 1
            if paid_on <= due + timedelta(days=C.UTILITY_GRACE_DAYS):
                on_time += 1
        elif paid_on is not None:
            dropped += 1  # settlement happened after the application: unknown at decision time

    raw.update(
        utility_eligible_cycles=eligible,
        utility_settled_cycles=settled,
        utility_on_time_cycles=on_time,
        utility_missed_or_late_cycles=eligible - on_time,
    )
    if eligible < C.UTILITY_MIN_CYCLES:
        warnings.append(f"utility: only {eligible} eligible billing cycles (< {C.UTILITY_MIN_CYCLES}); utility features treated as missing")
        return dropped

    # Longest run of consecutive billed months inside the window.
    longest = run = 0
    prev = None
    for key in sorted(months):
        run = run + 1 if prev is not None and shift_month(prev, 1) == key else 1
        longest = max(longest, run)
        prev = key
    raw["utility_uninterrupted_months"] = longest

    values["utility_regularity"] = ratio_pct(settled, eligible)
    values["utility_on_time_rate"] = ratio_pct(on_time, settled) if settled else 0.0
    values["utility_continuity"] = min(100.0, longest / C.BEHAVIOUR_WINDOW_MONTHS * 100.0)
    values["utility_missed_rate"] = ratio_pct(eligible - on_time, eligible)
    return dropped


def _digital_money_features(
    block: dict,
    app: dict,
    app_date: date,
    monthly_repayment: float,
    values: dict,
    raw: dict,
    warnings: list[str],
) -> tuple[float | None, int]:
    """Returns (median monthly inflow, dropped event count)."""
    app_month = month_key(app_date)
    # Only complete months strictly before the application month are observed.
    window = [shift_month(app_month, -i) for i in range(C.BEHAVIOUR_WINDOW_MONTHS, 0, -1)]
    opened = parse_date(block.get("account_opened"))
    if opened is not None:
        window = [k for k in window if k >= month_key(opened)]
    if not window:
        warnings.append("digital_money: account opened in the application month; no complete months observed")
        return None, 0

    dropped = 0
    by_month: dict[tuple[int, int], dict] = {}
    last_activity: date | None = None
    for row in block.get("months", []):
        y, m = (int(p) for p in str(row["month"]).split("-")[:2])
        key = (y, m)
        if key >= app_month:
            dropped += 1
            continue
        by_month[key] = row
        last_txn = parse_date(row.get("last_txn_date"))
        if last_txn and last_txn <= app_date:
            last_activity = max(last_activity, last_txn) if last_activity else last_txn

    inflows = [float(by_month.get(k, {}).get("inflow", 0.0) or 0.0) for k in window]
    outflows = [float(by_month.get(k, {}).get("outflow", 0.0) or 0.0) for k in window]
    observed = len(window)
    with_inflow = sum(1 for x in inflows if x > 0)
    median_in = statistics.median(inflows)
    median_out = statistics.median(outflows)

    stressed = 0
    for k, inflow, outflow in zip(window, inflows, outflows):
        row = by_month.get(k)
        if row is None:
            continue
        min_bal = row.get("min_balance")
        if outflow > C.STRESS_OUTFLOW_RATIO * inflow or (
            min_bal is not None and float(min_bal) < C.STRESS_MIN_BALANCE_FRACTION * max(inflow, C.EPSILON)
        ):
            stressed += 1

    # Low-inflow events need a following month to judge recovery.
    low_events = recovered = 0
    for i in range(len(inflows) - 1):
        if inflows[i] < C.LOW_INFLOW_FRACTION * median_in:
            low_events += 1
            if inflows[i + 1] >= C.RECOVERY_FRACTION * median_in:
                recovered += 1

    source_months: dict[str, int] = {}
    for k in window:
        for src in by_month.get(k, {}).get("inflow_sources", []) or []:
            source_months[src] = source_months.get(src, 0) + 1
    independent_sources = sum(1 for n in source_months.values() if n >= 2)

    disposable = median_in - median_out
    raw.update(
        months_observed=observed,
        months_with_verified_inflow=with_inflow,
        median_monthly_inflow=round(median_in, 2),
        median_monthly_outflow=round(median_out, 2),
        mean_monthly_inflow=round(statistics.fmean(inflows), 2),
        stressed_months=stressed,
        low_inflow_events=low_events,
        recovery_after_low_inflow_events=recovered,
        disposable_income=round(disposable, 2),
        independent_inflow_sources=independent_sources,
        last_digital_activity=last_activity.isoformat() if last_activity else None,
    )

    values["inflow_month_coverage"] = with_inflow / observed * 100.0
    values["inflow_cv"] = coefficient_of_variation(inflows)
    values["income_floor_ratio"] = median_in / max(monthly_repayment, C.EPSILON)
    values["cashflow_stress_rate"] = stressed / observed * 100.0
    # Spec deviation (documented): with no low-inflow events the literal
    # formula gives 0, which would penalise applicants who never had a shock.
    # No observed shock = no failed recovery, so the score is 100.
    values["income_recovery"] = 100.0 if low_events == 0 else recovered / low_events * 100.0
    # With zero median income the epsilon denominator explodes; the buffer is
    # a percentage of income, so it is bounded to [-100, 100].
    values["expense_buffer"] = max(-100.0, min(100.0, disposable / max(median_in, C.EPSILON) * 100.0))
    values["inflow_diversity"] = float(min(independent_sources, 100))

    income = median_in
    obligations = float(app.get("existing_monthly_obligations") or 0.0)
    values["dti"] = min(obligations / max(income, C.EPSILON) * 100.0, C.DTI_CAP)
    # Responsible lending: debt service AFTER this loan, and the largest amount
    # whose repayment keeps it within the auto-approval cap (routing gate only,
    # not a model input, so the feature schema is unchanged).
    if income > 0:
        raw["post_loan_dsti"] = round(min((obligations + monthly_repayment) / income * 100.0, C.DTI_CAP), 2)
        room = C.AUTO_APPROVAL_MAX_DSTI / 100.0 * income - obligations
        raw["max_amount_within_dsti_cap"] = round(amount_for_repayment(room, int(app["term_months"])), 2)
    mean_in = statistics.fmean(inflows) if inflows else 0.0
    if mean_in > 0:
        raw["repayment_to_inflow"] = round(min(monthly_repayment / mean_in * 100.0, C.DTI_CAP), 2)
        room = C.AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW / 100.0 * mean_in
        raw["max_amount_within_inflow_cap"] = round(amount_for_repayment(room, int(app["term_months"])), 2)
    values["loan_to_income"] = min(
        float(app["requested_amount"]) / max(12.0 * income, C.EPSILON) * 100.0, C.LTI_CAP
    )
    return median_in, dropped


def _airtime_features(block: dict, app_date: date, values: dict, raw: dict, warnings: list[str]) -> tuple[date | None, int]:
    window_start = app_date - timedelta(days=C.BEHAVIOUR_WINDOW_DAYS)
    activated = parse_date(block.get("line_activation_date"))
    dropped = 0
    dates: list[date] = []
    for t in block.get("top_ups", []):
        d = parse_date(t.get("date"))
        if d is None:
            continue
        if d > app_date:
            dropped += 1
        elif d >= window_start:
            dates.append(d)
    dates.sort()

    days_live = (app_date - activated).days if activated else C.BEHAVIOUR_WINDOW_DAYS
    eligible_weeks = max(1, min(52, days_live // 7))
    active_weeks = len({(app_date - d).days // 7 for d in dates if (app_date - d).days // 7 < eligible_weeks})
    raw.update(airtime_top_ups=len(dates), airtime_active_weeks=active_weeks, airtime_eligible_weeks=eligible_weeks)
    values["airtime_active_weeks"] = min(100.0, active_weeks / eligible_weeks * 100.0)

    if len(dates) >= C.AIRTIME_MIN_TOPUPS:
        intervals = [(b - a).days for a, b in zip(dates, dates[1:])]
        variability = coefficient_of_variation([float(x) for x in intervals])
        raw["airtime_interval_cv"] = round(variability, 4)
        values["airtime_cadence"] = 100.0 - min(100.0, variability * 100.0)
    else:
        warnings.append(f"airtime: {len(dates)} top-ups in window (< {C.AIRTIME_MIN_TOPUPS}); cadence treated as missing")
    if activated:
        values["tenure_months"] = float(months_between(activated, app_date))
    return (dates[-1] if dates else None), dropped


def _hunhu_features(block: dict, values: dict, raw: dict, warnings: list[str]) -> list[dict]:
    basis = block.get("consent_basis")
    if basis not in C.HUNHU_APPROVED_CONSENT_BASES:
        warnings.append(f"hunhu: consent basis '{basis}' not approved; graph signals not used")
        return []
    eligible = int(block.get("eligible_relationships") or 0)
    recorded = int(block.get("recorded_obligations") or 0)
    if eligible < C.HUNHU_MIN_RELATIONSHIPS or recorded < C.HUNHU_MIN_OBLIGATIONS:
        warnings.append(
            f"hunhu: sample below minimum ({eligible} relationships, {recorded} obligations); graph signals not used"
        )
        return []
    reciprocal = int(block.get("reciprocal_verified_relationships") or 0)
    fulfilled = int(block.get("fulfilled_obligations") or 0)
    links = int(block.get("links_checked") or 0)
    conflicting = int(block.get("conflicting_links") or 0)
    volatility = min(max(float(block.get("graph_volatility") or 0.0), 0.0), 1.0)
    raw.update(
        hunhu_eligible_relationships=eligible,
        hunhu_reciprocal_relationships=reciprocal,
        hunhu_recorded_obligations=recorded,
        hunhu_fulfilled_obligations=fulfilled,
        hunhu_links_checked=links,
        hunhu_conflicting_links=conflicting,
        hunhu_graph_volatility=volatility,
    )
    values["network_reciprocity"] = reciprocal / eligible * 100.0
    values["network_reliability"] = fulfilled / recorded * 100.0
    values["network_stability"] = 100.0 - volatility * 100.0
    values["network_conflict_rate"] = conflicting / max(links, 1) * 100.0
    return list(block.get("evidence", []))


def macro_stress_index(block: dict) -> float:
    raw = sum(w * max(float(block.get(k) or 0.0), 0.0) for k, w in C.MACRO_STRESS_WEIGHTS.items())
    return min(max(raw, 0.0), C.MACRO_STRESS_CAP)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def compute_features(evidence: dict[str, Any]) -> FeatureRecord:
    app = evidence.get("application") or {}
    warnings: list[str] = []
    critical: list[str] = []
    for key in ("application_id", "application_timestamp", "requested_amount", "term_months", "consent_status"):
        if app.get(key) in (None, ""):
            critical.append(f"application.{key}")
    if app.get("consent_status") == "confirmed" and not app.get("consent_timestamp"):
        critical.append("application.consent_timestamp")

    app_ts = app.get("application_timestamp")
    if not app_ts or app.get("requested_amount") in (None, "") or not app.get("term_months"):
        # Cannot even define the observation window or repayment.
        return FeatureRecord(
            application_id=str(app.get("application_id", "")),
            applicant_id=app.get("applicant_id"),
            household_id=app.get("household_id"),
            application_timestamp=str(app_ts or ""),
            consent_status=str(app.get("consent_status", "")),
            consent_timestamp=app.get("consent_timestamp"),
            currency=app.get("currency"),
            values={n: None for n in C.FEATURE_NAMES},
            raw={},
            sources={},
            missing_features=list(C.FEATURE_NAMES),
            conflicts=[],
            critical_missing=critical,
            warnings=["application record incomplete; automated scoring stopped"],
        )

    app_date = parse_date(app_ts)
    values: dict[str, float | None] = {n: None for n in C.FEATURE_NAMES}
    raw: dict[str, Any] = {}

    sources = {name: _source_meta(name, evidence.get(name), app_date, warnings) for name in C.SOURCES}
    if not sources["identity"].usable:
        critical.append("identity")

    repayment = amortised_repayment(float(app["requested_amount"]), int(app["term_months"]))
    values["monthly_repayment"] = repayment
    raw["requested_amount"] = float(app["requested_amount"])
    raw["term_months"] = int(app["term_months"])
    raw["policy_annual_rate"] = C.POLICY_ANNUAL_RATE
    tf = app.get("thin_file_flag")
    values["thin_file_flag"] = float(tf) if tf is not None else None

    dropped = 0
    if sources["identity"].usable:
        _identity_features(evidence["identity"], values, raw, critical)
    if sources["utility"].usable:
        dropped += _utility_features(evidence["utility"], app_date, values, raw, warnings)

    median_income = None
    last_digital = None
    if sources["digital_money"].usable:
        median_income, d = _digital_money_features(
            evidence["digital_money"], app, app_date, repayment, values, raw, warnings
        )
        dropped += d
        if raw.get("last_digital_activity"):
            last_digital = parse_date(raw["last_digital_activity"])

    last_topup = None
    if sources["airtime"].usable:
        last_topup, d = _airtime_features(evidence["airtime"], app_date, values, raw, warnings)
        dropped += d
    # Tenure = the longest verified mobile line or money account.
    if sources["digital_money"].usable:
        opened = parse_date(evidence["digital_money"].get("account_opened"))
        if opened:
            wallet_tenure = float(months_between(opened, app_date))
            values["tenure_months"] = max(values["tenure_months"] or 0.0, wallet_tenure)

    if sources["airtime"].usable or sources["digital_money"].usable:
        latest = max([d for d in (last_topup, last_digital) if d is not None], default=None)
        values["recent_activity_flag"] = float(
            latest is not None and (app_date - latest).days <= C.RECENT_WINDOW_DAYS
        )
        raw["last_qualifying_activity"] = latest.isoformat() if latest else None

    hunhu_evidence: list[dict] = []
    if sources["hunhu"].usable:
        hunhu_evidence = _hunhu_features(evidence["hunhu"], values, raw, warnings)

    if sources["macro"].usable:
        values["macro_stress_index"] = macro_stress_index(evidence["macro"])
    if values["expense_buffer"] is not None:
        stress = values["macro_stress_index"] if values["macro_stress_index"] is not None else 0.0
        values["macro_adjusted_buffer"] = values["expense_buffer"] - stress

    if dropped:
        warnings.append(f"{dropped} event(s) dated on/after the application were excluded (no post-application data)")

    # Cross-source conflict checks.
    conflicts: list[dict] = []
    checked = 0
    if values["identity_conflict"] is not None:
        checked += 1
        if values["identity_conflict"] == 1.0:
            conflicts.append({"field": "identity", "detail": "authoritative identity sources disagree"})
    declared = app.get("declared_monthly_income")
    if declared is not None and median_income is not None:
        checked += 1
        gap = abs(float(declared) - median_income) / max(median_income, C.EPSILON)
        raw["declared_vs_verified_income_gap"] = round(gap, 4)
        if gap > C.INCOME_CONFLICT_TOLERANCE:
            conflicts.append(
                {
                    "field": "monthly_income",
                    "detail": f"declared {float(declared):.2f} vs verified median {median_income:.2f}",
                }
            )
    if values["network_conflict_rate"] is not None:
        checked += 1
        if values["network_conflict_rate"] > C.NETWORK_CONFLICT_FLAG_PCT:
            conflicts.append({"field": "hunhu_links", "detail": f"{values['network_conflict_rate']:.0f}% of links conflict"})
    raw.update(fields_checked=checked, conflicted_fields=len(conflicts))
    values["conflict_rate"] = len(conflicts) / max(checked, 1) * 100.0

    present_required = sum(1 for n in C.REQUIRED_FEATURES if values[n] is not None)
    values["source_completeness"] = present_required / len(C.REQUIRED_FEATURES) * 100.0
    fresh_w = {s: w for s, w in C.SOURCE_FRESHNESS_WEIGHTS.items() if sources[s].usable}
    values["source_freshness"] = (
        sum(sources[s].freshness * w for s, w in fresh_w.items()) / sum(fresh_w.values()) if fresh_w else 0.0
    )

    missing = [n for n in C.FEATURE_NAMES if values[n] is None]
    return FeatureRecord(
        application_id=str(app["application_id"]),
        applicant_id=app.get("applicant_id"),
        household_id=app.get("household_id"),
        application_timestamp=str(app_ts),
        consent_status=str(app.get("consent_status")),
        consent_timestamp=app.get("consent_timestamp"),
        currency=app.get("currency"),
        values=values,
        raw=raw,
        sources=sources,
        missing_features=missing,
        conflicts=conflicts,
        critical_missing=sorted(set(critical)),
        warnings=warnings,
        hunhu_evidence=hunhu_evidence,
    )
