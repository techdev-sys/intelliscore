import math

import pytest

from intelliscore import config as C
from intelliscore.features import amortised_repayment, compute_features


def test_utility_formulas(evidence):
    v = compute_features(evidence).values
    # 12 eligible, 11 settled, 10 on time, 2 missed-or-late; 12 consecutive months
    assert v["utility_regularity"] == pytest.approx(11 / 12 * 100)
    assert v["utility_on_time_rate"] == pytest.approx(10 / 11 * 100)
    assert v["utility_missed_rate"] == pytest.approx(2 / 12 * 100)
    assert v["utility_continuity"] == pytest.approx(100.0)


def test_digital_money_formulas(evidence):
    rec = compute_features(evidence)
    v = rec.values
    inflows = [300.0] * 11 + [100.0]
    mean = sum(inflows) / 12
    sd = math.sqrt(sum((x - mean) ** 2 for x in inflows) / 12)
    repayment = 600 * 0.03 / (1 - 1.03 ** -6)
    assert v["monthly_repayment"] == pytest.approx(repayment)
    assert v["inflow_month_coverage"] == pytest.approx(100.0)
    assert v["inflow_cv"] == pytest.approx(sd / mean)
    assert v["income_floor_ratio"] == pytest.approx(300 / repayment)
    assert v["cashflow_stress_rate"] == pytest.approx(1 / 12 * 100)  # the 100-inflow month
    assert v["income_recovery"] == pytest.approx(100.0)  # 1 event, recovered
    assert v["expense_buffer"] == pytest.approx(50 / 300 * 100)
    assert v["inflow_diversity"] == 2  # CP-A and CP-B appear in >= 2 months; CP-C once
    assert v["macro_adjusted_buffer"] == pytest.approx(50 / 300 * 100 - 7.0)  # 0.3*10+0.2*5+0.3*10
    assert v["dti"] == pytest.approx(30 / 300 * 100)
    assert v["loan_to_income"] == pytest.approx(600 / 3600 * 100)
    assert rec.raw["low_inflow_events"] == 1


def test_airtime_and_tenure(evidence):
    v = compute_features(evidence).values
    assert v["airtime_active_weeks"] == pytest.approx(100.0)
    assert v["airtime_cadence"] == pytest.approx(100.0)  # perfectly regular 7-day intervals
    assert v["recent_activity_flag"] == 1.0
    assert v["tenure_months"] == 89  # line since 2018-01-01 beats wallet since 2020-01-01


def test_hunhu_identity_quality(evidence):
    rec = compute_features(evidence)
    v = rec.values
    assert v["network_reciprocity"] == pytest.approx(70.0)
    assert v["network_reliability"] == pytest.approx(100.0)
    assert v["network_stability"] == pytest.approx(80.0)
    assert v["network_conflict_rate"] == 0.0
    assert v["kyc_match_score"] == pytest.approx(100.0)
    assert v["watchlist_clear"] == 1.0 and v["duplicate_identity"] == 0.0
    assert v["source_completeness"] == 100.0
    assert v["source_freshness"] == 100.0
    assert v["conflict_rate"] == 0.0
    assert rec.missing_features == []
    assert rec.critical_missing == []


def test_post_application_events_are_ignored(evidence):
    base = compute_features(evidence).values
    evidence["utility"]["cycles"][-1]["settled_date"] = "2025-06-18"
    evidence["airtime"]["top_ups"].append({"date": "2025-07-01", "amount": 50.0})
    evidence["digital_money"]["months"].append({"month": "2025-07", "inflow": 1e6, "outflow": 0, "inflow_sources": ["X"]})
    rec = compute_features(evidence)
    assert rec.values == base
    assert any("after the application" in w or "on/after" in w for w in rec.warnings)


def test_settlement_after_application_does_not_count(evidence):
    evidence["utility"]["cycles"][7]["settled_date"] = "2025-07-01"  # unpaid at decision time
    v = compute_features(evidence).values
    assert v["utility_regularity"] == pytest.approx(11 / 12 * 100)


def test_zero_denominators_are_explicit(evidence):
    for m in evidence["digital_money"]["months"]:
        m["inflow"] = 0.0
        m["inflow_sources"] = []
    evidence["utility"]["cycles"] = []
    rec = compute_features(evidence)
    v = rec.values
    assert v["inflow_month_coverage"] == 0.0
    assert v["inflow_cv"] == 0.0
    assert v["income_floor_ratio"] == 0.0
    assert v["expense_buffer"] == -100.0  # bounded, not -1e8
    assert v["dti"] == C.DTI_CAP
    assert all(math.isfinite(x) for x in v.values() if x is not None)
    assert v["utility_regularity"] is None
    assert "utility_regularity" in rec.missing_features
    assert any("utility" in w for w in rec.warnings)


def test_income_recovery_without_low_events_is_100(evidence):
    for m in evidence["digital_money"]["months"]:
        m["inflow"] = 300.0
    assert compute_features(evidence).values["income_recovery"] == 100.0


def test_unrecovered_low_event(evidence):
    months = evidence["digital_money"]["months"]
    months[6]["inflow"] = 100.0  # 2024-12, the month after the 2024-11 dip
    v = compute_features(evidence).values
    assert v["income_recovery"] == pytest.approx(50.0)  # 2 events, 1 recovered


@pytest.mark.parametrize(
    "patch",
    [
        {"consent_basis": "implied"},
        {"eligible_relationships": 2},
        {"recorded_obligations": 1},
    ],
)
def test_hunhu_requires_consent_and_minimum_sample(evidence, patch):
    evidence["hunhu"].update(patch)
    rec = compute_features(evidence)
    assert all(rec.values[f] is None for f in C.HUNHU_FEATURES)
    assert any("hunhu" in w for w in rec.warnings)


def test_identity_unavailable_is_critical(evidence):
    evidence["identity"] = {"status": "outage"}
    rec = compute_features(evidence)
    assert "identity" in rec.critical_missing


def test_missing_name_match_is_critical(evidence):
    evidence["identity"]["name_match"] = None
    assert "identity.name_match" in compute_features(evidence).critical_missing


def test_amortisation():
    assert amortised_repayment(1200, 12, 0.0) == pytest.approx(100.0)
    assert amortised_repayment(1000, 12, 0.12) == pytest.approx(88.8488, abs=1e-3)
    with pytest.raises(ValueError):
        amortised_repayment(100, 0)


def test_stale_source_flagged(evidence):
    evidence["utility"]["source_timestamp"] = "2025-01-01T00:00:00"
    rec = compute_features(evidence)
    assert "utility" in rec.stale_sources
    assert rec.values["source_freshness"] < 100
