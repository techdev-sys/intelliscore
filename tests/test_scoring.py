import pytest

from intelliscore import config as C
from intelliscore.baseline import REFERENCE_SCORE, quality_multiplier, score_baseline
from intelliscore.features import compute_features
from intelliscore.normalise import ReferenceProfile, normalise_down, normalise_up
from intelliscore.routing import compute_confidence, route


# ------------------------------------------------------------- normalisation
def test_normalise_up_down():
    assert normalise_up(75, 50, 100) == 50
    assert normalise_up(10, 50, 100) == 0
    assert normalise_up(200, 50, 100) == 100
    assert normalise_down(75, 50, 100) == 50
    assert normalise_down(0.15, 0.15, 1.0) == 100
    with pytest.raises(ValueError):
        normalise_up(1, 5, 5)


def test_flags_and_passthrough():
    p = ReferenceProfile()
    assert p.subscore("watchlist_clear", 1.0) == 100 and p.subscore("watchlist_clear", 0.0) == 0
    assert p.subscore("identity_conflict", 1.0) == 0 and p.subscore("identity_conflict", 0.0) == 100
    assert p.subscore("kyc_match_score", 130) == 100


def test_imputation_never_above_neutral():
    p = ReferenceProfile(medians={"utility_regularity": 100.0, "cashflow_stress_rate": 80.0})
    assert p.impute("utility_regularity") == (100.0, 50.0)  # capped at neutral
    assert p.impute("cashflow_stress_rate") == (80.0, 0.0)  # below neutral kept
    assert p.impute("tenure_months") == (None, 50.0)


# ---------------------------------------------------------------- Mode A
def test_pillar_formulas_by_hand(evidence):
    res = score_baseline(compute_features(evidence), ReferenceProfile())
    # Identity: everything perfect -> 100
    assert res.pillars["identity"] == pytest.approx(100.0)
    # Hunhu: 0.4*norm(70;10,80) + 0.3*norm(100;50,100) + 0.2*80 + 0.1*norm_down(0;0,30)
    assert res.pillars["hunhu"] == pytest.approx(0.4 * 60 / 70 * 100 + 0.3 * 100 + 0.2 * 80 + 0.1 * 100, abs=0.01)
    # Discipline: on-time 90.9% -> (90.909-40)/60*100; airtime 100/100; stress 8.33% -> 100-8.33/60*100; recent 100
    on_time = (10 / 11 * 100 - 40) / 60 * 100
    stress = 100 - (100 / 12) / 60 * 100
    expected = 0.25 * on_time + 0.20 * 100 + 0.20 * 100 + 0.20 * stress + 0.15 * 100
    assert res.pillars["discipline"] == pytest.approx(expected, abs=0.01)


def test_score_formula_and_reconciliation(evidence):
    res = score_baseline(compute_features(evidence), ReferenceProfile())
    weighted = sum(C.PILLAR_WEIGHTS[p] * res.pillars[p] for p in C.PILLARS)
    assert res.weighted_pillar_score == pytest.approx(weighted, abs=0.01)
    assert res.quality_multiplier == 1.0
    assert res.repayment_score == round(300 + 5.5 * weighted)
    total = sum(f["contribution_points"] for f in res.factors)
    assert total == pytest.approx(res.unrounded_score - REFERENCE_SCORE, abs=0.05)


def test_hunhu_missing_is_renormalised_not_zero(evidence):
    evidence["hunhu"] = {"status": "unavailable"}
    res = score_baseline(compute_features(evidence), ReferenceProfile())
    assert res.pillars["hunhu"] is None
    assert "hunhu" not in res.effective_pillar_weights
    assert sum(res.effective_pillar_weights.values()) == pytest.approx(1.0)
    expected = sum(C.PILLAR_WEIGHTS[p] * res.pillars[p] for p in C.PILLARS if p != "hunhu") / 0.85
    assert res.weighted_pillar_score == pytest.approx(expected, abs=0.01)
    total = sum(f["contribution_points"] for f in res.factors)
    assert total == pytest.approx(res.unrounded_score - REFERENCE_SCORE, abs=0.05)


@pytest.mark.parametrize(
    "completeness, conflict, expected",
    [(100, 0, 1.0), (50, 0, 0.85), (100, 10, 0.90), (100, 50, 0.85), (0, 100, 0.55)],
)
def test_quality_multiplier(completeness, conflict, expected):
    assert quality_multiplier(completeness, conflict) == pytest.approx(expected)


def test_missing_data_lowers_score_and_marks_imputed(evidence):
    full = score_baseline(compute_features(evidence), ReferenceProfile())
    evidence["utility"] = {"status": "outage"}
    res = score_baseline(compute_features(evidence), ReferenceProfile())
    assert {"utility_regularity", "utility_on_time_rate", "utility_continuity"} <= set(res.imputed)
    assert res.quality_multiplier < 1.0
    assert res.repayment_score < full.repayment_score
    imputed = [f for f in res.factors if f["feature"] == "utility_regularity"][0]
    assert imputed["quality_status"] == "imputed" and imputed["raw_value"] is None


def test_score_bounds(evidence):
    res = score_baseline(compute_features(evidence), ReferenceProfile())
    assert C.SCORE_MIN <= res.repayment_score <= C.SCORE_MAX


# ---------------------------------------------------- confidence + routing
def test_confidence_formula(evidence):
    rec = compute_features(evidence)
    assert compute_confidence(rec, calibrated=True).value == 100.0
    assert compute_confidence(rec, calibrated=False).value == 90.0
    evidence["hunhu"] = {"status": "unavailable"}
    rec = compute_features(evidence)
    missing_pct = 4 / len(C.FEATURE_NAMES) * 100
    assert compute_confidence(rec, calibrated=True).value == pytest.approx(100 - 0.35 * missing_pct)


def _route(evidence, score=750, conf=95.0):
    rec = compute_features(evidence)
    hunhu = all(rec.values[f] is not None for f in C.HUNHU_FEATURES)
    return route(rec, score, conf, hunhu)


def test_route_auto_review_decline_bands(evidence):
    evidence["application"]["requested_amount"] = 400.0  # within the exposure caps
    assert _route(evidence, 750).status == C.ROUTE_AUTO
    assert _route(evidence, 720).status == C.ROUTE_AUTO
    assert _route(evidence, 719).status == C.ROUTE_REVIEW
    assert _route(evidence, 580).status == C.ROUTE_REVIEW
    assert _route(evidence, 579).status == C.ROUTE_DECLINE


def test_route_on_pd_not_score(evidence):
    evidence["application"]["requested_amount"] = 400.0  # within the exposure caps
    rec = compute_features(evidence)
    r = lambda pd: route(rec, 400, 95.0, True, p_default=pd)  # score ignored when PD is known
    assert r(C.AUTO_APPROVAL_MAX_PD).status == C.ROUTE_AUTO
    assert r(C.AUTO_APPROVAL_MAX_PD + 0.001).status == C.ROUTE_REVIEW
    assert (C.AUTO_APPROVAL_MAX_PD, C.DECLINE_MIN_PD) == (0.06, 0.15)
    assert r(C.DECLINE_MIN_PD).status == C.ROUTE_REVIEW  # PD <= 15% -> referral
    assert "human-in-the-loop" in r(C.DECLINE_MIN_PD).reasons[-1]
    assert r(C.DECLINE_MIN_PD + 0.001).status == C.ROUTE_DECLINE


def test_break_even_pd_from_economics():
    m, lgd = C.NET_MARGIN_ON_GOOD_LOAN, C.LOSS_GIVEN_DEFAULT
    # At break-even, expected gain on goods equals expected loss on bads.
    assert (1 - C.BREAK_EVEN_PD) * m == pytest.approx(C.BREAK_EVEN_PD * lgd)


@pytest.mark.parametrize("status", ["pending", "withdrawn"])
def test_consent_blocks(evidence, status):
    evidence["application"]["consent_status"] = status
    d = _route(evidence)
    assert d.status == C.ROUTE_BLOCKED and d.automated_scoring_stopped


@pytest.mark.parametrize(
    "key, value",
    [("watchlist_hit", True), ("duplicate_identity", True), ("duplicate_device", True), ("identity_conflict", True), ("name_match", 0.1), ("national_id_match", 0.6)],
)
def test_identity_and_fraud_gates_force_review(evidence, key, value):
    evidence["identity"][key] = value
    d = _route(evidence, 800)
    assert d.status == C.ROUTE_REVIEW


def test_dti_declines(evidence):
    evidence["application"]["existing_monthly_obligations"] = 150.0  # 50% of 300
    assert _route(evidence, 800).status == C.ROUTE_DECLINE


def test_low_confidence_reviews(evidence):
    assert _route(evidence, 800, conf=79.9).status == C.ROUTE_REVIEW


def test_hunhu_missing_reviews(evidence):
    evidence["hunhu"] = {"status": "unavailable"}
    d = _route(evidence, 800)
    assert d.status == C.ROUTE_REVIEW
    assert any("Hunhu" in r for r in d.reasons)


def test_unverifiable_affordability_reviews(evidence):
    evidence["digital_money"] = {"status": "outage"}
    assert _route(evidence, 800).status == C.ROUTE_REVIEW


def test_all_triggered_gates_are_reported(evidence):
    evidence["identity"]["watchlist_hit"] = True
    evidence["application"]["existing_monthly_obligations"] = 150.0
    d = _route(evidence, 500, conf=50)
    assert d.status == C.ROUTE_REVIEW  # watchlist outranks DTI
    assert len(d.reasons) >= 4
