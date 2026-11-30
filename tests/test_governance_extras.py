"""Reason codes, champion/challenger, drift monitoring and explanation stability."""
import numpy as np
import pytest

from intelliscore import config as C
from intelliscore import evaluation as E
from intelliscore.adverse_action import adverse_action
from intelliscore.engine import IntelliScoreEngine, ScoreCalibration, challenger_arm
from intelliscore.monitoring import (
    assessment_columns,
    drift_report,
    fit_drift_reference,
    ks_from_quantiles,
)


# ------------------------------------------------------------ reason codes
def _factor(feature, pts, status="verified"):
    return {"feature": feature, "contribution_points": pts, "quality_status": status}


def test_no_notice_for_auto_approval():
    assert adverse_action(C.ROUTE_AUTO, [], [_factor("dti", -20)]) is None


def test_reason_codes_policy_first_deduplicated_and_capped():
    factors = [
        _factor("utility_on_time_rate", -12), _factor("utility_missed_rate", -10),  # same code R02
        _factor("airtime_cadence", -8), _factor("tenure_months", -6), _factor("expense_buffer", -5),
        _factor("inflow_diversity", -4), _factor("kyc_match_score", +9), _factor("network_stability", -0.2),
    ]
    out = adverse_action(C.ROUTE_DECLINE, ["debt-to-income 55% exceeds 40%"], factors)
    codes = [c["code"] for c in out["reason_codes"]]
    assert codes[0] == "R18" and out["reason_codes"][0]["basis"] == "policy rule"
    assert len(codes) == C.REASON_CODE_MAX and len(set(codes)) == len(codes)
    assert codes[1:] == ["R02", "R07"]  # most negative first, R02 once, capped at 3
    assert "correct" in out["consumer_rights"] and "review" in out["consumer_rights"]
    assert all(c["what_you_can_do"] for c in out["reason_codes"])


def test_missing_evidence_is_not_reported_as_bad_behaviour():
    out = adverse_action(C.ROUTE_REVIEW, [], [_factor("utility_regularity", -15, status="imputed")])
    rc = out["reason_codes"][0]
    assert rc["code"] == "R19" and rc["basis"] == "missing evidence"
    assert "not verified" in rc["detail"]


def test_engine_attaches_notice_when_not_auto(evidence):
    evidence["application"]["existing_monthly_obligations"] = 150.0  # DTI gate -> decline
    out = IntelliScoreEngine().assess(evidence)
    assert out["routing"] == C.ROUTE_DECLINE
    assert out["adverse_action"]["reason_codes"][0]["code"] == "R18"


# ------------------------------------------------------ champion/challenger
def test_challenger_arm_is_deterministic_and_near_target_share():
    ids = [f"APP-{i:06d}" for i in range(20000)]
    arms = [challenger_arm(i) for i in ids]
    assert arms == [challenger_arm(i) for i in ids]
    share = arms.count("challenger") / len(arms)
    assert abs(share - C.CHALLENGER_SHARE) < 0.01


def test_champion_only_without_challenger_model(evidence):
    out = IntelliScoreEngine().assess_champion_challenger(evidence)
    assert out["score_mode"] == C.CHAMPION_MODE
    assert out["champion_challenger"]["shadow"] is None


# ------------------------------------------------------------------- drift
def test_psi_and_ks_detect_shift_but_not_resample():
    rng = np.random.default_rng(0)
    ref = fit_drift_reference({"x": rng.normal(0, 1, 5000)}, version="t")
    same = drift_report(ref, {"x": rng.normal(0, 1, 3000)})["columns"][0]
    moved = drift_report(ref, {"x": rng.normal(0.8, 1, 3000)})["columns"][0]
    assert same["status"] == "stable" and same["psi"] < 0.05 and same["ks"] < 0.05
    assert moved["status"] == "investigate" and moved["ks"] > 0.25


def test_rounded_engine_output_does_not_fake_drift():
    rng = np.random.default_rng(4)
    vals = rng.choice([100.0, 500 / 6, 200 / 3, 50.0], size=4000, p=[0.5, 0.3, 0.15, 0.05])
    ref = fit_drift_reference({"x": vals}, version="t")
    row = drift_report(ref, {"x": np.round(vals, 4)})["columns"][0]  # engine rounds to 4 dp
    assert row["psi"] < 0.001


def test_ks_from_quantiles_matches_true_ks():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 20000)
    q = np.quantile(a, np.linspace(0, 1, 101))
    b = rng.normal(0.5, 1, 20000)
    # true two-sample KS for N(0,1) vs N(0.5,1) is about 0.197
    assert ks_from_quantiles(q, b) == pytest.approx(0.197, abs=0.02)


def test_missing_rate_and_context_columns():
    rng = np.random.default_rng(2)
    ref = fit_drift_reference({"x": rng.normal(0, 1, 2000), "macro_stress_index": np.full(2000, 3.0)}, version="t")
    x = rng.normal(0, 1, 1000)
    x[:500] = np.nan
    rep = drift_report(ref, {"x": x, "macro_stress_index": np.full(1000, 9.0)})
    row = {r["column"]: r for r in rep["columns"]}
    assert row["x"]["missing_rate_now"] == pytest.approx(0.5)
    assert row["macro_stress_index"]["status"] == "context"
    assert "macro_stress_index" not in rep["alerts"] and "macro_stress_index" in rep["context_shift"]


def test_assessment_columns_from_engine_output(evidence):
    cal = ScoreCalibration(a=0.012, b=-5.0, version="t")
    out = IntelliScoreEngine(baseline_calibration=cal).assess(evidence)
    cols = assessment_columns([out])
    assert cols["repayment_score@A"][0] == out["repayment_score"]
    assert set(C.FEATURE_NAMES) <= set(cols)


# --------------------------------------------------- explanation stability
def test_kendalls_w_bounds():
    items = np.arange(10, dtype=float)
    assert E.kendalls_w(np.vstack([items] * 4)) == pytest.approx(1.0)
    assert E.kendalls_w(np.vstack([items, items[::-1]])) == pytest.approx(0.0)


def test_explanation_stability_summary():
    rng = np.random.default_rng(3)
    base = rng.normal(0, 1, (50, 12))
    seeds = [base + rng.normal(0, 0.05, base.shape) for _ in range(4)]
    es = E.explanation_stability(seeds, [f"f{i}" for i in range(12)])
    assert es["per_applicant_w_mean"] > 0.95 and es["global_importance_w"] > 0.9
    noisy = [rng.normal(0, 1, base.shape) for _ in range(4)]
    assert E.explanation_stability(noisy, [f"f{i}" for i in range(12)])["per_applicant_w_mean"] < E.EXPLANATION_W_MIN


# ------------------------------------- policy memos (FLPFI 2023) controls
from intelliscore.engine import loan_disclosure  # noqa: E402
from intelliscore.features import amortised_repayment, amount_for_repayment, compute_features  # noqa: E402
from intelliscore.routing import route  # noqa: E402


def _route(evidence, p_default):
    rec = compute_features(evidence)
    return rec, route(rec, 700, 90.0, True, p_default=p_default)


def test_fraud_flags_route_to_review_but_do_not_lower_the_score(evidence):
    """Shifa (2023): a linked device often marks a fraud victim, so it is a gate, not a score input."""
    engine = IntelliScoreEngine()
    clean = engine.assess(evidence)
    evidence["identity"]["duplicate_device"] = True
    flagged = engine.assess(evidence)
    assert flagged["repayment_score"] == clean["repayment_score"]
    assert flagged["routing"] == C.ROUTE_REVIEW
    assert any(r.startswith("fraud risk") for r in flagged["routing_reasons"])
    assert not set(C.SECURITY_GATE_FEATURES) & set(C.SUBSCORE_BY_FEATURE)
    from intelliscore.model import MODEL_FEATURES

    assert not set(C.SECURITY_GATE_FEATURES) & set(MODEL_FEATURES)


def test_amount_for_repayment_inverts_amortisation():
    for amount, term in ((600.0, 6), (1500.0, 12), (90.0, 3)):
        assert amount_for_repayment(amortised_repayment(amount, term), term) == pytest.approx(amount)
    assert amount_for_repayment(-5.0, 6) == 0.0


def test_dsti_cap_blocks_auto_approval_only(evidence):
    """Cruz (2023): no automated approval above 50% income commitment; the cap never declines by itself."""
    evidence["application"]["requested_amount"] = 400.0  # repayment ~74: DSTI ~35%, 26% of mean inflow
    rec, ok = _route(evidence, 0.02)
    assert rec.raw["post_loan_dsti"] < C.AUTO_APPROVAL_MAX_DSTI and ok.status == C.ROUTE_AUTO
    assert rec.raw["repayment_to_inflow"] < C.AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW

    evidence["application"]["requested_amount"] = 800.0  # repayment ~148 -> ~59%
    rec, capped = _route(evidence, 0.02)
    assert rec.raw["post_loan_dsti"] > C.AUTO_APPROVAL_MAX_DSTI
    assert capped.status == C.ROUTE_REVIEW
    assert any(r.startswith("post-loan debt service") for r in capped.reasons)
    assert any(r.startswith("exposure:") for r in capped.reasons)
    assert "reduce exposure to at most" in capped.reasons[-1]
    # Each suggested amount really sits at its cap; the offer is the smaller one.
    rep = amortised_repayment(rec.raw["max_amount_within_dsti_cap"], 6)
    assert (30.0 + rep) / 300.0 * 100 == pytest.approx(C.AUTO_APPROVAL_MAX_DSTI, abs=0.01)
    mean_in = (11 * 300.0 + 100.0) / 12
    rep = amortised_repayment(rec.raw["max_amount_within_inflow_cap"], 6)
    assert rep / mean_in * 100 == pytest.approx(C.AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW, abs=0.01)
    offer = min(rec.raw["max_amount_within_dsti_cap"], rec.raw["max_amount_within_inflow_cap"])
    assert f"{offer:,.0f}" in capped.reasons[-1]

    _, bad = _route(evidence, 0.60)
    assert bad.status == C.ROUTE_DECLINE  # a PD decline stays a decline

    out = adverse_action(capped.status, capped.reasons, [])
    assert out["reason_codes"][0]["code"] == "R18"


def test_loan_disclosure_terms_and_warning(evidence):
    d = loan_disclosure(compute_features(evidence))
    assert d["explicit_acceptance_required"] and d["term_months"] == 6
    assert d["total_repayable"] == pytest.approx(d["monthly_repayment"] * 6, abs=0.05)
    assert d["total_cost_of_credit"] == pytest.approx(d["total_repayable"] - 600.0, abs=0.01)
    assert len(d["warnings"]) == 1  # DSTI ~47% is above the 30% warning line, below the 50% cap
    out = IntelliScoreEngine().assess(evidence)
    assert out["loan_disclosure"]["monthly_repayment"] == d["monthly_repayment"]


def test_drift_audit_endpoint(tmp_path, monkeypatch, evidence):
    import importlib

    from fastapi.testclient import TestClient

    import intelliscore.api as api
    from intelliscore.monitoring import save_reference

    monkeypatch.setenv("INTELLISCORE_ARTIFACTS", str(tmp_path / "none"))
    monkeypatch.setenv("INTELLISCORE_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("INTELLISCORE_DATA", str(tmp_path / "no-data"))
    importlib.reload(api)
    client = TestClient(api.app)
    assert client.get("/v1/governance/drift-audit").status_code == 503

    outs = []
    for i in range(3):
        evidence["application"]["application_id"] = f"APP-D{i}"
        outs.append(client.post("/v1/assess?mode=A", json=evidence).json())
    art = tmp_path / "art"
    art.mkdir()
    save_reference(fit_drift_reference(assessment_columns(outs), version="t"), art / "drift_reference.json")
    monkeypatch.setattr(api, "ARTIFACTS", art)
    assert client.get("/v1/governance/drift-audit").json()["status"] == "INSUFFICIENT_DATA"
    rep = client.get("/api/v1/governance/drift-audit?min_n=3").json()
    assert rep["status"] == "STABLE" and rep["n_assessments"] == 3 and rep["alerts"] == []


def test_drift_status_bands():
    """PSI < 0.10 STABLE, 0.10-0.25 MODERATE_DRIFT_WARNING, > 0.25 SIGNIFICANT_DRIFT_RETRAIN_REQUIRED."""
    from intelliscore.api import DRIFT_STATUS
    from intelliscore.monitoring import psi_from_shares, status_of

    assert [DRIFT_STATUS[status_of(x)] for x in (0.05, 0.10, 0.25, 0.26)] == [
        "STABLE", "MODERATE_DRIFT_WARNING", "MODERATE_DRIFT_WARNING", "SIGNIFICANT_DRIFT_RETRAIN_REQUIRED"]
    e, a = np.array([0.5, 0.5]), np.array([0.7, 0.3])
    assert psi_from_shares(e, a) == pytest.approx(0.2 * np.log(0.7 / 0.5) - 0.2 * np.log(0.3 / 0.5))


def test_new_line_is_a_security_check_not_a_score_penalty(evidence):
    from intelliscore.baseline import score_baseline
    from intelliscore.normalise import ReferenceProfile

    evidence["application"]["requested_amount"] = 400.0
    rec = compute_features(evidence)
    old = score_baseline(rec, ReferenceProfile()).unrounded_score
    rec.values["tenure_months"] = 0.0  # line activated days ago
    assert score_baseline(rec, ReferenceProfile()).unrounded_score == pytest.approx(old)
    dec = route(rec, 700, 95.0, True, p_default=0.02)
    assert dec.status == C.ROUTE_REVIEW
    assert any(r.startswith("security check") for r in dec.reasons)
    assert adverse_action(dec.status, dec.reasons, [])["reason_codes"][0]["code"] == "R11"


def test_pd_scale_identical_for_both_modes():
    """The same PD gives the same score whichever mode produced it."""
    from intelliscore.model import ModeBModel  # noqa: F401  (Mode B maps margin -> PD -> this function)

    for pd in (0.01, 0.05, 0.15):
        s = C.score_from_pd(pd)
        assert C.pd_from_score(s) == pytest.approx(pd)
    assert C.min_score_for_pd(0.05) == 573 and C.min_score_for_pd(0.15) == 538
    assert C.min_score_for_pd(C.AUTO_APPROVAL_MAX_PD) == 567


def test_rural_disparate_impact_ratio_at_least_four_fifths():
    """DIR = auto-approval rate rural / urban >= 0.80, on the last training run's out-of-time windows."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "artifacts" / "evaluation.json"
    if not path.exists():
        pytest.skip("run `python -m intelliscore.cli train` first")
    res = json.loads(path.read_text())
    for mode, rows in res["fairness"]["region"].items():
        rural = next(r for r in rows if r["region"] == "rural")
        assert rural["adverse_impact_ratio"] >= C.FAIRNESS_MIN_ADVERSE_IMPACT_RATIO, mode
