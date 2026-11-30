import importlib
import json

import numpy as np
import pandas as pd
import pytest

from intelliscore import config as C
from intelliscore.engine import IntelliScoreEngine
from intelliscore.model import MODEL_FEATURES, ModeBModel, model_row, monotone_constraints
from intelliscore.baseline import score_baseline
from intelliscore.features import compute_features
from intelliscore.normalise import ReferenceProfile
from intelliscore.pipeline import assign_splits
from intelliscore.synthetic import SyntheticGenerator

FACTOR_FIELDS = {
    "feature", "pillar", "raw_value", "normalised_value", "contribution_points",
    "source", "observation_window", "source_timestamp", "quality_status", "reason",
}


# ------------------------------------------------------------------ engine
def test_assessment_contract(evidence):
    out = IntelliScoreEngine().assess(evidence, evaluated_at="2025-06-15T10:00:00Z")
    for key in ("application_id", "model_version", "repayment_score", "probability_of_repayment", "probability_of_default",
                "confidence", "pillars", "routing", "top_positive_factors", "top_negative_factors", "data_quality", "audit"):
        assert key in out
    assert set(out["pillars"]) == set(C.PILLARS)
    for f in out["explanation"]["factors"]:
        assert FACTOR_FIELDS <= set(f)
    for k in ("consent_timestamp", "evaluated_at", "feature_schema_version", "input_hash", "model_version", "training_data_version", "calibration_version"):
        assert k in out["audit"]
    assert out["probability_of_repayment"] is None  # Mode A has no probability without labelled calibration
    assert out["confidence"] == 90.0  # -10 for no calibration
    exp = out["explanation"]
    assert exp["sum_of_contributions"] == pytest.approx(exp["unrounded_score"] - exp["reference_score"], abs=0.05)
    json.dumps(out)  # serialisable


def test_deterministic_and_hashed(evidence):
    e = IntelliScoreEngine()
    a = e.assess(evidence, evaluated_at="t")
    b = e.assess(evidence, evaluated_at="t")
    assert a == b
    evidence["application"]["requested_amount"] = 601.0
    assert e.assess(evidence, evaluated_at="t")["audit"]["input_hash"] != a["audit"]["input_hash"]


def test_blocked_has_no_score(evidence):
    evidence["application"]["consent_status"] = "pending"
    out = IntelliScoreEngine().assess(evidence)
    assert out["routing"] == C.ROUTE_BLOCKED and out["repayment_score"] is None


def test_critical_identity_missing_stops_scoring(evidence):
    evidence["identity"] = {"status": "outage"}
    out = IntelliScoreEngine().assess(evidence)
    assert out["routing"] == C.ROUTE_REVIEW and out["repayment_score"] is None and out["automated_scoring_stopped"]


# ------------------------------------------------------------------ Mode B
@pytest.fixture(scope="module")
def small_data():
    rows, ys = [], []
    for ev, o, _, _ in SyntheticGenerator(seed=3).generate(2500):
        if ev["application"]["consent_status"] != "confirmed":
            continue
        rec = compute_features(ev)
        if rec.critical_missing:
            continue
        rows.append(model_row(rec, score_baseline(rec, ReferenceProfile())))
        ys.append(1 if (o["max_dpd"] if o["max_dpd"] is not None else 0) < 30 else 0)
    return np.array(rows, dtype=float), np.array(ys)


def _train(X, y, seed=42):
    n = len(y)
    a, b = int(n * 0.6), int(n * 0.8)
    return ModeBModel.train(X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:], training_data_version="test", num_boost_round=200, seed=seed)


@pytest.fixture(scope="module")
def small_model(small_data):
    X, y = small_data
    return _train(X, y), X


def test_treeshap_explanations_concordant_across_seeds(small_data):
    """Kendall's W of per-applicant TreeSHAP feature rankings over 3 seeds >= 0.85."""
    from intelliscore import evaluation as E

    X, y = small_data
    rows = X[-300:]
    contribs = [_train(X, y, seed=s).shap(rows)[0] for s in (1, 2, 3)]
    es = E.explanation_stability(contribs, list(MODEL_FEATURES))
    assert es["per_applicant_w_mean"] >= E.EXPLANATION_W_MIN == 0.85


def test_mode_b_scoring_latency_under_two_seconds(small_model, evidence):
    import time

    model, _ = small_model
    engine = IntelliScoreEngine(mode_b=model)
    engine.assess(evidence, mode="B")  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        out = engine.assess(evidence, mode="B")
    assert (time.perf_counter() - t0) / 5 < 2.0
    assert len(out["adverse_reason_codes"]) <= C.REASON_CODE_MAX == 3


def test_mode_a_calibrated_shares_scale_and_reconciles(evidence):
    from intelliscore.engine import ScoreCalibration

    evidence["application"]["requested_amount"] = 400.0  # within the exposure caps
    cal = ScoreCalibration(a=0.012, b=-5.0, version="test")
    out = IntelliScoreEngine(baseline_calibration=cal).assess(evidence)
    p = out["probability_of_repayment"]
    assert p is not None and out["score_scale"] == C.SCALE_VERSION
    exp = out["explanation"]
    assert out["repayment_score"] == round(exp["unrounded_score"])
    assert C.pd_from_score(exp["unrounded_score"]) == pytest.approx(1 - p, abs=1e-4)
    assert exp["sum_of_contributions"] == pytest.approx(exp["unrounded_score"] - exp["reference_score"], abs=0.05)
    # Reasons quote the calibrated points, not the index points.
    f = max(exp["factors"], key=lambda f: abs(f["contribution_points"]))
    assert f"({f['contribution_points']:+.1f} pts)" in f["reason"]
    # The same PD gives the same route whichever mode produced it.
    assert out["routing_reasons"][-1].startswith(f"PD {1 - p:.1%}")


def test_score_scale_is_pdo():
    assert (C.SCALE_ANCHOR_SCORE, C.SCALE_ANCHOR_ODDS, C.SCALE_PDO) == (600, 50.0, 20.0)
    assert C.score_from_pd(1 / 51) == pytest.approx(600)  # 50:1 odds
    assert C.score_from_pd(1 / 101) == pytest.approx(620, abs=0.5)  # ~100:1 -> +20 points
    odds = lambda pd: (1 - pd) / pd
    s1 = C.score_from_pd(0.10)
    pd2 = 1 / (1 + 2 * odds(0.10))  # odds doubled
    assert C.score_from_pd(pd2) - s1 == pytest.approx(C.SCALE_PDO)
    assert C.pd_from_score(C.score_from_pd(0.07)) == pytest.approx(0.07)
    bands = C.score_bands()
    assert bands[0][2] == C.SCORE_MAX and bands[-1][1] == C.SCORE_MIN
    assert all(a[1] == b[2] + 1 for a, b in zip(bands, bands[1:]))  # contiguous
    assert C.pd_from_score(C.min_score_for_pd(C.AUTO_APPROVAL_MAX_PD)) <= C.AUTO_APPROVAL_MAX_PD


def test_monotone_vector_matches_features():
    assert len(monotone_constraints()) == len(MODEL_FEATURES)


def test_mode_b_shap_reconciles(small_model, evidence):
    model, _ = small_model
    out = IntelliScoreEngine(mode_b=model).assess(evidence, mode="B")
    exp = out["explanation"]
    assert exp["sum_of_contributions"] == pytest.approx(exp["unrounded_score"] - exp["reference_score"], abs=0.05)
    # Calibration must be strictly increasing, or flat steps silently zero every factor.
    assert abs(exp["unrounded_score"] - exp["reference_score"]) > 0.5
    assert sum(abs(f["contribution_points"]) for f in exp["factors"]) > 1.0
    assert out["probability_of_repayment"] + out["probability_of_default"] == pytest.approx(1.0)
    # Shared log-odds scale: the score is a fixed function of the probability.
    p = out["probability_of_repayment"]
    assert out["repayment_score"] == round(exp["unrounded_score"])
    assert C.pd_from_score(exp["unrounded_score"]) == pytest.approx(1 - p, abs=1e-4)
    assert out["score_scale"] == C.SCALE_VERSION
    assert out["audit"]["calibration_version"].startswith("platt-")
    assert {f["pillar"] for f in exp["factors"]} >= set(C.PILLARS)


def test_mode_b_save_load_roundtrip(small_model, tmp_path):
    model, X = small_model
    model.save(tmp_path)
    loaded = ModeBModel.load(tmp_path)
    np.testing.assert_allclose(model.predict_repay(X[:50]), loaded.predict_repay(X[:50]))
    assert loaded.meta["model_version"] == model.meta["model_version"]


def test_monotone_direction_respected(small_model):
    model, X = small_model
    i = MODEL_FEATURES.index("dti")
    row = np.nanmedian(X, axis=0).reshape(1, -1)
    preds = []
    for dti in (0, 10, 20, 40, 80):
        r = row.copy()
        r[0, i] = dti
        preds.append(float(model.booster.predict(model._dmatrix(r))[0]))
    assert all(a >= b - 1e-9 for a, b in zip(preds, preds[1:]))  # higher DTI never raises P(repay)


# -------------------------------------------------------------- governance
def test_no_prohibited_features():
    assert not [f for f in MODEL_FEATURES if C.is_prohibited_feature(f)]
    assert C.is_prohibited_feature("applicant_age_years")
    assert C.is_prohibited_feature("home_region")
    assert not C.is_prohibited_feature("inflow_month_coverage")


def test_audit_groups_never_in_evidence():
    for ev, _, group, _ in SyntheticGenerator(seed=5).generate(50):
        text = json.dumps(ev)
        assert '"region"' not in text and '"sex"' not in text and '"segment"' not in text
        assert group["region"] in ("urban", "rural")


def test_household_split_rule():
    df = pd.DataFrame(
        {
            "application_id": ["a", "b", "c", "d"],
            "household_id": ["H1", "H1", "H2", "H3"],
            "application_date": ["2024-01-01", "2025-05-01", "2025-05-01", "2025-11-01"],
        }
    )
    out = assign_splits(df).set_index("application_id")
    assert out.loc["a", "split"] == "train" and out.loc["b", "dropped_entity_overlap"]
    assert not out.loc["c", "dropped_entity_overlap"] and out.loc["d", "split"] == "monitoring"


def test_synthetic_is_reproducible_and_labels_only_matured():
    a = list(SyntheticGenerator(seed=11).generate(30))
    b = list(SyntheticGenerator(seed=11).generate(30))
    assert [x[0] for x in a] == [x[0] for x in b]
    for _, o, _, _ in a:
        if o["labelled"]:
            assert o["performance_end"] <= "2026-09-30" and o["repaid_on_time"] in (0, 1)
        else:
            assert o["repaid_on_time"] is None


# --------------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("INTELLISCORE_ARTIFACTS", str(tmp_path / "none"))
    monkeypatch.setenv("INTELLISCORE_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("INTELLISCORE_DATA", str(tmp_path / "no-data"))
    import intelliscore.api as api

    importlib.reload(api)
    return TestClient(api.app)


def test_api_assess_override_audit(client, evidence):
    assert client.get("/v1/health").json()["modes"] == ["A"]
    r = client.post("/v1/assess?mode=A", json=evidence)
    assert r.status_code == 200
    app_id = r.json()["application_id"]
    assert client.post("/v1/assess?mode=B", json=evidence).status_code == 422  # no model loaded
    bad = client.post(f"/v1/assessments/{app_id}/override", json={"officer_id": "OFF-1", "decision": "APPROVED", "reason": "ok"})
    assert bad.status_code == 422  # reason too short
    good = client.post(
        f"/v1/assessments/{app_id}/override",
        json={"officer_id": "OFF-1", "decision": "APPROVED", "reason": "Verified payslips in branch; income confirmed."},
    )
    assert good.status_code == 200 and good.json()["original_routing"] == r.json()["routing"]
    assert client.post("/v1/assessments/NOPE/override", json={"officer_id": "x", "decision": "APPROVED", "reason": "long enough reason"}).status_code == 404
    trail = client.get(f"/v1/assessments/{app_id}/audit").json()
    assert [e["event"] for e in trail] == ["assessment", "officer_override"]
    cc = client.post("/v1/assess?mode=CC", json=evidence)
    assert cc.status_code == 200 and cc.json()["champion_challenger"]["decision_mode"] == C.CHAMPION_MODE
