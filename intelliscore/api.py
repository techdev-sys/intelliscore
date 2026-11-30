"""Versioned HTTP API - drop-in replacement for the IntelliScore UI's mock score generator.

    GET  /v1/health
    GET  /v1/versions
    POST /v1/assess?mode=A|B|CC                   body: evidence JSON (CC = champion/challenger)
    POST /v1/assessments/{application_id}/override  body: {officer_id, decision, reason}
    GET  /v1/assessments/{application_id}/audit
    GET  /v1/governance/drift-audit                 PSI/KS of logged live assessments vs training
         (alias /api/v1/governance/drift-audit)
    GET  /v1/people/lookup?national_id=&name=       find an applicant
    GET  /v1/people/samples?dataset=test&n=6         example people to try
    GET  /v1/people/{application_id}/report?mode=A|B person report with pillar narratives
    GET  /                                           officer lookup page
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config as C
from .audit import AuditLog
from .engine import IntelliScoreEngine
from .monitoring import assessment_columns, drift_report, load_reference
from .people import PeopleStore

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.environ.get("INTELLISCORE_ARTIFACTS", ROOT / "artifacts"))
AUDIT_PATH = Path(os.environ.get("INTELLISCORE_AUDIT_LOG", ARTIFACTS / "audit_log.jsonl"))
DATA_DIR = Path(os.environ.get("INTELLISCORE_DATA", ROOT / "data" / "synthetic"))
WEB = Path(__file__).resolve().parent / "web"

app = FastAPI(title="IntelliScore", version="1.0.0")
engine = IntelliScoreEngine.from_artifacts(ARTIFACTS) if ARTIFACTS.exists() else IntelliScoreEngine()
audit = AuditLog(AUDIT_PATH)
people = PeopleStore(DATA_DIR) if (DATA_DIR / "people.sqlite").exists() else None


def _people() -> PeopleStore:
    if people is None:
        raise HTTPException(status_code=503, detail="No people store - run `python -m intelliscore.cli generate` first")
    return people


class Override(BaseModel):
    officer_id: str
    decision: str
    reason: str


@app.get("/v1/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "modes": engine.available_modes}


@app.get("/v1/versions")
def versions() -> dict[str, Any]:
    return {
        "feature_schema_version": C.FEATURE_SCHEMA_VERSION,
        "policy_version": C.POLICY_VERSION,
        "baseline_model_version": C.BASELINE_MODEL_VERSION,
        "reference_profile_version": engine.profile.version,
        "mode_b": None
        if engine.mode_b is None
        else {k: engine.mode_b.meta[k] for k in ("model_version", "training_data_version", "calibration_version")},
        "mode_a_calibration_version": engine.baseline_calibration.version if engine.baseline_calibration else None,
    }


@app.post("/v1/assess")
def assess(evidence: dict[str, Any] = Body(...), mode: str = Query("A", pattern="^([ABab]|[Cc][Cc])$")) -> dict[str, Any]:
    """mode=A or B scores with that mode; mode=CC uses champion/challenger routing."""
    try:
        result = engine.assess_champion_challenger(evidence) if mode.upper() == "CC" else engine.assess(evidence, mode=mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    audit.log_assessment(result)
    return result


@app.post("/v1/assessments/{application_id}/override")
def override(application_id: str, body: Override) -> dict[str, Any]:
    try:
        return audit.log_override(application_id, body.officer_id, body.decision, body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/v1/assessments/{application_id}/audit")
def audit_trail(application_id: str) -> list[dict[str, Any]]:
    return [
        e
        for e in audit.entries()
        if e.get("application_id") == application_id
        or (e["event"] == "assessment" and e["assessment"]["application_id"] == application_id)
    ]


DRIFT_MIN_ASSESSMENTS = 200  # PSI on fewer applications is mostly noise


DRIFT_STATUS = {"stable": "STABLE", "monitor": "MODERATE_DRIFT_WARNING", "investigate": "SIGNIFICANT_DRIFT_RETRAIN_REQUIRED"}


@app.get("/v1/governance/drift-audit")
@app.get("/api/v1/governance/drift-audit", include_in_schema=False)
def drift_audit(min_n: int = Query(DRIFT_MIN_ASSESSMENTS, ge=1)) -> dict[str, Any]:
    """Population drift of live traffic: the latest logged assessment per application
    is compared with the training reference. Overall status is the worst column:
    STABLE (all PSI < 0.10), MODERATE_DRIFT_WARNING (some 0.10 <= PSI <= 0.25),
    SIGNIFICANT_DRIFT_RETRAIN_REQUIRED (some PSI > 0.25). Economy-wide context
    columns (macro stress) are reported but never set the status."""
    ref_path = ARTIFACTS / "drift_reference.json"
    if not ref_path.exists():
        raise HTTPException(status_code=503, detail="No drift reference - run `python -m intelliscore.cli train` first")
    latest: dict[str, dict[str, Any]] = {}
    for e in audit.entries():
        if e["event"] == "assessment":
            latest[e["assessment"]["application_id"]] = e["assessment"]
    if len(latest) < min_n:
        return {"status": "INSUFFICIENT_DATA", "n_assessments": len(latest), "min_n": min_n}
    rep = drift_report(load_reference(ref_path), assessment_columns(list(latest.values())))
    worst = "investigate" if rep["alerts"] else "monitor" if rep["watch"] else "stable"
    for row in rep["columns"]:
        if row["status"] in DRIFT_STATUS:
            row["status"] = DRIFT_STATUS[row["status"]]
    return {"status": DRIFT_STATUS[worst], "n_assessments": len(latest), **rep}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/v1/people/lookup")
def people_lookup(national_id: str = "", name: str = "") -> dict[str, Any]:
    return _people().lookup(national_id=national_id, name=name)


@app.get("/v1/people/samples")
def people_samples(dataset: str = Query("test", pattern="^(train|test|unlabelled|excluded)$"), n: int = Query(6, ge=1, le=30)) -> list[dict[str, Any]]:
    return _people().samples(dataset, n)


@app.get("/v1/people/{application_id}/report")
def people_report(application_id: str, mode: str = Query("A", pattern="^[ABab]$")) -> dict[str, Any]:
    if mode.upper() == "B" and engine.mode_b is None:
        raise HTTPException(status_code=422, detail="Mode B is not trained yet - run `python -m intelliscore.cli train`")
    report = _people().report(application_id, engine, mode=mode)
    if report is None:
        raise HTTPException(status_code=404, detail=f"no applicant {application_id}")
    audit.log_assessment(report["assessment"])
    report["available_modes"] = engine.available_modes
    report["score_bands"] = [{"label": l, "lo": lo, "hi": hi} for l, lo, hi in reversed(C.score_bands())]
    return report
