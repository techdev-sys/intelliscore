"""IntelliScore engine: evidence in, one auditable assessment JSON out."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from .adverse_action import adverse_action
from .baseline import BaselineResult, score_baseline
from .explain import factor_reason, top_factors
from .features import FeatureRecord, compute_features
from .model import ModeBModel, feature_pillar, model_row
from .normalise import ReferenceProfile, clamp
from .routing import compute_confidence, route


@dataclass
class ScoreCalibration:
    """Platt map from the Mode A index score to the log-odds of repaying.

        ln(odds) = a * index_score + b

    Fitted on the labelled calibration window. Because it is linear in log-odds
    and the harmonised score scale is linear in log-odds too, every Mode A
    factor converts to calibrated score points by one constant
    (SCALE_FACTOR * a), so the additive explanation still reconciles exactly.
    Isotonic calibration is not used: its flat steps would zero the explanation.
    """

    a: float
    b: float
    version: str

    def log_odds(self, index_score: float) -> float:
        return self.a * index_score + self.b

    def p_repay(self, index_score: float) -> float:
        return float(1.0 / (1.0 + np.exp(-self.log_odds(index_score))))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"method": "platt", "a": self.a, "b": self.b, "version": self.version}))

    @classmethod
    def from_json(cls, path: str | Path) -> "ScoreCalibration":
        d = json.loads(Path(path).read_text())
        if d.get("method") != "platt":
            raise ValueError(f"{path}: outdated Mode A calibration format - re-run `python -m intelliscore.cli train`")
        return cls(float(d["a"]), float(d["b"]), d["version"])


_PTS = re.compile(r"\(([+-]?\d+(?:\.\d+)?) pts\)")


def _rescale_factor(f: dict[str, Any], k: float) -> dict[str, Any]:
    """Copy of a Mode A factor with its points (and the points in its reason) multiplied by k."""
    pts = f["contribution_points"] * k
    out = {**f, "contribution_points": round(pts, 3)}
    out["reason"] = _PTS.sub(f"({pts:+.1f} pts)", f["reason"])
    return out


def challenger_arm(application_id: str) -> str:
    """Deterministic arm: the same application always lands in the same arm."""
    h = int(hashlib.sha256(f"{C.CHALLENGER_SALT}:{application_id}".encode()).hexdigest()[:8], 16)
    return "challenger" if h / 0xFFFFFFFF < C.CHALLENGER_SHARE else "champion"


def input_hash(evidence: dict[str, Any]) -> str:
    canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


class IntelliScoreEngine:
    def __init__(
        self,
        profile: ReferenceProfile | None = None,
        mode_b: ModeBModel | None = None,
        baseline_calibration: ScoreCalibration | None = None,
    ):
        self.profile = profile or ReferenceProfile()
        self.mode_b = mode_b
        self.baseline_calibration = baseline_calibration

    @classmethod
    def from_artifacts(cls, directory: str | Path) -> "IntelliScoreEngine":
        d = Path(directory)
        profile = ReferenceProfile.from_json(d / "reference_profile.json") if (d / "reference_profile.json").exists() else None
        mode_b = ModeBModel.load(d) if (d / "mode_b_meta.json").exists() else None
        cal = ScoreCalibration.from_json(d / "baseline_calibration.json") if (d / "baseline_calibration.json").exists() else None
        return cls(profile, mode_b, cal)

    @property
    def available_modes(self) -> list[str]:
        return ["A", "B"] if self.mode_b else ["A"]

    # ------------------------------------------------------------------
    def assess(self, evidence: dict[str, Any], mode: str = "A", evaluated_at: str | None = None) -> dict[str, Any]:
        mode = mode.upper()
        if mode not in ("A", "B"):
            raise ValueError("mode must be 'A' or 'B'")
        if mode == "B" and self.mode_b is None:
            raise ValueError("Mode B requested but no trained model is loaded")
        evaluated_at = evaluated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = compute_features(evidence)

        stopped = record.consent_status != "confirmed" or bool(record.critical_missing)
        if stopped:
            decision = route(record, None, None, hunhu_available=False)
            return self._output(record, evidence, mode, evaluated_at, None, decision, None, None)

        baseline = score_baseline(record, self.profile)
        if mode == "B":
            scored = self._score_mode_b(record, baseline)
        else:
            scored = self._score_mode_a(baseline)
        p = scored["probability"]
        confidence = compute_confidence(record, calibrated=p is not None)
        decision = route(
            record, scored["score"], confidence.value, baseline.hunhu_available,
            p_default=None if p is None else 1.0 - p,
        )
        return self._output(record, evidence, mode, evaluated_at, baseline, decision, confidence, scored)

    # ------------------------------------------------------------------
    def assess_champion_challenger(self, evidence: dict[str, Any], evaluated_at: str | None = None) -> dict[str, Any]:
        """Decide with the champion, or with the challenger for its fixed share; run the other in shadow."""
        aid = evidence["application"]["application_id"]
        if self.mode_b is None:
            out = self.assess(evidence, C.CHAMPION_MODE, evaluated_at)
            out["champion_challenger"] = {"experiment": C.CHALLENGER_SALT, "arm": "champion", "decision_mode": C.CHAMPION_MODE,
                                          "shadow": None, "note": "challenger model not loaded"}
            return out
        arm = challenger_arm(aid)
        decide = C.CHALLENGER_MODE if arm == "challenger" else C.CHAMPION_MODE
        other = C.CHAMPION_MODE if arm == "challenger" else C.CHALLENGER_MODE
        out = self.assess(evidence, decide, evaluated_at)
        shadow = self.assess(evidence, other, out["audit"]["evaluated_at"])
        out["champion_challenger"] = {
            "experiment": C.CHALLENGER_SALT,
            "challenger_share": C.CHALLENGER_SHARE,
            "arm": arm,
            "decision_mode": decide,
            "shadow": {k: shadow[k] for k in ("score_mode", "model_version", "repayment_score", "probability_of_default", "routing")},
            "routes_agree": shadow["routing"] == out["routing"],
        }
        return out

    # ------------------------------------------------------------------
    def _score_mode_a(self, baseline: BaselineResult) -> dict[str, Any]:
        cal = self.baseline_calibration
        if cal is None:
            # No labelled calibration: publish the uncalibrated pillar index.
            score, p, factors = baseline.repayment_score, None, baseline.factors
            reference, unrounded, scale = baseline.reference_score, baseline.unrounded_score, "uncalibrated-mode-a-index"
        else:
            log_odds = cal.log_odds(baseline.unrounded_score)
            p = float(1.0 / (1.0 + np.exp(-log_odds)))
            unrounded = C.score_from_log_odds(log_odds)
            reference = C.score_from_log_odds(cal.log_odds(baseline.reference_score))
            k = C.SCALE_FACTOR * cal.a  # calibrated points per index point
            factors = [_rescale_factor(f, k) for f in baseline.factors]
            score = int(clamp(round(unrounded), C.SCORE_MIN, C.SCORE_MAX))
            scale = C.SCALE_VERSION
        return {
            "score": score,
            "probability": p,
            "factors": factors,
            "reference_score": reference,
            "unrounded_score": unrounded,
            "score_scale": scale,
            "mode_a_index_score": baseline.repayment_score,
            "versions": {
                "model_version": C.BASELINE_MODEL_VERSION,
                "training_data_version": self.profile.version,
                "calibration_version": self.baseline_calibration.version if self.baseline_calibration else None,
            },
            "explanation_method": "mode-A additive decomposition vs neutral applicant (all subscores 50)"
            + ("" if cal is None else ", converted to calibrated score points (linear in log-odds)"),
        }

    def _score_mode_b(self, record: FeatureRecord, baseline: BaselineResult) -> dict[str, Any]:
        assert self.mode_b is not None
        x = np.array([model_row(record, baseline)], dtype=float)
        ex = self.mode_b.explain_row(x)
        score = int(clamp(round(ex["unrounded_score"]), C.SCORE_MIN, C.SCORE_MAX))
        factors = []
        for name, pts in ex["points"].items():
            pillar = feature_pillar(name)
            if name.startswith("pillar_"):
                value = baseline.pillars[pillar]
                label = f"{pillar.capitalize()} pillar score"
                effect = "supports repayment" if pts > 0.05 else "weighs against repayment" if pts < -0.05 else "neutral"
                shown = "not available" if value is None else f"{value:.0f}/100"
                reason = f"{label}: {shown} - {effect} ({pts:+.1f} pts)"
                source, window, ts, status = "derived", "12m", record.application_timestamp, "derived"
                normalised = value
            else:
                spec = C.FEATURE_BY_NAME[name]
                value = record.values[name]
                reason = factor_reason(name, value, pts) if value is not None else (
                    f"{spec.label}: not verified - model's learned missing-value path ({pts:+.1f} pts)"
                )
                meta = record.sources.get(spec.source)
                source, window = spec.source, spec.window
                ts = meta.source_timestamp if meta else record.application_timestamp
                status = "missing" if value is None else ("stale" if meta and meta.stale else ("verified" if meta else "derived"))
                normalised = baseline.subscores.get(name)
            factors.append(
                {
                    "feature": name,
                    "pillar": pillar,
                    "raw_value": None if value is None else round(float(value), 4),
                    "normalised_value": None if normalised is None else round(float(normalised), 2),
                    "contribution_points": round(pts, 3),
                    "shap_log_odds": round(ex["shap_log_odds"][name], 5),
                    "source": source,
                    "observation_window": window,
                    "source_timestamp": ts,
                    "quality_status": status,
                    "reason": reason,
                }
            )
        meta = self.mode_b.meta
        return {
            "score": score,
            "probability": ex["p_repay"],
            "factors": factors,
            "reference_score": ex["baseline_score"],
            "score_scale": C.SCALE_VERSION,
            "unrounded_score": ex["unrounded_score"],
            "versions": {
                "model_version": meta["model_version"],
                "training_data_version": meta["training_data_version"],
                "calibration_version": meta["calibration_version"],
            },
            "explanation_method": "TreeSHAP log-odds contributions x SCALE_FACTOR x Platt slope (exact, linear)",
        }

    # ------------------------------------------------------------------
    def _output(self, record, evidence, mode, evaluated_at, baseline, decision, confidence, scored) -> dict[str, Any]:
        scored = scored or {}
        factors = scored.get("factors", [])
        pos, neg = top_factors(factors)
        p = scored.get("probability")
        by_pillar: dict[str, float] = {}
        for f in factors:
            by_pillar[f["pillar"]] = by_pillar.get(f["pillar"], 0.0) + f["contribution_points"]
        versions = scored.get("versions") or {
            "model_version": C.BASELINE_MODEL_VERSION if mode == "A" else (self.mode_b.meta["model_version"] if self.mode_b else None),
            "training_data_version": None,
            "calibration_version": None,
        }
        return {
            "application_id": record.application_id,
            "score_mode": mode,
            "score_scale": scored.get("score_scale"),
            "model_version": versions["model_version"],
            "repayment_score": scored.get("score"),
            "mode_a_index_score": scored.get("mode_a_index_score"),
            "probability_of_repayment": None if p is None else round(p, 4),
            "probability_of_default": None if p is None else round(1 - p, 4),
            "confidence": None if confidence is None else round(confidence.value, 1),
            "pillars": baseline.pillars if baseline else None,
            "effective_pillar_weights": baseline.effective_pillar_weights if baseline else None,
            "routing": decision.status,
            "routing_reasons": decision.reasons,
            "automated_scoring_stopped": decision.automated_scoring_stopped,
            "top_positive_factors": pos,
            "top_negative_factors": neg,
            "adverse_action": (aa := adverse_action(decision.status, decision.reasons, factors)),
            # Up to REASON_CODE_MAX plain-language reasons (policy gates first, then the
            # largest negative Mode A points / Mode B TreeSHAP attributions).
            "adverse_reason_codes": [] if aa is None else [f"{c['code']}: {c['reason']}" for c in aa["reason_codes"]],
            "loan_disclosure": loan_disclosure(record),
            "explanation": {
                "method": scored.get("explanation_method"),
                "reference_score": None if not scored else round(scored["reference_score"], 3),
                "unrounded_score": None if not scored else round(scored["unrounded_score"], 3),
                "sum_of_contributions": round(sum(f["contribution_points"] for f in factors), 3),
                "contributions_by_pillar": {k: round(v, 3) for k, v in sorted(by_pillar.items())},
                "factors": factors,
            },
            "data_quality": {
                "source_completeness": _r(record.values.get("source_completeness")),
                "source_freshness": _r(record.values.get("source_freshness")),
                "conflict_rate": _r(record.values.get("conflict_rate")),
                "quality_multiplier": round(baseline.quality_multiplier, 4) if baseline else None,
                "conflicts": record.conflicts,
                "stale_sources": record.stale_sources,
                "missing_fields": record.missing_features,
                "imputed_fields": baseline.imputed if baseline else [],
                "critical_missing": record.critical_missing,
                "source_status": {s: m.status for s, m in record.sources.items()},
                "confidence_breakdown": confidence.to_dict() if confidence else None,
                "warnings": record.warnings,
            },
            "hunhu_evidence": record.hunhu_evidence,
            "features": {k: _r(v) for k, v in record.values.items()},
            "feature_formulas_raw": record.raw,
            "audit": {
                "consent_timestamp": record.consent_timestamp,
                "application_timestamp": record.application_timestamp,
                "evaluated_at": evaluated_at,
                "input_hash": input_hash(evidence),
                "feature_schema_version": C.FEATURE_SCHEMA_VERSION,
                "policy_version": C.POLICY_VERSION,
                "model_version": versions["model_version"],
                "training_data_version": versions["training_data_version"],
                "calibration_version": versions["calibration_version"],
                "reference_profile_version": self.profile.version,
            },
        }


def loan_disclosure(record) -> dict[str, Any] | None:
    """Pre-contract disclosure shown before the applicant accepts any offer.

    Cruz (FLPFI Policy Memoranda 2023, pp. 4-5): digital credit can meet every
    disclosure rule and still be taken on impulse. Terms should be shown so the
    borrower understands them, with a warning that prompts them to think, and
    accepted explicitly; never pre-ticked or bundled.
    """
    raw, v = record.raw, record.values
    rep, amount, term = v.get("monthly_repayment"), raw.get("requested_amount"), raw.get("term_months")
    if rep is None or amount is None or term is None:
        return None
    dsti = raw.get("post_loan_dsti")
    warnings = []
    if dsti is not None and dsti > C.AUTO_APPROVAL_MAX_DSTI:
        warnings.append(f"All your loan repayments together would take {dsti:.0f}% of your verified monthly income. "
                        "Missing payments can lead to penalties and harm your ability to borrow later.")
    elif dsti is not None and dsti > C.DISCLOSURE_WARN_DSTI:
        warnings.append(f"All your loan repayments together would take {dsti:.0f}% of your verified monthly income. "
                        "Check that you can still pay for food, school fees and bills.")
    return {
        "amount": round(amount, 2),
        "term_months": term,
        "monthly_repayment": round(rep, 2),
        "total_repayable": round(rep * term, 2),
        "total_cost_of_credit": round(rep * term - amount, 2),
        "annual_rate": C.POLICY_ANNUAL_RATE,
        "post_loan_debt_service_pct": dsti,
        "max_amount_within_auto_cap": min(
            (raw[k] for k in ("max_amount_within_dsti_cap", "max_amount_within_inflow_cap") if raw.get(k) is not None),
            default=None,
        ),
        "repayment_to_average_inflow_pct": raw.get("repayment_to_inflow"),
        "warnings": warnings,
        "explicit_acceptance_required": True,
        "cooling_off_days": C.COOLING_OFF_DAYS,
    }


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)
