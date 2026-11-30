"""Mode B - labelled XGBoost model with Platt calibration and TreeSHAP.

* Inputs: every engineered feature plus the five Mode A pillar scores. Missing
  values are passed as NaN and handled by XGBoost's learned default direction.
* Imbalance: defaults (the minority class) are up-weighted to balance classes.
* Monotonic constraints follow each feature's documented policy direction.
* Calibration: Platt scaling (logistic map on the model's log-odds) fitted on
  a separate validation set; the class weighting distorts raw probabilities,
  calibration corrects them. Platt is used rather than isotonic because it is
  strictly increasing: an isotonic step function maps many outputs onto the
  same flat step, which zeroes the score-point explanation for those cases.
* Explanations: exact TreeSHAP log-odds contributions (``pred_contribs``),
  multiplied by SCALE_FACTOR * Platt slope so they sum to (score - baseline score).
* Score: the shared log-odds scale in ``config`` (PDO scaling), the same one
  Mode A uses, so one score means one probability of default in both modes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from . import config as C
from .baseline import BaselineResult
from .features import FeatureRecord

PILLAR_FEATURES = tuple(f"pillar_{p}" for p in C.PILLARS)
# Security-gate flags (C.SECURITY_GATE_FEATURES) are not model inputs.
MODEL_FEATURES: tuple[str, ...] = C.MODEL_INPUT_FEATURES + PILLAR_FEATURES

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 4,
    "eta": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "lambda": 2.0,
    "tree_method": "hist",
}


def model_row(record: FeatureRecord, baseline: BaselineResult) -> list[float]:
    row = [np.nan if record.values[n] is None else float(record.values[n]) for n in C.MODEL_INPUT_FEATURES]
    row += [np.nan if baseline.pillars[p] is None else float(baseline.pillars[p]) for p in C.PILLARS]
    return row


def monotone_constraints() -> tuple[int, ...]:
    dirs = [C.FEATURE_BY_NAME[n].direction for n in C.MODEL_INPUT_FEATURES]
    return tuple(dirs) + tuple(1 for _ in PILLAR_FEATURES)


def feature_pillar(name: str) -> str:
    if name.startswith("pillar_"):
        return name.removeprefix("pillar_")
    return C.FEATURE_PILLAR[name]


@dataclass
class ModeBModel:
    booster: xgb.Booster
    platt_a: float
    platt_b: float
    meta: dict[str, Any]

    # ---------------------------------------------------------------- train
    @classmethod
    def train(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_es: np.ndarray,
        y_es: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        training_data_version: str,
        seed: int = 42,
        params: dict[str, Any] | None = None,
        num_boost_round: int = 2000,
    ) -> "ModeBModel":
        """y = repaid_on_time (1 = repaid). X_es: early stopping; X_cal: calibration."""
        p = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
        p["monotone_constraints"] = "(" + ",".join(str(c) for c in monotone_constraints()) + ")"

        n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
        default_weight = n_pos / max(n_neg, 1)
        w_train = np.where(y_train == 0, default_weight, 1.0)
        w_es = np.where(y_es == 0, default_weight, 1.0)

        names = list(MODEL_FEATURES)
        dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train, feature_names=names, missing=np.nan)
        des = xgb.DMatrix(X_es, label=y_es, weight=w_es, feature_names=names, missing=np.nan)
        booster = xgb.train(
            p,
            dtrain,
            num_boost_round=num_boost_round,
            evals=[(des, "early_stop")],
            early_stopping_rounds=100,
            verbose_eval=False,
        )
        booster = booster[: booster.best_iteration + 1]

        margin_cal = booster.predict(xgb.DMatrix(X_cal, feature_names=names, missing=np.nan), output_margin=True)
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(margin_cal.reshape(-1, 1), y_cal)
        a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])

        trained_on = hashlib.sha256(booster.save_raw("json")).hexdigest()[:10]
        cal_hash = hashlib.sha256(np.array([a, b]).tobytes()).hexdigest()[:10]
        meta = {
            "model_version": f"xgb-modeB-{trained_on}",
            "training_data_version": training_data_version,
            "calibration_version": f"platt-{cal_hash}",
            "feature_schema_version": C.FEATURE_SCHEMA_VERSION,
            "feature_names": names,
            "monotone_constraints": list(monotone_constraints()),
            "params": {k: v for k, v in p.items() if k != "monotone_constraints"},
            "best_iteration": int(booster.num_boosted_rounds()),
            "default_class_weight": default_weight,
            "n_train": int(len(y_train)),
            "n_early_stop": int(len(y_es)),
            "n_calibration": int(len(y_cal)),
        }
        return cls(booster, a, b, meta)

    # -------------------------------------------------------------- predict
    def _dmatrix(self, X: np.ndarray) -> xgb.DMatrix:
        return xgb.DMatrix(np.atleast_2d(X), feature_names=self.meta["feature_names"], missing=np.nan)

    def calibrate_margin(self, margin: np.ndarray | float) -> np.ndarray:
        """Model log-odds -> calibrated P(repay)."""
        return 1.0 / (1.0 + np.exp(-(self.platt_a * np.asarray(margin) + self.platt_b)))

    def predict_repay(self, X: np.ndarray) -> np.ndarray:
        """Calibrated probability of repaying on time."""
        return self.calibrate_margin(self.booster.predict(self._dmatrix(X), output_margin=True))

    def shap(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(per-feature log-odds contributions, bias) - exact TreeSHAP."""
        contribs = self.booster.predict(self._dmatrix(X), pred_contribs=True)
        return contribs[:, :-1], contribs[:, -1]

    def explain_row(self, x: np.ndarray) -> dict[str, Any]:
        """Score, probability and SHAP contributions in score points for one row."""
        contribs, bias = self.shap(x)
        contribs, bias = contribs[0], float(bias[0])
        margin = bias + float(contribs.sum())
        p_repay = float(self.calibrate_margin(margin))
        # Harmonised scale: score is linear in calibrated log-odds, which is
        # linear in the model margin, so SHAP log-odds convert by one constant.
        unrounded = C.score_from_log_odds(self.platt_a * margin + self.platt_b)
        base_score = C.score_from_log_odds(self.platt_a * bias + self.platt_b)
        scale = C.SCALE_FACTOR * self.platt_a
        return {
            "p_repay": p_repay,
            "unrounded_score": unrounded,
            "baseline_score": base_score,
            "shap_log_odds": dict(zip(self.meta["feature_names"], contribs.tolist())),
            "points": dict(zip(self.meta["feature_names"], (contribs * scale).tolist())),
        }

    # ----------------------------------------------------------- persist
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(d / "mode_b_booster.json")
        meta = {**self.meta, "platt_a": self.platt_a, "platt_b": self.platt_b}
        (d / "mode_b_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "ModeBModel":
        d = Path(directory)
        booster = xgb.Booster()
        booster.load_model(d / "mode_b_booster.json")
        meta = json.loads((d / "mode_b_meta.json").read_text())
        if meta["feature_schema_version"] != C.FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"model schema {meta['feature_schema_version']} != engine schema {C.FEATURE_SCHEMA_VERSION}"
            )
        return cls(booster, float(meta.pop("platt_a")), float(meta.pop("platt_b")), meta)
