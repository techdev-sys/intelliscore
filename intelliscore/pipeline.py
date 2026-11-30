"""End-to-end: features -> out-of-time splits -> Mode A + Mode B -> validation report.

Split design (chronological, by application date, labelled loans only):

    train        < 2024-07-01     Mode B fit, reference profile (medians/bounds)
    early_stop   2024-07..09      Mode B early stopping
    calibration  2024-10..2025-03 Platt calibration (Mode B log-odds, Mode A index -> PD)
    holdout      2025-04..09      out-of-time test: Mode A vs Mode B comparison
    monitoring   >= 2025-10       recent monitoring window (includes a macro shock)

Entity rule: a household that appears in an earlier split is removed from every
later split, so neither the same person nor a connected household is in both
training and validation.
"""
from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import config as C
from . import evaluation as E
from .baseline import score_baseline
from .engine import IntelliScoreEngine, ScoreCalibration, challenger_arm
from .features import compute_features
from .model import MODEL_FEATURES, ModeBModel, feature_pillar, model_row
from .monitoring import drift_report, fit_drift_reference, save_reference
from .normalise import fit_reference_profile
from .routing import compute_confidence, route
from .synthetic import read_evidence

SPLITS = (
    ("train", None, "2024-07-01"),
    ("early_stop", "2024-07-01", "2024-10-01"),
    ("calibration", "2024-10-01", "2025-04-01"),
    ("holdout", "2025-04-01", "2025-10-01"),
    ("monitoring", "2025-10-01", None),
)

N_STABILITY_SEEDS = 5  # Mode B retrained with this many seeds to test explanation stability
N_STABILITY_ROWS = 800
MAX_SCORING_LATENCY_S = 2.0  # p95 per assessment, end to end (features -> routing -> explanation)
MIN_HOLDOUT_AUC = 0.70
MAX_ECE = 0.05
PROXY_AUC_ALERT = 0.75


def assign_splits(outcomes: pd.DataFrame) -> pd.DataFrame:
    df = outcomes.copy()
    df["split"] = None
    for name, lo, hi in SPLITS:
        m = pd.Series(True, index=df.index)
        if lo:
            m &= df["application_date"] >= lo
        if hi:
            m &= df["application_date"] < hi
        df.loc[m, "split"] = name
    seen: set[str] = set()
    df["dropped_entity_overlap"] = False
    for name, _, _ in SPLITS:
        m = df["split"] == name
        overlap = m & df["household_id"].isin(seen)
        df.loc[overlap, "dropped_entity_overlap"] = True
        seen |= set(df.loc[m & ~overlap, "household_id"])
    return df


def run_pipeline(data_dir: str | Path, artifacts_dir: str | Path, reports_dir: str | Path, learn_bounds: bool = False, seed: int = 42) -> dict[str, Any]:
    data_dir, artifacts_dir, reports_dir = Path(data_dir), Path(artifacts_dir), Path(reports_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    data_version = manifest["dataset_version"]

    print(f"[1/7] engineering features for {manifest['n_applications']} applications ...")
    records = {}
    for ev in read_evidence(data_dir / "evidence.jsonl.gz"):
        rec = compute_features(ev)
        records[rec.application_id] = rec

    outcomes = pd.read_csv(data_dir / "outcomes.csv", dtype={"household_id": str})
    groups = pd.read_csv(data_dir / "audit_groups.csv")
    lab = outcomes[outcomes["labelled"]].copy()
    lab["scorable"] = lab["application_id"].map(lambda a: not records[a].critical_missing)
    n_unscorable = int((~lab["scorable"]).sum())
    lab = assign_splits(lab[lab["scorable"]])
    overlap_ids = set(lab.loc[lab["dropped_entity_overlap"], "application_id"])
    split_counts = lab.groupby("split").agg(n=("application_id", "size"), dropped=("dropped_entity_overlap", "sum"))
    lab = lab[~lab["dropped_entity_overlap"]].merge(groups, on="application_id", how="left")
    lab["y"] = lab["repaid_on_time"].astype(int)

    def ids(split: str) -> list[str]:
        return lab.loc[lab["split"] == split, "application_id"].tolist()

    print("[2/7] fitting reference profile on TRAINING split only ...")
    profile = fit_reference_profile([records[a].values for a in ids("train")], version=f"profile-{data_version}", learn_bounds=learn_bounds)
    profile.to_json(artifacts_dir / "reference_profile.json")

    baselines = {a: score_baseline(records[a], profile) for a in lab["application_id"]}
    lab["index_a"] = lab["application_id"].map(lambda a: baselines[a].unrounded_score)
    X = np.array([model_row(records[a], baselines[a]) for a in lab["application_id"]], dtype=float)
    row_of = {a: i for i, a in enumerate(lab["application_id"])}

    def xy(split: str) -> tuple[np.ndarray, np.ndarray]:
        m = (lab["split"] == split).to_numpy()
        return X[m], lab.loc[m, "y"].to_numpy()

    print("[3/7] calibrating Mode A index -> probability (Platt) on calibration split ...")
    cal_m = lab["split"] == "calibration"
    platt_a = LogisticRegression(C=1e6, max_iter=1000).fit(lab.loc[cal_m, ["index_a"]].to_numpy(), lab.loc[cal_m, "y"])
    cal_a = ScoreCalibration(float(platt_a.coef_[0][0]), float(platt_a.intercept_[0]), f"modeA-platt-{data_version}")
    cal_a.to_json(artifacts_dir / "baseline_calibration.json")
    lab["p_a"] = lab["index_a"].map(cal_a.p_repay)
    lab["score_a"] = harmonised_score(lab["p_a"].to_numpy())

    print("[4/7] training Mode B (XGBoost, monotonic, class-weighted, Platt-calibrated) ...")
    model = ModeBModel.train(*xy("train"), *xy("early_stop"), *xy("calibration"), training_data_version=data_version, seed=seed)
    model.save(artifacts_dir)
    lab["p_b"] = model.predict_repay(X)
    lab["score_b"] = harmonised_score(lab["p_b"].to_numpy())

    print("[5/7] routing + metrics on out-of-time windows ...")
    for mode in ("a", "b"):
        routes = []
        for a, s, p in zip(lab["application_id"], lab[f"score_{mode}"], lab[f"p_{mode}"]):
            rec = records[a]
            conf = compute_confidence(rec, calibrated=True)
            routes.append(route(rec, int(s), conf.value, baselines[a].hunhu_available, p_default=1.0 - p).status)
        lab[f"route_{mode}"] = routes

    results: dict[str, Any] = {"splits": {}}
    for split in ("calibration", "holdout", "monitoring"):
        sub = lab[lab["split"] == split]
        y = sub["y"].to_numpy()
        entry: dict[str, Any] = {"n": int(len(sub))}
        for mode in ("a", "b"):
            s, p = sub[f"score_{mode}"].to_numpy(), sub[f"p_{mode}"].to_numpy()
            entry[f"mode_{mode}"] = {
                **E.ranking_metrics(y, s),
                "calibration": E.calibration_metrics(y, p),
                "score_bands": E.by_score_band(y, s, p),
                "thresholds": E.threshold_metrics(y, p),
                "routing": E.routing_outcomes(y, sub[f"route_{mode}"].to_numpy()),
            }
        results["splits"][split] = entry

    train_m = lab["split"] == "train"
    results["score_stability_psi"] = {
        mode: {s: round(E.psi(lab.loc[train_m, f"score_{mode}"].to_numpy(), lab.loc[lab["split"] == s, f"score_{mode}"].to_numpy()), 4) for s in ("holdout", "monitoring")}
        for mode in ("a", "b")
    }

    # SHAP pillar importance and its stability by quarter.
    contribs, _ = model.shap(X)
    pillars_order = sorted({feature_pillar(f) for f in MODEL_FEATURES})
    pillar_idx = {p: [i for i, f in enumerate(MODEL_FEATURES) if feature_pillar(f) == p] for p in pillars_order}
    abs_pillar = np.column_stack([np.abs(contribs[:, pillar_idx[p]].sum(axis=1)) for p in pillars_order])
    lab["quarter"] = pd.to_datetime(lab["application_date"]).dt.to_period("Q").astype(str)
    shap_q = pd.DataFrame(abs_pillar, columns=pillars_order).groupby(lab["quarter"].to_numpy()).mean()
    train_rank = shap_q.loc[sorted(lab.loc[train_m, "quarter"].unique())].mean().rank()
    results["shap_pillar_importance_by_quarter"] = shap_q.round(4).to_dict(orient="index")
    results["shap_rank_stability_spearman_vs_train"] = {
        q: round(float(np.corrcoef(train_rank, row.rank())[0, 1]), 3) for q, row in shap_q.iterrows()
    }
    feat_imp = pd.Series(np.abs(contribs).mean(axis=0), index=MODEL_FEATURES).sort_values(ascending=False)
    results["top_features_mean_abs_shap"] = {k: round(float(v), 5) for k, v in feat_imp.head(15).items()}

    print(f"      explanation stability: retraining Mode B with {N_STABILITY_SEEDS - 1} more seeds ...")
    rows_ = np.where((lab["split"] == "holdout").to_numpy())[0][:N_STABILITY_ROWS]
    seed_contribs = [contribs[rows_]]
    for k in range(1, N_STABILITY_SEEDS):
        m_k = ModeBModel.train(*xy("train"), *xy("early_stop"), *xy("calibration"), training_data_version=data_version, seed=seed + k)
        seed_contribs.append(m_k.shap(X[rows_])[0])
    results["explanation_stability"] = E.explanation_stability(seed_contribs, list(MODEL_FEATURES))

    # Drift reference (training split) for live monitoring, and drift of each later window.
    def monitor_cols(mask: np.ndarray) -> dict[str, np.ndarray]:
        cols = {n: X[mask, i] for i, n in enumerate(C.MODEL_INPUT_FEATURES)}
        for mode in ("a", "b"):
            cols[f"repayment_score@{mode.upper()}"] = lab.loc[mask, f"score_{mode}"].to_numpy(dtype=float)
            cols[f"probability_of_default@{mode.upper()}"] = 1.0 - lab.loc[mask, f"p_{mode}"].to_numpy(dtype=float)
        return cols

    drift_ref = fit_drift_reference(monitor_cols(train_m.to_numpy()), version=f"drift-{data_version}")
    save_reference(drift_ref, artifacts_dir / "drift_reference.json")
    results["drift"] = {s: drift_report(drift_ref, monitor_cols((lab["split"] == s).to_numpy())) for s in ("holdout", "monitoring")}

    print("[6/7] fairness audit, proxy detection, source-outage scenarios ...")
    hold = lab[lab["split"].isin(["holdout", "monitoring"])]
    results["fairness"] = {
        g: {mode: E.fairness_table(hold, g, f"score_{mode}", f"route_{mode}") for mode in ("a", "b")} for g in ("region", "sex")
    }
    results["proxy_detection"] = _proxy_check(lab, X)
    results["champion_challenger"] = _champion_challenger(hold)
    hold = hold.assign(
        requested_amount=hold["application_id"].map(lambda a: records[a].raw.get("requested_amount")),
        post_loan_dsti=hold["application_id"].map(lambda a: records[a].raw.get("post_loan_dsti")),
    )
    results["inclusion_return"] = _inclusion_return(hold)
    results["responsible_lending"] = _responsible_lending(hold)
    prohibited = [f for f in MODEL_FEATURES if C.is_prohibited_feature(f)]
    results["prohibited_features_found"] = prohibited

    # Mode A weight recalibration evidence (report only - policy must approve changes).
    results["mode_a_weight_suggestion"] = _suggest_pillar_weights(lab[train_m], baselines)

    engine = IntelliScoreEngine(profile, model, cal_a)
    results["source_outage_scenarios"] = _outage_scenarios(data_dir, set(ids("holdout")[:400]), engine)
    results["latency_seconds"] = _latency(data_dir, set(ids("holdout")[:200]), engine)

    hb = results["splits"]["holdout"]["mode_b"]
    checks = {
        "holdout_auc_ok": hb["roc_auc"] >= MIN_HOLDOUT_AUC,
        "calibration_ece_ok": hb["calibration"]["ece"] <= MAX_ECE,
        "no_prohibited_features": not prohibited,
        "lineage_versions_present": all(model.meta.get(k) for k in ("model_version", "training_data_version", "calibration_version", "feature_schema_version")),
        "explanation_stability_ok": results["explanation_stability"]["per_applicant_w_mean"] >= E.EXPLANATION_W_MIN,
        "scoring_latency_ok": all(results["latency_seconds"][m]["p95"] < MAX_SCORING_LATENCY_S for m in ("A", "B")),
        "no_auto_approval_above_dsti_cap": results["responsible_lending"]["auto_approved_above_cap"] == 0,
        "fairness_four_fifths_ok": all(
            row["adverse_impact_ratio"] >= C.FAIRNESS_MIN_ADVERSE_IMPACT_RATIO
            for by_mode in results["fairness"].values() for rows in by_mode.values() for row in rows
        ),
    }
    fairness_alerts = [
        f"mode {mode.upper()} / {grp}={row[grp]}: adverse impact ratio {row['adverse_impact_ratio']}"
        for grp, by_mode in results["fairness"].items()
        for mode, rows in by_mode.items()
        for row in rows
        if row["adverse_impact_ratio"] < C.FAIRNESS_MIN_ADVERSE_IMPACT_RATIO
    ]
    results["governance"] = {
        "checks": checks,
        "verdict": "ACCEPT_FOR_PILOT" if all(checks.values()) else "REJECT - route all cases to manual review",
        "proxy_alerts": [k for k, v in results["proxy_detection"].items() if v["alert"]],
        "fairness_alerts": fairness_alerts,
        "drift_alerts": {s: r["alerts"] for s, r in results["drift"].items()},
        "score_scale": score_scale_summary(),
    }
    results["meta"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": manifest,
        "split_counts": {k: {"n": int(v["n"]), "dropped_household_overlap": int(v["dropped"])} for k, v in split_counts.iterrows()},
        "labelled_but_unscorable_critical_missing": n_unscorable,
        "mode_b": {k: v for k, v in model.meta.items() if k != "feature_names"},
        "reference_profile_version": profile.version,
        "learn_bounds": learn_bounds,
    }

    print("[7/7] writing artifacts and report ...")
    (artifacts_dir / "evaluation.json").write_text(json.dumps(results, indent=2, default=_json_default))
    lab.drop(columns=["quarter"]).to_csv(artifacts_dir / "scored_labelled.csv", index=False)
    from .report import write_report

    write_report(results, reports_dir / "evaluation_report.md")
    _export_datasets(data_dir, records, outcomes, lab, overlap_ids, baselines)
    return results


TRAIN_SPLITS = ("train", "early_stop", "calibration")
TEST_SPLITS = ("holdout", "monitoring")


def _export_datasets(data_dir: Path, records, outcomes: pd.DataFrame, lab: pd.DataFrame, overlap_ids: set[str], baselines) -> None:
    """Write the train / test datasets and an assignment table for every application.

    train = model development (fit + early stopping + calibration), applications before 2025-04
    test  = out-of-time evaluation (holdout + monitoring), applications from 2025-04
    """
    import csv
    import gzip

    split_of = dict(zip(lab["application_id"], lab["split"]))
    labelled = dict(zip(outcomes["application_id"], outcomes["labelled"]))
    assignment = []
    for aid, rec in records.items():
        if aid in split_of:
            dataset = "train" if split_of[aid] in TRAIN_SPLITS else "test"
            detail = split_of[aid]
        elif aid in overlap_ids:
            dataset, detail = "excluded", "household already in an earlier split"
        elif rec.consent_status != "confirmed":
            dataset, detail = "unlabelled", f"consent {rec.consent_status}"
        elif rec.critical_missing:
            dataset, detail = "unlabelled", "critical identity fields missing"
        elif not labelled.get(aid):
            dataset, detail = "unlabelled", "loan performance window not yet complete"
        else:
            dataset, detail = "unlabelled", "not used"
        assignment.append({"application_id": aid, "dataset": dataset, "split": detail})
    assign_df = pd.DataFrame(assignment)
    assign_df.to_csv(data_dir / "dataset_assignment.csv", index=False)

    out = data_dir.parent / "splits"
    out.mkdir(parents=True, exist_ok=True)
    wanted = {"train": set(lab.loc[lab["split"].isin(TRAIN_SPLITS), "application_id"]),
              "test": set(lab.loc[lab["split"].isin(TEST_SPLITS), "application_id"])}
    people: dict[str, dict] = {}
    handles = {k: gzip.open(out / f"{k}_evidence.jsonl.gz", "wt") for k in wanted}
    for ev in read_evidence(data_dir / "evidence.jsonl.gz"):
        aid = ev["application"]["application_id"]
        people[aid] = ev["application"].get("applicant") or {}
        for k, ids_ in wanted.items():
            if aid in ids_:
                handles[k].write(json.dumps(ev, separators=(",", ":")) + "\n")
    for h in handles.values():
        h.close()

    score_cols = ["score_a", "p_a", "route_a", "score_b", "p_b", "route_b"]
    for k, ids_ in wanted.items():
        sub = lab[lab["application_id"].isin(ids_)]
        sub[["application_id", "applicant_id", "household_id", "application_date", "split", "term_months",
             "horizon_months", "max_dpd", "repaid_on_time"]].to_csv(out / f"{k}_labels.csv", index=False)
        with (out / f"{k}_features.csv").open("w", newline="") as fh:
            w = None
            for _, row in sub.iterrows():
                aid = row["application_id"]
                person = people.get(aid, {})
                flat = {
                    "application_id": aid,
                    "full_name": person.get("full_name"),
                    "national_id": person.get("national_id"),
                    "msisdn": person.get("msisdn"),
                    "application_date": row["application_date"],
                    "split": row["split"],
                    **{n: records[aid].values[n] for n in C.FEATURE_NAMES},
                    **{f"pillar_{p}": baselines[aid].pillars[p] for p in C.PILLARS},
                    **{c: row[c] for c in score_cols},
                    "repaid_on_time": row["repaid_on_time"],
                }
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(flat))
                    w.writeheader()
                w.writerow(flat)
    summary = assign_df.groupby("dataset").size().to_dict()
    (out / "README.txt").write_text(
        "IntelliScore synthetic train/test datasets\n\n"
        "train_*  model development: applications before 2025-04-01 (fit, early stopping, calibration)\n"
        "test_*   out-of-time evaluation: applications from 2025-04-01 (holdout + recent monitoring window)\n\n"
        "*_evidence.jsonl.gz  engine input, one evidence JSON per line\n"
        "*_labels.csv         outcomes (repaid_on_time = 1 if max DPD < 30 within min(12, term) months)\n"
        "*_features.csv       one row per applicant: identity, engineered features, pillars, Mode A/B scores, outcome\n\n"
        f"All applications by dataset: {summary}\n"
        "Households already seen in an earlier split are excluded from later splits.\n"
        "Synthetic people only - names, IDs and phone numbers are randomly generated.\n"
    )
    print(f"      datasets: {summary} -> {out}")


def harmonised_score(p_repay: np.ndarray) -> np.ndarray:
    """Calibrated P(repay) -> integer score on the shared log-odds scale."""
    p = np.clip(p_repay, 1e-9, 1 - 1e-9)
    return np.clip(np.round(C.score_from_log_odds(np.log(p / (1 - p)))), C.SCORE_MIN, C.SCORE_MAX).astype(int)


def score_scale_summary() -> dict[str, Any]:
    pds = (0.005, 0.01, 0.02, C.AUTO_APPROVAL_MAX_PD, 0.10, C.DECLINE_MIN_PD, C.BREAK_EVEN_PD, 0.50)
    return {
        "version": C.SCALE_VERSION,
        "formula": f"score = {C.SCALE_OFFSET:.2f} + {C.SCALE_FACTOR:.4f} * ln(odds of repaying); {C.SCALE_PDO:g} points double the odds",
        "pd_to_score": [{"pd": pd, "score": round(C.score_from_pd(pd), 1)} for pd in pds],
        # Same function for both modes, so PD at any score is identical in A and B.
        "pd_at_score": [{"score": s, "pd_mode_a": round(C.pd_from_score(s), 6), "pd_mode_b": round(C.pd_from_score(s), 6)}
                        for s in (450, 500, 550, 600, 650, 720)],
        "cutoffs": {
            "auto_approval_max_pd": C.AUTO_APPROVAL_MAX_PD,
            "break_even_pd": round(C.BREAK_EVEN_PD, 4),
            "decline_above_pd": C.DECLINE_MIN_PD,
            "net_margin_on_good_loan": C.NET_MARGIN_ON_GOOD_LOAN,
            "loss_given_default": C.LOSS_GIVEN_DEFAULT,
        },
    }


def _inclusion_return(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Quarterly return: number and volume of loans by audit location group.

    Sikwila (FLPFI Policy Memoranda 2023, pp. 45-46) proposes that lenders using
    alternative-data scoring file a quarterly return of the number and volume of
    loans to rural smallholder farmers. The audit group is used ONLY here and in
    the fairness tables, never in a decision. "Approved" means auto-approval
    eligible; officer decisions on referred cases are not in the synthetic data.
    """
    rows = []
    for (q, region), g in df.groupby(["quarter", "region"]):
        row: dict[str, Any] = {"quarter": q, "region": region, "applications": int(len(g))}
        for mode in ("a", "b"):
            auto = (g[f"route_{mode}"] == C.ROUTE_AUTO).to_numpy()
            row[f"approved_{mode}"] = int(auto.sum())
            row[f"approval_rate_{mode}"] = round(float(auto.mean()), 4)
            row[f"volume_{mode}"] = round(float(g.loc[auto, "requested_amount"].sum()), 0)
            row[f"default_rate_approved_{mode}"] = E._safe_mean(1 - g["y"].to_numpy()[auto])
        rows.append(row)
    return rows


def _responsible_lending(df: pd.DataFrame) -> dict[str, Any]:
    """Effect of the post-loan debt-service cap on automated approval."""
    over = (df["post_loan_dsti"] > C.AUTO_APPROVAL_MAX_DSTI).to_numpy()
    y = df["y"].to_numpy()
    out: dict[str, Any] = {
        "cap_pct": C.AUTO_APPROVAL_MAX_DSTI,
        "share_above_cap": round(float(over.mean()), 4),
        "default_rate_above_cap": E._safe_mean(1 - y[over]),
        "default_rate_within_cap": E._safe_mean(1 - y[~over]),
        "auto_approved_above_cap": int(sum(((df[f"route_{m}"] == C.ROUTE_AUTO).to_numpy() & over).sum() for m in ("a", "b"))),
        "by_mode": [],
    }
    for mode in ("a", "b"):
        # Would have been auto-approved on PD alone, but the cap sent them to an officer.
        withheld = over & ((1.0 - df[f"p_{mode}"].to_numpy()) <= C.AUTO_APPROVAL_MAX_PD) & (df[f"route_{mode}"] == C.ROUTE_REVIEW).to_numpy()
        auto = (df[f"route_{mode}"] == C.ROUTE_AUTO).to_numpy()
        out["by_mode"].append({
            "mode": mode.upper(), "auto_approved": int(auto.sum()), "default_rate_auto": E._safe_mean(1 - y[auto]),
            "withheld_by_cap": int(withheld.sum()), "default_rate_withheld": E._safe_mean(1 - y[withheld]),
        })
    return out


def _champion_challenger(df: pd.DataFrame) -> dict[str, Any]:
    """Replay the out-of-time windows as if champion/challenger routing had been live."""
    arm = df["application_id"].map(challenger_arm).to_numpy()
    decided = np.where(arm == "challenger", df["route_b"], df["route_a"])
    y = df["y"].to_numpy()
    rows = []
    for a, mode in (("champion", C.CHAMPION_MODE), ("challenger", C.CHALLENGER_MODE)):
        m = arm == a
        r, yy = decided[m], y[m]
        auto, dec = r == C.ROUTE_AUTO, r == C.ROUTE_DECLINE
        rows.append({
            "arm": a, "decision_mode": mode, "n": int(m.sum()), "share": round(float(m.mean()), 4),
            "auto_share": round(float(auto.mean()), 4), "default_rate_auto": E._safe_mean(1 - yy[auto]),
            "review_share": round(float((r == C.ROUTE_REVIEW).mean()), 4),
            "decline_share": round(float(dec.mean()), 4), "default_rate_declined": E._safe_mean(1 - yy[dec]),
        })
    agree = float((df["route_a"].to_numpy() == df["route_b"].to_numpy()).mean())
    return {"target_challenger_share": C.CHALLENGER_SHARE, "arms": rows, "mode_a_b_route_agreement": round(agree, 4)}


def _proxy_check(lab: pd.DataFrame, X: np.ndarray) -> dict[str, Any]:
    """Can the decision features predict an audit group? High AUC = proxy risk."""
    Xf = X.copy()
    train = (lab["split"] == "train").to_numpy()
    test = lab["split"].isin(["holdout", "monitoring"]).to_numpy()
    med = np.nanmedian(Xf[train], axis=0)
    med = np.where(np.isnan(med), 0, med)
    nan = np.isnan(Xf)
    Xf[nan] = np.take(med, np.where(nan)[1])
    mu, sd = Xf[train].mean(axis=0), Xf[train].std(axis=0) + 1e-9
    Xf = (Xf - mu) / sd
    out = {}
    for g in ("region", "sex"):
        target = (lab[g] == lab[g].iloc[0]).to_numpy().astype(int)
        clf = LogisticRegression(max_iter=2000).fit(Xf[train], target[train])
        auc = float(roc_auc_score(target[test], clf.predict_proba(Xf[test])[:, 1]))
        top = np.argsort(-np.abs(clf.coef_[0]))[:5]
        out[g] = {
            "auc_predicting_group_from_features": round(auc, 4),
            "alert": auc >= PROXY_AUC_ALERT,
            "strongest_associated_features": [MODEL_FEATURES[i] for i in top],
        }
    return out


def _suggest_pillar_weights(train: pd.DataFrame, baselines) -> dict[str, Any]:
    rows = [baselines[a].pillars for a in train["application_id"]]
    P = pd.DataFrame(rows)
    has_h = P["hunhu"].notna().to_numpy()
    y = train["y"].to_numpy()
    Z = P.loc[has_h, list(C.PILLARS)].to_numpy() / 100.0
    clf = LogisticRegression(max_iter=2000).fit(Z, y[has_h])
    coef = np.clip(clf.coef_[0], 0, None)
    w = coef / coef.sum() if coef.sum() > 0 else np.full(len(coef), 1 / len(coef))
    return {
        "method": "logistic regression of repaid_on_time on the five pillar scores (train split, Hunhu present); positive coefficients normalised to 1",
        "current": C.PILLAR_WEIGHTS,
        "suggested": {p: round(float(v), 3) for p, v in zip(C.PILLARS, w)},
        "n": int(has_h.sum()),
        "note": "Evidence for the recalibration required by the spec. Adopt only through the policy change process.",
    }


def _latency(data_dir: Path, sample_ids: set[str], engine: IntelliScoreEngine) -> dict[str, Any]:
    """Wall-clock seconds per full assessment (in-process, excludes HTTP)."""
    evidences = [ev for ev in read_evidence(data_dir / "evidence.jsonl.gz") if ev["application"]["application_id"] in sample_ids]
    out: dict[str, Any] = {"n": len(evidences), "limit": MAX_SCORING_LATENCY_S}
    for mode in ("A", "B"):
        t = []
        for ev in evidences:
            t0 = time.perf_counter()
            engine.assess(ev, mode=mode, evaluated_at="latency")
            t.append(time.perf_counter() - t0)
        out[mode] = {"p50": round(float(np.median(t)), 4), "p95": round(float(np.quantile(t, 0.95)), 4), "max": round(float(max(t)), 4)}
    return out


def _outage_scenarios(data_dir: Path, sample_ids: set[str], engine: IntelliScoreEngine) -> dict[str, Any]:
    scenarios = {
        "baseline": lambda e: e,
        "hunhu_missing": lambda e: {**e, "hunhu": {"status": "unavailable"}},
        "digital_money_outage": lambda e: {**e, "digital_money": {"status": "outage"}},
        "utility_outage": lambda e: {**e, "utility": {"status": "outage"}},
        "airtime_outage": lambda e: {**e, "airtime": {"status": "outage"}},
        "identity_outage": lambda e: {**e, "identity": {"status": "outage"}},
    }
    evidences = [ev for ev in read_evidence(data_dir / "evidence.jsonl.gz") if ev["application"]["application_id"] in sample_ids]
    out: dict[str, Any] = {"n": len(evidences)}
    base: dict[str, dict[str, int | None]] = {}
    for name, fn in scenarios.items():
        res: dict[str, Any] = {}
        for mode in ("A", "B"):
            scores, deltas, routes, stopped, conf = [], [], [], 0, []
            for ev in evidences:
                r = engine.assess(fn(copy.deepcopy(ev)), mode=mode, evaluated_at="scenario")
                aid = r["application_id"]
                routes.append(r["routing"])
                if r["repayment_score"] is None:
                    stopped += 1
                    continue
                scores.append(r["repayment_score"])
                conf.append(r["confidence"])
                if name == "baseline":
                    base.setdefault(mode, {})[aid] = r["repayment_score"]
                elif base.get(mode, {}).get(aid) is not None:
                    deltas.append(r["repayment_score"] - base[mode][aid])
            rs = pd.Series(routes)
            res[f"mode_{mode}"] = {
                "mean_score": round(float(np.mean(scores)), 1) if scores else None,
                "mean_score_change_vs_baseline": round(float(np.mean(deltas)), 1) if deltas else 0.0,
                "mean_confidence": round(float(np.mean(conf)), 1) if conf else None,
                "share_manual_review": round(float((rs == C.ROUTE_REVIEW).mean()), 3),
                "share_auto_approval": round(float((rs == C.ROUTE_AUTO).mean()), 3),
                "share_scoring_stopped": round(stopped / max(len(evidences), 1), 3),
            }
        out[name] = res
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
