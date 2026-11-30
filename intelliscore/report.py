"""Render the validation results as a markdown report for credit/risk review."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _table(rows: list[dict[str, Any]], cols: list[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_report(res: dict[str, Any], path: str | Path) -> None:
    m = res["meta"]
    g = res["governance"]
    L: list[str] = []
    L.append("# IntelliScore validation report (synthetic data)\n")
    L.append(
        "> **Synthetic data.** Every number below comes from a simulated population (see `intelliscore/synthetic.py`). "
        "It shows that the pipeline, metrics and governance checks work. It is **not** evidence that the weights or the model "
        "are valid for real lending. Re-run on real, verified repayment outcomes before production.\n"
    )
    L.append(f"Generated {m['generated_at']} | dataset `{m['dataset']['dataset_version']}` | "
             f"Mode B `{m['mode_b']['model_version']}` | calibration `{m['mode_b']['calibration_version']}`\n")
    L.append(f"## Governance verdict: **{g['verdict']}**\n")
    L.append(_table([{"check": k, "pass": v} for k, v in g["checks"].items()]))
    if g["fairness_alerts"]:
        L.append("**Fairness alerts (four-fifths rule on auto-approval rate):**\n")
        L.extend(f"- {a}" for a in g["fairness_alerts"])
        L.append("")
    sc = g["score_scale"]
    cut = sc["cutoffs"]
    L.append("## One score scale, PD-based cut-offs\n")
    L.append(
        f"Both modes publish `{sc['formula']}`, so a score means the same probability of default (PD) in Mode A and Mode B. "
        f"Routing is set in PD: auto-approval when PD <= {cut['auto_approval_max_pd']:.0%} (risk appetite); "
        f"referral to a credit officer when {cut['auto_approval_max_pd']:.0%} < PD <= {cut['decline_above_pd']:.0%}; "
        f"decline recommended when PD > {cut['decline_above_pd']:.0%}. For reference, break-even PD = margin / (margin + LGD) = "
        f"{cut['net_margin_on_good_loan']:.2f} / ({cut['net_margin_on_good_loan']:.2f} + {cut['loss_given_default']:.2f}) = {cut['break_even_pd']:.0%}, "
        "so the decline cut-off is a tighter risk appetite than break-even. "
        "Margin and LGD are placeholders for the lender's own pricing and recovery data.\n"
    )
    L.append(_table(sc["pd_to_score"]))
    L.append("PD at a given score, by mode (one shared function, so the columns match by construction):\n")
    L.append(_table(sc["pd_at_score"]))
    if g["proxy_alerts"]:
        L.append(f"Proxy alerts (features predict an audit group): **{', '.join(g['proxy_alerts'])}**. See the proxy-detection section.\n")

    L.append("## Data and splits\n")
    L.append(f"Label: {m['dataset']['label_definition']}. Labelled default rate: {m['dataset']['default_rate_labelled']:.1%}. "
             f"Labelled but unscorable (critical identity/consent fields missing): {m['labelled_but_unscorable_critical_missing']}.\n")
    L.append(_table([{"split": k, **v} for k, v in m["split_counts"].items()]))

    L.append("## Mode A vs Mode B (out-of-time)\n")
    rows = []
    for split, e in res["splits"].items():
        for mode in ("a", "b"):
            x = e[f"mode_{mode}"]
            rows.append({
                "window": split, "mode": mode.upper(), "n": e["n"],
                "ROC-AUC": round(x["roc_auc"], 4), "Gini": round(x["gini"], 4), "KS": round(x["ks"], 4),
                "PR-AUC (default)": round(x["pr_auc_default"], 4), "Brier": round(x["calibration"]["brier"], 4),
                "ECE": round(x["calibration"]["ece"], 4), "default rate": round(x["default_base_rate"], 4),
            })
    L.append(_table(rows))
    L.append("Both modes are Platt-calibrated on the calibration window (Mode A on its pillar index, Mode B on the XGBoost "
             "log-odds) and then mapped onto the shared score scale above.\n")

    for mode in ("a", "b"):
        h = res["splits"]["holdout"][f"mode_{mode}"]
        L.append(f"### Holdout - Mode {mode.upper()}: calibration by score band\n")
        L.append(_table(h["score_bands"]))
        L.append(f"### Holdout - Mode {mode.upper()}: routing outcomes (after all policy gates)\n")
        L.append(_table(h["routing"]))
        L.append(_table([{"threshold": k, **v} for k, v in h["thresholds"].items()]))

    L.append("## Stability over time\n")
    L.append("Score PSI vs training (< 0.10 stable, 0.10-0.25 monitor, > 0.25 investigate):\n")
    L.append(_table([{"mode": k.upper(), **v} for k, v in res["score_stability_psi"].items()]))
    L.append("SHAP pillar-importance rank correlation vs training, by quarter:\n")
    L.append(_table([{"quarter": q, "spearman": v} for q, v in res["shap_rank_stability_spearman_vs_train"].items()]))
    es = res["explanation_stability"]
    L.append(f"### Explanation stability (Mode B retrained with {es['n_seeds']} seeds, {es['n_applicants']} holdout applicants)\n")
    L.append("Kendall's W: 1 = every seed ranks the features identically for an applicant. Governance threshold: "
             f"mean per-applicant W >= {es['threshold']}.\n")
    L.append(_table([{k: v for k, v in es.items() if k != "threshold"}]))
    L.append("Top Mode B features (mean |SHAP|, log-odds):\n")
    L.append(_table([{"feature": k, "mean_abs_shap": v} for k, v in res["top_features_mean_abs_shap"].items()]))

    L.append("## Population drift vs training (PSI and KS per input)\n")
    L.append("PSI < 0.10 stable, 0.10-0.25 monitor, > 0.25 investigate. The training reference is saved as "
             "`artifacts/drift_reference.json`; run `python -m intelliscore.cli monitor <batch.jsonl.gz>` on live applications.\n")
    for split, rep_ in res["drift"].items():
        L.append(f"**{split}** - investigate: {', '.join(rep_['alerts']) or 'none'}; monitor: {', '.join(rep_['watch']) or 'none'}; economy-wide context shifted: {', '.join(rep_['context_shift']) or 'none'}\n")
        L.append(_table(rep_["columns"][:10]))

    L.append("## Fairness audit (holdout + monitoring)\n")
    L.append("Audit groups are never decision features. They are generated separately and used only here.\n")
    for grp, by_mode in res["fairness"].items():
        for mode, rows in by_mode.items():
            L.append(f"**{grp} - Mode {mode.upper()}**\n")
            L.append(_table(rows))
    L.append("**Remediation in policy-2026.11.** A proxy audit found that month-to-month income variability (`inflow_cv`) and "
             "recovery after low-income months (`income_recovery`) scored rural applicants who repaid about 0.5 and 0.25 SD lower "
             "while being among the weakest predictors: they read a harvest cycle as instability. Both were removed from Mode A "
             "(Mode B still learns them), and pillar weight moved from stability/resilience to discipline. No audit attribute is "
             "used in any decision. Referrals (PD between the auto-approval and decline cut-offs) go to an officer, whose report "
             "now prompts a seasonal-income check instead of flagging it as a concern.\n")
    L.append("**Fraud signals are gates, not score inputs (policy-2026.11.2).** An identity or device linked to other "
             "profiles sends the case to an officer but no longer lowers the score in either mode: in mobile money such a "
             "link often marks a victim of account takeover (over 30% of complaints in Ethiopia concern theft of funds or "
             "data; Shifa, FLPFI Policy Memoranda 2023).\n")
    L.append("### Proxy detection\n")
    L.append(_table([{"group": k, **{kk: (", ".join(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}} for k, v in res["proxy_detection"].items()]))
    L.append(f"Prohibited feature names found: {res['prohibited_features_found'] or 'none'}\n")

    L.append("## Missing-data and source-outage behaviour (400 holdout applications)\n")
    sc = res["source_outage_scenarios"]
    rows = []
    for name, v in sc.items():
        if name == "n":
            continue
        for mode, x in v.items():
            rows.append({"scenario": name, "mode": mode[-1], **x})
    L.append(_table(rows))

    rl = res["responsible_lending"]
    L.append("## Responsible lending: post-loan debt-service cap\n")
    L.append(f"No application is auto-approved if all its loan repayments, including this one, would take more than "
             f"{rl['cap_pct']:.0f}% of verified monthly income (the Central Bank of Brazil's income-commitment marker of risk "
             "indebtedness; Cruz, FLPFI Policy Memoranda 2023). Such cases go to an officer, who sees the largest amount "
             "that fits under the cap. The cap never declines on its own. "
             f"{rl['share_above_cap']:.1%} of out-of-time applications are above the cap (default rate "
             f"{rl['default_rate_above_cap']} vs {rl['default_rate_within_cap']} within it). Auto-approvals above the cap: "
             f"{rl['auto_approved_above_cap']}.\n")
    L.append(_table(rl["by_mode"]))
    L.append("Every assessment also carries a `loan_disclosure` block (amount, monthly and total repayment, cost of credit, "
             "share of income committed, plain-language warning, explicit acceptance, cooling-off period).\n")

    L.append("## Quarterly inclusion return (number and volume of approvals by location)\n")
    L.append("The return proposed for alternative-data lenders in Zimbabwe (Sikwila, FLPFI Policy Memoranda 2023). "
             "Location is an audit attribute: it is reported here and never used in a decision. Approved = auto-approval "
             "eligible; referred cases are decided by officers.\n")
    L.append(_table(res["inclusion_return"]))

    lat = res["latency_seconds"]
    L.append(f"## Scoring latency ({lat['n']} holdout applications, in-process)\n")
    L.append(f"Limit: p95 < {lat['limit']} s per assessment.\n")
    L.append(_table([{"mode": m, **lat[m]} for m in ("A", "B")]))

    cc = res["champion_challenger"]
    L.append("## Champion / challenger replay (holdout + monitoring)\n")
    L.append(f"Mode {cc['arms'][0]['decision_mode']} decides; a deterministic {cc['target_challenger_share']:.0%} of applications "
             f"(hash of application id) are decided by Mode {cc['arms'][1]['decision_mode']}, with the other mode logged in shadow. "
             f"Mode A and Mode B give the same route for {cc['mode_a_b_route_agreement']:.1%} of applications.\n")
    L.append(_table(cc["arms"]))

    w = res["mode_a_weight_suggestion"]
    L.append("## Mode A pillar-weight recalibration evidence\n")
    L.append(f"{w['method']} (n={w['n']}). {w['note']}\n")
    L.append(_table([{"pillar": p, "current": w["current"][p], "suggested": w["suggested"][p]} for p in w["current"]]))
    Path(path).write_text("\n".join(L))
