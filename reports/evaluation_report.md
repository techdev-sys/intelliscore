# IntelliScore validation report (synthetic data)

> **Synthetic data.** Every number below comes from a simulated population (see `intelliscore/synthetic.py`). It shows that the pipeline, metrics and governance checks work. It is **not** evidence that the weights or the model are valid for real lending. Re-run on real, verified repayment outcomes before production.

Generated 2026-11-24T08:58:12+00:00 | dataset `synthetic-s7-n20000` | Mode B `xgb-modeB-dfc298b37c` | calibration `platt-8b92ec90b1`

## Governance verdict: **ACCEPT_FOR_PILOT**

| check | pass |
|---|---|
| holdout_auc_ok | True |
| calibration_ece_ok | True |
| no_prohibited_features | True |
| lineage_versions_present | True |
| explanation_stability_ok | True |
| scoring_latency_ok | True |
| no_auto_approval_above_dsti_cap | True |
| fairness_four_fifths_ok | True |

## One score scale, PD-based cut-offs

Both modes publish `score = 487.12 + 28.8539 * ln(odds of repaying); 20 points double the odds`, so a score means the same probability of default (PD) in Mode A and Mode B. Routing is set in PD: auto-approval when PD <= 6% (risk appetite); referral to a credit officer when 6% < PD <= 15%; decline recommended when PD > 15%. For reference, break-even PD = margin / (margin + LGD) = 0.20 / (0.20 + 0.60) = 25%, so the decline cut-off is a tighter risk appetite than break-even. Margin and LGD are placeholders for the lender's own pricing and recovery data.

| pd | score |
|---|---|
| 0.005 | 639.9 |
| 0.01 | 619.7 |
| 0.02 | 599.4 |
| 0.06 | 566.5 |
| 0.1 | 550.5 |
| 0.15 | 537.2 |
| 0.25 | 518.8 |
| 0.5 | 487.1 |

PD at a given score, by mode (one shared function, so the columns match by construction):

| score | pd_mode_a | pd_mode_b |
|---|---|---|
| 450 | 0.783568 | 0.783568 |
| 500 | 0.390244 | 0.390244 |
| 550 | 0.101638 | 0.101638 |
| 600 | 0.019608 | 0.019608 |
| 650 | 0.003523 | 0.003523 |
| 720 | 0.000312 | 0.000312 |

## Data and splits

Label: repaid_on_time = max_dpd < 30 within min(12, term) months. Labelled default rate: 14.8%. Labelled but unscorable (critical identity/consent fields missing): 162.

| split | n | dropped_household_overlap |
|---|---|---|
| calibration | 3228 | 507 |
| early_stop | 1581 | 219 |
| holdout | 3309 | 690 |
| monitoring | 1909 | 507 |
| train | 6436 | 0 |

## Mode A vs Mode B (out-of-time)

| window | mode | n | ROC-AUC | Gini | KS | PR-AUC (default) | Brier | ECE | default rate |
|---|---|---|---|---|---|---|---|---|---|
| calibration | A | 2721 | 0.7593 | 0.5186 | 0.3961 | 0.3659 | 0.1025 | 0.0095 | 0.1352 |
| calibration | B | 2721 | 0.7912 | 0.5824 | 0.4341 | 0.4462 | 0.0957 | 0.0132 | 0.1352 |
| holdout | A | 2619 | 0.7359 | 0.4719 | 0.3565 | 0.3172 | 0.1017 | 0.0159 | 0.1294 |
| holdout | B | 2619 | 0.7835 | 0.567 | 0.4307 | 0.4115 | 0.0943 | 0.0184 | 0.1294 |
| monitoring | A | 1402 | 0.7758 | 0.5516 | 0.4283 | 0.4981 | 0.13 | 0.0502 | 0.1912 |
| monitoring | B | 1402 | 0.8248 | 0.6497 | 0.5139 | 0.5708 | 0.1192 | 0.0475 | 0.1912 |

Both modes are Platt-calibrated on the calibration window (Mode A on its pillar index, Mode B on the XGBoost log-odds) and then mapped onto the shared score scale above.

### Holdout - Mode A: calibration by score band

| band | n | observed_default_rate | mean_predicted_default |
|---|---|---|---|
| 300-537 | 767 | 0.2595 | 0.2652 |
| 538-550 | 377 | 0.13 | 0.1222 |
| 551-566 | 532 | 0.0902 | 0.0788 |
| 567-599 | 750 | 0.0507 | 0.0389 |
| 600-850 | 193 | 0.0259 | 0.0146 |

### Holdout - Mode A: routing outcomes (after all policy gates)

| routing | n | share | default_rate | share_of_all_defaults |
|---|---|---|---|---|
| AUTO_APPROVAL_ELIGIBLE | 315 | 0.1203 | 0.0413 | 0.0383 |
| MANUAL_REVIEW | 1545 | 0.5899 | 0.123 | 0.5605 |
| DECLINE_RECOMMENDED | 759 | 0.2898 | 0.1792 | 0.4012 |

| threshold | share | precision_repay | recall_repayers | default_rate | precision_default | recall_defaulters |
|---|---|---|---|---|---|---|
| PD<=6% (score>=567) | 0.3601 | 0.9544 | 0.3947 | 0.0456 |  |  |
| PD>15% decline (score<538) | 0.2887 |  |  |  | 0.2619 | 0.5841 |

### Holdout - Mode B: calibration by score band

| band | n | observed_default_rate | mean_predicted_default |
|---|---|---|---|
| 300-537 | 686 | 0.3003 | 0.2978 |
| 538-550 | 356 | 0.1517 | 0.1208 |
| 551-566 | 489 | 0.0941 | 0.0782 |
| 567-599 | 716 | 0.0335 | 0.0377 |
| 600-850 | 372 | 0.0242 | 0.0123 |

### Holdout - Mode B: routing outcomes (after all policy gates)

| routing | n | share | default_rate | share_of_all_defaults |
|---|---|---|---|---|
| AUTO_APPROVAL_ELIGIBLE | 393 | 0.1501 | 0.0305 | 0.0354 |
| MANUAL_REVIEW | 1537 | 0.5869 | 0.1288 | 0.5841 |
| DECLINE_RECOMMENDED | 689 | 0.2631 | 0.1872 | 0.3805 |

| threshold | share | precision_repay | recall_repayers | default_rate | precision_default | recall_defaulters |
|---|---|---|---|---|---|---|
| PD<=6% (score>=567) | 0.415 | 0.9696 | 0.4623 | 0.0304 |  |  |
| PD>15% decline (score<538) | 0.2585 |  |  |  | 0.3013 | 0.6018 |

## Stability over time

Score PSI vs training (< 0.10 stable, 0.10-0.25 monitor, > 0.25 investigate):

| mode | holdout | monitoring |
|---|---|---|
| A | 0.0112 | 0.0485 |
| B | 0.0039 | 0.054 |

SHAP pillar-importance rank correlation vs training, by quarter:

| quarter | spearman |
|---|---|
| 2023Q3 | 1.0 |
| 2023Q4 | 1.0 |
| 2024Q1 | 0.952 |
| 2024Q2 | 0.929 |
| 2024Q3 | 0.905 |
| 2024Q4 | 0.905 |
| 2025Q1 | 0.929 |
| 2025Q2 | 1.0 |
| 2025Q3 | 0.976 |
| 2025Q4 | 0.905 |
| 2026Q1 | 0.905 |
| 2026Q2 | 0.929 |

### Explanation stability (Mode B retrained with 5 seeds, 800 holdout applicants)

Kendall's W: 1 = every seed ranks the features identically for an applicant. Governance threshold: mean per-applicant W >= 0.85.

| n_seeds | n_applicants | per_applicant_w_mean | per_applicant_w_p10 | share_applicants_w_ge_threshold | global_importance_w | top4_adverse_agreement_mean |
|---|---|---|---|---|---|---|
| 5 | 800 | 0.9613 | 0.9367 | 1.0 | 0.9835 | 0.7234 |

Top Mode B features (mean |SHAP|, log-odds):

| feature | mean_abs_shap |
|---|---|
| pillar_discipline | 0.55417 |
| dti | 0.20074 |
| pillar_stability | 0.16062 |
| pillar_resilience | 0.12413 |
| kyc_match_score | 0.11024 |
| airtime_active_weeks | 0.10178 |
| airtime_cadence | 0.09553 |
| network_reliability | 0.09483 |
| pillar_hunhu | 0.09209 |
| income_floor_ratio | 0.08983 |
| utility_missed_rate | 0.08858 |
| network_stability | 0.05999 |
| macro_adjusted_buffer | 0.05974 |
| pillar_identity | 0.04 |
| expense_buffer | 0.03358 |

## Population drift vs training (PSI and KS per input)

PSI < 0.10 stable, 0.10-0.25 monitor, > 0.25 investigate. The training reference is saved as `artifacts/drift_reference.json`; run `python -m intelliscore.cli monitor <batch.jsonl.gz>` on live applications.

**holdout** - investigate: none; monitor: none; economy-wide context shifted: macro_stress_index

| column | n | psi | ks | missing_rate_ref | missing_rate_now | status |
|---|---|---|---|---|---|---|
| macro_stress_index | 2619 | 5.4552 | 0.75 | 0.0 | 0.0 | context |
| utility_on_time_rate | 1546 | 0.0375 | 0.099 | 0.41 | 0.4097 | stable |
| utility_missed_rate | 1546 | 0.0373 | 0.0869 | 0.41 | 0.4097 | stable |
| utility_regularity | 1546 | 0.0203 | 0.0714 | 0.41 | 0.4097 | stable |
| macro_adjusted_buffer | 2535 | 0.0186 | 0.0389 | 0.0292 | 0.0321 | stable |
| inflow_cv | 2535 | 0.0159 | 0.0311 | 0.0292 | 0.0321 | stable |
| loan_to_income | 2535 | 0.0141 | 0.0461 | 0.0292 | 0.0321 | stable |
| network_stability | 1563 | 0.0127 | 0.0254 | 0.4041 | 0.4032 | stable |
| airtime_active_weeks | 2539 | 0.0124 | 0.028 | 0.0291 | 0.0305 | stable |
| repayment_score@A | 2619 | 0.0112 | 0.0485 | 0.0 | 0.0 | stable |

**monitoring** - investigate: income_floor_ratio, macro_adjusted_buffer, monthly_repayment; monitor: none; economy-wide context shifted: macro_stress_index

| column | n | psi | ks | missing_rate_ref | missing_rate_now | status |
|---|---|---|---|---|---|---|
| macro_stress_index | 1402 | 5.4552 | 0.75 | 0.0 | 0.0 | context |
| income_floor_ratio | 1357 | 0.5752 | 0.3223 | 0.0292 | 0.0321 | investigate |
| macro_adjusted_buffer | 1357 | 0.3382 | 0.2296 | 0.0292 | 0.0321 | investigate |
| monthly_repayment | 1402 | 0.3157 | 0.2068 | 0.0 | 0.0 | investigate |
| probability_of_default@B | 1402 | 0.0574 | 0.0841 | 0.0 | 0.0 | stable |
| repayment_score@B | 1402 | 0.054 | 0.0886 | 0.0 | 0.0 | stable |
| repayment_score@A | 1402 | 0.0485 | 0.0883 | 0.0 | 0.0 | stable |
| probability_of_default@A | 1402 | 0.0481 | 0.0814 | 0.0 | 0.0 | stable |
| utility_missed_rate | 854 | 0.0363 | 0.0759 | 0.41 | 0.3909 | stable |
| loan_to_income | 1357 | 0.0299 | 0.0804 | 0.0292 | 0.0321 | stable |

## Fairness audit (holdout + monitoring)

Audit groups are never decision features. They are generated separately and used only here.

**region - Mode A**

| region | n | observed_default_rate | mean_score | auto_approval_rate | decline_rate | auto_rate_among_repayers | default_rate_among_auto | roc_auc | adverse_impact_ratio |
|---|---|---|---|---|---|---|---|---|---|
| rural | 1522 | 0.1557 | 549.0 | 0.0926 | 0.3344 | 0.1058 | 0.0355 | 0.738 | 0.8606 |
| urban | 2499 | 0.1481 | 556.0 | 0.1076 | 0.2777 | 0.1217 | 0.0372 | 0.7652 | 1.0 |

**region - Mode B**

| region | n | observed_default_rate | mean_score | auto_approval_rate | decline_rate | auto_rate_among_repayers | default_rate_among_auto | roc_auc | adverse_impact_ratio |
|---|---|---|---|---|---|---|---|---|---|
| rural | 1522 | 0.1557 | 554.9 | 0.1294 | 0.2976 | 0.151 | 0.0152 | 0.8089 | 0.9825 |
| urban | 2499 | 0.1481 | 558.7 | 0.1317 | 0.2637 | 0.1484 | 0.0395 | 0.7985 | 1.0 |

**sex - Mode A**

| sex | n | observed_default_rate | mean_score | auto_approval_rate | decline_rate | auto_rate_among_repayers | default_rate_among_auto | roc_auc | adverse_impact_ratio |
|---|---|---|---|---|---|---|---|---|---|
| female | 1949 | 0.1596 | 552.9 | 0.099 | 0.3155 | 0.1142 | 0.0311 | 0.7787 | 0.9456 |
| male | 2072 | 0.1429 | 553.7 | 0.1047 | 0.2838 | 0.1171 | 0.0415 | 0.7287 | 1.0 |

**sex - Mode B**

| sex | n | observed_default_rate | mean_score | auto_approval_rate | decline_rate | auto_rate_among_repayers | default_rate_among_auto | roc_auc | adverse_impact_ratio |
|---|---|---|---|---|---|---|---|---|---|
| female | 1949 | 0.1596 | 556.1 | 0.1272 | 0.2971 | 0.1471 | 0.0282 | 0.8133 | 0.9478 |
| male | 2072 | 0.1429 | 558.4 | 0.1342 | 0.2572 | 0.1515 | 0.0324 | 0.7908 | 1.0 |

**Remediation in policy-2026.11.** A proxy audit found that month-to-month income variability (`inflow_cv`) and recovery after low-income months (`income_recovery`) scored rural applicants who repaid about 0.5 and 0.25 SD lower while being among the weakest predictors: they read a harvest cycle as instability. Both were removed from Mode A (Mode B still learns them), and pillar weight moved from stability/resilience to discipline. No audit attribute is used in any decision. Referrals (PD between the auto-approval and decline cut-offs) go to an officer, whose report now prompts a seasonal-income check instead of flagging it as a concern.

**Fraud signals are gates, not score inputs (policy-2026.11.2).** An identity or device linked to other profiles sends the case to an officer but no longer lowers the score in either mode: in mobile money such a link often marks a victim of account takeover (over 30% of complaints in Ethiopia concern theft of funds or data; Shifa, FLPFI Policy Memoranda 2023).

### Proxy detection

| group | auc_predicting_group_from_features | alert | strongest_associated_features |
|---|---|---|---|
| region | 0.6657 | False | inflow_cv, inflow_month_coverage, pillar_stability, loan_to_income, utility_missed_rate |
| sex | 0.5188 | False | utility_missed_rate, pillar_hunhu, utility_on_time_rate, network_reciprocity, source_completeness |

Prohibited feature names found: none

## Missing-data and source-outage behaviour (400 holdout applications)

| scenario | mode | mean_score | mean_score_change_vs_baseline | mean_confidence | share_manual_review | share_auto_approval | share_scoring_stopped |
|---|---|---|---|---|---|---|---|
| baseline | A | 553.9 | 0.0 | 93.1 | 0.6 | 0.135 | 0.0 |
| baseline | B | 559.1 | 0.0 | 93.1 | 0.603 | 0.163 | 0.0 |
| hunhu_missing | A | 554.8 | 0.9 | 89.8 | 0.848 | 0.0 | 0.0 |
| hunhu_missing | B | 558.0 | -1.2 | 89.8 | 0.848 | 0.0 | 0.0 |
| digital_money_outage | A | 528.2 | -25.7 | 85.2 | 1.0 | 0.0 | 0.0 |
| digital_money_outage | B | 555.4 | -3.7 | 85.2 | 1.0 | 0.0 | 0.0 |
| utility_outage | A | 543.1 | -10.9 | 90.8 | 0.608 | 0.072 | 0.0 |
| utility_outage | B | 558.2 | -0.9 | 90.8 | 0.615 | 0.16 | 0.0 |
| airtime_outage | A | 544.8 | -9.2 | 91.1 | 0.6 | 0.08 | 0.0 |
| airtime_outage | B | 551.4 | -7.7 | 91.1 | 0.623 | 0.133 | 0.0 |
| identity_outage | A |  | 0.0 |  | 1.0 | 0.0 | 1.0 |
| identity_outage | B |  | 0.0 |  | 1.0 | 0.0 | 1.0 |

## Responsible lending: post-loan debt-service cap

No application is auto-approved if all its loan repayments, including this one, would take more than 50% of verified monthly income (the Central Bank of Brazil's income-commitment marker of risk indebtedness; Cruz, FLPFI Policy Memoranda 2023). Such cases go to an officer, who sees the largest amount that fits under the cap. The cap never declines on its own. 40.3% of out-of-time applications are above the cap (default rate 0.2148 vs 0.1079 within it). Auto-approvals above the cap: 0.

| mode | auto_approved | default_rate_auto | withheld_by_cap | default_rate_withheld |
|---|---|---|---|---|
| A | 410 | 0.0366 | 258 | 0.0814 |
| B | 526 | 0.0304 | 298 | 0.0403 |

Every assessment also carries a `loan_disclosure` block (amount, monthly and total repayment, cost of credit, share of income committed, plain-language warning, explicit acceptance, cooling-off period).

## Quarterly inclusion return (number and volume of approvals by location)

The return proposed for alternative-data lenders in Zimbabwe (Sikwila, FLPFI Policy Memoranda 2023). Location is an audit attribute: it is reported here and never used in a decision. Approved = auto-approval eligible; referred cases are decided by officers.

| quarter | region | applications | approved_a | approval_rate_a | volume_a | default_rate_approved_a | approved_b | approval_rate_b | volume_b | default_rate_approved_b |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025Q2 | rural | 508 | 57 | 0.1122 | 21140.0 | 0.0175 | 76 | 0.1496 | 27790.0 | 0.0132 |
| 2025Q2 | urban | 808 | 98 | 0.1213 | 47870.0 | 0.0714 | 119 | 0.1473 | 60000.0 | 0.0588 |
| 2025Q3 | rural | 475 | 56 | 0.1179 | 23190.0 | 0.0536 | 73 | 0.1537 | 27070.0 | 0.0137 |
| 2025Q3 | urban | 828 | 104 | 0.1256 | 55500.0 | 0.0192 | 125 | 0.151 | 65810.0 | 0.024 |
| 2025Q4 | rural | 274 | 19 | 0.0693 | 6910.0 | 0.0 | 32 | 0.1168 | 12030.0 | 0.0 |
| 2025Q4 | urban | 423 | 36 | 0.0851 | 14630.0 | 0.0278 | 46 | 0.1087 | 17240.0 | 0.0435 |
| 2026Q1 | rural | 204 | 9 | 0.0441 | 2230.0 | 0.1111 | 15 | 0.0735 | 3740.0 | 0.0667 |
| 2026Q1 | urban | 337 | 28 | 0.0831 | 9790.0 | 0.0 | 36 | 0.1068 | 10920.0 | 0.0278 |
| 2026Q2 | rural | 61 | 0 | 0.0 | 0.0 |  | 1 | 0.0164 | 100.0 | 0.0 |
| 2026Q2 | urban | 103 | 3 | 0.0291 | 900.0 | 0.0 | 3 | 0.0291 | 900.0 | 0.0 |

## Scoring latency (200 holdout applications, in-process)

Limit: p95 < 2.0 s per assessment.

| mode | p50 | p95 | max |
|---|---|---|---|
| A | 0.0011 | 0.0016 | 0.0027 |
| B | 0.004 | 0.0053 | 0.0071 |

## Champion / challenger replay (holdout + monitoring)

Mode A decides; a deterministic 15% of applications (hash of application id) are decided by Mode B, with the other mode logged in shadow. Mode A and Mode B give the same route for 88.6% of applications.

| arm | decision_mode | n | share | auto_share | default_rate_auto | review_share | decline_share | default_rate_declined |
|---|---|---|---|---|---|---|---|---|
| champion | A | 3381 | 0.8408 | 0.1017 | 0.0407 | 0.5983 | 0.2999 | 0.2209 |
| challenger | B | 640 | 0.1592 | 0.1359 | 0.0115 | 0.5781 | 0.2859 | 0.1749 |

## Mode A pillar-weight recalibration evidence

logistic regression of repaid_on_time on the five pillar scores (train split, Hunhu present); positive coefficients normalised to 1 (n=3835). Evidence for the recalibration required by the spec. Adopt only through the policy change process.

| pillar | current | suggested |
|---|---|---|
| stability | 0.2 | 0.182 |
| discipline | 0.3 | 0.302 |
| identity | 0.2 | 0.288 |
| hunhu | 0.15 | 0.169 |
| resilience | 0.15 | 0.059 |
