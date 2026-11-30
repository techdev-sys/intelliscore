IntelliScore synthetic train/test datasets

train_*  model development: applications before 2025-04-01 (fit, early stopping, calibration)
test_*   out-of-time evaluation: applications from 2025-04-01 (holdout + recent monitoring window)

*_evidence.jsonl.gz  engine input, one evidence JSON per line
*_labels.csv         outcomes (repaid_on_time = 1 if max DPD < 30 within min(12, term) months)
*_features.csv       one row per applicant: identity, engineered features, pillars, Mode A/B scores, outcome

All applications by dataset: {'excluded': 1923, 'test': 4021, 'train': 10519, 'unlabelled': 3537}
Households already seen in an earlier split are excluded from later splits.
Synthetic people only - names, IDs and phone numbers are randomly generated.
