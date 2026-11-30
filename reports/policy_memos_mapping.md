# FLPFI Policy Memoranda 2023: what IntelliScore takes from them

Source: Fletcher School Leadership Program for Financial Inclusion, *Policy Memoranda 2023*
(Tufts University), file `2023-Memos_Final.pdf`. Page numbers are the printed page numbers.
Three memos bear directly on IntelliScore. Each claim below is quoted or paraphrased from
the memo; each control it supports is named with the code that implements it.

## Sikwila (Reserve Bank of Zimbabwe), "Leveraging Alternative Data Credit Scoring Models to Advance Access to Credit by Rural Smallholder Farmers in Zimbabwe", pp. 43-46

| What the memo says | What IntelliScore does |
|---|---|
| Under 3% of farmers use formal credit as working capital (FinScope MSME 2022); rural mobile-money penetration is 53%, used for receipts, airtime, bills and remittances but rarely for credit (FinScope Consumer 2022). | Scores exactly those footprints: digital-money inflows, airtime, utility bills (`features.py`). |
| Lenders see smallholders as high-risk because of seasonal, unpredictable cash flows (IFC 2014). | Seasonality-penalising features (`inflow_cv`, `income_recovery`) removed from Mode A after the proxy audit; the officer report prompts a seasonal-income check (`config.SUBSCORES`, `narrative.py`). |
| 99-year leases are not accepted as transferable title; women have limited land rights. | No collateral or land input is used. Gender and location are audit-only attributes (`config.PROHIBITED_FEATURE_TERMS`), and the four-fifths check is a governance gate. |
| Lists mobile phone usage, **social media activity** and digital payments as candidate data. | Social-media data is deliberately excluded (`social` is a prohibited feature term). |
| Enforce the Cyber and Data Protection Act [Chapter 12:07] and the Model Risk Governance Prudential Standard. | Consent gate stops scoring without confirmed consent; append-only audit log with consent timestamp, input hash and every model/calibration/policy version; validation report with governance verdict (`routing.py`, `audit.py`, `pipeline.py`). This supports those instruments; it is not a legal compliance opinion. |
| Pilot in the regulatory sandbox before scaling. | Governance verdict is `ACCEPT_FOR_PILOT` at most; champion/challenger replay and drift monitoring for the pilot. |
| MFIs file a **quarterly return** of the number and volume of loans to rural smallholders. | New: quarterly inclusion return by location group, number, rate and volume of approvals (`pipeline._inclusion_return`, report section). |

## Cruz (Central Bank of Brazil), "Improving Consumer Protection Issues of Digital Credit in Brazil", pp. 3-6

| What the memo says | What IntelliScore does |
|---|---|
| Risk indebtedness rose from 11.6% (2019) to 14.1% (2022) of debtors. BCB marks a person as risk-indebted on 2 of 4 criteria: income commitment above 50%; 90+ days default; simultaneous personal credit, overdraft and revolving; disposable income below the poverty line. | New: **post-loan debt-service cap**. No auto-approval if existing obligations plus this repayment exceed 50% of verified income. The officer is shown the largest amount that fits (`routing.route`, `config.AUTO_APPROVAL_MAX_DSTI`). The other three criteria need bureau or product data the thin-file applicant does not have. |
| Fast, easy digital access and repeated offers drive over-indebtedness; 50% of low-income borrowers borrowed for food, 35% to repay another loan. | The cap stops automation, not lending: on synthetic data these applicants default at about 21%, below the 25% break-even, so declining them would also lose money. |
| Disclosure that is formally compliant can still mislead. Terms should be delivered so the consumer understands them, with warnings that prompt thought and explicit, voluntary acceptance. | New: `loan_disclosure` on every assessment: amount, monthly and total repayment, cost of credit, share of income committed, plain-language warning above 30%, explicit acceptance, cooling-off period (`engine.loan_disclosure`). |

## Shifa (National Bank of Ethiopia), "Mitigating Consumer Protection Risks Regarding Mobile Banking Services in Ethiopia", pp. 7-10

| What the memo says | What IntelliScore does |
|---|---|
| Over 30% of mobile-banking complaints concern theft of funds, unauthorised transactions or theft of personal data (NBE 2022). | New: **fraud and security signals are gates, not score inputs**. `duplicate_identity` and `duplicate_device` send the case to an officer but no longer lower the score in Mode A or Mode B (`config.SECURITY_GATE_FEATURES`). A victim of account takeover is not scored as a bad payer. |
| 90% of PSNP e-payment recipients relied on agents to type their PIN; women and young people are most exposed. | Same rule. The reason code for a security hold (R11) tells the applicant an officer will contact them, not that their behaviour was poor. |
| Recommends disclosure, data protection and effective recourse. | Consumer-rights notice on every non-approval (access, correction, human review), officer overrides logged with reasons. |

## Claims in the pasted "upgrade plan" that the memos do not support

- **Sikwila** does not propose region-segmented or cohort-normalised scorecards. Normalising by a rural/urban cohort would make location a decision input, which the project prohibits. The rural adverse-impact problem was fixed instead by removing the proxy features (AIR 0.58 → 0.83, `config.py` comment). "58%" was an adverse-impact ratio, not an approval rate.
- **Cruz** does not say that *uncalibrated automated decisioning* causes over-indebtedness. The memo attributes it to an oversupply of easy, fast credit without adequate transparency.
- **Shifa** reports fraud, theft and data breaches. The memo does not mention SIM swaps or IMEI churn specifically.
- The Kenya (Gathu), Kumar & Babu, Gai Yan, World Bank, Lewis & Siddiqi and Portuguese-thesis citations are **not** in this PDF. Check them against their own sources before citing.
