"""Versioned policy configuration for the IntelliScore engine.

Every number in this module is a documented policy default taken from
``algorithm_spec.md`` or chosen explicitly where the spec leaves a choice open.
Pillar and sub-feature weights are the spec's transparent starting point. They
are NOT statistically validated until back-testing on real repayment outcomes
is complete.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

FEATURE_SCHEMA_VERSION = "v1"
BASELINE_MODEL_VERSION = "baseline-v3"
POLICY_VERSION = "policy-2026.11.3"

SCORE_MIN, SCORE_MAX = 300, 850
SCORE_SPAN = SCORE_MAX - SCORE_MIN  # 550
NEUTRAL_SUBSCORE = 50.0  # reference point for Mode A explanations
EPSILON = 1e-6

# --------------------------------------------------------------------------
# Observation windows (all end at the application timestamp)
# --------------------------------------------------------------------------
BEHAVIOUR_WINDOW_DAYS = 365
BEHAVIOUR_WINDOW_MONTHS = 12
RECENT_WINDOW_DAYS = 90
PERFORMANCE_HORIZON_MAX_MONTHS = 12  # horizon = min(12, term)
MATERIAL_ARREARS_DPD = 30  # 30+ days past due = material arrears

# --------------------------------------------------------------------------
# Feature-engineering policy choices
# --------------------------------------------------------------------------
UTILITY_GRACE_DAYS = 5  # settled within due date + grace counts as on time
UTILITY_MIN_CYCLES = 3  # fewer eligible cycles -> utility evidence insufficient
AIRTIME_MIN_TOPUPS = 3  # fewer top-ups -> cadence cannot be measured
LOW_INFLOW_FRACTION = 0.6  # month inflow < 60% of median = low-inflow event
RECOVERY_FRACTION = 0.9  # next month >= 90% of median = recovered
STRESS_OUTFLOW_RATIO = 1.10  # outflow > 110% of inflow = stressed month
STRESS_MIN_BALANCE_FRACTION = 0.02  # min balance < 2% of inflow = stressed month
INCOME_CONFLICT_TOLERANCE = 0.50  # declared vs verified income differ by > 50%
NETWORK_CONFLICT_FLAG_PCT = 25.0  # network conflict rate above this = conflict
DTI_CAP = 1000.0  # stored ratios are capped to keep records finite
LTI_CAP = 10000.0

# Policy pricing used to amortise the requested amount. Replace with the
# lender's approved interest/fee schedule.
POLICY_ANNUAL_RATE = 0.36

# Hunhu (community network) minimum sample/quality thresholds.
HUNHU_APPROVED_CONSENT_BASES = ("explicit_opt_in", "group_charter_consent")
HUNHU_MIN_RELATIONSHIPS = 3
HUNHU_MIN_OBLIGATIONS = 3

# Macro stress: bounded so it can reduce resilience but never overwhelm
# applicant-specific evidence.
MACRO_STRESS_CAP = 15.0
MACRO_STRESS_WEIGHTS = {
    "inflation_yoy_pct": 0.30,
    "utility_tariff_change_pct": 0.20,
    "fx_depreciation_pct": 0.30,
}

# --------------------------------------------------------------------------
# Sources, freshness and staleness
# --------------------------------------------------------------------------
SOURCES = ("identity", "utility", "digital_money", "airtime", "hunhu", "macro")
SOURCE_FRESHNESS_WEIGHTS = {
    "identity": 0.20,
    "utility": 0.20,
    "digital_money": 0.30,
    "airtime": 0.15,
    "hunhu": 0.10,
    "macro": 0.05,
}
FRESH_DAYS = 30  # freshness 100 at or below this age
FRESHNESS_ZERO_DAYS = 180  # freshness falls linearly to 0 at this age
STALE_AFTER_DAYS = {
    "identity": 365,
    "utility": 90,
    "digital_money": 90,
    "airtime": 90,
    "hunhu": 180,
    "macro": 62,
}
VERIFIED_STATUSES = ("verified",)

# --------------------------------------------------------------------------
# Pillars
# --------------------------------------------------------------------------
# policy-2026.11 (was stability .25, discipline .20, resilience .20). Weight
# moved to discipline, the strongest pillar on labelled data, and away from the
# stability/resilience terms that tracked seasonal income rather than repayment.
# Evidence (synthetic, holdout + monitoring): Mode A AUC 0.739 -> 0.757 and the
# rural auto-approval adverse impact ratio 0.62 -> 0.83; see the fairness
# section of reports/evaluation_report.md.
PILLAR_WEIGHTS = {
    "stability": 0.20,
    "discipline": 0.30,
    "identity": 0.20,
    "hunhu": 0.15,
    "resilience": 0.15,
}
PILLARS = tuple(PILLAR_WEIGHTS)


@dataclass(frozen=True)
class FeatureSpec:
    """An engineered feature: where it comes from and its policy direction."""

    name: str
    source: str
    window: str
    unit: str
    label: str
    direction: int  # +1 higher is better, -1 higher is riskier, 0 no policy


FEATURES: tuple[FeatureSpec, ...] = (
    # Identity
    FeatureSpec("kyc_match_score", "identity", "latest", "/100", "KYC match score", +1),
    FeatureSpec("watchlist_clear", "identity", "latest", "flag", "Sanctions/watchlist clear", +1),
    FeatureSpec("duplicate_identity", "identity", "latest", "flag", "Identity linked to another active profile", -1),
    FeatureSpec("duplicate_device", "identity", "latest", "flag", "Device linked to suspicious profiles", -1),
    FeatureSpec("identity_conflict", "identity", "latest", "flag", "Authoritative identity sources disagree", -1),
    # Stability
    FeatureSpec("utility_regularity", "utility", "12m", "%", "Utility bills settled", +1),
    FeatureSpec("utility_on_time_rate", "utility", "12m", "%", "Utility bills paid on time", +1),
    FeatureSpec("utility_continuity", "utility", "12m", "%", "Uninterrupted utility account months", +1),
    FeatureSpec("inflow_month_coverage", "digital_money", "12m", "%", "Months with verified income", +1),
    FeatureSpec("inflow_cv", "digital_money", "12m", "ratio", "Income variability (CV)", -1),
    FeatureSpec("income_floor_ratio", "digital_money", "12m", "x", "Median income to repayment", +1),
    # Discipline
    FeatureSpec("airtime_active_weeks", "airtime", "12m", "%", "Weeks with airtime activity", +1),
    FeatureSpec("airtime_cadence", "airtime", "12m", "/100", "Airtime top-up regularity", +1),
    FeatureSpec("utility_missed_rate", "utility", "12m", "%", "Utility cycles missed or late", -1),
    FeatureSpec("cashflow_stress_rate", "digital_money", "12m", "%", "Months under cash-flow stress", -1),
    FeatureSpec("recent_activity_flag", "airtime", "90d", "flag", "Activity in the last 90 days", +1),
    # Hunhu
    FeatureSpec("network_reciprocity", "hunhu", "12m", "%", "Reciprocal verified relationships", +1),
    FeatureSpec("network_reliability", "hunhu", "12m", "%", "Community obligations fulfilled", +1),
    FeatureSpec("network_stability", "hunhu", "12m", "/100", "Network stability", +1),
    FeatureSpec("network_conflict_rate", "hunhu", "12m", "%", "Conflicting network links", -1),
    # Resilience
    FeatureSpec("income_recovery", "digital_money", "12m", "%", "Recovery after low-income months", +1),
    FeatureSpec("expense_buffer", "digital_money", "12m", "%", "Disposable income buffer", +1),
    FeatureSpec("inflow_diversity", "digital_money", "12m", "count", "Independent income sources", +1),
    FeatureSpec("macro_adjusted_buffer", "digital_money", "12m", "pts", "Buffer after macro stress", +1),
    FeatureSpec("tenure_months", "airtime", "latest", "months", "Verified mobile/account tenure", +1),
    # Affordability, quality and context
    FeatureSpec("monthly_repayment", "application", "at application", "currency", "Amortised monthly repayment", 0),
    FeatureSpec("dti", "digital_money", "12m", "%", "Debt-to-income", -1),
    FeatureSpec("loan_to_income", "digital_money", "12m", "%", "Loan to annual income", -1),
    FeatureSpec("source_completeness", "quality", "at application", "%", "Verified required fields", 0),
    FeatureSpec("source_freshness", "quality", "at application", "/100", "Source freshness", 0),
    FeatureSpec("conflict_rate", "quality", "at application", "%", "Cross-source conflict rate", -1),
    FeatureSpec("macro_stress_index", "macro", "latest", "pts", "Macro-economic stress index", -1),
    FeatureSpec("thin_file_flag", "application", "latest", "flag", "No credit-bureau file (supplementary)", 0),
)
FEATURE_BY_NAME = {f.name: f for f in FEATURES}
FEATURE_NAMES = tuple(f.name for f in FEATURES)

# Fraud and account-security signals are routing gates, never score inputs
# (policy-2026.11.2). A device or identity linked to other profiles is as
# likely to mark a VICTIM of account takeover or SIM-swap as a bad payer:
# over 30% of mobile-banking complaints in Ethiopia concern theft of funds,
# unauthorised transactions or stolen personal data, and 90% of PSNP
# e-payment recipients had an agent type their PIN (Shifa, FLPFI Policy
# Memoranda 2023, pp. 7-8). The gate sends these cases to an officer; it does
# not lower anyone's creditworthiness score.
#
# Line/account tenure is treated the same way: a new SIM or wallet says more
# about SIM-swap / account-takeover risk than about willingness to pay, and
# scoring it penalises people who changed number under economic stress.
# Under MIN_TENURE_MONTHS (30 days) it triggers an identity check.
SECURITY_GATE_FEATURES = ("duplicate_identity", "duplicate_device", "tenure_months")
MIN_TENURE_MONTHS = 1.0
MODEL_INPUT_FEATURES = tuple(n for n in FEATURE_NAMES if n not in SECURITY_GATE_FEATURES)

# Required fields for ``source_completeness``. Hunhu and macro are optional
# context; their absence lowers confidence but not completeness.
REQUIRED_FEATURES = tuple(
    f.name
    for f in FEATURES
    if f.source in ("identity", "utility", "digital_money", "airtime", "application")
    and f.name != "thin_file_flag"
)


@dataclass(frozen=True)
class SubscoreSpec:
    """How a feature becomes a 0-100 subscore and enters a Mode A pillar.

    transform:
      up          normalise_up(x, low, high)
      down        normalise_down(x, low, high)
      passthrough clamp(x, 0, 100) - the feature is already a 0-100 score
      flag_good   100 if x == 1 else 0
      flag_bad    0 if x == 1 else 100
    """

    feature: str
    pillar: str
    weight: float
    transform: str
    low: float = 0.0
    high: float = 100.0


# Proxy audit (policy-2026.11): month-to-month income variability (inflow_cv)
# and "recovery after low-income months" (income_recovery) were removed from
# Mode A. Both read a predictable harvest cycle as instability: among people
# who REPAID, rural applicants scored ~0.5 SD (inflow_cv) and ~0.25 SD
# (income_recovery) lower, while each was among the weakest predictors
# (univariate AUC 0.61 and 0.54). They remain Mode B inputs, where the model
# learns their actual weight from outcomes. No audit attribute is used.
SUBSCORES: tuple[SubscoreSpec, ...] = (
    # Stability (20%)
    SubscoreSpec("utility_regularity", "stability", 0.30, "up", 50, 100),
    SubscoreSpec("utility_continuity", "stability", 0.15, "up", 25, 100),
    SubscoreSpec("inflow_month_coverage", "stability", 0.35, "up", 40, 100),
    SubscoreSpec("income_floor_ratio", "stability", 0.20, "up", 1.0, 6.0),
    # Discipline (30%)
    SubscoreSpec("utility_on_time_rate", "discipline", 0.25, "up", 40, 100),
    SubscoreSpec("airtime_active_weeks", "discipline", 0.20, "up", 30, 95),
    SubscoreSpec("airtime_cadence", "discipline", 0.20, "up", 10, 90),
    SubscoreSpec("cashflow_stress_rate", "discipline", 0.20, "down", 0, 60),
    SubscoreSpec("recent_activity_flag", "discipline", 0.15, "flag_good"),
    # Identity (20%)
    # Identity (20%). duplicate_identity / duplicate_device are security gates
    # only (see SECURITY_GATE_FEATURES); their 0.25 moved to the KYC match.
    SubscoreSpec("kyc_match_score", "identity", 0.60, "passthrough"),
    SubscoreSpec("watchlist_clear", "identity", 0.25, "flag_good"),
    SubscoreSpec("identity_conflict", "identity", 0.15, "flag_bad"),
    # Hunhu (15%)
    SubscoreSpec("network_reciprocity", "hunhu", 0.40, "up", 10, 80),
    SubscoreSpec("network_reliability", "hunhu", 0.30, "up", 50, 100),
    SubscoreSpec("network_stability", "hunhu", 0.20, "passthrough"),
    SubscoreSpec("network_conflict_rate", "hunhu", 0.10, "down", 0, 30),
    # Resilience (15%)
    # Line/account tenure is a security gate, not a score input (see
    # SECURITY_GATE_FEATURES); its 0.15 moved to the two buffers.
    SubscoreSpec("expense_buffer", "resilience", 0.50, "up", 0, 35),
    SubscoreSpec("inflow_diversity", "resilience", 0.15, "up", 1, 5),
    SubscoreSpec("macro_adjusted_buffer", "resilience", 0.35, "up", -15, 30),
)
SUBSCORE_BY_FEATURE = {s.feature: s for s in SUBSCORES}
HUNHU_FEATURES = tuple(s.feature for s in SUBSCORES if s.pillar == "hunhu")

# Pillar a feature's explanation is attributed to (Mode B SHAP aggregation).
FEATURE_PILLAR = {s.feature: s.pillar for s in SUBSCORES}
FEATURE_PILLAR.update(
    {
        "utility_missed_rate": "discipline",
        "inflow_cv": "stability",  # Mode B only
        "income_recovery": "resilience",  # Mode B only
        "monthly_repayment": "affordability",
        "dti": "affordability",
        "loan_to_income": "affordability",
        "source_completeness": "data_quality",
        "source_freshness": "data_quality",
        "conflict_rate": "data_quality",
        "macro_stress_index": "resilience",
        "thin_file_flag": "supplementary",
    }
)

# --------------------------------------------------------------------------
# Mode A quality multiplier
# --------------------------------------------------------------------------
QM_BASE = 0.70
QM_COMPLETENESS_WEIGHT = 0.30
QM_MAX_CONFLICT_PENALTY = 0.15
QM_MIN, QM_MAX = 0.50, 1.00

# --------------------------------------------------------------------------
# Confidence and routing
# --------------------------------------------------------------------------
CONF_MISSING_WEIGHT = 0.35
CONF_CONFLICT_WEIGHT = 0.25
CONF_STALE_WEIGHT = 0.20
CONF_NO_CALIBRATION_PENALTY = 10.0
CONFIDENCE_REVIEW_THRESHOLD = 80.0

# --------------------------------------------------------------------------
# Harmonised score scale (both modes)
# --------------------------------------------------------------------------
# A calibrated score is a fixed function of the probability it represents:
#
#     score = SCALE_OFFSET + SCALE_FACTOR * ln(odds of repaying)
#
# anchored at SCALE_ANCHOR_SCORE points = SCALE_ANCHOR_ODDS : 1 good:bad, and
# every SCALE_PDO points doubles the odds. Mode A and Mode B both map their
# calibrated log-odds onto this one scale, so a given score means the same
# probability of default whichever mode produced it.
# Textbook scorecard scaling (Siddiqi): 600 points = 50:1 good:bad odds,
# 20 points to double the odds.
SCALE_ANCHOR_SCORE = 600
SCALE_ANCHOR_ODDS = 50.0  # 50:1 = PD 1.96%
SCALE_PDO = 20.0
SCALE_FACTOR = SCALE_PDO / math.log(2)
SCALE_OFFSET = SCALE_ANCHOR_SCORE - SCALE_FACTOR * math.log(SCALE_ANCHOR_ODDS)
SCALE_VERSION = f"log-odds-{SCALE_ANCHOR_SCORE}@{SCALE_ANCHOR_ODDS:g}:1-pdo{SCALE_PDO:g}"


def score_from_log_odds(log_odds: float) -> float:
    """Unrounded, unclamped score for a log-odds of repaying."""
    return SCALE_OFFSET + SCALE_FACTOR * log_odds


def score_from_pd(pd: float) -> float:
    pd = min(max(pd, 1e-9), 1 - 1e-9)
    return score_from_log_odds(math.log((1 - pd) / pd))


def pd_from_score(score: float) -> float:
    return 1.0 / (1.0 + math.exp((score - SCALE_OFFSET) / SCALE_FACTOR))


# --------------------------------------------------------------------------
# Economic cut-offs (decisions are set in probability of default, not score)
# --------------------------------------------------------------------------
# Break-even: lending is worthwhile while expected gain on good loans exceeds
# expected loss on bad ones, i.e. odds(good:bad) > LOSS_GIVEN_DEFAULT / NET_MARGIN.
# Both inputs are per unit of principal and are placeholders: replace them with
# the lender's approved pricing, funding cost and recovery experience.
NET_MARGIN_ON_GOOD_LOAN = 0.20  # interest + fees - funding, servicing and acquisition cost
LOSS_GIVEN_DEFAULT = 0.60  # share of principal lost when a loan defaults
BREAK_EVEN_PD = NET_MARGIN_ON_GOOD_LOAN / (NET_MARGIN_ON_GOOD_LOAN + LOSS_GIVEN_DEFAULT)  # 25%
# Policy cut-offs (policy-2026.11.3), set by risk appetite and kept below the
# break-even PD, which is reported alongside them:
#   PD <= 6%        auto-approval eligible
#   6% < PD <= 15%  referral to a credit officer (human-in-the-loop review)
#   PD > 15%        decline recommended
# On the synthetic holdout the 15-25% PD band defaults at ~22%: barely
# profitable at the placeholder margin/LGD, so declining it is a deliberate
# tightening of appetite, not a break-even decision.
# 6%, not 5%: at 5% Mode A auto-approved rural applicants at 0.796 of the
# urban rate (four-fifths fail) because rural Mode A PDs cluster at 5-7%;
# Mode A is equally calibrated for both groups there, so the gap is not a
# model bias and location may not be used to close it. At 6%: 0.86 (A),
# 0.98 (B); auto-approved loans still default at ~3-4% on the holdout.
AUTO_APPROVAL_MAX_PD = 0.06
DECLINE_MIN_PD = 0.15  # PD strictly above this -> decline recommended
assert DECLINE_MIN_PD <= BREAK_EVEN_PD, "decline cut-off must not exceed break-even"

# Score bands, defined by the PD each band guarantees (score >= lower bound
# <=> PD <= the band's PD), so they hold for both modes.
SCORE_BAND_MAX_PD = (("Excellent", 0.02), ("Very good", AUTO_APPROVAL_MAX_PD), ("Good", 0.10), ("Fair", DECLINE_MIN_PD))


def min_score_for_pd(pd: float) -> int:
    """Lowest integer score whose PD is at most ``pd``."""
    return math.ceil(score_from_pd(pd) - 1e-9)


def score_bands() -> list[tuple[str, int, int]]:
    """[(label, lowest score, highest score)] from best to worst, covering 300-850."""
    out, hi = [], SCORE_MAX
    for label, pd in SCORE_BAND_MAX_PD:
        lo = min_score_for_pd(pd)
        out.append((label, lo, hi))
        hi = lo - 1
    out.append(("Poor", SCORE_MIN, hi))
    return out

KYC_CRITICAL_MIN = 70.0  # kyc_match_score below this = critical identity failure
# A weighted KYC average can mask one failed field, so the critical fields
# also have individual minimums (0-1 match scores).
IDENTITY_FIELD_CRITICAL_MIN = {"name_match": 0.60, "national_id_match": 0.90}
DTI_DECLINE_THRESHOLD = 40.0
# Responsible-lending cap on AUTOMATED approval. Post-loan debt service =
# (existing obligations + this loan's repayment) / verified monthly income.
# The Central Bank of Brazil counts income commitment above 50% as one of its
# four markers of risk indebtedness, and links fast, easy digital credit to
# over-indebtedness (Cruz, FLPFI Policy Memoranda 2023, pp. 3-6). Above the
# cap the application is never auto-approved: an officer checks affordability
# or offers the largest amount that fits under the cap. It does not decline:
# on the synthetic data these applicants default at ~21%, below break-even.
AUTO_APPROVAL_MAX_DSTI = 50.0
# Exposure cap on THIS loan: its repayment may take at most this share of
# average monthly verified wallet inflow before automated approval stops and
# the officer is shown a reduced amount. Same effect as the cap above: it
# withholds automation, it never declines.
AUTO_APPROVAL_MAX_REPAYMENT_TO_INFLOW = 30.0
DISCLOSURE_WARN_DSTI = 30.0  # disclosure carries an affordability warning above this
COOLING_OFF_DAYS = 7  # placeholder: set to the lender's / regulator's cancellation period
# Score cut-offs used ONLY when no labelled calibration is loaded (Mode A
# uncalibrated index, 300 + 5.5 * pillar score). A calibrated assessment is
# routed on its probability of default with the PD cut-offs above.
AUTO_APPROVAL_SCORE = 720
REVIEW_SCORE = 580

ROUTE_BLOCKED = "BLOCKED"
ROUTE_REVIEW = "MANUAL_REVIEW"
ROUTE_DECLINE = "DECLINE_RECOMMENDED"
ROUTE_AUTO = "AUTO_APPROVAL_ELIGIBLE"

# Attributes that must never be decision features. Synthetic audit groups are
# stored separately and used only for fairness monitoring. Matched against
# whole underscore-separated tokens (prefix match), so "age" flags "age_years"
# but not "inflow_month_coverage".
PROHIBITED_FEATURE_TERMS = (
    "ethnic", "tribe", "religio", "church", "politic", "party", "gender", "sex",
    "marital", "age", "birth", "dob", "disab", "pregnan", "region", "rural", "urban",
    "language", "totem", "opinion", "social", "nationality",
)
FAIRNESS_MIN_ADVERSE_IMPACT_RATIO = 0.80  # four-fifths rule, audit alert


def is_prohibited_feature(name: str) -> bool:
    tokens = name.lower().split("_")
    return any(tok.startswith(term) for tok in tokens for term in PROHIBITED_FEATURE_TERMS)


# --------------------------------------------------------------------------
# Champion / challenger
# --------------------------------------------------------------------------
# The transparent scorecard (Mode A) decides by default. A fixed, deterministic
# share of applications (hash of the application id, so a re-submission lands
# in the same arm) is decided by the challenger (Mode B) to benchmark it on live
# outcomes without exposing the whole book. The other mode always runs in
# shadow and is logged for comparison.
CHAMPION_MODE = "A"
CHALLENGER_MODE = "B"
CHALLENGER_SHARE = 0.15
CHALLENGER_SALT = "cc-2026.11"  # change to re-randomise arms (new experiment)


# --------------------------------------------------------------------------
# Adverse-action reason codes
# --------------------------------------------------------------------------
# Plain-language, actionable reasons given to an applicant who is not
# auto-approved, chosen from the factors that lowered the score most. Codes are
# stable so complaints and disputes can be tracked by code.
@dataclass(frozen=True)
class ReasonCode:
    code: str
    reason: str
    action: str


_SEASONAL = "If your income is seasonal, ask for an officer review and explain your income calendar."
_SMALLER = "A smaller amount or a longer term lowers the monthly repayment."
_ID = ("R10", "Identity details could not be fully matched", "Bring your national ID to a branch to confirm your details.")
_FRAUD = ("R11", "An identity or fraud check needs an officer's review", "An officer will contact you; bring your national ID.")
_HUNHU = ("R12", "Limited verified community (Hunhu) evidence", "Ask your savings group or burial society to confirm your membership.")
_LATE = ("R02", "Utility bills often paid after the due date", "Paying bills by the due date for the next few months will improve this.")
_MOBILE = ("R07", "Limited mobile activity over the last 12 months", "Link the mobile number you use most.")
_MACRO = ("R16", "Thin buffer once current inflation and exchange-rate pressure are allowed for", _SMALLER)
_AFFORD = ("R18", "Repayments would be high relative to verified income", "Ask for a smaller amount or a longer term.")
_DATA = ("R19", "Some information could not be verified or was out of date",
         "Share up-to-date statements; you can also ask us to correct wrong data.")

REASON_CODES: dict[str, ReasonCode] = {
    k: ReasonCode(*v)
    for k, v in {
        "utility_regularity": ("R01", "Few utility bills settled in the last 12 months",
                               "Settle outstanding bills, or share statements for any utility account in your name."),
        "utility_on_time_rate": _LATE,
        "utility_missed_rate": _LATE,
        "utility_continuity": ("R03", "Gaps in utility account history",
                               "Share statements for any other utility account (electricity, council, water) you pay."),
        "inflow_month_coverage": ("R04", "Insufficient transaction continuity: months with no verified income in the last 12 months",
                                  "Link other wallets or accounts that receive your income."),
        "inflow_cv": ("R05", "Income varies widely between months", _SEASONAL),
        "income_floor_ratio": ("R06", "Typical monthly income is low relative to the repayment", _SMALLER),
        "airtime_active_weeks": _MOBILE,
        "airtime_cadence": _MOBILE,
        "recent_activity_flag": ("R08", "No account activity in the last 90 days",
                                 "Use your linked accounts normally for a few weeks, then re-apply."),
        "cashflow_stress_rate": ("R09", "Months where spending exceeded income or the balance ran very low",
                                 "Keeping a small balance in your wallet each month will improve this."),
        "kyc_match_score": _ID,
        "pillar_identity": _ID,
        "watchlist_clear": _FRAUD,
        "duplicate_identity": _FRAUD,
        "duplicate_device": _FRAUD,
        "identity_conflict": _FRAUD,
        "network_reciprocity": _HUNHU,
        "network_reliability": _HUNHU,
        "network_stability": _HUNHU,
        "network_conflict_rate": _HUNHU,
        "pillar_hunhu": _HUNHU,
        "income_recovery": ("R13", "Slow recovery after low-income months", _SEASONAL),
        "expense_buffer": ("R14", "Little income left after regular spending", _SMALLER),
        "inflow_diversity": ("R15", "Income comes mainly from a single source", "Link accounts that receive any other income you have."),
        "macro_adjusted_buffer": _MACRO,
        "macro_stress_index": _MACRO,
        "tenure_months": ("R17", "Short verified mobile or account history", "Link your longest-held mobile number or account."),
        "dti": _AFFORD,
        "loan_to_income": _AFFORD,
        "monthly_repayment": _AFFORD,
        "source_completeness": _DATA,
        "source_freshness": _DATA,
        "conflict_rate": _DATA,
        "data_quality_adjustment": _DATA,
        "pillar_stability": ("R20", "Income and household stability evidence is weaker than typical",
                             "Link the accounts that receive your income and pay your bills."),
        "pillar_discipline": ("R21", "Payment and top-up history is less regular than typical",
                              "Paying bills and topping up regularly for a few months will improve this."),
        "pillar_resilience": ("R22", "Limited buffer to absorb a drop in income", _SMALLER),
    }.items()
}
REASON_CODE_MAX = 3  # reasons given per applicant
REASON_CODE_MIN_POINTS = 0.5  # ignore factors that lowered the score by less than this

CONSUMER_RIGHTS_NOTICE = (
    "You can ask for a copy of the information used to assess you, ask us to correct anything that is wrong, "
    "and ask for a credit officer to review this outcome. A review does not rely on the score alone: tell us "
    "about anything the data does not show, such as seasonal income. Disputes are logged and answered in writing."
)
