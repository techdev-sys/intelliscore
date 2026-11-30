"""Synthetic applicant population tailored to the IntelliScore problem.

Causal story (hidden from the model):

    latent traits  ->  raw alternative-data evidence  ->  engineered features
          |
          +--> repayment outcome (+ future macro shock, household shock, fraud)

Each applicant has correlated latent traits - income capacity, payment
discipline, financial resilience and community reliability - plus a fraud
flag and a household random effect. Evidence (utility bills, mobile-money
statements, airtime top-ups, Hunhu/mukando records, identity checks) is
generated as NOISY observations of those traits, and the repayment label is
drawn from the traits, the loan burden and the macro stress during the
performance window (which is unknown at application time). Features never
feed the label directly, so models must genuinely learn the signal.

Context is Zimbabwe-flavoured but every number is illustrative: informal
traders, salaried workers, smallholder farmers with harvest-season income,
transport/gig workers and remittance-dependent households; EcoCash/OneMoney
style wallets; ZESA/council utility bills; mukando (ROSCA) and burial-society
groups; a ZiG-transition style macro shock. No real person or record is used.

Realism caveats (documented, not hidden):
* Outcomes exist for every consented application, as if from an approve-all
  pilot. Real data only has outcomes for booked loans (reject inference).
* Audit groups (region, sex) are generated ONLY for fairness monitoring and are
  never present in the evidence the engine reads.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import config as C
from .features import amortised_repayment

APPLICATION_START = date(2023, 7, 1)
APPLICATION_END = date(2026, 6, 30)
DATA_CUTOFF = date(2026, 9, 30)  # outcomes observed up to this date

SEGMENTS: dict[str, dict[str, float]] = {
    #                     share  income  volatility  gap   utility  hunhu  rural  female  effect
    "informal_trader":      dict(share=0.33, income=260, vol=0.30, gap=0.2, utility=0.65, hunhu=0.80, rural=0.25, female=0.60, effect=0.05),
    "salaried":             dict(share=0.20, income=480, vol=0.10, gap=-0.8, utility=0.85, hunhu=0.55, rural=0.15, female=0.45, effect=-0.20),
    "smallholder_farmer":   dict(share=0.20, income=180, vol=0.35, gap=0.6, utility=0.35, hunhu=0.85, rural=0.90, female=0.50, effect=0.15),
    "transport_gig":        dict(share=0.15, income=330, vol=0.28, gap=0.4, utility=0.60, hunhu=0.60, rural=0.20, female=0.20, effect=0.05),
    "remittance_dependent": dict(share=0.12, income=220, vol=0.25, gap=0.1, utility=0.70, hunhu=0.70, rural=0.45, female=0.65, effect=0.10),
}

LATENT_CORR = np.array(
    [  # capacity, discipline, resilience, social
        [1.00, 0.35, 0.45, 0.20],
        [0.35, 1.00, 0.40, 0.35],
        [0.45, 0.40, 1.00, 0.25],
        [0.20, 0.35, 0.25, 1.00],
    ]
)


# --------------------------------------------------------------------------
# Macro path (illustrative synthetic indices, not official statistics)
# --------------------------------------------------------------------------
def macro_for_month(year: int, month: int) -> dict[str, float]:
    idx = year * 12 + month
    if idx < 2024 * 12 + 4:
        base = (8.0, 5.0, 6.0)
    elif idx <= 2024 * 12 + 12:  # currency-transition shock
        base = (26.0, 22.0, 30.0)
    elif idx < 2025 * 12 + 10:
        base = (10.0, 8.0, 8.0)
    elif idx <= 2026 * 12 + 6:  # second (drought / tariff) shock
        base = (18.0, 16.0, 14.0)
    else:
        base = (12.0, 10.0, 10.0)
    wobble = np.sin(idx * 1.7) * 0.8
    return {
        "inflation_yoy_pct": round(base[0] + wobble, 2),
        "utility_tariff_change_pct": round(base[1] + wobble * 0.5, 2),
        "fx_depreciation_pct": round(base[2] - wobble, 2),
    }


def macro_stress(year: int, month: int) -> float:
    m = macro_for_month(year, month)
    return min(sum(w * m[k] for k, w in C.MACRO_STRESS_WEIGHTS.items()), C.MACRO_STRESS_CAP)


# --------------------------------------------------------------------------
def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _add_months(d: date, n: int) -> date:
    idx = d.year * 12 + (d.month - 1) + n
    y, m = idx // 12, idx % 12 + 1
    return date(y, m, min(d.day, 28))


def _month_iter(start: date, end: date) -> Iterator[tuple[int, int]]:
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def _season(segment: str, month: int) -> float:
    if segment == "smallholder_farmer":  # harvest / tobacco & maize marketing season
        return 2.0 if month in (4, 5, 6, 7) else 0.65 if month in (8, 9, 10, 11) else 0.7
    if segment == "informal_trader":
        return 1.25 if month == 12 else 0.85 if month == 1 else 1.0
    return 1.0


# Synthetic identities. Names are common Zimbabwean first names and surnames
# combined at random; ID numbers follow the national format but are random, so
# any resemblance to a real person is coincidental. Identities come from their
# own random stream so adding them does not change any other generated value.
FIRST_NAMES = {
    "female": [
        "Rutendo", "Chipo", "Rudo", "Tsitsi", "Fadzai", "Nokuthula", "Sibongile", "Thandiwe", "Ruvimbo",
        "Vimbai", "Tariro", "Nomsa", "Precious", "Grace", "Memory", "Patience", "Shamiso", "Chiedza",
        "Netsai", "Ropafadzo", "Mazvita", "Busisiwe", "Zanele", "Esther", "Nyasha", "Tendai", "Kudzai",
        "Farai", "Tatenda", "Blessing", "Rumbidzai", "Anesu", "Nyarai", "Sithembile", "Tafadzwa",
    ],
    "male": [
        "Tinashe", "Tapiwa", "Kudakwashe", "Takudzwa", "Simbarashe", "Tawanda", "Tichaona", "Munyaradzi",
        "Tonderai", "Brighton", "Innocent", "Givemore", "Lovemore", "Sipho", "Themba", "Bongani",
        "Mthokozisi", "Sibusiso", "Nkosana", "Wellington", "Admire", "Prosper", "Clever", "Tendai",
        "Farai", "Tatenda", "Blessing", "Nyasha", "Kudzai", "Tafadzwa", "Panashe", "Ngonidzashe",
    ],
}
SURNAMES = [
    "Moyo", "Ncube", "Sibanda", "Dube", "Ndlovu", "Mpofu", "Nyathi", "Mlambo", "Mutasa", "Mhlanga",
    "Banda", "Phiri", "Gumbo", "Chirwa", "Marufu", "Makoni", "Chinembiri", "Muchenje", "Gwenzi",
    "Chikore", "Mushonga", "Nyoni", "Tshuma", "Khumalo", "Masuku", "Hove", "Chari", "Matanda",
    "Madziva", "Shumba", "Chigumba", "Mutema", "Machingura", "Murwira", "Chiweshe", "Musoni",
    "Kapfunde", "Mabhena", "Zhou", "Mukwena", "Chakanyuka", "Nhamo", "Mazvimba", "Chitando",
]
ID_DISTRICTS = [63, 8, 29, 42, 58, 70, 75, 13, 22, 47, 18, 24, 34, 50]
NETWORK_PREFIXES = {"Econet": ["77", "78"], "NetOne": ["71"], "Telecel": ["73"]}


def normalise_national_id(value: str) -> str:
    return "".join(ch for ch in str(value).upper() if ch.isalnum())


def _assign_identities(people: list["Applicant"], seed: int) -> dict[str, dict[str, str]]:
    rng = np.random.default_rng(seed + 10_007)
    surnames: dict[str, str] = {}
    used: set[str] = set()
    out: dict[str, dict[str, str]] = {}
    for a in people:
        surname = surnames.setdefault(a.household_id, str(rng.choice(SURNAMES)))
        first = str(rng.choice(FIRST_NAMES[a.sex]))
        while True:
            d = int(rng.choice(ID_DISTRICTS))
            digits = int(rng.integers(100000, 9999999))
            letter = str(rng.choice(list("ABCDEFGHJKLMNPQRSTVWXYZ")))
            nid = f"{d:02d}-{digits} {letter} {int(rng.choice(ID_DISTRICTS)):02d}"
            if normalise_national_id(nid) not in used:
                used.add(normalise_national_id(nid))
                break
        out[a.applicant_id] = {"full_name": f"{first} {surname}", "national_id": nid, "_rng_phone": str(int(rng.integers(1000000, 9999999)))}
    return out


def _msisdn(provider: str | None, digits: str, choice: float) -> str:
    prefixes = NETWORK_PREFIXES.get(provider or "", ["77", "78", "71"])
    pre = prefixes[int(choice * len(prefixes)) % len(prefixes)]
    return f"+263 {pre} {digits[:3]} {digits[3:]}"


@dataclass
class Applicant:
    applicant_id: str
    household_id: str
    segment: str
    z: np.ndarray  # capacity, discipline, resilience, social
    fraud: bool
    household_effect: float
    region: str
    sex: str
    income: float


class SyntheticGenerator:
    def __init__(self, seed: int = 7):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._cp = 0

    # ---------------------------------------------------------- population
    def _applicants(self, n: int) -> list[Applicant]:
        rng = self.rng
        seg_names = list(SEGMENTS)
        seg_p = np.array([SEGMENTS[s]["share"] for s in seg_names])
        chol = np.linalg.cholesky(LATENT_CORR)
        out: list[Applicant] = []
        hh = 0
        while len(out) < n:
            hh += 1
            size = int(rng.choice([1, 2, 3], p=[0.82, 0.14, 0.04]))
            hh_seg = str(rng.choice(seg_names, p=seg_p / seg_p.sum()))
            hh_effect = float(rng.normal(0, 0.45))
            hh_rural = rng.random() < SEGMENTS[hh_seg]["rural"]
            shared = rng.normal(0, 0.5, 4)  # households share part of their traits
            for _ in range(size):
                if len(out) >= n:
                    break
                seg = hh_seg if rng.random() < 0.7 else str(rng.choice(seg_names, p=seg_p / seg_p.sum()))
                z = chol @ rng.normal(0, 1, 4) * 0.87 + shared * 0.5
                fraud = rng.random() < 0.025
                spec = SEGMENTS[seg]
                income = spec["income"] * float(np.exp(0.45 * z[0] + rng.normal(0, 0.25)))
                out.append(
                    Applicant(
                        applicant_id=f"APL-{len(out) + 1:06d}",
                        household_id=f"HH-{hh:06d}",
                        segment=seg,
                        z=z,
                        fraud=fraud,
                        household_effect=hh_effect,
                        region="rural" if hh_rural else "urban",
                        sex="female" if rng.random() < spec["female"] else "male",
                        income=income,
                    )
                )
        return out

    # ------------------------------------------------------------ evidence
    def _source_ts(self, app_dt: datetime, stale_p: float = 0.05) -> str:
        rng = self.rng
        age = int(rng.integers(100, 230)) if rng.random() < stale_p else int(rng.integers(0, 21))
        return (app_dt - timedelta(days=age)).isoformat(timespec="seconds")

    def _identity(self, a: Applicant, app_dt: datetime) -> dict[str, Any]:
        rng = self.rng
        if rng.random() < 0.01:
            return {"status": "unavailable", "source_timestamp": None}
        f = a.fraud
        return {
            "status": "verified",
            "source_timestamp": self._source_ts(app_dt, 0.02),
            "provider": "national-registry+biometric-vendor",
            "name_match": round(float(rng.beta(6, 3) if f else rng.beta(40, 1.5)), 4),
            "national_id_match": round(float(rng.choice([1.0, 0.6], p=[0.6, 0.4]) if f else rng.choice([1.0, 0.95], p=[0.97, 0.03])), 4),
            "document_match": round(float(rng.beta(5, 3) if f else rng.beta(30, 1.5)), 4),
            "biometric_match": None if rng.random() < 0.04 else round(float(rng.beta(4, 3) if f else rng.beta(30, 2)), 4),
            "watchlist_hit": bool(rng.random() < 0.003),
            "duplicate_identity": bool(rng.random() < (0.55 if f else 0.003)),
            "duplicate_device": bool(rng.random() < (0.75 if f else 0.008)),
            "identity_conflict": bool(rng.random() < (0.30 if f else 0.02)),
        }

    def _digital_money(self, a: Applicant, app_dt: datetime, tenure_m: int) -> tuple[dict, float]:
        rng = self.rng
        cap, disc, res, _ = a.z
        app_date = app_dt.date()
        if rng.random() < 0.03:
            return {"status": "outage", "source_timestamp": None}, 0.0
        wallet_tenure = max(1, int(tenure_m * rng.uniform(0.4, 1.0)))
        opened = _add_months(app_date, -wallet_tenure)
        spec = SEGMENTS[a.segment]
        vol = spec["vol"] * float(np.exp(-0.35 * res))
        p_gap = _sigmoid(-3.2 - 0.6 * cap - 0.4 * disc + spec["gap"])
        spend = float(np.clip(0.86 - 0.07 * res + rng.normal(0, 0.05), 0.60, 1.15))
        buffer = a.income * float(np.clip(0.08 + 0.10 * res + rng.normal(0, 0.05), 0, 0.5))
        n_src = 1 + int(rng.poisson(np.clip(0.7 + 0.5 * res + (0.4 if a.segment == "informal_trader" else 0), 0.1, 3)))
        sources = [f"CP-{self._cp + i:07d}" for i in range(n_src)]
        self._cp += n_src
        if a.fraud:
            vol *= 2.0
            p_gap = min(0.6, p_gap * 3)

        months = []
        first = max(opened, _add_months(app_date, -13))
        for y, m in _month_iter(first, app_date):
            stress = macro_stress(y, m)
            if rng.random() < p_gap:
                inflow = 0.0
            else:
                inflow = a.income * _season(a.segment, m) * float(np.exp(rng.normal(0, vol))) * (1 - 0.01 * stress)
            outflow = inflow * spend * float(np.exp(rng.normal(0, 0.06))) if inflow > 0 else a.income * 0.3 * rng.uniform(0.2, 1)
            if outflow > inflow:
                min_bal = max(0.0, buffer - (outflow - inflow)) * rng.uniform(0, 0.6)
            else:
                min_bal = buffer * rng.uniform(0.2, 1.0) + (inflow - outflow) * rng.uniform(0, 0.5)
            month_end = _add_months(date(y, m, 1), 1) - timedelta(days=1)
            last_txn = min(month_end - timedelta(days=int(rng.integers(0, 7))), app_date)
            active_src = [s for i, s in enumerate(sources) if inflow > 0 and (i == 0 or rng.random() < 0.85)]
            months.append(
                {
                    "month": f"{y:04d}-{m:02d}",
                    "inflow": round(inflow, 2),
                    "outflow": round(outflow, 2),
                    "min_balance": round(min_bal, 2),
                    "inflow_sources": active_src,
                    "last_txn_date": last_txn.isoformat(),
                }
            )
        block = {
            "status": "verified",
            "source_timestamp": self._source_ts(app_dt),
            "provider": str(rng.choice(["EcoCash", "OneMoney", "InnBucks", "bank-statement"], p=[0.6, 0.15, 0.1, 0.15])),
            "account_opened": opened.isoformat(),
            "months": months,
        }
        return block, buffer

    def _utility(self, a: Applicant, app_dt: datetime) -> dict:
        rng = self.rng
        cap, disc, _, _ = a.z
        app_date = app_dt.date()
        has = rng.random() < SEGMENTS[a.segment]["utility"] * (0.5 if a.fraud else 1.0)
        if not has:
            return {"status": "unavailable", "source_timestamp": None, "reason": "no utility account in applicant's name"}
        if rng.random() < 0.02:
            return {"status": "outage", "source_timestamp": None}
        start = _add_months(app_date, -int(rng.integers(1, 12))) if rng.random() < 0.2 else _add_months(app_date, -14)
        amount = a.income * 0.05 * float(np.exp(rng.normal(0, 0.3)))
        cycles = []
        # Include the next cycle after the application: the engine must ignore it.
        for y, m in _month_iter(start, _add_months(app_date, 1)):
            if rng.random() < 0.03 + 0.04 * (disc < -1):
                continue  # disconnected / no bill this month
            due = date(y, m, 20)
            p_on = _sigmoid(1.7 + 1.3 * disc + 0.35 * cap - 0.06 * (macro_stress(y, m) - 6) - (1.5 if a.fraud else 0))
            r = rng.random()
            if r < p_on:
                settled = due + timedelta(days=int(rng.integers(-10, C.UTILITY_GRACE_DAYS + 1)))
            elif rng.random() < 0.65:
                settled = due + timedelta(days=int(rng.integers(C.UTILITY_GRACE_DAYS + 1, 46)))
            else:
                settled = None
            cycles.append(
                {
                    "due_date": due.isoformat(),
                    "amount_due": round(amount, 2),
                    "settled_date": settled.isoformat() if settled else None,
                    "amount_paid": round(amount, 2) if settled else 0.0,
                }
            )
        return {
            "status": "verified",
            "source_timestamp": self._source_ts(app_dt),
            "provider": str(rng.choice(["ZESA-postpaid", "city-council-water"], p=[0.6, 0.4])),
            "cycles": cycles,
        }

    def _airtime(self, a: Applicant, app_dt: datetime, tenure_m: int) -> dict:
        rng = self.rng
        cap, disc, _, _ = a.z
        app_date = app_dt.date()
        if rng.random() < 0.03:
            return {"status": "outage", "source_timestamp": None}
        activated = _add_months(app_date, -tenure_m)
        mean_int = float(np.clip(np.exp(1.6 - 0.3 * cap + rng.normal(0, 0.3)), 1.2, 25))
        cv = float(np.clip(0.60 - 0.25 * disc + rng.normal(0, 0.15) + (0.4 if a.fraud else 0), 0.12, 2.0))
        k = 1 / cv**2
        dormant = None
        if rng.random() < _sigmoid(-2.6 - 0.9 * disc):
            gap_len = int(rng.integers(60, 150))
            gap_end = app_date - timedelta(days=int(rng.integers(0, 200)))
            dormant = (gap_end - timedelta(days=gap_len), gap_end)
        d = max(activated, app_date - timedelta(days=400))
        top_ups = []
        horizon = app_date + timedelta(days=20)  # post-application top-ups must be ignored
        while d <= horizon:
            d = d + timedelta(days=max(1, int(round(rng.gamma(k, mean_int / k)))))
            if dormant and dormant[0] <= d <= dormant[1]:
                continue
            top_ups.append(
                {
                    "date": d.isoformat(),
                    "amount": round(float(np.clip(np.exp(rng.normal(0.4 + 0.3 * cap, 0.5)), 0.2, 20)), 2),
                    "package": bool(rng.random() < _sigmoid(disc)),
                }
            )
        return {
            "status": "verified",
            "source_timestamp": self._source_ts(app_dt),
            "provider": str(rng.choice(["Econet", "NetOne", "Telecel"], p=[0.7, 0.22, 0.08])),
            "line_activation_date": activated.isoformat(),
            "top_ups": top_ups,
        }

    def _hunhu(self, a: Applicant, app_dt: datetime) -> dict:
        rng = self.rng
        _, disc, _, soc = a.z
        if rng.random() > SEGMENTS[a.segment]["hunhu"] * 0.9:
            return {"status": "unavailable", "source_timestamp": None, "reason": "no consented community-group records"}
        basis = str(rng.choice(["explicit_opt_in", "group_charter_consent", "implied"], p=[0.7, 0.25, 0.05]))
        eligible = 1 + int(rng.poisson(7))
        reciprocal = int(rng.binomial(eligible, _sigmoid(0.2 + 0.8 * soc + rng.normal(0, 0.3))))
        recorded = int(rng.poisson(8))
        fulfilled = int(rng.binomial(recorded, _sigmoid(1.9 + 0.9 * soc + 0.5 * disc - (1.2 if a.fraud else 0))))
        volatility = float(np.clip(_sigmoid(-1.2 - 0.6 * soc + rng.normal(0, 0.4)), 0, 1))
        conflicting = int(rng.binomial(eligible, 0.02 + (0.25 if a.fraud else 0)))
        n_groups = 1 + int(rng.random() < 0.35)
        evidence = []
        for g in range(n_groups):
            due = recorded if g == 0 else int(rng.integers(3, 12))
            made = fulfilled if g == 0 else int(rng.binomial(due, _sigmoid(1.9 + 0.9 * soc)))
            evidence.append(
                {
                    "group_id": f"GRP-{int(rng.integers(1, 99999)):05d}",
                    "group_type": "mukando (ROSCA)" if g == 0 else str(rng.choice(["burial society", "savings club"])),
                    "role": str(rng.choice(["member", "treasurer", "chair"], p=[0.85, 0.1, 0.05])),
                    "contributions_due": due,
                    "contributions_made": made,
                    "verified_by": "group-ledger-attestation",
                }
            )
        return {
            "status": "verified",
            "source_timestamp": self._source_ts(app_dt, 0.08),
            "consent_basis": basis,
            "eligible_relationships": eligible,
            "reciprocal_verified_relationships": reciprocal,
            "recorded_obligations": recorded,
            "fulfilled_obligations": fulfilled,
            "graph_volatility": round(volatility, 4),
            "links_checked": eligible,
            "conflicting_links": conflicting,
            "evidence": evidence,
        }

    # ------------------------------------------------------------- record
    def generate_one(self, a: Applicant, index: int) -> tuple[dict, dict, dict, dict]:
        rng = self.rng
        cap, disc, res, soc = a.z
        span = (APPLICATION_END - APPLICATION_START).days
        app_date = APPLICATION_START + timedelta(days=int(rng.integers(0, span + 1)))
        app_dt = datetime(app_date.year, app_date.month, app_date.day, int(rng.integers(8, 17)), int(rng.integers(0, 60)))
        tenure_m = int(np.clip(np.exp(rng.normal(3.3 + 0.2 * res, 0.7)), 2, 240))
        if a.fraud:
            tenure_m = int(rng.integers(1, 8))

        amount = float(np.clip(round(a.income * rng.uniform(0.4, 2.5) * (2.0 if a.fraud else 1.0) / 10) * 10, 50, 5000))
        term = int(rng.choice([3, 6, 9, 12, 18, 24], p=[0.15, 0.30, 0.15, 0.25, 0.10, 0.05]))
        obligations = round(a.income * rng.uniform(0.05, 0.6), 2) if rng.random() < 0.45 else 0.0
        consent = str(rng.choice(["confirmed", "pending", "withdrawn"], p=[0.975, 0.015, 0.010]))

        dm, _ = self._digital_money(a, app_dt, tenure_m)
        evidence = {
            "application": {
                "application_id": f"APP-{index:07d}",
                "applicant_id": a.applicant_id,
                "household_id": a.household_id,
                "application_timestamp": app_dt.isoformat(timespec="seconds"),
                "requested_amount": amount,
                "term_months": term,
                "currency": "USD",
                "consent_status": consent,
                "consent_timestamp": (app_dt - timedelta(minutes=int(rng.integers(1, 30)))).isoformat(timespec="seconds")
                if consent == "confirmed"
                else None,
                "existing_monthly_obligations": obligations,
                "declared_monthly_income": round(a.income * float(np.exp(rng.normal(0.08, 0.2))) * (1.9 if a.fraud else 1.0), 2),
                "thin_file_flag": int(rng.random() < 0.7),
            },
            "identity": self._identity(a, app_dt),
            "utility": self._utility(a, app_dt),
            "digital_money": dm,
            "airtime": self._airtime(a, app_dt, tenure_m),
            "hunhu": self._hunhu(a, app_dt),
            "macro": {
                "status": "verified",
                "as_of": date(app_date.year, app_date.month, 1).isoformat(),
                **macro_for_month(app_date.year, app_date.month),
            },
        }

        # ---------------- outcome (uses hidden traits + FUTURE macro stress)
        horizon = min(C.PERFORMANCE_HORIZON_MAX_MONTHS, term)
        perf_end = _add_months(app_date, horizon)
        future = [macro_stress(y, m) for y, m in _month_iter(_add_months(app_date, 1), perf_end)]
        future_stress = float(np.mean(future)) if future else macro_stress(app_date.year, app_date.month)
        repayment = amortised_repayment(amount, term)
        burden = (repayment + obligations) / a.income
        logit = (
            -3.15
            - 0.95 * disc
            - 0.50 * cap
            - 0.45 * res
            - 0.30 * soc
            + 2.2 * float(np.clip(burden - 0.30, -0.5, 1.4))
            + 0.08 * (future_stress - 7.0)
            + a.household_effect
            + SEGMENTS[a.segment]["effect"]
            + (3.5 if a.fraud else 0.0)
        )
        pd_true = _sigmoid(logit)
        defaulted = rng.random() < pd_true
        if defaulted:
            dpd = int(rng.choice([int(rng.integers(30, 60)), int(rng.integers(60, 90)), int(rng.integers(90, 181))], p=[0.35, 0.25, 0.40]))
        else:
            dpd = int(rng.integers(1, 30)) if rng.random() < 0.2 else 0
        labelled = consent == "confirmed" and perf_end <= DATA_CUTOFF
        outcome = {
            "application_id": evidence["application"]["application_id"],
            "applicant_id": a.applicant_id,
            "household_id": a.household_id,
            "application_date": app_date.isoformat(),
            "term_months": term,
            "horizon_months": horizon,
            "performance_end": perf_end.isoformat(),
            "labelled": labelled,
            "max_dpd": dpd if labelled else None,
            "repaid_on_time": (int(dpd < C.MATERIAL_ARREARS_DPD)) if labelled else None,
        }
        audit_group = {"application_id": outcome["application_id"], "region": a.region, "sex": a.sex}
        truth = {
            "application_id": outcome["application_id"],
            "segment": a.segment,
            "z_capacity": round(float(cap), 4),
            "z_discipline": round(float(disc), 4),
            "z_resilience": round(float(res), 4),
            "z_social": round(float(soc), 4),
            "fraud": a.fraud,
            "true_monthly_income": round(a.income, 2),
            "future_macro_stress": round(future_stress, 3),
            "true_pd": round(pd_true, 5),
        }
        return evidence, outcome, audit_group, truth

    def generate(self, n: int) -> Iterator[tuple[dict, dict, dict, dict]]:
        people = self._applicants(n)
        identities = _assign_identities(people, self.seed)
        for i, a in enumerate(people, start=1):
            evidence, outcome, group, truth = self.generate_one(a, i)
            ident = identities[a.applicant_id]
            airtime = evidence["airtime"]
            msisdn = _msisdn(airtime.get("provider"), ident["_rng_phone"], (i * 0.618) % 1)
            # Claimed identity and contact details: shown to officers and used for
            # lookup, never used as scoring features.
            evidence["application"]["applicant"] = {
                "full_name": ident["full_name"],
                "national_id": ident["national_id"],
                "msisdn": msisdn,
            }
            if airtime.get("status") == "verified":
                airtime["msisdn"] = msisdn
            yield evidence, outcome, group, truth


# --------------------------------------------------------------------------
def write_dataset(out_dir: str | Path, n: int, seed: int) -> dict[str, Any]:
    import csv

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = SyntheticGenerator(seed)
    rows_o, rows_g, rows_t = [], [], []
    with gzip.open(out / "evidence.jsonl.gz", "wt") as fh:
        for ev, o, g, t in gen.generate(n):
            fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
            rows_o.append(o)
            rows_g.append(g)
            rows_t.append(t)
    for name, rows in (("outcomes.csv", rows_o), ("audit_groups.csv", rows_g), ("hidden_truth.csv", rows_t)):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    labelled = [o for o in rows_o if o["labelled"]]
    manifest = {
        "dataset_version": f"synthetic-s{seed}-n{n}",
        "seed": seed,
        "n_applications": n,
        "n_labelled": len(labelled),
        "default_rate_labelled": round(1 - sum(o["repaid_on_time"] for o in labelled) / max(len(labelled), 1), 4),
        "application_window": [APPLICATION_START.isoformat(), APPLICATION_END.isoformat()],
        "data_cutoff": DATA_CUTOFF.isoformat(),
        "label_definition": f"repaid_on_time = max_dpd < {C.MATERIAL_ARREARS_DPD} within min({C.PERFORMANCE_HORIZON_MAX_MONTHS}, term) months",
        "files": {
            "evidence.jsonl.gz": "engine input - one evidence JSON per application",
            "outcomes.csv": "labels (only for matured, consented applications)",
            "audit_groups.csv": "fairness-audit attributes - NEVER engine inputs",
            "hidden_truth.csv": "latent traits for diagnostics only - NEVER engine inputs",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    build_people_store(out)
    return manifest


def build_people_store(data_dir: str | Path) -> Path:
    """SQLite index of every applicant's evidence, for lookup by national ID / name."""
    import sqlite3

    data_dir = Path(data_dir)
    db_path = data_dir / "people.sqlite"
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE people (application_id TEXT PRIMARY KEY, national_id TEXT, national_id_norm TEXT UNIQUE,"
        " full_name TEXT, full_name_lower TEXT, msisdn TEXT, application_date TEXT, evidence TEXT)"
    )
    rows = []
    for ev in read_evidence(data_dir / "evidence.jsonl.gz"):
        app = ev["application"]
        person = app.get("applicant") or {}
        rows.append(
            (
                app["application_id"],
                person.get("national_id"),
                normalise_national_id(person.get("national_id", app["application_id"])),
                person.get("full_name"),
                (person.get("full_name") or "").lower(),
                person.get("msisdn"),
                app["application_timestamp"][:10],
                json.dumps(ev, separators=(",", ":")),
            )
        )
    con.executemany("INSERT INTO people VALUES (?,?,?,?,?,?,?,?)", rows)
    con.execute("CREATE INDEX idx_name ON people(full_name_lower)")
    con.commit()
    con.close()
    return db_path


def read_evidence(path: str | Path) -> Iterator[dict]:
    with gzip.open(path, "rt") as fh:
        for line in fh:
            yield json.loads(line)
