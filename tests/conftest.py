"""Hand-built applicant whose features are worked out by hand in the tests.

Application 2025-06-15. Observation windows:
* utility: 12 cycles due 2024-06-20 .. 2025-05-20 (10 on time, 1 late, 1 unpaid)
  plus a 2025-06-20 cycle AFTER the application that must be ignored.
* digital money: 12 complete months 2024-06 .. 2025-05; inflow 300 except
  100 in 2024-11 (one low-inflow event, recovered next month); outflow 250.
  A 2025-06 row (application month, partial) must be ignored.
* airtime: one top-up every 7 days, the last on 2025-06-14; later ones ignored.
"""
from __future__ import annotations

import copy
from datetime import date, timedelta

import pytest

APP_DATE = date(2025, 6, 15)
TS = "2025-06-10T09:00:00"


def _months():
    out = []
    y, m = 2024, 6
    for i in range(12):
        inflow = 100.0 if (y, m) == (2024, 11) else 300.0
        sources = ["CP-A"]
        if i in (1, 4, 8):
            sources.append("CP-B")
        if i == 10:
            sources.append("CP-C")
        out.append(
            {
                "month": f"{y:04d}-{m:02d}",
                "inflow": inflow,
                "outflow": 250.0,
                "min_balance": 50.0,
                "inflow_sources": sources,
                "last_txn_date": f"{y:04d}-{m:02d}-25",
            }
        )
        m += 1
        if m == 13:
            y, m = y + 1, 1
    out.append({"month": "2025-06", "inflow": 99999.0, "outflow": 0.0, "min_balance": 0.0, "inflow_sources": ["CP-Z"], "last_txn_date": "2025-06-30"})
    return out


def _cycles():
    cycles = []
    y, m = 2024, 6
    for i in range(12):
        due = date(y, m, 20)
        if i == 3:
            settled = due + timedelta(days=10)  # late
        elif i == 7:
            settled = None  # unpaid
        else:
            settled = due - timedelta(days=2)
        cycles.append({"due_date": due.isoformat(), "amount_due": 20.0, "settled_date": settled.isoformat() if settled else None, "amount_paid": 20.0 if settled else 0.0})
        m += 1
        if m == 13:
            y, m = y + 1, 1
    cycles.append({"due_date": "2025-06-20", "amount_due": 20.0, "settled_date": None, "amount_paid": 0.0})
    return cycles


def _top_ups():
    tops = [{"date": (APP_DATE - timedelta(days=1 + 7 * k)).isoformat(), "amount": 1.0, "package": True} for k in range(52)]
    tops += [{"date": (APP_DATE + timedelta(days=d)).isoformat(), "amount": 1.0, "package": False} for d in (3, 5, 30)]
    return tops


@pytest.fixture
def evidence():
    return copy.deepcopy(
        {
            "application": {
                "application_id": "APP-TEST-001",
                "applicant_id": "APL-TEST",
                "household_id": "HH-TEST",
                "application_timestamp": "2025-06-15T10:00:00",
                "requested_amount": 600.0,
                "term_months": 6,
                "currency": "USD",
                "consent_status": "confirmed",
                "consent_timestamp": "2025-06-15T09:50:00",
                "existing_monthly_obligations": 30.0,
                "declared_monthly_income": 320.0,
                "thin_file_flag": 1,
            },
            "identity": {
                "status": "verified",
                "source_timestamp": TS,
                "name_match": 1.0,
                "national_id_match": 1.0,
                "document_match": 1.0,
                "biometric_match": 1.0,
                "watchlist_hit": False,
                "duplicate_identity": False,
                "duplicate_device": False,
                "identity_conflict": False,
            },
            "utility": {"status": "verified", "source_timestamp": TS, "cycles": _cycles()},
            "digital_money": {"status": "verified", "source_timestamp": TS, "account_opened": "2020-01-01", "months": _months()},
            "airtime": {"status": "verified", "source_timestamp": TS, "line_activation_date": "2018-01-01", "top_ups": _top_ups()},
            "hunhu": {
                "status": "verified",
                "source_timestamp": TS,
                "consent_basis": "explicit_opt_in",
                "eligible_relationships": 10,
                "reciprocal_verified_relationships": 7,
                "recorded_obligations": 8,
                "fulfilled_obligations": 8,
                "graph_volatility": 0.2,
                "links_checked": 10,
                "conflicting_links": 0,
                "evidence": [{"group_id": "GRP-1", "group_type": "mukando (ROSCA)"}],
            },
            "macro": {"status": "verified", "as_of": "2025-06-01", "inflation_yoy_pct": 10.0, "utility_tariff_change_pct": 5.0, "fx_depreciation_pct": 10.0},
        }
    )
