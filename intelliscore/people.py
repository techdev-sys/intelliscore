"""Look up applicants by national ID and name, and build their person report."""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from .engine import IntelliScoreEngine
from .narrative import build_narratives
from .synthetic import normalise_national_id


def _name_matches(query: str, full_name: str) -> bool:
    """Every word typed must appear in the stored name (any order, any case)."""
    have = full_name.lower().split()
    return all(any(h.startswith(q) for h in have) for q in query.lower().split())


class PeopleStore:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "people.sqlite"
        if not self.db_path.exists():
            raise FileNotFoundError(f"{self.db_path} not found - run `intelliscore.cli generate` first")
        self.assignment = self._read_csv("dataset_assignment.csv", "application_id")
        self.outcomes = self._read_csv("outcomes.csv", "application_id")

    def _read_csv(self, name: str, key: str) -> dict[str, dict]:
        path = self.data_dir / name
        if not path.exists():
            return {}
        with path.open() as fh:
            return {row[key]: row for row in csv.DictReader(fh)}

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _summary(self, row: sqlite3.Row) -> dict[str, Any]:
        a = self.assignment.get(row["application_id"], {})
        return {
            "application_id": row["application_id"],
            "full_name": row["full_name"],
            "national_id": row["national_id"],
            "msisdn": row["msisdn"],
            "application_date": row["application_date"],
            "dataset": a.get("dataset"),
            "split": a.get("split"),
        }

    def lookup(self, national_id: str | None = None, name: str | None = None, limit: int = 20) -> dict[str, Any]:
        national_id = (national_id or "").strip()
        name = " ".join((name or "").split())
        with self._con() as con:
            if national_id:
                row = con.execute(
                    "SELECT * FROM people WHERE national_id_norm = ?", (normalise_national_id(national_id),)
                ).fetchone()
                if row is None:
                    return {"status": "not_found", "message": "No applicant with that national ID.", "matches": []}
                if name and not _name_matches(name, row["full_name"]):
                    return {
                        "status": "name_mismatch",
                        "message": "That national ID exists, but the name does not match it. Check the spelling, or verify the applicant in person.",
                        "matches": [],
                    }
                return {"status": "match", "matches": [self._summary(row)]}
            if len(name) < 2:
                return {"status": "not_found", "message": "Enter a national ID, or at least two letters of a name.", "matches": []}
            first = name.lower().split()[0]
            rows = con.execute(
                "SELECT * FROM people WHERE full_name_lower LIKE ? ORDER BY full_name LIMIT 500", (f"%{first}%",)
            ).fetchall()
        matches = [self._summary(r) for r in rows if _name_matches(name, r["full_name"])][:limit]
        if not matches:
            return {"status": "not_found", "message": "No applicant with that name.", "matches": []}
        return {
            "status": "name_only",
            "message": "Several people can share a name. Pick the right person and confirm with their national ID.",
            "matches": matches,
        }

    def samples(self, dataset: str = "test", n: int = 6) -> list[dict[str, Any]]:
        ids = [aid for aid, a in self.assignment.items() if a["dataset"] == dataset]
        step = max(1, len(ids) // max(n, 1))
        chosen = ids[::step][:n]
        with self._con() as con:
            rows = [con.execute("SELECT * FROM people WHERE application_id = ?", (aid,)).fetchone() for aid in chosen]
        return [self._summary(r) for r in rows if r is not None]

    def evidence(self, application_id: str) -> dict[str, Any] | None:
        with self._con() as con:
            row = con.execute("SELECT evidence FROM people WHERE application_id = ?", (application_id,)).fetchone()
        return json.loads(row["evidence"]) if row else None

    def report(self, application_id: str, engine: IntelliScoreEngine, mode: str = "A") -> dict[str, Any] | None:
        evidence = self.evidence(application_id)
        if evidence is None:
            return None
        assessment = engine.assess(evidence, mode=mode)
        with self._con() as con:
            row = con.execute("SELECT * FROM people WHERE application_id = ?", (application_id,)).fetchone()
        person = self._summary(row)
        person["network"] = (evidence.get("airtime") or {}).get("provider")
        person["wallet"] = (evidence.get("digital_money") or {}).get("provider")
        person["utility_provider"] = (evidence.get("utility") or {}).get("provider")
        o = self.outcomes.get(application_id, {})
        known = o.get("labelled") == "True"
        return {
            "person": person,
            "narrative": build_narratives(assessment, evidence),
            "assessment": assessment,
            "synthetic_outcome": {
                "known": known,
                "repaid_on_time": int(o["repaid_on_time"]) if known else None,
                "max_dpd": int(o["max_dpd"]) if known else None,
                "performance_end": o.get("performance_end"),
                "note": "Synthetic ground truth for testing only. The scorer never sees it.",
            },
        }
