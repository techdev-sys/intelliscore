"""Append-only audit log for assessments and credit-officer overrides."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config as C

ALLOWED_OVERRIDE_DECISIONS = (C.ROUTE_AUTO, C.ROUTE_REVIEW, C.ROUTE_DECLINE, "APPROVED", "DECLINED")


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _append(self, entry: dict[str, Any]) -> dict[str, Any]:
        entry = {"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
        with self._lock, self.path.open("a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def log_assessment(self, assessment: dict[str, Any]) -> dict[str, Any]:
        return self._append({"event": "assessment", "assessment": assessment})

    def log_override(self, application_id: str, officer_id: str, decision: str, reason: str) -> dict[str, Any]:
        if not officer_id.strip():
            raise ValueError("officer_id is required")
        if len(reason.strip()) < 10:
            raise ValueError("an override reason of at least 10 characters is required")
        if decision not in ALLOWED_OVERRIDE_DECISIONS:
            raise ValueError(f"decision must be one of {ALLOWED_OVERRIDE_DECISIONS}")
        original = self.latest_assessment(application_id)
        if original is None:
            raise KeyError(f"no assessment logged for {application_id}")
        return self._append(
            {
                "event": "officer_override",
                "application_id": application_id,
                "officer_id": officer_id,
                "original_routing": original["routing"],
                "original_score": original["repayment_score"],
                "original_input_hash": original["audit"]["input_hash"],
                "decision": decision,
                "reason": reason.strip(),
            }
        )

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def latest_assessment(self, application_id: str) -> dict[str, Any] | None:
        for e in reversed(self.entries()):
            if e["event"] == "assessment" and e["assessment"]["application_id"] == application_id:
                return e["assessment"]
        return None
