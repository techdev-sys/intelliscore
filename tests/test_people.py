import importlib

import pytest

from intelliscore import config as C
from intelliscore.engine import IntelliScoreEngine
from intelliscore.features import compute_features
from intelliscore.people import PeopleStore
from intelliscore.synthetic import normalise_national_id, read_evidence, write_dataset


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("people")
    write_dataset(d, n=80, seed=21)
    return PeopleStore(d)


def test_every_person_has_unique_identity(store):
    rows = store._con().execute("SELECT full_name, national_id, msisdn FROM people").fetchall()
    assert len({normalise_national_id(r["national_id"]) for r in rows}) == len(rows)
    assert all(r["msisdn"].startswith("+263 7") and len(r["full_name"].split()) == 2 for r in rows)


def test_lookup_by_id_ignores_formatting_and_checks_name(store):
    row = store._con().execute("SELECT * FROM people LIMIT 1").fetchone()
    messy = row["national_id"].replace("-", " ").replace(" ", "").lower()
    first, last = row["full_name"].split()
    res = store.lookup(national_id=messy, name=f"{last.upper()} {first.lower()}")
    assert res["status"] == "match" and res["matches"][0]["application_id"] == row["application_id"]
    assert store.lookup(national_id=row["national_id"], name="Nobody Atall")["status"] == "name_mismatch"
    assert store.lookup(national_id="99-0000000 Z 99")["status"] == "not_found"


def test_lookup_by_name_only_lists_candidates(store):
    row = store._con().execute("SELECT * FROM people LIMIT 1").fetchone()
    res = store.lookup(name=row["full_name"])
    assert res["status"] == "name_only"
    assert row["application_id"] in [m["application_id"] for m in res["matches"]]


def test_reports_render_for_everyone(store):
    """Narratives must cope with every combination of missing sources."""
    engine = IntelliScoreEngine()
    ids = [r["application_id"] for r in store._con().execute("SELECT application_id FROM people")]
    for aid in ids:
        rep = store.report(aid, engine)
        n = rep["narrative"]
        if rep["assessment"]["repayment_score"] is None:
            continue
        assert [c["pillar"] for c in n["pillars"]] == list(C.PILLARS)
        assert all(c["observations"] for c in n["pillars"])
        assert all(o["tone"] in ("good", "neutral", "concern") for c in n["pillars"] for o in c["observations"])
        assert rep["person"]["msisdn"] and rep["person"]["national_id"]


def test_name_id_phone_are_not_scoring_inputs(store):
    ev = next(read_evidence(store.data_dir / "evidence.jsonl.gz"))
    base = compute_features(ev).values
    ev["application"]["applicant"] = {"full_name": "Someone Else", "national_id": "00-0000000 A 00", "msisdn": "+263 77 000 0000"}
    ev["airtime"]["msisdn"] = "+263 77 000 0000"
    assert compute_features(ev).values == base


def test_people_api(store, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("INTELLISCORE_ARTIFACTS", str(tmp_path / "none"))
    monkeypatch.setenv("INTELLISCORE_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("INTELLISCORE_DATA", str(store.data_dir))
    import intelliscore.api as api

    importlib.reload(api)
    c = TestClient(api.app)
    assert "IntelliScore" in c.get("/").text
    row = store._con().execute("SELECT * FROM people LIMIT 1").fetchone()
    found = c.get("/v1/people/lookup", params={"name": row["full_name"], "national_id": row["national_id"]}).json()
    assert found["status"] == "match"
    rep = c.get(f"/v1/people/{row['application_id']}/report").json()
    assert rep["person"]["full_name"] == row["full_name"] and "narrative" in rep
    assert c.get(f"/v1/people/{row['application_id']}/report?mode=B").status_code == 422  # no model in tmp
    assert c.get("/v1/people/NOPE/report").status_code == 404
