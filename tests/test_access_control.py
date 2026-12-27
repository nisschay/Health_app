"""Every route needs a sign-in, and no route shows or changes another person's data."""
import re

import pytest
from fastapi.testclient import TestClient
from test_schema_and_jobs import _seed_study

from backend_api.app import database, main
from backend_api.app.auth import RequestUser, get_request_user, get_signed_in_user
from backend_api.app.database import (
    ExtractionCache,
    Profile,
    Report,
    ReportAnalysis,
    ReportJob,
    Study,
    save_analysis,
    upsert_user,
)

OPEN_ROUTES = {("GET", "/health")}


def _routes():
    return sorted(
        (method, route.path)
        for route in main.app.routes
        for method in getattr(route, "methods", None) or ()
        if method != "HEAD" and (route.path.startswith("/api/") or route.path == "/health")
    )


@pytest.fixture()
def client(db):
    main.app.dependency_overrides[main.get_db] = lambda: db
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


@pytest.fixture()
def victim(db):
    """uid-1 with one of everything that has an id."""
    _, profile, study = _seed_study(db, reports=1)
    save_analysis(db, "uid-1", {"name": "Asha"}, {"records": []}, ["h.pdf"])
    db.add(ReportJob(owner_id=profile.account_owner_id, study_id=study.id, status="done", source_filenames=["a.pdf"],
                     progress={"stage": "done", "files": {}, "processed": 1, "total": 1}))
    db.commit()
    return {"profile_id": str(profile.id), "study_id": str(study.id), "analysis_id": str(db.query(ReportAnalysis).one().id),
            "job_id": str(db.query(ReportJob).one().id)}


@pytest.mark.parametrize(("method", "path"), [r for r in _routes() if r not in OPEN_ROUTES])
def test_every_route_needs_a_sign_in(client, method, path):
    assert client.request(method, re.sub(r"\{\w+\}", "1", path)).status_code == 401


def test_a_stranger_cannot_reach_anything_by_its_id(client, db, victim):
    upsert_user(db, "uid-2", "b@example.com", "B")
    stranger = RequestUser(user_id="uid-2", email=None)
    main.app.dependency_overrides[get_request_user] = lambda: stranger
    main.app.dependency_overrides[get_signed_in_user] = lambda: stranger
    before = [db.query(t).count() for t in (Profile, Study, Report, ReportAnalysis, ReportJob)]

    with_ids = [(m, p) for m, p in _routes() if "{" in p]
    assert len(with_ids) >= 9, "the list is read from the app, so a new route is covered as soon as it exists"
    for method, path in with_ids:
        body = {"json": {"name": "Mine now"}} if method == "PATCH" else {}
        response = client.request(method, path.format(**victim), params={"test": "Haemoglobin (Hb)"}, **body)
        assert response.status_code == 404, (method, path, response.text)

    prefix = main.settings.api_prefix
    in_the_body = [
        client.post(f"{prefix}/studies", json={"profile_id": victim["profile_id"], "name": "x"}),
        client.post(f"{prefix}/reports/chat", json={"question": "?", "study_id": victim["study_id"]}),
        client.post(f"{prefix}/reports/chat", json={"question": "?", "analysis_id": int(victim["analysis_id"])}),
        client.post(f"{prefix}/reports/jobs", data={"study_id": victim["study_id"]}, files={"pdf_files": ("a.pdf", b"%PDF-1", "application/pdf")}),
    ]
    assert [r.status_code for r in in_the_body] == [404] * 4
    assert [db.query(t).count() for t in (Profile, Study, Report, ReportAnalysis, ReportJob)] == before
    assert db.query(Study).one().name != "Mine now"


@pytest.mark.parametrize("path", ["/studies/{study_id}", "/reports/history/{analysis_id}"])
def test_deleting_reports_deletes_the_cached_reading_of_them(client, db, victim, path):
    """The cache holds the patient's name and every result; it outlived the report until the account was deleted."""
    for key, uid in (("mine", "uid-1"), ("theirs", "uid-2")):
        db.add(ExtractionCache(text_hash=key, payload={"patient_info": {"name": "Asha"}}, owner_uid=uid))
    db.commit()
    main.app.dependency_overrides[get_request_user] = lambda: RequestUser(user_id="uid-1", email=None)
    assert client.delete(main.settings.api_prefix + path.format(**victim)).status_code == 204
    assert [row.text_hash for row in db.query(ExtractionCache)] == ["theirs"]


def test_removing_a_person_deletes_the_cached_readings_too(client, db, victim):
    main.app.dependency_overrides[get_request_user] = lambda: RequestUser(user_id="uid-1", email=None)
    prefix = main.settings.api_prefix
    father = client.post(f"{prefix}/studies/profiles", json={"full_name": "Dad", "relationship": "father"}).json()["id"]
    db.add(ExtractionCache(text_hash="x", payload={}, owner_uid="uid-1"))
    db.commit()
    assert client.delete(f"{prefix}/studies/profiles/{father}").status_code == 204
    assert db.query(ExtractionCache).count() == 0


def test_a_job_still_running_when_the_account_is_deleted_caches_nothing(engine, db, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    upsert_user(db, "uid-1", "a@example.com", "A")
    database.store_cached_extraction("kept", {}, "uid-1")
    database.store_cached_extraction("late", {}, "uid-deleted")
    assert [row.text_hash for row in db.query(ExtractionCache)] == ["kept"]
