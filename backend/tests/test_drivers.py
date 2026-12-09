from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.data.driver_archive import get_driver_dossier, query_drivers


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_drivers_directory_listing_and_pagination(client: TestClient) -> None:
    resp = client.get("/api/drivers?limit=12&offset=0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 5
    assert body["limit"] == 12
    assert body["offset"] == 0
    assert len(body["drivers"]) <= 12
    assert len(body["filters"]["decades"]) >= 1
    assert len(body["filters"]["nationalities"]) >= 1
    assert len(body["filters"]["constructors"]) >= 1

    first_driver = body["drivers"][0]
    assert first_driver["championships"] >= 1
    assert "overall_index" in first_driver
    assert "tactical_tags" in first_driver

    # Verify offset pagination returns a distinct slice when total > 5
    if body["total"] > 12:
        page2 = client.get("/api/drivers?limit=12&offset=12")
        assert page2.status_code == 200
        refs1 = {d["driver_ref"] for d in body["drivers"]}
        refs2 = {d["driver_ref"] for d in page2.json()["drivers"]}
        assert refs1.isdisjoint(refs2)


def test_drivers_filtering(client: TestClient) -> None:
    # Decade filter
    r_dec = client.get("/api/drivers?decade=1980s&limit=50")
    assert r_dec.status_code == 200
    dec_drivers = r_dec.json()["drivers"]
    assert len(dec_drivers) > 0
    assert all("1980s" in d["decades"] for d in dec_drivers)

    # Nationality filter
    r_nat = client.get("/api/drivers?nationality=Brazilian&limit=50")
    assert r_nat.status_code == 200
    nat_drivers = r_nat.json()["drivers"]
    assert len(nat_drivers) > 0
    assert all(d["nationality"].lower() == "brazilian" for d in nat_drivers)
    assert any(d["driver_ref"] == "senna" for d in nat_drivers)

    # Constructor filter
    r_ctor = client.get("/api/drivers?constructor=Ferrari&limit=50")
    assert r_ctor.status_code == 200
    ctor_drivers = r_ctor.json()["drivers"]
    assert len(ctor_drivers) > 0
    assert any(d["driver_ref"] == "michael_schumacher" for d in ctor_drivers)
    assert all(any("ferrari" in c.lower() for c in d["constructors_driven"]) for d in ctor_drivers)

    # Champions-only filter
    r_champ = client.get("/api/drivers?champions_only=true&limit=100")
    assert r_champ.status_code == 200
    champ_drivers = r_champ.json()["drivers"]
    assert len(champ_drivers) >= 5
    assert all(d["championships"] >= 1 for d in champ_drivers)

    # Instant search filter
    r_search = client.get("/api/drivers?search=antonelli")
    assert r_search.status_code == 200
    search_drivers = r_search.json()["drivers"]
    assert any(d["driver_ref"] == "antonelli" for d in search_drivers)


@pytest.mark.parametrize(
    "driver_ref",
    ["senna", "michael_schumacher", "hamilton", "max_verstappen", "verstappen", "antonelli"],
)
def test_driver_dossier_schema(client: TestClient, driver_ref: str) -> None:
    resp = client.get(f"/api/drivers/{driver_ref}")
    assert resp.status_code == 200
    d = resp.json()

    assert d["full_name"]
    assert d["nationality"]
    assert d["total_starts"] >= 1
    assert d["wins"] >= 0
    assert d["podiums"] >= d["wins"]
    assert d["pole_positions"] >= 0
    assert isinstance(d["avg_grid_to_finish_gain"], float)
    assert len(d["decades"]) >= 1

    # 5-Axis Driver Strength Index
    si = d["strength_index"]
    for key in (
        "qualifying_pace",
        "racecraft",
        "consistency",
        "peak_dominance",
        "longevity_adaptability",
        "overall_index",
    ):
        assert 0.0 <= si[key] <= 100.0
    assert len(si["axes"]) == 5

    # Constructor Lineage
    assert len(d["constructor_lineage"]) >= 1
    for stint in d["constructor_lineage"]:
        assert stint["constructor_name"]
        assert stint["starts"] >= 1
        assert stint["start_year"] <= stint["end_year"]

    # Career Timeline
    assert len(d["career_timeline"]) >= 1
    years = [m["year"] for m in d["career_timeline"]]
    assert years == sorted(years)

    # Tactical & Strategy Profile
    tp = d["tactical_profile"]
    assert tp["archetype"]
    assert len(tp["tags"]) >= 1
    assert tp["summary"]
    assert len(tp["strengths"]) >= 1
    assert len(tp["strategy_notes"]) >= 1


def test_iconic_champions_stats_accuracy(client: TestClient) -> None:
    senna = client.get("/api/drivers/senna").json()
    assert senna["championships"] == 3
    assert senna["wins"] == 41
    assert senna["pole_positions"] == 65

    schumacher = client.get("/api/drivers/michael_schumacher").json()
    assert schumacher["championships"] == 7
    assert schumacher["wins"] == 91

    hamilton = client.get("/api/drivers/hamilton").json()
    assert hamilton["championships"] == 7
    assert hamilton["wins"] >= 103

    max_v = client.get("/api/drivers/max_verstappen").json()
    assert max_v["championships"] >= 4
    assert max_v["wins"] >= 60


def test_driver_dossier_not_found(client: TestClient) -> None:
    resp = client.get("/api/drivers/nonexistent_driver_9999")
    assert resp.status_code == 404


def test_offline_ci_fallback_fixture() -> None:
    missing_dir = Path("definitely_missing_f1_csv_dir_for_ci")
    res = query_drivers(f1_dir=missing_dir)
    assert res["data_source"] == "offline_fixture"
    assert res["total"] == 5
    refs = {d["driver_ref"] for d in res["drivers"]}
    assert refs == {"senna", "michael_schumacher", "hamilton", "max_verstappen", "antonelli"}

    # Verify fallback alias for "verstappen" resolves cleanly in offline CI mode
    ver = get_driver_dossier("verstappen", f1_dir=missing_dir)
    assert ver is not None
    assert ver["driver_ref"] == "max_verstappen"
    assert ver["championships"] == 4
