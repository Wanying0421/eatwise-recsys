"""Bookmarks survive a new engine, remain per profile, and never become meal events."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select

from src.app import recipe_library_api as library
from src.data import db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    url = "sqlite:///" + (tmp_path / "eatwise.db").as_posix()
    monkeypatch.setenv("EATWISE_DB_URL", url)
    db.init_db()
    db.load_recipes(__import__("pandas").DataFrame([
        {"recipe_id": "r_1", "title": "lemon chicken", "enrichment": .6, "enrichment_weight_loss": .8,
         "minutes": 20, "ingredients": ["chicken", "lemon"], "tags": [], "n_ratings": 100},
        {"recipe_id": "r_2", "title": "spinach with lemon garlic", "enrichment": .9,
         "minutes": 15, "ingredients": ["spinach", "garlic"], "tags": ["vegan", "vegetarian"], "n_ratings": 50},
        {"recipe_id": "r_3", "title": "100% carrot soup", "enrichment": .7,
         "minutes": 45, "ingredients": ["carrot", "water"], "tags": ["vegan", "vegetarian"], "n_ratings": 10},
    ]))
    db.create_user("weight_loss", user_id="u_1", restrictions=["vegetarian"], max_minutes=30)
    db.create_user("balanced", user_id="u_2")
    app = FastAPI()
    app.include_router(library.router)
    with TestClient(app) as test:
        yield test, url
    db._engines.pop(url).dispose()


def test_bookmarks_are_idempotent_and_survive_a_new_connection(client):
    http, url = client
    for _ in range(2):
        assert http.put("/saved-recipes/r_1", params={"user_id": "u_1"}).json()["stored"]
    old_engine = db._engines.pop(url)
    old_engine.dispose()
    result = http.get("/saved-recipes", params={"user_id": "u_1"}).json()
    assert [r["recipe_id"] for r in result["recipes"]] == ["r_1"]
    assert result["recipes"][0]["health_score"] == .8


def test_books_are_separate_and_removal_is_idempotent(client):
    http, _ = client
    http.put("/saved-recipes/r_2", params={"user_id": "u_1"})
    assert http.get("/saved-recipes", params={"user_id": "u_2"}).json()["recipes"] == []
    assert not http.delete("/saved-recipes/r_2", params={"user_id": "u_2"}).json()["removed"]
    assert len(http.get("/saved-recipes", params={"user_id": "u_1"}).json()["recipes"]) == 1
    assert http.delete("/saved-recipes/r_2", params={"user_id": "u_1"}).json()["removed"]
    assert not http.delete("/saved-recipes/r_2", params={"user_id": "u_1"}).json()["removed"]


def test_saving_a_recipe_is_not_eating_it(client):
    http, _ = client
    http.put("/saved-recipes/r_1", params={"user_id": "u_1"})
    http.delete("/saved-recipes/r_1", params={"user_id": "u_1"})
    with db.get_engine().connect() as connection:
        assert connection.execute(select(func.count()).select_from(db.events)).scalar_one() == 0


def test_unknown_recipe_cannot_be_saved(client):
    http, _ = client
    assert http.put("/saved-recipes/r_999", params={"user_id": "u_1"}).status_code == 404
    assert http.get("/saved-recipes", params={"user_id": "u_1"}).json()["recipes"] == []


def test_catalog_applies_the_shared_profile_filters_before_pagination(client):
    http, _ = client
    data = http.get("/catalog", params={"user_id": "u_1", "page_size": 1}).json()
    assert data["profile_filters_applied"]
    assert data["total"] == 1
    assert data["recipes"][0]["recipe_id"] == "r_2"
    unrestricted = http.get("/catalog", params={"user_id": "u_1", "profile_filters": False}).json()
    assert unrestricted["total"] == 3


def test_search_is_literal_and_pagination_is_stable(client):
    http, _ = client
    assert http.get("/catalog", params={"q": "%"}).json()["total"] == 1
    assert http.get("/catalog", params={"q": "LEMON"}).json()["total"] == 2
    page = http.get("/catalog", params={"page": 2, "page_size": 1}).json()
    assert page["recipes"][0]["recipe_id"] == "r_2"
    assert http.get("/catalog", params={"max_minutes": 15}).json()["total"] == 1
    assert http.get("/catalog", params={"page": 0}).status_code == 422


def test_recipe_detail_is_not_a_fabricated_recommendation(client):
    http, _ = client
    detail = http.get("/catalog/recipes/r_1", params={"user_id": "u_1"}).json()["recipe"]
    assert detail["health_score"] == .8
    assert "p_choose" not in detail and "score" not in detail
    assert http.get("/catalog/recipes/r_99").status_code == 404
