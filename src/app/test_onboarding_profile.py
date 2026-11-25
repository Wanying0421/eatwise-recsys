import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.app import api
from src.data import db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "EATWISE_DB_URL", f"sqlite:///{tmp_path / 'profile.db'}"
    )
    monkeypatch.setattr(api, "MOCK_MODE", True)

    meals = tmp_path / "cheat_meals.json"
    meals.write_text(
        json.dumps([
            {"key": "pizza", "label": "Pizza", "enrichment": 0.6}
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "ONBOARDING_MEALS_PATH", meals)

    with TestClient(api.app) as test_client:
        db.load_recipes(pd.DataFrame([
            {
                "recipe_id": f"r_{i}",
                "title": f"Recipe {i}",
                "enrichment": 0.7,
                "ingredients": ["rice"],
                "tags": ["vegetarian"],
                "minutes": 20,
                "in_onboarding_pool": True,
            }
            for i in range(10)
        ]))
        yield test_client


def profile_body():
    return {
        "diet_goal": "balanced",
        "cheat_meal_type": "pizza",
        "restrictions": ["vegetarian"],
        "max_minutes": 30,
        "disliked_ingredients": ["mushroom"],
        "initial_ratings": [
            {"recipe_id": f"r_{i}", "rating": 4}
            for i in range(10)
        ],
    }


def test_options_provide_ten_recipes(client):
    response = client.get("/onboarding-options")
    assert response.status_code == 200
    data = response.json()
    assert len(data["recipes"]) == 10
    assert data["cheat_meals"][0]["key"] == "pizza"


def test_onboarding_stores_complete_profile(client):
    response = client.post("/onboard", json=profile_body())
    assert response.status_code == 200
    user_id = response.json()["user_id"]

    user = db.get_user(user_id)
    assert user["restrictions"] == ["vegetarian"]
    assert user["max_minutes"] == 30
    assert user["disliked_ingredients"] == ["mushroom"]
    assert len(db.get_onboarding_ratings(user_id)) == 10


@pytest.mark.parametrize("case", ["duplicate", "restriction"])
def test_invalid_profile_is_rejected_before_creation(client, case):
    body = profile_body()
    if case == "duplicate":
        body["initial_ratings"][-1]["recipe_id"] = "r_0"
    else:
        body["restrictions"] = ["unknown_restriction"]

    response = client.post("/onboard", json=body)
    assert response.status_code == 422
    assert db.db_status()["users"] == 0


def test_ratings_are_not_meals_and_real_choices_are_excluded(
    client, monkeypatch
):
    response = client.post("/onboard", json=profile_body())
    assert response.status_code == 200
    user_id = response.json()["user_id"]

    ids = [f"r_{i}" for i in range(10)]
    calls = []

    def fake_predict(user_id, candidate_recipe_ids, top_n):
        calls.append(list(candidate_recipe_ids))
        return [
            {
                "recipe_id": rid,
                "score": 0.7,
                "p_choose": 0.8,
                "enrichment": 0.7,
                "temptation": 0.4,
                "cold_start": False,
            }
            for rid in candidate_recipe_ids[:top_n]
        ]

    monkeypatch.setattr(api, "MOCK_MODE", False)
    monkeypatch.setattr(
        api.app.state, "candidate_recipe_ids", ids, raising=False
    )
    monkeypatch.setattr(
        api.app.state,
        "recipe_titles",
        {rid: rid for rid in ids},
        raising=False,
    )
    monkeypatch.setattr(
        api.app.state, "predict", fake_predict, raising=False
    )

    first = client.get("/recommend", params={"user_id": user_id})
    assert first.status_code == 200
    assert set(calls[-1]) == set(ids)
    assert first.json()["cheat_meal_type"] == "pizza"

    chosen = first.json()["recommendations"][0]["recipe_id"]
    logged = client.post("/log_interaction", json={
        "user_id": user_id,
        "session_id": "real-meal",
        "shown_recipe_ids": ids,
        "chosen_recipe_id": chosen,
    })
    assert logged.status_code == 200

    second = client.get("/recommend", params={"user_id": user_id})
    assert second.status_code == 200
    assert set(calls[-1]) == set(ids) - {chosen}
