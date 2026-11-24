"""Run from the repository root:  pytest src/app"""
import pytest
from fastapi.testclient import TestClient

from src.app import api
from src.data import db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("EATWISE_DB_URL", f"sqlite:///{tmp_path / 'test.db'}")
    with TestClient(api.app) as c:
        yield c


def test_onboard_then_log_interaction_is_stored(client):
    ratings = [{"recipe_id": f"r_{i}", "rating": 4} for i in range(10)]
    user_id = client.post("/onboard", json={"diet_goal": "balanced", "cheat_meal_type": "pizza", "initial_ratings": ratings}).json()["user_id"]
    body = {"user_id": user_id, "session_id": "s1", "shown_recipe_ids": ["r_1", "r_2"], "chosen_recipe_id": "outside_option", "rating": 3}
    assert client.post("/log_interaction", json=body).json()["stored"] is True

    events = db.events_to_dataframe()
    assert (events["session_id"] == db.ONBOARDING_SESSION).sum() == 10
    events = events[events["session_id"] != db.ONBOARDING_SESSION].reset_index(drop=True)
    assert len(events) == 1 and events.iloc[0]["chosen_recipe_id"] == "outside_option"
    assert events.iloc[0]["shown_recipe_ids"] == ["r_1", "r_2"]
    assert client.get("/health").json()["database"] == "connected"


def test_log_interaction_rejects_unknown_user_and_bad_choice(client):
    body = {"user_id": "nobody", "session_id": "s1", "shown_recipe_ids": ["r_1"], "chosen_recipe_id": "r_1"}
    assert client.post("/log_interaction", json=body).status_code == 404
    user_id = db.create_user("balanced")
    body.update(user_id=user_id, chosen_recipe_id="r_99")
    assert client.post("/log_interaction", json=body).status_code == 422
