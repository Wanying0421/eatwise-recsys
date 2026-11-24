"""Tests for src/data/db.py. Run from the repository root:  pytest src/data/test_db.py"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.data import db


@pytest.fixture()
def url(tmp_path):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    db.init_db(url)
    return url


def _recipes(n=40):
    return pd.DataFrame({
        "recipe_id": [f"r_{i}" for i in range(n)], "title": [f"Recipe {i}" for i in range(n)],
        "category": "Dinner", "ingredients": [["a", "b"]] * n, "servings": 4.0,
        "calories": 300.0, "fat": 10.0, "saturated_fat": 3.0, "cholesterol": 20.0, "sodium": 400.0,
        "carbohydrates": 30.0, "fiber": 5.0, "sugar": 6.0, "protein": 20.0,
        "enrichment": [i / n for i in range(n)], "n_ratings": list(range(n)),
        "in_onboarding_pool": [i % 2 == 0 for i in range(n)],
    })


def test_status_before_and_after_loading(url):
    assert db.db_status(url) == {"database": "connected", "recipes": 0, "users": 0, "events": 0}
    assert db.load_recipes(_recipes(), url) == 40
    assert db.db_status(url)["recipes"] == 40


def test_load_recipes_replaces_and_get_recipes_keeps_order(url):
    db.load_recipes(_recipes(), url)
    db.load_recipes(_recipes(10), url)
    got = db.get_recipes(["r_3", "missing", "r_1"], url)
    assert [r["recipe_id"] for r in got] == ["r_3", "r_1"]
    assert got[0]["ingredients"] == ["a", "b"]


def test_onboarding_pool(url):
    db.load_recipes(_recipes(), url)
    pool = db.get_onboarding_pool(10, seed=1, url=url)
    assert len(pool) == 10 and all(r["in_onboarding_pool"] for r in pool)
    assert [r["recipe_id"] for r in pool] == [r["recipe_id"] for r in db.get_onboarding_pool(10, seed=1, url=url)]


def test_user_and_onboarding_ratings(url):
    uid = db.create_user("weight_loss", "pizza", url=url)
    assert db.get_user(uid, url)["diet_goal"] == "weight_loss"
    assert db.save_onboarding_ratings(uid, [{"recipe_id": "r_1", "rating": 5}, {"recipe_id": "r_2", "rating": 2}], url) == 2
    assert {r["recipe_id"] for r in db.get_onboarding_ratings(uid, url)} == {"r_1", "r_2"}
    with pytest.raises(ValueError):
        db.save_onboarding_ratings(uid, [{"recipe_id": "r_3", "rating": 9}], url)
    with pytest.raises(db.UserNotFoundError):
        db.save_onboarding_ratings("nobody", [{"recipe_id": "r_1", "rating": 3}], url)
    with pytest.raises(ValueError):
        db.create_user("keto", url=url)


def test_log_event_roundtrip(url):
    uid = db.create_user("balanced", url=url)
    ts = datetime(2026, 11, 14, 12, 0, tzinfo=timezone(timedelta(hours=1)))
    first = db.log_event(uid, "s1", ["r_1", "r_2"], "r_2", ts=ts, rating=4, context={"hour": 12}, url=url)
    second = db.log_event(uid, "s1", ["r_1", "r_2"], db.OUTSIDE_OPTION, cheat_meal_type="pizza", url=url)
    assert second == first + 1
    df = db.events_to_dataframe(url)
    assert list(df["chosen_recipe_id"]) == ["r_2", "outside_option"]
    assert df.loc[0, "shown_recipe_ids"] == ["r_1", "r_2"]
    assert df.loc[0, "ts"] == datetime(2026, 11, 14, 11, 0)   # stored as naive UTC
    assert df.loc[0, "context"] == {"hour": 12}


def test_log_event_validation(url):
    uid = db.create_user("balanced", url=url)
    with pytest.raises(ValueError):
        db.log_event(uid, "s1", ["r_1"], "r_9", url=url)           # chosen not shown
    with pytest.raises(ValueError):
        db.log_event(uid, "s1", [], "outside_option", url=url)     # empty shown set
    with pytest.raises(ValueError):
        db.log_event(uid, "s1", ["r_1"], "r_1", rating=0, url=url)
    with pytest.raises(db.UserNotFoundError):
        db.log_event("nobody", "s1", ["r_1"], "r_1", url=url)
    assert db.log_event(uid, "s1", ["r_1"], "r_9", strict=False, url=url) > 0


def test_user_profile_and_onboarding_events(url):
    uid = db.create_user("weight_loss", "pizza", restrictions=["vegetarian", "nut_free"], max_minutes=30,
                         disliked_ingredients=["mushroom"], url=url)
    user = db.get_user(uid, url)
    assert user["restrictions"] == ["vegetarian", "nut_free"] and user["max_minutes"] == 30
    assert user["disliked_ingredients"] == ["mushroom"]
    db.save_onboarding_ratings(uid, [{"recipe_id": "r_1", "rating": 5}, {"recipe_id": "r_2", "rating": 2}], url)
    events = db.events_to_dataframe(url)
    assert set(events["session_id"]) == {db.ONBOARDING_SESSION} and list(events["rating"]) == [5, 2]
    assert [(r["recipe_id"], r["rating"]) for r in db.get_onboarding_ratings(uid, url)] == [("r_1", 5), ("r_2", 2)]
    with pytest.raises(ValueError):
        db.save_onboarding_ratings(uid, [{"recipe_id": "r_3", "rating": 4}, {"recipe_id": "r_3", "rating": 1}], url)
    with pytest.raises(ValueError):
        db.create_user("balanced", restrictions=["no_carbs"], url=url)
