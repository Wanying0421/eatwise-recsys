"""Streamlit form tests. HTTP and recipe-card rendering are isolated here."""
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.app import onboarding_ui


def response(url, body, status=200):
    result = requests.Response()
    result.status_code = status
    result.url = url
    result._content = json.dumps(body).encode("utf-8")
    result.headers["Content-Type"] = "application/json"
    return result


@pytest.fixture()
def screen(monkeypatch):
    state = {"posts": [], "recommendations": [], "options_calls": 0,
             "options_fail": False, "post_status": 200, "next_id": 1}
    data = {
        "recipes": [
            {"recipe_id": f"r_{i}", "title": f"recipe {i}",
             "ingredients": ["rice", "beans"], "minutes": 20}
            for i in range(10)
        ],
        "cheat_meals": [
            {"key": "pizza", "label": "Pizza"},
            {"key": "burger_fries", "label": "Burger and fries"},
        ],
        "restrictions": ["vegetarian", "vegan", "nut_free"],
    }

    def get(url, params=None, **kwargs):
        if url.endswith("/onboarding-options"):
            state["options_calls"] += 1
            if state["options_fail"]:
                raise requests.ConnectionError("Offline")
            return response(url, data)
        assert url.endswith("/recommend")
        state["recommendations"].append(params["user_id"])
        return response(url, {
            "user_id": params["user_id"], "mock": False, "diet_goal": "balanced",
            "recommendations": [{"recipe_id": "r_0", "title": "Recipe 0",
                                 "score": 0.7, "p_choose": 0.8, "health_score": 0.7,
                                 "cold_start": False}],
        })

    def post(url, json, **kwargs):
        assert url.endswith("/onboard")
        state["posts"].append(json)
        if state["post_status"] != 200:
            return response(url, {"detail": "Please check the profile."}, state["post_status"])
        user_id = f"created_{state['next_id']}"
        state["next_id"] += 1
        return response(url, {"user_id": user_id, "stored": True, "mock": False})

    monkeypatch.setenv("EATWISE_API_URL", "http://testserver")
    monkeypatch.setattr(onboarding_ui.requests, "get", get)
    monkeypatch.setattr(onboarding_ui.requests, "post", post)
    cards = ModuleType("src.app.recipe_cards")
    cards.install_food_visuals = lambda: None
    cards.enrich_recipes = lambda recipes, url: recipes
    cards.render_recipe_card = lambda recipe, *args: st.write(recipe["title"])
    cards.render_saved_recipes = lambda user_id: None
    cards.render_catalog = lambda api_url, user_id: None
    monkeypatch.setitem(sys.modules, "src.app.recipe_cards", cards)
    app = AppTest.from_file(
        str(Path(__file__).with_name("streamlit_app.py")), default_timeout=15
    ).run()
    assert not app.exception
    return app, state


def open_form(app):
    app.button(key="ew_open_profile").click().run()
    assert not app.exception


def rate_all(app, generation=1):
    for i in range(10):
        app.selectbox(key=f"ew_rating_{generation}_r_{i}").select(i % 5 + 1)


def save(app):
    next(button for button in app.button if button.label == "Save my profile").click().run()
    assert not app.exception


def test_ten_ratings_are_explicitly_required(screen):
    app, state = screen
    open_form(app)
    save(app)
    assert state["posts"] == []
    assert any("each of the ten" in error.value for error in app.error)
    assert app.text_input(key="eatwise_user_id").value == "u_demo"


def test_profile_fields_are_sent_and_new_user_is_selected(screen):
    app, state = screen
    open_form(app)
    app.text_input(key="ew_name_1").set_value("Demo veggie")
    app.selectbox(key="ew_goal_1").select("weight_loss")
    app.selectbox(key="ew_meal_1").select("burger_fries")
    app.selectbox(key="ew_minutes_1").select(30)
    app.multiselect(key="ew_restrictions_1").set_value(["vegetarian", "nut_free"])
    app.text_input(key="ew_disliked_1").set_value(" Mushroom; olive, MUSHROOM ")
    rate_all(app)
    save(app)
    body = state["posts"][0]
    assert body["diet_goal"] == "weight_loss"
    assert body["cheat_meal_type"] == "burger_fries"
    assert body["max_minutes"] == 30
    assert body["restrictions"] == ["vegetarian", "nut_free"]
    assert body["disliked_ingredients"] == ["mushroom", "olive"]
    assert len(body["initial_ratings"]) == 10
    assert body["initial_ratings"][0] == {"recipe_id": "r_0", "rating": 1}
    assert app.text_input(key="eatwise_user_id").value == "created_1"
    assert state["recommendations"] == ["created_1"]
    assert app.session_state["recommendation_round"]["result"]["user_id"] == "created_1"
    assert len(app.success) == 1
    assert state["options_calls"] == 1


def test_creation_failure_keeps_current_user_and_ratings(screen):
    app, state = screen
    open_form(app)
    rate_all(app)
    state["post_status"] = 422
    save(app)
    assert app.text_input(key="eatwise_user_id").value == "u_demo"
    assert not state["recommendations"]
    assert not app.session_state["ew_demo_profiles"]
    assert app.selectbox(key="ew_rating_1_r_0").value == 1
    assert any("check the profile" in error.value for error in app.error)
    state["post_status"] = 200
    save(app)
    assert app.text_input(key="eatwise_user_id").value == "created_1"


def test_profiles_switch_without_creating_duplicate_users(screen):
    app, state = screen
    open_form(app)
    rate_all(app)
    save(app)
    open_form(app)
    assert app.selectbox(key="ew_rating_2_r_0").value is None
    rate_all(app, generation=2)
    save(app)
    assert app.text_input(key="eatwise_user_id").value == "created_2"
    app.button(key="ew_profile_created_1").click().run()
    assert not app.exception
    assert app.text_input(key="eatwise_user_id").value == "created_1"
    assert len(state["posts"]) == 2
    assert state["recommendations"] == ["created_1", "created_2", "created_1"]


def test_unavailable_api_can_be_retried(screen):
    app, state = screen
    state["options_fail"] = True
    open_form(app)
    assert app.error
    assert not state["posts"]
    state["options_fail"] = False
    app.button(key="ew_retry_options").click().run()
    assert not app.exception
    assert app.selectbox(key="ew_rating_1_r_0").value is None


def test_reopening_a_cancelled_form_starts_a_new_draft(screen):
    app, state = screen
    open_form(app)
    app.text_input(key="ew_name_1").set_value("Cancelled draft")
    app.selectbox(key="ew_rating_1_r_0").select(5)
    app.button(key="ew_close_profile").click().run()
    assert not app.exception
    open_form(app)
    assert app.text_input(key="ew_name_2").value == ""
    assert app.selectbox(key="ew_rating_2_r_0").value is None
    assert state["posts"] == []


def test_two_profiles_keep_distinct_preferences_and_switch_both_ways(screen):
    app, state = screen
    open_form(app)
    app.text_input(key="ew_name_1").set_value("Alice veggie")
    app.selectbox(key="ew_goal_1").select("weight_loss")
    app.multiselect(key="ew_restrictions_1").set_value(["vegetarian"])
    app.selectbox(key="ew_minutes_1").select(30)
    rate_all(app)
    save(app)
    assert any(item.value == "Alice veggie" for item in app.markdown)

    open_form(app)
    assert app.text_input(key="ew_name_2").value == ""
    assert app.selectbox(key="ew_rating_2_r_0").value is None
    app.text_input(key="ew_name_2").set_value("Bob protein")
    app.selectbox(key="ew_goal_2").select("muscle_gain")
    app.selectbox(key="ew_meal_2").select("burger_fries")
    rate_all(app, generation=2)
    save(app)
    assert any(item.value == "Bob protein" for item in app.markdown)
    assert state["posts"][0]["diet_goal"] == "weight_loss"
    assert state["posts"][0]["restrictions"] == ["vegetarian"]
    assert state["posts"][0]["max_minutes"] == 30
    assert state["posts"][1]["diet_goal"] == "muscle_gain"
    assert state["posts"][1]["restrictions"] == []
    assert state["posts"][1]["cheat_meal_type"] == "burger_fries"
    assert state["posts"][1]["max_minutes"] is None

    for uid, label in (("created_1", "Alice veggie"), ("created_2", "Bob protein"),
                       ("created_1", "Alice veggie")):
        app.button(key=f"ew_profile_{uid}").click().run()
        assert not app.exception
        assert app.text_input(key="eatwise_user_id").value == uid
        assert any(item.value == label for item in app.markdown)
        assert app.session_state["recommendation_round"]["result"]["user_id"] == uid
    assert len(state["posts"]) == 2
    assert state["recommendations"] == ["created_1", "created_2", "created_1", "created_2", "created_1"]
    assert not any("Recommendation response:" in item.value for item in app.caption)
    assert sum("Recipe photos: Food.com" in item.value for item in app.caption) == 1
    control = next(item for item in app.expander if item.label == "Use a user ID")
    assert control.text_input(key="eatwise_user_id").label == "User ID"
