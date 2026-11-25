"""Navigation, durable bookmark reads and meal logging through the real UI."""
import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest


@pytest.fixture()
def screen(monkeypatch):
    state = {"book": {}, "events": [], "requests": []}
    recipe = {"recipe_id": "r_33671", "title": "crock pot whole chicken", "minutes": 45,
              "ingredients": ["chicken", "salt"], "calories": 300, "protein": 30, "health_score": .7}

    def response(url, body):
        result = requests.Response()
        result.url = url
        result.status_code = 200
        result._content = json.dumps(body).encode()
        return result

    def get(url, params=None, **kwargs):
        state["requests"].append(url)
        params = dict(params or {})
        if url.endswith("/recommend"):
            item = {**recipe, "score": 1.2, "p_choose": .8, "cold_start": False}
            return response(url, {"user_id": params["user_id"], "mock": False,
                                  "diet_goal": "balanced", "recommendations": [item]})
        if url.endswith("/recipe-details"):
            return response(url, {"recipes": [recipe]})
        if url.endswith("/saved-recipes"):
            return response(url, {"recipes": list(state["book"].get(params["user_id"], {}).values())})
        if url.endswith("/catalog"):
            return response(url, {"recipes": [recipe], "total": 1, "page": 1, "profile_filters_applied": False})
        if "/catalog/recipes/" in url:
            return response(url, {"recipe": recipe})
        raise AssertionError(url)

    def put(url, params=None, **kwargs):
        state["book"].setdefault(params["user_id"], {})[recipe["recipe_id"]] = dict(recipe)
        return response(url, {"stored": True})

    def delete(url, params=None, **kwargs):
        state["book"].setdefault(params["user_id"], {}).pop(recipe["recipe_id"], None)
        return response(url, {"stored": True})

    def post(url, json=None, **kwargs):
        assert url.endswith("/log_interaction")
        state["events"].append(json)
        return response(url, {"stored": True})

    monkeypatch.setenv("EATWISE_API_URL", "http://testserver")
    monkeypatch.setenv("EATWISE_PHOTOS_ONLINE", "0")
    for method, handler in (("get", get), ("put", put), ("delete", delete), ("post", post)):
        monkeypatch.setattr(requests, method, handler)
    path = str(Path(__file__).with_name("streamlit_app.py"))
    app = AppTest.from_file(path, default_timeout=15).run()
    assert not app.exception
    return app, state, path


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_save_then_open_book_then_detail_and_remove(screen):
    app, state, _ = screen
    click(app, "Get recommendations")
    click(app, "Save recipe")
    assert state["events"] == []
    app.radio(key="ew_navigation_page").set_value("Saved recipes").run()
    assert not app.exception
    assert "r_33671" in state["book"]["u_demo"]
    click(app, "View recipe")
    assert app.radio(key="ew_navigation_page").value == "Recipes"
    assert len(app.tabs) == 2
    assert "food.com/recipe/" in app.get("link_button")[0].url
    click(app, "Saved recipe")
    assert state["book"]["u_demo"] == {}
    assert state["events"] == []


def test_book_is_read_again_in_a_fresh_browser_session(screen):
    app, state, path = screen
    click(app, "Get recommendations")
    click(app, "Save recipe")
    fresh = AppTest.from_file(path, default_timeout=15)
    fresh.query_params["profile"] = "u_demo"
    fresh.query_params["page"] = "saved"
    fresh.run()
    assert not fresh.exception
    assert fresh.radio(key="ew_navigation_page").value == "Saved recipes"
    assert any(button.label == "Remove" for button in fresh.button)


def test_profile_switch_keeps_books_separate(screen):
    app, state, _ = screen
    click(app, "Get recommendations")
    click(app, "Save recipe")
    app.text_input(key="eatwise_user_id").set_value("another_user").run()
    app.radio(key="ew_navigation_page").set_value("Saved recipes").run()
    assert not app.exception
    assert not any(button.label == "Remove" for button in app.button)
    assert "r_33671" in state["book"]["u_demo"]


def test_meal_choice_preserves_the_displayed_round_contract(screen):
    app, state, _ = screen
    click(app, "Get recommendations")
    click(app, "I'll eat this")
    assert len(state["events"]) == 1
    event = state["events"][0]
    assert event["user_id"] == "u_demo" and event["shown_recipe_ids"] == ["r_33671"]
    assert event["chosen_recipe_id"] == "r_33671" and event["session_id"]
    assert next(button for button in app.button if button.label == "I'll eat this").disabled
    assert next(button for button in app.button if button.label == "I ate something else").disabled


def test_catalog_navigation_keeps_the_active_profile(screen):
    app, state, _ = screen
    app.text_input(key="eatwise_user_id").set_value("my_profile").run()
    app.radio(key="ew_navigation_page").set_value("Recipes").run()
    assert not app.exception
    assert app.text_input(key="eatwise_user_id").value == "my_profile"
    assert any(button.label == "View recipe" for button in app.button)


def test_existing_session_book_is_transferred_without_declaring_a_meal(screen):
    app, state, _ = screen
    app.session_state["saved_by_user"] = {"older_profile": {
        "r_33671": {"recipe_id": "r_33671", "title": "crock pot whole chicken"},
    }}
    app.run()
    assert not app.exception
    assert "r_33671" in state["book"]["older_profile"]
    assert state["events"] == []
