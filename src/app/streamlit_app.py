"""EatWise: personal recommendations, a recipe collection and a persistent recipe book."""
import os
from time import perf_counter
from uuid import uuid4

import requests
import streamlit as st

from src.app.gourmand_visual import (install_visuals, render_footer, render_header,
                                     render_hero, render_how, section)
from src.app.onboarding_ui import render_onboarding
from src.app.recipe_book_client import migrate_all_session_books
from src.app.recipe_cards import enrich_recipes, render_recipe_card, render_saved_recipes, render_catalog


API_URL = os.getenv("EATWISE_API_URL", "http://127.0.0.1:8010").rstrip("/")
GOAL_LABELS = {"balanced": "Balanced diet", "weight_loss": "Weight loss",
               "muscle_gain": "Muscle gain", "low_sodium": "Low sodium"}


def submit_choice(round_state: dict, chosen_recipe_id: str) -> None:
    """A declared meal choice uses exactly the displayed recommendation round."""
    result = round_state["result"]
    try:
        response = requests.post(
            f"{API_URL}/log_interaction",
            json={
                "user_id": result["user_id"],
                "session_id": round_state["session_id"],
                "shown_recipe_ids": [recipe["recipe_id"] for recipe in result["recommendations"]],
                "chosen_recipe_id": chosen_recipe_id,
            }, timeout=5,
        )
        response.raise_for_status()
        round_state["choice_result"] = response.json()
        round_state["chosen_recipe_id"] = chosen_recipe_id
    except requests.RequestException as error:
        st.error(f"Could not submit your choice. {error}")
        return
    st.rerun()


st.set_page_config(page_title="EatWise · Good food, your way", page_icon="🥗", layout="wide")
install_visuals()
page_names = {"home": "Home", "recipes": "Recipes", "saved": "Saved recipes"}
st.session_state.setdefault("ew_navigation_page", page_names.get(st.query_params.get("page", "home"), "Home"))
remembered_id = st.query_params.get("profile", "u_demo")
st.session_state.setdefault("eatwise_user_id", remembered_id[:128] or "u_demo")
page = render_header()
try:
    migrate_all_session_books()
except (requests.RequestException, ValueError):
    st.warning("Your previous recipe book is still in this session. Restart the updated API, then click a page tab to transfer it.")

if page == "Home":
    render_hero()
    section("Your table. Your rules.", "Create a profile or come back to your favourites.", anchor="ew-your-table")
    chosen_profile = render_onboarding(API_URL)
    if chosen_profile:
        st.session_state["eatwise_user_id"] = chosen_profile
        st.session_state.pop("recommendation_round", None)
        st.session_state["ew_auto_recommend"] = True
        st.rerun()
    notice = st.session_state.pop("ew_profile_notice", None)
    if notice:
        st.success(notice)

# This widget stays present on every view, so changing pages keeps the active profile.
with st.expander("Use a user ID", expanded=False):
    user_id = st.text_input("Your profile", key="eatwise_user_id").strip()
    st.caption("Use the same ID to return to a profile and its saved recipes.")

# A refresh or saved local URL reopens the same profile and page; no login is implied.
page_code = next(key for key, value in page_names.items() if value == page)
if st.query_params.get("profile") != user_id:
    st.query_params["profile"] = user_id
if st.query_params.get("page") != page_code:
    st.query_params["page"] = page_code

profiles = st.session_state.get("ew_demo_profiles", [])
profile_name = next((p["label"] for p in profiles if p["user_id"] == user_id), None)
if profile_name:
    st.caption(f"Selected profile · {profile_name}")

if page == "Recipes":
    render_catalog(API_URL, user_id)
elif page == "Saved recipes":
    render_saved_recipes(user_id)
else:
    requested = st.button("Get recommendations", disabled=not user_id, type="primary")
    auto_requested = st.session_state.pop("ew_auto_recommend", False)
    if requested or auto_requested:
        st.session_state.pop("recommendation_round", None)
        try:
            started = perf_counter()
            with st.spinner("Finding recipes for your profile..."):
                response = requests.get(f"{API_URL}/recommend", params={"user_id": user_id}, timeout=30)
                response.raise_for_status()
            st.session_state["recommendation_round"] = {
                "session_id": uuid4().hex, "result": response.json(), "choice_result": None,
                "response_seconds": perf_counter() - started,
            }
        except requests.RequestException as error:
            st.error(f"Could not load recommendations. {error}")

    round_state = st.session_state.get("recommendation_round")
    if round_state and round_state["result"]["user_id"] == user_id:
        result = round_state["result"]
        if result.get("mock"):
            st.info("These recommendations use mock data.")
        goal_label = GOAL_LABELS.get(result.get("diet_goal", "balanced"), "Your goal")
        section("Made for your kind of dinner.", f"Nutrition goal · {goal_label}", "YOUR RECOMMENDATIONS")
        with st.expander("How are these recipes chosen?"):
            st.write("Health score measures nutrition for your goal, from 0 to 1. "
                     "Chance you'll choose it is the model's estimate of choosing that recipe over your usual alternative. "
                     "Expected nutrition combines that probability with personalized enrichment and the alternative. "
                     "It uses the model's learned scale and can exceed 1.")
            elapsed = round_state.get("response_seconds")
            if elapsed is not None:
                st.caption(f"Recommendation response: {elapsed:.3f} s")
        recipes = enrich_recipes(result["recommendations"], API_URL)
        result["recommendations"] = recipes
        if not recipes:
            st.info("No more recipes are available for this round.")
        elif any(recipe.get("cold_start") for recipe in recipes):
            st.caption("Using the model average profile for this user.")
        for start in range(0, len(recipes), 2):
            columns = st.columns(2, gap="large")
            for offset, recipe in enumerate(recipes[start:start + 2]):
                with columns[offset]:
                    with st.container(border=True, key=f"meal_card_{recipe['recipe_id']}"):
                        render_recipe_card(recipe, round_state, submit_choice, user_id)
        with st.container(key="ew_outside_choice"):
            st.markdown("#### Something else on the menu?")
            st.caption("Tell us if you chose a meal outside these recommendations.")
            if st.button("I ate something else", disabled=not recipes or round_state.get("choice_result") is not None):
                submit_choice(round_state, "outside_option")
        choice_result = round_state.get("choice_result")
        if choice_result is not None:
            label = "Outside option" if round_state["chosen_recipe_id"] == "outside_option" else "Recipe choice"
            if choice_result["stored"]:
                st.success(f"{label} saved to the database.")
            else:
                st.success(f"{label} sent to the mock API.")
    render_how()

render_footer()
