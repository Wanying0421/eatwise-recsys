from src.app.onboarding_ui import render_onboarding
import os
from uuid import uuid4

import requests
import streamlit as st
from src.app.recipe_cards import install_food_visuals, enrich_recipes, render_recipe_card, render_saved_recipes

API_URL = os.getenv("EATWISE_API_URL", "http://localhost:8000").rstrip("/")
GOAL_LABELS = {
    "balanced": "Balanced diet",
    "weight_loss": "Weight loss",
    "muscle_gain": "Muscle gain",
    "low_sodium": "Low sodium",
}


def submit_choice(round_state: dict, chosen_recipe_id: str) -> None:
    """Send a recipe choice or an outside option for the displayed set S_j(t)."""
    result = round_state["result"]
    try:
        response = requests.post(
            f"{API_URL}/log_interaction",
            json={
                "user_id": result["user_id"],
                "session_id": round_state["session_id"],
                "shown_recipe_ids": [recipe["recipe_id"] for recipe in result["recommendations"]],
                "chosen_recipe_id": chosen_recipe_id,
            },
            timeout=5,
        )
        response.raise_for_status()
        round_state["choice_result"] = response.json()
        round_state["chosen_recipe_id"] = chosen_recipe_id
    except requests.RequestException as error:
        st.error(f"Could not submit your choice. {error}")
        return

    # Refresh all buttons so a round can have only one declared choice.
    st.rerun()


st.set_page_config(page_title="EatWise", page_icon="🥗", layout="wide")
from pathlib import Path

st.markdown(
    "<style>" + Path(__file__).with_name("style.css").read_text(encoding="utf-8") + "</style>",
    unsafe_allow_html=True,
)
install_food_visuals()
st.image("docs/branding/logo.svg", width=260)
st.markdown("""
<section class="ew-hero ew-hero-grid">
<div>
<div class="ew-kicker">BEYOND THE CLICK</div>
<h1>Made to be<br><span>actually eaten.</span></h1>
<p>Healthy recipes you'll want to cook, instead of ordering your usual pizza.</p>
</div>
<div class="ew-meal-photo ew-hero-food" role="img" aria-label="Meal inspiration">
<div class="ew-meal-tile" style="background-position:0% 50%"></div>
<span class="ew-illustration">Meal inspiration</span>
</div>
</section>
""", unsafe_allow_html=True)
st.session_state.setdefault("eatwise_user_id", "u_demo")
chosen_profile = render_onboarding(API_URL)
if chosen_profile:
    st.session_state["eatwise_user_id"] = chosen_profile
    st.session_state.pop("recommendation_round", None)
    st.session_state["ew_auto_recommend"] = True
    st.rerun()

notice = st.session_state.pop("ew_profile_notice", None)
if notice:
    st.success(notice)
# Show the profile's name; keep raw IDs in the optional demo control.
active_profile = next(
    (profile for profile in st.session_state.get("ew_demo_profiles", [])
     if profile["user_id"] == st.session_state.get("eatwise_user_id")),
    None,
)
if active_profile:
    st.caption("Your profile")
    st.write(active_profile["label"])
with st.expander("Use a user ID"):
    user_id = st.text_input("User ID", key="eatwise_user_id").strip()

requested = st.button("Get recommendations", disabled=not user_id, type="primary")
auto_requested = st.session_state.pop("ew_auto_recommend", False)
if requested or auto_requested:
    st.session_state.pop("recommendation_round", None)
    try:
        with st.spinner("Finding recipes for your profile..."):
            response = requests.get(f"{API_URL}/recommend", params={"user_id": user_id}, timeout=15)
        response.raise_for_status()
        st.session_state["recommendation_round"] = {
            "session_id": uuid4().hex,
            "result": response.json(),
            "choice_result": None,
        }
    except requests.RequestException as error:
        st.error(f"Could not load recommendations. {error}")

round_state = st.session_state.get("recommendation_round")
if round_state and round_state["result"]["user_id"] == user_id:
    result = round_state["result"]
    if result["mock"]:
        st.info("These recommendations use mock data.")

    goal_label = GOAL_LABELS.get(result.get("diet_goal", "balanced"), "Your goal")
    st.caption(f"Nutrition goal · {goal_label}")
    recipes = enrich_recipes(result["recommendations"], API_URL)
    result["recommendations"] = recipes
    if not recipes:
        st.info("No more recipes are available for this round.")
    elif any(recipe.get("cold_start") for recipe in recipes):
        st.caption("Using the model average profile for this user.")

    with st.expander("What do the scores mean?"):
        st.write(
            "Health score measures a recipe's nutrition for your goal, from 0 to 1. "
            "Chance you'll choose it is the model's estimated probability that you'll choose "
            "this recipe over your usual alternative. Expected nutrition combines that "
            "probability, personalized enrichment and the nutrition of your alternative. "
            "Expected nutrition uses the model's learned scale and can exceed 1."
        )

    for first_recipe in range(0, len(recipes), 2):
        columns = st.columns(2, gap="large")
        for offset, recipe in enumerate(recipes[first_recipe:first_recipe + 2]):
            with columns[offset]:
                with st.container(border=True, key=f"meal_card_{recipe['recipe_id']}"):
                    render_recipe_card(recipe, round_state, submit_choice, user_id)


    if st.button(
        "I ate something else",
        disabled=not recipes or round_state.get("choice_result") is not None,
    ):
        submit_choice(round_state, "outside_option")

    choice_result = round_state.get("choice_result")
    if choice_result is not None:
        choice_label = "Outside option" if round_state["chosen_recipe_id"] == "outside_option" else "Recipe choice"
        if choice_result["stored"]:
            st.success(f"{choice_label} saved to the database.")
        else:
            st.success(f"{choice_label} sent to the mock API.")


render_saved_recipes(user_id)

st.caption("Recipe photos: Food.com (img.sndimg.com).")
