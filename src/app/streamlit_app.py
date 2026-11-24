import os
from uuid import uuid4

import requests
import streamlit as st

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
st.title("EatWise")
st.write("Healthy meals you'll actually want to eat.")
user_id = st.text_input("User ID", value="u_demo").strip()

if st.button("Get recommendations", disabled=not user_id):
    st.session_state.pop("recommendation_round", None)
    try:
        response = requests.get(f"{API_URL}/recommend", params={"user_id": user_id}, timeout=5)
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
    recipes = result["recommendations"]
    if not recipes:
        st.info("No more recipes are available for this round.")
    elif any(recipe.get("cold_start") for recipe in recipes):
        st.info("These suggestions use the model's average user profile until your preferences are learned.")

    with st.expander("What do the scores mean?"):
        st.write(
            "Health score measures a recipe's nutrition for your goal, from 0 to 1. "
            "Chance you'll choose it is the model's estimated probability that you'll choose "
            "this recipe over your usual alternative. Expected nutrition combines that "
            "probability, personalized enrichment and the nutrition of your alternative. "
            "Expected nutrition uses the model's learned scale and can exceed 1."
        )

    for recipe in recipes:
        with st.container(border=True):
            st.subheader(recipe["title"])
            health, chance, expected = st.columns(3)
            health_score = recipe.get("health_score")
            p_choose = recipe.get("p_choose")
            health.metric("Health score", f"{health_score:.2f} / 1" if health_score is not None else "—")
            chance.metric("Chance you'll choose it", f"{p_choose:.0%}" if p_choose is not None else "—")
            expected.metric("Expected nutrition", f"{recipe['score']:.2f}")
            if st.button(
                "I'll eat this",
                key=f"choose_{recipe['recipe_id']}",
                disabled=round_state.get("choice_result") is not None,
            ):
                submit_choice(round_state, recipe["recipe_id"])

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
