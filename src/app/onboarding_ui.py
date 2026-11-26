"""Profile creation and profile switching for the existing EatWise interface."""
import re

import requests
import streamlit as st


GOALS = {
    "balanced": "Balanced diet",
    "weight_loss": "Weight loss",
    "muscle_gain": "Muscle gain",
    "low_sodium": "Low sodium",
}
RESTRICTION_LABELS = {
    "vegetarian": "Vegetarian",
    "vegan": "Vegan",
    "gluten_free": "Gluten-free",
    "nut_free": "No nuts or peanuts",
    "dairy_free": "Dairy-free",
    "egg_free": "Egg-free",
    "shellfish_free": "Shellfish-free",
}


def _request_error(prefix, error):
    response = getattr(error, "response", None)
    detail = "Please check that the API is running and try again."
    if response is not None:
        try:
            detail = str(response.json().get("detail", detail))
        except (ValueError, AttributeError):
            pass
    elif isinstance(error, ValueError):
        detail = str(error)
    st.error(f"{prefix} {detail}")


def _options(api_url):
    cached = st.session_state.get("ew_onboarding_options")
    if cached and cached["api_url"] == api_url:
        return cached["data"]
    response = requests.get(f"{api_url}/onboarding-options", timeout=10)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("The profile setup response is incomplete.")
    recipes = data.get("recipes", [])[:10]
    meals = data.get("cheat_meals", [])
    if len(recipes) != 10 or len({r["recipe_id"] for r in recipes}) != 10 or not meals:
        raise ValueError("Profile setup needs ten recipes and the meal alternatives.")
    data = {**data, "recipes": recipes}
    st.session_state["ew_onboarding_options"] = {"api_url": api_url, "data": data}
    return data


def _preserve_form_drafts():
    """Keep draft keys during reruns which temporarily hide the form.

    Streamlit 1.51 can still serialize the previous form's widgets on the
    following interaction. Keeping their values avoids stale-key lookups;
    generation-specific keys still give each new profile a fresh form.
    """
    prefixes = ("ew_name_", "ew_goal_", "ew_restrictions_", "ew_meal_",
                "ew_minutes_", "ew_disliked_", "ew_rating_")
    for key in list(st.session_state):
        if isinstance(key, str) and key.startswith(prefixes):
            st.session_state[key] = st.session_state[key]


def render_onboarding(api_url):
    """Return a created/selected user ID; the caller selects it before its widget."""
    _preserve_form_drafts()
    api_url = api_url.rstrip("/")
    profiles = st.session_state.setdefault("ew_demo_profiles", [])
    if profiles:
        st.caption("Your profiles - saved in this browser session")
        for start in range(0, len(profiles), 3):
            columns = st.columns(3)
            for offset, profile in enumerate(profiles[start:start + 3]):
                with columns[offset]:
                    active = profile["user_id"] == st.session_state.get("eatwise_user_id")
                    if st.button(
                        profile["label"],
                        key=f"ew_profile_{profile['user_id']}",
                        type="primary" if active else "secondary",
                    ):
                        st.session_state["ew_onboarding_open"] = False
                        return profile["user_id"]

    if st.button("Create my profile", key="ew_open_profile"):
        st.session_state["ew_onboarding_open"] = True
        st.session_state["ew_onboarding_generation"] = (
            st.session_state.get("ew_onboarding_generation", 0) + 1
        )
        st.session_state.pop("ew_onboarding_options", None)

    if not st.session_state.get("ew_onboarding_open"):
        return None

    with st.container(border=True):
        st.subheader("Tell us what works for you")
        st.caption("Set your preferences, then rate ten recipes from 1 (dislike) to 5 (love).")
        if st.button("Close profile setup", key="ew_close_profile"):
            st.session_state["ew_onboarding_open"] = False
            st.rerun()

        try:
            options = _options(api_url)
        except (requests.RequestException, ValueError, KeyError) as error:
            _request_error("Could not load profile setup.", error)
            if st.button("Retry profile setup", key="ew_retry_options"):
                st.session_state.pop("ew_onboarding_options", None)
                st.rerun()
            return None

        generation = st.session_state["ew_onboarding_generation"]
        recipes = options["recipes"]
        meals = {m["key"]: m.get("label", m["key"]) for m in options["cheat_meals"]}
        with st.form("ew_profile_form", clear_on_submit=False):
            name = st.text_input(
                "Profile name (optional)", max_chars=40, key=f"ew_name_{generation}"
            )
            left, right = st.columns(2)
            with left:
                goal = st.selectbox(
                    "Your nutrition goal", list(GOALS), format_func=GOALS.get,
                    key=f"ew_goal_{generation}",
                )
                restrictions = st.multiselect(
                    "Dietary preferences and restrictions", options.get("restrictions", []),
                    format_func=lambda value: RESTRICTION_LABELS.get(value, value),
                    key=f"ew_restrictions_{generation}",
                )
            with right:
                cheat_meal = st.selectbox(
                    "Your usual alternative", list(meals), format_func=meals.get,
                    key=f"ew_meal_{generation}",
                )
                max_minutes = st.selectbox(
                    "Maximum cooking time", [None, 15, 20, 30, 45, 60, 90, 120],
                    format_func=lambda value: "No limit" if value is None else f"{value} min",
                    key=f"ew_minutes_{generation}",
                )
            disliked = st.text_input(
                "Ingredients you dislike", placeholder="mushroom, olive",
                key=f"ew_disliked_{generation}",
            )
            st.subheader("Ten quick ratings")
            st.caption("Choose every rating yourself. There are no pre-filled ratings.")
            ratings = []
            for rank, recipe in enumerate(recipes, 1):
                title = str(recipe.get("title") or recipe["recipe_id"]).strip()
                title = title[:1].upper() + title[1:]
                with st.container(border=True):
                    text, score = st.columns([3, 1])
                    with text:
                        st.write(f"{rank}. {title}")
                        minutes = recipe.get("minutes")
                        if minutes and minutes > 0:
                            st.caption(f"{minutes} min")
                        with st.expander("Ingredients"):
                            ingredients = recipe.get("ingredients") or []
                            st.write(", ".join(str(item) for item in ingredients) or "Not provided.")
                    with score:
                        rating = st.selectbox(
                            "Your rating", [None, 1, 2, 3, 4, 5],
                            format_func=lambda value: "Choose" if value is None else f"{value} / 5",
                            key=f"ew_rating_{generation}_{recipe['recipe_id']}",
                        )
                    ratings.append({"recipe_id": recipe["recipe_id"], "rating": rating})
            submitted = st.form_submit_button("Save my profile", type="primary")

        if not submitted:
            return None
        if any(item["rating"] is None for item in ratings):
            st.error("Please choose a rating for each of the ten recipes.")
            return None

        payload = {
            "diet_goal": goal,
            "cheat_meal_type": cheat_meal,
            "restrictions": restrictions,
            "max_minutes": max_minutes,
            "disliked_ingredients": list(dict.fromkeys(
                word.strip().lower() for word in re.split(r"[,;\n]+", disliked) if word.strip()
            )),
            "initial_ratings": ratings,
        }
        try:
            with st.spinner("Saving your profile..."):
                response = requests.post(f"{api_url}/onboard", json=payload, timeout=15)
                response.raise_for_status()
                result = response.json()
            user_id = result.get("user_id")
            if not result.get("stored") or not isinstance(user_id, str) or not user_id:
                raise ValueError("The profile was not confirmed as saved.")
        except (requests.RequestException, ValueError, AttributeError) as error:
            _request_error("Could not save your profile.", error)
            return None

        label = name.strip() or f"{GOALS[goal]} {len(profiles) + 1}"
        profiles.append({"user_id": user_id, "label": label})
        st.session_state["ew_onboarding_open"] = False
        st.session_state["ew_profile_notice"] = f"Profile saved: {label}."
        return user_id
