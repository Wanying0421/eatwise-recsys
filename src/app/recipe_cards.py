"""Recipe cards, a searchable catalogue and a durable recipe book."""
from html import escape
from math import isfinite

import requests
import streamlit as st

from src.app.auto_recipe_photos import photo_html
from src.app.gourmand_visual import (open_recipe, recipe_source_url, render_scores,
                                     section, title_text)
from src.app import recipe_book_client as bookmarks


def install_food_visuals():
    """Compatibility entry point; all visual rules now live in style.css."""


def enrich_recipes(recipes, api_url):
    cache = st.session_state.setdefault("recipe_metadata", {})
    missing = [r["recipe_id"] for r in recipes if r["recipe_id"] not in cache]
    for start in range(0, len(missing), 50):
        try:
            response = requests.get(api_url + "/recipe-details",
                params=[("recipe_ids", rid) for rid in missing[start:start + 50]], timeout=10)
            response.raise_for_status()
            cache.update({r["recipe_id"]: r for r in response.json()["recipes"]})
        except (requests.RequestException, ValueError, KeyError):
            st.warning("Some recipe details could not be loaded. Please try again.")
            break
    return [{**cache.get(r["recipe_id"], {}), **r} for r in recipes]


def _book(user_id, refresh=False):
    if not user_id:
        return None
    try:
        bookmarks.migrate_session_book(user_id)
        return bookmarks.read_book(user_id, refresh=refresh)
    except (requests.RequestException, ValueError, KeyError):
        st.warning("Your recipe book could not be loaded. Check the API and try again.")
        return None


def _save_button(recipe, user_id, scope="card", book=None):
    rid = recipe["recipe_id"]
    if book is None:
        book = _book(user_id)
    saved = book is not None and rid in book
    label = "Remove" if saved and scope == "book" else "Saved recipe" if saved else "Save recipe"
    if st.button(label, key=f"save_{scope}_{user_id}_{rid}", use_container_width=True,
                 disabled=book is None, help="Remove from your recipe book" if saved else "Keep in Saved recipes"):
        try:
            if saved:
                bookmarks.remove(user_id, rid)
            else:
                bookmarks.save(user_id, rid)
            st.rerun()
        except (requests.RequestException, ValueError):
            st.error("This change could not be saved. Please try again.")


def _nutrition(recipe):
    fields = [("calories", "Energy", "kcal"), ("protein", "Protein", "g"),
              ("fat", "Fat", "g"), ("carbohydrates", "Carbohydrates", "g"),
              ("sugar", "Sugar", "g"), ("sodium", "Sodium", "mg")]
    items = []
    for key, label, unit in fields:
        try:
            value = float(recipe[key])
        except (KeyError, TypeError, ValueError):
            continue
        if isfinite(value):
            items.append(f"{label}: **{value:g} {unit}**")
    if items:
        st.markdown("  \n".join(items))
        st.caption("Values supplied by the recipe catalogue.")
    else:
        st.caption("Nutritional values were not provided for this recipe.")


def _ingredients(recipe):
    ingredients = recipe.get("ingredients") or []
    st.markdown("\n".join("- " + str(item) for item in ingredients) or "Ingredients not provided.")


def _photo(recipe_id, title):
    st.markdown('<div class="ew-photo-frame">' + photo_html(recipe_id, title) + '</div>', unsafe_allow_html=True)


def render_recipe_card(recipe, round_state, submit_choice, user_id, usual=None):
    rid = recipe["recipe_id"]
    title = title_text(recipe.get("title"))
    _photo(rid, title)
    st.markdown('<h3 class="ew-card-title">' + escape(title) + '</h3>', unsafe_allow_html=True)
    minutes = recipe.get("minutes")
    if minutes and minutes > 0:
        st.markdown(f'<span class="ew-time">{int(minutes)} min</span>', unsafe_allow_html=True)
    render_scores(recipe)
    with st.expander("Ingredients & nutrition"):
        _ingredients(recipe)
        _nutrition(recipe)
        score = recipe.get("score")
        if score is not None:
            st.caption(f"Expected nutrition: {score:.2f}. Model scale; this value can exceed 1.")
    choose, save = st.columns([1.7, 1])
    with choose:
        if st.button("I'll eat this", type="primary", key=f"choose_{rid}", use_container_width=True,
                     disabled=round_state.get("choice_result") is not None):
            submit_choice(round_state, rid)
    with save:
        _save_button(recipe, user_id)
    st.button("View full recipe", key=f"open_{rid}", on_click=open_recipe, args=(rid,),
              use_container_width=True)


def _library_tile(recipe, user_id, scope, book):
    rid = recipe["recipe_id"]
    title = title_text(recipe.get("title"))
    with st.container(border=True, key=f"library_card_{scope}_{rid}"):
        _photo(rid, title)
        st.markdown('<h3 class="ew-card-title">' + escape(title) + '</h3>', unsafe_allow_html=True)
        minutes = recipe.get("minutes")
        if minutes and minutes > 0:
            st.caption(f"{int(minutes)} min")
        view, save = st.columns([1.25, 1])
        with view:
            st.button("View recipe", key=f"view_{scope}_{rid}", on_click=open_recipe, args=(rid,),
                      type="primary", use_container_width=True)
        with save:
            _save_button(recipe, user_id, scope=scope, book=book)


def render_catalog(api_url, user_id):
    rid = st.session_state.get("ew_open_recipe_id")
    if rid:
        render_detail(api_url, user_id, rid)
        return
    section("Something delicious is waiting.", "Explore recipes, discover ingredients and find your next favourite.", "THE RECIPE COLLECTION")
    with st.form("ew_catalog_search"):
        text, time = st.columns([2.5, 1])
        with text:
            search = st.text_input("Find a recipe", placeholder="Chicken, potatoes, spinach…", max_chars=100, key="ew_catalog_query")
        with time:
            minutes = st.selectbox("Ready in", [None, 15, 30, 45, 60],
                format_func=lambda value: "Any cooking time" if value is None else f"Up to {value} min",
                key="ew_catalog_minutes")
        profile_filters = st.checkbox("Use my profile's preferences", value=True, key="ew_catalog_profile")
        if st.form_submit_button("Explore recipes", type="primary"):
            st.session_state["ew_catalog_page"] = 1
    signature = (search, minutes, profile_filters, user_id)
    if st.session_state.get("ew_catalog_signature") != signature:
        st.session_state["ew_catalog_signature"] = signature
        st.session_state["ew_catalog_page"] = 1
    page = st.session_state.setdefault("ew_catalog_page", 1)
    params = {"q": search, "page": page, "page_size": 12,
              "profile_filters": profile_filters}
    if user_id:
        params["user_id"] = user_id
    if minutes is not None:
        params["max_minutes"] = minutes
    try:
        response = requests.get(api_url + "/catalog", params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        st.error("The recipe collection could not be loaded. Check the API and try again.")
        return
    st.caption(f"{data['total']:,} recipes found" + (" · Profile preferences applied" if data.get("profile_filters_applied") else ""))
    recipes = data["recipes"]
    if not recipes:
        st.info("No recipes match this search. Try another dish or a different cooking time.")
    book = _book(user_id)
    for start in range(0, len(recipes), 3):
        columns = st.columns(3, gap="medium")
        for offset, recipe in enumerate(recipes[start:start + 3]):
            with columns[offset]:
                _library_tile(recipe, user_id, "catalog", book)
    total_pages = max(1, (data["total"] + 11) // 12)
    previous, caption, following = st.columns([1, 2, 1])
    with previous:
        if st.button("Previous page", disabled=page <= 1):
            st.session_state["ew_catalog_page"] = page - 1
            st.rerun()
    with caption:
        st.caption(f"Page {page} of {total_pages}")
    with following:
        if st.button("Next page", disabled=page >= total_pages):
            st.session_state["ew_catalog_page"] = page + 1
            st.rerun()


def render_saved_recipes(user_id):
    section("Your little book of favourites.", "A good meal is worth coming back to.", "SAVED RECIPES")
    if not user_id:
        st.info("Choose a profile to open its recipe book.")
        return
    book = _book(user_id, refresh=True)
    if book is None:
        return
    st.caption("Saved for this profile. Your favourites remain available after restarting EatWise.")
    if not book:
        st.markdown('<div class="ew-book-empty"><h3>Your next favourite belongs here.</h3>'
                    '<p>Choose “Save recipe” on any recipe card, then find it here whenever you like.</p></div>',
                    unsafe_allow_html=True)
        return
    recipes = list(book.values())
    st.caption(f"{len(recipes)} saved recipe" + ("s" if len(recipes) != 1 else ""))
    for start in range(0, len(recipes), 3):
        columns = st.columns(3, gap="medium")
        for offset, recipe in enumerate(recipes[start:start + 3]):
            with columns[offset]:
                _library_tile(recipe, user_id, "book", book)


def render_detail(api_url, user_id, rid):
    if st.button("Back to recipes", key="ew_back_to_catalog"):
        st.session_state.pop("ew_open_recipe_id", None)
        st.rerun()
    try:
        response = requests.get(api_url + "/catalog/recipes/" + rid,
                                params={"user_id": user_id} if user_id else {}, timeout=10)
        response.raise_for_status()
        recipe = response.json()["recipe"]
    except (requests.RequestException, ValueError, KeyError):
        st.error("This recipe could not be loaded. Please try again.")
        return
    photo, text = st.columns([1.25, 1], gap="large")
    with photo:
        _photo(rid, title_text(recipe.get("title")))
    with text:
        section(title_text(recipe.get("title")), eyebrow="A LITTLE INSPIRATION FOR YOUR TABLE")
        minutes = recipe.get("minutes")
        if minutes and minutes > 0:
            st.caption(f"Cooking time · {int(minutes)} min")
        render_scores(recipe)
        _save_button(recipe, user_id, scope="detail")
        source = recipe_source_url(recipe)
        if source:
            st.link_button("Read preparation steps on Food.com", source, use_container_width=True)
        st.caption("Preparation steps are on the original Food.com recipe. The catalogue supplies the ingredients and nutrition below.")
    ingredients, nutrition = st.tabs(["Ingredients", "Nutrition"])
    with ingredients:
        _ingredients(recipe)
    with nutrition:
        _nutrition(recipe)
