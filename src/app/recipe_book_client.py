"""The recipe book is stored by the API. Session state is only a display cache."""
import os

import requests
import streamlit as st


def api_url():
    return os.getenv("EATWISE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def read_book(user_id, refresh=False):
    books = st.session_state.setdefault("ew_persistent_books", {})
    cache_key = (api_url(), user_id)
    if refresh or cache_key not in books:
        response = requests.get(api_url() + "/saved-recipes", params={"user_id": user_id}, timeout=10)
        response.raise_for_status()
        books[cache_key] = {r["recipe_id"]: r for r in response.json()["recipes"]}
    return books[cache_key]


def save(user_id, recipe_id):
    response = requests.put(api_url() + "/saved-recipes/" + recipe_id,
                            params={"user_id": user_id}, timeout=10)
    response.raise_for_status()
    if not response.json().get("stored"):
        raise ValueError("The bookmark was not confirmed.")
    st.session_state.get("ew_persistent_books", {}).pop((api_url(), user_id), None)


def remove(user_id, recipe_id):
    response = requests.delete(api_url() + "/saved-recipes/" + recipe_id,
                              params={"user_id": user_id}, timeout=10)
    response.raise_for_status()
    if not response.json().get("stored"):
        raise ValueError("The removal was not confirmed.")
    st.session_state.get("ew_persistent_books", {}).pop((api_url(), user_id), None)


def migrate_session_book(user_id):
    """Keep bookmarks made in the previous interface when its browser session is alive."""
    migrated = st.session_state.setdefault("ew_migrated_bookmarks", set())
    for name in list(st.session_state):
        value = st.session_state[name]
        old = value.get(user_id) if isinstance(value, dict) else None
        if not isinstance(old, dict):
            continue
        for rid, recipe in list(old.items()):
            if not isinstance(recipe, dict) or recipe.get("recipe_id") != rid:
                continue
            key = (api_url(), user_id, rid)
            if key not in migrated:
                save(user_id, rid)
                migrated.add(key)


def migrate_all_session_books():
    """Migrate legacy books before a later Streamlit restart can discard their session."""
    user_ids = set()
    for name in list(st.session_state):
        value = st.session_state[name]
        if not isinstance(value, dict):
            continue
        for uid, book in value.items():
            if isinstance(uid, str) and isinstance(book, dict) and any(
                isinstance(recipe, dict) and recipe.get("recipe_id") == rid
                for rid, recipe in book.items()
            ):
                user_ids.add(uid)
    for uid in user_ids:
        migrate_session_book(uid)
