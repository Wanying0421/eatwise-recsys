from pathlib import Path
import base64
import re

from PIL import Image
import requests
import streamlit as st

ASSET = Path(__file__).parent / "assets" / "meal-gallery.png"


@st.cache_data(show_spinner=False)
def photo_asset(stamp):
    with Image.open(ASSET) as image:
        ratio = image.width / image.height
        kind = image.format
    mime = {"JPEG": "image/jpeg", "WEBP": "image/webp"}.get(kind, "image/png")
    encoded = base64.b64encode(ASSET.read_bytes()).decode("ascii")
    return encoded, ratio, mime


def install_food_visuals():
    encoded, ratio, mime = photo_asset(ASSET.stat().st_mtime_ns)
    st.markdown(f"""
<style>
.ew-meal-photo {{
    position:relative;aspect-ratio:16/9;max-height:220px;
    overflow:hidden;border-radius:15px;
    background:#DCEBDD;margin-bottom:17px;
}}
.ew-meal-tile {{
    position:absolute;left:0;right:0;top:50%;aspect-ratio:{ratio};
    transform:translateY(-50%);
    background-image:url("data:{mime};base64,{encoded}");
    background-size:300% 300%;background-repeat:no-repeat;
}}
[class*="st-key-meal_card_"] {{
    background:#FFFDFA;border-radius:20px;
    box-shadow:0 5px 18px #17302a08;
}}
.ew-illustration {{
    position:absolute;right:10px;bottom:10px;
    border-radius:20px;padding:4px 9px;
    background:#fffdf4ed;color:#526758;font-size:10px;
}}
.ew-photo-rank {{
    position:absolute;left:10px;top:10px;
    padding:5px 10px;border-radius:20px;
    background:#FBF7EF;color:#1F6F4A;
    font-size:12px;font-weight:700;
}}
.ew-hero-grid {{
    display:grid;grid-template-columns:1.15fr 1fr;
    align-items:center;gap:30px;padding:26px 32px;
}}
.ew-hero-grid::after {{display:none;}}
.ew-hero-grid h1 {{font-size:44px;}}
.ew-hero-food {{max-height:230px;margin:0;}}
@media (max-width:760px) {{
    .ew-hero-grid {{grid-template-columns:1fr;}}
    .ew-hero-food {{display:none;}}
}}
</style>
""", unsafe_allow_html=True)


def photo_index(title):
    # Choix visuel uniquement : aucune influence sur le modele.
    rules = [
        (r"\b(chocolate|brownie|brownies|cocoa)\b", 7),
        (r"\bguacamole\b", 4),
        (r"\b(meatball|meatballs)\b", 1),
        (r"\b(soup|chowder|broth)\b", 6),
        (r"\b(pasta|spaghetti|fettuccine|noodles|lasagna|macaroni)\b", 2),
        (r"\b(chicken|turkey)\b", 0),
        (r"\b(egg|eggs|omelet|omelette)\b", 5),
        (r"\b(salad|bowl|vegetarian)\b", 3),
    ]
    return next(
        (index for pattern, index in rules
         if re.search(pattern, title.casefold())),
        8,
    )


def show_photo(recipe_id, rank):
    """Display only the local photo registered for this exact recipe ID."""
    import base64
    import html
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parent / "assets" / "recipe-photos"
    manifest = folder / "photos.json"
    entries = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    entry = entries.get(str(recipe_id), {})
    filename = entry.get("file", "")
    image = folder / filename
    if filename and Path(filename).name == filename and image.is_file():
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        mime = entry["mime"]
        title = html.escape(entry.get("title", "Recipe photo"), quote=True)
        st.markdown(
            '<div style="position:relative;border-radius:16px;overflow:hidden;'
            'margin-bottom:16px;background:#DCEBDD">'
            f'<img src="data:{mime};base64,{data}" alt="{title}" '
            'style="display:block;width:100%;aspect-ratio:16/9;object-fit:cover"/>'
            '<span style="position:absolute;top:12px;left:12px;background:#FBF7EF;'
            'color:#17302A;padding:4px 12px;border-radius:999px;font-weight:700">'
            f'#{int(rank)}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Photo: Food.com")
    else:
        st.markdown(
            '<div style="aspect-ratio:16/9;border-radius:16px;background:#EAF1E7;'
            'display:flex;align-items:center;justify-content:center;color:#5B6B64;'
            'margin-bottom:16px;font-size:15px">Photo unavailable</div>',
            unsafe_allow_html=True,
        )


def enrich_recipes(recipes, api_url):
    cache = st.session_state.setdefault("recipe_metadata", {})
    missing = [
        recipe["recipe_id"] for recipe in recipes
        if recipe["recipe_id"] not in cache
    ]
    if missing:
        try:
            response = requests.get(
                f"{api_url}/recipe-details",
                params=[("recipe_ids", rid) for rid in missing],
                timeout=5,
            )
            response.raise_for_status()
            cache.update({
                recipe["recipe_id"]: recipe
                for recipe in response.json()["recipes"]
            })
        except (requests.RequestException, ValueError):
            st.warning(
                "Recipe details could not be loaded. "
                "Try getting recommendations again."
            )
    # Les scores du modele sont conserves lors de l'ajout des details.
    return [
        {**cache.get(recipe["recipe_id"], {}), **recipe}
        for recipe in recipes
    ]


def saved_book(user_id):
    return (
        st.session_state
        .setdefault("saved_by_user", {})
        .setdefault(user_id, {})
    )


def display_title(title):
    title = str(title or "Recipe").strip()
    return title[:1].upper() + title[1:]


def render_recipe_card(recipe, round_state, submit_choice, user_id):
    rid = recipe["recipe_id"]
    rank = next(
        (
            index for index, row in enumerate(
                round_state["result"]["recommendations"], 1
            )
            if row["recipe_id"] == rid
        ),
        1,
    )
    show_photo(recipe["recipe_id"], rank)
    st.subheader(display_title(recipe["title"]))

    minutes = recipe.get("minutes")
    st.caption(
        f"{int(minutes)} min"
        if minutes and minutes > 0
        else "Cooking time not specified"
    )

    health, chance, expected = st.columns(3)
    h = recipe.get("health_score")
    p = recipe.get("p_choose")
    health.metric("Health score", f"{h:.2f} / 1" if h is not None else "\u2014")
    chance.metric("Chance you'll choose it", f"{p:.0%}" if p is not None else "\u2014")
    expected.metric("Expected nutrition", f"{recipe['score']:.2f}")

    with st.expander("Ingredients & nutrition"):
        ingredients = recipe.get("ingredients") or []
        if ingredients:
            st.markdown("\n".join("- " + str(item) for item in ingredients))
        else:
            st.caption("Ingredients not provided.")

        calories, protein = st.columns(2)
        kcal = recipe.get("calories")
        grams = recipe.get("protein")
        calories.metric(
            "Calories",
            f"{kcal:.0f} kcal" if kcal is not None else "\u2014",
        )
        protein.metric(
            "Protein",
            f"{grams:.1f} g" if grams is not None else "\u2014",
        )

    choose_col, save_col = st.columns([2, 1])
    with choose_col:
        if st.button(
            "I'll eat this",
            key=f"choose_{rid}",
            type="primary",
            use_container_width=True,
            disabled=round_state.get("choice_result") is not None,
        ):
            submit_choice(round_state, rid)

    with save_col:
        book = saved_book(user_id)
        if st.button(
            "Unsave" if rid in book else "Save recipe",
            key=f"save_{user_id}_{rid}",
            use_container_width=True,
        ):
            if rid in book:
                del book[rid]
            else:
                book[rid] = dict(recipe)
            st.rerun()


def render_saved_recipes(user_id):
    with st.sidebar:
        st.header("Your recipe book")
        st.caption("Saved for this browser session, separately for each profile.")
        book = saved_book(user_id)
        if not book:
            st.info("Use 'Save recipe' on a card to keep it here.")

        for rid, recipe in list(book.items()):
            with st.container(border=True):
                st.write(display_title(recipe["title"]))
                minutes = recipe.get("minutes")
                if minutes and minutes > 0:
                    st.caption(f"{int(minutes)} min")
                if st.button(
                    "Remove",
                    key=f"remove_saved_{user_id}_{rid}",
                ):
                    del book[rid]
                    st.rerun()
