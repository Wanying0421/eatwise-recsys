"""Presentation only: local assets, small CSS animations and escaped recipe labels."""
import base64
from html import escape, unescape
from math import isfinite
from pathlib import Path
import re
import unicodedata

import streamlit as st


HERE = Path(__file__).resolve().parent
LEAF = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 19C3 9 11 4 20 4c0 10-5 17-15 15Zm0 0L16 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>'


def title_text(value):
    title = unescape(str(value or "Recipe")).strip()
    return title[:1].upper() + title[1:]


@st.cache_data(show_spinner=False)
def _image(path, stamp):
    target = Path(path)
    mime = "image/svg+xml" if target.suffix == ".svg" else "image/png"
    return "data:" + mime + ";base64," + base64.b64encode(target.read_bytes()).decode()


def image_uri(path):
    path = Path(path)
    return _image(str(path), path.stat().st_mtime_ns) if path.is_file() else ""


def install_visuals():
    css = (HERE / "style.css").read_text(encoding="utf-8")
    st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)


def render_header():
    with st.container(key="ew_navigation"):
        brand, menu = st.columns([1, 1.9], gap="large")
        with brand:
            logo = image_uri(HERE.parents[1] / "docs/branding/logo.svg")
            mark = f'<img src="{logo}" alt="EatWise" />' if logo else '<strong>Eat<span>Wise</span></strong>'
            st.markdown('<div class="ew-brand" id="ew-top">' + mark + '</div>', unsafe_allow_html=True)
        with menu:
            page = st.radio("Navigation", ["Home", "Recipes", "Saved recipes"],
                            horizontal=True, key="ew_navigation_page", label_visibility="collapsed",
                            on_change=_leave_detail)
    return page


def _leave_detail():
    st.session_state.pop("ew_open_recipe_id", None)


def open_recipe(recipe_id):
    st.session_state["ew_open_recipe_id"] = recipe_id
    st.session_state["ew_navigation_page"] = "Recipes"


def render_hero():
    photo = image_uri(HERE / "assets/gourmand-hero.png")
    image = f'<img class="ew-hero-image" src="{photo}" alt="Meal inspiration: a colourful home-cooked chicken and grain bowl" />' if photo else ""
    st.markdown(
        '<section class="ew-gourmand-hero"><div class="ew-hero-copy">'
        '<p class="ew-eyebrow">GOOD FOOD. YOUR WAY.</p>'
        '<h1>Eat well.<br>Love every <em>bite.</em></h1>'
        '<p class="ew-hero-description">Recipes picked for your goals, your tastes, '
        'and what you’ll actually cook.</p>'
        '<a class="ew-hero-cta" href="#ew-your-table">Find my next meal</a>'
        '<p class="ew-hero-small">Your goals. Your favourites. Your kind of dinner.</p></div>'
        '<div class="ew-hero-art">' + image + '<span class="ew-inspiration">Meal inspiration</span>'
        '<div class="ew-floating-note">' + LEAF + '<span>Good for you.<br><b>Made for real life.</b></span></div>'
        '</div></section>', unsafe_allow_html=True,
    )


def section(title, subtitle="", eyebrow="", anchor=None):
    identifier = f' id="{escape(anchor, quote=True)}"' if anchor else ""
    st.markdown(
        f'<header class="ew-section"{identifier}>'
        + (f'<p class="ew-eyebrow">{escape(eyebrow)}</p>' if eyebrow else "")
        + f'<h2>{escape(title)}</h2><p>{escape(subtitle)}</p></header>',
        unsafe_allow_html=True,
    )


def unit_number(value):
    try:
        number = float(value)
        return number if isfinite(number) and 0 <= number <= 1 else None
    except (TypeError, ValueError):
        return None


def score_html(recipe):
    health, probability = unit_number(recipe.get("health_score")), unit_number(recipe.get("p_choose"))
    meters = []
    for label, value, display in (
        ("Health score", health, f"{health:.2f}<small> / 1</small>" if health is not None else "—"),
        ("Chance you'll choose it", probability, f"{probability:.0%}" if probability is not None else "—"),
    ):
        if value is None and label.startswith("Chance"):
            continue
        width = (value or 0) * 100
        meters.append(
            f'<div class="ew-score"><span>{escape(label)}</span><strong>{display}</strong>'
            f'<div class="ew-score-track" role="img" aria-label="{escape(label)}: '
            + (f'{value:.2f}' if value is not None else 'not provided') + '">'
            f'<i style="width:{width:.3f}%"></i></div></div>'
        )
    return '<div class="ew-scores">' + "".join(meters) + '</div>'


def render_scores(recipe):
    st.markdown(score_html(recipe), unsafe_allow_html=True)


def recipe_source_url(recipe):
    rid = str(recipe.get("recipe_id", ""))
    if not re.fullmatch(r"r_[0-9]+", rid):
        return None
    words = unicodedata.normalize("NFKD", title_text(recipe.get("title"))).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", words.lower()).strip("-") or "recipe"
    return f"https://www.food.com/recipe/{slug}-{int(rid[2:])}"


def render_how():
    st.markdown('<section class="ew-how"><p class="ew-eyebrow">A LITTLE SCIENCE. A LOT OF TASTE.</p>'
        '<h2>Better meals start with you.</h2><div class="ew-how-grid">'
        '<article>' + LEAF + '<h3>Tell us your taste</h3><p>Your goals, your preferences and ten quick recipe ratings.</p></article>'
        '<article>' + LEAF + '<h3>Find your kind of healthy</h3><p>Nutrition and taste come together in your recommendations.</p></article>'
        '<article>' + LEAF + '<h3>Make it a real meal</h3><p>Choose a dish, keep your favourites, and tell us what you ate.</p></article>'
        '</div></section>', unsafe_allow_html=True)


def render_footer():
    st.markdown('<footer class="ew-footer"><b>EatWise</b><span>Healthy meals you’ll actually want to eat.</span>'
                '<a href="#ew-top">Back to top</a></footer>', unsafe_allow_html=True)
