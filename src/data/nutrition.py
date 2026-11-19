"""Nutrition scoring, shared by the data pipeline, the model and the app.

The enrichment score of a recipe is a number in [0, 1]: points for fiber and
protein, penalties for calories, saturated fat, sugar and sodium. The weights
depend on the diet goal. All weights below are PLACEHOLDERS chosen for
readability, not clinical advice: tune them as a team and document the final
values in the report.

Units (per serving): calories in kcal, sodium and cholesterol in mg, every
other nutrient in grams.

Known limitation: values are per serving, so a large portion looks less
healthy than a small one. Food.com has no portion-size normalisation.
"""
from __future__ import annotations

import pandas as pd

NUTRIENTS = [
    "calories", "fat", "saturated_fat", "cholesterol", "sodium",
    "carbohydrates", "fiber", "sugar", "protein",
]

# Nutrients that enter the score. Recipes missing any of these are dropped.
SCORE_NUTRIENTS = ["calories", "saturated_fat", "sugar", "sodium", "fiber", "protein"]

# Plausible per-serving ranges. A recipe with a value outside is treated as a
# data-entry error and dropped (and counted in data_report.json).
PLAUSIBLE_RANGES = {
    "calories": (10, 3500),
    "fat": (0, 250),
    "saturated_fat": (0, 100),
    "cholesterol": (0, 1500),
    "sodium": (0, 8000),
    "carbohydrates": (0, 500),
    "fiber": (0, 100),
    "sugar": (0, 300),
    "protein": (0, 250),
}

# Positive weight = rewarded, negative weight = penalised.
GOAL_WEIGHTS = {
    "balanced":    {"fiber": 1.0, "protein": 1.0, "calories": -1.0, "saturated_fat": -1.0, "sugar": -1.0, "sodium": -1.0},
    "weight_loss": {"fiber": 1.0, "protein": 1.0, "calories": -2.0, "saturated_fat": -1.0, "sugar": -1.5, "sodium": -0.5},
    "muscle_gain": {"fiber": 0.5, "protein": 2.0, "calories": -0.25, "saturated_fat": -1.0, "sugar": -0.5, "sodium": -0.5},
    "low_sodium":  {"fiber": 1.0, "protein": 0.5, "calories": -0.5, "saturated_fat": -1.0, "sugar": -0.5, "sodium": -3.0},
}
GOALS = tuple(GOAL_WEIGHTS)

# Approximate nutrition of typical cheat meals (one typical serving). These are
# ROUGH ESTIMATES: replace them with figures from USDA FoodData Central and note
# the source in the report. "Skipping the meal" has no meaningful nutrition
# profile, so it is intentionally not a preset.
CHEAT_MEAL_PRESETS = {
    "pizza": {"label": "Takeaway pizza (2 slices)", "calories": 570, "fat": 22, "saturated_fat": 9, "cholesterol": 45, "sodium": 1200, "carbohydrates": 70, "fiber": 4, "sugar": 8, "protein": 24},
    "burger_fries": {"label": "Burger and fries", "calories": 950, "fat": 45, "saturated_fat": 14, "cholesterol": 80, "sodium": 1400, "carbohydrates": 105, "fiber": 6, "sugar": 10, "protein": 32},
    "fried_chicken": {"label": "Fried chicken meal", "calories": 750, "fat": 40, "saturated_fat": 10, "cholesterol": 130, "sodium": 1500, "carbohydrates": 50, "fiber": 3, "sugar": 3, "protein": 40},
    "instant_noodles": {"label": "Instant noodles", "calories": 380, "fat": 14, "saturated_fat": 7, "cholesterol": 0, "sodium": 1700, "carbohydrates": 54, "fiber": 2, "sugar": 2, "protein": 8},
    "chocolate_bar": {"label": "Chocolate bar", "calories": 240, "fat": 14, "saturated_fat": 8, "cholesterol": 8, "sodium": 40, "carbohydrates": 26, "fiber": 2, "sugar": 24, "protein": 3},
    "ice_cream": {"label": "Ice cream (2 scoops)", "calories": 290, "fat": 15, "saturated_fat": 9, "cholesterol": 60, "sodium": 80, "carbohydrates": 34, "fiber": 1, "sugar": 30, "protein": 5},
    "pastry": {"label": "Pastry or croissant", "calories": 300, "fat": 16, "saturated_fat": 9, "cholesterol": 40, "sodium": 300, "carbohydrates": 34, "fiber": 2, "sugar": 10, "protein": 6},
}


def fit_bounds(df: pd.DataFrame, low_q: float = 0.01, high_q: float = 0.99) -> dict[str, list[float]]:
    """Per-nutrient [low, high] used to scale values to [0, 1].

    Percentile clipping stops a few extreme recipes from squashing everyone
    else's scores into a narrow band. Fit once on the cleaned recipes, save with
    the data (nutrition_bounds.json) and reuse at serving time.
    """
    return {n: [float(df[n].quantile(low_q)), float(df[n].quantile(high_q))]
            for n in SCORE_NUTRIENTS if n in df and df[n].notna().any()}


def available_score_nutrients(df: pd.DataFrame) -> list[str]:
    """Score nutrients the dataset actually has (RAW_recipes.csv has no fiber, for example)."""
    return [n for n in SCORE_NUTRIENTS if n in df and df[n].notna().any()]


def nutrition_score(df: pd.DataFrame, goal: str = "balanced", bounds: dict | None = None) -> pd.Series:
    """Enrichment score in [0, 1] for each row of `df` (needs the SCORE_NUTRIENTS columns)."""
    if goal not in GOAL_WEIGHTS:
        raise ValueError(f"Unknown goal {goal!r}. Choose one of {GOALS}.")
    bounds = bounds or fit_bounds(df)
    # Nutrients missing from the bounds (absent from the dataset) are left out of the score.
    weights = {n: w for n, w in GOAL_WEIGHTS[goal].items() if n in bounds}
    raw = pd.Series(0.0, index=df.index)
    for nutrient, weight in weights.items():
        lo, hi = bounds[nutrient]
        span = hi - lo
        if span <= 0:
            continue  # constant nutrient: carries no information
        raw += weight * ((df[nutrient].astype(float) - lo) / span).clip(0, 1)
    best = sum(w for w in weights.values() if w > 0)
    worst = -sum(w for w in weights.values() if w < 0)
    return ((raw + worst) / (best + worst)).clip(0, 1)


def cheat_meal_table(bounds: dict, goal: str = "balanced") -> list[dict]:
    """Cheat-meal presets with their enrichment, used as E[u(o)] by the model."""
    frame = pd.DataFrame({k: {n: v[n] for n in NUTRIENTS} for k, v in CHEAT_MEAL_PRESETS.items()}).T
    scores = nutrition_score(frame, goal, bounds)
    return [
        {"key": k, "label": CHEAT_MEAL_PRESETS[k]["label"], "enrichment": round(float(scores[k]), 4),
         "nutrients": {n: CHEAT_MEAL_PRESETS[k][n] for n in NUTRIENTS}}
        for k in CHEAT_MEAL_PRESETS
    ]
