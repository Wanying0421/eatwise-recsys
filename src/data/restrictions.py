"""User restrictions as recipe filters, shared by predict(), the API and the app.

    from src.data.restrictions import allowed
    ok = allowed(recipes_df, restrictions=["vegetarian", "nut_free"], max_minutes=30, disliked=["mushroom"])
    candidates = recipes_df.loc[ok, "recipe_id"]

recipes_df needs the columns `tags`, `ingredients` (lists) and `minutes` (recipes.parquet has them).
Diet restrictions use Food.com tags (set by the recipe author). Allergens and disliked ingredients
use whole-word matches in the ingredient list. Both err on the side of excluding: "peanut butter"
counts as dairy, "coconut milk" counts as dairy. That is the safe direction for an allergy.
"""
from __future__ import annotations

import re

import pandas as pd

TAG_RESTRICTIONS = {"vegetarian": "vegetarian", "vegan": "vegan", "gluten_free": "gluten-free"}
ALLERGEN_WORDS = {
    "nut_free": ["almond", "walnut", "pecan", "cashew", "hazelnut", "pistachio", "peanut", "macadamia", "pine nut", "nuts", "praline", "marzipan"],
    "dairy_free": ["milk", "buttermilk", "butter", "half-and-half", "creme fraiche", "cheese", "cream", "yogurt", "yoghurt", "ghee", "whey", "parmesan", "mozzarella", "cheddar", "ricotta", "custard"],
    "egg_free": ["egg", "eggs", "mayonnaise", "meringue"],
    "shellfish_free": ["shrimp", "prawn", "prawns", "crab", "lobster", "clam", "clams", "mussel", "mussels", "oyster", "oysters", "scallop", "scallops", "crawfish"],
}
RESTRICTIONS = tuple(TAG_RESTRICTIONS) + tuple(ALLERGEN_WORDS)


def _contains_any(ingredients: pd.Series, words) -> pd.Series:
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w.lower()) for w in words) + r")s?\b")
    return ingredients.map(lambda items: any(pattern.search(str(i).lower()) for i in items))


def allowed(recipes: pd.DataFrame, restrictions=(), max_minutes: int | None = None, disliked=()) -> pd.Series:
    """Boolean mask: True where the recipe respects every restriction of the user."""
    unknown = set(restrictions) - set(RESTRICTIONS)
    if unknown:
        raise ValueError(f"Unknown restrictions {sorted(unknown)}. Choose from {RESTRICTIONS}.")
    ok = pd.Series(True, index=recipes.index)
    for r in restrictions:
        if r in TAG_RESTRICTIONS:
            ok &= recipes["tags"].map(lambda tags, t=TAG_RESTRICTIONS[r]: t in tags)
        else:
            ok &= ~_contains_any(recipes["ingredients"], ALLERGEN_WORDS[r])
    if max_minutes is not None:
        ok &= recipes["minutes"].between(1, max_minutes)  # 0 = unknown time: excluded
    words = [w.strip() for w in disliked if w and w.strip()]
    if words:
        ok &= ~_contains_any(recipes["ingredients"], words)
    return ok
