"""Run from the repository root:  pytest src/data/test_restrictions.py"""
import pandas as pd
import pytest

from src.data.restrictions import allowed

RECIPES = pd.DataFrame({
    "recipe_id": ["veg_curry", "chicken", "pesto", "eggplant", "pancakes", "slow_stew"],
    "tags": [["vegetarian", "vegan"], [], ["vegetarian"], ["vegetarian", "vegan"], ["vegetarian"], ["vegetarian"]],
    "ingredients": [["chickpeas", "coconut milk"], ["chicken breast", "salt"], ["basil", "pine nuts", "parmesan cheese"],
                    ["eggplant", "nutmeg", "butternut squash"], ["flour", "eggs", "buttermilk"], ["beans", "mushrooms"]],
    "minutes": [30, 20, 10, 45, 0, 600],
})


def ids(mask):
    return list(RECIPES.loc[mask, "recipe_id"])


def test_filters():
    assert ids(allowed(RECIPES)) == list(RECIPES["recipe_id"])
    assert "chicken" not in ids(allowed(RECIPES, ["vegetarian"]))
    assert ids(allowed(RECIPES, ["nut_free"])) == ["veg_curry", "chicken", "eggplant", "pancakes", "slow_stew"]  # nutmeg, butternut are fine
    assert ids(allowed(RECIPES, ["egg_free"])) == ["veg_curry", "chicken", "pesto", "eggplant", "slow_stew"]     # eggplant is fine
    assert "pancakes" not in ids(allowed(RECIPES, ["dairy_free"]))                                              # buttermilk
    assert ids(allowed(RECIPES, max_minutes=30)) == ["veg_curry", "chicken", "pesto"]                           # 0 = unknown
    assert "slow_stew" not in ids(allowed(RECIPES, disliked=["Mushroom"]))
    with pytest.raises(ValueError):
        allowed(RECIPES, ["keto"])
