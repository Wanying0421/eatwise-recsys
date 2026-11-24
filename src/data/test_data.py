"""Tests for the data pipeline (src/data/nutrition.py and src/data/preprocess.py).

Run from the repository root:  pytest src/data/test_data.py
No raw data needed: the tests build a small fake Food.com dataset.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import nutrition as nut
from src.data import preprocess as pp


def fake_raw(n_users=80, n_recipes=300, seed=0):
    """Fake recipes/reviews in the *renamed* format that build_dataset() expects."""
    rng = np.random.default_rng(seed)
    recipes = pd.DataFrame({
        "recipe_id": np.arange(1, n_recipes + 1),
        "title": [f"Recipe {i}" for i in range(1, n_recipes + 1)],
        "category": "Dessert",
        "ingredients": ['c("flour", "eggs")'] * n_recipes,
        "servings": 4,
        "calories": rng.uniform(100, 900, n_recipes),
        "fat": rng.uniform(1, 50, n_recipes),
        "saturated_fat": rng.uniform(0, 20, n_recipes),
        "cholesterol": rng.uniform(0, 200, n_recipes),
        "sodium": rng.uniform(50, 1500, n_recipes),
        "carbohydrates": rng.uniform(5, 100, n_recipes),
        "fiber": rng.uniform(0, 15, n_recipes),
        "sugar": rng.uniform(0, 50, n_recipes),
        "protein": rng.uniform(1, 50, n_recipes),
    })
    recipes.loc[0, "calories"] = np.nan        # missing nutrition -> dropped
    recipes.loc[1, "calories"] = 99999         # implausible -> dropped
    recipes = pd.concat([recipes, recipes.iloc[[5]]], ignore_index=True)  # duplicate id -> deduplicated

    rows = []
    popularity = rng.dirichlet(np.linspace(2, 0.2, n_recipes))
    for user in range(1, n_users + 1):
        n = int(rng.integers(5, 70))           # some users below 25 ratings
        chosen = rng.choice(np.arange(1, n_recipes + 1), size=n, replace=False, p=popularity)
        for rid in chosen:
            rows.append((1000 + user, rid, int(rng.integers(0, 6)), pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(rng.integers(0, 1500)))))
    reviews = pd.DataFrame(rows, columns=["user_id", "recipe_id", "rating", "timestamp"])
    return recipes, reviews


# ------------------------------------------------------------------ nutrition
def _recipe(**kw):
    base = {"calories": 400, "saturated_fat": 5, "sugar": 10, "sodium": 500, "fiber": 5, "protein": 20}
    base.update(kw)
    return base


def test_scores_stay_in_unit_range_and_rank_healthy_above_junk():
    recipes, _ = fake_raw()
    bounds = nut.fit_bounds(recipes.dropna(subset=nut.SCORE_NUTRIENTS))
    frame = pd.DataFrame([_recipe(calories=250, saturated_fat=1, sugar=3, sodium=150, fiber=12, protein=35),
                          _recipe(calories=850, saturated_fat=18, sugar=45, sodium=1400, fiber=0.5, protein=3)])
    for goal in nut.GOALS:
        scores = nut.nutrition_score(frame, goal, bounds)
        assert scores.between(0, 1).all()
        assert scores.iloc[0] > scores.iloc[1], goal


def test_goal_profiles_react_to_their_nutrient():
    recipes, _ = fake_raw()
    bounds = nut.fit_bounds(recipes.dropna(subset=nut.SCORE_NUTRIENTS))
    salty = pd.DataFrame([_recipe(sodium=400), _recipe(sodium=1400)])
    drop = lambda goal: (lambda s: s.iloc[0] - s.iloc[1])(nut.nutrition_score(salty, goal, bounds))
    assert drop("low_sodium") > drop("balanced") > 0
    protein = pd.DataFrame([_recipe(protein=45), _recipe(protein=5)])
    gain = lambda goal: (lambda s: s.iloc[0] - s.iloc[1])(nut.nutrition_score(protein, goal, bounds))
    assert gain("muscle_gain") > gain("balanced") > 0


def test_unknown_goal_is_rejected():
    try:
        nut.nutrition_score(pd.DataFrame([_recipe()]), "keto")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_cheat_meal_table():
    recipes, _ = fake_raw()
    table = nut.cheat_meal_table(nut.fit_bounds(recipes.dropna(subset=nut.SCORE_NUTRIENTS)))
    assert {t["key"] for t in table} == set(nut.CHEAT_MEAL_PRESETS)
    assert all(0 <= t["enrichment"] <= 1 for t in table)


# ------------------------------------------------------------------ preprocess
def test_parse_ingredients():
    assert pp._parse_ingredients('c("flour", "eggs")') == ["flour", "eggs"]
    assert pp._parse_ingredients(["a", "b"]) == ["a", "b"]
    assert pp._parse_ingredients(np.array(["a", "b"])) == ["a", "b"]
    assert pp._parse_ingredients(np.nan) == []


def test_clean_recipes_counts_every_drop():
    recipes, _ = fake_raw()
    report = {}
    clean = pp.clean_recipes(recipes, report)
    assert report["recipes_dropped_missing_nutrition"] == 1
    assert report["recipes_dropped_implausible_nutrition"] == 1
    assert report["recipes_raw"] == len(recipes) and len(clean) == report["recipes_valid"] == 300 - 2
    assert clean["recipe_id"].str.startswith("r_").all() and clean["recipe_id"].is_unique


def test_build_dataset_contract():
    recipes, reviews = fake_raw()
    tables, report = pp.build_dataset(recipes, reviews, min_ratings=25, catalog_size=100, pool_size=30)
    cat, rat = tables["recipes"], tables["ratings"]

    assert len(cat) == 100 and cat["recipe_id"].is_unique
    assert cat["enrichment"].between(0, 1).all()
    assert {"enrichment_weight_loss", "enrichment_muscle_gain", "enrichment_low_sodium"} <= set(cat.columns)

    assert rat["user_id"].str.startswith("u_").all() and rat["recipe_id"].str.startswith("r_").all()
    assert rat["rating"].between(1, 5).all()
    assert rat.groupby("user_id").size().min() >= 25
    assert not rat.duplicated(["user_id", "recipe_id"]).any()
    assert rat["timestamp"].is_monotonic_increasing
    assert (rat["in_catalog"] == rat["recipe_id"].isin(set(cat["recipe_id"]))).all()
    assert report["outside_option_share"] == round(float((~rat["in_catalog"]).mean()), 4)
    assert 0 < report["outside_option_share"] < 1

    pool = cat[cat["in_onboarding_pool"]]
    assert len(pool) == 30
    assert report["users_kept"] < report["users_total_before_filter"]


def test_earliest_rating_is_kept():
    recipes, reviews = fake_raw()
    uid, rid = int(reviews.iloc[0]["user_id"]), int(reviews.iloc[0]["recipe_id"])
    extra = pd.DataFrame([(uid, rid, 1, pd.Timestamp("2030-01-01")), (uid, rid, 5, pd.Timestamp("2000-01-01"))],
                         columns=reviews.columns)
    tables, _ = pp.build_dataset(recipes, pd.concat([reviews, extra]), min_ratings=1, catalog_size=0)
    ratings = tables["ratings"]
    row = ratings[(ratings["user_id"] == f"u_{uid}") & (ratings["recipe_id"] == f"r_{rid}")]
    assert len(row) == 1 and row.iloc[0]["rating"] == 5


def test_catalog_size_zero_keeps_all_valid_recipes():
    recipes, reviews = fake_raw()
    tables, report = pp.build_dataset(recipes, reviews, min_ratings=25, catalog_size=0)
    assert len(tables["recipes"]) == report["recipes_valid"]
    assert report["outside_option_share"] == 0


def test_loader_reports_missing_columns_and_reads_kaggle_names():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reviews.csv"
        pd.DataFrame({"AuthorId": [1], "RecipeId": [2], "Rating": [5], "Review": ["x"]}).to_csv(path, index=False)
        try:
            pp._read_table(path, pp.REVIEW_REQUIRED, {})
        except ValueError as error:
            assert "DateSubmitted" in str(error)
        else:
            raise AssertionError("expected ValueError")

        ok = Path(tmp) / "ok.csv"
        pd.DataFrame({"AuthorId": [1], "RecipeId": [2], "Rating": [5], "DateSubmitted": ["2020-01-01T10:00:00Z"], "Review": ["x"]}).to_csv(ok, index=False)
        df = pp._read_table(ok, pp.REVIEW_REQUIRED, {})
        assert list(df.columns) == ["user_id", "recipe_id", "rating", "timestamp"]


def test_run_end_to_end_writes_all_files():
    """Needs pyarrow (parquet). Writes Kaggle-style CSVs, runs the pipeline, checks the outputs."""
    recipes, reviews = fake_raw()
    kaggle_recipes = recipes.rename(columns={v: k for k, v in {**pp.RECIPE_REQUIRED, **pp.RECIPE_OPTIONAL}.items()})
    kaggle_reviews = reviews.rename(columns={v: k for k, v in pp.REVIEW_REQUIRED.items()})
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "processed"
        raw.mkdir()
        kaggle_recipes.to_csv(raw / "recipes.csv", index=False)
        kaggle_reviews.to_csv(raw / "reviews.csv", index=False)
        pp.run(raw, out, min_ratings=25, catalog_size=100, pool_size=30)
        for name in ["recipes.parquet", "ratings.parquet", "ratings.csv", "nutrition_bounds.json", "cheat_meals.json", "data_report.json"]:
            assert (out / name).exists(), name
        csv = pd.read_csv(out / "ratings.csv")
        assert list(csv.columns) == ["user_id", "recipe_id", "rating", "timestamp"]
        assert "outside_option_share" in json.loads((out / "data_report.json").read_text())


def test_raw_interactions_format_is_loaded_and_converted():
    """RAW_recipes.csv / RAW_interactions.csv (shuyangli94 Kaggle dataset): PDV -> grams, no fiber."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        pd.DataFrame({"name": ["a", "b"], "id": [1, 2], "nutrition": ["[400.0, 10.0, 20.0, 25.0, 40.0, 15.0, 5.0]", "bad"],
                      "ingredients": ["['salt', \"mccormick's seasoning\"]", "[]"],
                      "tags": ["['vegan', 'easy']", "[]"], "minutes": [25, 0]}).to_csv(raw / "RAW_recipes.csv", index=False)
        pd.DataFrame({"user_id": [7, 7], "recipe_id": [1, 2], "date": ["2010-01-01", "2011-01-01"], "rating": [5, 0],
                      "review": ["x", "y"]}).to_csv(raw / "RAW_interactions.csv", index=False)
        rec, rev = pp.load_raw(raw)
        first = rec.iloc[0]
        assert first["calories"] == 400 and first["sodium"] == 600 and first["protein"] == 20
        assert first["tags"] == ["vegan", "easy"] and first["minutes"] == 25
        assert first["ingredients"] == ["salt", "mccormick's seasoning"] and np.isnan(rec.iloc[1]["calories"])
        report = {}
        clean = pp.clean_recipes(rec, report)
        assert len(clean) == 1 and report["recipes_dropped_missing_nutrition"] == 1
        ratings = pp.clean_reviews(rev, set(clean["recipe_id"]), 1, report)
        assert report["ratings_dropped_no_star_rating"] == 1 and len(ratings) == 1
        assert "fiber" not in nut.fit_bounds(clean)
        assert nut.nutrition_score(clean, "balanced").between(0, 1).all()


def test_catalog_uses_training_popularity_only():
    """A recipe that is only popular in the val/test period must not enter the frozen catalog."""
    recipes, reviews = fake_raw()
    late = reviews["timestamp"].max() + pd.Timedelta(days=1)
    users = reviews["user_id"].unique()
    recipes = pd.concat([recipes, recipes.iloc[[10]].assign(recipe_id=999)], ignore_index=True)
    extra = pd.DataFrame({"user_id": users, "recipe_id": 999, "rating": 5, "timestamp": late})  # rated in the test period only
    tables, report = pp.build_dataset(recipes, pd.concat([reviews, extra]), min_ratings=25, catalog_size=50)
    rat, cat = tables["ratings"], tables["recipes"]
    assert (rat.loc[rat["recipe_id"] == "r_999", "split"] == "test").all()
    assert "r_999" not in set(cat["recipe_id"])
    train_counts = rat[rat["split"] == "train"].groupby("recipe_id").size()
    assert (cat.set_index("recipe_id")["n_ratings"] == train_counts.reindex(cat["recipe_id"]).fillna(0)).all()
    assert set(rat["split"]) == {"train", "val", "test"}
    assert rat.groupby("split")["timestamp"].agg(["min", "max"]).loc["train", "max"] < rat.loc[rat["split"] == "val", "timestamp"].min()
