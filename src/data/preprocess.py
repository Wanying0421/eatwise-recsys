"""Build the EatWise datasets from the raw Food.com files.

Usage (from the repository root):

    python -m src.data.preprocess
    python -m src.data.preprocess --catalog-size 0 --max-reviews 200000   # quick dev run

Inputs  (data/raw/), either Kaggle Food.com dataset:
  * shuyangli94/food-com-recipes-and-user-interactions: RAW_recipes.csv, RAW_interactions.csv
  * irkaal/foodcom-recipes-and-reviews:                 recipes.csv|parquet, reviews.csv|parquet
Outputs (data/processed/): recipes.parquet, ratings.parquet, ratings.csv,
                           nutrition_bounds.json, cheat_meals.json, data_report.json

Design decisions (see src/data/README.md):
  * IDs are strings: "r_<RecipeId>" and "u_<AuthorId>". The mock API already
    uses this style, and mixing integer IDs with the string "outside_option"
    breaks parquet files and set lookups downstream.
  * One rating per (user, recipe): the EARLIEST one is kept.
  * recipes.parquet is the PLATFORM CATALOG: the `--catalog-size` most-rated
    valid recipes. Ratings of valid recipes outside the catalog are kept and
    flagged `in_catalog=False`; simulate_clicks.py turns them into
    "outside_option" rounds. The share of such rounds is written to the report:
    check it before training.
  * Column names of the Kaggle files are written from memory: the loader checks
    them and lists what is missing instead of failing silently.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .nutrition import (GOALS, NUTRIENTS, PLAUSIBLE_RANGES, available_score_nutrients,
                        cheat_meal_table, fit_bounds, nutrition_score)

RECIPE_REQUIRED = {
    "RecipeId": "recipe_id", "Name": "title",
    "Calories": "calories", "FatContent": "fat", "SaturatedFatContent": "saturated_fat",
    "CholesterolContent": "cholesterol", "SodiumContent": "sodium",
    "CarbohydrateContent": "carbohydrates", "FiberContent": "fiber",
    "SugarContent": "sugar", "ProteinContent": "protein",
}
RECIPE_OPTIONAL = {"RecipeCategory": "category", "RecipeIngredientParts": "ingredients", "RecipeServings": "servings"}
REVIEW_REQUIRED = {"AuthorId": "user_id", "RecipeId": "recipe_id", "Rating": "rating", "DateSubmitted": "timestamp"}

KEEP_RATING = "first"  # earliest rating per (user, recipe)
SPLIT_FRACTIONS = (0.70, 0.85)  # validation starts at 70% of ratings (by time), test at 85%

# RAW_recipes.csv stores nutrition as a list:
#   [calories (kcal), total fat, sugar, sodium, protein, saturated fat, carbohydrates]
# all but calories in % daily value (PDV). These reference daily values convert PDV
# back to grams / mg (older FDA values, as used by Food.com; approximate).
RAW_NUTRITION_ORDER = ["calories", "fat", "sugar", "sodium", "protein", "saturated_fat", "carbohydrates"]
DAILY_VALUES = {"fat": 65.0, "sugar": 50.0, "sodium": 2400.0, "protein": 50.0, "saturated_fat": 20.0, "carbohydrates": 300.0}


# --------------------------------------------------------------------------- loading
def _find_file(raw_dir: Path, stem: str) -> Path:
    for suffix in (".parquet", ".csv"):
        path = raw_dir / f"{stem}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Put {stem}.csv or {stem}.parquet in {raw_dir} (download from Kaggle: irkaal/foodcom-recipes-and-reviews).")


def _available_columns(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema_arrow.names)
    return list(pd.read_csv(path, nrows=0).columns)


def _read_table(path: Path, required: dict, optional: dict, max_rows: int | None = None) -> pd.DataFrame:
    available = _available_columns(path)
    missing = [c for c in required if c not in available]
    if missing:
        raise ValueError(f"{path.name}: missing expected columns {missing}. Found: {available}")
    columns = list(required) + [c for c in optional if c in available]
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=columns)
        if max_rows:
            df = df.head(max_rows)
    else:
        df = pd.read_csv(path, usecols=columns, nrows=max_rows)
    return df.rename(columns={**required, **optional})


def _parse_number_list(value) -> list[float]:
    if not isinstance(value, str):
        return []
    try:
        return [float(x) for x in value.strip("[] ").split(",")]
    except ValueError:
        return []


def read_raw_interactions_format(raw_dir: Path, max_reviews: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load RAW_recipes.csv / RAW_interactions.csv into the renamed columns build_dataset() expects.

    No fiber, cholesterol, category or servings in this dataset: they are left empty (NaN).
    Kept for the user's filters: ingredients and tags (lists) and minutes.
    A rating of 0 means "review without a star rating"; clean_reviews() drops it.
    """
    rec = pd.read_csv(raw_dir / "RAW_recipes.csv", usecols=["id", "name", "nutrition", "ingredients", "tags", "minutes"])
    rec = rec.rename(columns={"id": "recipe_id", "name": "title"})
    parsed = rec.pop("nutrition").map(_parse_number_list)
    ok = parsed.map(len) == len(RAW_NUTRITION_ORDER)
    values = pd.DataFrame([v if good else [np.nan] * len(RAW_NUTRITION_ORDER) for v, good in zip(parsed, ok)],
                          columns=RAW_NUTRITION_ORDER, index=rec.index)
    for col, dv in DAILY_VALUES.items():
        values[col] = values[col] * dv / 100.0
    rec = pd.concat([rec, values], axis=1)
    for col in NUTRIENTS:
        if col not in rec:
            rec[col] = np.nan
    rec["category"] = None
    rec["servings"] = np.nan
    rec["ingredients"] = rec["ingredients"].map(lambda v: ast.literal_eval(v) if isinstance(v, str) else [])
    rec["tags"] = rec["tags"].map(lambda v: ast.literal_eval(v) if isinstance(v, str) else [])
    # minutes: total cooking time. 0 means unknown; a few values are absurd (up to 2e9): see restrictions.allowed()

    rev = pd.read_csv(raw_dir / "RAW_interactions.csv", usecols=["user_id", "recipe_id", "date", "rating"], nrows=max_reviews)
    rev = rev.rename(columns={"date": "timestamp"})
    return rec, rev


def load_raw(raw_dir: Path, max_reviews: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick the loader that matches the files present in data/raw/."""
    if (raw_dir / "RAW_recipes.csv").exists() and (raw_dir / "RAW_interactions.csv").exists():
        return read_raw_interactions_format(raw_dir, max_reviews)
    recipes_raw = _read_table(_find_file(raw_dir, "recipes"), RECIPE_REQUIRED, RECIPE_OPTIONAL)
    reviews_raw = _read_table(_find_file(raw_dir, "reviews"), REVIEW_REQUIRED, {}, max_rows=max_reviews)
    return recipes_raw, reviews_raw


# --------------------------------------------------------------------------- cleaning
def _parse_ingredients(value) -> list[str]:
    """RecipeIngredientParts is an R-style string 'c("a", "b")' in the CSV, a list in parquet."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    found = re.findall(r'"([^"]*)"', value)
    return found or [value.strip()]


def clean_recipes(raw: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = raw.copy()
    report["recipes_raw"] = len(df)
    df = df.dropna(subset=["recipe_id", "title"]).drop_duplicates("recipe_id")
    report["recipes_after_dedupe"] = len(df)

    for col in NUTRIENTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    missing = df[available_score_nutrients(df)].isna().any(axis=1)
    report["recipes_dropped_missing_nutrition"] = int(missing.sum())
    df = df[~missing]

    bad = pd.Series(False, index=df.index)
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        bad |= df[col].notna() & ((df[col] < lo) | (df[col] > hi))
    report["recipes_dropped_implausible_nutrition"] = int(bad.sum())
    df = df[~bad].copy()

    df["recipe_id"] = "r_" + df["recipe_id"].astype("int64").astype(str)
    if "ingredients" in df:
        df["ingredients"] = df["ingredients"].map(_parse_ingredients)
    report["recipes_valid"] = len(df)
    return df.reset_index(drop=True)


def clean_reviews(raw: pd.DataFrame, valid_recipe_ids: set[str], min_ratings: int, report: dict) -> pd.DataFrame:
    df = raw.copy()
    report["ratings_raw"] = len(df)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_convert(None)
    df = df.dropna(subset=["user_id", "recipe_id", "rating", "timestamp"])
    report["ratings_dropped_missing_fields"] = report["ratings_raw"] - len(df)
    out_of_range = ~df["rating"].between(1, 5)
    report["ratings_dropped_no_star_rating"] = int(out_of_range.sum())  # 0 = review text without stars
    df = df[~out_of_range]
    report["ratings_after_basic_cleaning"] = len(df)

    df["user_id"] = "u_" + df["user_id"].astype("int64").astype(str)
    df["recipe_id"] = "r_" + df["recipe_id"].astype("int64").astype(str)
    df["rating"] = df["rating"].astype(int)

    df = df[df["recipe_id"].isin(valid_recipe_ids)]
    report["ratings_dropped_on_invalid_recipes"] = report["ratings_after_basic_cleaning"] - len(df)
    report["ratings_on_valid_recipes"] = len(df)

    df = df.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "recipe_id"], keep=KEEP_RATING)
    report["ratings_dropped_duplicates"] = report["ratings_on_valid_recipes"] - len(df)
    report["ratings_after_dedupe"] = len(df)

    counts = df.groupby("user_id").size()
    df = df[df["user_id"].isin(counts[counts >= min_ratings].index)]
    report["users_total_before_filter"] = int(len(counts))
    report["users_kept"] = int(df["user_id"].nunique())
    report["ratings_kept"] = len(df)
    report["ratings_dropped_users_below_min"] = report["ratings_after_dedupe"] - len(df)
    if len(df):
        report["time_range"] = [str(df["timestamp"].min().date()), str(df["timestamp"].max().date())]
    return df.sort_values(["timestamp", "user_id"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- catalog
def mark_onboarding_pool(catalog: pd.DataFrame, pool_size: int = 60, candidates: int = 300, seed: int = 0) -> pd.DataFrame:
    """Flag a pool of popular recipes, spread evenly over low/medium/high enrichment."""
    out = catalog.copy()
    out["in_onboarding_pool"] = False
    top = out.nlargest(candidates, "n_ratings")
    if len(top) <= pool_size:
        chosen = list(top.index)
    else:
        tiers = pd.qcut(top["enrichment"].rank(method="first"), 3, labels=False)
        per_tier = pool_size // 3
        chosen = []
        for tier in range(3):
            members = top[tiers == tier]
            chosen += list(members.sample(min(per_tier, len(members)), random_state=seed).index)
    out.loc[chosen, "in_onboarding_pool"] = True
    return out


def build_dataset(recipes_raw: pd.DataFrame, reviews_raw: pd.DataFrame, min_ratings: int = 25,
                  catalog_size: int = 20000, pool_size: int = 60, seed: int = 0) -> tuple[dict, dict]:
    """Pure in-memory pipeline. Returns (tables, report). `catalog_size` 0 keeps every valid recipe."""
    report: dict = {"params": {"min_ratings": min_ratings, "catalog_size": catalog_size, "pool_size": pool_size, "keep_rating": KEEP_RATING, "seed": seed}}
    recipes = clean_recipes(recipes_raw, report)
    ratings = clean_reviews(reviews_raw, set(recipes["recipe_id"]), min_ratings, report)

    bounds = fit_bounds(recipes)
    # Agreed temporal split 70 / 15 / 15 (README > Evaluation). Ratings are sorted by time.
    # Popularity, and so the catalog and onboarding pool, use training ratings only: the catalog is frozen for val/test.
    if ratings.empty:
        raise ValueError("No ratings left after cleaning: lower --min-ratings or check data/raw/.")
    val_start, test_start = (ratings["timestamp"].iloc[int(len(ratings) * f)] for f in SPLIT_FRACTIONS)
    ratings["split"] = np.select([ratings["timestamp"] < val_start, ratings["timestamp"] < test_start], ["train", "val"], "test")
    n_ratings = ratings.loc[ratings["split"] == "train", "recipe_id"].value_counts()
    recipes["n_ratings"] = recipes["recipe_id"].map(n_ratings).fillna(0).astype(int)

    if catalog_size and catalog_size < len(recipes):
        catalog = recipes.sort_values(["n_ratings", "recipe_id"], ascending=[False, True]).head(catalog_size).copy()
    else:
        catalog = recipes.copy()
    catalog = catalog.sort_values("recipe_id").reset_index(drop=True)

    catalog["enrichment"] = nutrition_score(catalog, "balanced", bounds)
    for goal in GOALS:  # enrichment_<goal> for every goal; "enrichment" (= balanced) kept for older callers
        catalog[f"enrichment_{goal}"] = nutrition_score(catalog, goal, bounds)
    catalog = mark_onboarding_pool(catalog, pool_size=pool_size, seed=seed)

    ratings["in_catalog"] = ratings["recipe_id"].isin(set(catalog["recipe_id"]))

    report["score_nutrients"] = list(bounds)
    report["split_start"] = {"val": str(val_start), "test": str(test_start)}
    report["split_ratings"] = {k: int(v) for k, v in ratings["split"].value_counts().items()}
    report["catalog_recipes"] = len(catalog)
    report["outside_option_share"] = round(float((~ratings["in_catalog"]).mean()), 4) if len(ratings) else None
    report["share_ratings_4_or_5"] = round(float((ratings["rating"] >= 4).mean()), 4) if len(ratings) else None
    report["enrichment_quantiles"] = {str(q): round(float(catalog["enrichment"].quantile(q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    report["onboarding_pool_size"] = int(catalog["in_onboarding_pool"].sum())

    tables = {"recipes": catalog, "ratings": ratings, "bounds": bounds, "cheat_meals": cheat_meal_table(bounds)}
    return tables, report


# --------------------------------------------------------------------------- entry point
def run(raw_dir: Path, out_dir: Path, min_ratings: int = 25, catalog_size: int = 20000,
        pool_size: int = 60, max_reviews: int | None = None, seed: int = 0) -> dict:
    recipes_raw, reviews_raw = load_raw(raw_dir, max_reviews)
    tables, report = build_dataset(recipes_raw, reviews_raw, min_ratings, catalog_size, pool_size, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    tables["recipes"].to_parquet(out_dir / "recipes.parquet", index=False)
    tables["ratings"].to_parquet(out_dir / "ratings.parquet", index=False)
    # The evaluation package reads this CSV: exactly these four columns.
    tables["ratings"][["user_id", "recipe_id", "rating", "timestamp"]].to_csv(out_dir / "ratings.csv", index=False)
    (out_dir / "nutrition_bounds.json").write_text(json.dumps(tables["bounds"], indent=2))
    (out_dir / "cheat_meals.json").write_text(json.dumps(tables["cheat_meals"], indent=2))
    (out_dir / "data_report.json").write_text(json.dumps(report, indent=2, default=int))
    return report


def summary(r: dict) -> str:
    """Human-readable report: counts, time range, and every dropped row with its reason."""
    n = r["params"]["min_ratings"]
    lines = [
        "", "=== EatWise data summary ===",
        f"Users:    {r['users_kept']:,} (>= {n} ratings, out of {r['users_total_before_filter']:,})",
        f"Recipes:  {r['recipes_valid']:,} valid, {r['catalog_recipes']:,} in the platform catalog",
        f"Ratings:  {r['ratings_kept']:,}",
        f"Time:     {' -> '.join(r.get('time_range', ['n/a', 'n/a']))}",
        f"Split:    val from {r['split_start']['val'][:10]}, test from {r['split_start']['test'][:10]} "
        f"({', '.join(f'{k} {v:,}' for k, v in r['split_ratings'].items())}); catalog = training popularity",
        "Dropped recipes:",
        f"  duplicate / missing id or title:   {r['recipes_raw'] - r['recipes_after_dedupe']:,}",
        f"  missing nutrition:                 {r['recipes_dropped_missing_nutrition']:,}",
        f"  extreme nutrition values:          {r['recipes_dropped_implausible_nutrition']:,}",
        "Dropped ratings:",
        f"  missing user / recipe / date:      {r['ratings_dropped_missing_fields']:,}",
        f"  no star rating (outside 1-5):      {r['ratings_dropped_no_star_rating']:,}",
        f"  on dropped recipes:                {r['ratings_dropped_on_invalid_recipes']:,}",
        f"  duplicate (user, recipe):          {r['ratings_dropped_duplicates']:,}",
        f"  users with < {n} ratings:           {r['ratings_dropped_users_below_min']:,}",
        f"Score nutrients used: {', '.join(r['score_nutrients'])}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--min-ratings", type=int, default=25, help="keep users with at least this many ratings")
    parser.add_argument("--catalog-size", type=int, default=20000, help="platform catalog size; 0 keeps every valid recipe")
    parser.add_argument("--pool-size", type=int, default=60, help="size of the onboarding recipe pool")
    parser.add_argument("--max-reviews", type=int, default=None, help="read only the first N reviews (dev runs)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = run(args.raw, args.out, args.min_ratings, args.catalog_size, args.pool_size, args.max_reviews, args.seed)
    print(json.dumps(report, indent=2, default=int))
    print(summary(report))
    print(f"\nWrote files to {args.out}/. Check 'outside_option_share' before training.")


if __name__ == "__main__":
    main()
