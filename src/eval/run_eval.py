"""Evaluation harness for EatWise (Week 3).

Run from the repository root:

    python -m src.eval.run_eval                                    # fake data, baselines
    python -m src.eval.run_eval --ratings data/processed/ratings.csv --recipes data/processed/recipes.parquet
    python -m src.eval.run_eval ... --predictions preds.json       # add a model's rankings
    python -m src.eval.run_eval ... --predictions full=full.json --predictions no_temptation=abl1.json

Inputs
  ratings.csv      : user_id, recipe_id, rating, timestamp
  recipes.parquet  : the platform catalog (recipe_id column). The candidates of
                     EVERY method are the catalog recipes, and a test rating only
                     counts as relevant if its recipe is in the catalog: a recipe
                     outside the catalog can never be recommended by anyone.
  split.json       : shared temporal split (src/eval/split.py). Created on the
                     first run if missing, then reused by everyone.
  predictions JSON : {"user_id": ["recipe_id", ...]}, ranked best first, at least
                     20 recipes per user, already excluding recipes the user rated
                     in training.

Protocol
  * Users evaluated = users with at least one training rating AND at least one
    relevant (rating >= 4, in-catalog) test rating. Same users for every method.
  * Recipes a user rated in training are removed from that user's candidates.
  * Metrics: NDCG@10, Recall@20, catalog coverage@10, personalization@10
    (1 - mean pairwise Jaccard overlap of top-10 lists).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import coverage_at_k, evaluate_rankings, personalization_at_k
from src.eval.split import DEFAULT_SPLIT_PATH, compute_split, load_split, save_split, split_frames, split_from_report

LIKED_RATING = 4  # relevant = test-period rating >= 4
TOP_N = 20        # length of each recommendation list


def make_fake_data(n_users=50, n_recipes=200, n_ratings=3000, seed=42):
    """Fake ratings table so the harness can run before real data exists."""
    rng = np.random.default_rng(seed)
    recipe_ids = np.array([f"r_{i}" for i in range(n_recipes)])
    popularity = 1.0 / np.arange(1, n_recipes + 1)  # a few popular recipes
    popularity /= popularity.sum()
    rating_bias = np.linspace(1.0, -1.0, n_recipes)  # popular ones rated higher

    users = rng.integers(0, n_users, n_ratings)
    recipe_idx = rng.choice(n_recipes, size=n_ratings, p=popularity)
    ratings = np.clip(np.round(3.5 + rating_bias[recipe_idx] * 0.8
                               + rng.normal(0, 1, n_ratings)), 1, 5).astype(int)
    start = pd.Timestamp("2018-01-01")
    timestamps = start + pd.to_timedelta(rng.integers(0, 365 * 24 * 3600, n_ratings), unit="s")

    df = pd.DataFrame({
        "user_id": [f"u_{u}" for u in users],
        "recipe_id": recipe_ids[recipe_idx],
        "rating": ratings,
        "timestamp": timestamps,
    })
    return df.drop_duplicates(["user_id", "recipe_id"]).reset_index(drop=True)


def load_catalog(path: str | None, df: pd.DataFrame) -> np.ndarray:
    """Catalog recipe ids. Without a recipes file (fake data) every rated recipe is in the catalog."""
    if not path:
        return np.sort(df["recipe_id"].unique())
    p = Path(path)
    recipes = pd.read_parquet(p, columns=["recipe_id"]) if p.suffix == ".parquet" else pd.read_csv(p, usecols=["recipe_id"])
    return np.sort(recipes["recipe_id"].astype(str).unique())


def relevant_items(test_df, catalog_set):
    """{user_id: set of catalog recipes rated >= 4 in the test period}."""
    liked = test_df[(test_df["rating"] >= LIKED_RATING) & test_df["recipe_id"].isin(catalog_set)]
    return liked.groupby("user_id")["recipe_id"].apply(set).to_dict()


def seen_items(train_df):
    """{user_id: recipes the user already rated in the training period}."""
    return train_df.groupby("user_id")["recipe_id"].apply(set).to_dict()


def random_baseline(users, catalog, seen, top_n=TOP_N, seed=0):
    rng = np.random.default_rng(seed)
    recs = {}
    for user in users:
        already = seen.get(user, set())
        pool = rng.choice(catalog, size=min(len(catalog), top_n + len(already) + 5), replace=False)
        recs[user] = [r for r in pool if r not in already][:top_n]
    return recs


def popular_baseline(users, train_df, catalog_set, seen, top_n=TOP_N):
    counts = train_df[train_df["recipe_id"].isin(catalog_set)]["recipe_id"].value_counts()
    ranking = counts.index.tolist()  # most rated in TRAINING first, catalog only
    recs = {}
    for user in users:
        already = seen.get(user, set())
        recs[user] = [r for r in ranking if r not in already][:top_n]
    return recs


def score(name, recs, relevant, users, catalog_size):
    recs = {u: recs.get(u, []) for u in users}
    res = evaluate_rankings(recs, {u: relevant[u] for u in users})
    res["coverage"] = coverage_at_k(recs, catalog_size, 10)
    res["personalization"] = personalization_at_k(recs, 10)
    return res


def check_predictions(name, recs, users, seen, catalog_set):
    """Warn about the mistakes that silently inflate or deflate a model's metrics."""
    missing = sum(1 for u in users if u not in recs)
    short = sum(1 for u in users if len(recs.get(u, [])) < TOP_N)
    seen_hits = sum(1 for u in users for r in recs.get(u, [])[:TOP_N] if r in seen.get(u, set()))
    outside = sum(1 for u in users for r in recs.get(u, [])[:TOP_N] if r not in catalog_set)
    for count, msg in [(missing, "users without a list"), (short, f"users with fewer than {TOP_N} recipes"),
                       (seen_hits, "recommended recipes already rated in training"),
                       (outside, "recommended recipes outside the catalog")]:
        if count:
            print(f"  WARNING [{name}]: {count} {msg}")


def print_table(results):
    print(f"\n{'method':<16}{'NDCG@10':>10}{'Recall@20':>12}{'Cov@10':>9}{'Pers@10':>9}{'users':>8}")
    for name, res in results.items():
        print(f"{name:<16}{res['ndcg']:>10.4f}{res['recall']:>12.4f}"
              f"{res['coverage']:>9.4f}{res['personalization']:>9.4f}{res['n_users']:>8}")
    print()


def parse_predictions(values):
    out = {}
    for v in values or []:
        name, _, path = v.partition("=") if "=" in v else ("model", "", v)
        out[name] = path
    return out


def main():
    parser = argparse.ArgumentParser(description="EatWise evaluation harness")
    parser.add_argument("--ratings", help="CSV with user_id, recipe_id, rating, timestamp")
    parser.add_argument("--recipes", help="platform catalog: recipes.parquet or .csv with recipe_id")
    parser.add_argument("--split", default=str(DEFAULT_SPLIT_PATH), help="shared split file (created if missing)")
    parser.add_argument("--predictions", action="append", help="JSON {user_id: [recipe_id, ...]}; name=path to label it")
    parser.add_argument("--out", help="write the results table as JSON (for the report)")
    parser.add_argument("--dump-baselines", help="folder to save random/popular lists as JSON (for the qualitative check)")
    args = parser.parse_args()

    if args.ratings:
        df = pd.read_csv(args.ratings, parse_dates=["timestamp"], dtype={"user_id": str, "recipe_id": str})
        split_path = Path(args.split)
        if split_path.exists():
            cut = load_split(split_path)
            print(f"Using shared split {split_path}: {cut['train_end']} / {cut['val_end']}")
        else:
            cut = split_from_report() or compute_split(df)
            save_split(cut, split_path)
            print(f"Created shared split {split_path}: {cut['train_end']} / {cut['val_end']}")
    else:
        print("No --ratings given: using FAKE data (split not saved).")
        df = make_fake_data()
        cut = compute_split(df)

    train, val, test = split_frames(df, cut)
    print(f"Split: train={len(train):,}  val={len(val):,}  test={len(test):,}  "
          f"(last train day {train['timestamp'].max().date()}, first test day {test['timestamp'].min().date()})")

    catalog = load_catalog(args.recipes, df)
    catalog_set = set(catalog)
    relevant = relevant_items(test, catalog_set)
    seen = seen_items(train)
    users = sorted(u for u in relevant if u in seen)  # users present in training only
    print(f"Catalog: {len(catalog):,} recipes. Evaluated users: {len(users):,} "
          f"(test users with liked in-catalog recipes: {len(relevant):,}; dropped, not in train: {len(relevant) - len(users):,})")

    baselines = {
        "random": random_baseline(users, catalog, seen),
        "most_popular": popular_baseline(users, train, catalog_set, seen),
    }
    results = {name: score(name, recs, relevant, users, len(catalog)) for name, recs in baselines.items()}

    for name, path in parse_predictions(args.predictions).items():
        with open(path) as f:
            recs = json.load(f)
        check_predictions(name, recs, users, seen, catalog_set)
        results[name] = score(name, recs, relevant, users, len(catalog))
    print_table(results)

    if args.out:
        Path(args.out).write_text(json.dumps({"split": cut, "n_users": len(users), "results": results}, indent=2))
        print(f"Results saved to {args.out}")
    if args.dump_baselines:
        folder = Path(args.dump_baselines)
        folder.mkdir(parents=True, exist_ok=True)
        for name, recs in baselines.items():
            (folder / f"{name}.json").write_text(json.dumps(recs))
        print(f"Baseline lists saved to {folder}/")


if __name__ == "__main__":
    main()
