"""Qualitative sanity check: 3 sample users and their recommendations (Week 3 report).

For each user: what they rated in training (titles, mean health score), then the
top-10 of each method, with the health score of every recipe and a check mark
when the user really liked it in the test period. Ends with the overlap of the
users' top-10 lists (different users must get different recommendations).

Usage (from the repository root):

    python -m src.eval.qualitative --predictions full=preds_full.json
    python -m src.eval.qualitative --predictions full=preds_full.json --users u_123 u_456 u_789 --out docs/results/qualitative.md

Without --users, three contrasting users are picked automatically among the
evaluated users: the one with the healthiest training history, the least
healthy one, and the one closest to the median.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.eval.run_eval import LIKED_RATING, load_catalog, popular_baseline, seen_items
from src.eval.split import load_split, split_frames


def load_recipes(path):
    p = Path(path)
    cols = ["recipe_id", "title", "enrichment"]
    return (pd.read_parquet(p, columns=cols) if p.suffix == ".parquet" else pd.read_csv(p, usecols=cols)).set_index("recipe_id")


def pick_users(train, test, recipes, preds, n=3):
    liked_test = test[test["rating"] >= LIKED_RATING].groupby("user_id")["recipe_id"].apply(set)
    candidates = [u for u in liked_test.index if u in set(train["user_id"]) and all(u in p for p in preds.values())]
    hist = train[train["user_id"].isin(candidates)].copy()
    hist["enrichment"] = hist["recipe_id"].map(recipes["enrichment"])
    per_user = hist.groupby("user_id")["enrichment"].agg(["mean", "count"])
    per_user = per_user[per_user["count"] >= 10]  # enough history to describe the user
    if len(per_user) < n:
        return list(per_user.index)
    ranked = per_user["mean"].sort_values()
    return [ranked.index[-1], ranked.index[0], (ranked - ranked.median()).abs().idxmin()][:n]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    parser = argparse.ArgumentParser(description="EatWise qualitative check")
    parser.add_argument("--ratings", default="data/processed/ratings.csv")
    parser.add_argument("--recipes", default="data/processed/recipes.parquet")
    parser.add_argument("--split", default="data/processed/split.json")
    parser.add_argument("--predictions", action="append", required=True, help="name=path.json, can be repeated")
    parser.add_argument("--users", nargs="*", help="user ids (default: 3 contrasting users)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", help="save as Markdown (paste into the report)")
    args = parser.parse_args()

    df = pd.read_csv(args.ratings, parse_dates=["timestamp"], dtype={"user_id": str, "recipe_id": str})
    train, _, test = split_frames(df, load_split(args.split))
    recipes = load_recipes(args.recipes)
    catalog_set = set(load_catalog(args.recipes, df))
    seen = seen_items(train)

    preds = {}
    for v in args.predictions:
        name, _, path = v.partition("=") if "=" in v else ("model", "", v)
        preds[name] = json.loads(Path(path).read_text())
    users = args.users or pick_users(train, test, recipes, preds)
    preds["most_popular"] = popular_baseline(users, train, catalog_set, seen)

    title = lambda r: str(recipes["title"].get(r, r))[:55]
    health = lambda r: recipes["enrichment"].get(r, float("nan"))
    lines = ["# Qualitative sanity check", ""]
    for u in users:
        hist = train[train["user_id"] == u].sort_values("timestamp")
        liked = set(test[(test["user_id"] == u) & (test["rating"] >= LIKED_RATING)]["recipe_id"])
        h_hist = hist["recipe_id"].map(recipes["enrichment"]).mean()
        lines += [f"## User {u}", "",
                  f"Training history: {len(hist)} ratings, mean health score {h_hist:.2f}. Last rated:",
                  *[f"- {title(r)} (health {health(r):.2f}, rated {int(s)})"
                    for r, s in zip(hist["recipe_id"].tail(5), hist["rating"].tail(5))], ""]
        for name, recs in preds.items():
            top = recs.get(u, [])[: args.k]
            mean_h = pd.Series([health(r) for r in top]).mean()
            hits = sum(r in liked for r in top)
            lines += [f"**{name}**: mean health {mean_h:.2f}, {hits} liked in test", "",
                      "| # | Recipe | Health | Liked in test |", "|---|---|---|---|",
                      *[f"| {i + 1} | {title(r)} | {health(r):.2f} | {'yes' if r in liked else ''} |" for i, r in enumerate(top)], ""]
    lines += ["## Overlap of top-10 lists between the sample users (Jaccard, 0 = completely different)", "",
              "| Method | " + " | ".join(f"{a} vs {b}" for a, b in combinations(users, 2)) + " |",
              "|---|" + "---|" * len(list(combinations(users, 2)))]
    for name, recs in preds.items():
        lines.append(f"| {name} | " + " | ".join(f"{jaccard(recs.get(a, [])[:args.k], recs.get(b, [])[:args.k]):.2f}"
                                               for a, b in combinations(users, 2)) + " |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
