"""Rankings computed from the trained parameters (models/world.npz), for run_eval.py.

The Theorem 1 ranking (preds/full.json) maximises the enrichment the user will
actually eat: it deliberately trades some accuracy for health. To check that the
model has LEARNED the users' preferences (Q2), we also rank by what the model
predicts the user will choose or rate:

    eatwise       : expected consumed enrichment (Theorem 1), should match preds/full.json
    choice        : choice score C = lambda_C * u + (1 - lambda_C) * v   (what the user picks)
    rating        : lambda_F * u + (1 - lambda_F) * v                    (what the user rates highly)
    temptation    : v only
    enrichment    : u only

Usage (from the repository root):

    python -m src.eval.export_from_world --world models/world.npz --out-dir preds
    python -m src.eval.run_eval --ratings data/processed/ratings.csv --recipes data/processed/recipes.parquet \
        --predictions choice=preds/choice.json --predictions rating=preds/rating.json ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.run_simulation import load_world, norm_cdf
from src.eval.split import assign_split, load_split

POLICIES = ["eatwise", "choice", "rating", "temptation", "enrichment"]


def main():
    parser = argparse.ArgumentParser(description="Export rankings from models/world.npz")
    parser.add_argument("--world", default="models/world.npz")
    parser.add_argument("--ratings", default="data/processed/ratings.csv")
    parser.add_argument("--split", default="data/processed/split.json")
    parser.add_argument("--out-dir", default="preds")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    w = load_world(args.world)
    recipe_ids = np.asarray(w["recipe_ids"]).astype(str)
    r_index = {r: i for i, r in enumerate(recipe_ids)}
    mu, sigma, u_o = float(w["mu"]), float(w["sigma"]), float(w["outside_enrichment"])

    df = pd.read_csv(args.ratings, parse_dates=["timestamp"], dtype={"user_id": str, "recipe_id": str})
    train = df[assign_split(df, load_split(args.split)) == "train"]
    seen = train.groupby("user_id")["recipe_id"].apply(lambda s: [r_index[r] for r in s if r in r_index]).to_dict()

    preds = {p: {} for p in POLICIES}
    for j, user in enumerate(np.asarray(w["user_ids"]).astype(str)):
        u = w["h"] + w["x"] @ w["a"][j]
        v = w["y"] @ w["b"][j]
        lam_c, lam_f = float(w["lambda_c"][j]), float(w["lambda_f"][j])
        c = lam_c * u + (1 - lam_c) * v
        p = norm_cdf((c - mu) / sigma)
        scores = {"eatwise": p * u + (1 - p) * u_o, "choice": c,
                  "rating": lam_f * u + (1 - lam_f) * v, "temptation": v, "enrichment": u}
        drop = seen.get(user, [])
        for name, s in scores.items():
            s = np.array(s, dtype=float)
            s[drop] = -np.inf
            top = np.argpartition(-s, args.top_k)[: args.top_k]
            top = top[np.argsort(-s[top])]
            preds[name][user] = recipe_ids[top].tolist()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, p in preds.items():
        (out / f"{name}.json").write_text(json.dumps(p))
    print(f"Wrote {', '.join(f'{n}.json' for n in POLICIES)} to {out}/ ({len(preds['choice'])} users)")


if __name__ == "__main__":
    main()
