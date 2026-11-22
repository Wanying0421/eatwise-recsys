"""Overall individual enrichment by simulation (the paper's main metric).

The trained model's estimates are used as the simulated world (as the paper
does with MovieLens). In every round the platform recommends ONE recipe; the
user draws the choice score of the outside option C(o) ~ N(mu, sigma^2) and
eats the recipe if its choice score is higher, otherwise eats the cheat meal.

    C_j(i) = lambda_C * u_j(i) + (1 - lambda_C) * v_j(i)
    eaten  = recipe i   if C_j(i) > C(o)   else outside option (enrichment E[u_j(o)])

Per user: 25 warm-up rounds with random recommendations (not counted; eaten
recipes are removed from the candidates), then 50 counted rounds. A recipe
that was eaten is never recommended again. Repeated over 5 seeds; mean +- std.

Limitation (write it in the report): the world is built from our own
estimates, so the full EatWise rule is optimal in it by construction. The
comparison with the ablations and baselines shows HOW MUCH modelling
temptation and the outside option matters in that world; the real-data check
is NDCG/Recall in run_eval.py.

Usage (from the repository root):

    python -m src.eval.run_simulation --random-world               # test without a trained model
    python -m src.eval.run_simulation --world models/world.npz --users 500 --out docs/results/simulation.json

Creating models/world.npz after training (in train.py, Nouha):

    from src.eval.run_simulation import export_world
    export_world(model, user_ids, recipe_ids, recipes_df, "models/world.npz")
    # user_ids / recipe_ids: the id of each embedding row, in the model's order
    # recipes_df: data/processed/recipes.parquet (recipe_id, enrichment, title)
"""
from __future__ import annotations

import argparse
import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ["eatwise", "no_temptation", "no_outside", "temptation_only",
            "ratings_based", "click_based", "most_popular", "random"]


def norm_cdf(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0))) if z.ndim else 0.5 * (1.0 + erf(float(z) / sqrt(2.0)))


try:  # SciPy is much faster when available
    from scipy.special import ndtr as norm_cdf  # noqa: F811
except ImportError:
    pass


# --------------------------------------------------------------------------- world
def export_world(model, user_ids, recipe_ids, recipes_df, path, outside_enrichment=None):
    """Save the trained EatWiseModel's parameters as a NumPy world file (needs torch, run after training)."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        b = model.user_temptation.weight.cpu().numpy()
        b = np.concatenate([np.ones((b.shape[0], 1)), b], axis=1)  # first component fixed to 1
        lam_f = torch.sigmoid(model.lambda_f_raw.weight).squeeze(-1)
        lam_c = (lam_f * torch.sigmoid(model.lambda_c_raw.weight).squeeze(-1)).cpu().numpy()
        world = {
            "user_ids": np.asarray(user_ids, dtype=str),
            "recipe_ids": np.asarray(recipe_ids, dtype=str),
            "a": model.user_enrichment.weight.cpu().numpy(),
            "b": b,
            "x": model.recipe_enrichment.weight.cpu().numpy(),
            "y": model.recipe_temptation.weight.cpu().numpy(),
            "lambda_f": lam_f.cpu().numpy(),
            "lambda_c": lam_c,
            "mu": float(model.mu),
            "sigma": float(F.softplus(model.sigma_raw) + 1e-6),
        }
    h = recipes_df.set_index("recipe_id")["enrichment"].reindex(world["recipe_ids"])
    if h.isna().any():
        raise ValueError(f"{int(h.isna().sum())} model recipes have no enrichment in recipes_df")
    world["h"] = h.to_numpy(float)
    world["outside_enrichment"] = default_outside_enrichment() if outside_enrichment is None else outside_enrichment
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **world)
    return path


def default_outside_enrichment(path="data/processed/cheat_meals.json"):
    """Food.com users stated no cheat meal: use the mean enrichment of the cheat-meal presets."""
    p = Path(path)
    if not p.exists():
        return 0.3
    return float(np.mean([m["enrichment"] for m in json.loads(p.read_text())]))


def load_world(path):
    data = np.load(path, allow_pickle=False)
    return {k: (data[k].item() if data[k].ndim == 0 else data[k]) for k in data.files}


def random_world(n_users=200, n_recipes=2000, d=8, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 0.3, (n_users, d)); b[:, 0] = 1.0
    lam_f = rng.uniform(0.5, 0.9, n_users)
    return {
        "user_ids": np.array([f"u_{i}" for i in range(n_users)]),
        "recipe_ids": np.array([f"r_{i}" for i in range(n_recipes)]),
        "a": rng.normal(0, 0.1, (n_users, d)), "b": b,
        "x": rng.normal(0, 0.1, (n_recipes, d)), "y": rng.normal(0, 0.3, (n_recipes, d)),
        "h": rng.beta(2, 2, n_recipes), "lambda_f": lam_f, "lambda_c": lam_f * rng.uniform(0.2, 0.9, n_users),
        "mu": 0.4, "sigma": 0.3, "outside_enrichment": 0.3,
    }


# --------------------------------------------------------------------------- policies
def policy_scores(policy, u, v, lam_c, lam_f, mu, sigma, u_o, popularity, rng):
    """Score of every recipe for one user under one recommendation policy (higher = recommended first)."""
    if policy == "eatwise":            # Theorem 1: expected consumed enrichment
        p = norm_cdf((lam_c * u + (1 - lam_c) * v - mu) / sigma)
        return p * u + (1 - p) * u_o
    if policy == "no_temptation":      # ablation: believes choices depend on enrichment only (lambda_C = 1)
        p = norm_cdf((u - mu) / sigma)
        return p * u + (1 - p) * u_o
    if policy == "no_outside":         # ablation: Phi = 1, every recommendation is assumed eaten
        return u
    if policy == "temptation_only":
        return v
    if policy == "ratings_based":
        return lam_f * u + (1 - lam_f) * v
    if policy == "click_based":
        return lam_c * u + (1 - lam_c) * v
    if policy == "most_popular":
        return popularity.astype(float)
    if policy == "random":
        return rng.random(len(u))
    raise ValueError(policy)


def simulate(world, users_idx, seed, warmup=25, rounds=50, popularity=None):
    rng = np.random.default_rng(seed)
    n_recipes = len(world["recipe_ids"])
    popularity = np.zeros(n_recipes) if popularity is None else popularity
    mu, sigma, u_o = float(world["mu"]), float(world["sigma"]), float(world["outside_enrichment"])
    totals = {p: {"enrichment": [], "outside_share": [], "health_of_recipes_eaten": []} for p in POLICIES}

    for j in users_idx:
        u = world["h"] + world["x"] @ world["a"][j]
        v = world["y"] @ world["b"][j]
        lam_c, lam_f = float(world["lambda_c"][j]), float(world["lambda_f"][j])
        choice = lam_c * u + (1 - lam_c) * v
        # Same outside draws and warm-up for every policy (common random numbers).
        c_out = rng.normal(mu, sigma, warmup + rounds)
        warm_items = rng.choice(n_recipes, size=warmup, replace=False)
        tie_rng_seed = rng.integers(1 << 31)

        for policy in POLICIES:
            prng = np.random.default_rng(tie_rng_seed)
            available = np.ones(n_recipes, dtype=bool)
            for t, i in enumerate(warm_items):          # warm-up: random, not counted
                if choice[i] > c_out[t]:
                    available[i] = False
            score = policy_scores(policy, u, v, lam_c, lam_f, mu, sigma, u_o, popularity, prng)
            total, outside, eaten_h = 0.0, 0, []
            for t in range(warmup, warmup + rounds):
                masked = np.where(available, score, -np.inf)
                i = int(np.argmax(masked))
                if choice[i] > c_out[t]:
                    total += u[i]; eaten_h.append(world["h"][i]); available[i] = False
                else:
                    total += u_o; outside += 1
            totals[policy]["enrichment"].append(total)
            totals[policy]["outside_share"].append(outside / rounds)
            if eaten_h:
                totals[policy]["health_of_recipes_eaten"].append(float(np.mean(eaten_h)))
    return {p: {k: float(np.mean(vals)) if vals else float("nan") for k, vals in m.items()} for p, m in totals.items()}


def popularity_from_ratings(world, ratings_path, split_path):
    from src.eval.split import assign_split, load_split
    df = pd.read_csv(ratings_path, parse_dates=["timestamp"], dtype={"user_id": str, "recipe_id": str})
    train = df[assign_split(df, load_split(split_path)) == "train"]
    counts = train["recipe_id"].value_counts()
    return pd.Series(world["recipe_ids"]).map(counts).fillna(0).to_numpy()


def main():
    parser = argparse.ArgumentParser(description="EatWise simulation: overall individual enrichment")
    parser.add_argument("--world", default="models/world.npz")
    parser.add_argument("--random-world", action="store_true", help="test run without a trained model")
    parser.add_argument("--ratings", default="data/processed/ratings.csv", help="for the most-popular policy")
    parser.add_argument("--split", default="data/processed/split.json")
    parser.add_argument("--users", type=int, default=500, help="number of simulated users (sampled, fixed)")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--out", help="save the table as JSON")
    args = parser.parse_args()

    world = random_world() if args.random_world else load_world(args.world)
    n_users = len(world["user_ids"])
    popularity = None
    if not args.random_world and Path(args.ratings).exists() and Path(args.split).exists():
        popularity = popularity_from_ratings(world, args.ratings, args.split)
    else:
        print("No ratings/split found: most_popular uses no popularity (ties) -> ignore that row.")
    users_idx = np.random.default_rng(12345).choice(n_users, size=min(args.users, n_users), replace=False)

    runs = [simulate(world, users_idx, seed, args.warmup, args.rounds, popularity) for seed in range(args.seeds)]
    table = {}
    for p in POLICIES:
        table[p] = {k: {"mean": float(np.nanmean([r[p][k] for r in runs])), "std": float(np.nanstd([r[p][k] for r in runs]))}
                    for k in runs[0][p]}

    print(f"\n{len(users_idx)} users, {args.warmup} warm-up + {args.rounds} rounds, {args.seeds} seeds, "
          f"mu={float(world['mu']):.3f} sigma={float(world['sigma']):.3f} E[u(o)]={float(world['outside_enrichment']):.3f}")
    print(f"{'policy':<17}{'enrichment (50 rounds)':>26}{'outside share':>18}{'health eaten':>15}")
    for p in POLICIES:
        e, o, h = (table[p][k] for k in ("enrichment", "outside_share", "health_of_recipes_eaten"))
        print(f"{p:<17}{e['mean']:>16.3f} +- {e['std']:<7.3f}{o['mean']:>12.1%} +- {o['std']:<5.1%}{h['mean']:>10.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"settings": vars(args), "results": table}, indent=2))
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
