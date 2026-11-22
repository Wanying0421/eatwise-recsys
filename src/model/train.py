"""Training for the EatWise model (Algorithm 1 of "Recommendation and Temptation").

Run from the repository root:

    python -m src.model.train --dim 32 --lr 0.001 --batch-size 1024 --epochs 15 --seed 0
    python -m src.model.train --reg 0.001 --save-dir models_reg1e-3 --preds-dir preds_reg1e-3

Outputs (models/ is git-ignored):
    models/best_model.pt          best checkpoint (lowest validation loss)
    models/loss_curve.png         training / validation loss (Q1)
    models/world.npz              parameters for src/eval/run_simulation.py (Q4)
    preds/full.json               top-100 per user, Theorem 1 ranking (Q2)
    preds/no_temptation.json      ablation: choices assumed to depend on enrichment only
    preds/no_outside.json         ablation: every recommendation assumed eaten (rank by enrichment)
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.eval.split import assign_split, load_split
from src.model.model import EatWiseModel
from src.model.simulate_clicks import simulate_rounds

SHOWN_SIZE = 15  # recipes shown per round (14 others + the chosen one, or 15 in outside rounds)


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def save_loss_plot(train_losses, val_losses, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("alpha * L_rating + beta * L_click")
    plt.title("EatWise training vs validation loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


class RoundsDataset(Dataset):
    """One sample = one round: the user, the 15 shown recipes, which one was chosen, the rating.

    chosen_pos is the position of the chosen recipe in `shown`, or -1 when the
    user chose the outside option (the rated recipe is not on the platform).
    """

    def __init__(self, rounds_df, user_to_idx, recipe_to_idx):
        users, shown_all, chosen_pos, ratings = [], [], [], []
        skipped = 0
        for row in rounds_df.itertuples(index=False):
            if row.user_id not in user_to_idx:
                skipped += 1
                continue
            shown = [recipe_to_idx[r] for r in row.shown_recipe_ids if r in recipe_to_idx]
            if len(shown) != SHOWN_SIZE:
                skipped += 1
                continue
            if row.chosen_recipe_id == "outside_option":
                pos = -1
            elif row.chosen_recipe_id in recipe_to_idx and recipe_to_idx[row.chosen_recipe_id] in shown:
                pos = shown.index(recipe_to_idx[row.chosen_recipe_id])
            else:
                skipped += 1
                continue
            users.append(user_to_idx[row.user_id])
            shown_all.append(shown)
            chosen_pos.append(pos)
            ratings.append(float(row.rating) if pd.notna(row.rating) else 0.0)

        self.users = torch.tensor(users, dtype=torch.long)
        self.shown = torch.tensor(shown_all, dtype=torch.long).reshape(-1, SHOWN_SIZE)
        self.chosen_pos = torch.tensor(chosen_pos, dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)
        n_out = int((self.chosen_pos < 0).sum())
        print(f"RoundsDataset: {len(self.users):,} rounds ({n_out:,} outside-option rounds), {skipped:,} skipped")

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.shown[idx], self.chosen_pos[idx], self.ratings[idx]


def compute_losses(model, users, shown, chosen_pos, ratings, h_all, reg=0.0):
    """L_rating and L_click on a batch of rounds.

    L_click (Algorithm 1): in outside rounds every shown recipe lost to the
    outside option C(o) ~ N(mu, sigma^2); in recipe rounds the chosen recipe
    beat the outside option and the other shown recipes.
    L_rating: squared error, only in recipe rounds (in outside rounds the
    rated recipe is not on the platform, so the model has no item for it).
    L_reg: L2 penalty (strength `reg`) on the embeddings used in the batch. It
    keeps the learned enrichment correction a.x small, so enrichment stays
    anchored to the nutrition score, and reduces overfitting.
    """
    B, S = shown.shape
    out = model(users.unsqueeze(1).expand(B, S), shown, h_all[shown],
                torch.zeros(B, S, device=shown.device))
    c = out["choice_score"]                                          # (B, S)
    sigma = F.softplus(model.sigma_raw) + 1e-6
    z = (c - model.mu) / sigma

    is_out = chosen_pos < 0
    pos = torch.arange(S, device=shown.device).unsqueeze(0) == chosen_pos.unsqueeze(1)  # all False if outside

    loss_out = -torch.log(1.0 - torch.special.ndtr(z) + 1e-6).mean(dim=1)
    c_chosen = (c * pos).sum(dim=1)
    z_chosen = (z * pos).sum(dim=1)
    beat_outside = -torch.log(torch.special.ndtr(z_chosen) + 1e-6)
    beat_others = (F.softplus(c - c_chosen.unsqueeze(1)) * (~pos)).sum(dim=1) / (S - 1)
    loss_click = torch.where(is_out, loss_out, beat_outside + beat_others).mean()

    in_rounds = ~is_out
    if in_rounds.any():
        r_pred = (out["predicted_rating"] * pos).sum(dim=1)
        loss_rating = ((r_pred - ratings)[in_rounds] ** 2).mean()
    else:
        loss_rating = c.sum() * 0.0

    loss_reg = c.sum() * 0.0
    if reg > 0:
        loss_reg = reg * (model.user_enrichment(users).pow(2).sum(-1).mean()
                          + model.user_temptation(users).pow(2).sum(-1).mean()
                          + model.recipe_enrichment(shown).pow(2).sum(-1).mean()
                          + model.recipe_temptation(shown).pow(2).sum(-1).mean())
    return loss_rating, loss_click, loss_reg


def run_epoch(model, loader, h_all, device, alpha, beta, optimizer=None, reg=0.0):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates.

    The returned loss is the DATA loss (alpha * L_rating + beta * L_click),
    without the L2 penalty, so validation losses are comparable across `reg` values.
    """
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for users, shown, chosen_pos, ratings in loader:
            users, shown = users.to(device), shown.to(device)
            chosen_pos, ratings = chosen_pos.to(device), ratings.to(device)
            loss_rating, loss_click, loss_reg = compute_losses(model, users, shown, chosen_pos, ratings, h_all,
                                                               reg=reg if training else 0.0)
            loss = alpha * loss_rating + beta * loss_click
            if training:
                optimizer.zero_grad()
                (loss + loss_reg).backward()
                optimizer.step()
            total += loss.item() * users.size(0)
            n += users.size(0)
    return total / max(n, 1)


def train_loop(model, train_loader, val_loader, h_all, epochs=15, lr=0.001, alpha=0.5, beta=0.5,
               patience=3, save_dir="models", extra_artifacts=None, seed=42, reg=0.0):
    set_seed(seed)
    device = h_all.device
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pt")
    plot_path = os.path.join(save_dir, "loss_curve.png")

    best_val_loss, patience_counter = float("inf"), 0
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        train_loss = run_epoch(model, train_loader, h_all, device, alpha, beta, optimizer, reg=reg)
        val_loss = run_epoch(model, val_loader, h_all, device, alpha, beta)
        if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
            raise RuntimeError(f"Loss is NaN/inf at epoch {epoch + 1}: lower the learning rate.")
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss, patience_counter = val_loss, 0
            checkpoint = {"model_state_dict": model.state_dict(), "num_users": model.num_users,
                          "num_recipes": model.num_recipes, "embedding_dim": model.embedding_dim,
                          "best_val_loss": best_val_loss}
            checkpoint.update(extra_artifacts or {})
            torch.save(checkpoint, best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

    save_loss_plot(train_losses, val_losses, plot_path)
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=False)["model_state_dict"])
    return model, {"train_losses": train_losses, "val_losses": val_losses,
                   "best_val_loss": best_val_loss, "model_path": best_model_path, "plot_path": plot_path}


def outside_enrichment_from_cheat_meals(path="data/processed/cheat_meals.json"):
    """E[u(o)]: Food.com users stated no cheat meal, so use the mean of the cheat-meal presets."""
    with open(path) as f:
        return float(np.mean([m["enrichment"] for m in json.load(f)]))


def export_predictions(model, h_all, user_to_idx, idx_to_recipe, seen, outside_enrichment,
                       out_dir="preds", top_k=100):
    """Top-k recipes per user for the evaluation harness (src/eval/run_eval.py), full model + 2 ablations."""
    model.eval()
    device = h_all.device
    n_recipes = len(idx_to_recipe)
    all_recipes = torch.arange(n_recipes, device=device)
    sigma = float(F.softplus(model.sigma_raw) + 1e-6)
    mu = float(model.mu)
    preds = {"full": {}, "no_temptation": {}, "no_outside": {}}
    with torch.no_grad():
        for user_id, u_idx in user_to_idx.items():
            users = torch.full((n_recipes,), u_idx, dtype=torch.long, device=device)
            out = model(users, all_recipes, h_all, torch.full((n_recipes,), outside_enrichment, device=device))
            u = out["enrichment"]
            p_no_tempt = torch.special.ndtr((u - mu) / sigma)  # choice score = enrichment only (lambda_C = 1)
            scores = {"full": out["expected_enrichment"],
                      "no_temptation": p_no_tempt * u + (1 - p_no_tempt) * outside_enrichment,
                      "no_outside": u}
            already = [i for i in seen.get(user_id, ())]
            for name, s in scores.items():
                s = s.clone()
                if already:
                    s[torch.tensor(already, device=device)] = -float("inf")
                top = torch.topk(s, top_k).indices.cpu().tolist()
                preds[name][user_id] = [idx_to_recipe[i] for i in top]
    os.makedirs(out_dir, exist_ok=True)
    for name, p in preds.items():
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(p, f)
    print(f"Predictions written to {out_dir}/ (full, no_temptation, no_outside)")


def run_training_pipeline(ratings_path="data/processed/ratings.parquet", recipes_path="data/processed/recipes.parquet",
                          save_dir="models", embedding_dim=32, batch_size=1024, epochs=15, lr=0.001,
                          alpha=0.5, beta=0.5, patience=3, seed=42, reg=0.0, preds_dir="preds"):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ratings_df = pd.read_parquet(ratings_path)
    recipes_df = pd.read_parquet(recipes_path)

    rounds_df = simulate_rounds(ratings_df, recipes_df, seed=seed)
    part = assign_split(rounds_df, load_split())          # shared split (Q3): never re-split here
    train_df, val_df = rounds_df[part == "train"], rounds_df[part == "val"]
    print(f"Rounds: train={len(train_df):,} val={len(val_df):,} (test rounds are never loaded)")

    unique_users = sorted(ratings_df["user_id"].unique().tolist())
    unique_recipes = sorted(recipes_df["recipe_id"].unique().tolist())
    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    recipe_to_idx = {r: i for i, r in enumerate(unique_recipes)}
    idx_to_recipe = {i: r for r, i in recipe_to_idx.items()}

    h = recipes_df.set_index("recipe_id")["enrichment"].reindex(unique_recipes).fillna(0.0)
    h_all = torch.tensor(h.to_numpy(), dtype=torch.float32, device=device)
    outside_enrichment = outside_enrichment_from_cheat_meals()

    train_loader = DataLoader(RoundsDataset(train_df, user_to_idx, recipe_to_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(RoundsDataset(val_df, user_to_idx, recipe_to_idx), batch_size=batch_size, shuffle=False)

    model = EatWiseModel(num_users=len(unique_users), num_recipes=len(unique_recipes), embedding_dim=embedding_dim)
    extra_artifacts = {"user_to_idx": user_to_idx, "recipe_to_idx": recipe_to_idx,
                       "recipe_enrichment_map": {i: float(v) for i, v in enumerate(h.to_numpy())},
                       "default_outside_enrichment": outside_enrichment}
    model, history = train_loop(model, train_loader, val_loader, h_all, epochs=epochs, lr=lr, alpha=alpha,
                                beta=beta, patience=patience, save_dir=save_dir,
                                extra_artifacts=extra_artifacts, seed=seed, reg=reg)

    # Estimates for the report
    lam_f = torch.sigmoid(model.lambda_f_raw.weight).squeeze(-1)
    lam_c = lam_f * torch.sigmoid(model.lambda_c_raw.weight).squeeze(-1)
    summary = {"reg": reg, "best_val_loss": history["best_val_loss"], "epochs_run": len(history["val_losses"]),
               "mu": float(model.mu), "sigma": float(F.softplus(model.sigma_raw)),
               "mean_lambda_F": float(lam_f.mean()), "mean_lambda_C": float(lam_c.mean()),
               "share_lambda_C_below_lambda_F": float((lam_c < lam_f).float().mean())}
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Outputs for the evaluation (Q2, Q4)
    seen = (train_df[train_df["chosen_recipe_id"] != "outside_option"]
            .assign(r=lambda d: d["chosen_recipe_id"].map(recipe_to_idx))
            .dropna(subset=["r"]).astype({"r": int})
            .groupby("user_id")["r"].apply(set).to_dict())
    export_predictions(model, h_all, user_to_idx, idx_to_recipe, seen, outside_enrichment, out_dir=preds_dir)
    from src.eval.run_simulation import export_world
    export_world(model, unique_users, unique_recipes, recipes_df, os.path.join(save_dir, "world.npz"),
                 outside_enrichment=outside_enrichment)
    print(f"Simulation world written to {save_dir}/world.npz")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the EatWise model")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5, help="weight of L_rating")
    parser.add_argument("--beta", type=float, default=0.5, help="weight of L_click")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reg", type=float, default=0.0, help="L2 penalty on the embeddings (choose it on validation loss)")
    parser.add_argument("--save-dir", default="models")
    parser.add_argument("--preds-dir", default="preds")
    args = parser.parse_args()
    run_training_pipeline(embedding_dim=args.dim, batch_size=args.batch_size, epochs=args.epochs, lr=args.lr,
                          alpha=args.alpha, beta=args.beta, patience=args.patience, seed=args.seed,
                          reg=args.reg, save_dir=args.save_dir, preds_dir=args.preds_dir)


if __name__ == "__main__":
    main()
