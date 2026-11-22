import os
import random
import struct
import zlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.model.model import EatWiseModel
from src.model.simulate_clicks import simulate_rounds, split_rounds_temporal


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _write_simple_png(width, height, pixels, out_path):
    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * width * 3
        raw.extend(pixels[row_start : row_start + width * 3])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(out_path, "wb") as f:
        f.write(png_bytes)


def save_loss_plot(train_losses, val_losses, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("EatWiseModel Training vs Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return
    except Exception:
        pass

    w, h = 640, 400
    buf = bytearray([255, 255, 255] * (w * h))

    def plot_px(x, y, r, g, b):
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    for x in range(40, w - 20):
        plot_px(x, h - 40, 180, 180, 180)
    for y in range(20, h - 40):
        plot_px(40, y, 180, 180, 180)

    all_vals = list(train_losses) + list(val_losses)
    if len(all_vals) > 0:
        vmin, vmax = min(all_vals), max(all_vals)
        if vmax == vmin:
            vmax = vmin + 1e-6

        def draw_series(vals, rgb):
            if len(vals) == 1:
                px = w // 2
                py = int((h - 40) - ((vals[0] - vmin) / (vmax - vmin)) * (h - 70))
                for dx in range(-3, 4):
                    for dy in range(-3, 4):
                        plot_px(px + dx, py + dy, *rgb)
                return
            pts = []
            for i, v in enumerate(vals):
                px = int(50 + (i / (len(vals) - 1)) * (w - 80))
                py = int((h - 40) - ((v - vmin) / (vmax - vmin)) * (h - 70))
                pts.append((px, py))
            for k in range(len(pts) - 1):
                x0, y0 = pts[k]
                x1, y1 = pts[k + 1]
                steps = max(abs(x1 - x0), abs(y1 - y0), 1)
                for s in range(steps + 1):
                    xi = int(round(x0 + (x1 - x0) * (s / steps)))
                    yi = int(round(y0 + (y1 - y0) * (s / steps)))
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            plot_px(xi + dx, yi + dy, *rgb)

        draw_series(train_losses, (31, 119, 180))
        draw_series(val_losses, (214, 39, 40))

    _write_simple_png(w, h, buf, output_path)


class RoundsDataset(Dataset):
    def __init__(self, rounds_df, user_to_idx, recipe_to_idx, recipe_enrichment_map, default_outside_enrichment):
        self.user_indices = []
        self.recipe_indices = []
        self.nutrition_scores = []
        self.outside_enrichments = []
        self.ratings = []
        self.click_targets = []

        fallback_recipe_idx = 0

        for row in rounds_df.itertuples(index=False):
            u_raw = row.user_id
            if u_raw not in user_to_idx:
                continue
            u_idx = user_to_idx[u_raw]

            chosen = row.chosen_recipe_id
            is_outside = (chosen == "outside_option") or pd.isna(chosen) or (chosen not in recipe_to_idx)

            if is_outside:
                r_idx = fallback_recipe_idx
                click_y = 0.0
                shown = row.shown_recipe_ids if hasattr(row, "shown_recipe_ids") and isinstance(row.shown_recipe_ids, (list, np.ndarray)) and len(row.shown_recipe_ids) > 0 else []
                shown_vals = [recipe_enrichment_map.get(recipe_to_idx[rid], default_outside_enrichment) for rid in shown if rid in recipe_to_idx]
                out_enrich = float(np.mean(shown_vals)) if len(shown_vals) > 0 else float(default_outside_enrichment)
            else:
                r_idx = recipe_to_idx[chosen]
                click_y = 1.0
                out_enrich = float(default_outside_enrichment)

            n_score = float(recipe_enrichment_map.get(r_idx, 0.0))
            rating_val = getattr(row, "rating", 3.0)
            if rating_val is None or pd.isna(rating_val):
                rating_val = 3.0

            self.user_indices.append(u_idx)
            self.recipe_indices.append(r_idx)
            self.nutrition_scores.append(n_score)
            self.outside_enrichments.append(out_enrich)
            self.ratings.append(float(rating_val))
            self.click_targets.append(float(click_y))

        self.user_indices = torch.tensor(self.user_indices, dtype=torch.long)
        self.recipe_indices = torch.tensor(self.recipe_indices, dtype=torch.long)
        self.nutrition_scores = torch.tensor(self.nutrition_scores, dtype=torch.float32)
        self.outside_enrichments = torch.tensor(self.outside_enrichments, dtype=torch.float32)
        self.ratings = torch.tensor(self.ratings, dtype=torch.float32)
        self.click_targets = torch.tensor(self.click_targets, dtype=torch.float32)

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, idx):
        return (
            self.user_indices[idx],
            self.recipe_indices[idx],
            self.nutrition_scores[idx],
            self.outside_enrichments[idx],
            self.ratings[idx],
            self.click_targets[idx],
        )


def compute_joint_loss(outputs, ratings, click_targets, alpha=0.5, beta=0.5):
    pred_rating = outputs["predicted_rating"]
    p_choose = torch.clamp(outputs["p_choose"], min=1e-6, max=1.0 - 1e-6)
    loss_rating = F.mse_loss(pred_rating, ratings)
    loss_click = F.binary_cross_entropy(p_choose, click_targets)
    total_loss = alpha * loss_rating + beta * loss_click
    return total_loss, loss_rating, loss_click


def evaluate_epoch(model, loader, device, alpha=0.5, beta=0.5):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for user_ids, recipe_ids, nutr_scores, out_enrich, ratings, click_targets in loader:
            user_ids = user_ids.to(device)
            recipe_ids = recipe_ids.to(device)
            nutr_scores = nutr_scores.to(device)
            out_enrich = out_enrich.to(device)
            ratings = ratings.to(device)
            click_targets = click_targets.to(device)

            outputs = model(user_ids, recipe_ids, nutr_scores, out_enrich)
            loss, _, _ = compute_joint_loss(outputs, ratings, click_targets, alpha=alpha, beta=beta)

            batch_size = user_ids.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


def train_loop(
    model,
    train_loader,
    val_loader,
    epochs=20,
    lr=0.001,
    alpha=0.5,
    beta=0.5,
    patience=4,
    save_dir="models",
    extra_artifacts=None,
    seed=42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pt")
    alias_model_path = os.path.join(save_dir, "eatwise_model.pt")
    plot_path = os.path.join(save_dir, "loss_curve.png")

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for user_ids, recipe_ids, nutr_scores, out_enrich, ratings, click_targets in train_loader:
            user_ids = user_ids.to(device)
            recipe_ids = recipe_ids.to(device)
            nutr_scores = nutr_scores.to(device)
            out_enrich = out_enrich.to(device)
            ratings = ratings.to(device)
            click_targets = click_targets.to(device)

            optimizer.zero_grad()
            outputs = model(user_ids, recipe_ids, nutr_scores, out_enrich)
            loss, _, _ = compute_joint_loss(outputs, ratings, click_targets, alpha=alpha, beta=beta)
            loss.backward()
            optimizer.step()

            batch_size = user_ids.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss = running_loss / max(total_samples, 1)
        val_loss = evaluate_epoch(model, val_loader, device, alpha=alpha, beta=beta)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "num_users": model.num_users,
                "num_recipes": model.num_recipes,
                "embedding_dim": model.embedding_dim,
                "best_val_loss": best_val_loss,
            }
            if extra_artifacts:
                checkpoint.update(extra_artifacts)
            torch.save(checkpoint, best_model_path)
            torch.save(checkpoint, alias_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

    save_loss_plot(train_losses, val_losses, plot_path)
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "model_path": best_model_path,
        "plot_path": plot_path,
    }


def build_recipe_enrichment_map(recipes_df, recipe_to_idx):
    enrichment_map = {}
    has_enrichment = "enrichment" in recipes_df.columns
    for row in recipes_df.itertuples(index=False):
        rid = getattr(row, "recipe_id", None)
        if rid is None or rid not in recipe_to_idx:
            continue
        r_idx = recipe_to_idx[rid]
        if has_enrichment and getattr(row, "enrichment", None) is not None and not pd.isna(row.enrichment):
            enrichment_map[r_idx] = float(row.enrichment)
        else:
            enrichment_map[r_idx] = 0.0
    default_outside = float(np.mean(list(enrichment_map.values()))) if len(enrichment_map) > 0 else 0.0
    return enrichment_map, default_outside


def run_training_pipeline(
    ratings_path="data/processed/ratings.parquet",
    recipes_path="data/processed/recipes.parquet",
    save_dir="models",
    embedding_dim=32,
    batch_size=1024,
    epochs=15,
    lr=0.001,
    alpha=0.5,
    beta=0.5,
    patience=3,
    seed=42,
):
    set_seed(seed)
    ratings_df = pd.read_parquet(ratings_path)
    recipes_df = pd.read_parquet(recipes_path)

    rounds_df = simulate_rounds(ratings_df, recipes_df, seed=seed)
    train_df, val_df, _ = split_rounds_temporal(rounds_df, train_frac=0.70, val_frac=0.15)

    unique_users = sorted(ratings_df["user_id"].unique().tolist())
    unique_recipes = sorted(recipes_df["recipe_id"].unique().tolist())

    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    idx_to_user = {i: u for i, u in enumerate(unique_users)}
    recipe_to_idx = {r: i for i, r in enumerate(unique_recipes)}
    idx_to_recipe = {i: r for i, r in enumerate(unique_recipes)}

    recipe_enrichment_map, default_outside_enrichment = build_recipe_enrichment_map(recipes_df, recipe_to_idx)

    train_dataset = RoundsDataset(train_df, user_to_idx, recipe_to_idx, recipe_enrichment_map, default_outside_enrichment)
    val_dataset = RoundsDataset(val_df, user_to_idx, recipe_to_idx, recipe_enrichment_map, default_outside_enrichment)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = EatWiseModel(
        num_users=len(unique_users),
        num_recipes=len(unique_recipes),
        embedding_dim=embedding_dim,
    )

    extra_artifacts = {
        "user_to_idx": user_to_idx,
        "idx_to_user": idx_to_user,
        "recipe_to_idx": recipe_to_idx,
        "idx_to_recipe": idx_to_recipe,
        "recipe_enrichment_map": recipe_enrichment_map,
        "default_outside_enrichment": default_outside_enrichment,
    }

    return train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        alpha=alpha,
        beta=beta,
        patience=patience,
        save_dir=save_dir,
        extra_artifacts=extra_artifacts,
        seed=seed,
    )


if __name__ == "__main__":
    run_training_pipeline()
