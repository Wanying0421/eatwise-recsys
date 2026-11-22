import pandas as pd
import numpy as np


def simulate_rounds(ratings_df, recipes_df, catalog_size=20000, sample_size=14, seed=42):
    rng = np.random.default_rng(seed)
    df = ratings_df.copy()

    if "timestamp" in df.columns:
        df = df.sort_values(by=["timestamp", "user_id"]).reset_index(drop=True)

    all_recipe_ids = (
        recipes_df["recipe_id"].unique()
        if "recipe_id" in recipes_df.columns
        else recipes_df.index.unique()
    )

    if "in_catalog" in df.columns:
        catalog_from_ratings = df.loc[df["in_catalog"] == True, "recipe_id"].unique()
        if len(catalog_from_ratings) > 0:
            platform_catalog = set(catalog_from_ratings)
        else:
            platform_catalog = set(all_recipe_ids)
    else:
        if len(all_recipe_ids) > catalog_size:
            platform_catalog = set(rng.choice(all_recipe_ids, size=catalog_size, replace=False))
        else:
            platform_catalog = set(all_recipe_ids)

    catalog_array = np.array(list(platform_catalog))
    rounds_data = []

    for row in df.itertuples(index=False):
        user_id = row.user_id
        recipe_id = row.recipe_id
        ts = getattr(row, "timestamp", None)
        rating = getattr(row, "rating", None)

        if hasattr(row, "in_catalog") and row.in_catalog is not None:
            is_in_catalog = bool(row.in_catalog)
        else:
            is_in_catalog = recipe_id in platform_catalog

        if not is_in_catalog:
            chosen_id = "outside_option"
            n_show = min(sample_size + 1, len(catalog_array))
            shown_set = rng.choice(catalog_array, size=n_show, replace=False).tolist() if n_show > 0 else []
        else:
            chosen_id = recipe_id
            pool_size = min(sample_size + 10, len(catalog_array))
            sampled_pool = rng.choice(catalog_array, size=pool_size, replace=False)
            filtered_pool = [r for r in sampled_pool if r != chosen_id]
            if len(filtered_pool) >= sample_size:
                sampled_others = rng.choice(filtered_pool, size=sample_size, replace=False).tolist()
            else:
                sampled_others = filtered_pool
            shown_set = sampled_others + [chosen_id]
            rng.shuffle(shown_set)

        rounds_data.append({
            "user_id": user_id,
            "timestamp": ts,
            "shown_recipe_ids": shown_set,
            "chosen_recipe_id": chosen_id,
            "rating": rating,
        })

    return pd.DataFrame(rounds_data)


def split_rounds_temporal(rounds_df, train_frac=0.70, val_frac=0.15):
    sorted_df = rounds_df.sort_values(by="timestamp", kind="mergesort").reset_index(drop=True)
    n = len(sorted_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    return train_df, val_df, test_df
