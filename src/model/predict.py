import json
import os
from pathlib import Path
import pandas as pd
import torch
from src.data.db import events_to_dataframe, get_user, get_onboarding_ratings
from src.data.restrictions import allowed
from src.model.model import EatWiseModel
from copy import deepcopy

_CACHE = {}
_RESOURCES_CACHE = {}
_PERSONALIZED_USERS = {}

GOAL_TO_ENRICHMENT_COL = {
    "balanced": "enrichment",
    "weight_loss": "enrichment_weight_loss",
    "muscle_gain": "enrichment_muscle_gain",
    "low_sodium": "enrichment_low_sodium",
}


def _load_serving_resources(
    recipes_path="data/processed/recipes.parquet",
    cheat_meals_path="data/processed/cheat_meals.json",
):
    key = (os.path.abspath(recipes_path), os.path.abspath(cheat_meals_path))
    if key in _RESOURCES_CACHE:
        return _RESOURCES_CACHE[key]

    recipes_df = pd.read_parquet(recipes_path)
    recipes_by_id = recipes_df.set_index("recipe_id", drop=False)

    cheat_meal_map = {}
    if os.path.exists(cheat_meals_path):
        with open(cheat_meals_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if "key" in item and "enrichment" in item:
                    cheat_meal_map[str(item["key"])] = float(item["enrichment"])

    resources = {
        "recipes_df": recipes_df,
        "recipes_by_id": recipes_by_id,
        "cheat_meal_map": cheat_meal_map,
    }
    _RESOURCES_CACHE[key] = resources
    return resources


def _resolve_goal_enrichment_map(recipes_by_id, diet_goal, fallback_map, recipe_to_idx):
    col = GOAL_TO_ENRICHMENT_COL.get(diet_goal, "enrichment")
    if col not in recipes_by_id.columns:
        col = "enrichment"

    result = {}
    for rid, r_idx in recipe_to_idx.items():
        if rid in recipes_by_id.index:
            val = recipes_by_id.at[rid, col]
            if pd.notna(val):
                result[int(r_idx)] = float(val)
                continue
        result[int(r_idx)] = float(fallback_map.get(int(r_idx), 0.0))
    return result


def _resolve_outside_enrichment(user_profile, context, cheat_meal_map, default_outside):
    if isinstance(context, dict) and context.get("outside_enrichment") is not None:
        return float(context["outside_enrichment"])

    cheat_key = None
    if isinstance(context, dict) and context.get("cheat_meal_type"):
        cheat_key = str(context["cheat_meal_type"])
    elif isinstance(user_profile, dict) and user_profile.get("cheat_meal_type"):
        cheat_key = str(user_profile["cheat_meal_type"])

    if cheat_key and cheat_key in cheat_meal_map:
        return float(cheat_meal_map[cheat_key])

    return float(default_outside)


def _get_chosen_recipe_ids(user_id, db_url=None):
    try:
        df = events_to_dataframe(url=db_url)
    except Exception:
        return set()

    if df.empty or "user_id" not in df.columns or "chosen_recipe_id" not in df.columns:
        return set()

    user_events = df[df["user_id"] == user_id]
    if "session_id" in user_events.columns:
        user_events = user_events[user_events["session_id"] != "onboarding"]

    chosen = set()
    for val in user_events["chosen_recipe_id"].dropna():
        s = str(val)
        if s and s != "outside_option":
            chosen.add(s)
    return chosen


def _apply_profile_filters(candidate_ids, user_profile, context, recipes_df, recipes_by_id):
    restrictions = []
    max_minutes = None
    disliked = []

    if isinstance(user_profile, dict):
        restrictions = list(user_profile.get("restrictions") or [])
        max_minutes = user_profile.get("max_minutes")
        disliked = list(user_profile.get("disliked_ingredients") or [])

    if isinstance(context, dict):
        if "restrictions" in context and context["restrictions"] is not None:
            restrictions = list(context["restrictions"])
        if "max_minutes" in context and context["max_minutes"] is not None:
            max_minutes = context["max_minutes"]
        if "disliked_ingredients" in context and context["disliked_ingredients"] is not None:
            disliked = list(context["disliked_ingredients"])

    valid_ids = [rid for rid in candidate_ids if rid in recipes_by_id.index]
    if not valid_ids:
        return []

    sub_df = recipes_df[recipes_df["recipe_id"].isin(valid_ids)]
    mask = allowed(
        sub_df,
        restrictions=restrictions,
        max_minutes=max_minutes,
        disliked=disliked,
    )
    allowed_set = set(sub_df.loc[mask, "recipe_id"].tolist())
    return [rid for rid in valid_ids if rid in allowed_set]


def load_trained_model(checkpoint_path="models/best_model.pt", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_path = checkpoint_path
    if not os.path.exists(resolved_path):
        fallback_path = "models/eatwise_model.pt"
        if os.path.exists(fallback_path):
            resolved_path = fallback_path
        else:
            raise FileNotFoundError("No trained model checkpoint found in models/.")

    cache_key = (os.path.abspath(resolved_path), str(device))
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    checkpoint = torch.load(resolved_path, map_location=device, weights_only=False)
    model = EatWiseModel(
        num_users=checkpoint["num_users"],
        num_recipes=checkpoint["num_recipes"],
        embedding_dim=checkpoint.get("embedding_dim", 32),
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    with torch.no_grad():
        for name in ("user_enrichment", "user_temptation", "lambda_f_raw", "lambda_c_raw"):
            w = getattr(model, name).weight
            setattr(
                model,
                name,
                torch.nn.Embedding.from_pretrained(torch.cat([w, w.mean(0, keepdim=True)]), freeze=True),
            )
    model.to(device)
    model.eval()

    bundle = {
        "model": model,
        "device": device,
        "user_to_idx": checkpoint.get("user_to_idx", {}),
        "recipe_to_idx": checkpoint.get("recipe_to_idx", {}),
        "recipe_enrichment_map": checkpoint.get("recipe_enrichment_map", {}),
        "default_outside_enrichment": float(checkpoint.get("default_outside_enrichment", 0.0)),
        "mean_user_idx": checkpoint["num_users"],
    }
    _CACHE[cache_key] = bundle
    return bundle

def fit_new_user(bundle, user_id, db_url=None, epochs=100, lr=0.05):
    """
    Personalize the mean-user parameters using onboarding ratings.
    """
    ratings = get_onboarding_ratings(user_id, url=db_url)

    if not ratings:
        return None

    recipe_to_idx = bundle["recipe_to_idx"]
    model = deepcopy(bundle["model"])
    device = bundle["device"]
    mean_user_idx = bundle["mean_user_idx"]
    enrichment_map = bundle["recipe_enrichment_map"]

    valid_ratings = [
        row for row in ratings
        if row["recipe_id"] in recipe_to_idx
    ]

    if not valid_ratings:
        return None

    recipe_ids = torch.tensor(
        [recipe_to_idx[row["recipe_id"]] for row in valid_ratings],
        dtype=torch.long,
        device=device,
    )

    targets = torch.tensor(
        [float(row["rating"]) for row in valid_ratings],
        dtype=torch.float32,
        device=device,
    )

    nutrition_scores = torch.tensor(
        [
            float(enrichment_map.get(int(recipe_id), 0.0))
            for recipe_id in recipe_ids.cpu().tolist()
        ],
        dtype=torch.float32,
        device=device,
    )

    user_ids = torch.full_like(recipe_ids, mean_user_idx)
    outside = torch.full_like(targets, bundle["default_outside_enrichment"])

    user_parameter_names = (
        "user_enrichment",
        "user_temptation",
        "lambda_f_raw",
        "lambda_c_raw",
    )

    parameters = []

    for name in user_parameter_names:
        embedding = getattr(model, name)
        embedding.weight.requires_grad_(True)

        mask = torch.zeros_like(embedding.weight)
        mask[mean_user_idx] = 1.0

        embedding.weight.register_hook(
            lambda grad, mask=mask: grad * mask
        )

        parameters.append(embedding.weight)

    optimizer = torch.optim.Adam(parameters, lr=lr)

    model.train()

    for _ in range(epochs):
        optimizer.zero_grad()

        outputs = model(
            user_ids,
            recipe_ids,
            nutrition_scores,
            outside,
            ignore_outside_option=True,
        )

        loss = torch.mean(
            (outputs["predicted_rating"] - targets) ** 2
        )

        loss.backward()
        optimizer.step()

    model.eval()
    return model

def predict(
    user_id,
    candidate_recipe_ids,
    context=None,
    top_n=10,
    checkpoint_path="models/best_model.pt",
    db_url=None,
    recipes_path="data/processed/recipes.parquet",
    cheat_meals_path="data/processed/cheat_meals.json",
):
    if not candidate_recipe_ids:
        return []

    # Load the trained model
    bundle = load_trained_model(checkpoint_path=checkpoint_path)
    model = bundle["model"]
    device = bundle["device"]
    user_to_idx = bundle["user_to_idx"]

    is_new_user = user_id not in user_to_idx
    cold_start = is_new_user

    # Personalize the model for a new user using onboarding ratings
    if is_new_user:
        if user_id not in _PERSONALIZED_USERS:
            personalized_model = fit_new_user(
                bundle,
                user_id,
                db_url=db_url,
            )

            if personalized_model is not None:
                _PERSONALIZED_USERS[user_id] = personalized_model

        if user_id in _PERSONALIZED_USERS:
            model = _PERSONALIZED_USERS[user_id]
            cold_start = False

    # Recipe and serving resources
    recipe_to_idx = bundle["recipe_to_idx"]
    fallback_enrichment_map = bundle["recipe_enrichment_map"]
    default_outside = bundle["default_outside_enrichment"]

    resources = _load_serving_resources(
        recipes_path=recipes_path,
        cheat_meals_path=cheat_meals_path,
    )

    recipes_df = resources["recipes_df"]
    recipes_by_id = resources["recipes_by_id"]
    cheat_meal_map = resources["cheat_meal_map"]

    # Keep only known candidate recipes
    known_candidates = [
        rid for rid in candidate_recipe_ids
        if rid in recipe_to_idx
    ]

    if not known_candidates:
        return []

    # Load user profile
    user_profile = None

    try:
        user_profile = get_user(user_id, url=db_url)
    except Exception:
        user_profile = None

    # Remove recipes already chosen in real sessions
    chosen_ids = _get_chosen_recipe_ids(
        user_id,
        db_url=db_url,
    )

    filtered_ids = [
        rid for rid in known_candidates
        if rid not in chosen_ids
    ]

    # Apply dietary restrictions and profile filters
    filtered_ids = _apply_profile_filters(
        filtered_ids,
        user_profile,
        context,
        recipes_df,
        recipes_by_id,
    )

    if not filtered_ids:
        return []

    # Determine user's dietary goal
    diet_goal = None

    if isinstance(context, dict) and context.get("diet_goal"):
        diet_goal = context["diet_goal"]
    elif isinstance(user_profile, dict) and user_profile.get("diet_goal"):
        diet_goal = user_profile["diet_goal"]

    # Resolve recipe enrichment scores
    goal_enrichment_map = _resolve_goal_enrichment_map(
        recipes_by_id=recipes_by_id,
        diet_goal=diet_goal,
        fallback_map=fallback_enrichment_map,
        recipe_to_idx=recipe_to_idx,
    )

    # Resolve outside-option enrichment
    outside_val = _resolve_outside_enrichment(
        user_profile=user_profile,
        context=context,
        cheat_meal_map=cheat_meal_map,
        default_outside=default_outside,
    )

    # Use the personalized mean-user index for cold-start users
    if is_new_user:
        u_idx_val = bundle["mean_user_idx"]
    else:
        u_idx_val = user_to_idx[user_id]

    n_candidates = len(filtered_ids)

    user_tensor = torch.full(
        (n_candidates,),
        int(u_idx_val),
        dtype=torch.long,
        device=device,
    )

    recipe_indices_list = [
        int(recipe_to_idx[rid])
        for rid in filtered_ids
    ]

    recipe_tensor = torch.tensor(
        recipe_indices_list,
        dtype=torch.long,
        device=device,
    )

    nutr_list = [
        float(goal_enrichment_map.get(r_idx, 0.0))
        for r_idx in recipe_indices_list
    ]

    nutr_tensor = torch.tensor(
        nutr_list,
        dtype=torch.float32,
        device=device,
    )

    outside_tensor = torch.full(
        (n_candidates,),
        outside_val,
        dtype=torch.float32,
        device=device,
    )

    # Generate recommendations
    with torch.no_grad():
        outputs = model(
            user_tensor,
            recipe_tensor,
            nutr_tensor,
            outside_tensor,
        )

    scores = outputs["expected_enrichment"].detach().cpu().tolist()
    p_chooses = outputs["p_choose"].detach().cpu().tolist()
    enrichments = outputs["enrichment"].detach().cpu().tolist()
    temptations = outputs["temptation"].detach().cpu().tolist()

    scored_items = []

    for rid, score_val, p_val, enr_val, temp_val in zip(
        filtered_ids,
        scores,
        p_chooses,
        enrichments,
        temptations,
    ):
        scored_items.append({
            "recipe_id": rid,
            "score": float(score_val),
            "p_choose": float(p_val),
            "enrichment": float(enr_val),
            "temptation": float(temp_val),
            "cold_start": cold_start,
        })

    scored_items.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return scored_items[:top_n]