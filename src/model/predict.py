import os
import torch
from src.model.model import EatWiseModel

_CACHE = {}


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

    # Extra row = the "average user", used for users the model has never seen
    # (e.g. new users from /onboard) instead of silently reusing user 0.
    with torch.no_grad():
        for name in ("user_enrichment", "user_temptation", "lambda_f_raw", "lambda_c_raw"):
            w = getattr(model, name).weight
            setattr(model, name, torch.nn.Embedding.from_pretrained(torch.cat([w, w.mean(0, keepdim=True)]), freeze=True))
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


def predict(user_id, candidate_recipe_ids, context=None, top_n=10, checkpoint_path="models/best_model.pt"):
    if not candidate_recipe_ids:
        return []

    bundle = load_trained_model(checkpoint_path=checkpoint_path)
    model = bundle["model"]
    device = bundle["device"]
    user_to_idx = bundle["user_to_idx"]
    recipe_to_idx = bundle["recipe_to_idx"]
    recipe_enrichment_map = bundle["recipe_enrichment_map"]
    default_outside = bundle["default_outside_enrichment"]

    # Unknown recipes are skipped (never mapped to recipe 0).
    candidate_recipe_ids = [rid for rid in candidate_recipe_ids if rid in recipe_to_idx]
    if not candidate_recipe_ids:
        return []
    cold_start = user_id not in user_to_idx
    u_idx_val = bundle["mean_user_idx"] if cold_start else user_to_idx[user_id]
    n_candidates = len(candidate_recipe_ids)

    user_tensor = torch.full((n_candidates,), int(u_idx_val), dtype=torch.long, device=device)
    recipe_indices_list = [int(recipe_to_idx[rid]) for rid in candidate_recipe_ids]
    recipe_tensor = torch.tensor(recipe_indices_list, dtype=torch.long, device=device)

    nutr_list = [float(recipe_enrichment_map.get(r_idx, 0.0)) for r_idx in recipe_indices_list]
    nutr_tensor = torch.tensor(nutr_list, dtype=torch.float32, device=device)

    outside_val = default_outside
    if isinstance(context, dict) and "outside_enrichment" in context and context["outside_enrichment"] is not None:
        outside_val = float(context["outside_enrichment"])
    outside_tensor = torch.full((n_candidates,), outside_val, dtype=torch.float32, device=device)

    with torch.no_grad():
        outputs = model(user_tensor, recipe_tensor, nutr_tensor, outside_tensor)

    scores = outputs["expected_enrichment"].detach().cpu().tolist()
    p_chooses = outputs["p_choose"].detach().cpu().tolist()
    enrichments = outputs["enrichment"].detach().cpu().tolist()
    temptations = outputs["temptation"].detach().cpu().tolist()

    scored_items = []
    for rid, score_val, p_val, enr_val, temp_val in zip(
        candidate_recipe_ids, scores, p_chooses, enrichments, temptations
    ):
        scored_items.append({
            "recipe_id": rid,
            "score": float(score_val),
            "p_choose": float(p_val),
            "enrichment": float(enr_val),
            "temptation": float(temp_val),
            "cold_start": cold_start,
        })

    scored_items.sort(key=lambda x: x["score"], reverse=True)
    return scored_items[:top_n]