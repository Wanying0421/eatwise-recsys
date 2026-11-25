import importlib

import torch

from src.model.model import EatWiseModel


predict_module = importlib.import_module("src.model.predict")


def test_new_users_get_different_recommendations_without_changing_recipes(
    monkeypatch,
):
    torch.manual_seed(42)

    model = EatWiseModel(
        num_users=2,
        num_recipes=4,
        embedding_dim=8,
    )

    # Make the model deterministic and easy to test.
    with torch.no_grad():
        model.user_enrichment.weight.zero_()
        model.user_temptation.weight.zero_()
        model.lambda_f_raw.weight.zero_()
        model.lambda_c_raw.weight.zero_()

        model.recipe_enrichment.weight.zero_()
        model.recipe_enrichment.weight[:, 0] = torch.tensor(
            [1.0, 1.0, -1.0, -1.0]
        )

        model.recipe_temptation.weight.zero_()

    bundle = {
        "model": model,
        "device": torch.device("cpu"),
        "recipe_to_idx": {
            "recipe_0": 0,
            "recipe_1": 1,
            "recipe_2": 2,
            "recipe_3": 3,
        },
        "recipe_enrichment_map": {
            0: 0.0,
            1: 0.0,
            2: 0.0,
            3: 0.0,
        },
        "default_outside_enrichment": 0.0,
        "mean_user_idx": 1,
    }

    ratings_by_user = {
        "user_a": [
            {"recipe_id": "recipe_0", "rating": 5.0},
            {"recipe_id": "recipe_1", "rating": 5.0},
            {"recipe_id": "recipe_2", "rating": 1.0},
            {"recipe_id": "recipe_3", "rating": 1.0},
        ],
        "user_b": [
            {"recipe_id": "recipe_0", "rating": 1.0},
            {"recipe_id": "recipe_1", "rating": 1.0},
            {"recipe_id": "recipe_2", "rating": 5.0},
            {"recipe_id": "recipe_3", "rating": 5.0},
        ],
    }

    def fake_get_onboarding_ratings(user_id, url=None):
        return ratings_by_user[user_id]

    monkeypatch.setattr(
        predict_module,
        "get_onboarding_ratings",
        fake_get_onboarding_ratings,
    )

    original_recipe_enrichment = model.recipe_enrichment.weight.detach().clone()
    original_recipe_temptation = model.recipe_temptation.weight.detach().clone()

    personalized_a = predict_module.fit_new_user(
        bundle, "user_a", epochs=300, lr=0.05
    )
    personalized_b = predict_module.fit_new_user(
        bundle, "user_b", epochs=300, lr=0.05
    )

    assert personalized_a is not None
    assert personalized_b is not None

    recipe_ids = torch.arange(4)
    user_ids = torch.full_like(recipe_ids, bundle["mean_user_idx"])
    nutrition_scores = torch.zeros(4)
    outside = torch.zeros(4)

    def get_top_recipes(personalized_model):
        with torch.no_grad():
            output = personalized_model(
                user_ids,
                recipe_ids,
                nutrition_scores,
                outside,
                ignore_outside_option=True,
            )

        return torch.argsort(
            output["choice_score"],
            descending=True,
        )[:2].tolist()

    top_a = get_top_recipes(personalized_a)
    top_b = get_top_recipes(personalized_b)

    assert top_a != top_b

    # Recipe embeddings must not be modified during personalization.
    assert torch.equal(
        personalized_a.recipe_enrichment.weight,
        original_recipe_enrichment,
    )
    assert torch.equal(
        personalized_a.recipe_temptation.weight,
        original_recipe_temptation,
    )
    assert torch.equal(
        personalized_b.recipe_enrichment.weight,
        original_recipe_enrichment,
    )
    assert torch.equal(
        personalized_b.recipe_temptation.weight,
        original_recipe_temptation,
    )
