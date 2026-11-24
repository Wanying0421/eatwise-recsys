import tempfile
import pandas as pd
import torch
from src.data.db import create_user, get_engine, init_db, log_event
from src.model.model import EatWiseModel
from src.model.predict import _CACHE, predict


def test_predict_cases():
    _CACHE.clear()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_url = f"sqlite:///{tmpdir}/test.db"
        ckpt_path = f"{tmpdir}/ckpt.pt"
        recipes_path = f"{tmpdir}/recipes.parquet"

        init_db(db_url)

        recipes_df = pd.DataFrame([
            {
                "recipe_id": "r_1",
                "title": "Salad",
                "tags": ["vegetarian"],
                "ingredients": ["lettuce", "tomato"],
                "minutes": 10,
                "enrichment": 0.4,
                "enrichment_weight_loss": 0.9,
                "enrichment_muscle_gain": 0.2,
                "enrichment_low_sodium": 0.8,
            },
            {
                "recipe_id": "r_2",
                "title": "Chicken Bowl",
                "tags": [],
                "ingredients": ["chicken", "rice"],
                "minutes": 25,
                "enrichment": 0.5,
                "enrichment_weight_loss": 0.3,
                "enrichment_muscle_gain": 0.95,
                "enrichment_low_sodium": 0.4,
            },
            {
                "recipe_id": "r_3",
                "title": "Slow Stew",
                "tags": ["vegetarian"],
                "ingredients": ["lettuce", "mushroom"],
                "minutes": 90,
                "enrichment": 0.7,
                "enrichment_weight_loss": 0.7,
                "enrichment_muscle_gain": 0.5,
                "enrichment_low_sodium": 0.6,
            },
        ])
        recipes_df.to_parquet(recipes_path, index=False)

        model = EatWiseModel(num_users=2, num_recipes=3, embedding_dim=8)
        torch.save(
            {
                "num_users": 2,
                "num_recipes": 3,
                "embedding_dim": 8,
                "model_state_dict": model.state_dict(),
                "user_to_idx": {"u_known": 0, "u_profile": 1},
                "recipe_to_idx": {"r_1": 0, "r_2": 1, "r_3": 2},
                "recipe_enrichment_map": {0: 0.4, 1: 0.5, 2: 0.7},
                "default_outside_enrichment": 0.3,
            },
            ckpt_path,
        )

        assert predict("u_known", [], checkpoint_path=ckpt_path, db_url=db_url, recipes_path=recipes_path) == []

        unknown_rec_only = predict(
            "u_known",
            ["r_missing"],
            checkpoint_path=ckpt_path,
            db_url=db_url,
            recipes_path=recipes_path,
        )
        assert unknown_rec_only == []

        unknown_user_res = predict(
            "u_new",
            ["r_1", "r_2", "r_missing"],
            checkpoint_path=ckpt_path,
            db_url=db_url,
            recipes_path=recipes_path,
        )
        assert len(unknown_user_res) == 2
        assert all(item["cold_start"] is True for item in unknown_user_res)
        assert all(item["recipe_id"] != "r_missing" for item in unknown_user_res)

        create_user(
            diet_goal="weight_loss",
            cheat_meal_type="pizza",
            user_id="u_profile",
            restrictions=["vegetarian"],
            max_minutes=30,
            disliked_ingredients=["mushroom"],
            url=db_url,
        )
        log_event(
            user_id="u_profile",
            session_id="meal_1",
            shown_recipe_ids=["r_1", "r_2"],
            chosen_recipe_id="r_2",
            url=db_url,
        )

        filtered_res = predict(
            "u_profile",
            ["r_1", "r_2", "r_3"],
            checkpoint_path=ckpt_path,
            db_url=db_url,
            recipes_path=recipes_path,
        )
        assert [item["recipe_id"] for item in filtered_res] == ["r_1"]
        assert filtered_res[0]["cold_start"] is False

        get_engine(db_url).dispose()
        print("All predict() profile and edge-case tests passed!")


if __name__ == "__main__":
    test_predict_cases()
