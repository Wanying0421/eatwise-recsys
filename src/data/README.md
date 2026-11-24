# Data pipeline

Owner: Data Engineer. Builds everything the model, the evaluation package and the API read.

## Quick start

```bash
pip install -r requirements.txt            # needs pyarrow for parquet
python -m src.data.preprocess              # data/raw -> data/processed (prints the data report)
python -m src.data.db                      # create data/eatwise.db and load the recipes
pytest src/data
```

**Raw data** (not in git, `data/` is ignored): put the Kaggle Food.com files in `data/raw/`. Either
`RAW_recipes.csv` + `RAW_interactions.csv` (*Food.com Recipes and User Interactions*, the one we use) or
`recipes.csv` + `reviews.csv` (*Food.com Recipes and Reviews*). The loader picks whichever is present.

With `RAW_recipes.csv`, nutrition is given in % daily value. It is converted to g/mg with the reference values in
`preprocess.DAILY_VALUES`. That dataset has **no fiber**, so the score uses calories, saturated fat, sugar, sodium and
protein. Ratings of 0 (a review without stars) are dropped.

Dev run on a slice of the reviews: `python -m src.data.preprocess --max-reviews 200000 --catalog-size 0`.

## Files written to `data/processed/`

| File | Content |
|---|---|
| `recipes.parquet` | The **platform catalog**: `recipe_id`, `title`, `ingredients` and `tags` (lists), `minutes`, per-serving nutrients, `enrichment_<goal>` for `balanced`, `weight_loss`, `muscle_gain`, `low_sodium` (in [0, 1]; `enrichment` = balanced), `n_ratings` (training-period ratings only), `in_onboarding_pool` |
| `ratings.parquet` | `user_id`, `recipe_id`, `rating` (1-5), `timestamp`, `in_catalog`, `split` (`train` / `val` / `test`) |
| `ratings.csv` | The same without `in_catalog` and `split` (what `src/eval` reads) |
| `nutrition_bounds.json` | Scaling bounds for the score. Reuse at serving time so live users get comparable scores |
| `cheat_meals.json` | Cheat-meal presets with their enrichment (the E[u(o)] used by the model) |
| `data_report.json` | Row counts after every cleaning step, outside-option share, enrichment quantiles |

## Decisions (change them here and in the report, not silently)

- **String IDs:** `r_<RecipeId>`, `u_<AuthorId>`. The mock API already uses this style.
- **One rating per (user, recipe):** the earliest is kept.
- **Users:** at least 25 ratings, counted after recipe cleaning.
- **Split:** temporal 70 / 15 / 15 over all kept ratings sorted by time. The cutoff dates are in `data_report.json` (`split_start`).
- **Catalog:** the 20,000 valid recipes most rated in the **training period**, frozen for validation and test (no leakage). Same for the onboarding pool (`--catalog-size`; 0 keeps all). Ratings of valid recipes outside the catalog stay in `ratings` with `in_catalog=False`; `simulate_clicks.py` turns them into `outside_option` rounds. Check `outside_option_share` in the report before training and agree on the target with the model team.
- **Enrichment:** one balanced score stored for every recipe; goal-specific scores for live users are stored as extra columns. Weights are placeholders in `nutrition.py`.
- **Cheat-meal nutrition values are rough estimates:** replace them with USDA FoodData Central figures and cite the source.

## Database (`db.py`)

Tables: `recipes`, `users` (`diet_goal`, `cheat_meal_type`, `restrictions`, `max_minutes`, `disliked_ingredients`), `events`.
Onboarding ratings are stored in `events` with `session_id = "onboarding"` (shown = chosen = the rated recipe); `get_onboarding_ratings(user_id)` returns them for `fit_new_user`. Drop those rows when you want consumption rounds only.
After a schema change, delete `data/eatwise.db` and run `python -m src.data.db` again.

Functions used by the API: `init_db`, `create_user`, `save_onboarding_ratings`, `get_onboarding_ratings`, `get_user`, `log_event`, `get_onboarding_pool`, `get_recipes`, `db_status`. `events_to_dataframe` exports the logged rounds for Algorithm 1 or a real-data check. Set `EATWISE_DB_URL` to use another database.

## Restrictions (`restrictions.py`)

`allowed(recipes_df, restrictions, max_minutes, disliked)` returns a boolean mask over the recipes. Use it in `predict()` and the API so that everyone filters the same way.

- `vegetarian`, `vegan`, `gluten_free`: Food.com tags.
- `nut_free`, `dairy_free`, `egg_free`, `shellfish_free`: whole-word matches in the ingredients. The matching errs towards excluding (peanut butter counts as dairy), which is the safe direction for an allergy.
- `max_minutes`: recipes with an unknown time (`minutes = 0`) are excluded.
- `disliked`: free words, matched in the ingredient names.
