# Dataset statistics (Q1)

Source: Kaggle *Food.com Recipes and User Interactions* (`RAW_recipes.csv`, `RAW_interactions.csv`).
Produced by `python -m src.data.preprocess` (defaults: users with >= 25 ratings, catalog of the 20,000 most-rated recipes).
Every number below is in `data/processed/data_report.json`.

## After cleaning

| | Value |
|---|---|
| Users (>= 25 ratings) | 5,095 (of 190,395) |
| Valid recipes | 223,198 |
| Recipes in the platform catalog | 20,000 |
| Recipes with at least one kept rating | 185,401 |
| Ratings | 654,735 |
| Ratings on catalog recipes | 323,866 (the other 50.5% become `outside_option` rounds) |
| Time range | 2000-09-12 to 2018-12-19 |
| Ratings per user | median 50, mean 128.5, max 7,437 |
| Density (users x rated recipes) | 0.069% |
| Rating distribution (1/2/3/4/5) | 0.4% / 0.9% / 3.7% / 19.0% / 76.1% |

## Rows dropped and why

| Step | Dropped | Reason |
|---|---:|---|
| Recipes | 231,637 | raw |
| Duplicate or missing id/title | 1 | |
| Missing nutrition | 0 | nutrition list not parseable |
| Extreme nutrition values | 8,438 | outside the plausible per-serving ranges in `nutrition.PLAUSIBLE_RANGES` (e.g. calories 10-3,500 kcal, sodium <= 8,000 mg) |
| **Recipes kept** | **223,198** | |
| Ratings | 1,132,367 | raw |
| No star rating | 60,847 | rating 0 = review text without stars |
| On dropped recipes | 35,019 | recipe removed above |
| Duplicate (user, recipe) | 0 | earliest kept |
| Users with < 25 ratings | 381,766 | 185,300 users removed |
| **Ratings kept** | **654,735** | |

## Notes for the report

- Ratings are very positive (95% are 4 or 5), so a rating is a weak signal of dislike. The choice (recipe vs `outside_option`) carries more information.
- Nutrition is per serving and was given in % daily value. It is converted to g/mg using the reference values in `preprocess.DAILY_VALUES`.
- The dataset has no fiber, so h_j(i) uses calories, saturated fat, sugar, sodium and protein. The goal weights in `src/data/nutrition.py` are placeholders.
