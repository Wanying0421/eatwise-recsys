# EatWise: recommending what you will actually eat

EatWise is a recipe recommender built on *Recommendation and Temptation* (RecSys '25).
Most recommenders rank by what users click. EatWise instead ranks by how much nutrition you will **actually eat**,
because the healthiest recipe is useless if you skip it and order your usual pizza.

Each recipe has two learned scores:

- **Enrichment** `u = h + a·x`: how good it is for your diet goal. `h` is a nutrition anchor computed from the recipe's nutrients.
- **Temptation** `v = b·y`: how much you want to eat it.

You choose a recipe with probability `P = Φ((C − μ) / σ)`, where `C = λC·u + (1 − λC)·v` and `λC < λF`.
Otherwise you take your **outside option**, your usual cheat meal.
Theorem 1 ranks recipes by expected consumed enrichment:

```
score(i) = P(i) · u(i) + (1 − P(i)) · E[u(outside)]
```

Every user gets a **profile**:

- diet goal: balanced, weight loss, muscle gain or low sodium
- usual cheat meal
- restrictions and maximum cooking time
- 10 onboarding ratings

A new user is personalized by `fit_new_user`, which fine-tunes only that user's parameters on the onboarding ratings. So two users never see the same list.

## Results

Data: Food.com, 654,735 ratings from 5,095 users. The catalog is the 20,000 most-rated recipes.
The train / validation / test split is temporal (cut-offs 2009-11-10 and 2011-07-12), so there is no leakage.

**Simulation**: 500 users, 25 warm-up rounds then 50 rounds, 5 seeds.

| Policy | Enrichment eaten | Cheat-meal rounds |
|---|---|---|
| **EatWise** | **182.4** | 11.9 % |
| Ratings-based | 178.7 | 11.5 % |
| Click-based | 171.6 | 10.3 % |
| Most-popular | 153.7 | 16.0 % |
| Random | 51.5 | 77.5 % |

EatWise users eat **+19 % more nutrition** than with most-popular, and choose their cheat meal less often (11.9 % vs 16.0 %).

**Offline ranking**: 2,404 test users.

| Method | NDCG@10 | Recall@20 | Coverage@10 | Personalization@10 |
|---|---|---|---|---|
| Most-popular | **0.0201** | **0.0370** | 0.0020 | 0.215 |
| **EatWise** | 0.0145 | 0.0204 | **0.0173** | **0.514** |
| No outside option | 0.0140 | 0.0191 | 0.0111 | 0.398 |
| No temptation | 0.0140 | 0.0191 | 0.0111 | 0.398 |

- **Accuracy:** most-popular is still more accurate on this very popularity-skewed dataset.
- **Diversity:** EatWise recommends 8.6× more distinct recipes and is 2.4× more personalized.
- **Ablations:** both ablations reduce Theorem 1 to ranking by enrichment `u` alone, so their lists are nearly identical (99.7 % of users).

Full tables are in `docs/results/`.

## Run the demo (about 10 minutes)

You need Python 3.11 and the Kaggle dataset
[Food.com Recipes and User Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions).
The trained model `models/best_model.pt` is already in the repository, so **no training is needed**.

**1. Install the dependencies.**

```bash
python -m pip install -r requirements.txt
```

**2. Build the data and the database.**

Put `RAW_recipes.csv` and `RAW_interactions.csv` in `data/raw/`, then run:

```bash
python -m src.data.preprocess    # data/raw -> data/processed (a few minutes)
python -m src.data.db            # creates data/eatwise.db with the 20,000 recipes
```

**3. Start the API.** Keep this terminal open.

Git Bash, macOS or Linux:

```bash
EATWISE_MOCK=0 python -m uvicorn src.app.api:app --port 8000
```

Windows PowerShell:

```powershell
$env:EATWISE_MOCK="0"; python -m uvicorn src.app.api:app --port 8000
```

Check that it works: <http://localhost:8000/health> should show `"model": "loaded"`.

**4. Start the app** in a second terminal, from the repository root:

```bash
python -m streamlit run src/app/streamlit_app.py
```

Then open <http://localhost:8501>. Click **Create my profile**, choose a goal and a cheat meal, rate 10 recipes and get your recommendations. The **Recipes** tab searches the whole catalogue; **Saved recipes** keeps your favourites.

Without data or a model, `EATWISE_MOCK=1` (the default) serves fixed example recommendations, so the UI can still be tried.

**5. Run the tests.**

```bash
python -m pytest -q
```

## Reproduce the results

```bash
# Train. reg 0.01 was chosen on validation loss.
# Writes models/ (checkpoint, loss curve, world.npz) and preds/.
python -m src.model.train --dim 32 --lr 0.001 --batch-size 1024 --epochs 15 --patience 3 --seed 42 --reg 0.01

# Offline ranking metrics
python -m src.eval.run_eval --ratings data/processed/ratings.csv --recipes data/processed/recipes.parquet \
  --split data/processed/split.json \
  --predictions eatwise=preds/full.json --predictions no_outside=preds/no_outside.json \
  --predictions no_temptation=preds/no_temptation.json --out docs/results/ranking.json

# Simulation
python -m src.eval.run_simulation --out docs/results/simulation.json
```

The best run stopped early after 11 epochs, with a validation loss of 0.667.
It learned λC = 0.28 < λF = 0.57, and λC < λF holds for 100 % of users.

## Repository structure

| Folder | Content | Owner |
|---|---|---|
| `src/data/` | Food.com cleaning, nutrition scores, temporal split, catalog, SQLite database, dietary restrictions | Alban VILLAIN |
| `src/model/model.py`, `train.py` | Model, Algorithm 1 losses (click + rating), training with early stopping | Hicham RKAIBI, Nouha SANTIR |
| `src/model/predict.py` | Profile-aware Theorem 1 ranking, restriction filters, `fit_new_user` for new users | Nouha SANTIR, Hicham RKAIBI |
| `src/app/` | FastAPI backend (`/onboarding-options`, `/onboard`, `/recommend`, `/log_interaction`, `/catalog`, `/saved-recipes`) and Streamlit app with onboarding, recipe catalogue and favourites | Laroche NGWA NGOH |
| `src/eval/` | Shared split, metrics, baselines, offline evaluation, simulation, qualitative check | Wanying XIONG |
| `docs/` | Results, data statistics, branding (flyer, poster, logo) | All |

`data/`, `preds/` and the other files in `models/` are generated and not tracked in git.

## Team

- Wanying XIONG: project lead and evaluation
- Alban VILLAIN: data engineer
- Hicham RKAIBI: lead ML engineer
- Nouha SANTIR: ML engineer
- Laroche NGWA NGOH: systems engineer
