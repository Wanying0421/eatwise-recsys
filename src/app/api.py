from src.data.restrictions import RESTRICTIONS
from pathlib import Path
import json
import os
from datetime import UTC, datetime
from typing import Literal

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.data import db


@asynccontextmanager
async def lifespan(application: FastAPI):
    db.init_db()
    application.state.model_ready = False
    if not MOCK_MODE:
        from src.model.predict import load_trained_model, predict

        bundle = load_trained_model()
        # Score every catalog recipe that has a trained embedding.
        with db.get_engine().connect() as connection:
            rows = connection.execute(select(db.recipes.c.recipe_id, db.recipes.c.title))
            titles = {row.recipe_id: row.title for row in rows if row.recipe_id in bundle["recipe_to_idx"]}
        if not titles:
            raise RuntimeError("No trained recipes found in SQLite. Run python -m src.data.db first.")
        application.state.recipe_titles = titles
        application.state.candidate_recipe_ids = list(titles)
        application.state.predict = predict
        application.state.model_ready = True
    yield


app = FastAPI(title="EatWise API", lifespan=lifespan)
MOCK_MODE = os.getenv("EATWISE_MOCK", "1") == "1"

# Mock scores represent expected consumed enrichment, not choice probabilities.
MOCK_RECOMMENDATIONS = [
    {
        "recipe_id": "r_456",
        "title": "Chicken and veggie wrap",
        "score": 0.7368,
        "p_choose": 0.78,
        "enrichment": 0.86,
        "health_score": 0.86,
        "temptation": 0.70,
    },
    {
        "recipe_id": "r_457",
        "title": "Chickpea and roasted vegetable bowl",
        "score": 0.65,
        "p_choose": 0.70,
        "enrichment": 0.80,
        "health_score": 0.80,
        "temptation": 0.63,
    },
    {
        "recipe_id": "r_458",
        "title": "Lemon and lentil soup",
        "score": 0.531,
        "p_choose": 0.55,
        "enrichment": 0.72,
        "health_score": 0.72,
        "temptation": 0.54,
    },
]


class InitialRating(BaseModel):
    recipe_id: str
    rating: int = Field(ge=1, le=5)


class OnboardRequest(BaseModel):
    diet_goal: Literal[
        "weight_loss", "muscle_gain", "low_sodium", "balanced"
    ]
    cheat_meal_type: str
    initial_ratings: list[InitialRating] = Field(
        min_length=10, max_length=20
    )
    restrictions: list[str] = Field(default_factory=list)
    max_minutes: int | None = Field(default=None, ge=1)
    disliked_ingredients: list[str] = Field(default_factory=list)


class InteractionRequest(BaseModel):
    user_id: str
    session_id: str
    shown_recipe_ids: list[str] = Field(min_length=1)
    chosen_recipe_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cheat_meal_type: str | None = None
    rating: int | None = Field(default=None, ge=1, le=5)
    context: dict | None = None


@app.post("/onboard")
def onboard(profile: OnboardRequest) -> dict:
    unknown = set(profile.restrictions) - set(RESTRICTIONS)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown restrictions: {sorted(unknown)}",
        )

    rated_ids = [item.recipe_id for item in profile.initial_ratings]
    if len(rated_ids) != len(set(rated_ids)):
        raise HTTPException(
            status_code=422,
            detail="Rate each recipe only once.",
        )

    try:
        user_id = db.create_user(
            diet_goal=profile.diet_goal,
            cheat_meal_type=profile.cheat_meal_type,
            restrictions=profile.restrictions,
            max_minutes=profile.max_minutes,
            disliked_ingredients=profile.disliked_ingredients,
        )
        db.save_onboarding_ratings(user_id, profile.initial_ratings)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    return {
        "user_id": user_id,
        "diet_goal": profile.diet_goal,
        "cheat_meal_type": profile.cheat_meal_type,
        "restrictions": profile.restrictions,
        "max_minutes": profile.max_minutes,
        "disliked_ingredients": profile.disliked_ingredients,
        "mock": False,
        "stored": True,
    }


@app.get("/recommend")
def recommend(user_id: str = Query(min_length=1), n: int = Query(10, ge=1)) -> dict:
    # A declared recipe choice is excluded only for the user who chose it.
    with db.get_engine().connect() as connection:
        eaten_ids = set(connection.execute(
            select(db.events.c.chosen_recipe_id).where(
                db.events.c.user_id == user_id,
                db.events.c.chosen_recipe_id != "outside_option",
                db.events.c.session_id != db.ONBOARDING_SESSION,
            )
        ).scalars())

    if MOCK_MODE:
        return {
            "user_id": user_id,
            "mock": True,
            "diet_goal": "balanced",
            "recommendations": [r for r in MOCK_RECOMMENDATIONS if r["recipe_id"] not in eaten_ids][:n],
        }

    profile = db.get_user(user_id)
    diet_goal = profile["diet_goal"] if profile else "balanced"
    candidate_ids = [rid for rid in app.state.candidate_recipe_ids if rid not in eaten_ids]
    predictions = app.state.predict(
        user_id=user_id,
        candidate_recipe_ids=candidate_ids,
        top_n=n,
    )
    details = {r["recipe_id"]: r for r in db.get_recipes(p["recipe_id"] for p in predictions)}
    health_column = "enrichment" if diet_goal == "balanced" else f"enrichment_{diet_goal}"
    recommendations = [
        {
            **prediction,
            "title": app.state.recipe_titles[prediction["recipe_id"]],
            # The nutrition anchor h(i) is distinct from learned enrichment u(i).
            "health_score": details[prediction["recipe_id"]].get(health_column),
        }
        for prediction in predictions
    ]
    return {
        "user_id": user_id,
        "mock": False,
        "diet_goal": diet_goal,
        "cheat_meal_type": profile.get("cheat_meal_type") if profile else None,
        "recommendations": recommendations,
    }


@app.post("/log_interaction")
def log_interaction(event: InteractionRequest) -> dict:
    try:
        event_id = db.log_event(**event.model_dump())
    except db.UserNotFoundError:
        raise HTTPException(status_code=404, detail=f"Unknown user_id {event.user_id!r}: call /onboard first.")
    except ValueError as error:  # chosen_recipe_id not shown and not 'outside_option'
        raise HTTPException(status_code=422, detail=str(error))
    return {"session_id": event.session_id, "event_id": event_id, "mock": False, "stored": True}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "mock": MOCK_MODE,
        "database": db.db_status()["database"],
        "model": "mock" if MOCK_MODE else ("loaded" if app.state.model_ready else "not_loaded"),
    }



@app.get("/recipe-details")
def recipe_details(recipe_ids: list[str] = Query(...)) -> dict:
    if len(recipe_ids) > 50:
        raise HTTPException(status_code=422, detail="Request at most 50 recipe IDs.")
    return {"recipes": db.get_recipes(recipe_ids)}


ONBOARDING_MEALS_PATH = Path("data/processed/cheat_meals.json")


@app.get("/onboarding-options")
def onboarding_options() -> dict:
    if not ONBOARDING_MEALS_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Processed cheat-meal data is missing.",
        )

    meals = json.loads(
        ONBOARDING_MEALS_PATH.read_text(encoding="utf-8-sig")
    )
    pool = db.get_onboarding_pool(n=10, seed=0)

    if len(pool) < 10:
        raise HTTPException(
            status_code=503,
            detail="Load the recipe catalogue before onboarding.",
        )

    return {
        "recipes": pool,
        "cheat_meals": meals,
        "restrictions": list(RESTRICTIONS),
    }

from src.app.recipe_library_api import router as recipe_library_router
app.include_router(recipe_library_router)
