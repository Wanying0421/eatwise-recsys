import os
from datetime import UTC, datetime
from typing import Literal

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.data import db


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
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
        "temptation": 0.70,
    },
    {
        "recipe_id": "r_457",
        "title": "Chickpea and roasted vegetable bowl",
        "score": 0.65,
        "p_choose": 0.70,
        "enrichment": 0.80,
        "temptation": 0.63,
    },
    {
        "recipe_id": "r_458",
        "title": "Lemon and lentil soup",
        "score": 0.531,
        "p_choose": 0.55,
        "enrichment": 0.72,
        "temptation": 0.54,
    },
]


class InitialRating(BaseModel):
    recipe_id: str
    rating: int = Field(ge=1, le=5)


class OnboardRequest(BaseModel):
    diet_goal: Literal["weight_loss", "muscle_gain", "low_sodium", "balanced"]
    cheat_meal_type: str
    initial_ratings: list[InitialRating] = Field(min_length=10, max_length=20)


class InteractionRequest(BaseModel):
    user_id: str
    session_id: str
    shown_recipe_ids: list[str] = Field(min_length=1)
    chosen_recipe_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cheat_meal_type: str | None = None
    rating: int | None = Field(default=None, ge=1, le=5)
    context: dict | None = None


def require_mock_mode() -> None:
    if not MOCK_MODE:
        raise HTTPException(status_code=503, detail="Live services are not connected yet.")


@app.post("/onboard")
def onboard(profile: OnboardRequest) -> dict:
    user_id = db.create_user(profile.diet_goal, profile.cheat_meal_type)
    db.save_onboarding_ratings(user_id, profile.initial_ratings)
    return {"user_id": user_id, "diet_goal": profile.diet_goal, "mock": False, "stored": True}


@app.get("/recommend")
def recommend(user_id: str = Query(min_length=1), n: int = Query(10, ge=1)) -> dict:
    require_mock_mode()
    return {"user_id": user_id, "mock": True, "recommendations": MOCK_RECOMMENDATIONS[:n]}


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
        "model": "mock" if MOCK_MODE else "not_connected",
    }
