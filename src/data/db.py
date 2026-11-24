"""SQLite database layer for EatWise (SQLAlchemy 2.x Core).

Tables: recipes, users, events. Onboarding ratings are events too (session_id "onboarding").
The `events` table is the one in the plan:
    events(user_id, session_id, ts, shown_recipe_ids, chosen_recipe_id | 'outside_option',
           cheat_meal_type, rating, context)

The database file defaults to data/eatwise.db (git-ignored). Override with the
EATWISE_DB_URL environment variable, e.g. a PostgreSQL URL for a cloud deployment.
Timestamps are stored as naive UTC.

Typical wiring in src/app/api.py (Systems Engineer):
    init_db()                                    # at start-up
    user_id = create_user(goal, cheat_meal)      # POST /onboard
    save_onboarding_ratings(user_id, ratings)
    log_event(user_id, session_id, shown, chosen, ...)   # POST /log_interaction
    db_status()                                  # GET /health

Command line:
    python -m src.data.db --recipes data/processed/recipes.parquet   # create tables, load recipes
"""
from __future__ import annotations

import argparse
import os
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, MetaData,
                        String, Table, create_engine, delete, func, insert, select)
from sqlalchemy.engine import Engine

from .restrictions import RESTRICTIONS

OUTSIDE_OPTION = "outside_option"
DIET_GOALS = ("weight_loss", "muscle_gain", "low_sodium", "balanced")
DEFAULT_DB_URL = "sqlite:///data/eatwise.db"

metadata = MetaData()

recipes = Table(
    "recipes", metadata,
    Column("recipe_id", String, primary_key=True),
    Column("title", String, nullable=False),
    Column("category", String),
    Column("ingredients", JSON),
    Column("servings", Float),
    Column("calories", Float), Column("fat", Float), Column("saturated_fat", Float),
    Column("cholesterol", Float), Column("sodium", Float), Column("carbohydrates", Float),
    Column("fiber", Float), Column("sugar", Float), Column("protein", Float),
    Column("enrichment", Float, nullable=False),
    Column("enrichment_weight_loss", Float), Column("enrichment_muscle_gain", Float),
    Column("enrichment_low_sodium", Float), Column("enrichment_balanced", Float),
    Column("tags", JSON), Column("minutes", Integer),
    Column("n_ratings", Integer, default=0),
    Column("in_onboarding_pool", Boolean, default=False),
)

users = Table(
    "users", metadata,
    Column("user_id", String, primary_key=True),
    Column("diet_goal", String, nullable=False),
    Column("cheat_meal_type", String),
    Column("restrictions", JSON),            # list of src.data.restrictions.RESTRICTIONS
    Column("max_minutes", Integer),          # None = no time limit
    Column("disliked_ingredients", JSON),    # list of words, matched in ingredient names
    Column("created_at", DateTime, nullable=False),
)

ONBOARDING_SESSION = "onboarding"  # events with this session_id are the initial ratings, not consumption rounds

events = Table(
    "events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", String, ForeignKey("users.user_id"), nullable=False, index=True),
    Column("session_id", String, nullable=False, index=True),
    Column("ts", DateTime, nullable=False),
    Column("shown_recipe_ids", JSON, nullable=False),
    Column("chosen_recipe_id", String, nullable=False),
    Column("cheat_meal_type", String),
    Column("rating", Integer),
    Column("context", JSON),
)


class UserNotFoundError(LookupError):
    """The user_id is not in the users table (the API should answer 404)."""


# --------------------------------------------------------------------------- engine
_engines: dict[str, Engine] = {}


def get_engine(url: str | None = None) -> Engine:
    url = url or os.getenv("EATWISE_DB_URL", DEFAULT_DB_URL)
    if url not in _engines:
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}  # FastAPI uses worker threads
            path = url.split("///", 1)[-1]
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        _engines[url] = create_engine(url, **kwargs)
    return _engines[url]


def init_db(url: str | None = None) -> Engine:
    """Create the tables if they do not exist. Safe to call at every start-up."""
    engine = get_engine(url)
    metadata.create_all(engine)
    return engine


# --------------------------------------------------------------------------- helpers
def _utc_naive(ts: datetime | None = None) -> datetime:
    if ts is None:
        return datetime.now(timezone.utc).replace(tzinfo=None)
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def _clean(value: Any) -> Any:
    """Make a pandas/numpy value safe for the database (NaN -> None, arrays -> lists)."""
    if isinstance(value, np.ndarray):
        return [str(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


def _rows(result) -> list[dict]:
    return [dict(row._mapping) for row in result]


# --------------------------------------------------------------------------- recipes
def load_recipes(source: str | Path | pd.DataFrame, url: str | None = None, chunk_size: int = 5000) -> int:
    """Replace the recipes table with the contents of recipes.parquet (or a DataFrame)."""
    df = pd.read_parquet(source) if not isinstance(source, pd.DataFrame) else source
    columns = [c.name for c in recipes.columns if c.name in df.columns]
    records = [{c: _clean(v) for c, v in rec.items()} for rec in df[columns].to_dict("records")]
    engine = init_db(url)
    with engine.begin() as conn:
        conn.execute(delete(recipes))
        for start in range(0, len(records), chunk_size):
            conn.execute(insert(recipes), records[start:start + chunk_size])
    return len(records)


def get_recipes(recipe_ids: Iterable[str], url: str | None = None) -> list[dict]:
    """Recipes for the given IDs, in the same order. Unknown IDs are skipped."""
    ids = list(recipe_ids)
    if not ids:
        return []
    with get_engine(url).connect() as conn:
        found = {r["recipe_id"]: r for r in _rows(conn.execute(select(recipes).where(recipes.c.recipe_id.in_(ids))))}
    return [found[i] for i in ids if i in found]


def get_onboarding_pool(n: int = 20, seed: int | None = None, url: str | None = None) -> list[dict]:
    """Recipes to show during onboarding (popular, spread over low/medium/high enrichment)."""
    with get_engine(url).connect() as conn:
        pool = _rows(conn.execute(select(recipes).where(recipes.c.in_onboarding_pool.is_(True))))
        if not pool:  # pool not built: fall back to the most-rated recipes
            pool = _rows(conn.execute(select(recipes).order_by(recipes.c.n_ratings.desc()).limit(max(n, 1))))
    random.Random(seed).shuffle(pool)
    return pool[:n]


# --------------------------------------------------------------------------- users
def create_user(diet_goal: str, cheat_meal_type: str | None = None, user_id: str | None = None,
                restrictions: Iterable[str] = (), max_minutes: int | None = None,
                disliked_ingredients: Iterable[str] = (), url: str | None = None) -> str:
    if diet_goal not in DIET_GOALS:
        raise ValueError(f"diet_goal must be one of {DIET_GOALS}")
    restrictions = list(restrictions)
    if set(restrictions) - set(RESTRICTIONS):
        raise ValueError(f"restrictions must be among {RESTRICTIONS}")
    if max_minutes is not None and int(max_minutes) <= 0:
        raise ValueError("max_minutes must be positive")
    user_id = user_id or uuid.uuid4().hex
    with get_engine(url).begin() as conn:
        conn.execute(insert(users).values(
            user_id=user_id, diet_goal=diet_goal, cheat_meal_type=cheat_meal_type, restrictions=restrictions,
            max_minutes=None if max_minutes is None else int(max_minutes),
            disliked_ingredients=[str(w) for w in disliked_ingredients], created_at=_utc_naive()))
    return user_id


def get_user(user_id: str, url: str | None = None) -> dict | None:
    with get_engine(url).connect() as conn:
        rows = _rows(conn.execute(select(users).where(users.c.user_id == user_id)))
    return rows[0] if rows else None


def _require_user(conn, user_id: str) -> None:
    if conn.execute(select(users.c.user_id).where(users.c.user_id == user_id)).first() is None:
        raise UserNotFoundError(user_id)


def save_onboarding_ratings(user_id: str, ratings: Iterable[Any], url: str | None = None) -> int:
    """Store the initial ratings as events (session_id "onboarding", shown = chosen = the rated recipe).

    Items are dicts {"recipe_id", "rating"} or objects with those attributes.
    """
    now = _utc_naive()
    records = []
    for item in ratings:
        recipe_id = item["recipe_id"] if isinstance(item, dict) else item.recipe_id
        rating = item["rating"] if isinstance(item, dict) else item.rating
        if not 1 <= int(rating) <= 5:
            raise ValueError(f"rating must be between 1 and 5, got {rating}")
        records.append({"user_id": user_id, "session_id": ONBOARDING_SESSION, "ts": now, "shown_recipe_ids": [recipe_id],
                        "chosen_recipe_id": recipe_id, "rating": int(rating), "context": {"source": "onboarding"}})
    if len({r["chosen_recipe_id"] for r in records}) < len(records):
        raise ValueError("each recipe can be rated only once during onboarding")
    with get_engine(url).begin() as conn:
        _require_user(conn, user_id)
        if records:
            conn.execute(insert(events), records)
    return len(records)


def get_onboarding_ratings(user_id: str, url: str | None = None) -> list[dict]:
    """The user's initial ratings [{"recipe_id", "rating", "ts"}] (input of fit_new_user)."""
    query = (select(events.c.chosen_recipe_id.label("recipe_id"), events.c.rating, events.c.ts)
             .where(events.c.user_id == user_id, events.c.session_id == ONBOARDING_SESSION).order_by(events.c.id))
    with get_engine(url).connect() as conn:
        return _rows(conn.execute(query))


# --------------------------------------------------------------------------- events
def log_event(user_id: str, session_id: str, shown_recipe_ids: list[str], chosen_recipe_id: str,
              ts: datetime | None = None, cheat_meal_type: str | None = None, rating: int | None = None,
              context: dict | None = None, strict: bool = True, url: str | None = None) -> int:
    """Store one consumption round and return its id.

    chosen_recipe_id is one of the shown recipes or 'outside_option' (the user ate
    something else). With strict=True other values raise ValueError.
    """
    shown = [str(r) for r in shown_recipe_ids]
    if not shown:
        raise ValueError("shown_recipe_ids must not be empty")
    if strict and chosen_recipe_id != OUTSIDE_OPTION and chosen_recipe_id not in shown:
        raise ValueError("chosen_recipe_id must be one of shown_recipe_ids or 'outside_option'")
    if rating is not None and not 1 <= int(rating) <= 5:
        raise ValueError(f"rating must be between 1 and 5, got {rating}")
    with get_engine(url).begin() as conn:
        _require_user(conn, user_id)
        result = conn.execute(insert(events).values(
            user_id=user_id, session_id=session_id, ts=_utc_naive(ts), shown_recipe_ids=shown,
            chosen_recipe_id=chosen_recipe_id, cheat_meal_type=cheat_meal_type,
            rating=None if rating is None else int(rating), context=context))
    return int(result.inserted_primary_key[0])


def events_to_dataframe(url: str | None = None) -> pd.DataFrame:
    """All logged events, ready for Algorithm 1 or for a real-data check.

    Includes the onboarding ratings (session_id "onboarding"): drop them for consumption rounds.
    """
    with get_engine(url).connect() as conn:
        rows = _rows(conn.execute(select(events).order_by(events.c.ts, events.c.id)))
    return pd.DataFrame(rows, columns=[c.name for c in events.columns])


# --------------------------------------------------------------------------- health
def db_status(url: str | None = None) -> dict:
    """For GET /health: {"database": "connected", "recipes": n, "users": n, "events": n}."""
    try:
        with get_engine(url).connect() as conn:
            counts = {t.name: int(conn.execute(select(func.count()).select_from(t)).scalar_one())
                      for t in (recipes, users, events)}
        return {"database": "connected", **counts}
    except Exception as error:  # report, never crash the health endpoint
        return {"database": "not_connected", "detail": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the EatWise database and load recipes.")
    parser.add_argument("--recipes", type=Path, default=Path("data/processed/recipes.parquet"))
    parser.add_argument("--url", default=None, help="database URL (default: EATWISE_DB_URL or data/eatwise.db)")
    args = parser.parse_args()
    init_db(args.url)
    if args.recipes.exists():
        print(f"Loaded {load_recipes(args.recipes, args.url)} recipes.")
    else:
        print(f"Tables created. {args.recipes} not found: run `python -m src.data.preprocess` first.")
    print(db_status(args.url))


if __name__ == "__main__":
    main()
