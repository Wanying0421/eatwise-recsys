"""Recipe browsing and persistent bookmarks; these actions never create meal events."""
from datetime import datetime, timezone
from threading import Lock

from fastapi import APIRouter, HTTPException, Query
import pandas as pd
from sqlalchemy import Column, DateTime, MetaData, String, Table, delete, insert, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from src.data import db
from src.data.restrictions import allowed


router = APIRouter(tags=["Recipe library"])
metadata = MetaData()
saved_recipes = Table(
    "saved_recipes", metadata,
    Column("user_id", String, primary_key=True),
    Column("recipe_id", String, primary_key=True),
    Column("saved_at", DateTime, nullable=False),
)
_ready = set()
_lock = Lock()


def _engine():
    engine = db.get_engine()
    with _lock:
        if engine not in _ready:
            metadata.create_all(engine)
            _ready.add(engine)
    return engine


def _profile(user_id):
    return db.get_user(user_id) if user_id else None


def _public_recipe(row, profile=None):
    item = dict(row)
    goal = (profile or {}).get("diet_goal", "balanced")
    health = item.get("enrichment_" + goal)
    item["health_score"] = item.get("enrichment") if health is None else health
    return item


@router.get("/catalog")
def catalog(
    q: str = Query("", max_length=100),
    user_id: str | None = Query(None, min_length=1, max_length=128),
    max_minutes: int | None = Query(None, ge=1, le=1440),
    profile_filters: bool = True,
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=24),
):
    """Browse the catalogue by title. This is not a model-ranked recommendation list."""
    query = select(db.recipes).order_by(db.recipes.c.n_ratings.desc(), db.recipes.c.recipe_id)
    if q.strip():
        query = query.where(db.recipes.c.title.icontains(q.strip(), autoescape=True))
    if max_minutes is not None:
        query = query.where(db.recipes.c.minutes.between(1, max_minutes))
    with db.get_engine().connect() as connection:
        rows = [dict(row) for row in connection.execute(query).mappings()]
    profile = _profile(user_id)
    filtered = bool(profile and profile_filters)
    if rows and filtered:
        frame = pd.DataFrame(rows)
        for column in ("ingredients", "tags"):
            frame[column] = frame[column].map(lambda v: v if isinstance(v, list) else [])
        mask = allowed(
            frame,
            restrictions=profile.get("restrictions") or [],
            max_minutes=profile.get("max_minutes"),
            disliked=profile.get("disliked_ingredients") or [],
        )
        rows = [row for row, keep in zip(rows, mask.tolist()) if keep]
    total = len(rows)
    start = (page - 1) * page_size
    return {
        "recipes": [_public_recipe(row, profile) for row in rows[start:start + page_size]],
        "total": total, "page": page, "page_size": page_size,
        "profile_filters_applied": filtered,
    }


@router.get("/catalog/recipes/{recipe_id}")
def recipe_detail(recipe_id: str, user_id: str | None = Query(None, min_length=1, max_length=128)):
    rows = db.get_recipes([recipe_id])
    if not rows:
        raise HTTPException(404, "This recipe is not in the catalogue.")
    return {"recipe": _public_recipe(rows[0], _profile(user_id))}


@router.get("/saved-recipes")
def recipe_book(user_id: str = Query(min_length=1, max_length=128)):
    engine = _engine()
    query = (
        select(db.recipes, saved_recipes.c.saved_at)
        .select_from(saved_recipes.join(db.recipes, saved_recipes.c.recipe_id == db.recipes.c.recipe_id))
        .where(saved_recipes.c.user_id == user_id)
        .order_by(saved_recipes.c.saved_at.desc(), saved_recipes.c.recipe_id)
    )
    with engine.connect() as connection:
        rows = [dict(row) for row in connection.execute(query).mappings()]
    profile = _profile(user_id)
    return {"user_id": user_id, "recipes": [_public_recipe(row, profile) for row in rows]}


@router.put("/saved-recipes/{recipe_id}")
def save_recipe(recipe_id: str, user_id: str = Query(min_length=1, max_length=128)):
    if not db.get_recipes([recipe_id]):
        raise HTTPException(404, "This recipe is not in the catalogue.")
    engine = _engine()
    values = {"user_id": user_id, "recipe_id": recipe_id,
              "saved_at": datetime.now(timezone.utc).replace(tzinfo=None)}
    with engine.begin() as connection:
        if engine.dialect.name == "sqlite":
            connection.execute(sqlite_insert(saved_recipes).values(**values).on_conflict_do_nothing())
        else:
            existing = connection.execute(select(saved_recipes).where(
                saved_recipes.c.user_id == user_id, saved_recipes.c.recipe_id == recipe_id,
            )).first()
            if existing is None:
                connection.execute(insert(saved_recipes).values(**values))
    return {"stored": True, "user_id": user_id, "recipe_id": recipe_id}


@router.delete("/saved-recipes/{recipe_id}")
def remove_recipe(recipe_id: str, user_id: str = Query(min_length=1, max_length=128)):
    with _engine().begin() as connection:
        result = connection.execute(delete(saved_recipes).where(
            saved_recipes.c.user_id == user_id, saved_recipes.c.recipe_id == recipe_id,
        ))
    return {"stored": True, "removed": bool(result.rowcount), "recipe_id": recipe_id}
