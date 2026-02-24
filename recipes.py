"""Recipe storage using JSON files.

Each recipe is stored as a single JSON file in the recipes directory.
A recipe has: id, name, ingredients (list of strings), steps (list of strings).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import TypedDict

RECIPES_DIR = Path(__file__).parent / "recipes"


class Recipe(TypedDict):
    """Recipe data structure."""

    id: str
    name: str
    ingredients: list[str]
    steps: list[str]


def _ensure_recipes_dir() -> Path:
    """Create recipes directory if it does not exist."""
    RECIPES_DIR.mkdir(parents=True, exist_ok=True)
    return RECIPES_DIR


def _path_for_id(recipe_id: str) -> Path:
    """Return the file path for a recipe ID."""
    return _ensure_recipes_dir() / f"{recipe_id}.json"


def list_recipes() -> list[Recipe]:
    """Return all recipes, sorted by name."""
    _ensure_recipes_dir()
    recipes: list[Recipe] = []
    for p in RECIPES_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "id" in data and "name" in data:
                recipes.append(
                    Recipe(
                        id=data["id"],
                        name=data["name"],
                        ingredients=data.get("ingredients", []),
                        steps=data.get("steps", []),
                    )
                )
        except (json.JSONDecodeError, OSError):
            continue
    recipes.sort(key=lambda r: r["name"].lower())
    return recipes


def get_recipe(recipe_id: str) -> Recipe | None:
    """Return a single recipe by ID, or None if not found."""
    path = _path_for_id(recipe_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Recipe(
            id=data["id"],
            name=data["name"],
            ingredients=data.get("ingredients", []),
            steps=data.get("steps", []),
        )
    except (json.JSONDecodeError, OSError, KeyError):
        return None


def create_recipe(name: str, ingredients: list[str], steps: list[str]) -> Recipe:
    """Create a new recipe and return it."""
    recipe_id = str(uuid.uuid4())
    recipe: Recipe = {
        "id": recipe_id,
        "name": name.strip(),
        "ingredients": [s.strip() for s in ingredients if s.strip()],
        "steps": [s.strip() for s in steps if s.strip()],
    }
    path = _path_for_id(recipe_id)
    _ensure_recipes_dir()
    path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return recipe


def update_recipe(
    recipe_id: str,
    name: str,
    ingredients: list[str],
    steps: list[str],
) -> Recipe | None:
    """Update an existing recipe. Returns the recipe or None if not found."""
    if get_recipe(recipe_id) is None:
        return None
    recipe: Recipe = {
        "id": recipe_id,
        "name": name.strip(),
        "ingredients": [s.strip() for s in ingredients if s.strip()],
        "steps": [s.strip() for s in steps if s.strip()],
    }
    path = _path_for_id(recipe_id)
    path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return recipe


def delete_recipe(recipe_id: str) -> bool:
    """Delete a recipe. Returns True if deleted, False if not found."""
    path = _path_for_id(recipe_id)
    if not path.exists():
        return False
    path.unlink()
    return True
