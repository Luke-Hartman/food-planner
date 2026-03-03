"""Meal plan storage using a single JSON file.

Stores planned recipes per date. Each date maps to a list of meal entries
with recipe_id and meal_type (breakfast, lunch, dinner).
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict

_DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent))
MEAL_PLAN_PATH = _DATA_DIR / "meal_plan.json"

MEAL_TYPES = ("breakfast", "lunch", "dinner")


class MealEntry(TypedDict):
    """A single meal entry in the plan."""

    recipe_id: str
    meal_type: str


def _ensure_file() -> Path:
    """Create meal plan file if it does not exist."""
    if not MEAL_PLAN_PATH.exists():
        MEAL_PLAN_PATH.write_text("{}", encoding="utf-8")
    return MEAL_PLAN_PATH


def _load() -> dict[str, list[MealEntry]]:
    """Load meal plan from disk. Keys are YYYY-MM-DD dates."""
    _ensure_file()
    try:
        data = json.loads(MEAL_PLAN_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if isinstance(v, list)}
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _save(data: dict[str, list[MealEntry]]) -> None:
    """Save meal plan to disk."""
    _ensure_file()
    MEAL_PLAN_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def week_start(d: date) -> date:
    """Return the Monday of the week containing d."""
    return d - timedelta(days=d.weekday())


def week_dates(week_start_date: date) -> list[date]:
    """Return the 7 dates (Mon–Sun) for a week."""
    return [week_start_date + timedelta(days=i) for i in range(7)]


def get_week(week_start_date: date) -> dict[str, list[MealEntry]]:
    """Return meal plan entries for the given week (Mon–Sun)."""
    data = _load()
    result: dict[str, list[MealEntry]] = {}
    for d in week_dates(week_start_date):
        key = d.isoformat()
        result[key] = data.get(key, [])
    return result


def add_meal(meal_date: date, recipe_id: str, meal_type: str) -> MealEntry:
    """Add a recipe to the meal plan for the given date and meal type."""
    if meal_type not in MEAL_TYPES:
        meal_type = "dinner"
    key = meal_date.isoformat()
    data = _load()
    entries = data.get(key, [])
    entry: MealEntry = {"recipe_id": recipe_id, "meal_type": meal_type}
    entries.append(entry)
    data[key] = entries
    _save(data)
    return entry


def remove_meal(meal_date: date, index: int) -> bool:
    """Remove the meal entry at index for the given date. Returns True if removed."""
    key = meal_date.isoformat()
    data = _load()
    entries = data.get(key, [])
    if 0 <= index < len(entries):
        entries.pop(index)
        if entries:
            data[key] = entries
        else:
            data.pop(key, None)
        _save(data)
        return True
    return False
