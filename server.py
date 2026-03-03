"""Minimal Flask server for chat with GPT-5 and recipe management."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from flask import Flask, redirect, request, jsonify, send_from_directory, Response, stream_with_context
from dotenv import load_dotenv
from openai import OpenAI

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessage

from datetime import date

from embeddings import rank_recipes_by_similarity
from meal_plan import add_meal, get_week, remove_meal, week_start
from recipes import (
    create_recipe,
    delete_recipe,
    get_recipe,
    list_recipes,
    update_recipe,
)

load_dotenv()

app = Flask(__name__, static_folder="static")
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-5")

RECIPE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_recipes",
            "description": "List all recipes. Returns recipes sorted by name with id, name, ingredients, and steps.",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Get a single recipe by ID.",
            "parameters": {
                "type": "object",
                "properties": {"recipe_id": {"type": "string", "description": "The recipe ID."}},
                "required": ["recipe_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_recipe",
            "description": "Create a new recipe.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Recipe name."},
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of ingredients, one per line.",
                    },
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of steps, one per line.",
                    },
                    "rating": {
                        "type": "number",
                        "description": "Rating 1–5 (half steps allowed, e.g. 3.5). Omit if unrated.",
                    },
                    "rating_notes": {
                        "type": "string",
                        "description": "Optional notes about the recipe.",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_recipe",
            "description": "Update an existing recipe.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipe_id": {"type": "string", "description": "The recipe ID."},
                    "name": {"type": "string", "description": "Recipe name."},
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of ingredients, one per line.",
                    },
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of steps, one per line.",
                    },
                    "rating": {
                        "type": "number",
                        "description": "Rating 1–5 (half steps allowed). Omit to leave unchanged.",
                    },
                    "rating_notes": {
                        "type": "string",
                        "description": "Optional notes about the recipe.",
                    },
                },
                "required": ["recipe_id", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_recipe",
            "description": "Delete a recipe by ID.",
            "parameters": {
                "type": "object",
                "properties": {"recipe_id": {"type": "string", "description": "The recipe ID."}},
                "required": ["recipe_id"],
            },
        },
    },
]

MEAL_PLAN_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_meal_plan",
            "description": "Get the meal plan for a week. Returns planned meals per date (breakfast, lunch, dinner).",
            "parameters": {
                "type": "object",
                "properties": {
                    "week_start": {
                        "type": "string",
                        "description": "Monday of the week in YYYY-MM-DD format. Omit for current week.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_meal_to_plan",
            "description": "Add a recipe to the meal plan for a given date and meal type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format.",
                    },
                    "recipe_id": {
                        "type": "string",
                        "description": "The recipe ID to add.",
                    },
                    "meal_type": {
                        "type": "string",
                        "enum": ["breakfast", "lunch", "dinner"],
                        "description": "Meal type. Defaults to dinner if omitted.",
                    },
                },
                "required": ["date", "recipe_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_meal_from_plan",
            "description": "Remove a meal from the plan for a given date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format.",
                    },
                    "index": {
                        "type": "integer",
                        "description": "Index of the meal to remove (0-based) for that date.",
                    },
                },
                "required": ["date", "index"],
            },
        },
    },
]

ALL_TOOLS = RECIPE_TOOLS + MEAL_PLAN_TOOLS

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "You are a helpful assistant for a food planner app. The user has a recipe collection and a meal plan. "
        "You can list, get, create, update, and delete recipes using the available tools. "
        "You can get the meal plan, add recipes to it, and remove meals from it. "
        "When the user asks to add, create, or save a recipe, use create_recipe. "
        "When they ask to modify or edit a recipe, use update_recipe. "
        "When they ask to remove or delete a recipe, use delete_recipe. "
        "When they ask to plan meals, add something to the meal plan, or schedule a recipe, use add_meal_to_plan. "
        "When they ask to remove a meal from the plan, use remove_meal_from_plan. "
        "Always use tools when the user's request involves recipe or meal plan data."
    ),
}


@app.route("/")
def index() -> str:
    """Serve the chat frontend."""
    return send_from_directory("static", "index.html")


@app.route("/recipes")
def recipes_page() -> Response:
    """Redirect to main page (recipes are shown in the split layout)."""
    return redirect("/")


@app.route("/api/recipes", methods=["GET"])
def api_list_recipes() -> tuple:
    """List all recipes. Optional ?q= for semantic search (sorts by similarity)."""
    recipes = list_recipes()
    query = request.args.get("q", "").strip()
    if query:
        recipes = rank_recipes_by_similarity(recipes, query)
    return jsonify(recipes)


@app.route("/api/recipes", methods=["POST"])
def api_create_recipe() -> tuple:
    """Create a new recipe."""
    data = request.get_json()
    if not data or "name" not in data:
        return jsonify({"error": "name is required"}), 400
    recipe = create_recipe(
        name=data["name"],
        ingredients=data.get("ingredients", []),
        steps=data.get("steps", []),
        rating=data.get("rating"),
        rating_notes=data.get("rating_notes") or "",
    )
    return jsonify(recipe), 201


@app.route("/api/recipes/<recipe_id>", methods=["GET"])
def api_get_recipe(recipe_id: str) -> tuple:
    """Get a single recipe by ID."""
    recipe = get_recipe(recipe_id)
    if recipe is None:
        return jsonify({"error": "recipe not found"}), 404
    return jsonify(recipe)


@app.route("/api/recipes/<recipe_id>", methods=["PUT"])
def api_update_recipe(recipe_id: str) -> tuple:
    """Update an existing recipe."""
    data = request.get_json()
    if not data or "name" not in data:
        return jsonify({"error": "name is required"}), 400
    existing = get_recipe(recipe_id)
    rating = data["rating"] if "rating" in data else (existing["rating"] if existing else None)
    rating_notes = data["rating_notes"] if "rating_notes" in data else (existing.get("rating_notes", "") if existing else "")
    recipe = update_recipe(
        recipe_id=recipe_id,
        name=data["name"],
        ingredients=data.get("ingredients", []),
        steps=data.get("steps", []),
        rating=rating,
        rating_notes=rating_notes,
    )
    if recipe is None:
        return jsonify({"error": "recipe not found"}), 404
    return jsonify(recipe)


@app.route("/api/recipes/<recipe_id>", methods=["DELETE"])
def api_delete_recipe(recipe_id: str) -> tuple:
    """Delete a recipe."""
    if not delete_recipe(recipe_id):
        return jsonify({"error": "recipe not found"}), 404
    return "", 204


@app.route("/api/meal-plan", methods=["GET"])
def api_get_meal_plan() -> tuple:
    """Get meal plan for a week. Query param ?week=YYYY-MM-DD (Monday of that week)."""
    week_str = request.args.get("week", "")
    try:
        week_date = date.fromisoformat(week_str) if week_str else date.today()
    except ValueError:
        week_date = date.today()
    start = week_start(week_date)
    plan = get_week(start)
    return jsonify({"week_start": start.isoformat(), "days": plan})


@app.route("/api/meal-plan", methods=["POST"])
def api_add_meal() -> tuple:
    """Add a recipe to the meal plan. Body: { date, recipe_id, meal_type }."""
    data = request.get_json()
    if not data or "date" not in data or "recipe_id" not in data:
        return jsonify({"error": "date and recipe_id are required"}), 400
    try:
        meal_date = date.fromisoformat(str(data["date"]))
    except (ValueError, TypeError):
        return jsonify({"error": "invalid date"}), 400
    meal_type = str(data.get("meal_type", "dinner")).lower()
    if meal_type not in ("breakfast", "lunch", "dinner"):
        meal_type = "dinner"
    recipe_id = str(data["recipe_id"])
    if get_recipe(recipe_id) is None:
        return jsonify({"error": "recipe not found"}), 404
    add_meal(meal_date, recipe_id, meal_type)
    return jsonify({"date": meal_date.isoformat(), "recipe_id": recipe_id, "meal_type": meal_type}), 201


@app.route("/api/meal-plan", methods=["DELETE"])
def api_remove_meal() -> tuple:
    """Remove a meal from the plan. Query: date=YYYY-MM-DD&index=0."""
    date_str = request.args.get("date", "")
    try:
        index = int(request.args.get("index", 0))
    except ValueError:
        index = 0
    if not date_str:
        return jsonify({"error": "date is required"}), 400
    try:
        meal_date = date.fromisoformat(date_str)
    except ValueError:
        return jsonify({"error": "invalid date"}), 400
    if not remove_meal(meal_date, index):
        return jsonify({"error": "meal not found"}), 404
    return "", 204


def _execute_tool(name: str, arguments: dict) -> tuple[object, bool, bool]:
    """Execute a tool and return (result, recipes_changed, meal_plan_changed)."""
    args = arguments or {}
    recipes_changed = False
    meal_plan_changed = False
    if name == "list_recipes":
        return list_recipes(), recipes_changed, meal_plan_changed
    if name == "get_recipe":
        recipe = get_recipe(args.get("recipe_id", ""))
        return recipe if recipe is not None else {"error": "Recipe not found"}, recipes_changed, meal_plan_changed
    if name == "create_recipe":
        recipe = create_recipe(
            name=args.get("name", ""),
            ingredients=_normalize_list_arg(args.get("ingredients")),
            steps=_normalize_list_arg(args.get("steps")),
            rating=args.get("rating"),
            rating_notes=args.get("rating_notes") or "",
        )
        return recipe, True, meal_plan_changed
    if name == "update_recipe":
        recipe_id = args.get("recipe_id", "")
        existing = get_recipe(recipe_id)
        rating = args["rating"] if "rating" in args else (existing["rating"] if existing else None)
        rating_notes = args["rating_notes"] if "rating_notes" in args else (existing.get("rating_notes", "") if existing else "")
        recipe = update_recipe(
            recipe_id=recipe_id,
            name=args.get("name", ""),
            ingredients=_normalize_list_arg(args.get("ingredients")),
            steps=_normalize_list_arg(args.get("steps")),
            rating=rating,
            rating_notes=rating_notes,
        )
        return recipe if recipe is not None else {"error": "Recipe not found"}, recipe is not None, meal_plan_changed
    if name == "delete_recipe":
        ok = delete_recipe(args.get("recipe_id", ""))
        return {"deleted": ok}, ok, meal_plan_changed
    if name == "get_meal_plan":
        week_str = args.get("week_start", "")
        try:
            start = date.fromisoformat(week_str) if week_str else date.today()
        except (ValueError, TypeError):
            start = date.today()
        start = week_start(start)
        plan = get_week(start)
        return {"week_start": start.isoformat(), "days": plan}, recipes_changed, meal_plan_changed
    if name == "add_meal_to_plan":
        date_str = args.get("date", "")
        recipe_id = str(args.get("recipe_id", ""))
        meal_type = str(args.get("meal_type", "dinner")).lower()
        if meal_type not in ("breakfast", "lunch", "dinner"):
            meal_type = "dinner"
        try:
            meal_date = date.fromisoformat(date_str)
        except (ValueError, TypeError):
            return {"error": "Invalid date"}, recipes_changed, meal_plan_changed
        if get_recipe(recipe_id) is None:
            return {"error": "Recipe not found"}, recipes_changed, meal_plan_changed
        add_meal(meal_date, recipe_id, meal_type)
        return {"date": meal_date.isoformat(), "recipe_id": recipe_id, "meal_type": meal_type}, recipes_changed, True
    if name == "remove_meal_from_plan":
        date_str = args.get("date", "")
        try:
            meal_date = date.fromisoformat(date_str)
            index = int(args.get("index", 0))
        except (ValueError, TypeError):
            return {"error": "Invalid date or index"}, recipes_changed, meal_plan_changed
        ok = remove_meal(meal_date, index)
        return {"removed": ok}, recipes_changed, ok
    return {"error": f"Unknown tool: {name}"}, recipes_changed, meal_plan_changed


MAX_TOOL_ROUNDS = 10


def _sse(event: dict) -> str:
    """Format an SSE event."""
    return f"data: {json.dumps(event)}\n\n"


def _tool_args_preview(tool_name: str, parsed: object) -> str | None:
    """Return a short human-readable preview of tool arguments for display."""
    if parsed is None:
        return None
    if isinstance(parsed, dict):
        args = parsed
    else:
        args = getattr(parsed, "model_dump", lambda: {})() or getattr(parsed, "__dict__", {}) or {}
    if tool_name == "create_recipe" and args.get("name"):
        return f"Creating: {args['name']}"
    if tool_name == "get_recipe" and args.get("recipe_id"):
        rid = str(args["recipe_id"])[:8]
        return f"Fetching recipe {rid}…"
    if tool_name == "update_recipe" and args.get("name"):
        return f"Updating: {args['name']}"
    if tool_name == "delete_recipe" and args.get("recipe_id"):
        rid = str(args["recipe_id"])[:8]
        return f"Deleting recipe {rid}…"
    if tool_name == "get_meal_plan":
        return "Fetching meal plan…"
    if tool_name == "add_meal_to_plan" and args.get("date") and args.get("recipe_id"):
        rid = str(args["recipe_id"])[:8]
        return f"Adding recipe {rid} to {args['date']}…"
    if tool_name == "remove_meal_from_plan" and args.get("date"):
        return f"Removing meal from {args['date']}…"
    return None


def _normalize_list_arg(val: object) -> list[str]:
    """Normalize ingredients/steps from model output to list of strings."""
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [s.strip() for s in val.splitlines() if s.strip()]
    return []


def _message_to_api_format(msg: "ChatCompletionMessage") -> dict:
    """Convert ChatCompletionMessage to API message format."""
    dump = msg.model_dump(exclude_none=True)
    return {k: v for k, v in dump.items() if k in ("role", "content", "tool_calls")}


def _stream_chat(messages: list) -> None:
    """Generator that yields SSE events from the OpenAI stream, including tool calls."""
    try:
        full_messages: list[dict] = [SYSTEM_MESSAGE] + list(messages)
        rounds = 0
        while rounds < MAX_TOOL_ROUNDS:
            rounds += 1
            with client.chat.completions.stream(
                model=MODEL,
                messages=full_messages,
                tools=ALL_TOOLS,
                parallel_tool_calls=True,
            ) as stream:
                tool_names_seen: set[int] = set()
                for event in stream:
                    if event.type == "content.delta":
                        yield _sse({"type": "content", "delta": event.delta})
                    elif (
                        event.type == "tool_calls.function.arguments.delta"
                        and event.index not in tool_names_seen
                        and event.name
                    ):
                        tool_names_seen.add(event.index)
                        yield _sse({"type": "tool_call_detected", "name": event.name, "index": event.index})
                    elif event.type == "tool_calls.function.arguments.done":
                        yield _sse({
                            "type": "tool_call_ready",
                            "name": event.name,
                            "index": event.index,
                            "arguments_preview": _tool_args_preview(event.name, event.parsed_arguments),
                        })

                completion = stream.get_final_completion()
                msg = completion.choices[0].message
                tool_calls = msg.tool_calls if msg.tool_calls else []

            if tool_calls:
                full_messages.append(_message_to_api_format(msg))
                tool_results = []
                recipes_changed = False
                meal_plan_changed = False
                for tc in tool_calls:
                    tool_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    yield _sse({"type": "tool_start", "name": tool_name})
                    result, rec_changed, plan_changed = _execute_tool(tool_name, args)
                    recipes_changed = recipes_changed or rec_changed
                    meal_plan_changed = meal_plan_changed or plan_changed
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(result),
                        }
                    )
                    yield _sse({"type": "tool_result", "name": tool_name})
                full_messages.extend(tool_results)
                if recipes_changed:
                    yield _sse({"type": "recipes_changed"})
                if meal_plan_changed:
                    yield _sse({"type": "meal_plan_changed"})
                continue

            yield _sse({"type": "done"})
            return

        yield _sse({"type": "error", "error": "Too many tool rounds"})
    except Exception as e:
        yield _sse({"type": "error", "error": str(e)})


@app.route("/api/chat", methods=["POST"])
def chat() -> Response:
    """Stream chat completion from GPT via Server-Sent Events."""
    data = request.get_json()
    if not data or "messages" not in data:
        return jsonify({"error": "messages array required"}), 400

    messages = data["messages"]
    if not isinstance(messages, list):
        return jsonify({"error": "messages must be an array"}), 400

    try:
        return Response(
            stream_with_context(_stream_chat(messages)),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=True, port=port)
