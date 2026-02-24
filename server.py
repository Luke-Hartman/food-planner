"""Minimal Flask server for chat with GPT-5 and recipe management."""

import json
import os
from flask import Flask, redirect, request, jsonify, send_from_directory, Response, stream_with_context
from dotenv import load_dotenv
from openai import OpenAI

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
    """List all recipes."""
    return jsonify(list_recipes())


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
    recipe = update_recipe(
        recipe_id=recipe_id,
        name=data["name"],
        ingredients=data.get("ingredients", []),
        steps=data.get("steps", []),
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


def _stream_chat(messages: list) -> None:
    """Generator that yields SSE events from the OpenAI stream."""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                yield f"data: {json.dumps({'type': 'content', 'delta': delta})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"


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
