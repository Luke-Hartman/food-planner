"""Minimal Flask server for chat with GPT-5."""

import json
import os
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = Flask(__name__, static_folder="static")
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-5")


@app.route("/")
def index() -> str:
    """Serve the chat frontend."""
    return send_from_directory("static", "index.html")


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
    app.run(debug=True, port=5000)
