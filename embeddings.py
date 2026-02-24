"""Semantic search using OpenAI embeddings.

Uses text-embedding-3-small via the OpenAI API. Embeddings are normalized,
so cosine similarity is computed as dot product.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openai import OpenAI

if TYPE_CHECKING:
    from recipes import Recipe

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Return the OpenAI client (lazy-initialized)."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _recipe_to_document(recipe: "Recipe") -> str:
    """Build searchable document text from a recipe."""
    parts = [recipe["name"]]
    if recipe.get("ingredients"):
        parts.append("\n".join(recipe["ingredients"]))
    if recipe.get("steps"):
        parts.append("\n".join(recipe["steps"]))
    return "\n\n".join(parts)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Dot product of normalized vectors (equivalent to cosine similarity)."""
    return sum(x * y for x, y in zip(a, b))


def rank_recipes_by_similarity(recipes: list["Recipe"], query: str) -> list["Recipe"]:
    """Sort recipes by embedding similarity to the query.

    Args:
        recipes: List of recipes to rank.
        query: Search query string.

    Returns:
        Recipes sorted by descending similarity (most similar first).
    """
    if not recipes or not query.strip():
        return recipes

    client = _get_client()
    doc_texts = [_recipe_to_document(r) for r in recipes]

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query.strip()] + doc_texts,
    )
    embeddings = [d.embedding for d in response.data]

    query_emb = embeddings[0]
    doc_embs = embeddings[1:]

    pairs = [(recipes[i], _cosine_similarity(query_emb, doc_embs[i])) for i in range(len(recipes))]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [r for r, _ in pairs]
