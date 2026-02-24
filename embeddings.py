"""Semantic search using ModernBERT embeddings.

Uses nomic-ai/modernbert-embed-base via sentence-transformers. The model
requires prefixes: search_query: for queries and search_document: for documents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recipes import Recipe

_MODEL = None


def _get_model():  # type: () -> object
    """Lazy-load the embedding model (downloaded on first use)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer("nomic-ai/modernbert-embed-base")
    return _MODEL


def _recipe_to_document(recipe: "Recipe") -> str:
    """Build searchable document text from a recipe."""
    parts = [recipe["name"]]
    if recipe.get("ingredients"):
        parts.append("\n".join(recipe["ingredients"]))
    if recipe.get("steps"):
        parts.append("\n".join(recipe["steps"]))
    return "search_document: " + "\n\n".join(parts)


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

    model = _get_model()
    query_text = "search_query: " + query.strip()
    doc_texts = [_recipe_to_document(r) for r in recipes]

    query_emb = model.encode([query_text], convert_to_tensor=True)
    doc_embs = model.encode(doc_texts, convert_to_tensor=True)
    similarities = model.similarity(query_emb, doc_embs)[0]

    pairs = list(zip(recipes, similarities.tolist()))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [r for r, _ in pairs]
