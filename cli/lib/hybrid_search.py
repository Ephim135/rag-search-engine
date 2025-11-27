"""
Hybrid search implementation combining BM25 (keyword) and semantic search.

Provides:
- score normalization helpers
- weighted hybrid fusion
- RRF (Reciprocal Rank Fusion) hybrid fusion
- command helper functions for the CLI
"""

import os

from .keyword_search import InvertedIndex
from .search_utils import (
    ALPHA,
    DEFAULT_SEARCH_LIMIT,
    format_search_result,
    load_movies,
)
from .semantic_search import ChunkedSemanticSearch


class HybridSearch:
    """Hybrid search engine combining BM25 and semantic search."""

    def __init__(self, documents: list[dict]) -> None:
        # Keep the raw documents for the semantic index
        self.documents = documents

        # Initialize semantic search and ensure embeddings exist
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        # Initialize BM25 inverted index
        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            # Only build/save if the index doesn't exist yet
            self.idx.build()
            self.idx.save()

    def _bm25_search(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> list[dict]:
        """Run a BM25 search against the inverted index."""
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(
        self,
        query: str,
        alpha: float,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> list[dict]:
        """
        Weighted hybrid search.

        - alpha = 1.0 -> pure BM25
        - alpha = 0.0 -> pure semantic
        - in between -> linear combination of normalized scores
        """
        # Grab a larger pool to fuse from both sources
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        combined = combine_search_results(bm25_results, semantic_results, alpha)
        return combined[:limit]

    def rrf_search(
        self,
        query: str,
        k: int,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion (RRF) hybrid search.

        RRF score for rank r is: 1 / (k + r).
        Higher rank (smaller r) -> higher contribution.
        Documents present in both lists have their scores summed.
        """
        # Again: pull a large pool and then fuse
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        combined = combine_search_results_rrf(bm25_results, semantic_results, k)
        return combined[:limit]


# ---------------------------------------------------------------------------
# Score normalization and weighted fusion
# ---------------------------------------------------------------------------


def normalize_scores(scores: list[float]) -> list[float]:
    """Normalize scores to [0, 1]. If all scores are equal, return all 1.0."""
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    # Avoid division by zero when all scores are identical
    if max_score == min_score:
        return [1.0] * len(scores)

    normalized_scores: list[float] = []
    for s in scores:
        normalized_scores.append((s - min_score) / (max_score - min_score))

    return normalized_scores


def normalize_search_results(results: list[dict]) -> list[dict]:
    """
    Given a list of results containing 'score', add 'normalized_score'
    to each result and return the list.
    """
    scores: list[float] = []
    for result in results:
        scores.append(result["score"])

    normalized = normalize_scores(scores)
    for i, result in enumerate(results):
        result["normalized_score"] = normalized[i]

    return results


def hybrid_score(
    bm25_score: float,
    semantic_score: float,
    alpha: float = ALPHA,
) -> float:
    """Linear combination of BM25 and semantic scores."""
    return alpha * bm25_score + (1 - alpha) * semantic_score


def combine_search_results(
    bm25_results: list[dict],
    semantic_results: list[dict],
    alpha: float = ALPHA,
) -> list[dict]:
    """
    Combine BM25 and semantic search results by normalizing both sets and
    taking a weighted linear combination of the scores.
    """
    bm25_normalized = normalize_search_results(bm25_results)
    semantic_normalized = normalize_search_results(semantic_results)

    combined_scores: dict[int, dict] = {}

    # Collect best BM25 normalized score per doc_id
    for result in bm25_normalized:
        doc_id = result["id"]
        if doc_id not in combined_scores:
            combined_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["bm25_score"]:
            combined_scores[doc_id]["bm25_score"] = result["normalized_score"]

    # Collect best semantic normalized score per doc_id
    for result in semantic_normalized:
        doc_id = result["id"]
        if doc_id not in combined_scores:
            combined_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["semantic_score"]:
            combined_scores[doc_id]["semantic_score"] = result["normalized_score"]

    # Build final hybrid result list
    hybrid_results: list[dict] = []
    for doc_id, data in combined_scores.items():
        score_value = hybrid_score(
            data["bm25_score"],
            data["semantic_score"],
            alpha,
        )
        result = format_search_result(
            doc_id=doc_id,
            title=data["title"],
            document=data["document"],
            score=score_value,
            bm25_score=data["bm25_score"],
            semantic_score=data["semantic_score"],
        )
        hybrid_results.append(result)

    # Sort by hybrid score descending
    return sorted(hybrid_results, key=lambda x: x["score"], reverse=True)


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def rrf_score(rank: int, k: int) -> float:
    """
    Reciprocal Rank Fusion score for a given rank.

    rank is 1-based: rank 1 is the best document.
    Formula: 1 / (k + rank)
    """
    if rank <= 0:
        # Guard against bugs: rank should always be >= 1
        raise ValueError("RRF rank must be >= 1")
    return 1.0 / (k + rank)


def combine_search_results_rrf(
    bm25_results: list[dict],
    semantic_results: list[dict],
    k: int,
) -> list[dict]:
    """
    Combine BM25 and semantic results using Reciprocal Rank Fusion (RRF).

    - Both input lists are assumed to be sorted by descending relevance.
    - For each document, we track:
        - bm25_rank (1-based index in BM25 list) or None
        - semantic_rank (1-based index in semantic list) or None
        - rrf_score (sum of contributions from each list)
    - Returns a list of formatted results sorted by rrf_score descending.
    """
    combined: dict[int, dict] = {}

    # Process BM25 ranks
    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        if doc_id not in combined:
            combined[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            }

        # If document appears multiple times (it shouldn't), keep best rank
        current_bm25_rank = combined[doc_id]["bm25_rank"]
        if current_bm25_rank is None or rank < current_bm25_rank:
            combined[doc_id]["bm25_rank"] = rank

        combined[doc_id]["rrf_score"] += rrf_score(rank, k)

    # Process semantic ranks
    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result["id"]
        if doc_id not in combined:
            combined[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            }

        current_semantic_rank = combined[doc_id]["semantic_rank"]
        if current_semantic_rank is None or rank < current_semantic_rank:
            combined[doc_id]["semantic_rank"] = rank

        combined[doc_id]["rrf_score"] += rrf_score(rank, k)

    # Build formatted results
    fused_results: list[dict] = []
    for doc_id, data in combined.items():
        result = format_search_result(
            doc_id=doc_id,
            title=data["title"],
            document=data["document"],
            score=data["rrf_score"],  # main RRF score
            bm25_rank=data["bm25_rank"],
            semantic_rank=data["semantic_rank"],
        )
        fused_results.append(result)

    # Sort by RRF score descending
    return sorted(fused_results, key=lambda x: x["score"], reverse=True)


# ---------------------------------------------------------------------------
# CLI helper functions
# ---------------------------------------------------------------------------


def weighted_search_command(
    query: str,
    alpha: float = ALPHA,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> dict:
    """
    Helper for the weighted-search CLI command.

    Loads the movie dataset, runs weighted hybrid search, and returns a dict
    that the CLI can easily print.
    """
    movies = load_movies()
    searcher = HybridSearch(movies)

    original_query = query
    search_limit = limit

    results = searcher.weighted_search(query, alpha, search_limit)

    return {
        "original_query": original_query,
        "query": query,
        "alpha": alpha,
        "results": results,
    }


def rrf_search_command(
    query: str,
    k: int = 60,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> dict:
    """
    Helper for the rrf-search CLI command.

    Loads the movie dataset, runs RRF hybrid search, and returns a dict that
    the CLI can easily print.
    """
    movies = load_movies()
    searcher = HybridSearch(movies)

    results = searcher.rrf_search(query=query, k=k, limit=limit)

    return {
        "query": query,
        "k": k,
        "limit": limit,
        "results": results,
    }
