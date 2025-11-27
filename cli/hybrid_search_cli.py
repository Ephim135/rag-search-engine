#!/usr/bin/env python3
"""
Hybrid Search CLI entrypoint.

Commands:
- normalize       -> normalize a list of scores
- weighted-search -> weighted BM25 + semantic hybrid
- rrf-search      -> Reciprocal Rank Fusion hybrid
"""

import argparse

from lib.hybrid_search import (
    normalize_scores,
    weighted_search_command,
    rrf_search_command,
)


def main() -> None:
    # Top-level parser for the CLI
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- normalize command ----------------------------------------------------
    normalize_parser = subparsers.add_parser(
        "normalize", help="Normalize a list of scores"
    )
    normalize_parser.add_argument(
        "scores", nargs="+", type=float, help="List of scores to normalize"
    )

    # --- weighted-search command ---------------------------------------------
    weighted_parser = subparsers.add_parser(
        "weighted-search", help="Perform weighted hybrid search"
    )
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weight for BM25 vs semantic (0 = all semantic, 1 = all BM25, default = 0.5)",
    )
    weighted_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return (default = 5)"
    )

    # --- rrf-search command ---------------------------------------------------
    rrf_parser = subparsers.add_parser(
        "rrf-search", help="Reciprocal Rank Fusion search"
    )
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument(
        "--k",
        type=int,
        default=60,
        help="Flattening k parameter (default = 60)",
    )
    rrf_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return (default = 5)"
    )

    args = parser.parse_args()

    # Dispatch based on the chosen subcommand
    match args.command:
        case "normalize":
            normalized = normalize_scores(args.scores)
            for score in normalized:
                print(f"* {score:.4f}")

        case "weighted-search":
            result = weighted_search_command(args.query, args.alpha, args.limit)

            print(
                f"Weighted Hybrid Search Results for '{result['query']}' "
                f"(alpha={result['alpha']}):"
            )
            print(
                f"  Alpha {result['alpha']}: "
                f"{int(result['alpha'] * 100)}% Keyword, "
                f"{int((1 - result['alpha']) * 100)}% Semantic"
            )
            for i, res in enumerate(result["results"], start=1):
                print(f"{i}. {res['title']}")
                print(f"   Hybrid Score: {res.get('score', 0):.3f}")

                metadata = res.get("metadata", {})
                bm25_score = metadata.get("bm25_score")
                semantic_score = metadata.get("semantic_score")

                if bm25_score is not None and semantic_score is not None:
                    print(
                        f"   BM25: {bm25_score:.3f}, "
                        f"Semantic: {semantic_score:.3f}"
                    )

                print(f"   {res['document'][:100]}...")
                print()

        case "rrf-search":
            result = rrf_search_command(args.query, args.k, args.limit)

            print(
                f"RRF Hybrid Search Results for '{result['query']}' "
                f"(k={result['k']}):"
            )

            for i, res in enumerate(result["results"], start=1):
                print(f"{i}. {res['title']}")

                # Top-level score is the RRF score
                rrf_score_value = res.get("score", 0.0)

                metadata = res.get("metadata", {})
                bm25_rank = metadata.get("bm25_rank")
                semantic_rank = metadata.get("semantic_rank")

                print(f"   RRF Score: {rrf_score_value:.3f}")

                # Show ranks if we have them; otherwise use '-'
                bm25_rank_str = bm25_rank if bm25_rank is not None else "-"
                semantic_rank_str = (
                    semantic_rank if semantic_rank is not None else "-"
                )
                print(
                    f"   BM25 Rank: {bm25_rank_str}, "
                    f"Semantic Rank: {semantic_rank_str}"
                )

                print(f"   {res['document'][:100]}...")
                print()

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
