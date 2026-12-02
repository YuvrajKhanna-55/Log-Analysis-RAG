"""Evaluate hybrid retrieval against manually labeled log-evidence queries."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Sequence


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT_DIR / "evaluation" / "queries.json"
DEFAULT_STORE_DIR = ROOT_DIR / "data" / "vector_store"


def calculate_metrics(
    ranked_chunks: Sequence[str], relevant_chunks: set[str], k: int
) -> dict[str, float]:
    """Calculate Recall@k, reciprocal rank, and hit rate for one query."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant_chunks:
        raise ValueError("At least one relevant chunk is required")

    top_chunks = ranked_chunks[:k]
    relevant_found = set(top_chunks).intersection(relevant_chunks)
    first_relevant_rank = next(
        (rank for rank, chunk in enumerate(ranked_chunks, start=1)
         if chunk in relevant_chunks),
        None,
    )

    return {
        "recall_at_k": len(relevant_found) / len(relevant_chunks),
        "mrr": 1 / first_relevant_rank if first_relevant_rank is not None else 0.0,
        "hit_rate_at_k": float(bool(relevant_found)),
    }


def load_queries(dataset_path: Path) -> list[dict]:
    """Load and validate benchmark queries and their relevant text anchors."""
    with dataset_path.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    queries = dataset.get("queries") if isinstance(dataset, dict) else None
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"{dataset_path} must contain a non-empty 'queries' list")

    for index, item in enumerate(queries):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("query"), str)
            or not item["query"].strip()
            or not isinstance(item.get("relevant_texts"), list)
            or not item["relevant_texts"]
            or not all(
                isinstance(anchor, str) and anchor.strip()
                for anchor in item["relevant_texts"]
            )
        ):
            raise ValueError(
                f"Query {index + 1} needs a non-empty query and relevant_texts list"
            )
    return queries


def find_relevant_chunks(
    chunks: Sequence[str], anchors: Sequence[str], query: str
) -> set[str]:
    """Resolve labeled evidence anchors to indexed chunks."""
    relevant_chunks: set[str] = set()
    for anchor in anchors:
        matches = {
            chunk for chunk in chunks
            if anchor.casefold() in chunk.casefold()
        }
        if not matches:
            raise ValueError(
                f"No indexed chunk matches evidence anchor {anchor!r} "
                f"for query {query!r}. Re-ingest the logs after "
                "updating the parser, then check the benchmark anchors."
            )
        relevant_chunks.update(matches)
    return relevant_chunks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure Recall@k, MRR, and hit rate for hybrid retrieval."
    )
    parser.add_argument("--k", type=int, default=10, help="Cutoff for Recall@k and hit rate")
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET,
        help="JSON file containing benchmark queries and relevant text anchors",
    )
    parser.add_argument(
        "--store-dir", type=Path, default=DEFAULT_STORE_DIR,
        help="Directory containing the persisted vector store",
    )
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1")

    try:
        queries = load_queries(args.dataset)
        required_files = ("metadata.json", "faiss.index", "chunks.json", "bm25.pkl")
        missing_files = [
            filename for filename in required_files
            if not (args.store_dir / filename).is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Vector store is incomplete at {args.store_dir}: "
                f"missing {', '.join(missing_files)}. Ingest the logs first."
            )

        with (args.store_dir / "chunks.json").open(encoding="utf-8") as chunks_file:
            indexed_chunks = json.load(chunks_file)
        if not isinstance(indexed_chunks, list) or not all(
            isinstance(chunk, str) for chunk in indexed_chunks
        ):
            raise ValueError("The vector store chunks.json must contain a list of strings.")

        resolved_queries = [
            (
                item,
                find_relevant_chunks(
                    indexed_chunks, item["relevant_texts"], item["query"]
                ),
            )
            for item in queries
        ]

        from analyzevectors import LogAnalyzer
        from log_embeddings import LogEmbedder
        from retrievalvectorsdb import VectorStore

        store = VectorStore()
        store.load(str(args.store_dir))
        if not store.chunks:
            raise ValueError("The loaded vector store contains no chunks.")

        benchmark_results: list[dict[str, float]] = []
        analyzer = LogAnalyzer(
            vector_store=store,
            embedder=LogEmbedder(),
            top_k=args.k,
        )

        for item, relevant_chunks in resolved_queries:
            ranked_chunks = [
                chunk for chunk, _ in analyzer.retrieve(item["query"])
            ]
            metrics = calculate_metrics(ranked_chunks, relevant_chunks, args.k)
            benchmark_results.append(metrics)
            print(
                f"{item['query']}\n"
                f"  Recall@{args.k}: {metrics['recall_at_k']:.3f} | "
                f"MRR: {metrics['mrr']:.3f} | "
                f"HitRate@{args.k}: {metrics['hit_rate_at_k']:.3f}"
            )

        print(f"\nMacro average across {len(benchmark_results)} queries:")
        print(
            f"  Recall@{args.k}: "
            f"{statistics.fmean(result['recall_at_k'] for result in benchmark_results):.3f}"
        )
        print(
            f"  MRR: "
            f"{statistics.fmean(result['mrr'] for result in benchmark_results):.3f}"
        )
        print(
            f"  HitRate@{args.k}: "
            f"{statistics.fmean(result['hit_rate_at_k'] for result in benchmark_results):.3f}"
        )
        print("Retrieval evaluated: hybrid search with the configured reranker.")
        return 0
    except (OSError, ValueError, ImportError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
