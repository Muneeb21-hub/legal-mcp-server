"""Golden retrieval, refusal, and exact-citation evaluation script.

Runs against the live pgvector Postgres corpus and exits non-zero on regression.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from legal_mcp.config import Settings
from legal_mcp.embeddings import LocalNomicEmbedder
from legal_mcp.normalize import normalize_citation
from legal_mcp.retrieval import PostgresLegalRepository

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "eval" / "golden_queries.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Run golden retrieval + refusal + citation verification eval against pgvector."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Path to golden queries JSON (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=settings.database_url,
        help="PostgreSQL connection URL.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=settings.embedding_model,
        help=f"Local embedding model (default: {settings.embedding_model}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Top-K cutoff for answerable retrieval queries (default: 5).",
    )
    parser.add_argument(
        "--min-hit-rate",
        type=float,
        default=0.75,
        help="Minimum acceptable Hit@K on answerable queries (default: 0.75).",
    )
    parser.add_argument(
        "--min-refusal-acc",
        type=float,
        default=1.0,
        help="Minimum acceptable refusal accuracy on out-of-domain queries (default: 1.0).",
    )
    parser.add_argument(
        "--min-citation-acc",
        type=float,
        default=1.0,
        help="Minimum acceptable exact-citation verification accuracy (default: 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path to write detailed per-query evaluation results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases: list[dict[str, Any]] = json.loads(args.dataset.read_text(encoding="utf-8"))

    settings = Settings()
    embedder = LocalNomicEmbedder(
        model_name=args.model,
        expected_dim=settings.embedding_dim,
    )
    repo = PostgresLegalRepository(
        database_url=args.database_url,
        embedder=embedder,
        rrf_k=settings.rrf_k,
        evidence_threshold=settings.evidence_threshold,
        max_results=settings.max_results_per_search,
    )

    answerable_results: list[dict[str, Any]] = []
    refusal_results: list[dict[str, Any]] = []
    citation_results: list[dict[str, Any]] = []

    started_all = time.perf_counter()

    for case in cases:
        case_type = case["type"]
        case_id = case["id"]
        t0 = time.perf_counter()

        if case_type == "answerable":
            res = repo.search_judgments(
                query=case["query"],
                court=case.get("court"),
                year=case.get("year"),
                limit=args.limit,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            expected_norm = normalize_citation(case["expected_citation"])
            returned_norms = [normalize_citation(h.citation) for h in res.hits]
            rank = (
                returned_norms.index(expected_norm) + 1
                if expected_norm in returned_norms
                else None
            )
            answerable_results.append(
                {
                    "id": case_id,
                    "expected": case["expected_citation"],
                    "sufficient_evidence": res.sufficient_evidence,
                    "top_score": res.top_evidence_score,
                    "rank": rank,
                    "hit": rank is not None,
                    "rr": (1.0 / rank) if rank is not None else 0.0,
                    "returned": [h.citation for h in res.hits],
                    "latency_ms": round(elapsed_ms, 1),
                }
            )
        elif case_type == "should_refuse":
            res = repo.search_judgments(query=case["query"], limit=args.limit)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            passed = (not res.sufficient_evidence) and (len(res.hits) == 0)
            refusal_results.append(
                {
                    "id": case_id,
                    "sufficient_evidence": res.sufficient_evidence,
                    "top_score": res.top_evidence_score,
                    "hits_count": len(res.hits),
                    "passed": passed,
                    "latency_ms": round(elapsed_ms, 1),
                }
            )
        elif case_type == "exact_citation":
            res = repo.verify_citation(case["citation"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            expected_exists = bool(case["expected_exists"])
            passed = res.exists == expected_exists
            if expected_exists and case.get("expected_citation"):
                passed = passed and (
                    normalize_citation(res.matched_citation)
                    == normalize_citation(case["expected_citation"])
                )
            citation_results.append(
                {
                    "id": case_id,
                    "citation": case["citation"],
                    "exists": res.exists,
                    "matched_citation": res.matched_citation,
                    "passed": passed,
                    "latency_ms": round(elapsed_ms, 1),
                }
            )
        else:
            raise ValueError(f"Unknown eval case type: {case_type}")

    total_elapsed = time.perf_counter() - started_all

    ans_total = len(answerable_results)
    ans_hits = sum(1 for r in answerable_results if r["hit"])
    ans_non_refused = sum(1 for r in answerable_results if r["sufficient_evidence"])
    hit_rate = (ans_hits / ans_total) if ans_total else 0.0
    mrr = (sum(r["rr"] for r in answerable_results) / ans_total) if ans_total else 0.0
    non_refusal_rate = (ans_non_refused / ans_total) if ans_total else 0.0

    ref_total = len(refusal_results)
    ref_pass = sum(1 for r in refusal_results if r["passed"])
    refusal_acc = (ref_pass / ref_total) if ref_total else 0.0

    cit_total = len(citation_results)
    cit_pass = sum(1 for r in citation_results if r["passed"])
    citation_acc = (cit_pass / cit_total) if cit_total else 0.0

    print("\n" + "=" * 72)
    print("GOLDEN EVALUATION REPORT")
    print("=" * 72)
    print(f"Model:                     {args.model}")
    print(f"Evidence threshold:        {settings.evidence_threshold} | RRF k={settings.rrf_k}")
    print(f"Total eval runtime:        {total_elapsed:.2f}s")
    print("-" * 72)
    print(f"Answerable Hit@{args.limit}:          {ans_hits}/{ans_total} ({hit_rate:.3f})")
    print(f"Answerable MRR@{args.limit}:          {mrr:.3f}")
    print(f"Answerable Non-Refusal:    {ans_non_refused}/{ans_total} ({non_refusal_rate:.3f})")
    print(f"Should-Refuse Accuracy:    {ref_pass}/{ref_total} ({refusal_acc:.3f})")
    print(f"Exact-Citation Accuracy:   {cit_pass}/{cit_total} ({citation_acc:.3f})")
    print("-" * 72)

    print("\nPer-query details:")
    for r in answerable_results:
        status = f"HIT rank={r['rank']}" if r["hit"] else "MISS"
        print(
            f"  [answerable] {r['id']:<30} {status:<12} "
            f"top_score={r['top_score']:.4f} latency={r['latency_ms']}ms"
        )
    for r in refusal_results:
        status = "REFUSED (PASS)" if r["passed"] else "LEAKED (FAIL)"
        print(
            f"  [refuse]     {r['id']:<30} {status:<14} "
            f"top_score={r['top_score']:.4f} latency={r['latency_ms']}ms"
        )
    for r in citation_results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [citation]   {r['id']:<30} {status:<12} "
            f"exists={r['exists']} matched={r['matched_citation']}"
        )

    summary = {
        "model": args.model,
        "evidence_threshold": settings.evidence_threshold,
        "rrf_k": settings.rrf_k,
        "limit": args.limit,
        "hit_rate": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "non_refusal_rate": round(non_refusal_rate, 4),
        "refusal_accuracy": round(refusal_acc, 4),
        "citation_accuracy": round(citation_acc, 4),
        "answerable": answerable_results,
        "refusal": refusal_results,
        "citation": citation_results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")

    failed = (
        hit_rate < args.min_hit_rate
        or refusal_acc < args.min_refusal_acc
        or citation_acc < args.min_citation_acc
    )
    if failed:
        print(
            "\nEVAL REGRESSION DETECTED: "
            f"hit_rate={hit_rate:.3f} (min {args.min_hit_rate:.3f}), "
            f"refusal_acc={refusal_acc:.3f} (min {args.min_refusal_acc:.3f}), "
            f"citation_acc={citation_acc:.3f} (min {args.min_citation_acc:.3f})",
            file=sys.stderr,
        )
        return 1

    print("\nEVAL PASSED ALL THRESHOLDS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
