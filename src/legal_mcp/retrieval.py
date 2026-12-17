"""Hybrid pgvector + PostgreSQL BM25 retrieval repository with RRF fusion (k=60)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pgvector import Vector

from legal_mcp.db import connect
from legal_mcp.embeddings import LocalNomicEmbedder
from legal_mcp.models import (
    CheckOverruledResult,
    GetJudgmentResult,
    JudgmentChunkOut,
    SearchHit,
    SearchJudgmentsResult,
    VerifyCitationResult,
)
from legal_mcp.normalize import canonical_court, normalize_citation, normalize_key_part

REFUSAL_MESSAGE = (
    "Insufficient evidence in the sample corpus (1,200 Pakistani court judgments) "
    "to answer this query reliably. No weak matches are returned."
)

_OVERRULED_STATUSES = {"overruled", "reversed", "set aside", "set_aside", "superseded"}
_GOOD_LAW_STATUSES = {"active", "good_law", "good law"}


def compute_rrf_score(dense_rank: int | None, lex_rank: int | None, k: int = 60) -> float:
    """Compute Reciprocal Rank Fusion score from 1-based dense and lexical ranks."""
    score = 0.0
    if dense_rank is not None and dense_rank > 0:
        score += 1.0 / (k + dense_rank)
    if lex_rank is not None and lex_rank > 0:
        score += 1.0 / (k + lex_rank)
    return score


def compute_evidence_score(
    dense_sim: float,
    bm25_score: float,
    rrf_score: float,
    rrf_k: int = 60,
) -> float:
    """Compute calibrated [0, 1] evidence score combining dense, lexical, and RRF signals."""
    dense_cal = min(1.0, max(0.0, (dense_sim - 0.58) / 0.25))
    lex_cal = min(1.0, max(0.0, bm25_score))
    rrf_max = 2.0 / (rrf_k + 1)
    rrf_agreement = min(1.0, max(0.0, rrf_score / rrf_max))
    gate = max(dense_cal, lex_cal)
    return round(0.55 * dense_cal + 0.30 * lex_cal + 0.15 * rrf_agreement * gate, 4)


def make_snippet(chunk_text: str, max_chars: int = 420) -> str:
    """Return a clean display snippet from chunk_text trimmed on a word boundary."""
    cleaned = re.sub(r"\s+", " ", chunk_text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    trimmed = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{trimmed}..." if trimmed else f"{cleaned[:max_chars]}..."


def classify_overruled_status(raw_status: str | None) -> Literal["good_law", "overruled", "unknown"]:
    """Map stored judgment status metadata without guessing when absent."""
    norm = (raw_status or "").strip().lower()
    if norm in _OVERRULED_STATUSES:
        return "overruled"
    if norm in _GOOD_LAW_STATUSES:
        return "good_law"
    return "unknown"


class PostgresLegalRepository:
    """Read-only runtime repository querying pgvector and Postgres full-text search."""

    def __init__(
        self,
        *,
        database_url: str,
        embedder: LocalNomicEmbedder,
        rrf_k: int = 60,
        evidence_threshold: float = 0.28,
        max_results: int = 10,
    ) -> None:
        self.database_url = database_url
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.evidence_threshold = evidence_threshold
        self.max_results = max_results

    def health_check(self) -> dict[str, Any]:
        """Verify Postgres connectivity and return corpus row counts."""
        with connect(self.database_url) as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM judgments;")
            judgments_count = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM judgment_chunks;")
            chunks_count = int(cur.fetchone()[0])
        return {
            "database": "ok",
            "judgments": judgments_count,
            "chunks": chunks_count,
        }

    def search_judgments(
        self,
        query: str,
        court: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> SearchJudgmentsResult:
        """Run hybrid dense + Postgres BM25 search fused with RRF k=60."""
        clamped_limit = max(1, min(int(limit), self.max_results))
        query_vec = Vector(self.embedder.embed_query(query))

        clauses: list[str] = []
        filter_params: list[Any] = []
        if court and court.strip():
            canon = canonical_court(court)
            clauses.append("(lower(j.court_canonical) = lower(%s) OR lower(j.court) = lower(%s))")
            filter_params.extend([canon, court.strip()])
        if year is not None:
            clauses.append("j.year = %s")
            filter_params.append(int(year))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        extra_and_sql = f"AND {' AND '.join(clauses)}" if clauses else ""

        dense_sql = f"""
            WITH q AS (
                SELECT
                    NULLIF(
                        replace(plainto_tsquery('english', %s)::text, ' & ', ' | '),
                        ''
                    )::tsquery AS tsq,
                    ARRAY(SELECT lexeme FROM unnest(to_tsvector('english', %s))) AS lexes
            ),
            top_dense AS (
                SELECT
                    c.id AS chunk_id,
                    j.id AS judgment_id,
                    COALESCE(NULLIF(j.parent_citation, ''), j.citation) AS citation,
                    j.court_canonical AS court,
                    j.year,
                    j.case_no,
                    c.chunk_text,
                    c.search_tsv,
                    (1.0 - (c.embedding <=> %s)) AS dense_sim
                FROM judgment_chunks c
                JOIN judgments j ON j.id = c.judgment_id
                {where_sql}
                ORDER BY c.embedding <=> %s ASC
                LIMIT 40
            )
            SELECT
                td.chunk_id,
                td.judgment_id,
                td.citation,
                td.court,
                td.year,
                td.case_no,
                td.chunk_text,
                td.dense_sim,
                CASE
                    WHEN q.tsq IS NULL OR cardinality(q.lexes) = 0 THEN 0.0
                    ELSE COALESCE(ts_rank_cd(td.search_tsv, q.tsq, 32), 0.0)
                         * (
                             SELECT COUNT(*)::float / GREATEST(cardinality(q.lexes), 1)
                             FROM unnest(q.lexes) AS lx
                             WHERE td.search_tsv @@ to_tsquery('simple', quote_literal(lx))
                         )
                END AS bm25_score
            FROM top_dense td
            CROSS JOIN q;
        """

        lex_sql = f"""
            WITH q AS (
                SELECT
                    NULLIF(
                        replace(plainto_tsquery('english', %s)::text, ' & ', ' | '),
                        ''
                    )::tsquery AS tsq,
                    ARRAY(SELECT lexeme FROM unnest(to_tsvector('english', %s))) AS lexes
            ),
            lex_candidates AS (
                SELECT
                    c.id AS chunk_id,
                    j.id AS judgment_id,
                    COALESCE(NULLIF(j.parent_citation, ''), j.citation) AS citation,
                    j.court_canonical AS court,
                    j.year,
                    j.case_no,
                    c.chunk_text,
                    c.search_tsv,
                    c.embedding,
                    ts_rank_cd(c.search_tsv, q.tsq, 32) AS raw_bm25
                FROM judgment_chunks c
                JOIN judgments j ON j.id = c.judgment_id
                CROSS JOIN q
                WHERE q.tsq IS NOT NULL
                  AND c.search_tsv @@ q.tsq
                  {extra_and_sql}
                ORDER BY raw_bm25 DESC
                LIMIT 120
            )
            SELECT
                lc.chunk_id,
                lc.judgment_id,
                lc.citation,
                lc.court,
                lc.year,
                lc.case_no,
                lc.chunk_text,
                (
                    lc.raw_bm25 * (
                        SELECT COUNT(*)::float / GREATEST(cardinality(q.lexes), 1)
                        FROM unnest(q.lexes) AS lx
                        WHERE lc.search_tsv @@ to_tsquery('simple', quote_literal(lx))
                    )
                ) AS bm25_score,
                (1.0 - (lc.embedding <=> %s)) AS dense_sim
            FROM lex_candidates lc
            CROSS JOIN q
            ORDER BY bm25_score DESC
            LIMIT 40;
        """

        with connect(self.database_url) as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.ef_search = 100;")
            cur.execute(dense_sql, [query, query, query_vec, *filter_params, query_vec])
            dense_rows = cur.fetchall()

            cur.execute(lex_sql, [query, query, *filter_params, query_vec])
            lex_rows = cur.fetchall()

        candidates_by_chunk: dict[int, dict[str, Any]] = {}
        for rank, row in enumerate(dense_rows, start=1):
            (
                chunk_id,
                judgment_id,
                citation,
                hit_court,
                hit_year,
                case_no,
                chunk_text,
                dense_sim,
                bm25_score,
            ) = row
            candidates_by_chunk[int(chunk_id)] = {
                "chunk_id": int(chunk_id),
                "judgment_id": int(judgment_id),
                "citation": str(citation or ""),
                "court": str(hit_court or ""),
                "year": int(hit_year) if hit_year is not None else None,
                "case_no": str(case_no or ""),
                "chunk_text": str(chunk_text or ""),
                "dense_sim": float(dense_sim or 0.0),
                "bm25_score": float(bm25_score or 0.0),
                "dense_rank": rank,
                "lex_rank": None,
            }

        for rank, row in enumerate(lex_rows, start=1):
            (
                chunk_id,
                judgment_id,
                citation,
                hit_court,
                hit_year,
                case_no,
                chunk_text,
                bm25_score,
                dense_sim,
            ) = row
            cid = int(chunk_id)
            entry = candidates_by_chunk.get(cid)
            if entry is None:
                candidates_by_chunk[cid] = {
                    "chunk_id": cid,
                    "judgment_id": int(judgment_id),
                    "citation": str(citation or ""),
                    "court": str(hit_court or ""),
                    "year": int(hit_year) if hit_year is not None else None,
                    "case_no": str(case_no or ""),
                    "chunk_text": str(chunk_text or ""),
                    "dense_sim": float(dense_sim or 0.0),
                    "bm25_score": float(bm25_score or 0.0),
                    "dense_rank": None,
                    "lex_rank": rank,
                }
            else:
                entry["bm25_score"] = float(bm25_score or 0.0)
                entry["lex_rank"] = rank

        best_per_judgment: dict[int, dict[str, Any]] = {}
        for item in candidates_by_chunk.values():
            rrf_score = compute_rrf_score(item["dense_rank"], item["lex_rank"], k=self.rrf_k)
            evidence_score = compute_evidence_score(
                item["dense_sim"],
                item["bm25_score"],
                rrf_score,
                rrf_k=self.rrf_k,
            )
            item["rrf_score"] = rrf_score
            item["evidence_score"] = evidence_score

            jid = item["judgment_id"]
            existing = best_per_judgment.get(jid)
            if existing is None or (rrf_score, evidence_score) > (
                existing["rrf_score"],
                existing["evidence_score"],
            ):
                best_per_judgment[jid] = item

        ranked = sorted(
            best_per_judgment.values(),
            key=lambda item: (-item["rrf_score"], -item["evidence_score"], item["judgment_id"]),
        )
        top_score = ranked[0]["evidence_score"] if ranked else 0.0

        if not ranked or top_score < self.evidence_threshold:
            return SearchJudgmentsResult(
                query=query,
                sufficient_evidence=False,
                evidence_threshold=self.evidence_threshold,
                top_evidence_score=top_score,
                refusal_message=REFUSAL_MESSAGE,
                total_hits=0,
                hits=[],
            )

        strong_hits = [
            SearchHit(
                citation=item["citation"],
                court=item["court"],
                year=item["year"],
                case_no=item["case_no"],
                snippet=make_snippet(item["chunk_text"]),
                evidence_score=item["evidence_score"],
                sufficient_evidence=True,
            )
            for item in ranked
            if item["evidence_score"] >= self.evidence_threshold
        ][:clamped_limit]

        return SearchJudgmentsResult(
            query=query,
            sufficient_evidence=bool(strong_hits),
            evidence_threshold=self.evidence_threshold,
            top_evidence_score=top_score,
            refusal_message=None if strong_hits else REFUSAL_MESSAGE,
            total_hits=len(strong_hits),
            hits=strong_hits,
        )

    @staticmethod
    def _lookup_judgment_row(cur: Any, citation_or_id: str) -> tuple[Any, ...] | None:
        """Look up a single judgment row by numeric ID or exact/normalised citation/case_no."""
        cleaned = (citation_or_id or "").strip()
        if not cleaned:
            return None

        select_cols = """
            SELECT
                id,
                citation,
                parent_citation,
                case_no,
                court_canonical,
                year,
                judges,
                bench_size,
                outcome,
                headnotes,
                statutes_cited,
                cited_cases,
                status,
                is_reported
            FROM judgments
        """
        if cleaned.isdigit():
            cur.execute(f"{select_cols} WHERE id = %s LIMIT 1;", (int(cleaned),))
            row = cur.fetchone()
            if row is not None:
                return row

        cit_norm = normalize_citation(cleaned)
        case_norm = normalize_key_part(cleaned)
        cur.execute(
            f"""
            {select_cols}
            WHERE citation_norm = %s
               OR parent_citation_norm = %s
               OR case_no_norm = %s
            ORDER BY is_reported DESC, id ASC
            LIMIT 1;
            """,
            (cit_norm, cit_norm, case_norm),
        )
        return cur.fetchone()

    def get_judgment(self, citation_or_id: str) -> GetJudgmentResult:
        """Retrieve a full judgment and reassemble its clean chunks in chunk_index order."""
        with connect(self.database_url) as conn, conn.cursor() as cur:
            row = self._lookup_judgment_row(cur, citation_or_id)
            if row is None:
                return GetJudgmentResult(
                    found=False,
                    error=f"Judgment not found in sample corpus: {citation_or_id}",
                )

            (
                jid,
                citation,
                parent_citation,
                case_no,
                court,
                year,
                judges,
                bench_size,
                outcome,
                headnotes,
                statutes_cited,
                cited_cases,
                status,
                is_reported,
            ) = row

            cur.execute(
                """
                SELECT chunk_index, chunk_text
                FROM judgment_chunks
                WHERE judgment_id = %s
                ORDER BY chunk_index ASC;
                """,
                (int(jid),),
            )
            chunk_rows = cur.fetchall()

        chunks = [
            JudgmentChunkOut(chunk_index=int(idx), chunk_text=str(text))
            for idx, text in chunk_rows
        ]
        full_text = "\n\n".join(c.chunk_text for c in chunks)
        return GetJudgmentResult(
            found=True,
            citation=str(citation or ""),
            parent_citation=str(parent_citation or ""),
            case_no=str(case_no or ""),
            court=str(court or ""),
            year=int(year) if year is not None else None,
            judges=list(judges or []),
            bench_size=int(bench_size) if bench_size is not None else None,
            outcome=str(outcome or ""),
            headnotes=str(headnotes or ""),
            statutes_cited=list(statutes_cited or []),
            cited_cases=list(cited_cases or []),
            status=str(status or ""),
            is_reported=bool(is_reported),
            chunk_count=len(chunks),
            full_text=full_text,
            chunks=chunks,
        )

    def verify_citation(self, citation: str) -> VerifyCitationResult:
        """Exact/normalised check for a citation in the sample corpus (never fuzzy-guesses)."""
        cit_norm = normalize_citation(citation)
        if not cit_norm:
            return VerifyCitationResult(
                exists=False,
                note="Empty citation provided; not in sample corpus.",
            )

        with connect(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COALESCE(NULLIF(parent_citation, ''), citation) AS matched_citation,
                    court_canonical,
                    year,
                    case_no
                FROM judgments
                WHERE citation_norm = %s OR parent_citation_norm = %s
                ORDER BY is_reported DESC, id ASC
                LIMIT 1;
                """,
                (cit_norm, cit_norm),
            )
            row = cur.fetchone()

        if row is None:
            return VerifyCitationResult(
                exists=False,
                note="Citation not in sample corpus (1,200 of 10,243 judgments).",
            )

        matched_citation, court, year, case_no = row
        return VerifyCitationResult(
            exists=True,
            matched_citation=str(matched_citation or ""),
            court=str(court or ""),
            year=int(year) if year is not None else None,
            case_no=str(case_no or ""),
            note="Exact/normalised citation match found in sample corpus.",
        )

    def check_overruled(self, citation_or_id: str) -> CheckOverruledResult:
        """Determine overruling status strictly from stored metadata; 'unknown' if absent."""
        with connect(self.database_url) as conn, conn.cursor() as cur:
            row = self._lookup_judgment_row(cur, citation_or_id)
            if row is None:
                return CheckOverruledResult(
                    citation_or_id=citation_or_id,
                    found=False,
                    status="unknown",
                    note="Judgment not in sample corpus; overruling status is unknown.",
                )

            jid = int(row[0])
            citation = str(row[1] or "")
            parent_citation = str(row[2] or "")
            raw_status = str(row[12] or "")
            display_cit = parent_citation or citation

            target_norms = {
                n for n in (normalize_citation(citation), normalize_citation(parent_citation)) if n
            }

            citing_cases: list[str] = []
            if target_norms:
                cur.execute(
                    """
                    SELECT
                        id,
                        COALESCE(NULLIF(parent_citation, ''), citation) AS citing_cit,
                        cited_cases
                    FROM judgments
                    WHERE id <> %s AND cardinality(cited_cases) > 0;
                    """,
                    (jid,),
                )
                for _, citing_cit, cited_list in cur.fetchall():
                    if any(normalize_citation(c) in target_norms for c in (cited_list or [])):
                        if citing_cit:
                            citing_cases.append(str(citing_cit))
                        if len(citing_cases) >= 10:
                            break

        mapped_status = classify_overruled_status(raw_status)
        if mapped_status == "unknown":
            note = (
                "No overruling status metadata is recorded for this judgment in the sample corpus "
                "(status field is empty/unannotated). Verify against official court records."
            )
        elif mapped_status == "overruled":
            note = f"Marked '{raw_status}' in stored judgment metadata."
        else:
            note = f"Marked '{raw_status}' in stored judgment metadata."

        return CheckOverruledResult(
            citation_or_id=citation_or_id,
            found=True,
            matched_citation=display_cit or None,
            status=mapped_status,
            note=note,
            citing_cases_in_sample=citing_cases,
        )
