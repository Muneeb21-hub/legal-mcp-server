"""Structured Pydantic output models for the Pakistani Legal Research MCP Server."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    """Single ranked judgment hit returned by search_judgments."""

    citation: str
    court: str
    year: int | None = None
    case_no: str
    snippet: str
    evidence_score: float
    sufficient_evidence: bool


class SearchJudgmentsResult(BaseModel):
    """Structured result for search_judgments, including evidence-threshold refusal."""

    query: str
    sufficient_evidence: bool
    evidence_threshold: float
    top_evidence_score: float
    refusal_message: str | None = None
    total_hits: int
    hits: list[SearchHit] = Field(default_factory=list)


class JudgmentChunkOut(BaseModel):
    """Single clean chunk of a judgment ordered by chunk_index."""

    chunk_index: int
    chunk_text: str


class GetJudgmentResult(BaseModel):
    """Full reassembled judgment or clean not-found error."""

    found: bool
    error: str | None = None
    citation: str | None = None
    parent_citation: str | None = None
    case_no: str | None = None
    court: str | None = None
    year: int | None = None
    judges: list[str] = Field(default_factory=list)
    bench_size: int | None = None
    outcome: str | None = None
    headnotes: str | None = None
    statutes_cited: list[str] = Field(default_factory=list)
    cited_cases: list[str] = Field(default_factory=list)
    status: str | None = None
    is_reported: bool | None = None
    chunk_count: int = 0
    full_text: str | None = None
    chunks: list[JudgmentChunkOut] = Field(default_factory=list)


class VerifyCitationResult(BaseModel):
    """Exact/normalised citation lookup result (never fuzzy-guessed)."""

    exists: bool
    matched_citation: str | None = None
    court: str | None = None
    year: int | None = None
    case_no: str | None = None
    note: str


class CheckOverruledResult(BaseModel):
    """Overruling status derived strictly from stored metadata (never guessed)."""

    citation_or_id: str
    found: bool
    matched_citation: str | None = None
    status: Literal["good_law", "overruled", "unknown"]
    note: str
    citing_cases_in_sample: list[str] = Field(default_factory=list)
