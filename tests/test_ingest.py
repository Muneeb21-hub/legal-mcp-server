"""Offline unit tests for Step 2 ingestion, normalization, embeddings, and Docker isolation."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from legal_mcp.db import HNSW_INDEX_SQL, SCHEMA_SQL
from legal_mcp.embeddings import LocalNomicEmbedder
from legal_mcp.normalize import (
    build_embedding_text,
    canonical_court,
    compute_chunk_hash,
    make_judgment_key,
    normalize_citation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FakeFastEmbedModel:
    """Stub fastembed.TextEmbedding capturing prefixed inputs."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.seen_inputs: list[str] = []

    def embed(self, documents, batch_size: int = 256):
        docs = list(documents)
        self.seen_inputs.extend(docs)
        return [[0.01] * self.dim for _ in docs]


def test_normalization_and_court_canonicalization() -> None:
    assert normalize_citation("  P.L.D.  2013   SC 594 ") == "pld 2013 sc 594"
    assert normalize_citation("2024 CLC 1648") == "2024 clc 1648"
    assert make_judgment_key("PLD 2013 SC 594", "PLD 2013 SC 594", "CRL.A.140/2005") == (
        "pld 2013 sc 594|crl.a.140/2005"
    )
    assert canonical_court("Lahore HC") == "Lahore High Court"
    assert canonical_court("Sindh HC") == "Sindh High Court"
    assert canonical_court("Supreme Court of Pakistan") == "Supreme Court"
    assert canonical_court("Federal Constitutional Court") == "Federal Constitutional Court"


def test_build_embedding_text_keeps_clean_source_and_combines_prefix() -> None:
    chunk_text = "Original judgment body text."
    combined = build_embedding_text("Case context prefix.", chunk_text)
    assert combined == "Case context prefix.\n\nOriginal judgment body text."
    assert build_embedding_text("", chunk_text) == "Original judgment body text."
    assert chunk_text == "Original judgment body text."


def test_compute_chunk_hash_detects_model_context_and_text_changes() -> None:
    h1 = compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5-Q", "ctx", "body")
    h2 = compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5-Q", "ctx", "body")
    h_model = compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5", "ctx", "body")
    h_ctx = compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5-Q", "ctx2", "body")
    h_body = compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5-Q", "ctx", "body2")

    assert h1 == h2
    assert len({h1, h_model, h_ctx, h_body}) == 4


def test_local_nomic_embedder_prefixes_and_dimension_validation() -> None:
    stub = FakeFastEmbedModel(dim=768)
    embedder = LocalNomicEmbedder(expected_dim=768, _model=stub)

    doc_vecs = embedder.embed_documents(["first chunk", "second chunk"])
    query_vec = embedder.embed_query("khula dower section 10")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 768
    assert len(query_vec) == 768
    assert stub.seen_inputs == [
        "search_document: first chunk",
        "search_document: second chunk",
        "search_query: khula dower section 10",
    ]

    bad_embedder = LocalNomicEmbedder(expected_dim=768, _model=FakeFastEmbedModel(dim=384))
    with pytest.raises(ValueError, match="Expected 768-dim vector"):
        bad_embedder.embed_query("wrong dim")


def test_schema_and_docker_runtime_isolation() -> None:
    assert "vector(768)" in SCHEMA_SQL
    assert "GENERATED ALWAYS AS" in SCHEMA_SQL
    assert "USING GIN (search_tsv)" in SCHEMA_SQL
    assert "USING hnsw (embedding vector_cosine_ops)" in HNSW_INDEX_SQL

    compose_text = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "PINECONE" not in compose_text.upper()
    assert "FIRESTORE" not in compose_text.upper()
    assert "env_file" not in compose_text

    dockerignore_text = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore_text.splitlines()


def test_sanitize_pg_text_strips_nul_and_preserves_clean_hashes() -> None:
    ingest_path = PROJECT_ROOT / "scripts" / "ingest.py"
    if not ingest_path.exists():
        pytest.skip("Local scripts/ingest.py is not present.")
    spec = importlib.util.spec_from_file_location("ingest_script", ingest_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    assert mod.sanitize_pg_text("abc\x00def\x00 ") == "abcdef"
    assert mod.sanitize_pg_text(None) == ""
    clean_ctx = "Context prefix."
    clean_body = "Clean judgment text."
    assert compute_chunk_hash(
        "nomic-ai/nomic-embed-text-v1.5-Q",
        mod.sanitize_pg_text(clean_ctx),
        mod.sanitize_pg_text(clean_body),
    ) == compute_chunk_hash("nomic-ai/nomic-embed-text-v1.5-Q", clean_ctx, clean_body)
