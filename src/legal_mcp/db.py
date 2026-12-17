"""PostgreSQL + pgvector schema management and connection helpers."""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS vector;"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS judgments (
    id BIGSERIAL PRIMARY KEY,
    judgment_key TEXT UNIQUE NOT NULL,
    citation TEXT NOT NULL DEFAULT '',
    citation_norm TEXT NOT NULL DEFAULT '',
    parent_citation TEXT NOT NULL DEFAULT '',
    parent_citation_norm TEXT NOT NULL DEFAULT '',
    case_no TEXT NOT NULL DEFAULT '',
    case_no_norm TEXT NOT NULL DEFAULT '',
    court TEXT NOT NULL DEFAULT '',
    court_canonical TEXT NOT NULL DEFAULT '',
    year INTEGER,
    judges TEXT[] NOT NULL DEFAULT '{}',
    bench_size INTEGER,
    outcome TEXT NOT NULL DEFAULT '',
    headnotes TEXT NOT NULL DEFAULT '',
    statutes_cited TEXT[] NOT NULL DEFAULT '{}',
    cited_cases TEXT[] NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT '',
    is_reported BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS judgment_chunks (
    id BIGSERIAL PRIMARY KEY,
    judgment_id BIGINT NOT NULL REFERENCES judgments(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    context_prefix TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    search_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(context_prefix, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(chunk_text, '')), 'A')
    ) STORED,
    UNIQUE (judgment_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_judgments_citation_norm
    ON judgments (citation_norm);

CREATE INDEX IF NOT EXISTS idx_judgments_parent_citation_norm
    ON judgments (parent_citation_norm);

CREATE INDEX IF NOT EXISTS idx_judgments_case_no_norm
    ON judgments (case_no_norm);

CREATE INDEX IF NOT EXISTS idx_judgments_court_year
    ON judgments (court_canonical, year);

CREATE INDEX IF NOT EXISTS idx_chunks_judgment_order
    ON judgment_chunks (judgment_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv
    ON judgment_chunks USING GIN (search_tsv);
"""

HNSW_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON judgment_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


def connect(database_url: str, *, register_pgvector: bool = True) -> psycopg.Connection:
    """Open a psycopg connection and optionally register pgvector adapters."""
    conn = psycopg.connect(database_url)
    if register_pgvector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            conn.rollback()
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    """Create the vector extension, base tables, and B-tree/GIN indexes idempotently."""
    with conn.cursor() as cur:
        cur.execute(EXTENSION_SQL)
    conn.commit()
    register_vector(conn)
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()


def ensure_hnsw_index(conn: psycopg.Connection) -> None:
    """Create the pgvector HNSW cosine index if it does not already exist."""
    with conn.cursor() as cur:
        cur.execute(HNSW_INDEX_SQL)
    conn.commit()
