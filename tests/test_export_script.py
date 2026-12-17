"""Offline unit tests for scripts/export_sample_from_pinecone.py (no network calls)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "export_sample_from_pinecone.py"
if not SCRIPT_PATH.exists():
    pytest.skip("Local scripts/ directory is not present.", allow_module_level=True)


def load_export_module():
    spec = importlib.util.spec_from_file_location("export_sample_from_pinecone", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


exporter = load_export_module()


class FakeIndex:
    """In-memory read-only stub mimicking Pinecone Index.list and Index.fetch."""

    def __init__(self, vectors: dict[str, dict]):
        self._vectors = vectors

    def list(self, *, limit: int = 100, namespace: str = ""):
        ids = list(self._vectors.keys())
        for start in range(0, len(ids), limit):
            page_ids = ids[start : start + limit]
            yield SimpleNamespace(vectors=[SimpleNamespace(id=vid) for vid in page_ids])

    def fetch(self, *, ids, namespace: str = ""):
        result = {}
        for vid in ids:
            if vid in self._vectors:
                result[vid] = SimpleNamespace(metadata=self._vectors[vid], values=[0.1, 0.2])
        return SimpleNamespace(vectors=result)


def test_grouping_active_filter_and_missing_chunk_drop() -> None:
    vectors = {
        "v1": {
            "parent_citation": "2020 SCMR 100",
            "case_no": "C.A. 1/2020",
            "court": "Supreme Court",
            "year": 2020.0,
            "status": "Active",
            "is_reported": True,
            "chunk_index": 1.0,
            "chunk_text": "Second chunk text.",
            "context_prefix": "SC 2020 context",
            "pdf_url": "https://example.com/secret.pdf",
        },
        "v2": {
            "citation": "2020 SCMR 100",
            "parent_citation": "2020 SCMR 100",
            "case_no": "C.A. 1/2020",
            "court": "Supreme Court",
            "year": 2020.0,
            "status": "active",
            "is_reported": True,
            "chunk_index": 0.0,
            "chunk_text": "First chunk text.",
            "context_prefix": "SC 2020 intro",
            "pdf_url": "https://example.com/secret.pdf",
        },
        "v3": {
            "citation": "2019 PLD 50",
            "case_no": "W.P. 9/2019",
            "court": "Lahore High Court",
            "year": 2019,
            "status": "inactive",
            "is_reported": True,
            "chunk_index": 0,
            "chunk_text": "Should be excluded because status is inactive.",
        },
        "v4": {
            "citation": "2021 CLC 12",
            "case_no": "RFA 4/2021",
            "court": "Sindh High Court",
            "year": 2021,
            "status": "active",
            "is_reported": False,
            "chunk_index": 0,
            "chunk_text": "   ",
        },
        "v5": {
            "_id": "orphan-5",
            "court": "Peshawar High Court",
            "year": 2022,
            "status": "active",
            "chunk_index": 0,
            "chunk_text": "Fallback key by _id when citation and case_no missing.",
        },
    }
    fake_idx = FakeIndex(vectors)
    total_vectors, catalog = exporter.catalog_pinecone_judgments(
        fake_idx, namespace="", batch_size=2, workers=2
    )
    assert total_vectors == 5
    assert len(catalog) == 4  # v1+v2 grouped together, plus v3, v4, v5

    active_all = [e for e in catalog.values() if e.status == "active"]
    assert len(active_all) == 3  # excludes inactive v3

    eligible = [e for e in active_all if e.has_chunk_text]
    dropped = [e for e in active_all if not e.has_chunk_text]
    assert len(eligible) == 2
    assert len(dropped) == 1
    assert dropped[0].citation == "2021 CLC 12"


def test_stratified_sampling_determinism_and_reported_preference() -> None:
    entries = []
    # Stratum A: SC 2020 (20 entries: 5 reported, 15 unreported)
    for i in range(20):
        entries.append(
            exporter.JudgmentCatalogEntry(
                key=(f"2020 scmr {i}", f"ca {i}"),
                vector_ids=[f"sc_{i}"],
                court="Supreme Court",
                year=2020,
                status="active",
                is_reported=(i < 5),
                has_chunk_text=True,
                citation=f"2020 SCMR {i}",
            )
        )
    # Stratum B: LHC 2021 (10 entries: 4 reported, 6 unreported)
    for i in range(10):
        entries.append(
            exporter.JudgmentCatalogEntry(
                key=(f"2021 pld {i}", f"wp {i}"),
                vector_ids=[f"lhc_{i}"],
                court="Lahore High Court",
                year=2021,
                status="active",
                is_reported=(i < 4),
                has_chunk_text=True,
                citation=f"2021 PLD {i}",
            )
        )

    sample1 = exporter.sample_judgments(entries, target=9, seed=42)
    sample2 = exporter.sample_judgments(list(reversed(entries)), target=9, seed=42)

    assert len(sample1) == 9
    assert [e.key for e in sample1] == [e.key for e in sample2]

    counts = Counter((e.court, e.year) for e in sample1)
    assert counts[("Supreme Court", 2020)] == 6
    assert counts[("Lahore High Court", 2021)] == 3

    # In SC (quota 6, 5 reported), all 5 reported must be selected plus 1 unreported.
    sc_reported = sum(1 for e in sample1 if e.court == "Supreme Court" and e.is_reported)
    assert sc_reported == 5

    # In LHC (quota 3, 4 reported), all 3 selected must be reported.
    lhc_reported = sum(1 for e in sample1 if e.court == "Lahore High Court" and e.is_reported)
    assert lhc_reported == 3


def test_chunk_sorting_context_separation_and_pdf_url_excluded() -> None:
    vectors = {
        "c2": {
            "parent_citation": "2022 SCMR 77",
            "citation": "2022 SCMR 77",
            "case_no": "C.P. 10/2022",
            "court": "Supreme Court",
            "year": 2022.0,
            "bench_size": 3.0,
            "judges": ["Justice A", "Justice B"],
            "statutes_cited": ["Constitution Art. 199"],
            "cited_cases": ["2018 SCMR 1"],
            "outcome": "Dismissed",
            "headnotes": "Constitutional petition headnote.",
            "status": "active",
            "is_reported": True,
            "chunk_index": 2.0,
            "chunk_text": "Chunk two body",
            "context_prefix": "Prefix two",
            "pdf_url": "https://example.com/do-not-export.pdf",
        },
        "c0": {
            "parent_citation": "2022 SCMR 77",
            "case_no": "C.P. 10/2022",
            "status": "active",
            "chunk_index": 0.0,
            "chunk_text": "Chunk zero body",
            "context_prefix": "Prefix zero",
            "pdf_url": "https://example.com/do-not-export.pdf",
        },
        "c1": {
            "parent_citation": "2022 SCMR 77",
            "case_no": "C.P. 10/2022",
            "status": "active",
            "chunk_index": 1.0,
            "chunk_text": "Chunk one body",
            "context_prefix": "Prefix one",
            "pdf_url": "https://example.com/do-not-export.pdf",
        },
        "c_empty": {
            "parent_citation": "2022 SCMR 77",
            "case_no": "C.P. 10/2022",
            "status": "active",
            "chunk_index": 3.0,
            "chunk_text": "   ",
            "context_prefix": "Ignored",
        },
    }
    fake_idx = FakeIndex(vectors)
    _, catalog = exporter.catalog_pinecone_judgments(fake_idx, namespace="", batch_size=10, workers=1)
    selected = list(catalog.values())
    records, dropped, skipped = exporter.fetch_and_assemble_selected(
        fake_idx, namespace="", selected=selected, batch_size=10, workers=1
    )

    assert dropped == []
    assert skipped == 1
    assert len(records) == 1
    rec = records[0]

    assert "pdf_url" not in rec
    assert set(rec.keys()) == set(exporter.OUTPUT_FIELDS)
    assert rec["year"] == 2022
    assert rec["bench_size"] == 3
    assert [c["chunk_index"] for c in rec["chunks"]] == [0, 1, 2]
    assert rec["chunks"][0] == {
        "chunk_index": 0,
        "chunk_text": "Chunk zero body",
        "context_prefix": "Prefix zero",
    }


def test_url_safe_batching_respects_count_and_url_budget() -> None:
    ids = [f"very-long-vector-identifier-{i:04d}-" + ("x" * 120) for i in range(15)]
    batches = exporter.make_url_safe_batches(ids, max_batch_size=10, max_url_chars=600)
    assert len(batches) > 2
    assert all(1 <= len(b) <= 10 for b in batches)
    assert [vid for b in batches for vid in b] == ids


def test_env_loader_rejects_placeholders(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "PINECONE_API_KEY=paste_your_key_here\n"
        "PINECONE_INDEX_NAME=paste_your_index_name_here\n"
        "PINECONE_NAMESPACE=\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        exporter.load_pinecone_env(env_file)


def test_export_script_is_strictly_read_only() -> None:
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_methods = {
        "upsert",
        "update",
        "delete",
        "upsert_records",
        "delete_index",
        "create_index",
        "configure_index",
    }
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden_methods
        ):
            found.append(node.func.attr)
    assert found == []
