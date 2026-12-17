"""Offline unit tests for scripts/build_sample_from_local.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "build_sample_from_local.py"
if not SCRIPT_PATH.exists():
    pytest.skip("Local scripts/ directory is not present.", allow_module_level=True)


def load_builder_module():
    spec = importlib.util.spec_from_file_location("build_sample_from_local", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


builder = load_builder_module()


def make_gemini_context_line(key: str, text: str) -> str:
    payload = {
        "key": key,
        "response": {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": text, "thoughtSignature": "opaque-sig=="}],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ]
        },
    }
    return json.dumps(payload)


def test_join_local_judgment_with_gemini_context_and_schema(tmp_path: Path) -> None:
    judgments_file = tmp_path / "judgments.jsonl"
    contexts_file = tmp_path / "contexts.jsonl"
    out_file = tmp_path / "sample_judgments.jsonl"

    judgment = {
        "parent_key": "PLD 2013 SC 594",
        "citation": "PLD 2013 SC 594",
        "case_no": "CRL.A.140/2005",
        "court": "Supreme Court",
        "year": 2013,
        "bench_size": 2,
        "judges": ["Mr. Justice Asif Saeed Khan Khosa, CJ", "Mr. Justice Amir Hani Muslim"],
        "statutes_cited": ["National Accountability Ordinance, 1999 Section 3"],
        "headnotes": "Scope of NAB Ordinance.",
        "outcome": "Disposed of",
        "pdfUrl": "https://www.supremecourt.gov.pk/downloads_judgements/Crl.A.140of2005.pdf",
        "is_reported": True,
        "cited_cases": ["1992 SCMR 563"],
        "original_chunks_count": 51,
        "rechunked_chunks_count": 102,
        "full_text_length": 113471,
        "chunks": [
            {"chunk_index": 2, "chunk_text": "Chunk two body."},
            {"chunk_index": 0, "chunk_text": "Chunk zero body."},
            {"chunk_index": 1, "chunk_text": "   "},
        ],
    }
    judgments_file.write_text(json.dumps(judgment) + "\n", encoding="utf-8")

    contexts_file.write_text(
        "\n".join(
            [
                make_gemini_context_line("PLD_2013_SC_594_chk_0", "Context for chunk zero."),
                make_gemini_context_line("PLD_2013_SC_594_chk_2", "Context for chunk two."),
                "{bad json line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = builder.main(
        [
            "--judgments",
            str(judgments_file),
            "--contexts",
            str(contexts_file),
            "--target",
            "10",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0

    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])

    expected_keys = {
        "citation",
        "parent_citation",
        "case_no",
        "court",
        "year",
        "judges",
        "bench_size",
        "outcome",
        "headnotes",
        "statutes_cited",
        "cited_cases",
        "status",
        "is_reported",
        "chunks",
    }
    assert set(rec.keys()) == expected_keys
    assert "pdfUrl" not in rec
    assert "pdf_url" not in rec
    assert rec["parent_citation"] == "PLD 2013 SC 594"
    assert rec["status"] == ""  # Never fabricated as 'active' when absent
    assert [c["chunk_index"] for c in rec["chunks"]] == [0, 2]
    assert rec["chunks"][0] == {
        "chunk_index": 0,
        "chunk_text": "Chunk zero body.",
        "context_prefix": "Context for chunk zero.",
    }
    assert rec["chunks"][1]["context_prefix"] == "Context for chunk two."


def test_explicit_status_filters_to_active_only(tmp_path: Path) -> None:
    judgments_file = tmp_path / "judgments.jsonl"
    out_file = tmp_path / "out.jsonl"

    records = [
        {
            "citation": "2020 SCMR 1",
            "case_no": "CA 1",
            "court": "Supreme Court",
            "year": 2020,
            "status": "active",
            "is_reported": True,
            "chunks": [{"chunk_index": 0, "chunk_text": "Active text"}],
        },
        {
            "citation": "2020 SCMR 2",
            "case_no": "CA 2",
            "court": "Supreme Court",
            "year": 2020,
            "status": "overruled",
            "is_reported": True,
            "chunks": [{"chunk_index": 0, "chunk_text": "Inactive text"}],
        },
    ]
    judgments_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rc = builder.main(["--judgments", str(judgments_file), "--target", "10", "--output", str(out_file)])
    assert rc == 0
    out_records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(out_records) == 1
    assert out_records[0]["citation"] == "2020 SCMR 1"
    assert out_records[0]["status"] == "active"


def test_directory_loading_stratified_sampling_and_context_gating(tmp_path: Path) -> None:
    j_dir = tmp_path / "judgments"
    c_dir = tmp_path / "contexts"
    j_dir.mkdir()
    c_dir.mkdir()

    shard1 = []
    shard2 = []
    ctx_lines = []

    # 12 Supreme Court 2021 (4 reported, 8 unreported) - all contextualized
    for i in range(12):
        cit = f"2021 SCMR {100 + i}"
        shard1.append(
            {
                "parent_key": cit,
                "citation": cit,
                "case_no": f"CA {i}",
                "court": "Supreme Court",
                "year": 2021,
                "is_reported": i < 4,
                "chunks": [{"chunk_index": 0, "chunk_text": f"SC body {i}"}],
            }
        )
        ctx_lines.append(make_gemini_context_line(f"2021_SCMR_{100 + i}_chk_0", f"SC ctx {i}"))

    # 6 Lahore High Court 2022 (3 reported, 3 unreported) - all contextualized
    for i in range(6):
        cit = f"2022 CLC {200 + i}"
        shard2.append(
            {
                "parent_key": cit,
                "citation": cit,
                "case_no": f"WP {i}",
                "court": "Lahore High Court",
                "year": 2022,
                "is_reported": i < 3,
                "chunks": [{"chunk_index": 0, "chunk_text": f"LHC body {i}"}],
            }
        )
        ctx_lines.append(make_gemini_context_line(f"2022_CLC_{200 + i}_chk_0", f"LHC ctx {i}"))

    # 4 extra without context shards
    for i in range(4):
        cit = f"2023 PLD {300 + i}"
        shard2.append(
            {
                "parent_key": cit,
                "citation": cit,
                "case_no": f"CP {i}",
                "court": "Sindh High Court",
                "year": 2023,
                "is_reported": True,
                "chunks": [{"chunk_index": 0, "chunk_text": f"SHC body {i}"}],
            }
        )

    (j_dir / "part1.jsonl").write_text("\n".join(json.dumps(r) for r in shard1) + "\n", encoding="utf-8")
    (j_dir / "part2.jsonl").write_text("\n".join(json.dumps(r) for r in shard2) + "\n", encoding="utf-8")
    (c_dir / "ctx1.jsonl").write_text("\n".join(ctx_lines) + "\n", encoding="utf-8")

    out1 = tmp_path / "out1.jsonl"
    out2 = tmp_path / "out2.jsonl"

    assert (
        builder.main(
            [
                "--judgments",
                str(j_dir),
                "--contexts",
                str(c_dir),
                "--target",
                "9",
                "--seed",
                "42",
                "--output",
                str(out1),
            ]
        )
        == 0
    )
    assert (
        builder.main(
            [
                "--judgments",
                str(j_dir),
                "--contexts",
                str(c_dir),
                "--target",
                "9",
                "--seed",
                "42",
                "--output",
                str(out2),
            ]
        )
        == 0
    )

    lines1 = out1.read_text(encoding="utf-8").splitlines()
    lines2 = out2.read_text(encoding="utf-8").splitlines()
    assert lines1 == lines2  # deterministic
    assert len(lines1) == 9

    recs = [json.loads(line) for line in lines1]
    courts = Counter(r["court"] for r in recs)
    assert courts["Supreme Court"] == 6
    assert courts["Lahore High Court"] == 3
    assert "Sindh High Court" not in courts  # gated out because no context shard matched
    assert sum(1 for r in recs if r["court"] == "Supreme Court" and r["is_reported"]) == 4
    assert sum(1 for r in recs if r["court"] == "Lahore High Court" and r["is_reported"]) == 3

    # With --allow-missing-context, Sindh High Court becomes eligible too
    out_all = tmp_path / "out_all.jsonl"
    assert (
        builder.main(
            [
                "--judgments",
                str(j_dir),
                "--contexts",
                str(c_dir),
                "--target",
                "22",
                "--allow-missing-context",
                "--output",
                str(out_all),
            ]
        )
        == 0
    )
    all_recs = [json.loads(line) for line in out_all.read_text(encoding="utf-8").splitlines()]
    assert len(all_recs) == 22
