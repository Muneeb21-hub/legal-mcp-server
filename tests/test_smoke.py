"""Smoke tests for Step 0 skeleton and runtime configuration constraints."""

import legal_mcp
from legal_mcp.config import Settings


def test_version_defined() -> None:
    assert legal_mcp.__version__ == "0.1.0"


def test_runtime_settings_defaults_and_isolation() -> None:
    settings = Settings(_env_file=None)
    assert settings.embedding_dim == 768
    assert settings.rrf_k == 60
    assert settings.daily_rate_limit == 30
    assert settings.max_results_per_search == 10
    assert settings.evidence_threshold == 0.28
    assert settings.log_query_text is False

    field_names = " ".join(Settings.model_fields.keys()).lower()
    assert "pinecone" not in field_names
    assert "firestore" not in field_names
