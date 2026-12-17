"""Runtime configuration for the Pakistani Legal Research MCP Server.

Strictly excludes any Pinecone or Firestore settings; the runtime server operates
solely against local pgvector and local nomic-embed-text embeddings.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://legal_mcp:legal_mcp_dev_password@localhost:5432/legal_mcp"
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5-Q"
    embedding_dim: int = 768
    evidence_threshold: float = 0.28
    rrf_k: int = 60
    max_results_per_search: int = 10
    daily_rate_limit: int = 30
    mcp_api_keys: str = ""
    cache_ttl_seconds: int = 3600
    cache_max_size: int = 512
    log_query_text: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
