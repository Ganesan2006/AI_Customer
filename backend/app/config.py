import json
from functools import lru_cache
from typing import Any, List, Literal, Optional, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Customer Coaching Assistant"
    api_prefix: str = "/api"
    port: int = 8000
    host: str = "0.0.0.0"
    log_level: str = "INFO"
    environment: str = "development"

    # Allowed CORS Origins - support comma-separated strings or list of strings
    cors_origins: Union[str, List[str]] = [
        "https://ganesan2006.github.io",
        "https://ai-customer-backend-t3e5.onrender.com",
        "https://aliya1000.github.io",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5501",
        "http://127.0.0.1:5501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://0.0.0.0:8000",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
        "*",
    ]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    # Standalone RAG Microservice URL & Authentication
    rag_service_url: str = "http://localhost:8001"
    rag_fallback_url: Optional[str] = None
    rag_internal_secret: str = "rag-backend-secret-key-2026"
    rag_request_timeout: float = 30.0
    rag_max_retries: int = 3

    # Supabase credentials
    supabase_url: Optional[str] = None
    supabase_key: Optional[str] = None
    supabase_service_role_key: Optional[str] = None
    supabase_storage_bucket: str = "knowledge-docs"

    # LLM API keys & Models
    llm_provider: str = "groq"
    groq_api_key: Optional[str] = None
    groq_model: str = "openai/gpt-oss-20b"
    openai_api_key: Optional[str] = None
    llm_request_timeout: float = 30.0
    llm_max_retries: int = 3
    agent_execution_timeout: float = 35.0

    # Stage 2 Escalation Risk Monitor threshold (0-100)
    escalation_risk_threshold: int = 70

    # Token-efficiency & LLM optimization layer
    token_optimization_enabled: bool = True
    token_budget_mode: Literal["strict", "balanced", "unbounded"] = "balanced"
    fallback_to_unoptimized_prompt: bool = True

    # Dynamic per-agent input & output token budgets
    intent_sentiment_max_input_tokens: int = 1200
    intent_sentiment_max_output_tokens: int = 420
    knowledge_query_max_input_tokens: int = 700
    knowledge_query_max_output_tokens: int = 160
    knowledge_selection_max_input_tokens: int = 1800
    knowledge_selection_max_output_tokens: int = 650
    coaching_suggestion_max_input_tokens: int = 2000
    coaching_suggestion_max_output_tokens: int = 800
    reply_evaluation_max_input_tokens: int = 2000
    reply_evaluation_max_output_tokens: int = 850
    escalation_risk_max_input_tokens: int = 1800
    escalation_risk_max_output_tokens: int = 600
    history_summary_max_output_tokens: int = 400

    # Shared memory, sliding window & semantic context selection
    memory_recent_window_messages: int = 4
    memory_summary_trigger_messages: int = 6
    memory_history_token_budget: int = 450
    memory_summary_max_tokens: int = 200
    semantic_context_top_k: int = 2

    # RAG context optimization
    rag_top_k: int = 3
    rag_min_relevance_score: float = 0.25
    rag_mmr_lambda: float = 0.7
    rag_dedup_similarity_threshold: float = 0.92
    rag_chunk_max_tokens: int = 120
    rag_embedding_cache_size: int = 256

    # Task-based model routing
    enable_task_model_routing: bool = True
    fast_tier_groq_model: str = "openai/gpt-oss-20b"
    standard_tier_groq_model: str = ""
    fast_tier_openai_model: str = "gpt-4o-mini"
    standard_tier_openai_model: str = "gpt-4o-mini"

    # Pinecone / RAG settings
    pinecone_api_key: Optional[str] = None
    pinecone_environment: Optional[str] = None
    pinecone_index_name: Optional[str] = "rag-hybrid-search"

    model_config = SettingsConfigDict(
        env_file=["backend/.env", ".env"],
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
