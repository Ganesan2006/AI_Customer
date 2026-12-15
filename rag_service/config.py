import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Base directory for the self-contained RAG service
_PKG_DIR = Path(__file__).resolve().parent

# Load environment variables: check package dir, current dir, or workspace root
_env_candidates = [
    _PKG_DIR / ".env",
    Path.cwd() / ".env",
    _PKG_DIR.parent / ".env",
]
for _env_path in _env_candidates:
    if _env_path.exists():
        load_dotenv(_env_path)
        break
else:
    load_dotenv()


@dataclass
class Settings:
    # Service Network & Communication Configuration
    environment: str = os.getenv("ENVIRONMENT", "production")
    port: int = int(os.getenv("PORT", "8001"))
    host: str = os.getenv("HOST", "0.0.0.0")
    rag_internal_secret: str = os.getenv("RAG_INTERNAL_SECRET", "rag-backend-secret-key-2026")

    # Sample files are only used by the explicit CLI demo command.
    base_dir: Path = _PKG_DIR
    sample_docs_dir: Path = _PKG_DIR / "sample_docs"

    # Pinecone
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "rag-hybrid-search")
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")

    # NVIDIA Inference Configuration (Dense Embeddings)
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")
    nvidia_base_url: str = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    nvidia_embedding_model: str = os.getenv("NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b")

    # Groq model configuration (support GROQ_API_KEY2 or GROQ_API_KEY)
    groq_api_key: str = os.getenv("GROQ_API_KEY2") or os.getenv("GROQ_API_KEY", "")
    groq_vlm_model: str = os.getenv("GROQ_VLM_MODEL", "qwen/qwen3.8-27b")

    # Resilience & timeout settings
    request_timeout: float = float(os.getenv("RAG_REQUEST_TIMEOUT", "30.0"))
    max_retries: int = int(os.getenv("RAG_MAX_RETRIES", "3"))

    # Vision-Language Model (VLM) for Image Text & Document Extraction
    vlm_max_tokens: int = int(os.getenv("VLM_MAX_TOKENS", "1024"))

    # Live LLM provider
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model_name: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    # Vector embedding dimension for the configured NVIDIA model
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "1024"))

    # Hybrid Search Settings
    # alpha: 1.0 = 100% dense, 0.0 = 100% sparse (BM25), 0.5 = 50% dense + 50% sparse
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.5"))
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))



settings = Settings()
