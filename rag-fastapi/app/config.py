"""
Application Configuration using Pydantic Settings
"""
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings from environment variables"""

    # Application
    APP_NAME: str = "RAG FastAPI System"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    # Database
    DATABASE_URL: str = "sqlite:///./storage/database/rag.db"

    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0

    # API Keys
    OPENAI_API_KEY: str = Field(default="")
    COHERE_API_KEY: str = Field(default="")
    GROQ_API_KEY: str = Field(default="")
    ELEVENLABS_API_KEY: str = Field(default="")

    # LLM Configuration
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    GROQ_FALLBACK_MODEL: str = "llama-3.1-8b-instant"
    GROQ_TEMPERATURE: float = 0.0
    GROQ_MAX_TOKENS: int = 1024
    GROQ_TIMEOUT: int = 30
    GROQ_MAX_RETRIES: int = 2
    GROQ_ENABLE_FALLBACK: bool = True

    # Embeddings
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    EMBEDDING_DIM: int = 768
    NORMALIZE_EMBEDDINGS: bool = True

    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    # Retrieval
    TOP_K: int = 10
    RERANK_TOP_K: int = 5
    DENSE_WEIGHT: float = 0.7
    BM25_WEIGHT: float = 0.3

    # Query Processing
    QUERY_EXPANSION_ENABLED: bool = True
    QUERY_EXPANSION_MAX: int = 2

    # Caching
    L1_CACHE_ENABLED: bool = True
    L1_CACHE_MAX_SIZE: int = 1000
    L1_CACHE_TTL_SECONDS: int = 3600
    L1_EVICTION_POLICY: str = "lru"
    L2_CACHE_ENABLED: bool = True
    L2_CACHE_TTL_SECONDS: int = 86400
    L2_KEY_PREFIX: str = "rag:"

    # Audio
    ELEVENLABS_VOICE_ID: str = "xctasy8XvGp2cVO9HL9k"
    ELEVENLABS_MODEL: str = "eleven_multilingual_v2"
    AUDIO_STORAGE_PATH: str = "storage/audio"

    # Paths
    DATA_PATH: str = "../data/Natural-Questions-Filtered.csv"
    FAISS_INDEX_PATH: str = "../faiss_index"
    METRICS_FILE: str = "logs/rag_metrics.jsonl"

    # Validation
    MIN_CONFIDENCE: float = 0.6
    MIN_QUALITY: float = 0.5

    # Conversation
    MAX_CONVERSATION_HISTORY: int = 10
    SUMMARIZE_THRESHOLD: int = 6

    class Config:
        env_file = "../.env"  # Look in parent directory
        extra = "ignore"  # Ignore extra env vars
        case_sensitive = True

    # Lowercase property aliases for code compatibility
    @property
    def app_name(self) -> str: return self.APP_NAME
    @property
    def version(self) -> str: return self.VERSION
    @property
    def host(self) -> str: return self.HOST
    @property
    def port(self) -> int: return self.PORT
    @property
    def redis_host(self) -> str: return self.REDIS_HOST
    @property
    def redis_port(self) -> int: return self.REDIS_PORT
    @property
    def groq_api_key(self) -> str: return self.GROQ_API_KEY
    @property
    def cohere_api_key(self) -> str: return self.COHERE_API_KEY
    @property
    def elevenlabs_api_key(self) -> str: return self.ELEVENLABS_API_KEY
    @property
    def groq_model(self) -> str: return self.GROQ_MODEL
    @property
    def groq_temperature(self) -> float: return self.GROQ_TEMPERATURE
    @property
    def groq_max_tokens(self) -> int: return self.GROQ_MAX_TOKENS
    @property
    def embedding_model(self) -> str: return self.EMBEDDING_MODEL
    @property
    def top_k(self) -> int: return self.TOP_K
    @property
    def rerank_top_k(self) -> int: return self.RERANK_TOP_K
    @property
    def query_expansion_enabled(self) -> bool: return self.QUERY_EXPANSION_ENABLED
    @property
    def query_expansion_max(self) -> int: return self.QUERY_EXPANSION_MAX
    @property
    def l1_cache_enabled(self) -> bool: return self.L1_CACHE_ENABLED
    @property
    def l1_cache_max_size(self) -> int: return self.L1_CACHE_MAX_SIZE
    @property
    def l1_cache_ttl_seconds(self) -> int: return self.L1_CACHE_TTL_SECONDS
    @property
    def l2_cache_enabled(self) -> bool: return self.L2_CACHE_ENABLED
    @property
    def l2_cache_ttl_seconds(self) -> int: return self.L2_CACHE_TTL_SECONDS
    @property
    def elevenlabs_voice_id(self) -> str: return self.ELEVENLABS_VOICE_ID
    @property
    def audio_storage_path(self) -> str: return self.AUDIO_STORAGE_PATH
    @property
    def faiss_index_path(self) -> str: return self.FAISS_INDEX_PATH


# Global settings instance
settings = Settings()

