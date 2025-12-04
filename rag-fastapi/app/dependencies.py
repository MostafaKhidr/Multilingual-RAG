"""
Dependency Injection - Singleton managers for FastAPI
"""
import os
from functools import lru_cache
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_cohere import CohereRerank

from app.config import settings
from app.core.cache import CacheManager, CacheConfig
from app.core.llm_manager import GroqLLMManager, GroqConfig
from app.core.query_processor import QueryPreprocessor, QueryExpander
from app.core.validator import ResponseValidator, FallbackHandler
from app.core.metrics import MetricsCollector
from app.core.workflow import WorkflowComponents, build_rag_workflow
from app.core.logging_config import get_logger

logger = get_logger(__name__)


class SingletonMeta(type):
    """Metaclass for creating singletons."""
    _instances = {}
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class RAGDependencies(metaclass=SingletonMeta):
    """Central dependency container for RAG system."""
    
    def __init__(self):
        self._initialized = False
        self._cache_manager: Optional[CacheManager] = None
        self._llm_manager: Optional[GroqLLMManager] = None
        self._query_preprocessor: Optional[QueryPreprocessor] = None
        self._query_expander: Optional[QueryExpander] = None
        self._response_validator: Optional[ResponseValidator] = None
        self._fallback_handler: Optional[FallbackHandler] = None
        self._metrics_collector: Optional[MetricsCollector] = None
        self._embeddings = None
        self._vectorstore = None
        self._retriever = None
        self._reranker = None
        self._workflow = None
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
    
    def initialize(self):
        """Initialize all dependencies on application startup."""
        if self._initialized:
            return
        
        logger.info("Initializing RAG dependencies...")
        
        # 1. Initialize Cache Manager
        self._init_cache_manager()
        
        # 2. Initialize LLM Manager
        self._init_llm_manager()
        
        # 3. Initialize Query Processors
        self._init_query_processors()
        
        # 4. Initialize Validators
        self._init_validators()
        
        # 5. Initialize Metrics Collector
        self._init_metrics_collector()
        
        # 6. Initialize Embeddings and Vector Store
        self._init_vector_store()
        
        # 7. Initialize Reranker
        self._init_reranker()
        
        # 8. Build Workflow
        self._init_workflow()
        
        self._initialized = True
        logger.info("RAG dependencies initialized successfully")
    
    def _init_cache_manager(self):
        """Initialize multi-tier cache manager."""
        config = CacheConfig(
            l1_enabled=settings.l1_cache_enabled,
            l1_max_size=settings.l1_cache_max_size,
            l1_ttl_seconds=settings.l1_cache_ttl_seconds,
            l2_enabled=settings.l2_cache_enabled,
            l2_host=settings.redis_host,
            l2_port=settings.redis_port,
            l2_ttl_seconds=settings.l2_cache_ttl_seconds
        )
        self._cache_manager = CacheManager(config)
        logger.info("Cache Manager initialized")
    
    def _init_llm_manager(self):
        """Initialize Groq LLM Manager."""
        config = GroqConfig(
            api_key=settings.groq_api_key,
            model_name=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens
        )
        self._llm_manager = GroqLLMManager(config)
        logger.info("LLM Manager initialized")
    
    def _init_query_processors(self):
        """Initialize query preprocessor and expander."""
        self._query_preprocessor = QueryPreprocessor()
        self._query_expander = QueryExpander(llm=self._llm_manager.get_llm())
        logger.info("Query Processors initialized")
    
    def _init_validators(self):
        """Initialize response validator and fallback handler."""
        self._response_validator = ResponseValidator()
        self._fallback_handler = FallbackHandler(llm=self._llm_manager.get_llm())
        logger.info("Validators initialized")
    
    def _init_metrics_collector(self):
        """Initialize metrics collector."""
        self._metrics_collector = MetricsCollector()
        logger.info("Metrics Collector initialized")
    
    def _init_vector_store(self):
        """Initialize embeddings and load FAISS index."""
        # Initialize embeddings
        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        logger.info("Embeddings model loaded")
        
        # Load FAISS index
        faiss_path = settings.faiss_index_path
        if os.path.exists(faiss_path):
            self._vectorstore = FAISS.load_local(
                faiss_path, 
                self._embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"FAISS index loaded from {faiss_path}")
        else:
            logger.warning(f"FAISS index not found at {faiss_path}")
            self._vectorstore = None
        
        # Create retriever
        if self._vectorstore:
            self._retriever = self._vectorstore.as_retriever(
                search_kwargs={"k": settings.top_k}
            )
    
    def _init_reranker(self):
        """Initialize Cohere reranker."""
        if settings.cohere_api_key:
            try:
                self._reranker = CohereRerank(
                    cohere_api_key=settings.cohere_api_key,
                    model="rerank-multilingual-v3.0",
                    top_n=settings.rerank_top_k
                )
                logger.info("Cohere Reranker initialized")
            except Exception as e:
                logger.warning(f"Cohere Reranker initialization failed: {e}")
                self._reranker = None
        else:
            logger.warning("Cohere API key not set, reranking disabled")
            self._reranker = None
    
    def _init_workflow(self):
        """Build the LangGraph workflow."""
        components = WorkflowComponents(
            cache_manager=self._cache_manager,
            llm_manager=self._llm_manager.get_llm(),
            query_preprocessor=self._query_preprocessor,
            query_expander=self._query_expander,
            response_validator=self._response_validator,
            fallback_handler=self._fallback_handler,
            metrics_collector=self._metrics_collector,
            retriever=self._retriever,
            reranker=self._reranker,
            enable_cache=settings.l1_cache_enabled or settings.l2_cache_enabled,
            enable_expansion=settings.query_expansion_enabled,
            top_k=settings.top_k,
            rerank_top_k=settings.rerank_top_k
        )
        
        self._workflow = build_rag_workflow(components)
        self._workflow_components = components
        logger.info("LangGraph Workflow built")
    
    # Property accessors
    @property
    def cache_manager(self) -> CacheManager:
        return self._cache_manager
    
    @property
    def llm_manager(self) -> GroqLLMManager:
        return self._llm_manager
    
    @property
    def query_preprocessor(self) -> QueryPreprocessor:
        return self._query_preprocessor
    
    @property
    def query_expander(self) -> QueryExpander:
        return self._query_expander
    
    @property
    def response_validator(self) -> ResponseValidator:
        return self._response_validator
    
    @property
    def fallback_handler(self) -> FallbackHandler:
        return self._fallback_handler
    
    @property
    def metrics_collector(self) -> MetricsCollector:
        return self._metrics_collector
    
    @property
    def embeddings(self):
        return self._embeddings
    
    @property
    def vectorstore(self):
        return self._vectorstore
    
    @property
    def retriever(self):
        return self._retriever
    
    @property
    def reranker(self):
        return self._reranker
    
    @property
    def workflow(self):
        return self._workflow
    
    @property
    def workflow_components(self) -> WorkflowComponents:
        return self._workflow_components


# Global dependencies instance
_dependencies: Optional[RAGDependencies] = None


def get_dependencies() -> RAGDependencies:
    """Get the global dependencies instance."""
    global _dependencies
    if _dependencies is None:
        _dependencies = RAGDependencies()
    return _dependencies


def init_dependencies():
    """Initialize dependencies (called on app startup)."""
    deps = get_dependencies()
    if not deps.is_initialized:
        deps.initialize()
    return deps


# FastAPI dependency functions
def get_cache_manager() -> CacheManager:
    return get_dependencies().cache_manager


def get_llm_manager() -> GroqLLMManager:
    return get_dependencies().llm_manager


def get_metrics_collector() -> MetricsCollector:
    return get_dependencies().metrics_collector


def get_workflow():
    return get_dependencies().workflow
