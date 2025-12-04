"""
API Request/Response Schemas
"""
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


# ================== Question Endpoint Schemas ==================

class QuestionRequest(BaseModel):
    """Request schema for POST /ask-question."""
    question: str = Field(..., min_length=3, max_length=1000, description="The question to ask")
    session_id: Optional[str] = Field(None, description="Session ID for conversation tracking. Creates new if omitted")
    user_id: Optional[str] = Field(None, description="Optional user identifier")
    enable_tts: bool = Field(True, description="Enable text-to-speech generation")
    audio_format: str = Field("mp3", description="Audio format for TTS output")
    enable_cache: bool = Field(True, description="Enable response caching")
    enable_query_expansion: bool = Field(True, description="Enable query expansion for better retrieval")


class DocumentSource(BaseModel):
    """Source document information."""
    index: int
    content_preview: str
    metadata: Optional[Dict[str, Any]] = None
    relevance_score: Optional[float] = None


class PerformanceMetrics(BaseModel):
    """Performance timing metrics."""
    total_latency_ms: float
    preprocess_latency_ms: Optional[float] = None
    cache_check_latency_ms: Optional[float] = None
    expansion_latency_ms: Optional[float] = None
    retrieval_latency_ms: Optional[float] = None
    rerank_latency_ms: Optional[float] = None
    generation_latency_ms: Optional[float] = None


class QualityMetrics(BaseModel):
    """Response quality metrics."""
    confidence_score: Optional[float] = None
    quality_score: Optional[float] = None
    documents_retrieved: int = 0
    documents_relevant: int = 0


class QuestionResponse(BaseModel):
    """Response schema for POST /ask-question."""
    answer: str
    session_id: str
    query_id: int
    
    # Audio
    audio_url: Optional[str] = None
    audio_duration: Optional[float] = None
    
    # Sources
    sources: List[DocumentSource] = []
    sources_count: int = 0
    
    # Metrics
    performance: PerformanceMetrics
    quality: QualityMetrics
    cache_hit: bool = False
    cache_level: Optional[str] = None


# ================== Health Endpoint Schemas ==================

class ComponentHealth(BaseModel):
    """Health status of a system component."""
    status: str = Field(..., description="healthy, degraded, or unhealthy")
    message: Optional[str] = None
    latency_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """Response schema for GET /health."""
    status: str = Field(..., description="Overall status: healthy, degraded, or unhealthy")
    timestamp: datetime
    version: str
    components: Dict[str, ComponentHealth]


# ================== Evaluation Endpoint Schemas ==================

class EvaluationPeriod(str, Enum):
    """Time period for evaluation."""
    LAST_HOUR = "last_hour"
    LAST_24H = "last_24h"
    LAST_7D = "last_7d"
    LAST_30D = "last_30d"
    ALL_TIME = "all_time"


class EvaluationRequest(BaseModel):
    """Request schema for POST /evaluate."""
    period: EvaluationPeriod = Field(EvaluationPeriod.LAST_24H, description="Time period for evaluation")
    last_n_queries: Optional[int] = Field(None, ge=1, le=10000, description="Alternative: evaluate last N queries")
    include_quality: bool = Field(True, description="Include quality metrics")
    include_retrieval: bool = Field(True, description="Include retrieval metrics")
    include_performance: bool = Field(True, description="Include performance metrics")


class ResponseQualityMetrics(BaseModel):
    """Aggregated response quality metrics."""
    avg_confidence: float
    avg_quality_score: float
    validation_pass_rate: float
    total_queries: int


class RetrievalPerformanceMetrics(BaseModel):
    """Aggregated retrieval performance metrics."""
    avg_documents_retrieved: float
    avg_documents_relevant: float
    precision: float
    recall: Optional[float] = None


class SystemPerformanceMetrics(BaseModel):
    """Aggregated system performance metrics."""
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    component_latencies: Dict[str, float]


class CacheEfficiencyMetrics(BaseModel):
    """Cache efficiency metrics."""
    hit_rate: float
    l1_hit_rate: float
    l2_hit_rate: float
    cache_savings_ms: float


class CostMetrics(BaseModel):
    """Cost tracking metrics."""
    total_tokens: int
    llm_calls: int
    estimated_cost_usd: float


class EvaluationResponse(BaseModel):
    """Response schema for POST /evaluate."""
    period: str
    queries_evaluated: int
    quality_metrics: Optional[ResponseQualityMetrics] = None
    retrieval_metrics: Optional[RetrievalPerformanceMetrics] = None
    performance_metrics: Optional[SystemPerformanceMetrics] = None
    cache_metrics: Optional[CacheEfficiencyMetrics] = None
    cost_metrics: Optional[CostMetrics] = None


# ================== Error Schemas ==================

class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
