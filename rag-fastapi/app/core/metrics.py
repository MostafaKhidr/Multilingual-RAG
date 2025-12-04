"""
Metrics Collection System
Migrated from multilingual_rag.ipynb
"""
import json
import time
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class QueryMetrics:
    """Comprehensive metrics for a single query."""
    # Identity
    query_id: str
    timestamp: str
    query_text: str

    # Performance (latency tracking)
    total_latency_ms: float = 0.0
    preprocessing_time_ms: float = 0.0
    embedding_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    reranking_time_ms: float = 0.0
    grading_time_ms: float = 0.0
    generation_time_ms: float = 0.0

    # Retrieval quality
    documents_retrieved: int = 0
    documents_relevant: int = 0
    relevance_score_avg: float = 0.0

    # Cache efficiency
    cache_hit: bool = False
    cache_level: str = ""  # "l1", "l2", "miss"

    # Quality metrics
    response_confidence: float = 0.0
    response_quality: float = 0.0
    sources_used: int = 0

    # Cost tracking
    llm_calls: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    # Workflow
    refinement_iterations: int = 0
    query_expanded: bool = False
    expansion_count: int = 0
    fallback_used: bool = False


class MetricsCollector:
    """Track comprehensive performance, quality, and cost metrics."""

    def __init__(self, enable_persistence: bool = True, metrics_file: str = "metrics/rag_metrics.jsonl"):
        self.enable_persistence = enable_persistence
        self.metrics_file = Path(metrics_file)
        self.query_metrics: List[QueryMetrics] = []

        if enable_persistence:
            self.metrics_file.parent.mkdir(parents=True, exist_ok=True)

    def start_query(self, query_text: str) -> str:
        """Start tracking a new query."""
        query_id = f"q_{int(time.time() * 1000)}_{len(self.query_metrics)}"
        metrics = QueryMetrics(
            query_id=query_id,
            timestamp=datetime.now().isoformat(),
            query_text=query_text
        )
        self.query_metrics.append(metrics)
        return query_id

    def update_metric(self, query_id: str, **kwargs):
        """Update metrics for a query."""
        metrics = next((m for m in self.query_metrics if m.query_id == query_id), None)
        if metrics:
            for key, value in kwargs.items():
                if hasattr(metrics, key):
                    setattr(metrics, key, value)

    def end_query(self, query_id: str, total_latency_ms: float):
        """End query tracking and persist metrics."""
        metrics = next((m for m in self.query_metrics if m.query_id == query_id), None)
        if metrics:
            metrics.total_latency_ms = total_latency_ms

            if self.enable_persistence:
                with open(self.metrics_file, 'a') as f:
                    f.write(json.dumps(asdict(metrics)) + '\n')

    def record_query(self, query: str, metrics: Dict[str, Any], success: bool = True):
        """Simple method to record query metrics (convenience API)."""
        query_id = self.start_query(query)
        
        # Map metrics dict to internal format
        self.update_metric(
            query_id,
            cache_hit=metrics.get("cache_hit", False),
            cache_level=metrics.get("cache_level", ""),
            total_latency_ms=metrics.get("total_latency_ms", 0),
            preprocessing_time_ms=metrics.get("preprocess_latency_ms", 0),
            retrieval_time_ms=metrics.get("retrieval_latency_ms", 0),
            reranking_time_ms=metrics.get("rerank_latency_ms", 0),
            generation_time_ms=metrics.get("generation_latency_ms", 0),
            documents_retrieved=metrics.get("documents_retrieved", 0),
            documents_relevant=metrics.get("documents_reranked", 0),
        )
        
        self.end_query(query_id, metrics.get("total_latency_ms", 0))

    def get_summary(self, last_n: Optional[int] = None) -> Dict[str, Any]:
        """Get summary statistics for recent queries."""
        queries = self.query_metrics[-last_n:] if last_n else self.query_metrics

        if not queries:
            return {"message": "No queries recorded"}

        total_queries = len(queries)
        avg_latency = sum(q.total_latency_ms for q in queries) / total_queries
        cache_hits = sum(1 for q in queries if q.cache_hit)

        return {
            "period": {
                "total_queries": total_queries,
                "first_query": queries[0].timestamp,
                "last_query": queries[-1].timestamp
            },
            "performance": {
                "avg_latency_ms": round(avg_latency, 2),
                "p95_latency_ms": self._percentile([q.total_latency_ms for q in queries], 95),
                "avg_preprocessing_ms": round(sum(q.preprocessing_time_ms for q in queries) / total_queries, 2),
                "avg_retrieval_ms": round(sum(q.retrieval_time_ms for q in queries) / total_queries, 2),
                "avg_generation_ms": round(sum(q.generation_time_ms for q in queries) / total_queries, 2)
            },
            "cache": {
                "hit_rate": round(cache_hits / total_queries, 3),
                "total_hits": cache_hits
            },
            "quality": {
                "avg_confidence": round(sum(q.response_confidence for q in queries) / total_queries, 3),
                "avg_quality": round(sum(q.response_quality for q in queries) / total_queries, 3),
                "avg_sources_used": round(sum(q.sources_used for q in queries) / total_queries, 1)
            },
            "cost": {
                "total_tokens": sum(q.total_tokens for q in queries),
                "total_llm_calls": sum(q.llm_calls for q in queries),
                "estimated_cost_usd": round(sum(q.estimated_cost_usd for q in queries), 4)
            },
            "workflow": {
                "avg_refinements": round(sum(q.refinement_iterations for q in queries) / total_queries, 2),
                "queries_expanded": sum(1 for q in queries if q.query_expanded),
                "fallbacks_used": sum(1 for q in queries if q.fallback_used)
            }
        }

    @staticmethod
    def _percentile(values: List[float], p: int) -> float:
        """Calculate percentile of values."""
        if not values:
            return 0.0
        sorted_values = sorted(values)
        index = int(len(sorted_values) * p / 100)
        return round(sorted_values[min(index, len(sorted_values) - 1)], 2)
