"""
Evaluation Service
SQL aggregations for system metrics
"""
from typing import Dict, Optional, Any
from datetime import datetime, timedelta

from sqlalchemy import func, and_, text, Float, Integer, select
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.models import Query, Response, Analytics, MetricType
from app.api.schemas import EvaluationPeriod


class EvaluationService:
    """Service for aggregating evaluation metrics."""
    
    def build_time_filter(
        self,
        period: EvaluationPeriod,
        last_n_queries: Optional[int] = None
    ) -> Dict[str, Any]:
        """Build time filter based on period or query count."""
        if last_n_queries:
            return {"last_n": last_n_queries}
        
        now = datetime.utcnow()
        
        period_map = {
            EvaluationPeriod.LAST_HOUR: timedelta(hours=1),
            EvaluationPeriod.LAST_24H: timedelta(hours=24),
            EvaluationPeriod.LAST_7D: timedelta(days=7),
            EvaluationPeriod.LAST_30D: timedelta(days=30),
            EvaluationPeriod.ALL_TIME: None
        }
        
        delta = period_map.get(period)
        if delta:
            return {"since": now - delta}
        return {}
    
    def get_query_count(self, time_filter: Dict[str, Any]) -> int:
        """Get count of queries matching filter."""
        with get_db_session() as session:
            query = session.query(func.count(Query.id))
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            elif "last_n" in time_filter:
                return min(time_filter["last_n"], session.query(func.count(Query.id)).scalar())
            
            return query.scalar() or 0
    
    def get_quality_metrics(self, time_filter: Dict[str, Any]) -> Optional[Dict]:
        """Get aggregated quality metrics."""
        with get_db_session() as session:
            query = session.query(
                func.avg(Response.confidence_score).label("avg_confidence"),
                func.avg(Response.quality_score).label("avg_quality_score"),
                func.avg(
                    func.cast(Response.validation_passed, Float)
                ).label("validation_pass_rate"),
                func.count(Response.id).label("total_queries")
            ).join(Query, Response.query_id == Query.id)
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            elif "last_n" in time_filter:
                # Get the last N query IDs
                subq = select(Query.id).order_by(
                    Query.created_at.desc()
                ).limit(time_filter["last_n"]).scalar_subquery()
                query = query.filter(Query.id.in_(subq))
            
            result = query.first()
            
            if not result or not result.total_queries:
                return None
            
            return {
                "avg_confidence": float(result.avg_confidence or 0),
                "avg_quality_score": float(result.avg_quality_score or 0),
                "validation_pass_rate": float(result.validation_pass_rate or 0),
                "total_queries": int(result.total_queries)
            }
    
    def get_retrieval_metrics(self, time_filter: Dict[str, Any]) -> Optional[Dict]:
        """Get aggregated retrieval metrics."""
        with get_db_session() as session:
            query = session.query(
                func.avg(Response.documents_retrieved).label("avg_documents_retrieved"),
                func.avg(Response.documents_relevant).label("avg_documents_relevant"),
                func.count(Response.id).label("total")
            ).join(Query, Response.query_id == Query.id)
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            elif "last_n" in time_filter:
                subq = select(Query.id).order_by(
                    Query.created_at.desc()
                ).limit(time_filter["last_n"]).scalar_subquery()
                query = query.filter(Query.id.in_(subq))
            
            result = query.first()
            
            if not result or not result.total:
                return None
            
            avg_retrieved = float(result.avg_documents_retrieved or 0)
            avg_relevant = float(result.avg_documents_relevant or 0)
            precision = avg_relevant / avg_retrieved if avg_retrieved > 0 else 0
            
            return {
                "avg_documents_retrieved": avg_retrieved,
                "avg_documents_relevant": avg_relevant,
                "precision": precision,
                "recall": None  # Would need ground truth to calculate
            }
    
    def get_performance_metrics(self, time_filter: Dict[str, Any]) -> Optional[Dict]:
        """Get aggregated performance metrics with percentiles."""
        with get_db_session() as session:
            # Get base query for analytics
            query = session.query(Analytics).filter(
                Analytics.metric_name == "total_latency_ms"
            ).join(Query, Analytics.query_id == Query.id)
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            elif "last_n" in time_filter:
                subq = select(Query.id).order_by(
                    Query.created_at.desc()
                ).limit(time_filter["last_n"]).scalar_subquery()
                query = query.filter(Query.id.in_(subq))
            
            latencies = [a.metric_value for a in query.all()]
            
            if not latencies:
                return None
            
            latencies.sort()
            n = len(latencies)
            
            # Calculate percentiles
            avg_latency = sum(latencies) / n
            p50 = latencies[int(n * 0.5)]
            p95 = latencies[int(n * 0.95)] if n > 20 else latencies[-1]
            p99 = latencies[int(n * 0.99)] if n > 100 else latencies[-1]
            
            # Get component latencies
            component_query = session.query(
                Analytics.metric_name,
                func.avg(Analytics.metric_value).label("avg_value")
            ).filter(
                Analytics.metric_type == MetricType.PERFORMANCE
            ).join(Query, Analytics.query_id == Query.id)
            
            if "since" in time_filter:
                component_query = component_query.filter(Query.created_at >= time_filter["since"])
            
            component_query = component_query.group_by(Analytics.metric_name)
            
            component_latencies = {
                row.metric_name: float(row.avg_value)
                for row in component_query.all()
            }
            
            return {
                "avg_latency_ms": avg_latency,
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
                "p99_latency_ms": p99,
                "component_latencies": component_latencies
            }
    
    def get_cache_metrics(self, time_filter: Dict[str, Any]) -> Optional[Dict]:
        """Get cache efficiency metrics."""
        with get_db_session() as session:
            query = session.query(
                func.avg(func.cast(Response.cache_hit, Float)).label("hit_rate"),
                func.count(Response.id).label("total"),
                func.sum(func.cast(Response.cache_hit, Integer)).label("hits")
            ).join(Query, Response.query_id == Query.id)
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            elif "last_n" in time_filter:
                subq = select(Query.id).order_by(
                    Query.created_at.desc()
                ).limit(time_filter["last_n"]).scalar_subquery()
                query = query.filter(Query.id.in_(subq))
            
            result = query.first()
            
            if not result or not result.total:
                return None
            
            # Get L1 vs L2 breakdown
            l1_hits = session.query(func.count(Response.id)).filter(
                Response.cache_level == "l1"
            ).scalar() or 0
            
            l2_hits = session.query(func.count(Response.id)).filter(
                Response.cache_level == "l2"
            ).scalar() or 0
            
            total_hits = int(result.hits or 0)
            hit_rate = float(result.hit_rate or 0)
            
            # Estimate cache savings (assuming cache hits save ~2000ms)
            cache_savings = total_hits * 2000
            
            return {
                "hit_rate": hit_rate,
                "l1_hit_rate": l1_hits / result.total if result.total > 0 else 0,
                "l2_hit_rate": l2_hits / result.total if result.total > 0 else 0,
                "cache_savings_ms": float(cache_savings)
            }
    
    def get_cost_metrics(self, time_filter: Dict[str, Any]) -> Optional[Dict]:
        """Get cost tracking metrics."""
        with get_db_session() as session:
            # Get token counts from analytics
            query = session.query(
                func.sum(Analytics.metric_value).label("total_tokens")
            ).filter(
                Analytics.metric_name == "tokens_used",
                Analytics.metric_type == MetricType.COST
            ).join(Query, Analytics.query_id == Query.id)
            
            if "since" in time_filter:
                query = query.filter(Query.created_at >= time_filter["since"])
            
            result = query.first()
            total_tokens = int(result.total_tokens or 0) if result else 0
            
            # Count LLM calls (queries that weren't cache hits)
            llm_query = session.query(func.count(Response.id)).filter(
                Response.cache_hit == False
            ).join(Query, Response.query_id == Query.id)
            
            if "since" in time_filter:
                llm_query = llm_query.filter(Query.created_at >= time_filter["since"])
            
            llm_calls = llm_query.scalar() or 0
            
            # Estimate cost (Groq llama-3.1-8b: ~$0.00005 per 1K tokens)
            estimated_cost = (total_tokens / 1000) * 0.00005
            
            return {
                "total_tokens": total_tokens,
                "llm_calls": llm_calls,
                "estimated_cost_usd": estimated_cost
            }
