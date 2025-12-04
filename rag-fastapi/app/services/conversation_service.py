"""
Conversation Service
Database persistence for conversations and queries
"""
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass

from sqlalchemy.orm import Session
from app.db.session import get_db_session
from app.models import Conversation, Query, Response, Analytics, MetricType


@dataclass
class ConversationInfo:
    """Simple container for conversation data (avoids detached instance issues)."""
    id: int
    session_id: str
    user_id: Optional[str]
    query_count: int


@dataclass
class QueryInfo:
    """Simple container for query data."""
    id: int
    conversation_id: int


@dataclass
class ResponseInfo:
    """Simple container for response data."""
    id: int
    query_id: int


class ConversationService:
    """Service for managing conversation persistence."""
    
    def get_or_create_conversation(
        self,
        session_id: str,
        user_id: Optional[str] = None
    ) -> ConversationInfo:
        """Get existing conversation or create a new one."""
        with get_db_session() as session:
            # Try to find existing conversation
            conversation = session.query(Conversation).filter(
                Conversation.session_id == session_id
            ).first()
            
            if conversation:
                # Return a simple dataclass object, not the ORM object
                return ConversationInfo(
                    id=conversation.id,
                    session_id=conversation.session_id,
                    user_id=conversation.user_id,
                    query_count=conversation.query_count or 0
                )
            
            # Create new conversation
            conversation = Conversation(
                session_id=session_id,
                user_id=user_id,
                query_count=0
            )
            session.add(conversation)
            session.commit()
            session.refresh(conversation)
            
            return ConversationInfo(
                id=conversation.id,
                session_id=conversation.session_id,
                user_id=conversation.user_id,
                query_count=0
            )
    
    def get_conversation_history(
        self,
        conversation_id: int,
        max_messages: int = 10
    ) -> List[Dict[str, str]]:
        """Get conversation history as list of message dicts."""
        with get_db_session() as session:
            # Get recent queries with responses
            queries = session.query(Query).filter(
                Query.conversation_id == conversation_id
            ).order_by(Query.created_at.desc()).limit(max_messages).all()
            
            history = []
            for query in reversed(queries):  # Oldest first
                history.append({
                    "role": "user",
                    "content": query.query_text
                })
                if query.response:
                    history.append({
                        "role": "assistant",
                        "content": query.response.response_text
                    })
            
            return history
    
    def store_query(
        self,
        conversation_id: int,
        query_text: str,
        preprocessed_query: str = "",
        rephrased_query: str = "",
        language: str = "",
        domain: str = "",
        question_type: str = "",
        query_expanded: bool = False,
        expansion_count: int = 0,
        refinement_count: int = 0
    ) -> QueryInfo:
        """Store a new query in the database."""
        with get_db_session() as session:
            query = Query(
                conversation_id=conversation_id,
                query_text=query_text,
                preprocessed_query=preprocessed_query,
                rephrased_query=rephrased_query,
                language=language,
                domain=domain,
                question_type=question_type,
                query_expanded=query_expanded,
                expansion_count=expansion_count,
                refinement_count=refinement_count
            )
            session.add(query)
            
            # Update conversation query count
            conversation = session.query(Conversation).filter(
                Conversation.id == conversation_id
            ).first()
            if conversation:
                conversation.query_count = (conversation.query_count or 0) + 1
                conversation.updated_at = datetime.utcnow()
            
            session.commit()
            session.refresh(query)
            
            return QueryInfo(id=query.id, conversation_id=query.conversation_id)
    
    def store_response(
        self,
        query_id: int,
        response_text: str,
        confidence_score: float = 0.0,
        quality_score: float = 0.0,
        sources_count: int = 0,
        documents_retrieved: int = 0,
        documents_relevant: int = 0,
        relevance_score_avg: float = None,
        cache_hit: bool = False,
        cache_level: str = None,
        audio_path: str = None,
        audio_duration: float = None,
        fallback_used: bool = False,
        validation_passed: bool = True
    ) -> ResponseInfo:
        """Store a response for a query."""
        with get_db_session() as session:
            response = Response(
                query_id=query_id,
                response_text=response_text,
                confidence_score=confidence_score,
                quality_score=quality_score,
                sources_count=sources_count,
                documents_retrieved=documents_retrieved,
                documents_relevant=documents_relevant,
                relevance_score_avg=relevance_score_avg,
                cache_hit=cache_hit,
                cache_level=cache_level,
                audio_path=audio_path,
                audio_duration=audio_duration,
                fallback_used=fallback_used,
                validation_passed=validation_passed
            )
            session.add(response)
            session.commit()
            session.refresh(response)
            
            return ResponseInfo(id=response.id, query_id=response.query_id)
    
    def store_analytics(
        self,
        query_id: int,
        metrics: Dict[str, float],
        total_latency_ms: float
    ):
        """Store analytics metrics for a query."""
        with get_db_session() as session:
            # Performance metrics
            performance_metrics = [
                ("total_latency_ms", total_latency_ms, "ms"),
                ("preprocess_latency_ms", metrics.get("preprocess_latency_ms", 0), "ms"),
                ("cache_check_latency_ms", metrics.get("cache_check_latency_ms", 0), "ms"),
                ("expansion_latency_ms", metrics.get("expansion_latency_ms", 0), "ms"),
                ("retrieval_latency_ms", metrics.get("retrieval_latency_ms", 0), "ms"),
                ("rerank_latency_ms", metrics.get("rerank_latency_ms", 0), "ms"),
                ("generation_latency_ms", metrics.get("generation_latency_ms", 0), "ms"),
            ]
            
            for name, value, unit in performance_metrics:
                if value:
                    analytics = Analytics(
                        query_id=query_id,
                        metric_type=MetricType.PERFORMANCE,
                        metric_name=name,
                        metric_value=float(value),
                        unit=unit
                    )
                    session.add(analytics)
            
            # Quality metrics
            if "confidence_score" in metrics:
                session.add(Analytics(
                    query_id=query_id,
                    metric_type=MetricType.QUALITY,
                    metric_name="confidence_score",
                    metric_value=float(metrics["confidence_score"]),
                    unit="score"
                ))
            
            if "quality_score" in metrics:
                session.add(Analytics(
                    query_id=query_id,
                    metric_type=MetricType.QUALITY,
                    metric_name="quality_score",
                    metric_value=float(metrics["quality_score"]),
                    unit="score"
                ))
            
            # Cache metrics
            session.add(Analytics(
                query_id=query_id,
                metric_type=MetricType.CACHE,
                metric_name="cache_hit",
                metric_value=1.0 if metrics.get("cache_hit") else 0.0,
                unit="boolean"
            ))
            
            session.commit()
    
    def update_response_audio(
        self,
        query_id: int,
        audio_path: str,
        audio_duration: float
    ):
        """Update response with audio information."""
        with get_db_session() as session:
            response = session.query(Response).filter(
                Response.query_id == query_id
            ).first()
            
            if response:
                response.audio_path = audio_path
                response.audio_duration = audio_duration
                session.commit()
