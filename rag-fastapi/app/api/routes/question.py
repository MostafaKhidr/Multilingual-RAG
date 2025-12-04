"""
Question/Answer Endpoint
"""
import uuid
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from typing import Optional

from app.api.schemas import (
    QuestionRequest, 
    QuestionResponse, 
    DocumentSource,
    PerformanceMetrics,
    QualityMetrics
)
from app.dependencies import get_dependencies
from app.services.rag_manager import get_rag_manager
from app.services.conversation_service import ConversationService
from app.services.audio_service import AudioService, get_audio_service
from app.core.logging_config import api_logger

router = APIRouter()

# Constants for input validation
MAX_QUESTION_LENGTH = 5000
MIN_QUESTION_LENGTH = 1


@router.post("/ask-question", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    background_tasks: BackgroundTasks
):
    """
    Main Q&A endpoint with optional TTS audio generation.
    
    Flow:
    1. Resolve/create conversation session
    2. Fetch conversation history (last 10 messages)
    3. Execute RAG workflow via RAGManager
    4. Store query/response/analytics in database
    5. Schedule TTS in background (non-blocking)
    6. Return response with audio URL
    """
    # Input validation
    if not request.question or len(request.question.strip()) < MIN_QUESTION_LENGTH:
        api_logger.warning("Empty question received")
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    if len(request.question) > MAX_QUESTION_LENGTH:
        api_logger.warning(f"Question too long: {len(request.question)} chars")
        raise HTTPException(
            status_code=400, 
            detail=f"Question too long. Maximum {MAX_QUESTION_LENGTH} characters allowed."
        )
    
    deps = get_dependencies()
    
    if not deps.is_initialized:
        api_logger.error("System not initialized when processing question")
        raise HTTPException(status_code=503, detail="System not initialized. Please try again shortly.")
    
    try:
        # 1. Resolve session
        session_id = request.session_id or str(uuid.uuid4())
        
        # 2. Get conversation service and history
        conversation_service = ConversationService()
        conversation = conversation_service.get_or_create_conversation(
            session_id=session_id,
            user_id=request.user_id
        )
        
        history = conversation_service.get_conversation_history(
            conversation_id=conversation.id,
            max_messages=10
        )
        
        # 3. Execute RAG workflow
        rag_manager = get_rag_manager()
        result = await rag_manager.process_question(
            question=request.question,
            conversation_history=history,
            enable_cache=request.enable_cache,
            enable_expansion=request.enable_query_expansion
        )
        
        api_logger.info(f"RAG workflow completed for session {session_id[:8]}...")
        
    except HTTPException:
        raise
    except Exception as e:
        api_logger.error(f"RAG workflow failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to process your question. Please try again."
        )
    
    try:
        # 4. Store in database
        query_record = conversation_service.store_query(
            conversation_id=conversation.id,
            query_text=request.question,
            preprocessed_query=result.preprocessed_query,
            query_expanded=request.enable_query_expansion,
            expansion_count=len(result.expanded_queries) if result.expanded_queries else 0
        )
        
        response_record = conversation_service.store_response(
            query_id=query_record.id,
            response_text=result.answer,
            confidence_score=result.metrics.get("confidence_score", 0.0),
            quality_score=result.metrics.get("quality_score", 0.0),
            sources_count=len(result.sources),
            documents_retrieved=result.documents_retrieved,
            documents_relevant=result.documents_relevant,
            cache_hit=result.cache_hit,
            cache_level=result.cache_level
        )
        
        # Store analytics
        conversation_service.store_analytics(
            query_id=query_record.id,
            metrics=result.metrics,
            total_latency_ms=result.metrics.get("total_latency_ms", 0)
        )
        
    except Exception as e:
        api_logger.error(f"Database storage failed: {e}", exc_info=True)
        # Continue with response even if storage fails - don't lose the answer
        query_record = type('obj', (object,), {'id': 0})()  # Dummy object
    
    # 5. Schedule TTS in background
    audio_url = None
    audio_duration = None
    
    try:
        if request.enable_tts and result.answer and query_record.id:
            audio_filename = f"{query_record.id}.{request.audio_format}"
            audio_url = f"/audio/{audio_filename}"
            
            audio_service = get_audio_service()
            background_tasks.add_task(
                audio_service.generate_tts_async,
                text=result.answer,
                query_id=query_record.id,
                audio_format=request.audio_format
            )
    except Exception as e:
        api_logger.warning(f"TTS scheduling failed: {e}")
        # Continue without TTS
    
    # 6. Build and return response
    sources = [
        DocumentSource(
            index=s.get("index", i+1),
            content_preview=s.get("content_preview", ""),
            metadata=s.get("metadata"),
            relevance_score=s.get("relevance_score")
        )
        for i, s in enumerate(result.sources)
    ]
    
    performance = PerformanceMetrics(
        total_latency_ms=result.metrics.get("total_latency_ms", 0),
        preprocess_latency_ms=result.metrics.get("preprocess_latency_ms"),
        cache_check_latency_ms=result.metrics.get("cache_check_latency_ms"),
        expansion_latency_ms=result.metrics.get("expansion_latency_ms"),
        retrieval_latency_ms=result.metrics.get("retrieval_latency_ms"),
        rerank_latency_ms=result.metrics.get("rerank_latency_ms"),
        generation_latency_ms=result.metrics.get("generation_latency_ms")
    )
    
    quality = QualityMetrics(
        confidence_score=result.metrics.get("confidence_score"),
        quality_score=result.metrics.get("quality_score"),
        documents_retrieved=result.documents_retrieved,
        documents_relevant=result.documents_relevant
    )
    
    return QuestionResponse(
        answer=result.answer,
        session_id=session_id,
        query_id=query_record.id,
        audio_url=audio_url,
        audio_duration=audio_duration,
        sources=sources,
        sources_count=len(sources),
        performance=performance,
        quality=quality,
        cache_hit=result.cache_hit,
        cache_level=result.cache_level
    )

