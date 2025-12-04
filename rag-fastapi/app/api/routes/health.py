"""
Health Check Endpoint
"""
from datetime import datetime
from fastapi import APIRouter, Depends

from app.config import settings
from app.api.schemas import HealthResponse, ComponentHealth
from app.dependencies import get_dependencies

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Check system health status.
    
    Returns health status for all system components:
    - Database: SQLite connection
    - Redis: L2 cache connection
    - FAISS: Vector index status
    - Groq LLM: API status
    """
    deps = get_dependencies()
    components = {}
    overall_status = "healthy"
    
    # Check database
    try:
        from sqlalchemy import text
        from app.db.session import get_db_session
        with get_db_session() as session:
            session.execute(text("SELECT 1"))
        components["database"] = ComponentHealth(status="healthy", message="SQLite connected")
    except Exception as e:
        components["database"] = ComponentHealth(status="unhealthy", message=str(e))
        overall_status = "degraded"
    
    # Check Redis (L2 cache)
    if deps.is_initialized and deps.cache_manager:
        cache_stats = deps.cache_manager.get_stats()
        l2_stats = cache_stats.get("l2", {})
        if l2_stats and l2_stats.get("connected"):
            components["redis"] = ComponentHealth(status="healthy", message="Redis connected")
        else:
            components["redis"] = ComponentHealth(status="degraded", message="Redis disconnected, L2 cache disabled")
    else:
        components["redis"] = ComponentHealth(status="degraded", message="Cache not initialized")
    
    # Check FAISS index
    if deps.is_initialized and deps.vectorstore:
        try:
            doc_count = deps.vectorstore.index.ntotal if hasattr(deps.vectorstore, 'index') else "unknown"
            components["faiss"] = ComponentHealth(status="healthy", message=f"FAISS index loaded ({doc_count} documents)")
        except Exception as e:
            components["faiss"] = ComponentHealth(status="unhealthy", message=str(e))
            overall_status = "degraded"
    else:
        components["faiss"] = ComponentHealth(status="unhealthy", message="FAISS index not loaded")
        overall_status = "unhealthy"
    
    # Check Groq LLM
    if deps.is_initialized and deps.llm_manager:
        try:
            # Simple test - just check the manager is available
            components["groq_llm"] = ComponentHealth(status="healthy", message="Groq LLM ready")
        except Exception as e:
            components["groq_llm"] = ComponentHealth(status="unhealthy", message=str(e))
            overall_status = "degraded"
    else:
        components["groq_llm"] = ComponentHealth(status="unhealthy", message="LLM not initialized")
        overall_status = "unhealthy"
    
    # Check reranker
    if deps.is_initialized and deps.reranker:
        components["reranker"] = ComponentHealth(status="healthy", message="Cohere reranker ready")
    else:
        components["reranker"] = ComponentHealth(status="degraded", message="Reranker not available")
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.utcnow(),
        version=settings.version,
        components=components
    )
