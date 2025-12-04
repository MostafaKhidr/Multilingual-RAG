"""
Evaluation Endpoint
"""
from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    EvaluationPeriod,
    ResponseQualityMetrics,
    RetrievalPerformanceMetrics,
    SystemPerformanceMetrics,
    CacheEfficiencyMetrics,
    CostMetrics
)
from app.dependencies import get_dependencies
from app.services.evaluation_service import EvaluationService
from app.core.logging_config import api_logger

router = APIRouter()


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_system(request: EvaluationRequest):
    """
    Get system evaluation metrics.
    
    Aggregates metrics over the specified time period:
    - Quality metrics: confidence, quality scores, validation pass rate
    - Retrieval metrics: documents retrieved/relevant, precision
    - Performance metrics: latency percentiles
    - Cache metrics: hit rates
    - Cost metrics: token usage and estimated costs
    """
    deps = get_dependencies()
    
    if not deps.is_initialized:
        api_logger.error("System not initialized when requesting evaluation")
        raise HTTPException(status_code=503, detail="System not initialized. Please try again shortly.")
    
    try:
        evaluation_service = EvaluationService()
        
        # Build time filter
        time_filter = evaluation_service.build_time_filter(
            period=request.period,
            last_n_queries=request.last_n_queries
        )
        
        # Get query count
        queries_evaluated = evaluation_service.get_query_count(time_filter)
        
        if queries_evaluated == 0:
            return EvaluationResponse(
                period=request.period.value if isinstance(request.period, EvaluationPeriod) else str(request.period),
                queries_evaluated=0
            )
        
        # Build response with requested metrics
        response_data = {
            "period": request.period.value if isinstance(request.period, EvaluationPeriod) else str(request.period),
            "queries_evaluated": queries_evaluated
        }
        
        if request.include_quality:
            quality = evaluation_service.get_quality_metrics(time_filter)
            response_data["quality_metrics"] = ResponseQualityMetrics(**quality) if quality else None
        
        if request.include_retrieval:
            retrieval = evaluation_service.get_retrieval_metrics(time_filter)
            response_data["retrieval_metrics"] = RetrievalPerformanceMetrics(**retrieval) if retrieval else None
        
        if request.include_performance:
            performance = evaluation_service.get_performance_metrics(time_filter)
            response_data["performance_metrics"] = SystemPerformanceMetrics(**performance) if performance else None
        
        # Always include cache and cost metrics
        cache = evaluation_service.get_cache_metrics(time_filter)
        response_data["cache_metrics"] = CacheEfficiencyMetrics(**cache) if cache else None
        
        cost = evaluation_service.get_cost_metrics(time_filter)
        response_data["cost_metrics"] = CostMetrics(**cost) if cost else None
        
        api_logger.info(f"Evaluation completed: {queries_evaluated} queries analyzed")
        return EvaluationResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        api_logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve evaluation metrics. Please try again."
        )

