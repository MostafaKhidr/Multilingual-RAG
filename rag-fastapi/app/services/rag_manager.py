"""
RAG Manager Service
Orchestrates the complete RAG pipeline
"""
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, AIMessage

from app.core.workflow import RAGResult


@dataclass
class ProcessResult:
    """Result from RAG processing."""
    answer: str
    sources: List[Dict[str, Any]]
    cache_hit: bool
    cache_level: Optional[str]
    metrics: Dict[str, Any]
    preprocessed_query: str = ""
    expanded_queries: List[str] = field(default_factory=list)
    documents_retrieved: int = 0
    documents_relevant: int = 0


class RAGManager:
    """Orchestrates the complete RAG pipeline."""
    
    def __init__(self, dependencies):
        """Initialize with dependencies."""
        self.deps = dependencies
        self._workflow = None
    
    @property
    def workflow(self):
        """Get the workflow lazily."""
        if self._workflow is None:
            self._workflow = self.deps.workflow
        return self._workflow
    
    async def process_question(
        self,
        question: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        enable_cache: bool = True,
        enable_expansion: bool = True
    ) -> ProcessResult:
        """
        Process a question through the RAG pipeline.
        
        Args:
            question: The user's question
            conversation_history: Previous conversation messages
            enable_cache: Whether to use caching
            enable_expansion: Whether to expand the query
            
        Returns:
            ProcessResult with answer, sources, and metrics
        """
        start_time = time.time()
        
        # Initialize state
        initial_state = {
            "query": question,
            "conversation_history": conversation_history or [],
            "preprocessed_query": "",
            "expanded_queries": [],
            "query_metadata": {},
            "retrieved_documents": [],
            "reranked_documents": [],
            "response": "",
            "sources": [],
            "cache_hit": False,
            "cache_level": None,
            "metrics": {},
            "current_step": "start"
        }
        
        # Update workflow components with settings
        if hasattr(self.deps, 'workflow_components'):
            self.deps.workflow_components.enable_cache = enable_cache
            self.deps.workflow_components.enable_expansion = enable_expansion
        
        try:
            # Execute workflow
            final_state = self.workflow.invoke(initial_state)
            
            # Calculate total latency
            total_latency = (time.time() - start_time) * 1000
            final_state["metrics"]["total_latency_ms"] = total_latency
            
            # Record metrics
            if self.deps.metrics_collector:
                self.deps.metrics_collector.record_query(
                    query=question,
                    metrics=final_state["metrics"],
                    success=True
                )
            
            # Build result
            result = ProcessResult(
                answer=final_state.get("response", ""),
                sources=final_state.get("sources", []),
                cache_hit=final_state.get("cache_hit", False),
                cache_level=final_state.get("cache_level"),
                metrics=final_state.get("metrics", {}),
                preprocessed_query=final_state.get("preprocessed_query", ""),
                expanded_queries=final_state.get("expanded_queries", []),
                documents_retrieved=final_state["metrics"].get("documents_retrieved", 0),
                documents_relevant=final_state["metrics"].get("documents_reranked", 0)
            )
            
            return result
            
        except Exception as e:
            # Record error
            error_latency = (time.time() - start_time) * 1000
            
            if self.deps.metrics_collector:
                self.deps.metrics_collector.record_query(
                    query=question,
                    metrics={"total_latency_ms": error_latency, "error": str(e)},
                    success=False
                )
            
            # Return error result
            return ProcessResult(
                answer=f"I encountered an error processing your question: {str(e)}",
                sources=[],
                cache_hit=False,
                cache_level=None,
                metrics={
                    "total_latency_ms": error_latency,
                    "error": str(e)
                }
            )
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get health status of all components."""
        status = {
            "workflow": "healthy" if self.workflow else "not_initialized"
        }
        
        # Check cache
        if self.deps.cache_manager:
            cache_stats = self.deps.cache_manager.get_stats()
            status["cache"] = {
                "l1": "healthy" if cache_stats.get("l1") else "disabled",
                "l2": "healthy" if cache_stats.get("l2", {}).get("connected") else "disconnected"
            }
        else:
            status["cache"] = "disabled"
        
        # Check LLM
        if self.deps.llm_manager:
            status["llm"] = "healthy"
        else:
            status["llm"] = "not_initialized"
        
        # Check vector store
        if self.deps.vectorstore:
            status["vectorstore"] = "healthy"
        else:
            status["vectorstore"] = "not_initialized"
        
        # Check reranker
        if self.deps.reranker:
            status["reranker"] = "healthy"
        else:
            status["reranker"] = "disabled"
        
        return status
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of collected metrics."""
        if self.deps.metrics_collector:
            return self.deps.metrics_collector.get_summary()
        return {}


def get_rag_manager():
    """Factory function to create RAG manager with dependencies."""
    from app.dependencies import get_dependencies
    deps = get_dependencies()
    return RAGManager(deps)
