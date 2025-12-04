"""
LangGraph RAG Workflow
Migrated from multilingual_rag.ipynb - implements a 6-node workflow
"""
import time
import hashlib
from typing import Any, Dict, List, Optional, TypedDict
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END

from app.config import settings
from app.core.logging_config import workflow_logger


class RAGState(TypedDict):
    """State for the RAG workflow."""
    # Input
    query: str
    conversation_history: List[Dict[str, str]]
    
    # Query Processing
    preprocessed_query: str
    expanded_queries: List[str]
    query_metadata: Dict[str, Any]
    
    # Retrieval
    retrieved_documents: List[Document]
    reranked_documents: List[Document]
    
    # Generation
    response: str
    sources: List[Dict[str, Any]]
    
    # Metadata
    cache_hit: bool
    cache_level: Optional[str]
    
    # Metrics
    metrics: Dict[str, Any]
    current_step: str


@dataclass
class WorkflowComponents:
    """Container for all workflow components."""
    cache_manager: Any
    llm_manager: Any
    query_preprocessor: Any
    query_expander: Any
    response_validator: Any
    fallback_handler: Any
    metrics_collector: Any
    retriever: Any
    reranker: Any
    
    # Configuration
    enable_cache: bool = True
    enable_expansion: bool = True
    top_k: int = 10
    rerank_top_k: int = 5


def create_cache_key(query: str, history_hash: str = "") -> str:
    """Create a unique cache key for a query."""
    concat = f"{query.lower().strip()}:{history_hash}"
    return hashlib.md5(concat.encode()).hexdigest()


def node_preprocess_query(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 1: Preprocess and analyze the query."""
    start_time = time.time()
    
    query = state["query"]
    history = state.get("conversation_history", [])
    
    # Preprocess the query
    preprocessed = components.query_preprocessor.preprocess(query)
    
    # Analyze query metadata
    metadata = components.query_preprocessor.analyze(preprocessed)
    
    # Update state
    state["preprocessed_query"] = preprocessed
    state["query_metadata"] = metadata
    state["current_step"] = "preprocess"
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["preprocess_latency_ms"] = elapsed
    
    return state


def node_check_cache(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 2: Check cache for existing response."""
    start_time = time.time()
    
    if not components.enable_cache:
        state["cache_hit"] = False
        state["cache_level"] = "disabled"
        return state
    
    query = state["preprocessed_query"]
    
    # Create cache key
    history_hash = ""
    if state.get("conversation_history"):
        history_str = str(state["conversation_history"][-5:])  # Last 5 messages
        history_hash = hashlib.md5(history_str.encode()).hexdigest()[:8]
    
    cache_key = create_cache_key(query, history_hash)
    
    # Check cache
    cached = components.cache_manager.get(cache_key, category="responses")
    
    if cached:
        state["response"] = cached.get("response", "")
        state["sources"] = cached.get("sources", [])
        state["cache_hit"] = True
        state["cache_level"] = cached.get("cache_level", "unknown")
        # Restore metrics from cache
        state["metrics"]["confidence_score"] = cached.get("confidence_score", 0.8)
        state["metrics"]["quality_score"] = cached.get("quality_score", 0.8)
        state["metrics"]["documents_retrieved"] = cached.get("documents_retrieved", len(cached.get("sources", [])))
        state["metrics"]["documents_reranked"] = cached.get("documents_reranked", len(cached.get("sources", [])))
    else:
        state["cache_hit"] = False
        state["cache_level"] = "miss"
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["cache_check_latency_ms"] = elapsed
    state["current_step"] = "cache_check"
    
    return state


def node_expand_query(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 3: Expand the query for better retrieval."""
    start_time = time.time()
    
    if not components.enable_expansion:
        state["expanded_queries"] = [state["preprocessed_query"]]
        return state
    
    query = state["preprocessed_query"]
    metadata = state.get("query_metadata", {})
    
    # Expand query
    expanded = components.query_expander.expand(query)
    
    state["expanded_queries"] = expanded
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["expansion_latency_ms"] = elapsed
    state["current_step"] = "expand"
    
    return state


def node_retrieve_documents(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 4: Retrieve documents using hybrid search."""
    start_time = time.time()
    
    queries = state.get("expanded_queries", [state["preprocessed_query"]])
    
    all_docs = []
    seen_ids = set()
    
    for q in queries:
        docs = components.retriever.invoke(q)
        for doc in docs:
            doc_id = id(doc) if not hasattr(doc, 'metadata') else doc.metadata.get('id', id(doc))
            if doc_id not in seen_ids:
                all_docs.append(doc)
                seen_ids.add(doc_id)
    
    # Limit to top_k
    state["retrieved_documents"] = all_docs[:components.top_k * 2]
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["retrieval_latency_ms"] = elapsed
    state["metrics"]["documents_retrieved"] = len(state["retrieved_documents"])
    state["current_step"] = "retrieve"
    
    return state


def node_rerank_documents(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 5: Rerank documents using Cohere."""
    start_time = time.time()
    
    docs = state.get("retrieved_documents", [])
    query = state["preprocessed_query"]
    
    if not docs:
        state["reranked_documents"] = []
        return state
    
    if components.reranker:
        try:
            reranked = components.reranker.compress_documents(
                documents=docs,
                query=query
            )
            state["reranked_documents"] = reranked[:components.rerank_top_k]
        except Exception as e:
            workflow_logger.warning(f"Reranking failed: {e}, using original order")
            state["reranked_documents"] = docs[:components.rerank_top_k]
    else:
        state["reranked_documents"] = docs[:components.rerank_top_k]
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["rerank_latency_ms"] = elapsed
    state["metrics"]["documents_reranked"] = len(state["reranked_documents"])
    state["current_step"] = "rerank"
    
    return state


def node_generate_response(state: RAGState, components: WorkflowComponents) -> RAGState:
    """Node 6: Generate response using LLM."""
    start_time = time.time()
    
    query = state["query"]
    docs = state.get("reranked_documents", [])
    history = state.get("conversation_history", [])
    
    # Build context from documents
    context_parts = []
    sources = []
    for i, doc in enumerate(docs):
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        context_parts.append(f"[{i+1}] {content}")
        
        # Extract source info
        if hasattr(doc, 'metadata'):
            sources.append({
                "index": i + 1,
                "content_preview": content[:200],
                "metadata": doc.metadata
            })
        else:
            sources.append({
                "index": i + 1,
                "content_preview": content[:200]
            })
    
    context = "\n\n".join(context_parts)
    
    # Build messages
    messages = []
    
    # System message
    system_prompt = """You are a helpful AI assistant. Answer the user's question based on the provided context.
If the context doesn't contain relevant information, say so clearly.
Always cite your sources using [1], [2], etc. when referencing the context.
Be concise but comprehensive."""
    
    messages.append(SystemMessage(content=system_prompt))
    
    # Add conversation history
    for msg in history[-10:]:  # Last 10 messages
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    
    # Add current query with context
    user_prompt = f"""Context:
{context}

Question: {query}

Please provide a helpful answer based on the context above."""
    
    messages.append(HumanMessage(content=user_prompt))
    
    # Generate response
    try:
        response = components.llm_manager.invoke(messages)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        # Validate response
        validation = components.response_validator.validate(
            response_text,
            docs,
            query
        )
        
        # Store validation scores in metrics
        state["metrics"]["confidence_score"] = validation.confidence_score
        state["metrics"]["quality_score"] = validation.quality_score
        
        if not validation.is_valid:
            # Try fallback
            response_text = components.fallback_handler.handle(
                query=query,
                documents=docs,
                original_response=response_text,
                validation=validation
            )
        
        state["response"] = response_text
        state["sources"] = sources
        
        # Cache the response with metrics
        if components.enable_cache and not state.get("cache_hit", False):
            history_hash = ""
            if history:
                history_str = str(history[-5:])
                history_hash = hashlib.md5(history_str.encode()).hexdigest()[:8]
            
            cache_key = create_cache_key(state["preprocessed_query"], history_hash)
            components.cache_manager.set(
                cache_key,
                {
                    "response": response_text,
                    "sources": sources,
                    "cache_level": "l1",
                    "confidence_score": validation.confidence_score,
                    "quality_score": validation.quality_score,
                    "documents_retrieved": state["metrics"].get("documents_retrieved", len(sources)),
                    "documents_reranked": state["metrics"].get("documents_reranked", len(sources))
                },
                category="responses"
            )
        
    except Exception as e:
        workflow_logger.error(f"Generation error: {e}", exc_info=True)
        state["response"] = f"I encountered an error generating a response. Please try again."
        state["sources"] = []
        state["metrics"]["confidence_score"] = 0.0
        state["metrics"]["quality_score"] = 0.0
    
    # Record metrics
    elapsed = (time.time() - start_time) * 1000
    state["metrics"]["generation_latency_ms"] = elapsed
    state["current_step"] = "generate"
    
    return state


def should_skip_to_response(state: RAGState) -> str:
    """Router: skip to end if cache hit."""
    if state.get("cache_hit", False):
        return "end"
    return "continue"


def build_rag_workflow(components: WorkflowComponents) -> StateGraph:
    """Build the LangGraph workflow."""
    
    # Create workflow graph
    workflow = StateGraph(RAGState)
    
    # Add nodes with bound components
    workflow.add_node("preprocess", lambda s: node_preprocess_query(s, components))
    workflow.add_node("check_cache", lambda s: node_check_cache(s, components))
    workflow.add_node("expand_query", lambda s: node_expand_query(s, components))
    workflow.add_node("retrieve", lambda s: node_retrieve_documents(s, components))
    workflow.add_node("rerank", lambda s: node_rerank_documents(s, components))
    workflow.add_node("generate", lambda s: node_generate_response(s, components))
    
    # Set entry point
    workflow.set_entry_point("preprocess")
    
    # Add edges
    workflow.add_edge("preprocess", "check_cache")
    
    # Conditional edge from cache check
    workflow.add_conditional_edges(
        "check_cache",
        should_skip_to_response,
        {
            "end": END,
            "continue": "expand_query"
        }
    )
    
    workflow.add_edge("expand_query", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()


@dataclass
class RAGResult:
    """Result from RAG workflow execution."""
    answer: str
    sources: List[Dict[str, Any]]
    cache_hit: bool
    cache_level: Optional[str]
    metrics: Dict[str, Any]
    
    # Additional fields
    preprocessed_query: str = ""
    expanded_queries: List[str] = field(default_factory=list)
    documents_retrieved: int = 0
    documents_relevant: int = 0
