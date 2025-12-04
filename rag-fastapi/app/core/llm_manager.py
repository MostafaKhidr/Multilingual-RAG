"""
Groq LLM Manager with Fallback Support
Migrated from multilingual_rag.ipynb
"""
from typing import Any, Dict, Optional
from pydantic import BaseModel
from langchain_groq import ChatGroq

from app.core.logging_config import llm_logger


class GroqConfig(BaseModel):
    """Configuration for Groq LLM."""
    api_key: str
    model_name: str = "llama-3.1-8b-instant"
    temperature: float = 0.0
    max_tokens: Optional[int] = 1024
    timeout: int = 30
    max_retries: int = 2
    fallback_model: str = "llama-3.1-8b-instant"
    enable_fallback: bool = True


class GroqLLMManager:
    """Centralized Groq LLM management with fallbacks and error handling."""

    def __init__(self, config: GroqConfig):
        self.config = config

        # Primary LLM
        self.llm = ChatGroq(
            groq_api_key=config.api_key,
            model_name=config.model_name,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            max_retries=config.max_retries
        )

        # Fallback LLM (smaller/faster)
        if config.enable_fallback:
            self.fallback_llm = ChatGroq(
                groq_api_key=config.api_key,
                model_name=config.fallback_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                timeout=config.timeout // 2,
                max_retries=1
            )
        else:
            self.fallback_llm = None

        self.metrics = {
            "primary_calls": 0,
            "primary_failures": 0,
            "fallback_calls": 0,
            "total_tokens": 0
        }

    def invoke(self, prompt: Any, use_fallback: bool = False) -> Any:
        """Invoke Groq LLM with automatic fallback on failure."""
        llm_to_use = self.fallback_llm if use_fallback else self.llm
        metric_prefix = "fallback" if use_fallback else "primary"

        try:
            self.metrics[f"{metric_prefix}_calls"] += 1
            response = llm_to_use.invoke(prompt)

            # Track tokens
            if hasattr(response, "response_metadata"):
                usage = response.response_metadata.get("usage", {})
                self.metrics["total_tokens"] += usage.get("total_tokens", 0)

            return response
        except Exception as e:
            self.metrics[f"{metric_prefix}_failures"] += 1

            # Try fallback if primary failed
            if not use_fallback and self.fallback_llm:
                llm_logger.warning(f"Primary model failed, trying fallback: {e}")
                return self.invoke(prompt, use_fallback=True)

            raise Exception(f"Groq LLM failed: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get LLM usage statistics."""
        total_calls = self.metrics["primary_calls"] + self.metrics["fallback_calls"]
        return {
            **self.metrics,
            "total_calls": total_calls,
            "fallback_rate": self.metrics["fallback_calls"] / total_calls if total_calls > 0 else 0
        }

    def get_llm(self):
        """Get the primary LLM instance."""
        return self.llm

