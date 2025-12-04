"""
Query Processing Classes
Migrated from multilingual_rag.ipynb
"""
from typing import Any, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from app.core.logging_config import workflow_logger


class QueryPreprocessor:
    """Preprocess and normalize queries for consistent caching and retrieval."""

    def __init__(self, lowercase: bool = True, multilingual: bool = True):
        self.lowercase = lowercase
        self.multilingual = multilingual

    def preprocess(self, query: str) -> str:
        """Preprocess a query for retrieval."""
        # Normalize whitespace
        processed = ' '.join(query.split())
        if self.lowercase:
            processed = processed.lower()
        return processed.strip()

    def normalize_for_cache(self, query: str) -> str:
        """Normalize query for cache key (always lowercase, no extra spaces)."""
        return ' '.join(query.lower().split())

    def analyze(self, query: str) -> dict:
        """Analyze query and extract metadata."""
        query_lower = query.lower()
        
        # Detect language (simple heuristic)
        arabic_chars = sum(1 for c in query if '\u0600' <= c <= '\u06FF')
        language = "ar" if arabic_chars > len(query) * 0.3 else "en"
        
        # Detect question type
        question_words = {
            "what": "factual", "who": "person", "when": "temporal",
            "where": "location", "why": "explanation", "how": "process",
            "which": "selection", "is": "boolean", "are": "boolean",
            "can": "ability", "do": "boolean", "does": "boolean"
        }
        
        question_type = "general"
        for word, qtype in question_words.items():
            if query_lower.startswith(word):
                question_type = qtype
                break
        
        return {
            "language": language,
            "question_type": question_type,
            "word_count": len(query.split()),
            "char_count": len(query)
        }


class QueryExpander:
    """Generate semantic variations of queries using LLM for better retrieval."""

    def __init__(self, llm: Any, max_expansions: int = 2, cache: Optional[Any] = None):
        self.llm = llm
        self.max_expansions = max_expansions
        self.cache = cache

        self.expansion_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="Generate {max_expansions} semantic variations of the question. "
                                "Use synonyms and alternative phrasings while keeping the core intent identical. "
                                "Output one variation per line, starting with '-'."),
            HumanMessage(content="Question: {question}\n\nVariations:")
        ])

    def expand(self, query: str) -> List[str]:
        """Expand query into semantic variations."""
        # Check cache first
        if self.cache:
            cache_key = f"expansion:{query}"
            cached = self.cache.get(cache_key, category="expansions")
            if cached:
                return cached

        # Generate via LLM
        try:
            response = self.llm.invoke(
                self.expansion_prompt.format_messages(
                    question=query,
                    max_expansions=self.max_expansions
                )
            )

            # Parse response (one per line)
            expansions = [
                line.strip('- ').strip()
                for line in response.content.split('\n')
                if line.strip() and line.strip().startswith('-')
            ]
            all_queries = [query] + expansions[:self.max_expansions]

            # Cache result
            if self.cache:
                self.cache.set(cache_key, all_queries, category="expansions")

            return all_queries
        except Exception as e:
            workflow_logger.warning(f"Query expansion failed: {e}")
            return [query]


class ConversationContextManager:
    """Manage multi-turn conversation context with intelligent summarization."""

    def __init__(self, llm: Any, max_history: int = 10, summarize_threshold: int = 6):
        self.llm = llm
        self.max_history = max_history
        self.summarize_threshold = summarize_threshold

    def build_context(self, messages: List[BaseMessage], current_question: str) -> str:
        """Build context-aware question from conversation history."""
        if len(messages) <= 1:
            return current_question

        history = messages[:-1] if messages else []

        # Summarize if too long
        if len(history) > self.summarize_threshold:
            summary = self._summarize_history(history)
            return f"Context: {summary}\n\nQuestion: {current_question}"

        # Format recent exchanges
        formatted = []
        for msg in history[-self.max_history:]:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            content_preview = msg.content[:200] if len(msg.content) > 200 else msg.content
            formatted.append(f"{role}: {content_preview}")

        return "Conversation:\n" + "\n".join(formatted) + f"\n\nQuestion: {current_question}"

    def _summarize_history(self, messages: List[BaseMessage]) -> str:
        """Summarize lengthy conversation history."""
        try:
            conversation_text = "\n".join([
                f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                for m in messages
            ])

            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="Summarize this conversation in 2-3 sentences, focusing on the main topic and key points."),
                HumanMessage(content=conversation_text)
            ])

            response = self.llm.invoke(prompt.format_messages())
            return response.content.strip()
        except Exception as e:
            workflow_logger.warning(f"Conversation summarization failed: {e}")
            # Fallback: take last few messages
            return " ".join([m.content[:100] for m in messages[-3:]])
