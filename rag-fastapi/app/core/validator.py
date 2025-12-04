"""
Response Validation & Fallback Handling
Migrated from multilingual_rag.ipynb
"""
import re
from typing import Any, List
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class ValidationResult(BaseModel):
    """Result of response validation."""
    is_valid: bool
    confidence_score: float  # 0.0 - 1.0
    quality_score: float  # 0.0 - 1.0
    issues: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class ResponseValidator:
    """Validate response quality and confidence."""

    def __init__(self, min_confidence: float = 0.6, min_quality: float = 0.5):
        self.min_confidence = min_confidence
        self.min_quality = min_quality

    def validate(
        self,
        response: str,
        source_documents: List[Document],
        query: str
    ) -> ValidationResult:
        """Validate a generated response."""
        issues = []

        # Length validation
        response_length = len(response.strip())
        if response_length < 20:
            issues.append("Response too short")
        elif response_length > 2000:
            issues.append("Response too long")

        # Generic response detection
        generic_phrases = ["i don't know", "i cannot answer", "i'm sorry", "no information"]
        if any(phrase in response.lower() for phrase in generic_phrases):
            issues.append("Generic/apologetic response")

        # Calculate scores
        confidence_score = self._calculate_confidence(response, query, source_documents)
        quality_score = self._calculate_quality(response, source_documents)

        is_valid = (
            len(issues) == 0 or
            (confidence_score >= self.min_confidence and quality_score >= self.min_quality)
        )

        return ValidationResult(
            is_valid=is_valid,
            confidence_score=confidence_score,
            quality_score=quality_score,
            issues=issues
        )

    def _calculate_confidence(
        self,
        response: str,
        query: str,
        source_documents: List[Document]
    ) -> float:
        """Calculate confidence score based on response characteristics."""
        score = 0.5

        # More sources = higher confidence
        if len(source_documents) >= 3:
            score += 0.2
        elif len(source_documents) >= 1:
            score += 0.1

        # Contains specific info (numbers, dates, proper nouns)
        if re.search(r'\d+', response):
            score += 0.1
        if re.search(r'\b[A-Z][a-z]+\b', response):
            score += 0.1

        # Response length (not too short, not too long)
        word_count = len(response.split())
        if 30 <= word_count <= 300:
            score += 0.1

        return min(1.0, max(0.0, score))

    def _calculate_quality(self, response: str, source_documents: List[Document]) -> float:
        """Calculate quality score based on response structure."""
        score = 0.6

        # Complete sentences
        sentences = re.split(r'[.!?]+', response)
        if len([s for s in sentences if s.strip()]) >= 2:
            score += 0.15

        # Not too repetitive
        words = response.lower().split()
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio > 0.6:
                score += 0.15
            elif unique_ratio > 0.4:
                score += 0.1

        return min(1.0, max(0.0, score))


class FallbackHandler:
    """Handle low-confidence responses gracefully."""

    def __init__(self, llm: Any):
        self.llm = llm

    def handle_low_confidence(
        self,
        original_response: str,
        validation: ValidationResult,
        query: str,
        documents: List[Document]
    ) -> str:
        """Handle low-confidence response with appropriate fallback."""
        if validation.confidence_score < 0.3:
            # Very low confidence - return honest "don't know"
            return self._generate_helpful_fallback(query, documents)
        elif validation.confidence_score < 0.6:
            # Medium confidence - add caveats
            return f"Based on available information: {original_response}"
        else:
            return original_response

    def _generate_helpful_fallback(self, query: str, documents: List[Document]) -> str:
        """Generate a helpful fallback when confidence is very low."""
        if not documents:
            return (
                f"I don't have enough information to answer '{query}'. "
                f"Could you try rephrasing or providing more context?"
            )

        # Provide partial information from sources
        snippets = [doc.page_content[:150] for doc in documents[:2]]
        return (
            f"I don't have a definitive answer to '{query}', but here's related information:\n\n"
            + "\n\n".join(f"- {s}..." for s in snippets)
        )
