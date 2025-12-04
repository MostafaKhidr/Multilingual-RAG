"""
Response Model
"""
from sqlalchemy import Column, String, Integer, Text, Float, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from .base import BaseModel


class Response(BaseModel):
    """Response model for storing generated answers"""
    __tablename__ = "responses"

    query_id = Column(Integer, ForeignKey("queries.id", ondelete="CASCADE"), unique=True, index=True, nullable=False)

    # Response content
    response_text = Column(Text, nullable=False)

    # Quality metrics
    confidence_score = Column(Float, default=0.0, nullable=False)
    quality_score = Column(Float, default=0.0, nullable=False)

    # Retrieval metadata
    sources_count = Column(Integer, default=0, nullable=False)
    documents_retrieved = Column(Integer, default=0, nullable=False)
    documents_relevant = Column(Integer, default=0, nullable=False)
    relevance_score_avg = Column(Float, nullable=True)

    # Cache information
    cache_hit = Column(Boolean, default=False, nullable=False)
    cache_level = Column(String(10), nullable=True)  # "l1", "l2", "miss"

    # Audio
    audio_path = Column(String(500), nullable=True)
    audio_duration = Column(Float, nullable=True)

    # Processing metadata
    fallback_used = Column(Boolean, default=False, nullable=False)
    validation_passed = Column(Boolean, default=True, nullable=False)

    # Relationship
    query = relationship("Query", back_populates="response")
