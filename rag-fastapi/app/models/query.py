"""
Query Model
"""
from sqlalchemy import Column, String, Integer, Text, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from .base import BaseModel


class Query(BaseModel):
    """Query model for storing user questions"""
    __tablename__ = "queries"

    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False)

    # Query content
    query_text = Column(Text, nullable=False)
    preprocessed_query = Column(Text, nullable=True)
    rephrased_query = Column(Text, nullable=True)

    # Metadata
    language = Column(String(10), nullable=True)
    domain = Column(String(50), nullable=True)  # history, geography, science, general
    question_type = Column(String(50), nullable=True)  # factoid, person, temporal, etc.

    # Processing flags
    query_expanded = Column(Boolean, default=False, nullable=False)
    expansion_count = Column(Integer, default=0, nullable=False)
    refinement_count = Column(Integer, default=0, nullable=False)

    # Relationships
    conversation = relationship("Conversation", back_populates="queries")
    response = relationship("Response", back_populates="query", uselist=False, cascade="all, delete-orphan")
    analytics = relationship("Analytics", back_populates="query", cascade="all, delete-orphan")
