"""
Conversation Model
"""
from sqlalchemy import Column, String, Integer, Text
from sqlalchemy.orm import relationship
from .base import BaseModel


class Conversation(BaseModel):
    """Conversation model for tracking multi-turn interactions"""
    __tablename__ = "conversations"

    session_id = Column(String(255), unique=True, nullable=False, index=True)
    user_id = Column(String(255), nullable=True, index=True)
    summary = Column(Text, nullable=True)  # Auto-generated after N turns
    query_count = Column(Integer, default=0, nullable=False)

    # Relationships
    queries = relationship("Query", back_populates="conversation", cascade="all, delete-orphan")
