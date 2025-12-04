"""
Analytics Model
"""
import enum
from sqlalchemy import Column, String, Integer, Float, ForeignKey, Enum
from sqlalchemy.orm import relationship
from .base import BaseModel


class MetricType(str, enum.Enum):
    """Enum for metric types"""
    PERFORMANCE = "performance"
    QUALITY = "quality"
    COST = "cost"
    CACHE = "cache"
    WORKFLOW = "workflow"


class Analytics(BaseModel):
    """Analytics model for storing detailed metrics"""
    __tablename__ = "analytics"

    query_id = Column(Integer, ForeignKey("queries.id", ondelete="CASCADE"), index=True, nullable=False)

    metric_type = Column(Enum(MetricType), index=True, nullable=False)
    metric_name = Column(String(100), index=True, nullable=False)
    metric_value = Column(Float, nullable=False)
    unit = Column(String(20), nullable=True)  # "ms", "tokens", "usd", etc.

    # Relationship
    query = relationship("Query", back_populates="analytics")
