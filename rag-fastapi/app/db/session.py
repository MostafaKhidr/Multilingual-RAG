"""
Database Session Management
"""
import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from typing import Generator

from app.config import settings
from app.models import Base
from app.core.logging_config import db_logger


def ensure_database_directory():
    """Ensure the database directory exists."""
    db_url = settings.DATABASE_URL
    
    # Extract path from SQLite URL (sqlite:///./storage/database/rag.db)
    if db_url.startswith("sqlite:///"):
        db_path = db_url.replace("sqlite:///", "")
        
        # Handle relative paths
        if db_path.startswith("./"):
            db_path = db_path[2:]
        
        # Get directory path
        db_dir = os.path.dirname(db_path)
        
        if db_dir and not os.path.exists(db_dir):
            try:
                os.makedirs(db_dir, exist_ok=True)
                db_logger.info(f"Created database directory: {db_dir}")
            except OSError as e:
                db_logger.error(f"Failed to create database directory {db_dir}: {e}")
                raise


# Ensure database directory exists before creating engine
ensure_database_directory()

# Create SQLAlchemy engine
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False},  # Needed for SQLite
    echo=settings.DEBUG
)

# Create SessionLocal class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database tables"""
    try:
        Base.metadata.create_all(bind=engine)
        db_logger.info("Database tables initialized")
    except Exception as e:
        db_logger.error(f"Failed to initialize database: {e}")
        raise


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Database session context manager

    Usage:
        with get_db() as db:
            # Use db session
            pass
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        db.rollback()
        db_logger.error(f"Database session error: {e}")
        raise
    finally:
        db.close()


def get_db_session():
    """
    Get database session with context manager support.
    
    Usage:
        with get_db_session() as session:
            session.query(...)
    """
    return get_db()


