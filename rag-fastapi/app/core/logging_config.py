"""
Structured Logging Configuration
Centralized logging setup with JSON formatting for production
"""
import logging
import sys
from typing import Any, Dict
from datetime import datetime


class StructuredFormatter(logging.Formatter):
    """Custom formatter that outputs structured log messages."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, 'extra_data'):
            log_data.update(record.extra_data)
        
        # Format as readable string (JSON format can be enabled for production)
        parts = [f"[{log_data['timestamp']}]", f"[{log_data['level']}]", f"[{log_data['logger']}]"]
        parts.append(log_data['message'])
        
        if 'exception' in log_data:
            parts.append(f"\n{log_data['exception']}")
        
        return " ".join(parts)


def get_logger(name: str) -> logging.Logger:
    """
    Get a configured logger instance.
    
    Args:
        name: Name of the logger (usually __name__)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Only add handler if not already configured
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger


def log_with_context(logger: logging.Logger, level: str, message: str, **context: Any):
    """
    Log a message with additional context data.
    
    Args:
        logger: Logger instance
        level: Log level (debug, info, warning, error, critical)
        message: Log message
        **context: Additional context key-value pairs
    """
    extra = {'extra_data': context}
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message, extra=extra)


# Pre-configured loggers for main components
workflow_logger = get_logger("rag.workflow")
cache_logger = get_logger("rag.cache")
llm_logger = get_logger("rag.llm")
api_logger = get_logger("rag.api")
db_logger = get_logger("rag.database")
audio_logger = get_logger("rag.audio")
