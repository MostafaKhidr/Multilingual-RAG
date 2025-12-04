#!/usr/bin/env python3
"""
Application entry point
"""
import uvicorn
from app.config import settings


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True  # Enable auto-reload for development
    )
