"""
FastAPI Main Application
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
import os
import traceback

from app.config import settings
from app.dependencies import init_dependencies
from app.db.session import init_db
from app.core.logging_config import get_logger, api_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    logger.info(f"Starting {settings.app_name} v{settings.version}")
    logger.info("=" * 50)
    
    try:
        # Initialize database
        init_db()
        logger.info("✓ Database initialized")
        
        # Initialize RAG dependencies
        init_dependencies()
        
        # Ensure audio storage directories exist
        audio_path = settings.audio_storage_path
        os.makedirs(f"{audio_path}/tts", exist_ok=True)
        logger.info(f"✓ Audio storage ready at {audio_path}")
        
        logger.info("=" * 50)
        logger.info(f"Server running on http://{settings.host}:{settings.port}")
    except Exception as e:
        logger.error(f"Startup failed: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="Production-ready RAG API with TTS/ASR capabilities",
    lifespan=lifespan
)


# Global exception handler for unhandled exceptions
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle all unhandled exceptions."""
    error_id = id(exc)
    api_logger.error(
        f"Unhandled exception [{error_id}]: {str(exc)}",
        exc_info=True
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred. Please try again later.",
            "error_id": str(error_id),
            "type": type(exc).__name__
        }
    )


# Request validation exception handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors with detailed feedback."""
    api_logger.warning(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request validation failed",
            "errors": exc.errors()
        }
    )


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from app.api.routes import health, question, evaluation

app.include_router(health.router, tags=["Health"])
app.include_router(question.router, tags=["Q&A"])
app.include_router(evaluation.router, tags=["Evaluation"])

# Mount static files for audio
audio_storage = settings.audio_storage_path
if os.path.exists(audio_storage):
    app.mount("/audio", StaticFiles(directory=f"{audio_storage}/tts"), name="audio")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": settings.app_name,
        "version": settings.version,
        "docs": "/docs"
    }

