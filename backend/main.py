"""
AI Deepfake Detection Platform - Main Application Entry Point
"""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes import detection, health, explainability, cases
from api.websocket import ws_router
from config.settings import settings
from storage.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    await init_db()
    yield
    # Shutdown
    pass


app = FastAPI(
    title="AI Deepfake Detection Platform",
    description="Production-grade AI platform for detecting deepfakes in audio, video, and images",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(detection.router, prefix="/api/v1", tags=["Detection"])
app.include_router(explainability.router, prefix="/api/v1", tags=["Explainability"])
app.include_router(cases.router, prefix="/api/v1", tags=["Cases"])
app.include_router(ws_router, prefix="/ws")


@app.get("/")
async def root():
    return {
        "message": "AI Deepfake Detection Platform API",
        "version": "1.0.0",
        "docs": "/docs"
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        workers=1 if settings.DEBUG else 4
    )
