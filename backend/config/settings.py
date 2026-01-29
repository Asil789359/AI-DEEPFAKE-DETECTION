"""
Application Settings and Configuration
"""
from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    """Application settings"""
    
    # Application
    APP_NAME: str = "AI Deepfake Detection Platform"
    VERSION: str = "1.0.0"
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # Security
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-this-secret-key-in-production")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24
    API_KEY_HEADER: str = "X-API-Key"
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "https://*.deepfake-detection.com"
    ]
    
    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://deepfake:deepfake@localhost:5432/deepfake_db"
    )
    
    # Redis
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    REDIS_CACHE_TTL: int = 3600
    
    # Storage (MinIO/S3)
    MINIO_ENDPOINT: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_BUCKET_EVIDENCE: str = "evidence"
    MINIO_BUCKET_MODELS: str = "models"
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "False").lower() == "true"
    
    # Model Paths
    MODEL_CACHE_DIR: str = os.getenv("MODEL_CACHE_DIR", "./models")
    FACE_DETECTION_MODEL: str = "face_detection_model.pth"
    AUDIO_DETECTION_MODEL: str = "audio_detection_model.pth"
    VIDEO_DETECTION_MODEL: str = "video_detection_model.pth"
    
    # Detection Settings
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.5
    REAL_TIME_LATENCY_TARGET_MS: int = 500
    BATCH_PROCESSING_CHUNK_SIZE: int = 100
    
    # Feature Extraction
    AUDIO_SAMPLE_RATE: int = 16000
    VIDEO_FPS: int = 30
    FACE_DETECTION_CONFIDENCE: float = 0.7
    
    # Explainability
    HEATMAP_RESOLUTION: int = 224
    EXPLAINABILITY_METHOD: str = "gradcam"  # gradcam, integrated_gradients, shap
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 60
    RATE_LIMIT_PER_HOUR: int = 1000
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "json"
    
    # Monitoring
    SENTRY_DSN: str = os.getenv("SENTRY_DSN", "")
    PROMETHEUS_ENABLED: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
