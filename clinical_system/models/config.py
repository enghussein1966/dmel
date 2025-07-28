#!/usr/bin/env python3
"""
Configuration Settings for Clinical Medical Diagnosis System
Environment-based configuration with security settings
"""

import os
from typing import List, Optional
from pydantic import BaseSettings, validator

class Settings(BaseSettings):
    """Application settings"""
    
    # Application settings
    APP_NAME: str = "Clinical Medical Diagnosis System"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    
    # Security settings
    SECRET_KEY: str = "your-super-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    
    # Database settings
    DATABASE_URL: str = "postgresql://clinical_user:secure_password@localhost:5432/clinical_db"
    DATABASE_POOL_MIN_SIZE: int = 5
    DATABASE_POOL_MAX_SIZE: int = 20
    
    # Redis settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 0
    
    # CORS settings
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080"
    ]
    
    # Rate limiting
    RATE_LIMIT_PER_MINUTE: int = 60
    RATE_LIMIT_PER_HOUR: int = 1000
    
    # Model settings
    MODEL_PATH: str = "models/clinical_model.joblib"
    MODEL_VERSION: str = "2.0.0"
    MODEL_RETRAIN_INTERVAL_DAYS: int = 30
    
    # Logging settings
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Monitoring settings
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    
    # Email settings (for notifications)
    SMTP_HOST: Optional[str] = None
    SMTP_PORT: int = 587
    SMTP_USERNAME: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None
    SMTP_USE_TLS: bool = True
    
    # File upload settings
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_FILE_TYPES: List[str] = ["jpg", "jpeg", "png", "pdf"]
    UPLOAD_DIR: str = "uploads"
    
    # API settings
    API_PREFIX: str = "/api"
    API_V1_STR: str = "/v1"
    
    # Health check settings
    HEALTH_CHECK_INTERVAL: int = 30  # seconds
    
    # Audit logging
    AUDIT_LOG_ENABLED: bool = True
    AUDIT_LOG_RETENTION_DAYS: int = 365
    
    # Medical compliance
    HIPAA_COMPLIANT: bool = True
    GDPR_COMPLIANT: bool = True
    DATA_ENCRYPTION_ENABLED: bool = True
    
    # Performance settings
    MAX_CONCURRENT_REQUESTS: int = 100
    REQUEST_TIMEOUT: int = 30  # seconds
    
    # Backup settings
    BACKUP_ENABLED: bool = True
    BACKUP_INTERVAL_HOURS: int = 24
    BACKUP_RETENTION_DAYS: int = 30
    
    @validator("SECRET_KEY")
    def validate_secret_key(cls, v):
        if len(v) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters long")
        return v
    
    @validator("ALLOWED_ORIGINS")
    def validate_origins(cls, v):
        if not v:
            raise ValueError("At least one origin must be specified")
        return v
    
    @validator("DATABASE_URL")
    def validate_database_url(cls, v):
        if not v.startswith(("postgresql://", "sqlite://")):
            raise ValueError("Invalid database URL format")
        return v
    
    class Config:
        env_file = ".env"
        case_sensitive = True

class DevelopmentSettings(Settings):
    """Development environment settings"""
    DEBUG: bool = True
    LOG_LEVEL: str = "DEBUG"
    
    # Development database
    DATABASE_URL: str = "postgresql://dev_user:dev_password@localhost:5432/clinical_dev"
    
    # Development Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    
    # Development origins
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "http://localhost:5173"  # Vite dev server
    ]

class ProductionSettings(Settings):
    """Production environment settings"""
    DEBUG: bool = False
    LOG_LEVEL: str = "WARNING"
    
    # Production security
    SECRET_KEY: str = os.getenv("SECRET_KEY", "change-this-in-production")
    
    # Production database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://prod_user:prod_password@localhost:5432/clinical_prod")
    
    # Production Redis
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PASSWORD: str = os.getenv("REDIS_PASSWORD", "")
    
    # Production origins
    ALLOWED_ORIGINS: List[str] = [
        "https://your-domain.com",
        "https://www.your-domain.com"
    ]
    
    # Production monitoring
    ENABLE_METRICS: bool = True
    
    # Production compliance
    HIPAA_COMPLIANT: bool = True
    GDPR_COMPLIANT: bool = True
    DATA_ENCRYPTION_ENABLED: bool = True

class TestingSettings(Settings):
    """Testing environment settings"""
    DEBUG: bool = True
    LOG_LEVEL: str = "DEBUG"
    
    # Test database
    DATABASE_URL: str = "postgresql://test_user:test_password@localhost:5432/clinical_test"
    
    # Test Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    
    # Test origins
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://test.localhost:3000"
    ]
    
    # Disable metrics in testing
    ENABLE_METRICS: bool = False

def get_settings() -> Settings:
    """Get settings based on environment"""
    environment = os.getenv("ENVIRONMENT", "development").lower()
    
    if environment == "production":
        return ProductionSettings()
    elif environment == "testing":
        return TestingSettings()
    else:
        return DevelopmentSettings()

# Global settings instance
settings = get_settings() 