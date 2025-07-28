#!/usr/bin/env python3
"""
Advanced Clinical Medical Diagnosis System
FastAPI application with Logistic Regression for disease prediction
"""

from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse
import uvicorn
from typing import List, Optional, Dict, Any
import logging
import time
from datetime import datetime, timedelta
import jwt
from passlib.context import CryptContext
import redis
from prometheus_client import Counter, Histogram, generate_latest
import json

# Local imports
from models.database import DatabaseManager
from models.ai_model import ClinicalLogisticRegression
from models.auth import AuthManager, get_current_user
from models.validation import PatientData, PredictionResponse, UserCreate, UserLogin
from models.config import Settings
from utils.monitoring import setup_monitoring
from utils.rate_limiter import RateLimiter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Clinical Medical Diagnosis System",
    description="Advanced AI-powered medical diagnosis using Logistic Regression",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Load settings
settings = Settings()

# Initialize components
db_manager = DatabaseManager()
ai_model = ClinicalLogisticRegression()
auth_manager = AuthManager()
rate_limiter = RateLimiter()

# Security
security = HTTPBearer()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Redis for caching and session management
redis_client = redis.Redis(
    host=settings.REDIS_HOST,
    port=settings.REDIS_PORT,
    password=settings.REDIS_PASSWORD,
    decode_responses=True
)

# Prometheus metrics
PREDICTION_COUNTER = Counter('predictions_total', 'Total predictions made')
PREDICTION_DURATION = Histogram('prediction_duration_seconds', 'Prediction duration')

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check endpoint
@app.get("/health", tags=["System"])
async def health_check():
    """System health check with detailed status"""
    try:
        # Check database connection
        db_status = await db_manager.check_connection()
        
        # Check AI model status
        model_status = ai_model.is_loaded()
        
        # Check Redis connection
        redis_status = redis_client.ping()
        
        return {
            "status": "healthy" if all([db_status, model_status, redis_status]) else "degraded",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "2.0.0",
            "components": {
                "database": "healthy" if db_status else "unhealthy",
                "ai_model": "healthy" if model_status else "unhealthy",
                "redis": "healthy" if redis_status else "unhealthy"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="System unhealthy")

# Authentication endpoints
@app.post("/auth/register", tags=["Authentication"])
async def register_user(user_data: UserCreate):
    """Register a new user"""
    try:
        # Check if user already exists
        existing_user = await db_manager.get_user_by_email(user_data.email)
        if existing_user:
            raise HTTPException(
                status_code=400,
                detail="User with this email already exists"
            )
        
        # Create user
        user_id = await auth_manager.create_user(user_data)
        
        return {
            "success": True,
            "message": "User registered successfully",
            "user_id": user_id
        }
    except Exception as e:
        logger.error(f"Registration failed: {e}")
        raise HTTPException(status_code=500, detail="Registration failed")

@app.post("/auth/login", tags=["Authentication"])
async def login_user(user_data: UserLogin):
    """Login user and return JWT token"""
    try:
        # Verify user credentials
        user = await auth_manager.verify_user(user_data.email, user_data.password)
        if not user:
            raise HTTPException(
                status_code=401,
                detail="Invalid credentials"
            )
        
        # Generate JWT token
        token = auth_manager.create_access_token(user)
        
        # Store session in Redis
        await auth_manager.store_session(user["id"], token)
        
        return {
            "success": True,
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "email": user["email"],
                "role": user["role"]
            }
        }
    except Exception as e:
        logger.error(f"Login failed: {e}")
        raise HTTPException(status_code=500, detail="Login failed")

@app.post("/auth/logout", tags=["Authentication"])
async def logout_user(current_user: Dict = Depends(get_current_user)):
    """Logout user and invalidate session"""
    try:
        await auth_manager.invalidate_session(current_user["id"])
        return {"success": True, "message": "Logged out successfully"}
    except Exception as e:
        logger.error(f"Logout failed: {e}")
        raise HTTPException(status_code=500, detail="Logout failed")

# Prediction endpoint
@app.post("/predict", tags=["AI Prediction"])
async def predict_disease_risk(
    patient_data: PatientData,
    background_tasks: BackgroundTasks,
    current_user: Dict = Depends(get_current_user)
):
    """Predict disease risk using Logistic Regression"""
    
    # Rate limiting
    if not rate_limiter.check_rate_limit(current_user["id"]):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later."
        )
    
    start_time = time.time()
    
    try:
        # Validate patient data
        validated_data = patient_data.dict()
        
        # Make prediction
        prediction_result = await ai_model.predict(validated_data)
        
        # Calculate duration
        duration = time.time() - start_time
        PREDICTION_DURATION.observe(duration)
        PREDICTION_COUNTER.inc()
        
        # Store prediction in background
        background_tasks.add_task(
            store_prediction_result,
            current_user["id"],
            validated_data,
            prediction_result
        )
        
        return PredictionResponse(
            success=True,
            prediction=prediction_result,
            model_version=ai_model.get_version(),
            prediction_time=duration
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

async def store_prediction_result(user_id: str, patient_data: Dict, prediction: Dict):
    """Store prediction result in database"""
    try:
        await db_manager.store_prediction(user_id, patient_data, prediction)
    except Exception as e:
        logger.error(f"Failed to store prediction: {e}")

# Patient management endpoints
@app.get("/patients", tags=["Patient Management"])
async def get_patients(
    skip: int = 0,
    limit: int = 100,
    current_user: Dict = Depends(get_current_user)
):
    """Get patient records with pagination"""
    try:
        # Check user permissions
        if current_user["role"] not in ["doctor", "admin"]:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions"
            )
        
        patients = await db_manager.get_patients(skip, limit)
        return {
            "success": True,
            "patients": patients,
            "total": len(patients),
            "skip": skip,
            "limit": limit
        }
    except Exception as e:
        logger.error(f"Failed to get patients: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve patients")

@app.get("/patients/{patient_id}", tags=["Patient Management"])
async def get_patient(
    patient_id: str,
    current_user: Dict = Depends(get_current_user)
):
    """Get specific patient record"""
    try:
        # Check user permissions
        if current_user["role"] not in ["doctor", "admin"]:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions"
            )
        
        patient = await db_manager.get_patient(patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        
        return {"success": True, "patient": patient}
    except Exception as e:
        logger.error(f"Failed to get patient: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve patient")

# Model management endpoints
@app.get("/model/performance", tags=["AI Model"])
async def get_model_performance():
    """Get model performance metrics"""
    try:
        metrics = ai_model.get_performance_metrics()
        return {
            "success": True,
            "metrics": metrics,
            "model_version": ai_model.get_version(),
            "last_updated": ai_model.get_last_updated()
        }
    except Exception as e:
        logger.error(f"Failed to get model performance: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model performance")

@app.get("/model/coefficients", tags=["AI Model"])
async def get_model_coefficients():
    """Get model coefficients and feature importance"""
    try:
        coefficients = ai_model.get_coefficients()
        return {
            "success": True,
            "coefficients": coefficients,
            "model_version": ai_model.get_version()
        }
    except Exception as e:
        logger.error(f"Failed to get model coefficients: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model coefficients")

@app.post("/model/retrain", tags=["AI Model"])
async def retrain_model(
    background_tasks: BackgroundTasks,
    current_user: Dict = Depends(get_current_user)
):
    """Retrain the model with new data"""
    try:
        # Check admin permissions
        if current_user["role"] != "admin":
            raise HTTPException(
                status_code=403,
                detail="Admin access required"
            )
        
        # Start retraining in background
        background_tasks.add_task(ai_model.retrain)
        
        return {
            "success": True,
            "message": "Model retraining started in background"
        }
    except Exception as e:
        logger.error(f"Failed to start model retraining: {e}")
        raise HTTPException(status_code=500, detail="Failed to start model retraining")

# Analytics endpoints
@app.get("/analytics/statistics", tags=["Analytics"])
async def get_statistics(current_user: Dict = Depends(get_current_user)):
    """Get system statistics and analytics"""
    try:
        # Check user permissions
        if current_user["role"] not in ["doctor", "admin"]:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions"
            )
        
        stats = await db_manager.get_statistics()
        return {
            "success": True,
            "statistics": stats,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get statistics: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve statistics")

@app.get("/analytics/risk-distribution", tags=["Analytics"])
async def get_risk_distribution(current_user: Dict = Depends(get_current_user)):
    """Get risk level distribution analytics"""
    try:
        # Check user permissions
        if current_user["role"] not in ["doctor", "admin"]:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions"
            )
        
        distribution = await db_manager.get_risk_distribution()
        return {
            "success": True,
            "distribution": distribution
        }
    except Exception as e:
        logger.error(f"Failed to get risk distribution: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve risk distribution")

# Monitoring endpoints
@app.get("/metrics", tags=["Monitoring"])
async def get_metrics():
    """Get Prometheus metrics"""
    return generate_latest()

@app.get("/monitoring/status", tags=["Monitoring"])
async def get_system_status():
    """Get detailed system status for monitoring"""
    try:
        status = {
            "database": await db_manager.check_connection(),
            "ai_model": ai_model.is_loaded(),
            "redis": redis_client.ping(),
            "uptime": time.time(),
            "version": "2.0.0"
        }
        return status
    except Exception as e:
        logger.error(f"Failed to get system status: {e}")
        raise HTTPException(status_code=500, detail="Failed to get system status")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"success": False, "detail": "Internal server error"}
    )

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize system components on startup"""
    logger.info("Starting Clinical Medical Diagnosis System...")
    
    # Initialize database
    await db_manager.initialize()
    
    # Load AI model
    await ai_model.load_model()
    
    # Setup monitoring
    setup_monitoring()
    
    logger.info("System startup completed")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Clinical Medical Diagnosis System...")
    
    # Close database connections
    await db_manager.close()
    
    # Close Redis connection
    redis_client.close()
    
    logger.info("System shutdown completed")

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 