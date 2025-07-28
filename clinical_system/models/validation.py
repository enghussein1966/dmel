#!/usr/bin/env python3
"""
Data Validation Models for Clinical Medical Diagnosis System
Pydantic models for API request/response validation
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum

class UserRole(str, Enum):
    PATIENT = "patient"
    DOCTOR = "doctor"
    ADMIN = "admin"

class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"

class UserCreate(BaseModel):
    """User registration model"""
    email: str = Field(..., description="User email address")
    password: str = Field(..., min_length=8, description="User password")
    first_name: Optional[str] = Field(None, max_length=100, description="First name")
    last_name: Optional[str] = Field(None, max_length=100, description="Last name")
    phone: Optional[str] = Field(None, max_length=20, description="Phone number")
    role: UserRole = Field(UserRole.PATIENT, description="User role")
    
    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError('Invalid email format')
        return v.lower()
    
    @validator('password')
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError('Password must be at least 8 characters long')
        return v

class UserLogin(BaseModel):
    """User login model"""
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="User password")

class PatientData(BaseModel):
    """Patient health data model"""
    age: int = Field(..., ge=18, le=100, description="Patient age in years")
    glucose_level: float = Field(..., ge=70, le=400, description="Blood glucose level (mg/dL)")
    blood_pressure_systolic: int = Field(..., ge=90, le=200, description="Systolic blood pressure (mmHg)")
    blood_pressure_diastolic: Optional[int] = Field(None, ge=60, le=120, description="Diastolic blood pressure (mmHg)")
    bmi: float = Field(..., ge=15, le=50, description="Body Mass Index")
    smoking_status: bool = Field(False, description="Smoking status")
    family_history: bool = Field(False, description="Family history of diabetes")
    gender: Optional[str] = Field(None, description="Patient gender")
    name: Optional[str] = Field(None, max_length=255, description="Patient name")
    additional_notes: Optional[str] = Field(None, description="Additional medical notes")
    
    @validator('blood_pressure_diastolic')
    def validate_diastolic(cls, v, values):
        if v is not None and 'blood_pressure_systolic' in values:
            if v >= values['blood_pressure_systolic']:
                raise ValueError('Diastolic pressure must be lower than systolic')
        return v
    
    @validator('age')
    def validate_age(cls, v):
        if v < 18 or v > 100:
            raise ValueError('Age must be between 18 and 100')
        return v
    
    @validator('glucose_level')
    def validate_glucose(cls, v):
        if v < 70 or v > 400:
            raise ValueError('Glucose level must be between 70 and 400 mg/dL')
        return v

class PredictionResponse(BaseModel):
    """Prediction response model"""
    success: bool = Field(..., description="Prediction success status")
    prediction: Dict[str, Any] = Field(..., description="Prediction results")
    model_version: str = Field(..., description="Model version used")
    prediction_time: float = Field(..., description="Prediction duration in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "prediction": {
                    "probability": 0.75,
                    "risk_level": "high",
                    "model_version": "2.0.0",
                    "feature_importance": {
                        "glucose_level": {
                            "coefficient": 0.02,
                            "odds_ratio": 1.02,
                            "value": 180.0,
                            "impact": "Each unit increase multiplies risk by 1.02x"
                        }
                    },
                    "interpretation": {
                        "summary": "Based on the provided data, the patient has a 75.0% probability of diabetes.",
                        "risk_assessment": "This represents a HIGH risk level.",
                        "key_factors": ["High glucose level increases risk"]
                    },
                    "recommendations": [
                        "Immediate medical consultation recommended",
                        "Monitor blood glucose closely",
                        "Consider medication if prescribed"
                    ]
                },
                "model_version": "2.0.0",
                "prediction_time": 0.045
            }
        }

class UserResponse(BaseModel):
    """User response model"""
    id: str = Field(..., description="User ID")
    email: str = Field(..., description="User email")
    role: UserRole = Field(..., description="User role")
    first_name: Optional[str] = Field(None, description="First name")
    last_name: Optional[str] = Field(None, description="Last name")
    is_active: bool = Field(True, description="User active status")
    created_at: datetime = Field(..., description="Account creation date")

class PatientResponse(BaseModel):
    """Patient response model"""
    id: str = Field(..., description="Patient ID")
    user_id: str = Field(..., description="Associated user ID")
    name: Optional[str] = Field(None, description="Patient name")
    age: int = Field(..., description="Patient age")
    gender: Optional[str] = Field(None, description="Patient gender")
    glucose_level: Optional[float] = Field(None, description="Blood glucose level")
    blood_pressure_systolic: Optional[int] = Field(None, description="Systolic blood pressure")
    blood_pressure_diastolic: Optional[int] = Field(None, description="Diastolic blood pressure")
    bmi: Optional[float] = Field(None, description="Body Mass Index")
    smoking_status: bool = Field(False, description="Smoking status")
    family_history: bool = Field(False, description="Family history")
    additional_notes: Optional[str] = Field(None, description="Additional notes")
    created_at: datetime = Field(..., description="Record creation date")

class PredictionHistoryResponse(BaseModel):
    """Prediction history response model"""
    id: str = Field(..., description="Prediction ID")
    patient_id: str = Field(..., description="Patient ID")
    probability: float = Field(..., description="Prediction probability")
    risk_level: RiskLevel = Field(..., description="Risk level classification")
    model_version: str = Field(..., description="Model version used")
    features: Dict[str, Any] = Field(..., description="Input features")
    created_at: datetime = Field(..., description="Prediction timestamp")

class ModelPerformanceResponse(BaseModel):
    """Model performance response model"""
    accuracy: float = Field(..., description="Model accuracy")
    precision: float = Field(..., description="Model precision")
    recall: float = Field(..., description="Model recall")
    f1_score: float = Field(..., description="F1 score")
    auc_score: float = Field(..., description="AUC-ROC score")
    model_version: str = Field(..., description="Model version")
    training_date: datetime = Field(..., description="Last training date")
    training_samples: int = Field(..., description="Number of training samples")

class StatisticsResponse(BaseModel):
    """System statistics response model"""
    total_users: int = Field(..., description="Total number of users")
    total_patients: int = Field(..., description="Total number of patients")
    total_predictions: int = Field(..., description="Total number of predictions")
    risk_distribution: List[Dict[str, Any]] = Field(..., description="Risk level distribution")
    recent_predictions_24h: int = Field(..., description="Predictions in last 24 hours")
    timestamp: datetime = Field(..., description="Statistics timestamp")

class HealthCheckResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="System status")
    timestamp: datetime = Field(..., description="Check timestamp")
    version: str = Field(..., description="System version")
    components: Dict[str, str] = Field(..., description="Component status")

class ErrorResponse(BaseModel):
    """Error response model"""
    success: bool = Field(False, description="Request success status")
    detail: str = Field(..., description="Error details")
    error_code: Optional[str] = Field(None, description="Error code")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")

class PaginationResponse(BaseModel):
    """Pagination response model"""
    items: List[Any] = Field(..., description="List of items")
    total: int = Field(..., description="Total number of items")
    skip: int = Field(..., description="Number of items skipped")
    limit: int = Field(..., description="Number of items per page")
    has_next: bool = Field(..., description="Whether there are more items")
    has_prev: bool = Field(..., description="Whether there are previous items")

class AuditLogResponse(BaseModel):
    """Audit log response model"""
    id: str = Field(..., description="Log entry ID")
    user_id: str = Field(..., description="User ID")
    action: str = Field(..., description="Action performed")
    resource_type: Optional[str] = Field(None, description="Resource type")
    resource_id: Optional[str] = Field(None, description="Resource ID")
    details: Optional[Dict[str, Any]] = Field(None, description="Action details")
    ip_address: Optional[str] = Field(None, description="IP address")
    created_at: datetime = Field(..., description="Log timestamp")

# API Response Models
class APIResponse(BaseModel):
    """Generic API response model"""
    success: bool = Field(..., description="Request success status")
    data: Optional[Dict[str, Any]] = Field(None, description="Response data")
    message: Optional[str] = Field(None, description="Response message")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")

class LoginResponse(BaseModel):
    """Login response model"""
    success: bool = Field(..., description="Login success status")
    access_token: str = Field(..., description="JWT access token")
    token_type: str = Field("bearer", description="Token type")
    user: UserResponse = Field(..., description="User information")

class RegisterResponse(BaseModel):
    """Registration response model"""
    success: bool = Field(..., description="Registration success status")
    message: str = Field(..., description="Success message")
    user_id: str = Field(..., description="Created user ID") 