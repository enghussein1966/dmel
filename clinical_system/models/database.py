#!/usr/bin/env python3
"""
Database Manager for Clinical Medical Diagnosis System
Handles PostgreSQL operations with advanced features and security
"""

import asyncpg
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
import logging
from enum import Enum
import json

logger = logging.getLogger(__name__)

class UserRole(str, Enum):
    PATIENT = "patient"
    DOCTOR = "doctor"
    ADMIN = "admin"

class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"

class DatabaseManager:
    def __init__(self):
        self.pool = None
        self.config = {
            "host": "localhost",
            "port": 5432,
            "user": "clinical_user",
            "password": "secure_password",
            "database": "clinical_db",
            "min_size": 5,
            "max_size": 20
        }
    
    async def initialize(self):
        """Initialize database connection pool and create tables"""
        try:
            # Create connection pool
            self.pool = await asyncpg.create_pool(**self.config)
            
            # Create tables
            await self.create_tables()
            
            logger.info("Database initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            return False
    
    async def create_tables(self):
        """Create all necessary tables"""
        async with self.pool.acquire() as conn:
            # Users table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    email VARCHAR(255) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    role user_role NOT NULL DEFAULT 'patient',
                    first_name VARCHAR(100),
                    last_name VARCHAR(100),
                    phone VARCHAR(20),
                    is_active BOOLEAN DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Patients table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS patients (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    user_id UUID REFERENCES users(id),
                    name VARCHAR(255),
                    age INTEGER CHECK (age >= 0 AND age <= 150),
                    gender VARCHAR(10),
                    glucose_level DECIMAL(5,2),
                    blood_pressure_systolic INTEGER,
                    blood_pressure_diastolic INTEGER,
                    bmi DECIMAL(4,2),
                    smoking_status BOOLEAN DEFAULT FALSE,
                    family_history BOOLEAN DEFAULT FALSE,
                    additional_notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Predictions table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    patient_id UUID REFERENCES patients(id),
                    user_id UUID REFERENCES users(id),
                    probability DECIMAL(5,4) NOT NULL,
                    risk_level risk_level NOT NULL,
                    model_version VARCHAR(50) NOT NULL,
                    features JSONB NOT NULL,
                    prediction_metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Model performance table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS model_performance (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    model_version VARCHAR(50) NOT NULL,
                    accuracy DECIMAL(5,4),
                    precision DECIMAL(5,4),
                    recall DECIMAL(5,4),
                    f1_score DECIMAL(5,4),
                    auc_score DECIMAL(5,4),
                    training_data_size INTEGER,
                    training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metrics_metadata JSONB
                )
            """)
            
            # Audit logs table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    user_id UUID REFERENCES users(id),
                    action VARCHAR(100) NOT NULL,
                    resource_type VARCHAR(50),
                    resource_id UUID,
                    details JSONB,
                    ip_address INET,
                    user_agent TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Sessions table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    user_id UUID REFERENCES users(id),
                    token_hash VARCHAR(255) NOT NULL,
                    expires_at TIMESTAMP NOT NULL,
                    is_active BOOLEAN DEFAULT TRUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes for performance
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON predictions(user_id);
                CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
                CREATE INDEX IF NOT EXISTS idx_audit_logs_user_id ON audit_logs(user_id);
                CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON audit_logs(created_at);
                CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
                CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
            """)
            
            # Create custom types
            await conn.execute("""
                DO $$ BEGIN
                    CREATE TYPE user_role AS ENUM ('patient', 'doctor', 'admin');
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            """)
            
            await conn.execute("""
                DO $$ BEGIN
                    CREATE TYPE risk_level AS ENUM ('low', 'moderate', 'high');
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            """)
    
    async def check_connection(self) -> bool:
        """Check database connection"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception as e:
            logger.error(f"Database connection check failed: {e}")
            return False
    
    # User management methods
    async def create_user(self, user_data: Dict) -> str:
        """Create a new user"""
        async with self.pool.acquire() as conn:
            user_id = await conn.fetchval("""
                INSERT INTO users (email, password_hash, role, first_name, last_name, phone)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING id
            """, 
            user_data["email"],
            user_data["password_hash"],
            user_data.get("role", "patient"),
            user_data.get("first_name"),
            user_data.get("last_name"),
            user_data.get("phone")
            )
            return str(user_id)
    
    async def get_user_by_email(self, email: str) -> Optional[Dict]:
        """Get user by email"""
        async with self.pool.acquire() as conn:
            user = await conn.fetchrow("""
                SELECT id, email, password_hash, role, first_name, last_name, is_active
                FROM users WHERE email = $1
            """, email)
            return dict(user) if user else None
    
    async def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Get user by ID"""
        async with self.pool.acquire() as conn:
            user = await conn.fetchrow("""
                SELECT id, email, role, first_name, last_name, is_active
                FROM users WHERE id = $1
            """, user_id)
            return dict(user) if user else None
    
    # Patient management methods
    async def create_patient(self, patient_data: Dict, user_id: str) -> str:
        """Create a new patient record"""
        async with self.pool.acquire() as conn:
            patient_id = await conn.fetchval("""
                INSERT INTO patients (
                    user_id, name, age, gender, glucose_level, 
                    blood_pressure_systolic, blood_pressure_diastolic,
                    bmi, smoking_status, family_history, additional_notes
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                RETURNING id
            """,
            user_id,
            patient_data.get("name"),
            patient_data.get("age"),
            patient_data.get("gender"),
            patient_data.get("glucose_level"),
            patient_data.get("blood_pressure_systolic"),
            patient_data.get("blood_pressure_diastolic"),
            patient_data.get("bmi"),
            patient_data.get("smoking_status", False),
            patient_data.get("family_history", False),
            patient_data.get("additional_notes")
            )
            return str(patient_id)
    
    async def get_patients(self, skip: int = 0, limit: int = 100, user_id: Optional[str] = None) -> List[Dict]:
        """Get patients with pagination and optional filtering"""
        async with self.pool.acquire() as conn:
            if user_id:
                patients = await conn.fetch("""
                    SELECT p.*, u.email, u.first_name, u.last_name
                    FROM patients p
                    JOIN users u ON p.user_id = u.id
                    WHERE p.user_id = $1
                    ORDER BY p.created_at DESC
                    LIMIT $2 OFFSET $3
                """, user_id, limit, skip)
            else:
                patients = await conn.fetch("""
                    SELECT p.*, u.email, u.first_name, u.last_name
                    FROM patients p
                    JOIN users u ON p.user_id = u.id
                    ORDER BY p.created_at DESC
                    LIMIT $1 OFFSET $2
                """, limit, skip)
            
            return [dict(p) for p in patients]
    
    async def get_patient(self, patient_id: str) -> Optional[Dict]:
        """Get specific patient record"""
        async with self.pool.acquire() as conn:
            patient = await conn.fetchrow("""
                SELECT p.*, u.email, u.first_name, u.last_name
                FROM patients p
                JOIN users u ON p.user_id = u.id
                WHERE p.id = $1
            """, patient_id)
            return dict(patient) if patient else None
    
    # Prediction management methods
    async def store_prediction(self, user_id: str, patient_data: Dict, prediction: Dict) -> str:
        """Store prediction result"""
        async with self.pool.acquire() as conn:
            # Create patient record if not exists
            patient_id = await self.create_patient(patient_data, user_id)
            
            # Store prediction
            prediction_id = await conn.fetchval("""
                INSERT INTO predictions (
                    patient_id, user_id, probability, risk_level, 
                    model_version, features, prediction_metadata
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                RETURNING id
            """,
            patient_id,
            user_id,
            prediction["probability"],
            prediction["risk_level"],
            prediction["model_version"],
            json.dumps(patient_data),
            json.dumps(prediction.get("metadata", {}))
            )
            
            return str(prediction_id)
    
    async def get_predictions(self, user_id: str, skip: int = 0, limit: int = 100) -> List[Dict]:
        """Get predictions for a user"""
        async with self.pool.acquire() as conn:
            predictions = await conn.fetch("""
                SELECT p.*, pt.name as patient_name
                FROM predictions p
                JOIN patients pt ON p.patient_id = pt.id
                WHERE p.user_id = $1
                ORDER BY p.created_at DESC
                LIMIT $2 OFFSET $3
            """, user_id, limit, skip)
            
            return [dict(p) for p in predictions]
    
    # Model performance methods
    async def store_model_performance(self, performance_data: Dict) -> str:
        """Store model performance metrics"""
        async with self.pool.acquire() as conn:
            performance_id = await conn.fetchval("""
                INSERT INTO model_performance (
                    model_version, accuracy, precision, recall, f1_score,
                    auc_score, training_data_size, metrics_metadata
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                RETURNING id
            """,
            performance_data["model_version"],
            performance_data.get("accuracy"),
            performance_data.get("precision"),
            performance_data.get("recall"),
            performance_data.get("f1_score"),
            performance_data.get("auc_score"),
            performance_data.get("training_data_size"),
            json.dumps(performance_data.get("metadata", {}))
            )
            
            return str(performance_id)
    
    async def get_latest_model_performance(self) -> Optional[Dict]:
        """Get latest model performance metrics"""
        async with self.pool.acquire() as conn:
            performance = await conn.fetchrow("""
                SELECT * FROM model_performance
                ORDER BY training_date DESC
                LIMIT 1
            """)
            return dict(performance) if performance else None
    
    # Audit logging methods
    async def log_audit_event(self, user_id: str, action: str, resource_type: str = None, 
                             resource_id: str = None, details: Dict = None, 
                             ip_address: str = None, user_agent: str = None):
        """Log audit event"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO audit_logs (
                    user_id, action, resource_type, resource_id, 
                    details, ip_address, user_agent
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            user_id,
            action,
            resource_type,
            resource_id,
            json.dumps(details) if details else None,
            ip_address,
            user_agent
            )
    
    # Session management methods
    async def store_session(self, user_id: str, token_hash: str, expires_at: datetime):
        """Store user session"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO sessions (user_id, token_hash, expires_at)
                VALUES ($1, $2, $3)
            """, user_id, token_hash, expires_at)
    
    async def validate_session(self, token_hash: str) -> Optional[Dict]:
        """Validate session token"""
        async with self.pool.acquire() as conn:
            session = await conn.fetchrow("""
                SELECT s.*, u.id as user_id, u.email, u.role
                FROM sessions s
                JOIN users u ON s.user_id = u.id
                WHERE s.token_hash = $1 AND s.is_active = TRUE AND s.expires_at > NOW()
            """, token_hash)
            return dict(session) if session else None
    
    async def invalidate_session(self, user_id: str):
        """Invalidate user sessions"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                UPDATE sessions SET is_active = FALSE
                WHERE user_id = $1
            """, user_id)
    
    # Analytics methods
    async def get_statistics(self) -> Dict:
        """Get system statistics"""
        async with self.pool.acquire() as conn:
            # Total users
            total_users = await conn.fetchval("SELECT COUNT(*) FROM users")
            
            # Total patients
            total_patients = await conn.fetchval("SELECT COUNT(*) FROM patients")
            
            # Total predictions
            total_predictions = await conn.fetchval("SELECT COUNT(*) FROM predictions")
            
            # Risk level distribution
            risk_distribution = await conn.fetch("""
                SELECT risk_level, COUNT(*) as count
                FROM predictions
                GROUP BY risk_level
            """)
            
            # Recent activity
            recent_predictions = await conn.fetchval("""
                SELECT COUNT(*) FROM predictions
                WHERE created_at > NOW() - INTERVAL '24 hours'
            """)
            
            return {
                "total_users": total_users,
                "total_patients": total_patients,
                "total_predictions": total_predictions,
                "risk_distribution": [dict(r) for r in risk_distribution],
                "recent_predictions_24h": recent_predictions
            }
    
    async def get_risk_distribution(self) -> Dict:
        """Get detailed risk level distribution"""
        async with self.pool.acquire() as conn:
            distribution = await conn.fetch("""
                SELECT 
                    risk_level,
                    COUNT(*) as count,
                    AVG(probability) as avg_probability,
                    MIN(probability) as min_probability,
                    MAX(probability) as max_probability
                FROM predictions
                GROUP BY risk_level
                ORDER BY risk_level
            """)
            
            return [dict(d) for d in distribution]
    
    async def close(self):
        """Close database connections"""
        if self.pool:
            await self.pool.close() 