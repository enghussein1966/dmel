#!/usr/bin/env python3
"""
Authentication Manager for Clinical Medical Diagnosis System
Handles JWT tokens, role-based access control, and security
"""

import jwt
import bcrypt
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import logging
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import secrets

logger = logging.getLogger(__name__)

class AuthManager:
    def __init__(self):
        self.secret_key = "your-super-secret-key-change-in-production"
        self.algorithm = "HS256"
        self.access_token_expire_minutes = 30
        self.refresh_token_expire_days = 7
        
    def hash_password(self, password: str) -> str:
        """Hash password using bcrypt"""
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
        return hashed.decode('utf-8')
    
    def verify_password(self, password: str, hashed_password: str) -> bool:
        """Verify password against hash"""
        return bcrypt.checkpw(password.encode('utf-8'), hashed_password.encode('utf-8'))
    
    def create_access_token(self, user: Dict) -> str:
        """Create JWT access token"""
        expire = datetime.utcnow() + timedelta(minutes=self.access_token_expire_minutes)
        
        to_encode = {
            "sub": str(user["id"]),
            "email": user["email"],
            "role": user["role"],
            "exp": expire
        }
        
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt
    
    def create_refresh_token(self, user: Dict) -> str:
        """Create JWT refresh token"""
        expire = datetime.utcnow() + timedelta(days=self.refresh_token_expire_days)
        
        to_encode = {
            "sub": str(user["id"]),
            "type": "refresh",
            "exp": expire
        }
        
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt
    
    def decode_token(self, token: str) -> Dict:
        """Decode and verify JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=401,
                detail="Token has expired"
            )
        except jwt.JWTError:
            raise HTTPException(
                status_code=401,
                detail="Invalid token"
            )
    
    async def create_user(self, user_data: Dict) -> str:
        """Create a new user with hashed password"""
        from models.database import DatabaseManager
        
        db = DatabaseManager()
        
        # Hash password
        hashed_password = self.hash_password(user_data["password"])
        
        # Create user data
        user_create_data = {
            "email": user_data["email"],
            "password_hash": hashed_password,
            "role": user_data.get("role", "patient"),
            "first_name": user_data.get("first_name"),
            "last_name": user_data.get("last_name"),
            "phone": user_data.get("phone")
        }
        
        # Store in database
        user_id = await db.create_user(user_create_data)
        return user_id
    
    async def verify_user(self, email: str, password: str) -> Optional[Dict]:
        """Verify user credentials"""
        from models.database import DatabaseManager
        
        db = DatabaseManager()
        
        # Get user from database
        user = await db.get_user_by_email(email)
        
        if not user:
            return None
        
        # Check if user is active
        if not user.get("is_active", True):
            return None
        
        # Verify password
        if not self.verify_password(password, user["password_hash"]):
            return None
        
        return user
    
    async def store_session(self, user_id: str, token: str):
        """Store user session in database"""
        from models.database import DatabaseManager
        
        db = DatabaseManager()
        
        # Hash token for storage
        token_hash = self.hash_token(token)
        
        # Set expiration
        expires_at = datetime.utcnow() + timedelta(minutes=self.access_token_expire_minutes)
        
        # Store session
        await db.store_session(user_id, token_hash, expires_at)
    
    async def invalidate_session(self, user_id: str):
        """Invalidate user sessions"""
        from models.database import DatabaseManager
        
        db = DatabaseManager()
        await db.invalidate_session(user_id)
    
    def hash_token(self, token: str) -> str:
        """Hash token for secure storage"""
        return self.hash_password(token)
    
    def generate_session_id(self) -> str:
        """Generate unique session ID"""
        return secrets.token_urlsafe(32)

# Security dependency
security = HTTPBearer()

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict:
    """Get current authenticated user"""
    auth_manager = AuthManager()
    
    try:
        # Decode token
        payload = auth_manager.decode_token(credentials.credentials)
        
        # Get user from database
        from models.database import DatabaseManager
        db = DatabaseManager()
        
        user = await db.get_user_by_id(payload["sub"])
        if not user:
            raise HTTPException(
                status_code=401,
                detail="User not found"
            )
        
        # Check if user is active
        if not user.get("is_active", True):
            raise HTTPException(
                status_code=401,
                detail="User account is inactive"
            )
        
        return user
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Authentication error: {e}")
        raise HTTPException(
            status_code=401,
            detail="Authentication failed"
        )

def require_role(required_roles: list):
    """Decorator to require specific user roles"""
    def role_checker(current_user: Dict = Depends(get_current_user)):
        if current_user["role"] not in required_roles:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions"
            )
        return current_user
    return role_checker

# Role-based access control
require_admin = require_role(["admin"])
require_doctor = require_role(["doctor", "admin"])
require_patient = require_role(["patient", "doctor", "admin"]) 