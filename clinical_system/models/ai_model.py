#!/usr/bin/env python3
"""
Advanced AI Model for Clinical Medical Diagnosis
Logistic Regression with medical interpretation and model management
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import json
import os
from pathlib import Path

logger = logging.getLogger(__name__)

class ClinicalLogisticRegression:
    def __init__(self, model_path: str = "models/clinical_model.joblib"):
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'age', 'glucose_level', 'blood_pressure_systolic', 
            'blood_pressure_diastolic', 'bmi', 'smoking_status', 
            'family_history'
        ]
        self.model_version = "2.0.0"
        self.is_loaded = False
        self.performance_metrics = {}
        
    async def load_model(self):
        """Load the trained model from disk"""
        try:
            model_dir = Path(self.model_path).parent
            model_dir.mkdir(parents=True, exist_ok=True)
            
            if os.path.exists(self.model_path):
                # Load existing model
                model_data = joblib.load(self.model_path)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.performance_metrics = model_data.get('performance_metrics', {})
                self.is_loaded = True
                logger.info(f"Model loaded successfully from {self.model_path}")
            else:
                # Train new model if none exists
                logger.info("No existing model found. Training new model...")
                await self.train_model()
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Train a new model as fallback
            await self.train_model()
    
    def generate_synthetic_data(self, n_samples: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic clinical data for training"""
        np.random.seed(42)
        
        # Generate realistic medical features
        age = np.random.normal(55, 15, n_samples)
        age = np.clip(age, 18, 100)
        
        glucose_level = np.random.normal(120, 30, n_samples)
        glucose_level = np.clip(glucose_level, 70, 400)
        
        blood_pressure_systolic = np.random.normal(140, 20, n_samples)
        blood_pressure_systolic = np.clip(blood_pressure_systolic, 90, 200)
        
        blood_pressure_diastolic = blood_pressure_systolic * 0.6 + np.random.normal(0, 5, n_samples)
        blood_pressure_diastolic = np.clip(blood_pressure_diastolic, 60, 120)
        
        bmi = np.random.normal(28, 5, n_samples)
        bmi = np.clip(bmi, 15, 50)
        
        smoking_status = np.random.binomial(1, 0.3, n_samples)
        family_history = np.random.binomial(1, 0.4, n_samples)
        
        # Create feature matrix
        X = np.column_stack([
            age, glucose_level, blood_pressure_systolic, 
            blood_pressure_diastolic, bmi, smoking_status, family_history
        ])
        
        # Generate diabetes risk based on medical relationships
        risk_score = (
            0.05 * age + 
            0.02 * glucose_level + 
            0.01 * blood_pressure_systolic +
            0.01 * blood_pressure_diastolic +
            0.08 * bmi + 
            0.5 * smoking_status + 
            0.8 * family_history - 8.5
        )
        
        # Convert to probabilities using sigmoid function
        probabilities = 1 / (1 + np.exp(-risk_score))
        
        # Generate binary outcomes
        y = np.random.binomial(1, probabilities)
        
        return X, y
    
    async def train_model(self):
        """Train the logistic regression model"""
        try:
            logger.info("Starting model training...")
            
            # Generate training data
            X, y = self.generate_synthetic_data(2000)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                solver='liblinear'
            )
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
            
            # Calculate metrics
            self.performance_metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'auc_score': roc_auc_score(y_test, y_pred_proba),
                'training_date': datetime.now().isoformat(),
                'model_version': self.model_version,
                'training_samples': len(X_train),
                'test_samples': len(X_test)
            }
            
            # Save model
            await self.save_model()
            
            self.is_loaded = True
            logger.info(f"Model trained successfully. Accuracy: {self.performance_metrics['accuracy']:.3f}")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            raise
    
    async def save_model(self):
        """Save the trained model to disk"""
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'performance_metrics': self.performance_metrics,
                'model_version': self.model_version,
                'saved_date': datetime.now().isoformat()
            }
            
            joblib.dump(model_data, self.model_path)
            logger.info(f"Model saved to {self.model_path}")
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise
    
    async def predict(self, patient_data: Dict) -> Dict:
        """Make prediction for patient data"""
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        try:
            # Prepare features
            features = []
            for feature in self.feature_names:
                if feature in patient_data:
                    features.append(patient_data[feature])
                else:
                    # Handle missing features
                    if feature == 'blood_pressure_diastolic':
                        # Estimate diastolic from systolic
                        systolic = patient_data.get('blood_pressure_systolic', 120)
                        features.append(systolic * 0.6)
                    else:
                        features.append(0)  # Default value
            
            # Convert to numpy array
            X = np.array(features).reshape(1, -1)
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make prediction
            probability = self.model.predict_proba(X_scaled)[0, 1]
            
            # Determine risk level
            risk_level = self.classify_risk(probability)
            
            # Get feature importance
            feature_importance = self.get_feature_importance(patient_data)
            
            # Medical interpretation
            interpretation = self.get_medical_interpretation(probability, risk_level, feature_importance)
            
            return {
                'probability': float(probability),
                'risk_level': risk_level,
                'model_version': self.model_version,
                'feature_importance': feature_importance,
                'interpretation': interpretation,
                'recommendations': self.get_recommendations(risk_level),
                'prediction_metadata': {
                    'prediction_time': datetime.now().isoformat(),
                    'features_used': self.feature_names,
                    'confidence_score': self.calculate_confidence(probability)
                }
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def classify_risk(self, probability: float) -> str:
        """Classify risk level based on probability"""
        if probability >= 0.7:
            return "high"
        elif probability >= 0.4:
            return "moderate"
        else:
            return "low"
    
    def get_feature_importance(self, patient_data: Dict) -> Dict:
        """Calculate feature importance for the prediction"""
        if not self.is_loaded:
            return {}
        
        # Get model coefficients
        coefficients = self.model.coef_[0]
        
        # Calculate feature importance
        importance = {}
        for i, feature in enumerate(self.feature_names):
            if feature in patient_data:
                value = patient_data[feature]
                coefficient = coefficients[i]
                odds_ratio = np.exp(coefficient)
                
                importance[feature] = {
                    'coefficient': float(coefficient),
                    'odds_ratio': float(odds_ratio),
                    'value': value,
                    'impact': f"Each unit increase multiplies risk by {odds_ratio:.2f}x"
                }
        
        return importance
    
    def get_medical_interpretation(self, probability: float, risk_level: str, 
                                 feature_importance: Dict) -> Dict:
        """Provide medical interpretation of the prediction"""
        interpretation = {
            'summary': f"Based on the provided data, the patient has a {probability:.1%} probability of diabetes.",
            'risk_assessment': f"This represents a {risk_level.upper()} risk level.",
            'key_factors': []
        }
        
        # Identify key contributing factors
        for feature, data in feature_importance.items():
            if abs(data['coefficient']) > 0.1:  # Significant factor
                if data['coefficient'] > 0:
                    interpretation['key_factors'].append(
                        f"High {feature.replace('_', ' ')} increases risk"
                    )
                else:
                    interpretation['key_factors'].append(
                        f"Low {feature.replace('_', ' ')} decreases risk"
                    )
        
        return interpretation
    
    def get_recommendations(self, risk_level: str) -> List[str]:
        """Get medical recommendations based on risk level"""
        recommendations = {
            'low': [
                "Continue regular health monitoring",
                "Maintain healthy lifestyle habits",
                "Annual check-ups recommended",
                "Monitor blood glucose if family history exists"
            ],
            'moderate': [
                "Regular monitoring advised",
                "Consider lifestyle modifications",
                "Follow-up in 3-6 months",
                "Consult healthcare provider for preventive measures"
            ],
            'high': [
                "Immediate medical consultation recommended",
                "Monitor blood glucose closely",
                "Consider medication if prescribed",
                "Lifestyle modifications essential",
                "Regular follow-up appointments needed"
            ]
        }
        
        return recommendations.get(risk_level, [])
    
    def calculate_confidence(self, probability: float) -> float:
        """Calculate confidence score for the prediction"""
        # Higher confidence for extreme probabilities
        if probability < 0.1 or probability > 0.9:
            return 0.95
        elif probability < 0.2 or probability > 0.8:
            return 0.85
        else:
            return 0.75
    
    def get_performance_metrics(self) -> Dict:
        """Get model performance metrics"""
        return self.performance_metrics
    
    def get_coefficients(self) -> Dict:
        """Get model coefficients and feature importance"""
        if not self.is_loaded:
            return {}
        
        coefficients = self.model.coef_[0]
        intercept = self.model.intercept_[0]
        
        result = {
            'intercept': {
                'coefficient': float(intercept),
                'odds_ratio': float(np.exp(intercept)),
                'interpretation': 'Base risk level'
            },
            'features': {}
        }
        
        for i, feature in enumerate(self.feature_names):
            coef = coefficients[i]
            odds_ratio = np.exp(coef)
            
            result['features'][feature] = {
                'coefficient': float(coef),
                'odds_ratio': float(odds_ratio),
                'interpretation': f"Each unit increase multiplies risk by {odds_ratio:.2f}x"
            }
        
        return result
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version
    
    def get_last_updated(self) -> str:
        """Get last model update timestamp"""
        return self.performance_metrics.get('training_date', 'Unknown')
    
    async def retrain(self):
        """Retrain the model with new data"""
        try:
            logger.info("Starting model retraining...")
            await self.train_model()
            logger.info("Model retraining completed successfully")
        except Exception as e:
            logger.error(f"Model retraining failed: {e}")
            raise
    
    def validate_input(self, patient_data: Dict) -> bool:
        """Validate patient input data"""
        required_fields = ['age', 'glucose_level', 'blood_pressure_systolic', 'bmi']
        
        for field in required_fields:
            if field not in patient_data:
                return False
        
        # Validate ranges
        if not (18 <= patient_data['age'] <= 100):
            return False
        
        if not (70 <= patient_data['glucose_level'] <= 400):
            return False
        
        if not (90 <= patient_data['blood_pressure_systolic'] <= 200):
            return False
        
        if not (15 <= patient_data['bmi'] <= 50):
            return False
        
        return True 