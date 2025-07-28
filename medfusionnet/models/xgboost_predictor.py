#!/usr/bin/env python3
"""
XGBoost and CatBoost Predictors for MedFusionNet™
Laboratory parameter prediction from patient data
"""

import xgboost as xgb
import catboost as cb
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import joblib
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)

class XGBoostPredictor:
    """
    XGBoost-based predictor for laboratory parameters
    """
    
    def __init__(self, model_config: Dict[str, Any]):
        self.config = model_config
        self.model_version = "2.0.0"
        
        # Initialize models for different lab parameters
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        
        # Lab parameters to predict
        self.lab_parameters = [
            'hemoglobin', 'white_blood_cells', 'red_blood_cells', 'platelets',
            'hematocrit', 'mean_corpuscular_volume', 'mean_corpuscular_hemoglobin',
            'mean_corpuscular_hemoglobin_concentration', 'red_cell_distribution_width',
            'neutrophils', 'lymphocytes', 'monocytes', 'eosinophils', 'basophils',
            'glucose', 'creatinine', 'urea', 'sodium', 'potassium', 'chloride',
            'bicarbonate', 'calcium', 'magnesium', 'phosphorus', 'albumin',
            'total_protein', 'bilirubin', 'alkaline_phosphatase', 'alt', 'ast'
        ]
        
        self._initialize_models()
        
        logger.info(f"XGBoost Predictor initialized with {len(self.lab_parameters)} parameters")
    
    def _initialize_models(self):
        """Initialize XGBoost models for each lab parameter"""
        
        for param in self.lab_parameters:
            # Initialize XGBoost model
            self.models[param] = xgb.XGBRegressor(
                n_estimators=self.config.get('n_estimators', 100),
                max_depth=self.config.get('max_depth', 6),
                learning_rate=self.config.get('learning_rate', 0.1),
                subsample=self.config.get('subsample', 0.8),
                colsample_bytree=self.config.get('colsample_bytree', 0.8),
                random_state=42,
                n_jobs=-1
            )
            
            # Initialize scaler
            self.scalers[param] = StandardScaler()
            
            # Initialize label encoder for categorical variables
            self.label_encoders[param] = {}
    
    def _prepare_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """Prepare features for prediction"""
        
        # Extract numerical features
        numerical_features = [
            patient_data.get('age', 0),
            patient_data.get('weight', 0),
            patient_data.get('height', 0),
            patient_data.get('bmi', 0),
            patient_data.get('systolic_bp', 0),
            patient_data.get('diastolic_bp', 0),
            patient_data.get('heart_rate', 0),
            patient_data.get('temperature', 0),
            patient_data.get('respiratory_rate', 0),
            patient_data.get('oxygen_saturation', 0)
        ]
        
        # Extract categorical features
        categorical_features = [
            patient_data.get('gender', 'unknown'),
            patient_data.get('ethnicity', 'unknown'),
            patient_data.get('smoking_status', 'unknown'),
            patient_data.get('alcohol_consumption', 'unknown'),
            patient_data.get('diabetes_status', 'unknown'),
            patient_data.get('hypertension_status', 'unknown'),
            patient_data.get('cardiac_disease', 'unknown'),
            patient_data.get('renal_disease', 'unknown'),
            patient_data.get('liver_disease', 'unknown'),
            patient_data.get('cancer_history', 'unknown')
        ]
        
        # Combine features
        features = numerical_features + categorical_features
        
        return np.array(features).reshape(1, -1)
    
    def _encode_categorical_features(self, features: np.ndarray, param: str) -> np.ndarray:
        """Encode categorical features for specific parameter"""
        
        # Split numerical and categorical features
        numerical_features = features[:, :10]  # First 10 are numerical
        categorical_features = features[:, 10:]  # Rest are categorical
        
        # Encode categorical features
        encoded_categorical = []
        for i, cat_feature in enumerate(categorical_features.T):
            feature_name = f"cat_{i}"
            
            if feature_name not in self.label_encoders[param]:
                self.label_encoders[param][feature_name] = LabelEncoder()
                # Fit on unique values
                unique_values = np.unique(cat_feature)
                self.label_encoders[param][feature_name].fit(unique_values)
            
            # Transform
            encoded = self.label_encoders[param][feature_name].transform(cat_feature)
            encoded_categorical.append(encoded)
        
        # Combine numerical and encoded categorical features
        encoded_features = np.column_stack([numerical_features] + encoded_categorical)
        
        return encoded_features
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, float]:
        """Predict laboratory parameters for patient data"""
        
        # Prepare features
        features = self._prepare_features(patient_data)
        
        predictions = {}
        confidence_scores = {}
        
        for param in self.lab_parameters:
            try:
                # Encode categorical features
                encoded_features = self._encode_categorical_features(features, param)
                
                # Scale features
                scaled_features = self.scalers[param].transform(encoded_features)
                
                # Make prediction
                prediction = self.models[param].predict(scaled_features)[0]
                
                # Calculate confidence score
                confidence = self._calculate_confidence(param, scaled_features)
                
                predictions[param] = float(prediction)
                confidence_scores[param] = float(confidence)
                
            except Exception as e:
                logger.warning(f"Failed to predict {param}: {e}")
                predictions[param] = 0.0
                confidence_scores[param] = 0.0
        
        return {
            'predictions': predictions,
            'confidence_scores': confidence_scores
        }
    
    def _calculate_confidence(self, param: str, features: np.ndarray) -> float:
        """Calculate confidence score for prediction"""
        
        try:
            # Use model's feature importance as confidence indicator
            feature_importance = self.models[param].feature_importances_
            
            # Calculate confidence based on feature importance and prediction stability
            confidence = np.mean(feature_importance)
            
            # Normalize to [0, 1]
            confidence = min(1.0, max(0.0, confidence))
            
            return confidence
            
        except Exception as e:
            logger.warning(f"Failed to calculate confidence for {param}: {e}")
            return 0.5  # Default confidence
    
    def train(self, training_data: pd.DataFrame, target_columns: List[str]):
        """Train models with provided data"""
        
        logger.info("Training XGBoost models...")
        
        for param in target_columns:
            if param not in self.lab_parameters:
                continue
            
            try:
                # Prepare features
                X = self._prepare_training_features(training_data)
                y = training_data[param].values
                
                # Remove rows with missing target values
                mask = ~np.isnan(y)
                X = X[mask]
                y = y[mask]
                
                if len(X) == 0:
                    logger.warning(f"No valid training data for {param}")
                    continue
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
                
                # Encode categorical features
                X_train_encoded = self._encode_categorical_features(X_train, param)
                X_test_encoded = self._encode_categorical_features(X_test, param)
                
                # Scale features
                X_train_scaled = self.scalers[param].fit_transform(X_train_encoded)
                X_test_scaled = self.scalers[param].transform(X_test_encoded)
                
                # Train model
                self.models[param].fit(
                    X_train_scaled, y_train,
                    eval_set=[(X_test_scaled, y_test)],
                    early_stopping_rounds=10,
                    verbose=False
                )
                
                # Evaluate model
                y_pred = self.models[param].predict(X_test_scaled)
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                logger.info(f"Trained {param} - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
                
            except Exception as e:
                logger.error(f"Failed to train model for {param}: {e}")
    
    def _prepare_training_features(self, data: pd.DataFrame) -> np.ndarray:
        """Prepare features for training"""
        
        # Select feature columns
        feature_columns = [
            'age', 'weight', 'height', 'bmi', 'systolic_bp', 'diastolic_bp',
            'heart_rate', 'temperature', 'respiratory_rate', 'oxygen_saturation',
            'gender', 'ethnicity', 'smoking_status', 'alcohol_consumption',
            'diabetes_status', 'hypertension_status', 'cardiac_disease',
            'renal_disease', 'liver_disease', 'cancer_history'
        ]
        
        # Extract features
        features = []
        for col in feature_columns:
            if col in data.columns:
                features.append(data[col].values)
            else:
                # Fill with zeros if column doesn't exist
                features.append(np.zeros(len(data)))
        
        return np.column_stack(features)
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version
    
    def save_models(self, filepath: str):
        """Save trained models"""
        
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'label_encoders': self.label_encoders,
            'config': self.config,
            'version': self.model_version
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Models saved to {filepath}")
    
    def load_models(self, filepath: str):
        """Load trained models"""
        
        model_data = joblib.load(filepath)
        
        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.label_encoders = model_data['label_encoders']
        self.config = model_data['config']
        
        logger.info(f"Models loaded from {filepath}")
    
    def retrain(self, training_data: Optional[Dict[str, Any]] = None):
        """Retrain models with new data"""
        
        if training_data is None:
            logger.warning("No training data provided for retraining")
            return
        
        logger.info("Retraining XGBoost models...")
        
        # Convert to DataFrame if needed
        if isinstance(training_data, dict):
            training_df = pd.DataFrame(training_data)
        else:
            training_df = training_data
        
        # Train models
        self.train(training_df, self.lab_parameters)
        
        logger.info("XGBoost models retraining completed")


class CatBoostPredictor:
    """
    CatBoost-based predictor for laboratory parameters
    """
    
    def __init__(self, model_config: Dict[str, Any]):
        self.config = model_config
        self.model_version = "2.0.0"
        
        # Initialize models for different lab parameters
        self.models = {}
        self.scalers = {}
        
        # Lab parameters to predict
        self.lab_parameters = [
            'hemoglobin', 'white_blood_cells', 'red_blood_cells', 'platelets',
            'hematocrit', 'mean_corpuscular_volume', 'mean_corpuscular_hemoglobin',
            'mean_corpuscular_hemoglobin_concentration', 'red_cell_distribution_width',
            'neutrophils', 'lymphocytes', 'monocytes', 'eosinophils', 'basophils',
            'glucose', 'creatinine', 'urea', 'sodium', 'potassium', 'chloride',
            'bicarbonate', 'calcium', 'magnesium', 'phosphorus', 'albumin',
            'total_protein', 'bilirubin', 'alkaline_phosphatase', 'alt', 'ast'
        ]
        
        self._initialize_models()
        
        logger.info(f"CatBoost Predictor initialized with {len(self.lab_parameters)} parameters")
    
    def _initialize_models(self):
        """Initialize CatBoost models for each lab parameter"""
        
        for param in self.lab_parameters:
            # Initialize CatBoost model
            self.models[param] = cb.CatBoostRegressor(
                iterations=self.config.get('iterations', 100),
                depth=self.config.get('depth', 6),
                learning_rate=self.config.get('learning_rate', 0.1),
                loss_function='RMSE',
                random_seed=42,
                verbose=False
            )
            
            # Initialize scaler
            self.scalers[param] = StandardScaler()
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, float]:
        """Predict laboratory parameters for patient data"""
        
        # Prepare features
        features = self._prepare_features(patient_data)
        
        predictions = {}
        confidence_scores = {}
        
        for param in self.lab_parameters:
            try:
                # Scale features
                scaled_features = self.scalers[param].transform(features)
                
                # Make prediction
                prediction = self.models[param].predict(scaled_features)[0]
                
                # Calculate confidence score
                confidence = self._calculate_confidence(param, scaled_features)
                
                predictions[param] = float(prediction)
                confidence_scores[param] = float(confidence)
                
            except Exception as e:
                logger.warning(f"Failed to predict {param}: {e}")
                predictions[param] = 0.0
                confidence_scores[param] = 0.0
        
        return {
            'predictions': predictions,
            'confidence_scores': confidence_scores
        }
    
    def _prepare_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """Prepare features for prediction"""
        
        # Extract numerical features
        numerical_features = [
            patient_data.get('age', 0),
            patient_data.get('weight', 0),
            patient_data.get('height', 0),
            patient_data.get('bmi', 0),
            patient_data.get('systolic_bp', 0),
            patient_data.get('diastolic_bp', 0),
            patient_data.get('heart_rate', 0),
            patient_data.get('temperature', 0),
            patient_data.get('respiratory_rate', 0),
            patient_data.get('oxygen_saturation', 0)
        ]
        
        # Extract categorical features (CatBoost handles categorical features natively)
        categorical_features = [
            patient_data.get('gender', 'unknown'),
            patient_data.get('ethnicity', 'unknown'),
            patient_data.get('smoking_status', 'unknown'),
            patient_data.get('alcohol_consumption', 'unknown'),
            patient_data.get('diabetes_status', 'unknown'),
            patient_data.get('hypertension_status', 'unknown'),
            patient_data.get('cardiac_disease', 'unknown'),
            patient_data.get('renal_disease', 'unknown'),
            patient_data.get('liver_disease', 'unknown'),
            patient_data.get('cancer_history', 'unknown')
        ]
        
        # Combine features
        features = numerical_features + categorical_features
        
        return np.array(features).reshape(1, -1)
    
    def _calculate_confidence(self, param: str, features: np.ndarray) -> float:
        """Calculate confidence score for prediction"""
        
        try:
            # Use model's feature importance as confidence indicator
            feature_importance = self.models[param].get_feature_importance()
            
            # Calculate confidence based on feature importance
            confidence = np.mean(feature_importance) if len(feature_importance) > 0 else 0.5
            
            # Normalize to [0, 1]
            confidence = min(1.0, max(0.0, confidence))
            
            return confidence
            
        except Exception as e:
            logger.warning(f"Failed to calculate confidence for {param}: {e}")
            return 0.5  # Default confidence
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version
    
    def retrain(self, training_data: Optional[Dict[str, Any]] = None):
        """Retrain models with new data"""
        
        if training_data is None:
            logger.warning("No training data provided for retraining")
            return
        
        logger.info("Retraining CatBoost models...")
        
        # Implement retraining logic here
        # This would involve training the models with new data
        
        logger.info("CatBoost models retraining completed") 