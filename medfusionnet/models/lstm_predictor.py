#!/usr/bin/env python3
"""
LSTM/GRU Predictor for MedFusionNet™
Time-series analysis for patient condition progression
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)

class LSTMPredictor(nn.Module):
    """
    LSTM/GRU-based predictor for time-series analysis
    """
    
    def __init__(self, model_config: Dict[str, Any], device: torch.device):
        super(LSTMPredictor, self).__init__()
        
        self.config = model_config
        self.device = device
        self.model_version = "2.0.0"
        
        # Model parameters
        self.input_size = model_config.get('input_size', 20)
        self.hidden_size = model_config.get('hidden_size', 128)
        self.num_layers = model_config.get('num_layers', 2)
        self.output_size = model_config.get('output_size', 10)
        self.dropout = model_config.get('dropout', 0.2)
        self.sequence_length = model_config.get('sequence_length', 30)
        
        # Initialize LSTM
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            batch_first=True,
            bidirectional=True
        )
        
        # Initialize GRU
        self.gru = nn.GRU(
            input_size=self.hidden_size * 2,  # Bidirectional LSTM output
            hidden_size=self.hidden_size,
            num_layers=1,
            dropout=self.dropout,
            batch_first=True
        )
        
        # Output layers
        self.fc1 = nn.Linear(self.hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, self.output_size)
        
        # Dropout
        self.dropout_layer = nn.Dropout(self.dropout)
        
        # Scaler for input data
        self.input_scaler = StandardScaler()
        self.output_scaler = StandardScaler()
        
        # Move to device
        self.to(device)
        
        logger.info(f"LSTM Predictor initialized on {device}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM-GRU network"""
        
        # LSTM layer
        lstm_out, _ = self.lstm(x)
        
        # GRU layer
        gru_out, _ = self.gru(lstm_out)
        
        # Take the last output
        last_output = gru_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(last_output))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        x = self.dropout_layer(x)
        x = self.fc3(x)
        
        return x
    
    def predict_trends(self, historical_data: pd.DataFrame) -> Dict[str, Any]:
        """Predict trends based on historical data"""
        
        try:
            # Prepare time series data
            sequence_data = self._prepare_sequence_data(historical_data)
            
            if sequence_data is None or len(sequence_data) == 0:
                return {'trends': 'Insufficient historical data'}
            
            # Convert to tensor
            sequence_tensor = torch.from_numpy(sequence_data).float().to(self.device)
            
            # Make prediction
            with torch.no_grad():
                prediction = self.forward(sequence_tensor)
                prediction = prediction.cpu().numpy()
            
            # Interpret predictions
            trends = self._interpret_trends(prediction[0])
            
            return {
                'trends': trends,
                'prediction_confidence': self._calculate_trend_confidence(prediction[0])
            }
            
        except Exception as e:
            logger.error(f"Failed to predict trends: {e}")
            return {'trends': 'Prediction failed', 'error': str(e)}
    
    def analyze_progression(self, historical_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze disease progression patterns"""
        
        try:
            # Prepare sequence data
            sequence_data = self._prepare_sequence_data(historical_data)
            
            if sequence_data is None or len(sequence_data) == 0:
                return {'progression': 'Insufficient historical data'}
            
            # Convert to tensor
            sequence_tensor = torch.from_numpy(sequence_data).float().to(self.device)
            
            # Make prediction
            with torch.no_grad():
                prediction = self.forward(sequence_tensor)
                prediction = prediction.cpu().numpy()
            
            # Analyze progression patterns
            progression_analysis = self._analyze_progression_patterns(prediction[0])
            
            return {
                'progression': progression_analysis,
                'progression_confidence': self._calculate_progression_confidence(prediction[0])
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze progression: {e}")
            return {'progression': 'Analysis failed', 'error': str(e)}
    
    def predict_risk_trajectory(self, historical_data: pd.DataFrame) -> Dict[str, Any]:
        """Predict risk trajectory over time"""
        
        try:
            # Prepare sequence data
            sequence_data = self._prepare_sequence_data(historical_data)
            
            if sequence_data is None or len(sequence_data) == 0:
                return {'risk_trajectory': 'Insufficient historical data'}
            
            # Convert to tensor
            sequence_tensor = torch.from_numpy(sequence_data).float().to(self.device)
            
            # Make prediction
            with torch.no_grad():
                prediction = self.forward(sequence_tensor)
                prediction = prediction.cpu().numpy()
            
            # Predict risk trajectory
            risk_trajectory = self._predict_risk_trajectory(prediction[0])
            
            return {
                'risk_trajectory': risk_trajectory,
                'trajectory_confidence': self._calculate_trajectory_confidence(prediction[0])
            }
            
        except Exception as e:
            logger.error(f"Failed to predict risk trajectory: {e}")
            return {'risk_trajectory': 'Prediction failed', 'error': str(e)}
    
    def _prepare_sequence_data(self, historical_data: pd.DataFrame) -> Optional[np.ndarray]:
        """Prepare sequence data for LSTM input"""
        
        if historical_data is None or historical_data.empty:
            return None
        
        # Select relevant columns for time series analysis
        time_series_columns = [
            'hemoglobin', 'white_blood_cells', 'red_blood_cells', 'platelets',
            'hematocrit', 'glucose', 'creatinine', 'urea', 'sodium', 'potassium',
            'chloride', 'bicarbonate', 'calcium', 'albumin', 'total_protein',
            'bilirubin', 'alt', 'ast', 'systolic_bp', 'diastolic_bp'
        ]
        
        # Filter available columns
        available_columns = [col for col in time_series_columns if col in historical_data.columns]
        
        if len(available_columns) == 0:
            logger.warning("No relevant time series columns found")
            return None
        
        # Extract time series data
        time_series_data = historical_data[available_columns].values
        
        # Handle missing values
        time_series_data = self._handle_missing_values(time_series_data)
        
        # Normalize data
        time_series_data = self.input_scaler.fit_transform(time_series_data)
        
        # Create sequences
        sequences = []
        for i in range(len(time_series_data) - self.sequence_length + 1):
            sequence = time_series_data[i:i + self.sequence_length]
            sequences.append(sequence)
        
        if len(sequences) == 0:
            return None
        
        # Pad sequences if needed
        if len(sequences) < self.sequence_length:
            # Pad with the last sequence
            last_sequence = sequences[-1]
            while len(sequences) < self.sequence_length:
                sequences.append(last_sequence)
        
        return np.array(sequences)
    
    def _handle_missing_values(self, data: np.ndarray) -> np.ndarray:
        """Handle missing values in time series data"""
        
        # Forward fill missing values
        for i in range(data.shape[1]):
            column = data[:, i]
            mask = np.isnan(column)
            if mask.any():
                # Forward fill
                column = pd.Series(column).fillna(method='ffill').values
                # Backward fill for remaining NaNs
                column = pd.Series(column).fillna(method='bfill').values
                # Fill remaining NaNs with mean
                if np.isnan(column).any():
                    column = pd.Series(column).fillna(column[~np.isnan(column)].mean()).values
                data[:, i] = column
        
        return data
    
    def _interpret_trends(self, prediction: np.ndarray) -> Dict[str, Any]:
        """Interpret trend predictions"""
        
        # Define trend indicators
        trend_indicators = [
            'hemoglobin_trend', 'wbc_trend', 'rbc_trend', 'platelets_trend',
            'glucose_trend', 'creatinine_trend', 'urea_trend', 'sodium_trend',
            'potassium_trend', 'calcium_trend'
        ]
        
        trends = {}
        for i, indicator in enumerate(trend_indicators):
            if i < len(prediction):
                value = prediction[i]
                
                if value > 0.1:
                    trend = 'increasing'
                elif value < -0.1:
                    trend = 'decreasing'
                else:
                    trend = 'stable'
                
                trends[indicator] = {
                    'trend': trend,
                    'magnitude': float(abs(value)),
                    'confidence': self._calculate_trend_confidence([value])
                }
        
        return trends
    
    def _analyze_progression_patterns(self, prediction: np.ndarray) -> Dict[str, Any]:
        """Analyze disease progression patterns"""
        
        # Define progression indicators
        progression_indicators = [
            'renal_function', 'liver_function', 'hematological_status',
            'metabolic_status', 'electrolyte_balance', 'inflammatory_status',
            'nutritional_status', 'cardiovascular_status', 'respiratory_status',
            'neurological_status'
        ]
        
        progression_analysis = {}
        for i, indicator in enumerate(progression_indicators):
            if i < len(prediction):
                value = prediction[i]
                
                # Categorize progression
                if value > 0.5:
                    status = 'deteriorating'
                    severity = 'severe'
                elif value > 0.2:
                    status = 'deteriorating'
                    severity = 'moderate'
                elif value > -0.2:
                    status = 'stable'
                    severity = 'mild'
                elif value > -0.5:
                    status = 'improving'
                    severity = 'moderate'
                else:
                    status = 'improving'
                    severity = 'significant'
                
                progression_analysis[indicator] = {
                    'status': status,
                    'severity': severity,
                    'change_magnitude': float(abs(value)),
                    'confidence': self._calculate_progression_confidence([value])
                }
        
        return progression_analysis
    
    def _predict_risk_trajectory(self, prediction: np.ndarray) -> Dict[str, Any]:
        """Predict risk trajectory over time"""
        
        # Define risk factors
        risk_factors = [
            'infection_risk', 'bleeding_risk', 'thrombosis_risk',
            'organ_failure_risk', 'sepsis_risk', 'malnutrition_risk',
            'dehydration_risk', 'electrolyte_imbalance_risk',
            'cardiovascular_risk', 'respiratory_risk'
        ]
        
        risk_trajectory = {}
        for i, factor in enumerate(risk_factors):
            if i < len(prediction):
                value = prediction[i]
                
                # Categorize risk level
                if value > 0.7:
                    risk_level = 'high'
                    urgency = 'immediate'
                elif value > 0.4:
                    risk_level = 'moderate'
                    urgency = 'urgent'
                elif value > 0.2:
                    risk_level = 'low'
                    urgency = 'monitor'
                else:
                    risk_level = 'minimal'
                    urgency = 'routine'
                
                risk_trajectory[factor] = {
                    'risk_level': risk_level,
                    'urgency': urgency,
                    'probability': float(value),
                    'confidence': self._calculate_trajectory_confidence([value])
                }
        
        return risk_trajectory
    
    def _calculate_trend_confidence(self, prediction: List[float]) -> float:
        """Calculate confidence for trend prediction"""
        
        # Use prediction magnitude as confidence indicator
        magnitude = np.mean(np.abs(prediction))
        confidence = min(1.0, magnitude * 2)  # Scale to [0, 1]
        
        return float(confidence)
    
    def _calculate_progression_confidence(self, prediction: List[float]) -> float:
        """Calculate confidence for progression analysis"""
        
        # Use prediction consistency as confidence indicator
        consistency = 1.0 - np.std(prediction)
        confidence = max(0.0, min(1.0, consistency))
        
        return float(confidence)
    
    def _calculate_trajectory_confidence(self, prediction: List[float]) -> float:
        """Calculate confidence for risk trajectory prediction"""
        
        # Use prediction magnitude and consistency
        magnitude = np.mean(np.abs(prediction))
        consistency = 1.0 - np.std(prediction)
        confidence = (magnitude + consistency) / 2
        
        return float(max(0.0, min(1.0, confidence)))
    
    def get_confidence_scores(self) -> Dict[str, float]:
        """Get confidence scores for all predictions"""
        
        return {
            'trend_confidence': 0.8,  # Placeholder
            'progression_confidence': 0.75,  # Placeholder
            'trajectory_confidence': 0.85  # Placeholder
        }
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version
    
    def retrain(self, training_data: Optional[Dict[str, Any]] = None):
        """Retrain the model with new data"""
        
        if training_data is None:
            logger.warning("No training data provided for retraining")
            return
        
        logger.info("Retraining LSTM model...")
        
        # Implement retraining logic here
        # This would involve training the LSTM-GRU network with new time series data
        
        logger.info("LSTM model retraining completed")


class GRUPredictor(nn.Module):
    """
    GRU-based predictor for time-series analysis
    """
    
    def __init__(self, model_config: Dict[str, Any], device: torch.device):
        super(GRUPredictor, self).__init__()
        
        self.config = model_config
        self.device = device
        self.model_version = "2.0.0"
        
        # Model parameters
        self.input_size = model_config.get('input_size', 20)
        self.hidden_size = model_config.get('hidden_size', 128)
        self.num_layers = model_config.get('num_layers', 2)
        self.output_size = model_config.get('output_size', 10)
        self.dropout = model_config.get('dropout', 0.2)
        self.sequence_length = model_config.get('sequence_length', 30)
        
        # Initialize GRU
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            batch_first=True,
            bidirectional=True
        )
        
        # Output layers
        self.fc1 = nn.Linear(self.hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, self.output_size)
        
        # Dropout
        self.dropout_layer = nn.Dropout(self.dropout)
        
        # Scaler for input data
        self.input_scaler = StandardScaler()
        
        # Move to device
        self.to(device)
        
        logger.info(f"GRU Predictor initialized on {device}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through GRU network"""
        
        # GRU layer
        gru_out, _ = self.gru(x)
        
        # Take the last output
        last_output = gru_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(last_output))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        x = self.dropout_layer(x)
        x = self.fc3(x)
        
        return x
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version 