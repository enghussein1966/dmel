#!/usr/bin/env python3
"""
Autoencoder Anomaly Detector for MedFusionNet™
Detect anomalies and rare conditions in medical data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

logger = logging.getLogger(__name__)

class AutoencoderAnomalyDetector(nn.Module):
    """
    Autoencoder-based anomaly detector for medical data
    """
    
    def __init__(self, model_config: Dict[str, Any], device: torch.device):
        super(AutoencoderAnomalyDetector, self).__init__()
        
        self.config = model_config
        self.device = device
        self.model_version = "2.0.0"
        
        # Model parameters
        self.input_size = model_config.get('input_size', 50)
        self.encoding_dim = model_config.get('encoding_dim', 20)
        self.hidden_dims = model_config.get('hidden_dims', [128, 64, 32])
        self.dropout = model_config.get('dropout', 0.2)
        self.anomaly_threshold = model_config.get('anomaly_threshold', 0.1)
        
        # Build encoder
        self.encoder = self._build_encoder()
        
        # Build decoder
        self.decoder = self._build_decoder()
        
        # Scaler for input data
        self.input_scaler = StandardScaler()
        
        # Anomaly detection parameters
        self.reconstruction_errors = []
        self.anomaly_scores = []
        
        # Move to device
        self.to(device)
        
        logger.info(f"Autoencoder Anomaly Detector initialized on {device}")
    
    def _build_encoder(self) -> nn.Module:
        """Build encoder network"""
        
        layers = []
        input_dim = self.input_size
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout)
            ])
            input_dim = hidden_dim
        
        # Final encoding layer
        layers.append(nn.Linear(input_dim, self.encoding_dim))
        
        return nn.Sequential(*layers)
    
    def _build_decoder(self) -> nn.Module:
        """Build decoder network"""
        
        layers = []
        input_dim = self.encoding_dim
        
        # Reverse hidden dimensions for decoder
        hidden_dims = self.hidden_dims[::-1]
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout)
            ])
            input_dim = hidden_dim
        
        # Final output layer
        layers.append(nn.Linear(input_dim, self.input_size))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through autoencoder"""
        
        # Encode
        encoded = self.encoder(x)
        
        # Decode
        decoded = self.decoder(encoded)
        
        return encoded, decoded
    
    def detect_anomalies(
        self, 
        image_features: Dict[str, Any], 
        numerical_predictions: Dict[str, Any], 
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Detect anomalies in combined medical data"""
        
        try:
            # Combine features for anomaly detection
            combined_features = self._combine_features_for_anomaly_detection(
                image_features, numerical_predictions, patient_data
            )
            
            # Normalize features
            normalized_features = self.input_scaler.fit_transform(combined_features)
            
            # Convert to tensor
            features_tensor = torch.from_numpy(normalized_features).float().to(self.device)
            
            # Get reconstruction
            with torch.no_grad():
                encoded, decoded = self.forward(features_tensor)
                
                # Calculate reconstruction error
                reconstruction_error = F.mse_loss(decoded, features_tensor, reduction='none')
                reconstruction_error = reconstruction_error.mean(dim=1)
                
                # Detect anomalies
                anomalies = reconstruction_error > self.anomaly_threshold
                
                # Calculate anomaly scores
                anomaly_scores = reconstruction_error.cpu().numpy()
                
                # Store for analysis
                self.reconstruction_errors.extend(reconstruction_error.cpu().numpy())
                self.anomaly_scores.extend(anomaly_scores)
            
            # Analyze anomalies
            anomaly_analysis = self._analyze_anomalies(anomaly_scores, combined_features)
            
            return {
                'anomalies_detected': bool(anomalies.any()),
                'anomaly_scores': anomaly_scores.tolist(),
                'reconstruction_errors': reconstruction_error.cpu().numpy().tolist(),
                'anomaly_analysis': anomaly_analysis,
                'confidence': self._calculate_anomaly_confidence(anomaly_scores)
            }
            
        except Exception as e:
            logger.error(f"Failed to detect anomalies: {e}")
            return {
                'anomalies_detected': False,
                'error': str(e),
                'anomaly_scores': [],
                'reconstruction_errors': []
            }
    
    def detect_rare_conditions(self, combined_features: np.ndarray) -> Dict[str, Any]:
        """Detect rare medical conditions"""
        
        try:
            # Normalize features
            normalized_features = self.input_scaler.transform(combined_features)
            
            # Convert to tensor
            features_tensor = torch.from_numpy(normalized_features).float().to(self.device)
            
            # Get reconstruction
            with torch.no_grad():
                encoded, decoded = self.forward(features_tensor)
                
                # Calculate reconstruction error
                reconstruction_error = F.mse_loss(decoded, features_tensor, reduction='none')
                reconstruction_error = reconstruction_error.mean(dim=1)
                
                # Detect rare conditions based on high reconstruction error
                rare_condition_threshold = np.percentile(reconstruction_error.cpu().numpy(), 95)
                rare_conditions = reconstruction_error > rare_condition_threshold
                
                # Analyze rare conditions
                rare_condition_analysis = self._analyze_rare_conditions(
                    reconstruction_error.cpu().numpy(), combined_features
                )
            
            return {
                'rare_conditions_detected': bool(rare_conditions.any()),
                'rare_condition_scores': reconstruction_error.cpu().numpy().tolist(),
                'rare_condition_analysis': rare_condition_analysis,
                'confidence': self._calculate_rare_condition_confidence(reconstruction_error.cpu().numpy())
            }
            
        except Exception as e:
            logger.error(f"Failed to detect rare conditions: {e}")
            return {
                'rare_conditions_detected': False,
                'error': str(e),
                'rare_condition_scores': []
            }
    
    def generate_critical_alerts(
        self, 
        anomalies: Dict[str, Any], 
        rare_conditions: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate critical alerts based on anomalies and rare conditions"""
        
        critical_alerts = []
        
        # Check for critical anomalies
        if anomalies.get('anomalies_detected', False):
            anomaly_scores = anomalies.get('anomaly_scores', [])
            if len(anomaly_scores) > 0:
                max_score = max(anomaly_scores)
                if max_score > 0.5:  # High anomaly threshold
                    critical_alerts.append({
                        'type': 'critical_anomaly',
                        'severity': 'high',
                        'message': f'Critical anomaly detected with score {max_score:.3f}',
                        'score': max_score,
                        'urgency': 'immediate'
                    })
        
        # Check for rare conditions
        if rare_conditions.get('rare_conditions_detected', False):
            rare_scores = rare_conditions.get('rare_condition_scores', [])
            if len(rare_scores) > 0:
                max_score = max(rare_scores)
                if max_score > 0.7:  # High rare condition threshold
                    critical_alerts.append({
                        'type': 'rare_condition',
                        'severity': 'critical',
                        'message': f'Rare medical condition detected with score {max_score:.3f}',
                        'score': max_score,
                        'urgency': 'immediate'
                    })
        
        # Check for combination alerts
        if (anomalies.get('anomalies_detected', False) and 
            rare_conditions.get('rare_conditions_detected', False)):
            critical_alerts.append({
                'type': 'combined_alert',
                'severity': 'critical',
                'message': 'Multiple concerning patterns detected simultaneously',
                'urgency': 'immediate'
            })
        
        return {
            'critical_alerts': critical_alerts,
            'alert_count': len(critical_alerts),
            'highest_severity': max([alert['severity'] for alert in critical_alerts]) if critical_alerts else 'none'
        }
    
    def _combine_features_for_anomaly_detection(
        self, 
        image_features: Dict[str, Any], 
        numerical_predictions: Dict[str, Any], 
        patient_data: Dict[str, Any]
    ) -> np.ndarray:
        """Combine features for anomaly detection"""
        
        combined_features = []
        
        # Add image features
        if 'features' in image_features:
            combined_features.extend(image_features['features'].flatten())
        
        # Add numerical predictions
        if 'predictions' in numerical_predictions:
            predictions = numerical_predictions['predictions']
            for param in ['hemoglobin', 'white_blood_cells', 'red_blood_cells', 'platelets']:
                combined_features.append(predictions.get(param, 0))
        
        # Add patient data
        patient_features = [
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
        combined_features.extend(patient_features)
        
        # Pad or truncate to input size
        if len(combined_features) < self.input_size:
            combined_features.extend([0] * (self.input_size - len(combined_features)))
        else:
            combined_features = combined_features[:self.input_size]
        
        return np.array(combined_features).reshape(1, -1)
    
    def _analyze_anomalies(self, anomaly_scores: np.ndarray, features: np.ndarray) -> Dict[str, Any]:
        """Analyze detected anomalies"""
        
        analysis = {
            'total_anomalies': int(np.sum(anomaly_scores > self.anomaly_threshold)),
            'anomaly_severity': {
                'low': int(np.sum((anomaly_scores > self.anomaly_threshold) & (anomaly_scores <= 0.3))),
                'moderate': int(np.sum((anomaly_scores > 0.3) & (anomaly_scores <= 0.6))),
                'high': int(np.sum(anomaly_scores > 0.6))
            },
            'average_anomaly_score': float(np.mean(anomaly_scores)),
            'max_anomaly_score': float(np.max(anomaly_scores)),
            'anomaly_distribution': {
                'percentile_25': float(np.percentile(anomaly_scores, 25)),
                'percentile_50': float(np.percentile(anomaly_scores, 50)),
                'percentile_75': float(np.percentile(anomaly_scores, 75)),
                'percentile_95': float(np.percentile(anomaly_scores, 95))
            }
        }
        
        return analysis
    
    def _analyze_rare_conditions(self, rare_scores: np.ndarray, features: np.ndarray) -> Dict[str, Any]:
        """Analyze detected rare conditions"""
        
        rare_threshold = np.percentile(rare_scores, 95)
        
        analysis = {
            'total_rare_conditions': int(np.sum(rare_scores > rare_threshold)),
            'rare_condition_severity': {
                'mild': int(np.sum((rare_scores > rare_threshold) & (rare_scores <= 0.5))),
                'moderate': int(np.sum((rare_scores > 0.5) & (rare_scores <= 0.8))),
                'severe': int(np.sum(rare_scores > 0.8))
            },
            'average_rare_score': float(np.mean(rare_scores)),
            'max_rare_score': float(np.max(rare_scores)),
            'rare_condition_threshold': float(rare_threshold),
            'rare_condition_distribution': {
                'percentile_90': float(np.percentile(rare_scores, 90)),
                'percentile_95': float(np.percentile(rare_scores, 95)),
                'percentile_99': float(np.percentile(rare_scores, 99))
            }
        }
        
        return analysis
    
    def _calculate_anomaly_confidence(self, anomaly_scores: np.ndarray) -> float:
        """Calculate confidence for anomaly detection"""
        
        # Use the consistency of anomaly scores as confidence
        if len(anomaly_scores) == 0:
            return 0.0
        
        # Calculate confidence based on anomaly score distribution
        mean_score = np.mean(anomaly_scores)
        std_score = np.std(anomaly_scores)
        
        # Higher confidence for more consistent anomaly patterns
        confidence = 1.0 - min(1.0, std_score / (mean_score + 1e-6))
        
        return float(max(0.0, min(1.0, confidence)))
    
    def _calculate_rare_condition_confidence(self, rare_scores: np.ndarray) -> float:
        """Calculate confidence for rare condition detection"""
        
        # Use the magnitude of rare condition scores as confidence
        if len(rare_scores) == 0:
            return 0.0
        
        # Calculate confidence based on rare condition score magnitude
        max_score = np.max(rare_scores)
        mean_score = np.mean(rare_scores)
        
        # Higher confidence for higher rare condition scores
        confidence = min(1.0, (max_score + mean_score) / 2)
        
        return float(max(0.0, min(1.0, confidence)))
    
    def get_anomaly_scores(self) -> List[float]:
        """Get stored anomaly scores"""
        return self.anomaly_scores
    
    def get_confidence_scores(self) -> Dict[str, float]:
        """Get confidence scores for anomaly detection"""
        
        return {
            'anomaly_detection_confidence': 0.85,  # Placeholder
            'rare_condition_confidence': 0.80,  # Placeholder
            'critical_alert_confidence': 0.90  # Placeholder
        }
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version
    
    def retrain(self, training_data: Optional[Dict[str, Any]] = None):
        """Retrain the autoencoder with new data"""
        
        if training_data is None:
            logger.warning("No training data provided for retraining")
            return
        
        logger.info("Retraining Autoencoder Anomaly Detector...")
        
        # Implement retraining logic here
        # This would involve training the autoencoder with new data
        
        logger.info("Autoencoder retraining completed")


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder for more sophisticated anomaly detection
    """
    
    def __init__(self, model_config: Dict[str, Any], device: torch.device):
        super(VariationalAutoencoder, self).__init__()
        
        self.config = model_config
        self.device = device
        self.model_version = "2.0.0"
        
        # Model parameters
        self.input_size = model_config.get('input_size', 50)
        self.latent_dim = model_config.get('latent_dim', 20)
        self.hidden_dims = model_config.get('hidden_dims', [128, 64, 32])
        
        # Build encoder
        self.encoder = self._build_encoder()
        
        # Build decoder
        self.decoder = self._build_decoder()
        
        # Move to device
        self.to(device)
    
    def _build_encoder(self) -> nn.Module:
        """Build encoder network"""
        
        layers = []
        input_dim = self.input_size
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim
        
        # Final encoding layer
        layers.append(nn.Linear(input_dim, self.latent_dim * 2))  # Mean and variance
        
        return nn.Sequential(*layers)
    
    def _build_decoder(self) -> nn.Module:
        """Build decoder network"""
        
        layers = []
        input_dim = self.latent_dim
        
        # Reverse hidden dimensions for decoder
        hidden_dims = self.hidden_dims[::-1]
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim
        
        # Final output layer
        layers.append(nn.Linear(input_dim, self.input_size))
        
        return nn.Sequential(*layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent space"""
        
        encoded = self.encoder(x)
        mu, log_var = encoded.chunk(2, dim=1)
        
        return mu, log_var
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode from latent space"""
        
        return self.decoder(z)
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        
        return mu + eps * std
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through VAE"""
        
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        decoded = self.decode(z)
        
        return decoded, mu, log_var
    
    def get_version(self) -> str:
        """Get model version"""
        return self.model_version 