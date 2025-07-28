#!/usr/bin/env python3
"""
MedFusionNet™ Core Engine
Advanced Multi-Modal AI Diagnostic Engine for Medical Analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import AutoTokenizer, AutoModel
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import json
import time
from datetime import datetime
import shap
import lime
from lime import lime_image
import cv2
from PIL import Image
import io
import base64

# Local imports
from .models import (
    CNNViTModel, XGBoostPredictor, LSTMPredictor, 
    AutoencoderAnomalyDetector, BioBERTExtractor,
    PCADimensionalityReducer, KNNSimilaritySearch,
    MetaLearningFusionLayer
)
from .preprocessing import ImagePreprocessor, DataFusionEngine
from .explainability import ExplainabilityEngine
from .reporting import MedicalReportGenerator

logger = logging.getLogger(__name__)

class MedFusionNetEngine:
    """
    Core MedFusionNet™ Engine
    Orchestrates all AI components for comprehensive medical diagnosis
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize all AI components
        self._initialize_components()
        
        # Performance tracking
        self.inference_times = []
        self.accuracy_metrics = {}
        
        logger.info(f"MedFusionNet™ Engine initialized on {self.device}")
    
    def _initialize_components(self):
        """Initialize all AI model components"""
        
        # Image Analysis Components
        self.image_preprocessor = ImagePreprocessor(self.config['image_processing'])
        self.cnn_vit_model = CNNViTModel(
            model_config=self.config['cnn_vit'],
            device=self.device
        )
        
        # Numerical Prediction Components
        self.xgboost_predictor = XGBoostPredictor(
            model_config=self.config['xgboost']
        )
        self.catboost_predictor = XGBoostPredictor(
            model_config=self.config['catboost']
        )
        
        # Time Series Analysis
        self.lstm_predictor = LSTMPredictor(
            model_config=self.config['lstm'],
            device=self.device
        )
        
        # Anomaly Detection
        self.autoencoder = AutoencoderAnomalyDetector(
            model_config=self.config['autoencoder'],
            device=self.device
        )
        
        # NLP Processing
        self.biobert_extractor = BioBERTExtractor(
            model_config=self.config['biobert']
        )
        
        # Dimensionality Reduction
        self.pca_reducer = PCADimensionalityReducer(
            model_config=self.config['pca']
        )
        
        # Similarity Search
        self.knn_search = KNNSimilaritySearch(
            model_config=self.config['knn']
        )
        
        # Meta-Learning Fusion
        self.meta_fusion = MetaLearningFusionLayer(
            model_config=self.config['meta_fusion'],
            device=self.device
        )
        
        # Explainability Engine
        self.explainability = ExplainabilityEngine(
            config=self.config['explainability']
        )
        
        # Report Generation
        self.report_generator = MedicalReportGenerator(
            config=self.config['reporting']
        )
        
        # Data Fusion Engine
        self.data_fusion = DataFusionEngine(
            config=self.config['data_fusion']
        )
    
    def process_diagnostic_request(
        self,
        microscopy_image: Union[str, bytes, np.ndarray],
        patient_data: Dict[str, Any],
        clinical_notes: Optional[str] = None,
        historical_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Main diagnostic processing pipeline
        
        Args:
            microscopy_image: Input microscopy image
            patient_data: Patient demographic and vital data
            clinical_notes: Unstructured clinical notes
            historical_data: Historical patient data for time-series analysis
            
        Returns:
            Comprehensive diagnostic report with predictions and explanations
        """
        
        start_time = time.time()
        
        try:
            # Step 1: Image Preprocessing and Analysis
            logger.info("Step 1: Processing microscopy image...")
            image_features = self._process_microscopy_image(microscopy_image)
            
            # Step 2: Numerical Predictions
            logger.info("Step 2: Generating numerical predictions...")
            numerical_predictions = self._predict_lab_parameters(patient_data)
            
            # Step 3: Time Series Analysis
            logger.info("Step 3: Analyzing temporal patterns...")
            temporal_analysis = self._analyze_temporal_patterns(
                historical_data, patient_data
            )
            
            # Step 4: NLP Processing
            logger.info("Step 4: Processing clinical notes...")
            nlp_insights = self._extract_clinical_insights(clinical_notes)
            
            # Step 5: Anomaly Detection
            logger.info("Step 5: Detecting anomalies...")
            anomaly_detection = self._detect_anomalies(
                image_features, numerical_predictions, patient_data
            )
            
            # Step 6: Dimensionality Reduction
            logger.info("Step 6: Reducing dimensionality...")
            reduced_features = self._reduce_dimensionality(
                image_features, numerical_predictions
            )
            
            # Step 7: Similarity Search
            logger.info("Step 7: Finding similar cases...")
            similar_cases = self._find_similar_cases(
                reduced_features, patient_data
            )
            
            # Step 8: Meta-Learning Fusion
            logger.info("Step 8: Fusing all predictions...")
            fused_predictions = self._fuse_predictions(
                image_features=image_features,
                numerical_predictions=numerical_predictions,
                temporal_analysis=temporal_analysis,
                nlp_insights=nlp_insights,
                anomaly_detection=anomaly_detection,
                similar_cases=similar_cases
            )
            
            # Step 9: Explainability Analysis
            logger.info("Step 9: Generating explanations...")
            explanations = self._generate_explanations(
                microscopy_image, patient_data, fused_predictions
            )
            
            # Step 10: Report Generation
            logger.info("Step 10: Generating medical report...")
            medical_report = self._generate_medical_report(
                patient_data=patient_data,
                fused_predictions=fused_predictions,
                explanations=explanations,
                anomaly_detection=anomaly_detection,
                similar_cases=similar_cases
            )
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.inference_times.append(processing_time)
            
            # Update performance metrics
            self._update_performance_metrics(processing_time)
            
            logger.info(f"Diagnostic processing completed in {processing_time:.2f}s")
            
            return {
                'success': True,
                'processing_time': processing_time,
                'medical_report': medical_report,
                'predictions': fused_predictions,
                'explanations': explanations,
                'anomalies': anomaly_detection,
                'similar_cases': similar_cases,
                'confidence_scores': self._calculate_confidence_scores(fused_predictions),
                'timestamp': datetime.now().isoformat(),
                'model_versions': self._get_model_versions()
            }
            
        except Exception as e:
            logger.error(f"Diagnostic processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _process_microscopy_image(self, image_input: Union[str, bytes, np.ndarray]) -> Dict[str, Any]:
        """Process microscopy image using CNN + ViT"""
        
        # Preprocess image
        processed_image = self.image_preprocessor.preprocess(image_input)
        
        # Extract features using CNN + ViT
        image_features = self.cnn_vit_model.extract_features(processed_image)
        
        # Cell segmentation and analysis
        cell_analysis = self.cnn_vit_model.analyze_cells(processed_image)
        
        # Structure analysis
        structure_analysis = self.cnn_vit_model.analyze_structure(processed_image)
        
        # Abnormality detection
        abnormalities = self.cnn_vit_model.detect_abnormalities(processed_image)
        
        return {
            'features': image_features,
            'cell_analysis': cell_analysis,
            'structure_analysis': structure_analysis,
            'abnormalities': abnormalities,
            'image_quality_score': self.image_preprocessor.assess_quality(processed_image)
        }
    
    def _predict_lab_parameters(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict laboratory parameters using XGBoost and CatBoost"""
        
        # Prepare features for prediction
        features = self._prepare_lab_prediction_features(patient_data)
        
        # XGBoost predictions
        xgb_predictions = self.xgboost_predictor.predict(features)
        
        # CatBoost predictions
        cat_predictions = self.catboost_predictor.predict(features)
        
        # Ensemble predictions
        ensemble_predictions = self._ensemble_lab_predictions(
            xgb_predictions, cat_predictions
        )
        
        return {
            'hemoglobin': ensemble_predictions.get('hemoglobin', 0),
            'white_blood_cells': ensemble_predictions.get('wbc', 0),
            'red_blood_cells': ensemble_predictions.get('rbc', 0),
            'platelets': ensemble_predictions.get('platelets', 0),
            'hematocrit': ensemble_predictions.get('hematocrit', 0),
            'mean_corpuscular_volume': ensemble_predictions.get('mcv', 0),
            'mean_corpuscular_hemoglobin': ensemble_predictions.get('mch', 0),
            'mean_corpuscular_hemoglobin_concentration': ensemble_predictions.get('mchc', 0),
            'red_cell_distribution_width': ensemble_predictions.get('rdw', 0),
            'confidence_scores': ensemble_predictions.get('confidence_scores', {})
        }
    
    def _analyze_temporal_patterns(
        self, 
        historical_data: Optional[pd.DataFrame], 
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze temporal patterns using LSTM/GRU"""
        
        if historical_data is None or historical_data.empty:
            return {'temporal_analysis': 'No historical data available'}
        
        # Prepare time series data
        time_series_data = self._prepare_temporal_data(historical_data, patient_data)
        
        # LSTM analysis
        lstm_predictions = self.lstm_predictor.predict_trends(time_series_data)
        
        # Disease progression analysis
        progression_analysis = self.lstm_predictor.analyze_progression(time_series_data)
        
        # Risk trajectory
        risk_trajectory = self.lstm_predictor.predict_risk_trajectory(time_series_data)
        
        return {
            'trends': lstm_predictions,
            'progression': progression_analysis,
            'risk_trajectory': risk_trajectory,
            'temporal_confidence': self.lstm_predictor.get_confidence_scores()
        }
    
    def _extract_clinical_insights(self, clinical_notes: Optional[str]) -> Dict[str, Any]:
        """Extract insights from clinical notes using BioBERT"""
        
        if not clinical_notes:
            return {'clinical_insights': 'No clinical notes provided'}
        
        # Extract key entities
        entities = self.biobert_extractor.extract_entities(clinical_notes)
        
        # Extract symptoms
        symptoms = self.biobert_extractor.extract_symptoms(clinical_notes)
        
        # Extract medications
        medications = self.biobert_extractor.extract_medications(clinical_notes)
        
        # Extract diagnoses
        diagnoses = self.biobert_extractor.extract_diagnoses(clinical_notes)
        
        # Sentiment analysis
        sentiment = self.biobert_extractor.analyze_sentiment(clinical_notes)
        
        return {
            'entities': entities,
            'symptoms': symptoms,
            'medications': medications,
            'diagnoses': diagnoses,
            'sentiment': sentiment,
            'clinical_confidence': self.biobert_extractor.get_confidence_scores()
        }
    
    def _detect_anomalies(
        self, 
        image_features: Dict[str, Any], 
        numerical_predictions: Dict[str, Any], 
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Detect anomalies using Autoencoders"""
        
        # Combine features for anomaly detection
        combined_features = self._combine_features_for_anomaly_detection(
            image_features, numerical_predictions, patient_data
        )
        
        # Detect anomalies
        anomalies = self.autoencoder.detect_anomalies(combined_features)
        
        # Rare condition detection
        rare_conditions = self.autoencoder.detect_rare_conditions(combined_features)
        
        # Critical alerts
        critical_alerts = self.autoencoder.generate_critical_alerts(anomalies, rare_conditions)
        
        return {
            'anomalies': anomalies,
            'rare_conditions': rare_conditions,
            'critical_alerts': critical_alerts,
            'anomaly_scores': self.autoencoder.get_anomaly_scores(),
            'confidence': self.autoencoder.get_confidence_scores()
        }
    
    def _reduce_dimensionality(
        self, 
        image_features: Dict[str, Any], 
        numerical_predictions: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Reduce dimensionality using PCA and UMAP"""
        
        # Combine features
        combined_features = self._combine_features_for_dimensionality_reduction(
            image_features, numerical_predictions
        )
        
        # PCA reduction
        pca_reduced = self.pca_reducer.reduce_dimensions(combined_features)
        
        # UMAP reduction
        umap_reduced = self.pca_reducer.umap_reduction(combined_features)
        
        return {
            'pca_reduced': pca_reduced,
            'umap_reduced': umap_reduced,
            'explained_variance': self.pca_reducer.get_explained_variance(),
            'dimensionality_reduction_quality': self.pca_reducer.assess_quality()
        }
    
    def _find_similar_cases(
        self, 
        reduced_features: Dict[str, Any], 
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Find similar cases using KNN and clustering"""
        
        # Find similar cases
        similar_cases = self.knn_search.find_similar_cases(
            reduced_features, patient_data
        )
        
        # Treatment suggestions
        treatment_suggestions = self.knn_search.suggest_treatments(similar_cases)
        
        # Outcome predictions
        outcome_predictions = self.knn_search.predict_outcomes(similar_cases)
        
        return {
            'similar_cases': similar_cases,
            'treatment_suggestions': treatment_suggestions,
            'outcome_predictions': outcome_predictions,
            'similarity_scores': self.knn_search.get_similarity_scores(),
            'confidence': self.knn_search.get_confidence_scores()
        }
    
    def _fuse_predictions(self, **kwargs) -> Dict[str, Any]:
        """Fuse all predictions using Meta-Learning"""
        
        # Meta-learning fusion
        fused_predictions = self.meta_fusion.fuse_predictions(**kwargs)
        
        # Final diagnostic decision
        diagnostic_decision = self.meta_fusion.make_diagnostic_decision(fused_predictions)
        
        # Risk assessment
        risk_assessment = self.meta_fusion.assess_risk(fused_predictions)
        
        # Treatment recommendations
        treatment_recommendations = self.meta_fusion.recommend_treatments(fused_predictions)
        
        return {
            'fused_predictions': fused_predictions,
            'diagnostic_decision': diagnostic_decision,
            'risk_assessment': risk_assessment,
            'treatment_recommendations': treatment_recommendations,
            'fusion_confidence': self.meta_fusion.get_confidence_scores(),
            'meta_learning_weights': self.meta_fusion.get_model_weights()
        }
    
    def _generate_explanations(
        self, 
        microscopy_image: Union[str, bytes, np.ndarray], 
        patient_data: Dict[str, Any], 
        fused_predictions: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate explanations using SHAP and LIME"""
        
        # SHAP explanations
        shap_explanations = self.explainability.generate_shap_explanations(
            microscopy_image, patient_data, fused_predictions
        )
        
        # LIME explanations
        lime_explanations = self.explainability.generate_lime_explanations(
            microscopy_image, patient_data, fused_predictions
        )
        
        # Feature importance
        feature_importance = self.explainability.calculate_feature_importance(
            fused_predictions
        )
        
        # Decision path
        decision_path = self.explainability.explain_decision_path(fused_predictions)
        
        return {
            'shap_explanations': shap_explanations,
            'lime_explanations': lime_explanations,
            'feature_importance': feature_importance,
            'decision_path': decision_path,
            'explainability_confidence': self.explainability.get_confidence_scores()
        }
    
    def _generate_medical_report(
        self, 
        patient_data: Dict[str, Any], 
        fused_predictions: Dict[str, Any], 
        explanations: Dict[str, Any], 
        anomaly_detection: Dict[str, Any], 
        similar_cases: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate comprehensive medical report"""
        
        return self.report_generator.generate_report(
            patient_data=patient_data,
            predictions=fused_predictions,
            explanations=explanations,
            anomalies=anomaly_detection,
            similar_cases=similar_cases
        )
    
    def _calculate_confidence_scores(self, predictions: Dict[str, Any]) -> Dict[str, float]:
        """Calculate confidence scores for all predictions"""
        
        confidence_scores = {}
        
        # Calculate confidence for each model component
        for component, prediction in predictions.items():
            if hasattr(prediction, 'get'):
                confidence = prediction.get('confidence', 0.0)
            else:
                confidence = 0.0
            confidence_scores[component] = confidence
        
        return confidence_scores
    
    def _get_model_versions(self) -> Dict[str, str]:
        """Get versions of all model components"""
        
        return {
            'cnn_vit': self.cnn_vit_model.get_version(),
            'xgboost': self.xgboost_predictor.get_version(),
            'catboost': self.catboost_predictor.get_version(),
            'lstm': self.lstm_predictor.get_version(),
            'autoencoder': self.autoencoder.get_version(),
            'biobert': self.biobert_extractor.get_version(),
            'meta_fusion': self.meta_fusion.get_version()
        }
    
    def _update_performance_metrics(self, processing_time: float):
        """Update performance tracking metrics"""
        
        self.inference_times.append(processing_time)
        
        # Keep only last 1000 inference times
        if len(self.inference_times) > 1000:
            self.inference_times = self.inference_times[-1000:]
        
        # Calculate average processing time
        avg_time = np.mean(self.inference_times)
        self.accuracy_metrics['avg_processing_time'] = avg_time
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        
        return {
            'avg_processing_time': np.mean(self.inference_times) if self.inference_times else 0,
            'total_inferences': len(self.inference_times),
            'model_versions': self._get_model_versions(),
            'device': str(self.device)
        }
    
    def retrain_models(self, training_data: Dict[str, Any]):
        """Retrain all model components with new data"""
        
        logger.info("Starting model retraining...")
        
        try:
            # Retrain each component
            self.cnn_vit_model.retrain(training_data.get('image_data'))
            self.xgboost_predictor.retrain(training_data.get('numerical_data'))
            self.catboost_predictor.retrain(training_data.get('numerical_data'))
            self.lstm_predictor.retrain(training_data.get('temporal_data'))
            self.autoencoder.retrain(training_data.get('anomaly_data'))
            self.biobert_extractor.retrain(training_data.get('text_data'))
            self.meta_fusion.retrain(training_data.get('fusion_data'))
            
            logger.info("Model retraining completed successfully")
            
        except Exception as e:
            logger.error(f"Model retraining failed: {e}")
            raise 