"""
Perovskite Materials Prediction Backend Package

This package provides advanced Bayesian machine learning models for predicting
perovskite material properties including band gap, formation energy, and magnetization.

Modules:
- models: ML model definitions and training
- data_processing: Data preprocessing and feature extraction
- prediction_service: High-level prediction service interface
- main: Flask API server

Usage:
    from backend.prediction_service import PerovskitePredictionService
    
    service = PerovskitePredictionService('path/to/data.csv')
    result = service.predict_single('Ca1 Ti1 O3')
"""

__version__ = "1.0.0"
__author__ = "Material Modeling Team"
__email__ = "contact@example.com"

from .prediction_service import PerovskitePredictionService
from .models import PerovskiteMLModels
from .data_processing import PerovskiteDataProcessor

__all__ = [
    'PerovskitePredictionService',
    'PerovskiteMLModels', 
    'PerovskiteDataProcessor'
]