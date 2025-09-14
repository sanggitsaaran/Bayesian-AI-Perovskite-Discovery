"""
Machine Learning Models Module
Contains ML model definitions, training logic, and model persistence.
"""

import warnings
import numpy as np
import pandas as pd
import os
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
import re

warnings.filterwarnings('ignore')
np.random.seed(42)


class PerovskiteMLModels:
    """
    Machine Learning models for perovskite property prediction.
    Handles model training, saving, and loading.
    """
    
    def __init__(self, n_folds=3):  # Reduced from 5 to 3 for faster training
        self.n_folds = n_folds
        self.kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Model storage
        self.final_models = {}
        self.final_scalers = {}
        self.target_scalers = {}
        self.aux_models = {}
        self.cv_results = {}
        
        # Featurizers
        self._initialize_featurizers()
        
        # Encoders
        self.struct_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
    def _initialize_featurizers(self):
        """Initialize compositional featurizers."""
        self.ep_feat = ElementProperty.from_preset("magpie")
        try:
            self.matscholar_feat = ElementProperty.from_preset("matscholar_el")
            self.megnet_feat = ElementProperty.from_preset("megnet_el")
            print("✅ Using: Magpie + MatScholar + MEGNet features")
        except:
            print("⚠️ Using: Magpie features only (MatScholar/MEGNet unavailable)")
            self.matscholar_feat = None
            self.megnet_feat = None
    
    def train_auxiliary_models(self, X, properties_data):
        """Train auxiliary Random Forest and XGBoost models."""
        print("🔧 Training auxiliary models...")
        
        properties = [
            ('Band Gap (eV)', properties_data['bandgap']),
            ('Formation Energy (eV/atom)', properties_data['formation_energy']),
            ('Total Magnetization (bohr)', properties_data['magnetization'])
        ]
        
        for prop_name, y_data in properties:
            print(f"  Training auxiliary models for {prop_name}...")
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
            
            rf_model.fit(X, y_data)
            xgb_model.fit(X, y_data)
            
            self.aux_models[prop_name] = {'rf': rf_model, 'xgb': xgb_model}
    
    def kfold_cross_validation(self, X, y, property_name):
        """Perform K-Fold cross-validation for Bayesian Ridge model."""
        print(f"🔄 {self.n_folds}-Fold CV for {property_name}:")
        
        model = BayesianRidge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, fit_intercept=True)
        fold_results = {'test_r2': [], 'test_rmse': []}
        
        for fold, (train_idx, test_idx) in enumerate(self.kf.split(X)):
            X_train_base, X_test_base = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Get auxiliary predictions
            rf_model = self.aux_models[property_name]['rf']
            xgb_model = self.aux_models[property_name]['xgb']
            
            rf_preds_test = rf_model.predict(X_test_base)
            xgb_preds_test = xgb_model.predict(X_test_base)
            
            # Augment features
            X_train_augmented = np.hstack([
                X_train_base, 
                rf_model.predict(X_train_base).reshape(-1, 1),
                xgb_model.predict(X_train_base).reshape(-1, 1)
            ])
            X_test_augmented = np.hstack([
                X_test_base, 
                rf_preds_test.reshape(-1, 1), 
                xgb_preds_test.reshape(-1, 1)
            ])
            
            # Scale features and targets
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_augmented)
            X_test_scaled = scaler.transform(X_test_augmented)
            
            target_scaler = RobustScaler()
            y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
            
            # Train and predict
            model.fit(X_train_scaled, y_train_scaled)
            y_test_pred_scaled = model.predict(X_test_scaled)
            y_test_pred = target_scaler.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()
            
            # Calculate metrics
            test_r2 = r2_score(y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            
            fold_results['test_r2'].append(test_r2)
            fold_results['test_rmse'].append(test_rmse)
            print(f"  Fold {fold + 1}/{self.n_folds}: R²={test_r2:.3f}, RMSE={test_rmse:.3f}")
        
        # Store CV results
        cv_stats = {
            'test_r2_mean': np.nanmean(fold_results['test_r2']),
            'test_r2_std': np.nanstd(fold_results['test_r2']),
            'test_rmse_mean': np.nanmean(fold_results['test_rmse']),
            'test_rmse_std': np.nanstd(fold_results['test_rmse'])
        }
        self.cv_results[property_name] = cv_stats
        
        print(f"  📊 {property_name} CV Results:")
        print(f"    Test R²: {cv_stats['test_r2_mean']:.4f} ± {cv_stats['test_r2_std']:.4f}")
        print(f"    Test RMSE: {cv_stats['test_rmse_mean']:.4f} ± {cv_stats['test_rmse_std']:.4f}")
    
    def train_final_models(self, X, properties_data):
        """Train final Bayesian Ridge models with feature augmentation."""
        print("🎯 Training final Bayesian Ridge models...")
        
        properties = [
            ('Band Gap (eV)', properties_data['bandgap']),
            ('Formation Energy (eV/atom)', properties_data['formation_energy']),
            ('Total Magnetization (bohr)', properties_data['magnetization'])
        ]
        
        for prop_name, y_data in properties:
            # Perform cross-validation
            self.kfold_cross_validation(X, y_data, prop_name)
            
            print(f"  Training final model for {prop_name}...")
            
            # Get auxiliary models
            rf_model = self.aux_models[prop_name]['rf']
            xgb_model = self.aux_models[prop_name]['xgb']
            
            # Augment features
            X_augmented = np.hstack([
                X, 
                rf_model.predict(X).reshape(-1, 1), 
                xgb_model.predict(X).reshape(-1, 1)
            ])
            
            # Scale features and targets
            feature_scaler = StandardScaler()
            target_scaler = RobustScaler()
            
            X_scaled = feature_scaler.fit_transform(X_augmented)
            y_scaled = target_scaler.fit_transform(y_data.reshape(-1, 1)).flatten()
            
            # Train final model
            final_model = BayesianRidge(
                alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, 
                fit_intercept=True
            )
            final_model.fit(X_scaled, y_scaled)
            
            # Store models and scalers
            self.final_models[prop_name] = final_model
            self.final_scalers[prop_name] = feature_scaler
            self.target_scalers[prop_name] = target_scaler
            
            print(f"  ✅ {prop_name} model trained on {len(X)} samples")
    
    def predict_properties(self, X_base):
        """Make predictions using trained models."""
        predictions = {}
        uncertainties = {}
        
        for prop_name in self.final_models.keys():
            # Get auxiliary predictions
            rf_model = self.aux_models[prop_name]['rf']
            xgb_model = self.aux_models[prop_name]['xgb']
            
            rf_pred = rf_model.predict(X_base)
            xgb_pred = xgb_model.predict(X_base)
            
            # Augment features
            X_augmented = np.hstack([
                X_base, 
                rf_pred.reshape(-1, 1), 
                xgb_pred.reshape(-1, 1)
            ])
            
            # Scale features
            X_scaled = self.final_scalers[prop_name].transform(X_augmented)
            
            # Make prediction with uncertainty
            y_pred_scaled, y_std_scaled = self.final_models[prop_name].predict(
                X_scaled, return_std=True
            )
            
            # Inverse transform
            y_pred = self.target_scalers[prop_name].inverse_transform(
                y_pred_scaled.reshape(-1, 1)
            )[0, 0]
            y_std = y_std_scaled[0] * np.sqrt(self.target_scalers[prop_name].scale_[0])
            
            predictions[prop_name] = y_pred
            uncertainties[prop_name] = y_std
        
        return predictions, uncertainties
    
    def save_models(self, filepath="perovskite_models.pkl"):
        """Save all trained models and scalers."""
        model_data = {
            "final_models": self.final_models,
            "final_scalers": self.final_scalers,
            "target_scalers": self.target_scalers,
            "aux_models": self.aux_models,
            "struct_encoder": self.struct_encoder,
            "cv_results": self.cv_results
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Models saved to {filepath}")
    
    def load_models(self, filepath="perovskite_models.pkl"):
        """Load pre-trained models and scalers."""
        if not os.path.exists(filepath):
            return False
        
        print(f"📂 Loading models from {filepath}...")
        model_data = joblib.load(filepath)
        
        self.final_models = model_data["final_models"]
        self.final_scalers = model_data["final_scalers"]
        self.target_scalers = model_data["target_scalers"]
        self.aux_models = model_data["aux_models"]
        self.struct_encoder = model_data["struct_encoder"]
        self.cv_results = model_data.get("cv_results", {})
        
        print("✅ Models loaded successfully")
        return True
    
    def get_model_info(self):
        """Get information about trained models."""
        if not self.final_models:
            return {"status": "No models trained"}
        
        info = {
            "status": "Models trained",
            "properties": list(self.final_models.keys()),
            "cv_results": self.cv_results
        }
        
        return info