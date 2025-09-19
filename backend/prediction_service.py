"""
Prediction Service Module
Handles prediction logic, model coordination, and analysis functions.
"""

import numpy as np
import pandas as pd
import os
import base64
import io
import threading
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from lime import lime_tabular
from models import PerovskiteMLModels
from data_processing import PerovskiteDataProcessor
from expert_analyzer import PerovskiteExpertAnalyzer


def convert_to_json_serializable(obj):
    """Convert numpy types and other non-serializable objects to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


class PerovskitePredictionService:
    """
    Service class for perovskite property predictions.
    Coordinates between data processing and ML models.
    """
    
    def __init__(self, data_path=None, model_path="perovskite_models.pkl"):
        self.data_path = data_path
        self.model_path = model_path
        
        # Initialize components
        self.models = PerovskiteMLModels()
        self.data_processor = PerovskiteDataProcessor()
        self.expert_analyzer = None  # Will be initialized after training
        
        # Training state
        self.is_trained = False
        self.is_data_loaded = False
        
        # Try to load existing models
        if os.path.exists(model_path):
            self.load_models()
    
    def load_data(self, data_path=None):
        """Load and preprocess data."""
        if data_path:
            self.data_path = data_path
        
        if not self.data_path:
            raise ValueError("No data path provided")
        
        print("📂 Loading and preprocessing data...")
        
        # Process data
        X, properties = self.data_processor.preprocess_pipeline(
            self.data_path, 
            self.models.struct_encoder
        )
        
        self.is_data_loaded = True
        
        # Try to initialize expert analyzer if models are trained
        if self.is_trained:
            self._initialize_expert_analyzer()
            
        return X, properties
    
    def train_models(self, data_path=None):
        """Train all models from scratch."""
        print("🚀 Starting model training...")
        
        # Load and preprocess data
        X, properties = self.load_data(data_path)
        
        # Train auxiliary models first
        self.models.train_auxiliary_models(X, properties)
        
        # Train final models with cross-validation
        self.models.train_final_models(X, properties)
        
        # Save models
        self.models.save_models(self.model_path)
        
        self.is_trained = True
        
        # Initialize expert analyzer after training
        self._initialize_expert_analyzer()
        
        print("✅ Model training completed and saved")
        
        return self.get_training_summary()
    
    def load_models(self, model_path=None):
        """Load pre-trained models."""
        if model_path:
            self.model_path = model_path
        
        success = self.models.load_models(self.model_path)
        if success:
            self.is_trained = True
            # Initialize expert analyzer after loading models
            self._initialize_expert_analyzer()
            print("✅ Pre-trained models loaded successfully")
        return success
    
    def _initialize_expert_analyzer(self):
        """Initialize the expert analyzer with the trained models and data."""
        try:
            print("🔧 Attempting to initialize expert analyzer...")
            
            # Check if API key is available
            api_key = os.getenv('GROQ_API_KEY')
            if api_key:
                print(f"✅ GROQ_API_KEY found (length: {len(api_key)})")
            else:
                print("❌ GROQ_API_KEY not found in environment")
                self.expert_analyzer = None
                return
            
            # Check if we have the necessary data
            if not self.is_data_loaded:
                print("❌ Data not loaded yet, cannot initialize expert analyzer")
                self.expert_analyzer = None
                return
                
            if not hasattr(self.data_processor, 'processed_data') or self.data_processor.processed_data is None:
                print("❌ Processed data not available, loading original data...")
                # Try to get original data directly
                if hasattr(self.data_processor, 'original_data') and self.data_processor.original_data is not None:
                    dataset = self.data_processor.original_data
                else:
                    print("❌ No data available for expert analyzer")
                    self.expert_analyzer = None
                    return
            else:
                dataset = self.data_processor.processed_data
            
            # Create a mock predictor object for the expert analyzer
            class MockPredictor:
                def __init__(self, data, prediction_service):
                    self.original_data = data
                    self.prediction_service = prediction_service
                
                def _parse_composition(self, composition):
                    return self.prediction_service.data_processor.parse_composition(composition)
                
                def _predict_single_entry(self, entry_df):
                    # Use the main prediction service
                    row = entry_df.iloc[0]
                    predictions, uncertainties = self.prediction_service.models.predict_properties(
                        self.prediction_service.data_processor.process_single_composition(
                            row['composition'], 
                            row.get('crystal_system', 'cubic'),
                            row.get('space_group', 'Pm-3m'),
                            self.prediction_service.models.struct_encoder
                        )
                    )
                    return predictions, uncertainties
            
            mock_predictor = MockPredictor(dataset, self)
            self.expert_analyzer = PerovskiteExpertAnalyzer(
                trained_predictor=mock_predictor,
                groq_api_key=api_key  # Pass the API key explicitly
            )
            print("✅ Expert analyzer initialized successfully")
            
        except Exception as e:
            print(f"⚠️ Warning: Could not initialize expert analyzer: {e}")
            import traceback
            traceback.print_exc()
            self.expert_analyzer = None
    
    def predict_single(self, composition, crystal_system=None, space_group=None):
        """Make predictions for a single composition."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        # Use default structure if not provided
        if not crystal_system:
            crystal_system = "cubic"
        if not space_group:
            space_group = "Pm-3m"
        
        try:
            # Process composition
            X_features = self.data_processor.process_single_composition(
                composition, crystal_system, space_group, self.models.struct_encoder
            )
            
            # Make predictions
            predictions, uncertainties = self.models.predict_properties(X_features)
            
            # Format results
            result = {
                "composition": composition,
                "crystal_system": crystal_system,
                "space_group": space_group,
                "predictions": {
                    "band_gap": {
                        "value": convert_to_json_serializable(predictions.get("Band Gap (eV)", 0)),
                        "uncertainty": convert_to_json_serializable(uncertainties.get("Band Gap (eV)", 0)),
                        "unit": "eV"
                    },
                    "formation_energy": {
                        "value": convert_to_json_serializable(predictions.get("Formation Energy (eV/atom)", 0)),
                        "uncertainty": convert_to_json_serializable(uncertainties.get("Formation Energy (eV/atom)", 0)),
                        "unit": "eV/atom"
                    },
                    "magnetization": {
                        "value": convert_to_json_serializable(predictions.get("Total Magnetization (bohr)", 0)),
                        "uncertainty": convert_to_json_serializable(uncertainties.get("Total Magnetization (bohr)", 0)),
                        "unit": "bohr"
                    }
                },
                "stability": {
                    "is_stable": convert_to_json_serializable(predictions.get("Formation Energy (eV/atom)", 0) < 0),
                    "formation_energy": convert_to_json_serializable(predictions.get("Formation Energy (eV/atom)", 0))
                }
            }
            
            # Ensure the entire result is JSON serializable
            result = convert_to_json_serializable(result)
            
            return result
            
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def predict_batch(self, compositions):
        """Make predictions for multiple compositions."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        results = []
        
        for comp_data in compositions:
            if isinstance(comp_data, str):
                # Simple composition string - use enhanced analysis
                try:
                    analysis_result = self.analyze_compound_detailed(comp_data)
                    # Convert analysis result to batch format
                    result = {
                        "composition": analysis_result["composition"],
                        "crystal_system": analysis_result["crystal_system"], 
                        "space_group": analysis_result["space_group"],
                        "predictions": analysis_result["predictions"],
                        "stability": analysis_result["stability"]
                    }
                    results.append(result)
                except Exception as e:
                    # Fallback to old method if analysis fails
                    composition = comp_data
                    crystal_system = "cubic"
                    space_group = "Pm-3m"
                    result = self.predict_single(composition, crystal_system, space_group)
                    results.append(result)
            else:
                # Dictionary with composition and structure
                composition = comp_data.get("composition")
                crystal_system = comp_data.get("crystal_system", "cubic")
                space_group = comp_data.get("space_group", "Pm-3m")
                
                try:
                    result = self.predict_single(composition, crystal_system, space_group)
                    results.append(result)
                except Exception as e:
                    # Add error result
                    results.append({
                        "composition": composition,
                        "error": str(e),
                        "predictions": None
                    })
        
        return results
    
    def analyze_compound_detailed(self, composition):
        """Perform detailed analysis of a compound using pure ML predictions."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        print(f"🔍 Analyzing compound: {composition}")
        
        # Ensure data is loaded for structure lookup
        if not self.is_data_loaded and self.data_path:
            print("📂 Loading data for structure lookup...")
            self.data_processor.load_data(self.data_path)
            self.data_processor.clean_data()  # Apply the same filtering as during training
            self.is_data_loaded = True
        
        # Normalize composition for lookup
        normalized_composition = self._normalize_composition(composition)
        print(f"🔧 Normalized composition: {composition} → {normalized_composition}")
        
        # Check if compound is in dataset for status only
        is_in_dataset = False
        training_structure = None
        
        if self.data_processor.original_data is not None:
            # Try both normalized composition and original input
            matching_data = None
            for comp_to_try in [normalized_composition, composition]:
                # Search both 'formula' and 'composition' columns
                formula_match = self.data_processor.original_data[
                    self.data_processor.original_data['formula'] == comp_to_try
                ]
                composition_match = self.data_processor.original_data[
                    self.data_processor.original_data['composition'] == comp_to_try
                ]
                
                if not formula_match.empty:
                    matching_data = formula_match
                    break
                elif not composition_match.empty:
                    matching_data = composition_match
                    break
            
            is_in_dataset = matching_data is not None and not matching_data.empty
            
            # If compound exists in training data, use the structure from training data
            if is_in_dataset:
                # Get stable entries from training data (use processed data which has only stable entries)
                if self.data_processor.data is not None:
                    stable_data = None
                    for comp_to_try in [normalized_composition, composition]:
                        formula_stable = self.data_processor.data[
                            self.data_processor.data['formula'] == comp_to_try
                        ]
                        composition_stable = self.data_processor.data[
                            self.data_processor.data['composition'] == comp_to_try
                        ]
                        
                        if not formula_stable.empty:
                            stable_data = formula_stable
                            break
                        elif not composition_stable.empty:
                            stable_data = composition_stable
                            break
                    
                    if stable_data is not None and not stable_data.empty:
                        # Use the structure from the training data (should be the stable one)
                        first_entry = stable_data.iloc[0]
                        training_structure = {
                            "crystal_system": first_entry['crystal_system'],
                            "space_group": first_entry['space_group']
                        }
                        print(f"Using training structure for {composition}: {training_structure['crystal_system']}/{training_structure['space_group']}")
                    else:
                        # Check if it exists in original data but was filtered out during preprocessing
                        print(f"⚠️  {composition} found in original data but not in training data (likely unstable)")
        
        # Use training structure if available, otherwise predict best polymorph
        if training_structure:
            prediction_result = self.predict_single(
                composition, 
                training_structure["crystal_system"], 
                training_structure["space_group"]
            )
        else:
            # For new materials not in training data, find the most stable polymorph
            print(f"🔬 Compound {composition} not found in dataset. Screening polymorphs...")
            top_polymorphs = self._predict_best_polymorph(composition)
            
            if top_polymorphs and len(top_polymorphs) > 0:
                # Use the most stable polymorph for the main prediction
                best_polymorph = top_polymorphs[0]
                prediction_result = self.predict_single(
                    composition,
                    best_polymorph["crystal_system"],
                    best_polymorph["space_group"]
                )
                
                # Add polymorph screening results to the prediction
                prediction_result["polymorph_screening"] = {
                    "total_tested": len(top_polymorphs),
                    "top_3_polymorphs": top_polymorphs,
                    "most_stable": best_polymorph,
                    "note": "Multiple structures tested, showing most stable"
                }
            else:
                # Fallback to default structure if polymorph screening fails
                print("⚠️  Polymorph screening failed, using default structure")
                prediction_result = self.predict_single(composition)
        
        # Compile detailed analysis showing only ML predictions
        analysis = {
            "composition": composition,
            "formula": composition,
            "dataset_status": "found_in_dataset" if is_in_dataset else "not_in_dataset",
            "band_gap": prediction_result["predictions"]["band_gap"]["value"],
            "formation_energy_per_atom": prediction_result["predictions"]["formation_energy"]["value"],
            "magnetization": prediction_result["predictions"]["magnetization"]["value"],
            "crystal_system": prediction_result["crystal_system"],
            "space_group": prediction_result["space_group"],
            "stability": prediction_result["stability"],
            "predictions": prediction_result["predictions"],
            "source": "ML_Prediction"
        }
        
        # Add polymorph screening results if available
        if "polymorph_screening" in prediction_result:
            analysis["polymorph_screening"] = prediction_result["polymorph_screening"]
        
        # Start LIME analysis in background (non-blocking)
        self._start_background_lime_analysis(
            composition, 
            prediction_result["crystal_system"],
            prediction_result["space_group"]
        )
        
        # Ensure JSON serializable
        analysis = convert_to_json_serializable(analysis)
        
        return {
            "status": "success",
            "analysis": analysis
        }
    
    def _normalize_composition(self, composition):
        """Normalize composition string to match dataset format."""
        try:
            from pymatgen.core import Composition
            
            # Handle both "CaTiO3" and "Ca1 Ti1 O3" formats
            composition = composition.strip()
            
            # Parse using pymatgen
            comp = Composition(composition)
            
            # Convert to the compact format used in dataset 'formula' column
            # This will convert "Ca1 Ti1 O3" to "CaTiO3"
            return comp.formula.replace(" ", "")
            
        except Exception as e:
            print(f"⚠️  Could not normalize composition {composition}: {e}")
            return composition
    
    def _predict_best_polymorph(self, composition):
        """Predict the most stable polymorph by testing common perovskite structures."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        # Common perovskite structures to test
        test_structures = [
            ('cubic', 'Pm-3m'),
            ('tetragonal', 'P4/mmm'),
            ('orthorhombic', 'Pnma'),
            ('cubic', 'Im-3m'),
            ('tetragonal', 'I4/mcm'),
            ('orthorhombic', 'Imma')
        ]
        
        print(f"🔬 Testing {len(test_structures)} structures for {composition}...")
        
        polymorph_results = []
        
        for crystal_system, space_group in test_structures:
            try:
                # Make prediction for this structure
                prediction = self.predict_single(composition, crystal_system, space_group)
                
                if prediction and "predictions" in prediction:
                    formation_energy = prediction["predictions"]["formation_energy"]["value"]
                    
                    result = {
                        "crystal_system": crystal_system,
                        "space_group": space_group,
                        "formation_energy": formation_energy,
                        "band_gap": prediction["predictions"]["band_gap"]["value"],
                        "magnetization": prediction["predictions"]["magnetization"]["value"],
                        "predictions": prediction["predictions"],
                        "stability": prediction["stability"]
                    }
                    polymorph_results.append(result)
                    print(f"  ✓ {crystal_system}/{space_group}: Formation Energy = {formation_energy:.3f} eV/atom")
                    
            except Exception as e:
                print(f"  ✗ Failed to predict for {crystal_system}/{space_group}: {e}")
                continue
        
        if not polymorph_results:
            print("⚠️  No successful predictions for any structure")
            return None
        
        # Sort by formation energy (most stable = most negative)
        polymorph_results.sort(key=lambda x: x["formation_energy"])
        
        # Return top 3 most stable structures
        top_3 = polymorph_results[:3]
        
        print(f"🏆 Most stable structures for {composition}:")
        for i, result in enumerate(top_3, 1):
            print(f"  {i}. {result['crystal_system']}/{result['space_group']}: {result['formation_energy']:.3f} eV/atom")
        
        return top_3
    
    def screen_polymorphs(self, composition, structures=None):
        """Screen for actual stable polymorphs from the dataset."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        if self.data_processor.original_data is None:
            raise ValueError("Original dataset not available for polymorph screening.")
        
        # Find all entries for this composition in the original dataset
        dataset = self.data_processor.original_data
        composition_matches = dataset[dataset['formula'] == composition].copy()
        
        if len(composition_matches) == 0:
            return {
                "composition": composition,
                "total_structures_found": 0,
                "stable_structures_found": 0,
                "results": [],
                "most_stable": None,
                "message": f"No entries found for composition {composition} in dataset"
            }
        
        # Filter to only stable entries (this is what was used for training)
        stable_entries = composition_matches[composition_matches['stable'] == True].copy()
        
        results = []
        
        for _, entry in stable_entries.iterrows():
            try:
                # Get the actual properties from the dataset
                crystal_system = entry['crystal_system']
                space_group = entry['space_group']
                
                # Create result structure with actual dataset values
                result = {
                    "composition": composition,
                    "crystal_system": crystal_system,
                    "space_group": space_group,
                    "mp_id": entry['mp_id'],
                    "predictions": {
                        "formation_energy": {
                            "value": float(entry['formation_energy (eV/atom)']),
                            "unit": "eV/atom",
                            "confidence": 1.0  # This is actual data, not predicted
                        },
                        "band_gap": {
                            "value": float(entry['band_gap (eV)']),
                            "unit": "eV",
                            "confidence": 1.0
                        }
                    },
                    "stability": {
                        "is_stable": True,  # All entries here are stable from dataset
                        "formation_energy": float(entry['formation_energy (eV/atom)']),
                        "energy_above_hull": float(entry['energy_above_hull (eV/atom)'])
                    },
                    "structural_properties": {
                        "density": float(entry['density (g/cc)']),
                        "volume": float(entry['volume (cubic-angstrom)']),
                        "lattice_parameters": {
                            "a": float(entry['a_edge (angstrom)']),
                            "b": float(entry['b_edge (angstrom)']),
                            "c": float(entry['c_edge (angstrom)']),
                            "alpha": float(entry['alpha_ang (deg)']),
                            "beta": float(entry['beta_ang (deg)']),
                            "gamma": float(entry['gamma_ang (deg)'])
                        }
                    },
                    "source": "dataset",  # Mark as actual data, not prediction
                    "stability_score": -float(entry['formation_energy (eV/atom)'])  # For sorting
                }
                
                results.append(result)
                
            except Exception as e:
                print(f"⚠️ Error processing entry {entry.get('mp_id', 'unknown')}: {e}")
                continue
        
        # Sort by stability (more negative formation energy = more stable)
        results.sort(key=lambda x: x["stability_score"], reverse=True)
        
        screening_result = {
            "composition": composition,
            "total_structures_found": len(composition_matches),
            "stable_structures_found": len(results),
            "unstable_structures_found": len(composition_matches) - len(results),
            "results": results,  # Only stable structures
            "most_stable": results[0] if results else None,
            "source": "Materials Project dataset",
            "note": "Only stable polymorphs are shown (as used in model training)"
        }
        
        # Ensure JSON serializable
        screening_result = convert_to_json_serializable(screening_result)
        
        return screening_result
    
    def get_training_summary(self):
        """Get summary of model training results."""
        if not self.is_trained:
            return {"status": "Not trained"}
        
        model_info = self.models.get_model_info()
        data_info = self.data_processor.get_data_info()
        
        return {
            "training_status": "Completed",
            "model_info": model_info,
            "data_info": data_info,
            "model_path": self.model_path
        }
    
    def get_status(self):
        """Get current service status with detailed training data information."""
        # Get data processor info
        data_info = self.data_processor.get_data_info()
        
        status = {
            "is_trained": self.is_trained,
            "is_data_loaded": self.is_data_loaded,
            "model_path": self.model_path,
            "data_path": self.data_path,
            "available_methods": [
                "predict_single",
                "predict_batch", 
                "analyze_compound_detailed",
                "screen_polymorphs",
                "train_models"
            ],
            "training_data": {
                "status": "loaded" if self.is_data_loaded else "not_loaded",
                "samples": data_info.get("total_samples", "N/A"),
                "features": data_info.get("feature_count", "N/A"),
                "properties": 3,  # band_gap, formation_energy, magnetization
                "site_types": len(data_info.get("site_elements", {}).keys()) if "site_elements" in data_info else "N/A"
            }
        }
        
        return status
    
    def get_available_elements(self):
        """Get available elements for each site."""
        if not self.is_data_loaded:
            return {
                "a_site": [],
                "b_site": [],
                "x_site": []
            }
        
        # Get unique elements from the dataset
        df = None
        if hasattr(self.data_processor, 'cleaned_data') and self.data_processor.cleaned_data is not None:
            df = self.data_processor.cleaned_data
        elif hasattr(self.data_processor, 'data') and self.data_processor.data is not None:
            df = self.data_processor.data
        
        if df is not None:
            a_elements = set()
            b_elements = set()
            x_elements = set()
            
            # Look for formula or composition column
            formula_col = None
            for col in ['formula', 'composition', 'comp']:
                if col in df.columns:
                    formula_col = col
                    break
            
            if formula_col:
                # Parse compositions to extract elements
                for formula in df[formula_col].unique():
                    try:
                        # Parse composition like "CaTiO3" or "Ca1 Ti1 O3"
                        if ' ' in formula:
                            # Format like "Ca1 Ti1 O3"
                            parts = formula.split()
                            if len(parts) == 3:
                                a_elem = ''.join([c for c in parts[0] if c.isalpha()])
                                b_elem = ''.join([c for c in parts[1] if c.isalpha()])
                                x_elem = ''.join([c for c in parts[2] if c.isalpha()])
                                a_elements.add(a_elem)
                                b_elements.add(b_elem)
                                x_elements.add(x_elem)
                        else:
                            # Format like "CaTiO3" - use pymatgen
                            from pymatgen.core import Composition
                            comp = Composition(formula)
                            elements = list(comp.element_composition.keys())
                            if len(elements) >= 3:
                                a_elements.add(str(elements[0]))
                                b_elements.add(str(elements[1]))
                                x_elements.add(str(elements[2]))
                    except Exception as e:
                        continue
                
                return {
                    "a_site": sorted(list(a_elements)),
                    "b_site": sorted(list(b_elements)),
                    "x_site": sorted(list(x_elements))
                }
        
        # Fallback to default elements if nothing found
        return {
            "a_site": ["Ca", "Sr", "Ba", "Pb", "La", "Ce", "Pr", "Nd"],
            "b_site": ["Ti", "Zr", "Sn", "Ge", "Hf", "Pb", "Si", "Ce"],
            "x_site": ["O", "F", "Cl", "Br", "I", "S", "Se", "N"]
        }
    
    def health_check(self):
        """Perform health check of the service."""
        status = {
            "service_status": "healthy",
            "models_loaded": self.is_trained,
            "data_loaded": self.is_data_loaded,
            "data_path_exists": bool(self.data_path and os.path.exists(self.data_path)),
            "issues": [],
            "warnings": []
        }
        
        # Check for critical issues that would make service unhealthy
        critical_issues = []
        
        # Check for non-critical warnings
        if not self.is_trained:
            status["warnings"].append("Models not trained or loaded - use /api/train to train models")
        
        if not self.data_path:
            critical_issues.append("Data path not configured")
        elif not os.path.exists(self.data_path):
            critical_issues.append(f"Data file not found at {self.data_path}")
        
        # Only mark as unhealthy for critical issues
        if critical_issues:
            status["service_status"] = "unhealthy"
            status["issues"] = critical_issues
        elif status["warnings"]:
            status["service_status"] = "ready"  # Ready but needs training
        
        return status
    
    def _start_background_lime_analysis(self, composition, crystal_system, space_group):
        """Start LIME analysis in a background thread (non-blocking)."""
        def background_lime_worker():
            """Background worker function for LIME analysis."""
            try:
                print(f"🔄 Starting background LIME analysis for {composition}...")
                properties_to_explain = ["band_gap", "formation_energy", "magnetization"]
                
                for prop in properties_to_explain:
                    try:
                        self.generate_lime_explanation(
                            composition, 
                            crystal_system,
                            space_group,
                            prop,
                            save_results=True  # Save to results folder
                        )
                        print(f"✅ Background LIME completed for {prop}")
                    except Exception as e:
                        print(f"⚠️ Background LIME failed for {prop}: {e}")
                
                print(f"🎉 Background LIME analysis completed for {composition}")
                
            except Exception as e:
                print(f"❌ Background LIME analysis failed for {composition}: {e}")
        
        # Start background thread
        lime_thread = threading.Thread(
            target=background_lime_worker,
            name=f"LIME-{composition}",
            daemon=True  # Thread will not prevent program exit
        )
        lime_thread.start()
        print(f"🚀 Background LIME analysis started for {composition}")
    
    def generate_lime_explanation(self, composition, crystal_system=None, space_group=None, property_name="band_gap", save_results=True):
        """Generate LIME explanation for a prediction."""
        if not self.is_trained:
            raise ValueError("Models not trained. Please train models first.")
        
        # Get features for the composition
        features = self.data_processor.process_single_composition(
            composition, crystal_system, space_group, self.models.struct_encoder
        )
        X_train = self.data_processor.X_features
        
        # Debug information
        print(f"🔍 LIME Debug - X_train status: {X_train is not None}")
        if X_train is not None:
            print(f"🔍 LIME Debug - X_train shape: {X_train.shape}")
        else:
            print(f"🔍 LIME Debug - Data processor status:")
            print(f"   - X_features_compositional: {self.data_processor.X_features_compositional is not None}")
            print(f"   - X_features: {self.data_processor.X_features is not None}")
            print(f"   - Is data loaded: {self.is_data_loaded}")
            print(f"   - Is trained: {self.is_trained}")
        
        if X_train is None or len(X_train) == 0:
            raise ValueError("Training data not available for LIME explanation")
        
        # Handle both pandas DataFrame and numpy array cases
        if hasattr(X_train, 'values'):
            # It's a pandas DataFrame
            X_train_values = X_train.values
            feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
        else:
            # It's already a numpy array
            X_train_values = X_train
            feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
        
        # Create LIME explainer
        explainer = lime_tabular.LimeTabularExplainer(
            X_train_values,
            feature_names=feature_names,
            class_names=[property_name],
            mode='regression',
            discretize_continuous=True
        )
        
        # Define prediction function for the specific property
        def predict_fn(x):
            predictions = []
            for sample in x:
                # Use the predict_properties method which expects numpy array
                sample_array = np.array(sample).reshape(1, -1)
                
                # Get all predictions from the model
                all_predictions, _ = self.models.predict_properties(sample_array)
                
                # Map property names to model keys
                property_map = {
                    "band_gap": "Band Gap (eV)",
                    "formation_energy": "Formation Energy (eV/atom)",
                    "magnetization": "Total Magnetization (bohr)"
                }
                
                # Get the specific property prediction
                model_key = property_map.get(property_name, "Band Gap (eV)")
                pred = all_predictions.get(model_key, 0.0)
                predictions.append(pred)
            
            return np.array(predictions)
        
        # Handle both pandas DataFrame and numpy array cases for features
        if hasattr(features, 'values'):
            # It's a pandas DataFrame
            features_array = features.values[0]
        else:
            # It's already a numpy array
            features_array = features[0] if len(features.shape) > 1 else features
        
        # Generate explanation
        explanation = explainer.explain_instance(
            features_array, 
            predict_fn, 
            num_features=10,
            num_samples=1000
        )
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get feature importance
        feature_importance = explanation.as_list()
        features_names = [f[0] for f in feature_importance]
        importance_values = [f[1] for f in feature_importance]
        
        # Create horizontal bar plot
        colors = ['red' if x < 0 else 'blue' for x in importance_values]
        bars = ax.barh(range(len(features_names)), importance_values, color=colors, alpha=0.7)
        
        ax.set_yticks(range(len(features_names)))
        ax.set_yticklabels(features_names, fontsize=8)
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'LIME Explanation for {composition} - {property_name}')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, importance_values)):
            if value >= 0:
                ax.text(value + 0.01, i, f'{value:.3f}', va='center', fontsize=8)
            else:
                ax.text(value - 0.01, i, f'{value:.3f}', va='center', ha='right', fontsize=8)
        
        plt.tight_layout()
        
        # Save to results folder if requested
        saved_files = {}
        if save_results:
            try:
                from datetime import datetime
                import json
                
                # Create timestamp for file naming
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Clean composition name for filename
                clean_comp = composition.replace(" ", "").replace("(", "").replace(")", "")
                
                # Ensure results directory exists
                results_dir = os.path.join(os.path.dirname(__file__), 'results', 'lime_analysis')
                os.makedirs(results_dir, exist_ok=True)
                
                # Save plot
                plot_filename = f"{clean_comp}_lime_{property_name}_{timestamp}.png"
                plot_path = os.path.join(results_dir, plot_filename)
                plt.savefig(plot_path, format='png', dpi=300, bbox_inches='tight')
                saved_files['plot_path'] = plot_path
                saved_files['plot_filename'] = plot_filename
                
                print(f"✅ LIME plot saved: {plot_path}")
                
            except Exception as e:
                print(f"⚠️ Could not save LIME plot: {e}")
        
        # Convert plot to base64 string for immediate return
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        plot_data = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        # Prepare explanation data
        explanation_data = {
            "composition": composition,
            "property": property_name,
            "prediction_value": float(predict_fn(features_array.reshape(1, -1))[0]),
            "feature_importance": [
                {
                    "feature": name,
                    "importance": float(value),
                    "impact": "positive" if value > 0 else "negative"
                }
                for name, value in feature_importance
            ],
            "plot_image": f"data:image/png;base64,{plot_data}",
            "explanation_text": f"LIME explanation for {property_name} prediction of {composition}. "
                               f"Blue bars show features that increase the predicted value, "
                               f"red bars show features that decrease it."
        }
        
        # Save explanation data to JSON file if requested
        if save_results:
            try:
                explanation_filename = f"{clean_comp}_lime_{property_name}_{timestamp}.json"
                explanation_path = os.path.join(results_dir, explanation_filename)
                
                # Create a copy without the base64 image for JSON storage
                json_data = explanation_data.copy()
                del json_data['plot_image']  # Remove large base64 data
                json_data['saved_files'] = saved_files
                json_data['timestamp'] = timestamp
                
                with open(explanation_path, 'w') as f:
                    json.dump(json_data, f, indent=2, default=str)
                
                saved_files['explanation_path'] = explanation_path
                saved_files['explanation_filename'] = explanation_filename
                
                print(f"✅ LIME explanation saved: {explanation_path}")
                
            except Exception as e:
                print(f"⚠️ Could not save LIME explanation: {e}")
        
        # Add saved file information to the returned data
        if saved_files:
            explanation_data['saved_files'] = saved_files
        
        return convert_to_json_serializable(explanation_data)
    
    def get_expert_analysis(self, composition):
        """Get expert analysis for a composition using the LLM-powered analyzer."""
        print(f"🔍 Getting expert analysis for: {composition}")
        
        # Try to initialize expert analyzer if not already done
        if not self.expert_analyzer and self.is_trained and self.is_data_loaded:
            print("🔧 Expert analyzer not initialized, attempting to initialize now...")
            self._initialize_expert_analyzer()
        
        if not self.expert_analyzer:
            error_msg = 'Expert analyzer not available. Please ensure GROQ_API_KEY is set.'
            print(f"❌ {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'composition': composition
            }
        
        try:
            print("✅ Expert analyzer available, getting analysis...")
            result = self.expert_analyzer.get_expert_analysis_api(composition)
            print(f"✅ Expert analysis completed: {result.get('success', False)}")
            return result
        except Exception as e:
            error_msg = f'Error getting expert analysis: {str(e)}'
            print(f"❌ {error_msg}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': error_msg,
                'composition': composition
            }

    def get_expert_analysis_with_citations(self, composition):
        """Get enhanced expert analysis with supporting citations and exact text passages."""
        print(f"🔍 Getting enhanced expert analysis with citations for: {composition}")
        
        # Try to initialize expert analyzer if not already done
        if not self.expert_analyzer and self.is_trained and self.is_data_loaded:
            print("🔧 Expert analyzer not initialized, attempting to initialize now...")
            self._initialize_expert_analyzer()
        
        if not self.expert_analyzer:
            error_msg = 'Expert analyzer not available. Please ensure GROQ_API_KEY is set.'
            print(f"❌ {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'composition': composition
            }
        
        try:
            print("✅ Expert analyzer available, getting enhanced analysis with citations...")
            result = self.expert_analyzer.get_expert_analysis_with_citations_api(composition)
            print(f"✅ Enhanced expert analysis completed: {result.get('success', False)}")
            print(f"📚 Citations available: {result.get('citations_available', False)}")
            print(f"📄 Papers analyzed: {result.get('total_papers_analyzed', 0)}")
            return result
        except Exception as e:
            error_msg = f'Error getting enhanced expert analysis: {str(e)}'
            print(f"❌ {error_msg}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': error_msg,
                'composition': composition
            }