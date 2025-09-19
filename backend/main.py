"""
Main Flask API Server
Provides REST API endpoints for the perovskite prediction service.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
import traceback
from datetime import datetime
import numpy as np
import logging
import json

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        load_dotenv(env_path)
        print("✅ Loaded environment variables from .env file")
        # Debug: Check if GROQ_API_KEY is loaded
        if os.getenv('GROQ_API_KEY'):
            print("✅ GROQ_API_KEY is available")
        else:
            print("❌ GROQ_API_KEY not found in environment")
    else:
        print(f"❌ .env file not found at {env_path}")
except ImportError:
    print("ℹ️ python-dotenv not installed. Using system environment variables only.")
    # Check system environment
    if os.getenv('GROQ_API_KEY'):
        print("✅ GROQ_API_KEY found in system environment")
    else:
        print("❌ GROQ_API_KEY not found in system environment")

# Add the backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from prediction_service import PerovskitePredictionService


def numpy_json_handler(obj):
    """Handle numpy types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# Custom jsonify function that handles numpy types
def safe_jsonify(data, *args, **kwargs):
    """Jsonify that handles numpy types."""
    return jsonify(json.loads(json.dumps(data, default=numpy_json_handler)))


# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize prediction service
DATA_PATH = os.path.join(os.path.dirname(__file__), 'abc3_data.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'perovskite_models.pkl')

prediction_service = PerovskitePredictionService(
    data_path=DATA_PATH,
    model_path=MODEL_PATH
)

# Try to load existing models and data at startup
if os.path.exists(MODEL_PATH):
    prediction_service.load_models(MODEL_PATH)
    print("✅ Pre-trained models loaded at startup")

# Load data for structure lookup and status information
if os.path.exists(DATA_PATH):
    prediction_service.data_processor.load_data(DATA_PATH)
    prediction_service.data_processor.clean_data()
    
    # Extract features if models are already trained (needed for LIME)
    if prediction_service.is_trained:
        try:
            print("🔧 Extracting features for LIME analysis...")
            prediction_service.data_processor.extract_compositional_features()
            prediction_service.data_processor.extract_structural_features(prediction_service.models.struct_encoder)
            prediction_service.data_processor.combine_features()  # This was missing!
            print("✅ Features extracted and combined for LIME analysis")
        except Exception as e:
            print(f"⚠️ Could not extract features: {e}")
            import traceback
            traceback.print_exc()
    
    prediction_service.is_data_loaded = True
    print("✅ Training data loaded at startup")
    
    # Initialize expert analyzer now that both models and data are loaded
    if prediction_service.is_trained:
        prediction_service._initialize_expert_analyzer()

# Global error handler
@app.errorhandler(Exception)
def handle_error(error):
    logger.error(f"Unhandled error: {str(error)}")
    logger.error(traceback.format_exc())
    return safe_jsonify({
        "error": "Internal server error",
        "message": str(error),
        "timestamp": datetime.now().isoformat()
    }), 500


# Handle 404 errors
@app.errorhandler(404)
def handle_404(error):
    """Handle 404 errors with helpful message."""
    return safe_jsonify({
        "error": "Endpoint not found",
        "message": f"The requested URL was not found. Available API endpoints start with /api/",
        "available_endpoints": [
            "/api/health", "/api/status", "/api/predict", "/api/predict/batch",
            "/api/analyze", "/api/screen", "/api/train", "/api/elements", "/api/dataset-info"
        ],
        "timestamp": datetime.now().isoformat()
    }), 404


# Handle frontend static file requests that shouldn't be served by backend
@app.route('/manifest.json')
@app.route('/favicon.ico')
@app.route('/static/<path:filename>')
def reject_frontend_requests(filename=None):
    """Reject frontend static file requests."""
    return safe_jsonify({
        "error": "Frontend file request",
        "message": "This endpoint serves API requests only. Frontend files should be served by the React development server on port 3000.",
        "timestamp": datetime.now().isoformat()
    }), 404


@app.route('/')
def home():
    """Home endpoint with API information."""
    return safe_jsonify({
        "name": "Perovskite Materials Prediction API",
        "version": "1.0.0",
        "description": "Advanced Bayesian framework for perovskite property prediction",
        "endpoints": {
            "GET /": "API information",
            "GET /api/health": "Service health check",
            "GET /api/status": "Service status",
            "POST /api/predict": "Single composition prediction",
            "POST /api/predict/batch": "Batch composition predictions",
            "POST /api/analyze": "Detailed compound analysis with LIME",
            "POST /api/screen": "Polymorph screening",
            "POST /api/explain": "LIME explanation for predictions",
            "POST /api/expert-analysis": "Expert analysis using LLM",
            "POST /api/expert-analysis-with-citations": "Enhanced expert analysis with supporting citations",
            "POST /api/train": "Train models",
            "GET /api/elements": "Available elements",
            "GET /api/results/<filename>": "Serve analysis result files",
            "GET /api/results/list": "List available result files"
        },
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    try:
        health_status = prediction_service.health_check()
        # Return 200 for ready/healthy status, 503 only for truly unhealthy
        if health_status["service_status"] in ["healthy", "ready"]:
            status_code = 200
        else:
            status_code = 503
        return safe_jsonify(health_status), status_code
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        return safe_jsonify({
            "service_status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }), 503


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get service status and capabilities."""
    try:
        status = prediction_service.get_status()
        status["timestamp"] = datetime.now().isoformat()
        return safe_jsonify(status)
    except Exception as e:
        return safe_jsonify({
            "error": "Failed to get status",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/predict', methods=['POST'])
def predict_single():
    """Predict properties for a single composition."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        crystal_system = data.get('crystal_system', None)
        space_group = data.get('space_group', None)
        
        # Make prediction
        result = prediction_service.predict_single(
            composition, crystal_system, space_group
        )
        
        result["timestamp"] = datetime.now().isoformat()
        return safe_jsonify(result)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Prediction error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during prediction",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """Predict properties for multiple compositions."""
    try:
        data = request.get_json()
        
        if not data or 'compositions' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'compositions' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        compositions = data['compositions']
        
        if not isinstance(compositions, list):
            return safe_jsonify({
                "error": "Invalid format",
                "message": "'compositions' must be a list",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        # Make batch predictions
        results = prediction_service.predict_batch(compositions)
        
        return safe_jsonify({
            "total_predictions": len(results),
            "results": results,
            "timestamp": datetime.now().isoformat()
        })
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Batch prediction error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during batch prediction",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/analyze', methods=['POST'])
def analyze_compound():
    """Perform detailed analysis of a compound."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        
        # Perform detailed analysis
        analysis = prediction_service.analyze_compound_detailed(composition)
        analysis["timestamp"] = datetime.now().isoformat()
        
        return safe_jsonify(analysis)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Analysis error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Analysis error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during analysis",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/screen', methods=['POST'])
def screen_polymorphs():
    """Screen multiple crystal structures for a composition."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        structures = data.get('structures', None)
        
        # Perform polymorph screening
        screening_results = prediction_service.screen_polymorphs(composition, structures)
        screening_results["timestamp"] = datetime.now().isoformat()
        
        return safe_jsonify(screening_results)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Screening error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Screening error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during screening",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/explain', methods=['POST'])
def explain_prediction():
    """Generate LIME explanation for a prediction."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        property_name = data.get('property', 'band_gap')  # Default to band_gap
        
        # Generate LIME explanation
        explanation = prediction_service.generate_lime_explanation(
            composition, 
            property_name=property_name
        )
        explanation["timestamp"] = datetime.now().isoformat()
        
        return safe_jsonify(explanation)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Explanation error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during explanation",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/expert-analysis', methods=['POST'])
def get_expert_analysis():
    """Get expert analysis for a composition using LLM."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        
        # Get expert analysis
        analysis = prediction_service.get_expert_analysis(composition)
        analysis["timestamp"] = datetime.now().isoformat()
        
        return safe_jsonify(analysis)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Expert analysis error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Expert analysis error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during expert analysis",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/expert-analysis-with-citations', methods=['POST'])
def get_expert_analysis_with_citations():
    """Get enhanced expert analysis with supporting citations and exact text passages."""
    try:
        data = request.get_json()
        
        if not data or 'composition' not in data:
            return safe_jsonify({
                "error": "Missing required field",
                "message": "Request must include 'composition' field",
                "timestamp": datetime.now().isoformat()
            }), 400
        
        composition = data['composition']
        
        # Get enhanced expert analysis with citations
        analysis = prediction_service.get_expert_analysis_with_citations(composition)
        analysis["timestamp"] = datetime.now().isoformat()
        
        return safe_jsonify(analysis)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Expert analysis with citations error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Expert analysis with citations error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during enhanced expert analysis",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/train', methods=['POST'])
def train_models():
    """Train models from scratch."""
    try:
        data = request.get_json() or {}
        data_path = data.get('data_path', None)
        
        logger.info("Starting model training...")
        
        # Train models
        training_summary = prediction_service.train_models(data_path)
        training_summary["timestamp"] = datetime.now().isoformat()
        
        logger.info("Model training completed successfully")
        return safe_jsonify(training_summary)
        
    except ValueError as e:
        return safe_jsonify({
            "error": "Training error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 400
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        return safe_jsonify({
            "error": "Internal error during training",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/elements', methods=['GET'])
def get_available_elements():
    """Get available elements for each site."""
    try:
        elements = prediction_service.get_available_elements()
        elements["timestamp"] = datetime.now().isoformat()
        return safe_jsonify(elements)
    except Exception as e:
        logger.error(f"Error getting elements: {str(e)}")
        return safe_jsonify({
            "error": "Internal error getting elements",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/training-summary', methods=['GET'])
def get_training_summary():
    """Get training summary and model performance."""
    try:
        summary = prediction_service.get_training_summary()
        summary["timestamp"] = datetime.now().isoformat()
        return safe_jsonify(summary)
    except Exception as e:
        logger.error(f"Error getting training summary: {str(e)}")
        return safe_jsonify({
            "error": "Internal error getting training summary",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/results/<path:filename>')
def serve_results_file(filename):
    """Serve analysis result files (LIME plots, etc.)."""
    try:
        results_dir = os.path.join(os.path.dirname(__file__), 'results')
        return send_from_directory(results_dir, filename)
    except Exception as e:
        logger.error(f"Error serving results file {filename}: {str(e)}")
        return safe_jsonify({
            "error": "File not found",
            "message": f"Could not serve file {filename}",
            "timestamp": datetime.now().isoformat()
        }), 404


@app.route('/api/results/list', methods=['GET'])
def list_results_files():
    """List available analysis result files."""
    try:
        results_dir = os.path.join(os.path.dirname(__file__), 'results')
        
        if not os.path.exists(results_dir):
            return safe_jsonify({
                "files": [],
                "total_files": 0,
                "timestamp": datetime.now().isoformat()
            })
        
        files = []
        for root, dirs, filenames in os.walk(results_dir):
            for filename in filenames:
                if filename.endswith(('.png', '.json', '.txt')):
                    file_path = os.path.join(root, filename)
                    relative_path = os.path.relpath(file_path, results_dir).replace('\\', '/')
                    file_info = {
                        "filename": filename,
                        "path": relative_path,
                        "type": filename.split('.')[-1],
                        "size": os.path.getsize(file_path),
                        "modified": datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
                    }
                    files.append(file_info)
        
        return safe_jsonify({
            "files": files,
            "total_files": len(files),
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error listing results files: {str(e)}")
        return safe_jsonify({
            "error": "Internal error listing files",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


# Utility endpoint for serving the dataset info
@app.route('/api/dataset-info', methods=['GET'])
def get_dataset_info():
    """Get information about the dataset."""
    try:
        if not os.path.exists(DATA_PATH):
            return safe_jsonify({
                "error": "Dataset not found",
                "message": f"Dataset file not found at {DATA_PATH}",
                "timestamp": datetime.now().isoformat()
            }), 404
        
        # Basic dataset info
        import pandas as pd
        df = pd.read_csv(DATA_PATH)
        
        info = {
            "dataset_path": DATA_PATH,
            "total_entries": len(df),
            "columns": list(df.columns),
            "composition_examples": df['composition'].head(10).tolist() if 'composition' in df.columns else [],
            "crystal_systems": df['crystal_system'].unique().tolist() if 'crystal_system' in df.columns else [],
            "space_groups_count": len(df['space_group'].unique()) if 'space_group' in df.columns else 0,
            "timestamp": datetime.now().isoformat()
        }
        
        return safe_jsonify(info)
        
    except Exception as e:
        logger.error(f"Error getting dataset info: {str(e)}")
        return safe_jsonify({
            "error": "Internal error getting dataset info",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


if __name__ == '__main__':
    print("🚀 Starting Perovskite Prediction API Server...")
    print(f"📂 Data path: {DATA_PATH}")
    print(f"🤖 Model path: {MODEL_PATH}")
    
    # Check if data file exists
    if not os.path.exists(DATA_PATH):
        print(f"⚠️  Warning: Dataset not found at {DATA_PATH}")
        print("   Models can still be loaded if available, but training will require the dataset.")
    
    # Start the Flask development server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
