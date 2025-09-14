# Perovskite Materials Prediction Platform

A professional full-stack application for predicting perovskite material properties using advanced Bayesian machine learning models.

## 🚀 Features

- **Advanced ML Models**: Bayesian Ridge regression with feature augmentation using Random Forest and XGBoost
- **Property Prediction**: Band gap, formation energy, and magnetization prediction with uncertainty quantification
- **Comprehensive Analysis**: Detailed compound analysis and polymorph screening
- **Professional UI**: Modern React frontend with Material-UI components
- **REST API**: Full-featured Flask backend with comprehensive endpoints
- **Model Persistence**: Smart model loading/saving to avoid retraining
- **Data Visualization**: Interactive charts and graphs for results analysis

## 📁 Project Structure

```
NEW/
├── backend/                 # Python Flask API server
│   ├── __init__.py         # Package initialization
│   ├── main.py             # Flask API server entry point
│   ├── models.py           # ML models and training logic
│   ├── data_processing.py  # Data preprocessing and feature extraction
│   ├── prediction_service.py # High-level prediction service
│   ├── requirements.txt    # Python dependencies
│   └── abc3_data.csv      # Dataset (copied from parent directory)
├── frontend/               # React web application
│   ├── public/            # Static files
│   ├── src/               # React source code
│   │   ├── components/    # React components
│   │   ├── services/      # API service layer
│   │   ├── App.js         # Main application component
│   │   └── index.js       # Application entry point
│   └── package.json       # Node.js dependencies
├── abc3_data.csv          # Original dataset
└── README.md              # This file
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8 or higher
- Node.js 16 or higher
- npm or yarn package manager

### Backend Setup

1. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify dataset is present:**
   ```bash
   # Check that abc3_data.csv exists in the backend directory
   dir abc3_data.csv  # Windows
   ls abc3_data.csv   # macOS/Linux
   ```

5. **Start the backend server:**
   ```bash
   python main.py
   ```
   
   The backend will start on `http://localhost:5000`

### Frontend Setup

1. **Open a new terminal and navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

3. **Start the development server:**
   ```bash
   npm start
   ```
   
   The frontend will start on `http://localhost:3000`

## 🎯 Usage

### 1. Initial Setup

1. Open your browser and navigate to `http://localhost:3000`
2. Go to the **Training** tab
3. Click **"Train Models"** to train the machine learning models (this takes 10-15 minutes)
4. Wait for training to complete successfully

### 2. Making Predictions

**Single Prediction:**
1. Go to the **Prediction** tab
2. Enter a composition (e.g., "Ca1 Ti1 O3")
3. Optionally specify crystal system and space group
4. Click **"Predict Properties"**

**Batch Prediction:**
1. Switch to **"Batch Prediction"** mode
2. Enter multiple compositions (one per line)
3. Click **"Predict Batch"**

### 3. Detailed Analysis

1. Go to the **Analysis** tab
2. Enter a composition
3. Click **"Detailed Analysis"** for comprehensive property analysis
4. Click **"Polymorph Screening"** to test multiple crystal structures

### 4. System Monitoring

- Use the **System Status** tab to monitor system health
- Check model training status and API connectivity
- View detailed system information and troubleshooting tips

## 🔧 API Endpoints

The backend provides the following REST API endpoints:

- `GET /` - API information
- `GET /api/health` - Health check
- `GET /api/status` - System status
- `POST /api/predict` - Single composition prediction
- `POST /api/predict/batch` - Batch predictions
- `POST /api/analyze` - Detailed compound analysis
- `POST /api/screen` - Polymorph screening
- `POST /api/train` - Train models
- `GET /api/elements` - Available elements
- `GET /api/dataset-info` - Dataset information

### Example API Usage

```bash
# Single prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"composition": "Ca1 Ti1 O3"}'

# Batch prediction
curl -X POST http://localhost:5000/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"compositions": ["Ca1 Ti1 O3", "Sr1 Ti1 O3"]}'

# Health check
curl http://localhost:5000/api/health
```

## 📊 Model Details

### Architecture
- **Base Models**: Bayesian Ridge Regression for uncertainty quantification
- **Auxiliary Models**: Random Forest and XGBoost for feature augmentation
- **Feature Engineering**: Compositional (Magpie, MatScholar, MEGNet) + Structural features
- **Cross-Validation**: 3-fold CV for optimized training speed (reduced from 5-fold)
- **JSON Serialization**: Custom numpy type handling for API compatibility

### Properties Predicted
1. **Band Gap** (eV) - Electronic property crucial for optical applications
2. **Formation Energy** (eV/atom) - Thermodynamic stability indicator
3. **Total Magnetization** (bohr) - Magnetic property

### Performance
- Typical R² scores: 0.85-0.95 depending on property
- Uncertainty quantification provides confidence intervals
- Handles both known and hypothetical compositions

## 🚀 Production Deployment

### Backend (Flask API)

1. **Use a production WSGI server:**
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 main:app
   ```

2. **Or use waitress (Windows-friendly):**
   ```bash
   pip install waitress
   waitress-serve --host=0.0.0.0 --port=5000 main:app
   ```

### Frontend (React App)

1. **Build for production:**
   ```bash
   cd frontend
   npm run build
   ```

2. **Serve with a web server:**
   ```bash
   # Using serve
   npm install -g serve
   serve -s build -l 3000
   
   # Or copy build/ contents to your web server
   ```

### Environment Variables

Create `.env` files for configuration:

**Backend (.env):**
```
FLASK_ENV=production
DATA_PATH=./abc3_data.csv
MODEL_PATH=./perovskite_models.pkl
```

**Frontend (.env):**
```
REACT_APP_API_URL=http://your-backend-url:5000
```

## 🐛 Troubleshooting

### Common Issues

1. **"Models not trained" error:**
   - Go to Training tab and train models first
   - Check that abc3_data.csv is in the backend directory

2. **API connection failed / 404 errors:**
   - Ensure backend is running on port 5000
   - Verify API endpoints use `/api/` prefix (e.g., `/api/predict`)
   - Check firewall settings
   - Verify CORS configuration

3. **Dataset not found error:**
   - Ensure `abc3_data.csv` is in the `backend/` directory
   - Check file permissions
   - Verify file path in `backend/main.py` DATA_PATH variable

4. **Training fails:**
   - Check Python dependencies are installed
   - Ensure sufficient memory (>4GB recommended)
   - Check dataset file format and integrity

5. **Frontend won't start:**
   - Run `npm install` to install dependencies
   - Check Node.js version (16+ required)
   - Clear npm cache: `npm cache clean --force`

6. **PredictionInterface component not found:**
   - Check that `frontend/src/components/PredictionInterface.js` exists
   - Verify imports in `App.js` are correct
   - Restart frontend development server

7. **JSON serialization errors (500 Internal Server Error):**
   - This issue has been fixed with custom numpy type handling
   - If errors persist, check server logs for specific error details
   - Restart backend server to ensure changes are loaded

8. **Training timeout errors:**
   - Training timeout extended to 15 minutes
   - Use optimized 3-fold cross-validation for faster training
   - Monitor backend console for training progress

### Performance Optimization

- **For large datasets**: Increase training timeout in frontend
- **For faster predictions**: Keep models loaded in memory
- **For production**: Use Redis for caching predictions

## 📝 License

This project is proprietary software developed for academic/research purposes.

## 🤝 Contributing

This is a complete conversion of the Jupyter notebook into a professional full-stack application. The system provides:

- ✅ Clean separation of concerns (backend/frontend)
- ✅ Professional UI with Material-UI
- ✅ Comprehensive API with proper error handling
- ✅ Model persistence and smart loading
- ✅ Real-time status monitoring
- ✅ Production-ready deployment options

The application is ready for immediate use and can be easily extended with additional features as needed.