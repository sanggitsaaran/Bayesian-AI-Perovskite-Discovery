# 🧪 Data-Driven Material Modelling (DDMM)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Material UI](https://img.shields.io/badge/Material--UI-0081CB?style=for-the-badge&logo=material-ui&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

**Advanced Perovskite Materials Prediction Platform using Bayesian Machine Learning**

*Predicting material properties with uncertainty quantification and expert AI analysis*

[🚀 Quick Start](#-installation--setup) • [📖 Documentation](#-usage) • [🔬 Features](#-features) • [🤖 API](#-api-endpoints)

</div>

---

## 🌟 Features

### 🧠 **Advanced Machine Learning**
- **Bayesian Ridge Regression** with uncertainty quantification
- **Ensemble Methods**: Random Forest + XGBoost for feature augmentation
- **Cross-Validation**: Optimized 3-fold CV for faster training
- **Feature Engineering**: Magpie, MatScholar, MEGNet compositional + structural features

### 🔬 **Advanced Material Analysis**
- **Property Prediction**: Band gap, formation energy, magnetization with uncertainty quantification
- **Background LIME Analysis**: Feature importance analysis saved locally (non-blocking)
- **Expert AI Analysis**: Compound-focused scientific interpretation using GROQ API with dual-source research
- **Polymorph Screening**: Multiple crystal structure analysis
- **Research Integration**: 5 local PDFs + 11 curated research papers for comprehensive validation
- **Intelligent Reasoning**: Chemical bonding analysis, electronic structure interpretation
- **Dataset Contextualization**: Percentile rankings, similar compounds, and benchmark comparisons
- **Structured Analysis**: Bullet-point format for clarity and professional presentation

### 💻 **Modern Interface**
- **React Frontend**: Professional Material-UI components
- **Real-time Analysis**: Live prediction with instant feedback
- **Interactive Visualizations**: Charts, tables, and expert insights
- **Responsive Design**: Works on desktop, tablet, and mobile

### 🚀 **Production Ready**
- **REST API**: Comprehensive Flask backend
- **Model Persistence**: Smart loading/saving to avoid retraining
- **Error Handling**: Robust error management and logging
- **Scalable Architecture**: Modular design for easy extension

## 🏗️ **System Architecture**

```mermaid
graph TB
    A[React Frontend] --> B[Flask API]
    B --> C[Prediction Service]
    C --> D[ML Models]
    C --> E[Data Processor]
    C --> F[Expert Analyzer]
    F --> G[GROQ LLM]
    F --> H[Local PDF Database]
    F --> I[Research Paper Database]
    H --> J[5 Scientific PDFs]
    I --> K[11 Curated Papers]
    D --> L[Bayesian Ridge]
    D --> M[Random Forest]
    D --> N[XGBoost]
    E --> O[Feature Extractors]
    O --> P[Magpie]
    O --> Q[MatScholar]
    O --> R[MEGNet]
```

## 📁 Project Structure

```
NEW/
├── backend/                 # Python Flask API server
│   ├── __init__.py         # Package initialization
│   ├── main.py             # Flask API server entry point
│   ├── models.py           # ML models and training logic
│   ├── data_processing.py  # Data preprocessing and feature extraction
│   ├── prediction_service.py # High-level prediction service
│   ├── expert_analyzer.py  # Advanced compound analysis with research integration
│   ├── Reference/          # Local PDF database (5 scientific papers)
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
├── tests/                  # Testing and validation files
├── abc3_data.csv          # Original dataset
└── README.md              # This file
```

## 🛠️ Installation & Setup

For local development, copy `.env.development.example` to `.env.development` and adjust the paths and API URL for your machine. The template uses shell exports. In Bash, run `source .env.development` from the repository root in each terminal that needs the settings.

### 📋 **Prerequisites**

- ![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white) Python 3.8 or higher
- ![Node.js](https://img.shields.io/badge/Node.js-16+-339933?style=flat&logo=node.js&logoColor=white) Node.js 16 or higher
- ![npm](https://img.shields.io/badge/npm-latest-CB3837?style=flat&logo=npm&logoColor=white) npm or yarn package manager

### ⚙️ **Backend Setup**

```bash
# 1. Navigate to backend directory
cd backend

# 2. Create virtual environment (recommended)
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the server
python main.py
```

**Backend will start on** `http://localhost:5000` 🚀

### 🎨 **Frontend Setup**

```bash
# 1. Open new terminal, navigate to frontend
cd frontend

# 2. Install dependencies
npm install

# 3. Start development server
npm start
```

**Frontend will start on** `http://localhost:3000` 🎨

### 🔧 **Quick Start Commands**

```bash
# Full system startup (run each in separate terminals)
cd backend && python main.py     # Terminal 1
cd frontend && npm start         # Terminal 2
```

## 🎯 Usage

### 🏁 **Initial Setup**

1. **Open browser** → `http://localhost:3000`
2. **Training Tab** → Click **"Train Models"** (10-15 minutes)
3. **Wait for completion** ✅

### 🔮 **Making Predictions**

#### **Single Prediction**
```
📍 Prediction Tab → Enter "Ca1 Ti1 O3" → Predict Properties
```

*Note: Batch prediction mode has been removed for simplified interface*

### 🔬 **Advanced Analysis**

#### **Detailed Analysis**
- **Property Predictions** with uncertainty quantification
- **Background LIME Analysis** automatically saved to backend/results/lime_analysis/
- **Expert AI Analysis** with GROQ-powered scientific interpretation

#### **Expert Analysis Features**
- 🧬 **Compound-Focused Analysis**: Detailed analysis of specific perovskite compositions
- 📊 **Machine Learning Integration**: ML predictions with dataset context and percentile rankings
- � **Research Validation**: Dual-source system with 5 local PDFs + 11 curated research papers
- ⚛️ **Property Interpretation**: Electronic structure, formation mechanisms, magnetic behavior
- 🎯 **Application Assessment**: Specific use cases and performance expectations
- ⚗️ **Synthesis Insights**: Processing methods, stability analysis, and practical considerations
- 📋 **Structured Format**: Professional bullet-point analysis for clarity

### 📈 **System Monitoring**
- **System Status Tab** → Monitor health, training status, API connectivity

## 🤖 API Endpoints

<details>
<summary><b>📡 Complete API Reference</b></summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API information |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/status` | System status |
| `POST` | `/api/predict` | Single composition prediction |
| `POST` | `/api/analyze` | Detailed analysis with LIME |
| `POST` | `/api/expert-analysis` | Expert AI analysis |
| `POST` | `/api/screen` | Polymorph screening |
| `POST` | `/api/explain` | LIME explanation |
| `POST` | `/api/train` | Train models |
| `GET` | `/api/elements` | Available elements |
| `GET` | `/api/results/<filename>` | Serve result files |
| `GET` | `/api/results/list` | List result files |

</details>

### 💡 **Example API Usage**

```bash
# Single prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"composition": "Ca1 Ti1 O3"}'

# Expert analysis
curl -X POST http://localhost:5000/api/expert-analysis \
  -H "Content-Type: application/json" \
  -d '{"composition": "Ca1 Ti1 O3"}'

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

## 🔬 Expert Analysis System

### 🧠 **Compound-Focused Analysis Architecture**
The expert analysis system provides detailed scientific interpretation of perovskite compounds using a dual-source research approach:

#### **🎯 Analysis Format**
- **Title**: "Detailed Analysis of [Compound] Perovskite"
- **Section 1**: Chemical Composition and Structure Analysis
- **Section 2**: Machine Learning Prediction Analysis  
- **Section 3**: Comprehensive Property Assessment
- **Format**: Professional bullet-point structure for clarity

#### **📚 Dual-Source Research Integration**
1. **Local PDF Database**: 5 scientific papers in `backend/Reference/`
   - High-quality research papers on perovskite materials
   - Automatically extracted and processed for relevant content
   - Used for detailed property validation and synthesis insights

2. **Curated Research Database**: 11 manually selected research papers
   - Comprehensive coverage of perovskite properties and applications
   - Integrated as supporting evidence throughout the analysis
   - Provides broad context and comparative data

#### **🔍 Analysis Features**
- **ML Prediction Focus**: ML predictions as primary content with dataset context
- **Research Integration**: Research findings woven throughout (not separate sections)
- **Uncertainty Analysis**: Dataset percentiles, similar compounds, reliability assessment
- **Practical Insights**: Applications, synthesis methods, processing considerations
- **Scientific Rigor**: First-principles reasoning with research validation

#### **💡 Key Improvements Over Literature Review**
- **Primary Subject**: The specific compound being analyzed (not paper summaries)
- **Supporting Evidence**: Research findings integrated naturally throughout
- **Practical Focus**: Real-world applications and synthesis insights
- **Structured Format**: Clear bullet points for professional presentation
- **Scientific Depth**: Maintains rigor while focusing on compound properties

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

6. **LIME analysis not visible:**
   - LIME analysis now runs in background and saves to backend/results/lime_analysis/
   - Check backend console for LIME generation progress
   - Files are saved automatically after each prediction

7. **Expert analysis fails:**
   - Ensure GROQ_API_KEY environment variable is set
   - Check internet connectivity for GROQ API access
   - Verify API key is valid and has sufficient credits
   - Ensure Reference/ folder contains PDF files for local research database

8. **Research integration issues:**
   - Check that backend/Reference/ folder contains the 5 PDF research papers
   - Verify PDF files are readable (not corrupted)
   - Check that expert_analyzer.py can access the research paper database
   - Monitor backend console for PDF processing errors

8. **JSON serialization errors (500 Internal Server Error):**
   - This issue has been fixed with custom numpy type handling
   - If errors persist, check server logs for specific error details
   - Restart backend server to ensure changes are loaded

9. **Training timeout errors:**
   - Training timeout extended to 15 minutes
   - Use optimized 3-fold cross-validation for faster training
   - Monitor backend console for training progress

10. **Research analysis quality issues:**
    - System now uses compound-focused analysis instead of literature review format
    - Analysis integrates research findings as supporting evidence
    - Structured bullet-point format provides clear, professional insights
    - If analysis seems incomplete, check GROQ API response limits and token usage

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
