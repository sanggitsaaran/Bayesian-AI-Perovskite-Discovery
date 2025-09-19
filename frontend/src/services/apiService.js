/**
 * API Service for communicating with the Perovskite Prediction Backend
 */

import axios from 'axios';

// Configure axios defaults
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000, // 1 minute timeout for regular requests
  headers: {
    'Content-Type': 'application/json',
  },
});

// Create separate instance for long-running operations like training
const trainingApi = axios.create({
  baseURL: API_BASE_URL,
  timeout: 900000, // 15 minutes timeout for training operations
  headers: {
    'Content-Type': 'application/json',
  },
});

// Add request interceptor for logging
api.interceptors.request.use(
  (config) => {
    console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    console.error('API Request Error:', error);
    return Promise.reject(error);
  }
);

// Add response interceptor for error handling
api.interceptors.response.use(
  (response) => {
    console.log(`API Response: ${response.status} ${response.config.url}`);
    return response;
  },
  (error) => {
    console.error('API Response Error:', error.response?.data || error.message);
    return Promise.reject(error);
  }
);

// Add interceptors for training API
trainingApi.interceptors.request.use(
  (config) => {
    console.log(`Training API Request: ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    console.error('Training API Request Error:', error);
    return Promise.reject(error);
  }
);

trainingApi.interceptors.response.use(
  (response) => {
    console.log(`Training API Response: ${response.status} ${response.config.url}`);
    return response;
  },
  (error) => {
    console.error('Training API Response Error:', error.response?.data || error.message);
    return Promise.reject(error);
  }
);

export const apiService = {
  // Health and status endpoints
  async healthCheck() {
    const response = await api.get('/api/health');
    return response.data;
  },

  async getStatus() {
    const response = await api.get('/api/status');
    return response.data;
  },

  async getApiInfo() {
    const response = await api.get('/');
    return response.data;
  },

  // Prediction endpoints
  async predictSingle(composition, crystal_system = null, space_group = null) {
    const payload = {
      composition,
      ...(crystal_system && { crystal_system }),
      ...(space_group && { space_group })
    };
    
    const response = await api.post('/api/predict', payload);
    return response.data;
  },

  async predictBatch(compositions) {
    const response = await api.post('/api/predict/batch', { compositions });
    return response.data;
  },

  // Analysis endpoints
  async analyzeCompound(composition) {
    const response = await api.post('/api/analyze', { composition });
    return response.data;
  },

  async screenPolymorphs(composition, structures = null) {
    const payload = {
      composition,
      ...(structures && { structures })
    };
    
    const response = await api.post('/api/screen', payload);
    return response.data;
  },

  // Training endpoint
  // Training endpoint (uses longer timeout)
  async trainModels(data_path = null) {
    const payload = data_path ? { data_path } : {};
    const response = await trainingApi.post('/api/train', payload);
    return response.data;
  },

  // Expert analysis endpoint
  async getExpertAnalysis(composition) {
    const response = await api.post('/api/expert-analysis', {
      composition: composition
    });
    return response.data;
  },

  // Enhanced expert analysis with citations
  async getExpertAnalysisWithCitations(composition) {
    const response = await api.post('/api/expert-analysis-with-citations', {
      composition: composition
    });
    return response.data;
  },

  // Data endpoints
  async getAvailableElements() {
    const response = await api.get('/api/elements');
    return response.data;
  },

  async getTrainingSummary() {
    const response = await api.get('/api/training-summary');
    return response.data;
  },

  async getDatasetInfo() {
    const response = await api.get('/api/dataset-info');
    return response.data;
  }
};

// Utility functions for API error handling
export const handleApiError = (error) => {
  if (error.response) {
    // Server responded with error status
    const { status, data } = error.response;
    return {
      type: 'API_ERROR',
      status,
      message: data.message || data.error || 'Server error',
      details: data
    };
  } else if (error.request) {
    // Request was made but no response received
    return {
      type: 'NETWORK_ERROR',
      message: 'Network error - please check your connection and server status',
      details: error.request
    };
  } else {
    // Something else happened
    return {
      type: 'UNKNOWN_ERROR',
      message: error.message || 'Unknown error occurred',
      details: error
    };
  }
};

// Validation utilities
export const validateComposition = (composition) => {
  if (!composition || typeof composition !== 'string') {
    return { valid: false, error: 'Composition must be a non-empty string' };
  }

  // Basic format validation for ABC3 perovskites
  const parts = composition.trim().split(/\s+/);
  if (parts.length !== 3) {
    return { 
      valid: false, 
      error: 'Composition must have exactly 3 parts (e.g., "Ca1 Ti1 O3")' 
    };
  }

  // Check each part has element and number
  for (const part of parts) {
    if (!/^[A-Z][a-z]?\d+$/.test(part)) {
      return { 
        valid: false, 
        error: `Invalid format in "${part}". Use format like "Ca1", "Ti1", "O3"` 
      };
    }
  }

  return { valid: true };
};

export const formatPredictionResult = (result) => {
  // Handle nested response structure
  const data = result.analysis || result;
  
  if (!data || !data.predictions) {
    return null;
  }

  return {
    composition: data.composition,
    structure: {
      crystal_system: data.crystal_system,
      space_group: data.space_group
    },
    properties: {
      bandGap: {
        value: data.predictions.band_gap?.value || 0,
        uncertainty: data.predictions.band_gap?.uncertainty || 0,
        unit: data.predictions.band_gap?.unit || 'eV'
      },
      formationEnergy: {
        value: data.predictions.formation_energy?.value || 0,
        uncertainty: data.predictions.formation_energy?.uncertainty || 0,
        unit: data.predictions.formation_energy?.unit || 'eV/atom'
      },
      magnetization: {
        value: data.predictions.magnetization?.value || 0,
        uncertainty: data.predictions.magnetization?.uncertainty || 0,
        unit: data.predictions.magnetization?.unit || 'bohr'
      }
    },
    stability: data.stability || { is_stable: false, formation_energy: 0 },
    timestamp: data.timestamp || result.timestamp
  };
};

export default apiService;