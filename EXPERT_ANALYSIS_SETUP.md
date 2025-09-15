# Expert Analysis Setup Guide

## Overview
The expert analysis feature uses Groq's LLM API to provide detailed scientific interpretations of material predictions. This is an optional feature that enhances the basic prediction capabilities.

## Setup Instructions

### 1. Get a Groq API Key
1. Visit [https://console.groq.com/](https://console.groq.com/)
2. Create an account or sign in
3. Navigate to API Keys section
4. Create a new API key

### 2. Set Environment Variable
Add your API key as an environment variable:

#### Windows (PowerShell):
```powershell
$env:GROQ_API_KEY = "your_api_key_here"
```

#### Windows (Command Prompt):
```cmd
set GROQ_API_KEY=your_api_key_here
```

#### Linux/Mac:
```bash
export GROQ_API_KEY="your_api_key_here"
```

### 3. Install Required Package
```bash
pip install groq>=0.4.0
```

## Usage

### Backend
The expert analyzer is automatically initialized when the prediction service loads, if a valid API key is available.

### Frontend
- The expert analysis runs automatically after a successful material analysis
- You can also manually trigger expert analysis using the "Get Expert Analysis" button
- If the API key is not available, the system will continue with basic analysis only

## Features

### Expert Analysis Provides:
1. **Chemical Reasoning**: Why predicted properties make sense based on composition
2. **Dataset Comparison**: How the compound compares to similar materials
3. **Application Potential**: Recommended use cases based on properties
4. **Property Interpretation**: Scientific explanation of predicted values
5. **Synthesis Assessment**: Practical considerations for material synthesis

### Similar Compounds:
- Finds materials with same A-site, B-site, or X-site elements
- Displays property comparisons
- Shows similarity relationships

## Fallback Behavior
If expert analysis is not available:
- The system provides basic property interpretation
- Core functionality remains fully operational
- Users receive informative messages about feature availability

## API Endpoint
```
POST /api/expert-analysis
{
  "composition": "Ca1 Ti1 O3"
}
```

## Notes
- Expert analysis requires internet connection
- Response time depends on LLM API performance
- The feature gracefully degrades if unavailable
- No sensitive data is sent to external services beyond the composition string