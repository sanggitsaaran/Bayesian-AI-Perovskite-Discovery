import React, { useState, useEffect } from 'react';
import {
  Paper,
  Typography,
  Grid,
  Button,
  Box,
  Card,
  CardContent,
  CircularProgress,
  Alert,
  LinearProgress,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Chip,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  List,
  ListItem,
  ListItemText,
  ListItemIcon
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  ModelTraining as TrainingIcon,
  CheckCircle as CheckCircleIcon,
  Cancel as CancelIcon,
  Info as InfoIcon,
  Analytics as AnalyticsIcon,
  Speed as SpeedIcon
} from '@mui/icons-material';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { toast } from 'react-toastify';

import { apiService, handleApiError } from '../services/apiService';

const TrainingInterface = ({ systemStatus, onTrainingComplete }) => {
  const [training, setTraining] = useState(false);
  const [trainingSummary, setTrainingSummary] = useState(null);
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [elements, setElements] = useState(null);
  const [error, setError] = useState(null);
  const [loadingInfo, setLoadingInfo] = useState(false);

  useEffect(() => {
    loadDatasetInfo();
    loadElements();
    if (systemStatus?.is_trained) {
      loadTrainingSummary();
    }
  }, [systemStatus]);

  const loadDatasetInfo = async () => {
    try {
      setLoadingInfo(true);
      const info = await apiService.getDatasetInfo();
      setDatasetInfo(info);
    } catch (err) {
      console.error('Failed to load dataset info:', err);
    } finally {
      setLoadingInfo(false);
    }
  };

  const loadElements = async () => {
    try {
      const elementsData = await apiService.getAvailableElements();
      // Handle both direct response and nested response  
      const elementsResponse = elementsData.elements || elementsData;
      setElements(elementsResponse);
    } catch (err) {
      console.error('Failed to load elements:', err);
    }
  };

  const loadTrainingSummary = async () => {
    try {
      const summary = await apiService.getTrainingSummary();
      setTrainingSummary(summary);
    } catch (err) {
      console.error('Failed to load training summary:', err);
    }
  };

  const handleTrainModels = async () => {
    setTraining(true);
    setError(null);

    try {
      toast.info('Starting model training... This may take 10-15 minutes for complete training.', {
        autoClose: 8000
      });
      const result = await apiService.trainModels();
      setTrainingSummary(result);
      toast.success('Model training completed successfully!');
      
      // Notify parent component
      if (onTrainingComplete) {
        onTrainingComplete();
      }
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo.message);
      if (errorInfo.type === 'NETWORK_ERROR' && errorInfo.message.includes('timeout')) {
        toast.error('Training timed out. Please try again or check server logs.', { autoClose: 10000 });
      } else {
        toast.error(`Training failed: ${errorInfo.message}`);
      }
    } finally {
      setTraining(false);
    }
  };

  const formatValue = (value, decimals = 4) => {
    if (typeof value !== 'number') return 'N/A';
    return value.toFixed(decimals);
  };

  const getModelStatusChip = (isModelsTrained) => {
    return (
      <Chip
        label={isModelsTrained ? 'Trained' : 'Not Trained'}
        color={isModelsTrained ? 'success' : 'warning'}
        icon={isModelsTrained ? <CheckCircleIcon /> : <CancelIcon />}
        size="small"
      />
    );
  };

  const isDatasetAvailable = datasetInfo && !datasetInfo.error;

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Model Training
      </Typography>
      <Typography variant="body1" color="text.secondary" paragraph>
        Train machine learning models on the perovskite dataset using Bayesian ridge regression with auxiliary models.
      </Typography>

      <Grid container spacing={3}>
        {/* Training Controls */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                <TrainingIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                Training Controls
              </Typography>

              <Box sx={{ mb: 2 }}>
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  Current Status:
                </Typography>
                {getModelStatusChip(systemStatus?.is_trained)}
              </Box>

              {!isDatasetAvailable && (
                <Alert severity="error" sx={{ mb: 2 }}>
                  Dataset not available. Please ensure abc3_data.csv is in the correct location.
                </Alert>
              )}

              <Button
                variant="contained"
                fullWidth
                onClick={handleTrainModels}
                disabled={training || !isDatasetAvailable}
                startIcon={training ? <CircularProgress size={20} /> : <TrainingIcon />}
                sx={{ mb: 2 }}
              >
                {training ? 'Training Models...' : 'Train Models'}
              </Button>

              {training && (
                <Box sx={{ mb: 2 }}>
                  <Typography variant="body2" gutterBottom>
                    Training in progress...
                  </Typography>
                  <LinearProgress />
                  <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                    This process may take 5-10 minutes depending on dataset size.
                  </Typography>
                </Box>
              )}

              {error && (
                <Alert severity="error" sx={{ mb: 2 }}>
                  {error}
                </Alert>
              )}

              {systemStatus?.is_trained && (
                <Alert severity="success">
                  Models are trained and ready for predictions!
                </Alert>
              )}
            </CardContent>
          </Card>

          {/* Dataset Information */}
          {datasetInfo && (
            <Card sx={{ mt: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <AnalyticsIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Dataset Information
                </Typography>

                {loadingInfo ? (
                  <CircularProgress size={24} />
                ) : (
                  <List dense>
                    <ListItem>
                      <ListItemText
                        primary="Total Entries"
                        secondary={datasetInfo.total_entries?.toLocaleString() || 'N/A'}
                      />
                    </ListItem>
                    <ListItem>
                      <ListItemText
                        primary="Crystal Systems"
                        secondary={datasetInfo.crystal_systems?.length || 'N/A'}
                      />
                    </ListItem>
                    <ListItem>
                      <ListItemText
                        primary="Space Groups"
                        secondary={datasetInfo.space_groups_count || 'N/A'}
                      />
                    </ListItem>
                  </List>
                )}

                {datasetInfo.composition_examples && (
                  <Box sx={{ mt: 2 }}>
                    <Typography variant="body2" gutterBottom>
                      Example Compositions:
                    </Typography>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                      {datasetInfo.composition_examples.slice(0, 5).map((comp, index) => (
                        <Chip key={index} label={comp} size="small" variant="outlined" />
                      ))}
                    </Box>
                  </Box>
                )}
              </CardContent>
            </Card>
          )}
        </Grid>

        {/* Training Results */}
        <Grid item xs={12} md={8}>
          {trainingSummary && (
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <SpeedIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Training Results
                </Typography>

                {/* Model Performance */}
                {trainingSummary.model_info?.cv_results && (
                  <Box sx={{ mb: 3 }}>
                    <Typography variant="subtitle1" gutterBottom>
                      Cross-Validation Performance
                    </Typography>
                    <TableContainer>
                      <Table size="small">
                        <TableHead>
                          <TableRow>
                            <TableCell>Property</TableCell>
                            <TableCell align="right">R² Score</TableCell>
                            <TableCell align="right">RMSE</TableCell>
                            <TableCell align="right">R² Std</TableCell>
                            <TableCell align="right">RMSE Std</TableCell>
                          </TableRow>
                        </TableHead>
                        <TableBody>
                          {Object.entries(trainingSummary.model_info.cv_results).map(([property, results]) => (
                            <TableRow key={property}>
                              <TableCell>{property}</TableCell>
                              <TableCell align="right">
                                <Chip
                                  label={formatValue(results.test_r2_mean)}
                                  color={results.test_r2_mean > 0.8 ? 'success' : results.test_r2_mean > 0.6 ? 'warning' : 'error'}
                                  size="small"
                                />
                              </TableCell>
                              <TableCell align="right">{formatValue(results.test_rmse_mean)}</TableCell>
                              <TableCell align="right">{formatValue(results.test_r2_std)}</TableCell>
                              <TableCell align="right">{formatValue(results.test_rmse_std)}</TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </TableContainer>
                  </Box>
                )}

                {/* Data Information */}
                {trainingSummary.data_info && (
                  <Box sx={{ mb: 3 }}>
                    <Typography variant="subtitle1" gutterBottom>
                      Training Data Summary
                    </Typography>
                    <Grid container spacing={2}>
                      <Grid item xs={6} md={3}>
                        <Paper sx={{ p: 2, textAlign: 'center' }}>
                          <Typography variant="h4" color="primary">
                            {trainingSummary.data_info.total_samples?.toLocaleString() || 'N/A'}
                          </Typography>
                          <Typography variant="body2">
                            Training Samples
                          </Typography>
                        </Paper>
                      </Grid>
                      <Grid item xs={6} md={3}>
                        <Paper sx={{ p: 2, textAlign: 'center' }}>
                          <Typography variant="h4" color="primary">
                            {trainingSummary.data_info.feature_count || '500+'}
                          </Typography>
                          <Typography variant="body2">
                            Features
                          </Typography>
                        </Paper>
                      </Grid>
                      <Grid item xs={6} md={3}>
                        <Paper sx={{ p: 2, textAlign: 'center' }}>
                          <Typography variant="h4" color="primary">
                            {trainingSummary.model_info?.properties?.length || 'N/A'}
                          </Typography>
                          <Typography variant="body2">
                            Properties
                          </Typography>
                        </Paper>
                      </Grid>
                      <Grid item xs={6} md={3}>
                        <Paper sx={{ p: 2, textAlign: 'center' }}>
                          <Typography variant="h4" color="primary">
                            {elements ? Object.keys(elements).filter(key => Array.isArray(elements[key])).length : 'N/A'}
                          </Typography>
                          <Typography variant="body2">
                            Site Types
                          </Typography>
                        </Paper>
                      </Grid>
                    </Grid>
                  </Box>
                )}

                {/* Available Elements */}
                {elements && (
                  <Box>
                    <Typography variant="subtitle1" gutterBottom>
                      Available Elements by Site
                    </Typography>
                    <Grid container spacing={2}>
                      {Object.entries(elements)
                        .filter(([site, elemList]) => Array.isArray(elemList))
                        .map(([site, elementsList]) => (
                        <Grid item xs={12} md={4} key={site}>
                          <Paper sx={{ p: 2 }}>
                            <Typography variant="subtitle2" gutterBottom>
                              {site.replace('_', ' ').toUpperCase()} Site ({elementsList.length} elements)
                            </Typography>
                            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                              {elementsList.slice(0, 10).map((element) => (
                                <Chip key={element} label={element} size="small" variant="outlined" />
                              ))}
                              {elementsList.length > 10 && (
                                <Chip label={`+${elementsList.length - 10} more`} size="small" />
                              )}
                            </Box>
                          </Paper>
                        </Grid>
                      ))}
                    </Grid>
                  </Box>
                )}
              </CardContent>
            </Card>
          )}
        </Grid>
      </Grid>

      {/* Help and Information */}
      <Box sx={{ mt: 3 }}>
        <Accordion>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography variant="h6">
              <InfoIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              Training Process Information
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Typography variant="subtitle1" gutterBottom>
              Training Pipeline:
            </Typography>
            
            {/* DDMM Preprocessing Image */}
            <Box sx={{ mb: 3 }}>
              <Accordion>
                <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                  <Typography variant="subtitle2">
                    📊 View Data-Driven Material Modelling (DDMM) Preprocessing Workflow
                  </Typography>
                </AccordionSummary>
                <AccordionDetails>
                  <Box sx={{ textAlign: 'center' }}>
                    <img 
                      src="/ddmm-preprocessing.png" 
                      alt="DDMM Preprocessing Workflow" 
                      style={{ 
                        maxWidth: '100%', 
                        height: 'auto',
                        border: '1px solid #ddd',
                        borderRadius: '8px',
                        boxShadow: '0 2px 8px rgba(0,0,0,0.1)'
                      }} 
                    />
                    <Typography variant="caption" display="block" sx={{ mt: 1, color: 'text.secondary' }}>
                      DDMM Preprocessing: Data cleaning, feature extraction, and model preparation workflow
                    </Typography>
                  </Box>
                </AccordionDetails>
              </Accordion>
            </Box>
            
            <List dense>
              <ListItem>
                <ListItemIcon>
                  <CheckCircleIcon color="primary" />
                </ListItemIcon>
                <ListItemText 
                  primary="Data Preprocessing" 
                  secondary="Clean data, extract compositional and structural features"
                />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <CheckCircleIcon color="primary" />
                </ListItemIcon>
                <ListItemText 
                  primary="Auxiliary Models" 
                  secondary="Train Random Forest and XGBoost models for feature augmentation"
                />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <CheckCircleIcon color="primary" />
                </ListItemIcon>
                <ListItemText 
                  primary="Cross-Validation" 
                  secondary="5-fold cross-validation for robust performance estimation"
                />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <CheckCircleIcon color="primary" />
                </ListItemIcon>
                <ListItemText 
                  primary="Final Models" 
                  secondary="Train Bayesian Ridge models with uncertainty quantification"
                />
              </ListItem>
            </List>

            <Typography variant="subtitle1" gutterBottom sx={{ mt: 2 }}>
              Performance Metrics:
            </Typography>
            <Typography variant="body2" paragraph>
              • <strong>R² Score:</strong> Coefficient of determination (1.0 = perfect prediction)
              <br />• <strong>RMSE:</strong> Root Mean Square Error (lower is better)
              <br />• <strong>Standard Deviation:</strong> Variability across cross-validation folds
            </Typography>

            <Typography variant="subtitle1" gutterBottom>
              Model Features:
            </Typography>
            <Typography variant="body2">
              • Compositional features from Magpie, MatScholar, and MEGNet descriptors
              <br />• Structural features from crystal system and space group encoding
              <br />• Feature augmentation using auxiliary model predictions
              <br />• Bayesian uncertainty quantification for reliable predictions
            </Typography>
          </AccordionDetails>
        </Accordion>
      </Box>
    </Box>
  );
};

export default TrainingInterface;