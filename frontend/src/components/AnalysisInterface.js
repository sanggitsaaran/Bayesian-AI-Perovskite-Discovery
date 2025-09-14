import React, { useState } from 'react';
import {
  Paper,
  Typography,
  Grid,
  TextField,
  Button,
  Box,
  Card,
  CardContent,
  CircularProgress,
  Alert,
  Divider,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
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
  Analytics as AnalyticsIcon,
  Science as ScienceIcon,
  TrendingUp as TrendingUpIcon,
  Info as InfoIcon,
  CheckCircle as CheckCircleIcon,
  Cancel as CancelIcon
} from '@mui/icons-material';
import { toast } from 'react-toastify';

import { apiService, validateComposition, handleApiError } from '../services/apiService';

const AnalysisInterface = ({ systemStatus }) => {
  const [composition, setComposition] = useState('Ca1 Ti1 O3');
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [error, setError] = useState(null);

  const isSystemReady = systemStatus?.is_trained && systemStatus?.is_data_loaded;

  const handleDetailedAnalysis = async () => {
    const validation = validateComposition(composition);
    if (!validation.valid) {
      setError(validation.error);
      toast.error(validation.error);
      return;
    }

    setAnalyzing(true);
    setError(null);

    try {
      const response = await apiService.analyzeCompound(composition);
      // Extract the analysis data from the response
      const analysisData = response.analysis || response;
      setAnalysisResult(analysisData);
      toast.success('Analysis completed successfully!');
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo.message);
      toast.error(errorInfo.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const formatValue = (value, decimals = 3) => {
    if (typeof value !== 'number') return 'N/A';
    return value.toFixed(decimals);
  };

  const formatUncertainty = (value, decimals = 3) => {
    if (typeof value !== 'number') return 'N/A';
    return `±${value.toFixed(decimals)}`;
  };

  const getStabilityColor = (stability) => {
    return stability === 'Stable' ? 'success' : 'error';
  };

  const getStabilityIcon = (stability) => {
    return stability === 'Stable' ? <CheckCircleIcon /> : <CancelIcon />;
  };

  return (
    <Paper elevation={3} sx={{ p: 3, mt: 3 }}>
      <Typography variant="h4" gutterBottom>
        <AnalyticsIcon sx={{ mr: 2, verticalAlign: 'middle' }} />
        Materials Analysis
      </Typography>
      <Typography variant="body1" color="text.secondary" paragraph>
        Perform comprehensive analysis of perovskite materials using machine learning models.
      </Typography>

      <Grid container spacing={3}>
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Analysis Input
              </Typography>

              <TextField
                fullWidth
                label="Chemical Composition"
                value={composition}
                onChange={(e) => setComposition(e.target.value)}
                placeholder="e.g., Ca1 Ti1 O3"
                margin="normal"
                variant="outlined"
                helperText="Enter composition using chemical formula notation"
              />

              <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                <Button
                  variant="contained"
                  fullWidth
                  onClick={handleDetailedAnalysis}
                  disabled={analyzing || !isSystemReady}
                  startIcon={analyzing ? <CircularProgress size={20} /> : <ScienceIcon />}
                >
                  {analyzing ? 'Analyzing...' : 'Detailed Analysis'}
                </Button>
              </Box>

              {error && (
                <Alert severity="error" sx={{ mt: 2 }}>
                  {error}
                </Alert>
              )}
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={8}>
          {analysisResult && (
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ScienceIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Detailed Analysis: {analysisResult.composition || 'Unknown'}
                </Typography>

                <Box sx={{ mb: 2 }}>
                  <Chip 
                    label={analysisResult.stability?.is_stable ? 'Stable' : 'Unstable'} 
                    color={getStabilityColor(analysisResult.stability?.is_stable ? 'Stable' : 'Unstable')}
                    icon={getStabilityIcon(analysisResult.stability?.is_stable ? 'Stable' : 'Unstable')}
                    sx={{ mr: 1 }}
                  />
                  <Chip 
                    label={`${analysisResult.crystal_system || 'Unknown'} | ${analysisResult.space_group || 'Unknown'}`}
                    variant="outlined"
                    sx={{ mr: 1 }}
                  />
                  {analysisResult.dataset_status && (
                    <Chip 
                      label={analysisResult.dataset_status === 'found_in_dataset' ? 'Known Material' : 'New Material'}
                      color={analysisResult.dataset_status === 'found_in_dataset' ? 'info' : 'default'}
                      variant="outlined"
                    />
                  )}
                </Box>

                <TableContainer component={Paper} variant="outlined">
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell><strong>Property</strong></TableCell>
                        <TableCell align="right"><strong>Value</strong></TableCell>
                        <TableCell align="right"><strong>Uncertainty</strong></TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      <TableRow>
                        <TableCell>Band Gap</TableCell>
                        <TableCell align="right">
                          {formatValue(analysisResult.band_gap)} eV
                        </TableCell>
                        <TableCell align="right">
                          {analysisResult.predictions?.band_gap?.uncertainty ? 
                            formatUncertainty(analysisResult.predictions.band_gap.uncertainty) : 'N/A'}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Formation Energy</TableCell>
                        <TableCell align="right">
                          {formatValue(analysisResult.formation_energy_per_atom)} eV/atom
                        </TableCell>
                        <TableCell align="right">
                          {analysisResult.predictions?.formation_energy?.uncertainty ? 
                            formatUncertainty(analysisResult.predictions.formation_energy.uncertainty) : 'N/A'}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Magnetization</TableCell>
                        <TableCell align="right">
                          {formatValue(analysisResult.magnetization)} bohr
                        </TableCell>
                        <TableCell align="right">
                          {analysisResult.predictions?.magnetization?.uncertainty ? 
                            formatUncertainty(analysisResult.predictions.magnetization.uncertainty) : 'N/A'}
                        </TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </TableContainer>

                {/* LIME Explanation */}
                {analysisResult.lime_explanation && (
                  <>
                    <Divider sx={{ my: 2 }} />
                    <Typography variant="h6" gutterBottom>
                      Feature Importance (LIME)
                    </Typography>
                    <Box sx={{ textAlign: 'center' }}>
                      <img 
                        src={`data:image/png;base64,${analysisResult.lime_explanation}`}
                        alt="LIME Feature Importance"
                        style={{ maxWidth: '100%', height: 'auto' }}
                      />
                    </Box>
                  </>
                )}
              </CardContent>
            </Card>
          )}
        </Grid>
      </Grid>

      {/* Help Section */}
      <Box sx={{ mt: 3 }}>
        <Accordion>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography variant="h6">
              <InfoIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              Analysis Methods
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Typography variant="subtitle1" gutterBottom>
              Detailed Analysis:
            </Typography>
            <Typography variant="body2" paragraph>
              Provides comprehensive property predictions using machine learning models trained on 
              materials science data. The analysis includes band gap, formation energy, and magnetization 
              predictions with uncertainty quantification.
            </Typography>

            <Typography variant="subtitle1" gutterBottom>
              Interpretation:
            </Typography>
            <List dense>
              <ListItem>
                <ListItemIcon>
                  <TrendingUpIcon />
                </ListItemIcon>
                <ListItemText primary="Lower formation energy = more stable" />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <TrendingUpIcon />
                </ListItemIcon>
                <ListItemText primary="Band gap determines electronic properties" />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <TrendingUpIcon />
                </ListItemIcon>
                <ListItemText primary="Uncertainty quantification provides confidence intervals" />
              </ListItem>
            </List>
          </AccordionDetails>
        </Accordion>
      </Box>
    </Paper>
  );
};

export default AnalysisInterface;