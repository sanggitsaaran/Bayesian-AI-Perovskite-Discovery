import React, { useState, useEffect } from 'react';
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
  AccordionDetails
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  Science as ScienceIcon,
  TrendingUp as TrendingUpIcon,
  Info as InfoIcon,
  Download as DownloadIcon
} from '@mui/icons-material';
import { toast } from 'react-toastify';

import { apiService, validateComposition, formatPredictionResult, handleApiError } from '../services/apiService';

const PredictionInterface = ({ systemStatus }) => {
  const [composition, setComposition] = useState('Ca1 Ti1 O3');
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [batchMode, setBatchMode] = useState(false);
  const [batchCompositions, setBatchCompositions] = useState('Ca1 Ti1 O3\nSr1 Ti1 O3\nBa1 Ti1 O3');
  const [batchResults, setBatchResults] = useState(null);

  const handleSinglePrediction = async () => {
    // Validate composition
    const validation = validateComposition(composition);
    if (!validation.valid) {
      setError(validation.error);
      toast.error(validation.error);
      return;
    }

    setPredicting(true);
    setError(null);

    try {
      const response = await apiService.analyzeCompound(composition);
      
      const formattedResult = formatPredictionResult(response);
      setResult(formattedResult);
      toast.success('Prediction completed successfully!');
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo.message);
      toast.error(errorInfo.message);
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchPrediction = async () => {
    const compositions = batchCompositions
      .split('\n')
      .map(line => line.trim())
      .filter(line => line);

    if (compositions.length === 0) {
      toast.error('Please enter at least one composition');
      return;
    }

    // Validate all compositions
    for (const comp of compositions) {
      const validation = validateComposition(comp);
      if (!validation.valid) {
        toast.error(`Invalid composition "${comp}": ${validation.error}`);
        return;
      }
    }

    setPredicting(true);
    setError(null);

    try {
      const response = await apiService.predictBatch(compositions);
      setBatchResults(response.results);
      toast.success(`Batch prediction completed for ${response.total_predictions} compositions!`);
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo.message);
      toast.error(errorInfo.message);
    } finally {
      setPredicting(false);
    }
  };

  const getStabilityColor = (isStable) => {
    return isStable ? 'success' : 'error';
  };

  const formatValue = (value, decimals = 3) => {
    if (typeof value !== 'number') return 'N/A';
    return value.toFixed(decimals);
  };

  const exportResults = () => {
    const data = batchMode ? batchResults : [result];
    const json = JSON.stringify(data, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `perovskite_predictions_${new Date().toISOString().split('T')[0]}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Results exported successfully!');
  };

  const isSystemReady = systemStatus?.is_trained && systemStatus?.health?.service_status === 'healthy';

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Property Prediction
      </Typography>
      <Typography variant="body1" color="text.secondary" paragraph>
        Predict band gap, formation energy, and magnetization for perovskite materials using advanced Bayesian models.
      </Typography>

      {!isSystemReady && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          {!systemStatus?.is_trained 
            ? 'Models are not trained. Please train the models first in the Training tab.'
            : 'System is not ready. Please check the System Status tab.'
          }
        </Alert>
      )}

      <Grid container spacing={3}>
        {/* Input Panel */}
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                <ScienceIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                Composition Input
              </Typography>

              {/* Single vs Batch Mode Toggle */}
              <Box sx={{ mb: 2 }}>
                <Button
                  variant={!batchMode ? 'contained' : 'outlined'}
                  onClick={() => setBatchMode(false)}
                  sx={{ mr: 1 }}
                >
                  Single Prediction
                </Button>
                <Button
                  variant={batchMode ? 'contained' : 'outlined'}
                  onClick={() => setBatchMode(true)}
                >
                  Batch Prediction
                </Button>
              </Box>

              {!batchMode ? (
                <>
                  {/* Single Prediction Form */}
                  <TextField
                    label="Composition"
                    fullWidth
                    value={composition}
                    onChange={(e) => setComposition(e.target.value)}
                    placeholder="e.g., Ca1 Ti1 O3"
                    helperText="Enter composition in format: A1 B1 X3"
                    sx={{ mb: 2 }}
                  />

                  <Button
                    variant="contained"
                    fullWidth
                    onClick={handleSinglePrediction}
                    disabled={predicting || !isSystemReady}
                    startIcon={predicting ? <CircularProgress size={20} /> : <ScienceIcon />}
                  >
                    {predicting ? 'Predicting...' : 'Predict Properties'}
                  </Button>
                </>
              ) : (
                <>
                  {/* Batch Prediction Form */}
                  <TextField
                    label="Compositions (one per line)"
                    fullWidth
                    multiline
                    rows={6}
                    value={batchCompositions}
                    onChange={(e) => setBatchCompositions(e.target.value)}
                    placeholder="Ca1 Ti1 O3&#10;Sr1 Ti1 O3&#10;Ba1 Ti1 O3"
                    helperText="Enter one composition per line"
                    sx={{ mb: 2 }}
                  />

                  <Button
                    variant="contained"
                    fullWidth
                    onClick={handleBatchPrediction}
                    disabled={predicting || !isSystemReady}
                    startIcon={predicting ? <CircularProgress size={20} /> : <ScienceIcon />}
                  >
                    {predicting ? 'Predicting...' : 'Predict Batch'}
                  </Button>
                </>
              )}

              {error && (
                <Alert severity="error" sx={{ mt: 2 }}>
                  {error}
                </Alert>
              )}
            </CardContent>
          </Card>
        </Grid>

        {/* Results Panel */}
        <Grid item xs={12} md={6}>
          {!batchMode && result && (
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <TrendingUpIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Prediction Results
                </Typography>

                <Box sx={{ mb: 2 }}>
                  <Typography variant="subtitle1" gutterBottom>
                    {result.composition}
                  </Typography>
                  <Chip
                    label={result.stability.is_stable ? 'Stable' : 'Unstable'}
                    color={getStabilityColor(result.stability.is_stable)}
                    size="small"
                    sx={{ mr: 1 }}
                  />
                  <Chip
                    label={`${result.structure.crystal_system} | ${result.structure.space_group}`}
                    size="small"
                    variant="outlined"
                  />
                </Box>

                <Divider sx={{ my: 2 }} />

                {/* Properties Table */}
                <TableContainer>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Property</TableCell>
                        <TableCell align="right">Value</TableCell>
                        <TableCell align="right">Uncertainty</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      <TableRow>
                        <TableCell>Band Gap</TableCell>
                        <TableCell align="right">
                          {formatValue(result.properties.bandGap.value)} {result.properties.bandGap.unit}
                        </TableCell>
                        <TableCell align="right">
                          ±{formatValue(result.properties.bandGap.uncertainty)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Formation Energy</TableCell>
                        <TableCell align="right">
                          {formatValue(result.properties.formationEnergy.value)} {result.properties.formationEnergy.unit}
                        </TableCell>
                        <TableCell align="right">
                          ±{formatValue(result.properties.formationEnergy.uncertainty)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Magnetization</TableCell>
                        <TableCell align="right">
                          {formatValue(result.properties.magnetization.value)} {result.properties.magnetization.unit}
                        </TableCell>
                        <TableCell align="right">
                          ±{formatValue(result.properties.magnetization.uncertainty)}
                        </TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </TableContainer>

                <Button
                  variant="outlined"
                  fullWidth
                  startIcon={<DownloadIcon />}
                  onClick={exportResults}
                  sx={{ mt: 2 }}
                >
                  Export Results
                </Button>
              </CardContent>
            </Card>
          )}

          {batchMode && batchResults && (
            <Card>
              <CardContent>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
                  <Typography variant="h6">
                    Batch Results ({batchResults.length})
                  </Typography>
                  <Button
                    variant="outlined"
                    startIcon={<DownloadIcon />}
                    onClick={exportResults}
                    size="small"
                  >
                    Export
                  </Button>
                </Box>

                <TableContainer sx={{ maxHeight: 400 }}>
                  <Table stickyHeader size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Composition</TableCell>
                        <TableCell align="right">Band Gap (eV)</TableCell>
                        <TableCell align="right">Form. Energy (eV/atom)</TableCell>
                        <TableCell align="center">Stable</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {batchResults.map((result, index) => {
                        if (result.error) {
                          return (
                            <TableRow key={index}>
                              <TableCell>{result.composition}</TableCell>
                              <TableCell colSpan={3} align="center">
                                <Typography color="error" variant="body2">
                                  Error: {result.error}
                                </Typography>
                              </TableCell>
                            </TableRow>
                          );
                        }

                        const formatted = formatPredictionResult(result);
                        return (
                          <TableRow key={index}>
                            <TableCell>{formatted.composition}</TableCell>
                            <TableCell align="right">
                              {formatValue(formatted.properties.bandGap.value)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(formatted.properties.formationEnergy.value)}
                            </TableCell>
                            <TableCell align="center">
                              <Chip
                                label={formatted.stability.is_stable ? 'Yes' : 'No'}
                                color={getStabilityColor(formatted.stability.is_stable)}
                                size="small"
                              />
                            </TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </TableContainer>
              </CardContent>
            </Card>
          )}
        </Grid>
      </Grid>

      {/* Examples and Help */}
      <Box sx={{ mt: 3 }}>
        <Accordion>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography variant="h6">
              <InfoIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
              Examples and Help
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Typography variant="subtitle1" gutterBottom>
              Composition Format:
            </Typography>
            <Typography variant="body2" paragraph>
              Enter compositions in the format "A1 B1 X3" where:
              <br />• A is the large cation (e.g., Ca, Sr, Ba, Cs)
              <br />• B is the small cation (e.g., Ti, Zr, Sn)
              <br />• X is the anion (e.g., O, F, Cl)
            </Typography>

            <Typography variant="subtitle1" gutterBottom>
              Example Compositions:
            </Typography>
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
              {['Ca1 Ti1 O3', 'Sr1 Ti1 O3', 'Ba1 Ti1 O3', 'Cs1 Sn1 I3', 'Ca1 Zr1 O3'].map((comp) => (
                <Chip
                  key={comp}
                  label={comp}
                  onClick={() => setComposition(comp)}
                  clickable
                  variant="outlined"
                />
              ))}
            </Box>
          </AccordionDetails>
        </Accordion>
      </Box>
    </Box>
  );
};

export default PredictionInterface;