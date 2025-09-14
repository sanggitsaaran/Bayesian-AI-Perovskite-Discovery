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
  Compare as CompareIcon,
  TrendingUp as TrendingUpIcon,
  Info as InfoIcon,
  CheckCircle as CheckCircleIcon,
  Cancel as CancelIcon
} from '@mui/icons-material';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ScatterChart, Scatter, Cell } from 'recharts';
import { toast } from 'react-toastify';

import { apiService, validateComposition, handleApiError } from '../services/apiService';

const AnalysisInterface = ({ systemStatus }) => {
  const [composition, setComposition] = useState('Ca1 Ti1 O3');
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [error, setError] = useState(null);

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
      setAnalysisResult(response);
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

  const getStabilityColor = (isStable) => {
    return isStable ? 'success' : 'error';
  };

  const prepareChartData = (results) => {
    if (!results || !results.results) return [];
    
    return results.results.map((result, index) => ({
      name: `${result.crystal_system}`,
      formationEnergy: result.predictions?.formation_energy?.value || 0,
      bandGap: result.predictions?.band_gap?.value || 0,
      stable: result.stability?.is_stable || false,
      structure: `${result.crystal_system} | ${result.space_group}`
    }));
  };

  const isSystemReady = systemStatus?.is_trained && systemStatus?.health?.service_status === 'healthy';

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Detailed Analysis
      </Typography>
      <Typography variant="body1" color="text.secondary" paragraph>
        Perform comprehensive analysis including experimental data comparison and polymorph screening.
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
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                <AnalyticsIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                Analysis Controls
              </Typography>

              <TextField
                label="Composition"
                fullWidth
                value={composition}
                onChange={(e) => setComposition(e.target.value)}
                placeholder="e.g., Ca1 Ti1 O3"
                helperText="Enter composition for analysis"
                sx={{ mb: 3 }}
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

        {/* Results Panel */}
        <Grid item xs={12} md={8}>
          {analysisResult && (
            <Card sx={{ mb: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ScienceIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Detailed Analysis: {analysisResult.composition}
                </Typography>

                <Grid container spacing={2}>
                  {/* Basic Info */}
                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle1" gutterBottom>
                      Basic Information
                    </Typography>
                    <List dense>
                      <ListItem>
                        <ListItemText
                          primary="Dataset Status"
                          secondary={
                            <Chip
                              label={analysisResult.dataset_status || 'New Material'}
                              color={analysisResult.dataset_status === 'Known Material' ? 'success' : 'info'}
                              size="small"
                            />
                          }
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="Stability"
                          secondary={
                            <Chip
                              label={analysisResult.stability?.is_stable ? 'Stable' : 'Unstable'}
                              color={getStabilityColor(analysisResult.stability?.is_stable)}
                              size="small"
                            />
                          }
                        />
                      </ListItem>
                    </List>
                  </Grid>

                  {/* Predictions */}
                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle1" gutterBottom>
                      Predicted Properties
                    </Typography>
                    <TableContainer>
                      <Table size="small">
                        <TableBody>
                          <TableRow>
                            <TableCell>Band Gap</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.band_gap?.value)} ± {formatValue(analysisResult.predictions?.band_gap?.uncertainty)} eV
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Formation Energy</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.formation_energy?.value)} ± {formatValue(analysisResult.predictions?.formation_energy?.uncertainty)} eV/atom
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Magnetization</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.magnetization?.value)} ± {formatValue(analysisResult.predictions?.magnetization?.uncertainty)} bohr
                            </TableCell>
                          </TableRow>
                        </TableBody>
                      </Table>
                    </TableContainer>
                  </Grid>
                </Grid>

                {/* Experimental Comparison */}
                {analysisResult.experimental_data && (
                  <>
                    <Divider sx={{ my: 2 }} />
                    <Typography variant="subtitle1" gutterBottom>
                      Experimental vs Predicted Comparison
                    </Typography>
                    <TableContainer>
                      <Table size="small">
                        <TableHead>
                          <TableRow>
                            <TableCell>Property</TableCell>
                            <TableCell align="right">Experimental</TableCell>
                            <TableCell align="right">Predicted</TableCell>
                            <TableCell align="right">Error</TableCell>
                          </TableRow>
                        </TableHead>
                        <TableBody>
                          <TableRow>
                            <TableCell>Band Gap (eV)</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.experimental_data.band_gap)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.band_gap?.value)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.comparison?.band_gap_error)}
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Formation Energy (eV/atom)</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.experimental_data.formation_energy)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.formation_energy?.value)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.comparison?.formation_energy_error)}
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Magnetization (bohr)</TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.experimental_data.magnetization)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.predictions?.magnetization?.value)}
                            </TableCell>
                            <TableCell align="right">
                              {formatValue(analysisResult.comparison?.magnetization_error)}
                            </TableCell>
                          </TableRow>
                        </TableBody>
                      </Table>
                    </TableContainer>
                  </>
                )}

                {/* LIME Explanation */}
                {analysisResult.lime_explanation && (
                  <>
                    <Divider sx={{ my: 2 }} />
                    <Typography variant="subtitle1" gutterBottom>
                      Model Explanation (LIME)
                    </Typography>
                    <Typography variant="body2" color="text.secondary" paragraph>
                      {analysisResult.lime_explanation.explanation_text}
                    </Typography>
                    
                    {analysisResult.lime_explanation.plot_image && (
                      <Box sx={{ textAlign: 'center', my: 2 }}>
                        <img 
                          src={analysisResult.lime_explanation.plot_image}
                          alt="LIME Feature Importance"
                          style={{ maxWidth: '100%', height: 'auto', maxHeight: '400px' }}
                        />
                      </Box>
                    )}
                    
                    <Typography variant="body2" color="text.secondary">
                      <strong>Predicted {analysisResult.lime_explanation.property}:</strong> {' '}
                      {formatValue(analysisResult.lime_explanation.prediction_value)} {' '}
                      {analysisResult.lime_explanation.property === 'band_gap' ? 'eV' : 
                       analysisResult.lime_explanation.property === 'formation_energy' ? 'eV/atom' : 'bohr'}
                    </Typography>
                  </>
                )}
              </CardContent>
            </Card>
          )}

          {screeningResult && (
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <CompareIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Polymorph Screening: {screeningResult.composition}
                </Typography>

                <Box sx={{ mb: 2 }}>
                  <Typography variant="body2" color="text.secondary">
                    Tested {screeningResult.total_structures_tested} structures, 
                    found {screeningResult.stable_structures_found} stable polymorphs
                  </Typography>
                </Box>

                {/* Stability Chart */}
                {screeningResult.results && screeningResult.results.length > 0 && (
                  <Box sx={{ mb: 3 }}>
                    <Typography variant="subtitle1" gutterBottom>
                      Formation Energy by Structure
                    </Typography>
                    <ResponsiveContainer width="100%" height={300}>
                      <BarChart data={prepareChartData(screeningResult)}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="name" />
                        <YAxis label={{ value: 'Formation Energy (eV/atom)', angle: -90, position: 'insideLeft' }} />
                        <Tooltip />
                        <Bar dataKey="formationEnergy">
                          {prepareChartData(screeningResult).map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.stable ? '#4caf50' : '#f44336'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </Box>
                )}

                {/* Results Table */}
                <TableContainer>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Crystal System</TableCell>
                        <TableCell>Space Group</TableCell>
                        <TableCell align="right">Band Gap (eV)</TableCell>
                        <TableCell align="right">Form. Energy (eV/atom)</TableCell>
                        <TableCell align="center">Stable</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {screeningResult.results?.map((result, index) => (
                        <TableRow key={index}>
                          <TableCell>{result.crystal_system}</TableCell>
                          <TableCell>{result.space_group}</TableCell>
                          <TableCell align="right">
                            {formatValue(result.predictions?.band_gap?.value)}
                          </TableCell>
                          <TableCell align="right">
                            {formatValue(result.predictions?.formation_energy?.value)}
                          </TableCell>
                          <TableCell align="center">
                            {result.stability?.is_stable ? (
                              <CheckCircleIcon color="success" />
                            ) : (
                              <CancelIcon color="error" />
                            )}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </TableContainer>

                {/* Most Stable Structure */}
                {screeningResult.most_stable && (
                  <>
                    <Divider sx={{ my: 2 }} />
                    <Typography variant="subtitle1" gutterBottom>
                      Most Stable Structure
                    </Typography>
                    <Box sx={{ p: 2, bgcolor: 'success.light', borderRadius: 1 }}>
                      <Typography variant="body1">
                        <strong>{screeningResult.most_stable.crystal_system}</strong> | {screeningResult.most_stable.space_group}
                      </Typography>
                      <Typography variant="body2">
                        Formation Energy: {formatValue(screeningResult.most_stable.predictions?.formation_energy?.value)} eV/atom
                      </Typography>
                      <Typography variant="body2">
                        Band Gap: {formatValue(screeningResult.most_stable.predictions?.band_gap?.value)} eV
                      </Typography>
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
              Provides comprehensive property predictions with uncertainty quantification. 
              If the compound exists in the training dataset, comparison with experimental 
              values is included to assess model accuracy.
            </Typography>

            <Typography variant="subtitle1" gutterBottom>
              Polymorph Screening:
            </Typography>
            <Typography variant="body2" paragraph>
              Tests multiple crystal structures for the same composition to identify 
              the most stable polymorph and explore structure-property relationships. 
              Only thermodynamically stable structures (negative formation energy) are reported.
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
                <ListItemText primary="Band gap ~1.4 eV optimal for solar cells" />
              </ListItem>
              <ListItem>
                <ListItemIcon>
                  <TrendingUpIcon />
                </ListItemIcon>
                <ListItemText primary="Uncertainty indicates prediction confidence" />
              </ListItem>
            </List>
          </AccordionDetails>
        </Accordion>
      </Box>
    </Box>
  );
};

export default AnalysisInterface;