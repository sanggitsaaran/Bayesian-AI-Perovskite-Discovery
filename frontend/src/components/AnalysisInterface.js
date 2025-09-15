import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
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
  const [expertAnalysis, setExpertAnalysis] = useState(null);
  const [gettingExpertAnalysis, setGettingExpertAnalysis] = useState(false);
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
    setExpertAnalysis(null);

    try {
      const response = await apiService.analyzeCompound(composition);
      // Extract the analysis data from the response
      const analysisData = response.analysis || response;
      setAnalysisResult(analysisData);
      toast.success('Analysis completed successfully!');
      
      // Automatically get expert analysis after regular analysis
      await getExpertAnalysis();
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo.message);
      toast.error(errorInfo.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const getExpertAnalysis = async () => {
    setGettingExpertAnalysis(true);
    
    try {
      const response = await apiService.getExpertAnalysis(composition);
      if (response.success) {
        setExpertAnalysis(response);
        toast.success('Expert analysis completed!');
      } else {
        console.warn('Expert analysis not available:', response.error);
        toast.info('Expert analysis not available - continuing with basic analysis');
      }
    } catch (err) {
      console.warn('Expert analysis failed:', err);
      toast.info('Expert analysis not available - continuing with basic analysis');
    } finally {
      setGettingExpertAnalysis(false);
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
                  sx={{ mb: 2 }}
                >
                  {analyzing ? 'Analyzing...' : 'Detailed Analysis'}
                </Button>
                
                {analysisResult && (
                  <Button
                    variant="outlined"
                    fullWidth
                    onClick={getExpertAnalysis}
                    disabled={gettingExpertAnalysis}
                    startIcon={gettingExpertAnalysis ? <CircularProgress size={16} /> : <ScienceIcon />}
                  >
                    {gettingExpertAnalysis ? 'Getting Expert Analysis...' : 'Get Expert Analysis'}
                  </Button>
                )}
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
              </CardContent>
            </Card>
          )}

          {/* Expert Analysis Section */}
          {(expertAnalysis || gettingExpertAnalysis) && (
            <Card sx={{ mt: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ScienceIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Expert Analysis
                </Typography>
                
                {gettingExpertAnalysis ? (
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                    <CircularProgress size={20} />
                    <Typography>Getting expert insights...</Typography>
                  </Box>
                ) : expertAnalysis?.success ? (
                  <Box>
                    {/* Expert Analysis Content */}
                    <Box sx={{ mb: 2 }}>
                      <ReactMarkdown
                        components={{
                          // Custom styling for markdown elements
                          h1: ({ children }) => <Typography variant="h4" gutterBottom>{children}</Typography>,
                          h2: ({ children }) => <Typography variant="h5" gutterBottom sx={{ mt: 2 }}>{children}</Typography>,
                          h3: ({ children }) => <Typography variant="h6" gutterBottom sx={{ mt: 1.5 }}>{children}</Typography>,
                          h4: ({ children }) => <Typography variant="subtitle1" gutterBottom sx={{ mt: 1, fontWeight: 'bold' }}>{children}</Typography>,
                          p: ({ children }) => <Typography variant="body1" paragraph sx={{ lineHeight: 1.6 }}>{children}</Typography>,
                          strong: ({ children }) => <Box component="span" sx={{ fontWeight: 'bold' }}>{children}</Box>,
                          em: ({ children }) => <Box component="span" sx={{ fontStyle: 'italic' }}>{children}</Box>,
                          ul: ({ children }) => <List dense sx={{ pl: 2 }}>{children}</List>,
                          ol: ({ children }) => <List dense sx={{ pl: 2 }}>{children}</List>,
                          li: ({ children }) => <ListItem sx={{ py: 0.5, px: 0 }}><ListItemText primary={children} /></ListItem>,
                          code: ({ children }) => <Box component="code" sx={{ 
                            bgcolor: 'grey.100', 
                            px: 0.5, 
                            py: 0.25, 
                            borderRadius: 0.5, 
                            fontFamily: 'monospace',
                            fontSize: '0.875rem'
                          }}>{children}</Box>
                        }}
                      >
                        {expertAnalysis.expert_analysis}
                      </ReactMarkdown>
                    </Box>
                    
                    {/* Similar Compounds */}
                    {expertAnalysis.similar_compounds && expertAnalysis.similar_compounds.length > 0 && (
                      <Accordion sx={{ mt: 2 }}>
                        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                          <Typography variant="subtitle1">Similar Compounds in Dataset</Typography>
                        </AccordionSummary>
                        <AccordionDetails>
                          <Box>
                            {expertAnalysis.similar_compounds.map((compound, index) => (
                              <Box key={index} sx={{ mb: 2, p: 2, bgcolor: 'grey.50', borderRadius: 1 }}>
                                <Typography variant="subtitle2" gutterBottom>
                                  {compound.composition} ({compound.similarity})
                                </Typography>
                                <Typography variant="body2">
                                  Band Gap: {compound.properties?.band_gap?.toFixed(2)} eV, 
                                  Formation Energy: {compound.properties?.formation_energy?.toFixed(3)} eV/atom, 
                                  Magnetization: {compound.properties?.magnetization?.toFixed(3)} bohr
                                </Typography>
                              </Box>
                            ))}
                          </Box>
                        </AccordionDetails>
                      </Accordion>
                    )}
                  </Box>
                ) : (
                  <Alert severity="info">
                    Expert analysis not available. The system is running with basic analysis only.
                  </Alert>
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