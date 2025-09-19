import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import CitationsDisplay from './CitationsDisplay';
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
  const [enhancedAnalysis, setEnhancedAnalysis] = useState(null);
  const [gettingEnhancedAnalysis, setGettingEnhancedAnalysis] = useState(false);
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
        // Handle new structured response format
        if (response.analysis_text || response.evidence || response.citations_available !== undefined) {
          setExpertAnalysis({
            ...response,
            success: true
          });
        } else {
          // Handle old format
          setExpertAnalysis(response);
        }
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

  const getEnhancedAnalysisWithCitations = async () => {
    setGettingEnhancedAnalysis(true);
    
    try {
      const response = await apiService.getExpertAnalysisWithCitations(composition);
      if (response.success) {
        setEnhancedAnalysis({
          ...response,
          success: true
        });
        toast.success('Enhanced analysis with citations completed!');
        console.log('Enhanced analysis response:', response);
      } else {
        console.warn('Enhanced analysis not available:', response.error);
        toast.error('Enhanced analysis failed: ' + response.error);
      }
    } catch (err) {
      console.error('Enhanced analysis failed:', err);
      toast.error('Enhanced analysis failed: ' + err.message);
    } finally {
      setGettingEnhancedAnalysis(false);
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
                
                {analysisResult && (
                  <Button
                    variant="contained"
                    fullWidth
                    onClick={getEnhancedAnalysisWithCitations}
                    disabled={gettingEnhancedAnalysis}
                    startIcon={gettingEnhancedAnalysis ? <CircularProgress size={16} /> : <ScienceIcon />}
                    sx={{ mt: 1 }}
                    color="secondary"
                  >
                    {gettingEnhancedAnalysis ? 'Getting Enhanced Analysis...' : 'Get Analysis with Citations'}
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

          {/* Polymorph Screening Results */}
          {analysisResult?.polymorph_screening && (
            <Card sx={{ mt: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <TrendingUpIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Polymorph Screening Results
                </Typography>
                
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  {analysisResult.polymorph_screening.note}
                </Typography>
                
                <TableContainer component={Paper} variant="outlined" sx={{ mt: 2 }}>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell><strong>Rank</strong></TableCell>
                        <TableCell><strong>Crystal System</strong></TableCell>
                        <TableCell><strong>Space Group</strong></TableCell>
                        <TableCell align="right"><strong>Formation Energy (eV/atom)</strong></TableCell>
                        <TableCell align="right"><strong>Band Gap (eV)</strong></TableCell>
                        <TableCell align="right"><strong>Magnetization (bohr)</strong></TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {analysisResult.polymorph_screening.top_3_polymorphs.map((polymorph, index) => (
                        <TableRow 
                          key={index}
                          sx={{ 
                            backgroundColor: index === 0 ? 'success.light' : 'inherit',
                            '&:hover': { backgroundColor: 'grey.50' }
                          }}
                        >
                          <TableCell>
                            <Chip 
                              label={index === 0 ? ' Most Stable' : `${index + 1}`}
                              size="small"
                              color={index === 0 ? 'success' : 'default'}
                              variant={index === 0 ? 'filled' : 'outlined'}
                            />
                          </TableCell>
                          <TableCell>{polymorph.crystal_system}</TableCell>
                          <TableCell>{polymorph.space_group}</TableCell>
                          <TableCell align="right">
                            <strong>{formatValue(polymorph.formation_energy)}</strong>
                          </TableCell>
                          <TableCell align="right">
                            {formatValue(polymorph.band_gap)}
                          </TableCell>
                          <TableCell align="right">
                            {formatValue(polymorph.magnetization)}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </TableContainer>
                
                <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                  💡 The most stable structure (lowest formation energy) is highlighted and used for the main prediction above.
                </Typography>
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
                    {/* Citations availability notice */}
                    {expertAnalysis.citations_available && (
                      <Alert severity="info" sx={{ mb: 2 }}>
                        <Typography variant="body2">
                          📚 This analysis includes scientific citations [Ref: Source] that reference established theories and principles.
                        </Typography>
                      </Alert>
                    )}
                    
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
                        {(() => {
                          // Safely extract text content for ReactMarkdown
                          const analysisText = expertAnalysis.analysis_text || 
                                             expertAnalysis.expert_analysis || 
                                             'No analysis text available';
                          
                          // Ensure we have a string, not an object
                          return typeof analysisText === 'string' ? analysisText : JSON.stringify(analysisText);
                        })()}
                      </ReactMarkdown>
                    </Box>
                    
                    {/* Evidence and Dataset Sources */}
                    {expertAnalysis?.evidence && (
                      <Accordion sx={{ mt: 2 }}>
                        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                          <Typography variant="subtitle1">
                            <InfoIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                            Supporting Evidence & Data Sources
                          </Typography>
                        </AccordionSummary>
                        <AccordionDetails>
                          <Box>
                            {/* Property Evidence */}
                            {expertAnalysis.evidence?.property_evidence && (
                              <Box sx={{ mb: 2 }}>
                                <Typography variant="subtitle2" gutterBottom>
                                  📊 Property Analysis & Dataset Comparison
                                </Typography>
                                {Object.entries(expertAnalysis.evidence.property_evidence).map(([prop, data], index) => (
                                  data?.predicted_value !== undefined && (
                                    <Box key={index} sx={{ mb: 1, p: 2, bgcolor: 'grey.50', borderRadius: 1 }}>
                                      <Typography variant="body2" fontWeight="bold">
                                        {prop}: {data.predicted_value?.toFixed(3)}
                                      </Typography>
                                      <Typography variant="caption" color="text.secondary">
                                        Dataset percentile: {data.percentile_in_dataset?.toFixed(1)}% | 
                                        Based on {data.nearest_examples?.length || 0} similar compounds
                                      </Typography>
                                    </Box>
                                  )
                                ))}
                              </Box>
                            )}
                            
                            {/* Benchmark Compounds */}
                            {expertAnalysis.evidence?.benchmarks && (
                              <Box sx={{ mb: 2 }}>
                                <Typography variant="subtitle2" gutterBottom>
                                  🏆 Reference Materials from Dataset
                                </Typography>
                                <Typography variant="body2" color="text.secondary">
                                  Analysis references established perovskite compounds with known properties for comparison.
                                </Typography>
                              </Box>
                            )}
                            
                            {/* Similar Compounds */}
                            {expertAnalysis.evidence?.similar_compounds && expertAnalysis.evidence.similar_compounds.length > 0 && (
                              <Box sx={{ mb: 2 }}>
                                <Typography variant="subtitle2" gutterBottom>
                                  🔍 Similar Compounds in Dataset
                                </Typography>
                                {expertAnalysis.evidence.similar_compounds.slice(0, 3).map((compound, index) => (
                                  <Box key={index} sx={{ mb: 1, p: 1, bgcolor: 'grey.50', borderRadius: 1 }}>
                                    <Typography variant="caption">
                                      {compound.composition} ({compound.similarity})
                                    </Typography>
                                  </Box>
                                ))}
                              </Box>
                            )}
                            
                            <Alert severity="success" sx={{ mt: 2 }}>
                              <Typography variant="caption">
                                🔬 All analysis conclusions are supported by machine learning predictions, 
                                dataset comparisons, and established scientific principles with proper citations.
                              </Typography>
                            </Alert>
                          </Box>
                        </AccordionDetails>
                      </Accordion>
                    )}
                    
                    {/* Research Papers Section */}
                    {expertAnalysis?.evidence?.relevant_research && expertAnalysis.evidence.relevant_research.length > 0 && (
                      <Accordion sx={{ mt: 2 }}>
                        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                          <Typography variant="subtitle1">
                            📚 Relevant Research Papers
                          </Typography>
                        </AccordionSummary>
                        <AccordionDetails>
                          <Box>
                            <Typography variant="body2" color="text.secondary" gutterBottom>
                              Published research supporting the analysis:
                            </Typography>
                            {expertAnalysis.evidence.relevant_research.slice(0, 5).map((paper, index) => (
                              <Box key={index} sx={{ mb: 2, p: 2, bgcolor: 'grey.50', borderRadius: 1, border: '1px solid', borderColor: 'grey.200' }}>
                                <Typography variant="subtitle2" fontWeight="bold" gutterBottom>
                                  {paper.authors} ({paper.year}) - {paper.journal}
                                </Typography>
                                <Typography variant="body2" gutterBottom>
                                  "{paper.title}"
                                </Typography>
                                <Typography variant="body2" color="primary" gutterBottom>
                                  <strong>Key Finding:</strong> {paper.key_findings}
                                </Typography>
                               
                                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mt: 1 }}>
                                 
                                  {paper.doi && (
                                    <Button
                                      size="small"
                                      variant="outlined"
                                      href={`https://doi.org/${paper.doi}`}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      sx={{ textTransform: 'none' }}
                                    >
                                      DOI: {paper.doi}
                                    </Button>
                                  )}
                                </Box>
                              </Box>
                            ))}
                            
                            <Alert severity="info" sx={{ mt: 2 }}>
                              <Typography variant="caption">
                                📖 These papers are automatically selected based on composition similarity and property relevance. 
                                Citations in the analysis above reference these and other established works.
                              </Typography>
                            </Alert>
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

          {/* Enhanced Analysis with Citations Section */}
          {(enhancedAnalysis || gettingEnhancedAnalysis) && (
            <Card sx={{ mt: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ScienceIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Enhanced Analysis with Research Citations
                </Typography>
                
                {gettingEnhancedAnalysis ? (
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                    <CircularProgress size={20} />
                    <Typography>Getting enhanced analysis with citations...</Typography>
                  </Box>
                ) : enhancedAnalysis?.success ? (
                  <Box>
                    {/* Enhanced Analysis Content */}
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
                        {(() => {
                          // Safely extract text content for ReactMarkdown
                          const analysisText = enhancedAnalysis.analysis_text || 
                                             enhancedAnalysis.expert_analysis || 
                                             'No analysis text available';
                          
                          // Ensure we have a string, not an object
                          return typeof analysisText === 'string' ? analysisText : JSON.stringify(analysisText);
                        })()}
                      </ReactMarkdown>
                    </Box>

                    {/* Citations Display */}
                    {enhancedAnalysis?.supporting_citations && (
                      <CitationsDisplay 
                        supportingCitations={enhancedAnalysis.supporting_citations}
                        citationSummary={enhancedAnalysis.citation_summary}
                      />
                    )}
                  </Box>
                ) : (
                  <Alert severity="info">
                    Enhanced analysis with citations not available.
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