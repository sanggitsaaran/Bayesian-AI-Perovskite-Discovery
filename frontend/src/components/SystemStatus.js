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
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  List,
  ListItem,
  ListItemText,
  ListItemIcon,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Divider
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  Refresh as RefreshIcon,
  CheckCircle as CheckCircleIcon,
  Cancel as CancelIcon,
  Warning as WarningIcon,
  Info as InfoIcon,
  Computer as ComputerIcon,
  Storage as StorageIcon,
  Api as ApiIcon,
  Speed as SpeedIcon
} from '@mui/icons-material';
import { toast } from 'react-toastify';
import { apiService } from '../services/apiService';

const SystemStatus = ({ systemStatus, onRefresh, loading }) => {
  const [refreshing, setRefreshing] = useState(false);
  const [elements, setElements] = useState(null);

  const fetchElements = async () => {
    try {
      const response = await apiService.getAvailableElements();
      // Handle both direct response and nested response
      const elementsData = response.elements || response;
      setElements(elementsData);
    } catch (error) {
      console.error("Failed to fetch elements", error);
    }
  };

  useEffect(() => {
    fetchElements();
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
      toast.success('Status refreshed successfully!');
    } catch (error) {
      toast.error('Failed to refresh status');
    } finally {
      setRefreshing(false);
    }
  };

  const getStatusIcon = (status) => {
    switch (status) {
      case 'healthy':
      case true:
        return <CheckCircleIcon color="success" />;
      case 'degraded':
      case 'warning':
        return <WarningIcon color="warning" />;
      case 'unhealthy':
      case false:
        return <CancelIcon color="error" />;
      default:
        return <InfoIcon color="info" />;
    }
  };

  const getStatusColor = (status) => {
    switch (status) {
      case 'healthy':
      case true:
        return 'success';
      case 'degraded':
      case 'warning':
        return 'warning';
      case 'unhealthy':
      case false:
        return 'error';
      default:
        return 'default';
    }
  };

  const formatTimestamp = (timestamp) => {
    if (!timestamp) return 'N/A';
    return new Date(timestamp).toLocaleString();
  };

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Training Data Summary
      </Typography>
      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid item xs={6} md={3}>
          <Paper sx={{ p: 2, textAlign: 'center' }}>
            <Typography variant="h5">{systemStatus?.training_data?.samples || 'N/A'}</Typography>
            <Typography variant="body2">Training Samples</Typography>
          </Paper>
        </Grid>
        <Grid item xs={6} md={3}>
          <Paper sx={{ p: 2, textAlign: 'center' }}>
            <Typography variant="h5">{systemStatus?.training_data?.features || 'N/A'}</Typography>
            <Typography variant="body2">Features</Typography>
          </Paper>
        </Grid>
        <Grid item xs={6} md={3}>
          <Paper sx={{ p: 2, textAlign: 'center' }}>
            <Typography variant="h5">{systemStatus?.training_data?.properties || 'N/A'}</Typography>
            <Typography variant="body2">Properties</Typography>
          </Paper>
        </Grid>
        <Grid item xs={6} md={3}>
          <Paper sx={{ p: 2, textAlign: 'center' }}>
            <Typography variant="h5">{systemStatus?.training_data?.site_types || 'N/A'}</Typography>
            <Typography variant="body2">Site Types</Typography>
          </Paper>
        </Grid>
      </Grid>

      {elements && (
        <>
          <Typography variant="h6" gutterBottom>
            Available Elements by Site
          </Typography>
          <Grid container spacing={2}>
            {Object.entries(elements)
              .filter(([site, elemList]) => Array.isArray(elemList))
              .map(([site, elemList]) => (
              <Grid item xs={12} md={4} key={site}>
                <Card>
                  <CardContent>
                    <Typography variant="subtitle1">{site.replace('_', ' ').toUpperCase()} ({elemList.length} elements)</Typography>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, mt: 1 }}>
                      {elemList.map(el => <Chip key={el} label={el} size="small" />)}
                    </Box>
                  </CardContent>
                </Card>
              </Grid>
            ))}
          </Grid>
        </>
      )}

      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3, mt: 3 }}>
        <Box>
          <Typography variant="h4" gutterBottom>
            System Status
          </Typography>
          <Typography variant="body1" color="text.secondary">
            Monitor system health, API connectivity, and model status.
          </Typography>
        </Box>
        <Button
          variant="outlined"
          startIcon={refreshing || loading ? <CircularProgress size={20} /> : <RefreshIcon />}
          onClick={handleRefresh}
          disabled={refreshing || loading}
        >
          Refresh
        </Button>
      </Box>

      {loading ? (
        <Box sx={{ display: 'flex', justifyContent: 'center', p: 4 }}>
          <CircularProgress />
        </Box>
      ) : (
        <Grid container spacing={3}>
          {/* Overall Status */}
          <Grid item xs={12} md={6}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ComputerIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Overall System Health
                </Typography>

                {systemStatus ? (
                  <Box>
                    <Box sx={{ display: 'flex', alignItems: 'center', mb: 2 }}>
                      {getStatusIcon(systemStatus.health?.service_status)}
                      <Typography variant="h6" sx={{ ml: 1 }}>
                        {systemStatus.health?.service_status || 'Unknown'}
                      </Typography>
                    </Box>

                    <List dense>
                      <ListItem>
                        <ListItemIcon>
                          {getStatusIcon(systemStatus.is_trained)}
                        </ListItemIcon>
                        <ListItemText
                          primary="Models Trained"
                          secondary={systemStatus.is_trained ? 'Ready for predictions' : 'Models need training'}
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemIcon>
                          {getStatusIcon(systemStatus.is_data_loaded)}
                        </ListItemIcon>
                        <ListItemText
                          primary="Data Loaded"
                          secondary={systemStatus.is_data_loaded ? 'Dataset available' : 'No data loaded'}
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemIcon>
                          <ApiIcon color="primary" />
                        </ListItemIcon>
                        <ListItemText
                          primary="API Connection"
                          secondary="Connected and responsive"
                        />
                      </ListItem>
                    </List>

                    {systemStatus.health?.issues && systemStatus.health.issues.length > 0 && (
                      <Alert severity="warning" sx={{ mt: 2 }}>
                        <Typography variant="subtitle2" gutterBottom>
                          Issues Detected:
                        </Typography>
                        <ul style={{ margin: 0, paddingLeft: 16 }}>
                          {systemStatus.health.issues.map((issue, index) => (
                            <li key={index}>{issue}</li>
                          ))}
                        </ul>
                      </Alert>
                    )}
                  </Box>
                ) : (
                  <Alert severity="error">
                    Unable to connect to the API server. Please check if the backend is running.
                  </Alert>
                )}
              </CardContent>
            </Card>
          </Grid>

          {/* API Information */}
          <Grid item xs={12} md={6}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  <ApiIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  API Information
                </Typography>

                {systemStatus ? (
                  <Box>
                    <List dense>
                      <ListItem>
                        <ListItemText
                          primary="Model Path"
                          secondary={systemStatus.model_path || 'Not specified'}
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="Data Path"
                          secondary={systemStatus.data_path || 'Not specified'}
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="Last Updated"
                          secondary={formatTimestamp(systemStatus.timestamp)}
                        />
                      </ListItem>
                    </List>

                    {systemStatus.available_methods && (
                      <Box sx={{ mt: 2 }}>
                        <Typography variant="subtitle2" gutterBottom>
                          Available Methods:
                        </Typography>
                        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                          {systemStatus.available_methods.map((method) => (
                            <Chip key={method} label={method} size="small" variant="outlined" />
                          ))}
                        </Box>
                      </Box>
                    )}
                  </Box>
                ) : (
                  <Typography color="text.secondary">
                    No API information available
                  </Typography>
                )}
              </CardContent>
            </Card>
          </Grid>

          {/* Performance Metrics */}
          {systemStatus?.health?.service_status === 'healthy' && (
            <Grid item xs={12}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    <SpeedIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                    System Performance
                  </Typography>

                  <Grid container spacing={2}>
                    <Grid item xs={6} md={3}>
                      <Paper sx={{ p: 2, textAlign: 'center', bgcolor: 'success.light' }}>
                        <Typography variant="h4" color="success.dark">
                          <CheckCircleIcon sx={{ fontSize: 40 }} />
                        </Typography>
                        <Typography variant="body2">
                          API Responsive
                        </Typography>
                      </Paper>
                    </Grid>
                    <Grid item xs={6} md={3}>
                      <Paper sx={{ p: 2, textAlign: 'center' }}>
                        <Typography variant="h4" color="primary">
                          <StorageIcon sx={{ fontSize: 40 }} />
                        </Typography>
                        <Typography variant="body2">
                          Data Available
                        </Typography>
                      </Paper>
                    </Grid>
                    <Grid item xs={6} md={3}>
                      <Paper sx={{ p: 2, textAlign: 'center' }}>
                        <Typography variant="h4" color={systemStatus.is_trained ? 'success.main' : 'warning.main'}>
                          {systemStatus.is_trained ? (
                            <CheckCircleIcon sx={{ fontSize: 40 }} />
                          ) : (
                            <WarningIcon sx={{ fontSize: 40 }} />
                          )}
                        </Typography>
                        <Typography variant="body2">
                          {systemStatus.is_trained ? 'Models Ready' : 'Needs Training'}
                        </Typography>
                      </Paper>
                    </Grid>
                    <Grid item xs={6} md={3}>
                      <Paper sx={{ p: 2, textAlign: 'center' }}>
                        <Typography variant="h4" color="info.main">
                          <ComputerIcon sx={{ fontSize: 40 }} />
                        </Typography>
                        <Typography variant="body2">
                          System Online
                        </Typography>
                      </Paper>
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </Grid>
          )}

          {/* Detailed Information */}
          <Grid item xs={12}>
            <Accordion>
              <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography variant="h6">
                  <InfoIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Detailed System Information
                </Typography>
              </AccordionSummary>
              <AccordionDetails>
                <Grid container spacing={2}>
                  {/* System Status Details */}
                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle1" gutterBottom>
                      System Configuration
                    </Typography>
                    <TableContainer component={Paper} variant="outlined">
                      <Table size="small">
                        <TableBody>
                          <TableRow>
                            <TableCell>Models Trained</TableCell>
                            <TableCell>
                              <Chip
                                label={systemStatus?.is_trained ? 'Yes' : 'No'}
                                color={getStatusColor(systemStatus?.is_trained)}
                                size="small"
                              />
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Data Loaded</TableCell>
                            <TableCell>
                              <Chip
                                label={systemStatus?.is_data_loaded ? 'Yes' : 'No'}
                                color={getStatusColor(systemStatus?.is_data_loaded)}
                                size="small"
                              />
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Service Status</TableCell>
                            <TableCell>
                              <Chip
                                label={systemStatus?.health?.service_status || 'Unknown'}
                                color={getStatusColor(systemStatus?.health?.service_status)}
                                size="small"
                              />
                            </TableCell>
                          </TableRow>
                          <TableRow>
                            <TableCell>Last Check</TableCell>
                            <TableCell>{formatTimestamp(systemStatus?.timestamp)}</TableCell>
                          </TableRow>
                        </TableBody>
                      </Table>
                    </TableContainer>
                  </Grid>

                  {/* API Endpoints */}
                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle1" gutterBottom>
                      Available API Endpoints
                    </Typography>
                    <List dense>
                      <ListItem>
                        <ListItemText
                          primary="GET /health"
                          secondary="System health check"
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="POST /predict"
                          secondary="Single composition prediction"
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="POST /analyze"
                          secondary="Detailed compound analysis"
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="POST /screen"
                          secondary="Polymorph screening"
                        />
                      </ListItem>
                      <ListItem>
                        <ListItemText
                          primary="POST /train"
                          secondary="Model training"
                        />
                      </ListItem>
                    </List>
                  </Grid>
                </Grid>

                <Divider sx={{ my: 2 }} />

                <Typography variant="subtitle1" gutterBottom>
                  Troubleshooting
                </Typography>
                <Typography variant="body2" paragraph>
                  If you're experiencing issues:
                </Typography>
                <List dense>
                  <ListItem>
                    <ListItemIcon>
                      <CheckCircleIcon color="primary" />
                    </ListItemIcon>
                    <ListItemText primary="Ensure the backend server is running on port 5000" />
                  </ListItem>
                  <ListItem>
                    <ListItemIcon>
                      <CheckCircleIcon color="primary" />
                    </ListItemIcon>
                    <ListItemText primary="Check that abc3_data.csv is in the correct location" />
                  </ListItem>
                  <ListItem>
                    <ListItemIcon>
                      <CheckCircleIcon color="primary" />
                    </ListItemIcon>
                    <ListItemText primary="Train models if they haven't been trained yet" />
                  </ListItem>
                  <ListItem>
                    <ListItemIcon>
                      <CheckCircleIcon color="primary" />
                    </ListItemIcon>
                    <ListItemText primary="Refresh the page or restart the application" />
                  </ListItem>
                </List>
              </AccordionDetails>
            </Accordion>
          </Grid>
        </Grid>
      )}
    </Box>
  );
};

export default SystemStatus;