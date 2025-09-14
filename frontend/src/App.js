import React, { useState, useEffect } from 'react';
import {
  ThemeProvider,
  createTheme,
  CssBaseline,
  AppBar,
  Toolbar,
  Typography,
  Container,
  Box,
  Tab,
  Tabs,
  Paper,
  Alert,
  Snackbar,
  Chip,
  CircularProgress
} from '@mui/material';
import {
  Science as ScienceIcon,
  Analytics as AnalyticsIcon,
  ModelTraining as TrainingIcon,
  Info as InfoIcon
} from '@mui/icons-material';
import { ToastContainer } from 'react-toastify';
import 'react-toastify/dist/ReactToastify.css';

// Import components
import PredictionInterface from './components/PredictionInterface';
import AnalysisInterface from './components/AnalysisInterface';
import TrainingInterface from './components/TrainingInterface';
import SystemStatus from './components/SystemStatus';

// Import services
import { apiService, handleApiError } from './services/apiService';

// Theme configuration
const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: '#1976d2',
      light: '#42a5f5',
      dark: '#1565c0'
    },
    secondary: {
      main: '#dc004e',
      light: '#ff5983',
      dark: '#9a0036'
    },
    background: {
      default: '#f5f5f5',
      paper: '#ffffff'
    }
  },
  typography: {
    h4: {
      fontWeight: 600,
      color: '#1976d2'
    },
    h6: {
      fontWeight: 500
    }
  },
  components: {
    MuiPaper: {
      styleOverrides: {
        root: {
          borderRadius: 12
        }
      }
    },
    MuiChip: {
      styleOverrides: {
        root: {
          borderRadius: 16
        }
      }
    }
  }
});

function TabPanel({ children, value, index, ...other }) {
  return (
    <div
      role="tabpanel"
      hidden={value !== index}
      id={`tabpanel-${index}`}
      aria-labelledby={`tab-${index}`}
      {...other}
    >
      {value === index && <Box>{children}</Box>}
    </div>
  );
}

function App() {
  const [currentTab, setCurrentTab] = useState(0);
  const [systemStatus, setSystemStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [showError, setShowError] = useState(false);

  // Load system status on component mount
  useEffect(() => {
    loadSystemStatus();
  }, []);

  const loadSystemStatus = async () => {
    try {
      setLoading(true);
      const [statusData, healthData] = await Promise.all([
        apiService.getStatus(),
        apiService.healthCheck()
      ]);
      
      setSystemStatus({
        ...statusData,
        health: healthData
      });
      setError(null);
    } catch (err) {
      const errorInfo = handleApiError(err);
      setError(errorInfo);
      setShowError(true);
    } finally {
      setLoading(false);
    }
  };

  const handleTabChange = (event, newValue) => {
    setCurrentTab(newValue);
  };

  const handleCloseError = () => {
    setShowError(false);
  };

  const getStatusChip = () => {
    if (loading) {
      return <CircularProgress size={20} />;
    }
    
    if (!systemStatus) {
      return <Chip label="Disconnected" color="error" size="small" />;
    }

    const isHealthy = systemStatus.health?.service_status === 'healthy';
    const isModelsLoaded = systemStatus.is_trained;

    if (isHealthy && isModelsLoaded) {
      return <Chip label="Ready" color="success" size="small" />;
    } else if (isHealthy) {
      return <Chip label="Needs Training" color="warning" size="small" />;
    } else {
      return <Chip label="Issues Detected" color="error" size="small" />;
    }
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ flexGrow: 1 }}>
        {/* App Bar */}
        <AppBar position="static" elevation={0}>
          <Toolbar>
            <ScienceIcon sx={{ mr: 2 }} />
            <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
              Perovskite Materials Prediction Platform
            </Typography>
            {getStatusChip()}
          </Toolbar>
        </AppBar>

        {/* Main Content */}
        <Container maxWidth="xl" sx={{ mt: 3, mb: 3 }}>
          {/* Tab Navigation */}
          <Paper sx={{ mb: 3 }}>
            <Tabs
              value={currentTab}
              onChange={handleTabChange}
              indicatorColor="primary"
              textColor="primary"
              variant="fullWidth"
            >
              <Tab
                icon={<ScienceIcon />}
                label="Prediction"
                id="tab-0"
                aria-controls="tabpanel-0"
              />
              <Tab
                icon={<AnalyticsIcon />}
                label="Analysis"
                id="tab-1"
                aria-controls="tabpanel-1"
              />
              <Tab
                icon={<TrainingIcon />}
                label="Training"
                id="tab-2"
                aria-controls="tabpanel-2"
              />
              <Tab
                icon={<InfoIcon />}
                label="System Status"
                id="tab-3"
                aria-controls="tabpanel-3"
              />
            </Tabs>
          </Paper>

          {/* Tab Panels */}
          <TabPanel value={currentTab} index={0}>
            <PredictionInterface systemStatus={systemStatus} />
          </TabPanel>

          <TabPanel value={currentTab} index={1}>
            <AnalysisInterface systemStatus={systemStatus} />
          </TabPanel>

          <TabPanel value={currentTab} index={2}>
            <TrainingInterface 
              systemStatus={systemStatus} 
              onTrainingComplete={loadSystemStatus}
            />
          </TabPanel>

          <TabPanel value={currentTab} index={3}>
            <SystemStatus 
              systemStatus={systemStatus} 
              onRefresh={loadSystemStatus}
              loading={loading}
            />
          </TabPanel>
        </Container>

        {/* Error Snackbar */}
        <Snackbar
          open={showError}
          autoHideDuration={6000}
          onClose={handleCloseError}
          anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
        >
          <Alert 
            onClose={handleCloseError} 
            severity="error" 
            sx={{ width: '100%' }}
          >
            {error?.message || 'An error occurred'}
          </Alert>
        </Snackbar>

        {/* Toast Notifications */}
        <ToastContainer
          position="bottom-right"
          autoClose={5000}
          hideProgressBar={false}
          newestOnTop={false}
          closeOnClick
          rtl={false}
          pauseOnFocusLoss
          draggable
          pauseOnHover
        />
      </Box>
    </ThemeProvider>
  );
}

export default App;