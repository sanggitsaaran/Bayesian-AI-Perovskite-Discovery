import React, { useState } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Chip,
  Divider,
  Paper,
  Alert,
  Tab,
  Tabs,
  Button,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions
} from '@mui/material';
import {
  Science as ScienceIcon,
  Article as ArticleIcon,
  FormatQuote as QuoteIcon,
  LibraryBooks as LibraryBooksIcon,
  Visibility as VisibilityIcon,
  Assignment as AssignmentIcon,
  School as SchoolIcon
} from '@mui/icons-material';

function TabPanel(props) {
  const { children, value, index, ...other } = props;
  return (
    <div
      role="tabpanel"
      hidden={value !== index}
      id={`citations-tabpanel-${index}`}
      aria-labelledby={`citations-tab-${index}`}
      {...other}
    >
      {value === index && <Box sx={{ p: 3 }}>{children}</Box>}
    </div>
  );
}

const CitationsDisplay = ({ supportingCitations, citationSummary }) => {
  const [activeTab, setActiveTab] = useState(0);
  const [selectedQuote, setSelectedQuote] = useState(null);
  const [quoteDialogOpen, setQuoteDialogOpen] = useState(false);

  const handleTabChange = (event, newValue) => {
    setActiveTab(newValue);
  };

  const handleQuoteClick = (citation) => {
    setSelectedQuote(citation);
    setQuoteDialogOpen(true);
  };

  const handleCloseQuoteDialog = () => {
    setQuoteDialogOpen(false);
    setSelectedQuote(null);
  };

  if (!supportingCitations || Object.keys(supportingCitations).length === 0) {
    return null;
  }

  const sections = [
    { key: 'chemical_composition', label: 'Chemical Composition', icon: <ScienceIcon /> },
    { key: 'ml_predictions', label: 'ML Predictions', icon: <AssignmentIcon /> },
    { key: 'property_assessment', label: 'Property Assessment', icon: <SchoolIcon /> },
    { key: 'all_citations', label: 'All Citations', icon: <LibraryBooksIcon /> }
  ];

  const formatAuthors = (authors) => {
    if (!authors) return 'Unknown Authors';
    const authorList = authors.split(',').map(author => author.trim());
    if (authorList.length > 3) {
      return `${authorList.slice(0, 3).join(', ')} et al.`;
    }
    return authorList.join(', ');
  };

  const renderCitation = (citation, index) => (
    <Card key={index} sx={{ mb: 2, border: '1px solid', borderColor: 'divider' }}>
      <CardContent>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 1 }}>
          <Box sx={{ flex: 1 }}>
            <Typography variant="subtitle1" sx={{ fontWeight: 'bold', color: 'primary.main' }}>
              {citation.title || 'Unknown Title'}
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5 }}>
              📝 {formatAuthors(citation.authors)} ({citation.year})
            </Typography>
            <Typography variant="body2" color="text.secondary">
              📖 {citation.journal} • DOI: {citation.doi}
            </Typography>
          </Box>
          <Chip 
            size="small" 
            label={citation.paper_reference} 
            color="primary" 
            variant="outlined"
          />
        </Box>

        <Divider sx={{ my: 1 }} />

        {/* Quoted Text */}
        <Paper sx={{ p: 2, bgcolor: 'grey.50', border: '1px solid', borderColor: 'grey.200' }}>
          <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 1 }}>
            <QuoteIcon sx={{ color: 'primary.main', mt: 0.5, fontSize: '1.2rem' }} />
            <Box sx={{ flex: 1 }}>
              <Typography variant="body2" sx={{ fontStyle: 'italic', lineHeight: 1.5 }}>
                "{citation.quoted_text}"
              </Typography>
              {citation.pdf_section && citation.pdf_section !== 'Unknown Section' && (
                <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                  📄 Source: {citation.pdf_section}
                </Typography>
              )}
            </Box>
          </Box>
        </Paper>

        {/* Context in Analysis */}
        {citation.context_in_analysis && (
          <Box sx={{ mt: 2 }}>
            <Typography variant="caption" color="text.secondary" gutterBottom>
              🔗 Context in Analysis:
            </Typography>
            <Typography variant="body2" sx={{ 
              fontSize: '0.875rem', 
              fontStyle: 'italic',
              color: 'text.secondary',
              mt: 0.5
            }}>
              "{citation.context_in_analysis}"
            </Typography>
          </Box>
        )}

        {/* Relevance Assessment */}
        {citation.relevance_to_compound && (
          <Box sx={{ mt: 1 }}>
            <Chip 
              size="small" 
              label={citation.relevance_to_compound} 
              color="secondary" 
              variant="outlined"
              sx={{ fontSize: '0.75rem' }}
            />
          </Box>
        )}

        {/* View Full Quote Button */}
        <Box sx={{ mt: 2, display: 'flex', justifyContent: 'flex-end' }}>
          <Button
            size="small"
            startIcon={<VisibilityIcon />}
            onClick={() => handleQuoteClick(citation)}
            variant="outlined"
          >
            View Details
          </Button>
        </Box>
      </CardContent>
    </Card>
  );

  return (
    <Card sx={{ mt: 2 }}>
      <CardContent>
        <Typography variant="h6" gutterBottom>
          <LibraryBooksIcon sx={{ mr: 1, verticalAlign: 'middle' }} />
          Supporting Research Citations & Exact Quotes
        </Typography>

        {/* Citation Summary */}
        {citationSummary && (
          <Alert severity="info" sx={{ mb: 2 }}>
            <Typography variant="body2">
              📚 <strong>{citationSummary.total_citations} citations</strong> from{' '}
              <strong>{citationSummary.papers_cited?.length || 0} research papers</strong> supporting this analysis
            </Typography>
          </Alert>
        )}

        {/* Tabs for different sections */}
        <Box sx={{ borderBottom: 1, borderColor: 'divider' }}>
          <Tabs value={activeTab} onChange={handleTabChange} aria-label="citation sections">
            {sections.map((section, index) => {
              const citationCount = supportingCitations[section.key]?.length || 0;
              return (
                <Tab
                  key={section.key}
                  label={
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                      {section.icon}
                      {section.label}
                      {citationCount > 0 && (
                        <Chip size="small" label={citationCount} color="primary" />
                      )}
                    </Box>
                  }
                  disabled={citationCount === 0}
                />
              );
            })}
          </Tabs>
        </Box>

        {/* Tab Panels */}
        {sections.map((section, index) => (
          <TabPanel key={section.key} value={activeTab} index={index}>
            {supportingCitations[section.key]?.length > 0 ? (
              <Box>
                <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                  {section.key === 'all_citations' 
                    ? 'All citations used throughout the analysis'
                    : `Citations supporting the ${section.label.toLowerCase()} section`
                  }
                </Typography>
                {supportingCitations[section.key].map((citation, citationIndex) => 
                  renderCitation(citation, citationIndex)
                )}
              </Box>
            ) : (
              <Typography color="text.secondary" sx={{ textAlign: 'center', py: 4 }}>
                No citations available for this section
              </Typography>
            )}
          </TabPanel>
        ))}

        {/* Quote Detail Dialog */}
        <Dialog 
          open={quoteDialogOpen} 
          onClose={handleCloseQuoteDialog}
          maxWidth="md"
          fullWidth
        >
          <DialogTitle>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <ArticleIcon />
              Citation Details
            </Box>
          </DialogTitle>
          <DialogContent>
            {selectedQuote && (
              <Box>
                <Typography variant="h6" gutterBottom>
                  {selectedQuote.title}
                </Typography>
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  {formatAuthors(selectedQuote.authors)} ({selectedQuote.year})
                </Typography>
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  {selectedQuote.journal} • DOI: {selectedQuote.doi}
                </Typography>
                
                <Divider sx={{ my: 2 }} />
                
                <Typography variant="subtitle2" gutterBottom>
                  Quoted Text:
                </Typography>
                <Paper sx={{ p: 2, bgcolor: 'grey.50', mb: 2 }}>
                  <Typography variant="body1" sx={{ fontStyle: 'italic' }}>
                    "{selectedQuote.quoted_text}"
                  </Typography>
                </Paper>

                {selectedQuote.pdf_section && (
                  <>
                    <Typography variant="subtitle2" gutterBottom>
                      Source Section:
                    </Typography>
                    <Typography variant="body2" gutterBottom>
                      {selectedQuote.pdf_section}
                    </Typography>
                  </>
                )}

                {selectedQuote.context_in_analysis && (
                  <>
                    <Typography variant="subtitle2" gutterBottom sx={{ mt: 2 }}>
                      Context in Analysis:
                    </Typography>
                    <Typography variant="body2" sx={{ fontStyle: 'italic' }}>
                      "{selectedQuote.context_in_analysis}"
                    </Typography>
                  </>
                )}
              </Box>
            )}
          </DialogContent>
          <DialogActions>
            <Button onClick={handleCloseQuoteDialog}>Close</Button>
          </DialogActions>
        </Dialog>
      </CardContent>
    </Card>
  );
};

export default CitationsDisplay;