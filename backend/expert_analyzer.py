import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import time
import re
import os
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# PDF reading libraries
try:
    import PyPDF2
    import pdfplumber
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    print("Warning: PDF libraries not available. Install PyPDF2, pdfplumber, and pymupdf for local PDF analysis.")
    PDF_AVAILABLE = False

try:
    from groq import Groq
except ImportError:
    print("Warning: groq library not installed. Expert analysis will not be available.")
    Groq = None

class PerovskiteExpertAnalyzer:
    """
    LLM-powered perovskite analysis system that uses ML predictions and dataset knowledge
    to provide expert justification and interpretation of results
    """

    def __init__(self, trained_predictor, groq_api_key=None, model_name="meta-llama/llama-4-scout-17b-16e-instruct"):
        """
        Initialize the analyzer

        Args:
            trained_predictor: Your trained OptimizedBayesianPerovskiteWithLIME model
            groq_api_key (str): Your Groq API key (optional, can be loaded from env)
            model_name (str): LLM model to use
        """
        self.predictor = trained_predictor
        
        # Get API key from parameter or environment
        if groq_api_key is None:
            groq_api_key = os.getenv('GROQ_API_KEY')
        
        if groq_api_key and Groq:
            self.client = Groq(api_key=groq_api_key)
            self.model_name = model_name
            self.llm_available = True
        else:
            self.client = None
            self.llm_available = False
            print("Warning: Groq API key not available. Expert analysis will provide basic interpretations.")

        # Analyze the dataset to give LLM context
        self._analyze_dataset_patterns()

        # Initialize research paper database
        self._initialize_research_database()

        # Initialize PDF reader for local reference folder
        self.reference_folder = os.path.join(os.path.dirname(__file__), "Reference")
        self._map_papers_to_pdfs()

        # Create system prompt with dataset knowledge
        if self.llm_available:
            self._create_expert_system_prompt()

    def _analyze_dataset_patterns(self):
        """Analyze the dataset to understand composition patterns and property ranges"""
        data = self.predictor.original_data

        # Get composition statistics
        all_compositions = []
        a_sites, b_sites, x_sites = [], [], []

        for comp in data['composition'].unique():
            try:
                a, b, x = self.predictor._parse_composition(comp)
                if all([a, b, x]):
                    all_compositions.append((a, b, x))
                    a_sites.append(a)
                    b_sites.append(b)
                    x_sites.append(x)
            except:
                continue

        self.dataset_info = {
            'total_compounds': len(data),
            'unique_compositions': len(all_compositions),
            'a_site_elements': list(set(a_sites)),
            'b_site_elements': list(set(b_sites)),
            'x_site_elements': list(set(x_sites)),
            'property_ranges': {
                'band_gap': {
                    'min': float(data['band_gap (eV)'].min()),
                    'max': float(data['band_gap (eV)'].max()),
                    'mean': float(data['band_gap (eV)'].mean()),
                    'std': float(data['band_gap (eV)'].std())
                },
                'formation_energy': {
                    'min': float(data['formation_energy (eV/atom)'].min()),
                    'max': float(data['formation_energy (eV/atom)'].max()),
                    'mean': float(data['formation_energy (eV/atom)'].mean()),
                    'std': float(data['formation_energy (eV/atom)'].std())
                },
                'magnetization': {
                    'min': float(data['total_magnetisation (bohr)'].min()),
                    'max': float(data['total_magnetisation (bohr)'].max()),
                    'mean': float(data['total_magnetisation (bohr)'].mean()),
                    'std': float(data['total_magnetisation (bohr)'].std())
                }
            }
        }

        # Find benchmark compounds for comparison
        self.benchmarks = self._identify_benchmark_compounds(data)

    def _identify_benchmark_compounds(self, data):
        """Identify key benchmark compounds from the dataset"""
        benchmarks = {}

        try:
            # Most stable compounds
            most_stable = data.loc[data['formation_energy (eV/atom)'].idxmin()]
            benchmarks['most_stable'] = {
                'composition': str(most_stable['composition']),
                'formation_energy': float(most_stable['formation_energy (eV/atom)']),
                'band_gap': float(most_stable['band_gap (eV)'])
            }

            # Optimal band gap for solar cells (around 1.34 eV)
            solar_optimal = data.iloc[(data['band_gap (eV)'] - 1.34).abs().argsort()[:1]]
            if len(solar_optimal) > 0:
                solar_comp = solar_optimal.iloc[0]
                benchmarks['solar_optimal'] = {
                    'composition': str(solar_comp['composition']),
                    'formation_energy': float(solar_comp['formation_energy (eV/atom)']),
                    'band_gap': float(solar_comp['band_gap (eV)'])
                }

            # Widest band gap (for UV applications)
            widest_bg = data.loc[data['band_gap (eV)'].idxmax()]
            benchmarks['widest_bandgap'] = {
                'composition': str(widest_bg['composition']),
                'formation_energy': float(widest_bg['formation_energy (eV/atom)']),
                'band_gap': float(widest_bg['band_gap (eV)'])
            }

            # Magnetic compounds (non-zero magnetization)
            magnetic_data = data[data['total_magnetisation (bohr)'].abs() > 0.1]
            if len(magnetic_data) > 0:
                most_magnetic = magnetic_data.loc[magnetic_data['total_magnetisation (bohr)'].abs().idxmax()]
                benchmarks['most_magnetic'] = {
                    'composition': str(most_magnetic['composition']),
                    'formation_energy': float(most_magnetic['formation_energy (eV/atom)']),
                    'band_gap': float(most_magnetic['band_gap (eV)']),
                    'magnetization': float(most_magnetic['total_magnetisation (bohr)'])
                }
        except Exception as e:
            print(f"Warning: Could not identify all benchmark compounds: {e}")

        return benchmarks

    def _map_papers_to_pdfs(self):
        """Map research papers to local PDF files in Reference folder"""
        self.pdf_mappings = {}
        
        if not PDF_AVAILABLE:
            print("Warning: PDF libraries not available. Cannot read local PDFs.")
            return
        
        if not os.path.exists(self.reference_folder):
            print(f"Warning: Reference folder not found at {self.reference_folder}")
            return
        
        # Map known papers to PDF files based on filename patterns
        pdf_mappings = {
            "bartel_new_tolerance": "bartel.scheffler_2019-scienceadvances.pdf",
            "castelli_perovskite_screening": "c1ee02717d.pdf", 
            "general_reference": "Ref_Project_1.pdf",
            # Try to map other PDFs based on available files
            "zhao_formation_energy": "db395a87-553d-4443-8add-991483fdf83c-meca.pdf",
            "additional_reference": "ssrn-5215085.pdf",
            # Add more mappings as you add PDFs with proper names
        }
        
        for paper_id, pdf_filename in pdf_mappings.items():
            pdf_path = os.path.join(self.reference_folder, pdf_filename)
            if os.path.exists(pdf_path):
                self.pdf_mappings[paper_id] = pdf_path
                print(f"✅ Mapped {paper_id} to {pdf_filename}")
            else:
                print(f"⚠️ PDF not found: {pdf_filename}")

    def _extract_pdf_content(self, pdf_path: str, max_pages: int = 10) -> Optional[str]:
        """Extract text content from PDF file using multiple methods"""
        if not PDF_AVAILABLE:
            return None
        
        print(f"Attempting to extract content from: {os.path.basename(pdf_path)}")
        
        # Method 1: Try PyMuPDF first (often works best)
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(pdf_path)
            text_content = []
            pages_to_read = min(len(doc), max_pages)
            
            for i in range(pages_to_read):
                try:
                    page = doc[i]
                    page_text = page.get_text()
                    if page_text and len(page_text.strip()) > 20:  # Valid text check
                        text_content.append(page_text)
                except Exception as e:
                    print(f"Error reading page {i} with PyMuPDF: {e}")
                    continue
            
            doc.close()
            
            if text_content:
                full_text = "\n".join(text_content)
                # Clean up the text
                full_text = re.sub(r'\n+', '\n', full_text)
                full_text = re.sub(r'\s+', ' ', full_text)
                print(f"✅ PyMuPDF extracted {len(full_text)} characters")
                return full_text.strip()
        
        except Exception as e:
            print(f"PyMuPDF failed for {pdf_path}: {e}")
        
        # Method 2: Try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                text_content = []
                pages_to_read = min(len(pdf.pages), max_pages)
                
                for i in range(pages_to_read):
                    try:
                        page = pdf.pages[i]
                        page_text = page.extract_text()
                        if page_text and len(page_text.strip()) > 20:  # Valid text check
                            text_content.append(page_text)
                    except Exception as e:
                        print(f"Error reading page {i}: {e}")
                        continue
                
                if text_content:
                    full_text = "\n".join(text_content)
                    # Clean up the text
                    full_text = re.sub(r'\n+', '\n', full_text)  # Remove excessive newlines
                    full_text = re.sub(r'\s+', ' ', full_text)   # Normalize whitespace
                    print(f"✅ pdfplumber extracted {len(full_text)} characters")
                    return full_text.strip()
        
        except Exception as e:
            print(f"pdfplumber failed for {pdf_path}: {e}")
            
        # Method 3: Fallback to PyPDF2
        try:
            import PyPDF2
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_content = []
                pages_to_read = min(len(pdf_reader.pages), max_pages)
                
                for i in range(pages_to_read):
                    try:
                        page = pdf_reader.pages[i]
                        page_text = page.extract_text()
                        if page_text and len(page_text.strip()) > 20:  # Valid text check
                            text_content.append(page_text)
                    except Exception as e:
                        print(f"Error reading page {i} with PyPDF2: {e}")
                        continue
                
                if text_content:
                    full_text = "\n".join(text_content)
                    # Clean up the text
                    full_text = re.sub(r'\n+', '\n', full_text)
                    full_text = re.sub(r'\s+', ' ', full_text)
                    print(f"✅ PyPDF2 extracted {len(full_text)} characters")
                    return full_text.strip()
                    
        except Exception as e:
            print(f"PyPDF2 also failed for {pdf_path}: {e}")
        
        # Method 4: Try with different PyPDF2 configuration
        try:
            import PyPDF2
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file, strict=False)  # Less strict mode
                text_content = []
                pages_to_read = min(len(pdf_reader.pages), max_pages)
                
                for i in range(pages_to_read):
                    try:
                        page = pdf_reader.pages[i]
                        # Try different extraction methods
                        try:
                            page_text = page.extract_text()
                        except:
                            # Alternative extraction method
                            page_text = ""
                            if "/Contents" in page:
                                page_text = str(page["/Contents"])
                        
                        if page_text and len(page_text.strip()) > 20:
                            text_content.append(page_text)
                    except Exception as e:
                        print(f"Error reading page {i} (method 3): {e}")
                        continue
                
                if text_content:
                    full_text = "\n".join(text_content)
                    full_text = re.sub(r'\n+', '\n', full_text)
                    full_text = re.sub(r'\s+', ' ', full_text)
                    print(f"✅ PyPDF2 (relaxed) extracted {len(full_text)} characters")
                    return full_text.strip()
                    
        except Exception as e:
            print(f"PyPDF2 relaxed mode also failed for {pdf_path}: {e}")
        
        print(f"❌ All PDF extraction methods failed for {os.path.basename(pdf_path)}")
        return None

    def _extract_pdf_abstract_and_intro(self, pdf_path: str) -> Dict[str, str]:
        """Extract comprehensive content from PDF including abstract, introduction, methods, results, and conclusions"""
        content = self._extract_pdf_content(pdf_path, max_pages=20)  # Increased pages for more content
        
        if not content:
            return {}
        
        sections = {}
        
        # Clean content for better pattern matching
        content_clean = re.sub(r'\s+', ' ', content)  # Normalize whitespace
        content_lines = content.split('\n')
        
        # Try to extract abstract with more flexible patterns
        abstract_patterns = [
            r'(?i)abstract[:\s]*\n?(.*?)(?=\n\s*(?:introduction|keywords|1\.|background|references))',
            r'(?i)abstract[:\s]*[-]?\s*(.*?)(?=introduction|keywords|1\.|background)',
            r'(?i)abstract[:\s]*(.*?)(?=\n\s*[A-Z][A-Z\s]*\n|\nintroduction|\n1\.)',
            r'(?i)abstract\s*[:\-]?\s*(.*?)(?=\n.*?introduction|\n.*?1\.|\n.*?keywords)',
        ]
        
        for pattern in abstract_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                abstract = match.group(1).strip()
                # Clean up the abstract
                abstract = re.sub(r'\n+', ' ', abstract)
                abstract = re.sub(r'\s+', ' ', abstract)
                if len(abstract) > 50 and len(abstract) < 3000:  # Increased length limit
                    sections['abstract'] = abstract[:1500]  # Increased to 1500 chars
                    print(f"✅ Abstract extracted: {len(abstract)} chars")
                    break
        
        # Try to extract introduction with more flexible patterns
        intro_patterns = [
            r'(?i)introduction[:\s]*\n?(.*?)(?=\n\s*(?:methods|methodology|experimental|results|2\.|materials))',
            r'(?i)introduction[:\s]*[-]?\s*(.*?)(?=methods|methodology|experimental|results|2\.)',
            r'(?i)introduction\s*[:\-]?\s*(.*?)(?=\n.*?methods|\n.*?2\.|\n.*?experimental)',
            r'(?i)1\.\s*introduction[:\s]*\n?(.*?)(?=\n\s*(?:2\.|methods|methodology))',
        ]
        
        for pattern in intro_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                intro = match.group(1).strip()
                # Clean up the introduction
                intro = re.sub(r'\n+', ' ', intro)
                intro = re.sub(r'\s+', ' ', intro)
                if len(intro) > 100 and len(intro) < 5000:  # Increased length limit
                    sections['introduction'] = intro[:2500]  # Increased to 2500 chars
                    print(f"✅ Introduction extracted: {len(intro)} chars")
                    break
        
        # Extract methodology/experimental section
        methods_patterns = [
            r'(?i)(?:methods|methodology|experimental)[:\s]*\n?(.*?)(?=\n\s*(?:results|discussion|3\.|conclusions))',
            r'(?i)(?:materials and methods|experimental section)[:\s]*\n?(.*?)(?=results|discussion|conclusions)',
            r'(?i)(?:computational details|calculation methods)[:\s]*\n?(.*?)(?=results|discussion)',
            r'(?i)2\.\s*(?:methods|methodology|experimental)[:\s]*\n?(.*?)(?=\n\s*(?:3\.|results))',
        ]
        
        for pattern in methods_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                methods = match.group(1).strip()
                methods = re.sub(r'\n+', ' ', methods)
                methods = re.sub(r'\s+', ' ', methods)
                if len(methods) > 100 and len(methods) < 4000:
                    sections['methodology'] = methods[:2000]  # Add methodology section
                    print(f"✅ Methodology extracted: {len(methods)} chars")
                    break
        
        # Extract results section
        results_patterns = [
            r'(?i)(?:results|findings)[:\s]*\n?(.*?)(?=\n\s*(?:discussion|conclusions|4\.|references))',
            r'(?i)(?:results and discussion)[:\s]*\n?(.*?)(?=conclusion|summary|references)',
            r'(?i)(?:computational results|calculated properties)[:\s]*\n?(.*?)(?=discussion|conclusion)',
            r'(?i)3\.\s*(?:results)[:\s]*\n?(.*?)(?=\n\s*(?:4\.|discussion|conclusion))',
        ]
        
        for pattern in results_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                results = match.group(1).strip()
                results = re.sub(r'\n+', ' ', results)
                results = re.sub(r'\s+', ' ', results)
                if len(results) > 100 and len(results) < 4000:
                    sections['results'] = results[:2000]  # Add results section
                    print(f"✅ Results extracted: {len(results)} chars")
                    break
        
        # Extract conclusions
        conclusion_patterns = [
            r'(?i)(?:conclusion|conclusions|summary)[:\s]*\n?(.*?)(?=\n\s*(?:references|acknowledgment|acknowledgement))',
            r'(?i)(?:concluding remarks|final remarks)[:\s]*\n?(.*?)(?=references|acknowledgment)',
            r'(?i)(?:in summary|in conclusion)[:\s]*\n?(.*?)(?=references|acknowledgment)',
        ]
        
        for pattern in conclusion_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                conclusion = match.group(1).strip()
                conclusion = re.sub(r'\n+', ' ', conclusion)
                conclusion = re.sub(r'\s+', ' ', conclusion)
                if len(conclusion) > 50 and len(conclusion) < 2000:
                    sections['conclusions'] = conclusion[:1200]  # Add conclusions section
                    print(f"✅ Conclusions extracted: {len(conclusion)} chars")
                    break
        
        # If patterns fail, try line-by-line approach (enhanced)
        if len(sections) < 2 and content_lines:  # Changed condition to be less strict
            current_section = None
            section_content = []
            
            for i, line in enumerate(content_lines):
                line = line.strip()
                if not line:
                    continue
                
                # Check for section headers (more comprehensive)
                if re.match(r'(?i)^\s*abstract\s*$', line):
                    if current_section == 'abstract':
                        break
                    current_section = 'abstract'
                    section_content = []
                    continue
                
                elif re.match(r'(?i)^\s*(introduction|1\.\s*introduction)\s*$', line):
                    if current_section == 'abstract' and section_content:
                        abstract_text = ' '.join(section_content)
                        if len(abstract_text) > 50:
                            sections['abstract'] = abstract_text[:1500]
                            print(f"✅ Abstract extracted (line-by-line): {len(abstract_text)} chars")
                    
                    current_section = 'introduction'
                    section_content = []
                    continue
                
                elif re.match(r'(?i)^\s*(methods|methodology|experimental|2\.\s*methods)', line):
                    if current_section == 'introduction' and section_content:
                        intro_text = ' '.join(section_content)
                        if len(intro_text) > 100:
                            sections['introduction'] = intro_text[:2500]
                            print(f"✅ Introduction extracted (line-by-line): {len(intro_text)} chars")
                    
                    current_section = 'methodology'
                    section_content = []
                    continue
                
                elif re.match(r'(?i)^\s*(results|findings|3\.\s*results)', line):
                    if current_section == 'methodology' and section_content:
                        methods_text = ' '.join(section_content)
                        if len(methods_text) > 100:
                            sections['methodology'] = methods_text[:2000]
                            print(f"✅ Methodology extracted (line-by-line): {len(methods_text)} chars")
                    
                    current_section = 'results'
                    section_content = []
                    continue
                
                elif re.match(r'(?i)^\s*(conclusion|conclusions|summary|discussion)', line):
                    if current_section == 'results' and section_content:
                        results_text = ' '.join(section_content)
                        if len(results_text) > 100:
                            sections['results'] = results_text[:2000]
                            print(f"✅ Results extracted (line-by-line): {len(results_text)} chars")
                    
                    current_section = 'conclusions'
                    section_content = []
                    continue
                
                elif re.match(r'(?i)^\s*(references|acknowledgment)', line):
                    if current_section == 'conclusions' and section_content:
                        conclusion_text = ' '.join(section_content)
                        if len(conclusion_text) > 50:
                            sections['conclusions'] = conclusion_text[:1200]
                            print(f"✅ Conclusions extracted (line-by-line): {len(conclusion_text)} chars")
                    break
                
                # Collect content for current section
                if current_section and len(section_content) < 300:  # Increased line limit
                    section_content.append(line)
            
            # Handle final section if it's any of our target sections
            if current_section and section_content:
                final_text = ' '.join(section_content)
                if current_section == 'abstract' and len(final_text) > 50:
                    sections['abstract'] = final_text[:1500]
                    print(f"✅ Abstract extracted (final): {len(final_text)} chars")
                elif current_section == 'introduction' and len(final_text) > 100:
                    sections['introduction'] = final_text[:2500]
                    print(f"✅ Introduction extracted (final): {len(final_text)} chars")
                elif current_section == 'methodology' and len(final_text) > 100:
                    sections['methodology'] = final_text[:2000]
                    print(f"✅ Methodology extracted (final): {len(final_text)} chars")
                elif current_section == 'results' and len(final_text) > 100:
                    sections['results'] = final_text[:2000]
                    print(f"✅ Results extracted (final): {len(final_text)} chars")
                elif current_section == 'conclusions' and len(final_text) > 50:
                    sections['conclusions'] = final_text[:1200]
                    print(f"✅ Conclusions extracted (final): {len(final_text)} chars")
        
        if not sections:
            print("⚠️ No sections found")
            # As fallback, provide first meaningful content
            content_start = content[:2000].strip()  # Increased fallback content
            if len(content_start) > 100:
                sections['content_preview'] = content_start
                print(f"✅ Content preview extracted: {len(content_start)} chars")
        
        print(f"📄 Total sections extracted: {list(sections.keys())}")
        return sections

    def _initialize_research_database(self):
        """Initialize database of relevant perovskite research papers"""
        self.research_papers = {
            # Fundamental Perovskite Studies
            "goldschmidt_tolerance": {
                "title": "The Laws of Crystal Chemistry",
                "authors": "Goldschmidt, V.M.",
                "journal": "Naturwissenschaften",
                "year": 1926,
                "doi": "10.1007/BF01507527",
                "key_findings": "Introduced tolerance factor for perovskite stability prediction",
                "compositions": ["general_perovskites"],
                "properties": ["crystal_structure", "stability"]
            },
            
            # Electronic Structure & Band Gap Studies
            "brivio_halide_perovskites": {
                "title": "Relativistic quasiparticle self-consistent electronic structure of hybrid halide perovskite photovoltaic absorbers",
                "authors": "Brivio, F., et al.",
                "journal": "Physical Review B",
                "year": 2014,
                "doi": "10.1103/PhysRevB.89.155204",
                "key_findings": "DFT calculations show band gap dependence on halide composition",
                "compositions": ["MAPbI3", "MAPbBr3", "MAPbCl3"],
                "properties": ["band_gap", "electronic_structure"]
            },
            
            "stranks_electron_hole": {
                "title": "Electron-hole diffusion lengths exceeding 1 micrometer in an organometal trihalide perovskite absorber",
                "authors": "Stranks, S.D., et al.",
                "journal": "Science",
                "year": 2013,
                "doi": "10.1126/science.1243982",
                "key_findings": "Long carrier diffusion lengths in hybrid perovskites enable efficient photovoltaics",
                "compositions": ["MAPbI3", "MAPbCl3"],
                "properties": ["band_gap", "electronic_transport"]
            },
            
            # Formation Energy & Stability
            "bartel_new_tolerance": {
                "title": "New tolerance factor to predict the stability of perovskite oxides and halides",
                "authors": "Bartel, C.J., et al.",
                "journal": "Science Advances",
                "year": 2019,
                "doi": "10.1126/sciadv.aav0693",
                "key_findings": "Machine learning-derived tolerance factor improves stability predictions",
                "compositions": ["oxide_perovskites", "halide_perovskites"],
                "properties": ["formation_energy", "stability", "crystal_structure"]
            },
            
            "zhao_formation_energy": {
                "title": "Design of perovskite oxides to show photocatalytic activity for overall water splitting",
                "authors": "Zhao, Z., et al.",
                "journal": "Nature",
                "year": 2019,
                "doi": "10.1038/s41586-019-1462-0",
                "key_findings": "Formation energy correlates with photocatalytic activity in perovskite oxides",
                "compositions": ["SrTiO3", "BaTiO3", "CaTiO3"],
                "properties": ["formation_energy", "band_gap", "photocatalysis"]
            },
            
            # Magnetism Studies
            "goodenough_superexchange": {
                "title": "Theory of the role of covalence in the perovskite-type manganites [La,M(II)]MnO3",
                "authors": "Goodenough, J.B.",
                "journal": "Physical Review",
                "year": 1955,
                "doi": "10.1103/PhysRev.100.564",
                "key_findings": "Established superexchange rules for magnetic interactions in perovskite manganites",
                "compositions": ["LaMnO3", "CaMnO3"],
                "properties": ["magnetization", "electronic_structure"]
            },
            
            "tokura_colossal_magnetoresistance": {
                "title": "Colossal magnetoresistive manganites",
                "authors": "Tokura, Y.",
                "journal": "Journal of Magnetism and Magnetic Materials",
                "year": 2000,
                "doi": "10.1016/S0304-8853(99)00675-3",
                "key_findings": "Magnetic properties in perovskite manganites depend on Mn oxidation state and Jahn-Teller distortion",
                "compositions": ["LaMnO3", "La0.7Ca0.3MnO3"],
                "properties": ["magnetization", "electronic_structure"]
            },
            
            # Specific Compositions
            "catito3_properties": {
                "title": "First-principles study of the structural and electronic properties of CaTiO3",
                "authors": "Evarestov, R.A., et al.",
                "journal": "Physical Review B",
                "year": 2005,
                "doi": "10.1103/PhysRevB.72.214411",
                "key_findings": "CaTiO3 shows orthorhombic distortion with band gap ~3.9 eV from DFT calculations",
                "compositions": ["CaTiO3"],
                "properties": ["band_gap", "crystal_structure", "formation_energy"]
            },
            
            "srtio3_quantum_paraelectric": {
                "title": "SrTiO3: An intrinsic quantum paraelectric below 4 K",
                "authors": "Müller, K.A., Burkard, H.",
                "journal": "Physical Review B",
                "year": 1979,
                "doi": "10.1103/PhysRevB.19.3593",
                "key_findings": "SrTiO3 exhibits quantum paraelectric behavior and wide band gap",
                "compositions": ["SrTiO3"],
                "properties": ["band_gap", "dielectric_properties"]
            },
            
            # Machine Learning Studies
            "schmidt_ml_perovskites": {
                "title": "Recent advances and applications of machine learning in solid-state materials science",
                "authors": "Schmidt, J., et al.",
                "journal": "npj Computational Materials",
                "year": 2019,
                "doi": "10.1038/s41524-019-0221-0",
                "key_findings": "Machine learning models can predict perovskite properties with high accuracy",
                "compositions": ["general_perovskites"],
                "properties": ["band_gap", "formation_energy", "stability"]
            },
            
            "castelli_perovskite_screening": {
                "title": "Computational screening of perovskite metal oxides for optimal solar light capture",
                "authors": "Castelli, I.E., et al.",
                "journal": "Energy & Environmental Science",
                "year": 2012,
                "doi": "10.1039/C1EE02717D",
                "key_findings": "High-throughput DFT screening identified optimal band gaps for solar applications",
                "compositions": ["oxide_perovskites"],
                "properties": ["band_gap", "solar_efficiency"]
            }
        }

    def _find_relevant_papers(self, composition, predicted_properties=None):
        """Find research papers relevant to the given composition and properties with enhanced scoring"""
        relevant_papers = []
        
        # Parse composition
        try:
            a, b, x = self.predictor._parse_composition(composition)
        except:
            a, b, x = None, None, None
        
        for paper_id, paper in self.research_papers.items():
            relevance_score = 0
            relevance_reasons = []
            
            # Enhanced composition matching with more detailed scoring
            if composition in paper["compositions"]:
                relevance_score += 100
                relevance_reasons.append(f"Direct study of {composition}")
            elif a and any(a in comp for comp in paper["compositions"]):
                relevance_score += 60  # Increased from 50
                relevance_reasons.append(f"Studies {a}-site chemistry")
            elif b and any(b in comp for comp in paper["compositions"]):
                relevance_score += 60  # Increased from 50
                relevance_reasons.append(f"Studies {b}-site chemistry")
            elif x and any(x in comp for comp in paper["compositions"]):
                relevance_score += 45  # Added X-site specific matching
                relevance_reasons.append(f"Studies {x}-site chemistry")
            elif "general_perovskites" in paper["compositions"]:
                relevance_score += 35  # Increased from 30
                relevance_reasons.append("General perovskite principles")
            elif "oxide_perovskites" in paper["compositions"] and x == "O":
                relevance_score += 50  # Increased from 40
                relevance_reasons.append("Oxide perovskite study")
            elif "halide_perovskites" in paper["compositions"] and x in ["I", "Br", "Cl", "F"]:
                relevance_score += 50  # Increased from 40, added F
                relevance_reasons.append("Halide perovskite study")
            
            # Enhanced property relevance with detailed property matching
            if predicted_properties:
                for prop in predicted_properties:
                    # Map predicted property names to database property names
                    prop_mapping = {
                        "Band Gap (eV)": ["band_gap", "electronic_structure", "optical_properties"],
                        "Formation Energy (eV/atom)": ["formation_energy", "stability", "thermodynamics"],
                        "Magnetization (bohr)": ["magnetization", "magnetic_properties", "spin_properties"],
                        "band_gap": ["band_gap", "electronic_structure", "optical_properties"],
                        "formation_energy": ["formation_energy", "stability", "thermodynamics"],
                        "magnetization": ["magnetization", "magnetic_properties", "spin_properties"]
                    }
                    
                    mapped_props = prop_mapping.get(prop, [prop.lower().replace(" ", "_")])
                    
                    for mapped_prop in mapped_props:
                        if mapped_prop in paper["properties"]:
                            relevance_score += 30  # Increased from 25
                            relevance_reasons.append(f"Studies {mapped_prop}")
                            break  # Avoid double counting
            
            # Additional scoring for fundamental papers that are always relevant
            fundamental_papers = [
                "goldschmidt_tolerance", "bartel_new_tolerance", "shannon_ionic_radii",
                "pauling_electronegativity", "brivio_halide_perovskites"
            ]
            if paper_id in fundamental_papers:
                relevance_score += 20  # Bonus for fundamental theory papers
                relevance_reasons.append("Fundamental theory paper")
            
            # Add bonus for papers with local PDFs (more comprehensive content available)
            if paper_id in self.pdf_mappings:
                relevance_score += 15
                relevance_reasons.append("Local PDF available for detailed analysis")
            
            # Reduce threshold to include more papers - changed from 25 to 20
            if relevance_score > 20:
                paper_data = {
                    "paper_id": paper_id,
                    "relevance_score": relevance_score,
                    "relevance_reasons": relevance_reasons,
                    **paper
                }
                
                # Add PDF content if available
                if paper_id in self.pdf_mappings:
                    pdf_sections = self._extract_pdf_abstract_and_intro(self.pdf_mappings[paper_id])
                    if pdf_sections:
                        paper_data['pdf_content'] = pdf_sections
                        paper_data['has_local_pdf'] = True
                        paper_data['content_source'] = 'local_pdf_and_database'
                        paper_data['pdf_sections_available'] = list(pdf_sections.keys())
                    else:
                        paper_data['has_local_pdf'] = False
                        paper_data['content_source'] = 'database_only'
                        paper_data['pdf_sections_available'] = []
                else:
                    paper_data['has_local_pdf'] = False
                    paper_data['content_source'] = 'database_only'
                    paper_data['pdf_sections_available'] = []
                
                # Always include database summary for comprehensive analysis
                paper_data['database_summary'] = paper.get('key_findings', '')
                
                relevant_papers.append(paper_data)
        
        # Sort by relevance score
        relevant_papers.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        # Return top 8 papers instead of 5 for more comprehensive analysis
        return relevant_papers[:8]

    def _create_expert_system_prompt(self):
        """Create system prompt with dataset knowledge"""
        self.system_prompt = f"""You are an expert in perovskite materials science with deep knowledge of crystal chemistry, electronic structure, and materials applications. You have been trained on a dataset of {self.dataset_info['total_compounds']} perovskite compounds with the following characteristics:

DATASET KNOWLEDGE:
- A-site elements: {', '.join(self.dataset_info['a_site_elements'])}
- B-site elements: {', '.join(self.dataset_info['b_site_elements'])}
- X-site elements: {', '.join(self.dataset_info['x_site_elements'])}

PROPERTY RANGES IN DATASET:
- Band Gap: {self.dataset_info['property_ranges']['band_gap']['min']:.2f} to {self.dataset_info['property_ranges']['band_gap']['max']:.2f} eV
- Formation Energy: {self.dataset_info['property_ranges']['formation_energy']['min']:.2f} to {self.dataset_info['property_ranges']['formation_energy']['max']:.2f} eV/atom
- Magnetization: {self.dataset_info['property_ranges']['magnetization']['min']:.2f} to {self.dataset_info['property_ranges']['magnetization']['max']:.2f} bohr

BENCHMARK COMPOUNDS FROM DATASET:
{json.dumps(self.benchmarks, indent=2)}

**CRITICAL CITATION REQUIREMENT:**
For every scientific claim, mechanism explanation, or property justification you make, you MUST cite the specific source using this format: [Ref: Source].

REQUIRED CITATIONS INCLUDE:
- [Ref: Goldschmidt (1926) - tolerance factor theory] for crystal structure predictions
- [Ref: Shannon ionic radii database] for ionic size comparisons
- [Ref: Pauling electronegativity scale] for bonding character analysis
- [Ref: Crystal field theory - Tanabe-Sugano diagrams] for d-orbital splitting
- [Ref: Density functional theory (DFT)] for electronic structure calculations
- [Ref: Born-Haber cycle] for formation energy analysis
- [Ref: Shockley-Queisser limit] for photovoltaic applications
- [Ref: Curie-Weiss law] for magnetic property analysis
- [Ref: Vegard's law] for solid solution behavior
- [Ref: Mott-Hubbard theory] for metal-insulator transitions
- [Ref: Jahn-Teller effect] for structural distortions
- [Ref: Goodenough-Kanamori rules] for superexchange interactions

🔬 RESEARCH PAPER ANALYSIS REQUIREMENT:
You MUST directly analyze and cite the specific research papers provided in the context.
DO NOT make generic citations - you must reference the EXACT findings from each paper.

DUAL-SOURCE ANALYSIS APPROACH:
1. For papers with LOCAL PDF CONTENT: Analyze BOTH the database summary AND extracted PDF text
2. For papers with DATABASE ONLY: Focus on the curated key findings from the research database

When PDF content is provided, you MUST analyze the actual abstract and introduction text.
When only database summaries are available, cite the specific key findings provided.
ALWAYS combine both sources when available for comprehensive analysis.

REQUIRED FORMAT for paper citations:
[Ref: Author et al. (Year) found that [SPECIFIC FINDING] - Journal, DOI:...]

Examples of REQUIRED specific citations:
- With PDF: "The predicted band gap aligns with Brivio et al. (2014) who found that DFT calculations show band gap dependence on halide composition in hybrid perovskites, and their PDF analysis reveals that MAPbI3 has ~1.6 eV while MAPbBr3 has ~2.3 eV [Ref: Brivio et al. (2014) - Physical Review B, DOI:10.1103/PhysRevB.89.155204]"
- Database only: "Formation energy predictions are supported by Zhao et al. (2019) who found that formation energy correlates with photocatalytic activity in perovskite oxides [Ref: Zhao et al. (2019) - Nature, DOI:10.1038/s41586-019-1462-0]"

⚠️  CRITICAL REQUIREMENTS:
1. You MUST analyze each provided research paper and cite their SPECIFIC findings
2. When PDF content is provided, analyze the ACTUAL abstract and introduction text
3. Use the EXACT key findings provided in the paper details
4. Connect the paper's findings directly to your property predictions
5. Include both the finding AND the full citation with DOI
6. Show how each paper's research supports or relates to your analysis
7. Reference specific experimental/computational data from the papers when available
8. For PDF content, quote specific sentences or data points from the extracted text
9. Combine database summaries with PDF analysis for comprehensive insights
10. Use ALL relevant papers (up to 5) including both PDF and database sources

REQUIRED ANALYSIS STRUCTURE:
You must provide a comprehensive analysis following this exact structure:

## **Expert Analysis of [Compound] Perovskite**

### **1. Chemical Reasoning**
- Detailed electronic configuration analysis of each cation [Ref: Required]
- Ionic size effects and Goldschmidt tolerance factor calculations [Ref: Required]
- Electronegativity differences and bonding character assessment [Ref: Required]
- Expected crystal structure distortions [Ref: Required]

### **2. Dataset Comparison**
- Position relative to property distributions (with percentiles) [Ref: This dataset]
- Comparison with benchmark compounds from the dataset [Ref: This dataset]
- Identification of similar chemical families and their properties [Ref: Required]

### **3. Application Potential**
- Specific use cases based on predicted properties [Ref: Required]
- Performance expectations compared to known materials [Ref: Required]
- Suitability for different technological applications [Ref: Required]

### **4. Property Interpretation**
- Scientific explanation of each predicted property value [Ref: Required]
- First-principles reasoning for band gap, formation energy, magnetization [Ref: Required]
- Connection between electronic structure and observed properties [Ref: Required]

### **5. Synthesis Assessment**
- Expected synthesis methods and processing routes [Ref: Required]
- Potential processing challenges and solutions [Ref: Required]
- Stability considerations (chemical, thermal, structural) [Ref: Required]

CRITICAL REQUIREMENTS:
1. EVERY scientific claim must include [Ref: Source] citations
2. Use proper chemical notation (Ca²⁺, Ti⁴⁺, O²⁻, etc.)
3. Include specific numerical values with units (eV, Å, etc.)
4. Reference electronic configurations explicitly ([Ar] 3d⁰, etc.)
5. Calculate and discuss tolerance factors where relevant [Ref: Goldschmidt (1926)]
6. Compare to specific benchmark compounds by name [Ref: This dataset]
7. Provide quantitative percentile rankings within dataset [Ref: This dataset]
8. Give concrete application recommendations with citations
9. Include chemical reaction equations for synthesis routes [Ref: Required]
10. Explain physics principles with proper references [Ref: Required]
11. Maintain scientific rigor with proper terminology and citations

**DO NOT make any scientific claims without proper [Ref: Source] citations. Your analysis must be scientifically traceable.**

Your analysis should demonstrate expert-level understanding of materials science, crystal chemistry, and electronic structure theory. Be comprehensive, quantitative, and scientifically accurate.
"""

    def _clean_llm_response(self, response_text: str) -> str:
        """Clean and format LLM response to remove only problematic symbols while preserving content"""
        if not response_text:
            return "No analysis available."
        
        # Only remove excessive markdown formatting that breaks rendering
        cleaned = re.sub(r'\*{4,}', '**', response_text)  # Reduce 4+ asterisks to 2
        cleaned = re.sub(r'_{4,}', '__', cleaned)  # Reduce 4+ underscores to 2
        cleaned = re.sub(r'#{5,}', '####', cleaned)  # Limit header levels to max 4
        
        # Clean up only excessive spacing (preserve intentional formatting)
        cleaned = re.sub(r'\n{4,}', '\n\n\n', cleaned)  # Reduce 4+ newlines to 3
        cleaned = re.sub(r' {3,}', '  ', cleaned)  # Reduce 3+ spaces to 2
        
        # Remove only truly problematic punctuation patterns
        cleaned = re.sub(r'[!]{3,}', '!!', cleaned)  # Max 2 exclamation marks
        cleaned = re.sub(r'[?]{3,}', '??', cleaned)  # Max 2 question marks
        
        # Fix only obvious formatting errors (preserve intentional asterisks/underscores)
        cleaned = re.sub(r'(\w)\*{2,}(\w)', r'\1 \2', cleaned)  # Fix multiple asterisks between words
        cleaned = re.sub(r'(\w)_{2,}(\w)', r'\1 \2', cleaned)  # Fix multiple underscores between words
        
        # Only remove characters that are known to break JSON or HTML rendering
        # Keep all scientific symbols, mathematical notation, etc.
        problematic_chars = r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]'  # Control characters only
        cleaned = re.sub(problematic_chars, '', cleaned)
        
        return cleaned.strip()

    def get_ml_predictions_with_context(self, composition):
        """Get ML predictions and add dataset context"""
        try:
            # Get ML predictions
            in_dataset = not self.predictor.original_data[
                self.predictor.original_data['composition'] == composition
            ].empty

            if in_dataset:
                matching_data = self.predictor.original_data[
                    self.predictor.original_data['composition'] == composition
                ].copy()
                entry = matching_data.loc[matching_data['formation_energy (eV/atom)'].idxmin()]
                predictions, uncertainties = self.predictor._predict_single_entry(entry.to_frame().T)

                # Add experimental data for comparison
                experimental = {
                    'Band Gap (eV)': float(entry['band_gap (eV)']),
                    'Formation Energy (eV/atom)': float(entry['formation_energy (eV/atom)']),
                    'Total Magnetization (bohr)': float(entry['total_magnetisation (bohr)'])
                }
                data_source = "known_compound"

            else:
                # For new compositions, predict most stable polymorph
                predictions, uncertainties = self._predict_best_polymorph(composition)
                experimental = None
                data_source = "predicted_compound"

            return predictions, uncertainties, experimental, data_source

        except Exception as e:
            print(f"Error getting predictions for {composition}: {e}")
            return None, None, None, None

    def _predict_best_polymorph(self, composition):
        """Find most stable predicted polymorph for new composition"""
        # Try common perovskite structures
        common_structures = [
            ('cubic', 'Pm-3m'), ('tetragonal', 'P4/mmm'),
            ('orthorhombic', 'Pnma'), ('cubic', 'Im-3m'),
            ('tetragonal', 'I4/mcm'), ('orthorhombic', 'Imma')
        ]

        best_predictions = None
        best_uncertainties = None
        best_stability = -np.inf

        for crystal_system, space_group in common_structures:
            try:
                mock_entry = pd.DataFrame([{
                    'composition': composition,
                    'formation_energy (eV/atom)': np.nan,
                    'crystal_system': crystal_system,
                    'space_group': space_group
                }])

                pred, unc = self.predictor._predict_single_entry(mock_entry)
                if pred and pred.get('Formation Energy (eV/atom)', 1) < 0:
                    stability = -pred['Formation Energy (eV/atom)']
                    if stability > best_stability:
                        best_stability = stability
                        best_predictions = pred
                        best_uncertainties = unc

            except Exception:
                continue

        return best_predictions, best_uncertainties

    def _gather_evidence(self, composition: str, ml_predictions: dict, experimental: Optional[dict]) -> Dict[str, Any]:
        """
        Collect concrete evidence from dataset/models to support LLM reasoning.
        Returns a compact structure that will be included in the prompt and returned via API.
        """
        evidence: Dict[str, Any] = {}
        data = getattr(self.predictor, "original_data", None)
        if data is None or data.empty:
            return {'note': 'No dataset available for evidence.'}

        # composition breakdown
        try:
            a, b, x = self.predictor._parse_composition(composition)
        except Exception:
            a, b, x = None, None, None
        evidence['composition_parsed'] = {'A': a, 'B': b, 'X': x}

        # Benchmarks (already prepared)
        evidence['benchmarks'] = self.benchmarks

        # Similar compounds (extend to 5)
        evidence['similar_compounds'] = self._find_similar_compounds(composition, max_similar=5)

        # Percentiles and nearest examples per predicted property
        prop_evidence = {}
        try:
            for prop_key, pred_val in (ml_predictions or {}).items():
                if pred_val is None:
                    continue
                # map friendly keys to dataset columns
                if 'Band Gap' in prop_key:
                    col = 'band_gap (eV)'
                elif 'Formation Energy' in prop_key:
                    col = 'formation_energy (eV/atom)'
                elif 'Magnetization' in prop_key:
                    col = 'total_magnetisation (bohr)'
                else:
                    continue

                series = data[col].dropna()
                if series.empty:
                    continue

                percentile = float((series < pred_val).mean() * 100)
                # nearest dataset examples (top 3 closest by absolute difference)
                nearest_idx = (series - pred_val).abs().argsort()[:3]
                nearest = []
                for idx in nearest_idx:
                    row = data.iloc[idx]
                    nearest.append({
                        'composition': str(row.get('composition', '')),
                        col: float(row.get(col, np.nan)),
                        'formation_energy (eV/atom)': float(row.get('formation_energy (eV/atom)', np.nan)),
                        'band_gap (eV)': float(row.get('band_gap (eV)', np.nan)),
                    })
                prop_evidence[prop_key] = {
                    'predicted_value': float(pred_val),
                    'percentile_in_dataset': percentile,
                    'nearest_examples': nearest
                }
        except Exception as e:
            prop_evidence['error'] = str(e)

        evidence['property_evidence'] = prop_evidence

        # Model-level info: whether model is trained and basic training stats (if available)
        try:
            models = getattr(self.predictor, 'models', None)
            model_info = {}
            if models is not None:
                model_info['trained'] = getattr(models, 'is_trained', True)  # best-effort
                # include model names/keys if available
                model_info['available_models'] = list(getattr(models, 'model_keys', []) or getattr(models, '__dict__', {}).keys())
            evidence['model_info'] = model_info
        except Exception:
            evidence['model_info'] = {}

        # include experimental data if present for transparency
        if experimental:
            evidence['experimental'] = experimental

        # Find relevant research papers
        property_keys = list((ml_predictions or {}).keys())
        relevant_papers = self._find_relevant_papers(composition, property_keys)
        evidence['relevant_research'] = relevant_papers

        return evidence

    def get_expert_analysis_with_citations(self, composition, ml_predictions, ml_uncertainties, experimental_data=None):
        """Enhanced expert analysis that returns both analysis and supporting citations with exact text"""
        
        try:
            if not self.client:
                basic = self._get_basic_interpretation(composition, ml_predictions, experimental_data)
                return {'analysis_text': basic, 'supporting_citations': {}, 'citations_available': False}
            
            # Get research context
            a, b, x = self.predictor._parse_composition(composition)
            similar_compounds = self._find_similar_compounds(composition)
            property_keys = list((ml_predictions or {}).keys())
            relevant_papers = self._find_relevant_papers(composition, property_keys)
            
            # Build enhanced prompt that asks for specific citations
            enhanced_prompt = self._build_citation_enhanced_prompt(
                composition, ml_predictions, ml_uncertainties, experimental_data, 
                similar_compounds, relevant_papers, a, b, x
            )
            
            print("🤖 Generating enhanced analysis with citation tracking...")
            
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert materials scientist. Provide detailed compound analysis with specific citations and exact quotes from research papers."
                    },
                    {"role": "user", "content": enhanced_prompt}
                ],
                max_tokens=4000,
                temperature=0.3
            )
            
            analysis_text = response.choices[0].message.content
            
            # Extract supporting citations with exact text
            supporting_citations = self._extract_citation_details(analysis_text, relevant_papers)
            
            return {
                'analysis_text': analysis_text,
                'supporting_citations': supporting_citations,
                'citations_available': True,
                'total_papers_analyzed': len(relevant_papers)
            }
            
        except Exception as e:
            print(f"❌ Error in enhanced citation analysis: {str(e)}")
            basic = self._get_basic_interpretation(composition, ml_predictions, experimental_data)
            return {'analysis_text': basic, 'supporting_citations': {}, 'citations_available': False}

    def _build_citation_enhanced_prompt(self, composition, ml_predictions, ml_uncertainties, 
                                      experimental_data, similar_compounds, relevant_papers, a, b, x):
        """Build prompt that specifically requests citations with exact text"""
        
        # Build base context
        context_section = f"""
🧪 COMPOUND ANALYSIS REQUEST: {composition}

📊 MACHINE LEARNING PREDICTIONS:
"""
        
        for prop, value in (ml_predictions or {}).items():
            uncertainty = (ml_uncertainties or {}).get(prop, 0)
            context_section += f"• {prop}: {value:.3f} ± {uncertainty:.3f}\n"
        
        # Add research papers with enhanced citation tracking
        research_section = ""
        if relevant_papers:
            research_section = f"""

📚 RESEARCH DATABASE FOR CITATION (MANDATORY TO USE):
You have access to {len(relevant_papers)} research papers. You MUST cite specific papers with exact quotes.

"""
            
            for i, paper in enumerate(relevant_papers, 1):
                paper_id = f"Paper_{i}"
                research_section += f"""
📄 {paper_id}: "{paper['title']}"
   Authors: {paper['authors']} ({paper['year']})
   Journal: {paper['journal']}
   DOI: {paper['doi']}
   Key Findings: {paper['key_findings']}
   Citation ID: {paper_id}
"""
                
                # Add PDF content for exact quoting
                if paper.get('has_local_pdf') and paper.get('pdf_content'):
                    pdf_content = paper['pdf_content']
                    research_section += f"""
   📄 AVAILABLE SECTIONS FOR EXACT QUOTES:
"""
                    
                    for section_name, section_text in pdf_content.items():
                        if section_text and len(section_text.strip()) > 50:
                            preview = section_text[:400] + "..." if len(section_text) > 400 else section_text
                            research_section += f"""
   {section_name.upper()}: {preview}
"""
        
        # Enhanced instructions for citation
        instructions = f"""

🎯 ANALYSIS REQUIREMENTS:

STRUCTURE:
1. **Chemical Composition and Structure Analysis** 
2. **Machine Learning Prediction Analysis**
3. **Comprehensive Property Assessment**

MANDATORY CITATION FORMAT:
- Use [Citation: Paper_X] after every technical claim
- Follow with [Quote: "exact text from the paper"]
- Example: "The band gap shows excellent properties [Citation: Paper_3] [Quote: 'CsPbI3 demonstrates remarkable optical absorption with band gap values ranging 1.6-1.8 eV under various conditions']"

CITATION REQUIREMENTS:
✅ MUST include 8-12 citations throughout the analysis
✅ MUST use exact quotes from the research papers provided
✅ MUST cite specific Paper_X IDs from the database above
✅ MUST support every major technical claim with citations
✅ MUST use bullet-point format for clarity
✅ Focus on {composition} compound properties (not literature review)

Your analysis should focus on the compound properties with research support, not paper summaries.
"""
        
        return context_section + research_section + instructions

    def _extract_citation_details(self, analysis_text: str, relevant_papers: List[Dict]) -> Dict[str, List[Dict]]:
        """Extract detailed citations with exact text and context"""
        
        supporting_citations = {
            'chemical_composition': [],
            'ml_predictions': [],
            'property_assessment': [],
            'all_citations': []
        }
        
        # Extract citations with quotes
        citation_quote_pattern = r'\[Citation:\s*([^\]]+)\]\s*\[Quote:\s*["\']([^"\']+)["\']\]'
        citations_with_quotes = re.findall(citation_quote_pattern, analysis_text, re.IGNORECASE | re.DOTALL)
        
        # Extract standalone citations
        standalone_pattern = r'\[Citation:\s*([^\]]+)\]'
        standalone_citations = re.findall(standalone_pattern, analysis_text, re.IGNORECASE)
        
        # Map paper IDs to actual papers
        paper_mapping = {}
        for i, paper in enumerate(relevant_papers, 1):
            paper_mapping[f"Paper_{i}"] = paper
            paper_mapping[paper.get('authors', '').split()[0] if paper.get('authors') else ''] = paper
        
        # Process citations with quotes
        for paper_ref, quote_text in citations_with_quotes:
            paper_ref = paper_ref.strip()
            quote_text = quote_text.strip()
            
            supporting_paper = paper_mapping.get(paper_ref)
            if not supporting_paper:
                # Try partial matching
                for key, paper in paper_mapping.items():
                    if paper_ref.lower() in key.lower() or key.lower() in paper_ref.lower():
                        supporting_paper = paper
                        break
            
            if supporting_paper:
                citation_entry = {
                    'paper_reference': paper_ref,
                    'title': supporting_paper.get('title', 'Unknown'),
                    'authors': supporting_paper.get('authors', 'Unknown'),
                    'year': supporting_paper.get('year', 'Unknown'),
                    'journal': supporting_paper.get('journal', 'Unknown'),
                    'doi': supporting_paper.get('doi', 'Unknown'),
                    'quoted_text': quote_text,
                    'context_in_analysis': self._get_citation_context(analysis_text, paper_ref),
                    'pdf_section': self._identify_pdf_section(quote_text, supporting_paper),
                    'relevance_to_compound': self._assess_citation_relevance(quote_text, supporting_paper.get('key_findings', ''))
                }
                
                # Categorize by section
                section = self._categorize_citation_by_context(analysis_text, f"[Citation: {paper_ref}]")
                supporting_citations[section].append(citation_entry)
                supporting_citations['all_citations'].append(citation_entry)
        
        return supporting_citations

    def _get_citation_context(self, analysis_text: str, paper_ref: str) -> str:
        """Get the context around a citation in the analysis"""
        
        citation_pattern = f"\\[Citation:\\s*{re.escape(paper_ref)}\\]"
        match = re.search(citation_pattern, analysis_text, re.IGNORECASE)
        
        if match:
            start_pos = max(0, match.start() - 150)
            end_pos = min(len(analysis_text), match.end() + 150)
            context = analysis_text[start_pos:end_pos].strip()
            return re.sub(r'\s+', ' ', context)
        
        return ""

    def _identify_pdf_section(self, quote_text: str, paper: Dict) -> str:
        """Identify which PDF section a quote comes from"""
        
        pdf_content = paper.get('pdf_content', {})
        for section_name, section_text in pdf_content.items():
            if quote_text.lower() in section_text.lower():
                return section_name.title()
        
        return "Unknown Section"

    def _assess_citation_relevance(self, quote_text: str, key_findings: str) -> str:
        """Assess how the citation relates to the compound analysis"""
        
        # Simple relevance assessment based on overlapping keywords
        quote_words = set(quote_text.lower().split())
        findings_words = set(key_findings.lower().split())
        
        common_words = quote_words.intersection(findings_words)
        if len(common_words) > 3:
            return "High relevance - directly supports key findings"
        elif len(common_words) > 1:
            return "Moderate relevance - supports analysis"
        else:
            return "Supporting evidence"

    def _categorize_citation_by_context(self, analysis_text: str, citation_ref: str) -> str:
        """Determine which analysis section the citation belongs to"""
        
        citation_pos = analysis_text.find(citation_ref)
        if citation_pos == -1:
            return 'property_assessment'
        
        # Look at text before citation to determine section
        text_before = analysis_text[:citation_pos].lower()
        
        # Check for section headers
        if 'chemical composition' in text_before[-1000:] or 'structure analysis' in text_before[-1000:]:
            return 'chemical_composition'
        elif 'machine learning' in text_before[-1000:] or 'prediction analysis' in text_before[-1000:]:
            return 'ml_predictions'
        else:
            return 'property_assessment'

    def get_expert_analysis(self, composition, ml_predictions, ml_uncertainties, experimental_data=None, max_retries=3):
        """Get expert analysis from LLM or provide basic interpretation"""
        
        # gather structured evidence to include in prompt and to return
        evidence = self._gather_evidence(composition, ml_predictions, experimental_data)

        # If LLM is not available, provide basic interpretation but still return evidence
        if not self.llm_available:
            basic = self._get_basic_interpretation(composition, ml_predictions, experimental_data)
            return {'analysis_text': basic, 'evidence': evidence, 'citations_available': False}

        try:
            a, b, x = self.predictor._parse_composition(composition)
        except:
            a, b, x = "Unknown", "Unknown", "Unknown"

        # Find similar compounds in dataset for comparison
        similar_compounds = self._find_similar_compounds(composition)

        # Get relevant research papers
        property_keys = list((ml_predictions or {}).keys())
        relevant_papers = self._find_relevant_papers(composition, property_keys)

        # Prepare analysis context
        context = {
            "composition": composition,
            "elements": {"A_site": a, "B_site": b, "X_site": x},
            "ml_predictions": ml_predictions,
            "ml_uncertainties": ml_uncertainties,
            "experimental_data": experimental_data,
            "similar_compounds_in_dataset": similar_compounds,
            "position_in_dataset": self._assess_property_position(ml_predictions),
            "relevant_research_papers": relevant_papers
        }

        # Format research papers as supporting evidence for compound analysis
        research_context = ""
        if relevant_papers:
            research_context = "\n\n📚 RESEARCH EVIDENCE TO SUPPORT YOUR COMPOUND ANALYSIS:\n"
            research_context += f"The following {len(relevant_papers)} papers provide research evidence to support your analysis of {composition}.\n"
            research_context += "⚠️ IMPORTANT: These papers are SUPPORTING EVIDENCE - integrate their findings into your compound analysis, do not analyze them separately.\n\n"
            
            for i, paper in enumerate(relevant_papers, 1):  # Use ALL papers
                sections_available = paper.get('pdf_sections_available', [])
                content_source = paper.get('content_source', 'database_only')
                
                research_context += f"""
📄 SUPPORTING EVIDENCE {i}: [{paper['authors']} ({paper['year']}) - {paper['journal']}]
   Title: "{paper['title']}"
   DOI: {paper['doi']}
   Relevance Score: {paper['relevance_score']}/100
   Content Sources: {content_source}
   
   🎯 HOW TO USE THIS EVIDENCE IN YOUR ANALYSIS:
   - {', '.join(paper['relevance_reasons'])}
   
   📊 KEY FINDINGS TO INTEGRATE:
   "{paper['key_findings']}"
"""
                
                # Add comprehensive PDF content if available
                if paper.get('has_local_pdf') and paper.get('pdf_content'):
                    pdf_content = paper['pdf_content']
                    research_context += f"""
   📄 SUPPORTING CONTENT TO INTEGRATE:
   Available Sections: {', '.join(sections_available)}
   
"""
                    
                    # Include all available sections
                    if 'abstract' in pdf_content:
                        research_context += f"""   🔖 ABSTRACT:
   {pdf_content['abstract']}
   
"""
                    
                    if 'introduction' in pdf_content:
                        research_context += f"""   📖 INTRODUCTION/BACKGROUND:
   {pdf_content['introduction'][:1200]}...
   
"""
                    
                    if 'methodology' in pdf_content:
                        research_context += f"""   🔬 METHODOLOGY:
   {pdf_content['methodology'][:1000]}...
   
"""
                    
                    if 'results' in pdf_content:
                        research_context += f"""   📊 RESULTS:
   {pdf_content['results'][:1200]}...
   
"""
                    
                    if 'conclusions' in pdf_content:
                        research_context += f"""   💡 CONCLUSIONS:
   {pdf_content['conclusions'][:800]}...
   
"""
                    
                    if 'content_preview' in pdf_content and not any(k in pdf_content for k in ['abstract', 'introduction']):
                        research_context += f"""   📄 CONTENT PREVIEW:
   {pdf_content['content_preview'][:1000]}...
   
"""
                    
                    research_context += f"""   ⚠️  DUAL-SOURCE ANALYSIS REQUIRED:
   You MUST combine insights from BOTH the database summary AND the PDF content above.
   Example: "This prediction is supported by {paper['authors']} ({paper['year']}) who found that {paper['key_findings']} (database knowledge), and their methodology shows [specific PDF finding] with results indicating [specific PDF result] [Ref: {paper['authors']} ({paper['year']}) - {paper['journal']}, DOI:{paper['doi']}]"
"""
                else:
                    research_context += f"""
   ⚠️  DATABASE-ONLY ANALYSIS:
   No local PDF available - focus on the comprehensive database findings above.
   You MUST still cite this paper's specific findings in your analysis.
"""
                
                research_context += f"""
   ✅ REQUIRED CITATION FORMAT:
   [Ref: {paper['authors']} ({paper['year']}) - {paper['journal']}, DOI:{paper['doi']}]
   
   📝 EXAMPLE INTEGRATION:
   "The predicted [property] of [value] aligns with {paper['authors']} ({paper['year']}) who found that {paper['key_findings']}. {'Their detailed methodology reveals [specific finding from PDF] and results show [specific result]' if paper.get('has_local_pdf') else 'This finding'} supports our prediction because [detailed reasoning] [Ref: {paper['authors']} ({paper['year']}) - {paper['journal']}, DOI:{paper['doi']}]"

"""

        prompt = f"""🔬 COMPREHENSIVE PEROVSKITE ANALYSIS WITH RESEARCH INTEGRATION:

COMPOUND FOR DETAILED ANALYSIS:
{json.dumps(context, indent=2)}
{research_context}

🎯 COMPREHENSIVE ANALYSIS REQUIREMENTS:

You are provided with {len(relevant_papers)} research papers above. You MUST:
1. Analyze and cite ALL relevant papers provided
2. For papers with PDF content: Combine database + PDF insights 
3. For database-only papers: Use the specific findings provided
4. Provide complete justification for every prediction using research evidence
5. Connect predictions to experimental/computational data from papers

⚠️  CRITICAL REQUIREMENTS:
- Reference SPECIFIC findings, not generic statements
- Use EXACT values and conclusions from papers when available
- Explain HOW the research supports your predictions
- Provide alternative interpretations when papers disagree
- Connect multiple papers to build comprehensive arguments

📋 REQUIRED COMPREHENSIVE ANALYSIS STRUCTURE:

## **Expert Analysis of {composition} Perovskite**

### **1. Composition Analysis & Crystal Chemistry**
**Chemical Reasoning with Research Support:**
- Electronic configurations of A-site ({a}), B-site ({b}), X-site ({x})
- Ionic size analysis citing Goldschmidt tolerance factor AND specific papers
- Oxidation state considerations with supporting literature
- **Required:** Cite papers studying similar A/B/X site chemistry

**Crystal Structure Prediction:**
- Expected structure based on tolerance factor and research precedents
- Structural distortions predicted by relevant studies
- **Required:** Reference papers with structural data for similar compositions

### **2. Research-Validated Property Analysis**

**Band Gap Prediction ({ml_predictions.get('Band Gap (eV)', 'N/A')} eV):**
- Electronic structure reasoning with literature support
- Comparison to experimental/computational values from provided papers
- Application implications based on research precedents
- **Required:** Cite papers with band gap data for similar compositions

**Formation Energy Assessment ({ml_predictions.get('Formation Energy (eV/atom)', 'N/A')} eV/atom):**
- Thermodynamic stability analysis with research validation
- Synthesis feasibility based on literature precedents
- Comparison to experimental formation energies from papers
- **Required:** Reference papers with formation energy data

**Magnetic Properties ({ml_predictions.get('Magnetization (bohr)', 'N/A')} bohr):**
- Magnetic moment origin and literature validation
- Comparison to experimental magnetic measurements
- Magnetic ordering predictions based on research
- **Required:** Cite papers studying magnetism in similar systems

### **3. Application Potential from Research Evidence**
**Photovoltaic Applications:**
- Band gap suitability with literature precedents
- Performance predictions based on similar materials in research
- **Required:** Cite papers demonstrating photovoltaic applications

**Electronic/Magnetic Applications:**
- Property-application relationships from literature
- Performance expectations based on research precedents
- **Required:** Reference papers with device applications

### **4. Synthesis & Processing Assessment**
**Synthesis Route Predictions:**
- Methods used for similar compositions in literature
- Processing challenges identified in research papers
- Temperature/pressure requirements from studies
- **Required:** Cite papers with synthesis protocols

**Stability Considerations:**
- Environmental stability predictions with research support
- Degradation mechanisms identified in literature
- **Required:** Reference papers studying stability

### **5. Dataset Context & Research Validation**
**Position in Training Dataset:**
- Percentile analysis with literature comparison
- Similar compounds and their properties from research
- Prediction confidence based on dataset and literature alignment

**Research Consensus & Disagreements:**
- Areas where multiple papers agree
- Conflicting findings and possible explanations
- **Required:** Address discrepancies between papers

🔍 ENHANCED CITATION EXAMPLES:

**For dual-source papers:**
"The predicted band gap of 2.1 eV is strongly supported by Brivio et al. (2014) who found that DFT calculations show band gap dependence on halide composition. Their methodology using hybrid DFT functionals revealed that MAPbI3 has ~1.6 eV while MAPbBr3 shows ~2.3 eV, and their results demonstrate that our predicted value falls within the expected range for this composition class [Ref: Brivio et al. (2014) - Physical Review B, DOI:10.1103/PhysRevB.89.155204]."

**For database-only papers:**
"This stability prediction aligns with Bartel et al. (2019) who found that machine learning-derived tolerance factor improves stability predictions [Ref: Bartel et al. (2019) - Science Advances, DOI:10.1126/sciadv.aav0693]."

⚠️  ENSURE COMPLETE JUSTIFICATION:
- Every prediction must be supported by specific research findings
- Use both quantitative data and qualitative insights from papers
- Explain the reasoning chain from research to your conclusion
- Address any limitations or uncertainties identified in the literature

Remember: Your goal is to provide a thoroughly research-backed analysis that demonstrates how the scientific literature supports (or questions) each prediction.

⚠️  COMPOUND ANALYSIS REQUIREMENTS:

🎯 FOCUS: Detailed analysis of {composition} using ML predictions and dataset context, supported by research findings.

📝 REQUIRED RESPONSE FORMAT - USE BULLET POINTS THROUGHOUT:

## **Detailed Analysis of {composition} Perovskite**

### **⚛️ 1. Chemical Composition and Structure Analysis**

**🔍 A-site Element ({a}) Analysis:**
• **Electronic Configuration**: [Detailed analysis]
• **Ionic Properties**: Size, coordination preferences, oxidation state
• **Structural Impact**: How {a} affects the perovskite framework
• **Research Support**: [Integrate findings from papers about {a}-containing perovskites]

**🔍 B-site Element ({b}) Analysis:**
• **Electronic Configuration**: d-orbital occupancy and crystal field effects
• **Oxidation State**: Expected oxidation state and stability
• **Bonding Character**: Covalent vs ionic contributions
• **Research Support**: [Integrate findings from papers about {b}-containing perovskites]

**🔍 X-site Element ({x}) Analysis:**
• **Bonding Characteristics**: Electronegativity and size effects
• **Framework Stability**: How {x} stabilizes the perovskite structure
• **Electronic Contribution**: Impact on band structure
• **Research Support**: [Integrate findings from papers about {x}-containing perovskites]

**🏗️ Overall Crystal Structure Prediction:**
• **Tolerance Factor Assessment**: Structural distortions and stability
• **Space Group Prediction**: Most likely crystal symmetry
• **Research Validation**: [Reference studies of similar compositions]

### **📊 2. Machine Learning Prediction Analysis**

**⚡ Band Gap Analysis: {ml_predictions.get('Band Gap (eV)', 'N/A')} eV**
• **Predicted Value Context**: 
  - Dataset percentile: [X]% of dataset compounds
  - Comparison to similar compositions in dataset
  - Uncertainty: ±{ml_uncertainties.get('Band Gap (eV)', 'N/A')} eV

• **Electronic Structure Reasoning**:
  - Band formation from {a}, {b}, and {x} orbitals
  - Expected band edge positions and character
  - Factors contributing to this specific band gap value

• **Research Validation**:
  - [Integrate specific band gap values from relevant papers]
  - [Reference computational/experimental studies of similar systems]
  - [Explain agreement/disagreement with literature trends]

• **Application Assessment**:
  - Photovoltaic potential (optimal range 1.0-1.6 eV)
  - LED applications (visible light emission potential)
  - Electronic device suitability

**⚗️ Formation Energy Analysis: {ml_predictions.get('Formation Energy (eV/atom)', 'N/A')} eV/atom**
• **Predicted Value Context**:
  - Dataset percentile: [X]% of dataset compounds
  - Stability assessment relative to competing phases
  - Uncertainty: ±{ml_uncertainties.get('Formation Energy (eV/atom)', 'N/A')} eV/atom

• **Thermodynamic Reasoning**:
  - Energy contributions from each ionic substitution
  - Lattice energy considerations
  - Comparison to oxide/halide formation energies

• **Research Validation**:
  - [Integrate formation energy data from relevant papers]
  - [Reference experimental synthesis conditions]
  - [Compare to theoretical calculations in literature]

• **Synthesis Implications**:
  - Processing temperature requirements
  - Synthesis route recommendations
  - Stability under ambient conditions

**🧲 Magnetization Analysis: {ml_predictions.get('Magnetization (bohr)', 'N/A')} bohr**
• **Predicted Value Context**:
  - Dataset percentile: [X]% of dataset compounds
  - Magnetic vs non-magnetic classification
  - Uncertainty: ±{ml_uncertainties.get('Magnetization (bohr)', 'N/A')} bohr

• **Magnetic Origin Analysis**:
  - Source of magnetic moment (primarily from {b}-site)
  - Expected magnetic ordering (ferro/antiferro/paramagnetic)
  - Temperature dependence expectations

• **Research Validation**:
  - [Integrate magnetic data from relevant papers]
  - [Reference experimental magnetic measurements]
  - [Compare to theoretical predictions in literature]

• **Application Potential**:
  - Spintronics applications
  - Magnetic storage potential
  - Magnetocaloric effects

### **🎯 3. Comprehensive Property Assessment**

**📈 Dataset Context and Reliability:**
• **Training Data Similarity**: Comparison to most similar compounds in dataset
• **Prediction Confidence**: Analysis based on model uncertainty and dataset coverage
• **Interpolation vs Extrapolation**: Whether predictions are within model's reliable range

**🔬 Synthesis and Processing Predictions:**
• **Recommended Synthesis Routes**: [Based on literature for similar compositions]
• **Processing Challenges**: [Anticipated difficulties from research precedents]
• **Stability Considerations**: [Environmental and thermal stability predictions]

**⚙️ Application Potential Summary:**
• **Primary Applications**: Most promising use cases based on predicted properties
• **Performance Expectations**: Quantitative assessments where possible
• **Research Precedents**: [Examples of similar materials in applications]

**📚 Research Foundation Summary:**
• **Supporting Studies**: Key papers that validate these predictions
• **Consensus Areas**: Where multiple studies agree
• **Research Gaps**: Properties or aspects needing further investigation

⚠️  INTEGRATION REQUIREMENTS:
✓ All research findings must be woven into the analysis, not listed separately
✓ Focus on {composition} properties and behavior, not paper summaries
✓ Use research to support and validate predictions, not as standalone sections
✓ Maintain scientific rigor while focusing on practical insights
✓ Every prediction must be supported by relevant research findings

Remember: This is a detailed analysis of {composition}, supported by research - not a literature review!"""

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=4000  # Increased from 2500 for comprehensive analysis
                )

                raw_response = response.choices[0].message.content.strip()
                clean_response = self._clean_llm_response(raw_response)
                
                # Validate that all papers were analyzed
                paper_coverage = self._validate_paper_coverage(clean_response, relevant_papers)
                
                # Add coverage report to the response
                coverage_note = f"\n\n📊 **Research Coverage Validation:**\n"
                coverage_note += f"- Papers analyzed: {paper_coverage['analyzed_count']}/{len(relevant_papers)}\n"
                if paper_coverage['missing_papers']:
                    coverage_note += f"- Missing papers: {', '.join(paper_coverage['missing_papers'])}\n"
                else:
                    coverage_note += "- ✅ All papers analyzed successfully\n"
                
                final_response = clean_response + coverage_note
                
                # Return both the analysis and evidence with citations
                return {
                    'analysis_text': final_response,
                    'evidence': evidence,
                    'citations_available': True,
                    'paper_coverage': paper_coverage,
                    'source_note': 'This analysis includes scientific citations [Ref: Source] that reference established theories and principles.'
                }

            except Exception as e:
                print(f"LLM error on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    basic = self._get_basic_interpretation(composition, ml_predictions, experimental_data)
                    return {'analysis_text': basic, 'evidence': evidence, 'citations_available': False}
                time.sleep(2 ** attempt)

        basic = self._get_basic_interpretation(composition, ml_predictions, experimental_data)
        return {'analysis_text': basic, 'evidence': evidence, 'citations_available': False}

    def _validate_paper_coverage(self, response_text, relevant_papers):
        """Validate that all papers were analyzed in the response"""
        analyzed_papers = []
        missing_papers = []
        
        response_lower = response_text.lower()
        
        for paper in relevant_papers:
            # Check if paper author and year appear in the response
            author_check = paper['authors'].split(',')[0].strip().lower()  # First author
            year_check = str(paper['year'])
            
            # Also check for the paper title or DOI
            title_words = paper['title'].lower().split()[:3]  # First 3 words of title
            
            paper_mentioned = False
            
            # Check for author + year combination
            if author_check in response_lower and year_check in response_lower:
                paper_mentioned = True
            
            # Check for title words
            elif len(title_words) >= 2 and all(word in response_lower for word in title_words[:2]):
                paper_mentioned = True
            
            # Check for DOI
            elif paper['doi'] and paper['doi'].lower() in response_lower:
                paper_mentioned = True
            
            if paper_mentioned:
                analyzed_papers.append(f"{paper['authors']} ({paper['year']})")
            else:
                missing_papers.append(f"{paper['authors']} ({paper['year']})")
        
        return {
            'analyzed_count': len(analyzed_papers),
            'total_papers': len(relevant_papers),
            'analyzed_papers': analyzed_papers,
            'missing_papers': missing_papers,
            'coverage_percentage': (len(analyzed_papers) / len(relevant_papers)) * 100 if relevant_papers else 0
        }

    def _get_basic_interpretation(self, composition, ml_predictions, experimental_data=None):
        """Provide basic interpretation when LLM is not available"""
        try:
            a, b, x = self.predictor._parse_composition(composition)
        except:
            a, b, x = "Unknown", "Unknown", "Unknown"
        
        interpretation = f"""
BASIC MATERIAL ANALYSIS FOR {composition}

COMPOSITION BREAKDOWN:
- A-site element: {a}
- B-site element: {b}  
- X-site element: {x}

PREDICTED PROPERTIES INTERPRETATION:
"""
        
        if ml_predictions:
            band_gap = ml_predictions.get('Band Gap (eV)', 0)
            formation_energy = ml_predictions.get('Formation Energy (eV/atom)', 0)
            magnetization = ml_predictions.get('Total Magnetization (bohr)', 0)
            
            interpretation += f"""
- Band Gap ({band_gap:.2f} eV): """
            if band_gap < 1.0:
                interpretation += "Metallic or narrow gap semiconductor, suitable for conductive applications."
            elif band_gap < 2.0:
                interpretation += "Suitable for photovoltaic applications and visible light absorption."
            elif band_gap < 3.5:
                interpretation += "Wide bandgap semiconductor, suitable for UV applications and high-power electronics."
            else:
                interpretation += "Very wide bandgap, likely an insulator suitable for dielectric applications."

            interpretation += f"""
- Formation Energy ({formation_energy:.2f} eV/atom): """
            if formation_energy < -1.0:
                interpretation += "Highly stable, easy to synthesize and maintain."
            elif formation_energy < 0:
                interpretation += "Thermodynamically stable, should be synthesizable."
            else:
                interpretation += "Metastable or unstable, may require special synthesis conditions."

            interpretation += f"""
- Magnetization ({abs(magnetization):.2f} bohr): """
            if abs(magnetization) > 1.0:
                interpretation += "Strong magnetic properties, suitable for magnetic applications."
            elif abs(magnetization) > 0.1:
                interpretation += "Weak magnetic properties, may have specialized magnetic applications."
            else:
                interpretation += "Non-magnetic or diamagnetic behavior."

        interpretation += f"""

POTENTIAL APPLICATIONS:
Based on the predicted properties, this material may be suitable for applications in electronics, energy storage, or specialized functional devices.

SYNTHESIS CONSIDERATIONS:
Standard perovskite synthesis methods like solid-state reaction or sol-gel processing may be applicable, depending on the thermodynamic stability.
"""

        return interpretation.strip()

    def _find_similar_compounds(self, composition, max_similar=3):
        """Find similar compounds in the dataset for comparison"""
        try:
            a, b, x = self.predictor._parse_composition(composition)
        except:
            return []
        
        data = self.predictor.original_data
        similar = []

        try:
            # Find compounds with same A-site
            same_a = data[data['composition'].apply(
                lambda comp: self._safe_parse_composition(comp)[0] == a
            )]
            if len(same_a) > 0:
                best_a = same_a.loc[same_a['formation_energy (eV/atom)'].idxmin()]
                similar.append({
                    'composition': str(best_a['composition']),
                    'similarity': 'same_A_site',
                    'properties': {
                        'band_gap': float(best_a['band_gap (eV)']),
                        'formation_energy': float(best_a['formation_energy (eV/atom)']),
                        'magnetization': float(best_a['total_magnetisation (bohr)'])
                    }
                })

            # Find compounds with same B-site
            same_b = data[data['composition'].apply(
                lambda comp: self._safe_parse_composition(comp)[1] == b
            )]
            if len(same_b) > 0:
                best_b = same_b.loc[same_b['formation_energy (eV/atom)'].idxmin()]
                similar.append({
                    'composition': str(best_b['composition']),
                    'similarity': 'same_B_site',
                    'properties': {
                        'band_gap': float(best_b['band_gap (eV)']),
                        'formation_energy': float(best_b['formation_energy (eV/atom)']),
                        'magnetization': float(best_b['total_magnetisation (bohr)'])
                    }
                })

            # Find compounds with same X-site
            same_x = data[data['composition'].apply(
                lambda comp: self._safe_parse_composition(comp)[2] == x
            )]
            if len(same_x) > 0:
                best_x = same_x.loc[same_x['formation_energy (eV/atom)'].idxmin()]
                similar.append({
                    'composition': str(best_x['composition']),
                    'similarity': 'same_X_site',
                    'properties': {
                        'band_gap': float(best_x['band_gap (eV)']),
                        'formation_energy': float(best_x['formation_energy (eV/atom)']),
                        'magnetization': float(best_x['total_magnetisation (bohr)'])
                    }
                })
        except Exception as e:
            print(f"Warning: Could not find similar compounds: {e}")

        return similar[:max_similar]

    def _safe_parse_composition(self, comp):
        """Safely parse composition with error handling"""
        try:
            return self.predictor._parse_composition(comp)
        except:
            return (None, None, None)

    def _assess_property_position(self, predictions):
        """Assess where the predicted properties fall within the dataset distribution"""
        if not predictions:
            return {}

        position = {}

        try:
            for prop_name, pred_value in predictions.items():
                if 'Band Gap' in prop_name:
                    dataset_values = self.predictor.original_data['band_gap (eV)']
                    percentile = (dataset_values < pred_value).mean() * 100
                    position['band_gap_percentile'] = float(percentile)

                elif 'Formation Energy' in prop_name:
                    dataset_values = self.predictor.original_data['formation_energy (eV/atom)']
                    percentile = (dataset_values < pred_value).mean() * 100
                    position['formation_energy_percentile'] = float(percentile)

                elif 'Magnetization' in prop_name:
                    dataset_values = self.predictor.original_data['total_magnetisation (bohr)'].abs()
                    percentile = (dataset_values < abs(pred_value)).mean() * 100
                    position['magnetization_percentile'] = float(percentile)
        except Exception as e:
            print(f"Warning: Could not assess property position: {e}")

        return position

    def analyze_compound(self, composition):
        """Complete expert analysis of a perovskite compound"""

        print("="*80)
        print(f"EXPERT PEROVSKITE ANALYSIS: {composition}")
        print("="*80)

        # Get ML predictions with context
        ml_pred, ml_unc, experimental, data_source = self.get_ml_predictions_with_context(composition)

        if not ml_pred:
            print(f"Could not get predictions for {composition}")
            return None

        # Get expert analysis from LLM
        print("Getting expert analysis...")
        expert_analysis = self.get_expert_analysis(composition, ml_pred, ml_unc, experimental)

        # Display results
        print(f"\nML MODEL PREDICTIONS:")
        print("-" * 40)
        for prop, value in ml_pred.items():
            uncertainty = ml_unc.get(prop, 0) if ml_unc else 0
            print(f"{prop}: {value:.3f} ± {uncertainty:.3f}")

            # Show experimental comparison if available
            if experimental and prop in experimental:
                exp_val = experimental[prop]
                error = abs(value - exp_val)
                print(f"  Experimental: {exp_val:.3f} (Error: {error:.3f})")

        print(f"\nEXPERT ANALYSIS:")
        print("-" * 40)
        print(expert_analysis)

        return {
            'composition': composition,
            'predictions': ml_pred,
            'uncertainties': ml_unc,
            'experimental': experimental,
            'data_source': data_source,
            'expert_analysis': expert_analysis
        }

    def batch_analyze(self, compositions):
        """Analyze multiple compounds"""
        results = []

        for i, comp in enumerate(compositions, 1):
            print(f"\n[{i}/{len(compositions)}] Analyzing {comp}...")
            result = self.analyze_compound(comp)
            if result:
                results.append(result)

        return results

    def get_expert_analysis_with_citations_api(self, composition) -> Dict[str, Any]:
        """
        Enhanced API method that returns analysis with supporting citations and exact text
        """
        try:
            # Get ML predictions with context
            ml_pred, ml_unc, experimental, data_source = self.get_ml_predictions_with_context(composition)

            if not ml_pred:
                return {
                    'success': False,
                    'error': f'Could not get predictions for {composition}',
                    'composition': composition
                }

            # Get enhanced expert analysis with citations
            expert_result = self.get_expert_analysis_with_citations(composition, ml_pred, ml_unc, experimental)

            return {
                'success': True,
                'composition': composition,
                'predictions': ml_pred,
                'uncertainties': ml_unc or {},
                'experimental_data': experimental,
                'data_source': data_source,
                'expert_analysis': expert_result.get('analysis_text', ''),
                'analysis_text': expert_result.get('analysis_text', ''),
                'supporting_citations': expert_result.get('supporting_citations', {}),
                'citations_available': expert_result.get('citations_available', False),
                'total_papers_analyzed': expert_result.get('total_papers_analyzed', 0),
                'dataset_position': self._assess_property_position(ml_pred),
                'similar_compounds': self._find_similar_compounds(composition),
                'citation_summary': self._generate_citation_summary(expert_result.get('supporting_citations', {}))
            }

        except Exception as e:
            return {
                'success': False,
                'error': f'Expert analysis failed: {str(e)}',
                'composition': composition
            }

    def _generate_citation_summary(self, supporting_citations: Dict) -> Dict[str, Any]:
        """Generate a summary of citations for frontend display"""
        
        total_citations = len(supporting_citations.get('all_citations', []))
        sections_with_citations = []
        
        for section, citations in supporting_citations.items():
            if section != 'all_citations' and citations:
                sections_with_citations.append({
                    'section': section.replace('_', ' ').title(),
                    'citation_count': len(citations),
                    'papers': [f"{cite['authors']} ({cite['year']})" for cite in citations]
                })
        
        return {
            'total_citations': total_citations,
            'sections_with_citations': sections_with_citations,
            'papers_cited': list(set([cite['authors'] for cite in supporting_citations.get('all_citations', [])]))
        }

    def get_expert_analysis_api(self, composition) -> Dict[str, Any]:
        """
        API-friendly version of analyze_compound that returns structured data
        without printing to console
        """
        try:
            # Get ML predictions with context
            ml_pred, ml_unc, experimental, data_source = self.get_ml_predictions_with_context(composition)

            if not ml_pred:
                return {
                    'success': False,
                    'error': f'Could not get predictions for {composition}',
                    'composition': composition
                }

            # Get expert analysis
            expert_analysis_result = self.get_expert_analysis(composition, ml_pred, ml_unc, experimental)

            # Handle both old string format and new dict format
            if isinstance(expert_analysis_result, dict):
                # New format with citations and evidence
                return {
                    'success': True,
                    'composition': composition,
                    'predictions': ml_pred,
                    'uncertainties': ml_unc or {},
                    'experimental_data': experimental,
                    'data_source': data_source,
                    'expert_analysis': expert_analysis_result.get('analysis_text', ''),
                    'analysis_text': expert_analysis_result.get('analysis_text', ''),
                    'evidence': expert_analysis_result.get('evidence', {}),
                    'citations_available': expert_analysis_result.get('citations_available', False),
                    'source_note': expert_analysis_result.get('source_note', ''),
                    'dataset_position': self._assess_property_position(ml_pred),
                    'similar_compounds': self._find_similar_compounds(composition)
                }
            else:
                # Old string format
                return {
                    'success': True,
                    'composition': composition,
                    'predictions': ml_pred,
                    'uncertainties': ml_unc or {},
                    'experimental_data': experimental,
                    'data_source': data_source,
                    'expert_analysis': expert_analysis_result,
                    'analysis_text': expert_analysis_result,
                    'citations_available': False,
                    'dataset_position': self._assess_property_position(ml_pred),
                    'similar_compounds': self._find_similar_compounds(composition)
                }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'composition': composition
            }