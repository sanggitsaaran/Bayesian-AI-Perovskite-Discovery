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

REQUIRED ANALYSIS STRUCTURE:
You must provide a comprehensive analysis following this exact structure:

## **Expert Analysis of [Compound] Perovskite**

### **1. Chemical Reasoning**
- Detailed electronic configuration analysis of each cation
- Ionic size effects and Goldschmidt tolerance factor calculations
- Electronegativity differences and bonding character assessment
- Expected crystal structure distortions

### **2. Dataset Comparison**
- Position relative to property distributions (with percentiles)
- Comparison with benchmark compounds from the dataset
- Identification of similar chemical families and their properties

### **3. Application Potential**
- Specific use cases based on predicted properties
- Performance expectations compared to known materials
- Suitability for different technological applications

### **4. Property Interpretation**
- Scientific explanation of each predicted property value
- First-principles reasoning for band gap, formation energy, magnetization
- Connection between electronic structure and observed properties

### **5. Synthesis Assessment**
- Expected synthesis methods and processing routes
- Potential processing challenges and solutions
- Stability considerations (chemical, thermal, structural)

CRITICAL REQUIREMENTS:
1. Use proper chemical notation (Ca²⁺, Ti⁴⁺, O²⁻, etc.)
2. Include specific numerical values with units (eV, Å, etc.)
3. Reference electronic configurations explicitly ([Ar] 3d⁰, etc.)
4. Calculate and discuss tolerance factors where relevant
5. Compare to specific benchmark compounds by name
6. Provide quantitative percentile rankings within dataset
7. Give concrete application recommendations
8. Include chemical reaction equations for synthesis routes
9. Explain physics principles (crystal field theory, band theory)
10. Maintain scientific rigor with proper terminology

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

    def get_expert_analysis(self, composition, ml_predictions, ml_uncertainties, experimental_data=None, max_retries=3):
        """Get expert analysis from LLM or provide basic interpretation"""
        
        # If LLM is not available, provide basic interpretation
        if not self.llm_available:
            return self._get_basic_interpretation(composition, ml_predictions, experimental_data)

        try:
            a, b, x = self.predictor._parse_composition(composition)
        except:
            a, b, x = "Unknown", "Unknown", "Unknown"

        # Find similar compounds in dataset for comparison
        similar_compounds = self._find_similar_compounds(composition)

        # Prepare analysis context
        context = {
            "composition": composition,
            "elements": {"A_site": a, "B_site": b, "X_site": x},
            "ml_predictions": ml_predictions,
            "ml_uncertainties": ml_uncertainties,
            "experimental_data": experimental_data,
            "similar_compounds_in_dataset": similar_compounds,
            "position_in_dataset": self._assess_property_position(ml_predictions)
        }

        prompt = f"""Analyze this perovskite compound using your expertise and the provided data:

COMPOUND ANALYSIS REQUEST:
{json.dumps(context, indent=2)}

Provide a comprehensive expert analysis following the EXACT structure specified in your system prompt. Your analysis must include:

1. **Chemical Reasoning** - Electronic configurations, ionic sizes, electronegativity, crystal distortions
2. **Dataset Comparison** - Percentiles, benchmark comparisons, similar families
3. **Application Potential** - Specific use cases, performance expectations
4. **Property Interpretation** - First-principles explanations for each property
5. **Synthesis Assessment** - Methods, challenges, stability considerations

IMPORTANT: 
- Use proper chemical notation (Ca²⁺, Ti⁴⁺, O²⁻)
- Include specific electronic configurations ([Ar] 3d⁰, etc.)
- Calculate tolerance factors where relevant
- Provide quantitative percentile rankings
- Reference specific benchmark compounds
- Include chemical equations for synthesis
- Explain underlying physics principles
- Give concrete application recommendations

Structure your response with clear headers and detailed scientific explanations."""

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=2500
                )

                raw_response = response.choices[0].message.content.strip()
                return self._clean_llm_response(raw_response)

            except Exception as e:
                print(f"LLM error on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    return self._get_basic_interpretation(composition, ml_predictions, experimental_data)
                time.sleep(2 ** attempt)

        return self._get_basic_interpretation(composition, ml_predictions, experimental_data)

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
            expert_analysis = self.get_expert_analysis(composition, ml_pred, ml_unc, experimental)

            return {
                'success': True,
                'composition': composition,
                'predictions': ml_pred,
                'uncertainties': ml_unc or {},
                'experimental_data': experimental,
                'data_source': data_source,
                'expert_analysis': expert_analysis,
                'dataset_position': self._assess_property_position(ml_pred),
                'similar_compounds': self._find_similar_compounds(composition)
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'composition': composition
            }