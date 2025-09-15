"""
Data Processing Module
Handles data loading, cleaning, feature extraction, and preprocessing.
"""

import pandas as pd
import numpy as np
import re
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty


class PerovskiteDataProcessor:
    """
    Data processing pipeline for perovskite materials.
    Handles composition parsing, feature extraction, and data cleaning.
    """
    
    def __init__(self, formula_col='composition'):
        self.formula_col = formula_col
        self.data = None
        self.original_data = None
        
        # Feature components
        self.X_features_compositional = None
        self.structural_features_df = None
        self.X_features = None
        self.feature_columns = None
        
        # Site information
        self.site_compositions = None
        self.a_site_elements = set()
        self.b_site_elements = set()
        self.x_site_elements = set()
        
        # Initialize featurizers
        self._initialize_featurizers()
    
    def _initialize_featurizers(self):
        """Initialize compositional featurizers."""
        self.ep_feat = ElementProperty.from_preset("magpie")
        try:
            self.matscholar_feat = ElementProperty.from_preset("matscholar_el")
            self.megnet_feat = ElementProperty.from_preset("megnet_el")
            print("✅ Featurizers initialized: Magpie + MatScholar + MEGNet")
        except:
            print("⚠️ Featurizers initialized: Magpie only")
            self.matscholar_feat = None
            self.megnet_feat = None
    
    def load_data(self, data_path):
        """Load and store the dataset."""
        print(f"📂 Loading data from {data_path}...")
        self.data = pd.read_csv(data_path)
        self.original_data = self.data.copy()
        print(f"✅ Loaded {len(self.data)} entries")
        return self.data
    
    def clean_data(self):
        """Clean data and handle polymorphs by keeping the most stable entry."""
        print("🧹 Cleaning data...")
        original_count = len(self.data)
        
        # Keep only stable entries
        self.data = self.data[self.data['stable'] == True].copy()
        stable_count = len(self.data)
        
        # Handle polymorphs by keeping most stable (lowest formation energy)
        final_data = []
        for composition, group in self.data.groupby(self.formula_col):
            if len(group) > 1:
                # Keep entry with lowest formation energy
                best_entry = group.loc[group['formation_energy (eV/atom)'].idxmin()]
                final_data.append(best_entry)
            else:
                final_data.append(group.iloc[0])
        
        self.data = pd.DataFrame(final_data).reset_index(drop=True)
        
        print(f"  Original: {original_count} → Stable: {stable_count} → Final: {len(self.data)} entries")
        return self.data
    
    def parse_composition(self, composition_str):
        """Public alias for _parse_composition method."""
        return self._parse_composition(composition_str)
    
    def _parse_composition(self, composition_str):
        """Parse composition string into A, B, X site elements."""
        try:
            # Handle both formats: "CaTiO3" and "Ca1 Ti1 O3"
            composition_str = composition_str.strip()
            
            # If it's in compact format (CaTiO3), convert to spaced format
            if ' ' not in composition_str:
                # Use pymatgen to parse and reformat
                try:
                    comp = Composition(composition_str)
                    el_amt = comp.get_el_amt_dict()
                    # Convert to spaced format
                    parts = [f"{el}{int(amt)}" for el, amt in el_amt.items()]
                except:
                    return None, None, None
            else:
                # Already in spaced format
                parts = composition_str.split()
            
            elements_amounts = {}
            
            for part in parts:
                match = re.match(r'([A-Z][a-z]?)(\d+)', part)
                if match:
                    element = match.group(1)
                    amount = int(match.group(2))
                    elements_amounts[element] = amount
                else:
                    return None, None, None
            
            if len(elements_amounts) != 3:
                return None, None, None
            
            # Create pymatgen Composition
            comp = Composition("".join([f"{el}{amt}" for el, amt in elements_amounts.items()]))
            el_amt = comp.get_el_amt_dict()
            elements = list(el_amt.keys())
            
            # Identify anion (X-site)
            anions = ['F', 'Cl', 'Br', 'I', 'O', 'S', 'Se', 'Te', 'N']
            x_site = None
            for el in elements:
                if el in anions:
                    x_site = el
                    break
            
            if not x_site:
                return None, None, None
            
            # Identify cations (A and B sites)
            cations = [el for el in elements if el != x_site]
            if len(cations) != 2:
                return None, None, None
            
            # Classify A and B sites based on ionic radius (large cations go to A-site)
            large_cations = ['Cs', 'Rb', 'K', 'Ba', 'Sr', 'Ca', 'Pb', 'La', 'Ce', 'Pr', 'Nd',
                             'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Y', 'Ac']
            
            a_site = None
            for cation in cations:
                if cation in large_cations:
                    a_site = cation
                    break
            
            if not a_site:
                a_site = cations[0]  # Default to first cation
            
            b_site = [c for c in cations if c != a_site][0]
            
            return a_site, b_site, x_site
            
        except Exception as e:
            return None, None, None
    
    def extract_compositional_features(self):
        """Extract compositional features using matminer featurizers."""
        print("🔧 Extracting compositional features...")
        
        all_features = []
        successful_indices = []
        temp_site_info = []
        feature_names = []
        
        for idx, comp_str in self.data[self.formula_col].items():
            a, b, x = self._parse_composition(comp_str)
            if not all([a, b, x]):
                continue
            
            try:
                site_features = []
                
                # Extract features for each site
                for site_name, element in [('A', a), ('B', b), ('X', x)]:
                    comp_el = Composition(element)
                    
                    # Magpie features
                    combined_site_feats = self.ep_feat.featurize(comp_el)
                    
                    # MatScholar features (if available)
                    if self.matscholar_feat:
                        combined_site_feats.extend(self.matscholar_feat.featurize(comp_el))
                    
                    # MEGNet features (if available)
                    if self.megnet_feat:
                        combined_site_feats.extend(self.megnet_feat.featurize(comp_el))
                    
                    site_features.extend(combined_site_feats)
                
                # Clean features (handle NaN and infinite values)
                clean_features = [
                    float(f) if isinstance(f, (int, float)) and np.isfinite(f) else 0.0 
                    for f in site_features
                ]
                
                all_features.append(clean_features)
                successful_indices.append(idx)
                
                # Store site information
                self.a_site_elements.add(a)
                self.b_site_elements.add(b)
                self.x_site_elements.add(x)
                temp_site_info.append({'index': idx, 'a_site': a, 'b_site': b, 'x_site': x})
                
            except Exception as e:
                continue
        
        # Create feature names
        if not feature_names:
            base_magpie = self.ep_feat.feature_labels()
            for site in ['A', 'B', 'X']:
                feature_names.extend([f"{site}_{f}" for f in base_magpie])
                if self.matscholar_feat:
                    feature_names.extend([f"{site}_{f}" for f in self.matscholar_feat.feature_labels()])
                if self.megnet_feat:
                    feature_names.extend([f"{site}_{f}" for f in self.megnet_feat.feature_labels()])
        
        # Create DataFrame
        self.X_features_compositional = pd.DataFrame(
            all_features, index=successful_indices, columns=feature_names
        )
        self.site_compositions = pd.DataFrame(temp_site_info).set_index('index')
        
        # Filter data to successful indices
        self.data = self.data.loc[successful_indices].copy()
        
        print(f"✅ Compositional features extracted: {self.X_features_compositional.shape}")
        return self.X_features_compositional
    
    def extract_structural_features(self, struct_encoder):
        """Extract structural features (crystal system and space group)."""
        print("🔧 Extracting structural features...")
        
        # Fit encoder on all structural data
        all_structural_data = self.original_data[['crystal_system', 'space_group']].copy()
        struct_encoder.fit(all_structural_data)
        
        # Transform current data
        structural_data = self.data[['crystal_system', 'space_group']].copy()
        structural_encoded = struct_encoder.transform(structural_data)
        structural_feature_names = struct_encoder.get_feature_names_out(['crystal_system', 'space_group'])
        
        self.structural_features_df = pd.DataFrame(
            structural_encoded, index=self.data.index, columns=structural_feature_names
        )
        
        print(f"✅ Structural features extracted: {self.structural_features_df.shape}")
        return self.structural_features_df
    
    def combine_features(self):
        """Combine compositional and structural features."""
        print("🔗 Combining features...")
        
        # Combine all features
        self.X_features = pd.concat([
            self.X_features_compositional, 
            self.structural_features_df
        ], axis=1).dropna()
        
        # Filter data to valid feature rows
        self.data = self.data.loc[self.X_features.index].copy()
        self.feature_columns = self.X_features.columns.tolist()
        
        print(f"✅ Combined features: {len(self.data)} samples, {len(self.feature_columns)} features")
        return self.X_features
    
    def extract_target_properties(self):
        """Extract target properties for training."""
        required_cols = ['band_gap (eV)', 'formation_energy (eV/atom)', 'total_magnetisation (bohr)']
        missing_cols = [col for col in required_cols if col not in self.data.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Remove rows with missing target values
        self.data = self.data.dropna(subset=required_cols).copy()
        
        properties = {
            'bandgap': self.data['band_gap (eV)'].values,
            'formation_energy': self.data['formation_energy (eV/atom)'].values,
            'magnetization': self.data['total_magnetisation (bohr)'].values
        }
        
        print(f"✅ Target properties extracted for {len(self.data)} samples")
        return properties
    
    def preprocess_pipeline(self, data_path, struct_encoder):
        """Complete preprocessing pipeline."""
        print("🚀 Starting data preprocessing pipeline...")
        
        # Load and clean data
        self.load_data(data_path)
        self.clean_data()
        
        # Extract features
        self.extract_compositional_features()
        self.extract_structural_features(struct_encoder)
        self.combine_features()
        
        # Extract targets
        properties = self.extract_target_properties()
        
        print("✅ Preprocessing pipeline completed")
        return self.X_features.values, properties
    
    def process_single_composition(self, composition_str, crystal_system, space_group, struct_encoder):
        """Process a single composition for prediction."""
        try:
            # Parse composition
            a, b, x = self._parse_composition(composition_str)
            if not all([a, b, x]):
                raise ValueError(f"Could not parse composition: {composition_str}")
            
            # Extract compositional features
            site_features = []
            for element in [a, b, x]:
                comp_el = Composition(element)
                
                # Magpie features
                feats = self.ep_feat.featurize(comp_el)
                
                # MatScholar features (if available)
                if self.matscholar_feat:
                    feats.extend(self.matscholar_feat.featurize(comp_el))
                
                # MEGNet features (if available)
                if self.megnet_feat:
                    feats.extend(self.megnet_feat.featurize(comp_el))
                
                site_features.extend(feats)
            
            # Clean features
            X_comp = np.array([
                float(f) if isinstance(f, (int, float)) and np.isfinite(f) else 0.0 
                for f in site_features
            ]).reshape(1, -1)
            
            # Extract structural features
            struct_data = pd.DataFrame([{
                'crystal_system': crystal_system,
                'space_group': space_group
            }])
            X_struct = struct_encoder.transform(struct_data)
            
            # Combine features
            X_combined = np.hstack([X_comp, X_struct])
            
            return X_combined
            
        except Exception as e:
            raise ValueError(f"Error processing composition {composition_str}: {str(e)}")
    
    def get_site_elements(self):
        """Get unique elements for each site."""
        return {
            'a_site': list(self.a_site_elements),
            'b_site': list(self.b_site_elements),
            'x_site': list(self.x_site_elements)
        }
    
    def get_data_info(self):
        """Get information about the processed data."""
        if self.data is None:
            return {"status": "No data loaded"}
        
        info = {
            "status": "Data processed",
            "total_samples": len(self.data),
            "feature_count": len(self.feature_columns) if self.feature_columns else 0,
            "site_elements": self.get_site_elements()
        }
        
        if self.X_features is not None:
            info["feature_shape"] = self.X_features.shape
        
        return info