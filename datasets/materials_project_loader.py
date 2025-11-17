# Materials Project data loader

import os
from typing import List, Dict, Optional
from mp_api.client import MPRester
from pymatgen.core import Structure
import numpy as np


class MaterialsProjectLoader:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("MP_API_KEY")
        if not self.api_key:
            raise ValueError(
                "MP_API_KEY not found. Set environment variable or pass api_key argument.\n"
                "Get your API key from: https://next-gen.materialsproject.org/api"
            )
    
    def fetch_materials(
        self,
        num_materials: int = 5000,
        elements: Optional[List[str]] = None,
        band_gap_range: Optional[tuple] = None,
        formation_energy_range: Optional[tuple] = None,
        fields: Optional[List[str]] = None
    ) -> List[Dict]:
        if fields is None:
            fields = [
                "material_id",
                "structure",
                "formation_energy_per_atom",
                "energy_per_atom",
                "band_gap",
                "density",
                "formula_pretty"
            ]
        
        materials = []
        
        with MPRester(self.api_key) as mpr:
            query_params = {}
            if elements:
                query_params["elements"] = elements
            if band_gap_range:
                query_params["band_gap"] = band_gap_range
            if formation_energy_range:
                query_params["formation_energy_per_atom"] = formation_energy_range
            
            print(f"Fetching up to {num_materials} materials from Materials Project...")
            docs = mpr.materials.summary.search(
                num_elements=(1, 10),
                **query_params,
                fields=fields,
                chunk_size=1000
            )
            for i, doc in enumerate(docs):
                if i >= num_materials:
                    break
                if doc.structure is None or doc.formation_energy_per_atom is None:
                    continue
                
                material = {
                    "material_id": doc.material_id,
                    "structure": doc.structure,
                    "targets": {
                        "formation_energy": doc.formation_energy_per_atom,
                        "energy_per_atom": getattr(doc, "energy_per_atom", None),
                        "band_gap": getattr(doc, "band_gap", None),
                        "density": getattr(doc, "density", None),
                    },
                    "formula": getattr(doc, "formula_pretty", ""),
                }
                materials.append(material)
            
            print(f"Fetched {len(materials)} materials")
        
        return materials
    
    def fetch_by_material_ids(self, material_ids: List[str]) -> List[Dict]:
        fields = [
            "material_id",
            "structure",
            "formation_energy_per_atom",
            "energy_per_atom",
            "band_gap",
            "density",
            "formula_pretty"
        ]
        
        materials = []
        
        with MPRester(self.api_key) as mpr:
            docs = mpr.materials.summary.search(
                material_ids=material_ids,
                fields=fields
            )
            
            for doc in docs:
                if doc.structure is None or doc.formation_energy_per_atom is None:
                    continue
                
                material = {
                    "material_id": doc.material_id,
                    "structure": doc.structure,
                    "targets": {
                        "formation_energy": doc.formation_energy_per_atom,
                        "energy_per_atom": getattr(doc, "energy_per_atom", None),
                        "band_gap": getattr(doc, "band_gap", None),
                        "density": getattr(doc, "density", None),
                    },
                    "formula": getattr(doc, "formula_pretty", ""),
                }
                materials.append(material)
        
        return materials

