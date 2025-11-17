# Convert crystal structures to graphs for GNN

import numpy as np
import torch
from torch_geometric.data import Data
from typing import List, Dict, Optional
from pymatgen.core import Structure
import pickle
import os
from pathlib import Path


class StructureToGraphConverter:
    def __init__(self, cutoff: float = 5.0, max_neighbors: int = 12):
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
    
    def structure_to_graph(self, structure: Structure) -> Data:
        # Get atomic numbers and positions
        atomic_numbers = np.array([site.specie.Z for site in structure])
        positions = np.array([site.coords for site in structure])
        
        edge_index = []
        edge_attr = []
        
        for i in range(len(structure)):
            neighbors = structure.get_neighbors(structure[i], self.cutoff)
            neighbors_sorted = sorted(neighbors, key=lambda x: x[1])[:self.max_neighbors]
            
            for neighbor, distance in neighbors_sorted:
                j = structure.index(neighbor)
                edge_index.append([i, j])
                edge_attr.append([distance])
        
        if len(edge_index) == 0:
            # fallback if no neighbors found
            dists = np.sqrt(((positions[:, None, :] - positions[None, :, :]) ** 2).sum(axis=2))
            np.fill_diagonal(dists, np.inf)
            for i in range(len(structure)):
                nearest = np.argsort(dists[i])[:min(self.max_neighbors, len(structure)-1)]
                for j in nearest:
                    edge_index.append([i, j])
                    edge_attr.append([dists[i, j]])
        
        node_features = self._get_node_features(atomic_numbers)
        edge_index = torch.LongTensor(edge_index).t().contiguous()
        edge_attr = torch.FloatTensor(edge_attr)
        node_features = torch.FloatTensor(node_features)
        
        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
    
    def _get_node_features(self, atomic_numbers: np.ndarray) -> np.ndarray:
        period = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2,
                 11: 3, 12: 3, 13: 3, 14: 3, 15: 3, 16: 3, 17: 3, 18: 3}
        
        electronegativity = {
            1: 2.20, 2: 0.0, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44,
            9: 3.98, 10: 0.0, 11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19,
            16: 2.58, 17: 3.16, 18: 0.0
        }
        
        atomic_radius = {
            1: 53, 2: 31, 3: 167, 4: 112, 5: 87, 6: 67, 7: 56, 8: 48,
            9: 42, 10: 38, 11: 190, 12: 145, 13: 118, 14: 111, 15: 98,
            16: 88, 17: 79, 18: 71
        }
        
        features = []
        for z in atomic_numbers:
            z_int = int(z)
            feat = [
                z / 100.0,
                period.get(z_int, 3) / 10.0,
                electronegativity.get(z_int, 2.0) / 4.0,
                atomic_radius.get(z_int, 100) / 200.0,
            ]
            while len(feat) < 9:
                feat.append(0.0)
            features.append(feat[:9])
        
        return np.array(features, dtype=np.float32)


class MaterialsDataset:
    def __init__(
        self,
        materials: List[Dict],
        converter: StructureToGraphConverter,
        cache_dir: Optional[str] = None,
        normalize_targets: bool = True
    ):
        self.materials = materials
        self.converter = converter
        self.cache_dir = cache_dir
        self.normalize_targets = normalize_targets
        
        self.graph_cache = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self._load_cache()
        
        print("Converting structures to graphs...")
        self.graphs = []
        self.material_ids = []
        self.targets = []
        self.features = []
        
        for i, material in enumerate(materials):
            if i % 100 == 0:
                print(f"  Processed {i}/{len(materials)} structures...")
            
            graph = self._get_graph(material["material_id"], material["structure"])
            self.graphs.append(graph)
            self.material_ids.append(material["material_id"])
            self.targets.append(material["targets"]["formation_energy"])
            self.features.append(graph.x.mean(dim=0).numpy())
        
        self.targets = np.array(self.targets)
        self.features = np.array(self.features)
        
        if normalize_targets:
            self.target_mean = self.targets.mean()
            self.target_std = self.targets.std()
            self.targets = (self.targets - self.target_mean) / self.target_std
            print(f"Normalized targets: mean={self.target_mean:.4f}, std={self.target_std:.4f}")
        else:
            self.target_mean = 0.0
            self.target_std = 1.0
        
        # Save cache
        if cache_dir:
            self._save_cache()
    
    def _get_graph(self, material_id: str, structure: Structure) -> Data:
        if material_id in self.graph_cache:
            return self.graph_cache[material_id]
        
        graph = self.converter.structure_to_graph(structure)
        self.graph_cache[material_id] = graph
        return graph
    
    def _load_cache(self):
        cache_file = Path(self.cache_dir) / "graphs_cache.pkl"
        if cache_file.exists():
            print(f"Loading graph cache from {cache_file}...")
            with open(cache_file, 'rb') as f:
                self.graph_cache = pickle.load(f)
            print(f"Loaded {len(self.graph_cache)} cached graphs")
    
    def _save_cache(self):
        if not self.cache_dir:
            return
        cache_file = Path(self.cache_dir) / "graphs_cache.pkl"
        print(f"Saving graph cache to {cache_file}...")
        with open(cache_file, 'wb') as f:
            pickle.dump(self.graph_cache, f)
    
    def get_split_indices(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42
    ):
        np.random.seed(seed)
        n_total = len(self.graphs)
        indices = np.random.permutation(n_total)
        
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        return train_indices, val_indices, test_indices
    
    def get_subset(self, indices: List[int]):
        return {
            'graphs': [self.graphs[i] for i in indices],
            'features': self.features[indices],
            'targets': self.targets[indices],
            'material_ids': [self.material_ids[i] for i in indices]
        }
    
    def get_by_material_ids(self, material_ids: List[str]):
        indices = [i for i, mid in enumerate(self.material_ids) if mid in material_ids]
        return self.get_subset(indices)
    
    def denormalize_target(self, normalized_value: float) -> float:
        return normalized_value * self.target_std + self.target_mean

