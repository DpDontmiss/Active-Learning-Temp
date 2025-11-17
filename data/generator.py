# Synthetic dataset generator for materials
# NOTE: This generates synthetic data for testing. In production, you'd load real data
# from sources like Materials Project (materialsproject.org) or other materials databases

import numpy as np
import torch
from torch_geometric.data import Data
from typing import List, Tuple
import random


class MaterialDatasetGenerator:
    # Generates fake molecular graphs for testing
    # Real data would come from Materials Project API or similar
    
    def __init__(
        self,
        n_samples: int = 1000,
        n_atoms_range: Tuple[int, int] = (5, 20),
        n_features: int = 9,
        seed: int = 42
    ):
        self.n_samples = n_samples
        self.n_atoms_range = n_atoms_range
        self.n_features = n_features
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
    
    def generate_graph(self, n_atoms: int) -> Data:
        # Create a random molecular graph
        # Node features = atomic properties (random for now)
        node_features = np.random.rand(n_atoms, self.n_features).astype(np.float32)
        node_features = torch.FloatTensor(node_features)
        
        # Build edge connections (bonds between atoms)
        edge_list = []
        
        # Start with a chain to keep it connected
        for i in range(n_atoms - 1):
            edge_list.append([i, i + 1])
            edge_list.append([i + 1, i])  # undirected graph
        
        # Add some random extra bonds
        n_extra_edges = np.random.randint(0, n_atoms // 2)
        for _ in range(n_extra_edges):
            i, j = np.random.choice(n_atoms, size=2, replace=False)
            if [i, j] not in edge_list:
                edge_list.append([i, j])
                edge_list.append([j, i])
        
        edge_index = torch.LongTensor(edge_list).t().contiguous()
        
        return Data(x=node_features, edge_index=edge_index)
    
    def compute_property(self, graph: Data) -> float:
        # Fake property calculation - simulates formation energy or band gap
        # In real data, this would come from DFT calculations or experiments
        
        mean_features = graph.x.mean(dim=0).numpy()
        n_atoms = graph.x.size(0)
        n_edges = graph.edge_index.size(1) // 2  # undirected, so divide by 2
        
        # Simple function: depends on composition, size, and connectivity
        # Higher = better (like lower formation energy)
        property_value = (
            mean_features.sum() * 0.5 +
            n_atoms * 0.1 +
            n_edges * 0.05 +
            np.random.normal(0, 0.1)  # add some noise
        )
        
        return float(property_value)
    
    def generate_dataset(self) -> Tuple[List[Data], np.ndarray, np.ndarray]:
        # Generate all graphs and their properties
        graphs = []
        features = []
        targets = []
        
        for _ in range(self.n_samples):
            n_atoms = np.random.randint(*self.n_atoms_range)
            graph = self.generate_graph(n_atoms)
            property_value = self.compute_property(graph)
            
            graphs.append(graph)
            # Use mean node features as the graph-level feature vector
            features.append(graph.x.mean(dim=0).numpy())
            targets.append(property_value)
        
        features = np.array(features)
        targets = np.array(targets)
        
        return graphs, features, targets
    
    def generate_with_splits(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[
        Tuple[List[Data], np.ndarray, np.ndarray],
        Tuple[List[Data], np.ndarray, np.ndarray],
        Tuple[List[Data], np.ndarray, np.ndarray]
    ]:
        # Split into train/val/test sets
        graphs, features, targets = self.generate_dataset()
        
        n_total = len(graphs)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        indices = np.random.permutation(n_total)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        train_data = (
            [graphs[i] for i in train_indices],
            features[train_indices],
            targets[train_indices]
        )
        val_data = (
            [graphs[i] for i in val_indices],
            features[val_indices],
            targets[val_indices]
        )
        test_data = (
            [graphs[i] for i in test_indices],
            features[test_indices],
            targets[test_indices]
        )
        
        return train_data, val_data, test_data

