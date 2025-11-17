# Uncertainty estimation methods - MC Dropout and Ensembles

import torch
import torch.nn as nn
from typing import Tuple
from .gnn import MaterialGNN, MaterialGNNEnsemble


class MonteCarloDropout:
    # Use dropout at inference to get uncertainty estimates
    # Sample multiple times and take std as uncertainty
    
    def __init__(self, model: MaterialGNN, n_samples: int = 20):
        self.model = model
        self.n_samples = n_samples
    
    def predict(self, x, edge_index, batch=None) -> Tuple[torch.Tensor, torch.Tensor]:
        # Run forward pass multiple times with dropout on
        self.model.train()  # need dropout active
        predictions = []
        
        with torch.no_grad():
            for _ in range(self.n_samples):
                pred = self.model(x, edge_index, batch)
                predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)  # uncertainty
        
        return mean, std
    
    def get_uncertainty(self, x, edge_index, batch=None) -> torch.Tensor:
        _, std = self.predict(x, edge_index, batch)
        return std


class DeepEnsemble:
    # Use multiple models - uncertainty from disagreement
    
    def __init__(self, ensemble: MaterialGNNEnsemble):
        self.ensemble = ensemble
    
    def predict(self, x, edge_index, batch=None) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.ensemble.predict_with_uncertainty(x, edge_index, batch)
    
    def get_uncertainty(self, x, edge_index, batch=None) -> torch.Tensor:
        _, std = self.predict(x, edge_index, batch)
        return std

