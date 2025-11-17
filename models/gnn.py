# GNN model for predicting material properties from molecular graphs

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch


class MaterialGNN(nn.Module):
    # GNN that takes molecular graphs and predicts properties like formation energy
    
    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 128,
        num_layers: int = 3,
        output_dim: int = 1,
        dropout: float = 0.2,
        use_dropout: bool = True
    ):
        # input_dim: node features (9 = atomic properties)
        # hidden_dim: size of hidden layers
        # num_layers: how many GCN layers to stack
        super(MaterialGNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.dropout = dropout
        self.use_dropout = use_dropout
        
        # Build GCN layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Batch norm helps with training stability
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)
        ])
        
        # FC layers for final prediction (x2 because we concat mean+max pooling)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)
        
    def forward(self, x, edge_index, batch=None):
        # Pass through GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            if self.use_dropout and self.training:
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Pool nodes to get graph-level representation
        if batch is None:
            # single graph case
            dummy_batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            mean_pool = global_mean_pool(x, batch=dummy_batch)
            max_pool = global_max_pool(x, batch=dummy_batch)
        else:
            mean_pool = global_mean_pool(x, batch)
            max_pool = global_max_pool(x, batch)
        
        # Combine mean and max - captures both average and extreme features
        graph_embedding = torch.cat([mean_pool, max_pool], dim=1)
        
        # Final prediction layers
        x = F.relu(self.fc1(graph_embedding))
        if self.use_dropout and self.training:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    
    def predict_with_uncertainty(self, x, edge_index, batch=None, n_samples=10):
        # Monte Carlo dropout for uncertainty estimation
        # Keep dropout on and sample multiple times
        self.train()  # need dropout active
        predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x, edge_index, batch)
                predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)  # uncertainty estimate
        
        return mean, std


class MaterialGNNEnsemble(nn.Module):
    # Ensemble of GNNs - train multiple models and average predictions
    # Uncertainty comes from disagreement between models
    
    def __init__(
        self,
        n_models: int = 5,
        input_dim: int = 9,
        hidden_dim: int = 128,
        num_layers: int = 3,
        output_dim: int = 1,
        dropout: float = 0.2
    ):
        super(MaterialGNNEnsemble, self).__init__()
        
        self.n_models = n_models
        self.models = nn.ModuleList([
            MaterialGNN(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                output_dim=output_dim,
                dropout=dropout,
                use_dropout=True
            )
            for _ in range(n_models)
        ])
    
    def forward(self, x, edge_index, batch=None):
        # Average predictions from all models
        predictions = []
        for model in self.models:
            pred = model(x, edge_index, batch)
            predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)
        return predictions.mean(dim=0)
    
    def predict_with_uncertainty(self, x, edge_index, batch=None):
        # Get predictions from all models, return mean and std
        self.eval()
        predictions = []
        
        with torch.no_grad():
            for model in self.models:
                pred = model(x, edge_index, batch)
                predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)  # std = uncertainty
        
        return mean, std

