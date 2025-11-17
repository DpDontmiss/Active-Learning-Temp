"""
Tests for GNN models.
"""

import torch
import pytest
from torch_geometric.data import Data, Batch

from models.gnn import MaterialGNN, MaterialGNNEnsemble


@pytest.fixture
def sample_graph():
    """Create a sample graph for testing."""
    n_nodes = 10
    n_features = 9
    x = torch.randn(n_nodes, n_features)
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8, 9]
    ], dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


def test_material_gnn_forward(sample_graph):
    """Test MaterialGNN forward pass."""
    model = MaterialGNN(input_dim=9, hidden_dim=64, num_layers=2)
    model.eval()
    
    with torch.no_grad():
        output = model(sample_graph.x, sample_graph.edge_index)
    
    assert output.shape == (1, 1)  # Single graph, single output
    assert not torch.isnan(output).any()


def test_material_gnn_batch():
    """Test MaterialGNN with batched graphs."""
    graphs = []
    for _ in range(3):
        n_nodes = torch.randint(5, 15, (1,)).item()
        x = torch.randn(n_nodes, 9)
        edge_index = torch.randint(0, n_nodes, (2, n_nodes * 2))
        graphs.append(Data(x=x, edge_index=edge_index))
    
    batch = Batch.from_data_list(graphs)
    model = MaterialGNN(input_dim=9, hidden_dim=64)
    model.eval()
    
    with torch.no_grad():
        output = model(batch.x, batch.edge_index, batch.batch)
    
    assert output.shape == (3, 1)  # Batch of 3 graphs


def test_material_gnn_uncertainty(sample_graph):
    """Test uncertainty quantification with Monte Carlo Dropout."""
    model = MaterialGNN(input_dim=9, hidden_dim=64, dropout=0.2)
    
    mean, std = model.predict_with_uncertainty(
        sample_graph.x, sample_graph.edge_index, n_samples=10
    )
    
    assert mean.shape == (1, 1)
    assert std.shape == (1, 1)
    assert not torch.isnan(mean).any()
    assert not torch.isnan(std).any()
    assert (std >= 0).all()


def test_material_gnn_ensemble(sample_graph):
    """Test MaterialGNNEnsemble."""
    ensemble = MaterialGNNEnsemble(
        n_models=3, input_dim=9, hidden_dim=64
    )
    ensemble.eval()
    
    with torch.no_grad():
        output = ensemble(sample_graph.x, sample_graph.edge_index)
    
    assert output.shape == (1, 1)
    
    # Test uncertainty prediction
    mean, std = ensemble.predict_with_uncertainty(
        sample_graph.x, sample_graph.edge_index
    )
    
    assert mean.shape == (1, 1)
    assert std.shape == (1, 1)


def test_material_gnn_training(sample_graph):
    """Test that model can be trained."""
    model = MaterialGNN(input_dim=9, hidden_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    
    model.train()
    optimizer.zero_grad()
    pred = model(sample_graph.x, sample_graph.edge_index)
    target = torch.tensor([[1.0]])
    loss = criterion(pred, target)
    loss.backward()
    optimizer.step()
    
    assert loss.item() >= 0

