"""
Tests for data generator.
"""

import pytest
import numpy as np

from data.generator import MaterialDatasetGenerator


def test_generator_initialization():
    """Test generator initialization."""
    generator = MaterialDatasetGenerator(n_samples=100, seed=42)
    
    assert generator.n_samples == 100
    assert generator.n_features == 9


def test_graph_generation():
    """Test single graph generation."""
    generator = MaterialDatasetGenerator()
    graph = generator.generate_graph(n_atoms=10)
    
    assert graph.x.shape[0] == 10  # Number of nodes
    assert graph.x.shape[1] == 9  # Number of features
    assert graph.edge_index.shape[0] == 2  # Edge index format


def test_property_computation():
    """Test property computation."""
    generator = MaterialDatasetGenerator()
    graph = generator.generate_graph(n_atoms=10)
    property_value = generator.compute_property(graph)
    
    assert isinstance(property_value, float)
    assert not np.isnan(property_value)


def test_dataset_generation():
    """Test full dataset generation."""
    generator = MaterialDatasetGenerator(n_samples=50, seed=42)
    graphs, features, targets = generator.generate_dataset()
    
    assert len(graphs) == 50
    assert len(features) == 50
    assert len(targets) == 50
    assert features.shape[1] == 9
    assert targets.shape == (50,)


def test_dataset_splits():
    """Test dataset splitting."""
    generator = MaterialDatasetGenerator(n_samples=100, seed=42)
    train_data, val_data, test_data = generator.generate_with_splits()
    
    train_graphs, train_features, train_targets = train_data
    val_graphs, val_features, val_targets = val_data
    test_graphs, test_features, test_targets = test_data
    
    assert len(train_graphs) + len(val_graphs) + len(test_graphs) == 100
    assert len(train_graphs) > 0
    assert len(val_graphs) > 0
    assert len(test_graphs) > 0

