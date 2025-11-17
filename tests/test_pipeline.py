"""
Tests for active learning pipeline.
"""

import numpy as np
import pytest
from torch_geometric.data import Data

from data.generator import MaterialDatasetGenerator
from active_learning.pipeline import ActiveLearningPipeline


@pytest.fixture
def small_dataset():
    """Create a small dataset for testing."""
    generator = MaterialDatasetGenerator(n_samples=200, seed=42)
    graphs, features, targets = generator.generate_dataset()
    return graphs, features, targets


def test_pipeline_initialization():
    """Test pipeline initialization."""
    pipeline = ActiveLearningPipeline(
        n_initial=20,
        acquisition_batch_size=5
    )
    
    assert pipeline.n_initial == 20
    assert pipeline.acquisition_batch_size == 5


def test_pipeline_data_initialization(small_dataset):
    """Test data initialization."""
    graphs, features, targets = small_dataset
    pipeline = ActiveLearningPipeline(n_initial=30)
    pipeline.initialize_data(graphs, features, targets)
    
    assert len(pipeline.graphs_labeled) == 30
    assert len(pipeline.X_labeled) == 30
    assert len(pipeline.y_labeled) == 30
    assert len(pipeline.graphs_unlabeled) == 170


def test_pipeline_model_initialization():
    """Test model initialization."""
    pipeline = ActiveLearningPipeline()
    pipeline.initialize_model(input_dim=9, hidden_dim=64)
    
    assert pipeline.model is not None
    assert pipeline.uncertainty_estimator is not None
    assert pipeline.acquisition_function is not None


def test_pipeline_training(small_dataset):
    """Test model training."""
    graphs, features, targets = small_dataset
    pipeline = ActiveLearningPipeline(n_initial=50)
    pipeline.initialize_data(graphs, features, targets)
    pipeline.initialize_model(input_dim=9, hidden_dim=64)
    
    # Train model
    initial_loss = None
    pipeline.train_model(epochs=10, verbose=False)
    
    # Model should be trainable
    assert pipeline.model is not None


def test_pipeline_prediction(small_dataset):
    """Test prediction on unlabeled data."""
    graphs, features, targets = small_dataset
    pipeline = ActiveLearningPipeline(n_initial=50)
    pipeline.initialize_data(graphs, features, targets)
    pipeline.initialize_model(input_dim=9, hidden_dim=64)
    pipeline.train_model(epochs=10, verbose=False)
    
    mean, std = pipeline.predict_unlabeled()
    
    assert len(mean) == len(pipeline.graphs_unlabeled)
    assert len(std) == len(pipeline.graphs_unlabeled)


def test_pipeline_sample_selection(small_dataset):
    """Test sample selection."""
    graphs, features, targets = small_dataset
    pipeline = ActiveLearningPipeline(
        n_initial=50,
        acquisition_batch_size=5
    )
    pipeline.initialize_data(graphs, features, targets)
    pipeline.initialize_model(input_dim=9, hidden_dim=64)
    pipeline.train_model(epochs=10, verbose=False)
    
    selected_indices = pipeline.select_next_samples()
    
    assert len(selected_indices) == 5
    assert all(idx not in pipeline.selected_indices for idx in selected_indices)


def test_pipeline_full_run(small_dataset):
    """Test a short active learning run."""
    graphs, features, targets = small_dataset
    
    # Split for test set
    test_size = 40
    test_graphs = graphs[:test_size]
    test_features = features[:test_size]
    test_targets = targets[:test_size]
    
    train_graphs = graphs[test_size:]
    train_features = features[test_size:]
    train_targets = targets[test_size:]
    
    pipeline = ActiveLearningPipeline(
        n_initial=30,
        acquisition_batch_size=5,
        n_iterations=3
    )
    
    results = pipeline.run(
        graphs=train_graphs,
        features=train_features,
        targets=train_targets,
        graphs_test=test_graphs,
        X_test=test_features,
        y_test=test_targets,
        n_iterations=3,
        train_epochs=10,
        verbose=False
    )
    
    assert 'history' in results
    assert len(results['history']['iteration']) > 0
    assert 'mse' in results['history']
    assert 'r2' in results['history']

