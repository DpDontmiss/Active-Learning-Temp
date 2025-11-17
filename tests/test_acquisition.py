"""
Tests for acquisition functions.
"""

import numpy as np
import pytest

from active_learning.acquisition import (
    BayesianOptimizationAcquisition,
    UncertaintyBasedAcquisition
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    X = np.random.randn(100, 9)
    y = np.random.randn(100)
    return X, y


def test_bayesian_optimization_acquisition(sample_data):
    """Test Bayesian Optimization acquisition function."""
    X, y = sample_data
    acquisition = BayesianOptimizationAcquisition(
        acquisition_type='ucb', beta=2.0
    )
    
    # Fit GP
    acquisition.fit_gp(X[:50], y[:50])
    
    # Compute acquisition values
    X_candidates = X[50:]
    acquisition_values = acquisition.compute_acquisition(X_candidates)
    
    assert len(acquisition_values) == len(X_candidates)
    assert not np.isnan(acquisition_values).any()
    
    # Test sample selection
    selected_indices, _ = acquisition.select_samples(
        X_candidates, n_select=5
    )
    
    assert len(selected_indices) == 5
    assert all(0 <= idx < len(X_candidates) for idx in selected_indices)


def test_uncertainty_based_acquisition():
    """Test uncertainty-based acquisition function."""
    acquisition = UncertaintyBasedAcquisition()
    
    uncertainties = np.random.rand(100)
    selected_indices, acquisition_values = acquisition.select_samples(
        uncertainties, n_select=10
    )
    
    assert len(selected_indices) == 10
    assert len(acquisition_values) == len(uncertainties)
    # Selected samples should have highest uncertainty
    assert all(
        uncertainties[selected_indices[i]] >= uncertainties[selected_indices[i+1]]
        for i in range(len(selected_indices) - 1)
    )


def test_acquisition_with_model_uncertainty(sample_data):
    """Test acquisition with model uncertainty."""
    X, y = sample_data
    acquisition = BayesianOptimizationAcquisition(use_uncertainty=True)
    acquisition.fit_gp(X[:50], y[:50])
    
    X_candidates = X[50:]
    model_mean = np.random.randn(len(X_candidates), 1)
    model_std = np.random.rand(len(X_candidates), 1)
    
    acquisition_values = acquisition.compute_acquisition(
        X_candidates, model_mean=model_mean, model_std=model_std
    )
    
    assert len(acquisition_values) == len(X_candidates)
    assert not np.isnan(acquisition_values).any()

