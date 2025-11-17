# Acquisition functions for selecting which samples to label next
# Uses Bayesian optimization (GP) to balance exploration vs exploitation

import torch
import numpy as np
from typing import Tuple, Optional
from botorch.acquisition import UpperConfidenceBound, ExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_model
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.preprocessing import StandardScaler


class BayesianOptimizationAcquisition:
    # Uses Gaussian Process to pick best samples
    # UCB = Upper Confidence Bound (explore uncertain + high value regions)
    
    def __init__(
        self,
        acquisition_type: str = 'ucb',
        beta: float = 2.0,
        use_uncertainty: bool = True
    ):
        self.acquisition_type = acquisition_type
        self.beta = beta
        self.use_uncertainty = use_uncertainty
        self.gp_model = None
        self.scaler = StandardScaler()
    
    def fit_gp(self, X: np.ndarray, y: np.ndarray):
        """
        Fit a Gaussian Process model to the observed data.
        
        Args:
            X: Feature matrix [n_samples, n_features]
            y: Target values [n_samples]
        """
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert to tensors
        X_tensor = torch.from_numpy(X_scaled).float()
        y_tensor = torch.from_numpy(y).float().unsqueeze(-1)
        
        # Initialize and fit GP
        self.gp_model = SingleTaskGP(X_tensor, y_tensor)
        mll = ExactMarginalLogLikelihood(self.gp_model.likelihood, self.gp_model)
        fit_gpytorch_model(mll)
    
    def compute_acquisition(
        self,
        X_candidates: np.ndarray,
        model_mean: Optional[np.ndarray] = None,
        model_std: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute acquisition values for candidate samples.
        
        Args:
            X_candidates: Candidate feature matrix [n_candidates, n_features]
            model_mean: Predicted means from GNN (optional)
            model_std: Predicted stds from GNN (optional)
            
        Returns:
            Acquisition values [n_candidates]
        """
        if self.gp_model is None:
            raise ValueError("GP model not fitted. Call fit_gp() first.")
        
        # Normalize candidates
        X_scaled = self.scaler.transform(X_candidates)
        X_tensor = torch.from_numpy(X_scaled).float()
        
        # Get GP predictions
        with torch.no_grad():
            posterior = self.gp_model.posterior(X_tensor)
            gp_mean = posterior.mean.squeeze(-1).numpy()
            gp_std = posterior.variance.sqrt().squeeze(-1).numpy()
        
        # Combine GP uncertainty with model uncertainty if available
        if self.use_uncertainty and model_std is not None:
            # Combine uncertainties (additive)
            total_std = np.sqrt(gp_std ** 2 + model_std.squeeze() ** 2)
        else:
            total_std = gp_std
        
        # Compute acquisition value
        if self.acquisition_type == 'ucb':
            # Upper Confidence Bound
            acquisition = gp_mean + self.beta * total_std
        elif self.acquisition_type == 'ei':
            # Expected Improvement (simplified)
            # For simplicity, we use a UCB-like formulation
            best_observed = self.gp_model.train_targets.max().item()
            improvement = gp_mean - best_observed
            acquisition = improvement + self.beta * total_std
            acquisition = np.maximum(acquisition, 0)
        else:
            raise ValueError(f"Unknown acquisition type: {self.acquisition_type}")
        
        return acquisition
    
    def select_samples(
        self,
        X_candidates: np.ndarray,
        n_select: int,
        model_mean: Optional[np.ndarray] = None,
        model_std: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select top samples based on acquisition values.
        
        Args:
            X_candidates: Candidate feature matrix
            n_select: Number of samples to select
            model_mean: Predicted means from GNN (optional)
            model_std: Predicted stds from GNN (optional)
            
        Returns:
            selected_indices: Indices of selected samples
            acquisition_values: Acquisition values for all candidates
        """
        acquisition_values = self.compute_acquisition(
            X_candidates, model_mean, model_std
        )
        
        # Select top n_select samples
        selected_indices = np.argsort(acquisition_values)[-n_select:][::-1]
        
        return selected_indices, acquisition_values


class UncertaintyBasedAcquisition:
    """
    Simple uncertainty-based acquisition function.
    
    Selects samples with highest predictive uncertainty.
    """
    
    def __init__(self):
        """Initialize uncertainty-based acquisition."""
        pass
    
    def select_samples(
        self,
        uncertainties: np.ndarray,
        n_select: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select samples with highest uncertainty.
        
        Args:
            uncertainties: Uncertainty values [n_candidates]
            n_select: Number of samples to select
            
        Returns:
            selected_indices: Indices of selected samples
            acquisition_values: Uncertainty values (same as uncertainties)
        """
        selected_indices = np.argsort(uncertainties)[-n_select:][::-1]
        return selected_indices, uncertainties

