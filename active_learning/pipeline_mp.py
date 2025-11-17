# Active learning pipeline adapted for Materials Project data
# Works with material IDs and can fetch new materials on demand

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import mean_squared_error, r2_score
import time

from ..models.gnn import MaterialGNN, MaterialGNNEnsemble
from ..models.uncertainty import MonteCarloDropout, DeepEnsemble
from .acquisition import BayesianOptimizationAcquisition, UncertaintyBasedAcquisition
from ..datasets.materials_project_loader import MaterialsProjectLoader
from ..datasets.preprocessing import MaterialsDataset


class MaterialsProjectActiveLearningPipeline:
    # Active learning pipeline for Materials Project data
    # Handles material IDs and can fetch new materials during acquisition
    
    def __init__(
        self,
        dataset: MaterialsDataset,
        model_type: str = 'gnn',
        uncertainty_method: str = 'mc_dropout',
        acquisition_method: str = 'bayesian',
        n_initial: int = 50,
        acquisition_batch_size: int = 10,
        device: str = 'cpu',
        use_ensemble: bool = False,
        n_ensemble_models: int = 5,
        mp_loader: Optional[MaterialsProjectLoader] = None
    ):
        self.dataset = dataset
        self.model_type = model_type
        self.uncertainty_method = uncertainty_method
        self.acquisition_method = acquisition_method
        self.n_initial = n_initial
        self.acquisition_batch_size = acquisition_batch_size
        self.device = torch.device(device)
        self.use_ensemble = use_ensemble
        self.n_ensemble_models = n_ensemble_models
        self.mp_loader = mp_loader  # For fetching new materials if needed
        
        # Initialize model
        self.model = None
        self.uncertainty_estimator = None
        self.acquisition_function = None
        
        # Data storage - using material IDs
        self.labeled_material_ids = []
        self.unlabeled_material_ids = []
        self.selected_material_ids = []
        
        # History tracking
        self.history = {
            'iteration': [],
            'n_labeled': [],
            'rmse': [],
            'r2': [],
            'best_value': [],
            'acquisition_time': [],
            'training_time': []
        }
    
    def initialize_model(self, input_dim: int = 9, hidden_dim: int = 128):
        """Initialize the prediction model."""
        if self.use_ensemble or self.model_type == 'ensemble':
            self.model = MaterialGNNEnsemble(
                n_models=self.n_ensemble_models,
                input_dim=input_dim,
                hidden_dim=hidden_dim
            ).to(self.device)
            if self.uncertainty_method == 'ensemble':
                self.uncertainty_estimator = DeepEnsemble(self.model)
        else:
            self.model = MaterialGNN(
                input_dim=input_dim,
                hidden_dim=hidden_dim
            ).to(self.device)
            if self.uncertainty_method == 'mc_dropout':
                self.uncertainty_estimator = MonteCarloDropout(self.model)
        
        # Initialize acquisition function
        if self.acquisition_method == 'bayesian':
            self.acquisition_function = BayesianOptimizationAcquisition()
        else:
            from .acquisition import UncertaintyBasedAcquisition
            self.acquisition_function = UncertaintyBasedAcquisition()
    
    def initialize_data(self, train_indices: np.ndarray, unlabeled_indices: np.ndarray):
        """
        Initialize labeled and unlabeled pools.
        
        Args:
            train_indices: Indices for initial labeled set
            unlabeled_indices: Indices for unlabeled pool
        """
        # Get material IDs
        train_data = self.dataset.get_subset(train_indices)
        unlabeled_data = self.dataset.get_subset(unlabeled_indices)
        
        self.labeled_material_ids = train_data['material_ids']
        self.unlabeled_material_ids = unlabeled_data['material_ids']
        self.selected_material_ids = list(self.labeled_material_ids)
    
    def get_labeled_data(self):
        """Get graphs, features, and targets for labeled materials."""
        labeled_data = self.dataset.get_by_material_ids(self.labeled_material_ids)
        return (
            labeled_data['graphs'],
            labeled_data['features'],
            labeled_data['targets']
        )
    
    def get_unlabeled_data(self):
        """Get graphs, features for unlabeled materials."""
        unlabeled_indices = [
            i for i, mid in enumerate(self.dataset.material_ids)
            if mid in self.unlabeled_material_ids
        ]
        if len(unlabeled_indices) == 0:
            return [], np.array([])
        unlabeled_data = self.dataset.get_subset(unlabeled_indices)
        return (
            unlabeled_data['graphs'],
            unlabeled_data['features']
        )
    
    def train_model(self, epochs: int = 100, lr: float = 0.001, verbose: bool = False):
        """Train the model on labeled data."""
        graphs, features, targets = self.get_labeled_data()
        
        if len(graphs) == 0:
            return
        
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Prepare data
        batch_data = Batch.from_data_list(graphs).to(self.device)
        y_tensor = torch.FloatTensor(targets).to(self.device)
        
        # Training loop
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            if self.use_ensemble:
                total_loss = 0
                for model in self.model.models:
                    pred = model(batch_data.x, batch_data.edge_index, batch_data.batch)
                    loss = criterion(pred.squeeze(), y_tensor)
                    total_loss += loss
                loss = total_loss / len(self.model.models)
            else:
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
                loss = criterion(pred.squeeze(), y_tensor)
            
            loss.backward()
            optimizer.step()
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    def predict_unlabeled(self) -> Tuple[np.ndarray, np.ndarray]:
        """Predict on unlabeled data with uncertainty."""
        graphs, _ = self.get_unlabeled_data()
        
        if len(graphs) == 0:
            return np.array([]), np.array([])
        
        self.model.eval()
        batch_data = Batch.from_data_list(graphs).to(self.device)
        
        if self.uncertainty_estimator is not None:
            mean, std = self.uncertainty_estimator.predict(
                batch_data.x, batch_data.edge_index, batch_data.batch
            )
            mean = mean.cpu().numpy()
            std = std.cpu().numpy()
        else:
            with torch.no_grad():
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
                mean = pred.cpu().numpy()
                std = np.zeros_like(mean)
        
        return mean, std
    
    def select_next_samples(self) -> List[str]:
        """Select next batch of samples using acquisition function."""
        graphs, features = self.get_unlabeled_data()
        
        if len(graphs) == 0:
            return []
        
        # Get predictions and uncertainties
        mean_pred, std_pred = self.predict_unlabeled()
        
        # Select samples
        if self.acquisition_method == 'bayesian':
            # Fit GP on labeled data
            labeled_graphs, labeled_features, labeled_targets = self.get_labeled_data()
            if len(labeled_features) > 0:
                self.acquisition_function.fit_gp(labeled_features, labeled_targets)
            
            # Select using Bayesian optimization
            selected_local_indices, _ = self.acquisition_function.select_samples(
                features,
                self.acquisition_batch_size,
                model_mean=mean_pred,
                model_std=std_pred
            )
        else:
            # Select based on uncertainty
            uncertainties = std_pred.squeeze() if std_pred.ndim > 1 else std_pred
            selected_local_indices, _ = self.acquisition_function.select_samples(
                uncertainties,
                self.acquisition_batch_size
            )
        
        # Convert to material IDs
        selected_material_ids = [self.unlabeled_material_ids[idx] for idx in selected_local_indices]
        
        return selected_material_ids
    
    def update_labeled_pool(self, new_material_ids: List[str]):
        """Add newly selected samples to labeled pool."""
        for mid in new_material_ids:
            if mid not in self.labeled_material_ids:
                self.labeled_material_ids.append(mid)
                if mid in self.unlabeled_material_ids:
                    self.unlabeled_material_ids.remove(mid)
                if mid not in self.selected_material_ids:
                    self.selected_material_ids.append(mid)
    
    def evaluate(self, test_indices: np.ndarray) -> Dict[str, float]:
        """Evaluate model on test set."""
        test_data = self.dataset.get_subset(test_indices)
        graphs = test_data['graphs']
        targets = test_data['targets']
        
        self.model.eval()
        batch_data = Batch.from_data_list(graphs).to(self.device)
        
        with torch.no_grad():
            if self.use_ensemble:
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
            else:
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
            
            pred_np = pred.cpu().numpy().squeeze()
        
        # Denormalize if needed
        if self.dataset.normalize_targets:
            pred_np = self.dataset.denormalize_target(pred_np)
            targets = self.dataset.denormalize_target(targets)
        
        rmse = np.sqrt(mean_squared_error(targets, pred_np))
        r2 = r2_score(targets, pred_np)
        
        return {'rmse': rmse, 'r2': r2, 'best_value': np.max(targets)}
    
    def run(
        self,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        test_indices: np.ndarray,
        n_iterations: int = 20,
        train_epochs: int = 100,
        verbose: bool = True
    ) -> Dict:
        """
        Run the active learning loop.
        
        Args:
            train_indices: Initial training set indices
            val_indices: Validation set indices (for monitoring)
            test_indices: Test set indices (for final evaluation)
            n_iterations: Number of active learning iterations
            train_epochs: Epochs per training round
            verbose: Whether to print progress
        
        Returns:
            Dictionary with history and results
        """
        # Initialize
        unlabeled_from_train = np.setdiff1d(
            np.arange(len(self.dataset.graphs)),
            train_indices
        )
        self.initialize_data(train_indices, unlabeled_from_train)
        self.initialize_model(input_dim=9, hidden_dim=128)
        
        if verbose:
            print(f"Starting active learning with {len(self.labeled_material_ids)} initial samples")
            print(f"Unlabeled pool: {len(self.unlabeled_material_ids)} samples")
        
        # Initial training
        start_time = time.time()
        self.train_model(epochs=train_epochs, verbose=verbose)
        training_time = time.time() - start_time
        
        # Initial evaluation
        metrics = self.evaluate(test_indices)
        self.history['iteration'].append(0)
        self.history['n_labeled'].append(len(self.labeled_material_ids))
        self.history['rmse'].append(metrics['rmse'])
        self.history['r2'].append(metrics['r2'])
        self.history['best_value'].append(metrics['best_value'])
        self.history['acquisition_time'].append(0)
        self.history['training_time'].append(training_time)
        
        if verbose:
            print(f"Iteration 0: RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")
        
        # Active learning loop
        for iteration in range(1, n_iterations + 1):
            if len(self.unlabeled_material_ids) == 0:
                if verbose:
                    print("No more unlabeled samples available")
                break
            
            # Select next samples
            start_time = time.time()
            new_material_ids = self.select_next_samples()
            acquisition_time = time.time() - start_time
            
            if len(new_material_ids) == 0:
                break
            
            # Update labeled pool
            self.update_labeled_pool(new_material_ids)
            
            # Retrain model
            start_time = time.time()
            self.train_model(epochs=train_epochs, verbose=False)
            training_time = time.time() - start_time
            
            # Evaluate
            metrics = self.evaluate(test_indices)
            
            # Update history
            self.history['iteration'].append(iteration)
            self.history['n_labeled'].append(len(self.labeled_material_ids))
            self.history['rmse'].append(metrics['rmse'])
            self.history['r2'].append(metrics['r2'])
            self.history['best_value'].append(metrics['best_value'])
            self.history['acquisition_time'].append(acquisition_time)
            self.history['training_time'].append(training_time)
            
            if verbose:
                print(
                    f"Iteration {iteration}: "
                    f"Labeled={len(self.labeled_material_ids)}, "
                    f"RMSE={metrics['rmse']:.4f}, "
                    f"R²={metrics['r2']:.4f}, "
                    f"Best={metrics['best_value']:.4f}"
                )
        
        return {
            'history': self.history,
            'final_model': self.model,
            'selected_material_ids': self.selected_material_ids
        }

