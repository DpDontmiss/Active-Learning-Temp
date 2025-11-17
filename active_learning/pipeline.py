# Active learning pipeline - iteratively selects best samples to label

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import time

from ..models.gnn import MaterialGNN, MaterialGNNEnsemble
from ..models.uncertainty import MonteCarloDropout, DeepEnsemble
from .acquisition import BayesianOptimizationAcquisition, UncertaintyBasedAcquisition


class ActiveLearningPipeline:
    # Main loop: train -> predict -> select best samples -> retrain
    
    def __init__(
        self,
        model_type: str = 'gnn',
        uncertainty_method: str = 'mc_dropout',
        acquisition_method: str = 'bayesian',
        n_initial: int = 50,
        acquisition_batch_size: int = 10,
        device: str = 'cpu',
        use_ensemble: bool = False,
        n_ensemble_models: int = 5
    ):
        self.model_type = model_type
        self.uncertainty_method = uncertainty_method
        self.acquisition_method = acquisition_method
        self.n_initial = n_initial
        self.acquisition_batch_size = acquisition_batch_size
        self.device = torch.device(device)
        self.use_ensemble = use_ensemble
        self.n_ensemble_models = n_ensemble_models
        
        # Will be initialized later
        self.model = None
        self.uncertainty_estimator = None
        self.acquisition_function = None
        
        # Store labeled and unlabeled data
        self.X_pool = None
        self.y_pool = None
        self.graphs_pool = None
        self.X_labeled = []
        self.y_labeled = []
        self.graphs_labeled = []
        self.X_unlabeled = []
        self.graphs_unlabeled = []
        self.selected_indices = []
        
        # Track progress
        self.history = {
            'iteration': [],
            'n_labeled': [],
            'mse': [],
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
            self.acquisition_function = UncertaintyBasedAcquisition()
    
    def initialize_data(
        self,
        graphs: List[Data],
        features: np.ndarray,
        targets: np.ndarray
    ):
        """
        Initialize the labeled and unlabeled pools.
        
        Args:
            graphs: List of graph data objects
            features: Feature matrix [n_samples, n_features]
            targets: Target values [n_samples]
        """
        # Random initial selection
        n_total = len(graphs)
        initial_indices = np.random.choice(
            n_total, size=min(self.n_initial, n_total), replace=False
        )
        
        self.selected_indices = list(initial_indices)
        unlabeled_indices = [i for i in range(n_total) if i not in self.selected_indices]
        
        # Split into labeled and unlabeled
        self.graphs_labeled = [graphs[i] for i in initial_indices]
        self.X_labeled = features[initial_indices]
        self.y_labeled = targets[initial_indices]
        
        self.graphs_unlabeled = [graphs[i] for i in unlabeled_indices]
        self.X_unlabeled = features[unlabeled_indices]
        
        # Store full pools
        self.graphs_pool = graphs
        self.X_pool = features
        self.y_pool = targets
    
    def train_model(
        self,
        epochs: int = 100,
        lr: float = 0.001,
        batch_size: int = 32,
        verbose: bool = False
    ):
        """Train the model on labeled data."""
        if len(self.graphs_labeled) == 0:
            return
        
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Prepare data
        batch_data = Batch.from_data_list(self.graphs_labeled).to(self.device)
        y_tensor = torch.FloatTensor(self.y_labeled).to(self.device)
        
        # Training loop
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            if self.use_ensemble:
                # For ensemble, average loss across models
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
        """
        Predict on unlabeled data with uncertainty.
        
        Returns:
            mean: Mean predictions
            std: Uncertainty estimates
        """
        if len(self.graphs_unlabeled) == 0:
            return np.array([]), np.array([])
        
        self.model.eval()
        batch_data = Batch.from_data_list(self.graphs_unlabeled).to(self.device)
        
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
                std = np.zeros_like(mean)  # No uncertainty estimate
        
        return mean, std
    
    def select_next_samples(self) -> List[int]:
        """Select next batch of samples using acquisition function."""
        if len(self.graphs_unlabeled) == 0:
            return []
        
        # Get predictions and uncertainties
        mean_pred, std_pred = self.predict_unlabeled()
        
        # Get feature representations (use graph embeddings or node features)
        # For simplicity, we'll use mean node features as features
        X_candidates = np.array([
            graph.x.mean(dim=0).numpy() for graph in self.graphs_unlabeled
        ])
        
        # Select samples
        if self.acquisition_method == 'bayesian':
            # Fit GP on labeled data
            if len(self.X_labeled) > 0:
                self.acquisition_function.fit_gp(self.X_labeled, self.y_labeled)
            
            # Select using Bayesian optimization
            selected_local_indices, _ = self.acquisition_function.select_samples(
                X_candidates,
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
        
        # Convert local indices to global pool indices
        unlabeled_indices = [
            i for i in range(len(self.graphs_pool))
            if i not in self.selected_indices
        ]
        selected_global_indices = [unlabeled_indices[idx] for idx in selected_local_indices]
        
        return selected_global_indices
    
    def update_labeled_pool(self, new_indices: List[int]):
        """Add newly selected samples to labeled pool."""
        for idx in new_indices:
            if idx not in self.selected_indices:
                self.selected_indices.append(idx)
                self.graphs_labeled.append(self.graphs_pool[idx])
                self.X_labeled = np.vstack([self.X_labeled, self.X_pool[idx:idx+1]])
                self.y_labeled = np.append(self.y_labeled, self.y_pool[idx])
        
        # Update unlabeled pool
        self.graphs_unlabeled = [
            self.graphs_pool[i] for i in range(len(self.graphs_pool))
            if i not in self.selected_indices
        ]
        self.X_unlabeled = self.X_pool[
            [i for i in range(len(self.graphs_pool)) if i not in self.selected_indices]
        ]
    
    def evaluate(self, X_test, y_test, graphs_test) -> Dict[str, float]:
        """Evaluate model on test set."""
        self.model.eval()
        batch_data = Batch.from_data_list(graphs_test).to(self.device)
        
        with torch.no_grad():
            if self.use_ensemble:
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
            else:
                pred = self.model(batch_data.x, batch_data.edge_index, batch_data.batch)
            
            pred_np = pred.cpu().numpy().squeeze()
        
        mse = mean_squared_error(y_test, pred_np)
        r2 = r2_score(y_test, pred_np)
        
        return {'mse': mse, 'r2': r2, 'best_value': np.max(y_test)}
    
    def run(
        self,
        graphs: List[Data],
        features: np.ndarray,
        targets: np.ndarray,
        graphs_test: List[Data],
        X_test: np.ndarray,
        y_test: np.ndarray,
        n_iterations: int = 20,
        train_epochs: int = 100,
        verbose: bool = True
    ) -> Dict:
        """
        Run the active learning loop.
        
        Args:
            graphs: All graph data objects
            features: Feature matrix
            targets: Target values
            graphs_test: Test graph data
            X_test: Test features
            y_test: Test targets
            n_iterations: Number of active learning iterations
            train_epochs: Epochs per training round
            verbose: Whether to print progress
            
        Returns:
            Dictionary with history and results
        """
        # Initialize
        self.initialize_data(graphs, features, targets)
        self.initialize_model(input_dim=graphs[0].x.size(1))
        
        if verbose:
            print(f"Starting active learning with {len(self.graphs_labeled)} initial samples")
            print(f"Unlabeled pool: {len(self.graphs_unlabeled)} samples")
        
        # Initial training
        start_time = time.time()
        self.train_model(epochs=train_epochs, verbose=verbose)
        training_time = time.time() - start_time
        
        # Initial evaluation
        metrics = self.evaluate(X_test, y_test, graphs_test)
        self.history['iteration'].append(0)
        self.history['n_labeled'].append(len(self.graphs_labeled))
        self.history['mse'].append(metrics['mse'])
        self.history['r2'].append(metrics['r2'])
        self.history['best_value'].append(metrics['best_value'])
        self.history['acquisition_time'].append(0)
        self.history['training_time'].append(training_time)
        
        if verbose:
            print(f"Iteration 0: MSE={metrics['mse']:.4f}, R²={metrics['r2']:.4f}")
        
        # Active learning loop
        for iteration in range(1, n_iterations + 1):
            if len(self.graphs_unlabeled) == 0:
                if verbose:
                    print("No more unlabeled samples available")
                break
            
            # Select next samples
            start_time = time.time()
            new_indices = self.select_next_samples()
            acquisition_time = time.time() - start_time
            
            if len(new_indices) == 0:
                break
            
            # Update labeled pool
            self.update_labeled_pool(new_indices)
            
            # Retrain model
            start_time = time.time()
            self.train_model(epochs=train_epochs, verbose=False)
            training_time = time.time() - start_time
            
            # Evaluate
            metrics = self.evaluate(X_test, y_test, graphs_test)
            
            # Update history
            self.history['iteration'].append(iteration)
            self.history['n_labeled'].append(len(self.graphs_labeled))
            self.history['mse'].append(metrics['mse'])
            self.history['r2'].append(metrics['r2'])
            self.history['best_value'].append(metrics['best_value'])
            self.history['acquisition_time'].append(acquisition_time)
            self.history['training_time'].append(training_time)
            
            if verbose:
                print(
                    f"Iteration {iteration}: "
                    f"Labeled={len(self.graphs_labeled)}, "
                    f"MSE={metrics['mse']:.4f}, "
                    f"R²={metrics['r2']:.4f}, "
                    f"Best={metrics['best_value']:.4f}"
                )
        
        return {
            'history': self.history,
            'final_model': self.model,
            'selected_indices': self.selected_indices
        }

