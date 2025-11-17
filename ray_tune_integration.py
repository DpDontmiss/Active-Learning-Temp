"""
Ray Tune Integration for Distributed Hyperparameter Sweeps

This module integrates Ray Tune for scalable hyperparameter optimization
across compute clusters.
"""

import torch
import numpy as np
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler
from typing import Dict, Any
import os

from models.gnn import MaterialGNN
from data.generator import MaterialDatasetGenerator
from torch_geometric.data import Batch
from sklearn.model_selection import train_test_split


def train_model(config: Dict[str, Any], checkpoint_dir=None):
    """
    Training function for Ray Tune.
    
    Args:
        config: Hyperparameter configuration dictionary
        checkpoint_dir: Checkpoint directory (optional)
    """
    # Generate dataset
    generator = MaterialDatasetGenerator(
        n_samples=config.get('n_samples', 1000),
        seed=42
    )
    graphs, features, targets = generator.generate_dataset()
    
    # Split data
    train_graphs, test_graphs, train_targets, test_targets = train_test_split(
        graphs, targets, test_size=0.2, random_state=42
    )
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MaterialGNN(
        input_dim=config.get('input_dim', 9),
        hidden_dim=config.get('hidden_dim', 128),
        num_layers=config.get('num_layers', 3),
        dropout=config.get('dropout', 0.2)
    ).to(device)
    
    # Training setup
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get('lr', 0.001)
    )
    criterion = torch.nn.MSELoss()
    
    # Training loop
    batch_size = config.get('batch_size', 32)
    epochs = config.get('epochs', 100)
    
    for epoch in range(epochs):
        model.train()
        
        # Batch training
        n_batches = len(train_graphs) // batch_size + 1
        total_loss = 0
        
        for i in range(0, len(train_graphs), batch_size):
            batch_graphs = train_graphs[i:i+batch_size]
            batch_targets = train_targets[i:i+batch_size]
            
            batch_data = Batch.from_data_list(batch_graphs).to(device)
            y_tensor = torch.FloatTensor(batch_targets).to(device)
            
            optimizer.zero_grad()
            pred = model(batch_data.x, batch_data.edge_index, batch_data.batch)
            loss = criterion(pred.squeeze(), y_tensor)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / n_batches
        
        # Validation
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                test_batch = Batch.from_data_list(test_graphs).to(device)
                test_pred = model(
                    test_batch.x, test_batch.edge_index, test_batch.batch
                )
                test_loss = criterion(
                    test_pred.squeeze(),
                    torch.FloatTensor(test_targets).to(device)
                ).item()
            
            # Report metrics to Ray Tune
            tune.report(
                train_loss=avg_loss,
                test_loss=test_loss,
                epoch=epoch
            )


def run_hyperparameter_sweep(
    num_samples: int = 20,
    max_epochs: int = 100,
    resources_per_trial: Dict = None
):
    """
    Run hyperparameter sweep using Ray Tune.
    
    Args:
        num_samples: Number of hyperparameter configurations to try
        max_epochs: Maximum training epochs per trial
        resources_per_trial: Resources allocated per trial
        
    Returns:
        Best trial result
    """
    if resources_per_trial is None:
        resources_per_trial = {"cpu": 2, "gpu": 0.5 if torch.cuda.is_available() else 0}
    
    # Define search space
    config = {
        "lr": tune.loguniform(1e-4, 1e-2),
        "hidden_dim": tune.choice([64, 128, 256]),
        "num_layers": tune.choice([2, 3, 4]),
        "dropout": tune.uniform(0.1, 0.5),
        "batch_size": tune.choice([16, 32, 64]),
        "n_samples": 1000,
        "input_dim": 9,
        "epochs": max_epochs
    }
    
    # Scheduler for early stopping
    scheduler = ASHAScheduler(
        metric="test_loss",
        mode="min",
        max_t=max_epochs,
        grace_period=10
    )
    
    # Reporter
    reporter = CLIReporter(
        metric_columns=["train_loss", "test_loss", "epoch"]
    )
    
    # Run tuning
    analysis = tune.run(
        train_model,
        resources_per_trial=resources_per_trial,
        config=config,
        num_samples=num_samples,
        scheduler=scheduler,
        progress_reporter=reporter,
        local_dir="./ray_results"
    )
    
    print("Best hyperparameters found were: ", analysis.best_config)
    print("Best test loss: ", analysis.best_result["test_loss"])
    
    return analysis


if __name__ == "__main__":
    # Example usage
    analysis = run_hyperparameter_sweep(num_samples=20, max_epochs=100)
    print(f"Best config: {analysis.best_config}")

