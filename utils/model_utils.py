"""
Model utilities for saving and loading trained models.
"""

import torch
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
from models.gnn import MaterialGNN, MaterialGNNEnsemble


def save_model(
    model: torch.nn.Module,
    save_dir: str,
    model_name: str = "model",
    metadata: Optional[Dict[str, Any]] = None
):
    """
    Save a trained model with metadata.
    
    Args:
        model: Trained model to save
        save_dir: Directory to save the model
        model_name: Name for the model file
        metadata: Additional metadata to save (config, metrics, etc.)
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save model state dict
    model_path = save_path / f"{model_name}.pth"
    torch.save(model.state_dict(), model_path)
    
    # Save model architecture info
    if isinstance(model, MaterialGNN):
        arch_info = {
            'type': 'MaterialGNN',
            'input_dim': model.input_dim,
            'hidden_dim': model.hidden_dim,
            'num_layers': model.num_layers,
            'output_dim': model.output_dim,
            'dropout': model.dropout
        }
    elif isinstance(model, MaterialGNNEnsemble):
        arch_info = {
            'type': 'MaterialGNNEnsemble',
            'n_models': model.n_models,
            'input_dim': model.models[0].input_dim,
            'hidden_dim': model.models[0].hidden_dim,
            'num_layers': model.models[0].num_layers,
            'output_dim': model.models[0].output_dim,
            'dropout': model.models[0].dropout
        }
    else:
        arch_info = {'type': 'unknown'}
    
    # Save metadata
    if metadata:
        arch_info.update(metadata)
    
    metadata_path = save_path / f"{model_name}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(arch_info, f, indent=2)
    
    print(f"Model saved to {model_path}")
    print(f"Metadata saved to {metadata_path}")


def load_model(
    model_path: str,
    metadata_path: Optional[str] = None,
    device: str = 'cpu'
) -> torch.nn.Module:
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the saved model (.pth file)
        metadata_path: Path to metadata file (auto-detected if None)
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    model_path = Path(model_path)
    
    # Load metadata
    if metadata_path is None:
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
    else:
        metadata_path = Path(metadata_path)
    
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Create model architecture
    model_type = metadata.get('type', 'MaterialGNN')
    
    if model_type == 'MaterialGNN':
        model = MaterialGNN(
            input_dim=metadata['input_dim'],
            hidden_dim=metadata['hidden_dim'],
            num_layers=metadata['num_layers'],
            output_dim=metadata['output_dim'],
            dropout=metadata.get('dropout', 0.2)
        )
    elif model_type == 'MaterialGNNEnsemble':
        model = MaterialGNNEnsemble(
            n_models=metadata['n_models'],
            input_dim=metadata['input_dim'],
            hidden_dim=metadata['hidden_dim'],
            num_layers=metadata['num_layers'],
            output_dim=metadata['output_dim'],
            dropout=metadata.get('dropout', 0.2)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load weights
    device_obj = torch.device(device)
    model.load_state_dict(torch.load(model_path, map_location=device_obj))
    model.to(device_obj)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    return model


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    save_dir: str,
    checkpoint_name: str = "checkpoint"
):
    """
    Save a training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        loss: Current loss
        save_dir: Directory to save checkpoint
        checkpoint_name: Name for checkpoint file
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    
    checkpoint_path = save_path / f"{checkpoint_name}.pth"
    torch.save(checkpoint, checkpoint_path)
    
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    Load a training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        device: Device to load on
        
    Returns:
        Dictionary with checkpoint info (epoch, loss, etc.)
    """
    device_obj = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location=device_obj)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    return checkpoint

