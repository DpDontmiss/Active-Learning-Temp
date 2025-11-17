# Load a trained model and make predictions on new samples

import argparse
import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import Data, Batch

from models.gnn import MaterialGNN, MaterialGNNEnsemble
from models.uncertainty import MonteCarloDropout, DeepEnsemble
from utils.model_utils import load_model


def predict_single(
    model: torch.nn.Module,
    graph: Data,
    uncertainty_estimator=None,
    device: str = 'cpu'
) -> tuple:
    """
    Predict property for a single graph.
    
    Args:
        model: Trained model
        graph: Graph data object
        uncertainty_estimator: Uncertainty estimator (optional)
        device: Device for computation
        
    Returns:
        (prediction, uncertainty) tuple
    """
    model.eval()
    device_obj = torch.device(device)
    
    # Prepare graph
    graph = graph.to(device_obj)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=device_obj)
    
    with torch.no_grad():
        if uncertainty_estimator is not None:
            mean, std = uncertainty_estimator.predict(
                graph.x, graph.edge_index, batch
            )
            return mean.item(), std.item()
        else:
            pred = model(graph.x, graph.edge_index, batch)
            return pred.item(), 0.0


def predict_batch(
    model: torch.nn.Module,
    graphs: list,
    uncertainty_estimator=None,
    device: str = 'cpu',
    batch_size: int = 32
) -> tuple:
    """
    Predict properties for a batch of graphs.
    
    Args:
        model: Trained model
        graphs: List of graph data objects
        uncertainty_estimator: Uncertainty estimator (optional)
        device: Device for computation
        batch_size: Batch size for processing
        
    Returns:
        (predictions, uncertainties) tuple
    """
    model.eval()
    device_obj = torch.device(device)
    
    predictions = []
    uncertainties = []
    
    # Process in batches
    for i in range(0, len(graphs), batch_size):
        batch_graphs = graphs[i:i+batch_size]
        batch_data = Batch.from_data_list(batch_graphs).to(device_obj)
        
        with torch.no_grad():
            if uncertainty_estimator is not None:
                mean, std = uncertainty_estimator.predict(
                    batch_data.x, batch_data.edge_index, batch_data.batch
                )
                predictions.extend(mean.cpu().numpy().squeeze())
                uncertainties.extend(std.cpu().numpy().squeeze())
            else:
                pred = model(batch_data.x, batch_data.edge_index, batch_data.batch)
                predictions.extend(pred.cpu().numpy().squeeze())
                uncertainties.extend([0.0] * len(batch_graphs))
    
    return np.array(predictions), np.array(uncertainties)


def main():
    parser = argparse.ArgumentParser(
        description='Inference with trained material property prediction model'
    )
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to saved model (.pth file)')
    parser.add_argument('--metadata_path', type=str, default=None,
                       help='Path to model metadata (auto-detected if not provided)')
    parser.add_argument('--input_graphs', type=str, default=None,
                       help='Path to input graphs file (PyTorch Geometric format)')
    parser.add_argument('--use_uncertainty', action='store_true',
                       help='Use uncertainty quantification')
    parser.add_argument('--uncertainty_method', type=str, default='mc_dropout',
                       choices=['mc_dropout', 'ensemble'],
                       help='Uncertainty quantification method')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device for computation')
    parser.add_argument('--output_path', type=str, default='predictions.csv',
                       help='Path to save predictions')
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model = load_model(args.model_path, args.metadata_path, args.device)
    
    # Setup uncertainty estimator if requested
    uncertainty_estimator = None
    if args.use_uncertainty:
        if args.uncertainty_method == 'mc_dropout':
            uncertainty_estimator = MonteCarloDropout(model, n_samples=20)
        elif args.uncertainty_method == 'ensemble' and isinstance(model, MaterialGNNEnsemble):
            uncertainty_estimator = DeepEnsemble(model)
        else:
            print("Warning: Ensemble uncertainty requires MaterialGNNEnsemble model")
            print("Falling back to Monte Carlo Dropout")
            uncertainty_estimator = MonteCarloDropout(model, n_samples=20)
    
    # Load input graphs
    if args.input_graphs:
        import pickle
        print(f"Loading graphs from {args.input_graphs}...")
        with open(args.input_graphs, 'rb') as f:
            graphs = pickle.load(f)
    else:
        print("ERROR: --input_graphs required. Provide path to graph file.")
        return
    
    # Make predictions
    print(f"Making predictions on {len(graphs)} graphs...")
    predictions, uncertainties = predict_batch(
        model, graphs, uncertainty_estimator, args.device
    )
    
    # Save results
    import pandas as pd
    results = pd.DataFrame({
        'prediction': predictions,
        'uncertainty': uncertainties
    })
    results.to_csv(args.output_path, index=False)
    print(f"Predictions saved to {args.output_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("PREDICTION SUMMARY")
    print("="*50)
    print(f"Number of samples: {len(predictions)}")
    print(f"Mean prediction: {predictions.mean():.4f}")
    print(f"Std prediction: {predictions.std():.4f}")
    if args.use_uncertainty:
        print(f"Mean uncertainty: {uncertainties.mean():.4f}")
        print(f"Max uncertainty: {uncertainties.max():.4f}")
    print(f"Best predicted value: {predictions.max():.4f}")
    print(f"Worst predicted value: {predictions.min():.4f}")
    
    # Show top predictions
    print("\nTop 5 predictions:")
    top_indices = np.argsort(predictions)[-5:][::-1]
    for i, idx in enumerate(top_indices, 1):
        unc_str = f" (uncertainty: {uncertainties[idx]:.4f})" if args.use_uncertainty else ""
        print(f"{i}. Sample {idx}: {predictions[idx]:.4f}{unc_str}")


if __name__ == "__main__":
    main()

