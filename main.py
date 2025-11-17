# Main script to run the active learning pipeline
# Can use Ray Tune for hyperparameter search and W&B for logging

import argparse
import numpy as np
import torch
import wandb
from typing import Optional

import os
from utils.visualization import plot_learning_curve
from utils.model_utils import save_model
from ray_tune_integration import run_hyperparameter_sweep


def main():
    parser = argparse.ArgumentParser(
        description='Active Learning for Materials Discovery'
    )
    
    # Data parameters
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Total number of samples in dataset')
    parser.add_argument('--n_initial', type=int, default=50,
                       help='Number of initial random samples')
    parser.add_argument('--n_iterations', type=int, default=20,
                       help='Number of active learning iterations')
    parser.add_argument('--acquisition_batch_size', type=int, default=10,
                       help='Number of samples to acquire per iteration')
    
    # Model parameters
    parser.add_argument('--model_type', type=str, default='gnn',
                       choices=['gnn', 'ensemble'],
                       help='Type of model to use')
    parser.add_argument('--uncertainty_method', type=str, default='mc_dropout',
                       choices=['mc_dropout', 'ensemble'],
                       help='Uncertainty quantification method')
    parser.add_argument('--acquisition_method', type=str, default='bayesian',
                       choices=['bayesian', 'uncertainty'],
                       help='Acquisition function method')
    parser.add_argument('--hidden_dim', type=int, default=128,
                       help='Hidden dimension for GNN')
    parser.add_argument('--n_ensemble_models', type=int, default=5,
                       help='Number of models in ensemble')
    
    # Training parameters
    parser.add_argument('--train_epochs', type=int, default=100,
                       help='Number of training epochs per iteration')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    # Ray Tune integration
    parser.add_argument('--use_ray_tune', action='store_true',
                       help='Use Ray Tune for hyperparameter search')
    parser.add_argument('--n_trials', type=int, default=20,
                       help='Number of Ray Tune trials')
    
    # Weights & Biases integration
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='materials-discovery',
                       help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                       help='W&B entity/team name')
    
    # Other
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device for computation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--verbose', action='store_true',
                       help='Print verbose output')
    
    args = parser.parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Initialize W&B if requested
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args)
        )
    
    # Run hyperparameter search if requested
    if args.use_ray_tune:
        print("Running Ray Tune hyperparameter search...")
        analysis = run_hyperparameter_sweep(
            num_samples=args.n_trials,
            max_epochs=args.train_epochs
        )
        # Update args with best hyperparameters
        best_config = analysis.best_config
        args.hidden_dim = best_config.get('hidden_dim', args.hidden_dim)
        args.lr = best_config.get('lr', args.lr)
        print(f"Using best hyperparameters: {best_config}")
    
    # Load Materials Project data
    api_key = os.getenv("MP_API_KEY")
    if not api_key:
        print("ERROR: MP_API_KEY not set. Get key from: https://next-gen.materialsproject.org/api")
        return
    
    print("Fetching Materials Project data...")
    from datasets.materials_project_loader import MaterialsProjectLoader
    from datasets.preprocessing import StructureToGraphConverter, MaterialsDataset
    from active_learning.pipeline_mp import MaterialsProjectActiveLearningPipeline
    
    loader = MaterialsProjectLoader(api_key=api_key)
    materials = loader.fetch_materials(num_materials=args.n_samples)
    
    converter = StructureToGraphConverter()
    dataset = MaterialsDataset(materials, converter, normalize_targets=True)
    
    train_idx, val_idx, test_idx = dataset.get_split_indices(seed=args.seed)
    print(f"Dataset: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test")
    
    print("Initializing active learning pipeline...")
    pipeline = MaterialsProjectActiveLearningPipeline(
        dataset=dataset,
        model_type=args.model_type,
        uncertainty_method=args.uncertainty_method,
        acquisition_method=args.acquisition_method,
        n_initial=args.n_initial,
        acquisition_batch_size=args.acquisition_batch_size,
        device=args.device,
        use_ensemble=(args.model_type == 'ensemble'),
        n_ensemble_models=args.n_ensemble_models,
        mp_loader=loader
    )
    
    print("Running active learning pipeline...")
    results = pipeline.run(
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        n_iterations=args.n_iterations,
        train_epochs=args.train_epochs,
        verbose=args.verbose
    )
    
    if args.use_wandb:
        history = results['history']
        for i, iteration in enumerate(history['iteration']):
            wandb.log({
                'iteration': iteration,
                'n_labeled': history['n_labeled'][i],
                'rmse': history['rmse'][i],
                'r2': history['r2'][i],
                'best_value': history['best_value'][i],
                'acquisition_time': history['acquisition_time'][i],
                'training_time': history['training_time'][i]
            })
        
        wandb.log({
            'final_rmse': history['rmse'][-1],
            'final_r2': history['r2'][-1],
            'total_labeled': history['n_labeled'][-1],
            'total_iterations': len(history['iteration'])
        })
    
    print("\nSaving trained model...")
    model_metadata = {
        'final_rmse': results['history']['rmse'][-1],
        'final_r2': results['history']['r2'][-1],
        'total_labeled': results['history']['n_labeled'][-1],
        'total_iterations': len(results['history']['iteration']),
        'best_value': results['history']['best_value'][-1],
        'model_type': args.model_type,
        'uncertainty_method': args.uncertainty_method,
        'hidden_dim': args.hidden_dim,
        'n_ensemble_models': args.n_ensemble_models if args.model_type == 'ensemble' else 1
    }
    save_model(
        results['final_model'],
        save_dir='saved_models',
        model_name='final_model',
        metadata=model_metadata
    )
    
    plot_learning_curve(results['history'], save_path='learning_curve.png', show=False)
    
    print("\n" + "="*50)
    print("ACTIVE LEARNING SUMMARY")
    print("="*50)
    print(f"Final RMSE: {results['history']['rmse'][-1]:.4f} eV/atom")
    print(f"Final R²: {results['history']['r2'][-1]:.4f}")
    print(f"Total labeled samples: {results['history']['n_labeled'][-1]}")
    print(f"Total iterations: {len(results['history']['iteration'])}")
    print(f"Best value discovered: {results['history']['best_value'][-1]:.4f} eV/atom")
    
    if args.use_wandb:
        wandb.finish()
    
    print("\nDone!")


if __name__ == "__main__":
    main()

