# Example: Active learning with Materials Project data
# Shows how to fetch MP data, preprocess, and run active learning

import os
import sys
import numpy as np
import torch
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.materials_project_loader import MaterialsProjectLoader
from datasets.preprocessing import StructureToGraphConverter, MaterialsDataset
from active_learning.pipeline_mp import MaterialsProjectActiveLearningPipeline


def main():
    # Check for API key
    api_key = os.getenv("MP_API_KEY")
    if not api_key:
        print("ERROR: MP_API_KEY environment variable not set!")
        print("Get your API key from: https://next-gen.materialsproject.org/api")
        print("Then set it with: export MP_API_KEY='your_key_here'")
        return
    
    print("="*60)
    print("Materials Project Active Learning Demo")
    print("="*60)
    
    # Step 1: Fetch Materials Project data
    print("\n1. Fetching data from Materials Project...")
    loader = MaterialsProjectLoader(api_key=api_key)
    
    # Fetch a subset of materials (smaller for demo)
    materials = loader.fetch_materials(
        num_materials=1000,  # Start with 1000 for demo
        elements=None,  # Can filter by elements like ["Si", "O"]
        band_gap_range=None,  # Can filter by band gap
    )
    
    print(f"Fetched {len(materials)} materials")
    print(f"Example material: {materials[0]['material_id']} - {materials[0]['formula']}")
    print(f"  Formation energy: {materials[0]['targets']['formation_energy']:.4f} eV/atom")
    
    # Step 2: Preprocess structures to graphs
    print("\n2. Converting structures to graphs...")
    converter = StructureToGraphConverter(cutoff=5.0, max_neighbors=12)
    
    # Create dataset with caching
    cache_dir = "./cache_mp_data"
    dataset = MaterialsDataset(
        materials=materials,
        converter=converter,
        cache_dir=cache_dir,
        normalize_targets=True
    )
    
    print(f"Dataset created: {len(dataset.graphs)} materials")
    print(f"Target range: {dataset.targets.min():.4f} to {dataset.targets.max():.4f} (normalized)")
    
    # Step 3: Create train/val/test splits
    print("\n3. Creating train/val/test splits...")
    train_indices, val_indices, test_indices = dataset.get_split_indices(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
    
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
    
    # Step 4: Initialize active learning pipeline
    print("\n4. Initializing active learning pipeline...")
    pipeline = MaterialsProjectActiveLearningPipeline(
        dataset=dataset,
        model_type='gnn',
        uncertainty_method='mc_dropout',
        acquisition_method='bayesian',
        n_initial=50,  # Start with 50 labeled samples
        acquisition_batch_size=10,  # Add 10 per iteration
        device='cpu',
        use_ensemble=False,
        mp_loader=loader
    )
    
    # Step 5: Run active learning
    print("\n5. Running active learning...")
    print("-" * 60)
    
    results = pipeline.run(
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        n_iterations=5,  # Run 5 acquisition rounds
        train_epochs=50,  # Train for 50 epochs per round
        verbose=True
    )
    
    # Step 6: Print results
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    history = results['history']
    
    print(f"\nInitial RMSE: {history['rmse'][0]:.4f} eV/atom")
    print(f"Final RMSE: {history['rmse'][-1]:.4f} eV/atom")
    print(f"Improvement: {(history['rmse'][0] - history['rmse'][-1]):.4f} eV/atom")
    print(f"Improvement %: {((history['rmse'][0] - history['rmse'][-1]) / history['rmse'][0] * 100):.1f}%")
    
    print(f"\nInitial R²: {history['r2'][0]:.4f}")
    print(f"Final R²: {history['r2'][-1]:.4f}")
    
    print(f"\nTotal labeled samples: {history['n_labeled'][-1]}")
    print(f"Total iterations: {len(history['iteration'])}")
    
    print("\nRMSE over iterations:")
    for i, (iter_num, rmse) in enumerate(zip(history['iteration'], history['rmse'])):
        print(f"  Iteration {iter_num}: RMSE = {rmse:.4f} eV/atom")
    
    print("\nSelected material IDs (first 10):")
    for mid in results['selected_material_ids'][:10]:
        print(f"  {mid}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

