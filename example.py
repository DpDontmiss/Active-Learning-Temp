# Quick example using Materials Project data

import os
import numpy as np
import torch
from datasets.materials_project_loader import MaterialsProjectLoader
from datasets.preprocessing import StructureToGraphConverter, MaterialsDataset
from active_learning.pipeline_mp import MaterialsProjectActiveLearningPipeline
from utils.visualization import plot_learning_curve

np.random.seed(42)
torch.manual_seed(42)

# Check for API key
api_key = os.getenv("MP_API_KEY")
if not api_key:
    print("Set MP_API_KEY environment variable first!")
    print("Get key from: https://next-gen.materialsproject.org/api")
    exit(1)

print("Loading Materials Project data...")
loader = MaterialsProjectLoader(api_key=api_key)
materials = loader.fetch_materials(num_materials=500)

converter = StructureToGraphConverter()
dataset = MaterialsDataset(materials, converter, normalize_targets=True)

train_idx, val_idx, test_idx = dataset.get_split_indices(seed=42)

pipeline = MaterialsProjectActiveLearningPipeline(
    dataset=dataset,
    n_initial=30,
    acquisition_batch_size=5,
    device='cpu'
)

print("Running active learning...")
results = pipeline.run(
    train_indices=train_idx,
    val_indices=val_idx,
    test_indices=test_idx,
    n_iterations=5,
    train_epochs=50,
    verbose=True
)

history = results['history']
print(f"\nFinal RMSE: {history['rmse'][-1]:.4f} eV/atom")
print(f"Final R²: {history['r2'][-1]:.4f}")

plot_learning_curve(history, save_path='example_learning_curve.png', show=False)
print("Done!")

