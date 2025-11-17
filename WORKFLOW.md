# Complete Project Workflow

This document outlines the complete workflow from model creation to deployment.

## 1. Model Creation & Training

### Step 1: Train the Model

```bash
python main.py --n_initial 50 --n_iterations 20
```

This will:
- Generate synthetic materials dataset
- Initialize active learning pipeline
- Train GNN model iteratively
- Select high-value samples using Bayesian Optimization
- **Automatically save the trained model** to `saved_models/final_model.pth`

### Step 2: Check Saved Model

After training, you'll find:
- `saved_models/final_model.pth` - Model weights
- `saved_models/final_model_metadata.json` - Model architecture and training info

## 2. Model Export

Models are automatically exported after training. The export includes:

**Model File** (`.pth`):
- Complete model state dictionary
- All trained weights and parameters

**Metadata File** (`.json`):
- Model architecture (input_dim, hidden_dim, num_layers, etc.)
- Training metrics (MSE, R², best value discovered)
- Configuration (model_type, uncertainty_method, etc.)

## 3. Model Usage (Inference)

### Basic Inference

```bash
python inference.py --model_path saved_models/final_model.pth --n_samples 100
```

### With Uncertainty Quantification

```bash
python inference.py \
    --model_path saved_models/final_model.pth \
    --n_samples 100 \
    --use_uncertainty \
    --uncertainty_method mc_dropout \
    --output_path predictions.csv
```

### Programmatic Usage

```python
from utils.model_utils import load_model
from models.uncertainty import MonteCarloDropout
from torch_geometric.data import Data

# Load model
model = load_model('saved_models/final_model.pth', device='cpu')

# Setup uncertainty estimator
uncertainty_estimator = MonteCarloDropout(model, n_samples=20)

# Create input graph
graph = Data(x=node_features, edge_index=edge_index)

# Predict
mean, std = uncertainty_estimator.predict(
    graph.x, graph.edge_index, batch=None
)

print(f"Prediction: {mean.item():.4f} ± {std.item():.4f}")
```

## Complete Workflow Example

```bash
# 1. Train model (creates and exports model)
python main.py \
    --n_samples 1000 \
    --n_initial 50 \
    --n_iterations 20 \
    --acquisition_batch_size 10

# 2. Use trained model for inference
python inference.py \
    --model_path saved_models/final_model.pth \
    --n_samples 50 \
    --use_uncertainty \
    --output_path my_predictions.csv

# 3. Check results
cat my_predictions.csv
```

## Model Lifecycle

```
┌─────────────────┐
│  Data Generation│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Training │ → Active Learning Loop
│  (main.py)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Export   │ → saved_models/final_model.pth
│  (automatic)    │   saved_models/final_model_metadata.json
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Loading  │ → load_model()
│  (inference.py) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Predictions    │ → Property predictions + uncertainty
│  (inference.py) │
└─────────────────┘
```

## Key Features

✅ **Automatic Model Saving**: Models are saved after training with full metadata  
✅ **Easy Model Loading**: Simple API to load models with architecture reconstruction  
✅ **Uncertainty Quantification**: Get prediction confidence estimates  
✅ **Batch Processing**: Efficient inference on multiple samples  
✅ **Export to CSV**: Save predictions for further analysis  

## Production Deployment

For production use:

1. **Train once**: Run full active learning pipeline
2. **Export model**: Model automatically saved to `saved_models/`
3. **Deploy inference**: Use `inference.py` or import model utilities
4. **Monitor**: Track prediction uncertainty to identify edge cases

The saved model files can be:
- Version controlled (metadata JSON)
- Shared across teams
- Deployed to production servers
- Used in other Python applications

