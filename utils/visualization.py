"""
Visualization utilities for active learning results.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional


def plot_learning_curve(
    history: Dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot learning curves for active learning iterations.
    
    Args:
        history: History dictionary from ActiveLearningPipeline
        save_path: Path to save figure (optional)
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    iterations = history['iteration']
    
    # MSE over iterations
    axes[0, 0].plot(iterations, history['mse'], 'b-o')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].set_title('Mean Squared Error')
    axes[0, 0].grid(True)
    
    # R² over iterations
    axes[0, 1].plot(iterations, history['r2'], 'g-o')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('R² Score')
    axes[0, 1].set_title('R² Score')
    axes[0, 1].grid(True)
    
    # Number of labeled samples
    axes[1, 0].plot(iterations, history['n_labeled'], 'r-o')
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Number of Labeled Samples')
    axes[1, 0].set_title('Labeled Pool Size')
    axes[1, 0].grid(True)
    
    # Best value discovered
    axes[1, 1].plot(iterations, history['best_value'], 'm-o')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Best Value')
    axes[1, 1].set_title('Best Value Discovered')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_uncertainty_distribution(
    uncertainties: np.ndarray,
    selected_indices: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot distribution of uncertainties and highlight selected samples.
    
    Args:
        uncertainties: Uncertainty values for all candidates
        selected_indices: Indices of selected samples (optional)
        save_path: Path to save figure (optional)
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.hist(uncertainties, bins=50, alpha=0.7, label='All candidates')
    
    if selected_indices is not None:
        selected_uncertainties = uncertainties[selected_indices]
        ax.hist(selected_uncertainties, bins=20, alpha=0.9, 
                label='Selected samples', color='red')
    
    ax.set_xlabel('Uncertainty')
    ax.set_ylabel('Frequency')
    ax.set_title('Uncertainty Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()

