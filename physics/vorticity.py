"""
PIV Analyzer V3 - Vorticity Calculations
========================================
Functions for computing vorticity from velocity fields.

Vorticity (for 2D flow):
    ωz = ∂Vy/∂x - ∂Vx/∂y

This measures the local rotation rate of fluid elements.
"""

import numpy as np
from typing import Tuple


def compute_vorticity(
    vx: np.ndarray,
    vy: np.ndarray,
    dx: float,
    dy: float
) -> np.ndarray:
    """
    Compute vorticity (z-component) from 2D velocity field.
    
    Uses central differences via np.gradient for approximation.
    
    Formula:
        ωz = ∂Vy/∂x - ∂Vx/∂y
    
    Args:
        vx: 2D array of Vx velocity component [shape: (ny, nx)].
        vy: 2D array of Vy velocity component [shape: (ny, nx)].
        dx: Grid spacing in X direction.
        dy: Grid spacing in Y direction.
        
    Returns:
        2D array of vorticity values [shape: (ny, nx)].
        Units are [1/time] if velocity is [length/time].
    """
    # np.gradient returns (dF/dy, dF/dx) for 2D array with axis order (y, x)
    # We need to provide spacing in the order of axes: (dy, dx)
    dVx_dy, dVx_dx = np.gradient(vx, dy, dx)
    dVy_dy, dVy_dx = np.gradient(vy, dy, dx)
    
    # Vorticity = dVy/dx - dVx/dy
    vorticity = dVy_dx - dVx_dy
    
    return vorticity


def compute_vorticity_from_grid(grid_results: dict) -> np.ndarray:
    """
    Compute vorticity directly from grid results dictionary.
    
    Convenience function that extracts X, Y, Vx, Vy from grid_results
    and computes vorticity.
    
    Args:
        grid_results: Dictionary with 'X', 'Y', 'Vx', 'Vy' keys.
        
    Returns:
        2D array of vorticity values.
    """
    X = grid_results['X']
    Y = grid_results['Y']
    Vx = grid_results['Vx']
    Vy = grid_results['Vy']
    
    # Compute grid spacing
    dy = Y[1, 0] - Y[0, 0] if Y.shape[0] > 1 else 1.0
    dx = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 1.0
    
    return compute_vorticity(Vx, Vy, dx, dy)


def find_vortex_cores(
    vorticity: np.ndarray,
    threshold_percentile: float = 95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identify vortex cores as points where |ωz| exceeds a threshold.
    
    Args:
        vorticity: 2D array of vorticity values.
        threshold_percentile: Percentile threshold for vortex detection.
        
    Returns:
        Tuple of (y_indices, x_indices) of vortex core locations.
    """
    threshold = np.nanpercentile(np.abs(vorticity), threshold_percentile)
    vortex_mask = np.abs(vorticity) > threshold
    
    return np.where(vortex_mask)
