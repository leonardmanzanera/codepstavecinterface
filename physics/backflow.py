"""
PIV Analyzer V3 - Backflow Analysis
====================================
Functions for analyzing flow separation and backflow regions.

Backflow occurs when the streamwise velocity component (Vx) is negative,
indicating reverse flow. This is a key indicator of flow separation
and stall conditions.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional


def compute_backflow_probability(
    backflow_count: np.ndarray,
    total_count: np.ndarray
) -> np.ndarray:
    """
    Compute backflow probability per grid cell.
    
    P_backflow(i,j) = count(Vx < 0) / count_total
    
    Args:
        backflow_count: 2D array of backflow occurrence counts.
        total_count: 2D array of total sample counts per cell.
        
    Returns:
        2D array of backflow probability [0, 1].
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        count_safe = np.where(total_count == 0, np.nan, total_count)
        probability = backflow_count / count_safe
    
    return probability


def find_most_unstable_point(
    backflow_prob: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray
) -> Dict[str, Any]:
    """
    Find the point with highest turbulence/backflow probability.
    
    This identifies the most unstable location in the flow field,
    which is useful for detailed local analysis.
    
    Args:
        backflow_prob: 2D array of backflow probability.
        X: 2D meshgrid of X coordinates.
        Y: 2D meshgrid of Y coordinates.
        
    Returns:
        dict with 'x', 'y', 'probability', 'i', 'j' keys.
    """
    # Find maximum backflow probability location
    # Use nanargmax to handle NaN values
    flat_idx = np.nanargmax(backflow_prob)
    i, j = np.unravel_index(flat_idx, backflow_prob.shape)
    
    return {
        'x': X[i, j],
        'y': Y[i, j],
        'probability': backflow_prob[i, j],
        'i': i,
        'j': j
    }


def compute_separation_zone(
    backflow_prob: np.ndarray,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Identify flow separation zone where backflow probability exceeds threshold.
    
    Args:
        backflow_prob: 2D array of backflow probability.
        threshold: Probability threshold for separation (default: 0.5 = 50%).
        
    Returns:
        Boolean mask where True indicates separation zone.
    """
    return backflow_prob > threshold


def compute_separation_metrics(
    backflow_prob: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Compute summary metrics for flow separation analysis.
    
    Args:
        backflow_prob: 2D array of backflow probability.
        X: 2D meshgrid of X coordinates.
        Y: 2D meshgrid of Y coordinates.
        threshold: Probability threshold for separation.
        
    Returns:
        dict with separation zone metrics:
            - 'area_fraction': Fraction of domain with separation
            - 'mean_probability': Average backflow probability
            - 'max_probability': Maximum backflow probability
            - 'centroid_x', 'centroid_y': Centroid of separation zone
    """
    separation_mask = compute_separation_zone(backflow_prob, threshold)
    
    # Area fraction
    valid_cells = ~np.isnan(backflow_prob)
    area_fraction = np.sum(separation_mask & valid_cells) / np.sum(valid_cells)
    
    # Statistics
    mean_prob = np.nanmean(backflow_prob)
    max_prob = np.nanmax(backflow_prob)
    
    # Centroid of separation zone
    if np.any(separation_mask):
        x_sep = X[separation_mask]
        y_sep = Y[separation_mask]
        weights = backflow_prob[separation_mask]
        
        # Weighted centroid
        centroid_x = np.average(x_sep, weights=weights)
        centroid_y = np.average(y_sep, weights=weights)
    else:
        centroid_x = np.nan
        centroid_y = np.nan
    
    return {
        'area_fraction': area_fraction,
        'mean_probability': mean_prob,
        'max_probability': max_prob,
        'centroid_x': centroid_x,
        'centroid_y': centroid_y
    }
