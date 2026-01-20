"""
PIV Analyzer V3 - Velocity Calculations
=======================================
Functions for computing velocity-related physical quantities.

Formulas:
    - Mean Speed: U = sqrt(Vx² + Vy²)
    - TKE (2D): k ≈ 0.75 × (σ_Vx² + σ_Vy²)
    - Turbulence Intensity: TI = sqrt(2/3 × k) / U × 100%
"""

import numpy as np
from typing import Tuple


def compute_mean_speed(mean_vx: float, mean_vy: float) -> float:
    """
    Compute mean flow speed magnitude from velocity components.
    
    Args:
        mean_vx: Mean Vx component.
        mean_vy: Mean Vy component.
        
    Returns:
        Mean speed magnitude U = sqrt(Vx² + Vy²).
    """
    return np.sqrt(mean_vx**2 + mean_vy**2)


def compute_tke(std_vx: float, std_vy: float) -> float:
    """
    Compute 2D Turbulent Kinetic Energy (TKE) approximation.
    
    Uses the isotropic assumption to estimate 3D TKE from 2D data:
    k_2D ≈ 0.75 × (σ_Vx² + σ_Vy²)
    
    This factor (0.75) comes from assuming the out-of-plane component
    variance equals the average of in-plane variances.
    
    Args:
        std_vx: Standard deviation of Vx.
        std_vy: Standard deviation of Vy.
        
    Returns:
        TKE estimate in [velocity_units²].
    """
    return 0.75 * (std_vx**2 + std_vy**2)


def compute_turbulence_intensity(tke: float, mean_speed: float) -> float:
    """
    Compute Turbulence Intensity (TI) as a percentage.
    
    TI = sqrt(2/3 × k) / U × 100%
    
    Args:
        tke: Turbulent Kinetic Energy.
        mean_speed: Mean flow speed magnitude.
        
    Returns:
        Turbulence Intensity in percent [%].
    """
    if mean_speed < 1e-12:
        return 0.0
    return (np.sqrt((2/3) * tke) / mean_speed) * 100


def compute_velocity_stats(
    mean_vx: float, 
    mean_vy: float, 
    std_vx: float, 
    std_vy: float
) -> dict:
    """
    Compute all velocity-derived statistics at once.
    
    Args:
        mean_vx: Mean Vx component.
        mean_vy: Mean Vy component.
        std_vx: Standard deviation of Vx.
        std_vy: Standard deviation of Vy.
        
    Returns:
        dict with 'mean_speed', 'tke', 'TI' keys.
    """
    mean_speed = compute_mean_speed(mean_vx, mean_vy)
    tke = compute_tke(std_vx, std_vy)
    ti = compute_turbulence_intensity(tke, mean_speed)
    
    return {
        'mean_speed': mean_speed,
        'tke': tke,
        'TI': ti
    }


def compute_grid_tke(vx_std: np.ndarray, vy_std: np.ndarray) -> np.ndarray:
    """
    Compute TKE for each cell in a 2D grid.
    
    Args:
        vx_std: 2D array of Vx standard deviation per cell.
        vy_std: 2D array of Vy standard deviation per cell.
        
    Returns:
        2D array of TKE values per cell.
    """
    return 0.75 * (vx_std**2 + vy_std**2)
