"""
PIV Analyzer V4 - Advanced Physics Metrics
===========================================
Q-Criterion, Lambda-2, and Anisotropy calculations for vortex identification.

Q-Criterion:
    Q = ½(|Ω|² - |S|²)
    Q > 0: Rotation dominates → Vortex
    Q < 0: Strain dominates → Shear layer

Reference: Hunt, Wray & Moin (1988) "Eddies, Stream, and Convergence Zones"
"""

import numpy as np
from typing import Dict, Tuple, Any


def compute_velocity_gradient_tensor(
    vx: np.ndarray,
    vy: np.ndarray,
    dx: float,
    dy: float
) -> Dict[str, np.ndarray]:
    """
    Compute full 2D velocity gradient tensor components.
    
    Args:
        vx: 2D array of Vx velocity [shape: (ny, nx)]
        vy: 2D array of Vy velocity [shape: (ny, nx)]
        dx: Grid spacing in X direction
        dy: Grid spacing in Y direction
        
    Returns:
        dict with 'dVx_dx', 'dVx_dy', 'dVy_dx', 'dVy_dy'
    """
    # np.gradient returns (dF/dy, dF/dx) for 2D array
    dVx_dy, dVx_dx = np.gradient(vx, dy, dx)
    dVy_dy, dVy_dx = np.gradient(vy, dy, dx)
    
    return {
        'dVx_dx': dVx_dx,
        'dVx_dy': dVx_dy,
        'dVy_dx': dVy_dx,
        'dVy_dy': dVy_dy
    }


def compute_q_criterion(
    vx: np.ndarray,
    vy: np.ndarray,
    dx: float,
    dy: float
) -> np.ndarray:
    """
    Compute Q-criterion for vortex identification.
    
    Q = ½(|Ω|² - |S|²)
    
    Where:
        Ω = Rotation tensor (antisymmetric part of ∇u)
        S = Strain rate tensor (symmetric part of ∇u)
    
    Args:
        vx: 2D array of Vx velocity [shape: (ny, nx)]
        vy: 2D array of Vy velocity [shape: (ny, nx)]
        dx: Grid spacing in X direction
        dy: Grid spacing in Y direction
        
    Returns:
        2D array of Q values.
        Q > 0: Vortex-dominated region
        Q < 0: Shear-dominated region
    """
    grad = compute_velocity_gradient_tensor(vx, vy, dx, dy)
    
    dVx_dx = grad['dVx_dx']
    dVx_dy = grad['dVx_dy']
    dVy_dx = grad['dVy_dx']
    dVy_dy = grad['dVy_dy']
    
    # Rotation tensor component (antisymmetric)
    # Ω_xy = ½(∂Vy/∂x - ∂Vx/∂y) = ωz/2
    omega_xy = 0.5 * (dVy_dx - dVx_dy)
    
    # Strain rate tensor components (symmetric)
    S_xx = dVx_dx
    S_yy = dVy_dy
    S_xy = 0.5 * (dVy_dx + dVx_dy)
    
    # Frobenius norms (squared)
    # |Ω|² = 2 * Ω_xy² (for 2D)
    Omega_squared = 2 * omega_xy**2
    
    # |S|² = S_xx² + S_yy² + 2*S_xy² (for 2D symmetric)
    S_squared = S_xx**2 + S_yy**2 + 2 * S_xy**2
    
    # Q-criterion
    Q = 0.5 * (Omega_squared - S_squared)
    
    return Q


def compute_q_criterion_from_grid(grid_results: dict) -> np.ndarray:
    """
    Convenience function to compute Q from grid_results dictionary.
    
    Args:
        grid_results: Dictionary with 'X', 'Y', 'Vx', 'Vy' keys
        
    Returns:
        2D array of Q-criterion values
    """
    X = grid_results['X']
    Y = grid_results['Y']
    Vx = grid_results['Vx']
    Vy = grid_results['Vy']
    
    # Compute grid spacing
    dy = Y[1, 0] - Y[0, 0] if Y.shape[0] > 1 else 1.0
    dx = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 1.0
    
    return compute_q_criterion(Vx, Vy, dx, dy)


def find_vortex_centers(
    Q: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    threshold_percentile: float = 90,
    min_cluster_size: int = 5
) -> list:
    """
    Identify vortex center locations from Q-criterion field.
    
    Args:
        Q: 2D array of Q-criterion values
        X: 2D meshgrid of X coordinates
        Y: 2D meshgrid of Y coordinates
        threshold_percentile: Percentile for Q threshold (higher = stricter)
        min_cluster_size: Minimum number of connected cells for valid vortex
        
    Returns:
        List of dict with 'x', 'y', 'Q_max', 'area' for each vortex center
    """
    # Find regions where Q > threshold (vortex regions)
    Q_clean = np.nan_to_num(Q, nan=0.0)
    threshold = np.percentile(Q_clean[Q_clean > 0], threshold_percentile) if np.any(Q_clean > 0) else 0
    
    vortex_mask = Q_clean > threshold
    
    if not np.any(vortex_mask):
        return []
    
    # Simple approach: find local maxima
    from scipy import ndimage
    
    # Label connected regions
    labeled, n_features = ndimage.label(vortex_mask)
    
    vortex_centers = []
    for i in range(1, n_features + 1):
        region_mask = labeled == i
        region_size = np.sum(region_mask)
        
        if region_size < min_cluster_size:
            continue
        
        # Find maximum Q in this region
        region_Q = np.where(region_mask, Q_clean, -np.inf)
        max_idx = np.unravel_index(np.argmax(region_Q), Q.shape)
        
        vortex_centers.append({
            'x': X[max_idx],
            'y': Y[max_idx],
            'Q_max': Q[max_idx],
            'area': region_size,
            'i': max_idx[0],
            'j': max_idx[1]
        })
    
    # Sort by Q_max (strongest first)
    vortex_centers.sort(key=lambda v: v['Q_max'], reverse=True)
    
    return vortex_centers


def compute_shear_layer_boundary(
    Q: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    threshold: float = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identify shear layer boundary (Q ≈ 0 contour, transition zone).
    
    Args:
        Q: 2D Q-criterion array
        X: X meshgrid
        Y: Y meshgrid
        threshold: Q value for boundary (default: 0 = transition)
        
    Returns:
        Tuple of (x_coords, y_coords) along the boundary
    """
    import matplotlib.pyplot as plt
    
    # Use contour to find the Q=threshold line
    fig, ax = plt.subplots()
    contour = ax.contour(X, Y, Q, levels=[threshold])
    plt.close(fig)
    
    if len(contour.allsegs[0]) == 0:
        return np.array([]), np.array([])
    
    # Extract contour coordinates
    all_x = []
    all_y = []
    for seg in contour.allsegs[0]:
        if len(seg) > 0:
            all_x.extend(seg[:, 0])
            all_y.extend(seg[:, 1])
    
    return np.array(all_x), np.array(all_y)


def compute_anisotropy_metrics(grid_results: dict) -> Dict[str, Any]:
    """
    Compute turbulence anisotropy metrics from Reynolds stress tensor.
    
    Args:
        grid_results: Dictionary with 'Vx_std', 'Vy_std', 'Rxy' keys
        
    Returns:
        dict with:
            - 'anisotropy': Pointwise anisotropy field
            - 'mean_anisotropy': Spatial average
            - 'isotropic_valid': True if |mean| < 0.2 (isotropic assumption OK)
    """
    Rxx = grid_results['Vx_std']**2  # σ_Vx²
    Ryy = grid_results['Vy_std']**2  # σ_Vy²
    Rxy = grid_results.get('Rxy', np.zeros_like(Rxx))
    
    # Anisotropy = (Rxx - Ryy) / (Rxx + Ryy)
    anisotropy = (Rxx - Ryy) / (Rxx + Ryy + 1e-12)
    
    # Spatial average (weighted by TKE)
    tke = 0.5 * (Rxx + Ryy)
    mean_anisotropy = np.nansum(anisotropy * tke) / np.nansum(tke)
    
    # Is isotropic assumption valid?
    isotropic_valid = np.abs(mean_anisotropy) < 0.2
    
    # Shear stress ratio: |Rxy| / TKE
    shear_ratio = np.abs(Rxy) / (tke + 1e-12)
    mean_shear_ratio = np.nanmean(shear_ratio)
    
    return {
        'anisotropy': anisotropy,
        'mean_anisotropy': mean_anisotropy,
        'isotropic_valid': isotropic_valid,
        'shear_ratio': shear_ratio,
        'mean_shear_ratio': mean_shear_ratio
    }
