"""
PIV Analyzer V3 - Delta Maps
============================
Comparison visualization between two PIV analysis results.

Generates Delta Maps showing the difference in velocity fields
between two configurations (e.g., WITH coating vs WITHOUT coating).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional

# Optional scipy for interpolation
try:
    from scipy.interpolate import RegularGridInterpolator
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def compute_delta_fields(
    grid_results_a: Dict[str, np.ndarray],
    grid_results_b: Dict[str, np.ndarray],
    interpolate: bool = True
) -> Dict[str, np.ndarray]:
    """
    Compute delta fields between two PIV analysis results.
    
    Delta = A - B (e.g., WITH coating - WITHOUT coating)
    
    Args:
        grid_results_a: Grid results from first analysis (A).
        grid_results_b: Grid results from second analysis (B).
        interpolate: If True, interpolate B onto A's grid if they differ.
        
    Returns:
        dict with keys:
            - 'X', 'Y': Grid coordinates (from A)
            - 'Delta_Vx', 'Delta_Vy': Velocity component differences
            - 'Delta_Speed': Speed magnitude difference
            - 'Delta_TKE': TKE difference
    
    Raises:
        RuntimeError: If grids don't match and interpolate=False.
        ImportError: If scipy is required but not available.
    """
    X1, Y1 = grid_results_a['X'], grid_results_a['Y']
    X2, Y2 = grid_results_b['X'], grid_results_b['Y']
    
    Vx1, Vy1 = grid_results_a['Vx'], grid_results_a['Vy']
    Vx2, Vy2 = grid_results_b['Vx'], grid_results_b['Vy']
    
    TKE1 = grid_results_a.get('TKE', np.zeros_like(Vx1))
    TKE2 = grid_results_b.get('TKE', np.zeros_like(Vx2))
    
    # Check grid alignment
    grids_match = (
        X1.shape == X2.shape and 
        np.allclose(X1, X2, rtol=1e-5) and 
        np.allclose(Y1, Y2, rtol=1e-5)
    )
    
    if grids_match:
        # Direct subtraction
        Delta_Vx = Vx1 - Vx2
        Delta_Vy = Vy1 - Vy2
        Delta_TKE = TKE1 - TKE2
        X_out, Y_out = X1, Y1
        Vx2_final = Vx2
        Vy2_final = Vy2
        
    elif interpolate:
        if not SCIPY_AVAILABLE:
            raise ImportError(
                "scipy is required for grid interpolation. "
                "Install with: pip install scipy"
            )
        
        # Interpolate B's grid onto A's grid
        x1_1d = X1[0, :]
        y1_1d = Y1[:, 0]
        x2_1d = X2[0, :]
        y2_1d = Y2[:, 0]
        
        # Create interpolators for B's fields
        interp_Vx2 = RegularGridInterpolator(
            (y2_1d, x2_1d), Vx2, 
            bounds_error=False, fill_value=np.nan
        )
        interp_Vy2 = RegularGridInterpolator(
            (y2_1d, x2_1d), Vy2,
            bounds_error=False, fill_value=np.nan
        )
        interp_TKE2 = RegularGridInterpolator(
            (y2_1d, x2_1d), TKE2,
            bounds_error=False, fill_value=np.nan
        )
        
        # Interpolate onto A's grid
        points = np.stack([Y1.ravel(), X1.ravel()], axis=-1)
        Vx2_interp = interp_Vx2(points).reshape(X1.shape)
        Vy2_interp = interp_Vy2(points).reshape(X1.shape)
        TKE2_interp = interp_TKE2(points).reshape(X1.shape)
        
        Delta_Vx = Vx1 - Vx2_interp
        Delta_Vy = Vy1 - Vy2_interp
        Delta_TKE = TKE1 - TKE2_interp
        X_out, Y_out = X1, Y1
        Vx2_final = Vx2_interp
        Vy2_final = Vy2_interp
        
        print("  Note: Grids differ, interpolation applied.")
    else:
        raise RuntimeError("Grids do not match and interpolate=False.")
    
    # Compute Delta Speed
    Speed1 = np.sqrt(Vx1**2 + Vy1**2)
    Speed2 = np.sqrt(Vx2_final**2 + Vy2_final**2)
    Delta_Speed = Speed1 - Speed2
    
    return {
        'X': X_out,
        'Y': Y_out,
        'Delta_Vx': Delta_Vx,
        'Delta_Vy': Delta_Vy,
        'Delta_Speed': Delta_Speed,
        'Delta_TKE': Delta_TKE
    }


def plot_delta_map(
    delta_results: Dict[str, np.ndarray],
    save_path: str = "delta_map.png",
    title: str = "Delta Velocity Map (A - B)"
) -> None:
    """
    Visualize delta fields from compute_delta_fields().
    
    Creates a 1x2 plot with:
    - Left: Delta Vx (streamwise velocity difference)
    - Right: Delta Speed (magnitude difference)
    
    Args:
        delta_results: Results from compute_delta_fields().
        save_path: Output file path.
        title: Main title for the plot.
    """
    X = delta_results['X']
    Y = delta_results['Y']
    Delta_Vx = delta_results['Delta_Vx']
    Delta_Speed = delta_results['Delta_Speed']
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Delta Vx
    ax1 = axes[0]
    lim = np.nanpercentile(np.abs(Delta_Vx), 98)
    im1 = ax1.pcolormesh(X, Y, Delta_Vx, cmap='RdBu_r', 
                          vmin=-lim, vmax=lim, shading='auto')
    plt.colorbar(im1, ax=ax1, label='ΔVx [px/fr]')
    ax1.set_title("Delta Vx (Acceleration > 0, Deceleration < 0)")
    ax1.set_xlabel("X [px]")
    ax1.set_ylabel("Y [px]")
    ax1.set_aspect('equal')
    
    # Delta Speed
    ax2 = axes[1]
    lim2 = np.nanpercentile(np.abs(Delta_Speed), 98)
    im2 = ax2.pcolormesh(X, Y, Delta_Speed, cmap='PiYG', 
                          vmin=-lim2, vmax=lim2, shading='auto')
    plt.colorbar(im2, ax=ax2, label='ΔSpeed [px/fr]')
    ax2.set_title("Delta Speed Magnitude")
    ax2.set_xlabel("X [px]")
    ax2.set_ylabel("Y [px]")
    ax2.set_aspect('equal')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Delta map saved to {os.path.abspath(save_path)}")
    plt.close()


def plot_full_delta_comparison(
    delta_results: Dict[str, np.ndarray],
    save_path: str = "delta_comparison.png",
    title: str = "Full Delta Comparison (A - B)"
) -> None:
    """
    Generate comprehensive 2x2 delta comparison plot.
    
    Layout:
        Top-Left:     Delta Vx
        Top-Right:    Delta Vy
        Bottom-Left:  Delta Speed
        Bottom-Right: Delta TKE
    
    Args:
        delta_results: Results from compute_delta_fields().
        save_path: Output file path.
        title: Main title for the plot.
    """
    X = delta_results['X']
    Y = delta_results['Y']
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    fields = [
        ('Delta_Vx', 'ΔVx [px/fr]', 'RdBu_r'),
        ('Delta_Vy', 'ΔVy [px/fr]', 'RdBu_r'),
        ('Delta_Speed', 'ΔSpeed [px/fr]', 'PiYG'),
        ('Delta_TKE', 'ΔTKE [px²/fr²]', 'RdBu_r')
    ]
    
    for ax, (field_name, label, cmap) in zip(axes.flat, fields):
        data = delta_results[field_name]
        lim = np.nanpercentile(np.abs(data), 98)
        
        im = ax.pcolormesh(X, Y, data, cmap=cmap, 
                           vmin=-lim, vmax=lim, shading='auto')
        plt.colorbar(im, ax=ax, label=label)
        ax.set_title(field_name.replace('_', ' '))
        ax.set_xlabel("X [px]")
        ax.set_ylabel("Y [px]")
        ax.set_aspect('equal')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Full delta comparison saved to {os.path.abspath(save_path)}")
    plt.close()
