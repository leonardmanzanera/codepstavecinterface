"""
PIV Analyzer V3 - Dashboard Visualization
=========================================
Main dashboard generation for PIV analysis results.

Creates a publication-quality 2x2 dashboard with:
- Convergence of mean velocity
- Sliding window error
- TKE spatial map
- Vorticity field
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, Any, Optional

# Optional seaborn styling
try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False


def plot_main_dashboard(
    stats: Dict[str, Any],
    convergence_results: Dict[str, Any],
    grid_results: Dict[str, np.ndarray],
    save_path: str = "piv_dashboard.png",
    title_suffix: str = "",
    convergence_threshold: float = 0.5,
    window_size: int = 20
) -> None:
    """
    Generate publication-quality 2x2 dashboard.
    
    Layout:
        Top-Left:     Convergence of Mean Velocity
        Top-Right:    Sliding Window Error
        Bottom-Left:  TKE Map
        Bottom-Right: Vorticity Field
    
    Args:
        stats: Global statistics dict with 'mean_vx', etc.
        convergence_results: Convergence analysis results.
        grid_results: Grid-based spatial results.
        save_path: Output file path for the dashboard.
        title_suffix: Optional suffix for the main title.
        convergence_threshold: Threshold line for error plot.
        window_size: Window size used for rolling error.
    """
    if SNS_AVAILABLE:
        sns.set_context("paper", font_scale=1.2)
        sns.set_style("ticks")
    
    fig = plt.figure(figsize=(20, 12))
    
    n = convergence_results['n_images']
    idx = convergence_results.get('converged_at')
    
    # 1. Convergence of Mean Velocity (Top-Left)
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(n, convergence_results['mean_vx'], '-b', lw=2, label='Mean Vx')
    ax1.axhline(stats['mean_vx'], color='gray', ls=':', label='Final Value')
    if idx:
        ax1.axvline(idx, color='g', ls='--', lw=2, label=f'Converged (n={idx})')
    ax1.set_title("Convergence of Mean Velocity")
    ax1.set_xlabel("Number of Images")
    ax1.set_ylabel("Vx [px/fr]")
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 2. Sliding Window Error (Top-Right)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.semilogy(n, convergence_results['rolling_error'], '-r', lw=2, 
                  label=f'Max Error ({window_size} frames)')
    ax2.axhline(convergence_threshold, color='k', ls='--', 
                label=f'Threshold {convergence_threshold}%')
    if idx:
        ax2.axvline(idx, color='g', ls='--')
    ax2.set_title("Stability (Sliding Window Error)")
    ax2.set_xlabel("Number of Images")
    ax2.set_ylabel("Relative Error [%]")
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # 3. TKE Map (Bottom-Left)
    ax3 = fig.add_subplot(2, 2, 3)
    if 'TKE' in grid_results:
        tke_map = grid_results['TKE']
        X, Y = grid_results['X'], grid_results['Y']
        im3 = ax3.contourf(X, Y, tke_map, levels=20, cmap='inferno')
        plt.colorbar(im3, ax=ax3, label='TKE [px²/fr²]')
    ax3.set_title("Turbulent Kinetic Energy (TKE) Map")
    ax3.set_xlabel("X [px]")
    ax3.set_ylabel("Y [px]")
    ax3.set_aspect('equal')
    
    # 4. Vorticity Map (Bottom-Right)
    ax4 = fig.add_subplot(2, 2, 4)
    if 'Vorticity' in grid_results:
        vort = grid_results['Vorticity']
        X, Y = grid_results['X'], grid_results['Y']
        lim = np.nanpercentile(np.abs(vort), 98)
        im4 = ax4.pcolormesh(X, Y, vort, cmap='RdBu_r', 
                             vmin=-lim, vmax=lim, shading='auto')
        plt.colorbar(im4, ax=ax4, label='Vorticity [1/fr]')
    ax4.set_title("Vorticity Field (Structure Detection)")
    ax4.set_xlabel("X [px]")
    ax4.set_ylabel("Y [px]")
    ax4.set_aspect('equal')
    
    # Main title
    date_str = datetime.now().strftime('%Y-%m-%d')
    main_title = f"PIV Analysis V3 Dashboard - {date_str}"
    if title_suffix:
        main_title += f" - {title_suffix}"
    plt.suptitle(main_title, fontsize=16)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Dashboard saved to {os.path.abspath(save_path)}")
    plt.close()


def plot_advanced_diagnostics(
    grid_results: Dict[str, np.ndarray],
    vx_samples: Optional[np.ndarray] = None,
    save_path: str = "piv_diagnostics.png"
) -> None:
    """
    Generate advanced 2x2 diagnostics dashboard.
    
    Layout:
        Top-Left:     Vorticity Map
        Top-Right:    Backflow Probability Map
        Bottom-Left:  Streamlines
        Bottom-Right: Vx Histogram at Most Unstable Point
    
    Args:
        grid_results: Grid-based spatial results.
        vx_samples: Optional array of Vx samples at most unstable point.
        save_path: Output file path.
    """
    X = grid_results['X']
    Y = grid_results['Y']
    Vx = grid_results['Vx']
    Vy = grid_results['Vy']
    
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Vorticity Map (Top-Left)
    ax1 = fig.add_subplot(2, 2, 1)
    vort = grid_results.get('Vorticity', np.zeros_like(Vx))
    lim = np.nanpercentile(np.abs(vort), 98)
    im1 = ax1.pcolormesh(X, Y, vort, cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
    plt.colorbar(im1, ax=ax1, label='ωz [1/fr]')
    ax1.set_title("Vorticity Field (ωz = ∂Vy/∂x - ∂Vx/∂y)")
    ax1.set_xlabel("X [px]")
    ax1.set_ylabel("Y [px]")
    ax1.set_aspect('equal')
    
    # 2. Backflow Probability Map (Top-Right)
    ax2 = fig.add_subplot(2, 2, 2)
    bf = grid_results.get('backflow_prob', np.zeros_like(Vx))
    im2 = ax2.pcolormesh(X, Y, bf * 100, cmap='Reds', vmin=0, vmax=100, shading='auto')
    plt.colorbar(im2, ax=ax2, label='Backflow Probability [%]')
    ax2.set_title("Backflow Probability Map (P(Vx < 0))")
    ax2.set_xlabel("X [px]")
    ax2.set_ylabel("Y [px]")
    ax2.set_aspect('equal')
    
    # 3. Streamlines (Bottom-Left)
    ax3 = fig.add_subplot(2, 2, 3)
    speed = np.sqrt(Vx**2 + Vy**2)
    Vx_clean = np.nan_to_num(Vx, nan=0.0)
    Vy_clean = np.nan_to_num(Vy, nan=0.0)
    strm = ax3.streamplot(X, Y, Vx_clean, Vy_clean, color=speed, 
                          cmap='viridis', linewidth=1.5, density=1.5)
    plt.colorbar(strm.lines, ax=ax3, label='Speed [px/fr]')
    ax3.set_title("Flow Streamlines & Topology")
    ax3.set_xlabel("X [px]")
    ax3.set_ylabel("Y [px]")
    ax3.set_aspect('equal')
    
    # 4. Vx Histogram at Most Unstable Point (Bottom-Right)
    ax4 = fig.add_subplot(2, 2, 4)
    if vx_samples is not None and len(vx_samples) > 0:
        ax4.hist(vx_samples, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax4.axvline(0, color='red', ls='--', lw=2, label='Vx = 0 (Backflow threshold)')
        ax4.set_title("Vx Distribution at Most Unstable Point")
        ax4.set_xlabel("Vx [px/fr]")
        ax4.set_ylabel("Count")
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, "No Vx samples available", ha='center', va='center', 
                 transform=ax4.transAxes, fontsize=14)
        ax4.set_title("Vx Distribution (Not Available)")
    
    plt.suptitle("Advanced PIV Diagnostics V3", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Diagnostics saved to {os.path.abspath(save_path)}")
    plt.close()
