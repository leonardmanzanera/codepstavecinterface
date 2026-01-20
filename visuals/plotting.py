"""
PIV Analyzer V3 - Physics Plots
===============================
Extended physical visualization plots for PIV analysis.

Includes:
- Streamlines colored by speed
- Velocity vector field (quiver)
- Velocity profiles at different X stations
- Backflow probability map
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional


def plot_streamlines(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "streamlines.png",
    density: float = 1.5,
    linewidth: float = 1.5
) -> None:
    """
    Generate streamlines plot colored by flow speed.
    
    Args:
        grid_results: Grid-based spatial results with 'X', 'Y', 'Vx', 'Vy'.
        save_path: Output file path.
        density: Streamline density parameter.
        linewidth: Line width for streamlines.
    """
    X, Y = grid_results['X'], grid_results['Y']
    Vx, Vy = grid_results['Vx'], grid_results['Vy']
    
    fig, ax = plt.subplots(figsize=(16, 8))
    speed = np.sqrt(Vx**2 + Vy**2)
    
    # Mask NaNs for streamplot
    Vx_clean = np.nan_to_num(Vx, nan=0.0)
    Vy_clean = np.nan_to_num(Vy, nan=0.0)
    
    strm = ax.streamplot(X, Y, Vx_clean, Vy_clean, color=speed, cmap='viridis',
                         linewidth=linewidth, density=density, arrowsize=1.5)
    fig.colorbar(strm.lines, ax=ax, label='Speed [px/fr]')
    
    ax.set_title("Flow Streamlines & Topology")
    ax.set_xlabel("X [px]")
    ax.set_ylabel("Y [px]")
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_velocity_vectors(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "vectors.png",
    skip: int = 4,
    scale: float = 50
) -> None:
    """
    Generate velocity vector field plot (quiver).
    
    Args:
        grid_results: Grid-based spatial results.
        save_path: Output file path.
        skip: Sample every N-th vector for clarity.
        scale: Quiver scale parameter.
    """
    X, Y = grid_results['X'], grid_results['Y']
    Vx, Vy = grid_results['Vx'], grid_results['Vy']
    
    fig, ax = plt.subplots(figsize=(16, 8))
    speed = np.sqrt(Vx**2 + Vy**2)
    
    Vx_clean = np.nan_to_num(Vx, nan=0.0)
    Vy_clean = np.nan_to_num(Vy, nan=0.0)
    
    # Subsample for clarity
    s = (slice(None, None, skip), slice(None, None, skip))
    
    Q = ax.quiver(X[s], Y[s], Vx_clean[s], Vy_clean[s], speed[s],
                  cmap='plasma', scale=scale)
    fig.colorbar(Q, ax=ax, label='Speed [px/fr]')
    
    ax.set_title("Velocity Vector Field")
    ax.set_xlabel("X [px]")
    ax.set_ylabel("Y [px]")
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_velocity_profiles(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "profiles.png",
    n_profiles: int = 5,
    margin_ratio: float = 0.1
) -> None:
    """
    Generate velocity profiles (Vx vs Y) at different X stations.
    
    Args:
        grid_results: Grid-based spatial results.
        save_path: Output file path.
        n_profiles: Number of X stations to plot.
        margin_ratio: Margin from edges as fraction of X range.
    """
    X, Y = grid_results['X'], grid_results['Y']
    Vx = grid_results['Vx']
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    x_min, x_max = X.min(), X.max()
    x_range = x_max - x_min
    
    # Define X locations for profiles
    cuts = np.linspace(
        x_min + margin_ratio * x_range, 
        x_max - margin_ratio * x_range, 
        n_profiles
    )
    colors = plt.cm.jet(np.linspace(0, 1, len(cuts)))
    
    for i, x_loc in enumerate(cuts):
        col_idx = (np.abs(X[0, :] - x_loc)).argmin()
        u_profile = Vx[:, col_idx]
        y_profile = Y[:, col_idx]
        
        # Shift profiles for visibility
        shift = i * 2.0
        ax.plot(u_profile + shift, y_profile, lw=2, color=colors[i], 
                label=f'X ~ {int(x_loc)}')
        ax.axvline(shift, color=colors[i], linestyle=':', alpha=0.5)
    
    ax.set_title("Velocity Profiles (Vx vs Y) at Different Streamwise Locations")
    ax.set_xlabel("Vx [px/fr] (Shifted)")
    ax.set_ylabel("Y [px]")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_backflow_map(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "backflow.png"
) -> None:
    """
    Generate backflow probability map.
    
    Args:
        grid_results: Grid-based spatial results with 'backflow_prob'.
        save_path: Output file path.
    """
    if 'backflow_prob' not in grid_results:
        print("Warning: backflow_prob not in grid_results, skipping backflow map.")
        return
    
    X, Y = grid_results['X'], grid_results['Y']
    bf = grid_results['backflow_prob']
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    im = ax.pcolormesh(X, Y, bf * 100, cmap='Reds', shading='auto', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label='Backflow Probability [%]')
    
    ax.set_title("Backflow Probability Map (Vx < 0)")
    ax.set_xlabel("X [px]")
    ax.set_ylabel("Y [px]")
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_all_physics(
    grid_results: Dict[str, np.ndarray],
    output_prefix: str = "physics"
) -> List[str]:
    """
    Generate all extended physics plots with a common prefix.
    
    Args:
        grid_results: Grid-based spatial results.
        output_prefix: Prefix for output files.
        
    Returns:
        List of generated file paths.
    """
    output_dir = os.path.dirname(output_prefix)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    paths = []
    
    # Streamlines
    path = f"{output_prefix}_streamlines.png"
    plot_streamlines(grid_results, save_path=path)
    paths.append(path)
    
    # Vectors
    path = f"{output_prefix}_vectors.png"
    plot_velocity_vectors(grid_results, save_path=path)
    paths.append(path)
    
    # Profiles
    path = f"{output_prefix}_profiles.png"
    plot_velocity_profiles(grid_results, save_path=path)
    paths.append(path)
    
    # Backflow
    path = f"{output_prefix}_backflow.png"
    plot_backflow_map(grid_results, save_path=path)
    paths.append(path)
    
    return paths
