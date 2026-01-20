"""
VortexLab V4.1 - Presentation-Ready Plotting
=============================================
Enhanced visualization functions for expert presentations.

Features:
- Professional cmocean colormaps
- Blade silhouette overlay
- Shadow fill for velocity profiles
- Contour-based backflow map
- Info cartouches
- 300 DPI output
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

# Import style configuration
from .style import apply_vortexlab_style, get_colormap, get_status_color, STATUS_COLORS

# Try cmocean import
try:
    import cmocean
    CMOCEAN_AVAILABLE = True
except ImportError:
    CMOCEAN_AVAILABLE = False


def draw_blade_silhouette(
    ax: plt.Axes,
    grid_results: Dict,
    color: str = 'black',
    alpha: float = 1.0
) -> None:
    """
    Draw blade silhouette based on masked regions in data.
    
    Uses the 'count' field to identify where data is missing (blade location).
    
    Args:
        ax: Matplotlib axes
        grid_results: Grid results with 'X', 'Y', 'count'
        color: Silhouette color
        alpha: Opacity
    """
    X = grid_results['X']
    Y = grid_results['Y']
    count = grid_results.get('count', None)
    
    if count is None:
        return
    
    # Find where count is zero (masked/blade region)
    blade_mask = count == 0
    
    if np.any(blade_mask):
        # Draw contour around masked region
        ax.contour(X, Y, blade_mask.astype(float), levels=[0.5], 
                   colors=[color], linewidths=2, linestyles='solid')
        ax.contourf(X, Y, blade_mask.astype(float), levels=[0.5, 1.5],
                    colors=[color], alpha=alpha)


def add_info_cartouche(
    ax: plt.Axes,
    config_name: str,
    position_mm: int = None,
    diagnostic: str = None,
    metrics: Dict = None
) -> None:
    """
    Add info cartouche at bottom-right of figure.
    
    Args:
        ax: Matplotlib axes
        config_name: Configuration name (e.g., "A-6")
        position_mm: Position in mm
        diagnostic: Short diagnostic text
        metrics: Optional dict with metrics to display
    """
    # Build text lines
    lines = []
    
    # Config line
    config_line = f"Config: {config_name}"
    if position_mm is not None:
        config_line += f" | Pos: {position_mm:+d}mm"
    lines.append(config_line)
    
    # Metrics line
    if metrics:
        if 'shape_factor' in metrics:
            H = metrics['shape_factor']
            status = "Attaché" if H < 2.0 else "Transition" if H < 2.5 else "Décollé" if H < 4 else "Décroché"
            lines.append(f"H={H:.2f} ({status})")
        if 'mdr' in metrics:
            lines.append(f"MDR: {metrics['mdr']:+.1f}%")
    
    # Diagnostic line
    if diagnostic:
        lines.append(diagnostic)
    
    # Add timestamp
    lines.append(datetime.now().strftime("%d/%m/%Y"))
    
    text = '\n'.join(lines)
    
    # Create text box
    props = dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e', alpha=0.85, edgecolor='#4a4a6a')
    ax.text(0.98, 0.02, text, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=props, color='white', family='monospace')


def plot_streamlines_pro(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "streamlines_pro.png",
    config_name: str = "",
    density: float = 1.8,
    show_stagnation: bool = True
) -> None:
    """
    Professional streamlines with variable linewidth and stagnation points.
    
    Args:
        grid_results: Grid-based spatial results
        save_path: Output file path
        config_name: Configuration name for cartouche
        density: Streamline density
        show_stagnation: Mark stagnation/saddle points
    """
    apply_vortexlab_style()
    
    X, Y = grid_results['X'], grid_results['Y']
    Vx, Vy = grid_results['Vx'], grid_results['Vy']
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Calculate speed
    speed = np.sqrt(Vx**2 + Vy**2)
    
    # Mask NaNs
    Vx_clean = np.nan_to_num(Vx, nan=0.0)
    Vy_clean = np.nan_to_num(Vy, nan=0.0)
    speed_clean = np.nan_to_num(speed, nan=0.0)
    
    # Linewidth proportional to speed
    lw = 0.5 + 2.5 * speed_clean / (np.nanmax(speed) + 1e-6)
    
    # Get cmocean colormap
    cmap = get_colormap('sequential')
    
    # Streamplot
    strm = ax.streamplot(X, Y, Vx_clean, Vy_clean, color=speed_clean, cmap=cmap,
                         density=density, arrowsize=1.2, linewidth=1.5)
    
    cbar = fig.colorbar(strm.lines, ax=ax, pad=0.02, shrink=0.9)
    cbar.set_label('Vitesse [px/fr]', fontsize=11)
    
    # Find stagnation points (low speed, near-zero velocity)
    if show_stagnation:
        speed_threshold = np.nanpercentile(speed, 5)
        stag_mask = speed < speed_threshold
        
        # Find local minima
        from scipy import ndimage
        local_min = ndimage.minimum_filter(speed_clean, size=10) == speed_clean
        stag_points = stag_mask & local_min
        
        if np.any(stag_points):
            stag_y, stag_x = np.where(stag_points)
            ax.scatter(X[stag_y, stag_x], Y[stag_y, stag_x], 
                       s=80, c='white', marker='o', edgecolor='black', 
                       linewidth=1.5, zorder=10, label='Points de stagnation')
    
    # Blade silhouette
    draw_blade_silhouette(ax, grid_results)
    
    # Title and labels
    title = "Lignes de Courant & Topologie"
    if config_name:
        title += f" - {config_name}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("X [px]", fontsize=11)
    ax.set_ylabel("Y [px]", fontsize=11)
    ax.set_aspect('equal')
    
    # Info cartouche
    add_info_cartouche(ax, config_name)
    
    if show_stagnation and np.any(stag_points):
        ax.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Streamlines Pro: {save_path}")


def plot_profiles_pro(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "profiles_pro.png",
    config_name: str = "",
    n_profiles: int = 5,
    shape_factor: float = None,
    u_freestream: float = None
) -> None:
    """
    Professional velocity profiles with shadow fill for wake deficit.
    
    Args:
        grid_results: Grid-based spatial results
        save_path: Output file path
        config_name: Configuration name
        n_profiles: Number of profiles
        shape_factor: H value for badge
        u_freestream: Freestream velocity for reference line
    """
    apply_vortexlab_style()
    
    X, Y = grid_results['X'], grid_results['Y']
    Vx = grid_results['Vx']
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    x_1d = X[0, :]
    y_1d = Y[:, 0]
    x_min, x_max = np.nanmin(x_1d), np.nanmax(x_1d)
    
    # Estimate freestream if not provided
    if u_freestream is None:
        u_freestream = np.nanpercentile(Vx, 95)
    
    # X positions for profiles
    margin = 0.1 * (x_max - x_min)
    x_positions = np.linspace(x_min + margin, x_max - margin, n_profiles)
    
    # Professional color palette
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    
    for i, x_target in enumerate(x_positions):
        col_idx = np.argmin(np.abs(x_1d - x_target))
        vx_profile = Vx[:, col_idx]
        x_actual = x_1d[col_idx]
        
        color = colors[i % len(colors)]
        
        # Plot profile
        ax.plot(vx_profile, y_1d, lw=2.5, color=color, 
                label=f'X = {int(x_actual)} px', zorder=5)
        
        # Shadow fill for deficit (where Vx < u_freestream)
        ax.fill_betweenx(y_1d, vx_profile, u_freestream,
                         where=vx_profile < u_freestream,
                         alpha=0.2, color=color, zorder=2)
    
    # Freestream reference line
    ax.axvline(u_freestream, color='gray', linestyle='--', linewidth=2, 
               label=f'U∞ = {u_freestream:.1f} px/fr', zorder=3)
    ax.axvline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Shape factor badge
    if shape_factor is not None:
        badge_color = get_status_color(shape_factor=shape_factor)
        if shape_factor < 2.0:
            status = "ATTACHÉ"
        elif shape_factor < 2.5:
            status = "TRANSITION"
        elif shape_factor < 4.0:
            status = "DÉCOLLÉ"
        else:
            status = "DÉCROCHÉ"
        
        badge_text = f"H = {shape_factor:.2f}\n{status}"
        props = dict(boxstyle='round,pad=0.5', facecolor=badge_color, alpha=0.9)
        ax.text(0.02, 0.98, badge_text, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', fontweight='bold',
                bbox=props, color='white')
    
    # Title
    title = "Profils de Vitesse (Déficit de Sillage)"
    if config_name:
        title += f" - {config_name}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Vx [px/fr]", fontsize=11)
    ax.set_ylabel("Y [px]", fontsize=11)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3, linestyle=':')
    
    # Info cartouche
    metrics = {'shape_factor': shape_factor} if shape_factor else {}
    add_info_cartouche(ax, config_name, metrics=metrics)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"✓ Profiles Pro: {save_path}")


def plot_backflow_pro(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "backflow_pro.png",
    config_name: str = "",
    levels: List[float] = [20, 50, 80, 100]
) -> None:
    """
    Professional backflow map with discrete contour levels.
    
    Args:
        grid_results: Grid-based spatial results
        save_path: Output file path
        config_name: Configuration name
        levels: Probability levels in percent
    """
    apply_vortexlab_style()
    
    X, Y = grid_results['X'], grid_results['Y']
    bf = grid_results.get('backflow_prob', None)
    
    if bf is None:
        print("Warning: No backflow data available")
        return
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Convert to percent
    bf_pct = bf * 100
    
    # Get colormap
    cmap = get_colormap('probability')
    
    # Discrete contour fill
    cf = ax.contourf(X, Y, bf_pct, levels=levels, cmap=cmap, extend='both')
    
    # Add contour lines for clarity
    cs = ax.contour(X, Y, bf_pct, levels=levels, colors='black', 
                    linewidths=0.8, linestyles='solid')
    ax.clabel(cs, inline=True, fontsize=9, fmt='%d%%')
    
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=0.9)
    cbar.set_label('Probabilité de Reflux [%]', fontsize=11)
    
    # Blade silhouette
    draw_blade_silhouette(ax, grid_results)
    
    # Title
    title = "Carte de Reflux (Zones de Recirculation)"
    if config_name:
        title += f" - {config_name}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("X [px]", fontsize=11)
    ax.set_ylabel("Y [px]", fontsize=11)
    ax.set_aspect('equal')
    
    # Info cartouche
    bf_fraction = np.nanmean(bf > 0.5) * 100
    add_info_cartouche(ax, config_name, diagnostic=f"Backflow >50%: {bf_fraction:.1f}%")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"✓ Backflow Pro: {save_path}")


def plot_delta_map_pro(
    delta_results: Dict[str, np.ndarray],
    save_path: str = "delta_pro.png",
    config_a: str = "A",
    config_b: str = "S",
    gain_threshold: float = 10.0
) -> None:
    """
    Professional delta map with gain zones highlighted.
    
    Args:
        delta_results: Delta fields from compare_with()
        save_path: Output file path
        config_a, config_b: Configuration names for title
        gain_threshold: Threshold (%) for gain zone contour
    """
    apply_vortexlab_style()
    
    X = delta_results['X']
    Y = delta_results['Y']
    Delta_Vx = delta_results.get('Delta_Vx', None)
    Delta_Speed = delta_results.get('Delta_Speed', None)
    
    if Delta_Vx is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Colormap
    cmap = get_colormap('diverging')
    
    # Delta Vx
    ax1 = axes[0]
    lim = np.nanpercentile(np.abs(Delta_Vx), 98)
    im1 = ax1.pcolormesh(X, Y, Delta_Vx, cmap=cmap, vmin=-lim, vmax=lim, shading='auto')
    cbar1 = fig.colorbar(im1, ax=ax1, pad=0.02)
    cbar1.set_label('ΔVx [px/fr]', fontsize=10)
    
    # Gain zones contour (where Delta_Vx > threshold)
    if gain_threshold:
        relative_gain = (Delta_Vx / (np.abs(Delta_Vx.mean()) + 1e-6)) * 100
        ax1.contour(X, Y, Delta_Vx, levels=[lim*0.3], colors=['lime'], linewidths=2, linestyles='solid')
        ax1.contour(X, Y, Delta_Vx, levels=[-lim*0.3], colors=['red'], linewidths=2, linestyles='solid')
    
    ax1.set_title("ΔVx : Accélération (+) / Ralentissement (-)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("X [px]")
    ax1.set_ylabel("Y [px]")
    ax1.set_aspect('equal')
    
    # Delta Speed
    ax2 = axes[1]
    if Delta_Speed is not None:
        lim2 = np.nanpercentile(np.abs(Delta_Speed), 98)
        im2 = ax2.pcolormesh(X, Y, Delta_Speed, cmap='PiYG', vmin=-lim2, vmax=lim2, shading='auto')
        cbar2 = fig.colorbar(im2, ax=ax2, pad=0.02)
        cbar2.set_label('ΔSpeed [px/fr]', fontsize=10)
    
    ax2.set_title("ΔVitesse : Gains (+) / Pertes (-)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("X [px]")
    ax2.set_aspect('equal')
    
    # Main title
    fig.suptitle(f"Zone de Gain Énergétique : {config_a} vs {config_b}", 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"✓ Delta Map Pro: {save_path}")


def plot_q_criterion_pro(
    grid_results: Dict[str, np.ndarray],
    Q: np.ndarray,
    vortex_centers: List[Dict],
    save_path: str = "q_criterion_pro.png",
    config_name: str = "",
    show_only_vortex: bool = True
) -> None:
    """
    Professional Q-criterion map showing only vortex regions.
    
    Args:
        grid_results: Grid-based spatial results
        Q: Q-criterion array
        vortex_centers: List of vortex center dicts
        save_path: Output file path
        config_name: Configuration name
        show_only_vortex: If True, mask Q<=0 for cleaner view
    """
    apply_vortexlab_style()
    
    X, Y = grid_results['X'], grid_results['Y']
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Create display version
    Q_display = Q.copy()
    
    if show_only_vortex:
        # Show only vortex regions (Q > 0)
        Q_display = np.where(Q > 0, Q, np.nan)
        cmap = 'YlOrRd'
        vmin, vmax = 0, np.nanpercentile(Q_display, 98)
    else:
        q_lim = np.nanpercentile(np.abs(Q), 98)
        vmin, vmax = -q_lim, q_lim
        cmap = get_colormap('diverging')
    
    # Main plot
    im = ax.pcolormesh(X, Y, Q_display, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.9)
    label = 'Q-criterion [1/fr²]' if show_only_vortex else 'Q (+ Vortex, - Cisaillement)'
    cbar.set_label(label, fontsize=11)
    
    # Vortex contours
    if show_only_vortex:
        Q_clean = np.nan_to_num(Q, nan=0)
        if np.any(Q_clean > 0):
            ax.contour(X, Y, Q_clean, levels=[vmax*0.2], colors=['white'], 
                       linewidths=1.5, linestyles='solid')
    
    # Vortex center markers
    for i, vc in enumerate(vortex_centers[:8]):
        ax.scatter(vc['x'], vc['y'], s=150, marker='x', color='lime',
                   linewidth=3, zorder=10)
        ax.annotate(f"V{i+1}", (vc['x'], vc['y']), xytext=(8, 8),
                    textcoords='offset points', fontsize=9, color='lime',
                    fontweight='bold')
    
    # Blade silhouette
    draw_blade_silhouette(ax, grid_results)
    
    # Title
    title = "Carte des Vortex (Q-Criterion > 0)"
    if config_name:
        title += f" - {config_name}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("X [px]", fontsize=11)
    ax.set_ylabel("Y [px]", fontsize=11)
    ax.set_aspect('equal')
    
    # Legend
    n_vortex = len(vortex_centers)
    ax.text(0.02, 0.98, f"Vortex détectés: {n_vortex}", transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lime', alpha=0.8), color='black')
    
    # Info cartouche
    add_info_cartouche(ax, config_name, diagnostic="Rotation dominante uniquement")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"✓ Q-Criterion Pro: {save_path}")


def plot_tke_pro(
    grid_results: Dict[str, np.ndarray],
    save_path: str = "tke_pro.png",
    config_name: str = ""
) -> None:
    """
    Professional TKE map with thermal colormap.
    
    Args:
        grid_results: Grid-based spatial results with 'TKE'
        save_path: Output file path
        config_name: Configuration name
    """
    apply_vortexlab_style()
    
    X, Y = grid_results['X'], grid_results['Y']
    TKE = grid_results.get('TKE', None)
    
    if TKE is None:
        print("Warning: TKE not available")
        return
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Get intensity colormap (magma/inferno)
    cmap = get_colormap('intensity')
    
    im = ax.pcolormesh(X, Y, TKE, cmap=cmap, shading='auto')
    
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.9)
    cbar.set_label('TKE [px²/fr²]', fontsize=11)
    
    # Contour for high TKE regions
    tke_threshold = np.nanpercentile(TKE, 80)
    ax.contour(X, Y, TKE, levels=[tke_threshold], colors=['white'], 
               linewidths=1.5, linestyles='dashed')
    
    # Blade silhouette
    draw_blade_silhouette(ax, grid_results)
    
    # Title
    title = "Énergie Cinétique Turbulente (TKE)"
    if config_name:
        title += f" - {config_name}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("X [px]", fontsize=11)
    ax.set_ylabel("Y [px]", fontsize=11)
    ax.set_aspect('equal')
    
    # Stats
    tke_max = np.nanmax(TKE)
    tke_mean = np.nanmean(TKE)
    ax.text(0.02, 0.98, f"TKE max: {tke_max:.1f}\nTKE moy: {tke_mean:.1f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    add_info_cartouche(ax, config_name)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"✓ TKE Pro: {save_path}")
