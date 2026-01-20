"""
PIV Analyzer V4 - Visual Annotations
=====================================
Auto-annotation layer for PNG outputs with diagnostic markers.

Features:
- Vortex center markers (X)
- Shear layer boundary lines
- Backflow zone labels
- High-contrast colormaps for presentations
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from typing import Dict, List, Optional, Any, Tuple

# Try to import cmocean for scientific colormaps
try:
    import cmocean
    CMOCEAN_AVAILABLE = True
except ImportError:
    CMOCEAN_AVAILABLE = False


def get_diverging_colormap(name: str = 'balance'):
    """
    Get a high-contrast diverging colormap.
    
    Uses cmocean if available, otherwise falls back to matplotlib.
    
    Args:
        name: Colormap name. Options:
            - 'balance': For Q-criterion, vorticity (red/blue)
            - 'curl': For rotation fields
            - 'thermal': For TKE (cold/hot)
            
    Returns:
        matplotlib colormap object
    """
    if CMOCEAN_AVAILABLE:
        cmap_mapping = {
            'balance': cmocean.cm.balance,
            'curl': cmocean.cm.curl,
            'thermal': cmocean.cm.thermal,
            'delta': cmocean.cm.delta,
            'amp': cmocean.cm.amp
        }
        return cmap_mapping.get(name, cmocean.cm.balance)
    else:
        # Fallback to matplotlib
        fallback = {
            'balance': 'RdBu_r',
            'curl': 'PiYG',
            'thermal': 'hot',
            'delta': 'seismic',
            'amp': 'Reds'
        }
        return plt.cm.get_cmap(fallback.get(name, 'RdBu_r'))


def annotate_vortex_centers(
    ax: plt.Axes,
    vortex_centers: List[Dict],
    max_markers: int = 5,
    marker_size: int = 150,
    color: str = 'lime'
) -> None:
    """
    Add X markers at vortex center locations.
    
    Args:
        ax: Matplotlib axes
        vortex_centers: List from find_vortex_centers()
        max_markers: Maximum number of markers to display
        marker_size: Size of the X marker
        color: Marker color
    """
    for i, vc in enumerate(vortex_centers[:max_markers]):
        ax.scatter(vc['x'], vc['y'], s=marker_size, marker='x', 
                   color=color, linewidth=3, zorder=10,
                   label='Vortex' if i == 0 else None)
        
        # Add Q value label
        ax.annotate(f"Q={vc['Q_max']:.1f}", 
                    (vc['x'], vc['y']),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=9, color=color,
                    bbox=dict(boxstyle='round,pad=0.3', 
                              facecolor='black', alpha=0.7))


def annotate_shear_layer(
    ax: plt.Axes,
    shear_x: np.ndarray,
    shear_y: np.ndarray,
    color: str = 'yellow',
    linewidth: float = 2.5,
    label: str = 'Shear Layer'
) -> None:
    """
    Draw shear layer boundary line.
    
    Args:
        ax: Matplotlib axes
        shear_x, shear_y: Coordinates from compute_shear_layer_boundary()
        color: Line color
        linewidth: Line width
        label: Legend label
    """
    if len(shear_x) > 0:
        ax.plot(shear_x, shear_y, '--', color=color, linewidth=linewidth,
                label=label, zorder=8)


def annotate_backflow_zone(
    ax: plt.Axes,
    X: np.ndarray,
    Y: np.ndarray,
    backflow_prob: np.ndarray,
    threshold: float = 0.5,
    color: str = 'red'
) -> None:
    """
    Add contour outline around high-backflow regions.
    
    Args:
        ax: Matplotlib axes
        X, Y: Meshgrids
        backflow_prob: Backflow probability array
        threshold: Probability threshold for boundary
        color: Contour color
    """
    # Draw contour at threshold
    cs = ax.contour(X, Y, backflow_prob, levels=[threshold], 
                    colors=[color], linewidths=2, linestyles='solid')
    
    # Add label
    if cs.allsegs[0]:
        seg = cs.allsegs[0][0]
        if len(seg) > 0:
            mid_idx = len(seg) // 2
            ax.annotate(f'Backflow >{threshold*100:.0f}%',
                        (seg[mid_idx, 0], seg[mid_idx, 1]),
                        fontsize=10, color=color, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


def annotate_most_unstable_point(
    ax: plt.Axes,
    x: float,
    y: float,
    prob: float,
    color: str = 'magenta'
) -> None:
    """
    Mark the most unstable point with a star marker.
    
    Args:
        ax: Matplotlib axes
        x, y: Coordinates
        prob: Backflow probability at this point
        color: Marker color
    """
    ax.scatter(x, y, s=200, marker='*', color=color, 
               edgecolor='white', linewidth=1.5, zorder=11)
    ax.annotate(f'Max Instability\n{prob*100:.1f}%',
                (x, y), xytext=(15, -25), textcoords='offset points',
                fontsize=9, color=color, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.7),
                arrowprops=dict(arrowstyle='->', color=color))


def add_diagnostic_legend(
    ax: plt.Axes,
    metrics: Dict[str, Any],
    position: str = 'upper right'
) -> None:
    """
    Add a diagnostic info box with key metrics.
    
    Args:
        ax: Matplotlib axes
        metrics: Dict with 'theta', 'shape_factor', 'backflow_fraction', etc.
        position: Legend position
    """
    lines = []
    
    if 'theta' in metrics and not np.isnan(metrics['theta']):
        lines.append(f"θ = {metrics['theta']:.2f} px")
    
    if 'shape_factor' in metrics and not np.isnan(metrics['shape_factor']):
        H = metrics['shape_factor']
        status = "Attaché" if H < 2.5 else "Décollé" if H < 4 else "Décroché"
        lines.append(f"H = {H:.2f} ({status})")
    
    if 'mdr_percent' in metrics and not np.isnan(metrics['mdr_percent']):
        mdr = metrics['mdr_percent']
        sign = "+" if mdr < 0 else "-"
        lines.append(f"Traînée: {sign}{abs(mdr):.1f}%")
    
    if lines:
        text = '\n'.join(lines)
        props = dict(boxstyle='round', facecolor='black', alpha=0.8)
        ax.text(0.97, 0.97, text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=props, color='white', family='monospace')


def create_annotated_q_map(
    X: np.ndarray,
    Y: np.ndarray,
    Q: np.ndarray,
    vortex_centers: List[Dict],
    shear_x: np.ndarray,
    shear_y: np.ndarray,
    save_path: str,
    title: str = "Q-Criterion Vortex Map"
) -> None:
    """
    Create publication-ready Q-criterion map with annotations.
    
    Args:
        X, Y: Meshgrids
        Q: Q-criterion array
        vortex_centers: List of detected vortex centers
        shear_x, shear_y: Shear layer boundary coordinates
        save_path: Output file path
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Clean NaN for display
    Q_display = np.nan_to_num(Q, nan=0.0)
    
    # Symmetric limits
    q_lim = np.percentile(np.abs(Q_display), 98)
    
    # Use high-contrast colormap
    cmap = get_diverging_colormap('balance')
    
    # Main plot
    im = ax.pcolormesh(X, Y, Q_display, cmap=cmap, 
                       vmin=-q_lim, vmax=q_lim, shading='auto')
    
    # Colorbar with clear labels
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Q-criterion [1/fr²]\n(+ = Vortex, - = Cisaillement)', 
                   fontsize=11)
    
    # Annotations
    annotate_vortex_centers(ax, vortex_centers)
    annotate_shear_layer(ax, shear_x, shear_y)
    
    # Legend
    if vortex_centers or len(shear_x) > 0:
        ax.legend(loc='lower right', fontsize=10)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('X [px]', fontsize=11)
    ax.set_ylabel('Y [px]', fontsize=11)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Annotated Q-map saved: {save_path}")


def create_annotated_backflow_map(
    X: np.ndarray,
    Y: np.ndarray,
    backflow_prob: np.ndarray,
    most_unstable: Dict,
    metrics: Dict[str, Any],
    save_path: str,
    title: str = "Backflow Probability Map"
) -> None:
    """
    Create annotated backflow probability map.
    
    Args:
        X, Y: Meshgrids
        backflow_prob: Backflow probability array
        most_unstable: Dict with 'x', 'y', 'probability'
        metrics: Performance metrics for legend
        save_path: Output file path
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Use thermal colormap for probability
    cmap = 'Reds' if not CMOCEAN_AVAILABLE else cmocean.cm.amp
    
    im = ax.pcolormesh(X, Y, backflow_prob * 100, cmap=cmap,
                       vmin=0, vmax=100, shading='auto')
    
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Probabilité de Reflux [%]', fontsize=11)
    
    # Annotations
    annotate_backflow_zone(ax, X, Y, backflow_prob, threshold=0.5)
    annotate_backflow_zone(ax, X, Y, backflow_prob, threshold=0.8, color='darkred')
    
    annotate_most_unstable_point(
        ax, most_unstable['x'], most_unstable['y'], 
        most_unstable['probability']
    )
    
    add_diagnostic_legend(ax, metrics)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('X [px]', fontsize=11)
    ax.set_ylabel('Y [px]', fontsize=11)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Annotated backflow map saved: {save_path}")
