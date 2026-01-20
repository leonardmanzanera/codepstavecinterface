"""
VortexLab V4.1 - Professional Plotting Style
=============================================
Matplotlib style configuration for presentation-ready visuals.

Features:
- White background, minimal grid
- Sans-serif fonts (Arial/Helvetica)
- 300 DPI output
- Appropriate figure sizes for slides
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

# Style dictionary for VortexLab Pro visuals
VORTEXLAB_STYLE = {
    # Figure
    'figure.facecolor': 'white',
    'figure.edgecolor': 'white',
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    
    # Font
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans'],
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    
    # Axes
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 1.0,
    'axes.grid': False,
    'axes.axisbelow': True,
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
    
    # Ticks
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.minor.visible': False,
    'ytick.minor.visible': False,
    
    # Legend
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#cccccc',
    
    # Lines
    'lines.linewidth': 2.0,
    'lines.markersize': 8,
    
    # Grid (when enabled)
    'grid.color': '#e0e0e0',
    'grid.linewidth': 0.5,
    'grid.alpha': 0.7,
}


def apply_vortexlab_style():
    """Apply VortexLab professional style to matplotlib."""
    for key, value in VORTEXLAB_STYLE.items():
        try:
            mpl.rcParams[key] = value
        except KeyError:
            pass  # Some params may not exist in all mpl versions


def reset_style():
    """Reset to matplotlib defaults."""
    mpl.rcParams.update(mpl.rcParamsDefault)


# Scientific colormaps
def get_colormap(map_type: str):
    """
    Get appropriate colormap for data type.
    
    Args:
        map_type: One of:
            - 'intensity': For TKE, Speed, magnitude (magma/inferno)
            - 'diverging': For signed fields (balance/seismic)
            - 'probability': For backflow probability (amp/Reds)
            - 'sequential': For general positive data (viridis)
    
    Returns:
        matplotlib colormap
    """
    try:
        import cmocean
        CMOCEAN_AVAILABLE = True
    except ImportError:
        CMOCEAN_AVAILABLE = False
    
    if CMOCEAN_AVAILABLE:
        cmap_dict = {
            'intensity': cmocean.cm.thermal,
            'diverging': cmocean.cm.balance,
            'probability': cmocean.cm.amp,
            'sequential': cmocean.cm.deep,
            'delta': cmocean.cm.delta,
            'curl': cmocean.cm.curl,
        }
    else:
        cmap_dict = {
            'intensity': 'inferno',
            'diverging': 'RdBu_r',
            'probability': 'Reds',
            'sequential': 'viridis',
            'delta': 'seismic',
            'curl': 'PiYG',
        }
    
    return cmap_dict.get(map_type, 'viridis')


# Color scheme for status badges
STATUS_COLORS = {
    'attached': '#2ecc71',      # Green - stable flow
    'transition': '#f39c12',    # Orange - transitioning
    'separated': '#e74c3c',     # Red - separated/stalled
    'gain': '#27ae60',          # Dark green - performance gain
    'loss': '#c0392b',          # Dark red - performance loss
    'neutral': '#95a5a6',       # Gray - neutral effect
}


def get_status_color(shape_factor: float = None, mdr: float = None) -> str:
    """Get appropriate color based on flow status or MDR."""
    if shape_factor is not None:
        if shape_factor < 2.0:
            return STATUS_COLORS['attached']
        elif shape_factor < 2.5:
            return STATUS_COLORS['transition']
        else:
            return STATUS_COLORS['separated']
    
    if mdr is not None:
        if mdr > 5:
            return STATUS_COLORS['gain']
        elif mdr < -5:
            return STATUS_COLORS['loss']
        else:
            return STATUS_COLORS['neutral']
    
    return STATUS_COLORS['neutral']
