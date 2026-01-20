"""
PIV Analyzer V4 - Physics Package
=================================
Physical calculations for PIV analysis: velocity, vorticity, backflow,
Q-criterion, momentum deficit, and performance KPIs.
"""

from .velocity import compute_tke, compute_turbulence_intensity, compute_mean_speed
from .vorticity import compute_vorticity
from .backflow import compute_backflow_probability, find_most_unstable_point

# V4 additions
from .advanced_metrics import (
    compute_q_criterion,
    compute_q_criterion_from_grid,
    find_vortex_centers,
    compute_shear_layer_boundary,
    compute_anisotropy_metrics
)
from .performance_kpi import (
    compute_momentum_thickness,
    compute_drag_coefficient,
    compute_mdr,
    analyze_wake_profiles,
    generate_diagnostic_text
)

