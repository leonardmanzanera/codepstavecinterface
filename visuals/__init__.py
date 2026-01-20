"""
PIV Analyzer V4.1 - Visuals Package
====================================
Visualization components for PIV analysis results.
Includes V4.1 "Presentation-Ready" professional plotting.
"""

from .dashboard import plot_main_dashboard
from .plotting import (
    plot_streamlines, 
    plot_velocity_vectors, 
    plot_velocity_profiles,
    plot_backflow_map
)
from .delta_maps import compute_delta_fields, plot_delta_map

# V4 additions
from .annotations import (
    create_annotated_q_map,
    create_annotated_backflow_map,
    annotate_vortex_centers,
    annotate_shear_layer,
    add_diagnostic_legend,
    get_diverging_colormap
)

# V4.1 Pro additions
from .style import apply_vortexlab_style, get_colormap, get_status_color
from .plotting_pro import (
    plot_streamlines_pro,
    plot_profiles_pro,
    plot_backflow_pro,
    plot_delta_map_pro,
    plot_q_criterion_pro,
    plot_tke_pro,
    draw_blade_silhouette,
    add_info_cartouche
)


