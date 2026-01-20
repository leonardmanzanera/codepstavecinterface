"""
PIV Analyzer V3 - Configuration
===============================
Global configuration constants and defaults.
"""

# Default analysis parameters
DEFAULT_CONVERGENCE_THRESHOLD = 0.5  # % error threshold
DEFAULT_WINDOW_SIZE = 20  # frames for sliding window
DEFAULT_GRID_RESOLUTION = 100  # bins per dimension
DEFAULT_SPATIAL_FILTER_RATIO = 0.8  # keep left 80% of spatial data

# File patterns
CSV_FILE_PATTERN = "*.csv"
CSV_SEPARATOR = ";"
CSV_SKIPROWS = 1

# Output file naming
DASHBOARD_FILENAME = "Dashboard.png"
DIAGNOSTICS_FILENAME = "Diagnostics.png"
REPORT_FILENAME = "Report.txt"
PHYSICS_PREFIX = "Physics"

# Plot settings
PLOT_DPI = 300
FIGURE_SIZE_DASHBOARD = (20, 12)
FIGURE_SIZE_PHYSICS = (16, 8)
