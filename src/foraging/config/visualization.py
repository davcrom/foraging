"""Configuration for visualization utilities.

This module contains default settings for all visualization functions.
Users can override these by passing parameters directly to visualization
functions or by modifying this config.
"""

# Figure defaults
FIGURE_SIZE = (8, 6)
FIGURE_DPI = 100

# Font sizes
FONT_SIZE_TITLE = 14
FONT_SIZE_LABEL = 12
FONT_SIZE_TICK = 10
FONT_SIZE_ANNOTATION = 9

# Color schemes
COLORS = {
    # State polygon
    "site_inactive": "#E0E0E0",      # Light gray
    "site_active": "#4CAF50",         # Green
    "site_edge": "#424242",           # Dark gray
    "site_label": "#212121",          # Near black
    "polygon_fill": "#FAFAFA",        # Off-white

    # World matrix
    "active_cmap": "Greens",          # Colormap for active site
    "reward_cmap": "YlOrRd",          # Colormap for rewards
    "inactive_color": "#F5F5F5",      # Background for inactive
    "grid_color": "#BDBDBD",          # Grid lines

    # Combined views
    "reward_marker": "#FF5722",       # Orange-red for reward indicators
    "no_reward_marker": "#9E9E9E",    # Gray for no reward
}

# State polygon settings
POLYGON = {
    "radius": 1.0,                    # Polygon radius
    "site_marker_size": 800,          # Size of site markers
    "active_marker_size": 1200,       # Size when active
    "edge_width": 2,                  # Polygon edge width
    "site_label_offset": 0.15,        # Label offset from site
    "rotation_offset": 90,            # Rotate so site 0 is at top
}

# World matrix settings
MATRIX = {
    "cell_aspect": "auto",            # Aspect ratio of cells
    "grid_linewidth": 0.5,            # Width of grid lines
    "show_colorbar": True,            # Show colorbar by default
    "colorbar_label": "Active",       # Default colorbar label
    "xlabel": "Site",
    "ylabel": "Attempt",
}

# Animation settings (for future use)
ANIMATION = {
    "interval": 200,                  # Milliseconds between frames
    "repeat": True,
    "blit": True,
}
