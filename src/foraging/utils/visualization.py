"""Visualization utilities for foraging environments.

This module provides functions to visualize:
- Single environment state as a polygon with sites as vertices
- World state over time as a matrix heatmap
- Session history as a matrix with agent choices
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from foraging.config import viz_config as cfg

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from foraging.environments.restless_bandit import RestlessBanditEnv


def _check_bandit_env(env) -> None:
    """Validate that env is a RestlessBanditEnv."""
    from foraging.environments.restless_bandit import RestlessBanditEnv
    if not isinstance(env, RestlessBanditEnv):
        raise TypeError(
            f"Expected RestlessBanditEnv, got {type(env).__name__}"
        )


def plot_bandit_state(
    env: RestlessBanditEnv,
    rewards: np.ndarray | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    show_labels: bool = True,
    **kwargs,
) -> tuple[Figure, Axes]:
    """Visualize RestlessBanditEnv state as a polygon with sites as vertices.

    Each site is represented as a vertex of a regular polygon. The active
    site is highlighted, and optionally rewards at each site can be shown.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment to visualize.
    rewards : np.ndarray or None
        Optional array of reward values (0 or 1) at each site.
        If provided, rewarding sites are marked differently.
    ax : Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    figsize : tuple or None
        Figure size. If None, uses config default.
    title : str or None
        Plot title. If None, auto-generates with env info.
    show_labels : bool
        Whether to show site number labels.
    **kwargs
        Additional keyword arguments:
        - radius: Polygon radius (default from config)
        - colors: Dict overriding default colors

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import plot_bandit_state
    >>> env = RestlessBanditEnv(n_sites=5, seed=42)
    >>> fig, ax = plot_bandit_state(env)
    >>> plt.show()
    """
    _check_bandit_env(env)

    # Get configuration
    radius = kwargs.get("radius", cfg.POLYGON["radius"])
    colors = {**cfg.COLORS, **kwargs.get("colors", {})}
    figsize = figsize or cfg.FIGURE_SIZE

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=cfg.FIGURE_DPI)
    else:
        fig = ax.figure

    # Calculate vertex positions (regular polygon)
    n_sites = env.n_sites
    active_site = env.active_site
    angles = np.linspace(0, 2 * np.pi, n_sites, endpoint=False)
    # Rotate so site 0 is at top
    angles = angles + np.deg2rad(cfg.POLYGON["rotation_offset"])
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)

    # Draw polygon background
    polygon_verts = np.column_stack([x, y])
    polygon = Polygon(
        polygon_verts,
        closed=True,
        fill=True,
        facecolor=colors["polygon_fill"],
        edgecolor=colors["site_edge"],
        linewidth=cfg.POLYGON["edge_width"],
        zorder=1,
    )
    ax.add_patch(polygon)

    # Draw sites as circles
    for i in range(n_sites):
        is_active = i == active_site
        has_reward = rewards is not None and rewards[i] == 1

        # Determine color and size
        if is_active:
            color = colors["site_active"]
            size = cfg.POLYGON["active_marker_size"]
        else:
            color = colors["site_inactive"]
            size = cfg.POLYGON["site_marker_size"]

        # Draw site marker
        ax.scatter(
            x[i], y[i],
            s=size,
            c=color,
            edgecolors=colors["site_edge"],
            linewidths=1.5,
            zorder=3,
        )

        # Draw reward indicator if applicable
        if has_reward:
            ax.scatter(
                x[i], y[i],
                s=size * 0.3,
                c=colors["reward_marker"],
                marker="*",
                zorder=4,
            )

        # Draw site labels
        if show_labels:
            label_offset = cfg.POLYGON["site_label_offset"]
            label_x = x[i] * (1 + label_offset)
            label_y = y[i] * (1 + label_offset)
            ax.text(
                label_x, label_y,
                str(i),
                ha="center",
                va="center",
                fontsize=cfg.FONT_SIZE_LABEL,
                color=colors["site_label"],
                fontweight="bold",
                zorder=5,
            )

    # Set axis properties
    margin = radius * 0.4
    ax.set_xlim(-radius - margin, radius + margin)
    ax.set_ylim(-radius - margin, radius + margin)
    ax.set_aspect("equal")
    ax.axis("off")

    # Title
    if title is None:
        title = f"Active: Site {active_site} (p={env.p_active:.2f})"
    ax.set_title(title, fontsize=cfg.FONT_SIZE_TITLE)

    return fig, ax


def plot_bandit_world(
    env: RestlessBanditEnv,
    n_attempts: int,
    show_rewards: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    **kwargs,
) -> tuple[Figure, Axes, pd.DataFrame]:
    """Generate and visualize world state as a matrix heatmap.

    Rows represent attempts (time), columns represent sites. The active
    site at each attempt is highlighted, and optionally rewards can be
    overlaid.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment to visualize.
    n_attempts : int
        Number of attempts to generate.
    show_rewards : bool
        Whether to overlay reward markers on the heatmap.
    ax : Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    figsize : tuple or None
        Figure size. If None, uses config default.
    title : str or None
        Plot title. If None, auto-generates with env info.
    **kwargs
        Additional keyword arguments:
        - cmap: Colormap for active site (default from config)
        - show_colorbar: Whether to show colorbar
        - colors: Dict overriding default colors

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    world : pd.DataFrame
        The generated world state data.

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import plot_bandit_world
    >>> env = RestlessBanditEnv(n_sites=4, seed=42)
    >>> fig, ax, world = plot_bandit_world(env, n_attempts=50)
    >>> plt.show()
    """
    _check_bandit_env(env)

    # Generate world state
    world = env.generate_world(n_attempts)

    # Get configuration
    colors = {**cfg.COLORS, **kwargs.get("colors", {})}
    cmap = kwargs.get("cmap", colors["active_cmap"])
    show_colorbar = kwargs.get("show_colorbar", cfg.MATRIX["show_colorbar"])
    figsize = figsize or cfg.FIGURE_SIZE

    n_sites = env.n_sites

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=cfg.FIGURE_DPI)
    else:
        fig = ax.figure

    # Build matrix: 1 where site is active, 0 otherwise
    matrix = np.zeros((n_attempts, n_sites))
    for t, active in enumerate(world["active_site"]):
        matrix[t, active] = 1

    # Plot heatmap
    im = ax.imshow(
        matrix,
        aspect=cfg.MATRIX["cell_aspect"],
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )

    # Overlay rewards if requested
    if show_rewards:
        for t in range(n_attempts):
            for site in range(n_sites):
                reward = world.loc[t, f"reward_{site}"]
                if reward == 1:
                    ax.plot(
                        site, t,
                        marker="o",
                        markersize=4,
                        color=colors["reward_marker"],
                        markeredgecolor="white",
                        markeredgewidth=0.5,
                    )

    # Grid
    ax.set_xticks(np.arange(-0.5, n_sites, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_attempts, 1), minor=True)
    ax.grid(
        which="minor",
        color=colors["grid_color"],
        linewidth=cfg.MATRIX["grid_linewidth"],
    )
    ax.tick_params(which="minor", size=0)

    # Labels
    ax.set_xticks(range(n_sites))
    ax.set_xticklabels(range(n_sites), fontsize=cfg.FONT_SIZE_TICK)
    ax.set_xlabel(cfg.MATRIX["xlabel"], fontsize=cfg.FONT_SIZE_LABEL)
    ax.set_ylabel(cfg.MATRIX["ylabel"], fontsize=cfg.FONT_SIZE_LABEL)

    # Colorbar
    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cfg.MATRIX["colorbar_label"], fontsize=cfg.FONT_SIZE_LABEL)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Inactive", "Active"])

    # Title
    if title is None:
        title = f"World State (p_stay={env.p_stay:.2f}, p_active={env.p_active:.2f})"
    ax.set_title(title, fontsize=cfg.FONT_SIZE_TITLE)

    return fig, ax, world


def plot_bandit_session(
    env: RestlessBanditEnv,
    history: pd.DataFrame | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    **kwargs,
) -> tuple[Figure, Axes]:
    """Visualize session history as a matrix showing attempts and rewards.

    Shows agent choices overlaid on active site background. Rewards are
    marked with circles, non-rewards with X markers.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment (used for n_sites and config info).
    history : pd.DataFrame or None
        Session history. If None, uses env.history.
        Must have columns: "attempt", "reward", "active_site"
    ax : Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    figsize : tuple or None
        Figure size. If None, uses config default.
    title : str or None
        Plot title. If None, auto-generates with reward summary.
    **kwargs
        Additional keyword arguments:
        - colors: Dict overriding default colors

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.

    Raises
    ------
    ValueError
        If history is None and env has no attempts.

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import plot_bandit_session, simulate_session
    >>> env = RestlessBanditEnv(n_sites=3, seed=42)
    >>> history = simulate_session(env, n_attempts=30)
    >>> fig, ax = plot_bandit_session(env, history)
    >>> plt.show()
    """
    _check_bandit_env(env)

    # Get history
    if history is None:
        if env.n_attempts == 0:
            raise ValueError("No attempts in history. Run step() first or pass history.")
        history = env.history

    colors = {**cfg.COLORS, **kwargs.get("colors", {})}
    figsize = figsize or cfg.FIGURE_SIZE

    n_attempts = len(history)
    n_sites = env.n_sites

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=cfg.FIGURE_DPI)
    else:
        fig = ax.figure

    # Build matrix showing active sites
    active_matrix = np.zeros((n_attempts, n_sites))
    for t, active in enumerate(history["active_site"]):
        active_matrix[t, active] = 1

    # Plot active site background
    ax.imshow(
        active_matrix,
        aspect=cfg.MATRIX["cell_aspect"],
        cmap=colors["active_cmap"],
        interpolation="nearest",
        vmin=0,
        vmax=1,
        alpha=0.5,
    )

    # Overlay agent choices and rewards
    for t in range(n_attempts):
        site = history.loc[t, "attempt"]
        reward = history.loc[t, "reward"]

        marker = "o" if reward == 1 else "x"
        color = colors["reward_marker"] if reward == 1 else colors["no_reward_marker"]

        ax.plot(
            site, t,
            marker=marker,
            markersize=8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )

    # Grid
    ax.set_xticks(np.arange(-0.5, n_sites, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_attempts, 1), minor=True)
    ax.grid(
        which="minor",
        color=colors["grid_color"],
        linewidth=cfg.MATRIX["grid_linewidth"],
    )
    ax.tick_params(which="minor", size=0)

    # Labels
    ax.set_xticks(range(n_sites))
    ax.set_xticklabels(range(n_sites), fontsize=cfg.FONT_SIZE_TICK)
    ax.set_xlabel(cfg.MATRIX["xlabel"], fontsize=cfg.FONT_SIZE_LABEL)
    ax.set_ylabel(cfg.MATRIX["ylabel"], fontsize=cfg.FONT_SIZE_LABEL)

    # Title
    if title is None:
        total_reward = history["reward"].sum()
        title = f"Session: {total_reward}/{n_attempts} rewards ({100*total_reward/n_attempts:.1f}%)"
    ax.set_title(title, fontsize=cfg.FONT_SIZE_TITLE)

    return fig, ax
