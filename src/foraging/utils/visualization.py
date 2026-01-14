"""Visualization utilities for foraging environments.

This module provides functions to visualize:
- Single environment state as a polygon with sites as vertices
- World state over time as a matrix heatmap
- Session history as a matrix with agent choices
- Emission probability structure across states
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
    show_legend: bool = True,
    **kwargs,
) -> tuple[Figure, Axes]:
    """Visualize session history as a matrix showing attempts and rewards.

    Shows agent choices overlaid on active site background. Sites are rows,
    attempts are columns. Rewards are marked with circles, failures with X.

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
    show_legend : bool
        Whether to show the legend. Default: True.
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

    # Build matrix showing active sites (transposed: sites x attempts)
    active_matrix = np.zeros((n_sites, n_attempts))
    for t, active in enumerate(history["active_site"]):
        active_matrix[active, t] = 1

    # Plot active site background
    ax.imshow(
        active_matrix,
        aspect="auto",
        cmap=colors["active_cmap"],
        interpolation="nearest",
        vmin=0,
        vmax=1,
        alpha=0.5,
    )

    # Overlay agent choices and rewards
    reward_plotted = False
    fail_plotted = False
    for t in range(n_attempts):
        site = history.loc[t, "attempt"]
        reward = history.loc[t, "reward"]

        if reward == 1:
            marker = "o"
            color = colors["reward_marker"]
            size = 10
            edgewidth = 1.0
            label = "Reward" if not reward_plotted else None
            reward_plotted = True
        else:
            marker = "X"
            color = "#2C2C2C"  # Dark gray for visibility
            size = 12
            edgewidth = 1.5
            label = "Failure" if not fail_plotted else None
            fail_plotted = True

        ax.plot(
            t, site,  # x=attempt, y=site
            marker=marker,
            markersize=size,
            color=color,
            markeredgecolor="white",
            markeredgewidth=edgewidth,
            linestyle="none",
            label=label,
        )

    # Grid
    ax.set_xticks(np.arange(-0.5, n_attempts, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_sites, 1), minor=True)
    ax.grid(
        which="minor",
        color=colors["grid_color"],
        linewidth=cfg.MATRIX["grid_linewidth"],
    )
    ax.tick_params(which="minor", size=0)

    # Labels (transposed)
    ax.set_yticks(range(n_sites))
    ax.set_yticklabels(range(n_sites), fontsize=cfg.FONT_SIZE_TICK)
    ax.set_ylabel(cfg.MATRIX["xlabel"], fontsize=cfg.FONT_SIZE_LABEL)  # "Site"
    ax.set_xlabel(cfg.MATRIX["ylabel"], fontsize=cfg.FONT_SIZE_LABEL)  # "Attempt"

    # Legend
    if show_legend:
        ax.legend(loc="upper right", fontsize=cfg.FONT_SIZE_TICK)

    # Title
    if title is None:
        total_reward = history["reward"].sum()
        title = f"Session: {total_reward}/{n_attempts} rewards ({100*total_reward/n_attempts:.1f}%)"
    ax.set_title(title, fontsize=cfg.FONT_SIZE_TITLE)

    return fig, ax


def plot_agent_diagnostics(
    env: RestlessBanditEnv,
    agent,
    n_runs: int = 10,
    n_attempts: int = 500,
    example_run_idx: int = 0,
    figsize: tuple[float, float] | None = None,
    **kwargs,
) -> dict[str, tuple[Figure, Axes]]:
    """Generate comprehensive diagnostic plots for agent-environment interaction.

    Runs agent in environment multiple times and creates detailed diagnostic plots
    showing agent specifications, environment parameters, example sessions, internal
    learning dynamics (beliefs, evidence, transition learning), and summary statistics.

    Each plot is returned as a separate figure that can be saved or displayed
    independently.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment to test in.
    agent : BaseForagingAgent
        The agent to evaluate.
    n_runs : int, default=10
        Number of independent runs.
    n_attempts : int, default=500
        Number of attempts per run.
    example_run_idx : int, default=0
        Which run to use for detailed internal dynamics plots.
    figsize : tuple or None
        Figure size (width, height) for individual plots. If None, auto-sized.
    **kwargs
        Additional keyword arguments passed to plot functions.

    Returns
    -------
    figures : dict[str, tuple[Figure, Axes]]
        Dictionary mapping plot names to (figure, axes) tuples.
        Keys include: "specifications", "session_1", "session_2", "session_3",
        "belief_evolution", "evidence_evolution", "transition_learning",
        "visit_duration", "dwell_time", "failure_reward_ratio",
        "reward_rate", "cumulative_reward", "site_frequency".

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.agents import BayesianForagingAgent
    >>> from foraging.utils import plot_agent_diagnostics
    >>> env = RestlessBanditEnv(n_sites=3, seed=42)
    >>> agent = BayesianForagingAgent(n_sites=3, seed=43)
    >>> figures = plot_agent_diagnostics(env, agent, n_runs=10, n_attempts=500)
    >>> # Save individual figures
    >>> for name, (fig, ax) in figures.items():
    ...     fig.savefig(f"diagnostic_{name}.png")
    >>> plt.show()
    """
    import pandas as pd

    _check_bandit_env(env)

    # Run simulations, collecting internal state for one example run
    print(f"Running {n_runs} simulations with {n_attempts} attempts each...")
    all_histories = []
    all_rewards = []
    all_active_sites = []
    all_agent_visits = []  # Track visit durations before switching

    # For detailed tracking of one run
    example_beliefs = []
    example_evidence = []
    example_T_alpha = []
    example_history = None

    for run in range(n_runs):
        env.reset()
        agent.reset()

        # Track agent visit durations
        visit_durations = []
        current_visit_start = 0
        current_site = None

        # Run session manually
        attempts = []
        rewards = []
        active_sites = []

        for t in range(n_attempts):
            # Record internal state for example run
            if run == example_run_idx:
                example_beliefs.append(agent.belief.copy())
                example_evidence.append(agent.x.copy())
                if hasattr(agent, 'T_alpha'):
                    example_T_alpha.append(agent.T_alpha.copy())

            site = agent.act()
            reward, info = env.step(site)
            agent.observe(site, reward)

            # Track visit duration
            if current_site is None:
                current_site = site
            elif site != current_site:
                visit_durations.append(t - current_visit_start)
                current_visit_start = t
                current_site = site

            attempts.append(site)
            rewards.append(reward)
            active_sites.append(info["active_site"])  # Use active site during attempt, not after transition

        # Final visit duration
        if current_site is not None:
            visit_durations.append(n_attempts - current_visit_start)

        # Build history dataframe
        history = pd.DataFrame({
            "attempt": attempts,
            "reward": rewards,
            "active_site": active_sites,
        })

        all_histories.append(history)
        all_rewards.append(np.array(rewards))
        all_active_sites.append(np.array(active_sites))
        all_agent_visits.append(visit_durations)

        if run == example_run_idx:
            example_history = history

    all_rewards = np.array(all_rewards, dtype=float)
    all_active_sites = np.array(all_active_sites, dtype=int)

    # Convert lists to arrays for easier manipulation
    if example_beliefs:
        example_beliefs = np.array(example_beliefs)  # shape: (n_attempts, n_sites)
        example_evidence = np.array(example_evidence)
        if example_T_alpha:
            example_T_alpha = np.array(example_T_alpha)  # shape: (n_attempts, n_sites, n_sites)

    # Compute statistics across all runs
    reward_rates = all_rewards.mean(axis=1)
    mean_reward_rate = reward_rates.mean()
    std_reward_rate = reward_rates.std()

    # Environment dwell times (how long sites stay active)
    env_dwell_times = []
    for active_seq in all_active_sites:
        current_site = active_seq[0]
        current_dwell = 1
        for site in active_seq[1:]:
            if site == current_site:
                current_dwell += 1
            else:
                env_dwell_times.append(current_dwell)
                current_site = site
                current_dwell = 1
        env_dwell_times.append(current_dwell)

    # Agent visit durations (how long agent stays at site before switching)
    agent_visit_durations = [d for visits in all_agent_visits for d in visits]

    # Compute failure-to-reward ratios per visit
    failure_reward_ratios = []
    for history in all_histories:
        current_site = history.loc[0, "attempt"]
        visit_rewards = 0
        visit_failures = 0

        for idx, row in history.iterrows():
            site = row["attempt"]
            reward = row["reward"]

            if site != current_site:
                # End of visit
                if visit_rewards > 0:
                    failure_reward_ratios.append(visit_failures / visit_rewards)
                current_site = site
                visit_rewards = 0
                visit_failures = 0

            if reward == 1:
                visit_rewards += 1
            else:
                visit_failures += 1

        # Final visit
        if visit_rewards > 0:
            failure_reward_ratios.append(visit_failures / visit_rewards)

    # Dictionary to hold all figures
    figures: dict[str, tuple[Figure, Axes]] = {}

    # Default figure size for individual plots
    default_figsize = figsize or (10, 6)
    small_figsize = figsize or (8, 5)

    # ========== SPECIFICATIONS FIGURE ==========
    fig_specs, axes_specs = plt.subplots(1, 3, figsize=(15, 4), dpi=cfg.FIGURE_DPI)

    # Agent specification
    ax_agent_spec = axes_specs[0]
    ax_agent_spec.axis("off")

    agent_spec_text = f"AGENT: {type(agent).__name__}\n"
    agent_spec_text += "=" * 50 + "\n"

    if hasattr(agent, 'g_reward'):
        agent_spec_text += f"Integrate-and-reset:  g_reward={agent.g_reward:.2f}, c_reward={agent.c_reward:.2f}, "
        agent_spec_text += f"g_fail={agent.g_fail:.2f}, c_fail={agent.c_fail:.2f}\n"

    if hasattr(agent, 'alpha_0'):
        agent_spec_text += f"Priors:  alpha_0={agent.alpha_0:.3f}"
        if hasattr(agent, 'T_alpha_0'):
            agent_spec_text += f", T_alpha_0={agent.T_alpha_0:.3f}\n"
        else:
            agent_spec_text += "\n"

    if hasattr(agent, 'beta'):
        agent_spec_text += f"Decision:  beta={agent.beta:.2f} (softmax temperature)"

    if hasattr(agent, 'thompson_sampling_belief'):
        agent_spec_text += f"\n  Thompson sampling: belief={agent.thompson_sampling_belief}, "
        if hasattr(agent, 'thompson_sampling_transitions'):
            agent_spec_text += f"transitions={agent.thompson_sampling_transitions}"

    if hasattr(agent, 'evidence_transform'):
        transform_name = "None" if agent.evidence_transform is None else agent.evidence_transform.__name__
        agent_spec_text += f"\n  Evidence transform: {transform_name}"

    if hasattr(agent, 'evidence_decay'):
        agent_spec_text += f",  decay={agent.evidence_decay:.3f}"

    ax_agent_spec.text(0.05, 0.85, agent_spec_text, transform=ax_agent_spec.transAxes,
                       fontsize=9, verticalalignment="top", family="monospace",
                       bbox=dict(boxstyle="round", facecolor="#E8F4F8", alpha=0.8, pad=0.8))

    # Environment specification
    ax_env_spec = axes_specs[1]
    ax_env_spec.axis("off")

    env_spec_text = f"ENVIRONMENT\n"
    env_spec_text += "=" * 25 + "\n"
    env_spec_text += f"Sites: {env.n_sites}\n"
    env_spec_text += f"p_stay: {env.p_stay:.3f}\n"
    env_spec_text += f"p_active: {env.p_active:.3f}\n"
    env_spec_text += f"p_inactive: {env.p_inactive:.3f}"

    ax_env_spec.text(0.05, 0.85, env_spec_text, transform=ax_env_spec.transAxes,
                     fontsize=9, verticalalignment="top", family="monospace",
                     bbox=dict(boxstyle="round", facecolor="#FFF4E6", alpha=0.8, pad=0.8))

    # Transition matrix heatmap
    ax_T = axes_specs[2]
    im = ax_T.imshow(env.transition_matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax_T.set_title("Environment\nTransition Matrix", fontsize=10, fontweight="bold")
    ax_T.set_xlabel("To Site", fontsize=8)
    ax_T.set_ylabel("From Site", fontsize=8)
    ax_T.set_xticks(range(env.n_sites))
    ax_T.set_yticks(range(env.n_sites))
    fig_specs.colorbar(im, ax=ax_T, fraction=0.046, pad=0.04)

    fig_specs.suptitle(
        f"Agent and Environment Specifications",
        fontsize=14,
        fontweight="bold",
    )
    fig_specs.tight_layout()
    figures["specifications"] = (fig_specs, axes_specs)

    # ========== EXAMPLE SESSION FIGURES ==========
    print(f"Plotting example run {example_run_idx}...")

    for i in range(3):
        fig_session, ax_session = plt.subplots(figsize=(14, 4), dpi=cfg.FIGURE_DPI)
        plot_bandit_session(
            env,
            history=example_history,
            ax=ax_session,
            title=f"Example Session (Run {example_run_idx}) - Attempts {i*167}:{min((i+1)*167, n_attempts)}" if i < 2 else f"Example Session (Run {example_run_idx}) - Attempts {i*167}:{n_attempts}",
            show_legend=True,
            **kwargs,
        )
        # Limit x-axis to show portion
        ax_session.set_xlim(i * 167 - 5, min((i+1) * 167 + 5, n_attempts))
        fig_session.tight_layout()
        figures[f"session_{i+1}"] = (fig_session, ax_session)

    # ========== BELIEF EVOLUTION FIGURE ==========
    fig_belief, ax_belief = plt.subplots(figsize=default_figsize, dpi=cfg.FIGURE_DPI)
    if len(example_beliefs) > 0:
        for site in range(env.n_sites):
            ax_belief.plot(example_beliefs[:, site], label=f"Site {site}", linewidth=1.5)
        ax_belief.set_xlabel("Attempt", fontsize=cfg.FONT_SIZE_LABEL)
        ax_belief.set_ylabel("Belief pi(site)", fontsize=cfg.FONT_SIZE_LABEL)
        ax_belief.set_title("Belief Evolution (Example Run)", fontsize=cfg.FONT_SIZE_TITLE, fontweight="bold")
        ax_belief.legend(fontsize=8, ncol=env.n_sites)
        ax_belief.grid(True, alpha=0.3)
    fig_belief.tight_layout()
    figures["belief_evolution"] = (fig_belief, ax_belief)

    # ========== EVIDENCE EVOLUTION FIGURE ==========
    fig_evidence, ax_evidence = plt.subplots(figsize=default_figsize, dpi=cfg.FIGURE_DPI)
    if len(example_evidence) > 0:
        for site in range(env.n_sites):
            ax_evidence.plot(example_evidence[:, site], label=f"Site {site}", linewidth=1.5, alpha=0.8)
        ax_evidence.set_xlabel("Attempt", fontsize=cfg.FONT_SIZE_LABEL)
        ax_evidence.set_ylabel("Evidence x(site)", fontsize=cfg.FONT_SIZE_LABEL)
        ax_evidence.set_title("Evidence Accumulation (Example Run)", fontsize=cfg.FONT_SIZE_TITLE, fontweight="bold")
        ax_evidence.legend(fontsize=8, ncol=env.n_sites)
        ax_evidence.grid(True, alpha=0.3)
    fig_evidence.tight_layout()
    figures["evidence_evolution"] = (fig_evidence, ax_evidence)

    # ========== TRANSITION LEARNING FIGURE ==========
    if len(example_T_alpha) > 0:
        fig_trans, axes_trans = plt.subplots(1, 4, figsize=(16, 4), dpi=cfg.FIGURE_DPI)

        ax_T_init = axes_trans[0]
        T_init = example_T_alpha[0] / example_T_alpha[0].sum(axis=1, keepdims=True)
        im = ax_T_init.imshow(T_init, cmap="Blues", aspect="auto", vmin=0, vmax=1)
        ax_T_init.set_title("Initial T (normalized)", fontsize=10, fontweight="bold")
        ax_T_init.set_xlabel("To", fontsize=8)
        ax_T_init.set_ylabel("From", fontsize=8)
        ax_T_init.set_xticks(range(env.n_sites))
        ax_T_init.set_yticks(range(env.n_sites))
        fig_trans.colorbar(im, ax=ax_T_init, fraction=0.046, pad=0.04)

        ax_T_final = axes_trans[1]
        T_final = example_T_alpha[-1] / example_T_alpha[-1].sum(axis=1, keepdims=True)
        im = ax_T_final.imshow(T_final, cmap="Blues", aspect="auto", vmin=0, vmax=1)
        ax_T_final.set_title("Final T (normalized)", fontsize=10, fontweight="bold")
        ax_T_final.set_xlabel("To", fontsize=8)
        ax_T_final.set_ylabel("From", fontsize=8)
        ax_T_final.set_xticks(range(env.n_sites))
        ax_T_final.set_yticks(range(env.n_sites))
        fig_trans.colorbar(im, ax=ax_T_final, fraction=0.046, pad=0.04)

        ax_T_diff = axes_trans[2]
        T_diff = T_final - T_init
        im = ax_T_diff.imshow(T_diff, cmap="RdBu_r", aspect="auto", vmin=-0.5, vmax=0.5)
        ax_T_diff.set_title("Change in T", fontsize=10, fontweight="bold")
        ax_T_diff.set_xlabel("To", fontsize=8)
        ax_T_diff.set_ylabel("From", fontsize=8)
        ax_T_diff.set_xticks(range(env.n_sites))
        ax_T_diff.set_yticks(range(env.n_sites))
        fig_trans.colorbar(im, ax=ax_T_diff, fraction=0.046, pad=0.04)

        ax_T_true = axes_trans[3]
        im = ax_T_true.imshow(env.transition_matrix, cmap="Blues", aspect="auto", vmin=0, vmax=1)
        ax_T_true.set_title("True T (Environment)", fontsize=10, fontweight="bold")
        ax_T_true.set_xlabel("To", fontsize=8)
        ax_T_true.set_ylabel("From", fontsize=8)
        ax_T_true.set_xticks(range(env.n_sites))
        ax_T_true.set_yticks(range(env.n_sites))
        fig_trans.colorbar(im, ax=ax_T_true, fraction=0.046, pad=0.04)

        fig_trans.suptitle("Transition Matrix Learning", fontsize=14, fontweight="bold")
        fig_trans.tight_layout()
        figures["transition_learning"] = (fig_trans, axes_trans)

    # ========== VISIT DURATION FIGURE ==========
    fig_visit, ax_visit = plt.subplots(figsize=small_figsize, dpi=cfg.FIGURE_DPI)
    ax_visit.hist(agent_visit_durations, bins=30, color="#3498DB", alpha=0.7, edgecolor="black")
    ax_visit.axvline(np.mean(agent_visit_durations), color="red", linestyle="--", linewidth=2,
                     label=f"Mean: {np.mean(agent_visit_durations):.1f}")
    ax_visit.set_xlabel("Visit Duration (attempts)", fontsize=cfg.FONT_SIZE_LABEL)
    ax_visit.set_ylabel("Frequency", fontsize=cfg.FONT_SIZE_LABEL)
    ax_visit.set_title("Agent Visit Duration\n(time at site before switching)", fontsize=10, fontweight="bold")
    ax_visit.legend(fontsize=8)
    ax_visit.grid(True, alpha=0.3, axis="y")
    fig_visit.tight_layout()
    figures["visit_duration"] = (fig_visit, ax_visit)

    # ========== DWELL TIME FIGURE ==========
    fig_dwell, ax_dwell = plt.subplots(figsize=small_figsize, dpi=cfg.FIGURE_DPI)
    ax_dwell.hist(env_dwell_times, bins=30, color="#E67E22", alpha=0.7, edgecolor="black")
    ax_dwell.axvline(np.mean(env_dwell_times), color="red", linestyle="--", linewidth=2,
                     label=f"Mean: {np.mean(env_dwell_times):.1f}")
    ax_dwell.set_xlabel("Dwell Time (attempts)", fontsize=cfg.FONT_SIZE_LABEL)
    ax_dwell.set_ylabel("Frequency", fontsize=cfg.FONT_SIZE_LABEL)
    ax_dwell.set_title("Environment Dwell Time\n(site remains active)", fontsize=10, fontweight="bold")
    ax_dwell.legend(fontsize=8)
    ax_dwell.grid(True, alpha=0.3, axis="y")
    fig_dwell.tight_layout()
    figures["dwell_time"] = (fig_dwell, ax_dwell)

    # ========== FAILURE-TO-REWARD RATIO FIGURE ==========
    fig_fail, ax_fail = plt.subplots(figsize=small_figsize, dpi=cfg.FIGURE_DPI)
    if len(failure_reward_ratios) > 0:
        # Cap ratios at 10 for visualization
        capped_ratios = [min(r, 10) for r in failure_reward_ratios]
        ax_fail.hist(capped_ratios, bins=30, color="#9B59B6", alpha=0.7, edgecolor="black")
        ax_fail.axvline(np.mean(failure_reward_ratios), color="red", linestyle="--", linewidth=2,
                        label=f"Mean: {np.mean(failure_reward_ratios):.2f}")
        ax_fail.set_xlabel("Failures / Rewards (capped at 10)", fontsize=cfg.FONT_SIZE_LABEL)
        ax_fail.set_ylabel("Frequency", fontsize=cfg.FONT_SIZE_LABEL)
        ax_fail.set_title("Failure-to-Reward Ratio\n(per visit)", fontsize=10, fontweight="bold")
        ax_fail.legend(fontsize=8)
        ax_fail.grid(True, alpha=0.3, axis="y")
    fig_fail.tight_layout()
    figures["failure_reward_ratio"] = (fig_fail, ax_fail)

    # ========== REWARD RATE FIGURE ==========
    fig_rate, ax_rate = plt.subplots(figsize=small_figsize, dpi=cfg.FIGURE_DPI)
    ax_rate.hist(reward_rates, bins=20, color="#27AE60", alpha=0.7, edgecolor="black")
    ax_rate.axvline(mean_reward_rate, color="red", linestyle="--", linewidth=2,
                    label=f"Mean: {mean_reward_rate:.3f}")
    ax_rate.set_xlabel("Reward Rate", fontsize=cfg.FONT_SIZE_LABEL)
    ax_rate.set_ylabel("Frequency", fontsize=cfg.FONT_SIZE_LABEL)
    ax_rate.set_title("Reward Rate Distribution\n(across runs)", fontsize=10, fontweight="bold")
    ax_rate.legend(fontsize=8)
    ax_rate.grid(True, alpha=0.3, axis="y")
    fig_rate.tight_layout()
    figures["reward_rate"] = (fig_rate, ax_rate)

    # ========== CUMULATIVE REWARD FIGURE ==========
    fig_cumul, ax_cumul = plt.subplots(figsize=default_figsize, dpi=cfg.FIGURE_DPI)
    cumulative_rewards = np.cumsum(all_rewards, axis=1)
    mean_cumulative = cumulative_rewards.mean(axis=0)
    std_cumulative = cumulative_rewards.std(axis=0)
    attempts_range = np.arange(n_attempts)

    ax_cumul.plot(attempts_range, mean_cumulative, color="#27AE60", linewidth=2, label="Mean")
    ax_cumul.fill_between(
        attempts_range,
        mean_cumulative - std_cumulative,
        mean_cumulative + std_cumulative,
        alpha=0.3,
        color="#27AE60",
        label="+/- 1 SD",
    )
    ax_cumul.set_xlabel("Attempt", fontsize=cfg.FONT_SIZE_LABEL)
    ax_cumul.set_ylabel("Cumulative Rewards", fontsize=cfg.FONT_SIZE_LABEL)
    ax_cumul.set_title("Cumulative Reward Trajectory", fontsize=cfg.FONT_SIZE_TITLE, fontweight="bold")
    ax_cumul.legend(fontsize=8)
    ax_cumul.grid(True, alpha=0.3)
    fig_cumul.tight_layout()
    figures["cumulative_reward"] = (fig_cumul, ax_cumul)

    # ========== SITE FREQUENCY FIGURE ==========
    fig_freq, ax_freq = plt.subplots(figsize=small_figsize, dpi=cfg.FIGURE_DPI)
    site_visits = np.zeros(env.n_sites)
    for history in all_histories:
        for site in range(env.n_sites):
            site_visits[site] += (history["attempt"] == site).sum()
    site_visits = site_visits / (n_runs * n_attempts)

    ax_freq.bar(range(env.n_sites), site_visits, color="#3498DB", alpha=0.7, edgecolor="black", width=0.6)
    ax_freq.axhline(1.0 / env.n_sites, color="red", linestyle="--", linewidth=1, alpha=0.5,
                    label=f"Uniform: {1.0/env.n_sites:.3f}")
    ax_freq.set_xlabel("Site", fontsize=cfg.FONT_SIZE_LABEL)
    ax_freq.set_ylabel("Visit Frequency", fontsize=cfg.FONT_SIZE_LABEL)
    ax_freq.set_title("Agent Site Selection Frequency", fontsize=cfg.FONT_SIZE_TITLE, fontweight="bold")
    ax_freq.set_xticks(range(env.n_sites))
    ax_freq.legend(fontsize=8)
    ax_freq.grid(True, alpha=0.3, axis="y")
    fig_freq.tight_layout()
    figures["site_frequency"] = (fig_freq, ax_freq)

    print(f"Complete! Mean reward rate: {mean_reward_rate:.4f} +/- {std_reward_rate:.4f}")
    print(f"Mean agent visit duration: {np.mean(agent_visit_durations):.2f} attempts")
    print(f"Mean failure-to-reward ratio: {np.mean(failure_reward_ratios):.3f}" if failure_reward_ratios else "")

    return figures


def plot_emission_grid(
    env: RestlessBanditEnv,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    **kwargs,
) -> tuple[Figure, Axes]:
    """Visualize emission probability structure of a RestlessBanditEnv.

    Each hidden state defines a Bernoulli reward distribution at each site.
    For state s (site s active):
    - Site s: P(reward=1) = p_active (high)
    - Sites j ≠ s: P(reward=1) = p_inactive (low)

    Creates an n×n heatmap where:
    - Rows: States (which site is active)
    - Columns: Sites
    - Cell values: P(reward=1 | state, site)

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment to visualize.
    ax : Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    figsize : tuple or None
        Figure size. If None, uses config default.
    title : str or None
        Plot title. If None, auto-generates.
    **kwargs
        Additional keyword arguments:
        - cmap: Colormap (default: "YlOrRd")
        - annotate: Whether to show probability values in cells (default: True)

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import plot_emission_grid
    >>> env = RestlessBanditEnv(n_sites=4, p_active=0.8, p_inactive=0.1)
    >>> fig, ax = plot_emission_grid(env)
    >>> plt.show()
    """
    _check_bandit_env(env)

    n_sites = env.n_sites
    p_active = env.p_active
    p_inactive = env.p_inactive

    # Build emission probability matrix
    # E[i,j] = P(reward=1 | state=i, site=j)
    emission_matrix = np.full((n_sites, n_sites), p_inactive)
    np.fill_diagonal(emission_matrix, p_active)

    # Get configuration
    cmap = kwargs.get("cmap", "YlOrRd")
    annotate = kwargs.get("annotate", True)
    figsize = figsize or cfg.FIGURE_SIZE

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=cfg.FIGURE_DPI)
    else:
        fig = ax.figure

    # Plot heatmap
    im = ax.imshow(
        emission_matrix,
        cmap=cmap,
        aspect="equal",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("P(reward=1)", fontsize=cfg.FONT_SIZE_LABEL)

    # Annotate cells with probability values
    if annotate:
        for i in range(n_sites):
            for j in range(n_sites):
                value = emission_matrix[i, j]
                # Use white text on dark cells, black on light
                text_color = "white" if value > 0.5 else "black"
                ax.text(
                    j, i, f"{value:.2f}",
                    ha="center", va="center",
                    fontsize=8, color=text_color,
                )

    # Axis labels and ticks
    ax.set_xticks(range(n_sites))
    ax.set_yticks(range(n_sites))
    ax.set_xticklabels(range(n_sites), fontsize=cfg.FONT_SIZE_TICK)
    ax.set_yticklabels(range(n_sites), fontsize=cfg.FONT_SIZE_TICK)
    ax.set_xlabel("Site", fontsize=cfg.FONT_SIZE_LABEL)
    ax.set_ylabel("State (active site)", fontsize=cfg.FONT_SIZE_LABEL)

    # Title
    if title is None:
        title = f"Emission Probabilities (p_active={p_active}, p_inactive={p_inactive})"
    ax.set_title(title, fontsize=cfg.FONT_SIZE_TITLE)

    return fig, ax
