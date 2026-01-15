"""Environment Configuration Visualization Script.

Visualizes a RestlessBanditEnv configuration with separate figures for:
1. Reward delivery matrix over trials (trials × sites, green = reward delivered)
2. Transition matrix structure
3. Emission probability grid (p_active/p_inactive for all sites in each state)

Configuration variables are at the top of the script for easy modification.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
plt.ion()

from foraging.environments import RestlessBanditEnv

# ============================================================================
# CONFIGURATION - Edit these values to customize the environment
# ============================================================================

N_SITES = 8
N_TRIALS = 500
SEED = 42

# Reward probabilities (Bernoulli emission parameters)
P_ACTIVE = 1.0     # P(reward=1) at active site (high)
P_INACTIVE = 0.0    # P(reward=1) at inactive sites (low)

# Transition structure: two linked subsets
# Subset A: sites 0, 1, 2, 3
# Subset B: sites 4, 5, 6, 7
P_STAY = 0.7           # Self-transition probability (sticky diagonal)
P_WITHIN_SUBSET = 0.275  # Total probability of transitioning within subset (distributed)
P_CROSS_SUBSET = 0.025   # Total probability of crossing to other subset (distributed)

# Output settings
SAVE_FIGURES = True
OUTPUT_PREFIX = "env_config"
SHOW_FIGURES = True

# Visualization options
LOG_TRANSITION = True  # Plot log transition probabilities to reveal structure
POLYGON_STATE = 0      # Which state to display in the polygon figure

# ============================================================================
# END CONFIGURATION
# ============================================================================


def build_transition_matrix(
    n_sites: int,
    p_stay: float,
    p_within_subset: float,
    p_cross_subset: float,
) -> np.ndarray:
    """Build sparse transition matrix with two linked subsets.

    Creates an n_sites × n_sites transition matrix where:
    - Diagonal: p_stay (high self-transition probability)
    - Within subset: p_within_subset distributed among other sites in same subset
    - Cross subset: p_cross_subset distributed among sites in other subset

    Parameters
    ----------
    n_sites : int
        Total number of sites (must be even for two equal subsets).
    p_stay : float
        Self-transition probability.
    p_within_subset : float
        Total probability of transitioning to another site in same subset.
    p_cross_subset : float
        Total probability of transitioning to a site in the other subset.

    Returns
    -------
    np.ndarray
        Transition matrix of shape (n_sites, n_sites) with rows summing to 1.
    """
    assert n_sites % 2 == 0, "n_sites must be even for two equal subsets"
    assert np.isclose(p_stay + p_within_subset + p_cross_subset, 1.0), \
        "Probabilities must sum to 1.0"

    half = n_sites // 2
    subset_a = set(range(half))           # Sites 0, 1, 2, 3
    subset_b = set(range(half, n_sites))  # Sites 4, 5, 6, 7

    T = np.zeros((n_sites, n_sites))

    for i in range(n_sites):
        # Self-transition
        T[i, i] = p_stay

        # Determine which subset this site belongs to
        if i in subset_a:
            same_subset = subset_a - {i}
            other_subset = subset_b
        else:
            same_subset = subset_b - {i}
            other_subset = subset_a

        # Within-subset transitions (distributed equally)
        n_same = len(same_subset)
        for j in same_subset:
            T[i, j] = p_within_subset / n_same

        # Cross-subset transitions (distributed equally)
        n_other = len(other_subset)
        for j in other_subset:
            T[i, j] = p_cross_subset / n_other

    return T


def plot_reward_delivery(world, n_sites: int):
    """Plot reward delivery matrix showing rewards over trials.

    White cells = no reward, green cells = reward delivered.
    Trials in rows (vertical), sites in columns.

    Parameters
    ----------
    world : pd.DataFrame
        World state from env.generate_world().
    n_sites : int
        Number of sites.

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    """
    n_trials = len(world)

    # Build reward matrix: 1 where reward delivered, 0 otherwise
    reward_matrix = np.zeros((n_trials, n_sites))
    for t in range(n_trials):
        for site in range(n_sites):
            reward_matrix[t, site] = world.loc[t, f"reward_{site}"]

    # Create figure - vertical orientation (tall but narrow)
    fig_height = max(6, n_trials / 120)
    fig, ax = plt.subplots(figsize=(3, fig_height), dpi=100)

    # Colormap: white (0) to green (1)
    cmap = mcolors.LinearSegmentedColormap.from_list("white_green", ["white", "green"])

    im = ax.imshow(
        reward_matrix,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )

    ax.set_xlabel("Site", fontsize=14)
    ax.set_ylabel("Trial", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Reward Delivery", fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig, ax


def plot_transition_matrix(T, log_scale=False):
    """Plot transition matrix as heatmap.

    Colormap departs from white at p=0.

    Parameters
    ----------
    T : np.ndarray
        Transition matrix.
    log_scale : bool
        If True, plot log probabilities to reveal structure.

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    """
    n_sites = T.shape[0]

    fig, ax = plt.subplots(figsize=(2, 1.75), dpi=100)

    # Colormap: white at 0, blue at 1
    cmap = mcolors.LinearSegmentedColormap.from_list("white_blue", ["white", "steelblue"])

    if log_scale:
        # Use log scale, handle zeros by setting a floor
        T_plot = np.log10(np.maximum(T, 1e-10))
        vmin, vmax = T_plot.min(), 0  # log(1) = 0 is max
        im = ax.imshow(T_plot, cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label("P(transition)", fontsize=12)
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f"$10^{{{round(vmin)}}}$", "$10^0$"])
        title = "Transition Matrix"
    else:
        im = ax.imshow(T, cmap=cmap, aspect="equal", vmin=0, vmax=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label("P(transition)", fontsize=12)
        cbar.set_ticks([0, 1])
        title = "Transition Matrix"

    ax.set_xlabel("To Site", fontsize=14)
    ax.set_ylabel("From Site", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig, ax


def plot_emission_grid(env):
    """Plot emission probability grid.

    Shows P(reward=1) for each site in each state.
    Colormap departs from white at p=0.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment.

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    """
    n_sites = env.n_sites
    p_active = env.p_active
    p_inactive = env.p_inactive

    # Build emission probability matrix
    emission_matrix = np.full((n_sites, n_sites), p_inactive)
    np.fill_diagonal(emission_matrix, p_active)

    fig, ax = plt.subplots(figsize=(2, 1.75), dpi=100)

    # Colormap: white at 0, orange/red at 1
    cmap = mcolors.LinearSegmentedColormap.from_list("white_orange", ["white", "orangered"])

    im = ax.imshow(
        emission_matrix,
        cmap=cmap,
        aspect="equal",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Site", fontsize=14)
    ax.set_ylabel("State", fontsize=14)
    ax.set_title("Emission Probabilities", fontsize=14, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("P(reward)", fontsize=12)
    cbar.set_ticks([0, 1])

    fig.tight_layout()
    return fig, ax


def plot_state_polygon(env, state: int):
    """Plot environment state as a polygon with reward probabilities.

    Each vertex represents a site, with fill color indicating P(reward=1)
    for that site in the given state. Text beside each site shows the
    reward distribution.

    Parameters
    ----------
    env : RestlessBanditEnv
        The environment.
    state : int
        Which state to display (0 to n_sites-1).

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    """
    from matplotlib.patches import Polygon, Circle

    n_sites = env.n_sites
    p_active = env.p_active
    p_inactive = env.p_inactive

    fig, ax = plt.subplots(figsize=(2, 2), dpi=100)

    # Calculate vertex positions (regular polygon)
    radius = 1.0
    angles = np.linspace(0, 2 * np.pi, n_sites, endpoint=False)
    # Rotate so site 0 is at top
    angles = angles - np.pi / 2
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)

    # Draw polygon edges
    polygon_verts = np.column_stack([x, y])
    polygon = Polygon(
        polygon_verts,
        closed=True,
        fill=False,
        edgecolor="gray",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(polygon)

    # Colormap: white (0) to green (1)
    cmap = mcolors.LinearSegmentedColormap.from_list("white_green", ["white", "green"])

    # Draw sites as circles with fill based on reward probability
    for i in range(n_sites):
        # Get reward probability for this site in the given state
        p_reward = p_active if i == state else p_inactive

        # Draw circle
        circle = Circle(
            (x[i], y[i]),
            radius=0.12,
            facecolor=cmap(p_reward),
            edgecolor="black",
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(circle)

        # Add reward distribution text beside active sites only
        if p_reward > 0:
            # Position text further out from center
            text_radius = 1.45
            text_x = text_radius * np.cos(angles[i])
            text_y = text_radius * np.sin(angles[i])

            # Format probability nicely
            if p_reward == 1:
                p_str = "1"
            else:
                p_str = f"{p_reward:.1f}"

            ax.text(
                text_x, text_y,
                f"P(reward) ~ Bernoulli({p_str})",
                ha="center", va="center",
                fontsize=9,
                zorder=5,
            )

    # Set axis properties
    margin = 0.8
    ax.set_xlim(-radius - margin, radius + margin)
    ax.set_ylim(-radius - margin, radius + margin)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Environment state {state}", fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig, ax


def main():
    """Main function to create and display the visualizations."""
    print(f"Building environment with {N_SITES} sites...")
    print(f"  Subset A: sites 0-{N_SITES//2 - 1}")
    print(f"  Subset B: sites {N_SITES//2}-{N_SITES - 1}")
    print(f"  p_stay={P_STAY}, p_within={P_WITHIN_SUBSET}, p_cross={P_CROSS_SUBSET}")

    # Build custom transition matrix
    T = build_transition_matrix(N_SITES, P_STAY, P_WITHIN_SUBSET, P_CROSS_SUBSET)

    # Verify row sums
    row_sums = T.sum(axis=1)
    assert np.allclose(row_sums, 1.0), f"Row sums not 1.0: {row_sums}"
    print(f"  Transition matrix built (row sums verified)")

    # Create environment
    env = RestlessBanditEnv(
        n_sites=N_SITES,
        p_active=P_ACTIVE,
        p_inactive=P_INACTIVE,
        transition_matrix=T,
        seed=SEED,
    )

    # Generate world state
    print(f"Generating {N_TRIALS} trials...")
    world = env.generate_world(N_TRIALS)

    # Create separate figures
    figures = {}

    print("Creating reward delivery plot...")
    fig1, ax1 = plot_reward_delivery(world, N_SITES)
    figures["reward_delivery"] = fig1

    print("Creating transition matrix plot...")
    fig2, ax2 = plot_transition_matrix(T, log_scale=LOG_TRANSITION)
    figures["transition_matrix"] = fig2

    print("Creating emission grid plot...")
    fig3, ax3 = plot_emission_grid(env)
    figures["emission_grid"] = fig3

    print(f"Creating state polygon plot (state {POLYGON_STATE})...")
    fig4, ax4 = plot_state_polygon(env, POLYGON_STATE)
    figures["state_polygon"] = fig4

    if SAVE_FIGURES:
        for name, fig in figures.items():
            filepath = f"{OUTPUT_PREFIX}_{name}.png"
            print(f"Saving {filepath}...")
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
        print("Done saving figures!")

    if SHOW_FIGURES:
        plt.ioff()
        plt.show(block=True)
    else:
        for fig in figures.values():
            plt.close(fig)

    print("\nEnvironment statistics:")
    print(f"  Active site transitions: {(world['active_site'].diff() != 0).sum() - 1}")
    active_counts = world["active_site"].value_counts().sort_index()
    print(f"  Active site distribution:")
    for site, count in active_counts.items():
        print(f"    Site {site}: {count} trials ({100*count/N_TRIALS:.1f}%)")


if __name__ == "__main__":
    main()
