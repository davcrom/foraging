"""Agent Session Visualization Script.

Visualizes a foraging agent interacting with a RestlessBanditEnv:
1. Session matrix showing choices, rewards, and omissions
2. Transition matrices: environment, agent initial, agent final

Configuration variables are at the top of the script for easy modification.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
plt.ion()

from foraging.environments import RestlessBanditEnv
from foraging.agents import BayesianForagingAgent

# ============================================================================
# CONFIGURATION - Edit these values to customize the session
# ============================================================================

N_SITES = 4
N_TRIALS = 10000
N_DISPLAY_TRIALS = 100  # Number of trials to show in session matrix
SEED_ENV = 42
SEED_AGENT = 43

# Reward probabilities (Bernoulli emission parameters)
P_ACTIVE = 1.0      # P(reward=1) at active site (high)
P_INACTIVE = 0.0    # P(reward=1) at inactive sites (low)

# Transition structure: two linked subsets
# Subset A: sites 0, 1
# Subset B: sites 2, 3
P_STAY = 0.9           # Self-transition probability (sticky diagonal)
P_WITHIN_SUBSET = 0.08 # Total probability of transitioning within subset
P_CROSS_SUBSET = 0.02  # Total probability of crossing to other subset

# Agent parameters
DECAY = 0.8
G_REWARD = DECAY                      # Evidence gain on reward (1=accumulate, 0=reset)
C_REWARD = 1.0                      # Evidence increment on reward
G_FAIL = DECAY                        # Evidence gain on failure
C_FAIL = -1.0                        # Evidence increment on failure
ALPHA_0 = 0.1                       # Dirichlet prior concentration
T_ALPHA_0 = 0.1                     # Transition prior concentration
T_DECAY = 0.95                       # Transition evidence decay rate [0, 1]
BETA = 0.8                          # Softmax temperature (0=greedy, >1=explore)
THOMPSON_SAMPLING_BELIEF = True     # Sample π ~ Dirichlet(α) vs use E[π]
THOMPSON_SAMPLING_TRANSITIONS = True  # Sample T ~ Dirichlet vs use E[T]
EVIDENCE_DECAY = DECAY                # Uniform decay rate for all evidence [0, 1]

# Output settings
SAVE_FIGURES = True
OUTPUT_PREFIX = "agent_session"
SHOW_FIGURES = True

# Visualization options
LOG_TRANSITION = False  # Plot log transition probabilities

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
    subset_a = set(range(half))
    subset_b = set(range(half, n_sites))

    T = np.zeros((n_sites, n_sites))

    for i in range(n_sites):
        T[i, i] = p_stay

        if i in subset_a:
            same_subset = subset_a - {i}
            other_subset = subset_b
        else:
            same_subset = subset_b - {i}
            other_subset = subset_a

        n_same = len(same_subset)
        for j in same_subset:
            T[i, j] = p_within_subset / n_same if n_same > 0 else 0

        n_other = len(other_subset)
        for j in other_subset:
            T[i, j] = p_cross_subset / n_other

    return T


def plot_session(choices, rewards, active_sites, n_sites: int, n_display: int):
    """Plot session matrix showing choices, rewards, and omissions.

    Parameters
    ----------
    choices : array-like
        Site chosen on each trial.
    rewards : array-like
        Reward (1) or omission (0) on each trial.
    active_sites : array-like
        Active site on each trial.
    n_sites : int
        Number of sites.
    n_display : int
        Number of trials to display.

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    ax : Axes
        Matplotlib axes.
    """
    n_trials = min(len(choices), n_display)

    # Create figure - vertical orientation (narrow)
    fig_height = max(6, n_trials / 80)
    fig, ax = plt.subplots(figsize=(2.67, fig_height), dpi=100)

    # Build active site matrix for background
    active_matrix = np.zeros((n_trials, n_sites))
    for t in range(n_trials):
        active_matrix[t, active_sites[t]] = 1

    # Colormap: white to green for active site background (matches env config)
    cmap_bg = mcolors.LinearSegmentedColormap.from_list("white_green", ["white", "green"])

    # Plot active site background
    # Explicit extent ensures cell (t, s) is centered at coordinates (s, t)
    ax.imshow(
        active_matrix,
        aspect="auto",
        cmap=cmap_bg,
        interpolation="nearest",
        vmin=0,
        vmax=1,
        origin="upper",
        extent=[-0.5, n_sites - 0.5, n_trials - 0.5, -0.5],
    )

    # Draw choice boxes (aligned with cell boundaries)
    for t in range(n_trials):
        site = choices[t]
        rect = Rectangle(
            (site - 0.5, t - 0.5),
            1.0, 1.0,
            fill=False,
            edgecolor="black",
            linewidth=2,
            zorder=3,
        )
        ax.add_patch(rect)

    # Draw reward/omission markers beside the matrix
    marker_x = n_sites + 0.3
    for t in range(n_trials):
        if rewards[t] == 1:
            # Green filled circle for reward
            ax.plot(
                marker_x, t,
                'o',
                markersize=6,
                color="green",
                markeredgecolor="green",
                zorder=4,
            )
        else:
            # Unfilled black circle for omission
            ax.plot(
                marker_x, t,
                'o',
                markersize=6,
                color="white",
                markeredgecolor="black",
                linewidth=1.5,
                zorder=4,
            )

    ax.set_xlabel("Site", fontsize=14)
    ax.set_ylabel("Trial", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, n_sites + 0.8)
    ax.set_ylim(n_trials - 0.5, -0.5)  # Match extent, y inverted for origin='upper'
    ax.set_title("Session", fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig, ax


def plot_transition_matrices(T_env, T_agent_init, T_agent_final, log_scale=False):
    """Plot three transition matrices side by side.

    Parameters
    ----------
    T_env : np.ndarray
        Environment transition matrix.
    T_agent_init : np.ndarray
        Agent's initial transition matrix.
    T_agent_final : np.ndarray
        Agent's final learned transition matrix.
    log_scale : bool
        If True, plot log probabilities.

    Returns
    -------
    fig : Figure
        Matplotlib figure.
    axes : array of Axes
        Matplotlib axes.
    """
    fig, axes = plt.subplots(1, 3, figsize=(6, 1.75), dpi=100)

    # Colormap: white at 0, blue at 1
    cmap = mcolors.LinearSegmentedColormap.from_list("white_blue", ["white", "steelblue"])

    titles = ["Environment", "Agent (initial)", "Agent (final)"]
    matrices = [T_env, T_agent_init, T_agent_final]

    for ax, T, title in zip(axes, matrices, titles):
        if log_scale:
            T_plot = np.log10(np.maximum(T, 1e-10))
            # Use consistent vmin across all matrices for comparison
            all_log = [np.log10(np.maximum(m, 1e-10)).min() for m in matrices]
            vmin, vmax = min(all_log), 0
            im = ax.imshow(T_plot, cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax)
        else:
            im = ax.imshow(T, cmap=cmap, aspect="equal", vmin=0, vmax=1)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("To", fontsize=12)
        ax.set_ylabel("From", fontsize=12)
        ax.set_title(title, fontsize=12, fontweight="bold")

    # Add single colorbar
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    if log_scale:
        cbar.set_label("P(transition)", fontsize=10)
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f"$10^{{{round(vmin)}}}$", "$10^0$"])
    else:
        cbar.set_label("P(transition)", fontsize=10)
        cbar.set_ticks([0, 1])

    fig.tight_layout()
    return fig, axes


def main():
    """Main function to run session and create visualizations."""
    print(f"Building environment with {N_SITES} sites...")
    print(f"  Subset A: sites 0-{N_SITES//2 - 1}")
    print(f"  Subset B: sites {N_SITES//2}-{N_SITES - 1}")
    print(f"  p_stay={P_STAY}, p_within={P_WITHIN_SUBSET}, p_cross={P_CROSS_SUBSET}")

    # Build custom transition matrix
    T_env = build_transition_matrix(N_SITES, P_STAY, P_WITHIN_SUBSET, P_CROSS_SUBSET)

    # Verify row sums
    row_sums = T_env.sum(axis=1)
    assert np.allclose(row_sums, 1.0), f"Row sums not 1.0: {row_sums}"
    print("  Transition matrix built (row sums verified)")

    # Create environment
    env = RestlessBanditEnv(
        n_sites=N_SITES,
        p_active=P_ACTIVE,
        p_inactive=P_INACTIVE,
        transition_matrix=T_env,
        seed=SEED_ENV,
    )

    # Create agent
    agent = BayesianForagingAgent(
        n_sites=N_SITES,
        g_reward=G_REWARD,
        c_reward=C_REWARD,
        g_fail=G_FAIL,
        c_fail=C_FAIL,
        alpha_0=ALPHA_0,
        T_alpha_0=T_ALPHA_0,
        T_decay=T_DECAY,
        beta=BETA,
        thompson_sampling_belief=THOMPSON_SAMPLING_BELIEF,
        thompson_sampling_transitions=THOMPSON_SAMPLING_TRANSITIONS,
        evidence_decay=EVIDENCE_DECAY,
        seed=SEED_AGENT,
    )

    # Store agent's initial transition matrix
    T_agent_init = agent.T_alpha / agent.T_alpha.sum(axis=1, keepdims=True)

    # Run session
    print(f"Running {N_TRIALS} trials...")
    choices = []
    rewards = []
    active_sites = []

    for t in range(N_TRIALS):
        site = agent.act()
        reward, info = env.step(site)
        agent.observe(site, reward)

        choices.append(site)
        rewards.append(reward)
        active_sites.append(info["active_site"])

    choices = np.array(choices)
    rewards = np.array(rewards)
    active_sites = np.array(active_sites)

    # Store agent's final transition matrix
    T_agent_final = agent.T_alpha / agent.T_alpha.sum(axis=1, keepdims=True)

    # Create figures
    figures = {}

    print(f"Creating session plot (last {N_DISPLAY_TRIALS} trials)...")
    # Show last N_DISPLAY_TRIALS
    start_idx = max(0, N_TRIALS - N_DISPLAY_TRIALS)
    fig1, ax1 = plot_session(
        choices[start_idx:],
        rewards[start_idx:],
        active_sites[start_idx:],
        N_SITES,
        N_DISPLAY_TRIALS,
    )
    figures["session"] = fig1

    print("Creating transition matrices plot...")
    fig2, axes2 = plot_transition_matrices(T_env, T_agent_init, T_agent_final, log_scale=LOG_TRANSITION)
    figures["transition_matrices"] = fig2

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

    # Print statistics
    print("\nSession statistics:")
    print(f"  Total rewards: {rewards.sum()}/{N_TRIALS} ({100*rewards.mean():.1f}%)")
    print(f"  Active site transitions: {(np.diff(active_sites) != 0).sum()}")
    print(f"  Agent site switches: {(np.diff(choices) != 0).sum()}")


if __name__ == "__main__":
    main()
