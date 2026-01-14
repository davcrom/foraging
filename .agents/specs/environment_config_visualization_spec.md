# Technical Specification: Environment Configuration Visualization

**Version**: 1.0
**Author**: Researcher
**Date**: 2026-01-14
**Status**: Draft

---

## Overview

This specification covers:
1. A new visualization function `plot_emission_grid()` for displaying emission probabilities across states
2. A script `scripts/plot_environment_config.py` for visualizing environment configurations

The goal is to provide clear visualization of environment structure including:
- Reward delivery over trials (active site trajectory)
- Transition matrix structure
- Emission probabilities (p_active/p_inactive) for all sites in each hidden state

---

## Module Addition: `plot_emission_grid()`

### Function Signature

```python
def plot_emission_grid(
    env: RestlessBanditEnv,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    **kwargs,
) -> tuple[Figure, Axes]:
```

### Purpose

Visualize the emission probability structure of a RestlessBanditEnv. Each hidden state defines a Bernoulli reward distribution at each site:

**State definition**: Each state s ∈ {0, 1, ..., n_sites−1} specifies:
- Site s (active): Bernoulli(p_active) → high P(reward=1)
- Sites j ≠ s (inactive): Bernoulli(p_inactive) → high P(reward=0), low P(reward=1)

This creates an n×n grid showing:
- Rows: States (which site is active)
- Columns: Sites
- Cell values: P(reward=1 | state, site) — the emission probability

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `env` | `RestlessBanditEnv` | required | Environment to visualize |
| `ax` | `Axes` | None | Matplotlib axes. Creates new if None |
| `figsize` | `tuple` | None | Figure size. Uses config default if None |
| `title` | `str` | None | Plot title. Auto-generates if None |
| `**kwargs` | dict | {} | Additional options: `cmap`, `annotate`, `colors` |

### Output

- Heatmap with states (active site index) on y-axis, sites on x-axis
- Color intensity indicates P(reward=1) at each site for each state
- Optional cell annotations showing exact probabilities
- Colorbar showing probability scale [0, 1]

### Implementation Notes

The emission probability matrix E where E[i,j] = P(reward=1 | active_site=i, chosen_site=j):
- E[i,i] = p_active (diagonal) — active site has high reward probability
- E[i,j] = p_inactive for i ≠ j (off-diagonal) — inactive sites have low reward probability

For the default p_active=0.8, p_inactive=0.1, this shows:
- Diagonal cells: 0.8 (bright color) — high chance of reward at active site
- Off-diagonal cells: 0.1 (dim color) — low chance of reward at inactive sites

---

## Script: `plot_environment_config.py`

### Purpose

Standalone script to visualize a complete environment configuration with:
1. Editable configuration variables at top
2. Custom sparse transition matrix (two linked subsets of 4 sites)
3. 1000-trial simulation showing reward delivery
4. Comprehensive visualization panel

### Configuration Variables

```python
# ========== CONFIGURATION ==========
N_SITES = 8
N_TRIALS = 1000
SEED = 42

# Reward probabilities (Bernoulli emission parameters)
P_ACTIVE = 0.8      # P(reward=1) at active site
P_INACTIVE = 0.1    # P(reward=1) at inactive sites

# Transition structure: two linked subsets
# Subset A: sites 0, 1, 2, 3
# Subset B: sites 4, 5, 6, 7
P_STAY = 0.7           # Self-transition probability
P_WITHIN_SUBSET = 0.2  # Probability of transitioning within subset (distributed)
P_CROSS_SUBSET = 0.1   # Probability of crossing to other subset (distributed)
```

### Transition Matrix Structure

For 8 sites split into two subsets {0,1,2,3} and {4,5,6,7}:

```
From site i:
- P(stay at i) = P_STAY (high diagonal)
- P(go to j in same subset, j≠i) = P_WITHIN_SUBSET / 3
- P(go to k in other subset) = P_CROSS_SUBSET / 4

Each row sums to 1.0.
```

Example structure (conceptual):
```
        Site 0  1  2  3 | 4  5  6  7
From 0:  [0.7  0.067 0.067 0.067 | 0.025 0.025 0.025 0.025]
From 1:  [0.067 0.7  0.067 0.067 | 0.025 0.025 0.025 0.025]
...
From 4:  [0.025 0.025 0.025 0.025 | 0.7  0.067 0.067 0.067]
...
```

### Visualization Outputs

The script produces a multi-panel figure with:

#### Panel 1: Reward Delivery Matrix (trials × sites)
- Each row = one trial
- Each column = one site
- Color indicates active site at that trial
- Markers indicate reward delivery (where site was visited AND reward given)

#### Panel 2: Transition Matrix
- Heatmap of the 8×8 transition matrix
- Clear visual of block structure (two linked subsets)
- Colorbar showing probability scale

#### Panel 3: Emission Probability Grid
- 8×8 grid using `plot_emission_grid()` function
- Each cell shows P(reward=1) for a given state (row) and site (column)
- Diagonal (active sites): high values (p_active)
- Off-diagonal (inactive sites): low values (p_inactive)
- Annotated with probability values

### Script Flow

1. Load configuration from top of script
2. Build custom transition matrix programmatically
3. Create RestlessBanditEnv with custom matrix
4. Generate world state for N_TRIALS
5. Create figure with 3 panels
6. Save and/or display

---

## Acceptance Criteria

### `plot_emission_grid()` Function
1. **AC1**: Returns (Figure, Axes) tuple
2. **AC2**: Creates heatmap with n_sites rows and n_sites columns
3. **AC3**: Diagonal entries show p_active color intensity (high P(reward=1))
4. **AC4**: Off-diagonal entries show p_inactive color intensity (low P(reward=1))
5. **AC5**: Colorbar shows probability scale [0, 1]
6. **AC6**: Axis labels show state (row) and site (column) indices
7. **AC7**: Works with any n_sites ≥ 2
8. **AC8**: Respects provided ax parameter (doesn't create new figure)

### `plot_environment_config.py` Script
1. **AC9**: Configuration variables at top are clearly labeled and editable
2. **AC10**: Transition matrix has block structure with two 4-site subsets
3. **AC11**: Transition matrix rows sum to 1.0
4. **AC12**: Script runs without error for 1000 trials
5. **AC13**: Output figure contains all three panels
6. **AC14**: Reward delivery matrix shows correct active site progression
7. **AC15**: Transition matrix visualization shows clear block structure
8. **AC16**: Emission grid correctly shows p_active/p_inactive structure

---

## File Locations

- `src/foraging/utils/visualization.py` - add `plot_emission_grid()` function
- `scripts/plot_environment_config.py` - new analysis script

---

## Dependencies

No new dependencies. Uses:
- `numpy`: Array operations
- `matplotlib`: Visualization
- Existing foraging modules

---

**AGENT**: Researcher
**STATUS**: ✅ Approved and Implemented
**COMPLETED**: 2026-01-14
