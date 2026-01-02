# Technical Specification: Restless Multi-Armed Bandit Environment

**Version**: 1.1
**Author**: Researcher
**Date**: 2026-01-02
**Status**: Approved

---

## Overview

A restless multi-armed bandit environment modeled as a Hidden Markov Model (HMM) with:
- **Hidden state**: Which site(s) are currently active (rewarding)
- **Transition dynamics**: Structured transition matrix governing site activation changes
- **Emissions**: Bernoulli rewards based on whether the selected site is active

**Time unit**: The **attempt** is the fundamental unit of time. State transitions occur after each attempt.

### Foraging Terminology Mapping

| Standard Bandit Term | Foraging Term | Variable Name |
|---------------------|---------------|---------------|
| Arm | Site | `site` |
| Arm pull | Attempt | `attempt` |
| Consecutive pulls of same arm | Visit | `visit` |
| Number of arms | Number of sites | `n_sites` |
| Active arm | Active site | `active_site` |

---

## Mathematical Model

### State Space

- **Hidden state** sₜ ∈ {0, 1, ..., n_sites−1}: Index of the currently active site
- **Observable state**: Only the reward rₜ ∈ {0, 1} from the selected site

### Emission Model (Bernoulli)

For an attempt at site aₜ at time t:

```
P(rₜ = 1 | aₜ, sₜ) = p_active     if aₜ = sₜ
                   = p_inactive   if aₜ ≠ sₜ
```

Where:
- p_active: Reward probability at the active site (default: 0.8)
- p_inactive: Reward probability at inactive sites (default: 0.0)

### Transition Model

The active site transitions according to a Markov chain with transition matrix T **after each attempt**:

```
P(sₜ₊₁ = j | sₜ = i) = Tᵢⱼ
```

Transitions are evaluated after the reward is generated but before the next attempt.

#### Predefined Transition Structures

1. **"uniform"**: Equal probability of transitioning to any other site
   - Tᵢⱼ = (1 − p_stay) / (n_sites − 1) for i ≠ j
   - Tᵢᵢ = p_stay

2. **"cyclic"**: Deterministic cycling through sites in order
   - Tᵢ₍ᵢ₊₁₎ mod n = 1

3. **"random_walk"**: Higher probability of adjacent sites (for ordered sites)
   - Tᵢᵢ = p_stay
   - Tᵢ₍ᵢ±₁₎ = (1 − p_stay) / 2

4. **"sticky"**: High self-transition probability with uniform other transitions
   - Same as "uniform" but with higher default p_stay

### Maximum Active Duration (Forced Switching)

- Parameter `max_active_duration`: Maximum consecutive attempts that a site can remain active
- When active site has been active for `max_active_duration` attempts, it must transition to a different site
- Set to `None` to disable

---

## Class Design

### Class: `RestlessBanditEnv`

```python
class RestlessBanditEnv:
    """
    A restless multi-armed bandit environment with HMM dynamics.

    Models a foraging task where one site is active at a time,
    with structured transitions between active sites.
    """
```

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_sites` | `int` | 2 | Number of foraging sites (arms) |
| `reward_dist` | `str` | "bernoulli" | Reward distribution type (currently only "bernoulli") |
| `p_active` | `float` | 0.8 | Reward probability at active site |
| `p_inactive` | `float` | 0.0 | Reward probability at inactive sites |
| `transition_matrix` | `np.ndarray \| str` | "uniform" | Transition matrix or preset name |
| `p_stay` | `float` | 0.8 | Self-transition probability (for presets) |
| `max_active_duration` | `int \| None` | None | Max attempts before forced switch |
| `initial_site` | `int \| str` | "random" | Starting active site ("random" or index) |
| `seed` | `int \| None` | None | Random seed for reproducibility |

### Properties (Read-Only)

| Property | Type | Description |
|----------|------|-------------|
| `n_sites` | `int` | Number of sites |
| `reward_dist` | `str` | Reward distribution type |
| `active_site` | `int` | Currently active site index |
| `n_attempts` | `int` | Total attempts made (0-indexed) |
| `active_duration` | `int` | Attempts since active site last changed |
| `last_site` | `int \| None` | Site selected in last attempt (None if no attempts) |
| `last_reward` | `int \| None` | Reward from last attempt (None if no attempts) |
| `visit_length` | `int` | Consecutive attempts at current site (resets on site switch) |
| `transition_matrix` | `np.ndarray` | The transition matrix |
| `history` | `pd.DataFrame` | Full history (see below) |

### History DataFrame

The `history` property returns a pandas DataFrame with columns:
- `attempt`: sites attempted
- `reward`: rewards received
- `active_site`: which site was active at each attempt
- `visit_length`: visit length at each attempt

### Methods

#### `reset(seed: int | None = None) -> None`
Reset environment to initial state. Optionally set new seed.

#### `step(site: int) -> tuple[int, dict]`
Execute one attempt.
- **Input**: `site` - Index of site to attempt
- **Returns**: `(reward, info)` where:
  - `reward`: 0 or 1
  - `info`: `{"active_site": int, "site_switched": bool, "visit_length": int}`
- **Sequence**:
  1. Generate reward based on current active site
  2. Update visit tracking
  3. Record to history
  4. Execute state transition
  5. Return reward and info

#### `generate_world(n_attempts: int) -> pd.DataFrame`
Pre-generate the latent world state independent of agent choices.
- **Input**: `n_attempts` - Number of attempts to generate
- **Returns**: DataFrame with columns:
  - `active_site`: which site was active at each attempt
  - `reward_0`, `reward_1`, ...: pre-sampled reward for each site
- **Use cases**:
  - Ground truth for model fitting
  - Counterfactual analysis
  - Testing multiple policies on same environment realization

#### `_transition() -> None` (private)
Execute one state transition according to transition matrix.

#### `_force_transition() -> None` (private)
Force transition to a different site (used when max_active_duration exceeded).

---

## Simulation Utility

The `simulate_session` function in `foraging.utils` provides agent-environment interaction:

```python
from foraging.utils import simulate_session

simulate_session(env, n_attempts, policy=None, reset=True) -> pd.DataFrame
```

- **env**: The environment to simulate
- **n_attempts**: Number of attempts
- **policy**: Optional callable `policy(env) -> int`. If None, random uniform.
- **reset**: Whether to reset environment first (default: True)
- **Returns**: Environment history DataFrame

---

## Design Considerations for Future Extension

### Multiple Active Sites

The current design restricts to one active site but is structured for extension:

1. **State representation**: Currently `active_site: int`, future `active_sites: np.ndarray[bool]`
2. **Transition logic**: Isolated in `_transition()` method
3. **Reward calculation**: Can be extended to handle multiple active sites
4. **Suggested future parameter**: `n_active: int = 1` to control number of simultaneously active sites

---

## File Locations

- `src/foraging/environments/base.py` - Base class with shared functionality
- `src/foraging/environments/restless_bandit.py` - RestlessBanditEnv implementation
- `src/foraging/utils/simulation.py` - simulate_session utility function

### Class Hierarchy

`RestlessBanditEnv` inherits from `BaseForagingEnv`, which provides:
- Common tracking attributes (n_attempts, last_site, last_reward, visit_length)
- History tracking as pandas DataFrame

### Design Principle

Environment classes generate the world state; simulation utilities run policies through them. This separation enables:
- Counterfactual analysis with `generate_world()`
- Flexible policy testing with `simulate_session()`

---

## Dependencies

- `numpy`: Array operations, random number generation
- `pandas`: History DataFrame
- `typing`: Type hints (stdlib)

No dependencies beyond core data science toolkit.

---

## Acceptance Criteria

1. Environment correctly generates Bernoulli rewards based on active site
2. Transitions follow specified transition matrix and occur after each attempt
3. Forced switching occurs at max_active_duration (to a different site)
4. Predefined transition structures produce correct matrices
5. `generate_session()` produces reproducible results with same seed
6. All properties return correct current state
7. Visit tracking accurately counts consecutive attempts at same site
8. History tracking is accurate and complete

---

**AGENT**: Researcher
**STATUS**: ✅ Approved
**NEXT**: Test Designer designs functional tests
