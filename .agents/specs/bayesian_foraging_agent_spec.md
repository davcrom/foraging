# BayesianForagingAgent Specification v1.0

## Overview

Bayesian RL agent for hidden Markov restless bandit foraging. Two-level inference:
1. **Level 1**: Site activity belief via INTEGRATE-AND-RESET + Dirichlet
2. **Level 2**: Transition matrix via Dirichlet-Multinomial

## Algorithm

### Level 1: Site Activity Belief (4 steps)

```python
def observe(self, site: int, reward: int):
    # Step 1: INTEGRATE-AND-RESET at visited site
    if reward:
        self.x[site] = self.g_reward * self.x[site] + self.c_reward
    else:
        self.x[site] = self.g_fail * self.x[site] + self.c_fail

    # Step 2: Transform to pseudo-counts
    pseudo_counts = np.exp(-self.x / self.tau)

    # Step 3: Dirichlet-Multinomial update
    alpha = self.alpha_0 + pseudo_counts
    pi_posterior = alpha / alpha.sum()

    # Step 4: Predict through transitions
    self.belief = self.expected_T.T @ pi_posterior

def act(self) -> int:
    # Temperature-controlled sampling
    p = self.belief ** (1 / self.beta)
    p = p / p.sum()
    return self._rng.choice(self.n_sites, p=p)
```

### Level 2: Transition Learning

```python
# Initialization
T_α = T_α₀ * np.ones((n_sites, n_sites))

# Update on reward at site j
T_α[:, j] += π_previous

# Expected T
expected_T[i, :] = T_α[i, :] / T_α[i, :].sum()
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_sites` | int | required | Number of foraging sites |
| `g_reward` | float | 0.0 | Gain on reward (0=reset) |
| `g_fail` | float | 1.0 | Gain on failure (1=accumulate) |
| `c_reward` | float | 0.0 | Evidence contribution from reward |
| `c_fail` | float | 1.0 | Evidence contribution from failure |
| `tau` | float | 1.0 | Evidence temperature |
| `alpha_0` | float | 0.1 | Dirichlet prior (sparseness) |
| `T_alpha_0` | float | 1.0 | Transition prior |
| `beta` | float | 1.0 | Decision temperature (0=greedy, 1=sample) |
| `seed` | int/None | None | Random seed |

## Interface

```python
class BayesianForagingAgent(BaseForagingAgent):
    # Properties
    x: np.ndarray           # Evidence vector
    belief: np.ndarray      # Site activity belief
    T_alpha: np.ndarray     # Transition Dirichlet params
    expected_T: np.ndarray  # E[T]

    # Methods
    reset() → None
    observe(site: int, reward: int) → None
    act() → int
    get_state() → dict
    set_state(state: dict) → None
    sample_T() → np.ndarray
```

## Acceptance Criteria

- [ ] AC1: x updates via INTEGRATE-AND-RESET
- [ ] AC2: pseudo_counts = exp(-x/τ), always positive
- [ ] AC3: α = α₀ + pseudo_counts, π = α/Σα sums to 1
- [ ] AC4: belief = E[T].T @ π_posterior
- [ ] AC5: act() samples from belief^(1/β) normalized
- [ ] AC6: T_α[:, j] += π_previous on reward
- [ ] AC7: expected_T rows sum to 1
- [ ] AC8: Integrates with RestlessBanditEnv
- [ ] AC9: State serialization round-trips

## Files

```
src/foraging/agents/base.py      # BaseForagingAgent
src/foraging/agents/bayesian.py  # BayesianForagingAgent
tests/unit/agents/test_bayesian_agent.py
```
