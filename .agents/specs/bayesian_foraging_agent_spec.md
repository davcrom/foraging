# BayesianForagingAgent Specification v1.1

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
| `x_decay` | float | 1.0 | Evidence decay at non-visited sites [0, 1] |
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

### Core Algorithm
- [x] AC1: x updates via INTEGRATE-AND-RESET
- [x] AC2: pseudo_counts = exp(-x/τ), always positive for all real x
- [x] AC3: α = α₀ + pseudo_counts, π = α/Σα sums to 1
- [x] AC4: belief = E[T].T @ π_posterior
- [x] AC5: act() samples from belief^(1/β) normalized
- [x] AC6: T_α[:, j] += π_previous on reward only (failures do not update T_α)
- [x] AC7: expected_T rows sum to 1
- [x] AC8: Integrates with RestlessBanditEnv
- [x] AC9: State serialization round-trips

### Parameter Validation
- [x] AC10: tau > 0 required; ValueError if tau <= 0
- [x] AC11: alpha_0 > 0 required; ValueError if alpha_0 <= 0
- [x] AC12: T_alpha_0 > 0 required; ValueError if T_alpha_0 <= 0
- [x] AC13: x_decay ∈ [0, 1] required; ValueError otherwise

### Temperature Edge Cases
- [x] AC14: beta=0 produces greedy selection (argmax of belief)
- [x] AC15: Small beta values produce valid probabilities (no NaN/inf)
- [x] AC16: Beliefs with zeros handled gracefully in act()

### Evidence Decay
- [x] AC17: x_decay < 1 causes evidence decay at non-visited sites each step
- [x] AC18: x_decay=1 means no decay (default behavior)

### Order of Operations
- [x] AC19: _pi_previous holds belief from before current observation
- [x] AC20: Initial belief is uniform when x initialized to zeros
- [x] AC21: reset() restores uniform belief

## Files

```
src/foraging/agents/base.py      # BaseForagingAgent
src/foraging/agents/bayesian.py  # BayesianForagingAgent
tests/unit/agents/test_bayesian_agent.py
```
