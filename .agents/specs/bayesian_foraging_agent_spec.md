# BayesianForagingAgent Specification v2.0

## Overview

Bayesian RL agent for hidden Markov restless bandit foraging using Dirichlet-Multinomial inference with integrate-and-reset evidence accumulation.

**Two-level inference:**
1. **Level 1**: Site activity belief via Dirichlet inference over evidence
2. **Level 2**: Transition dynamics via Dirichlet-Multinomial

**Key insight:** Rewards are informative about which site is currently active (assuming p_inactive ≈ 0). Failures are ambiguous. Integrate-and-reset allows flexible strategies from pure reward counting to reset-on-reward with forgetting.

## Algorithm

```python
def act(self) -> int:
    # Step 1: Apply uniform evidence decay to all sites
    if self.evidence_decay < 1.0:
        self.x *= self.evidence_decay

    # Step 2: Store current belief for transition learning
    self._pi_previous = self.belief.copy()

    # Step 3: Softmax action selection with temperature
    if self.beta == 0:
        return int(np.argmax(self.belief))

    p = self.belief ** (1 / self.beta)
    p = p / p.sum()
    return self._rng.choice(self.n_sites, p=p)

def observe(self, site: int, reward: int):
    # Step 1: Apply transition decay (before update)
    if self.T_decay < 1.0:
        self.T_alpha = self.T_alpha_0 + self.T_decay * (self.T_alpha - self.T_alpha_0)

    # Step 2: Update transition matrix T_alpha[prev_site, site]
    prev_site = np.argmax(self._pi_previous)
    self.T_alpha[prev_site, site] += 1.0

    # Step 3: Integrate-and-reset evidence update
    if reward:
        self.x[site] = self.g_reward * self.x[site] + self.c_reward
    else:
        self.x[site] = self.g_fail * self.x[site] + self.c_fail

    # Step 4: Apply lower bound (no negative evidence)
    self.x = np.maximum(0, self.x)

    # Step 5: Apply optional transform to get usable evidence
    if self.evidence_transform is not None:
        evidence = self.evidence_transform(self.x)
    else:
        evidence = self.x

    # Step 6: Compute Dirichlet posterior over site activity
    alpha = self.alpha_0 + evidence

    # Step 7: Sample or compute mean of activity distribution
    if self.thompson_sampling_belief:
        pi = self._rng.dirichlet(alpha)
    else:
        pi = alpha / alpha.sum()

    # Step 8: Sample or compute mean of transition matrix
    if self.thompson_sampling_transitions:
        T = self.sample_T()
    else:
        T = self.expected_T

    # Step 9: Forward prediction: belief[j] = Σᵢ T[i,j] × π[i]
    self.belief = T.T @ pi
```

## Integrate-and-Reset Evidence Accumulation

The evidence update follows:
```
x_new[site] = g * x_old[site] + c
x = max(0, x)  # lower bound
```

Where:
- **g**: gain/retention factor (0=reset, 1=accumulate, 0<g<1=decay)
- **c**: constant increment
- Separate (g, c) for rewards and failures
- Lower bound ensures valid evidence ≥ 0

**Example strategies** (see `config/agent_strategies.py`):
- Standard Bayesian: accumulate rewards only
- Reset on reward: evidence resets when rewarded
- Forgetting: exponential decay of old evidence
- Negative tracking: accumulate failures, transform via sigmoid

## Forward Model

Forward prediction through transition dynamics:
```
belief[j] = P(site j active at t+1 | observations)
         = Σᵢ T[i,j] × π[i]
         = (T.T @ π)[j]
```

Where T[i,j] is the probability that site j becomes active given site i was active.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_sites` | int | required | Number of foraging sites |
| `g_reward` | float | 1.0 | Evidence gain on reward |
| `c_reward` | float | 1.0 | Evidence increment on reward |
| `g_fail` | float | 1.0 | Evidence gain on failure |
| `c_fail` | float | 0.0 | Evidence increment on failure |
| `alpha_0` | float | 0.1 | Dirichlet prior concentration (fixed) |
| `T_alpha_0` | float | 1.0 | Transition prior concentration (fixed) |
| `T_decay` | float | 1.0 | Transition evidence decay rate [0, 1] |
| `beta` | float | 1.0 | Softmax temperature (0=greedy, >1=explore) |
| `thompson_sampling_belief` | bool | True | Sample π ~ Dirichlet vs E[π] |
| `thompson_sampling_transitions` | bool | True | Sample T ~ Dirichlet vs E[T] |
| `evidence_transform` | callable | None | Transform x to evidence (None=identity) |
| `evidence_decay` | float | 1.0 | Uniform decay rate for all x [0, 1] |
| `seed` | int/None | None | Random seed |

**Defaults:** Standard Bayesian reward counting with full Thompson sampling.

## Interface

```python
class BayesianForagingAgent(BaseForagingAgent):
    # State
    x: np.ndarray                  # Evidence accumulator per site
    belief: np.ndarray             # Current site activity belief
    T_alpha: np.ndarray            # Transition posterior parameters

    # Properties
    expected_T: np.ndarray         # E[T] from Dirichlet posterior

    # Methods
    reset() → None
    act() → int
    observe(site: int, reward: int) → None
    get_state() → dict
    set_state(state: dict) → None
    sample_T() → np.ndarray
```

## Acceptance Criteria

### Core Algorithm
- [ ] AC1: x updated via integrate-and-reset: x = g*x + c
- [ ] AC2: x lower bounded at 0 after update
- [ ] AC3: evidence_transform applied to x if not None
- [ ] AC4: α = α₀ + evidence, π sampled or mean
- [ ] AC5: belief = T.T @ π (T and π sampled or mean)
- [ ] AC6: act() samples from belief^(1/β) normalized
- [ ] AC7: T_alpha[prev_site, site] updated (single entry) in observe()
- [ ] AC8: expected_T rows sum to 1
- [ ] AC9: Integrates with RestlessBanditEnv
- [ ] AC10: State serialization round-trips

### Parameter Validation
- [ ] AC11: alpha_0 > 0 required
- [ ] AC12: T_alpha_0 > 0 required
- [ ] AC13: evidence_decay ∈ [0, 1] required
- [ ] AC14: evidence_transform is None or callable

### Softmax Temperature
- [ ] AC15: beta=0 produces greedy (argmax)
- [ ] AC16: Small beta produces valid probabilities
- [ ] AC17: Zero beliefs handled gracefully

### Evidence Decay
- [ ] AC18: evidence_decay < 1 causes uniform decay in act()
- [ ] AC19: evidence_decay=1 means no decay (default)
- [ ] AC20: Decay applied to all sites before action

### Order of Operations
- [ ] AC21: _pi_previous stored in act() before action
- [ ] AC22: Initial belief uniform when x initialized to zeros
- [ ] AC23: reset() restores uniform belief and zero evidence

### Thompson Sampling
- [ ] AC24: thompson_sampling_belief=True samples π ~ Dirichlet(α)
- [ ] AC25: thompson_sampling_belief=False uses E[π] = α/Σα
- [ ] AC26: thompson_sampling_transitions=True samples T
- [ ] AC27: thompson_sampling_transitions=False uses E[T]
- [ ] AC28: sample_T() returns valid stochastic matrix
- [ ] AC29: Both flags default to True
- [ ] AC30: Softmax applies regardless of sampling flags

### Transition Learning
- [ ] AC31: Only T_alpha[prev_site, site] updated (single entry)
- [ ] AC32: prev_site = argmax(_pi_previous)
- [ ] AC33: T_decay < 1 causes decay toward T_alpha_0 in observe()
- [ ] AC34: T_decay=1 means no decay (default)
- [ ] AC35: T_decay ∈ [0, 1] required
- [ ] AC36: Decay formula: T_alpha = T_alpha_0 + T_decay * (T_alpha - T_alpha_0)

### Evidence Transform
- [ ] AC37: evidence_transform=None uses identity
- [ ] AC38: Custom transform applied to x vector
- [ ] AC39: Transform output used for α computation

## Implementation Notes

**Flexibility for Future Agents:**

This agent is the first of several Bayesian agents. The implementation should:

1. Inherit from `BaseForagingAgent` with standard interface
2. Use composable components (evidence transforms, sampling strategies)
3. Document the generative model (Dirichlet-Multinomial, one-active-site)
4. Separate concerns: evidence accumulation, inference, decision policy
5. Enable easy comparison with future agents

## Files

```
src/foraging/agents/base.py
src/foraging/agents/bayesian.py
tests/unit/agents/test_bayesian_agent.py
config/agent_strategies.py  # Strategy presets
```
