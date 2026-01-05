# Technical Specification: Bayesian Foraging Agent

**Version**: 0.9
**Author**: Researcher
**Date**: 2026-01-05
**Status**: Awaiting User Approval

---

## Overview

A Bayesian reinforcement learning agent for the hidden Markov restless bandit foraging task. The agent implements hierarchical inference at two levels:

1. **Level 1 (Immediate Reward Appraisal)**: Belief over which site is currently active, using INTEGRATE-AND-RESET evidence accumulation with Dirichlet-Multinomial Bayesian updates. Informs site selection.

2. **Level 2 (Environmental Schema)**: Dirichlet-Multinomial belief over the transition probability matrix T. Predicts where activity moves, influencing when to leave.

### Scientific Foundation

> "The first level requires an immediate appraisal of reward value, and use of this information to inform leave-stay decision making. The second level requires a schema of the larger environment to inform planning and navigation between reward sites."
> — Research proposal: Ethological Psychiatry (Branco-Weiss)

Key references:
- Cazettes et al. (2023) "A reservoir of foraging decision variables in the mouse brain" (Nature Neuroscience)
- Vertechi et al. (2020) "Inference-Based Decisions in a Hidden State Foraging Task" (Neuron)

---

## Mathematical Model

### Task Structure

The environment is a Hidden Markov Model (HMM):

- **Hidden state**: sₜ ∈ {0, 1, ..., n-1} (which site is active)
- **Observations**: Binary rewards rₜ ∈ {0, 1} at visited site
- **Emission model**: P(rₜ=1 | site active) = p_active, else p_inactive
- **Transition model**: P(sₜ₊₁ = j | sₜ = i) = Tᵢⱼ

The agent does not know this structure a priori - it learns from experience.

### Level 1: Site Activity Belief

The agent maintains a belief distribution π over which site is currently active, computed in four steps:

#### Step 1: Evidence Accumulation (INTEGRATE-AND-RESET)

Each site i has an evidence accumulator xᵢ representing "evidence for leaving" (high x = more reason to leave). Updated only at the visited site:

```
x[visited] = g(outcome) × x[visited] + c(outcome)
```

**Parameters** (fixed hyperparameters, global across all sites):
- **g_reward, g_fail**: Gain factors (0=reset, 1=accumulate)
- **c_reward, c_fail**: Additive contributions

**Default strategy** (consecutive failures):
- g_reward=0, c_reward=0: Rewards reset evidence
- g_fail=1, c_fail=1: Failures accumulate

#### Step 2: Transform to Pseudo-counts

Since x represents "evidence for leaving" but Dirichlet needs "evidence for being active", we flip the sign and ensure positivity:

```
pseudo_counts[i] = exp(-x[i] / τ)
```

Where τ (temperature) scales how strongly evidence influences belief:
- Large τ: Evidence has weaker effect
- Small τ: Evidence has stronger effect

Properties:
- High x (want to leave) → low pseudo_count → low belief
- Low x (want to stay) → high pseudo_count → high belief
- Always positive (exp is always > 0)

#### Step 3: Dirichlet-Multinomial Bayesian Update

Apply proper conjugate Bayesian update:

```
α[i] = α₀ + pseudo_counts[i]
π_posterior = α / Σα
```

Where α₀ is the prior concentration controlling sparseness:
- Small α₀ (e.g., 0.1): Prior expects one site active (sparse)
- α₀ = 1: Uniform prior
- Large α₀: Prior expects similar activity across sites

#### Step 4: Predict Through Transitions

Apply the learned transition model to predict where activity is NOW:

```
π = E[T]ᵀ @ π_posterior
```

This incorporates both:
- Local evidence (failures reduce belief in current site)
- Transition dynamics (high T[current→other] shifts belief away)

#### Decision (Temperature-Controlled Sampling)

The agent samples from a temperature-scaled belief distribution:

```python
p = π ** (1 / β)
p = p / p.sum()
next_site ~ Categorical(p)
```

Where β (beta) is the decision temperature:
- β → 0: Greedy (approaches argmax)
- β = 1: Sample directly from belief
- β > 1: More exploration (approaches uniform)

This naturally handles:
- Initial uniform belief → random site choice
- Exploration proportional to uncertainty
- Exploitation when belief is concentrated

### Complete Level 1 Algorithm

```python
def observe(self, site: int, reward: int):
    # Step 1: Update evidence at visited site
    if reward:
        self.x[site] = self.g_reward * self.x[site] + self.c_reward
    else:
        self.x[site] = self.g_fail * self.x[site] + self.c_fail

    # Step 2: Transform to pseudo-counts
    pseudo_counts = np.exp(-self.x / self.tau)

    # Step 3: Bayesian update (Dirichlet-Multinomial)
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

### Level 2: Transition Structure Belief

The agent learns the transition matrix T via Dirichlet-Multinomial conjugate updates.

**State**: Dirichlet parameters T_α (shape: n_sites × n_sites)

**Initialization**:
```python
T_α = T_α₀ * np.ones((n_sites, n_sites))
```

**Update** (on reward at site j, belief-weighted):
```python
T_α[:, j] += π_previous  # Add belief vector to column j
```

This is the standard conjugate update α' = α + counts, with fractional counts (π_previous[i] instead of 1). Dirichlet accepts any positive parameters.

**Expected transition matrix**:
```python
expected_T[i, :] = T_α[i, :] / T_α[i, :].sum()
```

---

## Agent Interface

### Class: `BayesianForagingAgent`

```python
class BayesianForagingAgent:
    """
    Bayesian RL agent for hidden Markov restless bandit foraging.

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    g_reward : float, default=0.0
        Gain on reward (0=reset, 1=accumulate).
    g_fail : float, default=1.0
        Gain on failure.
    c_reward : float, default=0.0
        Evidence contribution from reward.
    c_fail : float, default=1.0
        Evidence contribution from failure.
    tau : float, default=1.0
        Temperature for exp transform (scales evidence effect).
    alpha_0 : float, default=0.1
        Dirichlet prior concentration for site activity.
    T_alpha_0 : float, default=1.0
        Dirichlet prior concentration for transition matrix.
    beta : float, default=1.0
        Decision temperature (0=greedy, 1=sample, >1=explore).
    seed : int or None, default=None
        Random seed for reproducibility.
    """
```

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_sites` | `int` | required | Number of foraging sites |
| `g_reward` | `float` | 0.0 | Gain on reward (0=reset, 1=accumulate) |
| `g_fail` | `float` | 1.0 | Gain on failure |
| `c_reward` | `float` | 0.0 | Evidence contribution from reward |
| `c_fail` | `float` | 1.0 | Evidence contribution from failure |
| `tau` | `float` | 1.0 | Temperature for exp(-x/τ) transform |
| `alpha_0` | `float` | 0.1 | Dirichlet prior (sparseness) |
| `T_alpha_0` | `float` | 1.0 | Transition prior concentration |
| `beta` | `float` | 1.0 | Decision temperature (0=greedy, 1=sample, >1=explore) |
| `seed` | `int` or `None` | None | Random seed |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `x` | `np.ndarray` | Evidence vector (shape: n_sites) |
| `belief` | `np.ndarray` | Predicted site activity π (shape: n_sites) |
| `T_alpha` | `np.ndarray` | Transition Dirichlet parameters (n_sites × n_sites) |
| `expected_T` | `np.ndarray` | Expected transition matrix |
| `current_site` | `int` | Site from last act() call |

### Core Methods

#### `reset() → None`
Reset to initial state: x=0, uniform belief, prior T_α.

#### `observe(site: int, reward: int) → None`
Update evidence and beliefs after observing outcome.

#### `act() → int`
Sample from temperature-scaled belief distribution.

### Auxiliary Methods

#### `get_state() → dict` / `set_state(state: dict) → None`
Serialize/restore agent state.

#### `sample_T() → np.ndarray`
Sample transition matrix from Dirichlet posterior (for Thompson sampling).

---

## Integration with RestlessBanditEnv

```python
env = RestlessBanditEnv(n_sites=6, p_active=0.8, seed=42)
agent = BayesianForagingAgent(n_sites=6, seed=42)

for _ in range(n_attempts):
    site = agent.act()
    reward, info = env.step(site)
    agent.observe(site, reward)
```

---

## Behavioral Signatures

### Signature 1: No Reward Number Effect
Number of rewards received should NOT predict when agent leaves.

### Signature 2: Belief Reset on Reward
After reward, belief concentrates at rewarded site (low x → high pseudo_count).

### Signature 3: Belief Decay on Failures
Consecutive failures increase x, decreasing belief in current site.

### Signature 4: Transition-Influenced Leaving
With learned T, agent leaves sooner when T[current→other] is high.

### Signature 5: Transition Learning
Expected T converges toward true T with experience.

---

## Acceptance Criteria

### Level 1: Evidence and Belief
- [ ] AC1.1: x updates via INTEGRATE-AND-RESET equations
- [ ] AC1.2: pseudo_counts = exp(-x / τ), always positive
- [ ] AC1.3: α = α₀ + pseudo_counts (Dirichlet-Multinomial)
- [ ] AC1.4: π_posterior = α / Σα, sums to 1.0
- [ ] AC1.5: belief = E[T].T @ π_posterior
- [ ] AC1.6: act() samples from belief^(1/β) / sum (temperature-scaled)

### Level 2: Transition Learning
- [ ] AC2.1: T_α initialized to T_α₀ * ones
- [ ] AC2.2: On reward at j, T_α[:, j] += π_previous
- [ ] AC2.3: expected_T rows sum to 1.0
- [ ] AC2.4: sample_T returns valid stochastic matrix

### Integration
- [ ] AC3.1: Agent integrates with RestlessBanditEnv
- [ ] AC3.2: State serialization round-trips correctly

### Behavioral
- [ ] AC4.1: No reward number effect (regression slope ≈ 0)
- [ ] AC4.2: Performance exceeds random baseline

---

## Implementation Plan

### Phase 1: Core Belief Tracking
1. `__init__` with parameter validation
2. `reset()` to initialize x, belief, T_α
3. `observe()` with full 4-step algorithm
4. Properties: `x`, `belief`, `expected_T`

### Phase 2: Decision and Transitions
1. `act()` returning argmax(belief)
2. Transition learning (implement all three modes)
3. `sample_T()` for Thompson sampling

### Phase 3: Integration and Validation
1. Integration tests with RestlessBanditEnv
2. Behavioral signature tests

---

## File Locations

```
src/foraging/agents/
    __init__.py
    base.py                 # Base agent interface
    bayesian.py             # BayesianForagingAgent

tests/unit/agents/
    test_bayesian_agent.py  # All unit tests

tests/integration/
    test_agent_env.py       # Full integration tests
```

---

## Open Questions

1. **Initial site choice**: First act() with uniform belief - random or site 0?
2. **Numerical stability**: Log-space for very small beliefs?

---

**AGENT**: Researcher
**STATUS**: Draft v0.9 - Awaiting User Approval
**NEXT**: User approval → QC Engineer writes tests → Lead Developer implements
