# Technical Specification: Bayesian Foraging Agent

**Version**: 0.6
**Author**: Researcher
**Date**: 2026-01-05
**Status**: Awaiting User Approval (consolidated model)

---

## Overview

A Bayesian reinforcement learning agent for the hidden Markov restless bandit foraging task. The agent implements hierarchical inference at two levels aligned with the research proposal:

1. **Level 1 (Immediate Reward Appraisal)**: Belief over which site is currently active, using INTEGRATE-AND-RESET dynamics coupled through a Dirichlet prior. Informs leave-stay decisions.

2. **Level 2 (Environmental Schema)**: Dirichlet-Multinomial belief over the transition probability matrix T. Informs navigation planning when leaving a site.

### Scientific Foundation

> "The first level requires an immediate appraisal of reward value, and use of this information to inform leave-stay decision making. The second level requires a schema of the larger environment to inform planning and navigation between reward sites."
> — Research proposal: Ethological Psychiatry (Branco-Weiss)

Key references:
- Cazettes et al. (2023) "A reservoir of foraging decision variables in the mouse brain" (Nature Neuroscience)
- Vertechi et al. (2020) "Inference-Based Decisions in a Hidden State Foraging Task" (Neuron)

---

## Mathematical Model

### Task Structure

The environment is a Hidden Markov Model (HMM) - a probabilistic model where hidden states evolve according to transition probabilities and produce observable outputs via emission probabilities:

- **Hidden state**: sₜ ∈ {0, 1, ..., n-1} (which site is active)
- **Observations**: Binary rewards rₜ ∈ {0, 1} at visited site aₜ
- **Emission model**: P(rₜ=1 | aₜ, sₜ) = p_active if aₜ = sₜ, else p_inactive
- **Transition model**: P(sₜ₊₁ = j | sₜ = i) = Tᵢⱼ

The agent does not know this structure a priori - it must learn it from experience.

### Level 1: Site Activity Belief (INTEGRATE-AND-RESET + Dirichlet)

The agent maintains a belief distribution π over which site is currently active. This belief combines two mechanisms:

#### Component 1: INTEGRATE-AND-RESET Evidence Accumulation

Each site i has an evidence accumulator xᵢ updated according to the INTEGRATE-AND-RESET model (Cazettes et al., 2023):

```
When site i is visited with outcome o:
    x[i] = g(o) × x[i] + c(o)

When site i is NOT visited:
    x[i] = x[i]  (unchanged, or optionally decayed)
```

**Parameters** (fixed hyperparameters, global across all sites):
- **g_reward**: Gain on reward (0 = reset, 1 = accumulate)
- **g_fail**: Gain on failure
- **c_reward**: Contribution from reward
- **c_fail**: Contribution from failure

**Key insight**: g_reward controls temporal dynamics:
- g_reward = 0: Rewards reset evidence (captures "belief collapse" on reward)
- g_reward = 1: Rewards accumulate (independent site tracking)

#### Component 2: Dirichlet Prior for Spatial Competition

The evidence values x serve as **pseudo-counts** in a Dirichlet distribution that couples sites together:

```
α[i] = α₀ + x[i]          # Dirichlet parameter for site i
π[i] = α[i] / Σⱼ α[j]     # Belief that site i is active
```

**Parameters**:
- **α₀**: Fixed prior concentration (scalar, same for all sites)
  - Small α₀ (e.g., 0.1): Prior expects sparse activity (one site dominates)
  - α₀ = 1: Uniform prior
  - Large α₀: Prior expects similar activity across sites

**Why this works**: The Dirichlet distribution is defined for any α > 0. Using INTEGRATE-AND-RESET values as pseudo-counts is mathematically valid - we interpret α as "prior + evidence" where evidence comes from the accumulation process.

#### Combined Update Algorithm

When visiting site i and receiving outcome o ∈ {reward, failure}:

```python
# 1. Update evidence at visited site (INTEGRATE-AND-RESET)
if o == reward:
    x[i] = g_reward × x[i] + c_reward
else:
    x[i] = g_fail × x[i] + c_fail

# 2. Compute Dirichlet parameters
α = α₀ + x  # element-wise: α[j] = α₀ + x[j] for all j

# 3. Compute belief (Dirichlet expectation)
π = α / sum(α)
```

**Properties**:
- **Mutual exclusivity**: Emerges from normalization - high evidence at one site reduces relative belief at others
- **Reward reset**: With g_reward ≈ 0, rewards collapse evidence at visited site, concentrating belief
- **Failure accumulation**: With g_fail = 1, c_fail = 1, failures accumulate evidence for leaving

### Level 2: Transition Structure Belief (Dirichlet-Multinomial)

The agent learns the transition matrix T governing how activity moves between sites.

**State representation**: Dirichlet parameters T_α[i, j] for each row of T

**Prior**: Each row Tᵢ ~ Dirichlet(T_α₀) where T_α₀ is the prior concentration

**Expected transition matrix**:
```
E[Tᵢⱼ] = T_α[i, j] / Σₖ T_α[i, k]
```

**Transition learning** - three options (to be determined by experimentation):

**Option A: MAP collapse**
```python
# Use most likely previous active site
prev_active = argmax(π_previous)

# When reward at site j:
T_α[prev_active, j] += 1
```
Simple, but discards uncertainty about previous state.

**Option B: Belief-weighted updates**
```python
# When reward at site j:
for i in all_sites:
    T_α[i, j] += π_previous[i]  # Weight by belief that i was active
```
Preserves uncertainty, but transition counts become non-integer (still valid for Dirichlet).

**Option C: Predict-then-update**
```python
# Before observation, predict through transitions:
π_predicted = E[T]ᵀ @ π_previous

# After reward at j, update transitions weighted by previous belief:
T_α[:, j] += π_previous  # All rows update proportionally
```
Full HMM-style inference.

**Thompson sampling** (for exploration):
```
Tᵢ ~ Dirichlet(T_α[i, :])  for each row i
```

---

## Agent Interface

### Class: `BayesianForagingAgent`

```python
class BayesianForagingAgent:
    """
    Bayesian RL agent for hidden Markov restless bandit foraging.

    Implements two levels of inference:
    - Level 1: INTEGRATE-AND-RESET + Dirichlet for site activity belief
    - Level 2: Dirichlet-Multinomial for transition structure

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    g_reward : float, default=0.0
        Gain factor on reward (0=reset, 1=accumulate).
    g_fail : float, default=1.0
        Gain factor on failure.
    c_reward : float, default=0.0
        Evidence contribution from reward.
    c_fail : float, default=1.0
        Evidence contribution from failure.
    alpha_0 : float, default=0.1
        Dirichlet prior concentration for site activity.
    T_alpha_0 : float, default=1.0
        Dirichlet prior concentration for transition matrix.
    leave_threshold : float, default=0.3
        Belief threshold for leaving current site.
    transition_update : str, default="map"
        How to update transitions: "map", "belief_weighted", or "predict".
    decision_policy : str, default="greedy"
        Policy for choosing next site: "greedy", "softmax", "thompson".
    softmax_beta : float, default=5.0
        Inverse temperature for softmax policy.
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
| `alpha_0` | `float` | 0.1 | Dirichlet prior for site activity |
| `T_alpha_0` | `float` | 1.0 | Dirichlet prior for transitions |
| `leave_threshold` | `float` | 0.3 | π[current] threshold to leave |
| `transition_update` | `str` | "map" | "map", "belief_weighted", or "predict" |
| `decision_policy` | `str` | "greedy" | "greedy", "softmax", or "thompson" |
| `softmax_beta` | `float` | 5.0 | Inverse temperature for softmax |
| `seed` | `int` or `None` | None | Random seed |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `evidence` | `np.ndarray` | Current evidence vector x (shape: n_sites) |
| `belief` | `np.ndarray` | Current site activity belief π (shape: n_sites) |
| `T_alpha` | `np.ndarray` | Transition Dirichlet parameters (shape: n_sites × n_sites) |
| `expected_T` | `np.ndarray` | Expected transition matrix |
| `current_site` | `int` or `None` | Site agent is currently visiting |

### Core Methods

#### `reset() → None`
Reset agent to initial state: zero evidence, prior beliefs.

#### `observe(site: int, reward: int) → None`
Update beliefs after observing outcome at a site.

#### `should_leave() → bool`
Returns `True` if `belief[current_site] < leave_threshold`.

#### `choose_next_site() → int`
Choose next site based on decision_policy.

#### `act() → int`
Main decision method: leave if threshold reached, choose next site.

### Auxiliary Methods

#### `get_state() → dict` / `set_state(state: dict) → None`
Serialize/restore agent state.

#### `sample_T() → np.ndarray`
Sample transition matrix from Dirichlet posterior.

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

## Decision Policies

### Leave-Stay Decision

The agent leaves when belief in current site drops below threshold:

```
leave if π[current_site] < θ_leave
```

With default parameters (g_reward=0, g_fail=1, c_fail=1), consecutive failures at a site accumulate evidence x, but the Dirichlet normalization means belief decays as:

```
π[current] ≈ (α₀ + x[current]) / (n × α₀ + Σx)
```

### Navigation Decision

When leaving site i:
1. Compute predicted belief using learned transitions: π̃ = E[T]ᵀ × π
2. Exclude current site: π̃[i] = 0, renormalize
3. Select according to policy (greedy, softmax, or Thompson)

---

## Behavioral Signatures

### Signature 1: No Reward Number Effect
Number of rewards received should NOT predict failures tolerated before leaving.

### Signature 2: Belief Concentration on Reward
After reward, belief should concentrate at rewarded site.

### Signature 3: Monotonic Belief Decay on Failures
Consecutive failures should monotonically decrease belief in current site.

### Signature 4: Transition Learning
Expected T should converge toward true T with experience.

---

## Acceptance Criteria

### Level 1: Site Activity Belief
- [ ] AC1.1: Evidence updates correctly via INTEGRATE-AND-RESET equations
- [ ] AC1.2: Belief = Dirichlet expectation (α / Σα)
- [ ] AC1.3: Belief always sums to 1.0
- [ ] AC1.4: With g_reward=0, reward concentrates belief at rewarded site
- [ ] AC1.5: With g_fail=1, c_fail=1, consecutive failures increase evidence

### Level 2: Transition Learning
- [ ] AC2.1: T_alpha updates correctly for each transition_update mode
- [ ] AC2.2: expected_T rows sum to 1.0
- [ ] AC2.3: sample_T returns valid stochastic matrix

### Decision Making
- [ ] AC3.1: should_leave() respects threshold
- [ ] AC3.2: choose_next_site() never returns current site
- [ ] AC3.3: Thompson sampling uses sampled T

### Integration
- [ ] AC4.1: Agent integrates with RestlessBanditEnv
- [ ] AC4.2: State serialization round-trips correctly

### Behavioral
- [ ] AC5.1: No reward number effect (regression slope ≈ 0)
- [ ] AC5.2: Performance exceeds random baseline

---

## Implementation Plan

### Phase 1: Core Belief Tracking
1. `__init__` with parameter validation
2. `reset()` to initialize evidence and beliefs
3. `observe()` with INTEGRATE-AND-RESET + Dirichlet
4. Properties: `evidence`, `belief`

### Phase 2: Decision Making
1. `should_leave()` with threshold check
2. `choose_next_site()` with greedy policy
3. `act()` combining leave-stay and navigation
4. Add softmax and thompson policies

### Phase 3: Transition Learning
1. Implement all three transition_update modes
2. `expected_T`, `sample_T()`
3. Integrate transitions into navigation

### Phase 4: Integration and Validation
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

1. **Leave threshold**: Fixed (0.3) or adaptive?
2. **Initial site choice**: Use belief or random?
3. **Numerical stability**: Log-space for very small beliefs?

---

**AGENT**: Researcher
**STATUS**: Draft v0.6 - Awaiting User Approval (consolidated model)
**NEXT**: User approval → QC Engineer writes tests → Lead Developer implements
