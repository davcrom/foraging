# Technical Specification: Bayesian Foraging Agent

**Version**: 0.5
**Author**: Researcher
**Date**: 2026-01-04
**Status**: Awaiting User Approval (INTEGRATE-AND-RESET + Dirichlet integration)

---

## Overview

A Bayesian reinforcement learning agent for the hidden Markov restless bandit foraging task. The agent implements hierarchical inference at two levels aligned with the research proposal:

1. **Level 1 (Immediate Reward Appraisal)**: Categorical belief over which site is currently active, updated via HMM filtering. Informs leave-stay decisions.

2. **Level 2 (Environmental Schema)**: Dirichlet-Multinomial belief over the transition probability matrix T. Informs navigation planning when leaving a site.

### Scientific Foundation

The design follows the two-level inference framework from the research proposal:

> "The first level requires an immediate appraisal of reward value, and use of this information to inform leave-stay decision making. The second level requires a schema of the larger environment to inform planning and navigation between reward sites."

Key references:
- Vertechi et al. (2020) "Inference-Based Decisions in a Hidden State Foraging Task" (Neuron)
- Research proposal: Ethological Psychiatry (Branco-Weiss)

---

## Mathematical Model

### Task Structure (Hidden Markov Model)

A Hidden Markov Model (HMM) is a probabilistic model where the system has hidden (unobservable) states that evolve over time according to transition probabilities, and each hidden state produces observable outputs according to emission probabilities.

The environment is an HMM with:
- **Hidden state**: sₜ ∈ {0, 1, ..., n-1} (which site is active)
- **Observations**: Binary rewards rₜ ∈ {0, 1} at visited site aₜ
- **Emission model**: P(rₜ=1 | aₜ, sₜ) = p_active if aₜ = sₜ, else p_inactive
- **Transition model**: P(sₜ₊₁ = j | sₜ = i) = Tᵢⱼ

### Why Not Per-Site Beta-Bernoulli?

A naive approach would track independent Beta posteriors for each site's reward probability. This fails because:

1. **Mutual exclusivity**: Exactly one site is active. Sites are not independent.
2. **Missing "reset" effect**: Getting a reward should collapse belief to certainty about the active site.
3. **Missing transition structure**: Sites are linked via T; reward at one site informs belief about all sites.

The correct model is **HMM filtering** (see below).

### Level 1: Site Activity Belief (HMM Filtering)

**HMM filtering** is the process of recursively computing the probability distribution over hidden states given all observations so far. At each timestep, we:
1. Incorporate the new observation (Bayes' rule)
2. Predict forward through the transition model

This is also called "forward algorithm" or "recursive Bayesian estimation."

**State representation**: Categorical distribution bₜ ∈ Δⁿ where bₜ[s] = P(sₜ = s | history)

**Belief update algorithm**:

Given observation (aₜ, rₜ) where aₜ is the visited site and rₜ is the reward:

```
# 1. Compute likelihood for each possible hidden state
if rₜ == 1:
    L[s] = p_active if s == aₜ else p_inactive
else:
    L[s] = (1 - p_active) if s == aₜ else (1 - p_inactive)

# 2. Posterior via Bayes' rule: P(state|obs) ∝ P(obs|state) × P(state)
b_posterior[s] = b_prior[s] × L[s]
b_posterior = b_posterior / sum(b_posterior)  # normalize

# 3. Predict through transition matrix for next timestep
b_predicted = Tᵀ @ b_posterior
```

**Special case (p_inactive = 0)**:
- Reward received: b_posterior becomes a point mass at visited site (certainty)
- Failure at site s: b_posterior[s] ← b_prior[s] × (1 - p_active), then renormalize

This captures Vertechi et al.'s insight: rewards provide certainty (reset), failures accumulate evidence.

### Alternative: INTEGRATE-AND-RESET Framework

The HMM filtering approach above assumes the agent *knows* the task structure (mutual exclusivity, emission probabilities). A more biologically plausible model captures how animals *learn* this structure through experience.

**The INTEGRATE-AND-RESET model** (Cazettes et al., 2023, Nature Neuroscience) provides a general framework for evidence accumulation that encompasses both model-free and model-based strategies:

**Core equation**:
```
x_{t+1} = g(oₜ₊₁) × xₜ + c(oₜ₊₁)
```

Where:
- **xₜ**: Internal state (e.g., evidence for leaving)
- **g(outcome)**: Gain factor - how much previous evidence carries forward
  - g = 0: Complete reset (forget everything)
  - g = 1: Full accumulation (remember everything)
  - 0 < g < 1: Leaky integration (gradual forgetting)
- **c(outcome)**: Contribution - how much new evidence adds
- **outcome**: Either "reward" or "failure"

**Four basis strategies emerge from different (g, c) combinations**:

| Strategy | g_reward | g_fail | c_reward | c_fail | Behavior |
|----------|----------|--------|----------|--------|----------|
| Consecutive failures | 0 | 1 | 0 | 1 | Count failures since last reward |
| Consecutive rewards | 1 | 0 | 1 | 0 | Count rewards since last failure |
| Count | 1 | 1 | 1 | 1 | Total attempt count |
| Negative value | 1 | 1 | -1 | 1 | Net failures minus rewards |

**Key insight: g(reward) as the "sparseness parameter"**

The gain on rewards, g_reward, controls how the agent treats the reward structure:

- **g_reward → 0**: Rewards *reset* evidence. This implies mutual exclusivity - if this site just rewarded, belief concentrates here and other sites become unlikely. The agent behaves as if only one site can be active.

- **g_reward → 1**: Rewards *accumulate*. Each site's estimate is independent - reward at site A says nothing about site B. The agent tracks per-site reward rates separately.

- **0 < g_reward < 1**: Intermediate - rewards partially reset, allowing soft competition between sites.

This framework answers the question: "How does the animal discover mutual exclusivity?" Rather than assuming HMM structure, the agent learns g_reward from experience. If the environment has mutual exclusivity (restless bandit), g_reward → 0 will emerge as optimal.

**Discussion points for implementation**:

1. **Should g be fixed or learned?**
   - Fixed: Simpler, can compare behavioral signatures across g values
   - Learned: More flexible, g becomes a meta-parameter the agent infers about environment structure
   - Hybrid: Initialize with prior, update slowly based on prediction errors

2. **Per-site g or global g?**
   - Global g: All sites share same integration dynamics (parsimonious)
   - Per-site g: Could capture if some sites behave differently (more complex)
   - Recommendation: Start with global g for parsimony

3. **Coupling mechanism across sites**:
   - When site A is rewarded with g_reward ≈ 0, what happens to estimates at other sites?
   - Options:
     - Independent decay: Other sites' evidence decays at their own rate
     - Competitive normalization: Total evidence across sites sums to constant
     - Explicit coupling: Reward at A directly reduces estimates at B, C, ...
   - The coupling mechanism determines how mutual exclusivity manifests behaviorally

**Limitation**: The reset mechanism only affects the *current* site. When site A is rewarded and its evidence resets, nothing automatically happens to evidence at sites B, C, etc. Mutual exclusivity requires an additional mechanism to couple sites together.

### Integrating INTEGRATE-AND-RESET with Dirichlet Priors

To capture the "single site active" structure, we combine:
1. **INTEGRATE-AND-RESET**: Temporal dynamics of evidence at each site
2. **Dirichlet prior**: Spatial competition enforcing sparsity across sites

**The integrated model**:

Each site i maintains raw evidence xᵢ updated via INTEGRATE-AND-RESET:
```
xᵢ(t+1) = g(oₜ₊₁) × xᵢ(t) + c(oₜ₊₁)    if site i was visited
xᵢ(t+1) = xᵢ(t)                         otherwise (or with decay)
```

These raw values are then transformed into beliefs through a Dirichlet-informed normalization:

**Option A: Dirichlet-weighted softmax**
```
bᵢ = (αᵢ + xᵢ) / Σⱼ(αⱼ + xⱼ)
```
Where α is a learned Dirichlet concentration vector. When α is small (sparse prior), the normalization amplifies differences - high evidence at one site suppresses others.

**Option B: Concentration parameter as sparsity control**
```
bᵢ ∝ exp(xᵢ / τ)    normalized across sites
```
Where τ (temperature) controls sparsity:
- τ → 0: Winner-take-all (extreme mutual exclusivity)
- τ → ∞: Uniform (no competition)
- τ learned from experience

**Option C: Standard Dirichlet-Multinomial conjugate updates**

Treat site activity as a categorical variable with Dirichlet prior:
```
π ~ Dirichlet(α)              # Prior/posterior over which site is active
P(active = i) = E[πᵢ] = αᵢ / Σⱼαⱼ
```

Update rule (standard conjugate update - symmetric for all outcomes):
```
When reward received at site i:
    α[i] += 1                 # Count observation at rewarding site

Optional forgetting (applied symmetrically to ALL sites):
    α = α₀ + γ × (α - α₀)     # Decay toward prior, 0 < γ < 1
```

The mutual exclusivity emerges from:
- **Small α₀** (e.g., 0.1 per site): Prior expects sparse activity
- **Asymmetric observations**: Rewards only occur at the active site, so counts naturally concentrate

This is biologically principled: the agent simply counts rewards at each site. The structure (mutual exclusivity) emerges from the environment's statistics, not from asymmetric update rules.

**Why both mechanisms are needed**:

| Component | What it captures | Learned parameter |
|-----------|------------------|-------------------|
| INTEGRATE-AND-RESET | How evidence accumulates/resets over time | g (gain), c (contribution) |
| Dirichlet prior | Competition between sites (mutual exclusivity) | α₀ (concentration/sparsity) |

The animal learns:
- **g_reward**: How much to "reset" on reward (temporal dynamics)
- **α₀**: How sparse the active site distribution is (spatial structure)

Together, these allow the agent to discover that (1) rewards reset evidence (via g), and (2) only one site tends to be active at a time (via α₀).

**Proposed combined update**:

When visiting site i and receiving outcome o:
```
# 1. Update raw evidence at visited site (INTEGRATE-AND-RESET)
x[i] = g(o) × x[i] + c(o)

# 2. Update Dirichlet counts (only on reward - this is symmetric,
#    the asymmetry comes from the environment, not the update rule)
if o == reward:
    α[i] += 1

# 3. Compute belief by combining evidence with Dirichlet prior
b[i] ∝ (α[i] / Σα) × f(x[i])   # Dirichlet expectation weighted by evidence
b = b / sum(b)                  # normalize
```

**Discussion points (updated)**:

4. **Which Dirichlet formulation?**
   - Option A (additive): Simple, interpretable
   - Option B (temperature): Single sparsity parameter
   - Option C (conjugate): Most principled, structure emerges from data

5. **How does Dirichlet α interact with INTEGRATE-AND-RESET g?**
   - Both contribute to mutual exclusivity but at different levels
   - g controls temporal reset; α controls spatial competition
   - Could start with one fixed, learn the other

### Level 2: Transition Structure Belief (Dirichlet-Multinomial)

The Dirichlet distribution is a distribution over probability vectors. It's the conjugate prior for categorical/multinomial observations, meaning Bayesian updates stay in the same distributional family.

**State representation**: Dirichlet parameters αᵢⱼ for each row of T

**Prior**: Tᵢ ~ Dirichlet(α₀) for each row i, where α₀ is a concentration parameter vector

**Update rule**: When a transition from site i to site j is inferred (reward at j after believing i was active):
```
α[i, j] += 1
```

**Expected transition matrix**:
```
E[Tᵢⱼ] = α[i, j] / Σₖ α[i, k]
```

**Thompson sampling** (sampling from the posterior to balance exploration/exploitation):
```
Tᵢ ~ Dirichlet(α[i, :])  for each row i
```

---

## Agent Interface

### Class: `BayesianForagingAgent`

```python
class BayesianForagingAgent:
    """
    Bayesian RL agent for hidden Markov restless bandit foraging.

    Implements two levels of inference:
    - Level 1: HMM filtering for site activity belief (leave-stay decisions)
    - Level 2: Dirichlet learning for transition structure (navigation planning)

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    p_active : float, default=0.8
        Reward probability at the active site.
    p_inactive : float, default=0.0
        Reward probability at inactive sites.
    prior_alpha : float or np.ndarray, default=1.0
        Dirichlet concentration prior for transition matrix.
        Scalar applies uniformly; array shape (n_sites, n_sites) for custom.
    leave_threshold : float, default=0.3
        Belief threshold for leaving current site.
    decision_policy : str, default="thompson"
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
| `p_active` | `float` | 0.8 | Emission probability at active site |
| `p_inactive` | `float` | 0.0 | Emission probability at inactive sites |
| `prior_alpha` | `float` or `ndarray` | 1.0 | Dirichlet concentration prior |
| `leave_threshold` | `float` | 0.3 | P(active) threshold to leave |
| `decision_policy` | `str` | "thompson" | "greedy", "softmax", or "thompson" |
| `softmax_beta` | `float` | 5.0 | Inverse temperature for softmax |
| `seed` | `int` or `None` | None | Random seed |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `belief` | `np.ndarray` | Current site activity belief bₜ (shape: n_sites) |
| `alpha` | `np.ndarray` | Dirichlet parameters (shape: n_sites × n_sites) |
| `expected_T` | `np.ndarray` | Expected transition matrix |
| `current_site` | `int` or `None` | Site agent is currently visiting |
| `n_attempts` | `int` | Total attempts made |
| `n_rewards` | `int` | Total rewards obtained |

### Core Methods

#### `reset() → None`
Reset agent to initial state: uniform belief, prior α, clear history.

#### `observe(site: int, reward: int) → None`
Update beliefs after observing outcome at a site.

**Algorithm**:
1. Update Level 1 belief via HMM filter equations
2. If reward received and previous belief indicated different site was likely active:
   - Infer transition from most likely previous site to current site
   - Update Level 2 Dirichlet counts
3. Apply transition prediction to belief

#### `should_leave() → bool`
Decide whether to leave current site.

**Returns**: `True` if `belief[current_site] < leave_threshold`

#### `choose_next_site() → int`
Choose which site to visit next (called when leaving).

**Algorithm by policy**:
- `"greedy"`: argmax over predicted belief (excluding current site)
- `"softmax"`: sample from softmax(β × predicted_belief)
- `"thompson"`: sample T from Dirichlet, predict belief through sampled T, then argmax

#### `act() → int`
Main decision method for integration with environment.

**Algorithm**:
```python
if self.current_site is None or self.should_leave():
    self.current_site = self.choose_next_site()
return self.current_site
```

### Auxiliary Methods

#### `get_belief() → np.ndarray`
Return copy of current belief vector.

#### `get_expected_T() → np.ndarray`
Return expected transition matrix under current Dirichlet posterior.

#### `sample_T() → np.ndarray`
Sample transition matrix from Dirichlet posterior.

#### `get_state() → dict`
Return serializable agent state for saving.

#### `set_state(state: dict) → None`
Restore agent state from dict.

---

## Integration with RestlessBanditEnv

### Simulation Loop

```python
env = RestlessBanditEnv(n_sites=6, p_active=0.8, seed=42)
agent = BayesianForagingAgent(n_sites=6, p_active=0.8, seed=42)

for _ in range(n_attempts):
    site = agent.act()
    reward, info = env.step(site)
    agent.observe(site, reward)
```

### Using Pre-generated Worlds

```python
world = env.generate_world(n_attempts=1000)

agent.reset()
for t in range(len(world)):
    site = agent.act()
    reward = world[f"reward_{site}"].iloc[t]
    agent.observe(site, reward)
```

---

## Decision Policies

### Leave-Stay Decision

The agent leaves when belief in current site drops below threshold:

P(current site active) < θ_leave

**Relationship to consecutive failures**: Under HMM filtering with p_inactive=0:

bₖ[current] ≈ b₀ × (1 - p_active)ᵏ

after k consecutive failures, where b₀ is the initial belief.

### Navigation Decision

When leaving site i, the agent predicts where activity likely moved:

1. Compute predicted belief: b̃ = E[T]ᵀ × b (or use sampled T for Thompson)
2. Set b̃[i] = 0 (exclude current site)
3. Renormalize and select according to policy

---

## Behavioral Signatures for Testing

### Signature 1: No Reward Number Effect

**Prediction**: The number of rewards received before leaving should NOT predict the number of failures tolerated.

**Test**: Fit regression: `failures_before_leave ~ rewards_in_bout`
- Bayesian agent: slope ≈ 0
- Stimulus-bound agent: positive slope

### Signature 2: Belief Reset on Reward

**Prediction**: After receiving a reward, belief should be concentrated at the rewarded site.

**Test**: After reward at site s, verify b[s] > 0.99 (for p_inactive=0)

### Signature 3: Monotonic Belief Decay on Failures

**Prediction**: Consecutive failures at a site should monotonically decrease belief in that site.

**Test**: Track b[current] across consecutive failures; verify strictly decreasing.

### Signature 4: Transition Learning

**Prediction**: After observing transitions, expected T should concentrate on observed patterns.

**Test**: Expose agent to fixed transition structure, verify E[T] converges toward true T.

### Signature 5: Structured Navigation

**Prediction**: Agent should preferentially visit sites linked to the current site in T.

**Test**: Compare next-site distribution to uniform; should match learned transition structure.

---

## Acceptance Criteria

### Level 1 Belief Updates

- [ ] AC1.1: After reward at site s, `belief[s] > 0.99` when `p_inactive=0`
- [ ] AC1.2: After k consecutive failures at current site, `belief[current]` is strictly decreasing in k
- [ ] AC1.3: Belief always sums to 1.0 (within numerical tolerance)
- [ ] AC1.4: Belief update matches analytical HMM filter equations

### Level 2 Transition Learning

- [ ] AC2.1: `alpha` increases correctly when transitions are observed
- [ ] AC2.2: `expected_T` rows sum to 1.0
- [ ] AC2.3: `sample_T` returns valid stochastic matrix
- [ ] AC2.4: After many observations, `expected_T` converges toward true T

### Decision Making

- [ ] AC3.1: `should_leave()` returns True when `belief[current_site] < threshold`
- [ ] AC3.2: `choose_next_site()` never returns current site
- [ ] AC3.3: Thompson sampling uses sampled T, not expected T
- [ ] AC3.4: Softmax policy respects inverse temperature parameter

### Integration

- [ ] AC4.1: Agent integrates with `RestlessBanditEnv` for full simulation
- [ ] AC4.2: Agent works with pre-generated worlds from `generate_world()`
- [ ] AC4.3: State serialization round-trips correctly

### Behavioral

- [ ] AC5.1: No reward number effect (regression slope ≈ 0)
- [ ] AC5.2: Performance exceeds random and WSLS baselines

---

## Implementation Plan

### Phase 1: Core Belief Tracking
1. Implement `BayesianForagingAgent.__init__` with parameter validation
2. Implement `reset()` to initialize beliefs
3. Implement `observe()` with Level 1 HMM filtering
4. Implement `get_belief()`, `get_state()`, `set_state()`

**Tests**: AC1.1-AC1.4, serialization

### Phase 2: Decision Making
1. Implement `should_leave()` with threshold check
2. Implement `choose_next_site()` with greedy policy
3. Implement `act()` combining leave-stay and navigation
4. Add softmax and thompson policies

**Tests**: AC3.1-AC3.4

### Phase 3: Transition Learning
1. Extend `observe()` to update Level 2 Dirichlet counts
2. Implement `get_expected_T()`, `sample_T()`
3. Integrate transition predictions into navigation

**Tests**: AC2.1-AC2.4

### Phase 4: Integration and Validation
1. Integration tests with RestlessBanditEnv
2. Behavioral signature tests
3. Performance benchmarking

**Tests**: AC4.1-AC4.3, AC5.1-AC5.2

---

## File Locations

```
src/foraging/agents/
    __init__.py
    base.py                 # Base agent interface
    bayesian.py             # BayesianForagingAgent

tests/unit/agents/
    test_bayesian_belief.py     # Level 1 belief tests
    test_bayesian_decisions.py  # Decision making tests
    test_bayesian_transition.py # Level 2 learning tests

tests/integration/
    test_agent_env.py           # Full integration tests
```

---

## Dependencies

- `numpy`: Array operations, random sampling, Dirichlet sampling via `np.random.Generator.dirichlet`
- `scipy.special`: Optional, for log-gamma functions if needed

No additional dependencies beyond core data science toolkit.

---

## Open Questions for User Review

1. **Leave threshold**: Should it be fixed (0.3) or adaptive based on learned statistics?

2. **Transition inference**: Currently only update T when reward confirms a transition. Should we also use belief-weighted updates on failures?

3. **Initial site choice**: When agent starts with no current site, should first `act()` call use belief (uniform initially) or be random?

4. **Numerical stability**: Should we use log-space computations for very small beliefs?

5. **History tracking**: Should the agent store full observation history for analysis, or minimize memory usage?

---

**AGENT**: Researcher
**STATUS**: Draft v0.5 - Awaiting User Approval (INTEGRATE-AND-RESET + Dirichlet integration)
**NEXT**: User review → Resolve discussion points → QC Engineer writes tests → Lead Developer implements
