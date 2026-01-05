# HierarchicalBetaAgent Specification v1.0

## Overview

Hierarchical Bayesian RL agent that explicitly models the "one-hot" structure of foraging environments where one site is active (high reward probability) and others are inactive (low reward probability).

**Three-level hierarchical inference:**
1. **Level 1**: Which site is currently active (categorical distribution)
2. **Level 2**: Reward probability when site is active (Beta distribution)
3. **Level 3**: Reward probability when site is inactive (Beta distribution)

**Key insight:** Unlike Dirichlet-Multinomial which only uses rewards, this agent uses both rewards AND failures to estimate p_active and p_inactive, enabling richer inference about environment structure.

## Generative Model

```
# Top level: which site is active?
z ~ Categorical(π)        # z ∈ {0, 1, ..., n_sites-1}
π ~ Dirichlet(γ)          # prior over activity distribution

# Mid level: reward probabilities
θ_active ~ Beta(α_active, β_active)       # P(reward | site is active)
θ_inactive ~ Beta(α_inactive, β_inactive) # P(reward | site is inactive)

# Observation model
for site i:
    if i == z:  # site i is active
        r_i ~ Bernoulli(θ_active)
    else:       # site i is inactive
        r_i ~ Bernoulli(θ_inactive)
```

**Assumptions:**
- Exactly one site is active at each timestep
- Active site has high reward probability (e.g., θ_active ~ 0.8)
- Inactive sites have low reward probability (e.g., θ_inactive ~ 0.1)
- Active site can transition over time (via transition matrix)

## Inference

### Posterior over Active Site

Given observations, compute posterior over which site is active:

```python
# For each site j, compute likelihood
for j in range(n_sites):
    # Likelihood site j is active
    L_active[j] = (
        θ_active^(reward) * (1-θ_active)^(1-reward)  # at visited site
        * prod_i≠visited (θ_inactive if r_i else (1-θ_inactive))  # at others
    )

# Posterior (Bayes rule)
P(z=j | obs) ∝ π[j] * L_active[j]
```

### Posterior over Reward Probabilities

**For θ_active** (Beta-Bernoulli conjugacy):
```python
# Aggregate rewards/failures when site was believed active
α_active_post = α_active_prior + Σ(rewards when active)
β_active_post = β_active_prior + Σ(failures when active)

# Posterior mean
E[θ_active] = α_active_post / (α_active_post + β_active_post)
```

**For θ_inactive** (similar):
```python
α_inactive_post = α_inactive_prior + Σ(rewards when inactive)
β_inactive_post = β_inactive_prior + Σ(failures when inactive)
```

### Transition Learning

Similar to Dirichlet-Multinomial agent:
```python
# When we believe site i was active and now site j appears active
T_alpha[i, j] += P(site i was active) * P(site j is active now)
```

## Algorithm Sketch

```python
def observe(self, site: int, reward: int):
    # Step 1: Infer which site was likely active before this observation
    # (using previous belief)

    # Step 2: Update transition matrix

    # Step 3: Update Beta posteriors for θ_active and θ_inactive
    # Weight updates by belief about which sites were active/inactive

    # Step 4: Update belief over which site is currently active
    # Using Bayes rule with Beta-Bernoulli likelihoods

    # Step 5: Forward prediction through transitions
    # belief_next = T.T @ belief_current

def act(self) -> int:
    # Sample site based on belief (with temperature or Thompson sampling)
    # belief[i] = P(site i is active | all observations)
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_sites` | int | required | Number of foraging sites |
| `alpha_active` | float | 8.0 | Beta prior: successes when active |
| `beta_active` | float | 2.0 | Beta prior: failures when active |
| `alpha_inactive` | float | 1.0 | Beta prior: successes when inactive |
| `beta_inactive` | float | 9.0 | Beta prior: failures when inactive |
| `gamma_0` | float | 1.0 | Dirichlet prior for activity distribution |
| `T_alpha_0` | float | 1.0 | Transition prior concentration |
| `beta_temp` | float | 1.0 | Softmax temperature for action selection |
| `thompson_sampling` | bool | True | Sample from posteriors vs use means |
| `seed` | int/None | None | Random seed |

**Prior implications:**
- alpha_active=8, beta_active=2 → E[θ_active] = 0.8
- alpha_inactive=1, beta_inactive=9 → E[θ_inactive] = 0.1

## Interface

```python
class HierarchicalBetaAgent(BaseForagingAgent):
    # State
    belief: np.ndarray             # P(site i active | obs)
    alpha_active_post: float       # Beta posterior for p(reward | active)
    beta_active_post: float
    alpha_inactive_post: float     # Beta posterior for p(reward | inactive)
    beta_inactive_post: float
    gamma: np.ndarray              # Dirichlet posterior for activity distribution
    T_alpha: np.ndarray            # Transition posterior

    # Properties
    theta_active: float            # E[p(reward | active)]
    theta_inactive: float          # E[p(reward | inactive)]
    expected_T: np.ndarray         # E[T]

    # Methods
    reset() → None
    act() → int
    observe(site: int, reward: int) → None
    get_state() → dict
    set_state(state: dict) → None
```

## Comparison with Dirichlet-Multinomial Agent

| Aspect | Dirichlet-Multinomial | Hierarchical Beta |
|--------|----------------------|-------------------|
| **Evidence** | Rewards only | Rewards AND failures |
| **Parameters** | α per site | θ_active, θ_inactive shared |
| **Assumptions** | p_inactive ≈ 0 | p_inactive > 0 but small |
| **Learns** | Which site rewards most | p_active and p_inactive explicitly |
| **Best for** | Sparse rewards | When failures are informative |
| **Complexity** | Lower | Higher (more inference) |

## Advantages

1. **Uses both rewards and failures** - failures at "active" site vs "inactive" site have different meanings
2. **Explicitly models environment structure** - learns θ_active and θ_inactive
3. **More sample efficient** when p_inactive > 0 - failures provide information
4. **Principled uncertainty** - Beta distributions capture uncertainty in reward rates

## Challenges

1. **Credit assignment** - need to infer which site was active from partial observations
2. **Computational cost** - more complex inference than Dirichlet-Multinomial
3. **Multiple hypotheses** - maintain beliefs over which site is active

## Acceptance Criteria

### Generative Model
- [ ] AC1: Model includes z (active site), θ_active, θ_inactive
- [ ] AC2: Observations generated via Bernoulli(θ) with θ depending on z
- [ ] AC3: Prior: θ_active ~ Beta(α_a, β_a), θ_inactive ~ Beta(α_i, β_i)
- [ ] AC4: Prior: π ~ Dirichlet(γ)

### Inference
- [ ] AC5: Posterior over z computed via Bayes rule with Beta-Bernoulli likelihood
- [ ] AC6: Beta posteriors updated using conjugacy (α+successes, β+failures)
- [ ] AC7: Updates weighted by belief about which sites are active/inactive
- [ ] AC8: belief sums to 1 (valid probability distribution)

### Transition Learning
- [ ] AC9: T_alpha updated based on inferred state transitions
- [ ] AC10: expected_T rows sum to 1

### Thompson Sampling
- [ ] AC11: Can sample θ_active ~ Beta(α_post, β_post)
- [ ] AC12: Can sample θ_inactive ~ Beta(α_post, β_post)
- [ ] AC13: Can sample z ~ Categorical(belief)
- [ ] AC14: Can sample T from Dirichlet posterior

### Integration
- [ ] AC15: Integrates with RestlessBanditEnv
- [ ] AC16: State serialization round-trips
- [ ] AC17: Produces valid action selection

## Implementation Notes

**This is a research specification only** - implementation deferred until after Dirichlet-Multinomial agent is complete and validated.

**Key implementation challenges:**
1. Efficient belief update over which site is active
2. Proper weighting of Beta updates by uncertain beliefs
3. Numerical stability with small probabilities
4. Comparison framework with Dirichlet-Multinomial agent

**Recommended approach:**
- Start with simplified version (known θ_active, θ_inactive)
- Add learning of θ_active, θ_inactive
- Add transition learning
- Validate against known environments
- Compare with Dirichlet-Multinomial agent

## Files

```
src/foraging/agents/hierarchical_beta.py  # (future)
tests/unit/agents/test_hierarchical_beta.py  # (future)
```
