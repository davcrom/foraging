# Test Plan: Restless Multi-Armed Bandit Environment

**Version**: 1.0
**Author**: Test Designer
**Date**: 2026-01-02
**Specification**: `.agents/specs/restless_bandit_env_spec.md`

---

## Test Categories

### 1. Initialization Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_default_initialization` | Create env with defaults | n_sites=2, p_active=0.8, p_inactive=0.0 |
| `test_custom_n_sites` | Create env with n_sites=5 | n_sites property returns 5 |
| `test_custom_probabilities` | Set p_active=0.6, p_inactive=0.1 | Probabilities stored correctly |
| `test_initial_site_random` | initial_site="random" | active_site in valid range |
| `test_initial_site_specific` | initial_site=2 with n_sites=4 | active_site == 2 |
| `test_invalid_initial_site` | initial_site >= n_sites | Raises ValueError |
| `test_seed_reproducibility` | Same seed produces same initial state | Two envs with same seed start identically |

### 2. Transition Matrix Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_uniform_matrix` | "uniform" preset | Rows sum to 1, diagonal = p_stay, off-diagonal uniform |
| `test_cyclic_matrix` | "cyclic" preset | Each row has single 1 at (i+1) mod n |
| `test_random_walk_matrix` | "random_walk" preset | Tridiagonal structure, rows sum to 1 |
| `test_sticky_matrix` | "sticky" preset | Higher p_stay than uniform default |
| `test_custom_matrix` | User-provided np.ndarray | Matrix used as-is |
| `test_invalid_matrix_shape` | Wrong shape matrix | Raises ValueError |
| `test_invalid_matrix_rows` | Rows don't sum to 1 | Raises ValueError |
| `test_invalid_preset_name` | Unknown preset string | Raises ValueError |

### 3. Reward Generation Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_reward_at_active_site` | Attempt at active site with p_active=1.0 | Always returns 1 |
| `test_no_reward_at_inactive_site` | Attempt at inactive site with p_inactive=0.0 | Always returns 0 |
| `test_probabilistic_reward` | p_active=0.5 over many attempts | ~50% reward rate (statistical) |
| `test_reward_is_binary` | Any attempt | reward ∈ {0, 1} |

### 4. State Transition Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_transition_after_attempt` | Check active_site can change after step() | Transitions occur per matrix |
| `test_cyclic_transition_sequence` | "cyclic" matrix over n_sites attempts | Sites cycle 0→1→2→...→0 |
| `test_deterministic_stay` | p_stay=1.0 | active_site never changes |
| `test_deterministic_switch` | p_stay=0.0, uniform | active_site always changes |
| `test_transition_statistics` | Many attempts with known p_stay | Empirical rate ≈ p_stay (statistical) |

### 5. Forced Switching Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_max_active_duration_enforced` | max_active_duration=3, p_stay=1.0 | Must switch after 3 attempts |
| `test_forced_switch_to_different_site` | Forced switch | New site ≠ old site |
| `test_no_forced_switch_when_disabled` | max_active_duration=None | No forced switching |
| `test_active_duration_resets_on_switch` | After switch | active_duration resets to 0 |

### 6. Visit Tracking Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_visit_length_increments` | Consecutive attempts at same site | visit_length increases by 1 |
| `test_visit_length_resets` | Switch to different site | visit_length resets to 1 |
| `test_visit_length_initial` | Before any attempts | visit_length == 0 |
| `test_visit_lengths_in_history` | After session | visit_lengths array accurate |

### 7. Property Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_n_attempts_increments` | After each step() | n_attempts increases by 1 |
| `test_last_site_tracking` | After step(site=2) | last_site == 2 |
| `test_last_reward_tracking` | After step with known reward | last_reward matches |
| `test_last_site_none_initially` | Before any attempts | last_site is None |
| `test_last_reward_none_initially` | Before any attempts | last_reward is None |
| `test_active_duration_tracking` | After transitions | Counts since last switch |

### 8. History Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_history_empty_initially` | Before attempts | All arrays empty |
| `test_history_records_attempts` | After step(site=1) | attempts array contains 1 |
| `test_history_records_rewards` | After step | rewards array matches returns |
| `test_history_records_active_sites` | After step | active_sites array accurate |
| `test_history_length_matches_attempts` | After n steps | All arrays length n |

### 9. Reset Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_reset_clears_history` | reset() after steps | history arrays empty |
| `test_reset_clears_counters` | reset() | n_attempts=0, visit_length=0 |
| `test_reset_clears_last_values` | reset() | last_site=None, last_reward=None |
| `test_reset_with_new_seed` | reset(seed=42) | Reproducible from new seed |
| `test_reset_preserves_config` | reset() | n_sites, probabilities unchanged |

### 10. Generate Session Tests

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_generate_session_length` | generate_session(n_attempts=100) | All arrays length 100 |
| `test_generate_session_with_policy` | Custom policy function | attempts match policy output |
| `test_generate_session_default_policy` | No policy provided | Random uniform attempts |
| `test_generate_session_reproducible` | Same seed | Identical results |
| `test_generate_session_resets_first` | Call after some steps | Starts fresh |

### 11. Edge Cases

| Test | Description | Acceptance Criteria |
|------|-------------|---------------------|
| `test_single_site` | n_sites=1 | No transitions possible, always active |
| `test_zero_p_active` | p_active=0.0 | Never rewards at active site |
| `test_equal_probabilities` | p_active=p_inactive=0.5 | Works correctly |
| `test_many_sites` | n_sites=100 | Handles large state space |

---

## Statistical Tests

These tests require larger sample sizes and tolerance thresholds:

| Test | Sample Size | Tolerance |
|------|-------------|-----------|
| `test_probabilistic_reward` | 1000 attempts | ±5% |
| `test_transition_statistics` | 1000 attempts | ±5% |

---

## Test File Location

`tests/unit/environments/test_restless_bandit.py`

---

**AGENT**: Test Designer
**STATUS**: ✅ Test Plan Complete
**NEXT**: Developer writes failing tests
