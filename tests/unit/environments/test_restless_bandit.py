"""Unit tests for RestlessBanditEnv.

Test plan: .agents/test_plans/restless_bandit_env_tests.md
Specification: .agents/specs/restless_bandit_env_spec.md
"""

import numpy as np
import pandas as pd
import pytest

from foraging.environments.restless_bandit import RestlessBanditEnv


class TestInitialization:
    """Tests for environment initialization."""

    def test_default_initialization(self):
        env = RestlessBanditEnv()
        assert env.n_sites == 2
        assert env.reward_dist == "bernoulli"
        assert env.p_active == 0.8
        assert env.p_inactive == 0.0

    def test_custom_n_sites(self):
        env = RestlessBanditEnv(n_sites=5)
        assert env.n_sites == 5

    def test_custom_probabilities(self):
        env = RestlessBanditEnv(p_active=0.6, p_inactive=0.1)
        assert env.p_active == 0.6
        assert env.p_inactive == 0.1

    def test_initial_site_random(self):
        env = RestlessBanditEnv(n_sites=5, initial_site="random", seed=42)
        assert 0 <= env.active_site < 5

    def test_initial_site_specific(self):
        env = RestlessBanditEnv(n_sites=4, initial_site=2)
        assert env.active_site == 2

    def test_invalid_initial_site(self):
        with pytest.raises(ValueError):
            RestlessBanditEnv(n_sites=4, initial_site=5)

    def test_seed_reproducibility(self):
        env1 = RestlessBanditEnv(n_sites=10, initial_site="random", seed=123)
        env2 = RestlessBanditEnv(n_sites=10, initial_site="random", seed=123)
        assert env1.active_site == env2.active_site

    def test_reward_dist_attribute(self):
        env = RestlessBanditEnv(reward_dist="bernoulli")
        assert env.reward_dist == "bernoulli"

    def test_invalid_reward_dist(self):
        with pytest.raises(ValueError):
            RestlessBanditEnv(reward_dist="gaussian")


class TestTransitionMatrix:
    """Tests for transition matrix generation and validation."""

    def test_uniform_matrix(self):
        env = RestlessBanditEnv(n_sites=3, transition_matrix="uniform", p_stay=0.6)
        T = env.transition_matrix
        assert T.shape == (3, 3)
        # Rows sum to 1
        np.testing.assert_array_almost_equal(T.sum(axis=1), np.ones(3))
        # Diagonal = p_stay
        np.testing.assert_array_almost_equal(np.diag(T), np.full(3, 0.6))
        # Off-diagonal uniform
        for i in range(3):
            off_diag = [T[i, j] for j in range(3) if j != i]
            np.testing.assert_array_almost_equal(off_diag, np.full(2, 0.2))

    def test_cyclic_matrix_deterministic(self):
        """Cyclic with p_stay=0 should always transition to next site."""
        env = RestlessBanditEnv(n_sites=4, transition_matrix="cyclic", p_stay=0.0)
        T = env.transition_matrix
        expected = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
        ], dtype=float)
        np.testing.assert_array_equal(T, expected)

    def test_cyclic_matrix_with_p_stay(self):
        """Cyclic preset should respect p_stay."""
        env = RestlessBanditEnv(n_sites=4, transition_matrix="cyclic", p_stay=0.8)
        T = env.transition_matrix
        assert T.shape == (4, 4)
        np.testing.assert_array_almost_equal(T.sum(axis=1), np.ones(4))
        np.testing.assert_array_almost_equal(np.diag(T), np.full(4, 0.8))
        # Off-diagonal: only next site has probability (1 - p_stay)
        for i in range(4):
            next_site = (i + 1) % 4
            assert T[i, next_site] == pytest.approx(0.2)
            for j in range(4):
                if j != i and j != next_site:
                    assert T[i, j] == 0.0

    def test_cyclic_transition_statistics_with_p_stay(self):
        """Cyclic transitions should stay with probability p_stay."""
        env = RestlessBanditEnv(
            n_sites=4, transition_matrix="cyclic", p_stay=0.7,
            initial_site=0, seed=42
        )
        stays = 0
        n_trials = 1000
        for _ in range(n_trials):
            before = env.active_site
            env.step(0)
            if env.active_site == before:
                stays += 1
        rate = stays / n_trials
        assert 0.65 <= rate <= 0.75, f"Expected ~0.7 stay rate, got {rate}"

    def test_random_walk_matrix(self):
        env = RestlessBanditEnv(n_sites=4, transition_matrix="random_walk", p_stay=0.5)
        T = env.transition_matrix
        assert T.shape == (4, 4)
        # Rows sum to 1
        np.testing.assert_array_almost_equal(T.sum(axis=1), np.ones(4))

    def test_sticky_matrix(self):
        env_uniform = RestlessBanditEnv(n_sites=3, transition_matrix="uniform")
        env_sticky = RestlessBanditEnv(n_sites=3, transition_matrix="sticky")
        # Sticky should have higher diagonal than uniform default
        assert np.diag(env_sticky.transition_matrix).mean() >= np.diag(env_uniform.transition_matrix).mean()

    def test_custom_matrix(self):
        custom = np.array([[0.9, 0.1], [0.3, 0.7]])
        env = RestlessBanditEnv(n_sites=2, transition_matrix=custom)
        np.testing.assert_array_equal(env.transition_matrix, custom)

    def test_invalid_matrix_shape(self):
        with pytest.raises(ValueError):
            RestlessBanditEnv(n_sites=3, transition_matrix=np.array([[0.5, 0.5]]))

    def test_invalid_matrix_rows(self):
        with pytest.raises(ValueError):
            RestlessBanditEnv(n_sites=2, transition_matrix=np.array([[0.5, 0.3], [0.5, 0.5]]))

    def test_invalid_preset_name(self):
        with pytest.raises(ValueError):
            RestlessBanditEnv(transition_matrix="invalid_preset")


class TestBernoulliRewardGeneration:
    """Tests for Bernoulli reward generation (reward_dist='bernoulli')."""

    def test_reward_at_active_site(self):
        env = RestlessBanditEnv(
            n_sites=2, reward_dist="bernoulli", p_active=1.0,
            p_stay=1.0, initial_site=0, seed=42
        )
        for _ in range(10):
            reward, _ = env.step(0)
            assert reward == 1

    def test_no_reward_at_inactive_site(self):
        env = RestlessBanditEnv(
            n_sites=2, reward_dist="bernoulli", p_inactive=0.0,
            p_stay=1.0, initial_site=0, seed=42
        )
        for _ in range(10):
            reward, _ = env.step(1)
            assert reward == 0

    def test_probabilistic_reward(self):
        env = RestlessBanditEnv(
            n_sites=2, reward_dist="bernoulli", p_active=0.5,
            p_stay=1.0, initial_site=0, seed=42
        )
        rewards = [env.step(0)[0] for _ in range(1000)]
        rate = np.mean(rewards)
        assert 0.45 <= rate <= 0.55, f"Expected ~0.5, got {rate}"

    def test_reward_is_binary(self):
        env = RestlessBanditEnv(reward_dist="bernoulli", seed=42)
        for _ in range(100):
            reward, _ = env.step(0)
            assert reward in {0, 1}


class TestStateTransitions:
    """Tests for state transition dynamics."""

    def test_transition_after_attempt(self):
        # With p_stay=0, should always switch
        env = RestlessBanditEnv(n_sites=2, p_stay=0.0, transition_matrix="uniform", seed=42)
        initial = env.active_site
        env.step(0)
        # Should have switched
        assert env.active_site != initial

    def test_cyclic_transition_sequence(self):
        """Cyclic with p_stay=0 should deterministically cycle through sites."""
        env = RestlessBanditEnv(
            n_sites=4, transition_matrix="cyclic", p_stay=0.0,
            initial_site=0, seed=42
        )
        sites = [env.active_site]
        for _ in range(4):
            env.step(0)
            sites.append(env.active_site)
        assert sites == [0, 1, 2, 3, 0]

    def test_deterministic_stay(self):
        env = RestlessBanditEnv(n_sites=3, p_stay=1.0, transition_matrix="uniform", initial_site=1, seed=42)
        for _ in range(20):
            env.step(0)
            assert env.active_site == 1

    def test_deterministic_switch(self):
        env = RestlessBanditEnv(n_sites=3, p_stay=0.0, transition_matrix="uniform", seed=42)
        for _ in range(20):
            before = env.active_site
            env.step(0)
            assert env.active_site != before

    def test_transition_statistics(self):
        env = RestlessBanditEnv(n_sites=2, p_stay=0.7, transition_matrix="uniform", seed=42)
        stays = 0
        for _ in range(1000):
            before = env.active_site
            env.step(0)
            if env.active_site == before:
                stays += 1
        rate = stays / 1000
        assert 0.65 <= rate <= 0.75, f"Expected ~0.7 stay rate, got {rate}"


class TestForcedSwitching:
    """Tests for max_active_duration forced switching."""

    def test_max_active_duration_enforced(self):
        env = RestlessBanditEnv(
            n_sites=3, p_stay=1.0, transition_matrix="uniform",
            max_active_duration=3, initial_site=0, seed=42
        )
        # First 3 attempts should stay at site 0
        for i in range(3):
            assert env.active_site == 0, f"Should still be at site 0 on attempt {i}"
            env.step(0)
        # After 3rd attempt, must have switched
        assert env.active_site != 0

    def test_forced_switch_to_different_site(self):
        env = RestlessBanditEnv(
            n_sites=3, p_stay=1.0, max_active_duration=2, initial_site=0, seed=42
        )
        env.step(0)
        env.step(0)  # This triggers forced switch
        assert env.active_site != 0

    def test_no_forced_switch_when_disabled(self):
        env = RestlessBanditEnv(
            n_sites=2, p_stay=1.0, max_active_duration=None, initial_site=0, seed=42
        )
        for _ in range(100):
            env.step(0)
        assert env.active_site == 0

    def test_active_duration_resets_on_switch(self):
        env = RestlessBanditEnv(n_sites=2, p_stay=0.0, seed=42)
        env.step(0)  # Will switch
        assert env.active_duration == 0


class TestVisitTracking:
    """Tests for agent visit tracking."""

    def test_visit_length_increments(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(0)
        assert env.visit_length == 1
        env.step(0)
        assert env.visit_length == 2
        env.step(0)
        assert env.visit_length == 3

    def test_visit_length_resets(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(0)
        env.step(0)
        assert env.visit_length == 2
        env.step(1)  # Switch site
        assert env.visit_length == 1

    def test_visit_length_initial(self):
        env = RestlessBanditEnv(seed=42)
        assert env.visit_length == 0

    def test_visit_lengths_in_history(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(0)
        env.step(0)
        env.step(1)
        env.step(1)
        env.step(1)
        expected = [1, 2, 1, 2, 3]
        np.testing.assert_array_equal(env.history["visit_length"].values, expected)


class TestProperties:
    """Tests for attribute accessors."""

    def test_n_attempts_increments(self):
        env = RestlessBanditEnv(seed=42)
        assert env.n_attempts == 0
        env.step(0)
        assert env.n_attempts == 1
        env.step(1)
        assert env.n_attempts == 2

    def test_last_site_tracking(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(2)
        assert env.last_site == 2
        env.step(0)
        assert env.last_site == 0

    def test_last_reward_tracking(self):
        env = RestlessBanditEnv(p_active=1.0, p_stay=1.0, initial_site=0, seed=42)
        env.step(0)
        assert env.last_reward == 1

    def test_last_site_none_initially(self):
        env = RestlessBanditEnv(seed=42)
        assert env.last_site is None

    def test_last_reward_none_initially(self):
        env = RestlessBanditEnv(seed=42)
        assert env.last_reward is None

    def test_active_duration_tracking(self):
        env = RestlessBanditEnv(n_sites=2, p_stay=1.0, initial_site=0, seed=42)
        assert env.active_duration == 0
        env.step(0)
        assert env.active_duration == 1
        env.step(0)
        assert env.active_duration == 2


class TestHistory:
    """Tests for history tracking (DataFrame)."""

    def test_history_empty_initially(self):
        env = RestlessBanditEnv(seed=42)
        h = env.history
        assert isinstance(h, pd.DataFrame)
        assert len(h) == 0
        assert list(h.columns) == ["attempt", "reward", "active_site", "visit_length"]

    def test_history_records_attempts(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(1)
        env.step(2)
        np.testing.assert_array_equal(env.history["attempt"].values, [1, 2])

    def test_history_records_rewards(self):
        env = RestlessBanditEnv(p_active=1.0, p_stay=1.0, initial_site=0, seed=42)
        r1, _ = env.step(0)
        r2, _ = env.step(1)
        np.testing.assert_array_equal(env.history["reward"].values, [r1, r2])

    def test_history_records_active_sites(self):
        env = RestlessBanditEnv(
            n_sites=4, transition_matrix="cyclic", p_stay=0.0,
            initial_site=0, seed=42
        )
        env.step(0)
        env.step(0)
        env.step(0)
        # Active sites at time of each attempt: 0, 1, 2
        np.testing.assert_array_equal(env.history["active_site"].values, [0, 1, 2])

    def test_history_length_matches_attempts(self):
        env = RestlessBanditEnv(seed=42)
        for _ in range(17):
            env.step(0)
        h = env.history
        assert len(h) == 17


class TestReset:
    """Tests for reset functionality."""

    def test_reset_clears_history(self):
        env = RestlessBanditEnv(seed=42)
        env.step(0)
        env.step(1)
        env.reset()
        assert len(env.history) == 0

    def test_reset_clears_counters(self):
        env = RestlessBanditEnv(seed=42)
        env.step(0)
        env.step(0)
        env.reset()
        assert env.n_attempts == 0
        assert env.visit_length == 0

    def test_reset_clears_last_values(self):
        env = RestlessBanditEnv(seed=42)
        env.step(0)
        env.reset()
        assert env.last_site is None
        assert env.last_reward is None

    def test_reset_with_new_seed(self):
        env = RestlessBanditEnv(n_sites=10, initial_site="random", seed=1)
        env.reset(seed=42)
        site1 = env.active_site
        env.reset(seed=42)
        site2 = env.active_site
        assert site1 == site2

    def test_reset_preserves_config(self):
        env = RestlessBanditEnv(n_sites=5, p_active=0.6, seed=42)
        env.step(0)
        env.reset()
        assert env.n_sites == 5
        assert env.p_active == 0.6


class TestGenerateWorld:
    """Tests for world state pre-generation."""

    def test_generate_world_length(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        result = env.generate_world(n_attempts=100)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 100

    def test_generate_world_columns(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        result = env.generate_world(n_attempts=10)
        expected_cols = ["active_site", "reward_0", "reward_1", "reward_2"]
        assert list(result.columns) == expected_cols

    def test_generate_world_active_sites_valid(self):
        env = RestlessBanditEnv(n_sites=4, seed=42)
        result = env.generate_world(n_attempts=100)
        assert all(0 <= s < 4 for s in result["active_site"])

    def test_generate_world_rewards_binary(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        result = env.generate_world(n_attempts=100)
        for site in range(3):
            assert set(result[f"reward_{site}"].unique()).issubset({0, 1})

    def test_generate_world_reproducible(self):
        env1 = RestlessBanditEnv(n_sites=3, seed=42)
        env2 = RestlessBanditEnv(n_sites=3, seed=42)
        r1 = env1.generate_world(n_attempts=50)
        r2 = env2.generate_world(n_attempts=50)
        pd.testing.assert_frame_equal(r1, r2)

    def test_generate_world_cyclic_transitions(self):
        """Cyclic with p_stay=0 should deterministically cycle in generate_world."""
        env = RestlessBanditEnv(
            n_sites=4, transition_matrix="cyclic", p_stay=0.0,
            initial_site=0, seed=42
        )
        result = env.generate_world(n_attempts=8)
        # Should cycle: 0, 1, 2, 3, 0, 1, 2, 3
        expected = [0, 1, 2, 3, 0, 1, 2, 3]
        np.testing.assert_array_equal(result["active_site"].values, expected)

    def test_generate_world_deterministic_rewards(self):
        env = RestlessBanditEnv(
            n_sites=2, p_active=1.0, p_inactive=0.0,
            p_stay=1.0, initial_site=0, seed=42
        )
        result = env.generate_world(n_attempts=10)
        # Site 0 is always active, so reward_0 should always be 1
        np.testing.assert_array_equal(result["reward_0"].values, np.ones(10))
        # Site 1 is never active, so reward_1 should always be 0
        np.testing.assert_array_equal(result["reward_1"].values, np.zeros(10))

    def test_generate_world_preserves_env_state(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        env.step(0)
        env.step(1)
        original_n_attempts = env.n_attempts
        original_active = env.active_site
        env.generate_world(n_attempts=100)
        # Environment state should be preserved
        assert env.n_attempts == original_n_attempts
        assert env.active_site == original_active

    def test_generate_world_counterfactual(self):
        """Test that we can use generate_world for counterfactual analysis."""
        env = RestlessBanditEnv(n_sites=2, p_active=1.0, p_inactive=0.0, seed=42)
        world = env.generate_world(n_attempts=10)
        # For each attempt, the reward at the active site should be 1
        for t in range(10):
            active = world.loc[t, "active_site"]
            assert world.loc[t, f"reward_{active}"] == 1


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_site(self):
        env = RestlessBanditEnv(n_sites=1, p_active=1.0, seed=42)
        for _ in range(10):
            reward, _ = env.step(0)
            assert reward == 1
            assert env.active_site == 0

    def test_zero_p_active(self):
        env = RestlessBanditEnv(p_active=0.0, p_stay=1.0, initial_site=0, seed=42)
        for _ in range(10):
            reward, _ = env.step(0)
            assert reward == 0

    def test_equal_probabilities(self):
        env = RestlessBanditEnv(p_active=0.5, p_inactive=0.5, seed=42)
        # Should work without errors
        for _ in range(10):
            reward, _ = env.step(0)
            assert reward in {0, 1}

    def test_many_sites(self):
        env = RestlessBanditEnv(n_sites=100, seed=42)
        assert env.n_sites == 100
        assert 0 <= env.active_site < 100
        env.step(50)
        assert env.n_attempts == 1
