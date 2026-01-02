"""Unit tests for simulation utilities."""

import numpy as np
import pandas as pd
import pytest

from foraging.environments import RestlessBanditEnv
from foraging.utils import simulate_session


class TestSimulateSession:
    """Tests for simulate_session utility function."""

    def test_simulate_session_length(self):
        env = RestlessBanditEnv(seed=42)
        result = simulate_session(env, n_attempts=100)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 100

    def test_simulate_session_columns(self):
        env = RestlessBanditEnv(seed=42)
        result = simulate_session(env, n_attempts=10)
        expected_cols = ["attempt", "reward", "active_site", "visit_length"]
        assert list(result.columns) == expected_cols

    def test_simulate_session_with_policy(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        # Policy that always chooses site 2
        policy = lambda e: 2
        result = simulate_session(env, n_attempts=10, policy=policy)
        np.testing.assert_array_equal(result["attempt"].values, np.full(10, 2))

    def test_simulate_session_default_policy(self):
        env = RestlessBanditEnv(n_sites=3, seed=42)
        result = simulate_session(env, n_attempts=100)
        # Random uniform should hit all sites
        assert set(result["attempt"].values) == {0, 1, 2}

    def test_simulate_session_reproducible(self):
        env1 = RestlessBanditEnv(n_sites=3, seed=42)
        env2 = RestlessBanditEnv(n_sites=3, seed=42)
        r1 = simulate_session(env1, n_attempts=50)
        r2 = simulate_session(env2, n_attempts=50)
        np.testing.assert_array_equal(r1["reward"].values, r2["reward"].values)
        np.testing.assert_array_equal(r1["active_site"].values, r2["active_site"].values)

    def test_simulate_session_resets_by_default(self):
        env = RestlessBanditEnv(seed=42)
        env.step(0)
        env.step(0)
        result = simulate_session(env, n_attempts=10)
        # Should have reset, so history length matches n_attempts
        assert len(result) == 10

    def test_simulate_session_no_reset(self):
        env = RestlessBanditEnv(seed=42)
        env.step(0)
        env.step(0)
        result = simulate_session(env, n_attempts=10, reset=False)
        # Should not reset, so history includes prior steps
        assert len(result) == 12

    def test_simulate_session_updates_env_state(self):
        env = RestlessBanditEnv(seed=42)
        simulate_session(env, n_attempts=50)
        assert env.n_attempts == 50

    def test_simulate_session_greedy_policy(self):
        """Test with a greedy policy that always picks the last rewarding site."""
        env = RestlessBanditEnv(
            n_sites=2, p_active=1.0, p_inactive=0.0,
            p_stay=1.0, initial_site=0, seed=42
        )

        def greedy_policy(e):
            if e.last_reward == 1:
                return e.last_site
            return 0  # Default to site 0

        result = simulate_session(env, n_attempts=10, policy=greedy_policy)
        # With p_stay=1.0, site 0 is always active
        # Greedy should stick to site 0 after first reward
        assert all(result["reward"].values == 1)
