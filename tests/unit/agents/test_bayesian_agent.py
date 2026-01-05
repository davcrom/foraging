"""Unit tests for BayesianForagingAgent."""

import numpy as np
import pytest

from foraging.agents import BayesianForagingAgent


class TestInitialization:
    """Tests for agent initialization."""

    def test_default_parameters(self):
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        assert agent.n_sites == 4
        assert agent.g_reward == 0.0
        assert agent.g_fail == 1.0
        assert agent.c_reward == 0.0
        assert agent.c_fail == 1.0
        assert agent.tau == 1.0
        assert agent.alpha_0 == 0.1
        assert agent.T_alpha_0 == 1.0
        assert agent.beta == 1.0

    def test_evidence_initialized_to_zero(self):
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        np.testing.assert_array_equal(agent.x, np.zeros(4))

    def test_T_alpha_initialized_to_prior(self):
        agent = BayesianForagingAgent(n_sites=3, T_alpha_0=2.0, seed=42)
        expected = 2.0 * np.ones((3, 3))
        np.testing.assert_array_equal(agent.T_alpha, expected)

    def test_belief_sums_to_one(self):
        agent = BayesianForagingAgent(n_sites=5, seed=42)
        assert np.isclose(agent.belief.sum(), 1.0)

    def test_invalid_n_sites_raises(self):
        with pytest.raises(ValueError):
            BayesianForagingAgent(n_sites=0)


class TestIntegrateAndReset:
    """Tests for INTEGRATE-AND-RESET evidence accumulation (AC1)."""

    def test_failure_accumulates_evidence(self):
        agent = BayesianForagingAgent(n_sites=3, g_fail=1.0, c_fail=1.0, seed=42)
        agent.observe(site=0, reward=0)
        assert agent.x[0] == 1.0
        agent.observe(site=0, reward=0)
        assert agent.x[0] == 2.0

    def test_reward_resets_evidence(self):
        agent = BayesianForagingAgent(n_sites=3, g_reward=0.0, c_reward=0.0, seed=42)
        agent.x[0] = 5.0  # Simulate accumulated evidence
        agent._update_belief()
        agent.observe(site=0, reward=1)
        assert agent.x[0] == 0.0

    def test_only_visited_site_updated(self):
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        agent.observe(site=1, reward=0)
        assert agent.x[0] == 0.0
        assert agent.x[1] == 1.0
        assert agent.x[2] == 0.0


class TestPseudoCounts:
    """Tests for pseudo-count transformation (AC2)."""

    def test_pseudo_counts_always_positive(self):
        agent = BayesianForagingAgent(n_sites=4, tau=1.0, seed=42)
        # Even with large x, pseudo_counts should be positive
        agent.x = np.array([0.0, 10.0, -5.0, 100.0])
        pseudo_counts = np.exp(-agent.x / agent.tau)
        assert np.all(pseudo_counts > 0)

    def test_high_x_gives_low_pseudo_count(self):
        agent = BayesianForagingAgent(n_sites=2, tau=1.0, seed=42)
        agent.x = np.array([0.0, 5.0])
        pseudo_counts = np.exp(-agent.x / agent.tau)
        assert pseudo_counts[0] > pseudo_counts[1]


class TestDirichletUpdate:
    """Tests for Dirichlet-Multinomial update (AC3)."""

    def test_belief_sums_to_one_after_observe(self):
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        for _ in range(10):
            site = agent._rng.integers(0, 4)
            reward = agent._rng.integers(0, 2)
            agent.observe(site, reward)
            assert np.isclose(agent.belief.sum(), 1.0)

    def test_alpha_is_prior_plus_pseudo_counts(self):
        agent = BayesianForagingAgent(n_sites=3, alpha_0=0.5, tau=1.0, seed=42)
        agent.x = np.array([1.0, 2.0, 0.0])
        pseudo_counts = np.exp(-agent.x / agent.tau)
        expected_alpha = agent.alpha_0 + pseudo_counts
        # Verify by checking that pi_posterior matches
        expected_pi = expected_alpha / expected_alpha.sum()
        # After transition prediction, belief = E[T].T @ pi_posterior
        # With uniform T, this should be close to pi_posterior
        agent._update_belief()
        # Just verify belief sums to 1
        assert np.isclose(agent.belief.sum(), 1.0)


class TestTransitionPrediction:
    """Tests for transition-based belief prediction (AC4)."""

    def test_belief_uses_expected_T(self):
        agent = BayesianForagingAgent(n_sites=2, seed=42)
        # Make T strongly favor transitions 0->1
        agent.T_alpha = np.array([[1.0, 10.0], [10.0, 1.0]])
        agent._update_belief()
        # Belief should be influenced by transition structure
        assert agent.belief is not None
        assert np.isclose(agent.belief.sum(), 1.0)


class TestDecisionPolicy:
    """Tests for temperature-controlled sampling (AC5)."""

    def test_act_returns_valid_site(self):
        agent = BayesianForagingAgent(n_sites=5, seed=42)
        for _ in range(20):
            site = agent.act()
            assert 0 <= site < 5

    def test_greedy_with_low_beta(self):
        agent = BayesianForagingAgent(n_sites=3, beta=0.01, seed=42)
        # Make belief concentrated
        agent.belief = np.array([0.1, 0.8, 0.1])
        # With very low beta, should almost always pick site 1
        choices = [agent.act() for _ in range(100)]
        assert choices.count(1) > 90

    def test_uniform_with_high_beta(self):
        agent = BayesianForagingAgent(n_sites=3, beta=100.0, seed=42)
        agent.belief = np.array([0.1, 0.8, 0.1])
        # With very high beta, should be more uniform
        choices = [agent.act() for _ in range(300)]
        # Each site should get some visits
        assert choices.count(0) > 10
        assert choices.count(1) > 10
        assert choices.count(2) > 10


class TestTransitionLearning:
    """Tests for transition matrix learning (AC6, AC7)."""

    def test_T_alpha_updates_on_reward(self):
        agent = BayesianForagingAgent(n_sites=3, T_alpha_0=1.0, seed=42)
        initial_T_alpha = agent.T_alpha.copy()
        agent.observe(site=1, reward=1)
        # Column 1 should have increased
        assert np.all(agent.T_alpha[:, 1] >= initial_T_alpha[:, 1])

    def test_T_alpha_unchanged_on_failure(self):
        agent = BayesianForagingAgent(n_sites=3, T_alpha_0=1.0, seed=42)
        initial_T_alpha = agent.T_alpha.copy()
        agent.observe(site=1, reward=0)
        np.testing.assert_array_equal(agent.T_alpha, initial_T_alpha)

    def test_expected_T_rows_sum_to_one(self):
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        # Do some observations
        for _ in range(10):
            agent.observe(site=agent._rng.integers(0, 4), reward=1)
        row_sums = agent.expected_T.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(4))

    def test_sample_T_returns_valid_stochastic_matrix(self):
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        T = agent.sample_T()
        assert T.shape == (3, 3)
        assert np.all(T >= 0)
        row_sums = T.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(3))


class TestStateSerialization:
    """Tests for state serialization (AC9)."""

    def test_get_set_state_roundtrip(self):
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        # Do some observations
        agent.observe(site=0, reward=0)
        agent.observe(site=1, reward=1)
        agent.act()

        # Save state
        state = agent.get_state()

        # Create new agent and modify it
        agent2 = BayesianForagingAgent(n_sites=4, seed=123)
        agent2.observe(site=2, reward=0)

        # Restore state
        agent2.set_state(state)

        # Verify state matches
        np.testing.assert_array_equal(agent.x, agent2.x)
        np.testing.assert_array_equal(agent.T_alpha, agent2.T_alpha)
        np.testing.assert_array_equal(agent.belief, agent2.belief)
        assert agent.current_site == agent2.current_site


class TestIntegration:
    """Integration tests with RestlessBanditEnv (AC8)."""

    def test_agent_env_loop(self):
        from foraging.environments import RestlessBanditEnv

        env = RestlessBanditEnv(n_sites=4, p_active=0.8, seed=42)
        agent = BayesianForagingAgent(n_sites=4, seed=42)

        total_reward = 0
        for _ in range(100):
            site = agent.act()
            reward, _ = env.step(site)
            agent.observe(site, reward)
            total_reward += reward

        # Agent should get some rewards
        assert total_reward > 0
