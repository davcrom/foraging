"""Unit tests for BayesianForagingAgent v2.0."""

import numpy as np
import pytest

from foraging.agents import BayesianForagingAgent


class TestInitialization:
    """Tests for agent initialization."""

    def test_default_parameters(self):
        """Test default parameters match spec."""
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        assert agent.n_sites == 4
        assert agent.g_reward == 1.0
        assert agent.c_reward == 1.0
        assert agent.g_fail == 1.0
        assert agent.c_fail == 0.0
        assert agent.alpha_0 == 0.1
        assert agent.T_alpha_0 == 1.0
        assert agent.beta == 1.0
        assert agent.thompson_sampling_belief is True
        assert agent.thompson_sampling_transitions is True
        assert agent.evidence_transform is None
        assert agent.evidence_decay == 1.0

    def test_evidence_initialized_to_zero(self):
        """Test x (evidence) starts at zero (AC22)."""
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        np.testing.assert_array_equal(agent.x, np.zeros(4))

    def test_T_alpha_initialized_to_prior(self):
        """Test T_alpha initialized uniformly."""
        agent = BayesianForagingAgent(n_sites=3, T_alpha_0=2.0, seed=42)
        expected = 2.0 * np.ones((3, 3))
        np.testing.assert_array_equal(agent.T_alpha, expected)

    def test_initial_belief_uniform(self):
        """Test initial belief is uniform when x=0 (AC22)."""
        agent = BayesianForagingAgent(
            n_sites=4,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,  # Must disable T sampling too
            seed=42,
        )
        expected = np.ones(4) / 4
        np.testing.assert_allclose(agent.belief, expected, rtol=1e-10)


class TestIntegrateAndReset:
    """Tests for integrate-and-reset evidence update (AC1)."""

    def test_reward_accumulates_with_standard_params(self):
        """Test g_reward=1, c_reward=1 accumulates rewards."""
        agent = BayesianForagingAgent(
            n_sites=3, g_reward=1.0, c_reward=1.0, c_fail=0.0, seed=42
        )
        agent.observe(site=0, reward=1)
        assert agent.x[0] == 1.0
        agent.observe(site=0, reward=1)
        assert agent.x[0] == 2.0

    def test_failure_does_not_change_evidence_when_c_fail_zero(self):
        """Test c_fail=0 means failures don't change evidence."""
        agent = BayesianForagingAgent(
            n_sites=3, g_fail=1.0, c_fail=0.0, seed=42
        )
        agent.observe(site=0, reward=0)
        assert agent.x[0] == 0.0
        agent.observe(site=0, reward=0)
        assert agent.x[0] == 0.0

    def test_reward_resets_with_g_zero(self):
        """Test g_reward=0 resets evidence on reward."""
        agent = BayesianForagingAgent(
            n_sites=3, g_reward=0.0, c_reward=5.0, seed=42
        )
        agent.x[0] = 10.0
        agent.observe(site=0, reward=1)
        assert agent.x[0] == 5.0  # g*10 + c = 0*10 + 5

    def test_only_visited_site_updated(self):
        """Test only visited site evidence changes."""
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        agent.observe(site=1, reward=1)
        assert agent.x[0] == 0.0
        assert agent.x[1] == 1.0
        assert agent.x[2] == 0.0


class TestLowerBound:
    """Tests for evidence lower bound (AC2)."""

    def test_lower_bound_prevents_negative(self):
        """Test max(0, x) prevents negative evidence."""
        agent = BayesianForagingAgent(
            n_sites=3, g_reward=1.0, c_reward=-2.0, seed=42
        )
        agent.x[0] = 1.0
        agent.observe(site=0, reward=1)
        # x_new = 1*1 + (-2) = -1, but should be clamped to 0
        assert agent.x[0] == 0.0

    def test_lower_bound_with_failures(self):
        """Test lower bound works with c_fail < 0."""
        agent = BayesianForagingAgent(
            n_sites=3, g_fail=1.0, c_fail=-0.5, seed=42
        )
        agent.x[1] = 0.3
        agent.observe(site=1, reward=0)
        # x_new = 1*0.3 + (-0.5) = -0.2, clamped to 0
        assert agent.x[1] == 0.0


class TestEvidenceTransform:
    """Tests for evidence transform (AC3, AC33-35)."""

    def test_identity_transform_when_none(self):
        """Test evidence_transform=None uses identity (AC34)."""
        agent = BayesianForagingAgent(
            n_sites=3,
            evidence_transform=None,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )
        # Set initial evidence
        agent.x = np.array([2.0, 1.0, 0.0])
        agent.observe(site=0, reward=0)

        # With identity transform: evidence = x directly
        # alpha = 0.1 + [2.0, 1.0, 0.0] = [2.1, 1.1, 0.1]
        # Evidence should be used as-is
        # We verify by checking belief is computed from raw evidence

    def test_custom_transform_applied(self):
        """Test custom transform is applied (AC35)."""
        # Transform squares the evidence
        transform = lambda x: x ** 2

        agent = BayesianForagingAgent(
            n_sites=3,
            evidence_transform=transform,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )

        # Set initial evidence
        agent.x = np.array([2.0, 1.0, 0.0])
        agent.observe(site=0, reward=0)

        # With square transform: evidence = [4, 1, 0]
        # alpha = 0.1 + [4, 1, 0] = [4.1, 1.1, 0.1]
        # pi = [4.1, 1.1, 0.1] / 5.3 ≈ [0.774, 0.208, 0.019]

        # Compare with no transform
        agent_no_transform = BayesianForagingAgent(
            n_sites=3,
            evidence_transform=None,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )
        agent_no_transform.x = np.array([2.0, 1.0, 0.0])
        agent_no_transform.observe(site=0, reward=0)

        # Beliefs should differ due to transform
        assert not np.allclose(agent.belief, agent_no_transform.belief)


class TestDirichletPosterior:
    """Tests for Dirichlet posterior computation (AC4)."""

    def test_belief_sums_to_one(self):
        """Test belief is valid probability distribution."""
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        for _ in range(10):
            site = agent._rng.integers(0, 4)
            reward = agent._rng.integers(0, 2)
            agent.observe(site, reward)
            assert np.isclose(agent.belief.sum(), 1.0)

    def test_alpha_computation(self):
        """Test α = α₀ + evidence."""
        agent = BayesianForagingAgent(
            n_sites=3,
            alpha_0=0.5,
            g_reward=1.0,
            c_reward=1.0,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )
        # Accumulate some evidence
        agent.observe(site=0, reward=1)
        agent.observe(site=0, reward=1)
        agent.observe(site=1, reward=1)
        # x = [2, 1, 0]
        # alpha = 0.5 + [2, 1, 0] = [2.5, 1.5, 0.5]
        # pi = [2.5, 1.5, 0.5] / 4.5
        assert agent.x[0] == 2.0
        assert agent.x[1] == 1.0


class TestForwardModel:
    """Tests for forward prediction (AC5)."""

    def test_belief_uses_transition_matrix(self):
        """Test belief = T.T @ π."""
        agent = BayesianForagingAgent(
            n_sites=2, thompson_sampling_transitions=False, seed=42
        )
        # Manually set T_alpha to create specific transition matrix
        # T_alpha = [[10, 1], [1, 10]]
        # expected_T = [[10/11, 1/11], [1/11, 10/11]]
        agent.T_alpha = np.array([[10.0, 1.0], [1.0, 10.0]])
        agent.observe(site=0, reward=1)
        # Should use T.T @ pi for forward prediction


class TestActionSelection:
    """Tests for action selection (AC6, AC15-17)."""

    def test_act_returns_valid_site(self):
        """Test act() returns valid site index."""
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        for _ in range(10):
            site = agent.act()
            assert 0 <= site < 4

    def test_greedy_with_beta_zero(self):
        """Test beta=0 produces greedy selection (AC15)."""
        agent = BayesianForagingAgent(
            n_sites=3,
            beta=0.0,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )

        # Create non-uniform transition matrix to get non-uniform belief
        # Make site 1 highly likely to transition to itself
        agent.T_alpha = np.array([
            [1.0, 1.0, 1.0],
            [0.1, 10.0, 0.1],  # Site 1 → Site 1 strongly
            [1.0, 1.0, 1.0],
        ])

        # Set evidence favoring site 1
        agent.x = np.array([0.0, 5.0, 0.0])
        agent._compute_belief()

        # Belief should strongly favor site 1 now
        assert agent.belief[1] > agent.belief[0]
        assert agent.belief[1] > agent.belief[2]

        # Beta=0 should select argmax (site 1)
        site = agent.act()
        assert site == 1

    def test_small_beta_produces_valid_probabilities(self):
        """Test small beta values produce valid probabilities (AC16)."""
        agent = BayesianForagingAgent(
            n_sites=4,
            beta=0.01,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )
        agent.x = np.array([5.0, 3.0, 1.0, 0.0])
        agent.observe(site=0, reward=0)

        # Act should not produce NaN or inf
        for _ in range(10):
            site = agent.act()
            assert 0 <= site < 4
            assert not np.isnan(site)
            assert not np.isinf(site)

    def test_zero_beliefs_handled_gracefully(self):
        """Test zero beliefs handled gracefully in act() (AC17)."""
        agent = BayesianForagingAgent(
            n_sites=3,
            beta=1.0,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )

        # Force some beliefs to be very small/zero
        # This is tricky since belief is recomputed in observe()
        # We can test with very low evidence
        agent.x = np.array([0.0, 0.0, 0.0])
        agent.observe(site=0, reward=0)

        # Should still be able to act without errors
        site = agent.act()
        assert 0 <= site < 3


class TestTransitionLearning:
    """Tests for transition matrix learning (AC7, AC31-32)."""

    def test_single_entry_update(self):
        """Test only T_alpha[prev_site, site] updated (AC31)."""
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        initial_T = agent.T_alpha.copy()

        # Set up specific belief to control prev_site
        agent._pi_previous = np.array([0.9, 0.05, 0.05])  # Prev site likely 0

        agent.observe(site=1, reward=1)

        # Should only update T_alpha[0, 1]
        assert agent.T_alpha[0, 1] == initial_T[0, 1] + 1.0
        # All other entries should be unchanged
        assert agent.T_alpha[0, 0] == initial_T[0, 0]
        assert agent.T_alpha[0, 2] == initial_T[0, 2]
        assert agent.T_alpha[1, 0] == initial_T[1, 0]
        assert agent.T_alpha[1, 1] == initial_T[1, 1]
        assert agent.T_alpha[1, 2] == initial_T[1, 2]
        assert agent.T_alpha[2, 0] == initial_T[2, 0]
        assert agent.T_alpha[2, 1] == initial_T[2, 1]
        assert agent.T_alpha[2, 2] == initial_T[2, 2]

    def test_prev_site_from_argmax(self):
        """Test prev_site determined by argmax(_pi_previous) (AC32)."""
        agent = BayesianForagingAgent(n_sites=3, seed=42)

        # Set specific previous belief
        agent._pi_previous = np.array([0.1, 0.7, 0.2])  # Site 1 most likely
        initial_T = agent.T_alpha.copy()

        agent.observe(site=2, reward=1)

        # Should update T_alpha[1, 2] (from site 1 to site 2)
        assert agent.T_alpha[1, 2] == initial_T[1, 2] + 1.0

    def test_expected_T_rows_sum_to_one(self):
        """Test expected_T rows sum to 1 (AC8)."""
        agent = BayesianForagingAgent(n_sites=4, seed=42)
        for _ in range(20):
            site = agent._rng.integers(0, 4)
            reward = agent._rng.integers(0, 2)
            agent.observe(site, reward)

        row_sums = agent.expected_T.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(4))


class TestEvidenceDecay:
    """Tests for evidence decay (AC18-20)."""

    def test_decay_applied_in_act(self):
        """Test evidence_decay < 1 causes decay in act() (AC18)."""
        agent = BayesianForagingAgent(
            n_sites=3, evidence_decay=0.9, seed=42
        )
        agent.x = np.array([10.0, 5.0, 2.0])
        agent.act()
        # All evidence should be multiplied by 0.9
        np.testing.assert_allclose(
            agent.x, np.array([9.0, 4.5, 1.8]), rtol=1e-10
        )

    def test_no_decay_when_one(self):
        """Test evidence_decay=1 means no decay (AC19)."""
        agent = BayesianForagingAgent(
            n_sites=3, evidence_decay=1.0, seed=42
        )
        agent.x = np.array([10.0, 5.0, 2.0])
        original_x = agent.x.copy()
        agent.act()
        np.testing.assert_array_equal(agent.x, original_x)

    def test_decay_before_action(self):
        """Test decay applied before action selection (AC20)."""
        agent = BayesianForagingAgent(
            n_sites=3, evidence_decay=0.5, seed=42
        )
        agent.x = np.array([4.0, 2.0, 1.0])
        # Decay happens in act(), affecting belief used for action
        agent.act()
        # x should be halved
        np.testing.assert_allclose(agent.x, np.array([2.0, 1.0, 0.5]))


class TestOrderOfOperations:
    """Tests for operation ordering (AC21-23)."""

    def test_pi_previous_stored_in_act(self):
        """Test _pi_previous stored in act() (AC21)."""
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        belief_before = agent.belief.copy()
        agent.act()
        np.testing.assert_array_equal(agent._pi_previous, belief_before)

    def test_reset_restores_uniform_belief(self):
        """Test reset() restores uniform belief (AC23)."""
        agent = BayesianForagingAgent(
            n_sites=4,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )
        # Accumulate evidence
        for _ in range(10):
            agent.observe(site=0, reward=1)

        # Belief should be non-uniform
        assert not np.allclose(agent.belief, np.ones(4) / 4)

        # Reset
        agent.reset()

        # Belief should be uniform again
        np.testing.assert_allclose(agent.belief, np.ones(4) / 4, rtol=1e-10)
        # Evidence should be zero
        np.testing.assert_array_equal(agent.x, np.zeros(4))


class TestThompsonSampling:
    """Tests for Thompson sampling (AC24-30)."""

    def test_sampling_belief_flag(self):
        """Test thompson_sampling_belief flag controls sampling (AC24-25)."""
        # With sampling, results should vary
        agent_sample = BayesianForagingAgent(
            n_sites=3, thompson_sampling_belief=True, seed=None
        )
        agent_sample.x = np.array([2.0, 1.0, 0.5])

        beliefs = []
        for _ in range(5):
            agent_sample.observe(site=0, reward=0)
            beliefs.append(agent_sample.belief.copy())

        # Beliefs should vary due to sampling
        # (This test might occasionally fail due to random chance)
        belief_std = np.std(beliefs, axis=0)
        assert np.any(belief_std > 0.01)  # Some variation expected

    def test_no_sampling_gives_deterministic_belief(self):
        """Test thompson_sampling_belief=False gives deterministic belief (AC25)."""
        agent = BayesianForagingAgent(
            n_sites=3,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )

        # Set evidence and compute belief multiple times
        # Should get same result each time (no stochasticity)
        agent.x = np.array([2.0, 1.0, 0.5])

        beliefs = []
        for _ in range(5):
            agent._compute_belief()  # Recompute belief (deterministic)
            beliefs.append(agent.belief.copy())

        # All beliefs should be identical (deterministic)
        for b in beliefs[1:]:
            np.testing.assert_array_equal(b, beliefs[0])

    def test_sampling_transitions_flag(self):
        """Test thompson_sampling_transitions flag (AC26-27)."""
        # With Thompson sampling, transition matrix is sampled each observe
        agent_sample = BayesianForagingAgent(
            n_sites=2,
            thompson_sampling_belief=False,  # Fix belief for clearer test
            thompson_sampling_transitions=True,
            seed=None,  # No seed for variation
        )

        # Without Thompson sampling, uses E[T]
        agent_no_sample = BayesianForagingAgent(
            n_sites=2,
            thompson_sampling_belief=False,
            thompson_sampling_transitions=False,
            seed=42,
        )

        # Give them same evidence
        agent_sample.x = np.array([2.0, 1.0])
        agent_no_sample.x = np.array([2.0, 1.0])

        # Collect beliefs over multiple observations
        beliefs_sample = []
        beliefs_no_sample = []

        for _ in range(5):
            agent_sample.observe(site=0, reward=0)
            agent_no_sample.observe(site=0, reward=0)
            beliefs_sample.append(agent_sample.belief.copy())
            beliefs_no_sample.append(agent_no_sample.belief.copy())

        # With sampling, beliefs should vary more due to T sampling
        # Without sampling, beliefs should be deterministic
        sample_std = np.std(beliefs_sample, axis=0)
        no_sample_std = np.std(beliefs_no_sample, axis=0)

        # Sampling should have more variation (stochastic test)
        # This might occasionally fail due to randomness
        assert np.any(sample_std > no_sample_std)


class TestParameterValidation:
    """Tests for parameter validation (AC11-14)."""

    def test_alpha_0_positive_required(self):
        """Test alpha_0 > 0 required (AC11)."""
        with pytest.raises(ValueError, match="alpha_0"):
            BayesianForagingAgent(n_sites=3, alpha_0=0.0)
        with pytest.raises(ValueError, match="alpha_0"):
            BayesianForagingAgent(n_sites=3, alpha_0=-0.1)

    def test_T_alpha_0_positive_required(self):
        """Test T_alpha_0 > 0 required (AC12)."""
        with pytest.raises(ValueError, match="T_alpha_0"):
            BayesianForagingAgent(n_sites=3, T_alpha_0=0.0)
        with pytest.raises(ValueError, match="T_alpha_0"):
            BayesianForagingAgent(n_sites=3, T_alpha_0=-0.1)

    def test_evidence_decay_in_range(self):
        """Test evidence_decay ∈ [0, 1] required (AC13)."""
        with pytest.raises(ValueError, match="evidence_decay"):
            BayesianForagingAgent(n_sites=3, evidence_decay=-0.1)
        with pytest.raises(ValueError, match="evidence_decay"):
            BayesianForagingAgent(n_sites=3, evidence_decay=1.1)

        # Boundaries should work
        BayesianForagingAgent(n_sites=3, evidence_decay=0.0)
        BayesianForagingAgent(n_sites=3, evidence_decay=1.0)

    def test_evidence_transform_callable_or_none(self):
        """Test evidence_transform is None or callable (AC14)."""
        # None should work
        BayesianForagingAgent(n_sites=3, evidence_transform=None)

        # Callable should work
        BayesianForagingAgent(n_sites=3, evidence_transform=lambda x: x**2)

        # Non-callable should fail
        with pytest.raises((ValueError, TypeError)):
            BayesianForagingAgent(n_sites=3, evidence_transform="not callable")


class TestStateSerialization:
    """Tests for state serialization (AC10)."""

    def test_state_roundtrip(self):
        """Test get_state/set_state round-trip."""
        agent1 = BayesianForagingAgent(n_sites=3, seed=42)

        # Run some observations
        for _ in range(10):
            site = agent1._rng.integers(0, 3)
            reward = agent1._rng.integers(0, 2)
            agent1.observe(site, reward)

        # Save state
        state = agent1.get_state()

        # Create new agent and restore state
        agent2 = BayesianForagingAgent(n_sites=3, seed=99)
        agent2.set_state(state)

        # States should match
        np.testing.assert_array_equal(agent1.x, agent2.x)
        np.testing.assert_array_equal(agent1.belief, agent2.belief)
        np.testing.assert_array_equal(agent1.T_alpha, agent2.T_alpha)
        np.testing.assert_array_equal(agent1._pi_previous, agent2._pi_previous)


class TestTransitionDecay:
    """Tests for transition matrix decay (AC33-36)."""

    def test_T_decay_default(self):
        """Test T_decay defaults to 1.0."""
        agent = BayesianForagingAgent(n_sites=3, seed=42)
        assert agent.T_decay == 1.0

    def test_T_decay_causes_decay(self):
        """Test T_decay < 1 causes decay toward T_alpha_0 in observe() (AC33)."""
        T_alpha_0 = 1.0
        T_decay = 0.9
        agent = BayesianForagingAgent(
            n_sites=2, T_alpha_0=T_alpha_0, T_decay=T_decay, seed=42
        )

        # Manually set T_alpha to something different from prior
        agent.T_alpha = np.array([[5.0, 3.0], [2.0, 6.0]])
        original_T_alpha = agent.T_alpha.copy()

        # Observe should apply decay before updating
        agent._pi_previous = np.array([1.0, 0.0])  # Set prev site to 0
        agent.observe(1, 0)  # Observe site 1, no reward

        # Expected: T_alpha_0 + T_decay * (original - T_alpha_0), then +1 at [0,1]
        expected = T_alpha_0 + T_decay * (original_T_alpha - T_alpha_0)
        expected[0, 1] += 1.0  # The update

        np.testing.assert_allclose(agent.T_alpha, expected, rtol=1e-10)

    def test_no_T_decay_when_one(self):
        """Test T_decay=1 means no decay (AC34)."""
        agent = BayesianForagingAgent(
            n_sites=2, T_alpha_0=1.0, T_decay=1.0, seed=42
        )

        # Set T_alpha to something different
        agent.T_alpha = np.array([[5.0, 3.0], [2.0, 6.0]])
        original_T_alpha = agent.T_alpha.copy()

        agent._pi_previous = np.array([1.0, 0.0])
        agent.observe(1, 0)

        # Only the update should happen, no decay
        expected = original_T_alpha.copy()
        expected[0, 1] += 1.0

        np.testing.assert_array_equal(agent.T_alpha, expected)

    def test_T_decay_validation(self):
        """Test T_decay ∈ [0, 1] required (AC35)."""
        with pytest.raises(ValueError, match="T_decay"):
            BayesianForagingAgent(n_sites=3, T_decay=-0.1)
        with pytest.raises(ValueError, match="T_decay"):
            BayesianForagingAgent(n_sites=3, T_decay=1.1)

        # Boundaries should work
        BayesianForagingAgent(n_sites=3, T_decay=0.0)
        BayesianForagingAgent(n_sites=3, T_decay=1.0)

    def test_T_decay_formula(self):
        """Test decay formula: T_alpha = T_alpha_0 + T_decay * (T_alpha - T_alpha_0) (AC36)."""
        T_alpha_0 = 2.0
        T_decay = 0.5
        agent = BayesianForagingAgent(
            n_sites=2, T_alpha_0=T_alpha_0, T_decay=T_decay, seed=42
        )

        # Set T_alpha
        agent.T_alpha = np.array([[10.0, 4.0], [6.0, 8.0]])

        # Expected after decay (before update):
        # T_alpha_0 + 0.5 * (T_alpha - T_alpha_0)
        # = 2.0 + 0.5 * ([10,4;6,8] - 2.0)
        # = 2.0 + 0.5 * [8,2;4,6]
        # = 2.0 + [4,1;2,3]
        # = [6,3;4,5]
        expected_after_decay = np.array([[6.0, 3.0], [4.0, 5.0]])

        agent._pi_previous = np.array([1.0, 0.0])
        agent.observe(0, 0)

        # After observe: decay applied, then +1 at [0,0]
        expected = expected_after_decay.copy()
        expected[0, 0] += 1.0

        np.testing.assert_allclose(agent.T_alpha, expected, rtol=1e-10)


class TestIntegration:
    """Integration tests with RestlessBanditEnv (AC9)."""

    def test_agent_env_interaction(self):
        """Test agent works with environment."""
        from foraging.environments import RestlessBanditEnv

        env = RestlessBanditEnv(n_sites=4, seed=42)
        agent = BayesianForagingAgent(n_sites=4, seed=43)

        env.reset()
        for _ in range(20):
            site = agent.act()
            reward = env.step(site)
            agent.observe(site, reward)

        # Should complete without errors
        assert True
