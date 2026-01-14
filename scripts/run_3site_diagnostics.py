#!/usr/bin/env python
"""Run diagnostic plots for BayesianForagingAgent in 3-site environment."""

import matplotlib.pyplot as plt

from foraging.agents import BayesianForagingAgent
from foraging.environments import RestlessBanditEnv
from foraging.utils import plot_agent_diagnostics

if __name__ == "__main__":
    # Create environment and agent
    n_sites = 3
    env = RestlessBanditEnv(n_sites=n_sites, transition_matrix='cyclic', p_stay=0.9, seed=42)
    agent = BayesianForagingAgent(n_sites=n_sites, seed=43,
    g_reward=0.9, g_fail=0.9, beta=0.8, T_alpha_0=0.5,
    )

    print("="*60)
    print("BayesianForagingAgent Diagnostic Display")
    print("="*60)
    print(f"\nEnvironment: {env.n_sites} sites, p_stay={env.p_stay}, p_active={env.p_active}")
    print(f"Agent: alpha_0={agent.alpha_0}, beta={agent.beta}")
    print(f"       Thompson sampling: belief={agent.thompson_sampling_belief}, "
          f"transitions={agent.thompson_sampling_transitions}")
    print()

    # Run diagnostics - returns dict of individual figures
    figures = plot_agent_diagnostics(
        env,
        agent,
        n_runs=10,
        n_attempts=500,
    )

    # Save individual figures
    output_prefix = "bayesian_agent_3site"
    for name, (fig, ax) in figures.items():
        output_file = f"{output_prefix}_{name}.png"
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_file}")

    # Show all plots
    plt.show()
