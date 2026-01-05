#!/usr/bin/env python
"""Run diagnostic plots for BayesianForagingAgent in 3-site environment."""

import matplotlib.pyplot as plt

from foraging.agents import BayesianForagingAgent
from foraging.environments import RestlessBanditEnv
from foraging.utils import plot_agent_diagnostics

if __name__ == "__main__":
    # Create environment and agent
    env = RestlessBanditEnv(n_sites=3, seed=42)
    agent = BayesianForagingAgent(n_sites=3, seed=43)

    print("="*60)
    print("BayesianForagingAgent v2.0 - 3-Site Diagnostic Test")
    print("="*60)
    print(f"\nEnvironment: {env.n_sites} sites, p_stay={env.p_stay}, p_active={env.p_active}")
    print(f"Agent: alpha_0={agent.alpha_0}, beta={agent.beta}")
    print(f"       Thompson sampling: belief={agent.thompson_sampling_belief}, "
          f"transitions={agent.thompson_sampling_transitions}")
    print()

    # Run diagnostics
    fig, axes = plot_agent_diagnostics(
        env,
        agent,
        n_runs=10,
        n_attempts=500,
    )

    # Save figure
    output_file = "bayesian_agent_3site_diagnostics.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to: {output_file}")

    # Show plot
    plt.show()
