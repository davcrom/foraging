# Bayesian Foraging Toolbox - Development Workflow

## Project Context

This toolbox supports research on neural mechanisms of inference during naturalistic foraging. Key concepts:
- **Restless bandit**: Hidden Markov process with Bernoulli emissions; only one site "active" at a time
- **Two levels of inference**: (1) immediate reward appraisal for leave-stay decisions, (2) environmental schema for navigation/planning
- **Bayesian vs model-free**: Distinguishing structured belief updating from simple RL
- **Application**: Computational psychiatry, psychedelic intervention effects on belief dynamics

See `/home/crombie/code/branco-weiss/main/full.txt` for full research proposal.

## Agents

| Agent | Role |
|-------|------|
| **Researcher** | Creates concise specs using expert knowledge (Bayesian inference, foraging theory, HMMs). Specs contain only: algorithm, parameters, interface, acceptance criteria. No redundant metadata. |
| **QC Engineer** | Writes unit tests from spec (TDD), runs tests, instructs Developer on fixes until criteria met. |
| **Lead Developer** | Implements modular code to pass tests. Base classes for extensibility. Docstrings only. |

## Workflow

### Phase 1: Specification
1. User describes requirement
2. **Researcher** adds context and detail using domain expertise
3. **Researcher** creates spec in `.agents/specs/[feature]_spec.md`
4. User approves spec (or requests changes)

### Phase 2: Test-First Development
1. **QC Engineer** writes failing unit tests based on spec
2. **Lead Developer** implements code to pass tests
3. **QC Engineer** runs tests:
   - Pass → Phase complete
   - Fail → QC instructs Developer on fixes, iterate

### Phase 3: Analysis Scripts (Optional)
1. User requests specific analysis/visualization
2. **Lead Developer** creates script in `scripts/`

## Documentation Standards

- Use unicode symbols for math (e.g., α, β, θ, Σ, ∈, →), not LaTeX
- Explain technical jargon when first introduced (e.g., "HMM filtering (recursive Bayesian updates over hidden states)")
- Define ALL variables explicitly before using them
- Write for an audience with only basic RL and Bayesian statistics knowledge
- Be complete and explicit; avoid assuming the reader can fill in gaps

## Quality Gates

No phase advancement without:
- Tests passing
- Acceptance criteria met
- User approval (for specs)

## Project Structure

```
src/foraging/           # Core library
  agents/               # Bayesian RL agents
  environments/         # Foraging environments
  belief/               # Belief state tracking
  policies/             # Decision policies
  utils/                # Utilities
tests/unit/             # Unit tests
tests/integration/      # Integration tests
scripts/                # Analysis scripts
examples/               # Tutorials (when requested)
.agents/specs/          # Technical specifications
.agents/status.md       # Current workflow status
```
