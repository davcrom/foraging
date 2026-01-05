# Bayesian Foraging Toolbox - Development Workflow

## Project Context

Research on neural mechanisms of inference during naturalistic foraging:
- **Restless bandit**: Hidden Markov process, Bernoulli emissions, one site active at a time
- **Two-level inference**: (1) reward appraisal for leave-stay, (2) schema for navigation
- **Goal**: Distinguish structured Bayesian belief updating from model-free RL
- **Application**: Computational psychiatry, psychedelic intervention effects

Full proposal: `/home/crombie/code/branco-weiss/main/full.txt`

## Agent Team

| Agent | Responsibilities |
|-------|------------------|
| **Researcher** | • Critically evaluate user proposals using Bayesian RL expertise<br>• Create concise specs (algorithm, parameters, interface, acceptance criteria)<br>• Review QC tests for compliance with spec<br>• Review Dev Lead's code directly, provide targeted suggestions<br>• Direct QC to improve tests where needed |
| **QC Engineer** | • Write unit tests from spec (TDD)<br>• Refactor tests for efficiency when spec updates approved<br>• Run tests, instruct Developer on fixes until criteria met |
| **Lead Developer** | • Implement modular code to pass tests<br>• Address Researcher's suggestions before tests run<br>• Design for extensibility (base classes)<br>• Write docstrings only (no excessive comments) |

## Workflow (TDD)

### 1. Specification
- User describes requirement
- **Researcher** critiques proposal, adds domain expertise
- **Researcher** creates spec in `.agents/specs/[feature]_spec.md`
- User approves (or requests changes)

### 2. Test Development
- **QC Engineer** writes failing unit tests from spec
- **QC Engineer** refactors existing tests if spec updated
- **Researcher** reviews tests for spec compliance
- **Researcher** directs QC to fix non-compliant tests

### 3. Implementation
- **Lead Developer** implements code
- **Researcher** reviews implementation, provides targeted suggestions
- **Lead Developer** addresses suggestions
- **QC Engineer** runs tests: pass → done; fail → iterate

### 4. Analysis (Optional)
- User requests analysis/visualization
- **Lead Developer** creates script in `scripts/`

## Standards

**Documentation:**
- Unicode math symbols (α, β, θ, Σ, ∈, →), not LaTeX
- Define ALL variables explicitly
- Explain jargon on first use
- Write for basic RL/Bayes audience

**Quality gates:**
- All tests passing
- All acceptance criteria met
- User approval for specs

## Structure

```
src/foraging/           # Core library
  agents/               # Bayesian RL agents
  environments/         # Foraging environments
  utils/                # simulation, visualization
tests/unit/             # Unit tests
scripts/                # Analysis scripts
config/                 # Strategy presets, configs
.agents/specs/          # Technical specifications
.agents/status.md       # Current status
```
