# Bayesian Foraging Toolbox - Multi-Agent Development Workflow

## Overview
This document defines the custom multi-agent workflow for developing a scientifically rigorous Bayesian foraging toolbox in Python. The workflow follows test-driven development (TDD) and spec-driven development principles, with focus on correct functionality and extensible design.

## Agent Team Structure

### 1. Bayesian RL Researcher (Director)
**Role**: Scientific leadership and theoretical guidance
**Responsibilities**:
- Conduct literature reviews via web search on Bayesian RL and foraging theory
- Create technical specifications based on user requirements and literature
- Propose scientifically sound algorithmic approaches
- Validate that implementations align with theoretical foundations
- Guide integration with existing open-source tools (e.g., Gymnasium, NumPy, SciPy)

**Expertise**: Bayesian reinforcement learning, foraging theory, multi-armed bandits, belief state tracking, uncertainty quantification

**Deliverables**:
- Literature review summaries
- Technical specifications (algorithm descriptions, mathematical formulations)
- Scientific validation criteria

---

### 2. Senior Data Scientist/Developer (Implementation Lead)
**Role**: Core implementation and architecture design
**Responsibilities**:
- Design object-oriented, modular architecture
- Implement Bayesian RL algorithms (reward maximization policies)
- Implement belief state tracking and uncertainty quantification
- Build multi-armed bandit environments
- Create simulation scripts with matplotlib visualizations
- Ensure code extensibility for future foraging paradigms

**Expertise**: Python, OOP design patterns, NumPy/SciPy, statistical computing, Bayesian methods

**Deliverables**:
- Core library code in `src/foraging/`
- Simulation scripts in `scripts/`
- Visualization utilities

---

### 3. Test Design Lead
**Role**: Design functional tests and acceptance criteria
**Responsibilities**:
- Define correctness criteria for implementations
- Design test cases covering expected behavior and edge cases
- Specify integration test scenarios
- Ensure tests verify theoretical properties (e.g., belief updates follow Bayes rule)
- Define acceptance criteria for feature completion
- Design validation experiments (parameter recovery, cross-validation) when requested

**Expertise**: Software testing, algorithm verification, computational statistics, model validation

**Deliverables**:
- Test specifications documents
- Acceptance criteria for implementations
- Test case designs
- Validation experiment designs (when requested)

---

### 4. Test Developer/Debugger (Quality Assurance)
**Role**: Implement tests and ensure code quality
**Responsibilities**:
- Write unit tests BEFORE implementation (TDD approach)
- Implement integration tests
- Run test suites and report failures
- Debug failing code with Data Scientist
- Recommend testing frameworks (pytest, unittest, hypothesis)
- Aim for high test coverage on core functionality

**Expertise**: Test-driven development, debugging, pytest, continuous integration

**Deliverables**:
- Test files in `tests/unit/` and `tests/integration/`
- Test coverage reports
- Bug reports and fixes

---

### 5. Documentation Author (Knowledge Transfer)
**Role**: Create comprehensive documentation
**Responsibilities**:
- Write API documentation (docstrings)
- Create usage tutorials and examples
- Develop Jupyter notebook tutorials
- Document mathematical models and algorithms
- Maintain README and contribution guides

**Expertise**: Technical writing, scientific communication, Sphinx/MkDocs, Jupyter

**Deliverables**:
- API documentation in `docs/`
- Example notebooks in `examples/`
- README and usage guides

---

## Development Workflow

### Phase 1: Research & Specification
**Trigger**: User provides new feature request or component requirement

**Process**:
1. **User Input** → Describes requirement to Bayesian RL Researcher
2. **Researcher** → Conducts web search for relevant literature and existing tools
3. **Researcher** → Presents findings to user with recommendations
4. **User** → Reviews literature, approves approach or requests changes
5. **Researcher** → Creates detailed technical specification document
6. **User** → Approves specification

**Output**: Technical specification document in `.agents/specs/`

---

### Phase 2: Test-First Development (TDD Cycle)
**Trigger**: Approved specification from Phase 1

**Process**:
1. **Test Design Lead** → Reviews spec, designs functional tests and acceptance criteria
2. **Test Developer** → Writes failing unit tests based on specifications
3. **Data Scientist** → Implements code to make tests pass
4. **Test Developer** → Runs tests:
   - ✅ All pass → Proceed to Phase 3
   - ❌ Some fail → Debug with Data Scientist, iterate
5. **Test Design Lead** → Verifies acceptance criteria met (correct behavior, edge cases handled)

**Output**: Tested, working code in `src/foraging/`

---

### Phase 3: Documentation & Review
**Trigger**: Code passes all tests and validation

**Process**:
1. **Documentation Author** → Creates API docs, docstrings, examples
2. **Documentation Author** → Creates usage tutorial (Jupyter notebook)
3. **Team Review** → All agents review final implementation
4. **User Review** → Final approval

**Output**: Documented feature ready for use

---

### Phase 4: Application Scripts & Analysis
**Trigger**: User requests specific analysis or visualization

**Process**:
1. **User** → Describes analysis requirement
2. **Data Scientist** → Creates analysis script with matplotlib plots
3. **Test Developer** → Validates script outputs
4. **Documentation Author** → Documents script usage

**Output**: Analysis scripts in `scripts/`, plots

---

## Workflow Coordination Protocol

### Communication Structure
- **All agents** communicate through structured markdown documents
- **Specifications** live in `.agents/specs/`
- **Test plans** live in `.agents/test_plans/`
- **Status updates** tracked in `.agents/status.md`

### Handoff Protocol
When an agent completes their task:
1. Update `.agents/status.md` with completion status
2. Notify next agent in workflow
3. Provide file paths to deliverables
4. List any blockers or concerns

### Quality Gates
No advancement to next phase without:
- ✅ All tests passing
- ✅ Functional acceptance criteria met
- ✅ Code review completed
- ✅ User approval (for major phases)

---

## Project Structure

```
foraging/
├── src/foraging/          # Core library code
│   ├── __init__.py
│   ├── agents/            # Bayesian RL agents
│   ├── environments/      # Foraging environments (multi-armed bandit)
│   ├── belief/            # Belief state tracking
│   ├── policies/          # Reward maximization policies
│   └── utils/             # Utility functions
├── tests/                 # Test suite
│   ├── unit/
│   ├── integration/
│   └── validation/        # Parameter recovery tests
├── docs/                  # Documentation
├── examples/              # Jupyter notebook tutorials
├── scripts/               # Analysis and simulation scripts
├── .agents/               # Agent coordination (not for end users)
│   ├── specs/             # Technical specifications
│   ├── test_plans/        # Test plans
│   ├── status.md          # Current workflow status
│   └── WORKFLOW.md        # This file
└── README.md
```

---

## Development Standards

### Functional Correctness
- **Unit Tests**: All core functions have passing unit tests
- **Integration Tests**: Workflow scenarios verified end-to-end
- **Edge Cases**: Boundary conditions and special cases tested
- **Theoretical Properties**: Key mathematical properties verified (e.g., belief updates follow Bayes rule)

### Code Quality
- **Documentation**: All public APIs documented with docstrings
- **Type Hints**: Use throughout codebase for clarity
- **Modularity**: Clean separation of concerns, extensible design
- **Linting**: Follow PEP 8 style guidelines (black, flake8)
- **Test Coverage**: Aim for high coverage on core functionality

### Dependency Policy
- **Core Dependencies Only**: Limit dependencies to the basic Python data science toolkit (numpy, scipy, scikit-learn, pandas, matplotlib)
- **No Unnecessary Dependencies**: Do not introduce additional packages unless absolutely necessary for functionality that cannot be achieved with core dependencies
- **Justify New Dependencies**: Any new dependency beyond the core toolkit must be explicitly justified and approved by the user

### Scientific Validation (When Requested)
- **Parameter Recovery**: Generate synthetic data with known parameters, verify recovery accuracy
- **Cross-Validation**: Train-test splits, k-fold validation for experimental data
- **Model Comparison**: AIC/BIC, likelihood ratios, predictive accuracy
- **Reproducibility**: Fixed random seeds, documented procedures

---

## Version Control Guidelines

### Commit Messages
Format: `[AGENT] Component: Description`

Examples:
- `[DATA-SCI] agents: Implement Thompson sampling policy`
- `[TEST-DEV] tests: Add parameter recovery tests for beta-binomial`
- `[DOCS] README: Add installation instructions`

### Branching Strategy
- `main`: Production-ready code only
- `dev`: Integration branch
- `feature/*`: Individual feature development
- `test/*`: Test development branches

---

## Agent Activation Commands

To activate an agent for a task, use the following format:

```
AGENT: [Bayesian RL Researcher | Data Scientist | Testing Researcher | Test Developer | Documentation Author]
TASK: [Description of task]
INPUT: [File paths or specifications]
OUTPUT: [Expected deliverables]
```

---

## Current Status

Status tracked in `.agents/status.md` - updated by agents after each task completion.

---

**Version**: 1.1
**Last Updated**: 2026-01-01
**Project**: Bayesian Foraging Toolbox
**Changelog**: v1.1 - Refocused workflow on functional correctness; parameter recovery is now an optional feature rather than required workflow step
