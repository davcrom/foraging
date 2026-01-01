# How to Use the Multi-Agent Workflow

This guide explains how to activate and work with the agent team for developing the Bayesian Foraging Toolbox.

---

## Quick Start

### Step 1: Define Your Requirement
Describe what you want to build or implement. For example:
- "I want to implement a Thompson sampling agent for Bernoulli bandits"
- "Create a parameter recovery experiment for the belief state tracker"
- "Add visualization for belief evolution over time"

### Step 2: Activate the Researcher
The **Bayesian RL Researcher** always starts the workflow:

```
I need to implement [YOUR REQUIREMENT].

Please activate the Bayesian RL Researcher to:
1. Search the literature for relevant approaches
2. Present findings and recommendations
3. Create a technical specification
```

### Step 3: Review & Approve
The Researcher will present literature findings and recommendations. You review and either:
- ✅ Approve the approach
- 🔄 Request modifications or alternative approaches

### Step 4: Follow the Workflow
Once you approve the specification, the workflow proceeds automatically:
1. **Test Design Lead** designs functional tests
2. **Test Developer** writes tests first (TDD)
3. **Data Scientist** implements code
4. **Test Developer** runs tests and debugs
5. **Documentation Author** documents the feature

You'll be asked for approval at key milestones.

---

## Agent Activation Format

To explicitly activate a specific agent, use:

```
ACTIVATE AGENT: [Agent Name]
TASK: [Specific task description]
CONTEXT: [Relevant background or files]
```

**Example:**
```
ACTIVATE AGENT: Testing Researcher
TASK: Design parameter recovery test for Thompson sampling
CONTEXT: See specification in .agents/specs/thompson_sampling_spec.md
```

---

## Workflow Phases

### Phase 1: Research & Specification
**You trigger**: "I want to implement [feature]"
**Researcher**: Searches literature, presents findings
**You**: Review and approve approach
**Researcher**: Creates technical specification
**Output**: `.agents/specs/[feature]_spec.md`

### Phase 2: Test-First Development
**Test Design Lead**: Designs functional tests and acceptance criteria
**Test Developer**: Writes failing tests
**Data Scientist**: Implements code to pass tests
**Test Developer**: Validates and debugs
**Output**: Working, tested code in `src/foraging/`

### Phase 3: Documentation
**Documentation Author**: Creates docs, examples, tutorials
**You**: Final review
**Output**: Documented feature ready for use

### Phase 4: Analysis Scripts (Optional)
**You**: "Create a script to analyze [scenario]"
**Data Scientist**: Implements analysis with plots
**Output**: Scripts in `scripts/`

---

## Monitoring Progress

### Check Current Status
```
Show me the current agent status
```
This displays `.agents/status.md` with current phase, active agent, and progress.

### View Recent Work
```
What has been completed so far?
```
Shows completed tasks from status file.

---

## Example Complete Workflow

**You**: "I want to implement a Thompson sampling agent for Bernoulli multi-armed bandits with belief state tracking."

**Workflow**:

1️⃣ **Researcher** searches for:
   - Thompson sampling algorithms
   - Beta-Bernoulli conjugate models
   - Belief state tracking methods
   - Presents findings with citations

2️⃣ **You** review literature and approve approach

3️⃣ **Researcher** creates detailed spec:
   - Mathematical model (Beta-Bernoulli)
   - Belief update equations
   - Action selection policy
   - File: `.agents/specs/thompson_sampling_spec.md`

4️⃣ **Test Design Lead** designs tests:
   - Functional correctness tests
   - Belief tracking accuracy tests
   - Edge case scenarios
   - File: `.agents/test_plans/thompson_sampling_tests.md`

5️⃣ **Test Developer** writes tests:
   - `tests/unit/test_thompson_sampling.py`
   - Tests fail initially (no implementation yet)

6️⃣ **Data Scientist** implements:
   - `src/foraging/agents/thompson_sampling.py`
   - `src/foraging/belief/beta_bernoulli.py`
   - Runs tests iteratively

7️⃣ **Test Developer** validates:
   - All unit tests pass
   - Acceptance criteria met
   - Generates coverage report

8️⃣ **Documentation Author** documents:
   - API docs with docstrings
   - Jupyter tutorial: `examples/thompson_sampling_tutorial.ipynb`
   - Updates README

9️⃣ **You** review and approve

✅ **Done**: Thompson sampling agent ready to use!

---

## Common Commands

### Start New Feature
```
I want to implement [feature description].
Activate the Bayesian RL Researcher to begin the workflow.
```

### Request Analysis Script
```
Create a simulation script that compares Thompson sampling vs UCB on 10-armed Bernoulli bandits.
```

### Ask for Status Update
```
What's the current status of the agent team?
```

### Request Documentation
```
Create a Jupyter tutorial showing how to use the Thompson sampling agent.
```

### Debug Issues
```
The belief update tests are failing. Activate Test Developer to investigate.
```

---

## Quality Gates

No progression without:
- ✅ Literature review approved by you
- ✅ Technical specification approved by you
- ✅ All tests passing
- ✅ Functional acceptance criteria met
- ✅ Code review completed
- ✅ Documentation complete

---

## Tips for Effective Collaboration

1. **Be Specific**: Clear requirements lead to better specifications
2. **Review Literature**: The Researcher provides citations - skim them if interested
3. **Trust the TDD Process**: Tests are written before implementation
4. **Ask Questions**: Agents can explain their decisions
5. **Iterative Refinement**: You can request changes at any stage

---

## File Organization

As work progresses, files will be organized as:

```
.agents/
├── specs/                    # Technical specifications
│   └── [feature]_spec.md
├── test_plans/               # Test designs
│   └── [feature]_tests.md
├── status.md                 # Current status (updated frequently)
├── WORKFLOW.md               # Workflow description
├── AGENT_ROLES.md            # Agent definitions
└── HOW_TO_USE.md             # This file

src/foraging/                 # Implemented code
tests/                        # Test suite
examples/                     # Tutorials
scripts/                      # Analysis scripts
```

---

## Getting Started

**Ready to begin?** Try this:

```
I want to start by implementing the core multi-armed bandit environment
and a simple Thompson sampling agent for Bernoulli bandits.

Please activate the Bayesian RL Researcher to:
1. Review literature on Thompson sampling for Bernoulli multi-armed bandits
2. Research Beta-Bernoulli conjugate models for belief tracking
3. Recommend best practices for environment design
4. Create a technical specification for these components
```

The Researcher will take it from there!

---

**Version**: 1.1
**Last Updated**: 2026-01-01
**Changelog**: v1.1 - Updated to reflect focus on functional correctness; "Testing Researcher" renamed to "Test Design Lead"
