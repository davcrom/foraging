# Bayesian Foraging Toolbox - Development Workflow

## Agents

| Agent | Role |
|-------|------|
| **Researcher** | Creates detailed specifications from user requirements using expert knowledge of Bayesian RL and naturalistic foraging. Searches literature only when additional expertise needed or user requests. |
| **QC Engineer** | Writes unit tests from spec (TDD), runs tests, identifies failures, instructs Developer on fixes until acceptance criteria met. |
| **Lead Developer** | Implements code to pass tests. Writes clean, efficient, user-friendly code with docstrings. Full documentation only when explicitly requested. |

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
