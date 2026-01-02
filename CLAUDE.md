# Claude Instructions

Before implementing any feature in this project, read the workflow documentation:
- `.agents/WORKFLOW.md` - Development workflow
- `.agents/HOW_TO_USE.md` - How to activate agents
- `.agents/status.md` - Current project status

Follow the multi-agent TDD workflow defined in these documents. The workflow requires:
1. Starting with the Bayesian RL Researcher for literature review and specification
2. User approval before proceeding to implementation
3. Test-first development (write tests before code)
4. Documentation after tests pass

Do not skip phases or implement code without an approved specification.

## Dependency Policy

Only use dependencies from the basic Python data science toolkit:
- numpy, scipy, scikit-learn, pandas, matplotlib

Do NOT introduce additional packages unless absolutely necessary and explicitly approved by the user.
