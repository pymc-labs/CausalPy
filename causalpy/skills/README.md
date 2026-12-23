# User-Facing Agent Skills

Markdown skills in this directory teach AI coding agents how to use CausalPy for causal inference tasks. Users install them with `npx skills add pymc-labs/CausalPy@<version>`; `skills.sh.json` at the repo root points the skills CLI at this directory. They also ship with the installed package under `causalpy/skills/`.

These are user-facing skills only. Maintainer workflow is not packaged here. Repo-level agent skills, if any, live in `.agents/skills/` and are reserved for crucial CausalPy practice that does not belong in `AGENTS.md`.

## Layout

| Path | Purpose |
| --- | --- |
| `choosing-causalpy-methods/` | Route causal or impact questions to the right CausalPy experiment via ordered intake, disambiguation, and explicit no-fit outcomes |
| `causal-detective/` | Challenging causal claims with threat assessment, counterfactual reasoning, and falsification checks |
| `example-datasets/` | Loading bundled CausalPy example datasets for demos, tutorials, and tests |
| `running-causalpy-experiments/` | Fitting chosen experiments, configuring models and priors, summarizing, plotting, and interpreting results |
| `running-placebo-analysis/` | Placebo-in-time sensitivity checks |
