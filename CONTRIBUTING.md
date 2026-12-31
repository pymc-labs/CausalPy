# Guidelines for Contributing

CausalPy welcomes contributions from interested individuals or groups. These guidelines are provided to give potential contributors information to make their contribution compliant with the conventions of the CausalPy project, and maximize the probability of such contributions are merged as quickly and efficiently as possible. Contributors need not be experts, but should be interested in the project, willing to learn, and share knowledge.

## Table of Contents

- [Quick Start](#quick-start)
- [Opening issues](#opening-issues)
- [Use of agents](#use-of-agents)
- [Contributing code via pull requests](#contributing-code-via-pull-requests)
  - [First pull requests](#first-pull-requests)
- [Local development steps](#local-development-steps)
- [Alternative setup: conda/micromamba](#alternative-setup-condamicromamba)
- [Pull request checklist](#pull-request-checklist)
- [Building the documentation locally](#building-the-documentation-locally)
- [Overview of code structure](#overview-of-code-structure)
- [Releasing](#releasing)
- [Contributor pathways and permissions](#contributor-pathways-and-permissions)
  - [Current maintainers](#current-maintainers)
  - [Principles](#principles)
  - [Pathway overview](#pathway-overview)
  - [Levels in detail](#levels-in-detail)
  - [Decision process](#decision-process)
  - [GitHub Actions event policy for pull_request_target](#github-actions-event-policy-for-pull_request_target)
  - [Role expectations checklist](#role-expectations-checklist)
  - [Appendix: Quick rubric for promotion](#appendix-quick-rubric-for-promotion)

---

## Quick Start

**[uv](https://docs.astral.sh/uv/) is the default developer environment** for CausalPy; conda/micromamba remains a supported alternative (see [Alternative setup: conda/micromamba](#alternative-setup-condamicromamba)). After forking this repository on GitHub, get up and running in a few commands.

Prerequisites: [uv](https://docs.astral.sh/uv/getting-started/installation/), system `make`, `graphviz`, and `pandoc`.

```bash
git clone git@github.com:<your-github-handle>/CausalPy.git && cd CausalPy
uv sync --locked --extra dev --extra docs --extra test --extra lint
uv run prek install -f  # Installs package + all dev dependencies + prek hooks
```

Prefer `uv run <command>` for everything — there is no environment to activate:

```bash
uv run pytest
uv run make html
```

The following command runs the default test suite.

```bash
uv run make test
```

See [Testing CausalPy](docs/TESTING.md) for guidance on adding tests, choosing a sampling budget and running the separate correctness and nightly suites. For setup instructions, see [Local development steps](#local-development-steps).

---

There are 4 main ways of contributing to the CausalPy project (in ascending order of difficulty or scope):

1. Submitting issues related to bugs or desired enhancements.
2. Contributing or improving the documentation (docs) or examples.
3. Fixing outstanding issues (bugs) with the existing codebase. They range from low-level software bugs to higher-level design problems.
4. Adding new or improved functionality to the existing codebase.

Items 2-4 require setting up a local development environment, see [Local development steps](#local-development-steps) for more information. A first pull request also needs a maintainer assignment. See [First pull requests](#first-pull-requests).

## Opening issues

We appreciate being notified of problems with the existing CausalPy code. We prefer that issues be filed the on [Github Issue Tracker](https://github.com/pymc-labs/CausalPy/issues), rather than on social media or by direct email to the developers.

**Note:** If you have a question about using CausalPy or need help with your analysis, please use [GitHub Discussions](https://github.com/pymc-labs/CausalPy/discussions/categories/q-a) instead of opening an issue. The issue tracker is for bug reports and feature requests only.

Please verify that your issue is not being currently addressed by other issues or pull requests by using the GitHub search tool to look for key words in the project issue tracker.

## Use of agents

PR's with agent-generated code are fine. But don't spam us with code you don't understand. See [AGENTS.md](./AGENTS.md) for how we use LLMs in this repo.

This file is aimed at human contributors. AI agents working on code should follow [AGENTS.md](./AGENTS.md) and [ARCHITECTURE.md](./ARCHITECTURE.md) instead — not load this guide into context unless the task is about contributor workflow or onboarding.

## Contributing code via pull requests

Anyone may open an issue. A pull request is a review obligation, so we accept a first pull request for review when a maintainer has assigned that author to an issue in this repository that the pull request fixes. The automatic check labels other first pull requests; it does not close them. See [First pull requests](#first-pull-requests).

Commenting "I will take this" is not an assignment. Opening an issue and a pull request together is not an assignment. Organization members, collaborators, owners, and authors who already have a merged pull request here are not gated by that automatic check. The preferred workflow is still to fork the repository, clone it, and develop on a feature branch.

For more instructions see the [Pull request checklist](#pull-request-checklist).

### First pull requests

This is the policy enforced by [`.github/workflows/first-pr-assignment.yml`](./.github/workflows/first-pr-assignment.yml). It applies when the pull request API reports `author_association` as `FIRST_TIMER`, `FIRST_TIME_CONTRIBUTOR`, or `NONE`: no commit of theirs has been merged to this repository yet. A member token sees the first two values for a new author. The workflow token sees `NONE` for those authors, and it still sees `MEMBER`, `OWNER`, `COLLABORATOR`, or `CONTRIBUTOR` for everyone else. The check uses the value that token gets. It is an automation hook, not a judgment of the person or the change.

- Anyone may open an issue.
- A first pull request is in good standing only when its author is an assignee of an issue in this repository that the pull request fixes. Being the issue author, or having commented, is not an assignment. Comment on the issue you want to work on, and wait for a maintainer to assign you. Pick an issue that is free: see [Which issues are free](#which-issues-are-free). GitHub allows assigning anyone who has commented on the issue.
- "Fixes" means a GitHub closing reference, not a bare `#123`. Use a closing keyword in the pull request description or in a commit message: `close`, `closes`, `closed`, `fix`, `fixes`, `fixed`, `resolve`, `resolves`, or `resolved`, followed by an issue reference such as `Fixes #123`. A keyword in the title alone does not count. A bare `#123` does not count. An issue in another repository does not count.
- The check passes if any closing issue in this repository lists the pull request author as an assignee. The login comparison is case-insensitive.
- The check does not apply to organization members, collaborators, owners, existing contributors, or bots. After one merged pull request, GitHub records the author as `CONTRIBUTOR` and this automatic check stops. That is a known limit. Later unsolicited pull requests are still not the desired path: comment on the issue and wait for an assignment.
- The check does not close the pull request. A real fix can arrive without the assignment. The pull request is labeled `spam?`. That label is a triage flag, not a rejection and not a claim that the author or the change is spam. A maintainer may still review it, and removes the label by hand. The workflow does not remove the label when an assignment is added later.

The rule exists to keep maintainer time for work that was asked for, rather than a flood of unsolicited pull requests. An issue comment of "do not start" is cheap. A pull request runs CI, and closing it has a social cost. We want that decision recorded before the pull request exists.

### Which issues are free

An issue is taken when it has an assignee, or when an open pull request that closes it is listed under Development in the issue's sidebar. [This search](https://github.com/pymc-labs/CausalPy/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20-linked%3Apr) lists open issues with neither. Two workflows keep this visible, and both decide only from GitHub's own fields (`author_association`, assignees, and closing references):

- [`.github/workflows/assign-pr-author.yml`](./.github/workflows/assign-pr-author.yml): when an organization member, owner, or collaborator opens a pull request that closes an issue with no assignee, the workflow assigns them to that issue. It never assigns anyone else, so it does not change the first-pull-request rule above.
- [`.github/workflows/issue-claim-reply.yml`](./.github/workflows/issue-claim-reply.yml): when someone who is not a maintainer asks to take an issue that is taken, the workflow replies once to that person, says why the issue is taken, and links to the free issues.

## Local development steps

1. If you have not already done so, fork the [project repository](https://github.com/pymc-labs/CausalPy) by clicking on the 'Fork' button near the top right of the main repository page. This creates a copy of the code under your GitHub user account.

1. Clone your fork of the `CausalPy` repo from your GitHub account to your local disk, and add the base repository as a remote:

    ```bash
    git clone git@github.com:<your GitHub handle>/CausalPy.git
    cd CausalPy
    git remote add upstream git@github.com:pymc-labs/CausalPy.git
    ```

1. Create a feature branch (e.g. `my-feature`) to hold your development changes:

   ```bash
   git checkout -b my-feature
   ```

   Always use a feature branch. It's good practice to never routinely work on the `main` branch of any repository.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you have not already, then sync the locked dev environment (this installs CausalPy in editable mode plus the `dev`, `docs`, `test`, and `lint` extras):

    ```bash
    uv sync --locked --extra dev --extra docs --extra test --extra lint
    uv run prek install -f
    ```

    **Note:** `uv.lock` and `environment.yml` are both generated from `pyproject.toml` — never hand-edit either. To change dependencies: edit `pyproject.toml`, run `uv lock` to refresh `uv.lock`, and run `prek run pyproject2conda-yaml --all-files` (or `prek run --all-files`) to refresh `environment.yml`. Commit all three files together.

    There is no environment to activate — prefix commands with `uv run` instead:

    ```bash
    uv run pytest
    uv run make test
    uv run make html
    ```

    It may also be necessary to [install](https://pandoc.org/installing.html) `pandoc`. On a Mac, run `brew install pandoc`.

    If you are editing or writing new examples in the form of Jupyter notebooks, you may have to run the following command to make Jupyter Lab aware of the environment:

    ```bash
    uv run python -m ipykernel install --user --name CausalPy
    ```

    Prefer conda-forge instead? See [Alternative setup: conda/micromamba](#alternative-setup-condamicromamba) — both paths lead to the same `make test`.

1. You can then work on your changes locally, in your feature branch. Add changed files using `git add` and then `git commit` files:

   ```bash
   git add modified_files
   git commit -m "Message summarizing commit changes"
   ```

   to record your changes locally.
   After committing, it is a good idea to sync with the base repository in case there have been any changes:

   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

   Then push the changes to your GitHub account with:

   ```bash
   git push -u origin my-feature
   ```

1. Before you submit a Pull Request, follow the [Pull request checklist](#pull-request-checklist).

1. Finally, to submit a pull request, go to the GitHub web page of your fork of the CausalPy repo. Click the 'Pull request' button to send your changes to the project's maintainers. If this would be your first merged pull request here, you need an assignment first. See [First pull requests](#first-pull-requests).

## Alternative setup: conda/micromamba

uv is the default developer environment (see [Local development steps](#local-development-steps)); conda/micromamba remains a supported alternative for contributors who prefer conda-forge builds — for example if you rely on conda-forge's BLAS-linked PyTensor. GitHub Actions CI runs tests on uv only; the conda path is validated locally and by a lightweight `environment.yml` sync check in CI, not by running the test suite twice.

Throughout this section, `conda` is used as a placeholder — you can substitute `mamba` or `micromamba` in any command. If none are installed, install micromamba:

```bash
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
```

Then:

```bash
git clone git@github.com:<your-github-handle>/CausalPy.git && cd CausalPy
conda env create -f environment.yml
conda run -n CausalPy make setup-conda  # Installs package + all dev dependencies + prek hooks
```

**Note:** `environment.yml` is generated from `pyproject.toml` by a prek hook (the same source of truth `uv.lock` derives from). To change dependencies, edit `pyproject.toml` and run `prek run --all-files` (or regenerate with `pyproject2conda yaml` using the same args as in `.pre-commit-config.yaml`). During iterative work, prefer scoped runs like `prek run --files <file1> <file2>`. Do not edit `environment.yml` by hand — it will be overwritten, and CI's `check-environment-yml` job fails if it drifts from `pyproject.toml`.

To update an existing environment after changes to `environment.yml` (e.g. after pulling or after regenerating it from `pyproject.toml`):

```bash
conda env update --file environment.yml --prune
```

For interactive development, either activate the environment or drop into a subshell:

```bash
conda activate CausalPy
# or
conda run -n CausalPy bash  # no shell init needed
```

Either way, subsequent commands run inside the environment without prefixing each one. You can also prefix individual commands with `conda run -n CausalPy` if you prefer. `make setup-conda` (unlike the default `make setup`, which is wired to uv) installs the package and dev extras with plain `pip install` inside the already-active conda environment:

```bash
conda run -n CausalPy make setup-conda
```

If you are editing or writing new examples in the form of Jupyter notebooks, you may have to run the following command to make Jupyter Lab aware of the `CausalPy` environment:

```bash
conda run -n CausalPy python -m ipykernel install --user --name CausalPy
```

From here, the rest of this guide applies identically — `make test`, `make lint`, `make html`, etc. — just run them with `conda run -n CausalPy <command>` (or from inside an activated shell) instead of `uv run <command>`.

## Public API compatibility

The authoritative [four-tier API policy](ARCHITECTURE.md#public-api-policy) defines which paths are stable and their SemVer expectations. Before adding, promoting, or changing an API, identify its tier in the PR and update the applicable Sphinx or manifest surface. Do not infer public support from an import path, a whole-submodule re-export, or an unprefixed name; leave an ambiguous helper in Tier 3 until maintainers explicitly promote it. Tier 1 and Tier 2 changes need documentation and a compatibility or migration plan for breaking changes; add an observable contract test or deterministic checker only when the rule does not require heuristic judgment. Tier 4 protocol changes need integrator-facing migration guidance.

## Pull request checklist

We recommend that your contribution complies with the following guidelines before you submit a pull request:

- If your pull request addresses an issue, describe the issue in the title and link it with a closing keyword in the pull request description or a commit message, for example `Fixes #123`. A bare `#123` does not close the issue and does not satisfy the [first pull request](#first-pull-requests) rule.

- All public methods must have informative docstrings with sample usage when appropriate.

- Example usage in docstrings is tested via doctest, which can be run via

    ```bash
    uv run make doctest
    ```

- Doctest can also be run directly via pytest, which can be helpful to run only specific tests during development. The following commands run all doctests, only doctests in the pymc_models module, and only the doctests for the `PyMCModel` class in pymc_models:

    ```bash
    uv run pytest --doctest-modules causalpy/
    uv run pytest --doctest-modules causalpy/pymc_models.py
    uv run pytest --doctest-modules causalpy/pmyc_models.py::causalpy.pymc_models.PyMCModel
    ```

- To indicate a work in progress please mark the PR as `draft`. Drafts may be useful to (1) indicate you are working on something to avoid duplicated work, (2) request broad review of functionality or API, or (3) seek collaborators.

- All other tests pass when everything is rebuilt from scratch. Tests can be run with:

    ```bash
    uv run make test
    ```

- For pull requests that change Python source or tests, run the local patch coverage gate before marking the PR ready for review or pushing for CI (not on every commit — it runs the full suite):

    ```bash
    uv run make test-patch-cov
    ```

    This runs the test suite with coverage, writes `coverage.xml`, and uses `diff-cover` to fail when changed lines in production code (excluding `causalpy/tests/*`) fall below the local patch threshold (default 96%, aligned with Codecov’s patch gate). The compare branch defaults to `upstream/main` when that tracking branch exists and falls back to `origin/main` otherwise. If your branch targets a different base, set `DIFF_COVER_COMPARE_BRANCH`, for example `DIFF_COVER_COMPARE_BRANCH=upstream/release make test-patch-cov`.

- When adding additional functionality, either edit an existing example, or create a new example (typically in the form of a Jupyter Notebook). Have a look at other examples for reference. Examples should demonstrate why the new functionality is useful in practice.

### Adding a new example notebook

When adding a new example notebook to the documentation gallery:

1. **Place the notebook** in `docs/source/notebooks/` following the naming convention `{method}_{model}.ipynb` (e.g., `did_pymc.ipynb`, `rd_skl.ipynb`).

2. **Ensure the notebook has at least one plot/figure** in its outputs. The gallery generation script (`scripts/generate_gallery.py`) will automatically extract the first PNG image from the notebook outputs to create a thumbnail. If the notebook has no outputs, the script will attempt to execute it to generate the thumbnail.

3. **Add the notebook to `docs/source/notebooks/gallery.yaml`** under the appropriate category:
   - `title`: card title for the gallery grid
   - `notebook`: filename stem without extension
   - optional `thumbnail: false` when there is no plot (e.g. `sensitivity_checks.md`)
   - optional category `intro` text when adding a new method section

4. **Regenerate the gallery** (updates `index.md`, sidebar toctrees, and thumbnails):

   ```bash
   uv run make gallery
   ```

   Thumbnails are gitignored (`docs/source/_static/thumbnails/`) and are also generated during `make html` / Read the Docs builds.

5. **Build and test the documentation** to verify the notebook appears correctly in the gallery:

   ```bash
   uv run make html
   ```

   Then open `docs/_build/notebooks/index.html` in your browser to see the gallery and confirm the left sidebar lists the new notebook.

**Note**: `gallery.yaml` is the source of truth; `index.md` is generated. The `gallery-in-sync` prek hook enforces that they stay in sync.

- If your pull request makes a structural change — adding, removing, or reshaping an experiment class, PyMC or scikit-learn model, check, pipeline step, or a data contract — update [ARCHITECTURE.md](./ARCHITECTURE.md) in the same PR so the design overview stays accurate.

- Documentation and high-coverage tests are necessary for enhancements to be accepted.

- Documentation follows [NumPy style guide](https://numpydoc.readthedocs.io/en/latest/format.html)

- Notebook files are validated by prek using `nbformat` schema checks plus docs notebook conventions (`validate-notebooks`). Run `prek run --all-files` before pushing to catch malformed `.ipynb` files and docs navigation issues early.

- If you have changed the documentation, you should [build the docs locally](#building-the-documentation-locally) and check that the changes look correct.

- If notebook validation fails (`validate-notebooks`), use this recovery loop: (1) reopen and save or re-run the notebook in a notebook-aware editor for schema errors; for docs convention errors, follow the validator message, (2) if it still fails, restore the notebook from `main` and reapply only the intended edits with notebook-aware tooling, (3) rerun `prek run --all-files`, and (4) for docs notebook changes run `uv run make html` (or `conda run -n CausalPy make html` on the conda alternative) before pushing.

- Run any of the pre-existing examples in `CausalPy/docs/source/*` that contain analyses that would be affected by your changes to ensure that nothing breaks. This is a useful opportunity to not only check your work for bugs that might not be revealed by unit test, but also to show how your contribution improves CausalPy for end users.

- Your code passes linting tests. Run the line below to check linting errors:

  ```bash
  uv run make check_lint
  ```

  If you want to fix linting errors automatically, run

  ```bash
  uv run make lint
  ```

- Your code passes type checking. This is deliberately not a pre-commit hook: mypy only says anything useful when the project dependencies are importable, so run it from the project environment.

  ```bash
  uv run make typecheck
  ```

  The whole package type-checks clean, with no per-module `[[tool.mypy.overrides]]` entries in `pyproject.toml`. New code should not need one. The remaining exceptions are line-level `type: ignore` comments.

## Building the documentation locally

To build the documentation, run from the **project root**:

```bash
uv run make html
```

To clean and rebuild the documentation from scratch:

```bash
uv run make cleandocs
uv run make html
```

 Docs are built in docs/_build/html, but these docs are not committed to the GitHub repository due to .gitignore.

 📌 Note: The previous docs/Makefile has been removed. Please use only the root-level Makefile for documentation commands

## Overview of code structure

For a prose overview of CausalPy's design — the layered architecture, the `BaseExperiment` contract, the two-backend (PyMC / scikit-learn) model system, the pipeline and checks systems, the formula interface, and the reporting layer — see [ARCHITECTURE.md](./ARCHITECTURE.md). It is the fastest way to understand where things live and how the pieces fit together.

The auto-generated UML diagrams below complement that overview:

Classes
![](docs/source/_static/classes.svg)

Packages
![](docs/source/_static/packages.svg)

The packages diagram leaves out an import when a chain of other arrows already connects the two modules, so a missing arrow does not always mean "no import". Imports that pyreverse marks as type-only are not drawn.

UML diagrams can be created with the command below.

```bash
uv run make uml
```

---

## Releasing

Releases are cut by a repo admin. The version lives in one place: `causalpy/version.py` (`__version__`). setuptools reads it dynamically (`attr = "causalpy.version.__version__"`), so `pyproject.toml` has no static version. Do not add one. The `causalpy` entry in `uv.lock` has no version field. Do not hand-add one.

The bump targets require a stable `MAJOR.MINOR.PATCH` version. To prepare a release candidate or the first stable release after a candidate, choose the exact version in a version-bump pull request. Use `MAJOR.MINOR.PATCHrcN` for candidates, such as `1.0.0rc2`. Run `uv lock` and include `uv.lock` only if it changes.

From a clean `main` that matches `origin/main`:

```bash
make release-patch   # 1.2.3 -> 1.2.4
make release-minor   # 1.2.3 -> 1.3.0
make release-major   # 1.2.3 -> 2.0.0
```

Each target computes the next version, creates a branch, and commits the bump there. It does not commit on `main`, push `main`, or create a tag. It runs `uv lock` and includes `uv.lock` in the commit only when that command changes the lock. It then pushes the branch and opens a pull request against `main`. The pull request names the old and new version. It also says what to do after merge. The command leaves you on the bump branch.

After the version-bump pull request merges, check out the merged bump commit so local `main` matches `origin/main`, and run:

```bash
make release-publish
```

That tags only the merged bump with the bare version (`1.2.3`, not `v1.2.3`) and pushes only that tag with your git credentials, not `GITHUB_TOKEN`. It does not commit. It refuses if `main` is not the merged bump, if the tag already exists, or if the tag would not equal the package version. The refusal names the fix.

Release candidates use the same publication path as stable versions. GitHub marks candidate releases as prereleases and excludes them from Latest. Install a particular candidate from PyPI with a pinned version such as `pip install "causalpy==1.0.0rc2"`.

The tag push creates the GitHub Release with generated notes and starts the PyPI jobs in `.github/workflows/release.yml`. Those jobs listen for the tag push itself. A release created with `GITHUB_TOKEN` cannot trigger another workflow, and Actions "Run workflow" does not publish. Existing pull request and `main` push build checks stay. Test PyPI runs, then the real upload waits for approval in the `release` environment. Tag protection and that environment review stay. Non-admins cannot publish.

---

## Contributor pathways and permissions

Contributions are welcome from the community. This section describes how contributors can grow their responsibilities in the CausalPy project and the GitHub permissions that come with each level.

### Current maintainers

<!-- Update this list as the team evolves -->

- [@drbenvincent](https://github.com/drbenvincent)
- [@juanitorduz](https://github.com/juanitorduz)
- [@NathanielF](https://github.com/NathanielF)
- [@lucianopaz](https://github.com/lucianopaz)

### Principles

- **Earned trust, least privilege:** permissions increase gradually as trust is built.
- **Transparency:** criteria and expectations are clear and applied consistently.
- **Sustainability:** pathways should reduce maintainer load over time.
- **Safety by default:** branch protection and CI checks remain in place regardless of role.
- **Respect:** all contributions (code and non-code) are valued.

### Pathway overview

| Level | GitHub permission | Typical scope | Primary focus |
| --- | --- | --- | --- |
| Community participant | N/A | Participate via issues, discussions, and assigned PRs from forks | Reporting, ideas, fixes, docs, examples, tests |
| Triager | Triage | Manage issues/PRs (no write) | Labels, reproductions, routing, housekeeping |
| Collaborator | Write | Contribute directly to branches | Regular PRs, reviews, maintenance |
| Maintainer | Maintain | Manage repository operations | Merging, releases, governance, roadmap |

> Note: Titles are descriptive. GitHub permission is the enforceable access level.

### Levels in detail

#### 1) Community participant (public access)

**Who this is for**

- Anyone engaging with the project: users, researchers, educators, and prospective contributors.

**What you can do**

- Open issues (bug reports, feature requests, questions).
- Participate in discussions.
- Submit pull requests from forks (code, docs, tests, examples) after a maintainer assigns you, if this would be your first merged pull request here. See [First pull requests](#first-pull-requests).
- Review PRs by leaving comments and suggestions.

**Expectations**

- Follow the [Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).
- Prefer small, focused PRs.
- Include tests and docs updates when appropriate.
- Be responsive to reviewer feedback.

**Signals you may be ready for elevated access**

- Consistently helpful participation and good judgment.
- High-quality issue reports (clear repro, version info).
- A track record of merged contributions and constructive reviews.

---

#### 2) Triager (Triage)

**Who this is for**

- Contributors who help maintain project hygiene by managing issues and PR flow without changing code directly.

**What you can do (typical)**

- Apply and manage labels.
- Ask for reproductions, logs, environment details.
- Close duplicates, redirect questions to Discussions.
- Keep PRs moving by requesting changes, tagging reviewers, and nudging for updates.

**What you cannot do**

- Merge PRs.
- Change repository settings.

**Expectations**

- Use a consistent labeling taxonomy.
- Be neutral and kind; focus on clarity.
- Escalate ambiguous/controversial decisions to maintainers.

**Suggested criteria**

- Demonstrated helpfulness over time (e.g., 4–8 weeks of consistent triage activity).
- Sound judgment on duplicates, scope, and priority.

**Nomination and granting**

- Maintainers can invite directly, or a contributor can request the role by [opening a GitHub issue](https://github.com/pymc-labs/CausalPy/issues/new).
- Access is reviewed periodically; inactivity may result in stepping down.

---

#### 3) Collaborator (Write)

**Who this is for**

- Contributors who actively push changes and can be trusted with direct write access.

**What you can do (typical)**

- Push branches to the main repository.
- Help maintain CI, docs, examples.
- Perform routine maintenance tasks (refactors, dependency updates) within agreed scope.

**Expectations**

- Demonstrate good engineering hygiene: tests, docs, changelog discipline (as applicable).
- Respect backwards compatibility and public API stability.
- Participate in code review (both giving and receiving).

**Suggested criteria**

- Sustained contributions (e.g., multiple merged PRs across at least a few weeks/months).
- High-quality reviews that improve code quality and catch issues.
- Familiarity with project standards and tooling.

**Safety mechanisms**

- Branch protection remains enabled (required checks, review requirements).
- Prefer PR-based changes even for collaborators.

---

#### 4) Maintainer (Maintain)

**Who this is for**

- People who help run the project: merging, release coordination, and repository management.

**What you can do (typical)**

- Merge PRs.
- Manage labels and milestones.
- Coordinate releases and ensure release notes are accurate. See [Releasing](#releasing).
- Manage project boards (if used).

**Expectations**

- Consistent review and merge quality.
- Ability to mediate disagreements and drive decisions.
- Active stewardship of community norms.

**Suggested criteria**

- Track record of high-impact contributions and reliable collaboration.
- Demonstrated leadership: mentoring, reviews, triage, roadmap contributions.
- Comfortable with responsible disclosure and security processes (if applicable).

**Onboarding**

- Start with a limited scope (e.g., one module or docs/releases) and expand.

---

### Decision process

#### How people are invited

- A maintainer opens a short nomination discussion (or uses an internal maintainer thread) referencing:
  - contributions (PRs/issues/reviews)
  - areas of ownership
  - proposed permission level
- After a short review period, maintainers grant access.

#### Resolving disagreements

- Decisions are made by informal consensus among maintainers.
- If consensus cannot be reached, a simple majority decides.
- For project-wide decisions (e.g., major API changes, new maintainers), give at least one week for async discussion before finalizing.

#### How to step down

- Anyone can request to step down at any time.
- Access can be reduced after long inactivity to minimize risk.

#### A note on Admin access

Admin access is reserved for project leads and is not part of the contributor pathway. Admins handle repository settings, secrets, and GitHub Actions configuration.

### GitHub Actions event policy for pull_request_target

Since 2 December 2026 GitHub blocks the `pull_request_target` event by default in public repositories that have no Actions event policy ([GitHub docs](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target#default-policy-for-pull_request_target)). A blocked run ends as `startup_failure` with no jobs, and `gh run view` blames the workflow file even though the file is fine. The pull request automation in `assign-pr-author.yml`, `first-pr-assignment.yml`, `pr-issue-label-sync.yml`, `pr-issue-mention.yml`, and `welcome.yml` needs this event, because it labels, comments on, and assigns pull requests from forks, and the read-only `pull_request` token cannot do that. None of these workflows checks out or runs pull request code.

The policy that allows them is kept in [`.github/actions-policies/pull-request-target.json`](./.github/actions-policies/pull-request-target.json). GitHub does not read this file: an admin applies it under Settings > Actions > Policies, or with `gh api -X POST -H "X-GitHub-Api-Version: 2026-03-10" repos/pymc-labs/CausalPy/actions/policies --input .github/actions-policies/pull-request-target.json`. To change an existing policy, send `PUT repos/pymc-labs/CausalPy/actions/policies/<policy id>` with the fields to change; leaving out `workflow_path` keeps the current targeting ([REST docs](https://docs.github.com/en/rest/actions/policies)).

An event policy is an allowlist for the workflows it targets. GitHub's docs say policies layer like rulesets and that organization and repository policies add to the restrictions set above them ([GitHub docs](https://docs.github.com/en/actions/how-tos/administer/control-workflow-execution#preparing-to-add-protections)). They do not say outright that every applicable policy must allow a run; that is our reading, and it is why a repository policy cannot loosen an organization one. Keep the policy scoped to these files by path, and list every event they use: `welcome.yml` also runs on `issues`. A policy that targets every workflow and allows only `pull_request_target` would block the `pull_request` and `push` runs of CI.

`causalpy/tests/test_actions_event_policy.py` checks that the JSON file targets exactly the workflows that use `pull_request_target` and allows every event they use. When a workflow starts or stops using the event, or adds another event, update the JSON file in the same pull request, and have an admin apply the change after it merges.

### Role expectations checklist

- Communicate clearly and respectfully.
- Default to PR-based workflows.
- Keep changes small and reviewable.
- Prefer documenting decisions in issues/PRs.

### Appendix: Quick rubric for promotion

Consider promoting when a contributor reliably demonstrates:

- **Quality:** produces correct changes with appropriate tests/docs.
- **Judgment:** scopes work well and respects compatibility.
- **Collaboration:** responds to review, helps others, communicates.
- **Consistency:** shows up over time rather than one-off activity.

---

This guide takes some inspiration from the [Bambi guide to contributing](https://github.com/bambinos/bambi/blob/main/docs/CONTRIBUTING.md)
