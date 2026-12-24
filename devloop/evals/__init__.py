"""Evals: run the agent on small tasks built on the fixtures, and grade each run.

The tasks, their hidden tests and reference solutions are in evals/ at the top
of the repository, and the fixtures in fixtures/. They are files of the
repository, not of the package, so the evals need a checkout of devloop-ai.
The environment variable DEVLOOP_PROJECT_DIR can name that checkout; without
it, it is the folder that devloop was imported from.
"""

import os
from pathlib import Path

NEEDS_CHECKOUT = (
    "Evals run from a source checkout of devloop-ai: git clone "
    "https://github.com/aytan04/devloop-ai and run `devloop eval` inside it."
)


def _project_dir() -> Path:
    override = os.environ.get("DEVLOOP_PROJECT_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    # The folder with the devloop package in it.
    return Path(__file__).resolve().parent.parent.parent


PROJECT_DIR = _project_dir()
EVALS_DIR = PROJECT_DIR / "evals"
TASKS_DIR = EVALS_DIR / "tasks"
RESULTS_DIR = EVALS_DIR / "results"
FIXTURES_DIR = PROJECT_DIR / "fixtures"


def has_source_checkout() -> bool:
    """Whether the evals and fixtures folders are there, as in a checkout."""
    return EVALS_DIR.is_dir() and FIXTURES_DIR.is_dir()
