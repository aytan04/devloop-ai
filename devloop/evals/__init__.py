"""Evals: run the agent on small tasks built on the fixtures, and grade each run.

The tasks, their hidden tests and reference solutions are in evals/ at the top
of the repository, and the fixtures in fixtures/. They are files of the
repository, not of the package, so the evals need a checkout of devloop-ai.
"""

from pathlib import Path

# The folder that devloop was imported from, with the devloop package in it.
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
EVALS_DIR = PROJECT_DIR / "evals"
TASKS_DIR = EVALS_DIR / "tasks"
RESULTS_DIR = EVALS_DIR / "results"
FIXTURES_DIR = PROJECT_DIR / "fixtures"
