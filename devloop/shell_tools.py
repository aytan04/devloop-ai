"""Tools that let the agent run the tests and shell commands."""

import math
import re
import sys
import time
from functools import partial

from pydantic import Field, create_model

from devloop.agent import Tool, ToolError
from devloop.config import MAX_SHELL_TIMEOUT, DevloopConfig
from devloop.contracts import CaseResult, Runner, RunnerError, RunResult
from devloop.edit_tools import Approve, ask_approval
from devloop.fileutil import ToolInput, clip, count, display, printable, resolve_path
from devloop.output import clip_chars, clip_output
from devloop.process import ProcessError, run_command
from devloop.runner import SubprocessRunner
from devloop.workspace import Workspace

MAX_COMMAND_LENGTH = 2_000
MAX_LISTED_FAILURES = 10
MAX_REPORT_CHARS = 30_000
OUTPUT_TAIL_LINES = 60

_SHELL = "cmd.exe" if sys.platform == "win32" else "/bin/sh"

# A speed bump against the worst accidents, not a sandbox: a command can do
# anything the user can, in ways no list of patterns will catch. Asking the
# user before each command is the real protection.
_ARGS = r"[^;&|\n]*"  # The rest of a simple command.
_GIT = r"\bgit\s+(?:(?:-c\s+\S+|--?[\w-]+(?:=\S+)?)\s+)*"
# What a recursive delete must not point at: a drive, a home folder, the
# parent folder, or everything.
_OUTSIDE = (
    r"[a-z]:|~|\$\{?home\b|%(?:userprofile|homepath|homedrive)%"
    r"|\.\.(?![^\s/\\'\"])|\.?[/\\]?\*(?![^\s'\"])"
)
# Nor, for rm, any absolute path. The options of rd and del start with a
# slash, so for them only a bare / or \ counts.
_RM_TARGET = r"\s['\"]?(?:/|" + _OUTSIDE + ")"
_RD_TARGET = r"\s['\"]?(?:[/\\](?![^\s'\"])|" + _OUTSIDE + ")"
_BLOCKED = [
    (re.compile(pattern, re.IGNORECASE), reason)
    for pattern, reason in [
        (r"\b(?:sudo|doas|runas)\b", "it runs commands as another user"),
        (r"(?:^|[;&|(`]|\$\()\s*su\b", "it switches to another user"),
        (
            r"\brm\b(?=" + _ARGS + r"\s-(?:-recursive\b|[a-z]*r))"
            r"(?=" + _ARGS + r"\s-(?:-force\b|[a-z]*f))" + _ARGS + _RM_TARGET,
            "it deletes files outside the repository, or all of them",
        ),
        (
            r"\b(?:rd|rmdir|del|erase)\b(?=" + _ARGS + r"\s/s\b)" + _ARGS + _RD_TARGET,
            "it deletes files outside the repository, or all of them",
        ),
        (r"\bmkfs\b|\bformat\s+[a-z]:", "it formats a disk"),
        (r"\bdd\b(?=" + _ARGS + r"\b(?:if|of)=)", "dd can overwrite a whole disk"),
        (
            r"\b(?:shutdown|reboot|halt|poweroff)\b",
            "it shuts down or restarts the computer",
        ),
        (r":\s*\(\s*\)\s*\{", "it looks like a fork bomb"),
        (
            r"\b(?:curl|wget)\b[^;&\n]*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b",
            "it runs a downloaded script without anyone reading it",
        ),
        (_GIT + r"push\b", "git push publishes commits"),
        (
            _GIT + r"reset\b" + _ARGS + r"--hard\b",
            "git reset --hard throws away uncommitted work",
        ),
        (
            _GIT + r"clean\b(?=" + _ARGS + r"\s-(?:-force\b|[a-z]*f))",
            "git clean -f deletes untracked files",
        ),
        (
            r"\bchmod\b(?=" + _ARGS + r"\s-(?:-recursive\b|[a-z]*r))"
            r"(?=" + _ARGS + r"\s0?777\b)",
            "chmod -R 777 lets everyone change the files",
        ),
        (r">\s*/dev/(?:sd|hd|nvme|disk|mmcblk)", "it writes to a disk device"),
    ]
]


class RunTestsInput(ToolInput):
    path_filter: str | None = Field(
        default=None,
        description=(
            "Run only this test file or test, like 'tests/test_app.py' or "
            "'tests/test_app.py::test_add'. Leave it out to run the whole "
            "suite. Works only with the default pytest command."
        ),
    )


class RunShellInput(ToolInput):
    command: str = Field(
        description="The command line to run, like 'python -m pip install requests'."
    )
    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=MAX_SHELL_TIMEOUT,
        description=(
            f"Seconds to wait before the command is stopped, from 1 to "
            f"{MAX_SHELL_TIMEOUT}."
        ),
    )


def make_shell_tools(
    workspace: Workspace,
    runner: Runner,
    config: DevloopConfig,
    approve: Approve | None = None,
) -> list[Tool]:
    """Return the run_tests and run_shell tools for workspace.

    approve decides whether each command is run. None runs every command that
    is not blocked. The tests run without asking.
    """
    default_timeout = min(max(math.ceil(config.shell_timeout), 1), MAX_SHELL_TIMEOUT)
    shell_input = create_model(
        "RunShellInput",
        __base__=RunShellInput,
        timeout_seconds=(
            int,
            Field(
                default=default_timeout,
                ge=1,
                le=MAX_SHELL_TIMEOUT,
                description=RunShellInput.model_fields["timeout_seconds"].description,
            ),
        ),
    )
    return [
        Tool(
            name="run_tests",
            description=(
                "Run the project's test suite and report which tests failed and "
                "why. Use it after every change to check your work. It does not "
                f"need approval. Shows the first {MAX_LISTED_FAILURES} failures "
                "with their messages."
            ),
            input_model=RunTestsInput,
            run=partial(_run_tests, workspace, runner, config),
        ),
        Tool(
            name="run_shell",
            description=(
                f"Run a shell command with {_SHELL} in the repository root and "
                "return its exit code and output. Use it for what the other "
                "tools cannot do, like installing a package, or running a "
                "script or a linter. Do not use it to read or edit files (use "
                "read_file and edit_file) or to run the tests (use run_tests). "
                "Commands cannot read input, and long-running commands such as "
                "servers are stopped at the timeout. Every command needs the "
                "user's approval."
            ),
            input_model=shell_input,
            run=partial(_run_shell, workspace, approve),
        ),
    ]


# --- run_tests ----------------------------------------------------------------


def _run_tests(
    workspace: Workspace, runner: Runner, config: DevloopConfig, args: RunTestsInput
) -> str:
    target = None
    if args.path_filter is not None:
        target = _check_filter(workspace, runner, config, args.path_filter)
    start = time.monotonic()
    try:
        if target is None:
            result = runner.run_tests(
                workspace.root, timeout_seconds=config.test_timeout
            )
        else:
            assert isinstance(runner, SubprocessRunner)  # Checked by _check_filter.
            result = runner.run_tests(
                workspace.root, timeout_seconds=config.test_timeout, path_filter=target
            )
    except RunnerError as exc:
        raise ToolError(
            f"The test runner itself failed: {exc}. This is not a problem with "
            "the code; tell the user."
        ) from exc
    elapsed = time.monotonic() - start
    return clip_chars(_report(result, config.test_timeout, elapsed), MAX_REPORT_CHARS)


def _check_filter(
    workspace: Workspace, runner: Runner, config: DevloopConfig, path_filter: str
) -> str:
    """Return path_filter as a pytest argument, or raise ToolError."""
    if config.test_command is not None:
        raise ToolError(
            "path_filter is not supported, because this project runs its tests "
            f"with its own command: {config.test_command}. Call run_tests "
            "without path_filter to run the whole suite."
        )
    selected = path_filter.strip()
    if not selected:
        raise ToolError("path_filter is empty. Leave it out to run every test.")
    # pytest would read these as options, or as a file of options.
    if selected.startswith(("-", "@")):
        raise ToolError(
            f"path_filter '{clip(printable(selected), 200)}' is not a test file. "
            "Give a test file or test id, like 'tests/test_app.py' or "
            "'tests/test_app.py::test_add'."
        )
    file, separator, test = selected.partition("::")
    path = resolve_path(workspace, file)
    if not path.exists():
        raise ToolError(
            f"'{display(workspace, path)}' does not exist. Use list_files to find "
            "the test files."
        )
    if not isinstance(runner, SubprocessRunner):
        raise ToolError(
            "This test runner cannot run part of the suite. Call run_tests "
            "without path_filter."
        )
    return workspace.relative(path) + separator + test


def _report(result: RunResult, timeout: float, elapsed: float) -> str:
    if result.status == "timed_out":
        lines = [f"Tests TIMED OUT after {timeout:g} s"]
    elif result.status == "broken":
        lines = [f"Test suite is BROKEN (could not run): {_last_line(result.output)}"]
    else:
        lines = [f"{_counts(result.cases)} (completed in {elapsed:.1f} s)"]
    failures = result.failures
    for case in failures[:MAX_LISTED_FAILURES]:
        label = "ERROR" if case.outcome == "error" else "FAILED"
        lines += ["", f"{label} {case.id}", *([case.message] if case.message else [])]
    hidden = len(failures) - MAX_LISTED_FAILURES
    if hidden > 0:
        lines += ["", f"… and {hidden} more"]
    if result.status == "broken" or not result.cases:
        tail = clip_output(result.output, head_lines=0, tail_lines=OUTPUT_TAIL_LINES)
        lines += ["", "Output:", tail.rstrip("\n") or "(no output)"]
    return "\n".join(lines)


def _counts(cases: tuple[CaseResult, ...]) -> str:
    def number(outcome: str) -> int:
        return sum(case.outcome == outcome for case in cases)

    return (
        f"Tests: {number('passed')} passed, {number('failed')} failed, "
        f"{count(number('error'), 'error', 'errors')}, {number('skipped')} skipped"
    )


def _last_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return clip(lines[-1], 300) if lines else "no output"


# --- run_shell ----------------------------------------------------------------


def _run_shell(
    workspace: Workspace, approve: Approve | None, args: RunShellInput
) -> str:
    command = args.command
    if not command.strip():
        raise ToolError(
            "The command is empty. Give the command line to run, like "
            "'python -m pip list'."
        )
    if len(command) > MAX_COMMAND_LENGTH:
        raise ToolError(
            f"The command is {len(command):,} characters long; the limit is "
            f"{MAX_COMMAND_LENGTH:,}. Put a long script in a file with "
            "create_file, and run that."
        )
    if "\0" in command:
        raise ToolError("The command contains a NUL byte. Remove it and try again.")
    for pattern, reason in _BLOCKED:
        if pattern.search(command):
            raise ToolError(
                f"This command is blocked for safety: {reason}. Ask the user to "
                "run it themselves if it is really needed."
            )
    if approve is not None:
        ask_approval(
            approve,
            f"Run command in {workspace.relative(workspace.root) or '.'}",
            "$ " + command,
        )
    try:
        result = run_command(
            command, cwd=workspace.root, timeout=args.timeout_seconds, shell=True
        )
    except ProcessError as exc:
        raise ToolError(str(exc)) from exc

    if result.timed_out:
        lines = [f"TIMED OUT after {args.timeout_seconds} s; the process was stopped"]
    else:
        lines = [f"Exit code: {result.exit_code} ({result.duration_seconds:.1f} s)"]
    if result.output_truncated_bytes:
        lines.append(
            f"The output was too long: {result.output_truncated_bytes:,} bytes "
            "in the middle were left out."
        )
    output = clip_output(result.output) if result.output.strip() else "(no output)"
    return "\n".join(lines) + "\n\n" + output
