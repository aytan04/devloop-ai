import io
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import devloop
from devloop import cli, evals, repomap, transcript
from devloop.agent import AgentResult
from devloop.context import ContextTrimmer
from devloop.contracts import (
    AssistantMessage,
    LLMError,
    LLMResponse,
    ModelReplied,
    RunFinished,
    RunStarted,
    StepStarted,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    Usage,
    UserMessage,
)
from devloop.evals.grading import Grade
from devloop.evals.report import EvalRun, compare, load_run
from devloop.evals.runner import TaskResult, Variant
from devloop.evals.selfcheck import TaskCheck
from devloop.evals.workdir import SetupError
from devloop.fakes import FakeLLMClient
from devloop.nudge import NUDGE
from devloop.repomap import estimate_tokens
from devloop.transcript import TranscriptWriter, load_transcript

PROJECT = Path(__file__).parent.parent

DONE = LLMResponse(
    message=AssistantMessage(content="All finished here."), stop_reason="end_turn"
)
SUMMARY = LLMResponse(
    message=AssistantMessage(
        content="**Problem** page_count rounds down\n\n**What's left** Two bugs"
    ),
    stop_reason="end_turn",
)
LIST = LLMResponse(
    message=AssistantMessage(
        tool_calls=(ToolCall(id="1", name="list_files", input={}),)
    ),
    stop_reason="tool_use",
)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    for name in ("GEMINI_API_KEY", "DEVLOOP_MODEL", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)


@pytest.fixture
def repo(tmp_path):
    """A copy of the sample repo that is not a git repository."""
    return shutil.copytree(PROJECT / "fixtures" / "sample_repo", tmp_path / "repo")


@pytest.fixture
def use_client(monkeypatch):
    """Make the CLI use the given client. Returns the model names it asked for."""

    def use(client):
        models = []
        monkeypatch.setattr(
            cli, "make_client", lambda model: models.append(model) or client
        )
        return models

    return use


def invoke(*args, input=None):
    """Run devloop with these arguments, picking the app the way main does."""
    argv = [str(arg) for arg in args]
    return CliRunner().invoke(cli.dispatch(argv), argv, input=input)


def invoke_no_plan(*args, input=None):
    """For scripts that change files right away, in tests that are not about plans."""
    return invoke(*args, "--no-plan", input=input)


def test_help_lists_all_options():
    result = invoke("--help")
    assert result.exit_code == 0
    for option in (
        *("--repo", "-C", "--model", "--max-steps", "--yes", "-y"),
        *("--verbose", "-v", "--version", "DEVLOOP_MODEL", "--test-cmd"),
        *("--allow-dirty", "--no-plan", "--max-tokens-total", "--no-wrap-up"),
        *("--repo-map-tokens", "--no-repo-map"),
        *("--context-high", "--context-low", "--no-trim", "--no-nudge"),
    ):
        assert option in result.output
    assert "--repeat-limit" not in result.output


def test_version():
    result = invoke("--version")
    assert result.exit_code == 0
    assert result.output.strip() == f"devloop {devloop.__version__}"


def test_python_dash_m_devloop():
    result = subprocess.run(
        [sys.executable, "-m", "devloop", "--version"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    expected = (0, f"devloop {devloop.__version__}")
    assert (result.returncode, result.stdout.strip()) == expected


def test_successful_run(repo, use_client):
    client = FakeLLMClient([LIST, DONE])
    use_client(client)
    result = invoke("what is here?", "--repo", repo)

    assert result.exit_code == 0, result.output
    assert "what is here?" in result.output
    assert "asks before changes" in result.output
    assert "list_files" in result.output
    assert "README.md" in result.output
    assert "All finished here." in result.output
    assert client.requests[0].system.startswith("## Role")
    assert "shopcart/cart.py" in client.requests[1].messages[-1].results[0].content


def test_verbose_shows_full_tool_output(repo, use_client):
    use_client(FakeLLMClient([LIST, DONE]))
    assert "more lines)" in invoke("go", "-C", repo).output
    use_client(FakeLLMClient([LIST, DONE]))
    output = invoke("go", "-C", repo, "-v").output
    assert "more lines)" not in output
    assert "tests/test_pagination.py" in output


def test_step_limit_exits_1_with_a_summary(repo, use_client):
    client = FakeLLMClient([LIST, LIST, SUMMARY])
    use_client(client)
    result = invoke("go", "-C", repo, "--max-steps", 2)
    assert result.exit_code == 1
    assert " Stopped " in result.output
    assert "Reached the limit of 2 steps." in result.output
    assert "raise --max-steps" in result.output
    assert "─ Summary ─" in result.output
    assert "page_count rounds down" in result.output
    assert client.requests[-1].tools == ()


def test_no_wrap_up_skips_the_summary(repo, use_client):
    client = FakeLLMClient([LIST, LIST])
    use_client(client)
    result = invoke("go", "-C", repo, "--max-steps", 2, "--no-wrap-up")
    assert result.exit_code == 1
    assert len(client.requests) == 2
    assert "Summary" not in result.output


def test_token_budget_exits_1(repo, use_client):
    listing = LIST.model_copy(update={"usage": Usage(input_tokens=6_000)})
    client = FakeLLMClient([listing, listing, SUMMARY])
    use_client(client)
    result = invoke("go", "-C", repo, "--max-tokens-total", 10_000)
    assert result.exit_code == 1
    assert "Used 12,000 tokens; the budget is 10,000." in result.output
    assert "raise --max-tokens-total" in result.output
    assert "page_count rounds down" in result.output
    assert len(client.requests) == 3


def test_stop_options_are_passed_to_the_agent(repo, use_client, monkeypatch):
    calls = []

    def run_agent(client, task, **options):
        calls.append(options)
        return AgentResult("completed", (), 0, Usage())

    monkeypatch.setattr(cli, "run_agent", run_agent)
    use_client(FakeLLMClient([]))
    assert invoke("go", "-C", repo).exit_code == 0
    custom = ("--max-tokens-total", 12_345, "--no-wrap-up", "--repeat-limit", 5)
    assert invoke("go", "-C", repo, *custom).exit_code == 0

    default, custom = calls
    assert (default["max_tokens_total"], default["wrap_up"]) == (350_000, True)
    assert (custom["max_tokens_total"], custom["wrap_up"]) == (12_345, False)
    # should_stop is a method of the run's StopPolicy.
    assert default["should_stop"].__self__.repeat_limit == 3
    assert custom["should_stop"].__self__.repeat_limit == 5


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_reply_exits_1(repo, use_client, stop_reason):
    reply = LLMResponse(message=AssistantMessage(), stop_reason=stop_reason)
    use_client(FakeLLMClient([reply]))
    assert invoke("go", "-C", repo).exit_code == 1


def test_llm_error_exits_2(repo, use_client):
    use_client(FakeLLMClient([LLMError("503: overloaded")]))
    result = invoke("go", "-C", repo)
    assert result.exit_code == 2
    assert "503: overloaded" in result.output


def test_missing_api_key_exits_2_with_instructions(repo):
    result = invoke("go", "-C", repo)
    assert result.exit_code == 2
    assert "export GEMINI_API_KEY=..." in result.output
    assert '$env:GEMINI_API_KEY="..."' in result.output
    assert "Traceback" not in result.output


def test_other_setup_error_exits_2(repo, monkeypatch):
    def broken(model):
        raise ValueError("bad model")

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(cli, "make_client", broken)
    result = invoke("go", "-C", repo)
    assert result.exit_code == 2
    assert "Could not start: bad model" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ("--max-steps", "0"),
        ("--max-steps", "101"),
        ("--max-tokens-total", "9999"),
        ("--repeat-limit", "1"),
        ("--repo-map-tokens", "-1"),
        ("--context-high", "4999"),
        ("--context-low", "0"),
        ("--repo", "does-not-exist"),
        ("--repo", __file__),
    ],
)
def test_invalid_options_are_rejected(use_client, args):
    models = use_client(FakeLLMClient([DONE]))
    result = invoke("go", *args)
    assert result.exit_code == 2
    assert args[0] in result.output
    assert models == []


def test_model_selection(repo, use_client, monkeypatch):
    models = use_client(FakeLLMClient([DONE] * 3))
    invoke("go", "-C", repo)
    monkeypatch.setenv("DEVLOOP_MODEL", "from-env")
    assert "from-env" in invoke("go", "-C", repo).output
    invoke("go", "-C", repo, "--model", "from-option")
    assert models == ["gemini-3.8-flash", "from-env", "from-option"]


def test_yes_is_shown_in_the_header(repo, use_client):
    use_client(FakeLLMClient([DONE]))
    assert "auto-approve" in invoke("go", "-C", repo, "--yes").output


def test_ctrl_c_exits_130(repo, use_client):
    class InterruptedClient:
        def complete(self, request):
            raise KeyboardInterrupt

    use_client(InterruptedClient())
    result = invoke_no_plan("go", "-C", repo)
    assert result.exit_code == 130
    assert "Interrupted" in result.output
    assert "Traceback" not in result.output


EDIT = LLMResponse(
    message=AssistantMessage(
        tool_calls=(
            ToolCall(
                id="1",
                name="edit_file",
                input={
                    "path": "README.md",
                    "old_string": "# shopcart",
                    "new_string": "# [red]new[/red] title " + "long " * 40 + "END",
                },
            ),
        )
    ),
    stop_reason="tool_use",
)


@pytest.mark.parametrize(
    "answer, applied",
    [("y\n", True), ("n\n", False), ("\n", False), (None, False)],
    ids=["yes", "no", "default", "no input"],
)
def test_changes_are_applied_only_when_approved(repo, use_client, answer, applied):
    before = (repo / "README.md").read_text()
    client = FakeLLMClient([EDIT, DONE])
    use_client(client)
    result = invoke_no_plan("rename it", "-C", repo, input=answer)

    assert result.exit_code == 0, result.output
    assert "Edit README.md" in result.output
    assert "-# shopcart" in result.output
    assert "+# [red]new[/red] title" in result.output
    assert "END" in result.output
    assert "Apply this change?" in result.output
    assert ("rejected this change" in result.output) != applied
    after = (repo / "README.md").read_text()
    assert after.startswith("# [red]new[/red] title") if applied else after == before


def test_yes_applies_changes_without_asking(repo, use_client):
    use_client(FakeLLMClient([EDIT, DONE]))
    result = invoke_no_plan("rename it", "-C", repo, "--yes")
    assert result.exit_code == 0, result.output
    assert "Apply this change?" not in result.output
    assert "new[/red] title" in (repo / "README.md").read_text()


# --- Tests and commands -------------------------------------------------------

PYTHON = (
    subprocess.list2cmdline([sys.executable])
    if sys.platform == "win32"
    else shlex.quote(sys.executable)
)


def use_tool(name, **tool_input):
    return LLMResponse(
        message=AssistantMessage(
            tool_calls=(ToolCall(id="1", name=name, input=tool_input),)
        ),
        stop_reason="tool_use",
    )


def tool_result(client):
    """Return the result of the first tool call the client's script made."""
    return client.requests[1].messages[-1].results[0]


def test_tests_run_with_pytest_by_default(repo, use_client):
    client = FakeLLMClient([use_tool("run_tests"), DONE])
    use_client(client)
    result = invoke("check", "-C", repo)

    # The agent finished, but the tests fail.
    assert result.exit_code == 1, result.output
    assert "pytest (default)" in result.output
    report = tool_result(client).content
    assert report.startswith("Tests: 15 passed, 4 failed")
    # The summary is shown even though the report is longer than the preview.
    assert "Tests: 15 passed, 4 failed" in result.output
    assert " Stopped " in result.output
    assert "The agent finished, but the last test run failed." in result.output
    assert "Tests   4 failed" in result.output


def test_test_cmd_option_is_used(repo, use_client):
    command = f"{PYTHON} -c \"import sys; print('custom suite ran'); sys.exit(1)\""
    client = FakeLLMClient([use_tool("run_tests"), DONE])
    use_client(client)
    result = invoke("check", "-C", repo, "--test-cmd", command)

    assert result.exit_code == 1, result.output
    assert "pytest (default)" not in result.output
    report = tool_result(client).content
    assert report.startswith("Tests: 0 passed, 1 failed")
    assert "FAILED test_command" in report
    assert "custom suite ran" in report


def test_invalid_config_exits_2(repo, use_client):
    models = use_client(FakeLLMClient([DONE]))
    with (repo / "pyproject.toml").open("a") as file:
        file.write('\n[tool.devloop]\ntest_timeout = "abc"\n')
    result = invoke_no_plan("go", "-C", repo)

    assert result.exit_code == 2
    assert "pyproject.toml" in result.output
    assert "test_timeout" in result.output
    assert "Traceback" not in result.output
    assert models == []


SHELL = use_tool(
    "run_shell", command=f"{PYTHON} -c \"open('marker.txt', 'w').close()\""
)


@pytest.mark.parametrize(
    "answer, ran",
    [("y\n", True), ("n\n", False), (None, False)],
    ids=["yes", "no", "no input"],
)
def test_commands_run_only_when_approved(repo, use_client, answer, ran):
    client = FakeLLMClient([SHELL, DONE])
    use_client(client)
    result = invoke_no_plan("make a marker", "-C", repo, input=answer)

    assert result.exit_code == 0, result.output
    assert "Run command in ." in result.output
    assert "$ " in result.output and "marker.txt" in result.output
    assert "Run this command?" in result.output
    assert "Apply this change?" not in result.output
    assert (repo / "marker.txt").exists() == ran
    content = tool_result(client).content
    assert content.startswith("Exit code: 0") if ran else "rejected" in content


def test_yes_runs_commands_without_asking(repo, use_client):
    use_client(FakeLLMClient([SHELL, DONE]))
    result = invoke_no_plan("make a marker", "-C", repo, "--yes")

    assert result.exit_code == 0, result.output
    assert "Run this command?" not in result.output
    assert "Exit code: 0" in result.output
    assert (repo / "marker.txt").exists()


# --- Approval answers ---------------------------------------------------------


def edit(old, new, path="README.md"):
    return use_tool("edit_file", path=path, old_string=old, new_string=new)


def test_always_asks_only_once(repo, use_client):
    use_client(
        FakeLLMClient([edit("# shopcart", "# one"), edit("# one", "# two"), DONE])
    )
    result = invoke_no_plan("go", "-C", repo, input="a\n")

    assert result.exit_code == 0, result.output
    assert result.output.count("Apply this change?") == 1
    assert "auto-approved (always)" in result.output
    assert "Approved 1 · rejected 0 · auto 1" in result.output
    assert (repo / "README.md").read_text().startswith("# two")


def test_feedback_reaches_the_model(repo, use_client):
    before = (repo / "README.md").read_text()
    client = FakeLLMClient([EDIT, DONE])
    use_client(client)
    result = invoke_no_plan("go", "-C", repo, input="f\nuse a shorter title\n")

    assert result.exit_code == 0, result.output
    assert tool_result(client).is_error
    assert 'said: "use a shorter title"' in tool_result(client).content
    assert "Approved 0 · rejected 1 · auto 0" in result.output
    assert (repo / "README.md").read_text() == before


def test_counts_are_not_shown_if_nothing_was_asked(repo, use_client):
    use_client(FakeLLMClient([LIST, DONE]))
    assert "Approved" not in invoke("go", "-C", repo).output


def test_no_terminal_exits_2_without_yes(repo, use_client, monkeypatch):
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)
    models = use_client(FakeLLMClient([EDIT, DONE]))
    result = invoke_no_plan("go", "-C", repo)
    assert result.exit_code == 2
    assert "No terminal to ask for approval" in result.output
    assert models == []

    result = invoke_no_plan("go", "-C", repo, "--yes")
    assert result.exit_code == 0, result.output
    assert "new[/red] title" in (repo / "README.md").read_text()


def test_stdin_is_interactive(monkeypatch):
    monkeypatch.undo()  # The fixture above replaces the function.
    closed = io.StringIO()
    closed.close()
    for stdin in (None, closed, io.StringIO()):
        monkeypatch.setattr(sys, "stdin", stdin)
        assert cli.stdin_is_interactive() is False
    terminal = io.StringIO()
    terminal.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", terminal)
    assert cli.stdin_is_interactive() is True


# --- Git ----------------------------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8"
    ).stdout


@pytest.fixture
def git_repo(repo):
    """The sample repo with everything committed."""
    git(repo, "init")
    for name, value in [
        ("user.name", "Test"),
        ("user.email", "test@example.com"),
        ("commit.gpgsign", "false"),
        ("core.autocrlf", "false"),
    ]:
        git(repo, "config", name, value)
    (repo / ".gitignore").write_text("__pycache__/\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "start")
    return repo


def undo_command(output):
    line = next(line for line in output.splitlines() if line.startswith("Undo: "))
    return line.removeprefix("Undo: ")


def test_without_git_warns_and_runs(repo, use_client):
    use_client(FakeLLMClient([EDIT, DONE]))
    result = invoke_no_plan("go", "-C", repo, "--yes")
    assert result.exit_code == 0, result.output
    assert "Not a git repository: changes cannot be undone with git." in result.output
    assert "Changes" not in result.output


@needs_git
@pytest.mark.parametrize("option", [(), ("--yes",)])
def test_dirty_repo_exits_2(git_repo, use_client, option):
    (git_repo / "README.md").write_text("mine")
    for number in range(12):
        (git_repo / f"new{number:02}.txt").write_text("mine")
    models = use_client(FakeLLMClient([DONE]))
    result = invoke("go", "-C", git_repo, *option)

    assert result.exit_code == 2
    assert "README.md" in result.output
    assert "new08.txt" in result.output
    assert "new09.txt" not in result.output
    assert "… and 3 more" in result.output
    assert "--allow-dirty" in result.output
    assert models == []


@needs_git
def test_allow_dirty_keeps_the_users_files_out_of_the_undo_command(
    git_repo, use_client
):
    (git_repo / "pyproject.toml").write_text("# mine\n")
    (git_repo / "mine.txt").write_text("mine")
    use_client(
        FakeLLMClient([EDIT, use_tool("create_file", path="a.py", content="1"), DONE])
    )
    result = invoke_no_plan("go", "-C", git_repo, "--allow-dirty", "--yes")

    assert result.exit_code == 0, result.output
    assert "uncommitted changes before this run" in result.output
    assert "changed  README.md" in result.output
    assert "new      a.py" in result.output
    assert "mine.txt" not in result.output
    assert "pyproject.toml" not in result.output


@needs_git
def test_changes_are_listed_and_the_undo_command_works(git_repo, use_client):
    # git would read the names in brackets as patterns that match i.py and j.py.
    for name in ("i.py", "[i].py", "a file.py", "-x.py"):
        (git_repo / name).write_text("old\n")
    git(git_repo, "add", ".")
    git(git_repo, "commit", "-m", "more")
    use_client(
        FakeLLMClient(
            [
                edit("old", "new", "[i].py"),
                edit("old", "new", "a file.py"),
                edit("old", "new", "-x.py"),
                use_tool("create_file", path="deep/er/[j].py", content="1"),
                DONE,
            ]
        )
    )
    result = invoke_no_plan("go", "-C", git_repo, "--yes")
    assert result.exit_code == 0, result.output
    assert "Changes" in result.output
    assert "changed  a file.py" in result.output
    assert "new      deep/er/[j].py" in result.output
    assert "Review: git -C" in result.output

    # Changes the user makes afterwards must survive the undo.
    (git_repo / "i.py").write_text("mine\n")
    (git_repo / "deep/er/j.py").write_text("mine\n")
    subprocess.run(undo_command(result.output), shell=True, check=True)
    assert git(git_repo, "status", "--short", "-uall").split("\n") == [
        " M i.py",
        "?? deep/er/j.py",
        "",
    ]


@needs_git
def test_commands_are_short_in_the_current_folder(git_repo, use_client, monkeypatch):
    monkeypatch.chdir(git_repo)
    use_client(
        FakeLLMClient([EDIT, use_tool("create_file", path="a.py", content="1"), DONE])
    )
    output = invoke_no_plan("go", "--yes").output
    assert "Review: git diff\n" in output
    assert "Undo: git restore README.md && git clean -f a.py\n" in output


@needs_git
def test_undo_includes_staged_changes(git_repo, use_client, monkeypatch):
    monkeypatch.chdir(git_repo)
    use_client(
        FakeLLMClient(
            [use_tool("run_shell", command="git mv README.md docs.md"), DONE]
        )
    )
    output = invoke_no_plan("go", "--yes").output
    assert "Review: git diff HEAD\n" in output
    subprocess.run(undo_command(output), shell=True, check=True)
    assert git(git_repo, "status", "--short") == ""


@needs_git
def test_long_lists_are_cut(git_repo, use_client):
    calls = [
        use_tool("create_file", path=f"new{n:02}.txt", content="1") for n in range(12)
    ]
    use_client(FakeLLMClient([*calls, DONE]))
    output = invoke_no_plan("go", "-C", git_repo, "--yes").output
    assert "… and 2 more" in output
    assert "new09.txt …\n" in output
    assert "new      new10.txt" not in output


@needs_git
def test_no_changes(git_repo, use_client):
    use_client(FakeLLMClient([LIST, DONE]))
    result = invoke("go", "-C", git_repo)
    assert result.exit_code == 0, result.output
    assert "No files were changed." in result.output
    assert "Undo" not in result.output


@needs_git
def test_commits_made_during_the_run_are_reported(git_repo, use_client):
    use_client(
        FakeLLMClient(
            [EDIT, use_tool("run_shell", command="git commit -am agent"), DONE]
        )
    )
    output = invoke_no_plan("go", "-C", git_repo, "--yes").output
    assert "Commits were made during this run" in output
    assert "No files were changed." not in output


@needs_git
@pytest.mark.parametrize(
    "last, exit_code", [(LIST, 1), (LLMError("503: overloaded"), 2)]
)
def test_changes_are_shown_after_a_failed_run(git_repo, use_client, last, exit_code):
    use_client(FakeLLMClient([EDIT, last]))
    result = invoke_no_plan(
        "go", "-C", git_repo, "--yes", "--max-steps", 2, "--no-wrap-up"
    )
    assert result.exit_code == exit_code
    assert "changed  README.md" in result.output


@needs_git
@pytest.mark.parametrize(
    "error, shown", [(RuntimeError("bug"), True), (KeyboardInterrupt(), False)]
)
def test_changes_after_a_crash_but_not_after_ctrl_c(git_repo, use_client, error, shown):
    class Client:
        replies = iter([EDIT])

        def complete(self, request):
            for reply in self.replies:
                return reply
            raise error

    use_client(Client())
    result = invoke_no_plan("go", "-C", git_repo, "--yes")
    assert ("changed  README.md" in result.output) == shown
    assert result.exit_code == (1 if shown else 130)


@needs_git
def test_dirty_check_comes_before_the_api_key(git_repo):
    (git_repo / "README.md").write_text("mine")
    result = invoke("go", "-C", git_repo)
    assert result.exit_code == 2
    assert "README.md" in result.output
    assert "GEMINI_API_KEY" not in result.output


# --- Planning -----------------------------------------------------------------

PLAN = use_tool(
    "update_plan", steps=[{"text": "Rename it", "status": "in_progress"}], note="Why"
)


def tool_names(client):
    return {tool.name for tool in client.requests[0].tools}


def test_plan_is_required_by_default(repo, use_client):
    client = FakeLLMClient([EDIT, PLAN, EDIT, DONE])
    use_client(client)
    result = invoke("go", "-C", repo, input="y\n")

    assert result.exit_code == 0, result.output
    assert "update_plan" in tool_names(client)
    assert "call update_plan" in client.requests[0].system
    assert "Make a short plan with update_plan" in tool_result(client).content
    # The refused edit never reached the user.
    assert result.output.count("Apply this change?") == 1
    assert "▸ Rename it" in result.output
    assert "re-planned" not in result.output
    assert "new[/red] title" in (repo / "README.md").read_text()


def test_no_plan_option(repo, use_client):
    client = FakeLLMClient([EDIT, DONE])
    use_client(client)
    result = invoke("go", "-C", repo, "--yes", "--no-plan")
    assert result.exit_code == 0, result.output
    assert tool_names(client) == {
        *("read_file", "list_files", "search", "edit_file", "create_file"),
        *("run_tests", "run_shell"),
    }
    assert "update_plan" not in client.requests[0].system
    assert "new[/red] title" in (repo / "README.md").read_text()


def test_system_prompt_describes_the_run(repo, use_client):
    client = FakeLLMClient([DONE])
    use_client(client)
    invoke("go", "-C", repo, "--test-cmd", "make check", "--max-steps", 7)
    system = client.requests[0].system
    assert "run_tests runs: make check" in system
    assert "at most 7 model calls" in system
    assert "The user approves every" in system

    client = FakeLLMClient([DONE])
    use_client(client)
    invoke("go", "-C", repo, "--yes")
    assert "run_tests runs: pytest (default)" in client.requests[0].system
    assert "The user approves every" not in client.requests[0].system


def test_replans_are_shown(repo, use_client):
    other = use_tool("update_plan", steps=[{"text": "Delete it", "status": "pending"}])
    use_client(FakeLLMClient([PLAN, other, PLAN, PLAN, DONE]))
    assert "\nre-planned 2×\n" in invoke("go", "-C", repo).output


def test_path_filter_works_with_and_without_a_plan(repo, use_client):
    run = use_tool("run_tests", path_filter="tests/test_pagination.py")
    for options in ([], ["--no-plan"]):
        client = FakeLLMClient([run, DONE])
        use_client(client)
        invoke("go", "-C", repo, *options)
        assert tool_result(client).content.startswith("Tests: 3 passed, 1 failed")


def test_failing_tests_after_an_edit_need_a_new_plan(repo, use_client):
    client = FakeLLMClient([PLAN, EDIT, use_tool("run_tests"), SHELL, DONE])
    use_client(client)
    result = invoke("go", "-C", repo, "--yes")
    assert result.exit_code == 1, result.output
    tests, shell = (client.requests[n].messages[-1].results[0] for n in (3, 4))
    assert "Your changes did not make the tests pass." in tests.content
    assert shell.content.startswith("Your last changes left tests failing")
    assert not (repo / "marker.txt").exists()


# --- Stop rules ---------------------------------------------------------------

PAGINATION = "shopcart/pagination.py"
RUN_TESTS = use_tool("run_tests")
# Fixes for the four bugs planted in fixtures/sample_repo.
FIXES = [
    edit(
        "return total_items // per_page",
        "return -(-total_items // per_page)",
        PAGINATION,
    ),
    edit(
        "        self._lines[product.sku] = (product, quantity)\n",
        "        _, existing = self._lines.get(product.sku, (product, 0))\n"
        "        self._lines[product.sku] = (product, existing + quantity)\n",
        "shopcart/cart.py",
    ),
    edit(
        "            self._stock[sku] -= quantity\n",
        "        for sku, quantity in items.items():\n"
        "            self._stock[sku] -= quantity\n",
        "shopcart/inventory.py",
    ),
    edit('.replace(",", ".")', '.replace(",", "")', "shopcart/money.py"),
]
# Edits to page_count that still round down, so the same tests fail.
WRONG_FIXES = [
    edit(
        "return total_items // per_page",
        "return int(total_items / per_page)",
        PAGINATION,
    ),
    edit("int(total_items / per_page)", "round(total_items / per_page)", PAGINATION),
    edit(
        "return round(total_items / per_page)",
        "return total_items // per_page",
        PAGINATION,
    ),
]


def test_run_that_makes_the_tests_pass_exits_0(repo, use_client):
    client = FakeLLMClient([RUN_TESTS, PLAN, *FIXES, RUN_TESTS, DONE])
    use_client(client)
    result = invoke("fix the tests", "-C", repo, "--yes")

    assert result.exit_code == 0, result.output
    last_tests = client.requests[-1].messages[-1].results[0].content
    assert last_tests.startswith("Tests: 19 passed, 0 failed")
    assert "All tests pass. Stop now" in last_tests
    assert " Done " in result.output
    assert "Tests   19 passed" in result.output


def test_run_that_goes_on_after_the_tests_pass_is_stopped_and_exits_0(
    repo, use_client
):
    use_client(FakeLLMClient([PLAN, *FIXES, RUN_TESTS, LIST, SUMMARY]))
    result = invoke("fix the tests", "-C", repo, "--yes")

    assert result.exit_code == 0, result.output
    assert " Done " in result.output
    assert "All tests pass." in result.output
    assert "─ Summary ─" in result.output


def test_stuck_run_exits_1(repo, use_client):
    use_client(
        FakeLLMClient(
            [
                *(PLAN, WRONG_FIXES[0], RUN_TESTS),
                *(PLAN, WRONG_FIXES[1], RUN_TESTS),
                *(PLAN, WRONG_FIXES[2], RUN_TESTS),
                SUMMARY,
            ]
        )
    )
    result = invoke("fix the tests", "-C", repo, "--yes")

    assert result.exit_code == 1, result.output
    assert " Stopped " in result.output
    assert "The same tests failed the same way 3 times in a row" in result.output
    assert "Tests   4 failed" in result.output
    assert "page_count rounds down" in result.output
    assert "re-planned 2×" in result.output


def test_repeat_limit_option_also_works_without_a_plan(repo, use_client):
    script = [WRONG_FIXES[0], RUN_TESTS, WRONG_FIXES[1], RUN_TESTS, SUMMARY]
    use_client(FakeLLMClient(script))
    result = invoke("fix it", "-C", repo, "--yes", "--no-plan", "--repeat-limit", 2)
    assert result.exit_code == 1, result.output
    assert "the same way 2 times in a row" in result.output


# --- Repository map -----------------------------------------------------------


def header_row(output, label):
    return next(line for line in output.splitlines() if f" {label} " in line)


def test_the_system_prompt_has_a_map_of_the_repo(repo, use_client):
    client = FakeLLMClient([DONE])
    use_client(client)
    result = invoke("go", "-C", repo)

    assert result.exit_code == 0, result.output
    system = client.requests[0].system
    assert "\n## Repository map\n" in system
    assert "\nRepository map: 13 files\n" in system
    assert "\n    def page_count(total_items, per_page) -> int\n" in system
    row = header_row(result.output, "Repo map")
    assert re.search(r"Repo map +13 files · ~\d+ tokens ", row)
    assert "level" not in row


def test_verbose_shows_the_level_of_the_map(repo, use_client):
    use_client(FakeLLMClient([DONE]))
    output = invoke("go", "-C", repo, "-v").output
    assert re.search(r"13 files · ~\d+ tokens · level 1 ", header_row(output, "Repo map"))


@pytest.mark.parametrize("option", [["--no-repo-map"], ["--repo-map-tokens", 0]])
def test_the_map_can_be_turned_off(repo, use_client, option):
    client = FakeLLMClient([DONE])
    use_client(client)
    result = invoke("go", "-C", repo, *option)

    assert result.exit_code == 0, result.output
    assert "repository map" not in client.requests[0].system.lower()
    assert re.search(r"Repo map +off ", header_row(result.output, "Repo map"))


def test_the_map_is_made_for_the_task_within_its_budget(repo, use_client, monkeypatch):
    calls = []
    build = cli.build_repo_map

    def spy(workspace, **options):
        calls.append(options)
        return build(workspace, **options)

    monkeypatch.setattr(cli, "build_repo_map", spy)
    client = FakeLLMClient([DONE])
    use_client(client)
    invoke("fix the page count", "-C", repo, "--repo-map-tokens", 100)

    assert calls == [{"task": "fix the page count", "budget_tokens": 100}]
    system = client.requests[0].system
    repo_map = system.partition("```text\n")[2].partition("\n```")[0]
    assert repo_map.startswith("Repository map: 13 files, symbols for ")
    assert "\n    def page_count\n" in repo_map
    assert estimate_tokens(repo_map) <= 100


def test_a_broken_map_does_not_stop_the_run(repo, use_client, monkeypatch):
    def broken(workspace, start_dir):
        raise RuntimeError("disk\non fire")

    monkeypatch.setattr(repomap, "iter_files", broken)
    client = FakeLLMClient([LIST, DONE])
    use_client(client)
    result = invoke("go", "-C", repo)

    assert result.exit_code == 0, result.output
    assert "Repo map skipped: RuntimeError: disk on fire\n" in result.output
    assert re.search(r"Repo map +off ", header_row(result.output, "Repo map"))
    assert "repository map" not in client.requests[0].system.lower()
    # list_files does not use the map, so it still works.
    assert "shopcart/cart.py" in tool_result(client).content


# --- Context trimming ---------------------------------------------------------


def long_history(steps=8, chars=4_000):
    """A history of about steps * chars / 4 tokens."""
    messages = [UserMessage(content="go")]
    for n in range(1, steps + 1):
        tool_call = ToolCall(id=f"r{n}", name="read_file", input={"path": f"f{n}.py"})
        lines = (f"f{n} line {i:04d} " + "x" * 30 for i in range(chars // 47))
        content = "\n".join(lines)
        messages += [
            AssistantMessage(tool_calls=(tool_call,)),
            ToolResultsMessage(results=(ToolResult(call_id=f"r{n}", content=content),)),
        ]
    return tuple(messages)


def agent_options(monkeypatch, use_client, *args):
    calls = []

    def run_agent(client, task, **options):
        calls.append(options)
        return AgentResult("completed", (), 0, Usage())

    monkeypatch.setattr(cli, "run_agent", run_agent)
    use_client(FakeLLMClient([]))
    result = invoke("go", *args)
    assert result.exit_code == 0, result.output
    [options] = calls
    return options


def test_trimming_options_are_passed_to_the_agent(repo, use_client, monkeypatch):
    history = long_history()
    prepare = agent_options(monkeypatch, use_client, "-C", repo)["prepare_messages"]
    # About 8,000 tokens is under the default high mark of 60,000.
    assert prepare(history, "") is history

    options = ("--context-high", 5_000, "--context-low", 3_000)
    prepare = agent_options(monkeypatch, use_client, "-C", repo, *options)[
        "prepare_messages"
    ]
    sent = prepare(history, "")
    assert sent is not history
    expected = ContextTrimmer(high_tokens=5_000, low_tokens=3_000)(history, "")
    assert sent == expected


def test_no_trim_passes_the_history_unchanged(repo, use_client, monkeypatch):
    history = long_history(steps=40)
    options = ("-C", repo, "--no-trim", "--context-high", 5_000, "--context-low", 3_000)
    prepare = agent_options(monkeypatch, use_client, *options)["prepare_messages"]
    assert prepare(history, "") is history
    assert prepare((*history, UserMessage(content="STOP.")), "")[-1].content == "STOP."


def test_the_prompt_mentions_trimming_only_when_it_is_on(repo, use_client):
    for options, mentioned in [((), True), (("--no-trim",), False)]:
        client = FakeLLMClient([DONE])
        use_client(client)
        invoke("go", "-C", repo, *options)
        assert ("Old tool outputs may be shortened" in client.requests[0].system) is (
            mentioned
        )


@pytest.mark.parametrize(
    "args",
    [
        ("--context-low", "60000"),
        ("--context-high", "20000"),
        ("--context-high", "5000", "--context-low", "5000"),
        ("--context-low", "70000", "--no-trim"),
    ],
)
def test_context_low_must_be_less_than_context_high(repo, use_client, args):
    models = use_client(FakeLLMClient([DONE]))
    result = invoke("go", "-C", repo, *args)
    assert result.exit_code == 2
    assert "Invalid value for '--context-low'" in result.output
    assert "must be less than --context-high" in result.output
    assert models == []


def test_trims_are_reported(repo, use_client):
    lines = [f"line {n:03d}: " + "some text " * 7 for n in range(100)]
    (repo / "big.txt").write_text("\n".join(lines) + "\n")
    read_big = use_tool("read_file", path="big.txt")
    options = ("-C", repo, "--context-high", 5_000, "--context-low", 3_000)

    client = FakeLLMClient([read_big] * 6 + [DONE])
    use_client(client)
    result = invoke("read it", *options, "--verbose")
    assert result.exit_code == 0, result.output
    # Each read is about 2,300 tokens, and the last three steps are kept, so
    # one old read is trimmed in each of the last batches.
    batch = r"Context trimmed: 1 old output, ~[\d,]+ tokens saved\n"
    batches = re.findall(batch, result.output)
    assert len(batches) >= 2
    assert " Done " in result.output
    panel_row = rf"Context +trimmed {len(batches)} outputs \(~\dk tokens saved\)"
    assert re.search(panel_row, result.output)
    sent = client.requests[-1].messages[2].results[0].content
    assert "[Trimmed to save space: 98 more lines" in sent

    use_client(FakeLLMClient([read_big] * 6 + [DONE]))
    result = invoke("read it", *options)
    assert "Context trimmed" not in result.output
    assert re.search(rf"Context +trimmed {len(batches)} outputs", result.output)

    # Nothing is said when nothing was trimmed.
    use_client(FakeLLMClient([read_big, DONE]))
    result = invoke("read it", *options, "--verbose")
    assert result.exit_code == 0, result.output
    assert "Context" not in result.output


# --- Transcripts --------------------------------------------------------------


def transcripts(repo):
    return sorted((repo / ".agent" / "runs").glob("*.jsonl"))


def test_help_mentions_the_commands_for_saved_runs():
    output = invoke("--help").output
    assert "--no-transcript" in output
    assert "devloop runs " in output
    assert "devloop replay [RUN] " in output
    assert "devloop eval " in output


def test_dispatch_sends_runs_replay_and_eval_to_the_tools_app():
    assert cli.dispatch(["runs"]) is cli.tools_app
    assert cli.dispatch(["replay", "2", "--speed", "1"]) is cli.tools_app
    assert cli.dispatch(["eval", "run", "--yes"]) is cli.tools_app
    for argv in (
        *([], ["fix it"], ["runs it"], ["--help"], ["-C", "repo", "runs"]),
        *(["eval the code"], ["evaluate"], ["--yes", "eval"]),
    ):
        assert cli.dispatch(argv) is cli.app


def test_main_uses_dispatch(repo, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["devloop", "runs", "-C", str(repo)])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 0
    assert "No runs yet in " in capsys.readouterr().out


def test_a_run_saves_the_events_it_shows(repo, use_client, monkeypatch):
    shown = []

    class Renderer(cli.EventRenderer):
        def __call__(self, event):
            shown.append(event)
            super().__call__(event)

    monkeypatch.setattr(cli, "EventRenderer", Renderer)
    use_client(FakeLLMClient([LIST, DONE]))
    result = invoke("what is here?", "-C", repo)

    assert result.exit_code == 0, result.output
    [path] = transcripts(repo)
    saved = load_transcript(path)
    assert [event.model_dump() for _, event in saved.events] == [
        event.model_dump() for event in shown
    ]
    assert [event.type for event in shown] == [
        *("run_started", "step_started", "model_replied", "tool_started"),
        *("tool_finished", "step_started", "model_replied", "run_finished"),
    ]
    assert saved.finished
    root = repo.resolve()
    assert result.output.splitlines()[-1] == (
        f"Transcript: {root / '.agent' / 'runs' / path.name}  "
        f"(replay: devloop replay -C {cli._quote(str(root))})"
    )


def test_the_transcript_line_in_the_repo_and_the_verbose_header(
    repo, use_client, monkeypatch
):
    monkeypatch.chdir(repo)
    use_client(FakeLLMClient([DONE]))
    result = invoke("go", "-v")

    [path] = transcripts(repo)
    shown = f".agent/runs/{path.name}"
    assert result.output.endswith(f"\nTranscript: {shown}  (replay: devloop replay)\n")
    row = header_row(result.output, "Transcript")
    assert re.search(rf"Transcript +{re.escape(shown)} ", row)
    use_client(FakeLLMClient([DONE]))
    assert " Transcript " not in invoke("go").output


def test_no_transcript_option(repo, use_client):
    use_client(FakeLLMClient([LIST, DONE]))
    result = invoke("go", "-C", repo, "--no-transcript")
    assert result.exit_code == 0, result.output
    assert not (repo / ".agent").exists()
    assert "Transcript" not in result.output


@needs_git
def test_saved_runs_do_not_make_the_repo_dirty(git_repo, use_client):
    for _ in range(2):
        use_client(FakeLLMClient([LIST, DONE]))
        result = invoke("go", "-C", git_repo)
        assert result.exit_code == 0, result.output
        assert "No files were changed." in result.output
    assert len(transcripts(git_repo)) == 2
    assert git(git_repo, "status", "--porcelain", "--untracked-files=all") == ""


@pytest.mark.parametrize("failure", ["folder", "write"])
def test_a_transcript_that_cannot_be_saved_does_not_stop_the_run(
    repo, use_client, monkeypatch, failure
):
    if failure == "folder":
        (repo / ".agent").write_text("a file where the folder should be")
    else:
        write = transcript.TranscriptWriter._write
        lines = []

        def fill_the_disk(self, line):
            lines.append(line)
            if len(lines) > 3:
                raise OSError(28, "No space left on device")
            write(self, line)

        monkeypatch.setattr(transcript.TranscriptWriter, "_write", fill_the_disk)
    use_client(FakeLLMClient([LIST, DONE]))
    result = invoke("what is here?", "-C", repo)

    assert result.exit_code == 0, result.output
    assert result.output.count("Could not save the transcript: ") == 1
    assert "shopcart/cart.py" in result.output
    assert " Done " in result.output
    assert "Transcript:" not in result.output


def test_ctrl_c_leaves_a_transcript_that_replays_as_unfinished(repo, use_client):
    class InterruptedClient:
        def complete(self, request):
            raise KeyboardInterrupt

    use_client(InterruptedClient())
    result = invoke("go", "-C", repo)
    assert result.exit_code == 130
    [path] = transcripts(repo)
    saved = load_transcript(path)
    assert [event.type for _, event in saved.events] == ["run_started", "step_started"]
    assert not saved.finished
    assert result.output.splitlines()[-1].startswith("Transcript: ")

    replay = invoke("replay", "-C", repo)
    assert replay.exit_code == 0, replay.output
    assert "─ Step 1 ─" in replay.output
    assert replay.output.endswith(
        "\nThis run did not finish (it was interrupted or crashed).\n"
    )


def test_runs_lists_the_saved_runs(repo, use_client, monkeypatch):
    # Wide enough for the whole 50 characters of a task.
    monkeypatch.setenv("COLUMNS", "140")
    result = invoke("runs", "-C", repo)
    assert result.exit_code == 0
    assert result.output == f"No runs yet in {repo.resolve() / '.agent' / 'runs'}.\n"

    long_task = "a task that goes on " + "and on " * 10
    for task, script in [
        ("first task", [LIST, DONE]),
        ("second task", [LLMError("503")]),
        (long_task, [LIST, LIST, SUMMARY]),
    ]:
        use_client(FakeLLMClient(script))
        invoke(task, "-C", repo, "--max-steps", 2)
    result = invoke("runs", "-C", repo)

    assert result.exit_code == 0, result.output
    started = r"\d{4}-\d\d-\d\d \d\d:\d\d"
    shortened = re.escape(long_task[:49] + "…")
    for row in [
        rf"1 +{started} +step_limit +2 +0 +{shortened}",
        rf"2 +{started} +llm_error +1 +0 +second task",
        rf"3 +{started} +completed +2 +0 +first task",
    ]:
        assert re.search(rf"\n +{row} *\n", result.output), result.output
    # Only the task gets shorter in a narrower terminal.
    monkeypatch.setenv("COLUMNS", "80")
    narrow = invoke("runs", "-C", repo).output
    assert re.search(r"# +Started +Status +Steps +Tokens +Task", narrow)
    cut_row = rf"\n +1 +{started} +step_limit +2 +0 +a task that [^\n]+…"
    assert re.search(cut_row, narrow)
    limited = invoke("runs", "-C", repo, "--limit", 2).output
    assert "first task" not in limited
    assert "… and 1 older run. Show more with --limit." in limited


def test_replay_shows_what_the_run_showed(repo, use_client):
    use_client(FakeLLMClient([LIST, use_tool("run_tests"), DONE]))
    live = invoke("check the tests", "-C", repo)
    assert live.exit_code == 1, live.output
    [path] = transcripts(repo)
    shown = [
        line
        for line in live.output.splitlines()
        if not line.startswith(("Not a git repository", "Transcript: "))
    ]
    for key in [
        " check the tests ",
        "→ list_files()",
        "→ run_tests()",
        "The agent finished, but the last test run failed.",
        "Tests   4 failed",
    ]:
        assert any(key in line for line in shown), key

    for ref in [[], ["1"], [path.name[:24]], [path]]:
        replay = invoke("replay", *ref, "-C", repo)
        assert replay.exit_code == 0, replay.output
        banner, *replayed = replay.output.splitlines()
        assert banner.startswith(f"Replay of {path.name} · recorded ")
        assert banner.endswith(" · gemini-3.8-flash")
        assert replayed == shown

    verbose = invoke("replay", "-v", "-C", repo).output
    assert "tests/test_pagination.py" in verbose
    assert "more lines)" not in verbose
    row = header_row(verbose, "Repo map")
    assert re.search(r"13 files · ~\d+ tokens · level 1 ", row)


def test_replay_shows_the_settings_of_the_run(repo, use_client):
    use_client(FakeLLMClient([DONE]))
    options = ("--yes", "--test-cmd", "make check", "--no-repo-map", "--max-steps", 7)
    live = invoke("go", "-C", repo, "--model", "other-model", *options).output
    replay = invoke("replay", "-C", repo).output
    for label in ("Task", "Repo", "Model", "Mode", "Tests", "Max steps", "Repo map"):
        assert header_row(replay, label) == header_row(live, label)
    assert "auto-approve" in header_row(replay, "Mode")
    assert "make check" in header_row(replay, "Tests")
    assert re.search(r"Repo map +off ", header_row(replay, "Repo map"))


def test_replay_calls_no_model_runs_no_tools_and_changes_no_files(
    repo, use_client, monkeypatch
):
    use_client(FakeLLMClient([EDIT, SHELL, DONE]))
    assert invoke_no_plan("rename it", "-C", repo, "--yes").exit_code == 0
    # Were the command run again, it would make this file again.
    (repo / "marker.txt").unlink()

    def snapshot():
        return {
            path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in repo.rglob("*")
            if path.is_file()
        }

    before = snapshot()

    def forbidden(*args, **kwargs):
        raise AssertionError("a replay must not do this")

    for name in ("make_client", "run_agent", "make_edit_tools", "make_shell_tools"):
        monkeypatch.setattr(cli, name, forbidden)
    result = invoke("replay", "-C", repo)

    assert result.exit_code == 0, result.output
    assert "→ edit_file(" in result.output
    assert "→ run_shell(" in result.output
    assert snapshot() == before


def test_replay_errors_exit_2(repo, use_client, tmp_path):
    result = invoke("replay", "-C", repo)
    assert result.exit_code == 2
    assert "No runs yet in " in result.output

    use_client(FakeLLMClient([DONE]))
    invoke("go", "-C", repo)
    result = invoke("replay", "nothing-like-it", "-C", repo)
    assert result.exit_code == 2
    assert "matches 'nothing-like-it'" in result.output

    notes = tmp_path / "notes.txt"
    notes.write_text("hello\n")
    result = invoke("replay", notes, "-C", repo)
    assert result.exit_code == 2
    assert "notes.txt is not a devloop transcript." in result.output
    assert "Traceback" not in result.output


def save_run(repo, timed_events):
    """Save a transcript whose events happened at the given seconds."""
    times = iter([0.0, *(t for t, _ in timed_events)])
    writer = TranscriptWriter(repo, meta={"task": "go"}, clock=lambda: next(times))
    for _, event in timed_events:
        writer(event)
    writer.close()


@pytest.mark.parametrize(
    "speed, pauses", [(0, []), (1, [1, 2, 5]), (4, [0.25, 0.5, 4])]
)
def test_replay_speed(repo, monkeypatch, speed, pauses):
    save_run(
        repo,
        [
            (0.0, RunStarted(task="go")),
            (1.0, StepStarted(step=1)),
            (3.0, ModelReplied(step=1, response=DONE)),
            # 16 seconds later, but a replay never waits more than 5.
            (19.0, RunFinished(status="completed", steps=1, usage=Usage())),
        ],
    )
    sleeps = []
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)
    result = invoke("replay", "-C", repo, "--speed", speed)

    assert result.exit_code == 0, result.output
    assert sleeps == pytest.approx(pauses)
    assert sum(sleeps) == pytest.approx(sum(pauses))
    assert "All finished here." in result.output


def test_ctrl_c_stops_a_replay(repo, use_client, monkeypatch):
    use_client(FakeLLMClient([LIST, DONE]))
    invoke("go", "-C", repo)

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", interrupt)
    result = invoke("replay", "-C", repo, "--speed", 1)
    assert result.exit_code == 130
    assert "Interrupted" in result.output
    assert "Traceback" not in result.output


def test_replay_reports_lines_it_could_not_read(repo, use_client):
    use_client(FakeLLMClient([DONE]))
    invoke("go", "-C", repo)
    [path] = transcripts(repo)
    with path.open("a", encoding="utf-8") as file:
        file.write('garbage\n{"t": 1, "event": {"type": "from_the_future"}}\n')

    result = invoke("replay", "-C", repo)
    assert result.exit_code == 0, result.output
    assert " Done " in result.output
    assert "did not finish" not in result.output
    assert result.output.endswith("\nSkipped 2 lines that could not be read.\n")


def test_replay_shows_the_trimming_of_the_run(repo, use_client):
    lines = [f"line {n:03d}: " + "some text " * 7 for n in range(100)]
    (repo / "big.txt").write_text("\n".join(lines) + "\n")
    read_big = use_tool("read_file", path="big.txt")
    use_client(FakeLLMClient([read_big] * 6 + [DONE]))
    options = ("--context-high", 5_000, "--context-low", 3_000)
    live = invoke("read it", "-C", repo, *options)

    assert live.exit_code == 0, live.output
    assert re.search(r"Context +trimmed \d+ outputs \(~\dk tokens saved\)", live.output)
    [path] = transcripts(repo)
    saved = load_transcript(path).meta["options"]
    assert (saved["trim"], saved["context_high"], saved["context_low"]) == (
        True,
        5_000,
        3_000,
    )
    shown = [
        line
        for line in live.output.splitlines()
        if not line.startswith(("Not a git repository", "Transcript: "))
    ]
    assert invoke("replay", "-C", repo).output.splitlines()[1:] == shown

    use_client(FakeLLMClient([DONE]))
    invoke("go", "-C", repo, "--no-trim")
    newest = transcript.list_runs(repo.resolve())[0].path
    assert load_transcript(newest).meta["options"]["trim"] is False


# --- Evals --------------------------------------------------------------------

SOLUTIONS = PROJECT / "evals" / "solutions"


def command_line(args):
    """The --agent-cmd for these arguments."""
    if sys.platform == "win32":
        return subprocess.list2cmdline(args)
    return shlex.join(args)


def eval_run(results, *args, input=None):
    """Run devloop eval run, saving the results in the results folder."""
    return invoke("eval", "run", "--results-dir", results, *args, input=input)


def saved_run(results):
    [path] = results.glob("*.json")
    return path, load_run(path)


def quick_run_task(calls, outcomes=()):
    """A run_task that only records its calls, or raises the next outcome."""
    outcomes = list(outcomes)

    def run_task(task, *, repeat, variant, agent_cmd, timeout_s, keep_passed, out_dir):
        calls.append((task.id, variant.name, repeat))
        outcome = outcomes.pop(0) if outcomes else None
        if outcome is not None:
            raise outcome
        return TaskResult(
            task_id=task.id,
            kind=task.kind,
            difficulty=task.difficulty,
            variant=variant.name,
            repeat=repeat,
            passed=True,
            status="completed",
            steps=2,
            input_tokens=100,
            output_tokens=10,
            duration_s=1.5,
        )

    return run_task


def test_eval_list():
    result = invoke("eval", "list")
    assert result.exit_code == 0, result.output
    for task_id in (
        "ask-price-parsing",
        "feature-medium",
        "fix-all",
        "scope-discipline",
    ):
        assert task_id in result.output
    assert "Make all the tests pass" in result.output


EVAL_COMMANDS = [
    ("list",),
    ("check-tasks",),
    ("run", "--yes"),
    ("compare", "a.json", "b.json"),
    ("analyze", "results.json"),
]


@pytest.mark.parametrize("missing", ["EVALS_DIR", "FIXTURES_DIR"])
@pytest.mark.parametrize("command", EVAL_COMMANDS)
def test_eval_commands_need_a_source_checkout(monkeypatch, tmp_path, missing, command):
    monkeypatch.setattr(evals, missing, tmp_path / "missing")
    result = invoke("eval", *command)
    assert result.exit_code == 2
    message = " ".join(result.output.split())
    assert message == evals.NEEDS_CHECKOUT


def run_installed_copy(tmp_path, *args, project_dir=None):
    """Run python -m devloop from a copy of the package, outside any checkout."""
    site = tmp_path / "site"
    if not site.exists():
        shutil.copytree(
            PROJECT / "devloop",
            site / "devloop",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    env = {k: v for k, v in os.environ.items() if k != "DEVLOOP_PROJECT_DIR"}
    env["PYTHONPATH"] = str(site)
    if project_dir is not None:
        env["DEVLOOP_PROJECT_DIR"] = str(project_dir)
    return subprocess.run(
        [sys.executable, "-m", "devloop", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        encoding="utf-8",
    )


def test_an_installed_devloop_without_a_checkout_explains_where_evals_run(tmp_path):
    result = run_installed_copy(tmp_path, "eval", "list")
    assert result.returncode == 2
    assert " ".join(result.stderr.split()) == evals.NEEDS_CHECKOUT
    # Everything else still works.
    version = run_installed_copy(tmp_path, "--version")
    assert version.stdout.strip() == f"devloop {devloop.__version__}"


def test_devloop_project_dir_names_the_checkout(tmp_path):
    result = run_installed_copy(tmp_path, "eval", "list", project_dir=PROJECT)
    assert result.returncode == 0, result.stderr
    assert "feature-medium" in result.stdout
    empty = run_installed_copy(tmp_path, "eval", "list", project_dir=tmp_path)
    assert empty.returncode == 2
    assert "source checkout" in empty.stderr


def test_eval_without_a_command_shows_its_commands():
    result = invoke("eval")
    for command in ("run", "check-tasks", "compare", "list"):
        assert command in result.output


@needs_git
def test_eval_check_tasks_for_one_task():
    result = invoke("eval", "check-tasks", "--tasks", "fix-pagination")
    assert result.exit_code == 0, result.output
    assert "✓ fails: must_pass" in result.output
    assert "✓ passes" in result.output
    assert "The task fails untouched and passes with its reference" in result.output


def test_eval_check_tasks_exits_1_for_a_task_that_misbehaves(monkeypatch):
    def check_task(task, work_dir, *, baseline):
        untouched = Grade(True, {"must_pass": True}, [])
        reference = Grade(False, {"must_pass": False}, ["must_pass: it failed"])
        return TaskCheck(task, untouched, reference)

    monkeypatch.setattr(cli, "fixture_baseline", lambda fixture, folder: None)
    monkeypatch.setattr(cli, "check_task", check_task)
    result = invoke("eval", "check-tasks", "--tasks", "fix-pagination")
    assert result.exit_code == 1
    assert "✗ passes" in result.output
    assert "✗ fails: must_pass" in result.output
    assert "1 task does not behave:" in result.output
    assert (
        "fix-pagination: an untouched copy with an empty answer passes" in result.output
    )
    assert "fix-pagination: reference: must_pass: it failed" in result.output


def test_eval_unknown_task_exits_2(tmp_path):
    for args in (
        ("check-tasks", "--tasks", "fix-pagination,nope"),
        ("run", "--tasks", "nope", "--yes", "--results-dir", tmp_path),
    ):
        result = invoke("eval", *args)
        assert result.exit_code == 2
        assert (
            "There is no task nope. The tasks are: ask-price-parsing," in result.output
        )


@needs_git
def test_eval_run_with_a_fake_agent_writes_the_results(fake_agent, tmp_path):
    results = tmp_path / "results"
    command = fake_agent("--patch", SOLUTIONS / "fix-pagination.patch")
    agent = command_line(command)
    result = eval_run(
        results,
        "--agent-cmd",
        agent,
        "--tasks",
        "fix-pagination",
        "--yes",
        "--label",
        "smoke",
    )
    assert result.exit_code == 0, result.output
    assert "Eval plan: 1 task × 1 variant × 1 repeat = 1 run" in result.output
    assert (
        "✓ [1/1] fix-pagination · default · 1 · 3 steps · 1,200 tokens · "
        in result.output
    )
    path, run = saved_run(results)
    assert path.name.endswith("_smoke.json") and ":" not in path.name
    assert (
        path.with_suffix(".md").read_text("utf-8").startswith("# devloop eval: smoke\n")
    )
    assert f"Results: {path}" in result.output
    assert f"Summary: {path.with_suffix('.md')}" in result.output
    assert (run.label, run.repeats, run.model, run.agent_cmd) == (
        "smoke",
        1,
        "",
        command,
    )
    assert [variant.name for variant in run.variants] == ["default"]
    [only] = run.results
    assert (only.task_id, only.passed, only.steps, only.total_tokens) == (
        "fix-pagination",
        True,
        3,
        1200,
    )
    assert (
        only.transcript
        == path.with_suffix("") / "fix-pagination_default_1" / "transcript.jsonl"
    )
    assert only.transcript.is_file()


@needs_git
def test_eval_run_stops_at_the_token_cap(fake_agent, tmp_path):
    results = tmp_path / "results"
    agent = command_line(fake_agent("--tokens", 700, 300))
    result = eval_run(
        results,
        *("--agent-cmd", agent, "--tasks", "fix-pagination", "--repeats", 3),
        *("--max-total-tokens", 1500, "--yes"),
    )
    assert result.exit_code == 0, result.output
    _, run = saved_run(results)
    assert [result.status for result in run.results] == [
        "completed",
        "completed",
        "skipped",
    ]
    assert (
        run.stopped == "the runs used 2,000 tokens, more than --max-total-tokens 1,500"
    )
    assert run.results[2].details == [f"skipped: {run.stopped}"]
    assert "Stopped early: the runs used 2,000 tokens" in result.output
    assert "1 run was skipped." in result.output
    # The runs failed, which is a result, not an error.
    assert "✗ [1/3] fix-pagination · default · 1" in result.output
    assert "must_pass: tests/test_pagination.py::" in result.output


def test_eval_runs_go_in_order_of_task_variant_and_repeat(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "run_task", quick_run_task(calls))
    result = eval_run(
        tmp_path,
        *("--agent-cmd", "agent {repo}", "--tasks", "fix-pagination,ask-price-parsing"),
        *(
            "--variant",
            "plain=",
            "--variant",
            "no-plan=--no-plan",
            "--repeats",
            2,
            "--yes",
        ),
    )
    assert result.exit_code == 0, result.output
    assert "2 tasks × 2 variants × 2 repeats = 8 runs" in result.output
    assert calls == [
        (task, variant, repeat)
        for task in ("fix-pagination", "ask-price-parsing")
        for variant in ("plain", "no-plan")
        for repeat in (1, 2)
    ]
    path, run = saved_run(tmp_path)
    assert run.label == "plain-no-plan" and path.name.endswith("_plain-no-plan.json")
    assert [variant.flags for variant in run.variants] == [[], ["--no-plan"]]
    assert "Variant plain" in result.output and "Variant no-plan" in result.output
    # A table for each variant, of 4 runs each.
    assert path.with_suffix(".md").read_text("utf-8").count("**4/4 (100%)**") == 2


def test_eval_run_needs_an_api_key_without_agent_cmd(tmp_path):
    result = eval_run(tmp_path / "results", "--tasks", "fix-pagination", "--yes")
    assert result.exit_code == 2
    assert "Eval plan: 1 task × 1 variant × 1 repeat = 1 run" in result.output
    assert "GEMINI_API_KEY is not set" in result.output
    assert not (tmp_path / "results").exists()


def test_eval_run_asks_before_it_starts(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "run_task", quick_run_task(calls))
    args = ("--agent-cmd", "agent", "--tasks", "fix-pagination", "--repeats", 2)
    refused = eval_run(tmp_path / "no", *args, input="n\n")
    assert refused.exit_code == 1
    assert "Start 2 agent runs? [y/N]" in refused.output
    assert (calls, (tmp_path / "no").exists()) == ([], False)
    accepted = eval_run(tmp_path / "yes", *args, input="y\n")
    assert accepted.exit_code == 0, accepted.output
    assert len(calls) == 2
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)
    no_terminal = eval_run(tmp_path / "none", *args)
    assert no_terminal.exit_code == 2
    assert "No terminal to ask whether to start. Pass --yes." in no_terminal.output


@pytest.mark.parametrize(
    "specs, error",
    [
        (
            ["x=--no-plann"],
            "Invalid --variant 'x=--no-plann': No such option: --no-plann",
        ),
        (["x=--max-steps 0"], "Invalid value for '--max-steps'"),
        (["x=--help"], "with --help or --version, devloop exits at once"),
        (["no plan=--no-plan"], "the name must start with a letter or digit"),
        (["=--no-plan"], "it needs a name before the '='"),
        (["x=--test-cmd 'pytest"], "No closing quotation"),
        (["x=", "x=--no-plan"], "Each --variant needs a name of its own."),
    ],
)
def test_eval_run_rejects_invalid_variants(tmp_path, specs, error):
    variants = [arg for spec in specs for arg in ("--variant", spec)]
    result = eval_run(tmp_path, "--tasks", "fix-pagination", "--yes", *variants)
    assert result.exit_code == 2
    assert error in result.output
    assert "Eval plan" not in result.output


def test_ctrl_c_stops_the_evals_and_saves_what_ran(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        cli, "run_task", quick_run_task(calls, [None, KeyboardInterrupt()])
    )
    args = (
        "--agent-cmd",
        "agent",
        "--tasks",
        "fix-pagination",
        "--repeats",
        3,
        "--yes",
    )
    result = eval_run(tmp_path, *args)
    assert result.exit_code == 130
    assert "Interrupted" in result.output
    assert "Stopped early: interrupted. 2 runs were skipped." in result.output
    _, run = saved_run(tmp_path)
    assert [result.status for result in run.results] == [
        "completed",
        "skipped",
        "skipped",
    ]
    assert (run.stopped, len(calls)) == ("interrupted", 2)


def test_a_setup_error_stops_the_evals_with_exit_2(monkeypatch, tmp_path):
    calls = []
    error = SetupError("Could not run git, which the evals need")
    monkeypatch.setattr(cli, "run_task", quick_run_task(calls, [error]))
    args = (
        "--agent-cmd",
        "agent",
        "--tasks",
        "fix-pagination",
        "--repeats",
        2,
        "--yes",
    )
    result = eval_run(tmp_path, *args)
    assert result.exit_code == 2
    assert (
        "The evals cannot run: Could not run git, which the evals need" in result.output
    )
    _, run = saved_run(tmp_path)
    assert [result.status for result in run.results] == ["skipped", "skipped"]


def test_eval_run_cannot_save_its_results(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "run_task", quick_run_task(calls))
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    result = eval_run(
        blocker / "results",
        "--agent-cmd",
        "agent",
        "--tasks",
        "fix-pagination",
        "--yes",
    )
    assert result.exit_code == 2
    assert "Could not save the results in " in result.output
    assert calls == []


def test_eval_compare(tmp_path):
    def saved(name, passed, steps):
        result = TaskResult(
            task_id="fix-pagination",
            kind="fix",
            difficulty="easy",
            variant="default",
            repeat=1,
            passed=passed,
            status="completed",
            steps=steps,
            input_tokens=1000,
        )
        run = EvalRun(
            started_at=datetime(2026, 12, 22, 9, 30).astimezone(),
            label=name,
            devloop_version="0.1.0",
            git_commit="abc1234",
            model="gemini-test",
            variants=[Variant(name="default")],
            repeats=1,
            results=[result],
        )
        path = tmp_path / f"{name}.json"
        path.write_text(run.model_dump_json(), encoding="utf-8")
        return path

    before, after = saved("before", False, 9), saved("after", True, 6)
    result = invoke("eval", "compare", before, after)
    assert result.exit_code == 0, result.output
    assert "A: before, started 2026-12-22 09:30, commit abc1234" in result.output
    row = next(line for line in result.output.splitlines() if "fix-pagination" in line)
    assert row.split() == [
        *("fix-pagination", "0/1", "(0%)", "→", "1/1", "(100%)", "(+100", "pp)"),
        *("9", "→", "6", "(-3)", "1,000", "→", "1,000", "(0)"),
    ]
    markdown = invoke("eval", "compare", before, after, "--markdown")
    assert markdown.exit_code == 0
    assert markdown.output == compare(load_run(before), load_run(after))
    missing = invoke("eval", "compare", before, tmp_path / "missing.json")
    assert missing.exit_code == 2
    assert "Could not read" in missing.output


# --- The nudge and the files named in the summary -----------------------------

READ_README = use_tool("read_file", path="README.md")
CLAIMS_CHANGES = LLMResponse(
    message=AssistantMessage(
        content="**Problem:** x\n\n**Changes:**\n- src/app.py: fixed it"
    ),
    stop_reason="end_turn",
)


def last_summary(repo):
    [path] = transcripts(repo)
    events = [event for _, event in load_transcript(path).events]
    [finished] = [event for event in events if isinstance(event, RunFinished)]
    return finished.summary


@pytest.mark.parametrize("flags", [(), ("--no-nudge",)])
def test_the_nudge_comes_after_six_calls_and_no_nudge_turns_it_off(
    repo, use_client, flags
):
    client = FakeLLMClient([PLAN, *[READ_README] * 6, DONE])
    use_client(client)
    result = invoke("go", "-C", repo, *flags)
    assert result.exit_code == 0, result.output
    results = [r.messages[-1].results[0].content for r in client.requests[2:]]
    nudged = [NUDGE in content for content in results]
    assert nudged == [False] * 5 + [not flags]
    [path] = transcripts(repo)
    assert load_transcript(path).meta["options"]["nudge"] is not flags


def test_a_run_without_a_plan_gets_no_nudge(repo, use_client):
    client = FakeLLMClient([*[READ_README] * 8, DONE])
    use_client(client)
    invoke("go", "-C", repo, "--no-plan")
    results = [r.messages[-1].results[0].content for r in client.requests[1:]]
    assert not any(NUDGE in content for content in results)


def test_no_nudge_is_a_valid_eval_variant():
    assert cli._devloop_flags_problem(["--no-nudge"]) is None


def test_a_stopped_run_without_changes_says_so_whatever_the_model_claims(
    git_repo, use_client
):
    client = FakeLLMClient([LIST, CLAIMS_CHANGES])
    use_client(client)
    result = invoke("go", "-C", git_repo, "--max-steps", 1)
    assert result.exit_code == 1, result.output
    assert client.requests[-1].messages[-1].content.endswith(
        "Files actually changed in this run: none. Only report these as changes."
    )
    assert last_summary(git_repo).startswith(
        "**Problem:** x\n\n**Changes:** No files were changed.\n- src/app.py"
    )


def test_the_summary_is_told_the_files_git_sees_changed(git_repo, use_client):
    create = use_tool("create_file", path="notes.txt", content="hi\n")
    edit = use_tool(
        "edit_file", path="./README.md", old_string="# shopcart", new_string="# Shop"
    )
    use_client(client := FakeLLMClient([PLAN, create, edit, CLAIMS_CHANGES]))
    result = invoke("go", "-C", git_repo, "--max-steps", 3, "--yes")
    assert result.exit_code == 1, result.output
    assert client.requests[-1].messages[-1].content.endswith(
        "Files actually changed in this run: README.md, notes.txt. Only report "
        "these as changes."
    )
    assert "No files were changed" not in last_summary(git_repo)


def test_a_file_changed_before_the_run_is_named_if_the_run_edits_it(
    git_repo, use_client
):
    readme = git_repo / "README.md"
    readme.write_text(readme.read_text() + "More.\n")
    edit = use_tool(
        "edit_file", path="README.md", old_string="# shopcart", new_string="# Shop"
    )
    use_client(client := FakeLLMClient([PLAN, edit, SUMMARY]))
    invoke("go", "-C", git_repo, "--max-steps", 2, "--yes", "--allow-dirty")
    assert "changed in this run: README.md." in client.requests[-1].messages[-1].content


def test_without_git_the_summary_is_told_the_files_edits_changed(repo, use_client):
    create = use_tool("create_file", path="notes.txt", content="hi\n")
    use_client(client := FakeLLMClient([PLAN, create, CLAIMS_CHANGES]))
    invoke("go", "-C", repo, "--max-steps", 2, "--yes")
    assert "changed in this run: notes.txt." in client.requests[-1].messages[-1].content
    use_client(client := FakeLLMClient([LIST, CLAIMS_CHANGES]))
    invoke("go", "-C", repo, "--max-steps", 1, "--no-transcript")
    assert "changed in this run: none." in client.requests[-1].messages[-1].content
