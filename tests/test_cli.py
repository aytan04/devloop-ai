import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import devloop
from devloop import cli
from devloop.contracts import AssistantMessage, LLMError, LLMResponse, ToolCall
from devloop.fakes import FakeLLMClient
from devloop.prompts import DEFAULT_SYSTEM_PROMPT

PROJECT = Path(__file__).parent.parent

DONE = LLMResponse(
    message=AssistantMessage(content="All finished here."), stop_reason="end_turn"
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


@pytest.fixture
def repo(tmp_path):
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
    return CliRunner().invoke(cli.app, [str(arg) for arg in args], input=input)


def test_help_lists_all_options():
    result = invoke("--help")
    assert result.exit_code == 0
    for option in (
        *("--repo", "-C", "--model", "--max-steps", "--yes", "-y"),
        *("--verbose", "-v", "--version", "DEVLOOP_MODEL", "--test-cmd"),
    ):
        assert option in result.output


def test_version():
    result = invoke("--version")
    assert result.exit_code == 0
    assert result.output.strip() == devloop.__version__


def test_python_dash_m_devloop():
    result = subprocess.run(
        [sys.executable, "-m", "devloop", "--version"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    assert (result.returncode, result.stdout.strip()) == (0, devloop.__version__)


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
    assert client.requests[0].system == DEFAULT_SYSTEM_PROMPT
    assert "shopcart/cart.py" in client.requests[1].messages[-1].results[0].content


def test_verbose_shows_full_tool_output(repo, use_client):
    use_client(FakeLLMClient([LIST, DONE]))
    assert "more lines)" in invoke("go", "-C", repo).output
    use_client(FakeLLMClient([LIST, DONE]))
    output = invoke("go", "-C", repo, "-v").output
    assert "more lines)" not in output
    assert "tests/test_pagination.py" in output


def test_step_limit_exits_1(repo, use_client):
    use_client(FakeLLMClient([LIST, LIST]))
    result = invoke("go", "-C", repo, "--max-steps", 2)
    assert result.exit_code == 1
    assert "raise --max-steps" in result.output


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
    result = invoke("go", "-C", repo)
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
    result = invoke("rename it", "-C", repo, input=answer)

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
    result = invoke("rename it", "-C", repo, "--yes")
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

    assert result.exit_code == 0, result.output
    assert "pytest (default)" in result.output
    report = tool_result(client).content
    assert report.startswith("Tests: 15 passed, 4 failed")
    # The summary is shown even though the report is longer than the preview.
    assert "Tests: 15 passed, 4 failed" in result.output


def test_test_cmd_option_is_used(repo, use_client):
    command = f"{PYTHON} -c \"import sys; print('custom suite ran'); sys.exit(1)\""
    client = FakeLLMClient([use_tool("run_tests"), DONE])
    use_client(client)
    result = invoke("check", "-C", repo, "--test-cmd", command)

    assert result.exit_code == 0, result.output
    assert "pytest (default)" not in result.output
    report = tool_result(client).content
    assert report.startswith("Tests: 0 passed, 1 failed")
    assert "FAILED test_command" in report
    assert "custom suite ran" in report


def test_invalid_config_exits_2(repo, use_client):
    models = use_client(FakeLLMClient([DONE]))
    with (repo / "pyproject.toml").open("a") as file:
        file.write('\n[tool.devloop]\ntest_timeout = "abc"\n')
    result = invoke("go", "-C", repo)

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
    result = invoke("make a marker", "-C", repo, input=answer)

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
    result = invoke("make a marker", "-C", repo, "--yes")

    assert result.exit_code == 0, result.output
    assert "Run this command?" not in result.output
    assert "Exit code: 0" in result.output
    assert (repo / "marker.txt").exists()
