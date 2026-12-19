import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from devloop import read_tools
from devloop.agent import ToolError, run_agent
from devloop.contracts import (
    AssistantMessage,
    LLMResponse,
    ToolCall,
    ToolResultsMessage,
)
from devloop.fakes import FakeLLMClient
from devloop.read_tools import make_read_tools
from devloop.workspace import PathError, Workspace

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"

FILES = {
    ".gitignore": "*.log\nbuild/\n",
    "README.md": "# Demo\n",
    "src/app.py": "import util\n\n\ndef main():\n    return util.helper()\n",
    "src/util.py": "def helper():\n    return 'help'\n",
    "src/pkg/__init__.py": "",
    "tests/test_app.py": (
        "from app import main\n\n\ndef test_main():\n    assert main() == 'help'\n"
    ),
    # Ignored or generated, so listing or searching the repo must not show
    # these, though each one mentions helper.
    "debug.log": "helper log\n",
    "build/out.py": "helper = 1\n",
    "node_modules/lib/index.js": "function helper() {}\n",
    ".venv/lib/site.py": "helper = 1\n",
    "src/__pycache__/app.cpython-312.pyc": "helper = 1\n",
}

LISTING = (
    ".gitignore\n"
    "README.md\n"
    "logo.png\n"
    "src/app.py\n"
    "src/pkg/__init__.py\n"
    "src/util.py\n"
    "tests/test_app.py"
)

HELPER_MATCHES = "src/app.py:5: return util.helper()\nsrc/util.py:1: def helper():"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def repo(tmp_path):
    """A repo without git, next to a folder the tools must not reach."""
    root = tmp_path / "repo"
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\0helper")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("helper = secret\n")
    return root


def runner(workspace):
    """Return a function that runs a tool by name, validating its input first."""
    tools = {tool.name: tool for tool in make_read_tools(workspace)}

    def call(name, **tool_input):
        tool = tools[name]
        return tool.run(tool.input_model.model_validate(tool_input))

    return call


@pytest.fixture
def call(repo):
    return runner(Workspace(repo))


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def git_repo(tmp_path):
    """A git repo with tracked, untracked, ignored and deleted files."""
    root = tmp_path / "repo"
    for name, text in {
        ".gitignore": "*.log\n",
        "src/.gitignore": "generated.py\n",
        "README.md": "# Demo\n",
        "src/app.py": "def main():\n    pass\n",
        "src/generated.py": "def generated():\n    pass\n",
        "old.py": "",
        "keep.log": "",
        "debug.log": "",
        "notes.txt": "",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git(root, "init", "-q")
    # Keep the user's global excludes file out of the test.
    git(root, "config", "core.excludesFile", str(tmp_path / "no-excludes"))
    git(
        root, "add", ".gitignore", "src/.gitignore", "README.md", "src/app.py", "old.py"
    )
    git(root, "add", "--force", "keep.log")
    (root / "old.py").unlink()
    return root


# --- Specs --------------------------------------------------------------------


def test_every_tool_and_input_is_described(repo):
    tools = make_read_tools(Workspace(repo))
    assert [tool.name for tool in tools] == ["read_file", "list_files", "search"]
    for tool in tools:
        schema = tool.spec.input_schema
        assert tool.description
        # A docstring on the input model would show up here.
        assert "description" not in schema
        assert schema["additionalProperties"] is False
        for name, field in schema["properties"].items():
            assert field.get("description"), f"{tool.name}.{name} has no description"


@pytest.mark.parametrize("name", ["read_file", "list_files", "search"])
@pytest.mark.parametrize(
    "path", ["../x", "../outside/secret.txt", ".git/config", "/etc/passwd"]
)
def test_bad_paths_are_rejected_by_the_workspace(call, name, path):
    extra = {"pattern": "helper"} if name == "search" else {}
    with pytest.raises(PathError):
        call(name, path=path, **extra)


class SpyWorkspace(Workspace):
    def __init__(self, root):
        super().__init__(root)
        self.resolved = []

    def resolve(self, path):
        self.resolved.append(path)
        return super().resolve(path)


@pytest.mark.parametrize(
    "name, tool_input",
    [
        ("read_file", {"path": "src/util.py"}),
        ("list_files", {"path": "src"}),
        ("search", {"pattern": "helper", "path": "src"}),
    ],
)
def test_every_path_goes_through_the_workspace(repo, name, tool_input):
    workspace = SpyWorkspace(repo)
    runner(workspace)(name, **tool_input)
    assert workspace.resolved[0] == tool_input["path"]
    if name != "read_file":
        # Each listed file is checked too, in case it links out of the repo.
        listed = {"src/app.py", "src/pkg/__init__.py", "src/util.py"}
        assert listed <= set(workspace.resolved)


@needs_git
def test_the_tools_change_nothing_on_disk(git_repo):
    def snapshot():
        return {
            path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in git_repo.rglob("*")
            if path.is_file()
        }

    before = snapshot()
    call = runner(Workspace(git_repo))
    call("list_files")
    call("list_files", path="src", pattern="*.py")
    call("read_file", path="src/app.py")
    call("search", pattern="def")
    assert snapshot() == before


def test_tools_report_problems_to_the_model_in_the_agent_loop(repo):
    calls = (
        ToolCall(id="1", name="list_files", input={"path": "tests"}),
        ToolCall(
            id="2", name="read_file", input={"path": "src/util.py", "end_line": 1}
        ),
        # Some providers send whole numbers as floats.
        ToolCall(
            id="3", name="read_file", input={"path": "src/util.py", "start_line": 2.0}
        ),
        ToolCall(id="4", name="search", input={"pattern": "def main"}),
        ToolCall(id="5", name="read_file", input={"path": "../outside/secret.txt"}),
        ToolCall(id="6", name="read_file", input={"path": "logo.png"}),
        ToolCall(id="7", name="read_file", input={"path": "src", "start_line": 0}),
        ToolCall(id="8", name="list_files", input={"max_results": 5000}),
        ToolCall(id="9", name="search", input={"pattern": "x", "recursive": True}),
    )
    client = FakeLLMClient(
        [
            LLMResponse(
                message=AssistantMessage(tool_calls=calls), stop_reason="tool_use"
            ),
            LLMResponse(
                message=AssistantMessage(content="done"), stop_reason="end_turn"
            ),
        ]
    )
    result = run_agent(client, "look around", tools=make_read_tools(Workspace(repo)))

    assert result.status == "completed"
    results = client.requests[1].messages[-1].results
    assert [(r.content, r.is_error) for r in results] == [
        ("tests/test_app.py", False),
        (
            (
                "    1| def helper():\n"
                "[lines 1-1 of 2. Call again with start_line=2 to continue]"
            ),
            False,
        ),
        ("    2|     return 'help'\n[end of file, 2 lines]", False),
        ("src/app.py:4: def main():", False),
        (
            (
                "Path '../outside/secret.txt' leaves the repository. "
                "Use a path relative to the repo root, like 'src/app.py'."
            ),
            True,
        ),
        ("'logo.png' is a binary file, cannot show. Pick a text file instead.", True),
        (
            (
                "Invalid input for read_file: "
                "start_line: Input should be greater than or equal to 1"
            ),
            True,
        ),
        (
            (
                "Invalid input for list_files: "
                "max_results: Input should be less than or equal to 2000"
            ),
            True,
        ),
        ("Invalid input for search: recursive: Extra inputs are not permitted", True),
    ]


def test_end_to_end_on_a_copy_of_the_sample_repo(tmp_path):
    root = tmp_path / "sample_repo"
    shutil.copytree(SAMPLE_REPO, root)

    def tool_use(call_id, name, tool_input):
        call = ToolCall(id=call_id, name=name, input=tool_input)
        return LLMResponse(
            message=AssistantMessage(tool_calls=(call,)), stop_reason="tool_use"
        )

    client = FakeLLMClient(
        [
            tool_use("1", "list_files", {}),
            tool_use("2", "read_file", {"path": "shopcart/money.py"}),
            tool_use("3", "search", {"pattern": r"def \w+_price", "path": "shopcart"}),
            LLMResponse(
                message=AssistantMessage(content="done"), stop_reason="end_turn"
            ),
        ]
    )
    result = run_agent(
        client, "Find the price helpers.", tools=make_read_tools(Workspace(root))
    )

    assert result.status == "completed"
    results = [
        tool_result
        for message in result.messages
        if isinstance(message, ToolResultsMessage)
        for tool_result in message.results
    ]
    assert [r.call_id for r in results] == ["1", "2", "3"]
    assert not any(r.is_error for r in results)
    assert "shopcart/money.py" in results[0].content.split("\n")
    assert results[1].content.startswith('    1| """Money helpers.')
    assert "\n    4| def parse_price(text: str) -> int:\n" in results[1].content
    assert results[2].content == (
        "shopcart/money.py:4: def parse_price(text: str) -> int:\n"
        "shopcart/money.py:13: def format_price(cents: int) -> str:"
    )


# --- Access errors ------------------------------------------------------------


class LockedWorkspace(Workspace):
    """Checking a path under 'locked' fails, as for a folder the agent may not enter."""

    def resolve(self, path):
        if path.replace("\\", "/").startswith("locked"):
            raise PermissionError(13, "Permission denied")
        return super().resolve(path)


@pytest.mark.parametrize(
    "name, tool_input, shown",
    [
        ("read_file", {"path": "locked/a.py"}, "locked/a.py"),
        ("list_files", {"path": "locked"}, "locked"),
        ("search", {"pattern": "helper", "path": "locked"}, "locked"),
    ],
)
def test_paths_the_agent_may_not_access_are_reported(repo, name, tool_input, shown):
    with pytest.raises(ToolError) as excinfo:
        runner(LockedWorkspace(repo))(name, **tool_input)
    assert str(excinfo.value) == (
        f"Could not access '{shown}': Permission denied. Use another path."
    )


def test_folders_the_agent_may_not_access_are_left_out(repo):
    (repo / "locked").mkdir()
    (repo / "locked" / "a.py").write_text("helper\n")
    call = runner(LockedWorkspace(repo))
    assert call("list_files") == LISTING
    assert call("search", pattern="helper") == HELPER_MATCHES


@pytest.fixture
def unreadable(repo, monkeypatch):
    """Add locked.txt to the repo, and make it fail to open."""
    (repo / "locked.txt").write_text("helper\n")
    real_open = Path.open

    def fake_open(self, *args, **kwargs):
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)


def test_files_that_cannot_be_read_are_reported_or_skipped(call, unreadable):
    message = "Could not read 'locked.txt': Permission denied. Try another file."
    for name, extra in [("read_file", {}), ("search", {"pattern": "helper"})]:
        with pytest.raises(ToolError) as excinfo:
            call(name, path="locked.txt", **extra)
        assert str(excinfo.value) == message
    assert call("search", pattern="helper") == HELPER_MATCHES
    assert "locked.txt" in call("list_files").split("\n")


# --- File listing -------------------------------------------------------------


@needs_git
def test_git_lists_tracked_and_unignored_files_and_follows_every_gitignore(
    git_repo,
):
    call = runner(Workspace(git_repo))
    assert call("list_files") == (
        ".gitignore\nREADME.md\nkeep.log\nnotes.txt\nsrc/.gitignore\nsrc/app.py"
    )
    assert call("search", pattern="^def ") == "src/app.py:1: def main():"


@needs_git
def test_without_git_only_the_root_gitignore_applies(git_repo, monkeypatch):
    monkeypatch.setattr(read_tools.shutil, "which", lambda name: None)
    call = runner(Workspace(git_repo))
    assert call("list_files") == (
        ".gitignore\nREADME.md\nnotes.txt\nsrc/.gitignore\nsrc/app.py\nsrc/generated.py"
    )
    assert call("search", pattern="^def ") == (
        "src/app.py:1: def main():\nsrc/generated.py:1: def generated():"
    )


def test_git_runs_without_a_shell_in_the_repo_root(repo, monkeypatch):
    (repo / ".git").mkdir()
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        output = b"src/app.py\0README.md\0deleted.py\0"
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr=b"")

    monkeypatch.setattr(read_tools.shutil, "which", lambda name: "git")
    monkeypatch.setattr(read_tools.subprocess, "run", fake_run)

    assert runner(Workspace(repo))("list_files") == "README.md\nsrc/app.py"
    [(args, kwargs)] = calls
    assert args[0] == "git"
    assert args[-5:] == ["ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    assert kwargs["cwd"] == Workspace(repo).root
    assert kwargs["timeout"] == 10
    assert not kwargs.get("shell")


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(128, "git"),
        subprocess.TimeoutExpired("git", 10),
        FileNotFoundError("git"),
    ],
    ids=["git fails", "git times out", "git is gone"],
)
def test_listing_falls_back_to_walking_when_git_fails(repo, monkeypatch, error):
    (repo / ".git").mkdir()

    def failing_run(args, **kwargs):
        raise error

    monkeypatch.setattr(read_tools.shutil, "which", lambda name: "git")
    monkeypatch.setattr(read_tools.subprocess, "run", failing_run)
    assert runner(Workspace(repo))("list_files") == LISTING


@pytest.mark.parametrize("use_git", [False, True], ids=["walk", "git"])
def test_the_agent_folder_is_never_listed(repo, use_git):
    (repo / ".agent" / "runs").mkdir(parents=True)
    (repo / ".agent" / ".gitignore").write_text("*\n")
    (repo / ".agent" / "runs" / "run.jsonl").write_text('{"helper": 1}\n')
    if use_git:
        if shutil.which("git") is None:
            pytest.skip("needs git")
        git(repo, "init", "-q")
        # Even files that git tracks are left out.
        git(repo, "add", "--force", ".agent")
    workspace = SpyWorkspace(repo)
    call = runner(workspace)

    listing = call("list_files").split("\n")
    assert "src/app.py" in listing
    assert not [name for name in listing if name.startswith(".agent")]
    assert ".agent" not in call("search", pattern="helper")
    if not use_git:
        # The walk does not even look inside.
        assert not [path for path in workspace.resolved if path.startswith(".agent")]


def test_git_venv_and_pycache_folders_are_never_listed(call, repo):
    # The fixture has files in .venv and __pycache__. This .git is not a real
    # repo, so git fails and the folders are walked.
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("helper = git\n")
    assert call("list_files") == LISTING
    assert call("search", pattern="helper") == HELPER_MATCHES


# --- list_files ---------------------------------------------------------------


def test_list_files_lists_every_file_relative_to_the_repo_root(call):
    assert call("list_files") == LISTING
    assert call("list_files", path="src") == (
        "src/app.py\nsrc/pkg/__init__.py\nsrc/util.py"
    )
    assert call("list_files", path=".\\src//pkg/") == "src/pkg/__init__.py"


def test_list_files_filters_with_a_pattern(call):
    assert call("list_files", pattern="*.py") == (
        "src/app.py\nsrc/pkg/__init__.py\nsrc/util.py\ntests/test_app.py"
    )
    assert call("list_files", pattern="tests/*") == "tests/test_app.py"
    assert call("list_files", pattern="*test_*.py") == "tests/test_app.py"
    # Matching is case-sensitive on every platform.
    assert call("list_files", pattern="*.PY") == "No files under '.' match '*.PY'."
    assert call("list_files", path="src", pattern="*.md") == (
        "No files under 'src' match '*.md'."
    )


def test_list_files_stops_at_max_results(call):
    assert call("list_files", max_results=2) == (
        ".gitignore\nREADME.md\n... 5 more files not shown. "
        "Narrow it with path or pattern."
    )
    assert call("list_files", max_results=6).endswith(
        "\nsrc/util.py\n... 1 more file not shown. Narrow it with path or pattern."
    )


def test_list_files_says_when_there_are_no_files(call, repo):
    (repo / "empty" / "sub").mkdir(parents=True)
    assert call("list_files", path="empty") == "There are no files under 'empty'."
    assert call("list_files", path="build") == "There are no files under 'build'."


@pytest.mark.parametrize(
    "path, message",
    [
        (
            "src/app.py",
            "'src/app.py' is a file, not a directory. Use read_file to read it.",
        ),
        (
            "src/lib",
            "'src/lib' does not exist. Use list_files on 'src' to see what is there.",
        ),
        (
            "src/*.py",
            (
                "'src/*.py' does not exist. Wildcards do not work in path; to find "
                "files by name, use list_files with pattern."
            ),
        ),
    ],
)
def test_list_files_errors_say_what_to_do(call, path, message):
    with pytest.raises(ToolError) as excinfo:
        call("list_files", path=path)
    assert str(excinfo.value) == message


# --- read_file ----------------------------------------------------------------


def test_read_file_numbers_lines_and_ends_with_a_footer(call):
    assert call("read_file", path="src/util.py") == (
        "    1| def helper():\n    2|     return 'help'\n[end of file, 2 lines]"
    )


def test_read_file_shows_a_range(call, repo):
    (repo / "ten.txt").write_text("".join(f"line {n}\n" for n in range(1, 11)))
    assert call("read_file", path="ten.txt", start_line=3, end_line=4) == (
        "    3| line 3\n    4| line 4\n"
        "[lines 3-4 of 10. Call again with start_line=5 to continue]"
    )
    assert call("read_file", path="ten.txt", start_line=9, end_line=99) == (
        "    9| line 9\n   10| line 10\n[end of file, 10 lines]"
    )


def test_read_file_shows_at_most_400_lines(call, repo):
    (repo / "long.txt").write_text("x\n" * 1000)
    lines = call("read_file", path="long.txt").split("\n")
    assert len(lines) == 401
    assert lines[-2:] == [
        "  400| x",
        "[lines 1-400 of 1000. Call again with start_line=401 to continue]",
    ]


def test_read_file_stops_before_40000_characters(call, repo):
    # With its number and newline, each line takes 1,001 characters.
    (repo / "wide.txt").write_text(("y" * 993 + "\n") * 100)
    output = call("read_file", path="wide.txt")
    assert output.endswith(
        "\n[lines 1-39 of 100. Call again with start_line=40 to continue]"
    )


def test_read_file_cuts_lines_over_2000_characters(call, repo):
    (repo / "wide.txt").write_text("z" * 2500 + "\nok\n")
    assert call("read_file", path="wide.txt") == (
        "    1| " + "z" * 2000 + "…\n    2| ok\n[end of file, 2 lines]"
    )


def test_read_file_splits_lines_like_python_source(call, repo):
    # CRLF and a lone CR end lines; a form feed and a line separator do not.
    (repo / "odd.py").write_bytes(b"a = 1\r\nb = 2\rc = 3\n\x0cd\xe2\x80\xa8e\n")
    assert call("read_file", path="odd.py") == (
        "    1| a = 1\n    2| b = 2\n    3| c = 3\n    4| \x0cd e\n"
        "[end of file, 4 lines]"
    )


def test_read_file_replaces_bytes_that_are_not_utf8(call, repo):
    (repo / "latin1.txt").write_bytes(b"caf\xe9\n")
    assert call("read_file", path="latin1.txt") == (
        "    1| caf�\n[end of file, 1 line]"
    )


def test_read_file_reports_an_empty_file(call):
    assert call("read_file", path="src/pkg/__init__.py") == "[empty file]"


def test_read_file_refuses_files_over_2_mb(call, repo):
    (repo / "limit.txt").write_bytes(b"x" * read_tools.MAX_FILE_BYTES)
    assert call("read_file", path="limit.txt").startswith("    1| xxx")
    (repo / "big.txt").write_bytes(b"x" * (read_tools.MAX_FILE_BYTES + 1))
    with pytest.raises(ToolError) as excinfo:
        call("read_file", path="big.txt")
    assert str(excinfo.value) == (
        "'big.txt' is too large to show (2.0 MB, the limit is 2 MB). "
        "Read a smaller file instead."
    )


@pytest.mark.parametrize(
    "tool_input, message",
    [
        (
            {"path": "src/missing.py"},
            (
                "'src/missing.py' does not exist. "
                "Use list_files on 'src' to see what is there."
            ),
        ),
        (
            {"path": "lib/app.py"},
            "'lib/app.py' does not exist. Use list_files on '.' to see what is there.",
        ),
        (
            {"path": "src/*.py"},
            (
                "'src/*.py' does not exist. Wildcards do not work in path; to find "
                "files by name, use list_files with pattern."
            ),
        ),
        (
            {"path": "src"},
            "'src' is a directory. Use list_files to see the files in it.",
        ),
        (
            {"path": "logo.png"},
            "'logo.png' is a binary file, cannot show. Pick a text file instead.",
        ),
        (
            {"path": "src/util.py", "start_line": 3},
            (
                "start_line 3 is past the end of 'src/util.py', which has 2 lines. "
                "Use a start_line from 1 to 2."
            ),
        ),
        (
            {"path": "README.md", "start_line": 5},
            (
                "start_line 5 is past the end of 'README.md', which has 1 line. "
                "Use a start_line from 1 to 1."
            ),
        ),
        (
            {"path": "src/util.py", "start_line": 2, "end_line": 1},
            (
                "end_line 1 is before start_line 2. "
                "Use an end_line at or after start_line, or leave it out."
            ),
        ),
    ],
)
def test_read_file_errors_say_what_to_do(call, tool_input, message):
    with pytest.raises(ToolError) as excinfo:
        call("read_file", **tool_input)
    assert str(excinfo.value) == message


# --- search -------------------------------------------------------------------


def test_search_shows_trimmed_matches_with_their_location(call):
    assert call("search", pattern="main") == (
        "src/app.py:4: def main():\n"
        "tests/test_app.py:1: from app import main\n"
        "tests/test_app.py:4: def test_main():\n"
        "tests/test_app.py:5: assert main() == 'help'"
    )


def test_search_can_be_narrowed_by_path_and_glob(call):
    test_matches = (
        "tests/test_app.py:1: from app import main\n"
        "tests/test_app.py:4: def test_main():\n"
        "tests/test_app.py:5: assert main() == 'help'"
    )
    assert call("search", pattern="main", path="src") == "src/app.py:4: def main():"
    assert call("search", pattern="main", path="tests/test_app.py") == test_matches
    assert call("search", pattern="main", glob="tests/*") == test_matches
    assert call("search", pattern="main", glob="*.md") == (
        "No matches for 'main' in '.'."
    )


def test_search_can_ignore_case(call):
    assert call("search", pattern="DEMO") == "No matches for 'DEMO' in '.'."
    assert call("search", pattern="DEMO", ignore_case=True) == "README.md:1: # Demo"


def test_search_skips_ignored_generated_binary_and_large_files(call, repo):
    (repo / "big.txt").write_text("helper\n" + "x" * read_tools.MAX_FILE_BYTES)
    assert call("search", pattern="helper") == HELPER_MATCHES


def test_search_stops_at_max_results(call):
    assert call("search", pattern="def ", max_results=2) == (
        "src/app.py:4: def main():\n"
        "src/util.py:1: def helper():\n"
        "... 1 more match not shown. "
        "Narrow it with a more specific pattern, path or glob."
    )


def test_search_cuts_matching_lines_to_200_characters(call, repo):
    (repo / "wide.txt").write_text("    needle " + "x" * 300 + "\n")
    assert call("search", pattern="needle", path="wide.txt") == (
        "wide.txt:1: needle " + "x" * 193 + "…"
    )


@pytest.mark.parametrize("pattern", ["foo(", "[a-", "a{99999999999}"])
def test_invalid_patterns_report_the_regex_error(call, pattern):
    with pytest.raises(Exception) as expected:
        re.compile(pattern)
    with pytest.raises(ToolError) as excinfo:
        call("search", pattern=pattern)
    assert str(excinfo.value).startswith(
        f"Invalid regular expression: {expected.value}. Fix the pattern"
    )


@pytest.mark.parametrize(
    "path, message",
    [
        ("lib", "'lib' does not exist. Use list_files on '.' to see what is there."),
        (
            "logo.png",
            "'logo.png' is a binary file, cannot show. Pick a text file instead.",
        ),
        (
            "big.txt",
            (
                "'big.txt' is too large to show (2.0 MB, the limit is 2 MB). "
                "Read a smaller file instead."
            ),
        ),
    ],
)
def test_search_errors_say_what_to_do(call, repo, path, message):
    (repo / "big.txt").write_bytes(b"helper\n" * (read_tools.MAX_FILE_BYTES // 7 + 1))
    with pytest.raises(ToolError) as excinfo:
        call("search", pattern="helper", path=path)
    assert str(excinfo.value) == message


# --- Links --------------------------------------------------------------------


class RejectingWorkspace(Workspace):
    """Rejects secret.txt, as it would a link that leads out of the repo."""

    def resolve(self, path):
        if path == "secret.txt":
            raise PathError("Path 'secret.txt' leaves the repository.")
        return super().resolve(path)


def test_listed_files_that_the_workspace_rejects_are_left_out(repo):
    # Runs everywhere, unlike the symlink tests below.
    (repo / "secret.txt").write_text("helper = secret\n")
    call = runner(RejectingWorkspace(repo))
    assert call("list_files") == LISTING
    assert call("search", pattern="helper") == HELPER_MATCHES


def _symlink(link, target):
    link.symlink_to(target, target_is_directory=target.is_dir())


def _junction(link, target):
    # Windows junctions need no special rights, unlike symlinks.
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


@pytest.fixture
def symlinks(tmp_path):
    try:
        (tmp_path / "probe").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    return _symlink


@pytest.fixture(params=["symlink", "junction"])
def link_dir(request):
    if request.param == "symlink":
        return request.getfixturevalue("symlinks")
    if sys.platform != "win32":
        pytest.skip("junctions only exist on Windows")
    return _junction


def test_the_walk_does_not_enter_directory_links(call, repo, tmp_path, link_dir):
    link_dir(repo / "escape", tmp_path / "outside")
    link_dir(repo / "src" / "loop", repo / "src")

    assert call("list_files") == LISTING
    assert call("search", pattern="helper") == HELPER_MATCHES
    assert call("read_file", path="src/loop/util.py").startswith("    1| def helper():")


@pytest.mark.parametrize("use_git", [False, True], ids=["walk", "git"])
def test_file_links_out_of_the_repo_are_left_out(repo, tmp_path, symlinks, use_git):
    symlinks(repo / "secret.txt", tmp_path / "outside" / "secret.txt")
    symlinks(repo / "dangling.py", repo / "missing.py")
    symlinks(repo / "link.py", repo / "src" / "util.py")
    if use_git:
        if shutil.which("git") is None:
            pytest.skip("needs git")
        git(repo, "init", "-q")
        git(repo, "add", "--all")

    call = runner(Workspace(repo))
    listing = call("list_files").split("\n")
    assert "link.py" in listing
    assert "secret.txt" not in listing
    assert "dangling.py" not in listing
    assert "secret" not in call("search", pattern="helper")
