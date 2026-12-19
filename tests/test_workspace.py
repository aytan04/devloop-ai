import sys
from pathlib import Path

import pytest

from devloop.agent import ToolError
from devloop.workspace import PathError, Workspace


@pytest.fixture
def repo(tmp_path):
    """A repo next to a folder that the agent must not reach."""
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "README.md").write_text("readme")
    (root / "src" / "app.py").write_text("app")
    (root / "src" / "pkg" / "mod.py").write_text("mod")
    (root / ".git" / "config").write_text("config")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    return root


@pytest.fixture
def workspace(repo):
    return Workspace(repo)


def make_symlink(link, target):
    """Create a symlink, or skip the test if this account may not."""
    try:
        link.symlink_to(target)
    except OSError:
        # Windows needs Developer Mode or admin rights for symlinks.
        pytest.skip("cannot create symlinks on this system")


# --- Root ---------------------------------------------------------------------


def test_root_is_stored_resolved(repo, tmp_path):
    link = tmp_path / "link-to-repo"
    make_symlink(link, repo)
    workspace = Workspace(link)
    assert workspace.root == repo.resolve()
    assert workspace.resolve("src/app.py") == repo.resolve() / "src" / "app.py"


@pytest.mark.parametrize("name", ["missing", "README.md"])
def test_unusable_root_is_a_programmer_error(repo, name):
    with pytest.raises(ValueError) as excinfo:
        Workspace(repo / name)
    assert not isinstance(excinfo.value, PathError)


# --- Allowed ------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, expected",
    [
        ("README.md", "README.md"),
        ("src/pkg/mod.py", "src/pkg/mod.py"),
        ("./src//app.py", "src/app.py"),
        ("src/", "src"),
        ("new/folder/file.py", "new/folder/file.py"),
        (".", "."),
        ("src\\pkg\\mod.py", "src/pkg/mod.py"),
        (".gitignore", ".gitignore"),
        (".github/workflows/ci.yml", ".github/workflows/ci.yml"),
        ("notes..txt", "notes..txt"),
        (".agentic/x", ".agentic/x"),
        ("src/.agent/x", "src/.agent/x"),
    ],
)
def test_allowed_paths_resolve_and_round_trip(workspace, path, expected):
    resolved = workspace.resolve(path)
    assert resolved == workspace.root / expected
    assert resolved.is_absolute()
    assert workspace.relative(resolved) == expected
    assert workspace.resolve(workspace.relative(resolved)) == resolved


def test_symlinks_inside_the_repo_are_followed(repo, workspace):
    make_symlink(repo / "file-link", repo / "src" / "app.py")
    make_symlink(repo / "folder-link", "src")
    assert workspace.resolve("file-link") == workspace.root / "src" / "app.py"
    assert (
        workspace.resolve("folder-link/pkg/mod.py")
        == workspace.root / "src" / "pkg" / "mod.py"
    )


# --- Blocked ------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, reason",
    [
        ("", "empty"),
        (" \t\n", "empty"),
        ("src/\0app.py", "NUL byte"),
        ("/etc/passwd", "not relative"),
        ("\\etc\\passwd", "not relative"),
        ("~/x", "not relative"),
        ("~root/x", "not relative"),
        ("C:\\x", "not relative"),
        ("c:/x", "not relative"),
        ("C:x", "not relative"),
        ("\\\\server\\share", "not relative"),
        ("..", "leaves the repository"),
        ("../x", "leaves the repository"),
        ("..\\x", "leaves the repository"),
        ("a/../../x", "leaves the repository"),
        ("../repo/README.md", "leaves the repository"),
        ("src/../x", "contains '..'"),
        (".git", "off limits"),
        (".git/config", "off limits"),
        (".GIT/HEAD", "off limits"),
        (".\\.git\\config", "off limits"),
        ("vendor/lib/.Git/config", "off limits"),
        (".agent", "inside .agent, devloop's own folder, which is off limits"),
        (".agent/runs/x.jsonl", "inside .agent"),
        (".AGENT/x", "inside .agent"),
        ("./.agent/", "inside .agent"),
        (".\\.Agent\\runs", "inside .agent"),
    ],
)
def test_blocked_paths(workspace, path, reason):
    with pytest.raises(PathError, match=reason) as excinfo:
        workspace.resolve(path)
    message = str(excinfo.value)
    assert "Use a path relative to the repo root, like 'src/app.py'." in message
    if path.strip() and "\0" not in path:
        assert f"'{path}'" in message


def test_unencodable_path_gives_an_encodable_message(workspace):
    with pytest.raises(PathError, match="not valid") as excinfo:
        workspace.resolve("bad\ud800name")
    assert "'bad?name'" in str(excinfo.value)


def test_message_matches_the_documented_example(workspace):
    with pytest.raises(PathError) as excinfo:
        workspace.resolve("../x")
    assert str(excinfo.value) == (
        "Path '../x' leaves the repository. "
        "Use a path relative to the repo root, like 'src/app.py'."
    )


def test_long_paths_are_shortened_in_messages(workspace):
    with pytest.raises(PathError) as excinfo:
        workspace.resolve("/" + "x" * 5000)
    assert len(str(excinfo.value)) < 400


def test_symlinks_leading_outside_are_blocked(repo, workspace, tmp_path):
    outside = tmp_path / "outside"
    make_symlink(repo / "file-link", outside / "secret.txt")
    make_symlink(repo / "link", outside)
    make_symlink(repo / "relative-link", "../outside")
    make_symlink(repo / "dangling", outside / "not-created-yet")
    make_symlink(repo / "chain-1", "chain-2")
    make_symlink(repo / "chain-2", "src/chain-3")
    make_symlink(repo / "src" / "chain-3", outside / "secret.txt")
    for path in [
        "file-link",
        "link",
        "link/secret.txt",
        "link/new.txt",
        "relative-link/secret.txt",
        "dangling",
        "chain-1",
    ]:
        with pytest.raises(PathError, match="symlink"):
            workspace.resolve(path)


def test_sibling_folder_with_the_same_prefix_is_outside(repo, workspace, tmp_path):
    (tmp_path / "repo-secrets").mkdir()
    make_symlink(repo / "link", tmp_path / "repo-secrets")
    with pytest.raises(PathError):
        workspace.resolve("link/x")


def test_git_is_blocked_through_symlinks(repo, workspace):
    make_symlink(repo / "internals", ".git")
    (repo / "sub").mkdir()
    make_symlink(repo / "sub" / ".git", repo / "src")
    for path in ["internals/config", "sub/.git/app.py"]:
        with pytest.raises(PathError, match="off limits"):
            workspace.resolve(path)


def link_dir(kind, link, target):
    """Create a directory symlink, or a junction, which Windows allows anyone."""
    if kind == "symlink":
        make_symlink(link, target)
    elif sys.platform != "win32":
        pytest.skip("junctions only exist on Windows")
    else:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_agent_folder_is_blocked_through_links(repo, workspace, kind):
    (repo / ".agent" / "runs").mkdir(parents=True)
    link_dir(kind, repo / "runs-link", repo / ".agent" / "runs")
    link_dir(kind, repo / "src" / "root-link", repo)
    for path in ["runs-link/x.jsonl", "src/root-link/.agent/runs"]:
        with pytest.raises(PathError, match="inside .agent"):
            workspace.resolve(path)


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_agent_folder_that_is_a_link_is_blocked(repo, workspace, kind):
    link_dir(kind, repo / ".agent", repo / "src")
    with pytest.raises(PathError, match="inside .agent"):
        workspace.resolve(".agent/app.py")
    # The folder it points to is still allowed.
    assert workspace.resolve("src/app.py") == workspace.root / "src" / "app.py"


def test_symlink_loops_are_blocked(repo, workspace):
    make_symlink(repo / "a", "b")
    make_symlink(repo / "b", "a")
    for path in ["a", "a/x.py"]:
        with pytest.raises(PathError):
            workspace.resolve(path)


def test_path_error_is_a_tool_error():
    assert issubclass(PathError, ToolError)


def test_relative_rejects_paths_outside_the_root(workspace):
    with pytest.raises(ValueError):
        workspace.relative(Path("/etc/passwd"))
