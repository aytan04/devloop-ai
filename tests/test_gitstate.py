import shutil
import subprocess
import sys

import pytest

from devloop import gitstate
from devloop.gitstate import git_status
from devloop.process import ProcessError, ProcessResult

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "sub" / "deep").mkdir(parents=True)
    git(root, "init")
    for name, value in [
        ("user.name", "Test"),
        ("user.email", "test@example.com"),
        ("commit.gpgsign", "false"),
        ("core.autocrlf", "false"),
    ]:
        git(root, "config", name, value)
    (root / ".gitignore").write_text("*.log\n")
    (root / "a.py").write_text("one\ntwo\nthree\n")
    (root / "sub" / "b.py").write_text("four\nfive\nsix\n")
    git(root, "add", ".")
    git(root, "commit", "-m", "start")
    return root


def test_clean_repo(repo):
    (repo / "x.log").write_text("ignored")
    status = git_status(repo)
    assert not status.dirty
    assert (status.changed, status.untracked, status.staged) == ((), (), ())
    assert len(status.head) >= 40


def test_changed_and_untracked_files(repo):
    (repo / "a.py").write_text("changed\n")
    (repo / "sub" / "b.py").unlink()
    (repo / "sub" / "deep" / "new.py").write_text("")
    (repo / "added.py").write_text("")
    git(repo, "add", "added.py")
    status = git_status(repo)
    assert status.dirty
    assert set(status.changed) == {"a.py", "sub/b.py", "added.py"}
    assert status.untracked == ("sub/deep/new.py",)
    assert status.staged == ("added.py",)


def test_untracked_files_alone_are_dirty(repo):
    (repo / "new.py").write_text("")
    assert git_status(repo).dirty


def test_rename_gives_both_paths(repo):
    git(repo, "mv", "a.py", "z.py")
    (repo / "sub" / "b.py").write_text("changed\n")
    status = git_status(repo)
    assert sorted(status.changed) == ["a.py", "sub/b.py", "z.py"]
    assert sorted(status.staged) == ["a.py", "z.py"]


def test_unusual_file_names(repo):
    names = ["a file.py", " leading.py", "ə ş.py", "-x.py", "[a].py"]
    if sys.platform != "win32":
        # macOS gives folders with a custom icon a file called "Icon\r".
        names += ["Icon\r", 'quo"te.py', "two\nlines.py", "R  x.py"]
    for name in names:
        (repo / name).write_text("", encoding="utf-8")
    assert sorted(git_status(repo).untracked) == sorted(names)


def test_subfolder_reports_only_its_own_files(repo):
    (repo / "a.py").write_text("changed\n")
    (repo / "outside.py").write_text("")
    assert not git_status(repo / "sub").dirty
    (repo / "sub" / "b.py").write_text("changed\n")
    (repo / "sub" / "deep" / "new.py").write_text("")
    status = git_status(repo / "sub")
    assert status.changed == ("b.py",)
    assert status.untracked == ("deep/new.py",)


def test_rename_out_of_the_subfolder(repo):
    git(repo, "mv", "sub/b.py", "b.py")
    assert git_status(repo / "sub").changed == ("b.py",)
    assert sorted(git_status(repo).changed) == ["b.py", "sub/b.py"]


def test_repo_without_commits(tmp_path):
    git(tmp_path, "init")
    (tmp_path / "a.py").write_text("")
    status = git_status(tmp_path)
    assert status.untracked == ("a.py",)
    assert status.head is None


def test_not_a_git_repo(tmp_path):
    assert git_status(tmp_path) is None
    assert git_status(tmp_path / "missing") is None


def test_git_is_not_installed(repo, monkeypatch):
    def missing(*args, **kwargs):
        raise ProcessError("Command not found: git")

    monkeypatch.setattr(gitstate, "run_command", missing)
    assert git_status(repo) is None


def test_timeout(repo, monkeypatch):
    monkeypatch.setattr(
        gitstate,
        "run_command",
        lambda *args, **kwargs: ProcessResult(None, "", True, 10, 0),
    )
    assert git_status(repo) is None
