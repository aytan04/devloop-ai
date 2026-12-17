import io
import sys

import pytest
from rich.console import Console

from devloop.approval import Approver
from devloop.edit_tools import Rejected

DIFF = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = [red]1\n+x = [red]2\n"


class Setup:
    """An approver with scripted answers, its questions and its output."""

    def __init__(self, *answers, **kwargs):
        self.answers = list(answers)
        self.prompts = []
        self.console = Console(
            record=True, width=100, color_system=None, file=io.StringIO()
        )
        self.approver = Approver(self.console, input_fn=self._input, **kwargs)

    def _input(self, prompt):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def edit(self, diff=DIFF):
        return self.approver("Edit a.py", diff)

    def run(self, command):
        return self.approver("Run command in .", "$ " + command)

    def output(self):
        return self.console.export_text()

    def counts(self):
        a = self.approver
        return a.approved, a.rejected, a.auto_approved


@pytest.mark.parametrize(
    "answer, approved",
    [
        *[(yes, True) for yes in ("y", "YES", " y ", "Yes")],
        *[(no, False) for no in ("n", "No", "", "  ")],
    ],
)
def test_yes_and_no(answer, approved):
    for ask in (Setup.edit, lambda s: s.run("ls")):
        setup = Setup(answer)
        assert ask(setup) is approved
        assert setup.counts() == ((1, 0, 0) if approved else (0, 1, 0))


def test_questions():
    setup = Setup("n", "n")
    setup.edit()
    setup.run("pytest -x")
    assert setup.prompts == [
        "Apply this change? [y]es / [n]o / [a]lways for edits / [f]eedback: ",
        "Run this command? [y]es / [n]o / [a]lways for 'pytest' commands / "
        "[f]eedback: ",
    ]


def test_detail_is_printed_literally():
    setup = Setup("y", "y", "y")
    setup.edit()
    setup.run("echo [red]hi \x1b[2J")
    setup.edit("")
    output = setup.output()
    assert "Edit a.py" in output
    assert "+x = [red]2" in output
    assert "$ echo [red]hi �[2J" in output
    assert "(empty file)" in output


def test_default_input_shows_the_question_literally(monkeypatch):
    console = Console(record=True, width=100, color_system=None, file=io.StringIO())
    monkeypatch.setattr("builtins.input", lambda: "y")
    assert Approver(console)("Edit a.py", DIFF)
    assert "[y]es / [n]o / [a]lways for edits / [f]eedback" in console.export_text()


@pytest.mark.parametrize("answer", ["a", "Always"])
def test_always_for_edits_does_not_cover_commands(answer):
    setup = Setup(answer, "n")
    assert setup.edit()
    assert setup.edit()
    assert len(setup.prompts) == 1
    assert "✓ auto-approved (always)" in setup.output()
    assert not setup.run("ls")
    assert len(setup.prompts) == 2
    assert setup.counts() == (1, 1, 1)


def test_always_for_commands_covers_only_the_same_program():
    setup = Setup("a", "n", "n", "n")
    assert setup.run("pytest -x")
    assert setup.run("pytest tests/")
    assert setup.run("'pytest' tests/")
    assert len(setup.prompts) == 1
    assert not setup.run("rm x")
    assert not setup.run("pytest-watch")
    assert not setup.edit()
    assert len(setup.prompts) == 4


@pytest.mark.parametrize(
    "command",
    [
        "pytest && rm x",
        "pytest; rm x",
        "pytest || rm x",
        "pytest | sh",
        "pytest `rm x`",
        'pytest "$(rm x)"',
        "pytest\nrm x",
        "pytest\rrm x",
        "pytest & rm x",
        "pytest > ~/.zshrc",
        "pytest <(rm x)",
    ],
)
def test_compound_commands_always_ask(command):
    setup = Setup("a", "a", "n")
    assert setup.run("pytest")
    assert not setup.run(command)
    assert "lways" not in setup.prompts[1]
    assert "Please answer y, n, f\n" in setup.output()
    assert len(setup.prompts) == 3


@pytest.mark.parametrize(
    "command", ["CI=1 pytest", "(pytest)", "$RUNNER x", "! pytest", "", "'pytest"]
)
def test_no_always_when_the_program_is_not_certain(command):
    setup = Setup("n")
    setup.run(command)
    assert "lways" not in setup.prompts[0]


def test_windows_paths_keep_their_backslashes(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    setup = Setup("a", "n")
    assert setup.run(r"C:\venv\python.exe a.py")
    assert r"'C:\venv\python.exe' commands" in setup.prompts[0]
    assert setup.run(r"C:\venv\python.exe b.py")
    assert not setup.run(r'"C:\Program Files\x.exe"')
    assert "lways" not in setup.prompts[1]


def test_feedback():
    setup = Setup("f", " use the existing helper ", "Feedback", "  ")
    with pytest.raises(Rejected) as caught:
        setup.edit()
    assert caught.value.feedback == "use the existing helper"
    assert setup.prompts[1].startswith("What should the agent do instead?")
    assert setup.edit() is False
    assert setup.counts() == (0, 2, 0)


def test_invalid_answer_asks_again():
    setup = Setup("maybe", "d", "y")
    assert setup.edit()
    assert setup.output().count("Please answer y, n, a, f\n") == 2


def test_gives_up_after_5_invalid_answers():
    setup = Setup(*["?"] * 5)
    assert setup.edit() is False
    assert setup.answers == []
    assert setup.counts() == (0, 1, 0)


def test_long_diff_is_cut_until_asked_for():
    diff = "".join(f"+line {n}\n" for n in range(1, 13))
    setup = Setup("d", "y", max_diff_lines=10)
    assert setup.edit(diff)
    assert setup.prompts[0].endswith(" / [d]iff in full: ")
    first, full = setup.output().split("… 2 more lines (press d to show all)")
    assert "+line 10" in first
    assert "+line 11" not in first
    assert "+line 1\n" in full and "+line 12" in full


def test_diff_at_the_limit_is_not_cut():
    setup = Setup("y", max_diff_lines=DIFF.count("\n"))
    setup.edit()
    assert "more line" not in setup.output()
    assert "[d]iff" not in setup.prompts[0]


def test_commands_are_never_cut():
    setup = Setup("n", max_diff_lines=2)
    setup.run("echo 1\necho 2\necho 3\nrm x")
    assert "rm x" in setup.output()


def test_no_answer_means_no():
    setup = Setup(EOFError(), EOFError(), "f", EOFError())
    assert setup.edit() is False
    assert setup.run("ls") is False
    assert setup.edit() is False
    output = setup.output()
    assert "No answer, so not applied. Use --yes to skip the question." in output
    assert "No answer, so not run. Use --yes to skip the question." in output
    assert setup.counts() == (0, 3, 0)


def test_ctrl_c_propagates():
    setup = Setup(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        setup.edit()


def test_before_prompt_is_called_before_anything_is_printed():
    printed = []
    setup = Setup(
        "a",
        before_prompt=lambda: printed.append(setup.console.export_text(clear=True)),
    )
    setup.edit()
    assert printed == [""]
    setup.edit()  # Also when it is approved automatically.
    assert len(printed) == 2
    assert "auto-approved" not in printed[1]
