"""Ask the user before the agent changes a file or runs a command."""

import re
import shlex
import sys
from collections.abc import Callable

from rich.console import Console
from rich.syntax import Syntax
from rich.text import Text

from devloop.edit_tools import Rejected
from devloop.render import clean_text

MAX_TRIES = 5

# Shell syntax that can run a second command or write to a file. "Always" for
# the first word says nothing about those, so such commands are always asked.
_COMPOUND = re.compile(r"[;&|`<>\r\n]|\$\(")
# A first word that names a program. Others, like the assignment in "CI=1 rm x",
# do not say which program runs.
_PROGRAM = re.compile(r"[\w./\\:+~@-][\w./\\:+~@ -]*")


class Approver:
    """Shows each change or command and asks whether to go on.

    Use it as the approve function of the tools. approved, rejected and
    auto_approved count the decisions.

    before_prompt is called before anything is printed, for example to stop a
    spinner. input_fn shows a question and returns the answer.
    """

    def __init__(
        self,
        console: Console,
        *,
        before_prompt: Callable[[], None] = lambda: None,
        input_fn: Callable[[str], str] | None = None,
        max_diff_lines: int = 80,
    ):
        self._console = console
        self._before_prompt = before_prompt
        # Text, because Rich would read the [y] in a question as markup.
        self._input = input_fn or (lambda prompt: console.input(Text(prompt)))
        self._max_diff_lines = max_diff_lines
        self._always_edit = False
        self._always_programs: set[str] = set()
        self.approved = 0
        self.rejected = 0
        self.auto_approved = 0

    def __call__(self, summary: str, detail: str) -> bool:
        """Return whether to go on. Raises Rejected if the user gives feedback."""
        self._before_prompt()
        is_command = detail.startswith("$ ")
        program = _program(detail[2:]) if is_command else None
        if program in self._always_programs if is_command else self._always_edit:
            self.auto_approved += 1
            self._console.print(Text("✓ auto-approved (always)", "dim"))
            return True
        try:
            approved = self._ask(summary, detail, is_command, program)
        except Rejected:
            self.rejected += 1
            raise
        except EOFError:
            result = "run" if is_command else "applied"
            self._console.print(
                f"\nNo answer, so not {result}. Use --yes to skip the question."
            )
            approved = False
        if approved:
            self.approved += 1
        else:
            self.rejected += 1
        return approved

    def _ask(
        self, summary: str, detail: str, is_command: bool, program: str | None
    ) -> bool:
        detail = clean_text(detail)
        lines = detail.rstrip("\n").split("\n")
        # A command is never cut, so that no part of it is approved unseen.
        hidden = 0 if is_command else max(0, len(lines) - self._max_diff_lines)
        self._console.print(Text(clean_text(summary), "bold"))
        self._show("\n".join(lines[: len(lines) - hidden]), is_command)
        if hidden:
            noun = "line" if hidden == 1 else "lines"
            more = f"… {hidden} more {noun} (press d to show all)"
            self._console.print(Text(more, "yellow"))

        options = ["[y]es", "[n]o"]
        if not is_command:
            options.append("[a]lways for edits")
        elif program is not None:
            options.append(f"[a]lways for '{program}' commands")
        options.append("[f]eedback")
        if hidden:
            options.append("[d]iff in full")
        question = "Run this command?" if is_command else "Apply this change?"
        prompt = f"{question} {' / '.join(options)}: "
        letters = [option[1] for option in options]

        tries = 0
        while tries < MAX_TRIES:
            answer = self._input(prompt).strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("", "n", "no"):
                return False
            if answer in ("a", "always") and "a" in letters:
                if program is None:
                    self._always_edit = True
                else:
                    self._always_programs.add(program)
                return True
            if answer in ("f", "feedback"):
                feedback = self._input("What should the agent do instead? ").strip()
                if feedback:
                    raise Rejected(feedback)
                return False
            if answer in ("d", "diff") and hidden:
                self._show(detail, is_command)
                continue
            tries += 1
            self._console.print(f"Please answer {', '.join(letters)}")
        return False

    def _show(self, detail: str, is_command: bool) -> None:
        # Wrap long lines, so that no part of the change is hidden.
        self._console.print(
            Syntax(
                detail or "(empty file)",
                "bash" if is_command else "diff",
                theme="ansi_dark",
                background_color="default",
                word_wrap=True,
            )
        )


def _program(command: str) -> str | None:
    """Return the program a simple command runs, or None if it is not certain."""
    if _COMPOUND.search(command):
        return None
    try:
        # shlex would drop the backslashes in Windows paths.
        words = command.split() if sys.platform == "win32" else shlex.split(command)
    except ValueError:  # Unbalanced quotes.
        words = command.split()
    if not words or not _PROGRAM.fullmatch(words[0]):
        return None
    return words[0]
