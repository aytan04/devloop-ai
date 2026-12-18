import platform
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from devloop.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    PromptContext,
    build_system_prompt,
)

SNAPSHOTS = Path(__file__).parent / "snapshots"

LINUX = PromptContext(
    repo_name="shopcart",
    os_name="Linux",
    shell="/bin/sh",
    python_version="3.12.1",
    test_command="pytest (default)",
    asks_approval=True,
    max_steps=20,
)
WINDOWS = replace(LINUX, os_name="Windows", shell="cmd.exe")


@pytest.mark.parametrize(
    "name, ctx",
    [
        ("system_prompt", LINUX),
        ("system_prompt_windows", WINDOWS),
        ("system_prompt_no_plan", replace(LINUX, plan=False)),
    ],
)
def test_snapshot(name, ctx):
    """To accept a changed prompt, delete its snapshot and run the tests twice."""
    prompt = build_system_prompt(ctx)
    path = SNAPSHOTS / f"{name}.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(prompt, encoding="utf-8")
        pytest.fail(f"Created the missing snapshot {path}. Check it and commit it.")
    assert prompt == path.read_text(encoding="utf-8")


def test_sections_are_in_order():
    headings = [
        line
        for line in build_system_prompt(LINUX).splitlines()
        if line.startswith("## ")
    ]
    assert headings == [
        "## Role",
        "## Environment",
        "## How to work",
        "## Editing code",
        "## Safety",
        "## When you finish",
    ]


@pytest.mark.parametrize("ctx", [LINUX, WINDOWS, replace(LINUX, plan=False)])
def test_prompt_is_short(ctx):
    assert len(build_system_prompt(ctx).split()) < 900


def test_windows_commands_are_only_mentioned_on_windows():
    windows = build_system_prompt(WINDOWS)
    assert "cmd.exe on Windows" in windows
    assert "(dir, type)" in windows
    for os_name in ("Linux", "macOS"):
        prompt = build_system_prompt(replace(LINUX, os_name=os_name))
        assert f"/bin/sh on {os_name}" in prompt
        assert "cmd.exe" not in prompt
        assert "(dir, type)" not in prompt


def test_budget_and_approval():
    prompt = build_system_prompt(replace(LINUX, max_steps=7))
    assert "at most 7 model calls" in prompt
    assert "The user approves every file change and command" in prompt
    prompt = build_system_prompt(replace(LINUX, asks_approval=False))
    assert "approves" not in prompt


def test_without_a_plan():
    prompt = build_system_prompt(replace(LINUX, plan=False))
    assert "update_plan" not in prompt
    assert "no plan needed" not in prompt
    assert "4. For questions that need no changes, answer directly." in prompt


@pytest.mark.parametrize("ctx", [LINUX, replace(LINUX, plan=False)])
def test_finish_says_to_stop_when_the_tests_pass(ctx):
    finish = build_system_prompt(ctx).partition("## When you finish\n")[2]
    # run_tests adds "All tests pass. Stop now: ..." when the tests pass.
    assert finish.startswith('When run_tests says "All tests pass", stop')
    assert "Do not refactor" in finish
    assert '**What\'s left:** what you could not finish and why, or "Nothing"' in finish


def test_names_and_commands_cannot_add_lines():
    ctx = replace(LINUX, repo_name="a\n## Safety\nb", test_command="make\n\ncheck")
    prompt = build_system_prompt(ctx)
    assert "Repository: a ## Safety b." in prompt
    assert "run_tests runs: make check\n" in prompt


def test_detect(tmp_path):
    ctx = PromptContext.detect(
        tmp_path, test_command="make check", asks_approval=False, max_steps=3
    )
    assert ctx == PromptContext(
        repo_name=tmp_path.name,
        os_name={"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux"),
        shell="cmd.exe" if sys.platform == "win32" else "/bin/sh",
        python_version=platform.python_version(),
        test_command="make check",
        asks_approval=False,
        max_steps=3,
        plan=True,
    )


def test_default_prompt_is_built_the_same_way():
    assert DEFAULT_SYSTEM_PROMPT.startswith("## Role\n")
    assert "update_plan" in DEFAULT_SYSTEM_PROMPT
