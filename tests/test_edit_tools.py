import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from devloop.agent import ToolError, run_agent
from devloop.contracts import (
    AssistantMessage,
    LLMResponse,
    ToolCall,
    ToolResultsMessage,
)
from devloop.edit_tools import Rejected, make_edit_tools
from devloop.fakes import FakeLLMClient
from devloop.fileutil import MAX_FILE_BYTES
from devloop.read_tools import make_read_tools
from devloop.workspace import PathError, Workspace

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"

APP = "import util\n\n\ndef main():\n    x = 1\n    return x\n"

needs_symlinks = pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks")
needs_posix_modes = pytest.mark.skipif(
    sys.platform == "win32", reason="needs POSIX permission bits"
)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / ".git" / "config").write_bytes(b"config\n")
    (root / "src" / "app.py").write_bytes(APP.encode())
    return root


@pytest.fixture
def app(repo):
    return repo / "src" / "app.py"


def caller(repo, approve=None):
    """Return a function that runs a tool by name, validating its input first."""
    workspace = Workspace(repo)
    tools = {
        tool.name: tool
        for tool in [*make_read_tools(workspace), *make_edit_tools(workspace, approve)]
    }

    def call(name, **tool_input):
        tool = tools[name]
        return tool.run(tool.input_model.model_validate(tool_input))

    return call


@pytest.fixture
def call(repo):
    return caller(repo)


@pytest.fixture
def edit(call):
    def edit(old, new, path="src/app.py", **kwargs):
        return call("edit_file", path=path, old_string=old, new_string=new, **kwargs)

    return edit


def snapshot(root):
    """Return every path under root, with the bytes of the files."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


# --- edit_file: replacing -----------------------------------------------------


def test_schemas_describe_every_field_and_leak_no_comments(repo):
    for tool in make_edit_tools(Workspace(repo)):
        schema = tool.spec.input_schema
        assert schema["additionalProperties"] is False
        assert "description" not in schema
        assert all(p["description"] for p in schema["properties"].values())


def test_simple_edit_shows_the_changed_region(app, edit):
    result = edit("x = 1", "x = 2")
    assert app.read_bytes() == APP.replace("x = 1", "x = 2").encode()
    assert result == (
        "Edited src/app.py: replaced 1 occurrence.\n"
        "    2| \n"
        "    3| \n"
        "    4| def main():\n"
        "    5|     x = 2\n"
        "    6|     return x"
    )


def test_result_is_numbered_like_read_file(call, edit):
    region = edit("x = 1", "x = 2").split("\n")[1:]
    assert set(region) <= set(call("read_file", path="src/app.py").split("\n"))


def test_multiline_edit(app, edit):
    result = edit("    x = 1\n    return x\n", "    y = 2\n    y += 1\n    return y\n")
    assert app.read_text() == (
        "import util\n\n\ndef main():\n    y = 2\n    y += 1\n    return y\n"
    )
    assert result.endswith("    5|     y = 2\n    6|     y += 1\n    7|     return y")


def test_empty_new_string_deletes(app, edit):
    edit("    x = 1\n", "")
    assert app.read_text() == "import util\n\n\ndef main():\n    return x\n"


def test_whole_file_can_be_emptied(app, edit):
    assert edit(APP, "").endswith("[empty file]")
    assert app.read_bytes() == b""


def test_replace_all(app, edit):
    app.write_bytes(b"a = 1\n" + b"#\n" * 10 + b"b = a + a\n")
    result = edit("a", "total", replace_all=True)
    assert app.read_bytes() == b"total = 1\n" + b"#\n" * 10 + b"b = total + total\n"
    assert "replaced 3 occurrences." in result
    assert "    1| total = 1" in result
    assert "(2 more occurrences were replaced further down.)" in result
    assert "b = total" not in result


def test_replace_all_does_not_overlap(app, edit):
    app.write_bytes(b"aaa\n")
    assert "replaced 1 occurrence." in edit("aa", "b", replace_all=True)
    assert app.read_bytes() == b"ba\n"


def test_long_changed_region_is_cut(edit):
    result = edit("x = 1", "\n".join(f"v{n} = {n}" for n in range(100)))
    numbered = [line for line in result.split("\n") if re.match(r" *\d+\| ", line)]
    assert len(numbered) == 60
    assert "more lines not shown." in result


def test_unicode(app, edit):
    app.write_bytes("ad = 'Gəncə, ğ, ş'\nşəhər = 1\n".encode())
    result = edit("Gəncə, ğ", "Şəki, ı")
    assert app.read_bytes() == "ad = 'Şəki, ı, ş'\nşəhər = 1\n".encode()
    assert "Şəki" in result


def test_form_feed_is_not_treated_as_a_newline(app, edit):
    app.write_bytes(b"a\n\x0c\nb\n")
    assert "    3| c" in edit("b", "c")
    assert app.read_bytes() == b"a\n\x0c\nc\n"


# --- edit_file: refusing ------------------------------------------------------


def check_refused(repo, edit, match, *args, **kwargs):
    before = snapshot(repo)
    with pytest.raises(ToolError, match=match) as excinfo:
        edit(*args, **kwargs)
    assert snapshot(repo) == before
    return str(excinfo.value)


def test_no_match_suggests_reading_again(repo, edit):
    message = check_refused(repo, edit, "read_file", "zzzzqqqq", "x")
    assert "may have changed" in message
    assert "similar" not in message


def test_no_match_shows_the_most_similar_line(repo, edit):
    message = check_refused(repo, edit, "not found", "def mein():\n    pass", "x")
    assert message.endswith("The most similar line is:\n    4| def main():")


@pytest.mark.parametrize(
    "old",
    [
        "def main():\n  x = 1",
        "def main():\n\tx = 1",
        "def main():  \n    x = 1",
        "def  main():",
    ],
    ids=["indentation", "tab", "trailing space", "inner space"],
)
def test_whitespace_near_miss_names_the_line(repo, edit, old):
    message = check_refused(repo, edit, "nearly matches at line 4", old, "x")
    assert "indentation" in message


def test_ambiguous_match_lists_lines(repo, app, edit):
    app.write_bytes(b"x = 1\ny = 2\nx = 1\n")
    message = check_refused(repo, edit, "matches 2 places", "x = 1", "x = 3")
    assert "lines 1, 3" in message
    assert "replace_all" in message


def test_many_matches_are_not_all_listed(repo, app, edit):
    app.write_bytes(b"x\n" * 50)
    message = check_refused(repo, edit, "more than 10 places", "x", "y")
    assert "lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and more" in message


def test_overlapping_matches_are_ambiguous(repo, app, edit):
    app.write_bytes(b"aaa\n")
    check_refused(repo, edit, "matches 2 places", "aa", "b")


def test_line_number_prefixes_are_explained(repo, call, edit):
    lines = call("read_file", path="src/app.py").split("\n")
    assert "x = 1" in lines[4]
    check_refused(repo, edit, "line-number prefixes", lines[4], "    x = 2")
    copied = "\n".join(lines[2:5])
    check_refused(repo, edit, "line-number prefixes", copied, "x")
    # Only the first line has a prefix, or every line except the first has one.
    copied = lines[3] + "\n    x = 1\n    return x"
    check_refused(repo, edit, "line-number prefixes", copied, "x")
    copied = "main():\n" + "\n".join(lines[4:6])
    check_refused(repo, edit, "line-number prefixes", copied, "x")


def test_empty_and_unchanged_strings(repo, edit):
    check_refused(repo, edit, "use create_file", "", "x")
    check_refused(repo, edit, "no change", "x = 1", "x = 1")
    check_refused(repo, edit, "no change", "x = 1\n", "x = 1\r\n")


def test_missing_file_and_directory(repo, edit):
    check_refused(repo, edit, "create_file", "a", "b", path="src/new.py")
    check_refused(repo, edit, "is a directory", "a", "b", path="src")


@pytest.mark.parametrize("path", ["../x", ".git/config"])
def test_unsafe_paths_are_refused(repo, edit, call, path):
    for run in (
        lambda: edit("config", "x", path=path),
        lambda: call("create_file", path=path, content="x"),
    ):
        before = snapshot(repo.parent)
        with pytest.raises(PathError):
            run()
        assert snapshot(repo.parent) == before


def test_invalid_utf8_binary_and_large_files(repo, app, edit):
    app.write_bytes(b"x = 1\ncaf\xe9\n")
    check_refused(repo, edit, "not valid UTF-8", "x = 1", "x = 2")
    app.write_bytes(b"x = 1\n\0")
    check_refused(repo, edit, "binary", "x = 1", "x = 2")
    app.write_bytes(b"x = 1\n" + b"#" * MAX_FILE_BYTES)
    check_refused(repo, edit, "too large", "x = 1", "x = 2")


def test_nul_byte_late_in_a_text_file_does_not_block_edits(app, call, edit):
    tail = b"#" * 10_000 + b"\0\n"
    app.write_bytes(b"x = 1\n" + tail)
    call("read_file", path="src/app.py")  # Shown as text, so it can be edited.
    edit("x = 1", "x = 2")
    assert app.read_bytes() == b"x = 2\n" + tail


def test_unwritable_results(repo, app, edit):
    check_refused(repo, edit, "too large", "x = 1", "#" * (MAX_FILE_BYTES + 1))
    check_refused(repo, edit, "lone surrogates", "x = 1", "\ud800")
    check_refused(repo, edit, "NUL byte", "x = 1", "\0")


@needs_posix_modes
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can write anything"
)
def test_read_only_file_is_refused(repo, app, edit):
    app.chmod(0o444)
    check_refused(repo, edit, "read-only", "x = 1", "x = 2")


# --- edit_file: keeping the rest of the file ----------------------------------


def test_crlf_is_kept(app, edit):
    app.write_bytes(APP.replace("\n", "\r\n").encode())
    edit("def main():\n    x = 1\n", "def main():\n    x = 2\n    y = 3\n")
    expected = APP.replace("    x = 1\n", "    x = 2\n    y = 3\n")
    assert app.read_bytes() == expected.replace("\n", "\r\n").encode()


def test_mixed_newlines_outside_the_edit_are_untouched(app, edit):
    app.write_bytes(b"a\r\nb\nc\r\nd\re\r\nf\n")
    edit("c\nd", "C\nD")
    assert app.read_bytes() == b"a\r\nb\nC\nD\re\r\nf\n"


@pytest.mark.parametrize(
    "before, old, new, after",
    [
        (b"a\rb\nc\n", "b", "", b"a\r\r\nc\n"),
        (b"a\rb\nc\n", "b", "\nB", b"a\r\r\nB\nc\n"),
    ],
    ids=["delete", "insert"],
)
def test_newlines_next_to_a_lone_cr_are_not_merged(
    app, edit, before, old, new, after
):
    app.write_bytes(before)
    edit(old, new)
    assert app.read_bytes() == after


def test_bom_is_kept(app, call, edit):
    app.write_bytes(b"\xef\xbb\xbfx = 1\ny = 2\n")
    edit("x = 1", "x = 2")
    assert app.read_bytes() == b"\xef\xbb\xbfx = 2\ny = 2\n"
    # read_file shows the BOM as an invisible character on line 1.
    first_line = call("read_file", path="src/app.py").split("\n")[0]
    copied = first_line.partition("| ")[2]
    assert copied == "﻿x = 2"
    edit(copied, "x = 3")
    assert app.read_bytes() == b"\xef\xbb\xbfx = 3\ny = 2\n"


def test_bom_counts_toward_the_size_limit(repo, app, edit):
    app.write_bytes(b"\xef\xbb\xbf" + b"#" * (MAX_FILE_BYTES - 4) + b"\n")
    check_refused(repo, edit, "too large", "#\n", "##\n")


@pytest.mark.parametrize(
    "before, old, new, after",
    [
        (b"a\nb", "b", "c\n", b"a\nc"),
        (b"a\nb", "a", "c", b"c\nb"),
        (b"a\nb", "b", "", b"a"),
        (b"a\nb\n", "b\n", "c", b"a\nc\n"),
        (b"a\r\nb\r\n", "b\n", "c", b"a\r\nc\r\n"),
        (b"a\nb\n", "b", "c", b"a\nc\n"),
    ],
)
def test_final_newline_state_is_kept(app, edit, before, old, new, after):
    app.write_bytes(before)
    edit(old, new)
    assert app.read_bytes() == after


def test_removing_only_the_final_newline_is_no_change(repo, edit):
    check_refused(repo, edit, "no change", "return x\n", "return x")


@needs_posix_modes
def test_permission_bits_are_kept(app, edit):
    app.chmod(0o754)
    edit("x = 1", "x = 2")
    assert stat.S_IMODE(app.stat().st_mode) == 0o754


@needs_symlinks
def test_editing_through_a_symlink_changes_its_target(repo, app, edit):
    (repo / "link.py").symlink_to(app)
    assert "Edited src/app.py" in edit("x = 1", "x = 2", path="link.py")
    assert (repo / "link.py").is_symlink()
    assert "x = 2" in app.read_text()


# --- Approval and writing -----------------------------------------------------


def test_approve_receives_a_summary_and_a_unified_diff(repo):
    seen = []
    call = caller(repo, lambda *args: seen.append(args) or True)
    call("edit_file", path="src/app.py", old_string="x = 1", new_string="x = 2")
    call("create_file", path="new.py", content="a\nb\n")
    assert seen == [
        (
            "Edit src/app.py",
            "--- a/src/app.py\n"
            "+++ b/src/app.py\n"
            "@@ -2,5 +2,5 @@\n"
            " \n"
            " \n"
            " def main():\n"
            "-    x = 1\n"
            "+    x = 2\n"
            "     return x\n",
        ),
        (
            "Create new.py",
            "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+a\n+b\n",
        ),
    ]


def test_diff_marks_a_missing_final_newline(repo, app):
    diffs = []
    app.write_bytes(b"a\nb")
    call = caller(repo, lambda summary, diff: diffs.append(diff) or True)
    call("edit_file", path="src/app.py", old_string="b", new_string="c")
    assert diffs[0].endswith(
        " a\n-b\n\\ No newline at end of file\n+c\n\\ No newline at end of file\n"
    )


def test_rejected_changes_write_nothing(repo):
    call = caller(repo, lambda summary, diff: False)
    before = snapshot(repo)
    for name, args in [
        ("edit_file", {"path": "src/app.py", "old_string": "x = 1", "new_string": "y"}),
        ("create_file", {"path": "a/b/c.py", "content": "x"}),
    ]:
        with pytest.raises(ToolError, match="^The user rejected this change. Ask"):
            call(name, **args)
    assert snapshot(repo) == before


@pytest.mark.parametrize(
    "feedback, message",
    [
        (
            "use the helper",
            'The user rejected this change and said: "use the helper". Follow their '
            "instruction; do not retry the same change.",
        ),
        # It must be possible to send the message to the model.
        ("bad \udce9", 'The user rejected this change and said: "bad ?".'),
        (None, "The user rejected this change. Ask them"),
        ("  ", "The user rejected this change. Ask them"),
    ],
)
def test_rejected_with_feedback(repo, feedback, message):
    def approve(summary, diff):
        raise Rejected(feedback)

    call = caller(repo, approve)
    before = snapshot(repo)
    with pytest.raises(ToolError) as caught:
        call("edit_file", path="src/app.py", old_string="x = 1", new_string="y")
    assert str(caught.value).startswith(message)
    assert snapshot(repo) == before


def test_changes_made_during_approval_are_not_overwritten(repo, app):
    def edit_meanwhile(summary, diff):
        app.write_bytes(b"x = 1  # edited by the user\n")
        (repo / "new.py").write_bytes(b"by the user\n")
        return True

    call = caller(repo, edit_meanwhile)
    with pytest.raises(ToolError, match="changed by something else"):
        call("edit_file", path="src/app.py", old_string="x = 1", new_string="x = 2")
    (repo / "new.py").unlink()
    with pytest.raises(ToolError, match="already exists"):
        call("create_file", path="new.py", content="by the agent\n")
    assert app.read_bytes() == b"x = 1  # edited by the user\n"
    assert (repo / "new.py").read_bytes() == b"by the user\n"


@needs_symlinks
def test_folder_swapped_for_a_symlink_during_approval(repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "app.py").write_bytes(APP.encode())

    def swap(summary, diff):
        (repo / "src").rename(repo / "old-src")
        (repo / "src").symlink_to(outside)
        return True

    call = caller(repo, swap)
    with pytest.raises(PathError):
        call("edit_file", path="src/app.py", old_string="x = 1", new_string="x = 2")
    assert (outside / "app.py").read_bytes() == APP.encode()


@pytest.mark.parametrize("error", [OSError(28, "No space left"), KeyboardInterrupt()])
def test_failed_write_leaves_no_trace(repo, call, edit, monkeypatch, error):
    def fail(source, target):
        assert Path(source).parent == Path(target).parent
        raise error

    before = snapshot(repo)
    monkeypatch.setattr(os, "replace", fail)
    expected = ToolError if isinstance(error, OSError) else KeyboardInterrupt
    with pytest.raises(expected):
        edit("x = 1", "x = 2")
    with pytest.raises(expected):
        call("create_file", path="new.py", content="x")
    assert snapshot(repo) == before


# --- create_file --------------------------------------------------------------


def test_create_file_and_parent_folders(repo, call):
    result = call("create_file", path="a/b/new.py", content="x = 1\r\ny = 'ə'")
    assert result == "Created a/b/new.py (2 lines)."
    assert (repo / "a" / "b" / "new.py").read_bytes() == "x = 1\ny = 'ə'\n".encode()


def test_create_empty_file(repo, call):
    result = call("create_file", path="pkg/__init__.py", content="")
    assert result == "Created pkg/__init__.py (0 lines)."
    assert (repo / "pkg" / "__init__.py").read_bytes() == b""


@needs_posix_modes
def test_new_files_get_normal_permissions(repo, call):
    (repo / "normal").write_text("")
    call("create_file", path="new.py", content="x")
    assert (repo / "new.py").stat().st_mode == (repo / "normal").stat().st_mode


@pytest.mark.parametrize(
    "path, match",
    [
        ("src/app.py", "already exists. Use edit_file"),
        ("src", "is a directory.*edit_file"),
        ("src/app.py/x.py", "'src/app.py' is a file"),
        ("src/app.py/deep/x.py", "'src/app.py' is a file"),
        ("new-folder/", "names a folder"),
    ],
)
def test_create_file_refuses_bad_targets(repo, call, path, match):
    before = snapshot(repo)
    with pytest.raises(ToolError, match=match):
        call("create_file", path=path, content="x")
    assert snapshot(repo) == before


@needs_symlinks
def test_create_file_does_not_write_through_a_dangling_symlink(repo, call):
    (repo / "link.py").symlink_to("target.py")
    with pytest.raises(ToolError, match="already exists"):
        call("create_file", path="link.py", content="x")
    assert not (repo / "target.py").exists()


@pytest.mark.parametrize(
    "content, match",
    [
        ("x" * (MAX_FILE_BYTES + 1), "too large"),
        ("\ud800", "lone surrogates"),
        ("a\0b", "NUL byte"),
    ],
    ids=["large", "surrogate", "nul"],
)
def test_create_file_refuses_bad_content(repo, call, content, match):
    before = snapshot(repo)
    with pytest.raises(ToolError, match=match):
        call("create_file", path="a/new.txt", content=content)
    assert snapshot(repo) == before


# --- With the agent loop ------------------------------------------------------


def test_agent_fixes_a_planted_bug(tmp_path):
    """Fix Cart.add, one of the bugs planted in fixtures/sample_repo."""
    root = shutil.copytree(SAMPLE_REPO, tmp_path / "repo")
    workspace = Workspace(root)

    def use(call_id, name, **tool_input):
        call = ToolCall(id=call_id, name=name, input=tool_input)
        return LLMResponse(
            message=AssistantMessage(tool_calls=(call,)), stop_reason="tool_use"
        )

    fixed = (
        "        _, existing = self._lines.get(product.sku, (product, 0))\n"
        "        self._lines[product.sku] = (product, existing + quantity)\n"
    )
    client = FakeLLMClient(
        [
            use("1", "read_file", path="shopcart/cart.py"),
            use(
                "2",
                "edit_file",
                path="shopcart/cart.py",
                old_string="        self._lines[product.sku] = (product, quantity)\n",
                new_string=fixed,
            ),
            LLMResponse(
                message=AssistantMessage(content="Fixed."), stop_reason="end_turn"
            ),
        ]
    )
    result = run_agent(
        client,
        "Fix Cart.add.",
        tools=[*make_read_tools(workspace), *make_edit_tools(workspace)],
    )

    assert result.status == "completed"
    results = [
        r for m in result.messages if isinstance(m, ToolResultsMessage) for r in m.results
    ]
    assert len(results) == 2
    assert not any(r.is_error for r in results)
    assert fixed in (root / "shopcart" / "cart.py").read_text()
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_cart.py"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert tests.returncode == 0, tests.stdout
