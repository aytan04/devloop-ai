import re

import pytest

from devloop.output import clip_chars, clip_output


def numbered(count, end="\n"):
    return "".join(f"line {n}{end}" for n in range(1, count + 1))


@pytest.mark.parametrize(
    "text", ["", "one line", "a\nb\n", numbered(300), "x" * 30_000]
)
def test_short_text_is_unchanged(text):
    assert clip_output(text) == text


def test_long_text_keeps_head_and_tail_lines():
    result = clip_output(numbered(1000))
    lines = result.split("\n")
    assert lines[:100] == [f"line {n}" for n in range(1, 101)]
    assert lines[100] == "… 700 lines cut …"
    assert lines[101:-1] == [f"line {n}" for n in range(801, 1001)]
    assert result.endswith("line 1000\n")


@pytest.mark.parametrize("end", ["\n", ""], ids=["final newline", "no final newline"])
def test_line_marker_counts_the_lines_cut(end):
    text = numbered(10).rstrip("\n") + end
    result = clip_output(text, head_lines=2, tail_lines=3)
    assert result == "line 1\nline 2\n… 5 lines cut …\nline 8\nline 9\nline 10" + end


def test_one_line_cut_is_singular():
    assert "… 1 line cut …" in clip_output(numbered(4), head_lines=1, tail_lines=2)


def test_tail_only():
    assert clip_output(numbered(5), head_lines=0, tail_lines=2) == (
        "… 3 lines cut …\nline 4\nline 5\n"
    )


def test_char_limit_keeps_30_percent_head_and_70_percent_tail():
    text = "".join(chr(ord("a") + n % 26) for n in range(100_000))
    result = clip_output(text, max_chars=1_000)
    assert len(result) <= 1_000
    head, marker, tail = re.split(r"\n(… \d+ characters cut …)\n", result)
    assert text.startswith(head) and text.endswith(tail)
    assert int(marker.split()[1]) == len(text) - len(head) - len(tail)
    assert 0.29 < len(head) / (len(head) + len(tail)) < 0.31


def test_char_limit_applies_after_cutting_lines():
    text = "".join(f"{n} " + "x" * 1_000 + "\n" for n in range(1_000))
    lines_cut = clip_output(text, max_chars=10**9)
    assert "… 700 lines cut …" in lines_cut
    result = clip_output(text, max_chars=20_000)
    assert result == clip_chars(lines_cut, 20_000)
    assert len(result) <= 20_000
    assert result.startswith("0 x")
    assert result.endswith("999 " + "x" * 1_000 + "\n")


def test_multibyte_characters_are_never_split():
    text = "ə😀ş" * 10_000
    result = clip_chars(text, 1_000)
    assert len(result) <= 1_000
    assert result.encode("utf-8").decode("utf-8") == result
    head, _, tail = result.partition("\n… ")
    assert text.startswith(head)
    assert text.endswith(tail.partition("…\n")[2])


def test_tiny_char_limit_still_says_what_was_cut():
    assert clip_chars("x" * 100, 5) == "\n… 100 characters cut …\n"
