"""Shorten long command output, keeping its start and its end."""


def clip_output(
    text: str, head_lines: int = 100, tail_lines: int = 200, max_chars: int = 30_000
) -> str:
    """Return text unchanged if it is short, else its first and last lines.

    A marker line says how many lines were cut. If the result is still longer
    than max_chars, it is cut with clip_chars as well.
    """
    if head_lines < 0 or tail_lines < 0:
        raise ValueError("head_lines and tail_lines must not be negative")
    body, newline = (text[:-1], "\n") if text.endswith("\n") else (text, "")
    lines = body.split("\n")
    cut = len(lines) - head_lines - tail_lines
    if cut > 0:
        kept = [
            *lines[:head_lines],
            f"… {_plural(cut, 'line')} cut …",
            *lines[len(lines) - tail_lines :],
        ]
        text = "\n".join(kept) + newline
    return clip_chars(text, max_chars)


def clip_chars(text: str, max_chars: int) -> str:
    """Return text unchanged if it is short, else its first 30% and last 70%.

    A marker line says how many characters were cut. It counts toward
    max_chars, unless max_chars is too small to hold it.
    """
    if len(text) <= max_chars:
        return text
    # Make room for the longest marker this cut could need.
    keep = max(max_chars - len(_char_marker(len(text))), 0)
    head = keep * 3 // 10
    tail = keep - head
    return text[:head] + _char_marker(len(text) - keep) + text[len(text) - tail :]


def _char_marker(cut: int) -> str:
    return f"\n… {_plural(cut, 'character')} cut …\n"


def _plural(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"
