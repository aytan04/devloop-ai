"""A map of the repository for the system prompt: its files and their symbols.

The map is made once, at the start of a run, from the files that list_files
shows. Python files are parsed with ast, never imported or run. JS/TS and Go
files are scanned with regexes once their comments and strings are blanked
out. Docstrings, comments and the contents of strings never appear in the map.
"""

import ast
import bisect
import math
import re
import time
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from devloop.fileutil import count, is_binary
from devloop.read_tools import iter_files
from devloop.workspace import PathError, Workspace

MAX_PARSE_BYTES = 1024 * 1024
MAX_NAME_LENGTH = 120
MAX_DEFAULT_LENGTH = 30

SymbolKind = Literal["class", "function", "method"]

_EMPTY = "Repository map: the repository has no files yet."
_FOOTER = "Use list_files and search to see more."
_INDENT = "  "

_LANGUAGES = {
    ".py": "python",
    ".pyi": "python",
    ".js": "js",
    ".jsx": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".ts": "js",
    ".tsx": "js",
    ".go": "go",
}
# The words the map writes before a class and before a function or method.
_KEYWORDS = {
    "python": ("class", "def"),
    "js": ("class", "function"),
    "go": ("type", "func"),
}


@dataclass(frozen=True)
class Symbol:
    """A class, function or method in a file.

    signature is the parameters and return type, like
    "(self, name, price, qty=1) -> Decimal", or "" for a class; for a Go type
    it is "struct" or "interface". prefix holds the words shown before the
    symbol, like "@property" or "async". name and signature are safe to print
    on one line and at most MAX_NAME_LENGTH characters long.
    """

    kind: SymbolKind
    name: str
    signature: str
    line: int
    children: tuple["Symbol", ...] = ()
    prefix: str = ""


@dataclass(frozen=True)
class FileEntry:
    """A file and its top-level symbols.

    path is repo-relative POSIX. note says why there are no symbols, like
    "could not parse", "too large" or "skipped: time limit".
    """

    path: str
    symbols: tuple[Symbol, ...]
    note: str = ""


@dataclass(frozen=True)
class RepoMap:
    """The map's text, and how much of the repository it shows.

    level says what was left out to fit the budget: at 1 nothing, at 2 the
    signatures, at 3 the symbols of all but the most relevant files, and at 4
    every symbol, and perhaps the contents of folders. files_with_symbols
    counts the files whose symbols the text shows.
    """

    text: str
    files_total: int
    files_with_symbols: int
    level: int
    est_tokens: int


def estimate_tokens(text: str) -> int:
    """Roughly how many tokens text takes: one for every four characters."""
    return math.ceil(len(text) / 4)


def build_repo_map(
    workspace: Workspace,
    *,
    task: str = "",
    budget_tokens: int = 2000,
    max_files_parsed: int = 3000,
    time_limit_s: float = 3.0,
    clock: Callable[[], float] = time.monotonic,
) -> RepoMap:
    """Map the files in workspace and their symbols in at most budget_tokens.

    Files are parsed in order of relevance to task: at most max_files_parsed
    of them, until time_limit_s has passed on clock. The rest are shown
    without symbols. The same files and task always give the same text. The
    text fits the budget, unless even the shortest map does not; then that is
    returned.
    """
    deadline = clock() + time_limit_s
    paths = iter_files(workspace, workspace.root)
    if not paths:
        return _repo_map(_EMPTY, 0, 0, 1)

    words = _task_words(task)
    entries = {path: FileEntry(path, ()) for path in paths}
    parseable = sorted(
        (path for path in paths if _language(path)),
        key=lambda path: (-_score(path, (), words), path),
    )
    for number, path in enumerate(parseable):
        if number >= max_files_parsed:
            entries[path] = FileEntry(path, (), "skipped: file limit")
        elif clock() >= deadline:
            entries[path] = FileEntry(path, (), "skipped: time limit")
        else:
            entries[path] = _extract(workspace, path)
    return _fit(_build_tree(paths), entries, words, budget_tokens * 4)


def extract_symbols(path: Path, rel: str) -> FileEntry:
    """Return the file at path with its top-level symbols. rel is its map path.

    Only Python, JS/TS and Go files are read, and none is imported or run.
    """
    language = _language(rel)
    if language is None:
        return FileEntry(rel, ())
    try:
        with path.open("rb") as file:
            data = file.read(MAX_PARSE_BYTES + 1)
    except OSError:
        return FileEntry(rel, (), "could not read")
    if len(data) > MAX_PARSE_BYTES:
        return FileEntry(rel, (), "too large")
    if is_binary(data):
        return FileEntry(rel, (), "binary")
    # ast rejects a byte order mark, which some editors write.
    source = data.decode("utf-8", errors="replace").removeprefix("\ufeff")
    if language == "go":
        return FileEntry(rel, _go_symbols(source))
    if language == "js":
        return FileEntry(rel, _js_symbols(source))
    try:
        return FileEntry(rel, _python_symbols(source))
    except (SyntaxError, ValueError, RecursionError):
        return FileEntry(rel, (), "could not parse")


def _extract(workspace: Workspace, path: str) -> FileEntry:
    try:
        # Resolve the path again: the file may have changed since it was listed.
        real = workspace.resolve(path)
    except (PathError, OSError):
        return FileEntry(path, (), "could not read")
    return extract_symbols(real, path)


def _language(path: str) -> str | None:
    return _LANGUAGES.get(PurePosixPath(path).suffix.lower())


# --- Python -------------------------------------------------------------------

_SHOWN_DECORATORS = frozenset({"property", "staticmethod", "classmethod", "dataclass"})


def _python_symbols(source: str) -> tuple[Symbol, ...]:
    # Python warns about code like invalid escapes in strings, which is not
    # the user's concern here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tuple(_python_defs(ast.parse(source).body, depth=0))


def _python_defs(body: list[ast.stmt], depth: int) -> Iterator[Symbol]:
    """Yield the classes and functions defined in body.

    depth is 0 for a module, 1 in a class and 2 in a class in a class, which
    shows its methods but no more classes.
    """
    for node in body:
        if not isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if isinstance(node, ast.ClassDef) and depth > 1:
            continue
        if node.name.startswith("_") and node.name != "__init__":
            continue  # Private, so left out to save space.
        words = [f"@{word}" for word in map(_decorator, node.decorator_list) if word]
        if isinstance(node, ast.ClassDef):
            children = tuple(_python_defs(node.body, depth + 1))
            yield Symbol(
                "class", _safe(node.name), "", node.lineno, children, " ".join(words)
            )
            continue
        if isinstance(node, ast.AsyncFunctionDef):
            words.append("async")
        yield Symbol(
            "function" if depth == 0 else "method",
            _safe(node.name),
            _safe(_python_signature(node)),
            node.lineno,
            prefix=" ".join(words),
        )


def _decorator(node: ast.expr) -> str | None:
    """Return the name of a decorator worth showing, like dataclass for
    @dataclasses.dataclass(frozen=True)."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.Name):
        name = node.id
    else:
        return None
    return name if name in _SHOWN_DECORATORS else None


def _python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return the parameters, with their defaults, and the return annotation."""
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    # The defaults belong to the last positional parameters.
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults += args.defaults
    params = []
    for number, (arg, default) in enumerate(zip(positional, defaults), start=1):
        params.append(_param(arg, default))
        if number == len(args.posonlyargs):
            params.append("/")
    if args.vararg is not None:
        params.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        params.append("*")
    params += map(_param, args.kwonlyargs, args.kw_defaults)
    if args.kwarg is not None:
        params.append(f"**{args.kwarg.arg}")
    signature = f"({', '.join(params)})"
    if node.returns is not None:
        signature += f" -> {_annotation(node.returns)}"
    return signature


def _param(arg: ast.arg, default: ast.expr | None) -> str:
    if default is None:
        return arg.arg
    return f"{arg.arg}={_cut(_python_code(default), MAX_DEFAULT_LENGTH)}"


def _annotation(node: ast.expr) -> str:
    # An annotation in quotes, like "Cart", names a type that is defined later.
    # Anything else in quotes is hidden like the contents of any string.
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            code = ast.parse(node.value.strip(), mode="eval").body
        except (SyntaxError, ValueError, RecursionError):
            pass
        else:
            if _is_type(code):
                node = code
    return _python_code(node)


# What a type is made of, like dict[str, Cart] | None. Prose can parse as
# Python too, like "this, not that", but not as these alone.
_TYPE_NODES = (
    *(ast.Name, ast.Attribute, ast.Subscript, ast.Tuple, ast.List, ast.Constant),
    *(ast.BinOp, ast.BitOr, ast.Load),
)


def _is_type(node: ast.expr) -> bool:
    return not isinstance(node, ast.Tuple) and all(
        isinstance(child, _TYPE_NODES) for child in ast.walk(node)
    )


def _python_code(node: ast.expr) -> str:
    return ast.unparse(_HideStrings().visit(node))


class _HideStrings(ast.NodeTransformer):
    """Replace every string literal that is not empty with "…"."""

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if isinstance(node.value, str | bytes) and node.value:
            return ast.Constant("…")
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.Constant:
        return ast.Constant("…")


# --- JS/TS and Go -------------------------------------------------------------

# Stands in for each character of a string once its contents are blanked out,
# so that the regexes below cannot match inside strings.
_FILLER = "\0"

_COMMENT = r"//[^\n]*|/\*.*?(?:\*/|\Z)"
# Strings in quotes end at the end of their line, even without a closing quote.
_QUOTED = r'"(?:[^"\\\n]|\\.)*"?' + "|" + r"'(?:[^'\\\n]|\\.)*'?"
_JS_LITERALS = re.compile(rf"{_COMMENT}|{_QUOTED}|`(?:[^`\\]|\\.)*`?", re.DOTALL)
_GO_LITERALS = re.compile(rf"{_COMMENT}|{_QUOTED}|`[^`]*`?", re.DOTALL)

# Top-level declarations start at the beginning of a line.
_JS_NAME = r"(?:[^\W\d]|\$)[\w$]*"
_JS_FUNCTION = re.compile(
    r"^(?:export\s+(?P<default>default\s+)?)?(?:declare\s+)?(?:async\s+)?"
    rf"function\b\s*\*?\s*(?P<name>{_JS_NAME})?\s*(?:<[^>(\n]*>\s*)?\(",
    re.MULTILINE,
)
_JS_CLASS = re.compile(
    r"^(?:export\s+(?P<default>default\s+)?)?(?:declare\s+)?(?:abstract\s+)?"
    rf"class\b(?:\s+(?P<name>{_JS_NAME}))?",
    re.MULTILINE,
)
_JS_ARROW = re.compile(
    rf"^(?:export\s+)?(?:const|let|var)\s+(?P<name>{_JS_NAME})\s*(?::[^=;\n]*)?="
    r"\s*(?:async\s+)?(?:<[^>(\n]*>\s*)?\(",
    re.MULTILINE,
)
# What follows the parameters: a TypeScript return type, and for an arrow
# function, its arrow.
_JS_RETURNS = re.compile(r"[ \t]*:\s*(?P<type>[^{;=\n]+?)\s*(?:\{|;|$)", re.MULTILINE)
_JS_ARROW_TAIL = re.compile(r"\s*(?::\s*(?P<type>[^=;{}\n]+?)\s*)?=>")

_GO_FUNC = re.compile(
    r"^func\s*(?:\(\s*(?:\w+\s+)?\*?\s*(?P<receiver>\w+)\s*(?:\[[^\]\n]*\]\s*)?\)\s*)?"
    r"(?P<name>\w+)\s*(?:\[[^\]\n]*\]\s*)?\(",
    re.MULTILINE,
)
_GO_TYPE = re.compile(
    r"^type\s+(?P<name>\w+)(?:\s*\[[^\]\n]*\])?\s+(?P<what>struct|interface)\b",
    re.MULTILINE,
)
# A Go function's results: the rest of its line, up to the "{".
_GO_RESULTS = re.compile(r"[ \t]*(?P<results>[^{\n]*?)[ \t]*(?:\{|$)", re.MULTILINE)

# Each symbol found by a scan: its offset, kind, name and signature.
_Found = list[tuple[int, SymbolKind, str, str]]

# A parameter list longer than this is not looked for.
_MAX_PARAMS_CHARS = 2_000


def _js_symbols(source: str) -> tuple[Symbol, ...]:
    code = _JS_LITERALS.sub(_blank, source)
    found: _Found = []
    for match in _JS_FUNCTION.finditer(code):
        name = match["name"] or ("default" if match["default"] else "")
        params = _parens(code, match.end() - 1)
        if name and params:
            signature, end = params
            if returns := _JS_RETURNS.match(code, end):
                signature += f": {returns['type']}"
            found.append((match.start(), "function", name, signature))
    for match in _JS_CLASS.finditer(code):
        name = match["name"]
        if name in (None, "extends", "implements"):
            name = "default" if match["default"] else ""
        if name:
            found.append((match.start(), "class", name, ""))
    for match in _JS_ARROW.finditer(code):
        params = _parens(code, match.end() - 1)
        tail = _JS_ARROW_TAIL.match(code, params[1]) if params else None
        # Without the arrow it is not a function, like const x = (a + b) * 2.
        if params and tail:
            signature = params[0] + (f": {tail['type']}" if tail["type"] else "")
            found.append((match.start(), "function", match["name"], signature))
    return _scanned(found, code)


def _go_symbols(source: str) -> tuple[Symbol, ...]:
    code = _GO_LITERALS.sub(_blank, source)
    found: _Found = [
        (match.start(), "class", match["name"], match["what"])
        for match in _GO_TYPE.finditer(code)
    ]
    for match in _GO_FUNC.finditer(code):
        params = _parens(code, match.end() - 1)
        if params is None:
            continue
        signature, end = params
        results = _GO_RESULTS.match(code, end)
        if results and results["results"]:
            signature += f" {results['results']}"
        if match["receiver"]:
            name = f"{match['receiver']}.{match['name']}"
            found.append((match.start(), "method", name, signature))
        else:
            found.append((match.start(), "function", match["name"], signature))
    return _scanned(found, code)


def _blank(match: re.Match[str]) -> str:
    """Blank out a comment, or the contents of a string, keeping its newlines."""
    text = match.group()
    if text[0] == "/":
        return re.sub(r"[^\n]", " ", text)
    end = len(text) - 1 if len(text) > 1 and text[-1] == text[0] else len(text)
    return text[0] + re.sub(r"[^\n]", _FILLER, text[1:end]) + text[end:]


def _parens(code: str, start: int) -> tuple[str, int] | None:
    """Return the text from the "(" at start to its ")", and the offset after it."""
    depth = 0
    for offset in range(start, min(len(code), start + _MAX_PARAMS_CHARS)):
        if code[offset] == "(":
            depth += 1
        elif code[offset] == ")":
            depth -= 1
            if depth == 0:
                return code[start : offset + 1], offset + 1
    return None


def _scanned(found: _Found, code: str) -> tuple[Symbol, ...]:
    """Turn what a scan found into symbols, in the order of the file."""
    line_starts = [0, *(match.end() for match in re.finditer("\n", code))]
    symbols = []
    for offset, kind, name, signature in sorted(found):
        if name.rpartition(".")[2].startswith("_"):
            continue  # Private, so left out to save space.
        # Put the signature on one line, with "…" for each blanked-out string.
        signature = " ".join(re.sub(f"{_FILLER}+", "…", signature).split())
        signature = signature.replace("( ", "(").replace(" )", ")").replace(",)", ")")
        line = bisect.bisect_right(line_starts, offset)
        symbols.append(Symbol(kind, _safe(name), _safe(signature), line))
    return tuple(symbols)


def _safe(text: str, limit: int = MAX_NAME_LENGTH) -> str:
    """Return text on one line, at most limit characters long.

    Characters that are not printable, like newlines, other line separators
    and bidi controls, become "?". Backticks become "'", so that the text
    cannot end a Markdown code block.
    """
    if not text.isprintable():
        text = "".join(char if char.isprintable() else "?" for char in text)
    return _cut(text.replace("`", "'"), limit)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --- Relevance ----------------------------------------------------------------

# Words that say little about which files a task is about. A final "s" is
# dropped before words are compared, so "tests" is left out too.
_STOPWORDS = frozenset(
    {
        *("the", "and", "for", "with", "this", "that", "from", "into", "not"),
        *("are", "was", "can", "you", "please", "should", "does", "when", "what"),
        *("why", "how", "fix", "bug", "test", "make", "add", "all", "pass"),
        *("passing", "failing", "fail", "failed", "error", "issue", "code", "file"),
        *("work", "new", "get", "set", "run", "use"),
    }
)
_SEPARATORS = re.compile(r"[\W_]+")
_CAMEL_CASE_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_TEST_FOLDERS = frozenset({"test", "tests", "__tests__"})
_TEST_SUFFIXES = tuple(
    f"{separator}{kind}.{extension}"
    for separator, kind, extensions in [
        ("_", "test", ("py", "go")),
        (".", "test", ("js", "jsx", "ts", "tsx")),
        (".", "spec", ("js", "jsx", "ts", "tsx")),
    ]
    for extension in extensions
)


def _task_words(task: str) -> frozenset[str]:
    words = set()
    for word in _SEPARATORS.split(task.lower()):
        if len(word) >= 3 and not {word, _singular(word)} & _STOPWORDS:
            words.add(_singular(word))
    return frozenset(words)


def _score(path: str, symbols: tuple[Symbol, ...], task_words: frozenset[str]) -> int:
    """How relevant a file looks for the task. Higher is more relevant."""
    words = _words(path)
    for symbol in _all_symbols(symbols):
        words |= _words(symbol.name)
    score = 5 * len(task_words & words) - path.count("/")
    if not _is_test_file(path):
        score += 2
    if symbols:
        score += 1
    return score


def _words(name: str) -> set[str]:
    """The words of a path or name: each part, and the words of its snake_case
    and CamelCase."""
    words = set()
    for part in _SEPARATORS.split(name):
        if part:
            words.add(_singular(part.lower()))
            words.update(_singular(w.lower()) for w in _CAMEL_CASE_WORD.findall(part))
    return words


def _singular(word: str) -> str:
    # Rough, but done to both sides of a comparison: "totals" finds "total".
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _is_test_file(path: str) -> bool:
    *folders, name = path.lower().split("/")
    return (
        not _TEST_FOLDERS.isdisjoint(folders)
        or name.startswith("test_")
        or name.endswith(_TEST_SUFFIXES)
    )


def _all_symbols(symbols: Iterable[Symbol]) -> Iterator[Symbol]:
    stack = list(symbols)
    while stack:
        symbol = stack.pop()
        yield symbol
        stack += symbol.children


# --- Rendering ----------------------------------------------------------------


@dataclass
class _Folder:
    name: str
    path: str
    depth: int
    folders: list["_Folder"] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    # Every file below the folder, in it or in its folders.
    file_count: int = 0


def _build_tree(paths: Iterable[str]) -> _Folder:
    """Return the root folder of paths, with folders and files in display order."""
    root = _Folder("", "", -1)
    folders = {"": root}
    for path in paths:
        parent = root
        root.file_count += 1
        parts = path.split("/")
        for depth, name in enumerate(parts[:-1]):
            folder_path = "/".join(parts[: depth + 1])
            folder = folders.get(folder_path)
            if folder is None:
                folder = folders[folder_path] = _Folder(name, folder_path, depth)
                parent.folders.append(folder)
            folder.file_count += 1
            parent = folder
        parent.files.append(path)
    for folder in folders.values():
        folder.folders.sort(key=lambda child: _sort_key(child.name))
        folder.files.sort(key=lambda path: _sort_key(_basename(path)))
    return root


def _sort_key(name: str) -> tuple[str, str]:
    return name.casefold(), name


def _basename(path: str) -> str:
    return path.rpartition("/")[2]


def _walk(root: _Folder, collapsed: Collection[str] = ()) -> Iterator[_Folder | str]:
    """Yield the folders and file paths under root, folders first, as shown.

    What is in a folder whose path is in collapsed is left out.
    """
    stack: list[_Folder | str] = [*reversed(root.files), *reversed(root.folders)]
    while stack:
        item = stack.pop()
        yield item
        if isinstance(item, _Folder) and item.path not in collapsed:
            stack += [*reversed(item.files), *reversed(item.folders)]


def _fit(
    root: _Folder, entries: Mapping[str, FileEntry], words: frozenset[str], limit: int
) -> RepoMap:
    """Return the first level of detail whose text has at most limit characters."""
    total = len(entries)
    with_symbols = [entry for entry in entries.values() if entry.symbols]
    for level, full in [(1, True), (2, False)]:
        text = "\n".join([_header(total, level), *_lines(root, entries, full=full)])
        if len(text) <= limit:
            return _repo_map(text, total, len(with_symbols), level)
    ranked = sorted(
        with_symbols,
        key=lambda entry: (-_score(entry.path, entry.symbols, words), entry.path),
    )
    if fitted := _fit_symbols(root, entries, ranked, limit):
        text, shown = fitted
        return _repo_map(text, total, shown, 3)
    return _repo_map(_fit_tree(root, total, limit), total, 0, 4)


def _repo_map(text: str, total: int, with_symbols: int, level: int) -> RepoMap:
    return RepoMap(text, total, with_symbols, level, estimate_tokens(text))


def _fit_symbols(
    root: _Folder,
    entries: Mapping[str, FileEntry],
    ranked: list[FileEntry],
    limit: int,
) -> tuple[str, int] | None:
    """Level 3: every file, and the symbols of the most relevant ones that fit.

    Returns the text and the number of files with symbols, or None if not even
    one file's symbols fit.
    """
    total = len(entries)
    # The lines are joined by newlines, so each one costs a character more.
    used = sum(len(line) + 1 for line in _lines(root, entries, shown=())) + 1
    used += len(_FOOTER)
    shown: set[str] = set()
    for entry in ranked:
        block = sum(len(line) + 1 for line in _symbol_lines(entry, full=False))
        if len(_header(total, 3, len(shown) + 1)) + used + block <= limit:
            shown.add(entry.path)
            used += block
    if not shown:
        return None
    lines = _lines(root, entries, shown=shown)
    return "\n".join([_header(total, 3, len(shown)), *lines, _FOOTER]), len(shown)


def _fit_tree(root: _Folder, total: int, limit: int) -> str:
    """Level 4: only the tree, its deepest and largest folders collapsed until it
    fits, and as a last resort cut short."""
    header = _header(total, 4)
    folders = [item for item in _walk(root) if isinstance(item, _Folder)]
    # The characters of each folder's lines, which shrink as folders in it are
    # collapsed. A folder comes after its parent, so go backwards.
    size: dict[str, int] = {}
    for folder in reversed(folders):
        own = [_folder_line(folder), *map(_file_line, folder.files)]
        inside = sum(size[child.path] for child in folder.folders)
        size[folder.path] = sum(len(line) + 1 for line in own) + inside
    used = len(header) + 1 + len(_FOOTER)
    used += sum(size[folder.path] for folder in root.folders)
    used += sum(len(_file_line(path)) + 1 for path in root.files)

    collapsed: set[str] = set()
    for folder in sorted(folders, key=lambda f: (-f.depth, -f.file_count, f.path)):
        if used <= limit:
            break
        saving = size[folder.path] - len(_collapsed_line(folder)) - 1
        if saving <= 0:
            continue
        collapsed.add(folder.path)
        used -= saving
        path = folder.path
        while path:
            size[path] -= saving
            path = path.rpartition("/")[0]

    # Each line, with the number of files it stands for.
    rows: list[tuple[str, int]] = []
    for item in _walk(root, collapsed):
        if isinstance(item, str):
            rows.append((_file_line(item), 1))
        elif item.path in collapsed:
            rows.append((_collapsed_line(item), item.file_count))
        else:
            rows.append((_folder_line(item), 0))
    if used <= limit:
        return "\n".join([header, *(line for line, _ in rows), _FOOTER])
    return _cut_tree(header, rows, total, limit)


def _cut_tree(header: str, rows: list[tuple[str, int]], total: int, limit: int) -> str:
    """Keep the first rows that fit, then a line that counts the files left out."""
    # The header, the line about the rest and the footer, with their newlines.
    fixed = len(header) + 2 + len(_FOOTER)
    kept = used = files = 0
    for number, (line, represented) in enumerate(rows):
        if fixed + used + len(_more(total - files)) <= limit:
            kept = number
        used += len(line) + 1
        files += represented
    shown = rows[:kept]
    # A folder line with nothing from the folder after it says nothing.
    while shown and shown[-1][1] == 0:
        shown.pop()
    hidden = total - sum(files for _, files in shown)
    return "\n".join([header, *(line for line, _ in shown), _more(hidden), _FOOTER])


def _lines(
    root: _Folder,
    entries: Mapping[str, FileEntry],
    *,
    full: bool = False,
    shown: Collection[str] | None = None,
) -> list[str]:
    """Return the tree's lines, with the files' notes and symbols.

    Only the files in shown get their symbols, or every file if it is None.
    full adds the signatures.
    """
    lines = []
    for item in _walk(root):
        if isinstance(item, _Folder):
            lines.append(_folder_line(item))
            continue
        entry = entries[item]
        lines.append(_file_line(item, entry.note))
        if shown is None or item in shown:
            lines += _symbol_lines(entry, full=full)
    return lines


def _header(files: int, level: int, shown: int = 0) -> str:
    text = f"Repository map: {count(files, 'file', 'files')}"
    if level == 3:
        text += f", symbols for {count(shown, 'file', 'files')}"
    if level >= 2:
        text += ", trimmed to fit"
    return text


def _folder_line(folder: _Folder) -> str:
    return f"{_INDENT * folder.depth}{_safe(folder.name)}/"


def _collapsed_line(folder: _Folder) -> str:
    return f"{_folder_line(folder)} … ({count(folder.file_count, 'file', 'files')})"


def _file_line(path: str, note: str = "") -> str:
    line = _INDENT * path.count("/") + _safe(_basename(path))
    return f"{line} ({note})" if note else line


def _more(hidden: int) -> str:
    return f"… {count(hidden, 'more file', 'more files')} not shown"


def _symbol_lines(entry: FileEntry, *, full: bool) -> list[str]:
    """Return the lines of a file's symbols, indented under the file's line."""
    language = _language(entry.path) or "python"
    class_word, function_word = _KEYWORDS[language]
    lines = []
    depth = entry.path.count("/") + 1
    stack = [(depth, symbol) for symbol in reversed(entry.symbols)]
    while stack:
        depth, symbol = stack.pop()
        word = class_word if symbol.kind == "class" else function_word
        text = f"{word} {symbol.name}"
        if full and symbol.signature:
            # A Go type's "struct" needs a space, unlike a parameter list.
            space = "" if symbol.signature.startswith("(") else " "
            text += space + symbol.signature
        if full and symbol.prefix:
            text = f"{symbol.prefix} {text}"
        lines.append(_INDENT * depth + text)
        stack += [(depth + 1, child) for child in reversed(symbol.children)]
    return lines
