import warnings
from pathlib import Path

import pytest

from devloop import read_tools, repomap
from devloop.repomap import (
    RepoMap,
    Symbol,
    build_repo_map,
    estimate_tokens,
    extract_symbols,
)
from devloop.workspace import Workspace

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"
SNAPSHOTS = Path(__file__).parent / "snapshots"
FOOTER = "Use list_files and search to see more."


def make_repo(root, files):
    """Write files, given as text or bytes by path, into root. Returns its workspace."""
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    return Workspace(root)


@pytest.fixture
def build(tmp_path):
    """Map a new repo with the given files. The budget is large unless given."""
    repos = iter(range(100))

    def build(files, **options):
        options.setdefault("budget_tokens", 10_000)
        workspace = make_repo(tmp_path / f"repo{next(repos)}", files)
        return build_repo_map(workspace, **options)

    return build


def lines(*lines):
    return "\n".join(lines)


# --- Python -------------------------------------------------------------------

SHOP = '''\
"""Prices. SECRET_DOCSTRING"""

import dataclasses
from dataclasses import dataclass

# SECRET_COMMENT


@dataclass(frozen=True)
class Item:
    """SECRET_DOCSTRING"""

    def __init__(self, name, price, qty=1) -> Decimal:
        """SECRET_DOCSTRING"""

    @property
    def total(self) -> int:
        return self.price * self.qty  # SECRET_COMMENT

    @staticmethod
    def parse(text, /, sep="SECRET_STRING", *, strict=True): ...

    @classmethod
    def load(cls, *paths, **options) -> "Item": ...

    def _private(self): ...

    def __repr__(self): ...

    class Meta:
        def describe(self) -> str: ...

        class TooDeep:
            def hidden(self): ...


@dataclasses.dataclass
class Point:
    x: int


async def fetch(url, *, timeout=10.0, retries) -> bytes: ...


def configure(values=[1000, 2000, 3000, 4000, 5000, 6000], flag=None): ...


def mode() -> Literal["SECRET_STRING", f"{SECRET_STRING}"]: ...


def forward() -> "dict[str, Item]": ...


def prose() -> "SECRET_STRING, not code": ...


def wordy() -> "SECRET_STRING or SECRET_STRING": ...


def either() -> "Item | None": ...


def _helper(): ...


class _Private:
    def method(self): ...
'''


def test_python_signatures_decorators_and_members(build):
    assert build({"shop.py": SHOP}).text == lines(
        "Repository map: 1 file",
        "shop.py",
        "  @dataclass class Item",
        "    def __init__(self, name, price, qty=1) -> Decimal",
        "    @property def total(self) -> int",
        "    @staticmethod def parse(text, /, sep='…', *, strict=True)",
        "    @classmethod def load(cls, *paths, **options) -> Item",
        "    class Meta",
        "      def describe(self) -> str",
        "  @dataclass class Point",
        "  async def fetch(url, *, timeout=10.0, retries) -> bytes",
        "  def configure(values=[1000, 2000, 3000, 4000, 5000…, flag=None)",
        "  def mode() -> Literal['…', '…']",
        "  def forward() -> dict[str, Item]",
        # Prose in quotes can parse as Python, but it is not a type.
        "  def prose() -> '…'",
        "  def wordy() -> '…'",
        "  def either() -> Item | None",
    )


def test_python_symbols_keep_their_kind_line_and_members(tmp_path):
    path = tmp_path / "shop.py"
    path.write_text(SHOP, encoding="utf-8")
    entry = extract_symbols(path, "src/shop.py")

    assert (entry.path, entry.note) == ("src/shop.py", "")
    item, point, fetch, configure, *_ = entry.symbols
    assert (item.kind, item.name, item.signature) == ("class", "Item", "")
    assert (item.line, item.prefix, point.prefix) == (10, "@dataclass", "@dataclass")
    # Private methods are left out, but not __init__, and only one level of
    # classes inside classes is shown.
    assert [(child.kind, child.name, child.line) for child in item.children] == [
        ("method", "__init__", 13),
        ("method", "total", 17),
        ("method", "parse", 21),
        ("method", "load", 24),
        ("class", "Meta", 30),
    ]
    assert item.children[-1].children == (
        Symbol("method", "describe", "(self) -> str", 31),
    )
    assert fetch == Symbol(
        "function", "fetch", "(url, *, timeout=10.0, retries) -> bytes", 42, (), "async"
    )
    # Each default is cut to 30 characters.
    assert configure.signature == "(values=[1000, 2000, 3000, 4000, 5000…, flag=None)"
    assert len("[1000, 2000, 3000, 4000, 5000…") == 30


def test_docstrings_comments_and_strings_never_appear(build):
    script = 'const s = "SECRET_STRING";\nexport function f(a = `SECRET_STRING`) {}\n'
    text = build({"shop.py": SHOP, "app.js": script}).text
    assert "function f(a = '…')" in text
    assert "SECRET" not in text


def test_files_that_cannot_be_parsed_are_noted(build):
    result = build(
        {
            "bad_name.py": b"def caf\xe9():\n    pass\n",
            "binary.py": b"\0\x01\x02 def hidden(): pass\n",
            "broken.py": "def broken(:\n",
            "deep.py": "x = " + "(" * 300 + ")" * 300 + "\n",
            "huge.py": "x = 1\n" * 200_000,
            "latin1.py": b"# caf\xe9\ndef ok():\n    pass\n",
            "notes.txt": "def not_python(): pass\n",
        }
    )
    assert result.text == lines(
        "Repository map: 7 files",
        "bad_name.py (could not parse)",
        "binary.py (binary)",
        "broken.py (could not parse)",
        "deep.py (could not parse)",
        "huge.py (too large)",
        "latin1.py",
        "  def ok()",
        "notes.txt",
    )
    assert result.files_with_symbols == 1


def test_a_file_that_cannot_be_read_is_noted(tmp_path):
    assert extract_symbols(tmp_path, "folder.py").note == "could not read"


def test_a_byte_order_mark_is_skipped(build):
    assert build({"bom.py": "\ufeffdef ok(): pass\n"}).text.endswith("\n  def ok()")


def test_python_warnings_are_not_shown(build):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = build({"esc.py": 'PATTERN = "\\d+"\ndef ok(): pass\n'}).text
    assert text.endswith("esc.py\n  def ok()")


def test_unsafe_file_names_are_sanitised(build):
    long_name = "x" * 125 + ".py"
    text = build({"a```b\u2028c\x85d.py": "def f(): pass\n", long_name: ""}).text
    assert text.split("\n") == [
        "Repository map: 2 files",
        "a'''b?c?d.py",
        "  def f()",
        "x" * 119 + "…",
    ]
    # Nothing in the text starts a line of its own, either.
    assert text.splitlines() == text.split("\n")


# --- JS/TS and Go -------------------------------------------------------------

SCRIPT = """\
import x from "y";

// function commented(a) {}
/*
function inBlockComment(b) {}
*/
export function exported(a, b = "SECRET_STRING") {
  return `
function inTemplate(c) {}
`;
}

async function loader(url) {}

function* walk(tree) {}

export default function () {}

export class Cart extends Base {}

class Plain {}

export const total = (items, rate = 2) => items.length * rate;

const notArrow = (a + b) * 2;

export const handler = async (event) => {};

const _private = () => {};

function _hidden() {}
"""

TYPESCRIPT = """\
export interface Shape { area(): number }
export function area(shape: Shape): number {
  return shape.area();
}
export const scale = <T,>(value: T, by: number): T => value;
export abstract class Base {}
export default class {}
export function multi(
  first: string,
  second = 'x',
): Promise<void> {
}
"""

GO = """\
package shop

// func Commented() {}

type Cart struct {
	items []Item
}

type Pricer interface {
	Price() int
}

type ID int

func NewCart() *Cart { return &Cart{} }

func (c *Cart) Add(item Item, qty int) error {
	return nil
}

func (Cart) Total() (int, error) { return 0, nil }

func Map[T, U any](xs []T, f func(T) U) []U { return nil }

func (s *Stack[T]) Push(v T) {}

func _private() {}

var s = `
func InRawString() {}
`
"""


def test_js_and_ts_functions_and_classes(build):
    assert build({"mod.js": SCRIPT, "shapes.ts": TYPESCRIPT}).text == lines(
        "Repository map: 2 files",
        "mod.js",
        '  function exported(a, b = "…")',
        "  function loader(url)",
        "  function walk(tree)",
        "  function default()",
        "  class Cart",
        "  class Plain",
        "  function total(items, rate = 2)",
        "  function handler(event)",
        "shapes.ts",
        "  function area(shape: Shape): number",
        "  function scale(value: T, by: number): T",
        "  class Base",
        "  class default",
        "  function multi(first: string, second = '…'): Promise<void>",
    )


def test_go_types_functions_and_methods(build):
    assert build({"shop.go": GO}).text == lines(
        "Repository map: 1 file",
        "shop.go",
        "  type Cart struct",
        "  type Pricer interface",
        "  func NewCart() *Cart",
        "  func Cart.Add(item Item, qty int) error",
        "  func Cart.Total() (int, error)",
        "  func Map(xs []T, f func(T) U) []U",
        "  func Stack.Push(v T)",
    )


def test_scanned_symbols_have_their_line_numbers(tmp_path):
    path = tmp_path / "shop.go"
    path.write_text(GO, encoding="utf-8")
    symbols = extract_symbols(path, "shop.go").symbols
    assert [(symbol.kind, symbol.line) for symbol in symbols[:4]] == [
        ("class", 5),
        ("class", 9),
        ("function", 15),
        ("method", 17),
    ]


# --- Files --------------------------------------------------------------------


def test_the_map_lists_the_files_the_agent_sees(build):
    # This .git is not a real repo, so git fails and the folders are walked.
    result = build(
        {
            ".gitignore": "*.log\nbuild/\n",
            "app.py": "def main(): ...\n",
            "debug.log": "",
            "build/out.py": "def built(): ...\n",
            ".venv/lib/site.py": "def site(): ...\n",
            "node_modules/lib/index.js": "function nm() {}\n",
            "src/__pycache__/app.cpython-312.pyc": "",
            ".git/config": "",
        }
    )
    assert result.text == lines(
        "Repository map: 2 files", ".gitignore", "app.py", "  def main()"
    )


def test_the_listing_is_the_one_the_read_tools_use():
    assert repomap.iter_files is read_tools.iter_files
    assert read_tools._iter_files is read_tools.iter_files


def test_folders_come_first_then_files_alphabetically(build):
    text = build(
        {"b.py": "", "README.md": "", "a/z.py": "", "Z/a.py": "", "a/b/c.py": ""}
    ).text
    assert text == lines(
        "Repository map: 5 files",
        "a/",
        "  b/",
        "    c.py",
        "  z.py",
        "Z/",
        "  a.py",
        "b.py",
        "README.md",
    )


def test_an_empty_repo(tmp_path):
    result = build_repo_map(make_repo(tmp_path / "repo", {}))
    text = "Repository map: the repository has no files yet."
    assert result == RepoMap(text, 0, 0, 1, estimate_tokens(text))


def test_estimate_tokens():
    assert [estimate_tokens("x" * n) for n in (0, 1, 4, 5, 8)] == [0, 1, 1, 2, 2]


# --- Budget -------------------------------------------------------------------

LEVELS = {
    "shop/cart.py": (
        "class Cart:\n"
        "    def add(self, item, quantity=1) -> None: ...\n"
        "    def total(self) -> int: ...\n"
    ),
    "shop/money.py": (
        "def parse_price(text: str) -> int: ...\n"
        "def format_price(cents: int) -> str: ...\n"
    ),
    "tests/test_cart.py": "def test_add(): ...\n",
    "README.md": "# Shop\n",
}

LEVEL_4 = lines(
    "Repository map: 4 files, trimmed to fit",
    "shop/",
    "  cart.py",
    "  money.py",
    "tests/",
    "  test_cart.py",
    "README.md",
    FOOTER,
)


def test_each_level_fits_its_budget(build):
    level_1 = build(LEVELS)
    assert level_1.text == lines(
        "Repository map: 4 files",
        "shop/",
        "  cart.py",
        "    class Cart",
        "      def add(self, item, quantity=1) -> None",
        "      def total(self) -> int",
        "  money.py",
        "    def parse_price(text) -> int",
        "    def format_price(cents) -> str",
        "tests/",
        "  test_cart.py",
        "    def test_add()",
        "README.md",
    )
    assert (level_1.level, level_1.files_total, level_1.files_with_symbols) == (1, 4, 3)

    budget = level_1.est_tokens - 1
    level_2 = build(LEVELS, budget_tokens=budget)
    assert level_2.level == 2
    assert level_2.est_tokens <= budget
    assert level_2.text.split("\n")[0] == "Repository map: 4 files, trimmed to fit"
    assert "      def total\n" in level_2.text
    assert "(" not in level_2.text
    assert FOOTER not in level_2.text

    budget = level_2.est_tokens - 1
    level_3 = build(LEVELS, budget_tokens=budget)
    assert (level_3.level, level_3.files_with_symbols) == (3, 1)
    assert level_3.est_tokens <= budget
    first, *_, last = level_3.text.split("\n")
    assert first == "Repository map: 4 files, symbols for 1 file, trimmed to fit"
    assert last == FOOTER
    # Cart's symbols are longer than the room left, so money.py's come next.
    assert "  money.py\n    def parse_price\n    def format_price\n" in level_3.text

    budget = estimate_tokens(LEVEL_4)
    level_4 = build(LEVELS, budget_tokens=budget)
    assert (level_4.level, level_4.text, level_4.files_with_symbols) == (4, LEVEL_4, 0)
    assert level_4.est_tokens <= budget


def test_level_3_shows_the_symbols_of_files_that_match_the_task_first(build):
    files = {
        "billing.py": "def charge(): ...\ndef refund(): ...\ndef invoice(): ...\n",
        "pricing.py": "def apply_discount(): ...\n",
        "shipping.py": "def ship(): ...\ndef track(): ...\ndef label(): ...\n",
        "stock.py": "def reserve(): ...\ndef release(): ...\ndef restock(): ...\n",
    }
    expected = lines(
        "Repository map: 4 files, symbols for 1 file, trimmed to fit",
        "billing.py",
        "pricing.py",
        "  def apply_discount",
        "shipping.py",
        "stock.py",
        FOOTER,
    )
    # "discounts" finds apply_discount: words are compared without a final "s".
    result = build(
        files,
        task="Fix the discounts for big orders",
        budget_tokens=estimate_tokens(expected),
    )
    assert result.text == expected
    assert (result.level, result.files_with_symbols) == (3, 1)


def test_test_files_rank_below_source_files(build):
    padding = "".join(f"def helper_{n}(): ...\n" for n in range(8))
    files = {
        # A test file by its name, which comes first in the tree.
        "a_test.py": "def apply_discount(): ...\n",
        "discount.py": "def apply_discount(): ...\n",
        "util.py": padding,
    }
    expected = lines(
        "Repository map: 3 files, symbols for 1 file, trimmed to fit",
        "a_test.py",
        "discount.py",
        "  def apply_discount",
        "util.py",
        FOOTER,
    )
    result = build(files, task="discount", budget_tokens=estimate_tokens(expected))
    assert result.text == expected


def test_deepest_folders_are_collapsed_first(build):
    files = {f"src/deep/nested/n{n:02}.py": "" for n in range(30)}
    files |= {f"src/top{n}.py": "" for n in range(3)} | {"README.md": ""}
    expected = lines(
        "Repository map: 34 files, trimmed to fit",
        "src/",
        "  deep/",
        "    nested/ … (30 files)",
        "  top0.py",
        "  top1.py",
        "  top2.py",
        "README.md",
        FOOTER,
    )
    result = build(files, budget_tokens=estimate_tokens(expected))
    assert (result.level, result.text) == (4, expected)


def test_larger_folders_are_collapsed_first(build):
    files = {f"lib/big/b{n:02}.py": "" for n in range(20)}
    files |= {f"lib/small/s{n}.py": "" for n in range(5)}
    expected = lines(
        "Repository map: 25 files, trimmed to fit",
        "lib/",
        "  big/ … (20 files)",
        "  small/",
        *(f"    s{n}.py" for n in range(5)),
        FOOTER,
    )
    result = build(files, budget_tokens=estimate_tokens(expected))
    assert result.text == expected


def test_the_tree_is_cut_as_a_last_resort(build):
    result = build({f"file{n:03}.py": "" for n in range(200)}, budget_tokens=40)
    first, *shown, more, last = result.text.split("\n")
    assert result.level == 4
    assert result.est_tokens <= 40
    assert first == "Repository map: 200 files, trimmed to fit"
    assert shown == ["file000.py", "file001.py", "file002.py", "file003.py"]
    assert more == "… 196 more files not shown"
    assert last == FOOTER


def test_a_cut_does_not_end_with_an_empty_folder(build):
    # Collapsing a folder with one short file would make it longer.
    result = build({f"d{n}/x.py": "" for n in range(30)}, budget_tokens=30)
    assert result.text == lines(
        "Repository map: 30 files, trimmed to fit",
        "d0/",
        "  x.py",
        "… 29 more files not shown",
        FOOTER,
    )
    assert result.est_tokens <= 30


def test_the_shortest_map_is_returned_when_nothing_fits(build):
    result = build({"a.py": "", "b/c.py": ""}, budget_tokens=1)
    assert result.text == lines(
        "Repository map: 2 files, trimmed to fit", "… 2 more files not shown", FOOTER
    )


# --- Limits -------------------------------------------------------------------

MODULES = {f"m{n}.py": f"def f{n}(): ...\n" for n in range(5)}


def test_parsing_stops_at_the_time_limit(tmp_path, monkeypatch):
    workspace = make_repo(tmp_path / "repo", MODULES)
    now = 0.0
    parse = repomap.extract_symbols

    def slow_parse(path, rel):
        nonlocal now
        now += 2.0
        return parse(path, rel)

    monkeypatch.setattr(repomap, "extract_symbols", slow_parse)
    result = build_repo_map(workspace, time_limit_s=3.0, clock=lambda: now)
    assert result.text == lines(
        "Repository map: 5 files",
        "m0.py",
        "  def f0()",
        "m1.py",
        "  def f1()",
        "m2.py (skipped: time limit)",
        "m3.py (skipped: time limit)",
        "m4.py (skipped: time limit)",
    )


def test_at_most_max_files_parsed_are_parsed(build):
    assert build(MODULES, max_files_parsed=1).text == lines(
        "Repository map: 5 files",
        "m0.py",
        "  def f0()",
        *(f"m{n}.py (skipped: file limit)" for n in range(1, 5)),
    )


def test_the_most_relevant_files_are_parsed_first(build):
    names = ("alpha", "beta", "delta", "gamma")
    files = {f"{name}.py": f"def {name}_total(): ...\n" for name in names}
    files["tests/test_delta.py"] = "def test_delta(): ...\n"
    assert build(files, task="Fix delta", max_files_parsed=2).text == lines(
        "Repository map: 5 files",
        "tests/",
        "  test_delta.py",
        "    def test_delta()",
        "alpha.py (skipped: file limit)",
        "beta.py (skipped: file limit)",
        "delta.py",
        "  def delta_total()",
        "gamma.py (skipped: file limit)",
    )


# --- Determinism --------------------------------------------------------------


def test_the_same_files_and_task_always_give_the_same_map(tmp_path, monkeypatch):
    files = {
        "b/z.py": "def zeta(): ...\ndef zeta_two(): ...\ndef zeta_three(): ...\n",
        "a.py": "class Alpha:\n    def go(self): ...\n    def stop(self): ...\n",
        "B.md": "",
        "b/y.js": "export function why() {}\nexport function whyNot() {}\n",
        "c.py": "def gamma(): ...\ndef gamma_two(): ...\ndef gamma_three(): ...\n",
        "tests/test_a.py": "def test_alpha(): ...\ndef test_alpha_again(): ...\n",
    }

    def build(name, files):
        workspace = make_repo(tmp_path / name, files)
        return build_repo_map(workspace, task="alpha", budget_tokens=60)

    first = build("one", files)
    # Level 3 picks files by relevance, and by path when that is equal.
    assert (first.level, first.files_with_symbols) == (3, 2)
    assert build("one", files) == first
    # Files written in the other order, so a folder may list them differently.
    assert build("two", dict(reversed(files.items()))) == first
    listing = repomap.iter_files
    monkeypatch.setattr(repomap, "iter_files", lambda *args: listing(*args)[::-1])
    assert build("one", files) == first


def test_snapshot_of_the_sample_repo():
    """To accept a changed map, delete the snapshot and run the tests twice."""
    workspace = Workspace(SAMPLE_REPO)
    text = build_repo_map(workspace, task="Make all the tests pass").text
    path = SNAPSHOTS / "repomap_sample_repo.txt"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
        pytest.fail(f"Created the missing snapshot {path}. Check it and commit it.")
    assert text == path.read_text(encoding="utf-8")
