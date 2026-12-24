"""Check that a built wheel holds the devloop package and its metadata only.

Usage: python scripts/check_wheel.py [WHEEL_OR_DIST_DIR]   (default: dist/)

It fails if the wheel has files outside devloop/ and its .dist-info folder
(like tests, fixtures, evals, .agent or eval results), compiled files, or if
a .py file of the devloop package in this checkout is missing from it.
"""

import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
FORBIDDEN_PARTS = {"tests", "fixtures", "evals", ".agent", "results", "__pycache__"}


def find_wheel(target: Path) -> Path:
    if target.is_file():
        return target
    wheels = sorted(target.glob("devloop_ai-*.whl"))
    if len(wheels) != 1:
        found = ", ".join(w.name for w in wheels) or "none"
        sys.exit(f"Expected one devloop_ai wheel in {target}, found: {found}")
    return wheels[0]


def problems(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        dist_infos = {name.split("/")[0] for name in names if ".dist-info/" in name}
        if len(dist_infos) != 1:
            return [f"expected one .dist-info folder, found {sorted(dist_infos)}"]
        [dist_info] = dist_infos
        found = []
        for name in names:
            top, *rest = name.split("/")
            if top not in ("devloop", dist_info):
                found.append(f"not part of the package: {name}")
            # The package's own evals subpackage is code, so only its parts
            # below devloop/evals/ are checked, not the name itself.
            parts = set(rest[1:] if name.startswith("devloop/evals/") else rest)
            if top == "devloop" and parts & FORBIDDEN_PARTS:
                found.append(f"not code: {name}")
            if name.endswith((".pyc", ".pyo")):
                found.append(f"compiled file: {name}")
        expected = {
            path.relative_to(PROJECT).as_posix()
            for path in (PROJECT / "devloop").rglob("*.py")
            if "__pycache__" not in path.parts
        }
        missing = sorted(expected - set(names))
        found += [f"missing from the wheel: {name}" for name in missing]
        required_files = ("METADATA", "WHEEL", "RECORD", "entry_points.txt")
        for required in (*required_files, "licenses/LICENSE"):
            if f"{dist_info}/{required}" not in names:
                found.append(f"missing metadata: {dist_info}/{required}")
        def read(name: str) -> str:
            path = f"{dist_info}/{name}"
            return archive.read(path).decode() if path in names else ""

        if "devloop = devloop.cli:main" not in read("entry_points.txt"):
            found.append("the devloop console script is missing from entry_points.txt")
        if "License-Expression: MIT" not in read("METADATA"):
            found.append("METADATA has no License-Expression: MIT")
    return found


def main() -> None:
    wheel = find_wheel(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "dist")
    found = problems(wheel)
    with zipfile.ZipFile(wheel) as archive:
        count = len(archive.namelist())
    if found:
        print(f"{wheel.name}: {len(found)} problem(s)")
        for problem in found:
            print(f"  {problem}")
        sys.exit(1)
    print(f"{wheel.name}: OK, {count} files, only devloop/ and its metadata")


if __name__ == "__main__":
    main()
