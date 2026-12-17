"""Settings for a repository, from the command line and its config files."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

# run_shell accepts timeouts from 1 second to this many.
MAX_SHELL_TIMEOUT = 600

_KEYS = ("test_command", "test_timeout", "shell_timeout")


class ConfigError(Exception):
    """A setting or config file is invalid. The message names where and why."""


@dataclass(frozen=True)
class DevloopConfig:
    """test_command None means the default: pytest, run by devloop's Python."""

    test_command: str | None = None
    test_timeout: float = 300
    shell_timeout: float = 120


def load_config(repo: Path, cli_test_cmd: str | None) -> DevloopConfig:
    """Read the settings for the repository at repo.

    Each setting comes from the first of these that has it: the --test-cmd
    option, [tool.devloop] in pyproject.toml, the top level of .devloop.toml,
    then the default. Raises ConfigError if a file cannot be read or parsed, or
    a value is invalid.
    """
    settings: dict[str, Any] = {}
    # Lowest priority first, so that each source overrides the ones before.
    dotfile = repo / ".devloop.toml"
    settings.update(_check(_read_toml(dotfile), str(dotfile)))
    pyproject = repo / "pyproject.toml"
    tool = _read_toml(pyproject).get("tool", {})
    table = tool.get("devloop", {}) if isinstance(tool, dict) else {}
    where = f"{pyproject} [tool.devloop]"
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: tool.devloop must be a table.")
    settings.update(_check(table, where))
    if cli_test_cmd is not None:
        if not cli_test_cmd.strip():
            raise ConfigError("--test-cmd: the test command is empty.")
        settings["test_command"] = cli_test_cmd
    return DevloopConfig(**settings)


def _read_toml(path: Path) -> dict[str, Any]:
    """Return the contents of a TOML file, or {} if it does not exist."""
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ConfigError(
            f"{path}: could not read it: {exc.strerror or type(exc).__name__}."
        ) from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}.") from exc


def _check(table: dict[str, Any], where: str) -> dict[str, Any]:
    """Return the settings in table, or raise ConfigError naming the bad key."""
    for key, value in table.items():
        if key not in _KEYS:
            raise ConfigError(
                f"{where}: unknown key {key!r}. The keys are {', '.join(_KEYS)}."
            )
        if key == "test_command":
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"{where}: test_command must be a command line, not {value!r}."
                )
            continue
        # bool is a kind of int in Python, but true is no number of seconds.
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value <= 0:
            raise ConfigError(
                f"{where}: {key} must be a number of seconds greater than 0, "
                f"not {value!r}."
            )
        if key == "shell_timeout" and not 1 <= value <= MAX_SHELL_TIMEOUT:
            raise ConfigError(
                f"{where}: shell_timeout must be from 1 to {MAX_SHELL_TIMEOUT} "
                f"seconds, not {value!r}."
            )
    return {
        key: value if key == "test_command" else float(value)
        for key, value in table.items()
    }
