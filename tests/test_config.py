import pytest

from devloop.config import ConfigError, DevloopConfig, load_config

PYPROJECT = """\
[project]
name = "demo"

[tool.devloop]
{settings}
"""


def write_pyproject(repo, settings):
    (repo / "pyproject.toml").write_text(PYPROJECT.format(settings=settings))


def write_dotfile(repo, settings):
    (repo / ".devloop.toml").write_text(settings)


def test_defaults_without_config_files(tmp_path):
    assert load_config(tmp_path, None) == DevloopConfig(
        test_command=None, test_timeout=300, shell_timeout=120
    )


def test_pyproject_without_a_devloop_table_is_ignored(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    assert load_config(tmp_path, None) == DevloopConfig()


def test_tool_devloop_in_pyproject_is_read(tmp_path):
    write_pyproject(
        tmp_path,
        'test_command = "make test"\ntest_timeout = 60\nshell_timeout = 30.5',
    )
    assert load_config(tmp_path, None) == DevloopConfig(
        test_command="make test", test_timeout=60, shell_timeout=30.5
    )


def test_devloop_toml_is_read(tmp_path):
    write_dotfile(tmp_path, 'test_command = "tox"\ntest_timeout = 90\n')
    assert load_config(tmp_path, None) == DevloopConfig(
        test_command="tox", test_timeout=90
    )


def test_priority_is_option_then_pyproject_then_dotfile_then_defaults(tmp_path):
    write_dotfile(
        tmp_path, 'test_command = "from-dotfile"\ntest_timeout = 1\nshell_timeout = 2\n'
    )
    write_pyproject(tmp_path, 'test_command = "from-pyproject"\ntest_timeout = 10')

    assert load_config(tmp_path, None) == DevloopConfig(
        test_command="from-pyproject", test_timeout=10, shell_timeout=2
    )
    assert load_config(tmp_path, "from-option").test_command == "from-option"
    (tmp_path / "pyproject.toml").unlink()
    assert load_config(tmp_path, None).test_command == "from-dotfile"
    (tmp_path / ".devloop.toml").unlink()
    assert load_config(tmp_path, "from-option") == DevloopConfig(
        test_command="from-option"
    )


@pytest.mark.parametrize("name", ["pyproject.toml", ".devloop.toml"])
def test_invalid_toml_names_the_file(tmp_path, name):
    (tmp_path / name).write_text("[tool.devloop\ntest_timeout = 1\n")
    with pytest.raises(ConfigError, match="invalid TOML") as excinfo:
        load_config(tmp_path, None)
    assert name in str(excinfo.value)


def test_invalid_utf8_is_reported(tmp_path):
    (tmp_path / ".devloop.toml").write_bytes(b'test_command = "caf\xe9"\n')
    with pytest.raises(ConfigError, match=r"\.devloop\.toml"):
        load_config(tmp_path, None)


@pytest.mark.parametrize(
    "settings, key",
    [
        ('test_timeout = "abc"', "test_timeout"),
        ("test_timeout = -5", "test_timeout"),
        ("test_timeout = 0", "test_timeout"),
        ("test_timeout = true", "test_timeout"),
        ("test_timeout = inf", "test_timeout"),
        ("shell_timeout = 0.5", "shell_timeout"),
        ("shell_timeout = 601", "shell_timeout"),
        ("test_command = 3", "test_command"),
        ('test_command = "  "', "test_command"),
        ('test_comand = "typo"', "test_comand"),
    ],
)
@pytest.mark.parametrize("where", ["pyproject.toml", ".devloop.toml"])
def test_bad_values_name_the_file_and_key(tmp_path, settings, key, where):
    if where == "pyproject.toml":
        write_pyproject(tmp_path, settings)
    else:
        write_dotfile(tmp_path, settings)
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path, None)
    message = str(excinfo.value)
    assert where in message
    assert key in message


def test_tool_devloop_must_be_a_table(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool]\ndevloop = 3\n")
    with pytest.raises(ConfigError, match=r"pyproject\.toml.*must be a table"):
        load_config(tmp_path, None)


def test_empty_test_cmd_option_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="--test-cmd"):
        load_config(tmp_path, " ")


def test_unreadable_config_is_reported(tmp_path):
    (tmp_path / ".devloop.toml").mkdir()
    with pytest.raises(ConfigError, match=r"\.devloop\.toml: could not read it"):
        load_config(tmp_path, None)
