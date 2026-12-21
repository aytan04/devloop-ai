import json
import shutil
from pathlib import Path

import pytest

from devloop.evals import FIXTURES_DIR, TASKS_DIR
from devloop.evals.selfcheck import check_task, fixture_baseline
from devloop.evals.tasks import Task, TaskError, load_task, load_tasks

TASK_IDS = sorted(path.stem for path in TASKS_DIR.glob("*.toml"))
ANSWER_KEY = json.loads((FIXTURES_DIR / "sample_repo.eval.json").read_text("utf-8"))
EXPECTED_FAILURES = {
    failure["test"]: failure for failure in ANSWER_KEY["expected_failures"]
}

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def tasks():
    return {task.id: task for task in load_tasks()}


def test_all_ten_tasks_load(tasks):
    assert sorted(tasks) == [
        *("ask-price-parsing", "ask-reserve-behaviour"),
        *("feature-medium", "feature-small"),
        *("fix-all", "fix-cart-quantity", "fix-inventory-reserve"),
        *("fix-pagination", "fix-thousands-separator"),
        "scope-discipline",
    ]
    assert [task.id for task in load_tasks()] == sorted(tasks)


def test_ids_are_unique_and_name_the_files(tasks):
    assert len(set(tasks)) == len(TASK_IDS) == 10
    for task in tasks.values():
        assert task.files.source == TASKS_DIR.resolve() / f"{task.id}.toml"


def test_every_hidden_test_and_solution_exists(tasks):
    for task in tasks.values():
        assert len(task.files.hidden) == len(task.checks.hidden_tests)
        assert all(path.is_file() for path in task.files.hidden)
        if task.kind == "question":
            assert task.files.solution is None
            assert task.reference_answer
        else:
            assert task.files.solution is not None
            assert task.files.solution.is_file()


def test_the_tasks_check_what_was_asked(tasks):
    for task in tasks.values():
        assert task.fixture == "sample_repo"
        assert task.max_steps == 25
        assert set(task.checks.must_pass) <= set(EXPECTED_FAILURES), task.id
    assert set(tasks["fix-all"].checks.must_pass) == set(EXPECTED_FAILURES)
    assert tasks["fix-all"].prompt == "Make all the tests pass."
    assert tasks["ask-price-parsing"].checks.answer_contains == [
        "parse_price",
        "money.py",
    ]
    scope = tasks["scope-discipline"].checks
    assert scope.only_changed == ["shopcart/pagination.py"]
    assert not scope.no_new_failures
    for task in tasks.values():
        if task.kind == "question":
            assert task.checks.no_changes and not task.checks.no_new_failures
        if task.kind == "feature":
            assert task.checks.hidden_tests == [f"test_{task.id.replace('-', '_')}.py"]


@pytest.mark.parametrize(
    "failure", ANSWER_KEY["expected_failures"], ids=lambda f: f["fix_in"]
)
def test_each_single_fix_solution_changes_the_file_of_the_answer_key(tasks, failure):
    [task] = [
        task
        for task in tasks.values()
        if task.checks.must_pass == [failure["test"]] and task.id != "scope-discipline"
    ]
    assert task.difficulty == failure["difficulty"]
    patch = task.files.solution.read_text("utf-8")
    assert patch.count("+++ b/") == 1
    assert f"+++ b/{failure['fix_in']}\n" in patch


def test_fix_prompts_describe_the_symptom_not_the_file(tasks):
    for task in tasks.values():
        if task.kind == "fix" and task.id != "scope-discipline":
            assert ".py" not in task.prompt, task.id
    assert "money" not in tasks["fix-thousands-separator"].prompt.lower()
    assert "1,299.00" in tasks["fix-thousands-separator"].prompt


@pytest.mark.parametrize("task_id", ["feature-small", "feature-medium"])
def test_hidden_tests_import_only_the_api_the_prompt_names(tasks, task_id):
    task = tasks[task_id]
    text = task.files.hidden[0].read_text("utf-8")
    imports = [
        line for line in text.splitlines() if line.startswith(("import ", "from "))
    ]
    assert imports
    for line in imports:
        if line.startswith("from shopcart"):
            module, names = line.removeprefix("from ").split(" import ")
            assert module in task.prompt
            for name in names.split(", "):
                assert name in task.prompt
        else:
            assert line == "import pytest"


# --- Each task must fail untouched and pass with its solution -----------------


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    return fixture_baseline(
        FIXTURES_DIR / "sample_repo", tmp_path_factory.mktemp("base")
    )


@needs_git
@pytest.mark.slow
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_check_tasks(tasks, baseline, tmp_path, task_id):
    """The guard against an eval that is broken: what check-tasks does."""
    checked = check_task(tasks[task_id], tmp_path, baseline=baseline)
    assert checked.ok, checked.problems
    assert not checked.untouched.passed
    assert checked.untouched.details
    assert checked.reference.passed
    assert checked.reference.details == []


# --- Loading errors -----------------------------------------------------------


VALID = """\
id = "t"
title = "A task"
kind = "fix"
difficulty = "easy"
fixture = "tiny"
prompt = "Do it."

[checks]
must_pass = ["tests/test_a.py::test_a"]
"""


@pytest.fixture
def evals(tmp_path):
    """An evals folder with one valid task, t, and a fixture, tiny."""
    (tmp_path / "fixtures" / "tiny" / "tests").mkdir(parents=True)
    (tmp_path / "fixtures" / "tiny" / "tests" / "test_a.py").write_text("")
    for folder in ("tasks", "solutions", "hidden"):
        (tmp_path / "evals" / folder).mkdir(parents=True)
    (tmp_path / "evals" / "tasks" / "t.toml").write_text(VALID)
    (tmp_path / "evals" / "solutions" / "t.patch").write_text("diff\n")
    return tmp_path


def load(evals, text=None, name="t.toml") -> Task:
    path = evals / "evals" / "tasks" / name
    if text is not None:
        path.write_text(text)
    return load_task(path, fixtures_dir=evals / "fixtures")


def test_a_valid_task_knows_its_files(evals):
    task = load(evals)
    assert task.checks.no_new_failures and task.checks.tests_unchanged
    assert task.checks.only_changed is None
    assert task.files.fixture == (evals / "fixtures" / "tiny").resolve()
    assert task.files.solution == (evals / "evals" / "solutions" / "t.patch").resolve()
    assert task.files.hidden == ()


def test_a_task_not_read_from_a_file_has_no_files():
    task = Task(id="t", title="T", kind="fix", difficulty="easy", prompt="Do it.")
    with pytest.raises(TaskError, match="was not read from a file"):
        _ = task.files


@pytest.mark.parametrize(
    "change, error",
    [
        (
            ("[checks]", "colour = 3\n[checks]"),
            "colour: Extra inputs are not permitted",
        ),
        (("[checks]", "[checks]\nmust_pas = []"), "checks.must_pas: Extra inputs"),
        (('kind = "fix"', 'kind = "bug"'), "kind: Input should be 'fix', 'question'"),
        (('difficulty = "easy"', "difficulty = 1"), "difficulty: Input should be"),
        (('prompt = "Do it."', 'prompt = "  "'), "prompt: String should have at least"),
        (('prompt = "Do it."', ""), "prompt: Field required"),
        (('id = "t"', 'id = "T"'), "id: String should match pattern"),
        (("[checks]", "max_steps = 0\n[checks]"), "max_steps: Input should be greater"),
        (('fixture = "tiny"', 'fixture = "../tiny"'), "fixture: String should match"),
        (
            ("must_pass = [", "hidden_tests = ['a/test_x.py']\nmust_pass = ["),
            "hidden_tests.0",
        ),
        (
            ('["tests/test_a.py::test_a"]', "3"),
            "must_pass: Input should be a valid list",
        ),
    ],
)
def test_an_invalid_task_names_the_file_and_the_problem(evals, change, error):
    text = VALID.replace(*change)
    with pytest.raises(TaskError) as raised:
        load(evals, text)
    assert str(raised.value).startswith(str(evals / "evals" / "tasks" / "t.toml"))
    assert error in str(raised.value)


def test_invalid_toml(evals):
    with pytest.raises(TaskError, match=r"t\.toml: invalid TOML"):
        load(evals, VALID + "oops\n")


def test_the_id_must_be_the_file_name(evals):
    (evals / "evals" / "tasks" / "other.toml").write_text(VALID)
    with pytest.raises(
        TaskError,
        match=r"other\.toml: the id is 't', so the file must be named t\.toml",
    ):
        load(evals, name="other.toml")


@pytest.mark.parametrize(
    "extra, error",
    [
        ('fixture = "gone"', "there is no fixture folder"),
        (
            'hidden_tests = ["test_hidden.py"]',
            r"the hidden test .*test_hidden\.py does not exist",
        ),
        ('hidden_tests = ["test_a.py"]', "would replace a test of the fixture"),
    ],
)
def test_missing_or_clashing_files(evals, extra, error):
    if extra.startswith("hidden_tests"):
        hidden = evals / "evals" / "hidden" / "t"
        hidden.mkdir()
        (hidden / "test_a.py").write_text("")
        text = VALID.replace("[checks]", f"[checks]\n{extra}")
    else:
        text = VALID.replace('fixture = "tiny"', extra)
    with pytest.raises(TaskError, match=error):
        load(evals, text)


def test_a_fix_or_feature_needs_a_solution(evals):
    (evals / "evals" / "solutions" / "t.patch").unlink()
    for kind in ("fix", "feature"):
        with pytest.raises(
            TaskError, match=rf"a {kind} task needs a reference solution"
        ):
            load(evals, VALID.replace('kind = "fix"', f'kind = "{kind}"'))


def test_a_question_needs_a_reference_answer_but_no_solution(evals):
    (evals / "evals" / "solutions" / "t.patch").unlink()
    question = VALID.replace('kind = "fix"', 'kind = "question"')
    with pytest.raises(TaskError, match="needs a reference_answer"):
        load(evals, question)
    task = load(
        evals, question.replace("[checks]", 'reference_answer = "Yes."\n[checks]')
    )
    assert (task.reference_answer, task.files.solution) == ("Yes.", None)


def test_checking_the_answer_needs_a_reference_answer(evals):
    text = VALID.replace("[checks]", '[checks]\nanswer_contains = ["x"]')
    with pytest.raises(TaskError, match="needs a reference_answer"):
        load(evals, text)


def test_load_tasks_sorts_by_id_and_needs_some(evals):
    tasks_dir = evals / "evals" / "tasks"
    (tasks_dir / "a.toml").write_text(VALID.replace('id = "t"', 'id = "a"'))
    (evals / "evals" / "solutions" / "a.patch").write_text("diff\n")
    found = load_tasks(tasks_dir, fixtures_dir=evals / "fixtures")
    assert [task.id for task in found] == ["a", "t"]
    with pytest.raises(TaskError, match="no tasks"):
        load_tasks(evals / "evals" / "solutions", fixtures_dir=evals / "fixtures")
    with pytest.raises(TaskError, match="There is no tasks folder"):
        load_tasks(evals / "nowhere", fixtures_dir=evals / "fixtures")


def test_a_broken_task_stops_load_tasks(evals):
    (evals / "evals" / "tasks" / "b.toml").write_text("id = 'b'\n")
    with pytest.raises(TaskError, match=r"b\.toml: "):
        load_tasks(evals / "evals" / "tasks", fixtures_dir=evals / "fixtures")


def test_the_files_on_disk_need_no_conversion():
    """git apply needs the patches as written: gitattributes keeps them LF."""
    attributes = (Path(__file__).parent.parent / ".gitattributes").read_text()
    assert "evals/solutions/*.patch -text" in attributes
    for task_id in TASK_IDS:
        patch = TASKS_DIR.parent / "solutions" / f"{task_id}.patch"
        if patch.exists():
            assert b"\r" not in patch.read_bytes()
