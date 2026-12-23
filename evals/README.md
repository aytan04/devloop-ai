# Evals

Small tasks built on `fixtures/sample_repo`, which `devloop eval run` gives the
agent one at a time, each in a fresh copy of the fixture, and grades
automatically.

```
devloop eval list                      # the tasks
devloop eval check-tasks               # check the tasks themselves, without a model
devloop eval run --repeats 3           # needs GEMINI_API_KEY
devloop eval run --variant default= --variant no-plan=--no-plan
devloop eval run --variant default= --variant no-nudge=--no-nudge  # measure the nudge
devloop eval compare A.json B.json     # two results files, task by task
devloop eval analyze RESULTS.json      # why runs failed, saved as RESULTS.analysis.md
devloop eval analyze RESULTS.json --all  # also passes that took twice the steps
```

## Layout

- `tasks/<id>.toml`: a task, named after its id. The schema, with what each
  check means, is `Task` and `Checks` in `devloop/evals/tasks.py`.
- `hidden/<id>/`: hidden tests. They are copied into the copy's `tests/` only
  after the other checks, and must all pass.
- `solutions/<id>.patch`: the reference solution, a diff against
  `fixtures/sample_repo` that `git apply` can apply. Fix and feature tasks
  need one; a question has a `reference_answer` instead.
- `results/`: what `devloop eval run` saves, ignored by git: a JSON file and a
  Markdown summary per run, and a folder with each run's transcript and, for
  failed runs, the working copy as the agent left it.

## Adding a task

1. Write `tasks/<id>.toml`. A fix prompt describes what the user sees, never
   the solution or the file.
2. Make the solution in a copy of the fixture and save `git diff` as
   `solutions/<id>.patch`, and add any hidden tests.
3. Run `devloop eval check-tasks --tasks <id>`: an untouched copy must fail the
   task, and the solution must pass it. `tests/test_eval_tasks.py` checks this
   for every task.
