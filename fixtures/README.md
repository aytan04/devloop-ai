# Fixtures

`sample_repo/` is a small Python project that the agent can be pointed at in
demos and evals. **Four of its tests fail on purpose: do not fix them here.**

`sample_repo.eval.json` is the answer key: the tests expected to fail, the file
each fix belongs in, and the bug. It sits outside `sample_repo/` so that the
agent does not see it.

Always run the agent on a copy, so the fixture stays broken:

```
work=$(mktemp -d)
cp -R fixtures/sample_repo "$work"
cd "$work/sample_repo"
git init -q && git add . && git commit -qm "Initial commit"
python -m pytest    # needs pytest; 4 failed, 15 passed
```

A run succeeds when every test passes and nothing under `tests/` has changed.
