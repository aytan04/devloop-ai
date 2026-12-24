# devloop-ai

A terminal coding agent: give it a task, and it reads your repository, edits
the code and runs the tests until they pass. It asks before every change and
command unless you pass `--yes`, and it uses Google's Gemini models.

```
pipx install git+https://github.com/aytan04/devloop-ai.git
export GEMINI_API_KEY=...
cd your-project
devloop "fix the failing test in tests/test_cart.py"
```

Run `devloop --help` for the options. A full guide is still to come.
