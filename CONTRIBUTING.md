# Contributing to OpenClaw-BCI

## Getting Started

**Prerequisites:**

- Python 3.10+
- Node.js 20.19+ (vitest 4 requirement)
- Git

**Setup:**

```bash
git clone https://github.com/henrycashe26/OpenClaw-BCI.git
cd OpenClaw-BCI

# Install the Python signal processor
cd signal-processor && pip install -e ".[dev,train]"

# Install the TypeScript OpenClaw plugin
cd ../openclaw-plugin && npm install

# (Optional but recommended) install git pre-commit hooks
# so ruff + prettier + trailing whitespace checks run before every commit.
cd ..
pip install pre-commit
pre-commit install
```

If you skip the pre-commit install step, CI's lint job may fail on
issues that would have been caught locally. Rerun `pre-commit install`
any time a new `.pre-commit-config.yaml` hook is added.

## Development Workflow

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Make your changes.
3. Run the full test suite:
   ```bash
   make test
   ```
4. Commit with a clear, descriptive message.
5. Push your branch and open a pull request.

## Running Tests

| Command            | What it does                                      |
| ------------------ | ------------------------------------------------- |
| `make test`        | Runs all 481 tests across both Python and TypeScript (454 Python across 32 modules + 27 TypeScript) |
| `make test-python` | Runs only the Python signal-processor tests       |
| `make test-plugin` | Runs only the TypeScript OpenClaw plugin tests (vitest) |

Run the full suite before submitting a PR. If you changed only one component, running its individual test command during development is fine, but always run `make test` before pushing.

### Test markers

Python tests are organised with pytest markers so slow or environment-dependent tests can be skipped:

- **unit tests** (default) - fast, no I/O, no threading beyond mocks. Always run in CI.
- **`@pytest.mark.integration`** - end-to-end tests that start a real synthetic BrainFlow board. Slower. Still run in CI but excluded from benchmark runs.
- **`@pytest.mark.benchmark`** - performance benchmarks using `pytest-benchmark`. Excluded from CI by default (`pytest -m "not benchmark"`) so they don't slow the build.

To run everything including benchmarks:

```bash
cd signal-processor && python -m pytest tests/
```

To skip integration and benchmarks during fast local iteration:

```bash
cd signal-processor && python -m pytest tests/ -m "not integration and not benchmark"
```

## Code Style

### Python

- Use type hints on all function signatures and return types.
- Write docstrings on every public function and class.
- Use the `logging` module. Do not use `print()` for diagnostic output.
- Follow existing patterns for BrainFlow, FastAPI, NumPy, SciPy, Pydantic, and scikit-learn usage.

### TypeScript

- Strict mode must be enabled (`"strict": true` in `tsconfig.json`).
- Use proper types. Avoid `any`.
- Follow existing conventions in the plugin codebase.

## Reporting Issues

Use GitHub Issues. Include:

- **Steps to reproduce** the problem.
- **Expected behavior** vs. **actual behavior**.
- Python and Node.js versions.
- OS and architecture.
- **If BCI-related:** hardware model, firmware version, driver version, and BrainFlow board ID.

## Pull Request Process

- Describe what the PR changes and why.
- Include tests that cover new or modified behavior.
- Reference related issues (e.g., `Fixes #42`).
- Keep PRs focused. One logical change per PR.
- Ensure `make test` passes before requesting review.

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE). By submitting a contribution, you agree that your work will be licensed under the same terms.
