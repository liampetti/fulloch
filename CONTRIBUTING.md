# Contributing to Fulloch

Thank you for your interest in contributing to Fulloch! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Set up the development environment. For CPU-only development on Linux,
   install the CPU PyTorch wheel before the CPU requirements, then install the
   project without resolving its GPU runtime dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements-cpu.txt
   pip install pytest pytest-asyncio pytest-cov ruff mypy
   ```
   For GPU development, use `requirements.txt` and the special package
   installation instructions in that file instead. For local GGUF models, build
   the same llama-server revision as the GPU image with
   `bash scripts/build_llama_server.sh` (requires CUDA and CMake). Fulloch finds
   the resulting `build/llama-cpp/llama-server` when run from the repo root.
   Start a source checkout with `.venv/bin/python app.py`. Published installs
   use the Docker images; Python wheels are not supported.
   The test suite stubs the heavy GPU stack. For isolated local runs that mirror
   the CI dependency set and Python versions, see **Local CI checks** below.
4. Copy configuration files:
   ```bash
   cp data/config.example.yml data/config.yml
   ```
5. Edit `data/config.yml` with your settings

## Local CI checks

The checked-in CI workflow (`.github/workflows/ci.yml`) runs Ruff and pytest on
Python 3.11 and 3.12 using `requirements-ci.txt`. Run the same Python checks locally
without touching the application's `.venv`:

```bash
./scripts/ci-local.sh
```

The script requires [uv](https://docs.astral.sh/uv/) to find or install the two
Python interpreters. It creates `.venv-ci-3.11` and `.venv-ci-3.12`, installs the
CI requirements with pip, and runs `ruff check .` and `pytest tests/` in each.
The environments are ignored by Git and excluded from Docker build contexts.
Run the script again after changing `requirements-ci.txt` to update them. Like
CI, the tests block external network access and do not download models. The
environments are not locked snapshots: unpinned requirements may resolve to
newer versions on a later install, removed requirements are not automatically
uninstalled, and the host OS can differ from CI. For a clean dependency
resolution, recreate the corresponding local CI environment.

CI also runs the dashboard tests with Playwright Chromium and checks the CPU
image with real dependencies and no network. To run the CPU smoke check locally:

```bash
docker build -f Dockerfile.cpu -t fulloch:ci-cpu .
docker run --rm -i --network none -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --entrypoint python fulloch:ci-cpu - < tests/cpu_import_smoke.py
```

## Building the Docker image locally

The README's Quick Installation pulls the prebuilt `ghcr.io/liampetti/fulloch`
image. To test changes to `Dockerfile.cpu`/`Dockerfile` themselves, build and
run a local image instead:

```bash
docker build -f Dockerfile.cpu -t fulloch:cpu .
docker run -d \
  --name fulloch-ai \
  --restart unless-stopped \
  -p 8765:8765 \
  -p 8766:8766 \
  -e DASHBOARD_HOST=0.0.0.0 \
  -v ./data:/app/data:rw \
  fulloch:cpu
```

For the GPU image, swap in `Dockerfile`/`-t fulloch:latest` and add `--gpus all`
to the `docker run` (see the README's GPU section for the full flags).

## Adding New Tools

Fulloch uses a decorator-based tool registry system. To add a new tool:

### Step 1: Create a new tool file

Create `tools/my_tool.py`. Import config from the shared loader rather than
re-parsing `config.yml`:

```python
"""My new tool description."""

from ._config import config
from .tool_registry import tool

MY_CONFIG = config.get('my_tool', {})


@tool(
    name="my_function",
    description="What this function does (shown to the SLM in the intent prompt)",
    aliases=["alias1", "alias2"],  # Optional alternative names
)
def my_function(param1: str, param2: int = 10) -> str:
    """
    Args:
        param1: Description of param1
        param2: Description of param2 (default: 10)

    Returns:
        Result message
    """
    return f"Result: {param1}, {param2}"
```

### Step 2: Register the tool for conditional loading

`tools/__init__.py` keeps two dispatch maps. Add your entry to **one** of them —
`_OPTIONAL_TOOLS` if the tool needs a config block, `_ALWAYS_LOAD` if it has no
config dependency:

```python
# Loaded only when the named top-level key is present in data/config.yml.
_OPTIONAL_TOOLS = {
    'home_assistant': 'home_assistant',
    'search': 'search_web',
    'my_tool': 'my_tool',   # config key → module name
}

# Always loaded — no config dependency.
_ALWAYS_LOAD = ['time_tools', 'thinking', 'notes', 'calculator', 'satellite_messages', 'research', 'travel']
```

### Step 3: Add configuration to the example file

Add a commented-out section to `data/config.example.yml`:

```yaml
# =============================================================================
# My Tool
# =============================================================================
# my_tool:
#   setting1: "value1"
#   setting2: 123
```

### Step 4: Add tests

Tool modules no longer carry `__main__` test blocks. Add a test file under
`tests/` (see `tests/test_tool_registry.py` for the registry fixture pattern,
or `tests/test_intent_catch.py` for plain unit-test style).

### Tool naming and alias collisions

The registry rejects duplicate tool names and aliases with a warning — the
first registration wins. If two tools would claim the same name, only the
first to load is active; the second is skipped. Give the second tool a more
specific name, or disable one via config.

## Code Style Guidelines

- Follow PEP 8 style guidelines
- Use type hints for function parameters and return values
- Write docstrings for all public functions and classes
- Keep functions focused and single-purpose
- Use meaningful variable and function names

### Logging

Use the standard logging module:

```python
import logging
logger = logging.getLogger(__name__)

logger.debug("Debug message")
logger.info("Info message")
logger.warning("Warning message")
logger.error("Error message")
```

### Tool return values

Tools are dispatched synchronously by `utils/intents.py:handle_action` and must
return a `str` (the spoken/observed result) or `None`. Returning `None`, raising,
or returning a string beginning with a `... question:` sentinel triggers the
agent's replan loop in `core/agent_loop.py`. Keep
tool bodies blocking and simple — for I/O use `requests`/file calls directly; the
orchestrator already runs each turn on its own worker thread.

## Changing core functionality

Some code paths are load-bearing for the entire agentic flow — the token-budget
admission logic, the thinking/research worker stages, the model client's request
path, evidence coverage and selection. A change to one of these can regress every
downstream stage at once, and the regression is often silent (e.g. a token counter
that undercounts admits packets that then overflow).

Before changing such a path:

- Confirm the change is driven by a concrete bug or requirement, not a perceived
  mismatch with a test or doc. If code, tests and docs disagree, that is a
  review finding — fix the disagreement, don't silently pick a new design.
- Prefer the smallest change that fixes the stated problem. Do not rewrite a
  working core mechanism (its request path, its caching, its fallback) to swap in
  a "cleaner" alternative without an explicit, reviewed decision.
- Preserve the existing request path, error handling and fallbacks. Raw or
  alternative transport that bypasses the shared client loses recovery, timeouts
  and retry behaviour that the rest of the flow depends on.
- Add or update tests that exercise the *real* integration path, not just a
  mocked seam, and run the full suite plus `ruff check .` before committing.

When in doubt, leave the core path alone and record the concern as a finding to
review, rather than changing behaviour.

## Pull Request Process

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feature/my-feature
   ```

2. Make your changes and commit with clear messages:
   ```bash
   git commit -m "Add my new feature"
   ```

3. Run tests before submitting:
   ```bash
   pytest tests/
   ```

4. Push to your fork and create a Pull Request

5. Fill out the PR template with:
   - Summary of changes
   - Test plan
   - Any breaking changes

## Reporting Issues

When reporting issues, please include:

- Python version (`python --version`)
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Relevant log output

## Questions?

Feel free to open an issue for questions or discussion about potential contributions.
