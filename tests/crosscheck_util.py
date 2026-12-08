"""Import guard for the optional cross-check tests (stdlib and pytest only)."""
import importlib
import os

import pytest


def require_or_skip(name: str):
    """Import ``name`` and return the module, or skip/fail the calling module as follows.

    - ``DVH_CROSSCHECK=1`` (strict mode, used by the CI cross-check job): any ``ImportError`` calls ``pytest.fail``.
    - Otherwise a ``ModuleNotFoundError`` whose ``.name`` is ``name`` or one of its dotted parents (the package is
      simply not installed) calls ``pytest.skip(..., allow_module_level=True)``, so it works at import time.
    - Any other ``ImportError``, including a ``ModuleNotFoundError`` for a different package (a missing transitive
      dependency), calls ``pytest.fail``: a broken install must be loud, not a silent skip.

    Exceptions that are not ``ImportError`` raised while importing propagate unchanged, so at module level they
    surface as collection errors.

    The reason text is fixed and never includes the exception message or any path.
    """
    strict = os.environ.get("DVH_CROSSCHECK") == "1"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        parts = name.split(".")
        parents = {".".join(parts[: i + 1]) for i in range(len(parts))}
        if strict:
            pytest.fail(f"DVH_CROSSCHECK=1 but {name} could not be imported", pytrace=False)
        if exc.name in parents:
            pytest.skip(f"{name} is not installed (install the crosscheck group)", allow_module_level=True)
        pytest.fail(f"{name} is installed but a dependency of it is missing", pytrace=False)
    except ImportError:
        if strict:
            pytest.fail(f"DVH_CROSSCHECK=1 but {name} could not be imported", pytrace=False)
        pytest.fail(f"{name} is installed but failed to import", pytrace=False)
