"""Sandboxed code execution for HumanEval pass@1 evaluation."""

import subprocess
import sys
import tempfile
from pathlib import Path


def run_humaneval_test(
    generated_code: str,
    prompt: str,
    test_code: str,
    entry_point: str,
    timeout: float = 5.0,
) -> bool:
    """Execute a HumanEval solution against its test harness.

    Assembles a script from the *prompt* (function signature / docstring),
    the *generated_code* (model completion), and the dataset *test_code*,
    then runs it in a subprocess with a hard *timeout*.

    Returns ``True`` if the tests pass (exit-code 0), ``False`` otherwise.
    """
    script = _assemble_script(prompt, generated_code, test_code, entry_point)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, dir=None
    ) as fp:
        fp.write(script)
        fp.flush()
        tmp_path = Path(fp.name)

    try:
        result = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            timeout=timeout,
            text=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def _assemble_script(
    prompt: str,
    generated_code: str,
    test_code: str,
    entry_point: str,
) -> str:
    """Build a self-contained Python script that defines, tests, and runs."""
    # The prompt already contains the function header + docstring.
    # The generated_code is the body the model produced.
    # test_code typically defines a `check(candidate)` function.
    #
    # If generated_code already contains a full function definition
    # (e.g. extract_python_code pulled out the entire def block),
    # skip the prompt to avoid a duplicate definition.
    has_full_def = (
        f"def {entry_point}" in generated_code if entry_point else False
    )
    if has_full_def:
        parts = [
            generated_code,
            "",
            test_code,
            "",
            f"check({entry_point})",
        ]
    else:
        parts = [
            prompt.rstrip("\n"),
            generated_code,
            "",
            test_code,
            "",
            f"check({entry_point})",
        ]
    return "\n".join(parts)
