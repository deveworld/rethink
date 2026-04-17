"""Tests for src/rethink/eval_code.py."""

from rethink.eval_code import _assemble_script


class TestAssembleScript:
    def test_body_only_uses_prompt(self):
        """When generated_code is just a function body, prompt is included."""
        prompt = 'def add(a, b):\n    """Add two numbers."""\n'
        generated = "    return a + b\n"
        test_code = "def check(candidate):\n    assert candidate(1, 2) == 3"
        script = _assemble_script(prompt, generated, test_code, "add")
        # prompt should appear before the body
        assert script.startswith("def add(a, b):")
        assert script.count("def add") == 1

    def test_full_def_skips_prompt(self):
        """When generated_code already contains full function def, prompt is skipped."""
        prompt = 'def add(a, b):\n    """Add two numbers."""\n'
        generated = 'def add(a, b):\n    """Add two numbers."""\n    return a + b\n'
        test_code = "def check(candidate):\n    assert candidate(1, 2) == 3"
        script = _assemble_script(prompt, generated, test_code, "add")
        # Function should only be defined once
        assert script.count("def add") == 1

    def test_check_call_present(self):
        prompt = "def foo():\n"
        generated = "    return 42\n"
        test_code = "def check(candidate):\n    assert candidate() == 42"
        script = _assemble_script(prompt, generated, test_code, "foo")
        assert "check(foo)" in script

    def test_empty_entry_point_no_crash(self):
        """Empty entry_point should not crash the has_full_def check."""
        prompt = "def foo():\n"
        generated = "    return 42\n"
        test_code = "def check(candidate):\n    pass"
        script = _assemble_script(prompt, generated, test_code, "")
        assert "def foo():" in script
