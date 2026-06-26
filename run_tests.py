import io
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import pytest


def main() -> int:
    output_buffer = io.StringIO()

    args = [
        "tests",
        "-vv",
        "-ra",
        "--tb=short",
        "--disable-warnings",
    ]

    with redirect_stdout(output_buffer), redirect_stderr(output_buffer):
        exit_code = pytest.main(args)

    output = output_buffer.getvalue()

    report = (
        "\n"
        + "=" * 80
        + "\n"
        + "FAKE JOB POSTING DETECTOR - TEST REPORT\n"
        + "=" * 80
        + "\n\n"
        + output
        + "\n"
        + "=" * 80
        + f"\nPYTEST EXIT CODE: {exit_code}\n"
        + "0 means all tests passed. Non-zero means some tests failed.\n"
        + "=" * 80
        + "\n"
    )

    # Print to stderr because Git Bash sometimes hides stdout from Windows Python.
    sys.stderr.write(report)
    sys.stderr.flush()

    Path("test_output.txt").write_text(report, encoding="utf-8")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())