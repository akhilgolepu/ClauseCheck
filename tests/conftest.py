"""Shared pytest setup.

Under GitHub Actions, each test failure is also emitted as an `::error`
annotation, so it shows on the commit's check run without opening the logs.
"""

import os

import pytest

IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if not IN_ACTIONS or not report.failed:
        return
    path, line, _ = report.location
    message = str(report.longrepr).strip().splitlines()[-1] if report.longrepr else "failed"
    message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"\n::error file={path},line={(line or 0) + 1},title={report.nodeid}::{message}")
