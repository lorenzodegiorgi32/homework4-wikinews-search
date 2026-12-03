"""Pytest configuration for fast offline test execution."""

from __future__ import annotations

import os

os.environ.setdefault("DISABLE_WARMUP", "1")
