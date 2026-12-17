#!/usr/bin/env bash
# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

# Quick pre-commit check: lint, then the CPU-only fast tests.
# Usage: scripts/check.sh   (PYTHON overrides the interpreter)
set -eu
PY="${PYTHON:-$HOME/.virtualenvs/jasna-linux/bin/python}"
cd "$(dirname "$0")/.."
"$PY" -m ruff check jasna tests scripts
"$PY" -m pytest -q tests/test_public_source.py tests/test_locales.py tests/test_session_config.py
