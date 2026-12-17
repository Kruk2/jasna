# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os
from pathlib import Path
import runpy
import sys

import pytest


@pytest.mark.parametrize('platform', ('win32', 'linux'))
@pytest.mark.parametrize('existing', (None, '', 'custom'))
def test_entry_defaults_precede_frozen_torch_initialization(monkeypatch, platform, existing):
    pytest.importorskip("jasna.protection.runtime")
    from jasna import _frozen, os_utils, protection

    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(_frozen, 'is_frozen', lambda: True)
    monkeypatch.setattr(os_utils, 'keep_full_speed_without_focus', lambda: False)  # a Windows call the entry makes first
    for name in ('OMP_WAIT_POLICY', 'CUDA_MODULE_LOADING'):
        if existing is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, existing)

    class RuntimeReached(Exception):
        pass

    def initialize(prelaunch_ltx_worker=False):
        actual_cuda = os.environ.get('CUDA_MODULE_LOADING')
        assert actual_cuda == ('LAZY' if existing is None else existing)
        expected_omp = 'passive' if existing is None else existing
        actual_omp = os.environ.get('OMP_WAIT_POLICY')
        assert actual_omp == expected_omp
        raise RuntimeReached

    monkeypatch.setattr(protection, 'initialize_runtime', initialize)
    entry = Path(__file__).resolve().parents[1] / 'jasna/__main__.py'
    with pytest.raises(RuntimeReached):
        runpy.run_path(str(entry), run_name='__main__')


@pytest.mark.parametrize(('arguments', 'prelaunch'), (
    (['--input', 'a.mp4', '--restoration-model-name', 'ltx'], True),
    (['--input', 'a.mp4', '--restoration-model-name=ltx'], True),
    (['--input', 'a.mp4', '--restoration-model-name', 'ltx-4step'], True),
    (['--input', 'a.mp4', '--restoration-model-name=ltx-basic'], True),
    (['--input', 'a.mp4', '--restoration-model-name', 'none'], False),
    (['--input', 'a.mp4', '--restoration-model-name', 'no-such-model'], False),
    (['--input', 'a.mp4', '--restoration-model-name', 'basicvsrpp'], False),
    (['--input', 'a.mp4'], False),
    (['--restoration-model-name', 'ltx', '--help'], False),
    (['--compile-engines', '{}', '--restoration-model-name', 'ltx'], False),
    ([], False),
))
def test_a_cli_job_with_ltx_starts_its_worker_with_the_runtime(monkeypatch, arguments, prelaunch):
    pytest.importorskip("jasna.protection.runtime")
    from jasna import _frozen, protection

    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(sys, 'argv', ['jasna', *arguments])
    monkeypatch.setattr(_frozen, 'is_frozen', lambda: True)
    seen = []

    class RuntimeReached(Exception):
        pass

    def initialize(prelaunch_ltx_worker=False):
        seen.append(prelaunch_ltx_worker)
        raise RuntimeReached

    monkeypatch.setattr(protection, 'initialize_runtime', initialize)
    entry = Path(__file__).resolve().parents[1] / 'jasna/__main__.py'
    with pytest.raises(RuntimeReached):
        runpy.run_path(str(entry), run_name='__main__')
    assert seen == [prelaunch]
