from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

import tnbt
from benchmarks import runtime


@pytest.mark.parametrize('override,checkout,result,expected', [
    ('submitted', True, None, 'submitted'),
    (None, False, None, None),
    (None, True, FileNotFoundError(), None),
    (None, True, PermissionError(), None),
    (None, True, CompletedProcess([], 0, stdout='checked-out\n'), 'checked-out'),
    (None, True, CompletedProcess([], 128, stdout='HEAD\n'), None),
])
def test_provenance_revision(tmp_path, monkeypatch, override, checkout, result, expected):
    monkeypatch.setattr(tnbt, '__file__', str(tmp_path / 'tnbt' / '__init__.py'))
    monkeypatch.setattr(runtime.jax, 'devices', lambda: [Mock(device_kind='cpu')])
    monkeypatch.setattr(runtime, 'cpu_resources', lambda: {})
    monkeypatch.delenv('TNBT_REVISION', raising=False)
    if override:
        monkeypatch.setenv('TNBT_REVISION', override)
    if checkout:
        (tmp_path / '.git').touch()
    run = Mock(side_effect=result) if isinstance(result, OSError) else Mock(return_value=result)
    monkeypatch.setattr(runtime.subprocess, 'run', run)

    assert runtime.provenance()['revision'] == expected
    assert run.call_count == int(checkout and not override)
