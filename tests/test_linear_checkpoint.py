"""A Cartesian absorption record can restart inside training and measurement."""
import numpy as np
import pytest

from tnbt import FrenkelMaterial, RationalBath, isotropic_linear
from tnbt.checkpoint import OpticalCheckpoint


def test_linear_restart_recovers_pilot_cursor_and_all_three_polarizations(tmp_path, monkeypatch):
    bath = RationalBath.brownian_pade(293, 2, brownian=[(27., 150., 30.)])
    args = (np.array([[10., 37.], [37., -10.]]), bath, np.array([[1., .6, -.2], [.4, -.8, .7]]), 4, 3.)
    settings = dict(degree=2, arm_rank=2, back_rank=2, bundle_rank=2, q_samples=2,
                    k_exp=1, dual_iters=1, return_info=True)
    reference = isotropic_linear(*args, **settings)
    save = OpticalCheckpoint.save
    stops = [
        ('axis-0/preparation/pass-0/cursor.npz', 'resume'),
        ('axis-1/linear.npz', 'resume'),
    ]
    for filename, field in stops:
        def interrupt(file, payload):
            save(file, payload)
            if file.path == tmp_path / filename and payload[field] is not None:
                raise InterruptedError('end of allocation')
        with monkeypatch.context() as patch:
            patch.setattr(OpticalCheckpoint, 'save', interrupt)
            with pytest.raises(InterruptedError):
                isotropic_linear(*args, checkpoint=tmp_path, checkpoint_stride=2, **settings)
        if filename.startswith('axis-0/'):
            with pytest.raises(ValueError, match='different optical calculation'):
                isotropic_linear(*args, checkpoint=tmp_path, observability='none', **settings)
    actual = isotropic_linear(*args, checkpoint=tmp_path, checkpoint_stride=3, **settings)
    np.testing.assert_array_equal(actual[0], reference[0])
    np.testing.assert_allclose(actual[1], reference[1], rtol=2e-13, atol=2e-14)
    assert actual[2:] == reference[2:]
    with monkeypatch.context() as patch:
        patch.setattr(FrenkelMaterial, 'stream', lambda *a, **k: pytest.fail('repeated a completed axis'))
        cached = isotropic_linear(*args, checkpoint=tmp_path, **settings)
        np.testing.assert_array_equal(actual[1], cached[1])
    with pytest.raises(ValueError, match='different optical calculation'):
        isotropic_linear(*args, checkpoint=tmp_path, **(settings | {'arm_rank': 3}))
