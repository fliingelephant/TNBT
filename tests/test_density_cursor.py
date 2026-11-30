"""Recover the open single-exciton trajectory and its finite-horizon guide."""
import jax
import numpy as np
import pytest

from tnbt import solve
from tnbt.checkpoint import Checkpoint
from tnbt.tn import comb_1ex


def test_restart_after_fractional_output_restores_guide_and_staggered_state(tmp_path, monkeypatch):
    case = dict(hamiltonian=np.array([[20., 85.], [85., -10.]]), rho0=np.diag([1., 0.]),
                bath=dict(freq=[120.], rate=[0.], hr=[.4], temp=[300.]), dt_out=.5, t_max=3.)
    options = dict(step_fs=1., degree=2, arm_rank=3, back_rank=3, dual_arm_rank=2, dual_back_rank=2,
                   observability='full', observables=[np.array([1., -1.])], guide_times_fs=[0., 1.])
    recorded = []
    times, density, report = solve(case, **options, checkpoint=recorded.append, checkpoint_stride=3)
    assert [r['next_output'] for r in recorded] == [1, 4, 7]
    assert [r['coarse_step'] for r in recorded] == [0, 1, 3]
    journal = Checkpoint(tmp_path / 'cursor.npz', 'fixture')
    journal.save(recorded[1])
    cursor = journal.load(array=jax.device_put)
    # Replay must use the original fitted guide, including its per-cut transfers.
    monkeypatch.setattr(comb_1ex, 'build_future', lambda *a, **k: pytest.fail('retrained on resume'))
    t, rho, info = solve(case, **options, resume=cursor)
    np.testing.assert_array_equal(t, times[4:])
    np.testing.assert_allclose(rho, density[4:], rtol=0, atol=2e-13)
    assert info == report
    with pytest.raises(ValueError, match='different single-exciton calculation'):
        solve(dict(case, rho0=np.diag([0., 1.])), **options, resume=cursor)
    t, rho, _ = solve(case, **options, resume=recorded[-1])
    assert t.shape == (0,) and rho.shape == (0, 2, 2)
