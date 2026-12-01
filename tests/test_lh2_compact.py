import json
import sys

import numpy as np
import pytest

from benchmarks.lh2_2des import models, run
from tnbt.bath import RationalBath


@pytest.mark.parametrize('temp, budget, counts, max_error', [
    (293, 72, [71, 72, 72], .006), (293, 96, [88, 96, 96], .004),
    (80, 72, [72, 64, 72], .016), (80, 96, [96, 96, 96], .007),
])
def test_compact_bath_on_native_hamiltonian_and_correlation(temp, budget, counts, max_error):
    h, mu, baths, frame, info = models.instance('cupellini', temp, '2', compact_modes=budget)
    reference = models.instance('cupellini', temp, '2', bins=1)
    np.testing.assert_array_equal(h, reference[0])
    np.testing.assert_array_equal(mu, reference[1])
    assert frame == reference[3]
    assert len(set(map(id, baths))) == 3
    assert list(info['packed_modes'].values()) == counts
    for pigment, bath in zip(('B850_alpha', 'B850_beta', 'B800'), (baths[0], baths[2], baths[1]), strict=True):
        assert isinstance(bath, RationalBath) and bath.residues.dtype == np.complex128
        scale = models.CM_TO_RAD_FS
        np.testing.assert_allclose((bath.residues / bath.exponents).sum().imag / scale, info['lambda_cm'][pigment])
        gap = np.array([75., 300., 700.])
        s = [-(bath.residues / (bath.exponents + 1j*scale*g[:, None])).sum(axis=1).real for g in (gap, -gap)]
        np.testing.assert_allclose(s[1] / s[0], np.exp(-gap/(models.KB_CM_PER_K*temp)), rtol=2e-9)
    t = np.array([0., 8., 9., 40., 200., 2000., 2078., 2998.5, 7800.])
    exact, finite = models.cupellini_correlation(temp, 1, t, compact_modes=budget)
    assert np.max(np.abs(exact-finite) / exact[0].real) < max_error


def test_linear_runner_checkpoints_compact_x64_material(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint'
    output = tmp_path / 'linear.npz'
    def record(h, bath, mu, n, dt, **settings):
        assert (settings['checkpoint'], settings['checkpoint_stride']) == (checkpoint, 3)
        assert all(isinstance(site, RationalBath) for site in bath)
        return np.arange(n+1)*dt, np.ones(n+1, np.complex128), settings['frame_freq'], {}

    monkeypatch.setattr(run.spectroscopy, 'isotropic_linear', record)
    monkeypatch.setattr(sys, 'argv', ['lh2', '--mode', 'linear', '--compact-modes', '96', '--t1', '4',
                                      '--checkpoint', str(checkpoint), '--checkpoint-stride', '3', '--out', str(output)])
    run.main()
    with np.load(output) as a:
        meta = json.loads(str(a['meta']))
        assert meta['jax_enable_x64'] and meta['real_dtype'] == 'float64'
        assert meta['modes_per_site'] == [88, 96, 96]*9
        assert (meta['bath_diag']['representation'], meta['bath_diag']['pade_order']) == ('brownian_pade', 12)
