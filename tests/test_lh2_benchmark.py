import json
import sys

import numpy as np
import pytest

from benchmarks.lh2_2des import models, run


def test_lh2_runner_uses_requested_modes_and_public_solver(tmp_path, monkeypatch):
    def one_ohmic_pole(xi, wc, temp_k, **kwargs):
        pole = dict(freq=np.array([200.]), rate=np.array([60.]), hr=np.array([.1]), temp=np.zeros(1))
        return pole, dict(n_modes=1, lam_fit=20., lam_target=20.)

    monkeypatch.setattr(models, 'fit_ohmic_cptp', one_ohmic_pole)
    with monkeypatch.context() as missing:
        missing.setattr(models, 'DATA_DIR', tmp_path)
        with pytest.raises(FileNotFoundError):
            models.build_lh2_bath(top_vib=1)
        assert models.build_lh2_bath(top_vib=0)[2]['n_vib'] == 0
    with pytest.raises(ValueError, match='50 modes'):
        models.build_lh2_bath(top_vib=51)
    table = np.loadtxt(models.DATA_DIR / 'legacy_50_modes.csv', delimiter=',', skiprows=1)
    for count in (0, 3, 50):
        baths, _, info = models.build_lh2_bath(top_vib=count)
        indices = np.sort(np.argsort(-table.prod(axis=1))[:count])
        assert info['n_vib'] == count
        for b in (baths[0], baths[-1]):
            np.testing.assert_array_equal(b['freq'][1:], table[indices, 0])
            np.testing.assert_array_equal(b['hr'][1:], table[indices, 1])

    out = tmp_path / 'response.npz'
    monkeypatch.setattr(sys, 'argv', ['lh2', '--out', str(out), '--t1', '0', '--t3', '0',
                        '--t2-list', '0', '--degree', '2', '--basis', 'wh', '--metric', 'plain',
                        '--dual-iters', '0'])
    run.main()
    with np.load(out) as result:
        meta = json.loads(str(result['meta']))
        assert (meta['observability'], meta['basis'], meta['bath_diag']['n_vib']) == ('trace_only', 'wh', 50)
        _, dipoles, _ = models.load_1nkz_geometry()
        mu = dipoles @ run.spectroscopy.DODECAHEDRON_POLARIZATIONS[0]
        np.testing.assert_allclose(result['R1'].item(), (mu @ mu)**2)
        np.testing.assert_allclose(result['R6'].item(), -2 * ((mu @ mu)**2 - sum(mu**4)))
