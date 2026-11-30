"""Thermal one-hole wave-packet checks against independent dense unitary evolution."""
from functools import reduce
from itertools import product

import numpy as np
import pytest
from scipy.constants import Boltzmann, elementary_charge, hbar
from scipy.linalg import eigh
from scipy.special import jv, logsumexp

from tnbt import VibronicChain, localized_populations


def _dense_quench(model, temperature, initial, times):
    """Number-state Hamiltonian and Boltzmann mixture of localized physical columns."""
    n = model.n_sites
    forces = []
    charge = np.eye(n)
    bare = np.zeros((n, n))
    for i in range(n):
        for e, g, d in model.local_modes:
            forces.append((e, g*np.outer(charge[i], charge[i]), d))
        if i < n-1 or model.periodic:
            j = (i+1) % n
            hop = np.outer(charge[i], charge[j]) + np.outer(charge[j], charge[i])
            bare += model.hopping_mev*hop
            for e, g, d in model.bond_modes:
                forces.append((e, g*hop, d))
    levels = np.asarray(list(product(*(range(d) for _, _, d in forces))))
    energy = levels @ np.array([e for e, _, _ in forces])
    z = -energy * (elementary_charge*1e-3 / (Boltzmann*temperature))
    weights = np.exp(z-logsumexp(z))
    d = len(energy)
    h = np.kron(bare, np.eye(d)) + np.kron(np.eye(n), np.diag(energy))
    for mode, (_, coupling, dim) in enumerate(forces):
        op = [np.eye(nf) for _, _, nf in forces]
        b = np.diag(np.sqrt(np.arange(1, dim)), 1)
        op[mode] = b + b.T
        h += np.kron(coupling, reduce(np.kron, op))
    energy, u = eigh(h)
    omega = energy*(1e-18*elementary_charge/hbar)
    cols = u[initial*d:(initial+1)*d].conj().T
    pops = []
    for t in times:
        propagated = (u @ (np.exp(-1j*omega*t)[:, None]*cols)).reshape(n, d, d)
        pops.append(np.sum(abs(propagated)**2*weights, axis=(1, 2)))
    return np.asarray(pops)


@pytest.mark.parametrize("bond", [(), ((11., 18., 2),)])
def test_localized_thermal_populations_match_dense_unitary(bond):
    model = VibronicChain(3, 62., ((28., 48., 2),), bond, periodic=False)
    times = np.arange(5)*.75
    reference = _dense_quench(model, 270., 1, times)
    result = localized_populations(model, 270., times, initial_site=1, step_fs=.15, arm_rank=12, back_rank=36)
    raw = result["raw_populations"]
    assert raw.dtype == np.float64 and np.all(raw >= 0)
    np.testing.assert_allclose(raw, reference, rtol=0., atol=3e-5)
    np.testing.assert_allclose(raw.sum(axis=1), result["norm_squared"], rtol=0, atol=2e-12)
    np.testing.assert_allclose(result["norm_squared"], 1., rtol=0, atol=2e-9)


def test_free_packet_and_raw_norm_checkpoint(tmp_path):
    free = VibronicChain(21, 83., (), periodic=False)
    times = np.arange(5, dtype=float)
    packet = localized_populations(free, 300., times, initial_site=10, step_fs=.05)
    t = 2*83.*(1e-18*elementary_charge/hbar)*times
    x = np.arange(21)-10
    analytic = jv(x[None, :], t[:, None])**2
    np.testing.assert_allclose(packet["raw_populations"], analytic, rtol=0, atol=6e-6)
    np.testing.assert_allclose(packet["raw_populations"] @ (x*x), t*t/2, rtol=0, atol=2e-5)

    model = VibronicChain(5, 100., ((18., 100., 3),), periodic=False)
    opts = dict(initial_site=2, step_fs=.5, arm_rank=1, back_rank=1, checkpoint_every=2)
    baseline = localized_populations(model, 300., times, **opts)
    norm = baseline["norm_squared"]
    assert np.min(norm) < 1.-1e-5
    assert np.all(baseline["raw_populations"] >= 0.)
    np.testing.assert_allclose(baseline["raw_populations"].sum(axis=1), norm, atol=1e-13)
    assert len(baseline["step_wall_s"]) == 9 and baseline["step_wall_s"][0] == 0
    path = tmp_path / "localized.npz"
    def stop(t, p):
        if t == 2:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        localized_populations(model, 300., times, **opts, checkpoint=path, emit=stop)
    tail = []
    resumed = localized_populations(model, 300., times, **opts, checkpoint=path, emit=lambda t,p: tail.append(t))
    assert tail == [3., 4.] and resumed["diagnostics"]["resume_steps"] == [4]
    np.testing.assert_array_equal(resumed["raw_populations"], baseline["raw_populations"])
    np.testing.assert_array_equal(resumed["norm_squared"], norm)
