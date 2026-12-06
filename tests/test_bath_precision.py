"""Precision and physical action of local bath coordinates and propagators."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from tnbt import bath, bt
from tnbt.basis import LocalMetric, normalized_maps
from tnbt.tn import arm


@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_single_precision_gaussian_gates_and_readout(basis):
    spec = {k: np.array(v, dtype=np.float32) for k, v in
            dict(freq=[100., 180.], rate=[12., 8.], hr=[0.1, 0.2], temp=[0., 250.]).items()}
    raw, shared = bath.normalize_bath(spec, 1)
    params = bath.bath_parameters(raw[0])
    leg, = bath.metric(basis, [params], shared, 2)
    gate, = bath.step_gates(basis, [params], shared, 3., 2, metrics=[leg])
    dual, = bath.step_gates(basis, [params], shared, 3., 2, metrics=[leg], adjoint=True)
    row, = bath.readout_rows(basis, params, jnp.array([3.]), 2)

    assert params.dtype == jnp.float32
    assert all(t.dtype == jnp.float32 for t in jax.tree.leaves(leg))
    assert gate.dtype == dual.dtype == row.dtype == jnp.complex64
    tol = 8 * gate.shape[-1] * np.finfo(np.float32).eps
    trace = jnp.eye(1, gate.shape[-1], dtype=jnp.float32)[0] if leg.trace_vec is None else leg.trace_vec
    np.testing.assert_allclose(row, (trace[..., None, :] @ gate[:, 1])[..., 0, :], atol=tol, rtol=tol)
    np.testing.assert_allclose(dual, gate.conj().swapaxes(-1, -2), atol=tol, rtol=tol)
    native, _ = bath.gate_fn_for(basis)
    reference = native(params.astype(jnp.float64), 3., degree=2)
    np.testing.assert_allclose(gate, reference, atol=tol, rtol=tol)


@pytest.mark.parametrize('packed', [False, True])
def test_metric_arm_uses_its_tensor_precision(packed):
    transform = jnp.array([[1., .25], [0., 1.]], dtype=jnp.float32)
    metric = LocalMetric(transform, jnp.linalg.inv(transform))
    source = arm.product_arm((2, 2), bond=2, stacked=packed, dtype=jnp.float32)
    if packed:
        source = bt.pad_chain(source, 2)
    center = (jnp.ones((1, source[0].shape[0]), dtype=source[0].dtype),)
    unit = jnp.eye(2, dtype=jnp.complex64)
    gates = jnp.broadcast_to(unit, (2, 4, 2, 2))
    updated, cores, _, scale = arm.advance_gaussian_arm(
        center, source, gates, (0,), 2, metric=metric, hermitian=not packed,
    )
    assert normalized_maps(metric, 2)[0].dtype == scale.dtype == jnp.float32
    dtype = jnp.complex64 if packed else jnp.float32
    assert all(t.dtype == dtype for t in jax.tree.leaves((updated, cores)))
    empty = arm.product_arm((), stacked=packed, dtype=jnp.float32)
    for unit in (arm.contract_arm(empty), arm.bundle_overlap(None, empty), *arm.project_product(empty, ())):
        assert jnp.result_type(source[0], unit) == dtype


def test_packed_scan_carries_the_precision_of_the_cut():
    source = arm.product_arm((2, 2, 2), stacked=True, dtype=jnp.float32)
    gates = jnp.broadcast_to(jnp.eye(2, dtype=jnp.complex64), (3, 4, 2, 2))
    center = (jnp.ones((1, 1), dtype=jnp.complex128),)
    updated, cores, _, scale = arm.advance_gaussian_arm(center, source, gates, (0,), 1, hermitian=False)
    assert updated[0].dtype == cores.dtype == jnp.complex128
    assert scale.dtype == jnp.float64


@pytest.mark.parametrize('basis,degree', [('fock', 3), ('wh', 2)])
def test_fixed_coupled_branch_step_and_adjoint(basis, degree):
    def real(x):
        return np.asarray(x, dtype=np.float32)

    built = bath.build_coupled_mpos(real([[.7]]), real([[.4]]), real([.3]), [degree],
                                    gamma_up=real([[.1]]), n_bars=real([1 / 3]), basis=basis)
    forward, backward = arm.coupled_steps(built, .125)
    trace, = built['t_vecs']
    initial, = built['v_vac']
    assert trace.dtype == initial.dtype == jnp.float32
    rng = np.random.default_rng(3)
    psi = jnp.array(rng.normal(size=(2, len(trace), 1)), dtype=jnp.float32)
    for q, cores in built['mpos'].items():
        generator = np.asarray(cores[0][0, :, :, 0])
        reference = expm(.125 * generator.astype(np.complex128))
        tol = 8 * len(trace) * np.finfo(np.float32).eps
        for step, gate in ((forward, reference), (backward, reference.conj().T)):
            state, = step(q, [psi], None)
            assert state.dtype == generator.dtype
            np.testing.assert_allclose(state[:, :, 0], psi[:, :, 0] @ gate.T, atol=tol, rtol=tol)
        if q == 0:
            state, = forward(q, [initial[None, :, None]], None)
            np.testing.assert_allclose(state.ravel(), initial, atol=tol, rtol=tol)
            np.testing.assert_allclose(trace @ reference, trace, atol=tol, rtol=tol)


def test_shared_trace_row_is_transported_through_every_mode():
    chain = (jnp.array([[[1.], [0.]]]),) * 2
    gates = tuple(jnp.broadcast_to(scale * jnp.eye(2), (4, 2, 2)) for scale in (1., 2.))
    shared = jnp.array([[1., 0.]])
    actions = arm.transported_functional(chain, gates, shared)
    for action in actions:
        np.testing.assert_allclose(action, [2.], rtol=0., atol=0.)


def test_symmetric_bargmann_conserves_undamped_adjoint_coherence_norm():
    spec = dict(freq=[35., 180.], rate=[0., 0.], hr=[0.08, 0.04], temp=[293., 293.])
    gf, gb, _, _ = bath.compile_local_bath(spec, 1, 2.0, 10, 'bargmann')
    v = jnp.zeros((2, gb[0].shape[-1]), dtype=gb[0].dtype).at[:, 0].set(1.0)
    for _ in range(40):
        v = jnp.einsum('mij,mj->mi', gb[0][:, 1], v)
    np.testing.assert_allclose(jnp.linalg.norm(v, axis=1), 1.0, rtol=1e-6, atol=1e-6)
    g_rat = bath.brownian_pair_gate(0.05, 0.0, 1e-3, 0.0, 0.0, 0.0, 2.0, degree=10, adjoint=True)
    vr = jnp.zeros((g_rat.shape[-1],), dtype=g_rat.dtype).at[0].set(1.0)
    for _ in range(40):
        vr = g_rat[1] @ vr
    np.testing.assert_allclose(jnp.linalg.norm(vr), 1.0, rtol=1e-6, atol=1e-6)
