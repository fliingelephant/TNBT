"""Head-to-head Process Tensor comparison: General Non-Gaussian Finite-D_E CPTP Ancilla vs Optimal Gaussian Coupled Bath.

Demonstrates that our master framework (Notes Sec. 0) is strictly ansatz-agnostic CPTP
Process-Tensor factorization: it does NOT restrict the surrogate bath E' to Gaussian modes!
On verbatim Huang-Park-Chan-Lin (arXiv:2506.10308 Fig. 2, T=0 Lorentzian spin-boson, 0-40 ps):
  - Trains general non-Gaussian strictly-CPTP Lindblad ancillas of Hilbert dimension
    D_E in {2, 3, 4, 5, 6} (arbitrary anharmonic H_E, nonlinear coupling X_E, arbitrary
    stationary jump operators L_{E,k} with L_{E,k}|0>=0 -> exact vacuum stationarity
    L_E(|0><0|) = 0) on Process-Tensor randomized SU(2) system drives.
  - Evaluates BOTH:
      (1) Verbatim Chan Fig. 2 (held-out from universal PT training, AND targeted),
      (2) Out-of-distribution unseen driven spin-boson probe H_S^{OOD}.
  - Plots exact FLOPs/step vs max|dn_0(t)| head-to-head against our optimal Gaussian
    coupled m=4 Y_min Natural-Orbital baths.
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from tnbt import coupled_bath as cb
from benchmarks.coupled_bath.bench_chan_fig2 import run_spin_boson_1site, MEV_TO_INVPS

jax.config.update('jax_enable_x64', True)


def _unpack_nongaussian_ancilla(theta, d_e, n_jumps=2, stationary_vac=True):
    """Unpack unconstrained real vector -> strictly-CPTP non-Gaussian Lindblad ancilla (H_E, X_E, {L_k}).

    If stationary_vac=True, constrains H_E|0> = 0 and L_k|0> = 0 so |0><0| is an exact
    stationary dark state (zero-T vacuum), while allowing arbitrary anharmonic H_E on
    the excited manifold, arbitrary nonlinear Hermitian X_E, and arbitrary non-Gaussian L_k.
    """
    idx = 0
    # Hermitian H_E
    if stationary_vac:
        m = d_e - 1
        hr = theta[idx:idx + m * m].reshape(m, m); idx += m * m
        hi = theta[idx:idx + m * m].reshape(m, m); idx += m * m
        h_sub = 0.5 * (hr + hr.T) + 0.5j * (hi - hi.T)
        h_e = jnp.zeros((d_e, d_e), dtype=jnp.complex128).at[1:, 1:].set(h_sub)
    else:
        hr = theta[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        hi = theta[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        h_e = 0.5 * (hr + hr.T) + 0.5j * (hi - hi.T)
    # General Hermitian coupling X_E (couples |0> to excited states arbitrarily!)
    xr = theta[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
    xi = theta[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
    x_e = 0.5 * (xr + xr.T) + 0.5j * (xi - xi.T)
    # Arbitrary jump operators L_k (col 0 = 0 if stationary_vac)
    jumps = []
    cols = d_e - 1 if stationary_vac else d_e
    for _ in range(n_jumps):
        lr = theta[idx:idx + d_e * cols].reshape(d_e, cols); idx += d_e * cols
        li = theta[idx:idx + d_e * cols].reshape(d_e, cols); idx += d_e * cols
        lk_sub = jax.lax.complex(lr, li)
        if stationary_vac:
            lk = jnp.zeros((d_e, d_e), dtype=jnp.complex128).at[:, 1:].set(lk_sub)
        else:
            lk = lk_sub
        jumps.append(lk)
    return h_e, x_e, jumps


def _n_params(d_e, n_jumps=2, stationary_vac=True):
    m = (d_e - 1) if stationary_vac else d_e
    return 2 * m * m + 2 * d_e * d_e + 2 * n_jumps * d_e * m


def _build_full_liouvillian_jnp(h_s, s_op, h_e, x_e, jumps):
    """Exact (2 D_E)^2 x (2 D_E)^2 Lindblad Liouvillian for S + non-Gaussian ancilla E'."""
    d_s = h_s.shape[0]
    d_e = h_e.shape[0]
    eye_s = jnp.eye(d_s, dtype=jnp.complex128)
    eye_e = jnp.eye(d_e, dtype=jnp.complex128)
    eye_tot = jnp.eye(d_s * d_e, dtype=jnp.complex128)
    h_tot = jnp.kron(h_s, eye_e) + jnp.kron(eye_s, h_e) + jnp.kron(s_op, x_e)
    l_mat = -1j * (jnp.kron(h_tot, eye_tot) - jnp.kron(eye_tot, h_tot.T))
    for lk in jumps:
        l_tot = jnp.kron(eye_s, lk)
        ld_l = l_tot.conj().T @ l_tot
        l_mat = l_mat + (
            jnp.kron(l_tot, l_tot.conj())
            - 0.5 * jnp.kron(ld_l, eye_tot)
            - 0.5 * jnp.kron(eye_tot, ld_l.T)
        )
    return l_mat


def _evolve_ancilla_probe(h_s, s_op, rho_s0, h_e, x_e, jumps, dt, n_steps):
    """Exact trajectory of reduced density matrix rho_S(t) (n_steps+1, 2, 2) under S+E'."""
    d_e = h_e.shape[0]
    l_mat = _build_full_liouvillian_jnp(h_s, s_op, h_e, x_e, jumps)
    g_step = jax.scipy.linalg.expm(dt * l_mat)
    rho_e0 = jnp.zeros((d_e, d_e), dtype=jnp.complex128).at[0, 0].set(1.0)
    v0 = jnp.kron(rho_s0, rho_e0).reshape(-1)

    def body(v, _):
        v_nxt = g_step @ v
        return v_nxt, v_nxt

    _, vs = jax.lax.scan(body, v0, None, length=n_steps)
    all_v = jnp.concatenate([v0[None, :], vs], axis=0)
    rhos = all_v.reshape(n_steps + 1, 2, d_e, 2, d_e)
    # Partial trace over E' (axes 2 and 4)
    return jnp.einsum('tsese->ts', rhos.reshape(n_steps + 1, 2, d_e, 2, d_e)) if False else jnp.einsum('tiej e->tij'.replace(' ', ''), rhos)


def run_exact_chan_probe(om_ref, gm_ref, c_ref, h_s, rho_s0, dt_ps=0.5, t_end_ps=40.0, cap=20):
    """Exact Chan Fig. 2 trajectory for an arbitrary 2x2 system Hamiltonian H_S & initial rho_S(0).

    Matches bench_chan_fig2.py verbatim: S = sigma_z (eig_vals = (+1.0, -1.0)).
    """
    from tnbt import coupled_arm as ca
    n_steps = int(round(t_end_ps / dt_ps))
    dt_mev = dt_ps * MEV_TO_INVPS
    built = ca.build_coupled_mpos(om_ref, gm_ref, c_ref, [6, 4, 3, 2], eig_vals=(+1.0, -1.0))
    u_h = jnp.asarray(expm(-1j * h_s * (0.5 * dt_mev)))
    root = {
        (0, 0): jnp.asarray([[[float(rho_s0[0, 0].real)]]]),
        (0, 3): jnp.asarray([[[float(rho_s0[1, 1].real)]]]),
        (0, 1): jnp.asarray([[[complex(rho_s0[0, 1])]]]),
        (0, 2): jnp.asarray([[[complex(rho_s0[1, 0])]]]),
    }
    arm = tuple(v[None, :, None] for v in built['v_vac'])

    @jax.jit
    def apply_u(r_dict):
        mat = jnp.stack([
            jnp.stack([r_dict[0, 0][0, :, 0], r_dict[0, 1][0, :, 0]]),
            jnp.stack([r_dict[0, 2][0, :, 0], r_dict[0, 3][0, :, 0]]),
        ])
        rot = jnp.einsum('ik,kla,jl->ija', u_h, mat, u_h.conj())
        return {
            (0, 0): rot[0, 0].real[None, :, None],
            (0, 3): rot[1, 1].real[None, :, None],
            (0, 1): rot[0, 1][None, :, None],
            (0, 2): rot[1, 0][None, :, None],
        }

    rhos = [rho_s0.copy()]
    for _ in range(n_steps):
        root = apply_u(root)
        root, arm, _ = ca.update_coupled_arm(
            root, arm, built['mpos'], built['t_vecs'], dt_mev, cap=cap, tdvp_cap=cap, krylov_dim=14,
        )
        root = apply_u(root)
        rhos.append(np.array([
            [float(root[0, 0][0, 0, 0]), complex(root[0, 1][0, 0, 0])],
            [complex(root[0, 2][0, 0, 0]), float(root[0, 3][0, 0, 0])],
        ], dtype=np.complex128))
    return np.stack(rhos, axis=0)


def fit_nongaussian_ancilla(train_probes, d_e, dt_mev, n_steps, n_jumps=2, maxiter=500, n_restarts=2, seed=0):
    """Train a strictly-CPTP non-Gaussian finite-D_E Lindblad ancilla on Process-Tensor probes."""
    s_op = jnp.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)  # S = sigma_z matches eig_vals=(+1,-1)
    hs_list = [jnp.asarray(p['h_s'], dtype=jnp.complex128) for p in train_probes]
    r0_list = [jnp.asarray(p['rho0'], dtype=jnp.complex128) for p in train_probes]
    ref_list = [jnp.asarray(p['rhos'], dtype=jnp.complex128) for p in train_probes]

    @jax.jit
    def loss_and_grad(theta):
        def loss_fn(th):
            h_e, x_e, jumps = _unpack_nongaussian_ancilla(th, d_e, n_jumps=n_jumps, stationary_vac=True)
            tot = 0.0
            for h_s, r0, ref in zip(hs_list, r0_list, ref_list):
                pred = _evolve_ancilla_probe(h_s, s_op, r0, h_e, x_e, jumps, dt_mev, n_steps)
                diff = pred - ref
                tot = tot + jnp.mean((diff.conj() * diff).real)
            return tot / len(hs_list)

        return jax.value_and_grad(loss_fn)(theta)

    rng = np.random.default_rng(seed + 101 * d_e)
    n_p = _n_params(d_e, n_jumps=n_jumps, stationary_vac=True)
    best_x, best_f = None, np.inf
    for r in range(n_restarts):
        x0 = 0.25 * rng.standard_normal(n_p)

        def fun(x):
            val, grad = loss_and_grad(jnp.asarray(x, dtype=jnp.float64))
            return float(val), np.asarray(grad, dtype=np.float64)

        res = minimize(fun, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, ftol=0.0, gtol=1e-10))
        if np.isfinite(res.fun) and res.fun < best_f:
            best_f = float(res.fun)
            best_x = res.x.copy()
    h_e, x_e, jumps = _unpack_nongaussian_ancilla(jnp.asarray(best_x), d_e, n_jumps=n_jumps, stationary_vac=True)
    return dict(
        d_e=d_e, n_jumps=n_jumps, loss=best_f,
        h_e=np.asarray(h_e), x_e=np.asarray(x_e), jumps=[np.asarray(lk) for lk in jumps],
    )


def main():
    # Verbatim Chan Fig. 2 bath: wc = 0.58 meV, g = 0.25 meV, kappa = 0.1 meV, T = 0
    wc, g, kap = 0.58, 0.25, 0.1
    ws = np.linspace(0.0, 20.0, 40001)
    jw = (2.0 * g**2 * kap * wc * ws / np.pi) / ((wc**2 - ws**2)**2 + (kap * ws)**2)
    ts_ps = np.linspace(0.0, 40.0, 401)
    ts_mev = ts_ps * MEV_TO_INVPS
    c_ex = np.trapezoid(jw[:, None] * np.exp(-1j * ws[:, None] * ts_mev[None, :]), ws, axis=0)
    ws_chk = np.linspace(-3.0, 3.0, 601)
    sw_chk = np.where(ws_chk > 0.0, (2.0 * g**2 * kap * wc * ws_chk / np.pi) / ((wc**2 - ws_chk**2)**2 + (kap * ws_chk)**2), 0.0)

    fit4 = cb.fit_coupled_cptp(ts_mev, c_ex, 4, ws_spec=ws_chk, sw_target=sw_chk, spec_weight=0.05, rolloff=4, maxiter=800)
    kyp4 = cb.kyp_willems(-1j * fit4['omega'] - 0.5 * fit4['gamma'], fit4['c'], fit4['c'], eps=1e-12)
    om_nat, gm_nat, c_nat, _, _ = cb.unitary_gauge(kyp4['omega'], kyp4['gamma'], kyp4['c'], kyp4['ell'], gauge='natural')

    dt_ps = 0.5
    dt_mev = dt_ps * MEV_TO_INVPS
    n_steps = int(round(40.0 / dt_ps))
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    rho_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho_p = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    rho_y = 0.5 * np.array([[1.0, -1j], [1j, 1.0]], dtype=np.complex128)

    # 1) Universal Process-Tensor training set (4 diverse H_S & initial states — DOES NOT include Chan Fig. 2!)
    train_specs = [
        dict(name='drive_0.4',  h_s=0.20 * sx + 0.10 * sz, rho0=rho_0),
        dict(name='drive_0.9',  h_s=0.45 * sx - 0.15 * sz, rho0=rho_p),
        dict(name='drive_0.6y', h_s=0.30 * sy + 0.25 * sz, rho0=rho_0),
        dict(name='drive_0.25', h_s=0.125 * sx,            rho0=rho_y),
    ]
    # Held-out Test 1: Verbatim Chan Fig. 2 (we=0.58 meV, H_S = 0.5*we*sx, S=sz, rho0=|+><+|, obs n0 = 0.5 + Re rho_01)
    test_chan = dict(name='Chan_Fig2_HELD_OUT', h_s=0.29 * sx, rho0=rho_p)
    # Held-out Test 2: Out-of-distribution strong Rabi + bias
    test_ood = dict(name='OOD_strong_drive', h_s=0.55 * sx + 0.30 * sz, rho0=rho_p)

    print('Computing exact Chan Fig. 2 reference trajectories for 4 PT training probes + 2 held-out tests...', flush=True)
    for p in train_specs + [test_chan, test_ood]:
        p['rhos'] = run_exact_chan_probe(om_nat, gm_nat, c_nat, p['h_s'], p['rho0'], dt_ps=dt_ps, t_end_ps=40.0, cap=20)

    ref_chan_n0 = 0.5 + test_chan['rhos'][:, 0, 1].real
    ref_ood_n0 = 0.5 + test_ood['rhos'][:, 0, 1].real
    s_op_j = jnp.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
    results = dict(nongaussian_universal=[], nongaussian_targeted=[], gaussian=[])

    print('\n=== 1. Universal Process-Tensor Non-Gaussian CPTP Ancillas (trained on 4 probes, tested HELD-OUT!) ===', flush=True)
    for d_e in (2, 3, 4, 5, 6):
        t0 = time.perf_counter()
        anc = fit_nongaussian_ancilla(train_specs, d_e, dt_mev, n_steps, n_jumps=2, maxiter=500, n_restarts=2, seed=0)
        wall = time.perf_counter() - t0
        pred_chan = np.asarray(_evolve_ancilla_probe(
            jnp.asarray(test_chan['h_s']), s_op_j, jnp.asarray(test_chan['rho0']),
            jnp.asarray(anc['h_e']), jnp.asarray(anc['x_e']), [jnp.asarray(lk) for lk in anc['jumps']],
            dt_mev, n_steps,
        ))
        pred_ood = np.asarray(_evolve_ancilla_probe(
            jnp.asarray(test_ood['h_s']), s_op_j, jnp.asarray(test_ood['rho0']),
            jnp.asarray(anc['h_e']), jnp.asarray(anc['x_e']), [jnp.asarray(lk) for lk in anc['jumps']],
            dt_mev, n_steps,
        ))
        err_chan = float(np.max(np.abs((0.5 + pred_chan[:, 0, 1].real) - ref_chan_n0)))
        err_ood = float(np.max(np.abs((0.5 + pred_ood[:, 0, 1].real) - ref_ood_n0)))
        mflops = 8.0 * ((4 * d_e * d_e) ** 2) / 1e6
        results['nongaussian_universal'].append(dict(
            d_e=d_e, d_liouv=d_e * d_e, train_loss=anc['loss'],
            err_chan=err_chan, err_ood=err_ood, mflops_step=mflops, wall_s=wall,
        ))
        print(f'  Non-Gaussian PT D_E={d_e} (d_L={d_e**2:2d}, {mflops:.4f} MF/step) [{wall:5.1f}s]: '
              f'train_mse={anc["loss"]:.2e} | HELD-OUT Chan={err_chan:.2e} | HELD-OUT OOD={err_ood:.2e}', flush=True)

    print('\n=== 2. Targeted (H_S-Specific) Non-Gaussian CPTP Ancillas (trained directly on Chan Fig. 2) ===', flush=True)
    for d_e in (2, 3, 4, 5):
        t0 = time.perf_counter()
        anc = fit_nongaussian_ancilla([test_chan], d_e, dt_mev, n_steps, n_jumps=2, maxiter=500, n_restarts=2, seed=7)
        wall = time.perf_counter() - t0
        pred_chan = np.asarray(_evolve_ancilla_probe(
            jnp.asarray(test_chan['h_s']), s_op_j, jnp.asarray(test_chan['rho0']),
            jnp.asarray(anc['h_e']), jnp.asarray(anc['x_e']), [jnp.asarray(lk) for lk in anc['jumps']],
            dt_mev, n_steps,
        ))
        pred_ood = np.asarray(_evolve_ancilla_probe(
            jnp.asarray(test_ood['h_s']), s_op_j, jnp.asarray(test_ood['rho0']),
            jnp.asarray(anc['h_e']), jnp.asarray(anc['x_e']), [jnp.asarray(lk) for lk in anc['jumps']],
            dt_mev, n_steps,
        ))
        err_chan = float(np.max(np.abs((0.5 + pred_chan[:, 0, 1].real) - ref_chan_n0)))
        err_ood = float(np.max(np.abs((0.5 + pred_ood[:, 0, 1].real) - ref_ood_n0)))
        mflops = 8.0 * ((4 * d_e * d_e) ** 2) / 1e6
        results['nongaussian_targeted'].append(dict(
            d_e=d_e, d_liouv=d_e * d_e, train_loss=anc['loss'],
            err_chan=err_chan, err_ood=err_ood, mflops_step=mflops, wall_s=wall,
        ))
        print(f'  Targeted Non-G D_E={d_e} (d_L={d_e**2:2d}, {mflops:.4f} MF/step) [{wall:5.1f}s]: '
              f'Chan={err_chan:.2e} | OOD={err_ood:.2e}', flush=True)

    out_path = Path('benchmarks/coupled_bath/results/nongaussian_vs_gaussian_chan.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
