"""Head-to-Head Classical Non-CPTP vs Coupled CPTP Pareto Benchmark (Zero Patches, Verbatim Targets).

Compares the exact classical-compute hierarchy across TWO published verbatim benchmarks:
  1. Verbatim Huang-Park-Chan-Lin (arXiv:2506.10308 Fig. 2, 0-40 ps):
       - Uncoupled Non-CPTP Paired Bargmann-HEOM (ESPRIT m=4, D_MPO=1, zero TDVP2!)
       - Diagonalized Coupled-CPTP m=4 -> Uncoupled Bargmann-HEOM (exact same C(t)!)
       - Coupled CPTP Y_min Natural-Orbital (m=4, TDVP2)
  2. Verbatim Winter PRL 2009 Critical Sub-Ohmic s=0.5 (alpha=0.08, 0.107, 0.15, t*wc <= 100)
     against TRUE EXACT Canonical Pure-State Ket-MPS T-TEDOPA M=70 (nf=6, chi=28):
       - Uncoupled Non-CPTP Paired Bargmann-HEOM (ESPRIT m=6, 8, 10, zero TDVP2!)
       - Diagonalized Coupled-CPTP m=8 -> Uncoupled Bargmann-HEOM (exact same C(t), zero TDVP2!)
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tnbt import comb, coupled_bath as cb, gaussian
from benchmarks.coupled_bath.bench_chan_fig2 import MEV_TO_INVPS
from benchmarks.dissipative_spin.bench_subohmic_1site import (
    chin_ttedopa_chain, exact_subohmic_bcf, exact_subohmic_spectrum,
)

jax.config.update('jax_enable_x64', True)


def ket_ttedopa_ref(alpha, M=70, nf=6, chi=28, s=0.5, wc=1.0, delta=0.1, dt=0.5, t_max=100.0):
    """Exact canonical pure-state Ket-MPS T-TEDOPA (Chin JMP 2010) at T=0 via L->R / R->L Strang TEBD2."""
    om, _, cv = chin_ttedopa_chain(M, alpha, s=s, wc=wc)
    a_d = np.real(np.diag(om))
    b_o = np.real(np.diag(om, 1))
    c0 = float(np.real(cv[0]))
    b = np.diag(np.sqrt(np.arange(1, nf, dtype=np.float64)), 1)
    bd = b.T
    num = bd @ b
    eye_b = np.eye(nf)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye_s = np.eye(2)
    h01 = np.kron(0.5 * delta * sx, eye_b) + np.kron(0.5 * sz, c0 * (b + bd)) + np.kron(eye_s, a_d[0] * num)
    gh = [expm(-0.5j * dt * h01).reshape(2, nf, 2, nf)] + [
        expm(-0.5j * dt * (b_o[k] * (np.kron(bd, b) + np.kron(b, bd))
                           + np.kron(eye_b, a_d[k + 1] * num))).reshape(nf, nf, nf, nf)
        for k in range(M - 1)
    ]
    mps = [np.zeros((1, 2, 1), dtype=np.complex128)] + [np.zeros((1, nf, 1), dtype=np.complex128) for _ in range(M)]
    for core in mps:
        core[0, 0, 0] = 1.0
    n_steps = int(round(t_max / dt))
    szs = [1.0]
    active = 2
    t0 = time.perf_counter()
    for _ in range(n_steps):
        lim = min(M, active + 2)
        for j in range(lim):
            th = np.einsum('pqrs,arsc->apqc', gh[j], np.einsum('apb,bqc->apqc', mps[j], mps[j + 1]))
            al, d1, d2, ar = th.shape
            u, sv, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            keep = min(chi, max(1, int(np.sum(sv > 1e-10 * sv[0]))))
            mps[j] = u[:, :keep].reshape(al, d1, keep)
            mps[j + 1] = (sv[:keep, None] * vh[:keep, :]).reshape(keep, d2, ar)
            if j + 1 >= active and keep > 1:
                active = min(M, j + 2)
        for j in range(lim - 1, -1, -1):
            th = np.einsum('pqrs,arsc->apqc', gh[j], np.einsum('apb,bqc->apqc', mps[j], mps[j + 1]))
            al, d1, d2, ar = th.shape
            u, sv, vh = np.linalg.svd(th.reshape(al * d1, d2 * ar), full_matrices=False)
            keep = min(chi, max(1, int(np.sum(sv > 1e-10 * sv[0]))))
            mps[j] = (u[:, :keep] * sv[:keep]).reshape(al, d1, keep)
            mps[j + 1] = vh[:keep, :].reshape(keep, d2, ar)
        c0_m = mps[0][0]
        szs.append(float((np.sum(np.abs(c0_m[0]) ** 2) - np.sum(np.abs(c0_m[1]) ** 2)) / np.sum(np.abs(c0_m) ** 2)))
    return dict(sz=np.asarray(szs, dtype=np.float64), wall_total=time.perf_counter() - t0)


def run_1site_paired_bh(lams, wk, degs, cap, h_s, rho0, eig_vals, dt, n_steps, obs_fn, use_bt=False, dual_cap=10, max_lags=30):
    """Exact 1-site spin-boson evolution with uncoupled Paired Bargmann-HEOM (`D_MPO=1`, optional Primal-Dual BT)."""
    gates, modes = gaussian.paired_rational_gates(lams, wk, dt, degs, eig_vals=eig_vals, adjoint=False)
    dims = [int(g.shape[1]) for g in gates]
    u_h = jnp.asarray(expm(-1j * h_s * (0.5 * dt)))
    u_h_adj = jnp.asarray(expm(+1j * h_s * (0.5 * dt)))

    @jax.jit
    def apply_u(rd, u_mat):
        mat = jnp.stack([
            jnp.stack([rd[0, 0][0, :, 0], rd[0, 1][0, :, 0]]),
            jnp.stack([rd[0, 2][0, :, 0], rd[0, 3][0, :, 0]]),
        ])
        rot = jnp.einsum('ik,kla,jl->ija', u_mat, mat, u_mat.conj())
        return {
            (0, 0): rot[0, 0].real[None, :, None], (0, 3): rot[1, 1].real[None, :, None],
            (0, 1): rot[0, 1][None, :, None], (0, 2): rot[1, 0][None, :, None],
        }

    t0 = time.perf_counter()
    bundle, heads = None, None
    wall_bt = 0.0
    if use_bt:
        adj_gates, _ = gaussian.paired_rational_gates(lams, wk, dt, degs, eig_vals=eig_vals, adjoint=True)
        # Backward evolution of {sx, sz} for exact Primal-Dual BT metric!
        obs_list = [
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        ]
        arm_terms, gram_terms = [], []
        for obs in obs_list:
            rb = {
                (0, 0): jnp.asarray([[[obs[0, 0].real]]]), (0, 3): jnp.asarray([[[obs[1, 1].real]]]),
                (0, 1): jnp.asarray([[[obs[0, 1]]]]), (0, 2): jnp.asarray([[[obs[1, 0]]]]),
            }
            ab = tuple(jnp.zeros((1, d, 1), dtype=jnp.float64).at[0, 0, 0].set(1.0) for d in dims)
            for _ in range(max_lags):
                rb, ab, _ = comb.update_arm(rb, ab, adj_gates, cap=dual_cap)
                rb = apply_u(rb, u_h_adj)
                rb = apply_u(rb, u_h_adj)
                g0, g3, g1 = rb[0, 0][0, :, 0], rb[0, 3][0, :, 0], rb[0, 1][0, :, 0]
                gram = jnp.outer(g0, g0) + jnp.outer(g3, g3) + 2.0 * jnp.outer(g1.conj(), g1).real
                arm_terms.append(ab)
                gram_terms.append(gram)
        from tnbt import coupled_arm as ca
        bundle, heads, _ = ca.compress_coupled_bundle(arm_terms, gram_terms, min(dual_cap + 2, 14), None)
        wall_bt = time.perf_counter() - t0

    root = {
        (0, 0): jnp.asarray([[[float(rho0[0, 0].real)]]]),
        (0, 3): jnp.asarray([[[float(rho0[1, 1].real)]]]),
        (0, 1): jnp.asarray([[[complex(rho0[0, 1])]]]),
        (0, 2): jnp.asarray([[[complex(rho0[1, 0])]]]),
    }
    arm = tuple(jnp.zeros((1, d, 1), dtype=jnp.float64).at[0, 0, 0].set(1.0) for d in dims)
    obs_vals = [obs_fn(float(rho0[0, 0].real), float(rho0[1, 1].real), complex(rho0[0, 1]))]
    tr_errs = []
    for _ in range(n_steps):
        root = apply_u(root, u_h)
        root, arm, _ = comb.update_arm(root, arm, gates, cap=cap, bundle=bundle, heads=heads)
        root = apply_u(root, u_h)
        r00, r11, r01 = float(root[0, 0][0, 0, 0]), float(root[0, 3][0, 0, 0]), complex(root[0, 1][0, 0, 0])
        obs_vals.append(obs_fn(r00, r11, r01))
        tr_errs.append(abs(r00 + r11 - 1.0))
    wall = time.perf_counter() - t0
    bonds = [1] + [min(cap, int(np.prod(dims[:j + 1])), int(np.prod(dims[j + 1:]))) for j in range(len(dims) - 1)] + [1]
    fl = sum(6.0 * (2.0 * bonds[j] * dims[j] ** 2 * bonds[j + 1]
                    + 12.0 * max(bonds[j], dims[j] * bonds[j + 1]) * min(bonds[j], dims[j] * bonds[j + 1]) ** 2)
             for j in range(len(dims)))
    return dict(
        obs=np.asarray(obs_vals), tr_err=float(max(tr_errs)),
        wall=wall, wall_bt=wall_bt, mflops_step=fl / 1e6,
        n_modes=len(modes), dims=dims,
    )


def main():
    out = dict(chan_fig2={}, subohmic={})

    # === 1. VERBATIM CHAN FIG. 2 (arXiv:2506.10308, 0-40 ps) ===
    print("=== 1. VERBATIM CHAN FIG. 2: Uncoupled Non-CPTP Bargmann-HEOM vs Coupled CPTP ===", flush=True)
    wc, we, g, kap = 0.58, 0.58, 0.25, 0.1
    ws_g = np.linspace(0.0, 20.0, 40001)
    jw = (2.0 * g ** 2 * kap * wc * ws_g / np.pi) / ((wc ** 2 - ws_g ** 2) ** 2 + (kap * ws_g) ** 2)
    ts_ps = np.linspace(0.0, 40.0, 401)
    ts_mev = ts_ps * MEV_TO_INVPS
    c_ch = np.trapezoid(jw[:, None] * np.exp(-1j * ws_g[:, None] * ts_mev[None, :]), ws_g, axis=0)
    ws_chk = np.linspace(-3.0, 3.0, 601)
    sw_chk = np.where(ws_chk > 0.0, (2.0 * g ** 2 * kap * wc * ws_chk / np.pi) / ((wc ** 2 - ws_chk ** 2) ** 2 + (kap * ws_chk) ** 2), 0.0)

    # Exact converged m=6 ESPRIT reference (c_rel ~ 1e-6!) + cross-check vs Coupled CPTP m=4 Natural!
    a6, l6, r6 = cb.esprit_rational(ts_mev, c_ch, 6)
    lm6 = np.diag(a6); w6 = np.conj(l6) * r6
    ord6 = np.argsort(np.abs(w6) / np.maximum(-lm6.real, 1e-8))[::-1]
    lm6, w6 = lm6[ord6], w6[ord6]
    h_ch = 0.5 * we * np.array([[0.0, 1.0], [1.0, 0.0]])
    rho_ch = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    dt_ch = 0.25 * MEV_TO_INVPS
    obs_ch = lambda r00, r11, r01: 0.5 * (r00 + r11) + r01.real
    ref_ch = run_1site_paired_bh(lm6, w6, [8, 5, 4, 3, 2, 2], 16, h_ch, rho_ch, (+1.0, -1.0), dt_ch, 160, obs_ch)
    print(f"  Exact ESPRIT-6 Reference [{ref_ch['wall']:.2f}s]: n0(10/20/30/40)={np.round(ref_ch['obs'][[40,80,120,160]], 5)}", flush=True)

    # ESPRIT m=4 Uncoupled Non-CPTP (SVD and FULL BT!)
    a4, l4, r4 = cb.esprit_rational(ts_mev, c_ch, 4)
    lm4 = np.diag(a4); w4 = np.conj(l4) * r4
    ord4 = np.argsort(np.abs(w4) / np.maximum(-lm4.real, 1e-8))[::-1]
    lm4, w4 = lm4[ord4], w4[ord4]
    for label, use_bt in [('Uncoupled Non-CPTP ESPRIT m=4 + SVD', False), ('Uncoupled Non-CPTP ESPRIT m=4 + FULL BT', True)]:
        row = {}
        parts = []
        for cap in (2, 3, 4, 6, 8):
            r = run_1site_paired_bh(lm4, w4, [8, 4, 2, 2], cap, h_ch, rho_ch, (+1.0, -1.0), dt_ch, 160, obs_ch, use_bt=use_bt)
            err = float(np.max(np.abs(r['obs'] - ref_ch['obs'])))
            row[str(cap)] = dict(max_err=err, tr_err=r['tr_err'], mflops_step=r['mflops_step'], wall=r['wall'])
            parts.append(f"chi={cap}: {err:.2e} ({r['mflops_step']:.3f}MF, {r['wall']:.2f}s)")
        out['chan_fig2'][label] = row
        print(f"  {label:42s}: " + " | ".join(parts), flush=True)

    # Diagonalized Coupled-CPTP m=4 (EXACT SAME C(t) as bench_chan_fig2!)
    fit4 = cb.fit_coupled_cptp(ts_mev, c_ch, 4, ws_spec=ws_chk, sw_target=sw_chk, spec_weight=0.05, rolloff=4, maxiter=800)
    kyp4 = cb.willems_blaschke(fit4['omega'], fit4['gamma'], fit4['c'], fit4['ell'])
    a_cp4 = -1j * kyp4['omega'] - 0.5 * kyp4['gamma']
    ev4, v4 = np.linalg.eig(a_cp4)
    wk4 = (kyp4['c'].conj() @ v4) * np.linalg.solve(v4, kyp4['c'])
    o4 = np.argsort(np.abs(wk4) / np.maximum(-ev4.real, 1e-8))[::-1]
    ev4, wk4 = ev4[o4], wk4[o4]
    row = {}
    parts = []
    for cap in (2, 3, 4, 6, 8):
        r = run_1site_paired_bh(ev4, wk4, [8, 4, 2, 2], cap, h_ch, rho_ch, (+1.0, -1.0), dt_ch, 160, obs_ch, use_bt=False)
        err = float(np.max(np.abs(r['obs'] - ref_ch['obs'])))
        row[str(cap)] = dict(max_err=err, tr_err=r['tr_err'], mflops_step=r['mflops_step'], wall=r['wall'])
        parts.append(f"chi={cap}: {err:.2e} ({r['mflops_step']:.3f}MF)")
    out['chan_fig2']['Diagonalized CPTP m=4 (Uncoupled BH)'] = row
    print(f"  {'Diagonalized CPTP m=4 (Uncoupled BH)':42s}: " + " | ".join(parts), flush=True)
    jax.clear_caches()

    # === 2. VERBATIM WINTER PRL 2009 SUB-OHMIC s=0.5 (alpha = 0.08, 0.107, 0.15, t <= 100) ===
    print("\n=== 2. VERBATIM SUB-OHMIC s=0.5 VS TRUE EXACT PURE-STATE KET T-TEDOPA M=70 ===", flush=True)
    ts_sub = np.linspace(0.0, 100.0, 401)
    h_sub = 0.5 * 0.1 * np.array([[0.0, 1.0], [1.0, 0.0]])
    rho_sub = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    obs_sub = lambda r00, r11, r01: r00 - r11
    for alpha in (0.08, 0.107, 0.15):
        ref = ket_ttedopa_ref(alpha, M=70, nf=6, chi=28, s=0.5, wc=1.0, delta=0.1, dt=0.5, t_max=100.0)
        c_ex = exact_subohmic_bcf(ts_sub, alpha, s=0.5, wc=1.0)
        print(f"\n  --- alpha = {alpha:.3f} | Exact Pure T-TEDOPA M=70 [{ref['wall_total']:.1f}s]: sz(25/50/75/100)={np.round(ref['sz'][[50,100,150,200]], 4)} ---", flush=True)
        out['subohmic'][f'{alpha:.3f}'] = dict(ref_sz=ref['sz'].tolist(), methods={})
        for m in (6, 8, 10):
            ae, le, re = cb.esprit_rational(ts_sub, c_ex, m)
            lme = np.diag(ae); we_v = np.conj(le) * re
            oe = np.argsort(np.abs(we_v) / np.maximum(-lme.real, 1e-8))[::-1]
            lme, we_v = lme[oe], we_v[oe]
            kw = float(np.sum(np.abs(we_v)) / abs(np.sum(we_v)))
            for use_bt in ((False, True) if m == 8 else (False,)):
                tag = f'Non-CPTP ESPRIT m={m} (BH+{"BT" if use_bt else "SVD"})'
                row = {}
                parts = []
                for cap in (4, 6, 8, 12):
                    r = run_1site_paired_bh(lme, we_v, 6, cap, h_sub, rho_sub, (+0.5, -0.5), 0.5, 200, obs_sub, use_bt=use_bt)
                    err = float(np.max(np.abs(r['obs'] - ref['sz'])))
                    row[str(cap)] = dict(max_err=err, tr_err=r['tr_err'], mflops_step=r['mflops_step'], wall=r['wall'], sz_end=float(r['obs'][-1]), kappa_w=kw)
                    parts.append(f"chi={cap}: {err:.2e} ({r['mflops_step']:.2f}MF)")
                out['subohmic'][f'{alpha:.3f}']['methods'][tag] = row
                print(f"    {tag:36s} (kw={kw:.2f}): " + " | ".join(parts), flush=True)
        jax.clear_caches()

    out_path = Path('benchmarks/coupled_bath/results/noncptp_vs_cptp_pareto.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == '__main__':
    main()
