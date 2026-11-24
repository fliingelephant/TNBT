"""Exact Quantum Mean-Force Gibbs Equilibrium (Tilted-IID PIMC) for PSII-RC12, Core37 & Core41.

Independent third-axis verification (zero TNBT solver code used):
  rho_MF = Tr_B[exp(-beta * H_tot)] / Z
for multi-site Frenkel-Holstein Hamiltonians with site-dependent Gaussian baths.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from benchmarks.psii import models as psii37
from benchmarks.psii_ct import models as psii_ct

KB_CM_PER_K = 0.6950348


def pimc_mean_force_populations(h_el, k_matsubara_sites, lam_sites, temp_k, *,
                                n_samples=4000, seed=42):
    """Exact tilted-IID imaginary-time path-integral estimator for diag(rho_MF).

    Parameters
    ----------
    h_el : (N, N) float64
        Electronic Hamiltonian in vertical-energy convention (cm^-1).
    k_matsubara_sites : (N, P) float64
        Per-site Matsubara bath kernel K_i(nu_m) = (2/pi) int_0^inf J_i(w) w / (w^2 + nu_m^2) dw (cm^-1)
        at nu_m = (2P/beta) sin(pi m / P), m = 0..P-1. Must satisfy K_i(0) = 2 * lam_sites[i].
    lam_sites : (N,) float64
        Per-site reorganization energy lambda_i (cm^-1).
    temp_k : float
        Temperature in Kelvin.
    """
    n, p_beads = k_matsubara_sites.shape
    beta = 1.0 / (KB_CM_PER_K * float(temp_k))
    dt = beta / p_beads

    # Shift H_el by mean adiabatic energy for numerical stability
    e_ref = float(np.min(np.diag(h_el) - lam_sites))
    h_shift = h_el - e_ref * np.eye(n)
    ev, u_mat = np.linalg.eigh(h_shift)
    eh2 = (u_mat * np.exp(-0.5 * dt * ev)) @ u_mat.T

    # Scale for discrete FFT sampling: <u_{i,k} u_{i,k'}> = (1/P) sum_m (P/beta) K_i(nu_m) e^{i 2pi m (k-k')/P}
    # Since np.fft.ifft has 1/P normalization and fft(N(0,1)) has E|Z_m|^2 = P,
    # E[|ifft(fft(Z) * s_m)|^2] = (1/P) sum_m s_m^2 => s_m = sqrt(K_i(nu_m) * P / beta).
    scale = np.sqrt(np.maximum(k_matsubara_sites, 0.0) * (p_beads / beta))  # (N, P)

    rng = np.random.default_rng(int(seed))
    log_z = np.zeros(n, dtype=np.float64)
    log_z_se = np.zeros(n, dtype=np.float64)

    for site in range(n):
        z_g = rng.normal(0.0, 1.0, size=(n_samples, n, p_beads))
        u = np.fft.ifft(np.fft.fft(z_g, axis=2) * scale[None, :, :], axis=2).real
        q = u.copy()
        q[:, site, :] -= 2.0 * lam_sites[site]

        v = np.zeros((n_samples, n), dtype=np.float64)
        v[:, site] = 1.0
        log_s = np.zeros(n_samples, dtype=np.float64)
        for k in range(p_beads):
            v = v @ eh2
            qk = q[:, :, k]
            s_min = np.min(qk, axis=1)
            log_s += -dt * s_min
            v = (v * np.exp(-dt * (qk - s_min[:, None]))) @ eh2
            vn = np.max(np.abs(v), axis=1)
            v /= vn[:, None]
            log_s += np.log(vn)

        u_bar = np.mean(u[:, site, :], axis=1)
        # Signed weights (strictly positive if off-diagonal signs don't cause negative loop,
        # handle general signs via exact real signed estimator!)
        signs = np.sign(v[:, site])
        lv = log_s + np.log(np.maximum(np.abs(v[:, site]), 1e-300)) + beta * (u_bar - lam_sites[site])
        lm = float(np.max(lv))
        w = signs * np.exp(lv - lm)
        mean_w = float(np.mean(w))
        se_w = float(np.std(w, ddof=1) / math.sqrt(n_samples))
        if mean_w <= 0.0:
            raise RuntimeError(f'Negative/zero Z estimate on site {site}: mean_w={mean_w}')
        log_z[site] = lm + math.log(mean_w)
        log_z_se[site] = se_w / mean_w

    lz_max = float(np.max(log_z))
    z_rel = np.exp(log_z - lz_max)
    z_tot = float(np.sum(z_rel))
    pops = z_rel / z_tot
    # Delta-method standard error on normalized populations
    se_z = z_rel * log_z_se
    se_pops = np.sqrt(((1.0 - pops) * se_z / z_tot) ** 2 + (pops / z_tot) ** 2 * (np.sum(se_z**2) - se_z**2))
    return pops, se_pops


def test_exact_fock_asymmetric_dimer():
    """Verify exactness against full Fock-space expm(-beta H) on asymmetric-lambda dimer."""
    temp_k = 300.0
    beta = 1.0 / (KB_CM_PER_K * temp_k)
    # 2 sites, different frequencies & different lambdas (200 vs 800 cm^-1), negative coupling (tests signs!)
    h_el = np.array([[0.0, -90.0], [-90.0, 550.0]], dtype=np.float64)
    w_modes = np.array([250.0, 400.0])
    s_hr = np.array([0.8, 2.0])  # lam = [200, 800] cm^-1 => E_00 = [-200, -250] cm^-1!
    lam = w_modes * s_hr

    # Exact Fock-space expm(-beta H)
    nf = 22
    a = np.diag(np.sqrt(np.arange(1, nf, dtype=np.float64)), 1)
    adag = a.T
    x_op = a + adag
    n_op = adag @ a
    eye_f = np.eye(nf)

    # Basis: |site> x |n0> x |n1>, dim = 2 * nf * nf = 968
    h_tot = np.kron(h_el, np.eye(nf * nf))
    h_tot += np.kron(np.eye(2), w_modes[0] * np.kron(n_op, eye_f) + w_modes[1] * np.kron(eye_f, n_op))
    p0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    p1 = np.array([[0.0, 0.0], [0.0, 1.0]])
    h_tot += np.kron(p0, (w_modes[0] * math.sqrt(s_hr[0])) * np.kron(x_op, eye_f))
    h_tot += np.kron(p1, (w_modes[1] * math.sqrt(s_hr[1])) * np.kron(eye_f, x_op))

    ev, u = np.linalg.eigh(h_tot)
    w_boltz = np.exp(-beta * (ev - ev[0]))
    w_boltz /= w_boltz.sum()
    p_exact_0 = float(np.sum((u[:nf * nf, :] ** 2) @ w_boltz))
    p_exact = np.array([p_exact_0, 1.0 - p_exact_0])

    # Independent PIMC with P=32
    p_beads = 32
    nu_m = (2.0 * p_beads / beta) * np.sin(np.pi * np.arange(p_beads) / p_beads)
    k_mat = np.zeros((2, p_beads), dtype=np.float64)
    for i in range(2):
        k_mat[i] = 2.0 * (w_modes[i] ** 3) * s_hr[i] / (w_modes[i] ** 2 + nu_m**2)
    p_pimc, se_pimc = pimc_mean_force_populations(h_el, k_mat, lam, temp_k, n_samples=4000, seed=7)
    err = float(np.max(np.abs(p_pimc - p_exact)))
    print(f'[SANITY CHECK: Asymmetric Dimer lam={lam.tolist()}]')
    print(f'  Exact Fock expm : p0={p_exact[0]:.5f}, p1={p_exact[1]:.5f}')
    print(f'  Quantum PIMC 32 : p0={p_pimc[0]:.5f} +/- {se_pimc[0]:.5f}, p1={p_pimc[1]:.5f} (err={err:.5f})')
    assert err < max(5.0 * se_pimc[0], 0.0025), f'Sanity check failed: err={err}'


def matsubara_kernel_drude(nu_m, lam_d=35.0, om_d=40.0, uv_cut=2000.0):
    w = np.linspace(1e-3, 12000.0, 60000)
    lam_eff = lam_d * (uv_cut + om_d) / uv_cut
    jw = 2.0 * lam_eff * w * om_d / (w**2 + om_d**2) * (uv_cut**2 / (w**2 + uv_cut**2))
    lam_ex = float(np.trapezoid(jw / (np.pi * w), w))
    k_m = np.array([float((2.0 / np.pi) * np.trapezoid(jw * w / (w**2 + nu**2), w)) for nu in nu_m])
    return k_m, lam_ex


def matsubara_kernel_renger(nu_m, s0=0.5):
    w = np.linspace(1e-3, 3000.0, 30000)
    # J(w) = pi * w^2 * jw_renger(w)
    jw_over_pi = (w**2) * psii37._renger_jw(w, s0=s0)
    lam_ex = float(np.trapezoid(jw_over_pi / w, w))
    k_m = np.array([float(2.0 * np.trapezoid(jw_over_pi * w / (w**2 + nu**2), w)) for nu in nu_m])
    return k_m, lam_ex


def matsubara_kernel_vib48(nu_m, w_v, s_v, g_v):
    """Exact Matsubara kernel for underdamped Brownian oscillators:
        J_j(w) = 2 * lam_j * w_j^2 * g_j * w / ((w^2 - w_j^2)^2 + g_j^2 w^2)
    or undamped limit g_j -> 0: K_j(nu) = 2 * w_j^3 * S_j / (w_j^2 + nu^2).
    """
    k_m = np.zeros_like(nu_m, dtype=np.float64)
    lam_v = 0.0
    for wj, sj, gj in zip(w_v, s_v, g_v):
        # Match tnbt damped mode definition: c^2 = S * w^2, pole = -g/2 +/- i*w -> lam = S w^3 / (w^2 + g^2/4)
        lam_j = sj * (wj**3) / (wj**2 + 0.25 * gj**2)
        lam_v += lam_j
        if gj <= 1e-9:
            k_m += 2.0 * (wj**3) * sj / (wj**2 + nu_m**2)
        else:
            # Exact analytic contour integral for damped oscillator matching tnbt's C(t) = c^2 e^{-(g/2 + i w)t}
            # Wait: for harmonic underdamped BO with damping gj, K_j(nu) = 2 * lam_j * w0^2 / (w0^2 + nu^2 + gj*nu)
            w0_sq = wj**2 + 0.25 * gj**2
            k_m += 2.0 * lam_j * w0_sq / (w0_sq + nu_m**2 + gj * np.abs(nu_m))
    return k_m, float(lam_v)


def bare_polaron_boltzmann(h_el, lam_sites, temp_k):
    """Exact zero-coupling adiabatic Boltzmann (for reference) and bare H_el Boltzmann."""
    beta = 1.0 / (KB_CM_PER_K * float(temp_k))
    e00 = np.diag(h_el) - lam_sites
    w00 = np.exp(-beta * (e00 - np.min(e00)))
    w00 /= w00.sum()
    ev, u = np.linalg.eigh(h_el)
    wb = np.exp(-beta * (ev - ev[0]))
    wb /= wb.sum()
    p_bare = (u**2) @ wb
    return w00, p_bare


def main():
    test_exact_fock_asymmetric_dimer()
    results = {}

    # 1. PSII-RC12 @ 300 K (drude0 & drude48, P=32 & P=64 convergence)
    print('\n=== 1. PSII-RC12 @ 300 K Exact Quantum Mean-Force Gibbs Equilibrium ===')
    for bath in ('drude0', 'drude48'):
        case, meta, h_use, _ = psii_ct.build_psii_rc12_case(temp_k=300.0, bath=bath)
        scales = np.concatenate([np.ones(8), psii_ct.CT4_BATH_SCALE])
        beta = 1.0 / (KB_CM_PER_K * 300.0)
        for p_beads in (32, 64):
            nu_m = (2.0 * p_beads / beta) * np.sin(np.pi * np.arange(p_beads) / p_beads)
            k_d, lam_d = matsubara_kernel_drude(nu_m, 35.0, 40.0)
            if bath == 'drude48':
                w_v, g_v, s_v, _, _ = psii_ct._vib48_modes(300.0, vib_gamma=10.087, use_fleming_csv=False)
                k_v, lam_v = matsubara_kernel_vib48(nu_m, w_v, s_v, g_v)
                k_base, lam_base = k_d + k_v, lam_d + lam_v
            else:
                k_base, lam_base = k_d, lam_d
            k_sites = scales[:, None] * k_base[None, :]
            lam_sites = scales * lam_base
            # Note: adjust diagonal so E_00 matches exact model meta['e00_sites']
            h_exact = h_use.copy()
            h_exact[np.diag_indices_from(h_exact)] = np.asarray(meta['e00_sites']) + lam_sites
            pops, se = pimc_mean_force_populations(h_exact, k_sites, lam_sites, 300.0, n_samples=4000, seed=101 + p_beads)
            ct_tot = float(pops[8:].sum())
            ct_se = float(np.sqrt(np.sum(se[8:] ** 2)))
            print(f'  RC12 {bath:7s} P={p_beads:2d}: FE={pops[:8].sum():.4f}, CT_tot={ct_tot:.4f}+/-{ct_se:.4f} '
                  f'[PD2+PD1-={pops[8]:.4f}, Chl+Pheo-={pops[9]:.4f}, PD1+Chl-={pops[10]:.4f}, PD1+Pheo-={pops[11]:.4f}]')
            if p_beads == 64:
                p_e00, _ = bare_polaron_boltzmann(h_exact, lam_sites, 300.0)
                print(f'    (zero-coupling E_00 Boltzmann: FE={p_e00[:8].sum():.4f}, CT_tot={p_e00[8:].sum():.4f}, PD1+Pheo-={p_e00[11]:.4f})')
                results[f'rc12_300k_{bath}'] = dict(
                    pops=pops.tolist(), se=se.tolist(), ct_tot=ct_tot, ct_se=ct_se,
                    fe_tot=float(pops[:8].sum()), e00_boltz_ct=float(p_e00[8:].sum()),
                )

    # 2. PSII-Core37 @ 300 K (no CT: B777 & B777+48vib)
    print('\n=== 2. PSII-Core37 (No CT) @ 300 K Exact Quantum Mean-Force Gibbs Equilibrium ===')
    h37, flags37, _, _, _, vib48 = psii37.load_psii_core_raw()
    s_low_37 = np.array([(0.65 / 0.50) if fl in (1, 2) else 1.0 for fl in flags37], dtype=np.float64)
    for include_v48 in (False, True):
        tag = 'b777_v48' if include_v48 else 'b777'
        beta = 1.0 / (KB_CM_PER_K * 300.0)
        for p_beads in (32, 64):
            nu_m = (2.0 * p_beads / beta) * np.sin(np.pi * np.arange(p_beads) / p_beads)
            k_r, lam_r = matsubara_kernel_renger(nu_m, s0=0.5)
            if include_v48:
                w_v, g_v, s_v, _, _ = psii_ct._vib48_modes(300.0, vib_gamma=None, use_fleming_csv=True)
                k_v, lam_v = matsubara_kernel_vib48(nu_m, w_v, s_v, g_v)
            else:
                k_v, lam_v = np.zeros_like(k_r), 0.0
            k_sites = s_low_37[:, None] * k_r[None, :] + k_v[None, :]
            lam_sites = s_low_37 * lam_r + lam_v
            pops, se = pimc_mean_force_populations(h37, k_sites, lam_sites, 300.0, n_samples=3000, seed=201 + p_beads)
            p_rc = float(pops[psii37.RC_LOCAL].sum())
            p_cp43 = float(pops[psii37.CP43_LOCAL].sum())
            p_cp47 = float(pops[psii37.CP47_LOCAL].sum())
            p_trap = float(pops[psii37.CP47_RED_TRAP_LOCAL])
            se_rc = float(np.sqrt(np.sum(se[psii37.RC_LOCAL] ** 2)))
            print(f'  Core37 {tag:8s} P={p_beads:2d}: RC={p_rc:.4f}+/-{se_rc:.4f}, CP43={p_cp43:.4f}, CP47={p_cp47:.4f} (trap617={p_trap:.4f})')
            if p_beads == 64:
                _, p_bare = bare_polaron_boltzmann(h37, lam_sites, 300.0)
                print(f'    (bare H37 Boltzmann: RC={p_bare[psii37.RC_LOCAL].sum():.4f}, CP43={p_bare[psii37.CP43_LOCAL].sum():.4f}, CP47={p_bare[psii37.CP47_LOCAL].sum():.4f}, trap617={p_bare[21]:.4f})')
                results[f'core37_300k_{tag}'] = dict(
                    p_rc=p_rc, se_rc=se_rc, p_cp43=p_cp43, p_cp47=p_cp47, p_trap=p_trap,
                    bare_rc=float(p_bare[psii37.RC_LOCAL].sum()), bare_trap=float(p_bare[21]),
                    pops=pops.tolist(), se=se.tolist(),
                )

    # 3. PSII-Core41 @ 300 K (with 4 Explicit CT: B777 & B777+48vib)
    print('\n=== 3. PSII-Core41 (With 4 Explicit CT) @ 300 K Exact Quantum Mean-Force Gibbs Equilibrium ===')
    for include_v48 in (False, True):
        tag = 'b777_v48' if include_v48 else 'b777'
        case, meta, h41, _ = psii_ct.build_psii_core41_case(temp_k=300.0, include_vib48=include_v48)
        s_low_41 = np.concatenate([s_low_37, (0.65 / 0.50) * psii_ct.CT4_BATH_SCALE])
        s_vib_41 = np.concatenate([np.ones(37), psii_ct.CT4_BATH_SCALE])
        beta = 1.0 / (KB_CM_PER_K * 300.0)
        p_beads = 64
        nu_m = (2.0 * p_beads / beta) * np.sin(np.pi * np.arange(p_beads) / p_beads)
        k_r, lam_r = matsubara_kernel_renger(nu_m, s0=0.5)
        if include_v48:
            w_v, g_v, s_v, _, _ = psii_ct._vib48_modes(300.0, vib_gamma=None, use_fleming_csv=True)
            k_v, lam_v = matsubara_kernel_vib48(nu_m, w_v, s_v, g_v)
        else:
            k_v, lam_v = np.zeros_like(k_r), 0.0
        k_sites = s_low_41[:, None] * k_r[None, :] + s_vib_41[:, None] * k_v[None, :]
        lam_sites = s_low_41 * lam_r + s_vib_41 * lam_v
        h_exact = h41.copy()
        h_exact[np.diag_indices_from(h_exact)] = np.asarray(meta['e00_sites']) + lam_sites
        pops, se = pimc_mean_force_populations(h_exact, k_sites, lam_sites, 300.0, n_samples=3000, seed=301)
        p_rc = float(pops[psii37.RC_LOCAL].sum())
        p_ct = float(pops[37:].sum())
        p_cp43 = float(pops[psii37.CP43_LOCAL].sum())
        p_cp47 = float(pops[psii37.CP47_LOCAL].sum())
        print(f'  Core41 {tag:8s} P=64: RC_FE={p_rc:.4f}, CT_tot={p_ct:.4f}+/-{np.sqrt(np.sum(se[37:]**2)):.4f} '
              f'(PD1+Pheo-={pops[40]:.4f}), CP43={p_cp43:.4f}, CP47={p_cp47:.4f}')
        results[f'core41_300k_{tag}'] = dict(
            p_rc=p_rc, p_ct=p_ct, p_cp43=p_cp43, p_cp47=p_cp47,
            ct_each=pops[37:].tolist(), se_ct=float(np.sqrt(np.sum(se[37:] ** 2))),
            pops=pops.tolist(), se=se.tolist(),
        )

    out_path = Path(__file__).resolve().parent / 'results_rc12' / 'pimc_mean_force_equilibrium.json'
    out_path.write_text(json.dumps(results, indent=2))
    print(f'\nSaved exact PIMC equilibrium summary to {out_path}')


if __name__ == '__main__':
    main()
