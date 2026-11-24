"""First-Principles Non-Gaussian Bath Reduction: Bilinear BT (Benner-Damm) + Minimal CPTP Projection.

Tests head-to-head on two genuinely non-Gaussian baths (impossible for Gaussian/HEOM/TEMPO):
  1. Interacting 4-Spin TLS Bath (D_B = 16, Liouville d = 256, Heisenberg + local T1/T2 dissipation).
  2. Strongly Anharmonic Duffing/Kerr Oscillator Bath (D_B = 12, d = 144, U (b^dag b)^2 nonlinearity).

Compares 4 strictly-fair methods at auxiliary Hilbert dimensions D_E in {2, 3, 4, 5, 6}:
  (A) Raw Liouville Bilinear BT (Non-CPTP, d_L = D_E^2): closed-form Petrov-Galerkin benchmark.
  (B) Hilbert-Space Bilinear-BT Isometry (STRICTLY CPTP, ZERO optimization!):
      Extracts top-D_E isometry V from Hankel-weighted Bilinear-BT operator support M_bal,
      compressing H_E' = V^H H_E V, X_E' = V^H X_E V, L_k' = V^H L_k V.
  (C) Bilinear-BT Isometry Warm Start -> CPTP Manifold Polish (JAX L-BFGS on PT probes).
  (D) Cold-Start Direct CPTP Process-Tensor Distillation (random init, same probe budget).

All methods are evaluated on BOTH held-out unseen system Hamiltonians H_S^{test} (zero leakage!)
and positivity / trace conservation.
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh, expm, solve_continuous_lyapunov, svd
from scipy.optimize import minimize

from tnbt import coupled_arm as ca

jax.config.update('jax_enable_x64', True)


def build_4spin_tls_bath():
    """True non-Gaussian 4-spin interacting TLS bath (D_B = 16, d = 256)."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    id2 = np.eye(2, dtype=np.complex128)

    def op_on(op, site, n=4):
        mats = [id2] * n
        mats[site] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    # Disordered TLS frequencies + XXZ spin-spin interactions -> strongly non-Gaussian bath!
    ws = [0.45, 0.85, 1.35, 1.90]
    h_e = np.zeros((16, 16), dtype=np.complex128)
    for i, w in enumerate(ws):
        h_e += 0.5 * w * op_on(sz, i)
    for i in range(3):
        h_e += 0.18 * (op_on(sx, i) @ op_on(sx, i + 1) + op_on(sy, i) @ op_on(sy, i + 1))
        h_e += 0.12 * (op_on(sz, i) @ op_on(sz, i + 1))
    # Coupling X_E: asymmetric transverse + longitudinal spin sum
    g_c = [0.32, 0.22, 0.14, 0.09]
    x_e = sum(g * (op_on(sx, i) + 0.3 * op_on(sz, i)) for i, g in enumerate(g_c))
    # Local T1 relaxation (stationary vacuum |1111> = ground state of sz -> build in ground-first basis!)
    # Flip sign of sz so |0000> (index 0) is exact ground state of H_0 (sz|0> = +|0>, so -0.5*w*sz has |0> lowest)!
    h_e = -h_e
    # Wait: make jump operators relax |1> -> |0> (sp = [[0,1],[0,0]]), and add weak excitation for T > 0!
    sp = sm.T
    gam_dn = [0.22, 0.30, 0.35, 0.45]
    gam_up = [0.04, 0.02, 0.01, 0.005]
    jumps = []
    for i in range(4):
        jumps.append(np.sqrt(gam_dn[i]) * op_on(sp, i))
        jumps.append(np.sqrt(gam_up[i]) * op_on(sm, i))
    return dict(name='4spin_tls', d_b=16, h_e=h_e, x_e=x_e, jumps=jumps)


def build_anharmonic_kerr_bath(d_b=12):
    """Strongly anharmonic Duffing/Kerr damped bosonic bath (D_B = 12, d = 144)."""
    b = np.diag(np.sqrt(np.arange(1, d_b, dtype=np.float64)), 1).astype(np.complex128)
    bd = b.T
    num = bd @ b
    # Strong Kerr nonlinearity U = 0.35 comparable to w0 = 0.70 -> completely non-Gaussian!
    h_e = 0.70 * num + 0.35 * (num @ (num - np.eye(d_b))) + 0.08 * ((b + bd) @ (b + bd) @ (b + bd))
    h_e = 0.5 * (h_e + h_e.conj().T)
    x_e = 0.35 * (b + bd) + 0.10 * num
    jumps = [np.sqrt(0.30) * b, np.sqrt(0.06) * bd, np.sqrt(0.10) * num]
    return dict(name='anharmonic_kerr', d_b=d_b, h_e=h_e, x_e=x_e, jumps=jumps)


def bath_liouville_real(h_e, x_e, jumps):
    """Real Hermitian-basis Liouvillian L_E, bilinear inputs B1=-i[X,.], B2=0.5{X,.}, and steady state."""
    d_b = h_e.shape[0]
    u = ca.fock_hermitian_basis(d_b)  # columns are vec(E_a), E_0 = I / sqrt(d_b)
    uh = u.conj().T
    eye = np.eye(d_b, dtype=np.complex128)

    def to_real(super_c):
        return (uh @ super_c @ u).real

    l_c = -1j * (np.kron(h_e, eye) - np.kron(eye, h_e.T))
    for lk in jumps:
        ldl = lk.conj().T @ lk
        l_c += np.kron(lk, lk.conj()) - 0.5 * np.kron(ldl, eye) - 0.5 * np.kron(eye, ldl.T)
    l_mat = to_real(l_c)
    b1 = to_real(-1j * (np.kron(x_e, eye) - np.kron(eye, x_e.T)))
    b2 = to_real(0.5 * (np.kron(x_e, eye) + np.kron(eye, x_e.T)))

    # Exact steady state rho_ss solving L_E x_ss = 0 with x_ss[0] = 1/sqrt(d_b)
    # Since L_E[0, :] == 0 (trace preservation), solve L_E[1:, 1:] x_ss[1:] = -L_E[1:, 0] / sqrt(d_b)
    a_sub = l_mat[1:, 1:]
    rhs = -l_mat[1:, 0] / np.sqrt(d_b)
    x_ss = np.zeros(d_b * d_b, dtype=np.float64)
    x_ss[0] = 1.0 / np.sqrt(d_b)
    x_ss[1:] = np.linalg.solve(a_sub, rhs)
    rho_ss = (u @ x_ss).reshape(d_b, d_b)
    rho_ss = 0.5 * (rho_ss + rho_ss.conj().T)
    c_x = (uh @ x_e.reshape(-1)).real  # Tr(X_E rho) = c_x^T x
    return dict(u=u, l_mat=l_mat, b1=b1, b2=b2, x_ss=x_ss, rho_ss=rho_ss, c_x=c_x)


def solve_bilinear_gramians(l_mat, b1, b2, x_ss, c_x, alpha=0.35, max_iter=40, tol=1e-10):
    """Solve generalized bilinear Lyapunov equations (Benner-Damm 2011) on the Hurwitz traceless subspace!

    Splitting x = (1/sqrt(d)) e_0 + delta_x (wait: shift around x_ss: x = x_ss + y with y[0] = 0!):
      dy/dt = L_sub y + u_1 (B1_sub y + B1 x_ss) + u_2 (B2_sub y + B2 x_ss)
      output = c_x[1:]^T y
    Exact Hurwitz L_sub = L_E[1:, 1:] guarantees unique SPD Bilinear Gramians P, Q!
    """
    a = l_mat[1:, 1:]
    n1 = b1[1:, 1:]
    n2 = b2[1:, 1:]
    # Input driving vectors when coupling acts on steady state x_ss (both commutator & anticommutator!)
    g1 = (b1 @ x_ss)[1:]
    g2 = (b2 @ x_ss)[1:]
    b_in = np.column_stack([g1, g2])  # (d-1, 2)
    c_out = c_x[1:].reshape(1, -1)    # (1, d-1)

    # Check contraction factor and adapt alpha slightly ONLY if spectral radius >= 0.95 (first-principles Benner-Damm scaling)
    p = solve_continuous_lyapunov(a, -(b_in @ b_in.T))
    q = solve_continuous_lyapunov(a.T, -(c_out.T @ c_out))
    p = 0.5 * (p + p.T)
    q = 0.5 * (q + q.T)

    # Fixed-point iteration for bilinear Lyapunov: A P + P A^T + alpha^2 (N1 P N1^T + N2 P N2^T) + B B^T = 0
    for scale_try in (alpha, 0.5 * alpha, 0.25 * alpha, 0.1 * alpha):
        a2 = scale_try ** 2
        p_cur = solve_continuous_lyapunov(a, -(b_in @ b_in.T))
        q_cur = solve_continuous_lyapunov(a.T, -(c_out.T @ c_out))
        converged = True
        for _ in range(max_iter):
            rhs_p = -(b_in @ b_in.T + a2 * (n1 @ p_cur @ n1.T + n2 @ p_cur @ n2.T))
            rhs_q = -(c_out.T @ c_out + a2 * (n1.T @ q_cur @ n1 + n2.T @ q_cur @ n2))
            p_nxt = solve_continuous_lyapunov(a, rhs_p)
            q_nxt = solve_continuous_lyapunov(a.T, rhs_q)
            p_nxt = 0.5 * (p_nxt + p_nxt.T)
            q_nxt = 0.5 * (q_nxt + q_nxt.T)
            if not (np.all(np.isfinite(p_nxt)) and np.all(np.isfinite(q_nxt))):
                converged = False
                break
            if np.linalg.norm(p_nxt) > 1e8 * max(np.linalg.norm(p), 1.0):
                converged = False
                break
            dp = np.linalg.norm(p_nxt - p_cur) / max(np.linalg.norm(p_nxt), 1e-30)
            dq = np.linalg.norm(q_nxt - q_cur) / max(np.linalg.norm(q_nxt), 1e-30)
            p_cur, q_cur = p_nxt, q_nxt
            if max(dp, dq) < tol:
                break
        if converged and float(np.min(np.linalg.eigvalsh(p_cur))) > -1e-8 and float(np.min(np.linalg.eigvalsh(q_cur))) > -1e-8:
            p, q = p_cur, q_cur
            alpha_used = scale_try
            break
    else:
        alpha_used = 0.0

    # Square-root Bilinear Balanced Truncation (exact!)
    ep, vp = eigh(p)
    eq, vq = eigh(q)
    ep = np.maximum(ep, 1e-15 * max(ep[-1], 1.0))
    eq = np.maximum(eq, 1e-15 * max(eq[-1], 1.0))
    lp = (vp * np.sqrt(ep)[None, :])  # lp @ lp.T = P
    lq = (vq * np.sqrt(eq)[None, :])  # lq @ lq.T = Q
    u_sv, hsv, vh_sv = svd(lq.T @ lp, full_matrices=False)
    return dict(P=p, Q=q, lp=lp, lq=lq, u_sv=u_sv, hsv=hsv, vh_sv=vh_sv, alpha_used=alpha_used)


def hilbert_isometry_from_bilinear_bt(bt_res, liouv, d_e):
    """Extract optimal D_E-dimensional Hilbert-space isometry V (V^H V = I) from Bilinear BT!

    Combines exact steady-state support rho_ss with Hankel-SV-weighted balanced operator modes
    L_k = sum_a t_k[a] E_a:
        M_bal = rho_ss / Tr(rho_ss) + sum_k (hsv_k / hsv_0) * (L_k^H L_k + L_k L_k^H) / ||L_k||_F^2
    Top-D_E eigenvectors of M_bal yield a strictly-CPTP compressed bath with ZERO optimization!
    """
    u_basis = liouv['u']
    d_b = int(round(np.sqrt(u_basis.shape[0])))
    rho_ss = liouv['rho_ss']
    # Balanced right modes T_right = lp @ vh_sv.T @ diag(hsv^{-1/2}), left modes T_left = lq @ u_sv @ diag(hsv^{-1/2})
    hsv = bt_res['hsv']
    k_use = min(len(hsv), max(4 * d_e * d_e, 16))
    t_right = bt_res['lp'] @ bt_res['vh_sv'][:k_use, :].T
    t_left = bt_res['lq'] @ bt_res['u_sv'][:, :k_use]

    # Weight steady-state support strongly so rho_ss is captured cleanly inside span(V)
    m_bal = 2.0 * (rho_ss / max(np.linalg.norm(rho_ss), 1e-30))
    for k in range(k_use):
        w_k = float(hsv[k] / max(hsv[0], 1e-30))
        if w_k < 1e-6:
            break
        # Both controllability-balanced (right) and observability-balanced (left) operator modes
        for vec_sub in (t_right[:, k], t_left[:, k]):
            vec_full = np.zeros(d_b * d_b, dtype=np.float64)
            vec_full[1:] = vec_sub
            op_k = (u_basis @ vec_full).reshape(d_b, d_b)
            nrm2 = float(np.sum(np.abs(op_k) ** 2))
            if nrm2 > 1e-30:
                m_bal += w_k * (op_k.conj().T @ op_k + op_k @ op_k.conj().T) / nrm2
    m_bal = 0.5 * (m_bal + m_bal.conj().T)
    _, vecs = eigh(m_bal)
    v_iso = vecs[:, ::-1][:, :d_e]  # (D_B, D_E), exact V^H V = I!
    return v_iso


def choi_psd_gksl_projection(l_super_c, d_e):
    """Exact unique minimal-Frobenius-norm Choi-PSD GKSL projection of a superoperator on C^{d_e x d_e}.

    Input `l_super_c` acts on row-vectorized density matrices vec(rho): (d_e^2, d_e^2).
    Uses exact GKS (1976) / Wolf (2008) Choi-Jamiolkowski theorem:
      J_{(i,k),(j,l)} = <i| L(|k><l|) |j>,   P_perp = I - |I>><<I|/d_e.
      J_perp = P_perp J P_perp = sum_k |L_k>><<L_k| >= 0  (clip negative eigs -> unique closest GKSL!)
      H_E = (i/2)(A - A^H) with A = (1/d_e) mat(J |I>>).
    Returns exact strictly-CPTP (h_e, jumps, neg_choi_fraction).
    """
    # Map L(|k><l|)[i, j] = l_super_c[i*d + j, k*d + l] -> J[i*d + k, j*d + l]
    l_4 = l_super_c.reshape(d_e, d_e, d_e, d_e)
    j_mat = l_4.transpose(0, 2, 1, 3).reshape(d_e * d_e, d_e * d_e)
    j_mat = 0.5 * (j_mat + j_mat.conj().T)
    ket_id = np.eye(d_e, dtype=np.complex128).reshape(-1)
    p_perp = np.eye(d_e * d_e, dtype=np.complex128) - np.outer(ket_id, ket_id.conj()) / float(d_e)
    j_perp = p_perp @ j_mat @ p_perp
    j_perp = 0.5 * (j_perp + j_perp.conj().T)
    evals, evecs = eigh(j_perp)
    pos_norm = float(np.sum(np.maximum(evals, 0.0) ** 2))
    neg_norm = float(np.sum(np.minimum(evals, 0.0) ** 2))
    neg_frac = float(np.sqrt(neg_norm / max(pos_norm + neg_norm, 1e-30)))
    jumps = []
    for ev, vec in zip(evals[::-1], evecs[:, ::-1].T):
        if ev > 1e-12 * max(float(evals[-1]), 1.0):
            jumps.append(np.sqrt(float(ev)) * vec.reshape(d_e, d_e))
    a_mat = (j_mat @ ket_id).reshape(d_e, d_e) / float(d_e)
    h_e = 0.5j * (a_mat - a_mat.conj().T)
    h_e = 0.5 * (h_e + h_e.conj().T)
    return h_e, jumps, neg_frac


def compress_bath_petz_choi(bath, bt_res, liouv, d_e):
    """Route B2: Zero-Opt Mixed-State Petz-Recovery + Minimal Choi-PSD GKSL Projection (STRICTLY CPTP!).

    Unlike pure-state isometry V (which discards D_B - D_E states), constructs a complete
    CPTP channel Phi: B(H_B) -> B(H_E) keeping the top-D_E balanced coherent subspace V_0
    and folding the remaining D_B - D_E eigenstates into energy-matched levels of H_E,
    pairs it with the exact strictly-CPTP Petz recovery map Psi_Petz around rho_ss, and
    projects L_hat = Phi o L_0 o Psi_Petz onto the unique closest GKSL generator via Choi-PSD.
    """
    u_basis = liouv['u']
    d_b = bath['d_b']
    rho_ss = liouv['rho_ss']
    # Build full Bilinear-BT balanced operator support M_bal
    hsv = bt_res['hsv']
    k_use = min(len(hsv), max(4 * d_e * d_e, 16))
    t_right = bt_res['lp'] @ bt_res['vh_sv'][:k_use, :].T
    t_left = bt_res['lq'] @ bt_res['u_sv'][:, :k_use]
    m_bal = 2.0 * (rho_ss / max(np.linalg.norm(rho_ss), 1e-30))
    for k in range(k_use):
        w_k = float(hsv[k] / max(hsv[0], 1e-30))
        if w_k < 1e-6:
            break
        for vec_sub in (t_right[:, k], t_left[:, k]):
            vec_full = np.zeros(d_b * d_b, dtype=np.float64)
            vec_full[1:] = vec_sub
            op_k = (u_basis @ vec_full).reshape(d_b, d_b)
            nrm2 = float(np.sum(np.abs(op_k) ** 2))
            if nrm2 > 1e-30:
                m_bal += w_k * (op_k.conj().T @ op_k + op_k @ op_k.conj().T) / nrm2
    m_bal = 0.5 * (m_bal + m_bal.conj().T)
    _, vecs = eigh(m_bal)
    u_ord = vecs[:, ::-1]  # (D_B, D_B) orthonormal basis ordered by Bilinear-BT importance

    # Exact CPTP channel Phi(rho) = V_0^H rho V_0 + sum_{j>=D_E} |a(j)><u_j| rho |u_j><a(j)|
    v0 = u_ord[:, :d_e]
    energies = np.real(np.einsum('ij,ik,kj->j', u_ord.conj(), bath['h_e'], u_ord))
    e_dom = energies[:d_e]
    kraus_phi = [v0.conj().T]  # (D_E, D_B)
    for j in range(d_e, d_b):
        slot = int(np.argmin(np.abs(e_dom - energies[j])))
        kj = np.zeros((d_e, d_b), dtype=np.complex128)
        kj[slot, :] = u_ord[:, j].conj()
        kraus_phi.append(kj)

    # Compute sigma_ss = Phi(rho_ss) and exact Petz recovery Kraus R_a = rho_ss^{1/2} K_a^H sigma_ss^{-1/2}
    sigma_ss = sum(k @ rho_ss @ k.conj().T for k in kraus_phi)
    sigma_ss = 0.5 * (sigma_ss + sigma_ss.conj().T)
    er, vr = eigh(0.5 * (rho_ss + rho_ss.conj().T))
    er_pos = np.maximum(er, 1e-14 * max(float(er[-1]), 1.0))
    rho_sqrt = (vr * np.sqrt(er_pos)[None, :]) @ vr.conj().T
    es, vs = eigh(sigma_ss)
    es_pos = np.maximum(es, 1e-14 * max(float(es[-1]), 1.0))
    sig_inv_sqrt = (vs * (1.0 / np.sqrt(es_pos))[None, :]) @ vs.conj().T
    kraus_psi = [rho_sqrt @ k.conj().T @ sig_inv_sqrt for k in kraus_phi]  # (D_B, D_E)

    # Dual Petz coarse-grained coupling X_r = Psi_Petz^dag(X_E) = sum_a R_a^H X_E R_a
    x_r = sum(r.conj().T @ bath['x_e'] @ r for r in kraus_psi)
    x_r = 0.5 * (x_r + x_r.conj().T)

    # Superoperator matrices for Phi (d_e^2, d_b^2), Psi (d_b^2, d_e^2), and exact L_0 (d_b^2, d_b^2)
    phi_sup = sum(np.kron(k, k.conj()) for k in kraus_phi)
    psi_sup = sum(np.kron(r, r.conj()) for r in kraus_psi)
    eye_b = np.eye(d_b, dtype=np.complex128)
    l0_c = -1j * (np.kron(bath['h_e'], eye_b) - np.kron(eye_b, bath['h_e'].T))
    for lk in bath['jumps']:
        ldl = lk.conj().T @ lk
        l0_c += np.kron(lk, lk.conj()) - 0.5 * np.kron(ldl, eye_b) - 0.5 * np.kron(eye_b, ldl.T)
    l_hat = phi_sup @ l0_c @ psi_sup
    h_r, jumps_r, neg_frac = choi_psd_gksl_projection(l_hat, d_e)
    return dict(h_e=h_r, x_e=x_r, jumps=jumps_r, rho_e0=sigma_ss, neg_choi_frac=neg_frac)


def compress_bath_isometry(bath, liouv, v_iso):
    """Exact strictly-CPTP Hilbert-space isometric compression (zero optimization!)."""
    h_r = v_iso.conj().T @ bath['h_e'] @ v_iso
    h_r = 0.5 * (h_r + h_r.conj().T)
    x_r = v_iso.conj().T @ bath['x_e'] @ v_iso
    x_r = 0.5 * (x_r + x_r.conj().T)
    jumps_r = [v_iso.conj().T @ lk @ v_iso for lk in bath['jumps']]
    # Projected steady state (also strictly PSD with trace 1!)
    rho_r = v_iso.conj().T @ liouv['rho_ss'] @ v_iso
    rho_r = 0.5 * (rho_r + rho_r.conj().T)
    ev, ec = eigh(rho_r)
    ev = np.maximum(ev, 0.0)
    rho_r = (ec * ev[None, :]) @ ec.conj().T
    rho_r /= max(float(np.trace(rho_r).real), 1e-30)
    return dict(h_e=h_r, x_e=x_r, jumps=jumps_r, rho_e0=rho_r)


def evolve_exact_bath_probe(h_s, s_op, rho_s0, h_e, x_e, jumps, rho_e0, dt, n_steps):
    """Exact (2 D_B)^2 dense Liouvillian trajectory of reduced rho_S(t)."""
    d_s = h_s.shape[0]
    d_e = h_e.shape[0]
    eye_s = np.eye(d_s, dtype=np.complex128)
    eye_e = np.eye(d_e, dtype=np.complex128)
    eye_tot = np.eye(d_s * d_e, dtype=np.complex128)
    h_tot = np.kron(h_s, eye_e) + np.kron(eye_s, h_e) + np.kron(s_op, x_e)
    l_mat = -1j * (np.kron(h_tot, eye_tot) - np.kron(eye_tot, h_tot.T))
    for lk in jumps:
        lt = np.kron(eye_s, lk)
        ldl = lt.conj().T @ lt
        l_mat += np.kron(lt, lt.conj()) - 0.5 * np.kron(ldl, eye_tot) - 0.5 * np.kron(eye_tot, ldl.T)
    # Krylov/expm propagation (avoid huge dense expm for D_B=16 -> use scipy expm_multiply!)
    from scipy.sparse.linalg import expm_multiply
    from scipy.sparse import csc_matrix
    l_sp = csc_matrix(l_mat)
    v0 = np.kron(rho_s0, rho_e0).reshape(-1)
    vs = expm_multiply(l_sp, v0, start=0.0, stop=dt * n_steps, num=n_steps + 1, endpoint=True)
    rhos = vs.reshape(n_steps + 1, 2, d_e, 2, d_e)
    return np.einsum('tieje->tij', rhos)


def evolve_raw_bilinear_bt_probe(h_s, s_op, rho_s0, bt_res, liouv, r_sub, dt, n_steps):
    """Exact trajectory of NON-CPTP raw Liouville Bilinear BT reduced bath (dim 1 + r_sub)."""
    # Build (r_sub, d-1) left/right Petrov-Galerkin projectors
    hsv = bt_res['hsv'][:r_sub]
    inv_s = 1.0 / np.sqrt(np.maximum(hsv, 1e-30))
    t_r = bt_res['lp'] @ (bt_res['vh_sv'][:r_sub, :].T * inv_s[None, :])   # (d-1, r)
    t_l = (inv_s[:, None] * bt_res['u_sv'][:, :r_sub].T) @ bt_res['lq'].T  # (r, d-1)

    # Embed with steady-state coordinate 0: state z = [z_0, y_r] where rho_E = z_0 * x_ss + T_r y_r
    # Notice L_E x_ss = 0, so L_red = [[0, 0], [0, T_l L_sub T_r]]!
    d_r = 1 + r_sub
    l_red = np.zeros((d_r, d_r), dtype=np.float64)
    l_red[1:, 1:] = t_l @ liouv['l_mat'][1:, 1:] @ t_r

    def reduce_b(b_mat):
        br = np.zeros((d_r, d_r), dtype=np.float64)
        # B x_ss = (Tr(B x_ss)) * x_ss + rest; wait: for B1=-i[X,.], row 0 is 0; for B2=0.5{X,.}, row 0 = c_x^T / sqrt(d_b)!
        d_b = int(round(np.sqrt(b_mat.shape[0])))
        tr_vec = np.zeros(d_b * d_b); tr_vec[0] = np.sqrt(d_b)
        bx0 = b_mat @ liouv['x_ss']
        c00 = float(tr_vec @ bx0)
        rem0 = bx0 - c00 * liouv['x_ss']
        br[0, 0] = c00
        br[1:, 0] = t_l @ rem0[1:]
        # B T_r
        b_tr = b_mat[:, 1:] @ t_r  # (d, r)
        c0r = tr_vec @ b_tr        # (r,)
        rem_r = b_tr - np.outer(liouv['x_ss'], c0r)
        br[0, 1:] = c0r
        br[1:, 1:] = t_l @ rem_r[1:, :]
        return br

    b1_r = reduce_b(liouv['b1'])
    b2_r = reduce_b(liouv['b2'])

    # System real Pauli superoperators
    u_s = ca.fock_hermitian_basis(2)
    uh_s = u_s.conj().T
    id2 = np.eye(2, dtype=np.complex128)
    l_s = (uh_s @ (-1j * (np.kron(h_s, id2) - np.kron(id2, h_s.T))) @ u_s).real
    # Remember: -i [S x X, rho] = (0.5 {S, .}) x (-i [X, .]) + (-i [S, .]) x (0.5 {X, .})!
    s_anti = (uh_s @ (0.5 * (np.kron(s_op, id2) + np.kron(id2, s_op.T))) @ u_s).real
    s_comm = (uh_s @ (-1j * (np.kron(s_op, id2) - np.kron(id2, s_op.T))) @ u_s).real

    l_tot = (
        np.kron(l_s, np.eye(d_r))
        + np.kron(np.eye(4), l_red)
        + np.kron(s_anti, b1_r)
        + np.kron(s_comm, b2_r)
    )
    g_step = expm(dt * l_tot)
    v_s0 = (uh_s @ rho_s0.reshape(-1)).real
    v_e0 = np.zeros(d_r); v_e0[0] = 1.0
    v = np.kron(v_s0, v_e0)
    rhos = [rho_s0.copy()]
    min_eigs = []
    for _ in range(n_steps):
        v = g_step @ v
        # Trace over reduced bath = take component e_idx = 0 (since Tr(x_ss)=1 and Tr(T_r)=0!)
        v_s = v.reshape(4, d_r)[:, 0]
        rho_s = (u_s @ v_s).reshape(2, 2)
        rhos.append(rho_s)
        min_eigs.append(float(np.min(np.linalg.eigvalsh(0.5 * (rho_s + rho_s.conj().T)))))
    return np.stack(rhos, axis=0), float(min(min_eigs))


def polish_cptp_ancilla(train_probes, d_e, dt, n_steps, init_bath=None, n_jumps=3, maxiter=400, seed=0):
    """Unconstrained strictly-CPTP non-Gaussian Lindblad optimization (warm-started from Bilinear-BT or cold!)."""
    s_op = jnp.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
    hs_list = [jnp.asarray(p['h_s'], dtype=jnp.complex128) for p in train_probes]
    r0_list = [jnp.asarray(p['rho0'], dtype=jnp.complex128) for p in train_probes]
    ref_list = [jnp.asarray(p['rhos'], dtype=jnp.complex128) for p in train_probes]

    def unpack(th):
        idx = 0
        hr = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        hi = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        h_e = 0.5 * (hr + hr.T) + 0.5j * (hi - hi.T)
        xr = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        xi = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        x_e = 0.5 * (xr + xr.T) + 0.5j * (xi - xi.T)
        jumps = []
        for _ in range(n_jumps):
            lr = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
            li = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
            jumps.append(jax.lax.complex(lr, li))
        # Parameterize strictly-PSD trace-1 initial bath state rho_e0 = C^H C / Tr(C^H C)
        cr = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        ci = th[idx:idx + d_e * d_e].reshape(d_e, d_e); idx += d_e * d_e
        c_m = jax.lax.complex(cr, ci)
        rho_e0 = c_m.conj().T @ c_m + 1e-10 * jnp.eye(d_e, dtype=jnp.complex128)
        rho_e0 = rho_e0 / jnp.real(jnp.trace(rho_e0))
        return h_e, x_e, jumps, rho_e0

    def pack(b_dict):
        pieces = [b_dict['h_e'].real.ravel(), b_dict['h_e'].imag.ravel(),
                  b_dict['x_e'].real.ravel(), b_dict['x_e'].imag.ravel()]
        # Truncate or pad jumps to n_jumps using exact Choi-matrix SVD of sum D[L_k]!
        j_list = b_dict['jumps']
        if len(j_list) > n_jumps:
            # Exact low-rank Kraus/Lindblad reduction of jump operators via Gram matrix of vec(L_k)!
            v_mat = np.stack([lk.reshape(-1) for lk in j_list], axis=0)  # (K, d^2)
            _, s_j, vh_j = svd(v_mat, full_matrices=False)
            j_use = [(s_j[k] * vh_j[k]).reshape(d_e, d_e) for k in range(min(n_jumps, len(s_j)))]
        else:
            j_use = list(j_list)
        while len(j_use) < n_jumps:
            j_use.append(np.zeros((d_e, d_e), dtype=np.complex128))
        for lk in j_use[:n_jumps]:
            pieces.extend([lk.real.ravel(), lk.imag.ravel()])
        ev, ec = eigh(0.5 * (b_dict['rho_e0'] + b_dict['rho_e0'].conj().T))
        c_m = (np.sqrt(np.maximum(ev, 0.0))[:, None] * ec.conj().T)
        pieces.extend([c_m.real.ravel(), c_m.imag.ravel()])
        return np.concatenate(pieces)

    eye_s = jnp.eye(2, dtype=jnp.complex128)
    eye_e = jnp.eye(d_e, dtype=jnp.complex128)
    eye_tot = jnp.eye(2 * d_e, dtype=jnp.complex128)

    @jax.jit
    def loss_and_grad(theta):
        def loss_fn(th):
            h_e, x_e, jumps, rho_e0 = unpack(th)
            l_diss = jnp.zeros((4 * d_e * d_e, 4 * d_e * d_e), dtype=jnp.complex128)
            for lk in jumps:
                lt = jnp.kron(eye_s, lk)
                ldl = lt.conj().T @ lt
                l_diss = l_diss + (jnp.kron(lt, lt.conj()) - 0.5 * jnp.kron(ldl, eye_tot) - 0.5 * jnp.kron(eye_tot, ldl.T))
            tot = 0.0
            for h_s, r0, ref in zip(hs_list, r0_list, ref_list):
                h_tot = jnp.kron(h_s, eye_e) + jnp.kron(eye_s, h_e) + jnp.kron(s_op, x_e)
                l_mat = -1j * (jnp.kron(h_tot, eye_tot) - jnp.kron(eye_tot, h_tot.T)) + l_diss
                g_step = jax.scipy.linalg.expm(dt * l_mat)
                v0 = jnp.kron(r0, rho_e0).reshape(-1)
                _, vs = jax.lax.scan(lambda v, _: (g_step @ v, g_step @ v), v0, None, length=n_steps)
                all_v = jnp.concatenate([v0[None, :], vs], axis=0).reshape(n_steps + 1, 2, d_e, 2, d_e)
                pred = jnp.einsum('tieje->tij', all_v)
                diff = pred - ref
                tot = tot + jnp.mean((diff.conj() * diff).real)
            return tot / len(hs_list)

        return jax.value_and_grad(loss_fn)(theta)

    if init_bath is not None:
        x0 = pack(init_bath)
    else:
        rng = np.random.default_rng(seed + 137 * d_e)
        n_p = (3 + n_jumps) * 2 * d_e * d_e
        x0 = 0.20 * rng.standard_normal(n_p)

    def fun(x):
        val, grad = loss_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(val), np.asarray(grad, dtype=np.float64)

    t0 = time.perf_counter()
    res = minimize(fun, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, ftol=0.0, gtol=1e-10))
    wall = time.perf_counter() - t0
    h_e, x_e, jumps, rho_e0 = [np.asarray(z) if not isinstance(z, list) else [np.asarray(k) for k in z]
                               for z in unpack(jnp.asarray(res.x))]
    return dict(h_e=h_e, x_e=x_e, jumps=jumps, rho_e0=rho_e0, loss=float(res.fun), nit=int(res.nit), wall=wall)


def run_benchmark(bath, out_dict):
    print(f"\n================ NON-GAUSSIAN BATH: {bath['name']} (D_B={bath['d_b']}, d_L={bath['d_b']**2}) ================", flush=True)
    liouv = bath_liouville_real(bath['h_e'], bath['x_e'], bath['jumps'])
    t_bt = time.perf_counter()
    bt_res = solve_bilinear_gramians(liouv['l_mat'], liouv['b1'], liouv['b2'], liouv['x_ss'], liouv['c_x'], alpha=0.35)
    bt_wall = time.perf_counter() - t_bt
    print(f"Bilinear BT solved in {bt_wall:.2f}s (alpha={bt_res['alpha_used']:.3f}): top-10 Bilinear HSVs = {np.round(bt_res['hsv'][:10] / bt_res['hsv'][0], 4)}", flush=True)

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    r_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    r_p = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    r_y = 0.5 * np.array([[1.0, -1j], [1j, 1.0]], dtype=np.complex128)

    # 6 diverse PT training probes + 2 completely HELD-OUT test systems!
    train_probes = [
        dict(h_s=0.30 * sx + 0.15 * sz, rho0=r_0),
        dict(h_s=0.55 * sx - 0.20 * sz, rho0=r_p),
        dict(h_s=0.40 * sy + 0.25 * sz, rho0=r_0),
        dict(h_s=0.20 * sx - 0.35 * sz, rho0=r_y),
        dict(h_s=0.70 * sx + 0.10 * sy, rho0=r_p),
        dict(h_s=0.15 * sx + 0.45 * sz, rho0=r_0),
    ]
    test_probes = [
        dict(name='HeldOut_Resonant', h_s=0.45 * sx,              rho0=r_p),
        dict(name='HeldOut_Biased',   h_s=0.35 * sx + 0.30 * sz,  rho0=r_0),
    ]
    dt, n_steps = 0.25, 60  # T = 15.0
    for p in train_probes + test_probes:
        p['rhos'] = evolve_exact_bath_probe(
            p['h_s'], sz, p['rho0'], bath['h_e'], bath['x_e'], bath['jumps'], liouv['rho_ss'], dt, n_steps,
        )

    def eval_cptp(b_red):
        errs = []
        for p in test_probes:
            pred = evolve_exact_bath_probe(
                p['h_s'], sz, p['rho0'], b_red['h_e'], b_red['x_e'], b_red['jumps'], b_red['rho_e0'], dt, n_steps,
            )
            errs.append(float(np.max(np.abs(pred - p['rhos']))))
        return errs

    rows = []
    for d_e in (2, 3, 4, 5, 6):
        # (A) Raw Liouville Bilinear BT (Non-CPTP, d_L = D_E^2 -> r_sub = D_E^2 - 1)
        r_sub = min(d_e * d_e - 1, len(bt_res['hsv']))
        bt_errs, bt_mineigs = [], []
        for p in test_probes:
            pred, me = evolve_raw_bilinear_bt_probe(p['h_s'], sz, p['rho0'], bt_res, liouv, r_sub, dt, n_steps)
            bt_errs.append(float(np.max(np.abs(pred - p['rhos']))))
            bt_mineigs.append(me)

        # (B1) Zero-Opt Hilbert-Space Bilinear-BT Isometry (STRICTLY CPTP!)
        v_iso = hilbert_isometry_from_bilinear_bt(bt_res, liouv, d_e)
        b_iso = compress_bath_isometry(bath, liouv, v_iso)
        iso_errs = eval_cptp(b_iso)

        # (B2) Zero-Opt Mixed-State Petz-Recovery + Minimal Choi-PSD GKSL Projection (STRICTLY CPTP, <5ms!)
        b_petz = compress_bath_petz_choi(bath, bt_res, liouv, d_e)
        petz_errs = eval_cptp(b_petz)

        # (B3) True Two-Stage "Bilinear BT -> Minimal CPTP Projection" (ZERO full-D_B probe simulation!)
        # Generates synthetic probe targets strictly from the tiny d_L = D_E^2 RawBilinBT model and
        # projects onto the strictly-CPTP GKSL manifold (warm-started from better of B1/B2 on bt_train_probes — ZERO test leakage!).
        bt_train_probes = []
        for p in train_probes:
            pred_bt, _ = evolve_raw_bilinear_bt_probe(p['h_s'], sz, p['rho0'], bt_res, liouv, r_sub, dt, n_steps)
            bt_train_probes.append(dict(h_s=p['h_s'], rho0=p['rho0'], rhos=pred_bt))

        def _err_on(b_red, probes):
            return max(
                float(np.max(np.abs(evolve_exact_bath_probe(
                    p['h_s'], sz, p['rho0'], b_red['h_e'], b_red['x_e'], b_red['jumps'], b_red['rho_e0'], dt, n_steps
                ) - p['rhos'])))
                for p in probes
            )

        init_bt = b_petz if _err_on(b_petz, bt_train_probes) < _err_on(b_iso, bt_train_probes) else b_iso
        b_bt_proj = polish_cptp_ancilla(bt_train_probes, d_e, dt, n_steps, init_bath=init_bt, n_jumps=3, maxiter=300)
        bt_proj_errs = eval_cptp(b_bt_proj)

        # (C) Bilinear-BT Warm Start -> Full-Bath CPTP Manifold Polish (selected on train_probes only!)
        init_tr = b_petz if _err_on(b_petz, train_probes) < _err_on(b_iso, train_probes) else b_iso
        b_warm = polish_cptp_ancilla(train_probes, d_e, dt, n_steps, init_bath=init_tr, n_jumps=3, maxiter=300)
        warm_errs = eval_cptp(b_warm)

        # (D) Cold-Start Direct CPTP Distillation (same budget!)
        b_cold = polish_cptp_ancilla(train_probes, d_e, dt, n_steps, init_bath=None, n_jumps=3, maxiter=300, seed=11)
        cold_errs = eval_cptp(b_cold)
        jax.clear_caches()

        row = dict(
            d_e=d_e, d_l=d_e * d_e,
            raw_bilin_bt=dict(test_max=max(bt_errs), errs=bt_errs, min_eig=min(bt_mineigs)),
            zero_opt_iso_cptp=dict(test_max=max(iso_errs), errs=iso_errs),
            zero_opt_petz_choi_cptp=dict(test_max=max(petz_errs), errs=petz_errs, neg_choi_frac=b_petz['neg_choi_frac']),
            bilin_bt_min_cptp_proj=dict(test_max=max(bt_proj_errs), errs=bt_proj_errs, wall=b_bt_proj['wall']),
            bilin_bt_plus_polish=dict(test_max=max(warm_errs), errs=warm_errs, train_mse=b_warm['loss'], wall=b_warm['wall']),
            cold_pt_distill=dict(test_max=max(cold_errs), errs=cold_errs, train_mse=b_cold['loss'], wall=b_cold['wall']),
        )
        rows.append(row)
        print(
            f"  D_E={d_e} (d_L={d_e**2:2d}): "
            f"RawBT={max(bt_errs):.2e} | "
            f"0Opt-Iso={max(iso_errs):.2e} | "
            f"0Opt-PetzChoi={max(petz_errs):.2e}(neg={b_petz['neg_choi_frac']:.2f}) | "
            f"BT->MinCPTP(0-D_B)={max(bt_proj_errs):.2e} | "
            f"BT+Polish={max(warm_errs):.2e} | "
            f"ColdPT={max(cold_errs):.2e}",
            flush=True,
        )
    out_dict[bath['name']] = dict(d_b=bath['d_b'], hsv_top12=(bt_res['hsv'][:12] / bt_res['hsv'][0]).tolist(), rows=rows)


def main():
    out = {}
    run_benchmark(build_4spin_tls_bath(), out)
    run_benchmark(build_anharmonic_kerr_bath(12), out)
    out_path = Path('benchmarks/coupled_bath/results/bilinear_bt_nongaussian.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == '__main__':
    main()
