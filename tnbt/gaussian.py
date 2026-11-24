"""Exact Gaussian bath maps and readout rows in the thermal Bargmann basis."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import expm

jax.config.update('jax_enable_x64', True)

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
_BATH_KEYS = ('freq', 'rate', 'hr', 'temp')


def normalize_bath(bath, n_sites):
    """Normalize shared or per-site bath specs into (raw_list, shared).

    Accepts a single dict of 1D arrays (shared bath), a dict of 2D (n_sites, M)
    arrays, or a sequence of n_sites per-site dicts.
    """
    if isinstance(bath, dict):
        arrays = [np.asarray(bath[key], dtype=np.float64) for key in _BATH_KEYS]
        if arrays[0].ndim == 1:
            return [jnp.asarray(np.stack(arrays, axis=0))], True
        if arrays[0].ndim == 2 and arrays[0].shape[0] == n_sites:
            return [jnp.asarray(np.stack([a[s] for a in arrays], axis=0))
                    for s in range(n_sites)], False
        raise ValueError(f'Bath arrays must be 1D or ({n_sites}, M), got {arrays[0].shape}.')
    if len(bath) != n_sites:
        raise ValueError(f'Expected {n_sites} per-site baths, got {len(bath)}.')
    return [jnp.asarray(np.stack([np.asarray(site_bath[k], dtype=np.float64)
                                  for k in _BATH_KEYS], axis=0))
            for site_bath in bath], False


@jax.jit
def bath_parameters(raw):
    """Map raw (4, M) [freq, rate, hr, temp] to (M, 4) [freq, rate, coupling, width]."""
    freq, rate, hr, temp = raw[0], raw[1], raw[2], raw[3]
    positive = temp > 0.0
    beta_w = freq / (KB_CM_PER_K * jnp.where(positive, temp, 1.0))
    active = positive & (beta_w < 700.0)
    safe_x = jnp.where(active, beta_w, 1.0)
    occupation = jnp.where(active, jnp.reciprocal(jnp.expm1(safe_x)), 0.0)
    coupling = freq * jnp.sqrt(hr)
    width = jnp.sqrt(2.0 * occupation + 1.0)
    return jnp.stack((freq, rate, coupling, width), axis=-1)


@jax.jit
def integrals(frequency, damping, duration):
    """Exact 2x2 real transport matrix and first/second exponential integrals."""
    pole = lax.complex(-0.5 * damping, frequency)
    phase = pole * duration
    increment = jnp.expm1(phase)
    first, second = lax.cond(
        jnp.abs(pole) > 0.0,
        lambda _: (increment / pole, (increment - phase) / (pole * pole)),
        lambda _: (duration.astype(jnp.complex128), (0.5 * duration * duration).astype(jnp.complex128)),
        None,
    )
    values = jnp.stack((jnp.exp(phase), first, second))
    return jnp.stack((jnp.stack((values.real, -values.imag), axis=-1),
                      jnp.stack((values.imag, values.real), axis=-1)), axis=-2)


@partial(jax.jit, static_argnames=('degree',))
def coherent_coefficients(displacement, scalar, degree=6):
    """Bargmann coherent-state vector in total-degree order, length (D+1)(D+2)/2."""
    states = tuple((x, total - x) for total in range(degree + 1) for x in range(total + 1))
    powers = jnp.ones((1, 2), dtype=displacement.dtype)
    if degree:
        def advance(value, divisor):
            value = value * displacement / divisor
            return value, value

        _, following = lax.scan(advance, powers[0], jnp.sqrt(jnp.arange(1, degree + 1, dtype=jnp.float64)))
        powers = jnp.concatenate((powers, following))
    x, y = zip(*states)
    return scalar * powers[jnp.asarray(x), 0] * powers[jnp.asarray(y), 1]


@partial(jax.jit, static_argnames=('degree',))
def polynomial_map(transport, displacement, query, scalar_exponent, degree=6):
    """Exact infinite-Gaussian interval map projected once onto degree-D polynomials."""
    states = tuple((x, total - x) for total in range(degree + 1) for x in range(total + 1))
    positions = {state: index for index, state in enumerate(states)}
    dimension = len(states)
    first = coherent_coefficients(displacement, jnp.exp(scalar_exponent), degree)
    matrix = jnp.zeros((dimension, dimension), dtype=first.dtype).at[:, 0].set(first)
    if degree:
        predecessors = jnp.asarray([[positions.get((x - 1, y), 0) for x, y in states],
                                    [positions.get((x, y - 1), 0) for x, y in states]])
        weights = jnp.sqrt(jnp.asarray(states, dtype=jnp.float64).T)
        parents, axes, occupations = [], [], []
        for x, y in states[1:]:
            axis = 0 if x else 1
            parents.append(positions[x - 1, y] if x else positions[x, y - 1])
            axes.append(axis)
            occupations.append(x if x else y)

        def advance(matrix, data):
            column, parent, axis, divisor = data
            previous = matrix[:, parent]
            raised = previous[predecessors] * weights
            following = (query[axis] * previous
                         + jnp.sum(transport[:, axis, None] * raised, axis=0)) / divisor
            return matrix.at[:, column].set(following), None

        matrix, _ = lax.scan(
            advance, matrix,
            (jnp.arange(1, dimension), jnp.asarray(parents), jnp.asarray(axes),
             jnp.sqrt(jnp.asarray(occupations, dtype=jnp.float64))),
        )
    return matrix


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def mode_gates(parameters, duration_fs, degree=6, adjoint=False):
    """Conditional Gaussian mode maps (M, 4, d, d) for charges (0, 1, 2, 3)."""
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        ints = integrals(freq, rate, duration_fs * CM_TO_RAD_FS)
        transport, first, second = ints[0], ints[1], ints[2]
        zero = jnp.zeros(2, dtype=jnp.float64)
        alpha = jnp.asarray([1j * sqrt2 * coupling * width, 0.0])
        beta = jnp.asarray([1j * coupling * width / sqrt2, coupling / (sqrt2 * width)])
        pop_beta = jnp.asarray([0.0, sqrt2 * coupling / width])
        disp, query, scalar = first @ beta, first.T @ alpha, alpha @ (second @ beta)
        pop_disp = first @ pop_beta
        if adjoint:
            empty = polynomial_map(transport.T, zero, zero, jnp.asarray(0.0), degree)
            population = polynomial_map(transport.T, zero, pop_disp, jnp.asarray(0.0), degree)
            coherence = polynomial_map(transport.T, query.conj(), disp.conj(), scalar.conj(), degree)
        else:
            empty = polynomial_map(transport, zero, zero, jnp.asarray(0.0), degree)
            population = polynomial_map(transport, pop_disp, zero, jnp.asarray(0.0), degree)
            coherence = polynomial_map(transport, disp, query, scalar, degree)
        return jnp.stack((empty, coherence, coherence.conj(), population))

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree',))
def coherence_rows(parameters, durations_fs, degree=6):
    """Exact coherence readout rows G_1(dt)[0, :], shape (len(durations), M, d)."""
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))

    def one_duration(duration_fs):
        def one_mode(values):
            freq, rate, coupling, width = values[0], values[1], values[2], values[3]
            ints = integrals(freq, rate, duration_fs * CM_TO_RAD_FS)
            first, second = ints[1], ints[2]
            alpha = jnp.asarray([1j * sqrt2 * coupling * width, 0.0])
            beta = jnp.asarray([1j * coupling * width / sqrt2, coupling / (sqrt2 * width)])
            return coherent_coefficients(first.T @ alpha, jnp.exp(alpha @ (second @ beta)), degree)

        return lax.map(one_mode, parameters)

    return lax.map(one_duration, durations_fs)


@jax.jit
def transform_site_maps(raw_gates, raw_rows, whitening, inverse):
    """Transform one site's gates (M, 4, d, d) and coherence rows (T, M, d) by x' = W x."""
    gates = whitening[:, None] @ (raw_gates @ inverse[:, None])
    rows = jnp.einsum('tma,mab->tmb', raw_rows, inverse)
    return gates, rows


def _wh_operators(degree):
    """Exact sparse-derived operators and trace vector for Hilbert-Schmidt Wigner-Hermite."""
    states = tuple((m, total - m) for total in range(degree + 1) for m in range(total + 1))
    pos = {s: i for i, s in enumerate(states)}
    dim = len(states)
    au = np.zeros((dim, dim), dtype=np.float64)
    av = np.zeros((dim, dim), dtype=np.float64)
    for i, (m, n) in enumerate(states):
        if m > 0:
            au[pos[(m - 1, n)], i] = np.sqrt(m)
        if n > 0:
            av[pos[(m, n - 1)], i] = np.sqrt(n)
    adu, adv = au.T, av.T
    u_op = 0.5 * (au + adu)
    dv_op = av - adv
    rot_op = adu @ av - adv @ au
    diss_op = 0.5 * ((au @ au - adu @ au) + (av @ av - adv @ av))
    t1 = np.zeros(degree + 1, dtype=np.float64)
    t1[0] = 1.0
    for k in range(2, degree + 1, 2):
        t1[k] = np.sqrt((k - 1.0) / k) * t1[k - 2]
    trace_vec = np.array([t1[m] * t1[n] for m, n in states], dtype=np.float64)
    return (
        jnp.asarray(rot_op), jnp.asarray(diss_op),
        jnp.asarray(u_op), jnp.asarray(dv_op), jnp.asarray(trace_vec),
    )


def wh_trace_vector(degree=6):
    """Exact trace functional t (length (D+1)(D+2)/2) in the Hilbert-Schmidt Wigner-Hermite basis."""
    return _wh_operators(degree)[4]


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def wh_mode_gates(parameters, duration_fs, degree=6, adjoint=False):
    """Conditional mode maps (M, 4, d, d) in the unified thermal Hilbert-Schmidt Wigner-Hermite basis."""
    rot_op, diss_op, u_op, dv_op, _ = _wh_operators(degree)
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))
    dt = duration_fs * CM_TO_RAD_FS

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        l0 = freq * rot_op + rate * diss_op
        l3 = l0 + (sqrt2 * coupling / width) * dv_op
        l1 = l0 + 1j * (sqrt2 * coupling * width) * u_op + (coupling / (sqrt2 * width)) * dv_op
        g0 = expm(dt * l0).astype(jnp.complex128)
        g3 = expm(dt * l3).astype(jnp.complex128)
        g1 = expm(dt * l1)
        g2 = g1.conj()
        if adjoint:
            return jnp.stack((g0.T, g1.T.conj(), g2.T.conj(), g3.T))
        return jnp.stack((g0, g1, g2, g3))

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree',))
def wh_coherence_rows(parameters, durations_fs, degree=6):
    """Exact coherence readout rows t^T G_1(dt) in the Wigner-Hermite basis, shape (len(durations), M, d)."""
    rot_op, diss_op, u_op, dv_op, trace_vec = _wh_operators(degree)
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))
    t_c = trace_vec.astype(jnp.complex128)

    def one_duration(duration_fs):
        dt = duration_fs * CM_TO_RAD_FS

        def one_mode(values):
            freq, rate, coupling, width = values[0], values[1], values[2], values[3]
            l1 = (freq * rot_op + rate * diss_op
                  + 1j * (sqrt2 * coupling * width) * u_op
                  + (coupling / (sqrt2 * width)) * dv_op)
            return t_c @ expm(dt * l1)

        return lax.map(one_mode, parameters)

    return lax.map(one_duration, durations_fs)


def _fock_idtr_unitary(nb):
    """Exact unitary U (nb^2, nb^2) mapping orthonormal real-Hermitian IdTr Fock basis to row-major |i><j|.

    Column 0 is I / sqrt(nb); columns 1..nb-1 are orthonormal traceless real diagonals;
    remaining columns are (|i><j|+|j><i|)/sqrt(2) and -i(|i><j|-|j><i|)/sqrt(2).
    Every basis matrix E_a is Hermitian (E_a^dag = E_a) with Tr(E_a E_b) = delta_ab.
    """
    d = nb * nb
    cols = []
    cols.append(np.eye(nb, dtype=np.complex128).reshape(d) / np.sqrt(nb))
    for k in range(1, nb):
        diag = np.zeros(nb, dtype=np.float64)
        diag[:k] = 1.0
        diag[k] = -float(k)
        diag /= np.sqrt(k * (k + 1.0))
        cols.append(np.diag(diag).astype(np.complex128).reshape(d))
    s2 = 1.0 / np.sqrt(2.0)
    for i in range(nb):
        for j in range(i + 1, nb):
            sym = np.zeros((nb, nb), dtype=np.complex128)
            sym[i, j] = s2
            sym[j, i] = s2
            cols.append(sym.reshape(d))
            anti = np.zeros((nb, nb), dtype=np.complex128)
            anti[i, j] = -1j * s2
            anti[j, i] = 1j * s2
            cols.append(anti.reshape(d))
    return jnp.asarray(np.stack(cols, axis=1))


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def fock_mode_gates(parameters, duration_fs, degree=5, adjoint=False):
    """Exact conditional mode maps (M, 4, nb^2, nb^2) in the thermal-anchored Fock basis.

    Uses `degree = nb` Fock levels (dim = nb^2). Basis B_0 = rho_th (exact stationary
    thermal state of the truncated Lindbladian) and B_{a>=1} = orthonormal traceless
    Hermitian Fock operators, so v_init = e_0, trace covector t = e_0 (||t||_2 = 1),
    G_0 and G_3 are strictly real, and G_2 = G_1^*.
    """
    nb = degree
    d = nb * nb
    u_mat = _fock_idtr_unitary(nb)
    u_dag = u_mat.conj().T
    a_np = np.diag(np.sqrt(np.arange(1.0, nb)), k=1)
    ad_np = a_np.T
    eye_np = np.eye(nb, dtype=np.float64)
    nop_np = ad_np @ a_np
    aad_np = a_np @ ad_np
    x_np = a_np + ad_np

    # Pre-transform constant superoperator building blocks into real-Hermitian IdTr basis
    def _to_idtr(op):
        return u_dag @ jnp.asarray(op, dtype=jnp.complex128) @ u_mat

    rot_idtr = _to_idtr(-1j * (np.kron(nop_np, eye_np) - np.kron(eye_np, nop_np))).real
    d_down_idtr = _to_idtr(
        np.kron(a_np, a_np) - 0.5 * (np.kron(nop_np, eye_np) + np.kron(eye_np, nop_np))
    ).real
    d_up_idtr = _to_idtr(
        np.kron(ad_np, ad_np) - 0.5 * (np.kron(aad_np, eye_np) + np.kron(eye_np, aad_np))
    ).real
    # Charge 1 has bra excitation on site (l=0->r=1 or l=1->r=3): +i * coupling * rho * (a + a^dag).
    # Charge 2 has ket excitation on site: -i * coupling * (a + a^dag) * rho == G_1^*.
    x_bra_idtr = _to_idtr(1j * np.kron(eye_np, x_np))
    x_comm_idtr = _to_idtr(-1j * (np.kron(x_np, eye_np) - np.kron(eye_np, x_np))).real

    # Diagonal projector matrix mapping diagonal populations (nb,) -> IdTr coordinates (d,)
    diag_idx = jnp.arange(nb) * nb + jnp.arange(nb)
    diag_to_idtr = u_dag[:, diag_idx].real
    sqrt_nb = jnp.sqrt(jnp.asarray(float(nb), dtype=jnp.float64))
    eye_d = jnp.eye(d, dtype=jnp.float64)
    ns = jnp.arange(nb, dtype=jnp.float64)
    dt = duration_fs * CM_TO_RAD_FS

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        nbar = 0.5 * jnp.maximum(width * width - 1.0, 0.0)
        r = nbar / (nbar + 1.0)
        # Exact stationary diagonal probabilities p_n proportional to r^n (p_0 = 1 when r = 0)
        pops = jnp.where(ns == 0.0, 1.0, jnp.power(jnp.where(r > 0.0, r, 1.0), ns) * (r > 0.0))
        pops = pops / jnp.sum(pops)
        c_th = diag_to_idtr @ pops  # real (d,), c_th[0] == 1 / sqrt(nb)
        s_mat = eye_d.at[:, 0].set(c_th)
        s_inv = eye_d.at[0, 0].set(sqrt_nb).at[1:, 0].set(-sqrt_nb * c_th[1:])

        l0 = freq * rot_idtr + rate * ((nbar + 1.0) * d_down_idtr + nbar * d_up_idtr)
        l3 = l0 + coupling * x_comm_idtr
        l1 = l0.astype(jnp.complex128) + coupling * x_bra_idtr
        g0 = (s_inv @ expm(dt * l0) @ s_mat).astype(jnp.complex128)
        g3 = (s_inv @ expm(dt * l3) @ s_mat).astype(jnp.complex128)
        g1 = s_inv @ expm(dt * l1) @ s_mat
        g2 = g1.conj()
        if adjoint:
            return jnp.stack((g0.T, g1.T.conj(), g2.T.conj(), g3.T))
        return jnp.stack((g0, g1, g2, g3))

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree',))
def fock_to_ortho(parameters, degree=5):
    """Metric transform `(S, S_inv)` mapping thermal-anchored Fock `c` to trace-normalized orthonormal IdTr `g = S c`.

    Satisfies `S[0, :] = e_0^T` (so `g_0 = c_0 = Tr(rho)` with unit scale across M modes)
    and `S G_fwd S^-1 == G_ortho` (exact orthonormal IdTr superoperators).
    """
    nb = degree
    d = nb * nb
    u_dag = _fock_idtr_unitary(nb).conj().T
    diag_idx = jnp.arange(nb) * nb + jnp.arange(nb)
    diag_to_idtr = u_dag[:, diag_idx].real
    sqrt_nb = jnp.sqrt(jnp.asarray(float(nb), dtype=jnp.float64))
    inv_sqrt_nb = jnp.reciprocal(sqrt_nb)
    eye_d = jnp.eye(d, dtype=jnp.float64)
    ns = jnp.arange(nb, dtype=jnp.float64)

    def one_mode(values):
        width = values[3]
        nbar = 0.5 * jnp.maximum(width * width - 1.0, 0.0)
        r = nbar / (nbar + 1.0)
        pops = jnp.where(ns == 0.0, 1.0, jnp.power(jnp.where(r > 0.0, r, 1.0), ns) * (r > 0.0))
        pops = pops / jnp.sum(pops)
        c_th = diag_to_idtr @ pops
        s_mat = (sqrt_nb * eye_d).at[:, 0].set(sqrt_nb * c_th)
        s_inv = (inv_sqrt_nb * eye_d).at[0, 0].set(1.0).at[1:, 0].set(-c_th[1:])
        return s_mat, s_inv

    return lax.map(one_mode, parameters)


@jax.jit
def dual_basis_maps(gates_fwd, to_ortho, to_ortho_inv):
    """Exact biorthogonal adjoint gates `(S G_fwd S^-1)^H` in orthonormal physical coordinates `g = S c`."""
    g_ortho = to_ortho[:, None] @ (gates_fwd @ to_ortho_inv[:, None])
    return jnp.stack((
        g_ortho[:, 0].swapaxes(-1, -2),
        g_ortho[:, 1].swapaxes(-1, -2).conj(),
        g_ortho[:, 2].swapaxes(-1, -2).conj(),
        g_ortho[:, 3].swapaxes(-1, -2),
    ), axis=1)


@partial(jax.jit, static_argnames=('degree',))
def fock_coherence_rows(parameters, durations_fs, degree=5):
    """Exact coherence readout rows G_1(dt)[0, :] in the thermal-anchored Fock basis."""
    def one_duration(duration_fs):
        gates = fock_mode_gates(parameters, duration_fs, degree=degree, adjoint=False)
        return gates[:, 1, 0, :]

    return lax.map(one_duration, durations_fs)


def brownian_pair_gate(freq, damp, a, b, c, d_cos, dt, degree=6, eig_vals=(0.0, 1.0), adjoint=False, hyperbolic=False):
    """Exact 1-mode 2D Bargmann-HEOM gate (4, d, d) for any conjugate pair, overdamped pair, or real pole.

    Realizes the exact all-orders Feynman-Vernon influence functional of
        hyperbolic=False:
            C_R(t) = e^{-damp * t / 2} (a cos(freq t) + b sin(freq t)),
            C_I(t) = e^{-damp * t / 2} (-c sin(freq t) + d_cos cos(freq t)),
        hyperbolic=True (overdamped Brownian pair with rates damp/2 -+ freq):
            C_R(t) = e^{-damp * t / 2} (a cosh(freq t) + b sinh(freq t)),
            C_I(t) = e^{-damp * t / 2} (-c sinh(freq t) + d_cos cosh(freq t)),
    in ONE uncoupled 2D real mode with exact Hermiticity (q=0,3 real; q=2 == q=1.conj()),
    exact e_0 trace preservation (pin_zero=True), and exact Hermitian adjoint (adjoint=True).
    Reduces identically to `mode_gates` when b == d_cos == 0 and hyperbolic=False, while handling
    exact O(1/w^4) underdamped and overdamped Brownian oscillators and real Matsubara poles
    with zero mode-mode coupling (D_MPO = 1) and strict single-mode contractivity at low D.
    """
    s0, s1 = float(eig_vals[0]), float(eig_vals[1])
    freq_f, damp_f, dt_f = float(freq), float(damp), float(dt)
    if hyperbolic:
        a_mat = np.array([[-0.5 * damp_f, freq_f], [freq_f, -0.5 * damp_f]], dtype=np.float64)
        eye2 = np.eye(2, dtype=np.float64)
        t_m = np.asarray(expm(jnp.asarray(a_mat * dt_f)), dtype=np.float64)
        a_inv = np.linalg.inv(a_mat)
        i1_m = a_inv @ (t_m - eye2)
        i2_m = a_inv @ (i1_m - dt_f * eye2)
        s_a = float(np.sqrt(2.0 * max(abs(a), abs(b), abs(c), abs(d_cos), 1e-12)))
    else:
        ints = np.asarray(integrals(jnp.asarray(freq_f), jnp.asarray(damp_f), jnp.asarray(dt_f)))
        t_m, i1_m, i2_m = ints[0], ints[1], ints[2]
        s_a = float(np.sqrt(2.0 * max(abs(a), np.hypot(a, b), abs(c), abs(d_cos), 1e-12)))
    t_j = jnp.asarray(t_m, dtype=jnp.float64)
    sign_h = -1.0 if hyperbolic else 1.0
    gates = {}
    for q, (sk, sb) in [(0, (s0, s0)), (1, (s0, s1)), (2, (s1, s0)), (3, (s1, s1))]:
        ar = np.array([1j * s_a * (sb - sk), 0.0], dtype=np.complex128)
        br = np.array([(-1j * a * (sk - sb) + d_cos * (sk + sb)) / s_a,
                       sign_h * (1j * b * (sk - sb) + c * (sk + sb)) / s_a], dtype=np.complex128)
        if q in (0, 3):
            br, ar = br.real, ar.real
        disp = i1_m @ br
        query = i1_m.T @ ar
        scalar = float(np.real(ar @ (i2_m @ br))) if q in (0, 3) else complex(ar @ (i2_m @ br))
        if adjoint:
            gates[q] = polynomial_map(
                t_j.T, jnp.asarray(query.conj()), jnp.asarray(disp.conj()),
                jnp.asarray(np.conj(scalar)), degree=degree,
            )
        else:
            gates[q] = polynomial_map(
                t_j, jnp.asarray(disp), jnp.asarray(query), jnp.asarray(scalar), degree=degree,
            )
    return jnp.stack([gates[0].astype(jnp.complex128), gates[1], gates[2], gates[3].astype(jnp.complex128)], axis=0)


def pair_complex_poles(lams, weights, tol=1e-2):
    """Pair complex-conjugate poles (lam, lam^*) into physical real 2D modes (freq, damp, a, b, c, d_cos).

    Pairing conjugate poles (e.g. underdamped Brownian oscillator pairs with opposite Im(w))
    halves the mode count and restores finite-degree single-mode contractivity max|eig(G1)| < 1.
    """
    lams = np.asarray(lams, dtype=np.complex128)
    weights = np.asarray(weights, dtype=np.complex128)
    used = [False] * len(lams)
    modes = []
    for i in range(len(lams)):
        if used[i]:
            continue
        best_j = -1
        for j in range(i + 1, len(lams)):
            if not used[j] and abs(lams[j] - np.conj(lams[i])) < tol * max(abs(lams[i]), 1e-3):
                best_j = j
                break
        if best_j >= 0:
            used[i] = used[best_j] = True
            p_neg, p_pos = (i, best_j) if lams[i].imag <= 0 else (best_j, i)
            freq = float(-0.5 * (lams[p_neg].imag - lams[p_pos].imag))
            damp = float(-(lams[p_neg].real + lams[p_pos].real))
            wp, wm = weights[p_neg], weights[p_pos]
            modes.append((freq, damp, float((wp + wm).real), float((wp - wm).imag),
                          float((wp - wm).real), float((wp + wm).imag)))
        else:
            used[i] = True
            if abs(lams[i].imag) < 1e-2 * max(abs(lams[i].real), 1e-3):
                modes.append((0.0, float(-2.0 * lams[i].real),
                              float(weights[i].real), 0.0, 0.0, float(weights[i].imag)))
            else:
                modes.append((float(-lams[i].imag), float(-2.0 * lams[i].real),
                              float(weights[i].real), float(weights[i].imag),
                              float(weights[i].real), float(weights[i].imag)))
    return modes


def paired_rational_gates(lams, weights, dt, degrees, eig_vals=(0.0, 1.0), adjoint=False, tol=1e-2):
    """Build uncoupled Bargmann-HEOM mode gates for any Hurwitz rational BCF C(t) = sum w_k e^{lam_k t}."""
    modes = pair_complex_poles(lams, weights, tol=tol)
    degs = [int(degrees)] * len(modes) if isinstance(degrees, (int, np.integer)) else [int(d) for d in degrees]
    return [brownian_pair_gate(*md, dt, degree=d, eig_vals=eig_vals, adjoint=adjoint) for md, d in zip(modes, degs)], modes
