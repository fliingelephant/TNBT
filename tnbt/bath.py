"""Bath physical models, local mode bases, Gaussian gates, and coupled-bath MPOs.

Every bath representation produces local mode operators plus a `LocalMetric`
so BT handles Bargmann, orthonormal IdTr Fock, Wigner-Hermite, paired Brownian,
and coupled bosonic MPOs identically.
"""
from dataclasses import dataclass
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import expm

from tnbt.basis import LocalMetric, evaluation_rows, dual_map, normalized_maps, physical_operator

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
_BATH_KEYS = ('freq', 'rate', 'hr', 'temp')


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class RationalBath:
    """Site-local Gaussian correlation C(t) = Σ residues[j] exp(exponents[j] t), t ≥ 0.

    C(−t) = C(t)*. Exponents have units fs⁻¹ and residues fs⁻². A real white-noise residual
    Δ in fs⁻¹ denotes 2Δδ(t) and adds −Δ[n,[n,ρ]] to the site generator.
    Each site has an independent bath. Its Bargmann auxiliaries start in
    the vacuum and the zeroth hierarchy tier evaluates the physical trace.
    """

    exponents: object
    residues: object
    residual: float = 0.

    @classmethod
    def brownian_pade(cls, temperature_k, pade_order, *, drude=(), brownian=()):
        """Thermal Drude (λ,γ) and Brownian (λ,ω₀,γ) spectral densities in cm⁻¹.

        J_D(z)=2λγz/(z²+γ²), J_BO(z)=2λω₀²γz/[(ω₀²−z²)²+γ²z²].
        Use the [P−1/P] Bose approximant at every damped pole, including
        its P shared thermal residues. Undamped lines use their exact Bose
        occupations. Increase P to converge the band of interest. A multiple
        pole needs a polynomial-times-exponential realization.
        """
        if not isinstance(pade_order, (int, np.integer)) or pade_order < 0:
            raise ValueError('Padé order must be a nonnegative integer.')
        if not np.isfinite(temperature_k) or temperature_k <= 0:
            raise ValueError('A thermal Padé expansion requires positive temperature.')
        kt = KB_CM_PER_K * temperature_k
        p = pade_order
        if p:
            # Positive eigenpairs of the symmetric Bose continued fraction (Hu et al., 2010).
            odd = np.arange(3, 4*p, 2)
            off = 1 / np.sqrt(odd * (odd + 2))
            val, vec = np.linalg.eigh(np.diag(off, 1) + np.diag(off, -1))
            xi = 2 / val[-p:][::-1]
            eta = xi**2 * vec[0, -p:][::-1]**2 / 12
        else:
            xi = eta = np.empty(0)
        nu = kt * xi
        thermal = np.zeros_like(nu)
        rates, coeffs = [], []

        def bose(z):
            x = z / kt
            return .5 + 1/x + np.sum(2 * eta * x / (x*x + xi*xi))

        for lam, gamma in drude:
            if not (np.isfinite([lam, gamma]).all() and lam >= 0 and gamma > 0):
                raise ValueError('Drude components need finite λ ≥ 0 and γ > 0.')
            if np.any(nu == gamma):
                raise ValueError('A Drude decay coincides with a thermal pole.')
            rates.append(-gamma)
            coeffs.append(-2j * lam * gamma * bose(-1j * gamma))
            thermal += 4 * lam * gamma * kt * eta * nu / ((nu-gamma) * (nu+gamma))
        for lam, omega, gamma in brownian:
            if not (np.isfinite([lam, omega, gamma]).all() and lam >= 0 and omega > 0 and gamma >= 0):
                raise ValueError('Brownian components need finite λ,γ ≥ 0 and ω₀ > 0.')
            if gamma == 0:
                occupation = np.exp(-omega / kt) / -np.expm1(-omega / kt)
                rates.extend((-1j * omega, 1j * omega))
                coeffs.extend((lam*omega*(1 + occupation), lam*omega*occupation))
                continue
            half = gamma / 2
            if omega == half:
                raise ValueError('A critically damped Brownian term has a double pole.')
            if omega > half:
                oscillation = np.sqrt((omega-half)*(omega+half))
                pair = (-half-1j*oscillation, -half+1j*oscillation)
            else:
                split = np.sqrt((half-omega)*(half+omega))
                oscillation = 1j*split
                pair = (-omega**2 / (half+split), -half-split)
            if any(np.any(nu == -rate) for rate in pair):
                raise ValueError('A Brownian decay coincides with a thermal pole.')
            rates.extend(pair)
            amplitude = lam * omega**2 / oscillation
            coeffs.extend((amplitude * bose(1j*pair[0]), -amplitude * bose(1j*pair[1])))
            denominator = (omega**2+nu**2-gamma*nu) * (omega**2+nu**2+gamma*nu)
            thermal -= 4 * kt * eta * lam * omega**2 * gamma * nu / denominator
        rates.extend(-nu)
        coeffs.extend(thermal)
        return cls(CM_TO_RAD_FS * np.asarray(rates), CM_TO_RAD_FS**2 * np.asarray(coeffs))


def normalize_bath(bath, n_sites):
    """Normalize a bath declaration. An absent bath has zero modes at every site."""
    if bath is None:
        return [jnp.empty((len(_BATH_KEYS), 0))], True
    if isinstance(bath, dict):
        arrays = [jnp.asarray(bath[key]) for key in _BATH_KEYS]
        if arrays[0].ndim == 1:
            return [jnp.stack(arrays)], True
        if arrays[0].ndim == 2 and arrays[0].shape[0] == n_sites:
            return list(jnp.stack(arrays, axis=1)), False
        raise ValueError(f'Bath arrays must be 1D or ({n_sites}, M), got {arrays[0].shape}.')
    if len(bath) != n_sites:
        raise ValueError(f'Expected {n_sites} per-site baths, got {len(bath)}.')
    return [jnp.stack([jnp.asarray(site[k]) for k in _BATH_KEYS]) for site in bath], False


@jax.jit
def bath_parameters(raw):
    """Map raw `(4, M)` `[freq, rate, hr, temp]` to `(M, 4)` `[freq, rate, coupling, width]`."""
    freq, rate, hr, temp = raw[0], raw[1], raw[2], raw[3]
    positive = temp > 0.0
    beta_w = freq / (KB_CM_PER_K * jnp.where(positive, temp, 1.0))
    x = jnp.where(positive, beta_w, 1.0)
    occupation = jnp.where(positive, -jnp.exp(-x) / jnp.expm1(-x), 0.0)
    coupling = freq * jnp.sqrt(hr)
    width = jnp.sqrt(2.0 * occupation + 1.0)
    return jnp.stack((freq, rate, coupling, width), axis=-1)


# ---------------------------------------------------------------------------
# 1. Thermal Bargmann polynomial basis
# ---------------------------------------------------------------------------

def _exp_phi12(lam, dt):
    """Singularity-free `(exp(lam*dt), dt*phi1(lam*dt), dt^2*phi2(lam*dt))` for real or complex `lam`."""
    z = lam * dt
    ez = jnp.exp(z)
    # Balance cancellation in expm1(z) − z with the fourth-order series remainder.
    small = jnp.abs(z) < (720 * jnp.finfo(z.dtype).eps) ** (1 / 6)
    safe_z = jnp.where(small, 1.0, z)
    expm1_z = jnp.expm1(z)
    p1 = jnp.where(small, 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0))), expm1_z / safe_z)
    p2 = jnp.where(small, 0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z / 720.0))),
                   (expm1_z - z) / (safe_z * safe_z))
    return ez, dt * p1, (dt * dt) * p2


@jax.jit
def integrals(frequency, damping, duration):
    """Exact 2x2 real transport matrix and first/second exponential integrals."""
    dtype = jnp.result_type(frequency, damping, 0.)
    pole = lax.complex(-0.5 * jnp.asarray(damping, dtype), jnp.asarray(frequency, dtype))
    ez, first, second = _exp_phi12(pole, jnp.asarray(duration, dtype))
    values = jnp.stack((ez, first, second))
    return jnp.stack((jnp.stack((values.real, -values.imag), axis=-1),
                      jnp.stack((values.imag, values.real), axis=-1)), axis=-2)


@partial(jax.jit, static_argnames=('degree',))
def coherent_coefficients(displacement, scalar, degree=6):
    """One- or two-coordinate Bargmann coherent state in total-degree order."""
    powers = jnp.ones((1, displacement.size), dtype=displacement.dtype)
    if degree:
        def advance(value, divisor):
            value = value * displacement / divisor
            return value, value

        _, following = lax.scan(advance, powers[0], jnp.sqrt(jnp.arange(1, degree + 1, dtype=powers.real.dtype)))
        powers = jnp.concatenate((powers, following))
    if displacement.size == 1:
        return scalar * powers[:, 0]
    x, y = zip(*((x, total - x) for total in range(degree + 1) for x in range(total + 1)))
    return scalar * powers[jnp.asarray(x), 0] * powers[jnp.asarray(y), 1]


@partial(jax.jit, static_argnames=('degree',))
def polynomial_map(transport, displacement, query, scalar_exponent, degree=6):
    """Exact infinite-Gaussian interval map projected onto degree-D Bargmann polynomials."""
    states = (tuple((n,) for n in range(degree + 1)) if displacement.size == 1 else
              tuple((x, total - x) for total in range(degree + 1) for x in range(total + 1)))
    positions = {state: index for index, state in enumerate(states)}
    dimension = len(states)
    first = coherent_coefficients(displacement, jnp.exp(scalar_exponent), degree)
    matrix = jnp.zeros((dimension, dimension), dtype=jnp.result_type(first, transport, query)).at[:, 0].set(first)
    if degree:
        predecessors = np.array([[positions.get(state[:i] + (state[i] - 1,) + state[i+1:], 0)
                                  for state in states] for i in range(displacement.size)])
        weights = jnp.sqrt(jnp.asarray(states, dtype=matrix.real.dtype).T)
        axes = np.argmax(np.asarray(states[1:]) > 0, axis=1)
        columns = np.arange(1, dimension)
        parents = predecessors[axes, columns]
        occupations = np.asarray(states)[columns, axes]
        predecessors = jnp.asarray(predecessors)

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
             jnp.sqrt(jnp.asarray(occupations, dtype=matrix.real.dtype))),
        )
    return matrix


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def mode_gates(parameters, duration_fs, degree=6, adjoint=False):
    """Conditional Gaussian mode maps `(M, 4, d, d)` in thermal Bargmann coordinates."""
    sqrt2 = math.sqrt(2)

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        ints = integrals(freq, rate, duration_fs * CM_TO_RAD_FS)
        transport, first, second = ints[0], ints[1], ints[2]
        zero = jnp.zeros(2, dtype=values.dtype)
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
    """Exact coherence readout rows `G_1(dt)[0, :]`, shape `(len(durations), M, d)`."""
    sqrt2 = math.sqrt(2)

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


# ---------------------------------------------------------------------------
# 2. Unified thermal Hilbert-Schmidt Wigner-Hermite basis
# ---------------------------------------------------------------------------

@lru_cache
def _wh_ladders(degree, dtype):
    """Static ladder matrices and trace shared by Gaussian and coupled WH modes."""
    states = tuple((m, total - m) for total in range(degree + 1) for m in range(total + 1))
    pos = {s: i for i, s in enumerate(states)}
    dim = len(states)
    au = np.zeros((dim, dim), dtype=dtype)
    av = np.zeros_like(au)
    for i, (m, n) in enumerate(states):
        if m > 0:
            au[pos[(m - 1, n)], i] = np.sqrt(m)
        if n > 0:
            av[pos[(m, n - 1)], i] = np.sqrt(n)
    t1 = np.zeros(degree + 1, dtype=dtype)
    t1[0] = 1.0
    for k in range(2, degree + 1, 2):
        t1[k] = np.sqrt((k - 1.0) / k) * t1[k - 2]
    return au, av, np.array([t1[m] * t1[n] for m, n in states], dtype=dtype)


def _wh_operators(degree, dtype):
    au, av, trace_vec = _wh_ladders(degree, dtype)
    rot_op = au.T @ av - av.T @ au
    diss_op = 0.5 * ((au @ au - au.T @ au) + (av @ av - av.T @ av))
    return rot_op, diss_op, 0.5 * (au + au.T), av - av.T, trace_vec


def wh_trace_vector(degree=6, dtype=float):
    """Exact trace covector `t` in the Hilbert-Schmidt Wigner-Hermite basis."""
    return jnp.asarray(_wh_ladders(degree, np.dtype(dtype))[2])


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def wh_mode_gates(parameters, duration_fs, degree=6, adjoint=False):
    """Conditional mode maps `(M, 4, d, d)` in the Hilbert-Schmidt Wigner-Hermite basis."""
    rot_op, diss_op, u_op, dv_op, _ = _wh_operators(degree, parameters.dtype)
    sqrt2 = math.sqrt(2)
    dt = jnp.asarray(duration_fs, parameters.dtype) * CM_TO_RAD_FS

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        l0 = freq * rot_op + rate * diss_op
        l3 = l0 + (sqrt2 * coupling / width) * dv_op
        l1 = l0 + 1j * (sqrt2 * coupling * width) * u_op + (coupling / (sqrt2 * width)) * dv_op
        g0 = expm(dt * l0)
        g3 = expm(dt * l3)
        g1 = expm(dt * l1)
        g2 = g1.conj()
        if adjoint:
            return jnp.stack((g0.T, g1.T.conj(), g2.T.conj(), g3.T))
        return jnp.stack((g0, g1, g2, g3))

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree',))
def wh_coherence_rows(parameters, durations_fs, degree=6):
    """Exact coherence readout rows `t^T G_1(dt)` in the Wigner-Hermite basis."""
    rot_op, diss_op, u_op, dv_op, trace_vec = _wh_operators(degree, parameters.dtype)
    sqrt2 = math.sqrt(2)

    def one_duration(duration_fs):
        dt = jnp.asarray(duration_fs, parameters.dtype) * CM_TO_RAD_FS

        def one_mode(values):
            freq, rate, coupling, width = values[0], values[1], values[2], values[3]
            l1 = (freq * rot_op + rate * diss_op
                  + 1j * (sqrt2 * coupling * width) * u_op
                  + (coupling / (sqrt2 * width)) * dv_op)
            return trace_vec @ expm(dt * l1)

        return lax.map(one_mode, parameters)

    return lax.map(one_duration, durations_fs)


# ---------------------------------------------------------------------------
# 3. Orthonormal Hermitian IdTr Fock basis
# ---------------------------------------------------------------------------

def fock_hermitian_basis(nb, dtype=complex):
    """Unitary `U (nb^2, nb^2)` mapping real orthonormal Hermitian IdTr basis to row-major `|i><j|`."""
    d = nb * nb
    dtype = np.result_type(dtype, 1j)
    cols = [np.eye(nb, dtype=dtype).reshape(d) / math.sqrt(nb)]
    for k in range(1, nb):
        diag = np.zeros(nb, dtype=dtype)
        diag[:k] = 1.0
        diag[k] = -float(k)
        diag /= np.sqrt(k * (k + 1.0))
        cols.append(np.diag(diag).reshape(d))
    s2 = 1.0 / math.sqrt(2)
    for i in range(nb):
        for j in range(i + 1, nb):
            sym = np.zeros((nb, nb), dtype=dtype)
            sym[i, j] = sym[j, i] = s2
            cols.append(sym.reshape(d))
            anti = np.zeros((nb, nb), dtype=dtype)
            anti[i, j] = -1j * s2
            anti[j, i] = 1j * s2
            cols.append(anti.reshape(d))
    return np.stack(cols, axis=1)


@partial(jax.jit, static_argnames=('degree',))
def _fock_thermal_vecs(parameters, degree=5):
    """Per-mode unit thermal states `unit(c_th)` and trace covectors `(sqrt(nb) * ||c_th||) e_0`."""
    nb = degree
    d = nb * nb
    u = fock_hermitian_basis(nb, parameters.dtype)
    diag_to_idtr = jnp.asarray(u[::nb + 1, :].real.T)
    sqrt_nb = math.sqrt(nb)
    e0 = jnp.zeros((d,), dtype=parameters.dtype).at[0].set(1.0)
    ns = jnp.arange(nb, dtype=parameters.dtype)

    def one_mode(values):
        width = values[3]
        nbar = 0.5 * jnp.maximum(width * width - 1.0, 0.0)
        r = nbar / (nbar + 1.0)
        pops = jnp.where(ns == 0.0, 1.0, jnp.power(jnp.where(r > 0.0, r, 1.0), ns) * (r > 0.0))
        pops = pops / jnp.sum(pops)
        c_th = diag_to_idtr @ pops
        c_norm = jnp.linalg.norm(c_th)
        return c_th / c_norm, (sqrt_nb * c_norm) * e0

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree', 'adjoint'))
def fock_mode_gates(parameters, duration_fs, degree=5, adjoint=False):
    """Conditional mode maps `(M, 4, nb^2, nb^2)` in the orthonormal Hermitian IdTr Fock basis."""
    ops = _fock_operators(degree, parameters.dtype)
    x_bra = 1j * (ops['b_r'] + ops['bd_r'])
    x_comm = (-1j * (ops['b_l'] + ops['bd_l']) + x_bra).real
    dt = jnp.asarray(duration_fs, parameters.dtype) * CM_TO_RAD_FS

    def one_mode(values):
        freq, rate, coupling, width = values[0], values[1], values[2], values[3]
        nbar = 0.5 * jnp.maximum(width * width - 1.0, 0.0)
        l0 = freq * ops['k_num'] + rate * ((nbar + 1.0) * ops['d_dn'] + nbar * ops['d_up'])
        l3 = l0 + coupling * x_comm
        l1 = l0 + coupling * x_bra
        g0 = expm(dt * l0)
        g3 = expm(dt * l3)
        g1 = expm(dt * l1)
        g2 = g1.conj()
        if adjoint:
            return jnp.stack((g0.T, g1.T.conj(), g2.T.conj(), g3.T))
        return jnp.stack((g0, g1, g2, g3))

    return lax.map(one_mode, parameters)


@partial(jax.jit, static_argnames=('degree',))
def fock_coherence_rows(parameters, durations_fs, degree=5):
    """Exact coherence readout rows `t_m^T G_1(dt)` in the orthonormal IdTr Fock basis."""
    _, t_vecs = _fock_thermal_vecs(parameters, degree=degree)
    scales = t_vecs[:, 0]

    def one_duration(duration_fs):
        return scales[:, None] * fock_mode_gates(parameters, duration_fs, degree=degree, adjoint=False)[:, 1, 0, :]

    return lax.map(one_duration, durations_fs)


# ---------------------------------------------------------------------------
# 4. Unified bath basis contract: `(gate_fn, row_fn)`, `dim`, `LocalMetric`
# ---------------------------------------------------------------------------

def gate_fn_for(basis):
    """Return `(gate_fn, row_fn)` for `'bargmann'`, `'wh'`, or `'fock'`."""
    if basis == 'bargmann':
        return mode_gates, coherence_rows
    if basis == 'wh':
        return wh_mode_gates, wh_coherence_rows
    if basis == 'fock':
        return fock_mode_gates, fock_coherence_rows
    raise ValueError(f"basis must be 'bargmann', 'wh', or 'fock', got {basis!r}.")


@partial(jax.jit, static_argnames=('basis', 'degree'))
def free_mode_gates(parameters, duration_fs, degree, basis):
    """Ground-state waiting needs only the unforced mode channel."""
    gates, _ = gate_fn_for(basis)
    return gates(parameters, duration_fs, degree)[:, 0]


@partial(jax.jit, static_argnames=('basis', 'degree'))
def readout_rows(basis, parameters, offsets, degree, metric=None):
    """Evaluate the declared bath trace after each fractional coherence step."""
    gate, native_rows = gate_fn_for(basis)
    if metric is None:
        return native_rows(parameters, offsets, degree)
    row = evaluation_rows(metric.trace_vec)

    def propagate(offset):
        coherence = gate(parameters, offset, degree)[:, 1]
        return coherence[:, 0, :] if row is None else (row[..., None, :] @ coherence)[..., 0, :]

    return lax.map(propagate, offsets)


def local_dim(basis, degree):
    """Single-mode local dimension for `basis` and `degree`."""
    return degree * degree if basis == 'fock' else (degree + 1) * (degree + 2) // 2


def metric(basis, site_params, shared_bath, degree, *, n_sites=None, custom_metric=None, dtype=float):
    """Return per-site `LocalMetric` list for any Gaussian bath basis or custom transform."""
    if n_sites is None:
        n_sites = len(site_params)
    if custom_metric is not None:
        if isinstance(custom_metric, LocalMetric):
            metrics = [custom_metric] * n_sites
        elif isinstance(custom_metric, tuple) and len(custom_metric) == 2 and isinstance(custom_metric[0], (jnp.ndarray, np.ndarray)):
            metrics = [LocalMetric(jnp.asarray(custom_metric[0]), jnp.asarray(custom_metric[1]))] * n_sites
        else:
            metrics = list(custom_metric)
        if len(metrics) != n_sites:
            raise ValueError(f'Expected one local metric for each of {n_sites} sites.')
        if basis == 'fock' and site_params is None and any(m.init_vec is None or m.trace_vec is None for m in metrics):
            raise ValueError('Custom Fock gates without matching bath modes require explicit initial and trace vectors.')
        return metrics
    if basis == 'wh':
        if degree % 2 != 0:
            raise ValueError(f"basis='wh' requires an even degree for exact trace preservation, got {degree}.")
        if site_params is None or shared_bath:
            precision = dtype if site_params is None else site_params[0].dtype
            return [LocalMetric(trace_vec=wh_trace_vector(degree, precision))] * n_sites
        return [LocalMetric(trace_vec=wh_trace_vector(degree, p.dtype)) for p in site_params]
    if basis == 'fock':
        if site_params is None:
            raise ValueError("Custom Fock gates require initial and trace vectors in custom_metric "
                             "when their mode counts differ from the declared bath.")
        if shared_bath:
            v0, t0 = _fock_thermal_vecs(site_params[0], degree)
            return [LocalMetric(trace_vec=t0, init_vec=v0)] * n_sites
        return [LocalMetric(trace_vec=t, init_vec=v) for v, t in (_fock_thermal_vecs(p, degree) for p in site_params)]
    if basis == 'bargmann':
        return [LocalMetric()] * n_sites
    raise ValueError(f"basis must be 'bargmann', 'wh', or 'fock', got {basis!r}.")


def prepare_hermitian_gates(custom_gates, leg_metrics, n_sites):
    """Express custom gates and both boundaries in the physical Hermitian frame.

    Population branches are real there. Coherence branches form a conjugate
    pair. Verify these identities before a Hermitian comb packs either branch.
    """
    if custom_gates is None:
        return None, leg_metrics
    forward = custom_gates[0]
    backward = custom_gates[1] if len(custom_gates) > 1 else None
    if isinstance(forward, (np.ndarray, jax.Array)):
        forward = [forward] * n_sites
    if backward is None or isinstance(backward, (np.ndarray, jax.Array)):
        backward = [backward] * n_sites
    prepared = {}
    sites = []
    for gate, adjoint, metric in zip(forward, backward, leg_metrics, strict=True):
        key = (id(gate), id(adjoint), id(metric))
        if key not in prepared:
            op = physical_operator(jnp.asarray(gate), metric)
            dual = (op.conj().swapaxes(-1, -2) if adjoint is None or not metric.is_ortho
                    else jnp.asarray(adjoint))
            for branches in (op, dual):
                if branches.ndim != 4 or branches.shape[1] != 4 or branches.shape[2] != branches.shape[3]:
                    raise ValueError('Custom gates need shape (modes, 4, dimension, dimension).')
                norms = jnp.linalg.norm(branches, axis=(-2, -1))
                defects = jnp.stack((jnp.linalg.norm(branches[:, 0].imag, axis=(-2, -1)),
                                     jnp.linalg.norm(branches[:, 3].imag, axis=(-2, -1)),
                                     jnp.linalg.norm(branches[:, 1] - branches[:, 2].conj(), axis=(-2, -1))), axis=-1)
                scale = jnp.stack((norms[:, 0], norms[:, 3], norms[:, 1] + norms[:, 2]), axis=-1)
                if bool(jnp.any(defects > branches.shape[-1] * jnp.finfo(branches.dtype).eps * scale)):
                    raise ValueError('Custom gates must preserve Hermiticity in the physical frame specified by custom_metric.')
            s, inv = normalized_maps(metric, op.shape[0])
            seed, trace = metric.init_vec, metric.trace_vec
            if s is not None:
                seed = s[..., :, 0] if seed is None else (s @ seed[..., None])[..., 0]
                inv_h = inv.conj().swapaxes(-1, -2)
                trace = inv_h[..., :, 0] if trace is None else (inv_h @ trace[..., None])[..., 0]
            elif seed is not None:
                # The coordinates have scalar freedom even when S is the identity.
                norm = jnp.linalg.norm(seed, axis=-1, keepdims=True)
                seed = seed / norm
                if trace is None:
                    trace = jnp.zeros(seed.shape[-1], dtype=seed.dtype).at[0].set(1)
                trace = trace * norm
            for v in (seed, trace):
                if v is not None and bool(jnp.any(
                    jnp.linalg.norm(v.imag, axis=-1) >
                    v.shape[-1] * jnp.finfo(v.dtype).eps * jnp.linalg.norm(v, axis=-1)
                )):
                    raise ValueError('Custom bath boundaries must be Hermitian in the physical frame.')
            metric_out = LocalMetric(trace_vec=None if trace is None else trace.real,
                                     init_vec=None if seed is None else seed.real)
            prepared[key] = op, dual, metric_out
        sites.append(prepared[key])
    gates, adjoints, metrics = zip(*sites)
    return (gates, adjoints), metrics


def step_gates(
    basis, site_params, shared_bath, step_fs, degree, *,
    n_sites=None, adjoint=False, metrics=None, custom_gates=None,
):
    """Build per-site `(M_s, 4, d, d)` conditional mode gates honoring `LocalMetric` adjoints."""
    if n_sites is None:
        n_sites = len(metrics) if metrics is not None else len(site_params)
    if metrics is None:
        metrics = metric(basis, site_params, shared_bath, degree, n_sites=n_sites)
    if custom_gates is not None:
        cg_fwd = custom_gates[0]
        fwd_list = ([jnp.asarray(cg_fwd)] * n_sites
                    if isinstance(cg_fwd, (jnp.ndarray, np.ndarray)) else [jnp.asarray(g) for g in cg_fwd])
        if not adjoint:
            return fwd_list
        cg_adj = custom_gates[1] if len(custom_gates) > 1 else None
        adj_list = (None if cg_adj is None else
                    ([jnp.asarray(cg_adj)] * n_sites
                     if isinstance(cg_adj, (jnp.ndarray, np.ndarray)) else [jnp.asarray(g) for g in cg_adj]))
        return [
            dual_map(fwd_list[s], metrics[s]) if (not metrics[s].is_ortho or adj_list is None) else adj_list[s]
            for s in range(n_sites)
        ]
    gate_fn, _ = gate_fn_for(basis)
    step_arr = jnp.asarray(step_fs)

    def _one(params, lm):
        if adjoint:
            return (dual_map(gate_fn(params, step_arr, degree, adjoint=False), lm)
                    if not lm.is_ortho else gate_fn(params, step_arr, degree, adjoint=True))
        return gate_fn(params, step_arr, degree, adjoint=False)

    if shared_bath:
        if not adjoint:
            g0 = gate_fn(site_params[0], step_arr, degree, adjoint=False)
            return [g0] * n_sites
        if all(lm.is_ortho for lm in metrics):
            g0 = gate_fn(site_params[0], step_arr, degree, adjoint=True)
            return [g0] * n_sites
        g0_fwd = gate_fn(site_params[0], step_arr, degree, adjoint=False)
        return [dual_map(g0_fwd, lm) for lm in metrics]
    return [_one(site_params[s], metrics[s]) for s in range(n_sites)]


# ---------------------------------------------------------------------------
# 5. Paired Brownian / rational Bargmann-HEOM local gates
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('degree', 'adjoint', 'hyperbolic', 'single_axis'))
def brownian_pair_gate(freq, damp, a, b, c, d_cos, dt, degree=6,
                       eig_vals=(0.0, 1.0), adjoint=False, hyperbolic=False, *, single_axis=False):
    """Projected Gaussian interval map. A lone real pole needs only one hierarchy index."""
    dtype = jnp.result_type(freq, damp, a, b, c, d_cos, 0.)
    freq, damp, dt = jnp.asarray(freq, dtype), jnp.asarray(damp, dtype), jnp.asarray(dt, dtype)
    s0, s1 = eig_vals
    if single_axis:
        transport, first, second = (v.reshape(1, 1) for v in _exp_phi12(-0.5 * damp, dt))
        amplitude = jnp.abs(a)
    elif hyperbolic:
        # The two eigenvectors are (1, ±1)/sqrt(2).
        poles = jnp.stack((-0.5 * damp + freq, -0.5 * damp - freq))
        values = jnp.stack(_exp_phi12(poles, dt))
        diag, off = 0.5 * (values[:, 0] + values[:, 1]), 0.5 * (values[:, 0] - values[:, 1])
        transport, first, second = jnp.stack((jnp.stack((diag, off), -1), jnp.stack((off, diag), -1)), -2)
        amplitude = jnp.maximum(jnp.abs(a), jnp.abs(b))
    else:
        transport, first, second = integrals(freq, damp, dt)
        amplitude = jnp.hypot(a, b)
    scale = jnp.sqrt(2. * jnp.maximum(amplitude, jnp.maximum(jnp.abs(c), jnp.abs(d_cos))))
    divisor = jnp.where(scale > 0, scale, 1.)
    sign = -1. if hyperbolic else 1.
    gates = []
    for q, (sk, sb) in [(0, (s0, s0)), (1, (s0, s1)), (2, (s1, s0)), (3, (s1, s1))]:
        ar = jnp.array([1j * scale * (sb - sk), 0.])[:transport.shape[0]]
        br = jnp.array([-1j * a * (sk - sb) + d_cos * (sk + sb),
                        sign * (1j * b * (sk - sb) + c * (sk + sb))])[:transport.shape[0]] / divisor
        if q in (0, 3):
            br, ar = br.real, ar.real
        disp = first @ br
        query = first.T @ ar
        scalar = ar @ (second @ br)
        if adjoint:
            gate = polynomial_map(transport.T, query.conj(), disp.conj(), scalar.conj(), degree)
        else:
            gate = polynomial_map(transport, disp, query, scalar, degree)
        gates.append(gate)
    return jnp.stack(gates)


def pair_complex_poles(lams, weights):
    """Realize a finite exponential correlation without moving any pole.

    An exact conjugate pair shares a two-coordinate real transport. A missing
    partner carries zero residue. Equal exponents add before pairing.
    """
    lams, weights = np.asarray(lams), np.asarray(weights)
    if lams.ndim != 1 or weights.shape != lams.shape:
        raise ValueError('Rational exponents and residues must be equal-length vectors.')
    if not (np.isfinite(lams).all() and np.isfinite(weights).all()) or np.any(lams.real > 0):
        raise ValueError('Rational exponents and residues must be finite with Re(exponent) ≤ 0.')
    residues = {}
    for lam, weight in zip(lams, weights):
        residues[lam] = residues.get(lam, 0) + weight
    modes = []
    for lam in tuple(residues):
        if lam not in residues:
            continue
        if lam.imag == 0:
            w = residues.pop(lam)
            if w != 0:
                modes.append((0., -2 * lam.real, w.real, 0., 0., w.imag))
        else:
            positive = complex(lam.real, abs(lam.imag))
            wp, wm = residues.pop(positive.conjugate(), 0j), residues.pop(positive, 0j)
            if wp != 0 or wm != 0:
                modes.append((positive.imag, -2 * lam.real, (wp + wm).real, (wp - wm).imag,
                              (wp - wm).real, (wp + wm).imag))
    return modes


def paired_rational_gates(lams, weights, dt, degrees, eig_vals=(0.0, 1.0), adjoint=False):
    """Build uncoupled Bargmann-HEOM mode gates for any Hurwitz rational BCF."""
    modes = pair_complex_poles(lams, weights)
    degs = [int(degrees)] * len(modes) if isinstance(degrees, (int, np.integer)) else [int(d) for d in degrees]
    if len(degs) != len(modes):
        raise ValueError(f'Expected {len(modes)} degrees for {len(modes)} paired modes, got {len(degs)}.')
    gates = [brownian_pair_gate(*md, dt, degree=d, eig_vals=eig_vals, adjoint=adjoint, single_axis=md[0] == 0)
             for md, d in zip(modes, degs)]
    return gates, modes


@partial(jax.jit, static_argnames=('degree', 'single_axis', 'ground'))
def _rational_intervals(parameters, dt, degree, *, single_axis, ground):
    def mode(p):
        if ground:
            if single_axis:
                return jnp.diag(jnp.exp(-0.5 * p[1] * dt * jnp.arange(degree + 1, dtype=p.dtype)))
            transport = integrals(p[0], p[1], dt)[0]
            zero = jnp.zeros(2, p.dtype)
            return polynomial_map(transport, zero, zero, jnp.asarray(0., p.dtype), degree)
        return brownian_pair_gate(*p, dt, degree=degree, single_axis=single_axis)
    return lax.map(mode, parameters)


def compile_local_bath(bath, n_sites, step_fs, degree, basis, *, custom_metric=None):
    """Compile independent-site interval maps and their physical duals for spectroscopy."""
    if isinstance(bath, RationalBath):
        sites = [bath] * n_sites
    elif isinstance(bath, (list, tuple)):
        if len(bath) != n_sites:
            raise ValueError(f'Expected {n_sites} per-site baths, got {len(bath)}.')
        sites = bath
    else:
        raw, shared = normalize_bath(bath, n_sites)
        sites = raw * n_sites if shared else raw

    # Equal declarations reuse gates. Their dynamical arm tensors remain independent.
    classes = tuple(map(id, sites))
    parameters, single_axis, residuals = {}, {}, {}
    for key, site in zip(classes, sites):
        if key in parameters:
            continue
        if isinstance(site, RationalBath):
            if basis != 'bargmann':
                raise ValueError('A rational hierarchy requires the Bargmann basis.')
            modes = pair_complex_poles(site.exponents, site.residues)
            dtype = np.result_type(np.asarray(site.exponents).real, np.asarray(site.residues).real, 1.)
            parameters[key] = jnp.asarray(modes, dtype=dtype).reshape(-1, 6)
            # Keep a uniform physical leg on each arm. For real-only sites the
            # second oscillator coordinate stays exactly in its vacuum.
            single_axis[key] = all(m[0] == 0 for m in modes)
            if not np.isfinite(site.residual) or site.residual < 0:
                raise ValueError('A white-noise dephasing residual must be finite and nonnegative.')
            residuals[key] = site.residual
        else:
            raw = normalize_bath(site, 1)[0][0] if site is None or isinstance(site, dict) else site
            parameters[key] = bath_parameters(raw)
    metrics = metric(basis, [parameters[k] for k in classes], len(parameters) == 1, degree,
                     n_sites=n_sites, custom_metric=custom_metric)
    if custom_metric is not None:
        for key, lm in zip(classes, metrics):
            if key in single_axis:
                for value in (lm.init_vec, lm.trace_vec):
                    if value is not None and not (np.all(np.asarray(value)[..., 0] == 1) and
                                                  np.all(np.asarray(value)[..., 1:] == 0)):
                        raise ValueError('Rational hierarchy initial and trace vectors must be e0.')
    kernel, _ = gate_fn_for(basis)

    def intervals(duration_fs, ground=False):
        gates = {}
        for key, p in parameters.items():
            if key in single_axis:
                delta = residuals[key]
                if not len(p) and delta:
                    op = jnp.ones((1, 1, 1) if ground else (1, 4, 1, 1), dtype=p.dtype)
                else:
                    op = _rational_intervals(p, duration_fs, degree, single_axis=single_axis[key], ground=ground)
                # A scalar on the coherence branch commutes with every conditional mode gate.
                gates[key] = op.at[0, 1:3].multiply(jnp.exp(-delta * duration_fs)) if delta and not ground else op
            elif ground:
                gates[key] = free_mode_gates(p, duration_fs, degree, basis)
            else:
                gates[key] = kernel(p, duration_fs, degree)
        return tuple(gates[k] for k in classes)

    def duals(gates):
        bank, values = {}, []
        for g, lm in zip(gates, metrics):
            key = (id(g), id(lm.to_ortho), id(lm.from_ortho))
            if key not in bank:
                bank[key] = dual_map(g, lm)
            values.append(bank[key])
        return tuple(values)

    def free_gates(duration_fs, adjoint=False):
        values = intervals(duration_fs, ground=True)
        return {s: g for s, g in enumerate(duals(values) if adjoint else values) if len(g)}

    forward = intervals(step_fs)
    return forward, duals(forward), metrics, free_gates


# ---------------------------------------------------------------------------
# 6. Coupled bosonic bath Liouville MPOs (`fock` and thermal `wh`)
# ---------------------------------------------------------------------------

@lru_cache
def _fock_operators(nf, dtype):
    """Static creation, annihilation, rotation and damping in the IdTr basis."""
    u = fock_hermitian_basis(nf, dtype)
    uh = u.conj().T
    b = np.diag(np.sqrt(np.arange(1, nf, dtype=dtype)), 1)
    bd = b.T
    eye = np.eye(nf, dtype=dtype)
    b_l = uh @ np.kron(b, eye) @ u
    bd_l = uh @ np.kron(bd, eye) @ u
    b_r = uh @ np.kron(eye, b.T) @ u
    bd_r = uh @ np.kron(eye, bd.T) @ u
    num_l = uh @ np.kron(bd @ b, eye) @ u
    num_r = uh @ np.kron(eye, (bd @ b).T) @ u
    d_dn = (b_l @ bd_r - 0.5 * (num_l + num_r)).real
    num_up_l = uh @ np.kron(b @ bd, eye) @ u
    num_up_r = uh @ np.kron(eye, (b @ bd).T) @ u
    d_up = (bd_l @ b_r - 0.5 * (num_up_l + num_up_r)).real
    k_num = (-1j * (num_l - num_r)).real
    return dict(b_l=b_l, bd_l=bd_l, b_r=b_r, bd_r=bd_r, k_num=k_num,
                d_dn=d_dn, d_up=d_up, diagonal=uh[:, ::nf + 1].real)


def _fock_mode_ops(nf, n_bar):
    dtype = n_bar.dtype
    ops = _fock_operators(nf, dtype)
    populations = (n_bar / (n_bar + 1.)) ** np.arange(nf, dtype=dtype)
    v_vac = ops['diagonal'] @ (populations / populations.sum())
    e_id = np.zeros(nf * nf, dtype=dtype)
    e_id[0] = 1.0
    scale = math.sqrt(nf)
    b_l, bd_l = ops['b_l'], ops['bd_l']
    site_ops = np.stack([b_l.real, b_l.imag, bd_l.real, bd_l.imag])
    cdtype = b_l.dtype
    coeffs = dict(
        bl=np.array([1.0, 1j, 0.0, 0.0], dtype=cdtype),
        bdr=np.array([1.0, -1j, 0.0, 0.0], dtype=cdtype),
        bdl=np.array([0.0, 0.0, 1.0, 1j], dtype=cdtype),
        br=np.array([0.0, 0.0, 1.0, -1j], dtype=cdtype),
    )
    return dict(
        **ops, nf=nf, d=nf * nf, eye=np.eye(nf * nf, dtype=dtype),
        site_ops=site_ops, coeffs=coeffs,
        v_vac=v_vac, t_vec=scale * e_id, e_id=e_id,
        adj_t_vec=scale * v_vac, scale=scale,
    )


def _wh_mode_ops(degree, n_bar):
    deg = int(degree)
    if deg % 2 != 0:
        raise ValueError(f'Wigner-Hermite coupled basis requires even degree; got {deg}.')
    dtype = n_bar.dtype
    cdtype = np.result_type(dtype, 1j)
    au, av, t_vec = _wh_ladders(deg, dtype)
    d = len(t_vec)
    adu, adv = au.T, av.T
    s2 = math.sqrt(2)
    u_op, v_op = (au + adu) / s2, (av + adv) / s2
    du_op, dv_op = (au - adu) / s2, (av - adv) / s2
    sig = float(np.sqrt(max(float(n_bar), 0.0) + 0.5))
    c_pos, c_der = sig / s2, 0.5 / (sig * s2)
    coeffs = dict(
        bl=np.array([c_pos, 1j * c_pos, c_der, 1j * c_der], dtype=cdtype),
        br=np.array([c_pos, 1j * c_pos, -c_der, -1j * c_der], dtype=cdtype),
        bdl=np.array([c_pos, -1j * c_pos, -c_der, 1j * c_der], dtype=cdtype),
        bdr=np.array([c_pos, -1j * c_pos, c_der, -1j * c_der], dtype=cdtype),
    )
    site_ops = np.stack([u_op, v_op, du_op, dv_op], axis=0)
    b_l = np.tensordot(coeffs['bl'], site_ops, axes=1)
    b_r = np.tensordot(coeffs['br'], site_ops, axes=1)
    bd_l = np.tensordot(coeffs['bdl'], site_ops, axes=1)
    bd_r = np.tensordot(coeffs['bdr'], site_ops, axes=1)
    k_num = adu @ av - adv @ au
    d_dn = (0.5 * (b_l - b_r) @ bd_r + 0.5 * (bd_r - bd_l) @ b_l).real
    d_up = (0.5 * (bd_l - bd_r) @ b_r + 0.5 * (b_r - b_l) @ bd_l).real

    scale = float(np.linalg.norm(t_vec))
    e_id = t_vec / scale
    v_vac = np.zeros(d, dtype=dtype)
    v_vac[0] = 1.0
    return dict(
        nf=deg, d=d, eye=np.eye(d, dtype=dtype),
        b_l=b_l, bd_l=bd_l, b_r=b_r, bd_r=bd_r,
        k_num=k_num, d_dn=d_dn, d_up=d_up,
        site_ops=site_ops, coeffs=coeffs,
        v_vac=v_vac, t_vec=t_vec, e_id=e_id,
        adj_t_vec=scale * v_vac, scale=scale,
    )


def build_coupled_mpos(omega, gamma, c, nfs, eig_vals=(0.0, 1.0), tol=None,
                       gamma_up=None, basis='fock', n_bars=None):
    """Build exact SVD-compressed conditional Liouville MPOs for coupled CPTP bosonic baths."""
    numerics = (omega, gamma, c, gamma_up, n_bars)
    cdtype = np.result_type(1j, *(np.asarray(x) for x in numerics if x is not None))
    real_dtype = np.empty((), dtype=cdtype).real.dtype
    omega = np.asarray(omega, dtype=cdtype)
    gamma = np.asarray(gamma, dtype=cdtype)
    gamma_up = np.zeros_like(gamma) if gamma_up is None else np.asarray(gamma_up, dtype=cdtype)
    c = np.asarray(c, dtype=cdtype).reshape(-1)
    m = len(c)
    nfs = [int(nfs)] * m if isinstance(nfs, (int, np.integer)) else [int(x) for x in nfs]
    nb_arr = np.zeros(m, dtype=real_dtype) if n_bars is None else np.asarray(n_bars, dtype=real_dtype)
    if basis == 'fock':
        ops = [_fock_mode_ops(nf, nb) for nf, nb in zip(nfs, nb_arr)]
    elif basis == 'wh':
        ops = [_wh_mode_ops(deg, nb) for deg, nb in zip(nfs, nb_arr)]
    else:
        raise ValueError(f'Unknown coupled-arm basis: {basis!r}')
    s0, s1 = float(eig_vals[0]), float(eig_vals[1])

    site_basis = [op['site_ops'] for op in ops]
    c_blocks = np.zeros((m, m, 4, 4), dtype=real_dtype)
    for j in range(m):
        cj = ops[j]['coeffs']
        j_diff_bd, j_sum_bd = cj['bdl'] - cj['bdr'], cj['bdl'] + cj['bdr']
        j_diff_b, j_sum_b = cj['bl'] - cj['br'], cj['bl'] + cj['br']
        for k in range(j + 1, m):
            ck = ops[k]['coeffs']
            k_diff_bd, k_sum_bd = ck['bdl'] - ck['bdr'], ck['bdl'] + ck['bdr']
            k_diff_b, k_sum_b = ck['bl'] - ck['br'], ck['bl'] + ck['br']
            blk = (
                -0.5j * omega[j, k] * (np.outer(j_diff_bd, k_sum_b) + np.outer(j_sum_bd, k_diff_b))
                - 0.5j * omega[k, j] * (np.outer(j_sum_b, k_diff_bd) + np.outer(j_diff_b, k_sum_bd))
                + 0.5 * gamma[j, k] * (np.outer(cj['bdr'], k_diff_b) + np.outer(-j_diff_bd, ck['bl']))
                + 0.5 * gamma[k, j] * (np.outer(j_diff_b, ck['bdr']) + np.outer(cj['bl'], -k_diff_bd))
                + 0.5 * gamma_up[j, k] * (np.outer(j_diff_bd, ck['br']) + np.outer(cj['bdl'], -k_diff_b))
                + 0.5 * gamma_up[k, j] * (np.outer(cj['br'], k_diff_bd) + np.outer(-j_diff_b, ck['bdl']))
            )
            c_blocks[j, k] = blk.real

    l_loc = [
        (omega[j, j].real * ops[j]['k_num']
         + gamma[j, j].real * ops[j]['d_dn']
         + gamma_up[j, j].real * ops[j]['d_up']).real
        for j in range(m)
    ]
    l_sb = {0: [], 1: [], 2: [], 3: []}
    for j in range(m):
        op = ops[j]
        x_l = np.conj(c[j]) * op['b_l'] + c[j] * op['bd_l']
        x_r = np.conj(c[j]) * op['b_r'] + c[j] * op['bd_r']
        for q, (sk, sb) in [(0, (s0, s0)), (1, (s0, s1)), (2, (s1, s0)), (3, (s1, s1))]:
            term = -1j * (sk * x_l - sb * x_r)
            l_sb[q].append(term.real if q in (0, 3) else term)

    relative = 4 * m * np.finfo(c_blocks.dtype).eps if tol is None else tol
    cutoff = relative * np.linalg.norm(c_blocks)
    tail = np.zeros((0, 4 * m), dtype=real_dtype)
    transitions = []
    for j in range(m):
        r_prev = tail.shape[0]
        finish = tail[:, :4]
        if j < m - 1:
            row_j = c_blocks[j, j + 1:, :, :].transpose(1, 0, 2).reshape(4, 4 * (m - j - 1))
            block = np.vstack((tail[:, 4:], row_j)) if r_prev > 0 else row_j
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                passed = u[:r_prev, :]
                start = u[r_prev:, :]
                tail = sv[:, None] * vh
            else:
                passed = np.zeros((r_prev, 0), dtype=real_dtype)
                start = np.zeros((4, 0), dtype=real_dtype)
                tail = np.zeros((0, 4 * (m - j - 1)), dtype=real_dtype)
            r_next = tail.shape[0]
        else:
            passed = np.zeros((r_prev, 0), dtype=real_dtype)
            start = np.zeros((4, 0), dtype=real_dtype)
            r_next = 0
        transitions.append((r_prev, r_next, start, passed, finish))

    mpos, adj_mpos = {}, {}
    for q in (0, 1, 2, 3):
        dtype = real_dtype if q in (0, 3) else cdtype
        cores, adj_cores = [], []
        for j in range(m):
            r_prev, r_next, start, passed, finish = transitions[j]
            d = ops[j]['d']
            wl = 1 if j == 0 else (r_prev + 2)
            wr = 1 if j == m - 1 else (r_next + 2)
            w = np.zeros((wl, d, d, wr), dtype=dtype)
            end_r, end_l = wr - 1, wl - 1
            w[0, :, :, end_r] = l_loc[j] + l_sb[q][j]
            if j < m - 1:
                w[0, :, :, 0] = ops[j]['eye']
                if r_next > 0:
                    w[0, :, :, 1:1 + r_next] = np.einsum('ak,apq->pqk', start, site_basis[j])
            if j > 0:
                w[end_l, :, :, end_r] = ops[j]['eye']
                if r_prev > 0:
                    w[1:1 + r_prev, :, :, end_r] = np.einsum('la,apq->lpq', finish, site_basis[j])
            if 0 < j < m - 1 and r_prev > 0 and r_next > 0:
                w[1:1 + r_prev, :, :, 1:1 + r_next] = np.einsum('lk,pq->lpqk', passed, ops[j]['eye'])
            cores.append(jnp.asarray(w))
            adj_cores.append(jnp.asarray(w.transpose(0, 2, 1, 3).conj()))
        mpos[q] = tuple(cores)
        adj_mpos[q] = tuple(adj_cores)

    return dict(
        mpos=mpos,
        adj_mpos=adj_mpos,
        v_vac=tuple(jnp.asarray(op['v_vac']) for op in ops),
        t_vecs=tuple(jnp.asarray(op['t_vec']) for op in ops),
        e_ids=tuple(jnp.asarray(op['e_id']) for op in ops),
        adj_t_vecs=tuple(jnp.asarray(op['adj_t_vec']) for op in ops),
        scales=tuple(op['scale'] for op in ops),
        dims=tuple(op['d'] for op in ops),
        nfs=tuple(nfs),
        mpo_bonds=tuple(c.shape[-1] for c in mpos[0][:-1]),
    )
