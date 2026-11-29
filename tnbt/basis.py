"""Coordinate maps for one physical Hilbert space.

Primal coefficients c represent g = S c in the orthonormal frame. A covector
represented by t pairs with c as tᴴ c, so its orthonormal coordinates are S⁻ᴴ t.
A leading axis on a map or boundary vector enumerates local modes.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


def evaluation_rows(covectors):
    """Rows tᴴ for contraction with stored coefficients. Mode axes retain their order."""
    return jax.tree.map(jnp.conj, covectors)


def _apply(matrix, vector):
    if matrix is None:
        return vector
    if vector is None:
        return matrix[..., :, 0]
    return (matrix @ vector[..., None])[..., 0]


def unit_norm(vector):
    """Return row-wise unit vectors and lengths, scaling before the sum of squares."""
    size = jnp.maximum(jnp.abs(vector.real), jnp.abs(vector.imag)) if jnp.iscomplexobj(vector) else jnp.abs(vector)
    scale = jnp.max(size, axis=-1, keepdims=True, initial=0.)
    scaled = vector / jnp.where(scale == 0, 1, scale)
    length = jnp.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / jnp.where(length == 0, 1, length), (scale * length)[..., 0]


def _unit(vector):
    """Unit local vector, with None encoding the exact first basis vector."""
    if vector is None or vector.size == 0:
        return None
    unit, _ = unit_norm(vector)
    if not isinstance(unit, jax.core.Tracer) and bool(
        jnp.all(unit[..., 0] == 1) & jnp.all(unit[..., 1:] == 0)
    ):
        return None
    return unit


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LocalMetric:
    """Base norm ‖S c‖, trace covector t and initial vector v in stored coordinates.

    to_ortho is S and from_ortho is S⁻¹. For a passive re-encoding c' = R c,
    use S' = S R⁻¹, t' = R⁻ᴴ t and
    v' = R v, with gates A' = R A R⁻¹. This preserves the norm and tᴴc.
    At fixed coefficients and gates, changing SᴴS changes the approximation
    objective. Omitted maps specify an orthonormal frame. Each omitted
    boundary vector denotes e₀.
    """

    to_ortho: object = None
    from_ortho: object = None
    trace_vec: object = None
    init_vec: object = None

    @property
    def is_ortho(self):
        return self.to_ortho is None

    def _dual_trace_raw(self):
        transform = None if self.is_ortho else self.from_ortho.conj().swapaxes(-1, -2)
        return _apply(transform, self.trace_vec)

    @property
    def dual_init_vec(self):
        return _unit(self._dual_trace_raw())

    @property
    def dual_trace_vec(self):
        return _unit(_apply(self.to_ortho, self.init_vec))

    def log_scale(self, n_modes):
        """Log norm of the physical product trace omitted by unit dual seeds."""
        trace = self._dual_trace_raw()
        if trace is None or n_modes == 0:
            return jnp.asarray(0.)
        _, norms = unit_norm(trace)
        return jnp.broadcast_to(jnp.log(norms), (n_modes,)).sum()


def normalized_maps(metric, n_modes):
    """Use the same unit-norm bath seed for all primal samples at a site."""
    if metric is None or metric.is_ortho:
        return None, None
    scale = unit_norm(_apply(metric.to_ortho, metric.init_vec))[1][..., None, None]
    shape = (n_modes, *metric.to_ortho.shape[-2:])
    return (jnp.broadcast_to(metric.to_ortho / scale, shape),
            jnp.broadcast_to(metric.from_ortho * scale, shape))



def physical_operator(op, metric):
    """Represent a storage operator in the orthonormal frame, including any mode batch."""
    if metric is None or metric.is_ortho:
        return op
    transform, inverse = metric.to_ortho, metric.from_ortho
    shape = (*transform.shape[:-2], *((1,) * (op.ndim - transform.ndim)), *transform.shape[-2:])
    return transform.reshape(shape) @ op @ inverse.reshape(shape)


def dual_map(op, metric=None):
    """Adjoint of a physical operator, expressed in the orthonormal frame."""
    return physical_operator(op, metric).conj().swapaxes(-1, -2)


def pullback_leg(tensor, metric, axis=-1, *, adjoint_guide=False):
    """Map primal pilots by S or dual sample covectors by Sᴴ along the physical leg."""
    if metric is None or metric.is_ortho:
        return tensor
    matrix = metric.to_ortho
    if not adjoint_guide:
        matrix = matrix.conj().swapaxes(-2, -1)
    data = jnp.moveaxis(tensor, axis, -1)
    if matrix.ndim == 2:
        pulled = data @ matrix.T
    else:
        pulled = jnp.einsum('m...p,mqp->m...q', data, matrix)
    return jnp.moveaxis(pulled, -1, axis)
