"""Count the floating-point operations of the JAX code a solver runs.

`install` replaces `jax.jit`. Each compiled function gets a cost from its jaxpr, per
input shape, and every call adds that cost to a process-wide total. The count does not
depend on the machine, on threads, or on Python overhead. Adapted from the FMO bench.

Conventions, in real operations: real add 1, real mul 1, complex add 2, complex mul 6,
one matmul entry 2 (real) or 8 (complex). Decompositions use the Golub-Van Loan counts,
times 4 for complex data. Moving data costs nothing.
"""

from __future__ import annotations

import math
import threading
from functools import wraps

LOCK = threading.Lock()
TOTAL = [0.0]
UNKNOWN: set[str] = set()

FREE = frozenset({
    "and", "argmax", "argmin", "bitcast_convert_type", "broadcast_in_dim", "clamp", "clz", "compare",
    "complex", "concatenate", "conj", "convert_element_type", "copy", "copy_p", "create_token",
    "dynamic_slice", "dynamic_update_slice", "eq", "ge", "gather", "gt", "imag", "iota", "is_finite",
    "le", "lt", "lu_pivots_to_permutation", "max", "min", "ne", "nextafter", "not", "or", "pad",
    "population_count", "random_bits", "random_seed", "random_unwrap", "random_wrap", "real",
    "reduce_and", "reduce_max", "reduce_min", "reduce_or", "reduce_precision", "reduce_xor", "reshape",
    "rev", "scatter", "select_and_gather_add", "select_n", "shift_left", "shift_right_arithmetic",
    "shift_right_logical", "sign", "slice", "sort", "split", "squeeze", "stack", "stop_gradient",
    "threefry2x32",
    "transpose", "xor", "zeros_like",
})
ELEMENT = {  # (real cost, complex cost) per output entry
    "add": (1, 2), "add_any": (1, 2), "sub": (1, 2), "neg": (1, 2), "mul": (1, 6), "div": (1, 11),
    "rem": (1, 11), "abs": (1, 4), "square": (1, 6), "integer_pow": (2, 12), "reduce_sum": (1, 2),
    "cumsum": (1, 2), "reduce_prod": (1, 6), "cumprod": (1, 6), "scatter_add": (1, 2), "scatter-add": (1, 2),
}
DECOMPOSITION = {  # cost for an m x n matrix with m >= n
    "cholesky": lambda m, n: n**3 / 3,
    "eig": lambda m, n: 25 * n**3,
    "eigh": lambda m, n: 9 * n**3,
    "geqrf": lambda m, n: 2 * m * n**2 - 2 * n**3 / 3,
    "householder_product": lambda m, n: 2 * m * n**2 - 2 * n**3 / 3,
    "lu": lambda m, n: 2 * m * n**2 / 2 - n**3 / 3,
    "qr": lambda m, n: 4 * m * n**2 - 4 * n**3 / 3,
    "schur": lambda m, n: 25 * n**3,
    "svd": lambda m, n: 6 * m * n**2 + 20 * n**3,
}


class FlopError(RuntimeError):
    """The count cannot be known."""


def is_complex(dtype) -> bool:
    return getattr(dtype, "kind", None) == "c"


def is_inexact(dtype) -> bool:
    return getattr(dtype, "kind", None) in ("f", "c")


def primitive_cost(eqn) -> float:
    name = eqn.primitive.name
    if name in FREE or not eqn.invars:  # entries that are created, not computed, cost nothing
        return 0.0
    first = eqn.invars[0].aval
    if name == "dot_general":
        (lc, _), _ = eqn.params["dimension_numbers"]
        out = eqn.outvars[0].aval
        return (8 if is_complex(out.dtype) else 2) * math.prod(out.shape) * math.prod(first.shape[i] for i in lc)
    if name == "ormqr":
        rhs = eqn.invars[2].aval
        length, count = rhs.shape[-2:] if eqn.params["left"] else rhs.shape[-2:][::-1]
        k = eqn.invars[1].aval.shape[-1]
        work = 4 * count * (k * length - k * (k - 1) / 2) * math.prod(rhs.shape[:-2])
        return 4 * work if is_complex(rhs.dtype) else work
    if name in DECOMPOSITION:
        *batch, a, b = first.shape
        cost = DECOMPOSITION[name](max(a, b), min(a, b)) * math.prod(batch)
        return 4 * cost if is_complex(first.dtype) else cost
    if name == "triangular_solve":
        cost = first.shape[-1] * math.prod(eqn.invars[1].aval.shape)
        return 4 * cost if is_complex(first.dtype) else cost
    if name == "fft":
        n = math.prod(first.shape)
        return 5 * n * math.log2(max(n, 2))
    if not is_inexact(first.dtype):
        return 0.0
    real, cplx = ELEMENT.get(name, (None, None))
    if real is None:  # any other elementwise function: exp, sqrt, sin, ...
        if not hasattr(eqn.outvars[0].aval, "shape"):
            UNKNOWN.add(name)
            return 0.0
        if name not in {"exp", "exp2", "expm1", "log", "log1p", "sqrt", "cbrt", "rsqrt", "sin", "cos",
                        "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "log2",
                        "atanh", "pow", "logistic", "erf", "erfc", "erf_inv", "lgamma", "digamma",
                        "round", "floor", "ceil"}:
            UNKNOWN.add(name)
        real, cplx = 1, 6
    size = math.prod(first.shape) if name.startswith("reduce") else math.prod(eqn.outvars[0].aval.shape)
    return float((cplx if is_complex(first.dtype) else real) * size)


def jaxprs_in(value) -> list:
    value = getattr(value, "jaxpr", value)
    if hasattr(value, "eqns"):
        return [value]
    if isinstance(value, (list, tuple)):
        return [j for v in value for j in jaxprs_in(v)]
    return []


def jaxpr_cost(jaxpr) -> float:
    total = 0.0
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "while":
            raise FlopError("lax.while_loop inside jax.jit: the iteration count is unknown to the "
                            "flop counter. Use lax.scan, or a Python loop around a jitted body.")
        if name == "custom_linear_solve":
            total += jaxpr_cost(jaxprs_in(eqn.params["jaxprs"].solve)[0])
            continue
        inner = [j for v in eqn.params.values() for j in jaxprs_in(v)]
        if name == "cond":
            total += max(jaxpr_cost(j) for j in inner)
        elif name == "scan":
            total += eqn.params["length"] * sum(jaxpr_cost(j) for j in inner)
        elif inner:
            total += sum(jaxpr_cost(j) for j in inner)
        else:
            total += primitive_cost(eqn)
    return total


class BudgetReached(BaseException):
    """The next compiled call would exceed the remaining budget."""


def install(budget=math.inf) -> None:
    """Replace `jax.jit` with a counting version. Call once, right after importing jax."""
    import jax

    real_jit = jax.jit

    def is_array(x) -> bool:
        return hasattr(x, "shape") and hasattr(x, "dtype")

    def signature(args, kwargs):
        leaves, tree = jax.tree_util.tree_flatten((args, kwargs))
        key = [tree]
        for x in leaves:
            if is_array(x):
                key.append((tuple(x.shape), str(x.dtype)))
            else:
                try:
                    hash(x)
                    key.append(x)
                except TypeError:
                    key.append(id(x))
        return tuple(key), leaves, tree

    def cost_of(compiled, leaves, tree) -> float:
        where = [i for i, x in enumerate(leaves) if is_array(x)]

        def traced(*arrays):
            merged = list(leaves)
            for i, x in zip(where, arrays):
                merged[i] = x
            args, kwargs = jax.tree_util.tree_unflatten(tree, merged)
            return compiled(*args, **kwargs)

        spec = [jax.ShapeDtypeStruct(tuple(leaves[i].shape), leaves[i].dtype) for i in where]
        return jaxpr_cost(jax.make_jaxpr(traced)(*spec).jaxpr)

    def add(cost: float) -> None:
        with LOCK:
            if TOTAL[0] + cost > budget:
                raise BudgetReached
            TOTAL[0] += cost

    class Compiled:
        def __init__(self, compiled, cost):
            self.compiled, self.cost = compiled, cost

        def __call__(self, *args, **kwargs):
            add(self.cost)
            return self.compiled(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.compiled, name)

    class Lowered:
        def __init__(self, lowered, cost):
            self.lowered, self.cost = lowered, cost

        def compile(self, *args, **kwargs):
            return Compiled(self.lowered.compile(*args, **kwargs), self.cost)

        def __getattr__(self, name):
            return getattr(self.lowered, name)

    def counting_jit(fun=None, *args, **kwargs):
        if fun is None:  # used as a decorator with options
            return lambda f: counting_jit(f, *args, **kwargs)
        compiled = real_jit(fun, *args, **kwargs)
        costs: dict = {}

        def cost_for(call_args, call_kwargs) -> float:
            key, leaves, tree = signature(call_args, call_kwargs)
            if key not in costs:
                costs[key] = cost_of(compiled, leaves, tree)
            return costs[key]

        @wraps(fun)
        def counted(*call_args, **call_kwargs):
            leaves = jax.tree_util.tree_leaves((call_args, call_kwargs))
            if any(isinstance(x, jax.core.Tracer) for x in leaves):  # inside an outer trace
                return compiled(*call_args, **call_kwargs)
            add(cost_for(call_args, call_kwargs))
            return compiled(*call_args, **call_kwargs)

        counted.lower = lambda *a, **k: Lowered(compiled.lower(*a, **k), cost_for(a, k))
        counted.eval_shape = compiled.eval_shape
        counted.clear_cache = compiled.clear_cache
        return counted

    jax.jit = counting_jit


def total() -> float:
    return TOTAL[0]
