"""Synchronization for tests that intentionally fail a compiled JAX operation."""
import jax


def finish_dispatch(fn, *args):
    try:
        return jax.block_until_ready(fn(*args))
    finally:
        # A failing device callback also owns a runtime effect token.
        jax.effects_barrier()
