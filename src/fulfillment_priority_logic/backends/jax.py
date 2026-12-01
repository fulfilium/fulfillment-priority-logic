"""The jax backend. It also makes `Result` a pytree, so that a jitted function can return one, and every kind of
node a pytree whose leaves are its numbers.

The leaves of a formula are the numbers in its nodes, in the order of the fields: `And(a, Offset(b, 0.5), p=-1)`
has the leaves `0.5` (δ), `-1.0` (p) and the slack. The names, the flags and the kinds of node are the structure.
So `jax.tree.leaves(formula)` lists the numbers, and `jax.tree.map` gives the same formula with other numbers.
A node built by `jax.tree.map` is not checked; `evaluate` checks it.

The numbers may be jax arrays, so a function of them can go through `jax.jit`, `jax.vmap` and `jax.grad`:

    numbers, structure = jax.tree.flatten(formula)
    score = lambda numbers: evaluate(structure.unflatten(numbers), values).value
    jax.grad(score)([jnp.asarray(float(n)) for n in numbers])

Return `result.value` from such a function, not the `Result`, which holds the formula and so the traced numbers.

Importing this module registers the kinds of node, and `evaluate` on jax arrays imports it. Import it yourself
before you use `jax.tree` on a formula that has not been evaluated with jax yet.
"""

import functools
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from ..evaluate import Result
from ..nodes import Formula, new_kind_hooks
from ..ops import ArrayOps


def inputs(values: Sequence[Any]) -> list[jax.Array]:
    floating = [v.dtype for v in values if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.floating)]
    dtype = functools.reduce(jnp.result_type, floating) if floating else None
    out = [v if isinstance(v, jax.Array) else jnp.asarray(v, dtype=dtype) for v in values]
    return [a if jnp.issubdtype(a.dtype, jnp.floating) else a.astype(dtype or float) for a in out]


def ops(given: Mapping[str, Any]) -> ArrayOps:
    return ArrayOps(jnp, given, stack)


def stack(xs: Sequence[Any]) -> jax.Array:
    return jnp.stack(jnp.broadcast_arrays(*xs))


def to_numpy(x: Any) -> np.ndarray:
    return np.asarray(x)


def value_range(x: Any) -> tuple[float, float] | None:
    if not x.size:
        return None
    lo, hi = jnp.min(x), jnp.max(x)
    # Inside jit, vmap or grad the values are not known yet. That holds for an array made outside too: inside
    # jit every operation is traced, so the smallest value of a known array is itself not known.
    return None if isinstance(lo, Tracer) else (float(lo), float(hi))


def _flatten(r: Result[Any]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    nodes = tuple(r)
    return tuple(r[n] for n in nodes), (r.formula, r.backend, nodes)


def _unflatten(aux: tuple[Any, ...], children: tuple[Any, ...]) -> Result[Any]:
    formula, backend, nodes = aux
    return Result(formula, backend, dict(zip(nodes, children, strict=True)))


jax.tree_util.register_pytree_node(Result, _flatten, _unflatten)


def _numbers(value: object) -> bool:
    """Whether a field's value is part of the pytree: a formula, a number, or tuples of them."""
    if isinstance(value, tuple):
        return all(map(_numbers, value))
    return isinstance(value, Formula | int | float) and not isinstance(value, bool)


def _register(kind: type[Formula]) -> None:
    """Make `kind` a pytree. Its children are the fields that hold formulas or numbers, and the rest is structure."""

    def flatten(node: Formula) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        values = {f.name: getattr(node, f.name) for f in fields(node)}
        moving = tuple(n for n, v in values.items() if _numbers(v))
        return tuple(values[n] for n in moving), (moving, tuple((n, v) for n, v in values.items() if n not in moving))

    def unflatten(aux: tuple[Any, ...], children: tuple[Any, ...]) -> Formula:
        moving, fixed = aux
        node = object.__new__(kind)
        for name, value in (*zip(moving, children, strict=True), *fixed):
            object.__setattr__(node, name, value)
        return node

    jax.tree_util.register_pytree_node(kind, flatten, unflatten)


def _kinds(kind: type[Formula]) -> list[type[Formula]]:
    return [kind, *(k for sub in kind.__subclasses__() for k in _kinds(sub))]


for _kind in dict.fromkeys(_kinds(Formula)):
    _register(_kind)
new_kind_hooks.append(_register)
