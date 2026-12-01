"""A formula written as a function, and a formula as a jax pytree of its numbers."""

import numpy as np
import pytest
from conftest import BACKENDS

from fulfillment_priority_logic import And, Not, Offset, Or, Piecewise, Var, evaluate, formula


def test_a_decorated_function_is_the_tree_it_returns_named_after_it():
    @formula
    def comfortable(warm, quiet):
        return And(warm, Offset(quiet, 0.5), p=-1)

    @formula
    def pleasant(bright, *, calm):
        return comfortable | (bright & ~calm)

    by_hand = And(Var("warm"), Offset(Var("quiet"), 0.5), p=-1, name="comfortable")
    assert comfortable == by_hand
    assert pleasant == Or(by_hand, And(Var("bright"), Not(Var("calm"))), name="pleasant")
    assert formula(lambda warm: warm) == Var("warm"), "a single input keeps its own name"
    assert formula(lambda a, b: And(a, b, name="both")).name == "both", "a name given inside is kept"
    for bad, why in [
        (lambda a, b=0.5: a & b, "a default"),
        (lambda *parts: And(*parts), "*args"),
        (lambda a: 0.5, "a number"),
    ]:
        with pytest.raises(TypeError):
            formula(bad)
        assert why


def test_the_leaves_of_a_formula_are_its_numbers_and_mapping_them_gives_the_formula_with_those_numbers():
    if "jax" not in BACKENDS:
        pytest.skip("jax is not installed")
    import jax

    import fulfillment_priority_logic.backends.jax  # noqa: F401  (registers the kinds of node)

    a, b, x = Var("a"), Var("b"), Var("x")
    f = And(a, Offset(b, 0.5, pass_gradient=True), Piecewise(x, ((0.0, 0.0), (2.0, 1.0))), p=-1.0, slack=1e-3, name="f")
    assert jax.tree.leaves(f) == [0.5, 0.0, 0.0, 2.0, 1.0, -1.0, 1e-3], (
        "in the order of the fields: the operands, then p and the slack"
    )
    assert jax.tree.map(lambda v: v, f) == f, "the names and the flags are structure, and come back unchanged"
    doubled = And(
        a, Offset(b, 1.0, pass_gradient=True), Piecewise(x, ((0.0, 0.0), (4.0, 2.0))), p=-2.0, slack=2e-3, name="f"
    )
    mapped = jax.tree.map(lambda v: 2 * v, f)
    assert mapped == doubled
    values = {"a": 0.9, "b": 0.3, "x": 1.0}
    softer = jax.tree.map(lambda v: v, f.__class__(*f.operands, p=-4.0, slack=1e-3))
    np.testing.assert_allclose(
        evaluate(softer, values).value, evaluate(And(*f.operands, p=-4.0, slack=1e-3), values).value
    )


def test_a_number_given_as_a_jax_array_computes_what_the_plain_number_does_and_can_be_differentiated():
    if "jax" not in BACKENDS:
        pytest.skip("jax is not installed")
    import jax
    import jax.numpy as jnp

    import fulfillment_priority_logic.backends.jax  # noqa: F401
    from fulfillment_priority_logic import Ladder, Power, math

    rng = np.random.default_rng(0)
    x = rng.random((5, 4))
    x[0, 1], x[1] = 0.0, 0.0  # a slice with one zero, and a slice of zeros
    powers = [-np.inf, -30.0, -1.0, -1e-3, 0.0, 1e-3, 0.5, 1.0, 30.0, np.inf]
    for slack in (1e-7, 0.0):
        of_x = lambda p, slack=slack: lambda v: math.p_mean(v, p, slack, axis=1).sum()  # noqa: E731
        many = jax.vmap(lambda p, slack=slack: math.p_mean(jnp.asarray(x), p, slack, axis=1))(jnp.asarray(powers))
        for p, traced in zip(powers, many, strict=True):
            plain = math.p_mean(jnp.asarray(x), p, slack, axis=1)
            np.testing.assert_allclose(traced, plain, rtol=1e-12, atol=1e-15, err_msg=f"value, p={p}, ε={slack}")
            if p != 0.0 or slack > 0:  # with ε = 0 and p = 0 an input of 0 gets the gradient 0 (see `math.p_mean`)
                g, g_plain = jax.grad(of_x(jnp.asarray(p)))(jnp.asarray(x)), jax.grad(of_x(p))(jnp.asarray(x))
                np.testing.assert_allclose(
                    g, g_plain, rtol=1e-9, atol=1e-12, err_msg=f"gradient in x, p={p}, ε={slack}"
                )
    y = jnp.asarray(x[2:])
    for p in (-30.0, -1.0, -1e-3, 0.5, 4.0):
        slope = jax.grad(lambda q: math.p_mean(y, q, axis=1).sum())(jnp.asarray(p))
        h = 1e-6 * max(1.0, abs(p))
        central = (math.p_mean(y, p + h, axis=1).sum() - math.p_mean(y, p - h, axis=1).sum()) / (2 * h)
        np.testing.assert_allclose(slope, central, rtol=1e-5, err_msg=f"gradient in p at p={p}")

    a, b, c = Var("a"), Var("b"), Var("c")
    f = And(
        Or(a, Offset(b, 0.5), p=2.0),
        Power(Offset(c, -0.2), 1.5),
        Piecewise(Var("m"), ((0.0, 0.1), (2.0, 0.9))),
        Ladder(a, b, c, levels=(0.2, 0.6, 1.0)),
        p=-2.0,
    )
    values = {"a": jnp.asarray(0.9), "b": jnp.asarray(0.3), "c": jnp.asarray(0.6), "m": jnp.asarray(1.2)}
    numbers, structure = jax.tree.flatten(f)
    score = lambda ns: evaluate(structure.unflatten(ns), values).value  # noqa: E731
    np.testing.assert_allclose(jax.jit(score)(numbers), evaluate(f, values).value, rtol=1e-12)
    slopes = jax.grad(score)([jnp.asarray(float(v)) for v in numbers])
    for i, v in enumerate(numbers):
        if v in (1e-7, 1.0):  # a slack, where a step of h below is negative, and the ladder's last level, which is 1
            continue
        h = 1e-6
        up, down = ([*numbers[:i], v + s * h, *numbers[i + 1 :]] for s in (1, -1))
        central = (
            evaluate(structure.unflatten(up), values, check=False).value
            - evaluate(structure.unflatten(down), values, check=False).value
        ) / (2 * h)
        np.testing.assert_allclose(slopes[i], central, rtol=1e-4, atol=1e-9, err_msg=f"gradient in number {i} ({v})")
