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
