# Fulfillment Priority Logic

Fulfillment Priority Logic (FPL) is a logic of objectives, described in the paper
[*Closing the Intent-to-Behavior Gap via Fulfillment Priority Logic*](https://arxiv.org/abs/2503.05818).
It is similar to boolean logic, but on continuous values between 0 and 1. It allows us to form continuous
specifications that, when evaluated, always lead to a value between 0 and 1. We compose requirements with
and, or and not.

We write these objectives as *fulfillments*. 0 means the objective is not met, 1 means it is fully met, and
0.7 means it is about 70% met. A behavior we would call about 70% of what we wanted should score about 0.7.
At p = −∞, and is the minimum and or is the maximum, so when every input is 0 or 1 they are boolean and and
boolean or. Not is 1 minus its input.

And is a power mean, and p moves it from that minimum toward an average. At p = 0 the mean is geometric,
and at p = 1 it is the average. A requirement composed with itself is unchanged, at any p: asking for
efficiency twice does not make efficiency harder. Or is 1 minus the and of the negated requirements, by De
Morgan's law, so it is high when any requirement is high.

Imagine you have power efficiency and speed. If you want both, and efficiency is 0.3 while speed is 0.9,
the and follows efficiency. Both have to hold, and efficiency is the one that falls short. At p = −∞ the
score is 0.3. At p = 0 it is about 0.52. An equal-weight average is 0.6, and a sum with equal weights
reports that same 0.6: speed makes up for the wasted power, and the machine scores better than its
efficiency allows. A lower p keeps the failure in the score. If either objective is enough, write or. At
p = −∞ the or is 0.9, the speed alone. At p = 0 it is about 0.74, and the met objective still carries the
score.

An offset sets priority inside a composition. With δ > 0 it raises that requirement's floor to δ, so the
other requirements are improved first, and a complete miss on the waiting one no longer forces a strict and
to 0. `[efficiency]₀.₃` reads an efficiency of 0 as 0.3. A power adjusts one requirement rather than the
composition. `efficiency ** 2` takes 0.8 to 0.64 and leaves 0 and 1 where they are, so a miss still forces
a strict and to 0.

This package evaluates these specifications on numpy, and on PyTorch, JAX and Warp. `evaluate` returns the
value of the specification and of every part of it. The paper uses the logic to train controllers. An operator
that is not built in is a class, written the same way as `And` and `Piecewise`.

## Example

The room should be warm, and the heater should be cheap and quiet. Warmth has to hold. Cost and quiet are
allowed to lag behind it.

```python
from fulfillment_priority_logic import And, Offset, Piecewise, Var, evaluate

warm = Piecewise(Var("temperature"), ((14, 0), (18, 0.1), (21, 1)), name="warm")
cheap = Piecewise(Var("kwh"), ((10, 0), (6, 0.1), (2, 1)), name="cheap")
spec = And(warm, Offset(cheap & Var("quiet"), 0.3), p=-2)

print(spec)
print(evaluate(spec, {"temperature": 19.5, "kwh": 5.0, "quiet": 0.8}))
```

```text
warm ∧₋₂ [cheap ∧₀ quiet]₀.₃
· ∧₋₂ ·                                         0.596
├─ warm: piecewise(·; 14→0, 18→0.1, 21→1)       0.550
│  └─ temperature                               19.500
└─ [·]₀.₃                                       0.657
   └─ · ∧₀ ·                                    0.510
      ├─ cheap: piecewise(·; 2→1, 6→0.1, 10→0)  0.325
      │  └─ kwh                                 5.000
      └─ quiet                                  0.800
```

`warm` and `cheap` read measurements as fulfillments. 14 °C is not warm and 21 °C is; 10 kWh is
unacceptable and 2 kWh is cheap; 18 °C and 6 kWh are barely acceptable, at 0.1. At 19.5 °C, warmth is 0.55.
At 5 kWh, cost is 0.325. Quiet is already a fulfillment, 0.8.

Cost and quiet are an and at p = 0, the geometric mean, 0.510. The offset of 0.3 raises the floor of that
pair to 0.3, so the pair reads 0.657 and does not force the score to 0 while the room is warm. The outer
and uses p = −2, so it stays nearer the worse requirement, warmth at 0.550. The score is 0.596.

`evaluate` returns every node. `result["cheap"]` is one part, `result.to_dict()` is all of them, and
`result.line()` is the formula on one line. An input may be a number or an array of cases, and an array is
scored in one call.

## Writing an objective

A measurement is not an objective until you say what 0 and 1 mean for it. Three landmarks are enough for a
quantity. Map the worst value it can actually take to 0, barely acceptable to 0.1, and good to 1. The worst
landmark should be the real worst, not a nearer number chosen so the middle looks better.

For the heater, 10 kWh is as bad as it gets, 6 kWh is the most you would accept, and 2 kWh is cheap.
`1 - kwh / 10` calls 5 kWh half met. Between these landmarks, 5 kWh is 0.325:

```python
cheap = Piecewise(Var("kwh"), ((10, 0), (6, 0.1), (2, 1)))
print(round(float(evaluate(cheap, {"kwh": 5.0}).value), 3))  # 0.325
```

If 0 and 1 are right and a value in the middle feels too generous or too harsh, raise that one fulfillment
to a power. `quiet ** 2` reads 0.8 as 0.64. `quiet ** 0.5` reads it as about 0.89. The ends stay 0 and 1.

The thermostat is this composition. Warmth is and-ed with the rest at p = −2, so the less met side leads,
and cost and quiet sit under an offset so they can lag. p = 0 or p = −1 balances parts against each other.
p = 1 averages them, for instance a group of costs. Or is the connective when any one part is enough. A
negative δ lowers a ceiling instead of a floor: the requirement can never rise above 1 − |δ|. Ordered
stages are a ladder. `Ladder(reach, grasp, lift, levels=(0.2, 0.5, 1))` reads 0 when nothing is done and 1
when every stage is, and a later stage counts only as far as the earlier stages are met.

The score of an and also bounds the parts. `min_fulfillment(0.9, n=3, p=-1)` is 0.75: if a harmonic and of
three requirements scores 0.9, none of them is below 0.75. The same 0.9 as an average still allows one of
them to be 0.7.

Slack keeps the arithmetic safe. A mean adds a small ε and then subtracts it, so a 0 does not make the
gradient infinite. The default is 1e-7, and the formula does not print it. A large ε scores an unmet
requirement above 0.

Once the formula is written, compare it with cases you can already rank. One where everything is met, one
where the requirement that has to hold is met, one where only the waiting requirements are met, and one
where nothing is met:

```python
cases = {
    "does everything": {"temperature": 21, "kwh": 2, "quiet": 1.0},
    "warm but costly": {"temperature": 21, "kwh": 9, "quiet": 0.9},
    "cheap but cold": {"temperature": 15, "kwh": 2, "quiet": 1.0},
    "does nothing": {"temperature": 12, "kwh": 10, "quiet": 0.0},
}
for name, values in cases.items():
    print(f"{name:16} {float(evaluate(spec, values).value):.3f}")
```

```text
does everything  1.000
warm but costly  0.531
cheap but cold   0.035
does nothing     0.000
```

Everything met scores 1. Warm but costly scores 0.531: warmth holds, and the offset keeps the bad cost from
collapsing the score. Cheap but cold scores 0.035, because the met part was the one allowed to wait, and a
low p does not let that part carry the objective. If a score is not what you would say about the case, the
tree shows which part of the formula produced it.

## Operators

| Construct | Written | Printed | What it does |
| --- | --- | --- | --- |
| fulfillment | `Var("quiet")` | `quiet` | An input that is already a number in [0, 1]. |
| and | `And(a, b, p=-1)`. `a & b` is `And(a, b)`, at p = 0 | `a ∧₋₁ b` | The power mean. p = −∞ is the worst part, p = −1 the harmonic mean, p = 0 the geometric mean, p = 1 the average. The paper uses p ≤ 0 for an "and"; any p is accepted. |
| or | `Or(a, b, p=-1)`. `a \| b` is `Or(a, b)`, at p = 0 | `a ∨₋₁ b` | High when any part is high: `1 − And` of the negated parts, at the same p. |
| not | `~a` | `¬a` | `1 − a`. |
| priority | `Offset(a, 0.3)` | `[a]₀.₃` | δ > 0 raises the floor of `a` to δ, so the other terms are improved first. δ < 0 lowers the ceiling to 1 − \|δ\|. δ is in [−1, 1]. |
| importance | `a ** 2` | `a²` | Moves the numbers between 0 and 1. w > 1 is more demanding (`0.8 ** 2` is 0.64), and w < 1 is more lenient. 0 and 1 stay. |
| calibration | `Piecewise(Var("kwh"), ((10, 0), (6, 0.1), (2, 1)))` | `piecewise(kwh; 2→1, 6→0.1, 10→0)` | Straight lines between landmarks `(measurement, fulfillment)`, flat outside the outer ones. |
| stages | `Ladder(reach, grasp, levels=(0.4, 1))` | `ladder₋₁(reach, grasp; 0.4, 1)` | 0 when nothing is done and 1 when every stage is. The value lies between two levels when the next stage is partway, and a later stage adds nothing while an earlier one is unmet. |
| slack | `And(a, b, p=-1, slack=1e-3)` | `a ∧₋₁,ε=0.001 b` | ε is added before the mean and subtracted after, so a 0 does not make the gradient infinite. The default is 1e-7, and it is not printed. |

Every node is a class, and every class takes a name: `Offset(a, 0.3, name="later")`. The operators `&`, `|`,
`~` and `**` are short forms of `And`, `Or`, `Not` and `Power` with their defaults; name what they build
with `(a & b).named("both")`. A named part prints as its name in the formula, and the tree shows what is
inside it. Names are Python identifiers, optionally joined by dots.

`a & b` and `a | b` are binary, as in the paper's grammar, so `a & b & c` means `(a & b) & c`. The power mean
is not associative, so that differs from `And(a, b, c)`. Write `And(a, b, c, p=...)` for an "and" of several
parts.

Formulas are frozen dataclasses, so they compare and hash by structure and work with `match`. The functions
`nodes`, `leaves`, `fold`, `transform`, `replace` and `rename` walk and rewrite them. `Pull` and `Surrogate`
keep a value and change a gradient; they are described with the other training devices in the notes below.

## Adding a node

The operators above are classes, and a class you write is an operator too. Subclass
`Formula` as a frozen dataclass. The fields that hold a formula, or a tuple of formulas, are its children. A
formula kept in any other shape is refused. `notation` receives the text of the children and returns how the
node prints.

Give the node one of two methods. `expand` returns a formula built from other nodes. The node prints as
itself, and its value and its gradient are the formula it returns. `compute` does the arithmetic. It receives
the values of the children and `ops`, the operators of the backend: `p_mean`, `dual_p_mean`, `offset` and
`piecewise` from `math.py`, `ops.stop_gradient`, and `ops.xp`, the array namespace (numpy, torch or
jax.numpy). A node written that way runs on numpy, PyTorch and JAX, and PyTorch and JAX differentiate it. The
package's own nodes are written the same way. What runs on Warp is described with the backends below.

A node is plain data. Building one checks nothing. A parameter with a rule states it in `check`, and
`evaluate` runs that `check` on every node, and checks the fields and the names, once.

A field listed in `measurements` is a raw quantity rather than a fulfillment, so `evaluate` does not hold it
to [0, 1]. `rpm` below is one.

```python
from dataclasses import dataclass

from fulfillment_priority_logic import And, Formula, Var, evaluate
from fulfillment_priority_logic.nodes import subscript


@dataclass(frozen=True)
class Forall(Formula):
    """Every part holds: a strict "and"."""

    parts: tuple[Formula, ...]
    p: float = -4.0

    def expand(self):
        return And(*self.parts, p=self.p)

    def notation(self, *parts):
        return f"∀{subscript(self.p)}({', '.join(parts)})"


@dataclass(frozen=True)
class Polynomial(Formula):
    """c₀ + c₁·x + c₂·x² + …, clipped to [0, 1]."""

    x: Formula
    coeffs: tuple[float, ...]
    measurements = ("x",)  # x is a measurement, not a fulfillment

    def compute(self, ops, x):
        return ops.xp.clip(sum(c * x**k for k, c in enumerate(self.coeffs)), 0.0, 1.0)

    def notation(self, x):
        return f"poly({x}; {', '.join(f'{c:g}' for c in self.coeffs)})"


fan = Polynomial(Var("rpm"), (1.0, -0.1, -0.02))  # rpm in thousands: quiet when slow
comfort = Forall((Var("warm"), Var("dry"), fan))
print(comfort)
print(evaluate(comfort, {"warm": 0.9, "dry": 0.8, "rpm": 3.0}))
```

```text
∀₋₄(warm, dry, poly(rpm; 1, -0.1, -0.02))
∀₋₄(·, ·, ·)                0.642
├─ warm                     0.900
├─ dry                      0.800
└─ poly(·; 1, -0.1, -0.02)  0.520
   └─ rpm                   3.000
```

## Installation

The package is not on PyPI yet. Install it from GitHub:

```sh
pip install "fulfillment-priority-logic @ git+https://github.com/fulfilium/fulfillment-priority-logic"
pip install "fulfillment-priority-logic[torch] @ git+https://github.com/fulfilium/fulfillment-priority-logic"
```

The package needs Python 3.12 or later, and numpy. The extras `torch`, `jax` and `warp` install the other
backends.

To work on the package itself, run `nix develop` if you use Nix, or install [uv](https://docs.astral.sh/uv/)
otherwise. Then `uv sync` sets up the environment (add `--extra torch`, `--extra jax`, `--extra warp` or
`--all-extras` for the other backends), and `uv run pytest` runs the tests. `AGENTS.md` lists the checks and the
rules for changes.

## Backends

The backend is chosen from the type of the input arrays, or by name with `evaluate(..., backend="torch")`.

| Backend | Gradients | Notes |
| --- | --- | --- |
| numpy | no | The reference. |
| torch | yes, with autograd | |
| jax | yes, and works under `jax.jit` | |
| warp | no, values only | Runs as Warp kernels on the device of the input arrays (tested on the CPU). It runs the package's nodes, derived nodes, and nodes that compute only with the methods of `ops`; a node that does its own arithmetic runs on numpy, torch and jax. A batch can only be broadcast against single values. |

With torch or jax the score is an ordinary tensor, so you can optimize it directly:

```python
import torch

kwh = torch.tensor(5.0, requires_grad=True)
score = evaluate(spec, {"temperature": 19.5, "kwh": kwh, "quiet": 0.8}).value
score.backward()
print(bool(kwh.grad < 0))  # True: using less energy raises the score
```

The numerics are in `math.py`, which you can use on arrays without the language. It has `p_mean(x, p, axis=...)`
for "and", `dual_p_mean` for "or", `offset`, `piecewise` and `min_fulfillment(score, n, p)`. The last one gives
the lowest value any one of `n` requirements can have when their "and" reaches a given score (Theorem IV.1 of the
paper). They work on numpy arrays, torch tensors and jax arrays alike. For Warp, the same operators exist as
`@wp.func` functions in `warp_funcs.py`, to call inside your own kernels.

## Notes on the implementation

The power mean is computed as `M_p(x + ε) − ε`, the form the thesis behind this work proves stays within the
range of its inputs. It is also stabilized for large |p|, exact at p = 0 and p = ±∞, and accurate as p approaches
0. The docstring of `p_mean` in `math.py` explains how.

The priority offset is `a·(1 − |δ|) + max(δ, 0)`. The paper writes it as `(a + max(δ, 0)) / (1 + δ)`. The two
give different values for every δ ≠ 0: for δ > 0 the paper's floor is δ/(1 + δ) and this one's is δ. They are the
same family, though: δ = δ_paper / (1 + δ_paper) here gives exactly the paper's values. For δ < 0 the paper's form
goes above 1, while this one stays in [0, 1] for every δ in [−1, 1].

The offset's gradient is 1 − |δ|. `Offset(a, δ, pass_gradient=True)`, printed `[a]_δ↑`, keeps the value but passes a
gradient of 1, so the offset moves the value without weakening its pull. It is a training device and not part of
what the formula means.

The power's gradient is its true slope `w·a^(w−1)`, kept finite at 0 for w < 1 by the same slack ε as the mean.
`Power(a, w, pass_gradient=True)`, printed `a^w↑`, keeps the value but passes a gradient of 1, so the power
changes what a value means without changing its pull.

`Pull(a, k)`, printed `pull(a; k)`, keeps the value of `a` and multiplies its gradient by k.
`Surrogate(goal, climb)`, printed `surrogate(goal; climb)`, reports `goal` and passes the gradient of `climb`,
so a score can stay 0 on an unmet case while an optimizer climbs a formula that gives that case a floor. Both
are training devices, like `pass_gradient=True`. They are not part of what the formula means.

## Citation

The paper applies FPL to reinforcement learning. Its code is at
[bmabsout/FPL-IROS25](https://github.com/bmabsout/FPL-IROS25).

```bibtex
@misc{elmabsout2025fpl,
  title         = {Closing the Intent-to-Behavior Gap via Fulfillment Priority Logic},
  author        = {El Mabsout, Bassel and Abdelgawad, Abdelrahman and Mancuso, Renato},
  year          = {2025},
  eprint        = {2503.05818},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2503.05818}
}
```

## License

Apache-2.0.
