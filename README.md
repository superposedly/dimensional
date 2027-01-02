# dimensional

Dimensional analysis in pure Python. Check equations, derive scaling laws and compare experiments using exact fractional powers of the seven SI base dimensions.

## Quick start

Clone the repository and run Python from its root. Only the standard library is required.

```sh
git clone https://github.com/superposedly/dimensional.git
cd dimensional
python3
```

Check the units of a constant-acceleration equation.

```python
from dimensional import Dimension, check_equation

L, T = Dimension(L=1), Dimension(T=1)
motion = dict(x=L, v=L/T, t=T, a=L/T**2)

print(check_equation("x = v*t + 0.5*a*t**2", motion).valid)  # True
print(check_equation("x = v*t + a*t", motion).errors[0])
# v*t [L] and a*t [L T^-1] have different dimensions
```

The second equation is missing a factor of time. Dimensional analysis can catch that error, but it cannot determine the coefficient 0.5.

## Functions

| Task | Function |
| --- | --- |
| Check that terms have compatible dimensions | [`check_equation`](dimensional/equations.py) |
| Build a dimension matrix or find independent π groups | [`dimensional_matrix`, `buckingham_pi`](#dimensionless-groups) |
| Identify Reynolds, Froude and Prandtl numbers | [`recognize_group`](#dimensionless-groups) |
| Derive power-law exponents | [`scaling_law`](#scaling-laws) |
| Rewrite equations or systems in dimensionless form | [`nondimensionalize`](#nondimensionalization) |
| Check whether a model reproduces full-scale conditions | [`scale_check`](#model-similarity) |
| Compare rescaled experimental curves | [`data_collapse`](#data-collapse) |
| Select axes and validate on fresh experiments | [`auto_collapse`](#automatic-axis-selection) |

## Examples

### Dimensionless groups

Find the independent products for a ship moving through water.[^buckingham]

```python
from dimensional import Dimension, buckingham_pi, recognize_group

L, T = Dimension(L=1), Dimension(T=1)
ship = dict(V=L/T, L=L, nu=L**2/T, g=L/T**2)

for group in buckingham_pi(ship):
    match = recognize_group(group, ship)
    if match:
        print(match.name, match.power)
# Reynolds 1
# Froude 2
```

The integer powers give $Re = VL/\nu$ and $Fr^2 = V^2/(Lg)$. Use `sparse=True` in `buckingham_pi` to minimize the number of nonzero exponents.[^sparse] For custom names, pass `roles={"flow": "speed"}` to `recognize_group`.

### Scaling laws

How does a pendulum’s period depend on length and gravity?

```python
from dimensional import Dimension, scaling_law

L, T = Dimension(L=1), Dimension(T=1)
print(scaling_law(T, {"L": L, "g": L/T**2}))
# {'L': Fraction(1, 2), 'g': Fraction(-1, 2)}
```

At a fixed release angle, $T = C\sqrt{L/g}$. Quadrupling the length doubles the period. The solver raises `ValueError` if there is no unique set of exponents.

### Nondimensionalization

Use mass and stiffness to set the time scale of a damped oscillator. `D(x,t,2)` denotes the second derivative of displacement with respect to time.

```python
from dimensional import Dimension, nondimensionalize

M, L, T = Dimension(M=1), Dimension(L=1), Dimension(T=1)
spring = dict(x=L, t=T, m=M, c=M/T, k=M/T**2)
osc = nondimensionalize("m*D(x,t,2) + c*D(x,t) + k*x = 0", spring, using=["m", "k"])
print(osc.equation)  # D(x_nd, t_nd, 2) + Pi1 * D(x_nd, t_nd) + x_nd = 0
print(osc.groups)  # {'Pi1': 'c/(m**(1/2)*k**(1/2))'}
```

Pass a list of equations to share scales across a system. Inspect `free_scales` for quantities that still need a reference value.

### Model similarity

A 1:100 ship model in the same water and gravity needs 100 times the ship’s speed to match Reynolds and one tenth to match Froude.[^white] Check which targets are reachable with a speed limit equal to the ship’s speed.

```python
from dimensional import scale_check

groups = {
    "Re": {"V": 1, "L": 1, "nu": -1},
    "Fr": {"V": 1, "L": -0.5, "g": -0.5},
}
fixed = {"L": 0.01, "nu": 1, "g": 1}
fit = scale_check(groups, fixed, adjust={"V": (0.01, 1)})
print(fit.individual)  # {'Re': False, 'Fr': True}
print(fit.matched)     # False
```

### Data collapse

Compare two runs using $tV/L$ and $d/L$ as the axes.

```python
from dimensional import Dimension, data_collapse

L, T = Dimension(L=1), Dimension(T=1)
runs = [
    [dict(t=t, d=2*t, speed=2, length=4) for t in (0, 1, 2)],
    [dict(t=t, d=3*t, speed=3, length=3) for t in (0, 0.5, 1)],
]
result = data_collapse(runs, dict(t=T, d=L, speed=L/T, length=L),
                       x="t", y="d", scales=["speed", "length"])
print(result.rmse)  # 0.0
```

Choose positive reference quantities that uniquely determine both scales. Each run needs at least two points with distinct scaled x values. The score measures pairwise error over the shared interval using linear interpolation. Zero means the curves agree at every comparison point.

### Automatic axis selection

Give `auto_collapse` an ordered pool of positive reference measurements. Here two lengths compete to scale time and displacement. The final experiment is reserved for validation.

```python
from dimensional import Dimension, auto_collapse

L, T = Dimension(L=1), Dimension(T=1)
dims = dict(t=T, d=L, V=L/T, L=L, R=L)
runs = [
    [dict(t=z*size/v, d=size*(1+2*z), V=v, L=size, R=r)
     for z in (0, 0.25, 0.5, 0.75, 1)]
    for size, v, r in [(1, 2, 4), (2, 1, 1), (4, 1, 2), (8, 2, 1), (4, 4, 8)]
]
fit = auto_collapse(runs[:-1], dims, x="t", y="d", scales=["V", "L", "R"],
                    validation=runs[-1:], max_power=1, seed=7)
assert fit.x_group == {"t": 1, "V": 1, "L": -1}
assert fit.y_group == {"d": 1, "L": -1}
print(round(fit.validation.error, 6), fit.warnings)  # 0.0 ()
```

Use at least two training experiments and one independent validation experiment. Keep whole experiments together and exclude references derived from the response. The search tests bounded combinations of Buckingham groups, so reference order and search bounds can affect the result.

- `fit.training` ranks axes by leave-one-experiment-out prediction. `fit.validation` uses the selected training curves alone, without extrapolation. Both divide each run's RMSE by the mean training response range and weight runs equally.
- `score` adds mean lost coverage to `error`. Inspect `fit.validation.runs` for prediction counts, coverage and normalized errors. Each run needs two predictions and at least 50% coverage by default. Insufficient validation support gives an infinite score.
- `fit.stability` measures how often the axes win on training subsets. Check `fit.weak` and `fit.warnings` for ties, limited evidence, competitive shuffled responses or poor predictions. These checks are heuristic, particularly for serially correlated samples.

## Tests

```sh
python3 -m unittest discover
python3 -m tests.test_auto_collapse
python3 -m tests.test_law_ranking
```

The second command benchmarks exact axis recovery on 12 seeded noisy datasets, each with six training and two validation experiments on unequal grids.

The third command benchmarks the internal power-law ranking on 12 seeded trials each for pendulum period, quadratic drag and kinetic energy. Each trial ranks candidates by leave-one-experiment-out log RMSE across six experiments. It then measures the top two models on three new experiments. The synthetic data include both experiment-level and measurement noise, and the search includes the generating law.

## Roadmap

- Physical law discovery (candidate ranking is internal, public API pending)
- Dominant balance analysis
- LaTeX export

[^white]: Frank M. White, [*Fluid Mechanics*](https://books.google.com/books?vid=ISBN9780072938449), 6th ed. (McGraw-Hill, 2008), ch. 5, “Dimensional Analysis and Similarity.”
[^buckingham]: Edgar Buckingham, [“On Physically Similar Systems; Illustrations of the Use of Dimensional Equations”](https://doi.org/10.1103/PhysRev.4.345), *Physical Review* **4** (1914), 345–376.
[^sparse]: Thomas F. Coleman and Alex Pothen, [“The Null Space Problem I. Complexity”](https://doi.org/10.1137/0607059), *SIAM Journal on Algebraic and Discrete Methods* **7** (1986), 527–537.
