# Panel Regression

Use `cp.PanelRegression` when the analysis target is a panel regression with fixed effects rather than a more specialized treatment-timing design.

## Constructor

```python
cp.PanelRegression(
    data,
    formula,
    unit_fe_variable,
    time_fe_variable=None,
    fe_method="dummies",
    model=None,
)
```

## Required Data

- `data`: long panel where each row is a unit-time observation.
- `unit_fe_variable`: unit identifier column.
- `time_fe_variable`: optional time identifier column.
- `formula`: with `fe_method="dummies"`, include `C(unit)` and optionally `C(time)` yourself; with `fe_method="demeaned"`, do not include those fixed-effect terms.

## Model Guidance

Unlike many other experiments, `PanelRegression` does not set a default model class, so pass either `cp.pymc_models.LinearRegression(...)` or a sklearn-compatible regressor. Use `fe_method="dummies"` for smaller panels where unit effects should be estimated, and `fe_method="demeaned"` for larger panels where dummy expansion is too expensive.

## Example

```python
import numpy as np
import pandas as pd
import causalpy as cp

units = [f"unit_{i}" for i in range(8)]
times = range(6)
rng = np.random.default_rng(42)
df = pd.DataFrame(
    [
        {
            "unit": unit,
            "time": time,
            "treatment": int(unit in units[:4] and time >= 3),
            "x1": rng.normal(),
            "y": rng.normal() + 0.5 * int(unit in units[:4] and time >= 3),
        }
        for unit in units
        for time in times
    ]
)

result = cp.PanelRegression(
    data=df,
    formula="y ~ C(unit) + C(time) + treatment + x1",
    unit_fe_variable="unit",
    time_fe_variable="time",
    fe_method="dummies",
    model=cp.pymc_models.LinearRegression(sample_kwargs={"target_accept": 0.95}),
).fit()

result.summary()
result.plot()
```

## Interpretation Checks

- Treat coefficients as adjusted regression estimates unless the treatment assignment story supports causal interpretation.
- For staggered adoption and event-time effects, prefer `StaggeredDifferenceInDifferences`.
- Two-way `fe_method="demeaned"` returns the within residual that alternating unit and time demeaning converges to, not a single pass. A balanced panel reaches it in one sweep. An unbalanced panel, including attrition and short entry/exit spells, gets the residual orthogonal to the unit and time indicators, matching `fe_method="dummies"`.
