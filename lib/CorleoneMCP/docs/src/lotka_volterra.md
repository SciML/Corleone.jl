# Example: Lotka–Volterra with an AI assistant

This example follows one session with an AI assistant that has the Corleone server
connected. An ecologist studies a lake with a prey fish and a predator fish, and asks four
questions:

1. What does the model predict?
2. Which parameters fit last season's survey?
3. When should the next survey count, if counting is expensive?
4. How should fishing be scheduled to bring the lake back to balance?

You only type the quoted requests. The assistant writes the model and the tool calls itself.
The calls are shown here so you can see, and check, what it does. Every number below comes
from running these exact calls; the package tests run them too.

## The model

Lotka–Volterra equations describe the populations of prey ``x`` and predators ``y``, in
units of a reference population:

```math
\begin{aligned}
\dot x &= a x - b x y, \\
\dot y &= -c y + d x y.
\end{aligned}
```

The prey grow at rate ``a`` and are eaten at rate ``b x y``. Predators die at rate ``c`` and
grow by eating prey at rate ``d x y``.

## 1. Simulate the model

> **You:** I model prey and predator fish with Lotka–Volterra equations. At the start of the
> season there are 0.5 prey and 0.7 predators. My rough guesses are a prey growth rate of
> 0.7, a predation rate of 0.8, a predator death rate of 1.2 and a conversion rate of 0.9 per
> year. What happens over 12 years?

The assistant writes the model as JSON. State names map to initial values, and each equation
gives a state's time derivative. It first checks the model with `validate_model`:

```json
{
  "name": "validate_model",
  "arguments": {
    "model": {
      "states": {"prey": 0.5, "predators": 0.7},
      "parameters": {"a": 0.7, "b": 0.8, "c": 1.2, "d": 0.9},
      "equations": {
        "prey": "a*prey - b*prey*predators",
        "predators": "-c*predators + d*prey*predators"
      },
      "tspan": [0, 12]
    }
  }
}
```

The model is valid. At the start the prey grow slowly (`0.07` per year) and the predators
decline (`-0.525` per year). The assistant then simulates it, reporting once a year:

```json
{
  "name": "simulate",
  "arguments": {
    "model": {
      "states": {"prey": 0.5, "predators": 0.7},
      "parameters": {"a": 0.7, "b": 0.8, "c": 1.2, "d": 0.9},
      "equations": {
        "prey": "a*prey - b*prey*predators",
        "predators": "-c*predators + d*prey*predators"
      },
      "tspan": [0, 12]
    },
    "n_points": 13,
    "outputs": {"total": "prey + predators"}
  }
}
```

| Year | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Prey | 0.50 | 0.68 | 1.09 | 1.83 | 2.73 | 2.11 | 0.76 | 0.49 | 0.57 | 0.87 | 1.46 | 2.37 | 2.72 |
| Predators | 0.70 | 0.35 | 0.23 | 0.25 | 0.60 | 1.94 | 1.92 | 0.98 | 0.47 | 0.27 | 0.22 | 0.37 | 1.25 |

> **Assistant:** The populations cycle. Prey peak first, around year 4, and predators follow
> a year later. Then the prey collapse and the cycle repeats, roughly every 8 years.

## 2. Fit the parameters to a survey

> **You:** Last season we counted both species once a year. Counts have a standard deviation
> of about 0.05.
>
> Prey: 0.45, 0.79, 1.26, 1.9, 1.27, 0.6, 0.44, 0.65, 1.08, 1.71, 1.82, 0.81, 0.53
>
> Predators: 0.8, 0.49, 0.48, 0.9, 1.8, 1.55, 0.9, 0.58, 0.31, 0.64, 1.39, 1.85, 1.28
>
> Which rates fit these data?

The assistant estimates all four rates. It starts from the guesses and keeps each rate
between 0.01 and 5:

```json
{
  "name": "estimate_parameters",
  "arguments": {
    "model": {
      "states": {"prey": 0.5, "predators": 0.7},
      "parameters": {"a": 0.7, "b": 0.8, "c": 1.2, "d": 0.9},
      "equations": {
        "prey": "a*prey - b*prey*predators",
        "predators": "-c*predators + d*prey*predators"
      },
      "tspan": [0, 12]
    },
    "estimate": {
      "a": {"lower": 0.01, "upper": 5},
      "b": {"lower": 0.01, "upper": 5},
      "c": {"lower": 0.01, "upper": 5},
      "d": {"lower": 0.01, "upper": 5}
    },
    "experiments": [
      {
        "name": "survey",
        "observations": [
          {
            "observable": "prey",
            "times": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "values": [0.45, 0.79, 1.26, 1.9, 1.27, 0.6, 0.44, 0.65, 1.08, 1.71, 1.82, 0.81, 0.53],
            "sigma": 0.05
          },
          {
            "observable": "predators",
            "times": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "values": [0.8, 0.49, 0.48, 0.9, 1.8, 1.55, 0.9, 0.58, 0.31, 0.64, 1.39, 1.85, 1.28],
            "sigma": 0.05
          }
        ]
      }
    ]
  }
}
```

| Rate | Estimate | Standard error | 95 % confidence interval |
|---|---|---|---|
| `a`, prey growth | 0.996 | 0.025 | [0.946, 1.045] |
| `b`, predation | 1.006 | 0.027 | [0.953, 1.058] |
| `c`, predator death | 1.024 | 0.034 | [0.958, 1.090] |
| `d`, conversion | 1.005 | 0.035 | [0.937, 1.072] |

The weighted residual sum of squares is 22.5 with 22 degrees of freedom. A value close to the
degrees of freedom means the misfit matches the stated counting error. The tool also warns:

```text
a and c are strongly correlated (-0.971); the data may only determine a combination of them.
a and d are strongly correlated (-0.976); ...
c and d are strongly correlated (0.96); ...
```

> **Assistant:** All four rates are close to 1 and known to within about 3 %. They are
> strongly correlated, though: a faster prey growth can be offset by a faster predator death.
> The survey pins down their combination better than each rate alone.

## 3. Design the next survey

> **You:** Counting predators needs a boat and a crew. Next season we can afford 6 prey
> counts and 4 predator counts, on any half-year. When should we count?

The assistant uses the fitted rates and lets `design_experiment` choose among 25 candidate
times for each count. The D-criterion makes the joint confidence region of all four rates as
small as possible:

```json
{
  "name": "design_experiment",
  "arguments": {
    "model": {
      "states": {"prey": 0.5, "predators": 0.7},
      "parameters": {"a": 0.996, "b": 1.006, "c": 1.024, "d": 1.005},
      "equations": {
        "prey": "a*prey - b*prey*predators",
        "predators": "-c*predators + d*prey*predators"
      },
      "tspan": [0, 12]
    },
    "estimate": ["a", "b", "c", "d"],
    "measurements": [
      {
        "name": "prey_count",
        "observable": "prey",
        "candidate_times": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12],
        "sigma": 0.05,
        "max_samples": 6
      },
      {
        "name": "predator_count",
        "observable": "predators",
        "candidate_times": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12],
        "sigma": 0.05,
        "max_samples": 4
      }
    ],
    "criterion": "D"
  }
}
```

| Count | Recommended years |
|---|---|
| Prey | 2.5, 3.5, 4, 9, 10, 10.5 |
| Predators | 3.5, 4.5, 10.5, 11.5 |

| Rate | Predicted standard error, 10 designed counts | Predicted standard error, all 50 candidates |
|---|---|---|
| `a` | 0.029 | 0.018 |
| `b` | 0.029 | 0.019 |
| `c` | 0.039 | 0.024 |
| `d` | 0.039 | 0.024 |

> **Assistant:** Count while the populations rise towards their peaks: prey in years 2.5–4
> and 9–10.5, predators a year later. These 10 counts predict standard errors of 3–4 %. That
> is almost as precise as last season's 26 evenly spaced counts, and the predator counts drop
> from 13 to 4.

The tool also returns the sampling weights. A weight of 1 means "count at this time". A few
candidates get weights between 0 and 1, for example prey at year 3 (0.3). Those times are
optional; the recommended times are the ones with weight at least 0.5.

## 4. Schedule fishing

> **You:** The lake should return to its balance of 1 prey and 1 predator. We can fish with an
> effort between 0 and 1, set every half year. Fishing removes prey at a rate of 0.4 and
> predators at 0.2, times the effort. How should we fish to stay close to balance over 12
> years?

The assistant adds the fishing effort `u` to the model and calls `optimal_control`. The
running cost is the squared distance from balance, integrated over the 12 years:

```json
{
  "name": "optimal_control",
  "arguments": {
    "model": {
      "states": {"prey": 0.5, "predators": 0.7},
      "parameters": {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "u": 0.0, "c0": 0.4, "c1": 0.2},
      "equations": {
        "prey": "a*prey - b*prey*predators - c0*u*prey",
        "predators": "-c*predators + d*prey*predators - c1*u*predators"
      },
      "tspan": [0, 12]
    },
    "controls": {"u": {"intervals": 24, "lower": 0, "upper": 1}},
    "running_cost": "(prey - 1)^2 + (predators - 1)^2",
    "n_points": 13
  }
}
```

The optimizer reports success with an objective of 1.348. Without fishing the same cost is
6.06. The optimal effort over each half year is:

| Years | 0–2 | 2–2.5 | 2.5–4 | 4–4.5 | 4.5–5 | 5–5.5 | 5.5–6 | then |
|---|---|---|---|---|---|---|---|---|
| Effort | 0 | 0.03 | 1 | 0.53 | 0.24 | 0.18 | 0.11 | below 0.07, tapering to 0 |

| Year | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| Prey | 0.50 | 0.77 | 1.32 | 1.58 | 1.20 | 1.07 | 1.03 | 1.00 | 1.00 | 1.00 |
| Predators | 0.70 | 0.48 | 0.49 | 0.77 | 0.93 | 0.98 | 0.99 | 1.00 | 1.00 | 1.00 |

> **Assistant:** Don't fish for the first two years, so the prey can recover. Fish at full
> effort from year 2.5 to 4, when the prey overshoot, then reduce the effort step by step.
> By year 8 both populations stay at balance. This cuts the deviation from balance by
> 78 % compared with no fishing.

This is the classic Lotka–Volterra fishing problem, also solved directly with Corleone in
the [Lotka–Volterra fishing tutorial](../examples/the_lotka_volterra_fishing_problem.md).

## Notes

- The first call of each tool compiles code: estimation took about 20 s, the design about
  35 s and the fishing schedule about 13 s. Repeated calls with the same expressions take
  under a second.
- The fit and the design are local. They assume the model's structure is right and hold near
  the estimated rates. After the next survey, fit again with all the data, and redesign with
  the new estimates.
- The estimated rates from step 2 could also feed step 4. The example uses the exact rates
  of 1 so that the result matches the classic benchmark.
