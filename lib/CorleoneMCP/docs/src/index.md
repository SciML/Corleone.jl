# [AI assistants (MCP)](@id mcp)

CorleoneMCP is a [Model Context Protocol](https://modelcontextprotocol.io) server for
Corleone, CorleoneOED and CorleoneInverse. Engineers, chemists and data scientists can work
on dynamic optimization through an AI assistant such as Claude, without writing Julia:

1. Describe the process in words.
2. The assistant writes the model as equations and calls the server's tools.
3. The assistant explains the results.

## Tools

| Tool | Purpose |
|---|---|
| `validate_model` | Parse a model, evaluate its derivatives at `t0` and solve it once. |
| `simulate` | Trajectories and derived outputs, with optional piecewise-constant parameter profiles. |
| `optimal_control` | Piecewise-constant controls and free initial states that minimize or maximize an objective, with point and path constraints and optional multiple shooting. Solved with Ipopt. |
| `estimate_parameters` | Least-squares fits across experiments, with standard errors, confidence intervals, correlations, identifiability warnings and fitted curves. |
| `design_experiment` | Measurement times and controls that make estimates precise, by the D-, A- or E-criterion on the Fisher information. |

The server also provides:

- the resource `corleone://guide`, the reference the assistant reads;
- three prompts: `optimal_control`, `fit_parameters` and `design_experiment`. In Claude Code
  they appear as slash commands.

## Setup

Instantiate the server's environment once from a checkout of the repository:

```sh
julia --project=lib/CorleoneMCP -e 'using Pkg; Pkg.instantiate()'
```

Then register the server with your client. Every client runs this stdio command:

```sh
julia --project=/path/to/Corleone.jl/lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'
```

For Claude Code:

```sh
claude mcp add corleone -- julia --project=/path/to/Corleone.jl/lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'
```

For Claude Desktop, add an entry to the `mcpServers` object in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "corleone": {
      "command": "julia",
      "args": ["--project=/path/to/Corleone.jl/lib/CorleoneMCP", "-e", "using CorleoneMCP; CorleoneMCP.serve()"]
    }
  }
}
```

Loading the server takes about ten seconds.

## Models

Every tool takes the full model, so calls are independent of each other. A model is a JSON
object:

```json
{
  "states": {"A": 1.0, "B": 0.0},
  "parameters": {"k1": 0.8, "k2": 0.3},
  "definitions": {"r1": "k1*A"},
  "equations": {"A": "-r1", "B": "r1 - k2*B"},
  "tspan": [0, 10],
  "solver": "nonstiff"
}
```

- `states` maps each state to its initial value.
- `equations` gives each state's time derivative.
- `definitions` are optional intermediate quantities such as reaction rates. A definition
  may use earlier definitions.
- `solver` is `nonstiff` (the default, Tsit5) or `stiff` (Rodas5P). Use `stiff` for
  kinetics with very different time scales.
- Controls are parameters whose values a tool changes over time.

Expressions may use:

- arithmetic and numbers;
- the model's names, the time `t`, `t0`, `tf` and `pi`;
- the elementary functions `exp`, `log`, `sqrt`, the trigonometric and hyperbolic
  functions, `abs`, `min` and `max`;
- `ifelse` with a single comparison.

There are two kinds of expressions:

- **Dynamic expressions** use the current values of the names. This covers equations,
  definitions, running costs, observables, outputs and path constraints.
- **Point expressions** read values at fixed times. Objectives and point constraints are
  point expressions, for example `B(tf)`, `(x(5.0) - 1)^2` or `r1(2.5)`.

## Safety

The server never evaluates client input as Julia code. It parses every expression and accepts
only the operations listed above, applied to the model's own names. It then compiles the
expressions with RuntimeGeneratedFunctions.

Libraries sometimes write to stdout, for example Ipopt's banner. The server redirects that
output to stderr, so it does not corrupt the protocol stream.

## Example

The prompt "maximize the intermediate B of A → B → C over a temperature profile between 298 and
398 K" leads to an `optimal_control` call like this:

```json
{
  "model": {
    "states": {"A": 1.0, "B": 0.0},
    "parameters": {"T": 330.0},
    "definitions": {"k1": "4000*exp(-2500/T)", "k2": "620000*exp(-5000/T)"},
    "equations": {"A": "-k1*A^2", "B": "k1*A^2 - k2*B"},
    "tspan": [0, 1]
  },
  "controls": {"T": {"intervals": 10, "lower": 298, "upper": 398}},
  "objective": "B(tf)",
  "sense": "maximize"
}
```

The result reports:

- the solver status;
- the optimal temperature on each interval;
- the objective and the largest constraint violation;
- the trajectories at `n_points` times.

After a fit, `estimate_parameters` warns when parameters are strongly correlated or poorly
determined. `design_experiment` then proposes sampling times for a more informative follow-up
experiment.

The [Lotka–Volterra example](lotka_volterra.md) follows a whole session: simulating a
prey–predator model, fitting it to survey counts, designing the next survey and scheduling
fishing.

## Limitations

- Controls are piecewise constant on a fixed grid, and the final time is fixed.
- All experiments share the estimated parameters.
- Designs are local: they are computed at the model's nominal parameter values, and the
  sampling weights are relaxed to the interval ``[0, 1]``.
- The first call with a new objective or observable takes a few seconds to compile, and so
  does each new model in `design_experiment`.
