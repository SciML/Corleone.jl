# CorleoneMCP

A [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server for Corleone,
CorleoneOED and CorleoneInverse. It lets AI assistants such as Claude simulate ODE models,
optimize control profiles, fit parameters to measurements and plan experiments. You describe a
process in your own words, and the assistant writes the model as equations. You don't need to
write any Julia.

The server offers five tools:

| Tool | Purpose |
|---|---|
| `validate_model` | Check a model: parse the equations, evaluate the derivatives at `t0` and solve once. |
| `simulate` | Return trajectories and derived outputs, with optional piecewise-constant parameter profiles. |
| `optimal_control` | Find control profiles that minimize or maximize an objective, with point and path constraints. |
| `estimate_parameters` | Run a least-squares fit across experiments. Reports confidence intervals, correlations and identifiability warnings. |
| `design_experiment` | Choose measurement times (and controls) that make the parameter estimates as precise as possible. |

The server also provides:

- the resource `corleone://guide`, which describes the model format;
- three prompts: `optimal_control`, `fit_parameters` and `design_experiment`. They lead the
  assistant through a typical workflow.

## Installation

Instantiate the server's environment once. This also precompiles it, which takes a few
minutes:

```sh
git clone https://github.com/SciML/Corleone.jl
julia --project=Corleone.jl/lib/CorleoneMCP -e 'using Pkg; Pkg.instantiate()'
```

On Julia 1.10, which ignores `[sources]`, first develop the checked-out packages:
`Pkg.develop([PackageSpec(path = p) for p in ("Corleone.jl", "Corleone.jl/lib/CorleoneOED", "Corleone.jl/lib/CorleoneInverse")])`.

The server runs on stdio. Every client uses this command:

```sh
julia --project=/path/to/Corleone.jl/lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'
```

### Claude Code

```sh
claude mcp add corleone -- julia --project=/path/to/Corleone.jl/lib/CorleoneMCP -e 'using CorleoneMCP; CorleoneMCP.serve()'
```

### Claude Desktop and other clients

Add the server to the client's MCP configuration, for example `claude_desktop_config.json`:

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

## Using it

Ask in plain language. For example:

> I run the reaction A → B → C in a batch reactor for one hour. Both steps follow Arrhenius
> kinetics; k1 = 4000·exp(−2500/T) and k2 = 6.2e5·exp(−5000/T), with A second order. The
> temperature can be set between 298 and 398 K. Which temperature profile maximizes B at the end?

The assistant builds the model, checks it with `validate_model` and `simulate`, and calls
`optimal_control`. It then explains the optimal profile. Likewise, you can paste measurements
and ask which rate constants explain them, or ask when to sample so that a follow-up experiment
pins down poorly determined parameters.

Models are JSON objects of states, parameters, optional definitions, equations and a time span:

```json
{
  "states": {"A": 1.0, "B": 0.0},
  "parameters": {"k1": 0.8, "k2": 0.3},
  "definitions": {"r1": "k1*A"},
  "equations": {"A": "-r1", "B": "r1 - k2*B"},
  "tspan": [0, 10]
}
```

The [manual page](docs/src/index.md) describes models, expressions and every tool, and the
[Lotka–Volterra example](docs/src/lotka_volterra.md) walks through simulation, fitting, experimental
design and optimal control in one session.

## Safety and performance

- **Safety.** The server never evaluates client input as Julia code. It parses each
  expression and checks it against an allowlist of arithmetic and elementary functions over
  the model's own names, then compiles it with RuntimeGeneratedFunctions. Everything that
  writes to stdout, such as solver banners, is redirected to stderr, so the protocol stream
  stays clean.
- **Startup.** The server answers its first request after loading, which takes about
  10 seconds.
- **First calls.** The first call with a new objective or observable compiles it, which takes
  a few seconds. A design compiles its sensitivity equations for each new model.
- **Limits.** Tool calls are stateless and stop at the `time_limit` (default 300 s).
