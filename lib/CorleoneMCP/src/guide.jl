# Resources (reference text for the client model) and prompts (guided workflows).

const GUIDE = raw"""
# Corleone MCP guide

## Models

A model is a JSON object:

```json
{
  "states": {"A": 1.0, "B": 0.0},
  "parameters": {"k1": 0.8, "k2": 0.3},
  "definitions": {"r1": "k1*A", "r2": "k2*B"},
  "equations": {"A": "-r1", "B": "r1 - r2"},
  "tspan": [0, 10]
}
```

- `states` maps each state to its initial value; `equations` gives its time derivative.
- `parameters` maps names to nominal values. Controls are parameters whose value a tool
  changes over time.
- `definitions` are optional intermediate quantities (rates, fluxes, concentrations). A
  definition may use states, parameters, `t` and earlier definitions.
- `tspan` is `[t0, tf]`. Times everywhere use the model's time unit.
- `solver`: `"nonstiff"` (default, Tsit5) or `"stiff"` (Rodas5P). Use `"stiff"` for chemical
  kinetics with very different time scales or when a solve fails or is slow.
- `abstol`, `reltol`: solver tolerances (defaults 1e-8, 1e-6).

Names are identifiers (letters, digits, underscores; no leading underscore). `t`, `t0`, `tf`,
`pi`, `running_cost` and the function names below are reserved. Keep units consistent.

## Expressions

Expressions use `+ - * / ^`, numbers, `pi`, and the functions `exp log log10 log2 sqrt cbrt abs
abs2 sin cos tan asin acos atan sinh cosh tanh sign min max ifelse`. Write conditions as
`ifelse(T > 350, a, b)` with a single comparison. Nothing else is evaluated.

- **Dynamic expressions** (equations, definitions, running costs, observables, outputs, path
  constraints) use bare names for current values, e.g. `"k1*A*exp(-Ea/(R*T))"`.
- **Point expressions** (objectives and point constraints) read values at fixed times with
  `name(time)`: `"B(tf)"`, `"(x(5.0) - 1)^2"`, `"A(tf)/A(t0)"`. A time is a number or an
  expression of `t0`, `tf` and numbers. Definitions can be read the same way: `"r1(2.5)"`.

## Tools

- `validate_model`: parse and solve once; reports derivatives at t0 and final states.
- `simulate`: trajectories, optionally with piecewise-constant parameter profiles
  (`controls: {"T": {"switch_times": [5], "values": [300, 350]}}`) and extra `outputs`.
- `optimal_control`: optimize piecewise-constant controls. Give `controls` with `intervals`
  (or `switch_times`) and bounds, an `objective` and/or a `running_cost`, `sense`,
  `constraints` (point constraints with `lower`/`upper`) and `path_constraints`. Maximize
  yield with `"objective": "B(tf)", "sense": "maximize"`. For unstable systems set
  `shooting_intervals` (multiple shooting). `free_initial_states` lets the optimizer pick
  initial values.
- `estimate_parameters`: least-squares fit. `estimate` names parameters (or states, for
  their initial values) with optional bounds and guesses. Each experiment has
  `observations` with an `observable` (state name or expression), `times`, `values` and
  optional `sigma`, and may override `initial_conditions`. Results include standard
  errors, confidence intervals, correlations and warnings about identifiability.
  Rate constants are usually positive: give `"lower": 0`.
- `design_experiment`: optimal experimental design. `estimate` lists parameter names;
  each measurement gives an `observable`, `candidate_times`, `sigma` and `max_samples`.
  The criterion is `D` (default), `A` or `E`. Optional `controls` are optimized too.
  The result recommends sampling times and predicts the standard errors.

All tools are stateless: pass the full model in every call. Use `parameters` and
`initial_conditions` to override model values for one call, for example to plug fitted
parameters into a new simulation or design.

## Workflow tips

1. Validate the model and simulate it before optimizing; check that the behaviour is
   plausible.
2. Start optimal control with few intervals (5 to 10), then refine.
3. For parameter estimation, give realistic bounds and initial guesses. Large relative
   standard errors or correlations near ±1 mean the data cannot separate the parameters:
   use `design_experiment` to plan more informative measurements.
4. Designs depend on the nominal parameter values; redesign after each fit.

## Example: maximize the intermediate of A → B → C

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

## Limitations

- Controls are piecewise constant on a fixed grid; the final time is fixed.
- Experiments share all estimated parameters; per-experiment parameters are not supported.
- Designs are local and choose discrete sampling times; weights are relaxed to [0, 1].
"""

const RESOURCES = [
    (;
        uri = "corleone://guide", name = "guide", title = "Corleone MCP guide",
        description = "Model format, expression syntax, tools and examples.",
        mimeType = "text/markdown", text = GUIDE,
    ),
]

resource_definition(resource) = (;
    uri = resource.uri, name = resource.name, title = resource.title,
    description = resource.description, mimeType = resource.mimeType,
)

function read_resource(params::AbstractDict)
    uri = get(params, "uri", nothing)
    index = findfirst(resource -> resource.uri == uri, RESOURCES)
    isnothing(index) && throw(RPCError(INVALID_PARAMS, "Unknown resource $(repr(uri))."))
    resource = RESOURCES[index]
    return (; contents = [(; uri = resource.uri, mimeType = resource.mimeType, text = resource.text)])
end

const PROMPTS = [
    (;
        name = "optimal_control", title = "Optimize a process",
        description = "Turn a process description into an optimal control problem and solve it.",
        arguments = [(; name = "process", description = "The process, its goal and its limits.", required = true)],
        template = """
        Help me optimize this process with the Corleone tools:

        {process}

        Read the resource corleone://guide first. Translate the description into a model
        (states, parameters, equations, time span) and ask me about anything that is
        missing, such as initial values, units, bounds on the controls or constraints.
        Validate and simulate the model before calling optimal_control, then explain the
        optimal profiles, the objective value and which constraints are active.
        """,
    ),
    (;
        name = "fit_parameters", title = "Fit a model to data",
        description = "Estimate model parameters from measurements and judge their quality.",
        arguments = [
            (; name = "model", description = "The model or mechanism to fit.", required = true),
            (; name = "data", description = "The measurements, or where to find them.", required = true),
        ],
        template = """
        Fit this model to my data with the Corleone tools.

        Model: {model}

        Data: {data}

        Read the resource corleone://guide first. Build the model, decide with me which
        parameters to estimate and their plausible ranges, and simulate with initial
        guesses to check they are reasonable. Then call estimate_parameters and report the
        estimates with confidence intervals, the fit quality and any identifiability
        warnings. If parameters are poorly determined, suggest using design_experiment.
        """,
    ),
    (;
        name = "design_experiment", title = "Plan an informative experiment",
        description = "Plan measurement times that determine the model parameters precisely.",
        arguments = [
            (; name = "model", description = "The model and current parameter estimates.", required = true),
            (; name = "measurements", description = "What can be measured, when, how accurately and how often.", required = true),
        ],
        template = """
        Plan an experiment for this model with the Corleone tools.

        Model: {model}

        Possible measurements: {measurements}

        Read the resource corleone://guide first. Build the model with the current best
        parameter values, decide with me which parameters matter, and call
        design_experiment. Report the recommended sampling times and how much the predicted
        standard errors improve compared with sampling at every candidate time.
        """,
    ),
]

prompt_definition(prompt) = (;
    name = prompt.name, title = prompt.title, description = prompt.description,
    arguments = prompt.arguments,
)

function get_prompt(params::AbstractDict)
    name = get(params, "name", nothing)
    index = findfirst(prompt -> prompt.name == name, PROMPTS)
    isnothing(index) && throw(RPCError(INVALID_PARAMS, "Unknown prompt $(repr(name))."))
    prompt = PROMPTS[index]
    arguments = get(params, "arguments", nothing)
    arguments = isnothing(arguments) ? Dict{String, Any}() : arguments
    text = prompt.template
    for argument in prompt.arguments
        value = get(arguments, argument.name, nothing)
        isnothing(value) && argument.required &&
            throw(RPCError(INVALID_PARAMS, "The prompt $(name) needs the argument \"$(argument.name)\"."))
        text = replace(text, "{$(argument.name)}" => string(something(value, "")))
    end
    return (; description = prompt.description, messages = [(; role = "user", content = (; type = "text", text))])
end
