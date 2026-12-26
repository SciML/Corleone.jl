# Tool definitions: names, descriptions and JSON schemas for the input.

"""
    Tool

An MCP tool: `run` takes the decoded arguments and returns a JSON-compatible result.
"""
struct Tool
    name::String
    title::String
    description::String
    input_schema::Any
    run::Function
    read_only::Bool
end

tool_definition(tool::Tool) = (;
    name = tool.name, title = tool.title, description = tool.description,
    inputSchema = tool.input_schema,
    annotations = (; readOnlyHint = tool.read_only, openWorldHint = false, idempotentHint = true),
)

number_map(description) = (; type = "object", additionalProperties = (; type = "number"), description)
string_map(description) = (; type = "object", additionalProperties = (; type = "string"), description)
numbers(description) = (; type = "array", items = (; type = "number"), description)

const MODEL_SCHEMA = (;
    type = "object",
    description = "An ODE model. See the resource corleone://guide for the expression syntax.",
    required = ["states", "equations", "tspan"],
    properties = (;
        states = number_map("State names mapped to initial values, e.g. {\"A\": 1.0, \"B\": 0.0}."),
        parameters = number_map("Parameter names mapped to nominal values, e.g. {\"k1\": 0.5}. Controls are parameters too."),
        definitions = string_map("Optional named intermediate expressions, e.g. reaction rates {\"r1\": \"k1*A*B\"}. Later definitions may use earlier ones."),
        equations = string_map("The time derivative of every state as an expression, e.g. {\"A\": \"-r1\", \"B\": \"r1 - k2*B\"}."),
        tspan = (; type = "array", items = (; type = "number"), minItems = 2, maxItems = 2, description = "Start and end time [t0, tf]."),
        solver = (; type = "string", enum = ["nonstiff", "stiff"], description = "Use \"stiff\" for chemical kinetics with fast and slow reactions. Default: nonstiff."),
        abstol = (; type = "number", description = "Absolute solver tolerance (default 1e-8)."),
        reltol = (; type = "number", description = "Relative solver tolerance (default 1e-6)."),
    ),
)

const OUTPUT_FIELDS = (;
    output_times = numbers("Times at which to report the trajectory. Default: n_points evenly spaced times."),
    n_points = (; type = "integer", description = "Number of evenly spaced report times (default 101)."),
    outputs = string_map("Extra quantities to report along the trajectory, e.g. {\"conversion\": \"1 - A/1.0\"}."),
)

const BOUNDS = (;
    lower = (; type = "number", description = "Lower bound."),
    upper = (; type = "number", description = "Upper bound."),
)

const FIXED_CONTROLS_SCHEMA = (;
    type = "object",
    description = "Piecewise-constant parameter profiles, e.g. {\"T\": {\"switch_times\": [5.0], \"values\": [300, 350]}}: values[i] holds between consecutive switch times.",
    additionalProperties = (;
        type = "object", required = ["values"],
        properties = (;
            switch_times = numbers("Times strictly inside the time span at which the value changes."),
            intervals = (; type = "integer", description = "Alternative to switch_times: number of equal intervals."),
            values = (; type = ["array", "number"], items = (; type = "number"), description = "One value per interval, or one value for all."),
        ),
    ),
)

const TUNABLE_CONTROLS_SCHEMA = (;
    type = "object",
    description = "Parameters to optimize as piecewise-constant controls, e.g. {\"F\": {\"intervals\": 20, \"lower\": 0, \"upper\": 1}}.",
    additionalProperties = (;
        type = "object",
        properties = (;
            intervals = (; type = "integer", description = "Number of equal control intervals (default 10)."),
            switch_times = numbers("Alternative to intervals: interior times at which the control may change."),
            BOUNDS...,
            initial = (; type = ["array", "number"], items = (; type = "number"), description = "Initial guess: one value or one per interval."),
        ),
    ),
)

const OPTIMIZER_FIELDS = (;
    max_iterations = (; type = "integer", description = "Iteration limit (default 1000)."),
    tolerance = (; type = "number", description = "Convergence tolerance (default 1e-6)."),
    time_limit = (; type = "number", description = "Time limit in seconds (default 300)."),
)

const OVERRIDES = (;
    parameters = number_map("Override parameter values of the model for this call."),
    initial_conditions = number_map("Override initial state values of the model for this call."),
)

const CONSTRAINT_SCHEMA = (;
    type = "object", required = ["expression"],
    properties = (; expression = (; type = "string"), BOUNDS...),
)

const TOOLS = [
    Tool(
        "validate_model", "Validate a model",
        "Check an ODE model: parse the equations, evaluate the derivatives at t0 and solve once over the time span. Use it first to catch mistakes in a model.",
        (; type = "object", required = ["model"], properties = (; model = MODEL_SCHEMA)),
        run_validate_model, true,
    ),
    Tool(
        "simulate", "Simulate a model",
        "Solve the ODE model and return the states (and optional outputs) at the requested times. Parameters can follow piecewise-constant profiles given in controls.",
        (;
            type = "object", required = ["model"],
            properties = (; model = MODEL_SCHEMA, OVERRIDES..., controls = FIXED_CONTROLS_SCHEMA, OUTPUT_FIELDS...),
        ),
        run_simulate, true,
    ),
    Tool(
        "optimal_control", "Solve an optimal control problem",
        """
        Find piecewise-constant control profiles (and optionally initial states) that minimize or maximize an objective subject to constraints, with Ipopt. \
        Objectives and point constraints read values at fixed times as name(time), e.g. \"-B(tf)\" or \"(x(5.0) - 1)^2\"; running_cost is integrated over the time span. \
        Path constraints hold at the start, at every control switch and at the end unless times are given.\
        """,
        (;
            type = "object", required = ["model", "controls"],
            properties = (;
                model = MODEL_SCHEMA, OVERRIDES...,
                controls = TUNABLE_CONTROLS_SCHEMA,
                objective = (; type = "string", description = "Terminal or point objective, e.g. \"-B(tf)\" or \"(x(tf) - 1)^2\"."),
                running_cost = (; type = "string", description = "Integrand of an integral cost, e.g. \"x^2 + 0.1*u^2\"."),
                sense = (; type = "string", enum = ["minimize", "maximize"], description = "Default: minimize."),
                constraints = (; type = "array", items = CONSTRAINT_SCHEMA, description = "Point constraints, e.g. {\"expression\": \"A(tf)\", \"upper\": 0.1}."),
                path_constraints = (;
                    type = "array",
                    items = (; type = "object", required = ["expression"], properties = (; expression = (; type = "string"), BOUNDS..., times = numbers("Times at which the constraint is enforced."))),
                    description = "Constraints on the trajectory, e.g. {\"expression\": \"T\", \"upper\": 400}.",
                ),
                free_initial_states = (;
                    type = "object",
                    additionalProperties = (; type = "object", properties = (; BOUNDS..., initial = (; type = "number"))),
                    description = "Initial states the optimizer may choose, with bounds.",
                ),
                shooting_intervals = (; type = "integer", description = "Use multiple shooting with this many intervals for unstable or long-horizon problems (default 1, single shooting)."),
                OPTIMIZER_FIELDS..., OUTPUT_FIELDS...,
            ),
        ),
        run_optimal_control, true,
    ),
    Tool(
        "estimate_parameters", "Estimate parameters from data",
        """
        Fit parameters (and optionally initial states) to measured data by least squares, and report estimates, standard errors, \
        confidence intervals, correlations, identifiability warnings and the fitted curves. Several experiments with different initial conditions share the parameters.\
        """,
        (;
            type = "object", required = ["model", "estimate", "experiments"],
            properties = (;
                model = MODEL_SCHEMA,
                parameters = OVERRIDES.parameters,
                estimate = (;
                    type = "object",
                    additionalProperties = (; type = "object", properties = (; BOUNDS..., initial = (; type = "number", description = "Initial guess (default: model value)."))),
                    description = "Parameters or states (initial value) to estimate, e.g. {\"k1\": {\"lower\": 0, \"upper\": 10}}. Unlisted parameters stay fixed.",
                ),
                experiments = (;
                    type = "array",
                    items = (;
                        type = "object", required = ["observations"],
                        properties = (;
                            name = (; type = "string"),
                            initial_conditions = number_map("Initial states of this experiment."),
                            observations = (;
                                type = "array",
                                items = (;
                                    type = "object", required = ["observable", "times", "values"],
                                    properties = (;
                                        observable = (; type = "string", description = "A state name or an expression of the states, e.g. \"A + B\"."),
                                        times = numbers("Measurement times."),
                                        values = numbers("Measured values."),
                                        sigma = (; type = ["array", "number"], items = (; type = "number"), description = "Measurement standard deviation: one value or one per point. Give it for all observations or none."),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                confidence_level = (; type = "number", description = "Default 0.95."),
                max_iterations = (; type = "integer", description = "Default 200."),
            ),
        ),
        run_estimate_parameters, true,
    ),
    Tool(
        "design_experiment", "Design an optimal experiment",
        """
        Choose measurement times (and optionally control profiles) that make the estimates of the listed parameters as precise as possible, \
        by optimizing the Fisher information at the model's nominal parameter values. Reports sampling weights, recommended times and \
        the predicted standard errors compared with measuring at every candidate time.\
        """,
        (;
            type = "object", required = ["model", "estimate", "measurements"],
            properties = (;
                model = MODEL_SCHEMA,
                parameters = OVERRIDES.parameters,
                estimate = (; type = "array", items = (; type = "string"), description = "Names of the parameters to estimate."),
                measurements = (;
                    type = "array",
                    items = (;
                        type = "object", required = ["observable", "candidate_times"],
                        properties = (;
                            name = (; type = "string", description = "A name for the measurement."),
                            observable = (; type = "string", description = "A state name or an expression of the states."),
                            candidate_times = numbers("Times at which a sample could be taken."),
                            sigma = (; type = "number", description = "Measurement standard deviation (default 1)."),
                            max_samples = (; type = "number", description = "How many samples may be taken (default: all candidates)."),
                        ),
                    ),
                ),
                criterion = (; type = "string", enum = ["D", "A", "E"], description = "Design criterion (default D)."),
                controls = TUNABLE_CONTROLS_SCHEMA,
                OPTIMIZER_FIELDS...,
            ),
        ),
        run_design_experiment, true,
    ),
]
