# Run every tool once on small problems, so the first request a client sends does
# not wait for the solver and AD code to compile. Generated model functions are
# hidden behind `DynamicFunction`, so this code is reused for every model.
@setup_workload begin
    model = """{"states": {"A": 1.0, "B": 0.0}, "parameters": {"k1": 0.8, "k2": 0.3, "u": 0.0},
    "definitions": {"r1": "k1*A"}, "equations": {"A": "-r1 + u", "B": "r1 - k2*B"}, "tspan": [0, 4]}"""
    requests = [
        """{"name": "validate_model", "arguments": {"model": $(model)}}""",
        """{"name": "simulate", "arguments": {"model": $(model), "n_points": 3, "outputs": {"total": "A + B"},
        "controls": {"u": {"switch_times": [2.0], "values": [0.0, 0.1]}}}}""",
        """{"name": "optimal_control", "arguments": {"model": $(model), "controls": {"u": {"intervals": 2, "lower": 0, "upper": 1}},
        "objective": "B(tf)", "sense": "maximize", "running_cost": "0.1*u^2", "constraints": [{"expression": "A(tf)", "upper": 1}],
        "path_constraints": [{"expression": "B", "upper": 2}], "shooting_intervals": 2, "max_iterations": 3, "n_points": 3}}""",
        """{"name": "estimate_parameters", "arguments": {"model": $(model), "estimate": {"k1": {"lower": 0}, "A": {"lower": 0}},
        "experiments": [{"observations": [{"observable": "A", "times": [1, 2, 3], "values": [0.45, 0.2, 0.09], "sigma": 0.01}]}],
        "max_iterations": 3}}""",
        """{"name": "design_experiment", "arguments": {"model": $(model), "estimate": ["k1", "k2"],
        "measurements": [{"observable": "B", "candidate_times": [1, 2, 3], "sigma": 0.01, "max_samples": 2}], "max_iterations": 3}}""",
    ]
    @compile_workload begin
        server = Server()
        handle_line(server, """{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}""")
        handle_line(server, """{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}""")
        for (id, request) in enumerate(requests)
            response = handle_line(server, """{"jsonrpc": "2.0", "id": $(id + 1), "method": "tools/call", "params": $(request)}""")
            occursin("\"isError\":false", response) || error("Precompile workload request failed: $(response)")
        end
    end
end
