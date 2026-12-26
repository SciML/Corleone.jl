using CorleoneMCP
using CorleoneMCP: Server, handle_line, serve
using JSON
using Test

request(server, method, params = nothing; id = 1) = JSON.parse(
    handle_line(
        server, JSON.json(isnothing(params) ? (; jsonrpc = "2.0", id, method) : (; jsonrpc = "2.0", id, method, params))
    )
)

model = Dict("states" => Dict("x" => 1.0), "parameters" => Dict("k" => 0.5), "equations" => Dict("x" => "-k*x"), "tspan" => [0, 1])

@testset "Lifecycle" begin
    server = Server()
    response = request(server, "initialize", (; protocolVersion = "2025-06-18", capabilities = (;), clientInfo = (; name = "test", version = "0")))
    @test response["id"] == 1
    @test response["result"]["protocolVersion"] == "2025-06-18"
    @test haskey(response["result"]["capabilities"], "tools")
    @test response["result"]["serverInfo"]["name"] == "corleone"
    # Unknown revisions fall back to the newest supported one.
    @test request(Server(), "initialize", (; protocolVersion = "1999-01-01"))["result"]["protocolVersion"] == first(CorleoneMCP.PROTOCOL_VERSIONS)
    @test isnothing(handle_line(server, """{"jsonrpc": "2.0", "method": "notifications/initialized"}"""))
    @test server.initialized
    @test request(server, "ping")["result"] == Dict()
end

@testset "Listing" begin
    server = Server()
    tools = request(server, "tools/list")["result"]["tools"]
    @test Set(tool["name"] for tool in tools) ==
        Set(["validate_model", "simulate", "optimal_control", "estimate_parameters", "design_experiment"])
    for tool in tools
        @test tool["inputSchema"]["type"] == "object"
        @test "model" in tool["inputSchema"]["required"]
        @test !isempty(tool["description"])
    end
    resources = request(server, "resources/list")["result"]["resources"]
    @test only(resources)["uri"] == "corleone://guide"
    guide = request(server, "resources/read", (; uri = "corleone://guide"))["result"]["contents"]
    @test occursin("Point expressions", only(guide)["text"])
    @test haskey(request(server, "resources/read", (; uri = "corleone://none")), "error")
    @test request(server, "resources/templates/list")["result"]["resourceTemplates"] == []
    prompts = request(server, "prompts/list")["result"]["prompts"]
    @test length(prompts) == 3
    prompt = request(server, "prompts/get", (; name = "fit_parameters", arguments = (; model = "A -> B", data = "data.csv")))
    @test occursin("data.csv", only(prompt["result"]["messages"])["content"]["text"])
    @test haskey(request(server, "prompts/get", (; name = "fit_parameters", arguments = (; model = "A -> B"))), "error")
end

@testset "Errors" begin
    server = Server()
    @test request(server, "unknown/method")["error"]["code"] == -32601
    @test JSON.parse(handle_line(server, "{not json"))["error"]["code"] == -32700
    @test JSON.parse(handle_line(server, "[1]"))[1]["error"]["code"] == -32600
    @test request(server, "tools/call", (; name = "nope", arguments = (;)))["error"]["code"] == -32602
    @test isnothing(handle_line(server, """{"jsonrpc": "2.0", "id": 5, "result": {}}"""))
    # Invalid tool input is a tool result with isError, so the client model can fix it.
    result = request(server, "tools/call", (; name = "simulate", arguments = (; model = merge(model, Dict("equations" => Dict("x" => "-q*x"))))))["result"]
    @test result["isError"]
    @test occursin("unknown name \"q\"", only(result["content"])["text"])
    result = request(server, "tools/call", (; name = "simulate", arguments = (;)))["result"]
    @test result["isError"] && occursin("\"model\"", only(result["content"])["text"])
    # Batches answer every request in order.
    batch = JSON.parse(handle_line(server, """[{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 2, "method": "ping"}]"""))
    @test [r["id"] for r in batch] == [1, 2]
end

@testset "Structured results" begin
    result = request(Server(), "tools/call", (; name = "simulate", arguments = (; model, output_times = [0.0, 1.0])))["result"]
    @test !result["isError"]
    @test JSON.parse(only(result["content"])["text"]) == result["structuredContent"]
    @test result["structuredContent"]["states"]["x"][end] ≈ exp(-0.5) rtol = 1.0e-6
end

@testset "Serving streams" begin
    lines = [
        JSON.json((; jsonrpc = "2.0", id = 1, method = "initialize", params = (; protocolVersion = "2025-11-25"))),
        "",
        JSON.json((; jsonrpc = "2.0", method = "notifications/initialized")),
        JSON.json((; jsonrpc = "2.0", id = 2, method = "tools/call", params = (; name = "validate_model", arguments = (; model)))),
    ]
    output = IOBuffer()
    serve(IOBuffer(join(lines, "\n") * "\n"), output)
    responses = JSON.parse.(split(strip(String(take!(output))), "\n"))
    @test [r["id"] for r in responses] == [1, 2]
    @test responses[1]["result"]["protocolVersion"] == "2025-11-25"
    @test !responses[2]["result"]["isError"]
end
