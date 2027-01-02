# A Model Context Protocol server over newline-delimited JSON-RPC 2.0 on stdio.

"Protocol revisions this server understands, newest first."
const PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

const PARSE_ERROR = -32700
const INVALID_REQUEST = -32600
const METHOD_NOT_FOUND = -32601
const INVALID_PARAMS = -32602
const INTERNAL_ERROR = -32603

const SERVER_INSTRUCTIONS = """
Corleone solves dynamic optimization problems for ODE models: simulation, optimal control,
parameter estimation from measured data and optimal experimental design.
Describe the model once as JSON (states with initial values, parameters with values,
equations as strings, and the time span) and pass it to any tool. Read the resource
corleone://guide for the model format, the expression syntax and worked examples.
Start with validate_model to check a model, then use simulate, optimal_control,
estimate_parameters or design_experiment. All tools are stateless.
"""

"""
    Server()

The state of one MCP session.
"""
mutable struct Server
    initialized::Bool
    protocol_version::String
end

Server() = Server(false, first(PROTOCOL_VERSIONS))

struct RPCError <: Exception
    code::Int
    message::String
end

rpc_response(id, result) = (; jsonrpc = "2.0", id, result)
rpc_error(id, code, message) = (; jsonrpc = "2.0", id, error = (; code, message))

"""
    handle_message(server, message)

Handle one decoded JSON-RPC message and return the response object, or `nothing`
for notifications and client responses.
"""
function handle_message(server::Server, message)
    message isa AbstractDict || return rpc_error(nothing, INVALID_REQUEST, "A JSON-RPC message must be an object.")
    id = get(message, "id", nothing)
    method = get(message, "method", nothing)
    if !(method isa AbstractString)
        # Responses to server-initiated requests; this server sends none.
        (haskey(message, "result") || haskey(message, "error")) && return nothing
        return rpc_error(id, INVALID_REQUEST, "The message has no method.")
    end
    is_notification = !haskey(message, "id")
    params = get(message, "params", nothing)
    params = isnothing(params) ? Dict{String, Any}() : params
    if !(params isa AbstractDict)
        is_notification && return nothing
        return rpc_error(id, INVALID_PARAMS, "params must be an object.")
    end
    if is_notification
        method == "notifications/initialized" && (server.initialized = true)
        return nothing
    end
    try
        return rpc_response(id, dispatch(server, method, params))
    catch err
        err isa RPCError && return rpc_error(id, err.code, err.message)
        err isa ExpressionError && return rpc_error(id, INVALID_PARAMS, err.message)
        @error "Internal error while handling $(method)" exception = (err, catch_backtrace())
        return rpc_error(id, INTERNAL_ERROR, "Internal error: $(sprint(showerror, err))")
    end
end

function dispatch(server::Server, method::AbstractString, params::AbstractDict)
    if method == "initialize"
        requested = get(params, "protocolVersion", first(PROTOCOL_VERSIONS))
        server.protocol_version = requested in PROTOCOL_VERSIONS ? requested : first(PROTOCOL_VERSIONS)
        return (;
            protocolVersion = server.protocol_version,
            capabilities = (;
                tools = (; listChanged = false),
                resources = (; subscribe = false, listChanged = false),
                prompts = (; listChanged = false),
            ),
            serverInfo = (; name = "corleone", title = "Corleone dynamic optimization", version = string(pkgversion(@__MODULE__))),
            instructions = SERVER_INSTRUCTIONS,
        )
    elseif method == "ping"
        return (;)
    elseif method == "tools/list"
        return (; tools = [tool_definition(tool) for tool in TOOLS])
    elseif method == "tools/call"
        return call_tool(server, params)
    elseif method == "resources/list"
        return (; resources = [resource_definition(resource) for resource in RESOURCES])
    elseif method == "resources/templates/list"
        return (; resourceTemplates = [])
    elseif method == "resources/read"
        return read_resource(params)
    elseif method == "prompts/list"
        return (; prompts = [prompt_definition(prompt) for prompt in PROMPTS])
    elseif method == "prompts/get"
        return get_prompt(params)
    end
    throw(RPCError(METHOD_NOT_FOUND, "Unknown method \"$(method)\"."))
end

"""
    call_tool(server, params)

Run a tool. Invalid input and solver failures are reported as tool results with
`isError = true`, so the client model can read the message and correct the call.
"""
function call_tool(::Server, params::AbstractDict)
    name = get(params, "name", nothing)
    tool = findfirst(tool -> tool.name == name, TOOLS)
    isnothing(tool) && throw(RPCError(INVALID_PARAMS, "Unknown tool $(repr(name)). Available tools: $(join([t.name for t in TOOLS], ", "))."))
    arguments = get(params, "arguments", nothing)
    arguments = isnothing(arguments) ? Dict{String, Any}() : arguments
    arguments isa AbstractDict || throw(RPCError(INVALID_PARAMS, "Tool arguments must be an object."))
    result = try
        TOOLS[tool].run(arguments)
    catch err
        message = err isa ExpressionError ? err.message : "The tool failed: $(sprint(showerror, err))"
        err isa ExpressionError || @error "Tool $(name) failed" exception = (err, catch_backtrace())
        return (; content = [(; type = "text", text = message)], isError = true)
    end
    structured = jsonable(result)
    return (; content = [(; type = "text", text = JSON.json(structured))], structuredContent = structured, isError = false)
end

"""
    jsonable(x)

Convert results to JSON-compatible values: matrices become arrays of rows and
non-finite numbers become `null`.
"""
jsonable(x::AbstractFloat) = isfinite(x) ? Float64(x) : nothing
jsonable(x::Union{Integer, Bool, AbstractString, Nothing}) = x
jsonable(x::Symbol) = String(x)
jsonable(x::AbstractVector) = Any[jsonable(v) for v in x]
jsonable(x::AbstractMatrix) = Any[jsonable(collect(row)) for row in eachrow(x)]
jsonable(x::NamedTuple) = NamedTuple{keys(x)}(map(jsonable, values(x)))
jsonable(x::AbstractDict) = Dict{String, Any}(string(k) => jsonable(v) for (k, v) in x)
jsonable(x::Tuple) = Any[jsonable(v) for v in x]
jsonable(x) = string(x)

"""
    handle_line(server, line)

Decode one line of input and return the encoded response, or `nothing`.
"""
function handle_line(server::Server, line::AbstractString)
    message = try
        JSON.parse(line)
    catch err
        return JSON.json(rpc_error(nothing, PARSE_ERROR, "Parse error: $(sprint(showerror, err))"))
    end
    if message isa AbstractVector
        responses = filter(!isnothing, [handle_message(server, m) for m in message])
        return isempty(responses) ? nothing : JSON.json(responses)
    end
    response = handle_message(server, message)
    return isnothing(response) ? nothing : JSON.json(response)
end

"""
    serve(input::IO, output::IO; server = Server())

Serve MCP requests read line by line from `input` and write responses to `output`
until `input` closes.
"""
function serve(input::IO, output::IO; server::Server = Server())
    while !eof(input)
        line = readline(input)
        isempty(strip(line)) && continue
        response = handle_line(server, line)
        isnothing(response) && continue
        write(output, response, '\n')
        flush(output)
    end
    return nothing
end

"""
    serve()

Run the MCP server on stdin and stdout. Everything else that writes to stdout, such
as solver banners, is redirected to stderr, so the protocol stream stays clean.
"""
function serve()
    output = protocol_stdout()
    redirect_stdout(stderr)
    @info "Corleone MCP server $(pkgversion(@__MODULE__)) is ready."
    serve(stdin, output)
    return nothing
end

"A private handle on the original stdout, taken before stdout is redirected."
protocol_stdout() = fdio(reinterpret(Int32, Libc.dup(RawFD(1))), true)
