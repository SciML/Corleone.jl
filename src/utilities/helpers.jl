function __get_symbolic_container(x)
    hasmethod(SymbolicIndexingInterface.symbolic_container, Tuple{typeof(x)}) || return x
    y = SymbolicIndexingInterface.symbolic_container(x)
    y != x && return __get_symbolic_container(y)
    return x
end

get_symbolic_container(x) = x

function get_symbolic_container(x::SciMLBase.AbstractSciMLProblem)
    indp = __get_symbolic_container(x)
    isa(indp, SymbolCache{Nothing, Nothing, Nothing, Nothing}) || return indp
    return make_default_sys(x)
end

_subscript(i::Integer) = (i |> digits |> reverse .|> dgt -> Char(0x2080 + dgt)) |> join

function make_default_sys(x::SciMLBase.AbstractDEProblem)
    default_vars = map(eachindex(IndexLinear(), x.u0)) do i
        Symbol(:u, _subscript(i)) => x.u0[i]
    end
    default_params = map(eachindex(IndexLinear(), x.p)) do i
        Symbol(:p, _subscript(i)) => x.p[i]
    end

    defaults = Dict(vcat(default_vars, default_params))

    return SymbolCache(
        first.(default_vars),
        first.(default_params),
        :t;
        defaults
    )
end

# Write `values` into `res` starting at `index` and return the next free index.
# Only `setindex!` is required, so Zygote's mutation `Buffer` is a valid `res`.
function write_values!(res, index, values)
    for value in values
        res[index] = value
        index += 1
    end
    return index
end

"""
$(TYPEDEF)

Supertype of callables that read the parameter vector, such as a neural network
whose weights are parameters. In [`Assignments`](@ref) formulas and observation and
noise expressions, a call `f(args...)` whose function `f` is a `ParameterFunction`
evaluates as `f(p, args...)` with the current parameter vector `p`. Subtypes
implement [`parameter_dependencies`](@ref), so sparsity patterns include the
parameters they read. Trajectory expressions do not support them.
"""
abstract type ParameterFunction end

"""
    parameter_dependencies(f::ParameterFunction) -> AbstractVector{Int}

The indices of the parameters that `f` reads from the parameter vector.
"""
function parameter_dependencies end

# Insert the parameter vector `p` before the arguments of a ParameterFunction call.
function parameter_function_call(head::ParameterFunction, p, args)
    return Expr(:call, head, p, args...)
end

# Unique symbol whose `indexof(sys, sym)` equals `index`. Construction-time lookup.
function index_symbol(sys, symbols, index, indexof)
    return only(filter(sym -> indexof(sys, sym) == index, symbols))
end
