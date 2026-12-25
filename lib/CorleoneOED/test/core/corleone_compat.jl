using CorleoneOED
using Test

@testset "Corleone compat requires 2.4 names" begin
    project_toml = joinpath(pkgdir(CorleoneOED), "Project.toml")
    compat = nothing
    in_compat = false
    for line in eachline(project_toml)
        stripped = strip(line)
        if startswith(stripped, "[")
            in_compat = stripped == "[compat]"
            continue
        end
        if in_compat && startswith(stripped, "Corleone =")
            compat = strip(split(stripped, '='; limit = 2)[2], [' ', '"'])
            break
        end
    end
    @test compat !== nothing
    lower = VersionNumber(first(split(compat, ',')))
    # ParameterBlock, block_indices, and VectorParameter first exist in Corleone 2.4.0.
    @test lower >= v"2.4.0"
end
