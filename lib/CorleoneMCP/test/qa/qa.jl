using SciMLTesting
using CorleoneMCP
using Test

run_qa(
    CorleoneMCP;
    ei_kwargs = (;
        # Ipopt's MOI optimizer type and the file-descriptor duplication that keeps
        # the protocol stream separate from redirected stdout.
        all_qualified_accesses_are_public = (; ignore = (:Optimizer, :dup)),
        # Established symbolic indexing API used to read design weights over time.
        all_explicit_imports_are_public = (; ignore = (:parameter_values_at_time,)),
    ),
)
