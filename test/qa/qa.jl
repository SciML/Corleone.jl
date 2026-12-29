using SciMLTesting
using Corleone
using Test

# Load the numerical extensions so ExplicitImports checks their methods too.
# Plotting and ModelingToolkit have separate test environments.
using ComponentArrays, CSV, DataFrames, Distributions, ForwardDiff, HDF5, Lux, NNlib, TransformVariables, YAML, Zygote

@testset "Extensions loaded" begin
    for ext in (
            :CorleoneComponentArraysExtension, :CorleoneDataFramesExtension, :CorleoneDistributionsExtension,
            :CorleoneTablesExtension, :CorleonePEtabFilesExtension, :CorleoneForwardDiffExtension,
            :CorleoneTransformVariablesExtension, :CorleoneZygoteExtension, :CorleoneLuxExtension,
            :CorleoneLuxYAMLExtension, :CorleoneHDF5Extension,
        )
        @test Base.get_extension(Corleone, ext) !== nothing
    end
end

run_qa(
    Corleone;
    ei_kwargs = (;
        # `ADTypes` is reached through `SciMLBase.ADTypes.AbstractADType`; ADTypes
        # is not a direct Corleone dependency, so the access goes via SciMLBase.
        all_qualified_accesses_via_owners = (; ignore = (:ADTypes,)),
        # The Zygote extension implements these private parent-package hooks, and
        # the Tables extension shares the measurement grouping helpers.
        all_explicit_imports_are_public = (;
            ignore = (:is_extension_loaded, :unwrapbuffer, :wrapbuffer, :grouped_rows, :replicate_lanes),
        ),
        # Names still not declared public in their owning modules: Base internals
        # (`AbstractVecOrTuple`, `Splat`), SciMLBase internals (`ADTypes`,
        # `AbstractDEAlgorithm`, `AbstractDEProblem`, `EnsembleAlgorithm`,
        # `get_colorizers`), and SciMLStructures internals (`Tunable`,
        # `canonicalize`, `ArrayRepack`).
        all_qualified_accesses_are_public = (;
            ignore = (
                :ADTypes, :AbstractDEAlgorithm, :AbstractDEProblem,
                :AbstractVecOrTuple, :EnsembleAlgorithm, :Splat, :Tunable,
                :canonicalize, :ArrayRepack, :get_colorizers,
                # Julia's documented metaprogramming entry point lacks a public marker.
                :eval,
                # SII timeseries dispatch hook, not declared public upstream.
                :parameter_values_at_time,
                # Tables' documented table check is not declared public.
                :istable,
                # Julia's documented error-hint hook is not declared public.
                :Experimental, :register_error_hint,
                # CSV's and YAML's documented readers are not declared public.
                :File, :load_file,
                # HDF5's documented group and dataset types are not declared public.
                :Group, :Dataset,
                # Zygote's documented mutation buffer is not declared public.
                :Buffer,
                # Corleone's own internals. The extensions exist to add methods to
                # these, which is only expressible as a qualified access into the
                # parent package; they are internal hooks, not user API.
                :AbstractCorleoneFunctionWrapper, :get_number_of_shooting_constraints,
                :in_domain,
                :retrieve_symbol_cache, :shooting_constraints!, :to_vec,
                :wrap_functions, :replace_parameter_fields, :expression_symbol_name,
                :sparse_constraint_options, :constraint_sparsity, :sparsity_indices,
                :sparse_hessian_options, :lagrangian_sparsity, :optimization_lagrangian,
                :natural_value, :internal_value, :log_jacobian,
                :observe, # Observation sampling shared with the DataFrames extension.
                :validate_transform, :log_density, :validate_prior,
                # TransformVariables' abstract scalar transform type is not declared public.
                :ScalarTransform,
                # Symbolics/SymbolicUtils term-rewriting internals used to normalize
                # MTK constraints and read symbolic defaults; no public spelling.
                :Code, :canonical_form, :getdefaultval,
                # Makie's recipe hooks, which every plot recipe must implement even
                # though they are not declared `public`.
                :plotsym, :plottype,
                # Corleone's DAE pullback hooks, which the ForwardDiff extension specializes
                # (dispatch on a `Val` trait); internal, like the hooks above.
                :DENSE_SEGMENT_JACOBIAN_MAX, :dense_segment_jacobian, :segment_pullback,
                # ForwardDiff's documented entry point, not declared `public` upstream.
                :jacobian,
            ),
        ),
    ),
)
