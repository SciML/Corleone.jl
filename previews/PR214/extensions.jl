# # [Extensions](@id extensions_api)
#
# Corleone and its sublibraries add methods when optional packages are loaded,
# through package extensions. This page collects their docstrings; it is rendered
# with the extensions loaded, so the documentation build itself does not need
# their packages. The [API reference](@ref core_api) documents the core methods.
#
# To document a new extension here, load its trigger packages below.

using Corleone, CorleoneOED, CorleoneInverse #hide
import ModelingToolkit, CairoMakie, Distributions, TransformVariables #hide
include(joinpath(pkgdir(Corleone), "docs", "manual", "extensions", "docstrings.jl")) #hide
extension_docstrings(Corleone, CorleoneOED, CorleoneInverse) #hide
