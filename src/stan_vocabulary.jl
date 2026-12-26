# The Stan backend's vocabulary, as backend-neutral and RK code meets it.
#
# StanBlocks is the Stan backend's package, and BRM is making it a weak
# dependency (snag `stanblocks-and-b-0e9cf921`, user pick `079l8hv`): an
# environment that only uses RKBRMI should not carry it. Code outside the
# Stan backend therefore never names StanBlocks. It asks the functions below.
# Each fallback here gives the answer for a session without StanBlocks, and
# that answer is exact: with StanBlocks absent, no value is a StanBlocks
# object and no SLIC token is defined. The Stan backend adds the specific
# methods (`sb_vocabulary.jl`), which take over whenever StanBlocks is loaded.
#
# Code that plans or lowers an RK model asks through a wrapper: `_brm_stan_token`
# calls `_brm_stan_token_loaded`, and the Stan backend adds its method to the
# latter. A direct call would make Julia compile the caller for the fallback and
# discard it, with everything that calls it, once StanBlocks adds the method.
# `Base.invokelatest` looks the method up at the call instead, so the code of
# `RKBRMI` a package image holds stays valid (snag `stored-rkbrmi-co-975ea1d3`,
# test/rk_load_invalidation.jl).

"""
    _brm_stan_token(name::Symbol)

The SLIC binding `StanBlocks.<name>` that an unqualified name in a cell body
falls back to (a family token such as `normal`, a combinator such as
`weighted`, a builtin such as `to_vector`), or `nothing` when StanBlocks
defines no such name or is not loaded.
"""
_brm_stan_token(name) = Base.invokelatest(_brm_stan_token_loaded, name)
_brm_stan_token_loaded(name) = nothing

"""
    _brm_stan_builtin(name::Symbol)

The SLIC builtin `StanBlocks.builtin.<name>` (a Stan function such as
`ode_rk45`), or `nothing`.
"""
_brm_stan_builtin(name) = Base.invokelatest(_brm_stan_builtin_loaded, name)
_brm_stan_builtin_loaded(name) = nothing

"""
    _brm_stan_builtin_ref(name::Symbol)

A `GlobalRef` to the SLIC builtin `name`, for an emitted program that keeps a
legacy Stan spelling. Without StanBlocks there is no such builtin, and the
fallback says what to write instead.
"""
_brm_stan_builtin_ref(name) = Base.invokelatest(_brm_stan_builtin_ref_loaded, name)::GlobalRef
_brm_stan_builtin_ref_loaded(name) = throw(ArgumentError(
    "BRM: `$name` here is Stan's builtin spelling, which needs StanBlocks " *
    "(`using StanBlocks`). Use the Julia spelling instead."))

"""
    _brm_stan_family(callable)

`:normal`, `:student_t`, `:weighted`, `:censored`, `:truncated` or
`:interval_censored` when `callable` is the SLIC family token or combinator of
that name, and `nothing` for any other value.
"""
_brm_stan_family(callable) =
    Base.invokelatest(_brm_stan_family_loaded, callable)::Union{Nothing,Symbol}
_brm_stan_family_loaded(callable) = nothing

"""
    _brm_stan_submodel(value)

Whether `value` is a StanBlocks `@slic` submodel: a `SlicModel`, or the
`SubmodelFn` a named `@slic f(args...)` defines. Without StanBlocks no value
is one.
"""
_brm_stan_submodel(value) = Base.invokelatest(_brm_stan_submodel_loaded, value)::Bool
_brm_stan_submodel_loaded(value) = false

"""
    _brm_stan_value_family_label(callable)

The label of a SLIC value family (`StanBlocks.ValueFamily`, a family
declared with `@lpxf`), or `nothing` for any other value.
"""
_brm_stan_value_family_label(callable) =
    Base.invokelatest(_brm_stan_value_family_label_loaded, callable)
_brm_stan_value_family_label_loaded(callable) = nothing

"""
    _brm_stan_observation_family(callable)

Whether `callable` is a function SLIC samples as a family: a caller's `@lpxf`
family such as `nb_cases`, whose `_rng` companion forward-simulates an omitted
response. `false` for any other value, and always without StanBlocks.
"""
_brm_stan_observation_family(callable) =
    Base.invokelatest(_brm_stan_observation_family_loaded, callable)::Bool
_brm_stan_observation_family_loaded(callable) = false

"""
    _brm_stan_family_support(f, typed_args...)

StanBlocks' support record (`kind`, `type`, `size`, `support`) for a SLIC
family function `f` called with `typed_args`. Only a SLIC family has one,
so without StanBlocks the fallback refuses and names the alternative.
"""
_brm_stan_family_support(f, typed_args...) =
    Base.invokelatest(_brm_stan_family_support_loaded, f, typed_args...)
_brm_stan_family_support_loaded(f, typed_args...) = throw(ArgumentError(
    "BRM: the support of family `$f` is declared by StanBlocks (a SLIC family " *
    "token or an `@lpxf` family). Load StanBlocks (`using StanBlocks`), or " *
    "write the component as a Distributions.jl family."))

"""
    _brm_stan_return_shape(f, args::Tuple; kwargs...)

The size a SLIC callable `f` (a StanBlocks `@deffun` library operator or a
`@defsig`-registered function) returns for these Julia arguments, typed from
its signature with the supplied keywords without running it: `(n,)` for
`vector[n]`, `()` for a scalar, `nothing` when a size is symbolic.
Without StanBlocks no value is a SLIC
callable, so the fallback answers `nothing`.
"""
_brm_stan_return_shape(f, args; kwargs...) = nothing

# A question only the Stan backend's objects can answer. Without StanBlocks
# none of them exists, so the fallback names the missing `using`.
_brm_stan_needed_for(what) = throw(ArgumentError(
    "BRM: $what is read from the Stan backend, which needs StanBlocks " *
    "(`using StanBlocks`)."))

# A compiled Stan model's parameter names and constraining transform, for code
# outside the Stan backend that receives one (the WarmupHMC extension's
# adaptive centering on a StanBlocks `StanTarget`). The answers are
# BridgeStan's; without StanBlocks no such model exists.
_brm_stan_param_unc_names(model) = _brm_stan_needed_for("a compiled Stan model's parameter names")
_brm_stan_param_names(model; kwargs...) = _brm_stan_needed_for("a compiled Stan model's parameter names")
_brm_stan_param_constrain(model, y; kwargs...) = _brm_stan_needed_for("a compiled Stan model's constraining transform")

"""
    _brm_stan_ref(name::Symbol)

A `GlobalRef` to StanBlocks' binding `name` (a SLIC macro such as `@plate`
anchored in generated syntax). Only the Stan backend emits one.
"""
_brm_stan_ref(name) = _brm_stan_needed_for("SLIC syntax")

"""
    brm_stan_submodel(name::Symbol)

BRM's SLIC submodel `name` (`:popefs`, `:ranef_intercept`, …), or a Stan
function only the Stan backend defines, for a consumer that builds its own
`StanBlocks.SlicModel` with them. They are values of BRM's StanBlocks
extension, so this needs `using StanBlocks`. `show(::SBBRMI)` binds the ones a
model's body names this way, in its `BRM submodels:` section.
"""
brm_stan_submodel(name) = throw(ArgumentError(
    "brm_stan_submodel(:$name): BRM's SLIC submodels belong to its StanBlocks " *
    "extension, which needs StanBlocks (`using StanBlocks`)."))
