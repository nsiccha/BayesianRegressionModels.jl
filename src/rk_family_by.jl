# RKBRMI's `family_by(code, D1, …, DK)` prior (src/family_by.jl; snag
# prior-family-cho-6d86788a, decision 0isrc0g).
#
# The program reads the code by its data name, so one program serves every
# assignment of families. The parameter is declared once, by its law: each
# entry follows the law its code selects, on that law's support met with the
# entry's bounds,
#
#     p_lower = ifelse.(code .== 2, -Inf, 0.0)
#     p[1:n] .~ p_family_by.(code, p_lower, Inf, m, s, m, s)
#
# where `p_family_by` binds `_BRMFamilyByLaw{Tuple{LogNormal,Normal},(2,2),
# (false,false)}`, an RKPPL caller-owned law (rkppl-use §2, "Caller-owned
# sampling RHS definitions"; the RK extension gives its geometry, density and
# draw). An entry builds and scores only the law its code selects, so an
# argument invalid at another law's entry (a Gamma shape at a Normal entry)
# never reaches that law, and no unselected branch enters a gradient. Because
# the declaration is the law, RKPPL draws the prior forward (`rk_prior_draws`).

# The planned law of one scalar parameter or of one declared vector's element.
struct _RKFamilyByLaw
    code::Any                  # how the program reads the code
    per_element::Bool          # whether the code holds one entry per element
    components::Vector{_RKSampledParameter}
    families::Vector{Any}      # each law's Distributions family
    lower::Any                 # each entry's support, as the program reads it
    upper::Any
    drawn::Bool                # whether the law is a distribution (`_rk_family_by_moving`)
end
Base.show(io::IO, law::_RKFamilyByLaw) = print(io, "family_by(", law.code, ", ",
    join((string(c.family, c.args) for c in law.components), ", "), ")")

function _rk_family_by_parameter(name::Symbol, prior::_BRMPreparedExpr, data,
        consts, aliases, parameters, assign_names; elements=nothing)
    prefix = "RK backend"
    parts = _brm_family_by_parts(prior, name; prefix)
    K = length(parts.laws)
    code, value = _rk_family_by_code(name, parts.code, data)
    # One code per element: a declared matrix's codes run column-major.
    value = _brm_family_by_check_code(name, value, K,
        elements === nothing ? nothing : prod(elements); prefix)
    components = _RKSampledParameter[]
    families = Any[]
    lowers, uppers = Any[], Any[]
    drawn = true
    for law in parts.laws
        component = _rk_sampled_parameter(name, law, data, consts, aliases,
            parameters, assign_names; elements)
        push!(components, component)
        base, bounds = _rk_family_by_bounds(law)
        drawn &= !_rk_family_by_moving(component, base, bounds, data, consts)
        base.callable isa Type && base.callable <: Distributions.UnivariateDistribution ||
            error("RK backend: every law of `$name ~ family_by(…)` is a univariate " *
                "Distributions family, got `$(base.callable)`")
        push!(families, base.callable)
        if elements !== nothing
            # Each argument and bound is a number or reads one entry per element.
            foreach(arg -> _rk_vector_prior_arg(arg, name, data, elements), base.args)
            for (side, bound) in pairs(bounds)
                bound === nothing && continue
                (law.callable === truncated ? _rk_truncation_bound : _rk_parameter_bound)(
                    bound, name, side, data, consts, aliases, parameters, assign_names; elements)
            end
        end
        natural = _brm_family_by_natural_support(base, name; prefix)
        # `Uniform(a, b)`: its support is its (literal) arguments.
        natural === nothing && (natural = (Float64(component.args[1]), Float64(component.args[2])))
        lo, hi = _rk_family_by_support(component, natural)
        push!(lowers, lo)
        push!(uppers, hi)
    end
    per_element = value isa AbstractVector
    law = _RKFamilyByLaw(code, per_element, components, families,
        _rk_family_by_select(code, per_element, lowers),
        _rk_family_by_select(code, per_element, uppers), drawn)
    _RKSampledParameter(name, :family_by, (law,), nothing, name)
end

# Whether one law of a `family_by` is a restriction whose mass moves with a
# value of the model. A restriction keeps its law's density on the bounds
# without the normalizer, so the mass it keeps is a factor of the joint density
# on everything its arguments and bounds read. That factor is a constant when
# they read inputs alone, and when the bounds keep one half of a law symmetric
# about a literal location. In every other case drawing the entry from the
# truncated law would change the joint law, so the `family_by` law is then a
# density and no distribution: it supplies no draw, and ReactiveKernelsPPL
# keeps its site fitted with everything it reads (as it does for a
# `restricted` law it reads in the program).
function _rk_family_by_moving(component::_RKSampledParameter, base::_BRMPreparedExpr,
        bounds, data, consts)
    override = component.support_override
    override isa Tuple && first(override) === :restricted || return false
    input(name) = name === :Inf || haskey(data, name) || haskey(consts, name)
    refs = _brm_prepared_references!(Set{Symbol}(), base)
    foreach(bound -> bound === nothing || _brm_prepared_references!(refs, bound), bounds)
    all(input, refs) && return false
    # One half of a symmetric law: the mass is one half whatever the scale.
    base.callable in (Normal, Cauchy, Laplace, Logistic) || return true
    location = isempty(base.args) ? 0.0 : first(base.args)
    location isa Real && isfinite(location) || return true
    _, lower, upper = override
    !((lower == location && upper == Inf) || (lower == -Inf && upper == location))
end

# The code as the program reads it, and its value in this binding: a literal,
# a data name, or an expression over data only. A code read from parameters
# would make the support of the parameter it selects for depend on a draw.
function _rk_family_by_code(name, code, data)
    code isa Real && return (code, code)
    if code isa _BRMPreparedRef
        haskey(data, code.name) || error(
            "RK backend: the `family_by` code of `$name` must be data; `$(code.name)` is not a data field")
        return (code.name, data[code.name])
    end
    value = code isa _BRMPreparedExpr ? _rk_data_only_value(code, data) : nothing
    value === nothing && error(
        "RK backend: the `family_by` code of `$name` must be data or an expression over data only")
    (_rk_lower_assignment_expr(_rk_prior_read_expr(code, data), name), value)
end

# A law's base law and the bounds that wrap it.
function _rk_family_by_bounds(law::_BRMPreparedExpr)
    if law.callable === truncated
        bounds = length(law.args) == 3 ? (; lower=law.args[2], upper=law.args[3]) :
            (; lower=get(law.kwargs, :lower, nothing), upper=get(law.kwargs, :upper, nothing))
        return first(law.args), bounds
    end
    base = _BRMPreparedExpr(law.callable, law.args,
        (; (k => v for (k, v) in pairs(law.kwargs) if !(k in (:lower, :upper)))...))
    base, (; lower=get(law.kwargs, :lower, nothing), upper=get(law.kwargs, :upper, nothing))
end

# The support of one law's entries: its own, narrowed by its bounds.
function _rk_family_by_support(component::_RKSampledParameter, natural)
    override = component.support_override
    override === :positive && return (0.0, Inf)
    override === :interval && return (0.0, 1.0)
    override === nothing && return natural
    _, lo, hi = override
    (_rk_family_by_meet(:max, natural[1], lo), _rk_family_by_meet(:min, natural[2], hi))
end
_rk_family_by_meet(f, natural::Real, bound::Real) = Float64(getfield(Base, f)(natural, bound))
_rk_family_by_meet(f, natural::Real, bound) = isinf(natural) ? bound :
    Expr(:., f, Expr(:tuple, natural, bound))

# Each entry's value from the code: the `k`-th of `values` where the code is `k`.
function _rk_family_by_select(code, per_element::Bool, values)
    all(v -> isequal(v, first(values)), values) && return first(values)
    selected = last(values)
    for k in length(values)-1:-1:1
        selected = per_element ?
            Expr(:., :ifelse, Expr(:tuple, Expr(:call, :.==, code, k), values[k], selected)) :
            Expr(:call, :ifelse, Expr(:call, :(==), code, k), values[k], selected)
    end
    selected
end

# ---- Emission ---------------------------------------------------------------

_rk_is_family_by(parameter::_RKSampledParameter) = parameter.family === :family_by
_rk_is_family_by(parameter::_RKVectorParameter) = parameter.family === :elementwise &&
    _rk_is_family_by(only(parameter.args))

# The law a start value or a reader evaluates: `family_by(code, D1(…), …)`.
function _rk_family_by_spelled_law(law::_RKFamilyByLaw)
    Expr(:call, :family_by, law.code,
        (last(_rk_ast_sampled(c).args) for c in law.components)...)
end

# The declaration of a `family_by` parameter: `extent` is a declared vector's
# length as the program reads it, `nothing` a scalar parameter.
function _rk_ast_family_by!(stmts, bindings, taken, parameter::_RKSampledParameter;
        extent=nothing)
    name, law = parameter.name, only(parameter.args)
    function named(value, stem)
        value isa Real && return value
        binding = _rk_ast_fresh_name(string(name, "_", stem), taken)
        push!(stmts, Expr(:(=), binding, value))
        binding
    end
    lower, upper = named(law.lower, "lower"), named(law.upper, "upper")
    # A declared vector's law reads one code per element, so its draw knows
    # the vector's length.
    code = extent === nothing || law.per_element ? law.code :
        named(Expr(:call, :fill, law.code, extent), "code")
    # The law is bound under the parameter's name, as the program reads it.
    callee = _rk_ast_fresh_name(string(name, "_family_by"), taken)
    push!(bindings, callee => _rk_family_by_law_type(law))
    arguments = Any[code, lower, upper]
    foreach(c -> append!(arguments, c.args), law.components)
    push!(stmts, extent === nothing ?
        Expr(:call, :~, name, Expr(:call, callee, arguments...)) :
        Expr(:call, :.~, Expr(:ref, name, Expr(:call, :(:), 1, extent)),
            Expr(:., callee, Expr(:tuple, arguments...))))
    stmts
end

# The law type of a planned `family_by` law: its families, their arities and
# whether each is normalized over its bounds (`truncated`, and the half and
# unit-interval laws `_rk_ast_sampled` writes for one) or restricted to them.
# A law that is no distribution (`_rk_family_by_moving`) is the density type.
function _rk_family_by_law_type(law::_RKFamilyByLaw)
    normalized(c) = c.support_override in (:positive, :interval) ||
        c.support_override isa Tuple && first(c.support_override) === :truncated
    (law.drawn ? _BRMFamilyByLaw : _BRMFamilyByDensity){Tuple{law.families...},
        Tuple(length(c.args) for c in law.components),
        Tuple(normalized(c) for c in law.components)}
end

# `_BRMFamilyByLaw{Fs,Ar,Nm}(code, lower, upper, args...)`: the law of one
# entry, or of a declared vector's entries when an argument holds one value per
# entry. Law `k` is `Fs.parameters[k]` of the next `Ar[k]` arguments, on the
# entry's support `[lower, upper]`, normalized there when `Nm[k]`. A support is
# the selected law's own met with its bounds, and a law takes bounds either
# from the whole `family_by` or from itself (`_brm_family_by_parts`), so
# normalizing over the entry's support is normalizing over the law's bounds.
struct _BRMFamilyByLaw{Fs<:Tuple,Ar,Nm,A<:Tuple} <: Distributions.ContinuousUnivariateDistribution
    args::A
end
(::Type{_BRMFamilyByLaw{Fs,Ar,Nm}})(args...) where {Fs,Ar,Nm} =
    _BRMFamilyByLaw{Fs,Ar,Nm,typeof(args)}(args)

# The same law where one of its restrictions keeps a mass that moves with a
# value of the model (`_rk_family_by_moving`): the same density and geometry,
# and no distribution, so it is no `Distributions` law and has no draw.
struct _BRMFamilyByDensity{Fs<:Tuple,Ar,Nm,A<:Tuple}
    args::A
end
(::Type{_BRMFamilyByDensity{Fs,Ar,Nm}})(args...) where {Fs,Ar,Nm} =
    _BRMFamilyByDensity{Fs,Ar,Nm,typeof(args)}(args)

# `f(law, normalized)` for the law `code` selects; no other law is built.
@generated function _brm_family_by_apply(f, ::Type{Fs}, ::Val{Ar}, ::Val{Nm}, code,
        args...) where {Fs,Ar,Nm}
    offsets = cumsum((0, Ar...))
    K = length(Fs.parameters)
    branch = :(throw(ArgumentError(string("family_by: the code is ", code, ", outside 1:", $K))))
    for k in K:-1:1
        law = Expr(:call, Fs.parameters[k], (:(args[$(offsets[k] + j)]) for j in 1:Ar[k])...)
        branch = :(code == $k ? f($law, $(Nm[k])) : $branch)
    end
    branch
end

function _brm_family_by_logpdf(::Type{_BRMFamilyByLaw{Fs,Ar,Nm}}, x::Real, code, lower, upper,
        args...) where {Fs,Ar,Nm}
    lower <= x <= upper || return oftype(float(x), -Inf)
    _brm_family_by_apply(Fs, Val(Ar), Val(Nm), code, args...) do law, normalized
        normalized ? logpdf(truncated(law, lower, upper), x) : logpdf(law, x)
    end
end
_brm_family_by_rand(rng, ::Type{_BRMFamilyByLaw{Fs,Ar,Nm}}, code, lower, upper,
        args...) where {Fs,Ar,Nm} =
    _brm_family_by_apply((law, _) -> rand(rng, truncated(law, lower, upper)),
        Fs, Val(Ar), Val(Nm), code, args...)

_brm_family_by_kind(::_BRMFamilyByLaw{Fs,Ar,Nm}) where {Fs,Ar,Nm} = _BRMFamilyByLaw{Fs,Ar,Nm}
_brm_family_by_kind(::_BRMFamilyByDensity{Fs,Ar,Nm}) where {Fs,Ar,Nm} = _BRMFamilyByLaw{Fs,Ar,Nm}
_brm_family_by_logpdf(d::Union{_BRMFamilyByLaw,_BRMFamilyByDensity}, x::Real) =
    _brm_family_by_logpdf(_brm_family_by_kind(d), x, d.args...)
Distributions.logpdf(d::_BRMFamilyByLaw, x::Real) = _brm_family_by_logpdf(d, x)
# The log density of a declared vector's entries, each read at its own index.
function _brm_family_by_logpdf(d::Union{_BRMFamilyByLaw,_BRMFamilyByDensity}, x::AbstractArray)
    _brm_shares_check_lengths(d.args, x)
    kind, result = _brm_family_by_kind(d), zero(eltype(x))
    for j in eachindex(x)
        result += _brm_family_by_logpdf(kind, x[j], _brm_shares_entries(d.args, j)...)
    end
    result
end
# One entry, or a declared vector's entries when an argument holds one per entry.
function _brm_family_by_draw(rng, d::_BRMFamilyByLaw)
    kind = _brm_family_by_kind(d)
    n = maximum(a -> a isa AbstractArray ? length(a) : 0, d.args)
    n == 0 && return _brm_family_by_rand(rng, kind, d.args...)
    [_brm_family_by_rand(rng, kind, _brm_shares_entries(d.args, j)...) for j in 1:n]
end
Base.rand(rng::Random.AbstractRNG, d::_BRMFamilyByLaw) = _brm_family_by_draw(rng, d)

# An entry's value from its unconstrained coordinate on the support
# `[lower, upper]`, read at run time: Stan's transform for those bounds.
@_brm_source _brm_family_by_value(u, lower, upper) = isfinite(lower) ?
    (isfinite(upper) ? lower + (upper - lower) * logistic(u) : lower + exp(u)) :
    (isfinite(upper) ? upper - exp(u) : u)
@_brm_source _brm_family_by_free(x, lower, upper) = isfinite(lower) ?
    (isfinite(upper) ? logit((x - lower) / (upper - lower)) : log(x - lower)) :
    (isfinite(upper) ? log(upper - x) : x)
@_brm_source _brm_family_by_logjac(u, lower, upper) = isfinite(lower) ?
    (isfinite(upper) ? log(upper - lower) - log1pexp(-u) - log1pexp(u) : u) :
    (isfinite(upper) ? u : zero(u))

# ---- Responses ----------------------------------------------------------------

# Both RK extensions need the same check and the same function identities,
# whichever extension loads first. The native methods in rk_distribution_graphs.jl
# raise a NumericalFailure. FlatPPL has no exceptions.
@_brm_source _valid_nb2_parameter(x) = isfinite(x) && x > zero(x)
function _rk_nb2_mu end
function _rk_nb2_phi end

# The RK extension can supply the same density as an explicit kernel graph.
_rk_family_by_response_source!(defs, bindings, entry, ports, laws, kind, weight) = nothing

# One column can leave a different side open on every row. Keep the two
# endpoints until the score is requested. Distributions' four constructors
# return different types, but each branch below returns just a number.
struct _RKFamilyByTruncated{S<:Distributions.ValueSupport,D<:Distributions.UnivariateDistribution{S},L,U} <:
        Distributions.UnivariateDistribution{S}
    base::D
    lower::L
    upper::U
end
_rk_family_by_truncated(d, lo, hi) = _RKFamilyByTruncated(d, lo, hi)
# Two truncations condition the same base law on the intersection.
function _rk_family_by_truncated(d::_RKFamilyByTruncated, lo, hi)
    meet(f, a, b) = a === nothing ? b : b === nothing ? a : f(a, b)
    _RKFamilyByTruncated(d.base, meet(max, d.lower, lo), meet(min, d.upper, hi))
end

# No CDF at infinity enters the reverse pass. At the first count, subtracting
# its mass from its CDF would likewise differentiate log(0). An inclusive
# bound there keeps the entire support.
function _rk_family_by_truncated_score(f, law, x)
    d, lo, hi = law.base, law.lower, law.upper
    discrete = d isa Distributions.DiscreteUnivariateDistribution
    open_above = hi === nothing || hi == Inf || (discrete && hi >= maximum(d))
    if lo === nothing || lo == -Inf || (discrete && lo <= minimum(d))
        return open_above ? f(d, x) : f(truncated(d, nothing, hi), x)
    end
    open_above ? f(truncated(d, lo, nothing), x) : f(truncated(d, lo, hi), x)
end
for f in (:logpdf, :cdf, :ccdf, :logcdf, :logccdf)
    @eval Distributions.$f(d::_RKFamilyByTruncated, x::Real) =
        _rk_family_by_truncated_score(Distributions.$f, d, x)
end
# This implements the same law. Keep the constructor's name in saved programs.
_rk_callable_binding_name(::typeof(_rk_family_by_truncated)) = :truncated

# Distributions' default discrete CDF rounds its argument to Int and calls
# cdf again. Without a method for that integer the first score would recurse.
function _rk_check_family_by_cdf(name, k, law)
    while law isa _BRMPreparedExpr && law.callable in (truncated, censored)
        law = first(law.args)
    end
    law isa _BRMPreparedExpr || return
    F = law.callable
    F isa Type && F <: Distributions.UnivariateDistribution || return
    discrete = Distributions.DiscreteUnivariateDistribution
    available = F <: discrete ?
        which(cdf, (F, Int)) !== which(cdf, (discrete, Real)) :
        hasmethod(cdf, Tuple{F,Float64})
    available || error("RK backend: bounded law $k of `$name ~ family_by(…)` " *
        "needs a CDF. `$F` has none.")
end

# `y ~ family_by(code, D1(…), …, DK(…))`: every row observed by the law its
# code selects, as one observation of the response through a density the
# program defines,
#
#     @kernel function y_family_by_logdensity(value, code, weight, law_1_1, law_2_1, law_2_2)
#         code == 1 ? weight * logpdf(Poisson(law_1_1), value) :
#             weight * logpdf(NegativeBinomial2(law_2_1, law_2_2), value)
#     end
#     y .~ LogDensity.(y_family_by_logdensity, model_type, w, mu, mu, phi)
#
# The extension replaces the constructor scores, bounds included, by public
# distribution graph endpoints when all laws provide them. Each row scores only its own law,
# so an argument a law may not
# take at a row it does not own (a Gamma shape on a Normal row) is never
# read there, and the gradient is the selected law's. The response keeps its
# rows in order: pointwise densities and held-out rows read it as any other
# response, and a per-subject response observes each cell this way
# (`_rk_observation_statement`). A `weighted` power likelihood scales the
# row's density; a `truncated`, `censored` or `interval_censored` bound wraps
# the row's law, as for any response.
function _rk_family_by_observation!(defs, bindings, taken, observation,
        distribution::_BRMPreparedExpr, modifier)
    name = observation.name
    isempty(distribution.kwargs) && length(distribution.args) >= 2 || error(
        "RK backend: response `$name ~ family_by(code, D1, D2, …)` takes a code and its laws")
    # `Base.tail` and a loop rather than `[2:end]` on values of unknown type:
    # packages add `lastindex` methods, which would drop this function's cached
    # code and its callers'.
    code, laws = first(distribution.args), Base.tail(distribution.args)
    ports, actuals = Symbol[], Any[]
    function port!(stem, argument)
        formal = Symbol(stem)
        push!(ports, formal)
        push!(actuals, _rk_value_expr!(bindings, argument, taken))
        formal
    end
    function bound!(callable, stem)
        binding = _rk_ast_fresh_name(string("brm_", stem), taken)
        push!(bindings, binding => callable)
        binding
    end
    code_port = port!(:code, code)
    weight = observation.weight === nothing ? nothing : port!(:weight, observation.weight)
    kind = modifier === nothing ? nothing : modifier.kind
    kind in (nothing, :truncated, :censored, :interval_censored) || error(
        "RK backend: response `$name ~ family_by(…)` takes `truncated`, `censored` or " *
        "`interval_censored`, not `$kind`")
    lower = kind === nothing || modifier.lower === nothing ? nothing :
        port!(:lower, _brm_prepare_expr(modifier.lower))
    upper = kind === nothing || modifier.upper === nothing ? nothing :
        port!(:upper, _brm_prepare_expr(modifier.upper))
    logpdf_name = bound!(Distributions.logpdf, "logpdf")
    wrap = kind === :truncated ? bound!(_rk_family_by_truncated, "truncated") :
        kind === :censored ? bound!(Distributions.censored, "censored") :
        kind === :interval_censored ? bound!(Distributions.logdiffcdf, "logdiffcdf") : nothing
    # A law's argument that is itself a law (the `TDist(nu)` of
    # `LocationScale(m, s, TDist(nu))`, the `Normal(m, s)` of
    # `truncated(Normal(m, s), lo, hi)`) is built in the function too; every
    # other argument is a port of the row.
    function law!(law, stem)
        law = _rk_family_by_positional_bounds(law)
        isempty(law.kwargs) || error(
            "RK backend: response `$name ~ family_by(…)`: write `$(law.callable)`'s " *
            "arguments positionally")
        law.callable in (truncated, censored) && length(law.args) == 3 &&
            _brm_refuse_empty_bounds(law.args[2], law.args[3],
                "RK backend: response `$name ~ family_by(…)` `$(law.callable)`")
        arguments = map(enumerate(law.args)) do (j, arg)
            _rk_family_by_nested_law(arg) ? law!(arg, "$(stem)_$j") :
                (value = port!("$(stem)_$j", arg); (value, value))
        end
        constructor = law.callable === truncated ? _rk_family_by_truncated : law.callable
        call = Expr(:call, _rk_value_callee!(bindings, constructor, taken), first.(arguments)...)
        call, (constructor=law.callable, arguments=Tuple(last.(arguments)))
    end
    graph_laws = Any[]
    terms = map(enumerate(laws)) do (k, law)
        law isa _BRMPreparedExpr || error(
            "RK backend: law $k of response `$name ~ family_by(…)` must be a distribution call")
        if kind !== nothing || law.callable in (truncated, censored)
            _rk_check_family_by_cdf(name, k, law)
        end
        law_call, graph_law = law!(law, "law_$k")
        push!(graph_laws, graph_law)
        density = if kind === :interval_censored
            # The response is the interval's lower end: the mass on (value, upper].
            Expr(:call, wrap, law_call, upper, :value)
        else
            kind === nothing || (law_call = Expr(:call, wrap, law_call,
                something(lower, -Inf), something(upper, Inf)))
            Expr(:call, logpdf_name, law_call, :value)
        end
        weight === nothing ? density : Expr(:call, :*, weight, density)
    end
    body = last(terms)
    for k in length(terms)-1:-1:1
        body = Expr(:if, Expr(:call, :(==), code_port, k), terms[k], body)
    end
    density = _rk_ast_fresh_name(string(name, "_family_by_logdensity"), taken)
    if _rk_family_by_response_source!(defs, bindings, density, ports,
            Tuple(graph_laws), kind, weight) === nothing
        # Preserve the native constructor path for laws without a graph mapping.
        push!(defs, Expr(:function, Expr(:call, density, :value, ports...), Expr(:block, body)))
    end
    _rk_ast_dotted(:LogDensity, density, actuals...)
end

# `truncated(D; lower, upper)` with its bounds by position.
_rk_family_by_positional_bounds(law) =
    law.callable in (truncated, censored) && length(law.args) == 1 && !isempty(law.kwargs) &&
    all(in((:lower, :upper)), keys(law.kwargs)) ? _BRMPreparedExpr(law.callable,
        (only(law.args), get(law.kwargs, :lower, nothing), get(law.kwargs, :upper, nothing)),
        (;)) : law

_rk_family_by_nested_law(arg) = arg isa _BRMPreparedExpr && (arg.callable isa Type &&
    arg.callable <: Distribution || arg.callable in (truncated, censored))

# In a `@plate` cell, `y[i] ~ family_by(code[i], D1(…), …, DK(…))` observes
# the response the same way. The cell computes the code and each law's
# argument values, as it computes any law's (`_rk_kernel_observation_distribution`
# reads them back); `shape` keeps the laws, each a constructor and its
# arguments, `nothing` for a value the cell computes. A `truncated` or
# `censored` law is one over its base law and bounds, `:open` for a side without
# one.
function _rk_kernel_family_by_values(scope, values, kernel)
    length(values) >= 2 && !any(v -> Meta.isexpr(v, (:parameters, :kw)), values) || error(
        "RK backend: kernel `$kernel` `family_by(code, D1, D2, …)` takes a code and " *
        "its laws, positionally")
    leaves = Any[first(values)]
    bound(value) = value === nothing ? :open : (push!(leaves, value); nothing)
    function node(law, top)
        law = _brm_cell_base_call(law)
        kind = top && Meta.isexpr(law, :call) ? _rk_kernel_bounded_kind(
            _rk_kernel_observation_callee(scope, law, kernel)) : nothing
        if kind in (:truncated, :censored)
            base, sides = _rk_kernel_observation_law(scope, law, kernel)
            return (kind === :truncated ? truncated : censored,
                (node(base, true), bound(sides.lower), bound(sides.upper)))
        end
        Meta.isexpr(law, :call) && !any(v -> Meta.isexpr(v, (:parameters, :kw)), law.args) ||
            error("RK backend: kernel `$kernel` `family_by` law `$law` must be a " *
                  "distribution call with positional arguments")
        callable = top ? _rk_kernel_observation_family(scope, law, kernel) :
            _rk_kernel_binding(scope, first(law.args))
        callable === family_by && error(
            "RK backend: kernel `$kernel` `family_by` laws cannot themselves be `family_by`")
        (callable, Tuple(_rk_kernel_family_by_law(scope, arg) ? node(arg, false) :
            (push!(leaves, arg); nothing) for arg in law.args[2:end]))
    end
    shape = Tuple(node(law, true) for law in values[2:end])
    (; values=Tuple(leaves), shape)
end

# A cell value written as a law call (`TDist(nu)`): its head binds a
# distribution type. Anything else is a value the cell computes.
function _rk_kernel_family_by_law(scope, arg)
    arg = _brm_cell_base_call(arg)
    Meta.isexpr(arg, :call) || return false
    head = first(arg.args)
    head isa Symbol || head isa GlobalRef || Meta.isexpr(head, :.) || return false
    bound = _sb_cell_binding(scope, head)
    bound isa Type && bound <: Distribution
end

# The observation a cell's `family_by` reads, from its computed values.
function _rk_kernel_family_by_distribution(shape, arguments)
    position = 0
    take() = arguments[position += 1]
    build(node) = node === nothing ? take() : node === :open ? nothing :
        _BRMPreparedExpr(first(node), Tuple(build(child) for child in last(node)), (;))
    code = take()
    laws = Tuple(build(law) for law in shape)
    position == length(arguments) || error(
        "RK backend: a cell's `family_by` read $position of its $(length(arguments)) values")
    _BRMPreparedExpr(family_by, (code, laws...), (;))
end

# Validate before the plate emits its argument arrays. A scalar cell emits a
# fresh name even for a direct read of code[i]. Only the input has data here.
function _rk_check_cell_family_by(kernel, observation, response, data)
    columns = Dict{Symbol,Any}()
    arguments = map(observation.arguments, observation.argument_names) do arg, output
        arg isa Real && return arg
        arg isa Symbol || return _BRMPreparedRef(output, :whole)
        i = findfirst(==(arg), kernel.params)
        if i === nothing
            # A local computed in the cell can shadow a column of the same name.
            isempty(_rk_kernel_value_slice(kernel, arg).body) || return _BRMPreparedRef(output, :whole)
            haskey(data, arg) && (columns[arg] = data[arg])
            return _BRMPreparedRef(arg, :whole)
        end
        input = kernel.inputs[i]
        source = input.source
        if haskey(kernel.columns, source)
            raw = kernel.columns[source]
            columns[source] = input.kind === :gather ?
                _brm_gather_cells(raw, kernel.columns[input.rows]) : raw
        end
        _BRMPreparedRef(source, :whole)
    end
    law = _rk_kernel_family_by_distribution(observation.family_by, arguments)
    _rk_check_family_by_response(observation.source, law, response, columns)
end

# Codes select a law per row, per cell or for the whole response. A column
# can be an endpoint of one law and contain meaningless values on other rows.
function _rk_check_family_by_response(name, distribution, response, columns)
    length(distribution.args) >= 2 || error(
        "RK backend: response `$name ~ family_by(code, D1, D2, …)` takes a code and its laws")
    code, laws = first(distribution.args), Base.tail(distribution.args)
    K = length(laws)
    # A code computed from data is checked at its value, as a prior's is; one
    # that reads a parameter is refused, since it would not be data.
    value = code isa _BRMPreparedRef ? get(columns, code.name, nothing) :
        code isa _BRMPreparedExpr ? _rk_data_only_value(code, columns) : code
    value === nothing && error(
        "RK backend: the `family_by` code of `$name` must be integer data: a data name, " *
        "an expression over data only, or in a `@plate` cell a data column read per " *
        "cell (`code[i]`); got `$(code isa _BRMPreparedRef ? code.name : code)`")
    if value isa AbstractVector && !isempty(value) && first(value) isa AbstractVector
        response isa _BRMAbsentResponse ||
            response isa AbstractVector && length(response) == length(value) &&
            all(((c, y),) -> y isa AbstractVector && length(c) == length(y), zip(value, response)) ||
            error("RK backend: the `family_by` code of `$name` must have one entry per " *
                  "row of each of its cells")
        _brm_family_by_check_code(name, reduce(vcat, value), K,
            sum(length, value); prefix="RK backend")
    else
        axis = response isa _BRMAbsentResponse ? value : something(response, value)
        _brm_family_by_check_code(name, value, K, value isa AbstractVector ? length(axis) : nothing;
            prefix="RK backend")
    end
    response isa _BRMAbsentResponse && return
    for (k, component) in enumerate(laws)
        component isa _BRMPreparedExpr || continue
        law = _rk_family_by_positional_bounds(component)
        law.callable in (truncated, censored) && length(law.args) == 3 || continue
        _, lo, hi = law.args
        for (side, bound, open) in ((:lower, lo, -Inf), (:upper, hi, Inf))
            bound isa _BRMPreparedRef || continue
            column = get(columns, bound.name, nothing)
            column === nothing && continue
            _rk_check_family_by_bound(name, k, value, response, bound.name, column, side, open)
        end
    end
    nothing
end

_rk_family_by_at(x, i) = x isa AbstractVector ? x[i] : x
function _rk_check_family_by_bound(name, k, codes, response, key, column, side, open)
    prefix = "RK backend: law $k of `$name ~ family_by(…)` $side bound `$key`"
    response isa AbstractVector || return
    column isa AbstractVector && length(column) != length(response) &&
        error("$prefix must have one entry per row or cell")
    for i in eachindex(response)
        code = _rk_family_by_at(codes, i)
        limit = _rk_family_by_at(column, i)
        y = response[i]
        rows = y isa AbstractVector ? length(y) : 1
        limit isa AbstractVector && length(limit) != rows &&
            error("$prefix must have one entry per row in cell $i")
        for j in 1:rows
            _rk_family_by_at(code, j) == k || continue
            x = _rk_family_by_at(limit, j)
            x isa Real && (isfinite(x) || x == open) && continue
            location = y isa AbstractVector ? "cell $i, row $j" : "row $i"
            error("$prefix in $location is `$x`. Expected a finite value or `$open` for an open side")
        end
    end
end
