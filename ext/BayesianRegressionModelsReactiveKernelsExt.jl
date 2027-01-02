module BayesianRegressionModelsReactiveKernelsExt

using BayesianRegressionModels
using LogDensityProblems
import Random
using ReactiveKernels
using ReactiveKernelsPPL
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using PrecompileTools: @compile_workload

const BRM = BayesianRegressionModels

include("rk_distribution_statistics.jl")
include("rk_distribution_graphs.jl")
include("rk_hidden_markov.jl")
include("rk_statistical_gp.jl")
include("rk_gmrf.jl")

# The `@_brm_source` definitions (src/traceable_definitions.jl), by function:
# each method's signature and its source. The provider hands a source to RK's
# `jax_source` and `cpp_source` (0.1.601 and later) when the call's argument
# types select that method natively, and answers `nothing` otherwise.
const _BRM_SOURCES = IdDict{Any,Vector{Pair{Any,ReactiveKernels.TraceableSource}}}()
for (def, signature, mod) in BRM._BRM_SOURCE_DEFINITIONS
    positional, keywords = BRM._brm_source_formals(def)
    names = Tuple(f isa Symbol ? f : f.args[1] for f in positional)
    push!(get!(Vector{Pair{Any,ReactiveKernels.TraceableSource}}, _BRM_SOURCES,
               signature.parameters[1].instance),
          signature => ReactiveKernels.TraceableSource(names, def.args[2], mod; keywords))
end
# The exporters understand DomainError, not the native sampler's exception.
for (check, name) in ((_rk_nb2_mu, "mu"), (_rk_nb2_phi, "phi"))
    message = "NegativeBinomial2: $name must be finite and positive"
    body = quote
        _valid_nb2_parameter(x) || throw(DomainError(x, $message))
        x
    end
    push!(get!(Vector{Pair{Any,ReactiveKernels.TraceableSource}}, _BRM_SOURCES, check),
          Tuple{typeof(check),Any} => ReactiveKernels.TraceableSource((:x,), body, @__MODULE__))
end
# `_brm_log_besselix` translates as RK's own `rk_logbesselix` (ReactiveKernels
# 0.1.613): `log(besselix(nu, x))`, finite where `besselix` underflows, with
# derivatives on native, JAX and C++. BRM's series has a data-dependent `while`
# loop, which JAX's reverse mode cannot differentiate. The order is passed as a
# float: RK 0.1.613's C++ refuses `rk_logbesselix` of an integer order
# ("loggamma requires a floating point operand"), and the periodic harmonics
# are integers.
push!(get!(Vector{Pair{Any,ReactiveKernels.TraceableSource}}, _BRM_SOURCES,
           BRM._brm_log_besselix),
      Tuple{typeof(BRM._brm_log_besselix),Real,Real} =>
          ReactiveKernels.TraceableSource((:nu, :x),
              :(ReactiveKernels.rk_logbesselix(nu + 0.0, x)), @__MODULE__))
function _brm_source_provider(f, argument_types)
    entries = get(_BRM_SOURCES, f, nothing)
    entries === nothing && return nothing
    hasmethod(f, argument_types) || return nothing
    method = which(f, argument_types)
    for (signature, source) in entries
        method.sig == signature &&
            length(source.argument_names) == length(argument_types.parameters) &&
            return source
    end
    nothing
end

# RK's own delay laws as values (`KernelObjectValue`, RKPPL 0.1.393): in a
# hand-written `@rkppl` model, `LogNormal(mu, sigma)`, `Gamma(k, θ)` and
# `Weibull(k, λ)` pass `KernelObjectValue`s rather than `Distributions` structs.
# `Gamma(k, θ)` lowers to the named binding `gamma(; shape = k, scale = θ)`,
# while positional `gamma(shape, rate)` carries `(:shape, :rate)`. Each method
# validates its keywords natively, forwards to `_cd_pmf_<family>`, and registers
# its `TraceableSource` with keyword formals (RK >= 0.1.605) so `jax_source` and
# `cpp_source` translate keyword calls directly.
const _RK_LOGNORMAL_LAW = ReactiveKernels.KernelObjectValue{
    typeof(DistributionKernelSources.lognormal),<:NamedTuple{(:location,:scale)}}
const _RK_GAMMA_SCALE_LAW = ReactiveKernels.KernelObjectValue{
    typeof(DistributionKernelSources.gamma),<:NamedTuple{(:shape,:scale)}}
const _RK_GAMMA_RATE_LAW = ReactiveKernels.KernelObjectValue{
    typeof(DistributionKernelSources.gamma),<:NamedTuple{(:shape,:rate)}}
const _RK_WEIBULL_LAW = ReactiveKernels.KernelObjectValue{
    typeof(DistributionKernelSources.weibull),<:NamedTuple{(:k,:theta)}}
const _CD_PMF_KEYWORDS = (
    :D,
    :(primary_window = 1),
    :(drop_zero = false),
    :(normalise = true),
    :(shift = 0),
)
for (T, fn, a, b) in (
    (_RK_LOGNORMAL_LAW, :_cd_pmf_lognormal, :(d.location), :(d.scale)),
    (_RK_GAMMA_SCALE_LAW, :_cd_pmf_gamma, :(d.shape), :(d.scale)),
    (_RK_GAMMA_RATE_LAW, :_cd_pmf_gamma, :(d.shape), :(inv(d.rate))),
    (_RK_WEIBULL_LAW, :_cd_pmf_weibull, :(d.k), :(d.theta)),
)
    body = Expr(:call, fn, :D, :primary_window, :drop_zero, :normalise, :shift, a, b)
    @eval function BRM.censored_pmf(d::$T; D, primary_window=1, drop_zero=false,
                                    normalise=true, shift=0)
        BRM._cd_pmf_check(D, primary_window, drop_zero, shift)
        BRM.$fn(D, primary_window, drop_zero, normalise, shift, $a, $b)
    end
    push!(get!(Vector{Pair{Any,ReactiveKernels.TraceableSource}}, _BRM_SOURCES,
               BRM.censored_pmf),
          which(BRM.censored_pmf, Tuple{T}).sig =>
              ReactiveKernels.TraceableSource((:d,), body, BRM; keywords=_CD_PMF_KEYWORDS))
end

__init__() = ReactiveKernels.register_source_provider!(_brm_source_provider)

# Stan builtins a kernel cell calls, bound to their Julia equivalents. Stan's
# conversions between vectors and one-dimensional arrays flatten column-major,
# as `vec` does. Its ODE solvers run RK's native bridges, which return the
# solution with one row per output time and one column per state, so
# `sol[i, k]` and `sol[:, k]` read as in Stan. The untolerated forms take
# Stan's defaults. Each bridge needs its solver package loaded with SciMLBase
# and SciMLSensitivity (reactivekernels-use §4g).
BRM._rk_kernel_stan_builtin(solve::BRM._BRMCellODE) = BRM._brm_ode_bridge(solve)
BRM._rk_kernel_function_arguments(::BRM._BRMCellODE) = (1,)
# Stan's builtin spellings of these (`to_vector`, `ode_rk45`, …) are mapped by
# BayesianRegressionModelsReactiveKernelsStanBlocksExt, which loads with StanBlocks.

# `T::shares(total) ~ Law(…)` in a `@plate` cell (src/cell_total_coordinates.jl)
# is one joint latent per cell, `T[i] ~ _BRMShares{Law}(n, total, args…)`: its
# `n - 1` packed coordinates are the isometric coordinates of the centred
# `log.(T)` (Stan's simplex coordinates of the shares), mapped by BRM's own
# maps onto positive values summing to `total`. The log-Jacobian is
# `sum(log.(T)) - log(total)`, as on SBBRMI; it reads the total, which may be
# a sampled value. The map and its log-Jacobian are `@kernel` graphs that name
# every argument (the law's take any number), so RKPPL composes them into the
# program and `cpp_source` translates the latent, as for the cell Dirichlet below.
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMShares}, args, shape)
    inputs = (:u, :shape, :n, :total, ntuple(j -> Symbol(:argument_, j), length(args) - 2)...)
    values = GlobalRef(BRM, :_brm_shares_values)
    log_values = GlobalRef(BRM, :_brm_shares_log_values)
    ReactiveKernelsPPL.ParameterGeometry((args[1],), :($(args[1]) - 1); support=:positive,
        constrain=_rk_density_spec(inputs, :($values(u, total))),
        unconstrain=(T, shape, n, total, rest...) -> _brm_shares_unconstrain(T, total),
        logjac=_rk_density_spec(inputs, :(sum($log_values(u, total)) - log(total))))
end

# Values that do not sum to the total are no point of the latent: refused, never
# rescaled.
function _brm_shares_unconstrain(T, total)
    isapprox(sum(T), total; rtol=1e-8) || throw(ArgumentError(
        "a `shares(total)` cell latent's values must sum to its total: they sum " *
        "to $(sum(T)), the total is $total"))
    BRM._brm_shares_coordinates(T)
end

# The law's density at `T`, one entry at a time; inlined, since it reads data
# beside sampled values (rkppl-use §13, "One joint latent per index").
@inline function ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMShares{F}, T) where {F}
    BRM._brm_shares_check_lengths(d.args, T)
    total = zero(eltype(T))
    for k in 1:length(T)
        total += BRM.Distributions.logpdf(F(BRM._brm_shares_entries(d.args, k)...), T[k])
    end
    total
end

# A simplex per cell, `theta ~ Dirichlet(K, a)` (src/cell_total_coordinates.jl):
# `theta[i] ~ _BRMCellDirichlet(K, 1.0, args…)` has the geometry of `shares`
# with the total 1 (log-Jacobian `sum(log.(theta))`) and the Dirichlet's density.
# The map and its log-Jacobian are `@kernel` graphs over BRM's `@_brm_source`
# maps, one per constructor, naming every argument (a splat is an opaque call
# path): RKPPL composes them into the program, so `cpp_source` and `jax_source`
# translate the latent (RKPPL 0.2.78), as they do the density below.
@kernel _brm_symmetric_simplex_values(u, shape, n, total, K, a) = begin
    return BRM._brm_shares_values(u, total)
end
@kernel _brm_simplex_values(u, shape, n, total, alpha) = begin
    return BRM._brm_shares_values(u, total)
end
@kernel _brm_symmetric_simplex_logjac(u, shape, n, total, K, a) = begin
    return sum(BRM._brm_shares_log_values(u, total))
end
@kernel _brm_simplex_logjac(u, shape, n, total, alpha) = begin
    return sum(BRM._brm_shares_log_values(u, total))
end
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMCellDirichlet}, args, shape)
    symmetric = length(args) == 4
    ReactiveKernelsPPL.ParameterGeometry((args[1],), :($(args[1]) - 1); support=:positive,
        constrain=symmetric ? _brm_symmetric_simplex_values : _brm_simplex_values,
        unconstrain=(w, shape, n, total, rest...) -> _brm_simplex_unconstrain(w),
        logjac=symmetric ? _brm_symmetric_simplex_logjac : _brm_simplex_logjac)
end

function _brm_check_cell_simplex(w)
    isapprox(sum(w), 1; rtol=1e-8) && all(>(0), w) || throw(ArgumentError(
        "a `Dirichlet` cell latent's values must be positive and sum to 1: they sum " *
        "to $(sum(w))"))
    w
end
_brm_simplex_unconstrain(w) = BRM._brm_shares_coordinates(_brm_check_cell_simplex(w))

@inline ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMCellDirichlet, w) =
    BRM._brm_cell_dirichlet_logpdf(w, d.args...)

# Match the graph boundary to the two authored Dirichlet constructors. Both
# score the same simplex as the ordinary Julia law, including its normalizer.
@kernel _brm_symmetric_dirichlet_density(w, n, total, K, a) = begin
    return BRM._brm_cell_dirichlet_logpdf(w, K, a)
end
@kernel _brm_dirichlet_density(w, n, total, alpha) = begin
    return BRM._brm_cell_dirichlet_logpdf(w, alpha)
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMCellDirichlet},
    ::NTuple{4,Any}) = _brm_symmetric_dirichlet_density
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMCellDirichlet},
    ::NTuple{3,Any}) = _brm_dirichlet_density

# The same simplex for a concentration the model samples
# (src/cell_total_coordinates.jl, "The stick frame"):
# `theta[i] ~ _BRMCellStickDirichlet(K, 1.0, args…)` packs the `K - 1` stick
# coordinates of ReparametrizableDistributions' `dirichlet_log_simplex!`, which
# SBBRMI samples through StanBlocks' `dirichlet_stick_*` functions. The
# coordinates' density, the Dirichlet with the map's Jacobian, is one term per
# stick computed from the coordinates: it is the geometry's `logjac`, and the
# law adds nothing at the simplex. Split into the Dirichlet at `theta` and a
# Jacobian, the two would cancel to rounding error at a concentration near
# 1e-12, and the first is `+Inf` once a weight underflows. The endpoints name
# every argument: the concentration is a sampled value.
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMCellStickDirichlet}, args, shape)
    symmetric = length(args) == 4
    ReactiveKernelsPPL.ParameterGeometry((args[1],), :($(args[1]) - 1); support=:positive,
        constrain=symmetric ? _brm_stick_constrain_symmetric : _brm_stick_constrain,
        unconstrain=symmetric ? _brm_stick_unconstrain_symmetric : _brm_stick_unconstrain,
        logjac=symmetric ? _brm_stick_logjac_symmetric : _brm_stick_logjac)
end
# The map and the coordinates' density are `@kernel` graphs over BRM's
# `@_brm_source` stick helpers (ReparametrizableDistributions provides
# `dirichlet_log_simplex!`'s source), so `cpp_source` translates the latent.
@kernel _brm_stick_constrain_symmetric(u, shape, n, total, K, a) = begin
    return BRM._brm_stick_values(u, n, K, a)
end
@kernel _brm_stick_constrain(u, shape, n, total, alpha) = begin
    return BRM._brm_stick_values(u, n, alpha)
end
@kernel _brm_stick_logjac_symmetric(u, shape, n, total, K, a) = begin
    return BRM._brm_stick_logdensity(u, n, K, a)
end
@kernel _brm_stick_logjac(u, shape, n, total, alpha) = begin
    return BRM._brm_stick_logdensity(u, n, alpha)
end
_brm_stick_unconstrain_symmetric(w, shape, n, total, K, a) =
    BRM._brm_stick_coordinates(_brm_check_cell_simplex(w), n, K, a)
_brm_stick_unconstrain(w, shape, n, total, alpha) =
    BRM._brm_stick_coordinates(_brm_check_cell_simplex(w), n, alpha)

@inline ReactiveKernelsPPL.sampling_logdensity(::BRM._BRMCellStickDirichlet, w) = zero(eltype(w))

# Both simplex laws are the Dirichlet distribution: a simplex no likelihood
# term reads is a generated quantity, drawn from it. RKPPL reads a caller-owned
# latent's law as a distribution when it has a draw, and as a density whose
# site stays a parameter when it has none (the exact-total laws above and
# below, whose mass moves with their arguments).
ReactiveKernelsPPL.sampling_draw(rng::Random.AbstractRNG,
        d::Union{BRM._BRMCellDirichlet,BRM._BRMCellStickDirichlet}) =
    rand(rng, _brm_cell_dirichlet(d.args...))
_brm_cell_dirichlet(K::Real, a::Real) = BRM.Distributions.Dirichlet(Int(K), a)
_brm_cell_dirichlet(alpha::AbstractVector) = BRM.Distributions.Dirichlet(alpha)

# As for the data-only simplex, expose each constructor's density directly
# to the graph. The geometry above already scored the sticks, so this term
# is zero even when a constrained weight has rounded to zero.
@kernel _brm_symmetric_stick_prior(w, n, total, K, a) = begin
    return zero(eltype(w))
end
@kernel _brm_stick_prior(w, n, total, alpha) = begin
    return zero(eltype(w))
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMCellStickDirichlet},
    ::NTuple{4,Any}) = _brm_symmetric_stick_prior
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMCellStickDirichlet},
    ::NTuple{3,Any}) = _brm_stick_prior

# The grouped entries of `mi(x)::shares(total, rows)`
# (src/cell_total_coordinates.jl) are one joint latent of the completion,
# `y_shares[axes(rows, 1)] ~ _BRMGroupedShares{Law}(ends, residuals, args…)`:
# each group of K entries packs its shares' K - 1 coordinates, group after
# group (SBBRMI's `y_shares`), and BRM's maps put the entries on their
# residuals. The log-Jacobian is each group's `sum(log.(x)) - log(residual)`,
# as on SBBRMI. The packed extent is the entries less one per group. The map
# and its log-Jacobian are `@kernel` graphs naming every argument, over BRM's
# `@_brm_source` map, so RKPPL composes them into the program and `cpp_source`
# translates them.
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMGroupedShares}, args, shape)
    inputs = (:u, :shape, :ends, :residuals, ntuple(j -> Symbol(:argument_, j), length(args) - 2)...)
    values = GlobalRef(BRM, :_brm_grouped_shares_values)
    ReactiveKernelsPPL.ParameterGeometry(shape,
        :(last($(args[1])) - length($(args[1]))); support=:positive,
        constrain=_rk_density_spec(inputs, :($values(u, ends, residuals))),
        unconstrain=(x, shape, ends, residuals, rest...) ->
            _brm_grouped_shares_unconstrain(x, ends, residuals),
        logjac=_rk_density_spec(inputs,
            :(sum(log.($values(u, ends, residuals))) - sum(log.(residuals)))))
end

# Values whose groups do not sum to their residuals are no point of the
# latent: refused, never rescaled.
function _brm_grouped_shares_unconstrain(x, ends, residuals)
    start = 1
    for (k, stop) in enumerate(ends)
        isapprox(sum(view(x, start:stop)), residuals[k]; rtol=1e-8) || throw(ArgumentError(
            "the grouped missing entries of a `mi(x)::shares(total, rows)` completion " *
            "must sum to their residuals: group $k sums to $(sum(view(x, start:stop))), " *
            "its residual is $(residuals[k])"))
        start = stop + 1
    end
    BRM._brm_grouped_shares_coordinates(x, ends)
end

# The law's density at the entries, one entry at a time; inlined, since it
# reads data beside sampled values (rkppl-use §13, "One joint latent per index").
@inline function ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMGroupedShares{F}, x) where {F}
    BRM._brm_shares_check_lengths(d.args, x)
    total = zero(eltype(x))
    for k in 1:length(x)
        total += BRM.Distributions.logpdf(F(BRM._brm_shares_entries(d.args, k)...), x[k])
    end
    total
end

# The shared coordinates of a `car_units` field (src/car_separation.jl): real,
# packed as themselves, with the density of their separator edges and totals.
# Explicit graph endpoints let strict partitions see the identity map. Keep
# every positional argument in the boundary: splats use an opaque call path.
@kernel _brm_car_shared_coordinates(u, shape, last, scale, weight, first_entry,
        second_entry) = begin
    return u
end
@kernel _brm_car_shared_logjac(u, shape, last, scale, weight, first_entry,
        second_entry) = begin
    return 0.0
end
ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMCarShared}, args, shape) =
    ReactiveKernelsPPL.ParameterGeometry(shape, :(length($(args[1]))); support=:real,
        constrain=_brm_car_shared_coordinates, unconstrain=_brm_car_shared_coordinates,
        logjac=_brm_car_shared_logjac)
ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMCarShared, w) =
    BRM._brm_car_shared_logdensity(w, d.last, d.scale, d.weight, d.first_entry,
        d.second_entry)
# A field no likelihood term reads is not sampled, and BRM has no draw of it.
ReactiveKernelsPPL.sampling_draw(::Random.AbstractRNG, ::BRM._BRMCarShared) =
    throw(ArgumentError("BRM draws no `car_units` field from its prior: the field's " *
        "shared coordinates have a density and no generator"))

# A non-centered completion's group term (`BRM._BRMGroupShareWeight`): the
# observed placeholder carries no information, the weight is the density. The
# same density as a graph, so that the C++ entries read it.
ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMLogWeight, _placeholder) = d.weight
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:BRM._BRMLogWeight}, args::Tuple) =
    length(args) == 1 ? _rk_density_spec((:value, :weight), :weight) : nothing

ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMLowerLaw, x) = BRM.Distributions.logpdf(d, x)
# The normalized lower-bounded law is the truncated distribution, one draw per
# entry of its array arguments. The unnormalized one (`restricted`) has no
# draw: its mass moves with its arguments, so its site stays a parameter.
function ReactiveKernelsPPL.sampling_draw(rng::Random.AbstractRNG,
        d::BRM._BRMLowerLaw{F,true}) where {F}
    draw(args) = rand(rng, BRM.Distributions.truncated(F(Base.tail(args)...);
        lower=first(args)))
    k = findfirst(arg -> arg isa AbstractArray, d.args)
    k === nothing ? draw(d.args) :
        [draw(BRM._brm_shares_entries(d.args, j)) for j in eachindex(d.args[k])]
end
function ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMLowerLaw{F,N}, x::AbstractArray) where {F,N}
    BRM._brm_shares_check_lengths(d.args, x)
    result = zero(eltype(x))
    for j in eachindex(x)
        result += BRM.Distributions.logpdf(BRM._BRMLowerLaw{F,N}(BRM._brm_shares_entries(d.args, j)...), x[j])
    end
    result
end
# Completion columns are vectors. Expose their elementwise transform as a
# graph, including an empty free vector beside grouped shares: an opaque
# callback hides its row footprint when the completed column is gathered.
# Registered base families take zero, one or two arguments. Keep the complete
# endpoint signatures explicit; splatted endpoints retain opaque locality.
ReactiveKernels.@kernel function _lower_constrain_0(u, shape, lo)
    values = lo .+ exp.(u)
    return values
end
ReactiveKernels.@kernel function _lower_constrain_1(u, shape, lo, argument_1)
    return _lower_constrain_0(u, shape, lo)
end
ReactiveKernels.@kernel function _lower_constrain_2(u, shape, lo, argument_1, argument_2)
    return _lower_constrain_0(u, shape, lo)
end
# A scalar or matrix latent takes its map from the same graph builder, and every
# shape its log-Jacobian `sum(u)`: no endpoint is a Julia callback.
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMLowerLaw}, args, shape)
    inputs = (:u, :shape, :lo, ntuple(j -> Symbol(:argument_, j), length(args) - 1)...)
    constrain = length(shape) == 1 ?
        (_lower_constrain_0, _lower_constrain_1, _lower_constrain_2)[length(args)] :
        _rk_density_spec(inputs, isempty(shape) ? :(lo + exp(only(u))) :
            :(reshape(lo .+ exp.(u), shape)))
    ReactiveKernelsPPL.ParameterGeometry(shape,
        isempty(shape) ? 1 : Expr(:call, :*, (:(length($axis)) for axis in shape)...); support=:real,
        constrain,
        unconstrain=(x, shape, lo, rest...) -> isempty(shape) ? [log(x - lo)] : vec(log.(x .- lo)),
        logjac=_rk_density_spec(inputs, :(sum(u))))
end

# A `family_by` prior (src/rk_family_by.jl): each entry on its selected law's
# support met with its bounds, read at run time from the law's `lower` and
# `upper` arguments, under Stan's transform for that support.
ReactiveKernelsPPL.sampling_logdensity(
        d::Union{BRM._BRMFamilyByLaw,BRM._BRMFamilyByDensity}, x::Union{Real,AbstractArray}) =
    BRM._brm_family_by_logpdf(d, x)
# A `family_by` law is a distribution unless one of its restrictions keeps a
# mass that moves with a value of the model (`BRM._rk_family_by_moving`). Such
# a law is `BRM._BRMFamilyByDensity`: it states a density and supplies no
# draw, so its site stays fitted with everything it reads.
ReactiveKernelsPPL.sampling_draw(rng::Random.AbstractRNG, d::BRM._BRMFamilyByLaw) =
    BRM._brm_family_by_draw(rng, d)
function ReactiveKernelsPPL.sampling_geometry(
        ::Type{<:Union{BRM._BRMFamilyByLaw,BRM._BRMFamilyByDensity}}, args, shape)
    # Explicit kernel inputs keep the code and bounds as run-time operands;
    # the geometry hook receives argument syntax, never numerical values.
    inputs = (:value, :shape, :code, :lower, :upper,
        ntuple(j -> Symbol(:argument_, j), length(args) - 3)...)
    scalar = isempty(shape)
    function transform(helper; inverse=false, jacobian=false)
        entry = GlobalRef(BRM, helper)
        body = if scalar
            value = inverse ? :value : :(only(value))
            call = Expr(:call, entry, value, :lower, :upper)
            inverse ? Expr(:vect, call) : call
        else
            call = Expr(:., entry, Expr(:tuple, :value, :lower, :upper))
            # A declared vector already has the packed vector's shape.
            jacobian ? :(sum($call)) : inverse ? :(vec($call)) :
                length(shape) == 1 ? call : :(reshape($call, shape))
        end
        _rk_density_spec(inputs, body)
    end
    ReactiveKernelsPPL.ParameterGeometry(shape, isempty(shape) ? 1 : Expr(:call, :*, shape...);
        support=:real,
        constrain=transform(:_brm_family_by_value),
        unconstrain=transform(:_brm_family_by_free; inverse=true),
        logjac=transform(:_brm_family_by_logjac; jacobian=true))
end

# Lower-bounded shares, alone and grouped: `@kernel` endpoints over BRM's
# `@_brm_source` maps (src/lower_bounded_shares.jl), as for the shares above.
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMLowerShares}, args, shape)
    inputs = (:u, :shape, :n, :total, :lo, ntuple(j -> Symbol(:argument_, j), length(args) - 3)...)
    values = GlobalRef(BRM, :_brm_shares_values)
    logjac = GlobalRef(BRM, :_brm_lower_shares_logjac)
    ReactiveKernelsPPL.ParameterGeometry((args[1],), :($(args[1]) - 1); support=:real,
        constrain=_rk_density_spec(inputs, :($values(u, total, lo))),
        unconstrain=(x, shape, n, total, lo, rest...) -> _brm_lower_shares_unconstrain(x, total, lo),
        logjac=_rk_density_spec(inputs, :($logjac(u, total, lo))))
end
function _brm_lower_shares_unconstrain(x, total, lo)
    isapprox(sum(x), total; rtol=1e-8) || throw(ArgumentError("shares values must sum to their total"))
    all(j -> x[j] >= BRM._brm_lower_at(lo, j), eachindex(x)) ||
        throw(ArgumentError("shares values must respect their row lower bounds"))
    BRM._brm_shares_coordinates(x, lo)
end
@inline function ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMLowerShares{F}, x) where {F}
    BRM._brm_shares_check_lengths((d.lower, d.args...), x)
    BRM._brm_lower_shares_valid(d.total, d.lower, length(x)) || return -Inf
    result = zero(eltype(x))
    for j in eachindex(x)
        result += BRM.Distributions.logpdf(F(BRM._brm_lower_at(d.lower, j),
            BRM._brm_shares_entries(d.args, j)...), x[j])
    end
    result
end
function ReactiveKernelsPPL.sampling_geometry(::Type{<:BRM._BRMLowerGroupedShares}, args, shape)
    inputs = (:u, :shape, :ends, :residuals, :lo,
        ntuple(j -> Symbol(:argument_, j), length(args) - 3)...)
    values = GlobalRef(BRM, :_brm_grouped_shares_values)
    logjac = GlobalRef(BRM, :_brm_lower_grouped_logjac)
    ReactiveKernelsPPL.ParameterGeometry(shape, :(last($(args[1])) - length($(args[1]))); support=:real,
        constrain=_rk_density_spec(inputs, :($values(u, ends, residuals, lo))),
        unconstrain=(x, shape, ends, residuals, lo, rest...) -> _brm_lower_grouped_unconstrain(x, ends, residuals, lo),
        logjac=_rk_density_spec(inputs, :($logjac(u, ends, residuals, lo))))
end
function _brm_lower_grouped_unconstrain(x, ends, residuals, lo)
    start = 1
    for (k, stop) in enumerate(ends)
        _brm_lower_shares_unconstrain(view(x, start:stop), residuals[k], BRM._brm_lower_slice(lo, start:stop))
        start = stop + 1
    end
    BRM._brm_grouped_shares_coordinates(x, ends, lo)
end
@inline function ReactiveKernelsPPL.sampling_logdensity(d::BRM._BRMLowerGroupedShares{F}, x) where {F}
    BRM._brm_shares_check_lengths((d.lower, d.args...), x)
    start = 1
    for (k, stop) in enumerate(d.ends)
        BRM._brm_lower_shares_valid(d.residuals[k], BRM._brm_lower_slice(d.lower, start:stop), stop-start+1) || return -Inf
        start = stop + 1
    end
    result = zero(eltype(x))
    for j in eachindex(x)
        result += BRM.Distributions.logpdf(F(BRM._brm_lower_at(d.lower, j),
            BRM._brm_shares_entries(d.args, j)...), x[j])
    end
    result
end

# The emitted source is the executable contract. Every statistical prior and
# observation role lowers through the public RKPPL surface; binding supplies
# the data, with no ordinal or missing-response plan mutations.
const _RK_PLAN_TYPES = Union{BRM._RKStructuralPlan,BRM._RKValuePlan}

# Only fixed imports live here. A provider sees exactly the names reserved by
# the emitter, even when the calling application loads BRM indirectly.
module _RKSourceScope
using ReactiveKernelsPPL
import ReactiveKernels, BayesianRegressionModels
const CategoricalArrays = BayesianRegressionModels.CA
# RKPPL reads a law's family by its name in this module; a captured
# constructor is an external law, which needs its own `sampling_geometry`.
# A Distributions export keeps its own name in emitted source
# (`BRM._rk_callable_name_free`), so that name must mean it here.
const Distributions = BayesianRegressionModels.Distributions
using .Distributions

macro _imports()
    imports = pairs(BayesianRegressionModels._RK_SOURCE_IMPORTS)
    esc(Expr(:toplevel, (Expr(:import, Expr(:(:), Expr(:., :., source),
        (Expr(:., name) for name in names)...)) for (source, names) in imports)...))
end
@_imports
end

# A binding the source scope already makes under that name is read there,
# not captured: only a module-visible name is a built-in law family.
_rk_scope_binds((name, value)) =
    isdefined(_RKSourceScope, name) && getglobal(_RKSourceScope, name) === value

# RKPPL compares a kernel that a program calls by its identity
# (`kernel_revision`), so a graph refuses a program that calls another kernel of
# the same source. Every translation of one emitted source therefore takes the
# same kernels and helpers: a graph built from one data set evaluates another
# data set's translation (`rk_translate_artifact`) of the same body (snag
# `rk-data-shape-re-b6b4410a`). A definition is its source, up to generated
# names, and the very values it reads. It holds those values and copies none.
mutable struct _RKSharedDefinition
    const kind::Symbol
    const source::Expr
    const reads::Vector{Pair{Symbol,Any}}
    const revisions::Vector{Any}
    const code::Bool    # reads nothing that can hold data
    const value::Any
    const revision::Any    # of `value`: an edited kernel is shared no further
end

# A definition is shared while a program that uses it is alive. A graph holds
# only the identity of a kernel it calls, so a build kept without its program
# (`RKBRMI(brmi, artifact.plan, built)`) needs the definition kept for it: the
# most recent programs' definitions are, except one that reads a value which
# can hold data. With such a leaf, keep the `RKBRMI`.
const _RK_SHARED_DEFINITIONS = WeakRef[]
const _RK_RECENT_SHARED = Vector{_RKSharedDefinition}[]
const _RK_SHARED_LOCK = ReentrantLock()
# The identities of graphs that a provider's module holds as a constant
# (`_rk_record_provider_binding!`). The module keeps such a graph alive already.
const _RK_MODULE_GRAPHS = WeakKeyDict{Any,Nothing}()

_rk_revision(@nospecialize(x)) = x isa KernelSpec ? kernel_revision(x) : nothing
_rk_code_value(@nospecialize(x)) =
    x isa Union{Type,Module} || x isa Function && Base.issingletontype(typeof(x)) ||
    x isa KernelSpec && haskey(_RK_MODULE_GRAPHS, kernel_revision(x).identity)

# Source equality with exact leaves, where generated names correspond one to
# one: a provider can generate the name of a leaf anew at every emission.
function _rk_same_source(x, y, names)
    x isa Symbol && y isa Symbol && Base.isgensym(x) && Base.isgensym(y) &&
        return get!(names, (:left, x), y) === y && get!(names, (:right, y), x) === x
    x isa QuoteNode && y isa QuoteNode && return _rk_same_source(x.value, y.value, names)
    x isa Expr && y isa Expr || return x === y
    x.head === y.head && length(x.args) == length(y.args) &&
        all(i -> _rk_same_source(x.args[i], y.args[i], names), eachindex(x.args))
end
_rk_copy_source(x) = x
_rk_copy_source(x::QuoteNode) = QuoteNode(_rk_copy_source(x.value))
_rk_copy_source(x::Expr) = Expr(x.head, Any[_rk_copy_source(arg) for arg in x.args]...)

function _rk_is_definition(entry::_RKSharedDefinition, kind, source, reads)
    entry.kind === kind && length(entry.reads) == length(reads) &&
        _rk_revision(entry.value) == entry.revision || return false
    names = Dict{Tuple{Symbol,Symbol},Symbol}()
    _rk_same_source(entry.source, source, names) || return false
    all(zip(entry.reads, reads, entry.revisions)) do ((a, x), (b, y), revision)
        _rk_same_source(a, b, names) && x === y && _rk_revision(y) == revision
    end
end
function _rk_find_shared(kind, source, reads)
    filter!(ref -> ref.value !== nothing, _RK_SHARED_DEFINITIONS)
    for ref in _RK_SHARED_DEFINITIONS
        entry = ref.value
        entry isa _RKSharedDefinition && _rk_is_definition(entry, kind, source, reads) &&
            return entry
    end
    nothing
end
# The definition is built outside the lock. Of two tasks building one source at
# once, both take the first one recorded.
function _rk_shared_definition(kind, source, @nospecialize(bindings::NamedTuple), reads, code)
    found = lock(() -> _rk_find_shared(kind, source, reads), _RK_SHARED_LOCK)
    found === nothing || return found
    revisions = Any[_rk_revision(value) for (_, value) in reads]
    value = _rk_build_definition(kind, source, bindings)
    entry = _RKSharedDefinition(kind, _rk_copy_source(source), reads, revisions, code,
        value, _rk_revision(value))
    lock(_RK_SHARED_LOCK) do
        found = _rk_find_shared(kind, source, reads)
        found === nothing || return found
        push!(_RK_SHARED_DEFINITIONS, WeakRef(entry))
        entry
    end
end
function _rk_keep_recent!(shared)
    kept = filter(entry -> entry.code, shared)
    isempty(kept) && return
    lock(_RK_SHARED_LOCK) do
        filter!(!=(kept), _RK_RECENT_SHARED)
        push!(_RK_RECENT_SHARED, kept)
        length(_RK_RECENT_SHARED) > BRM._RK_RECENT_LIMIT && popfirst!(_RK_RECENT_SHARED)
    end
    nothing
end

# The kernel or helper of one definition. Its bindings have a type of their own
# for every definition, which ReactiveKernels compiles for. Read untyped here,
# they leave this extension's functions compiled once.
_rk_build_definition(kind::Symbol, body::Expr, @nospecialize(bindings::NamedTuple)) =
    kind === :kernel ?
        ReactiveKernels.kernel_from_expr(body; mod=_RKSourceScope, bindings) :
        ReactiveKernels.compile_helper(body; mod=_RKSourceScope, bindings)

# The program's definitions as values, and the shared entries that hold its
# kernels and helpers. A submodel is written into the program that calls it, so
# each program has its own. A package image takes no entry of this process.
function _rk_shared_definitions(emitted::BRM._RKEmittedProgram,
        law_reads=BRM._rk_law_reads(emitted))
    values = filter(!_rk_scope_binds, emitted.bindings)
    positions = Dict(first(pair) => i for (i, pair) in enumerate(values))
    shared = _RKSharedDefinition[]
    code = Set{Symbol}(name for (name, value) in values if _rk_code_value(value))
    sharing = BRM._brm_image_target() === nothing
    for (; name, kind, def, used) in BRM._rk_definition_order(emitted, law_reads)
        reads = Pair{Symbol,Any}[values[i] for i in BRM._rk_read_indices(positions, used)]
        bindings = (; reads...)
        value = if kind === :rkppl
            # Keep the outer @doc as well as documentation in the body.
            ReactiveKernelsPPL.RKPPLSubmodel(BRM._rk_canonical_source_definition(def);
                mod=_RKSourceScope, bindings)
        else
            body = BRM._rk_definition_body(def)
            if sharing
                entry = _rk_shared_definition(kind, body, bindings, reads,
                    all(pair -> first(pair) in code, reads))
                push!(shared, entry)
                entry.code && push!(code, name)
                entry.value
            else
                _rk_build_definition(kind, body, bindings)
            end
        end
        push!(values, name => value)
        positions[name] = length(values)
    end
    _rk_keep_recent!(shared)
    (; definitions=(; values...), shared)
end
_rk_definitions(emitted::BRM._RKEmittedProgram) = _rk_shared_definitions(emitted).definitions

# A translated program retains its emitted source and local values.
# Independent opens of a fitted declaration can share definitions,
# structural lowerings (`plans`) and kernel constructions (`builds`).
struct _RKProgram
    emitted::BRM._RKEmittedProgram
    definitions::NamedTuple
    # Keeps the kernels and helpers of `definitions` shared (`_RKSharedDefinition`).
    shared::Vector{_RKSharedDefinition}
    # The model as written (`rkppl_model`) and the target the backend samples,
    # that model with BRM's standard overlay applied (`_rk_target_model`).
    captured::BRM._RKOnce
    target::BRM._RKOnce
    inputs::BRM._RKSourceInputs
    builds::Union{Nothing,KernelBuildCache}
    plans::Union{Nothing,LoweringCache}
    child_revisions::Tuple
    # A program's definitions and child revisions have types of their own.
    # Read untyped, they leave one compiled constructor for every program.
    _RKProgram(emitted, @nospecialize(definitions::NamedTuple), shared, captured, target,
        inputs, builds, plans, @nospecialize(child_revisions::Tuple)) =
        new(emitted, definitions, shared, captured, target, inputs, builds, plans,
            child_revisions)
end
_rk_child_revisions(emitted) = Tuple(kernel_revision(value) for (_, value) in
    emitted.bindings if value isa KernelSpec)
_RKProgram(emitted::BRM._RKEmittedProgram) =
    _RKProgram(emitted, _rk_shared_definitions(emitted)..., BRM._RKOnce(), BRM._RKOnce(),
        BRM._RKSourceInputs(emitted), nothing, nothing, _rk_child_revisions(emitted))
# A program is code, as a compiled function is: a copy of a backend (a
# per-chain copy) shares it with the original, and its replays share it too.
Base.deepcopy_internal(program::_RKProgram, ::IdDict) = program

# Named package globals have stable identities in the loaded image. A type
# parameter or callable object can itself carry data.
function _rk_image_callable(@nospecialize(f))
    name = BRM._rk_callable_own_name(f)
    isnothing(name) && return false
    mod = parentmodule(f)
    Base.moduleroot(mod) === Main && return false
    isconst(mod, name) && isdefined(mod, name) && getglobal(mod, name) === f
end

# A generated constant reads globals from its author's namespace and checks
# its result against the planned Julia type. Keep only permanent namespaces
# and named numeric types (also Array{T,N}); a type parameter can carry data.
function _rk_constant_code_binding(mod::Module)
    mod === Base || mod === Core || Base.PkgId(mod).uuid !== nothing
end
function _rk_constant_code_binding(t::DataType)
    isconcretetype(t) || return false
    t <: Array && return _rk_constant_code_binding(eltype(t))
    t <: Real || return false
    mod, name = parentmodule(t), nameof(t)
    _rk_constant_code_binding(mod) && isdefined(mod, name) &&
        isconst(mod, name) && getglobal(mod, name) === t
end
_rk_constant_code_binding(@nospecialize(x)) = false

# A provider may bind a package constant under a different name in the
# emitted program. An ad-hoc graph could close over fit data.
function BRM._rk_record_provider_binding!(code, name, child::KernelSpec, provider_args)
    scope = which(BRM._rk_callable_source!, Base.typesof(provider_args...)).module
    owns(sym) = isdefined(scope, sym) && isconst(scope, sym) &&
        !Base.isdeprecated(scope, sym) && getglobal(scope, sym) === child
    owns(name) || any(owns, names(scope; all=true, imported=true)) || return
    BRM._brm_image_target() === nothing &&
        (_RK_MODULE_GRAPHS[kernel_revision(child).identity] = nothing)
    Base.PkgId(scope).uuid === nothing || (code[name] = child)
    nothing
end

# Reuse declarative submodels and kernels. An ordinary provider function
# may refer to mutable state and gets fresh values on each independent open.
_rk_image_definition(x) = BRM._brm_image_syntax(x)
function _rk_image_definition(x::Expr)
    x.head in (:function, :global, :module, :toplevel) && return false
    if x.head === :macrocall
        head = first(x.args)
        (BRM._brm_is_doc(x) && x.args[3] isa String) || BRM._rk_source_macro(head, :ReactiveKernels, Symbol("@kernel")) ||
            BRM._rk_source_macro(head, :ReactiveKernelsPPL, Symbol("@rkppl")) || return false
    end
    all(_rk_image_definition, x.args)
end

function _rk_image_definition(def, constant_code)
    Meta.isexpr(def, :function, 2) || return _rk_image_definition(def)
    sig, body = def.args
    Meta.isexpr(sig, :call) && all(x -> x isa Symbol, sig.args) &&
        get(constant_code, first(sig.args), nothing) === def && _rk_image_definition(body)
end

function _rk_image_binding((name, value), reusable_code)
    _rk_image_callable(value) ||
        (get(reusable_code, name, nothing) === value &&
            (value isa KernelSpec || _rk_constant_code_binding(value)))
end

# Only definitions and their code bindings can be shared. The main block
# may call a generated constant with this fit's scalar literal. Capture
# that block with its own input names on every open.
function _rk_fitted_program(emitted, declaration, revisions)
    if !all(d -> _rk_image_definition(d, emitted.reusable_code), emitted.defs) ||
            !BRM._brm_image_syntax(emitted.main) ||
            !all(b -> _rk_image_binding(b, emitted.reusable_code), emitted.bindings)
        return _RKProgram(emitted)
    end
    law_reads = BRM._rk_law_reads(emitted)
    digest = BRM._brm_value_digest((declaration, emitted.defs, sort!(collect(law_reads); by=first)))
    slot = BRM._rk_definition_slot(digest, emitted.bindings)
    code = lock(slot.lock) do
        if isnothing(slot.value) || slot.value.revisions != revisions
            slot.value = (; _rk_shared_definitions(emitted, law_reads)..., builds=KernelBuildCache(),
                plans=LoweringCache(), revisions)
        end
        slot.value
    end
    _RKProgram(emitted, code.definitions, code.shared, BRM._RKOnce(), BRM._RKOnce(), BRM._RKSourceInputs(emitted),
        code.builds, code.plans, revisions)
end

# Lowering reads the data values' shapes (rkppl-use §1), so each binding
# lowers. The program constructs its definitions once. A data-free plan
# (`RKBRMI(brmi, state)`) lowers with its fitted values `frozen` and without the
# fit-role inputs they were fitted from, which RKPPL binds absent. A fitted
# program's `plans` reuse an earlier open's structural pass, including one made
# by a package image's workload: RKPPL still reads the current inputs and frozen
# record on every call, and lowers afresh what its cache does not recognize.
#
# A program stating blocks as their law lowers its target, the model with
# BRM's standard overlay merged in (`_rk_target_model`); RKPPL keeps the
# overlay's scoped edits only when it lowers the merged model itself.
#
# `keep` names generated parameters the graph holds as coordinates
# (`RKBRMI`'s `keep`). RKPPL refuses to prepare a sampler on such a graph.
function _rk_lower_program(program::_RKProgram, plan::_RK_PLAN_TYPES; frozen=nothing,
        extra=nothing, keep=())
    columns = BRM._rk_source_data_columns(plan, program.inputs; frozen)
    conditioned = BRM._rk_conditioned_names(plan)
    # `extra`: definitions appended to the target by RKPPL `merge`
    # (`rk_centering_cells`), lowered as a model of their own, without the
    # program's lowering cache.
    extra === nothing || return lower_rkppl(Base.merge(_rk_target_model(program), extra),
        columns; conditioned, frozen, keep), columns
    # A merged model takes `frozen` and `cache` from RKPPL 0.1.280.
    lower() = lower_rkppl(_rk_target_model(program), columns; conditioned, frozen,
        cache=program.plans, keep)
    unbound = lower()
    # A workload that opens a fit once stores its lowering, which compiles only
    # the storing. Replay it once while the image is generated, so the image
    # also holds the code a later open's hit runs (rkppl-use §2: a workload
    # exercises insertion and a hit).
    program.plans === nothing || BRM._brm_image_target() === nothing || lower()
    unbound, columns
end
# `graph_plan` is the plan whose binding built the graph this binding is
# prepared on (`RKBRMI`'s `model_plan`): a `reprocess` replay shares its fit's.
function _rk_bind_program(program::_RKProgram, plan::_RK_PLAN_TYPES; frozen=nothing,
        response_cell_ranks=(;), graph_plan=plan, extra=nothing, keep=())
    unbound, columns = _rk_lower_program(program, plan; frozen, extra, keep)
    # An omitted response that holds one array per index needs its cell rank.
    # RKPPL gets each cell's size from the law at the current draw.
    # - A gathered response indexes the original rows even when no values were
    #   supplied. Its rank follows from the BRM gather.
    # - A response the graph's binding observed in cells keeps their rank: the
    #   graph declares its port from those cells, and RK checks every bound
    #   value against that declaration, so a flat stand-in is refused. A cell
    #   observed through a caller-owned law (`y[i] .~ LogDensity.(f, ...)`)
    #   takes the declared rank too, from RKPPL 0.1.347.
    ranks = Dict{Symbol,Any}(pairs(response_cell_ranks))
    for kernel in BRM._rk_plan_kernels(plan), obs in kernel.observations
        obs.nested && !haskey(columns, obs.source) || continue
        BRM._rk_joint_observation(obs.callable) && continue
        obs.source in BRM._rk_conditioned_names(plan) || continue
        gathered = obs.input.kind === :gather
        rank = gathered ? (obs.input.matrix_rows ? 2 : 1) :
            _rk_observed_cell_rank(graph_plan, obs.source)
        rank === nothing && continue
        get!(ranks, obs.source, rank) == rank || throw(ArgumentError(
            "response_cell_ranks: $(gathered ? "BRM gathers" : "the fit observed") " *
            "rank-$rank cells for `$(obs.source)`"))
    end
    isempty(ranks) && return bind_data(unbound, columns)
    bind_data(unbound, columns; response_cell_ranks=ranks)
end

# The rank of the arrays `plan`'s data held per index for a response, or
# `nothing` when it held none there (a flat column, or a response absent there).
function _rk_observed_cell_rank(plan, name::Symbol)
    cells = get(plan.columns, name, nothing)
    cells isa AbstractVector && !(cells isa BRM._BRMAbsentResponse) || return nothing
    eltype(cells) <: AbstractArray && return ndims(eltype(cells))
    !isempty(cells) && all(cell -> cell isa AbstractArray, cells) || return nothing
    rank = ndims(first(cells))
    all(cell -> ndims(cell) == rank, cells) ? rank : nothing
end

_rk_translate_from_emitted(plan::_RK_PLAN_TYPES, emitted::BRM._RKEmittedProgram) =
    _rk_bind_program(_RKProgram(emitted), plan)

function _rk_translated_plan(plan::_RK_PLAN_TYPES)
    _rk_translate_from_emitted(plan, BRM._rk_emit_ast(plan))
end

# A backend's program, translated once and shared with its replays.
# The accessors below run once per design, not per draw, and their values are
# `Any`: none specializes on the backend, whose type spells the model's
# columns, so a process compiles them once for every model (snag
# `brm-methods-spec-39436695`).
Base.@nospecializeinfer _rk_program(@nospecialize(backend::BRM.RKBRMI)) =
    BRM._rk_once!(_rk_emit_program, backend, backend.program)
Base.@nospecializeinfer _rk_emit_program(@nospecialize(backend::BRM.RKBRMI)) =
    _RKProgram(BRM._rk_emit_ast(backend.plan;
        documentation=BRM.brm_documentation(BRM.brm_source(backend))))
# A backend's binding of that program to its own data, bound once. Every
# query of the backend reads it.
Base.@nospecializeinfer _rk_translated(@nospecialize(backend::BRM.RKBRMI)) =
    BRM._rk_once!(_rk_bind_backend, backend, backend.bound)
Base.@nospecializeinfer _rk_bind_backend(@nospecialize(backend::BRM.RKBRMI)) =
    _rk_bind_program(_rk_program(backend), backend.plan; frozen=_rk_frozen(backend),
        graph_plan=backend.model_plan, keep=backend.keep)
# The fitted values a data-free backend binds frozen.
Base.@nospecializeinfer _rk_frozen(@nospecialize(backend::BRM.RKBRMI)) =
    backend.fitted === nothing ? nothing : backend.fitted.frozen

# A state's frozen values less those fitted from `dropped` fit-role inputs (a
# resampled grouping's), which the replay binds with its own data.
function BRM._rk_frozen_subset(state::BRM.BRMFittedState, dropped::Set{Symbol})
    frozen = state.fitted
    isempty(dropped) && return frozen
    keep = [name for name in keys(frozen.values)
        if isempty(intersect(state.fitted_reads[name], dropped))]
    # A joint summary can also read a kept column. That input is live again
    # when the summary is recomputed; its unrelated summaries remain frozen.
    live = Set{Symbol}(input for name in keys(frozen.values) if !(name in keep)
        for input in state.fitted_reads[name])
    union!(live, dropped)
    inputs = [name for name in keys(frozen.inputs) if !(name in live)]
    FrozenValues(NamedTuple{Tuple(keep)}(Tuple(frozen.values[name] for name in keep)),
        NamedTuple{Tuple(inputs)}(Tuple(frozen.inputs[name] for name in inputs)))
end

# The fitted values of `names` in a backend's binding, as RKPPL freezes them.
Base.@nospecializeinfer BRM._rk_frozen_values(@nospecialize(backend::BRM.RKBRMI), names) =
    frozen_values(_rk_translated(backend), names)

# A data-free plan's translated program, binding and graph: the program and
# graph of `previous` (a data-free backend it replays) when its callables are
# the same, as `reprocess` shares a fit's.
Base.@nospecializeinfer function BRM._rk_fitted_build(emitted::BRM._RKEmittedProgram,
        @nospecialize(plan), @nospecialize(frozen), @nospecialize(previous::Union{Nothing,BRM.RKBRMI});
        @nospecialize(declaration=emitted.main), keep=())
    revisions = _rk_child_revisions(emitted)
    if previous !== nothing && _rk_program(previous).child_revisions == revisions &&
            BRM._rk_same_callables(BRM._rk_retained_program(previous), emitted)
        program = _rk_program(previous)
        bound = _rk_bind_program(program, plan; frozen, graph_plan=previous.model_plan, keep)
        # ReactiveKernels 0.2 declares a graph's data ports with the types of
        # the data it was built for and refuses other values there. A replay
        # that binds a column of another type (a resampled grouping's labels
        # as strings, where the fit held a categorical column), or that
        # generates another program, builds its own graph of the shared program.
        model = _rk_same_input_types(_rk_bound_inputs(_rk_translated(previous)),
            _rk_bound_inputs(bound)) && _rk_plan_generates_program(bound, previous.model) ?
            previous.model : build_kernel(bound; cache=program.builds)
        return previous.program, BRM._RKOnce(bound), model
    end
    program = _rk_fitted_program(emitted, declaration, revisions)
    bound = _rk_bind_program(program, plan; frozen, keep)
    BRM._RKOnce(program), BRM._RKOnce(bound), build_kernel(bound; cache=program.builds)
end
# A graph binds its inputs by name, so the two bindings are compared by name:
# a data-free backend states an absent input elsewhere than the fit does.
Base.@nospecializeinfer function _rk_same_input_types(@nospecialize(a::NamedTuple),
        @nospecialize(b::NamedTuple))
    length(a) == length(b) || return false
    for (name, value) in pairs(a)
        haskey(b, name) && _rk_same_input_type(value, b[name]) || return false
    end
    true
end
_rk_same_input_types(_a, _b) = false
_rk_same_input_type(x::AbstractArray, y::AbstractArray) =
    eltype(x) == eltype(y) && ndims(x) == ndims(y)
_rk_same_input_type(x, y) = typeof(x) == typeof(y)
Base.@nospecializeinfer BRM._rk_retained_program(@nospecialize(backend::BRM.RKBRMI)) =
    _rk_program(backend).emitted
# The backend's data bound to `literal`, its program with each scalar a constant
# reads written as its value (`BRM._rk_identity_data`). The two programs share
# their local definitions. Lower the literal source with fresh model caches
# and bind it with the same data and frozen values as the backend.
Base.@nospecializeinfer function BRM._rk_literal_bound_data(@nospecialize(backend::BRM.RKBRMI),
        literal::BRM._RKEmittedProgram)
    own = _rk_program(backend)
    program = _RKProgram(literal, own.definitions, own.shared, BRM._RKOnce(), BRM._RKOnce(),
        BRM._RKSourceInputs(literal), nothing, nothing, own.child_revisions)
    _rk_bound_inputs(_rk_bind_program(program, backend.plan; frozen=_rk_frozen(backend),
        graph_plan=backend.model_plan, keep=backend.keep))
end
Base.@nospecializeinfer BRM._rk_emitted_roles(emitted::BRM._RKEmittedProgram,
        @nospecialize(plan), @nospecialize(frozen)) =
    ReactiveKernelsPPL.authored_roles(_rk_bind_program(_RKProgram(emitted), plan; frozen))
Base.@nospecializeinfer BRM._rk_emitted_coordinates(emitted::BRM._RKEmittedProgram,
        @nospecialize(plan), @nospecialize(frozen)) =
    BRM._rk_plan_coordinate_names(_rk_bind_program(_RKProgram(emitted), plan; frozen))

# The model as written: every converted block stated as its law.
_rk_captured_model(program::_RKProgram) = BRM._rk_once!(program.captured) do
    ReactiveKernelsPPL.RKPPLModel(program.emitted.main;
        mod=_RKSourceScope, bindings=program.definitions)
end
# The model the backend samples: the model as written with BRM's standard
# overlay of its law blocks (`BRM._rk_law_overlay`) applied by RKPPL `merge`.
_rk_target_model(program::_RKProgram) = BRM._rk_once!(program.target) do
    model = _rk_captured_model(program)
    overlay = BRM._rk_law_overlay(program.emitted)
    overlay === nothing ? model : Base.merge(model, overlay)
end
BRM.rkppl_model(backend::BRM.RKBRMI) = _rk_captured_model(_rk_program(backend))
BRM._rk_target_model(backend::BRM.RKBRMI) = _rk_target_model(_rk_program(backend))

# Catalogue bodies share a fixed lexical scope. Each submodel owns a copy of
# its syntax so expanding it cannot change the source used by other backends.
module _RKStatisticalScope
using ReactiveKernelsPPL
import BayesianRegressionModels.CA: levels
import BayesianRegressionModels.StatisticalPreparation: hsgp_rho_floors,
    hsgp_periodic_rho_floor, hsgp_sqrt_spd, hsgp_periodic_sqrt_spd,
    hsgp_grouped_sqrt_spd, car_graph
end

const _RK_STATISTICAL_MODELS = map(_ -> BRM._RKOnce(), BRM._BRM_STATISTICAL_MODELS)

function BRM.rkppl_model(name::Symbol)
    hasproperty(_RK_STATISTICAL_MODELS, name) ||
        throw(ArgumentError("unknown BRM statistical model `$name`"))
    BRM._rk_once!(getproperty(_RK_STATISTICAL_MODELS, name)) do
        definition = getproperty(BRM._BRM_STATISTICAL_MODELS, name)
        (; parameters, statements) = BRM._rk_definition_parts(definition)
        ReactiveKernelsPPL.RKPPLSubmodel(name, Symbol[parameters...],
            deepcopy(statements), _RKStatisticalScope)
    end
end

"""
    rk_translate_artifact(artifact) -> bound `StructuralPlan`

Translate a v5 append artifact (`BRM.emit_rk_artifact` shape) through the
production route, using the same definitions and data bindings as
live `RKBRMI` builds. Fails closed on shape/version skew.

A graph built from one data set (`RKBRMI(brmi).model`, or `build_kernel` of a
translation) evaluates the translation of another data set of the same `@brm`
body. Keep the `RKBRMI` while you use its graph if the model calls a function
that holds data, such as a closure over a table: BRM does not keep that
function alive for you.
"""
function BRM.rk_translate_artifact(artifact)
    keys(artifact) == (:case_id, :ast, :defs, :bindings, :laws, :plan, :meta) || error(
        "RK artifact: not a v5 artifact (keys $(keys(artifact)))")
    artifact.meta.generator_version == BRM.rk_artifact_version() || error(
        "RK artifact: case `$(artifact.case_id)` has generator_version " *
        "$(artifact.meta.generator_version); this BRM translates " *
        "$(BRM.rk_artifact_version())")
    artifact.plan isa BRM._RK_ARTIFACT_PLAN_TYPES || error(
        "RK artifact: case `$(artifact.case_id)` carries a " *
        "$(typeof(artifact.plan)), not an RK plan")
    return _rk_translate_from_emitted(artifact.plan, BRM._rk_artifact_program(artifact))
end

# The executable `model` of an `RKBRMI` is the thin-layer `(; spec, layout)`
# pair: the `KernelSpec` callable after `prepare`, plus its `LayoutTable`.
function BRM._brm_rk_model(plan::_RK_PLAN_TYPES)
    build_kernel(_rk_translated_plan(plan))
end

# Planning and building read the model as syntax; only wrapping the retained
# original `brmi` constructs a model-specific `RKBRMI` type.
Base.@nospecializeinfer function BRM.RKBRMI(@nospecialize(source::BRM.BRMI);
        completions=:centered, car_units=nothing, kwargs...)
    BRM._rk_check_keywords(kwargs)
    BRM._rk_build_backend(source; completions, car_units)
end

# Keep the model out of a closure type so each pass reuses compilation
# across models with different operation names.
Base.@nospecializeinfer function _rk_lower_backend(@nospecialize(plan), documentation;
        coordinates=nothing)
    program = _RKProgram(BRM._rk_emit_ast(plan; documentation, coordinates))
    bound = _rk_bind_program(program, plan)
    (; plan, program, bound, roles=ReactiveKernelsPPL.authored_roles(bound))
end

# A non-centered free entry that observes its density remainder is fitted
# through that term alone. Ask RKPPL about the original law before adding
# the term. When every requested change falls away, keep that very lowering.
Base.@nospecializeinfer function _rk_lower_completions(@nospecialize(base), documentation,
        completions)
    plan = BRM._rk_plan_completions(base, completions)
    weighted = BRM._rk_weighted_completions(plan)
    if !isempty(weighted) && !(completions isa BRM._RKCompletionRequest)
        records = Any[]
        original = _rk_lower_backend(base, documentation; coordinates=records)
        written = BRM._rk_written_completions(weighted, records, original.roles)
        if !isempty(written)
            plan = BRM._rk_plan_completions(base, BRM._rk_completion_mode(plan); written)
            BRM._rk_completion_mode(plan) === :centered && return original
        end
    end
    _rk_lower_backend(plan, documentation)
end

# The first lowering is of the model planned without an activity decision. Its
# roles say whether a block is stated over fitted and unfitted predictors
# alike (`BRM._rk_split_predictors`); only then is the model planned and lowered
# again, with that decision.
Base.@nospecializeinfer function BRM._rk_build_backend(@nospecialize(source::BRM.BRMI);
        completions=:centered, car_units=nothing, inactive=nothing)
    # The retained parent holds its constants' values, so every replay of this
    # fit reads the ones it was planned with.
    brmi = BRM._brm_evaluate_constants(BRM._brm_resolve_optional_priors(source))
    documentation = BRM.brm_documentation(source)
    split(build) = BRM._rk_split_predictors(build.plan, build.roles, build.program.emitted)
    decision = something(inactive, ())
    base = BRM._rk_plan_car_units(BRM._brm_rk_plan(brmi; inactive=decision), car_units)
    build = _rk_lower_completions(base, documentation, completions)
    if isnothing(inactive)
        decision = split(build)
        if !isempty(decision)
            # Keep the first plan's completion decisions when splitting blocks.
            request = BRM._rk_completion_request(build.plan)
            base = BRM._rk_plan_car_units(BRM._brm_rk_plan(brmi; inactive=decision), car_units)
            build = _rk_lower_backend(BRM._rk_plan_completions(base, request), documentation)
            split(build) == decision || error("RK backend: internal: stating the blocks of " *
                "`$(join(sort!(collect(decision)), ", "))` apart changed which predictors " *
                "the model fits")
        end
    end
    BRM.RKBRMI(brmi, build.plan, build_kernel(build.bound);
        program=BRM._RKOnce(build.program), bound=BRM._RKOnce(build.bound), source)
end

Base.@nospecializeinfer function BRM._rk_backend_from_plan(@nospecialize(brmi::BRM.BRMI),
        @nospecialize(plan), @nospecialize(source::BRM.BRMI);
        emitted=BRM._rk_emit_ast(plan; documentation=BRM.brm_documentation(source)), frozen=nothing)
    program = _RKProgram(emitted)
    bound = _rk_bind_program(program, plan; frozen)
    BRM.RKBRMI(brmi, plan, build_kernel(bound);
        program=BRM._RKOnce(program), bound=BRM._RKOnce(bound), source)
end

# Do not call `_rk_translated` or `assign_layout` here: either may evaluate
# model expressions. A reused build describes its original binding only.
BRM._brm_view_rk_parameters(backend::BRM.RKBRMI) =
    backend.model_plan === backend.plan ? parameter_metadata(backend.model) : nothing

# LogDensityProblems shim over the thin-layer sampler query: the packed
# unconstrained coordinates are the sampler space, so no transform sits
# between the sampler and the kernel. The boundary plan re-derives from
# the emission route (pure lowering, no kernel compile) because
# `prepare_sampler` derives its have/bound boundary from it; `model`
# stays exactly `build_kernel` output.
struct RKLogDensityProblem{Q<:SamplerQuery}
    query::Q
end

function BRM.rk_logdensity_problem(backend::BRM.RKBRMI;
        ad_backend,
        u0=nothing)
    u0 = @something u0 BRM._rk_preparation_point(backend)
    translated = _rk_translated(backend)
    query = prepare_sampler(backend.model, translated, u0; backend=ad_backend)
    RKLogDensityProblem(query)
end

BRM.rk_sampler_query(problem::RKLogDensityProblem) = problem.query

# What the query offers: a density alone where it was prepared without an AD
# backend, else value and gradient.
LogDensityProblems.capabilities(::Type{RKLogDensityProblem{Q}}) where {Q} =
    LogDensityProblems.capabilities(Q)
LogDensityProblems.dimension(problem::RKLogDensityProblem) =
    problem.query.layout.total
LogDensityProblems.logdensity(problem::RKLogDensityProblem,
        position::AbstractVector) = problem.query(position)
function ReactiveKernelsPPL.sampler_value_and_gradient!(problem::RKLogDensityProblem,
        gradient::AbstractVector, position::AbstractVector)
    n = LogDensityProblems.dimension(problem)
    length(position) == n && length(gradient) == n || throw(DimensionMismatch(
        "expected $n coordinates and gradient entries, got $(length(position)) and $(length(gradient))"))
    Base.mightalias(gradient, position) && throw(ArgumentError(
        "the gradient destination must not alias the sampler position"))
    sampler_value_and_gradient!(BRM.rk_sampler_query(problem), gradient, position)
end
function LogDensityProblems.logdensity_and_gradient(
        problem::RKLogDensityProblem, position::AbstractVector)
    # Samplers can retain each result at a different point on a trajectory.
    gradient = Vector{Float64}(undef, LogDensityProblems.dimension(problem))
    sampler_value_and_gradient!(problem, gradient, position)
end

Base.@nospecializeinfer BRM.rk_bound_plan(@nospecialize(backend::BRM.RKBRMI)) =
    _rk_translated(backend)

include("rk_generated_replay.jl")

Base.@nospecializeinfer BRM.rk_bound_data(@nospecialize(backend::BRM.RKBRMI)) =
    _rk_graph_inputs(BRM.rk_bound_plan(backend))
Base.@nospecializeinfer BRM._rk_data_inputs(@nospecialize(backend::BRM.RKBRMI)) =
    _rk_bound_inputs(BRM.rk_bound_plan(backend))

# RKPPL binds a data number under a name of its own, alone or beside the
# column's name; `bound_value_inputs` maps each such name to the column's. An
# input bound without a value, such as the response of a prediction, is kept.
Base.@nospecializeinfer function BRM._rk_named_inputs(@nospecialize(rk::BRM.RKBRMI))
    bound = BRM._rk_data_inputs(rk)
    own = ReactiveKernelsPPL.bound_value_inputs(BRM.rk_bound_plan(rk))
    listed = filter(name -> !haskey(own, name) || !haskey(bound, own[name]), keys(bound))
    NamedTuple{map(name -> get(own, name, name), listed)}(map(name -> bound[name], listed))
end

Base.@nospecializeinfer BRM.rk_bound_data(@nospecialize(backend::BRM.RKBRMI),
        source::ReactiveKernels.JAXSource) =
    BRM._rk_jax_bound_data(BRM.rk_bound_plan(backend), source)

function BRM._rk_jax_bound_data(plan, source::ReactiveKernels.JAXSource)
    # Scoped and generated names can lose parts or collide in Python. Only
    # the emitter knows which Julia symbol supplied each prepare_data key.
    inputs = ReactiveKernels.jax_data_inputs(source)
    names = Tuple(Symbol(key) for (key, _) in inputs)
    native = _rk_named_bound_values(plan, Tuple(name for (_, name) in inputs))
    NamedTuple{names}(values(native))
end

# The values of `names` in a binding, data or data-only definitions. JAX names
# scalar data by their authored names; the native binding can hold only their
# internal ports. Request exactly the missing names through RKPPL, which also
# reuses folded data-only definitions.
function _rk_named_bound_values(plan, names::Tuple)
    bound = _rk_bound_inputs(plan)
    missing = Tuple(name for name in names if !haskey(bound, name))
    values = isempty(missing) ? bound : merge(bound, frozen_values(plan, missing).values)
    NamedTuple{names}(Tuple(values[name] for name in names))
end

# rk_centering_cells (src/rk_centering_cells.jl): the backend's program with
# `definitions` appended, bound and built as `rk_bound_plan(rk)` and `rk.model`
# are; the values it checks the location weights on; layout entries and names.
Base.@nospecializeinfer function BRM._rk_centering_build(@nospecialize(rk::BRM.RKBRMI),
        definitions::Expr)
    bound = _rk_bind_program(_rk_program(rk), rk.plan; frozen=_rk_frozen(rk),
        graph_plan=rk.model_plan, extra=definitions, keep=rk.keep)
    (; model=build_kernel(bound), plan=bound)
end
Base.@nospecializeinfer function BRM._rk_centering_values(@nospecialize(rk::BRM.RKBRMI),
        names::Vector{Symbol})
    # The weight checks read by name. A NamedTuple here specializes every
    # projection on the input names, even when only the names differ.
    selected = Dict{Symbol,Any}()
    isempty(names) && return selected
    plan = BRM.rk_bound_plan(rk)
    bound = _rk_bound_inputs(plan)
    missing = Symbol[]
    for name in names
        isdefined(bound, name) || push!(missing, name)
    end
    # Top-level data definitions freeze directly; plate-scoped data-only cell
    # values (names containing `.`) are read through the model's value query.
    top = Tuple(name for name in missing if !occursin('.', String(name)))
    scoped = Tuple(name for name in missing if occursin('.', String(name)))
    values = isempty(top) ? bound : merge(bound, frozen_values(plan, top).values)
    if !isempty(scoped)
        u0 = zeros(Float64, length(coordinate_names(rk.model.layout)))
        values = merge(values, prepare_query(rk.model, plan, scoped)(u0))
    end
    for name in names
        selected[name] = getfield(values, name)
    end
    selected
end
# A plate Dirichlet packs its unconstrained values in an identity array.
# Its per-member simplex is recorded on the cell geometry instead.
function _rk_centering_transform(layout, entry)
    cell = get(layout.cell_geometries, entry.name, nothing)
    cell === nothing && return entry.transform
    cell.geometry.support === :simplex ? :simplex : :cell_geometry
end
Base.@nospecializeinfer function BRM._rk_centering_entries(@nospecialize(built))
    layout = built.layout
    latents = layout.cell_latents
    geoms = layout.cell_geometries
    Dict{Symbol,NamedTuple}(
        (haskey(latents, entry.name) ? first(latents[entry.name]) :
         haskey(geoms, entry.name) ?
             (haskey(layout.name_paths, entry.name) ?
                 Symbol(join(layout.name_paths[entry.name], ".")) :
                 geoms[entry.name].name) :
             entry.name) =>
            (; transform=_rk_centering_transform(layout, entry),
               entry.offset, entry.size)
        for entry in layout.entries)
end
Base.@nospecializeinfer BRM._rk_centering_coordinate_names(@nospecialize(built)) =
    coordinate_names(built.layout)

# A binding's data: its columns, and the frozen values RK preparation takes as
# HAVE values in place of the definitions it folds (not in `columns`).
function _rk_bound_inputs(bound)
    hasproperty(bound, :frozen) || return _rk_bound_columns(bound.columns)
    folded = [name for name in keys(bound.frozen.values) if !haskey(bound.columns, name)]
    isempty(folded) && return _rk_bound_columns(bound.columns)
    merge(_rk_bound_columns(bound.columns),
        NamedTuple{Tuple(folded)}(Tuple(bound.frozen.values[name] for name in folded)))
end
# Everything the binding's graph takes besides `:unconstrained`: the data, then
# each function the program captures, which RKPPL makes an input of the graph
# under a name of its own. RKPPL's record leaves out an absent column and a
# second name of one column; the data here keeps both.
function _rk_graph_inputs(bound)
    data = _rk_bound_inputs(bound)
    inputs = bound_inputs(bound)
    # A filter that held `data` would be compiled for every model's columns.
    captured = Symbol[]
    for name in keys(inputs)
        haskey(data, name) || push!(captured, name)
    end
    merge(data, NamedTuple{Tuple(captured)}(inputs))
end
function _rk_bound_columns(columns)
    names = Tuple(keys(columns))
    NamedTuple{names}(Tuple(columns[name] for name in names))
end

# Rebind the first replay's complete plan: beside its lowering, it carries
# response cell ranks supplied by BRM. Rebuilding a bare lowering drops those
# declarations and changes omitted gathered responses into scalar placeholders.
# RKPPL's bind_data replaces the columns while retaining that binding metadata.
Base.@nospecializeinfer BRM._rk_design_lowering(@nospecialize(replay::BRM.RKBRMI)) =
    BRM.rk_bound_plan(replay)
# The definitions a kind of design binds frozen: those binding evaluates from
# the `fixed` inputs (and values already frozen) alone, as the replay `replay`
# bound them, beside the replay's own frozen values; `nothing` when there are
# none. Binding reads each value off the replay's binding, without evaluating
# it again. A value preparation folds instead is left to preparation: frozen,
# a binding would list it among its inputs, which `reprocess` does not.
#
# The exception is a fitted tuple, which is an `hsgp` term's fitted basis
# (src/rk_smooth_program.jl). A tuple is no bound column, so preparation folds
# it from the term's fit-role inputs at every binding, which for a term with a
# projection is a pass over the training rows. It is frozen like a fitted
# column in the internal plan. The binder's public inputs keep the first
# replay's names, so caching this tuple does not add an argument for callers.
Base.@nospecializeinfer function BRM._rk_design_frozen(@nospecialize(replay::BRM.RKBRMI), fixed)
    bound = BRM.rk_bound_plan(replay)
    held = hasproperty(bound, :frozen) ? keys(bound.frozen.values) : ()
    fitted = BRM._rk_fitted_definitions(BRM._rk_retained_program(replay), replay.plan,
        union(fixed, held))
    names = [name for name in keys(fitted) if haskey(bound.columns, name) && !(name in held)]
    folded = [name for name in keys(fitted) if !haskey(bound.columns, name) && !(name in held)]
    if !isempty(folded)
        values = frozen_values(bound, folded).values
        append!(names, name for name in folded if values[name] isa Tuple)
    end
    isempty(names) && return nothing
    frozen_values(bound, union(held, names))
end
BRM._rk_bind_design_plan(lowering, columns, frozen) = frozen === nothing ?
    bind_data(lowering, columns) : bind_data(lowering, columns; frozen)
BRM._rk_plan_columns(plan) = _rk_graph_inputs(plan)

# A cell latent is packed using data-only shapes, offsets and a total size.
# A replay has already bound these at its new level counts; replacing its
# fitted level tables alone leaves the packed-coordinate reader at that size.
# RKPPL's cell_latents identifies the shape definitions. Follow their own
# data-only descendants, without guessing compiler names, and evaluate them
# in the fit graph with the fitted level tables as HAVE. Observation indices
# still come from the design, and supplied effects keep their new shapes.
Base.@nospecializeinfer function BRM._rk_member_layout_inputs(
        @nospecialize(rk), @nospecialize(levels), @nospecialize(inputs))
    members = Symbol[name for (name, input) in BRM._brm_named_entries(inputs)
        if haskey(input, :member)]
    isempty(members) && return (;)
    plan = BRM.rk_bound_plan(rk)
    names = Set{Symbol}(dims for (site, dims) in values(plan.cell_latents)
        if any(block -> site === block || startswith(string(site), string(block, ".")), members))
    isempty(names) && return (;)
    definitions = Dict(a.name => a.expr for declarations in (plan.assignments, plan.derived)
        for a in declarations)
    known = union(keys(rk.model.spec.ports), keys(definitions), keys(plan.columns))
    pending = Dict{Symbol,Int}()
    followers = Dict{Symbol,Vector{Symbol}}()
    for (name, expression) in definitions
        reads = intersect(BRM._rk_source_symbols!(Set{Symbol}(), expression), known)
        pending[name] = length(reads)
        for source in reads
            push!(get!(followers, source, Symbol[]), name)
        end
    end
    queue = collect(names)
    for source in queue
        for name in get(followers, source, Symbol[])
            name in names && continue
            pending[name] -= 1
            pending[name] == 0 || continue
            push!(names, name)
            push!(queue, name)
        end
    end
    fitted = merge(BRM.rk_bound_data(rk), levels)
    want = Tuple(sort!([name for name in names if haskey(fitted, name)]; by=string))
    have = Tuple(name for name in keys(fitted) if !(name in names))
    bound = NamedTuple{have}(map(name -> fitted[name], have))
    read = ReactiveKernels.prepare(rk.model.spec; have, want, bound)
    resolved = read()
    NamedTuple{want}(resolved isa Tuple ? resolved : (resolved,))
end

include("rk_new_population.jl")
include("rk_cpp_data.jl")

# Validation reads the graph's data-only definitions, never reevaluates BRM's
# planning expressions. Reuse materialized columns; RKPPL's frozen_values
# evaluates only the requested definitions that preparation normally folds.
# These are validation values, not additional inputs to the returned plan.
function BRM._rk_design_check_values(bound, sources)
    values = Dict{Symbol,Any}(column => bound.columns[name]
        for (column, name) in sources if haskey(bound.columns, name))
    folded = [name for (column, name) in sources if !haskey(values, column)]
    if !isempty(folded)
        computed = frozen_values(bound, folded).values
        for (column, name) in sources
            haskey(values, column) || (values[column] = computed[name])
        end
    end
    values
end

function BRM.rk_restore_draws(backend::BRM.RKBRMI, U::AbstractMatrix)
    restore_draws(backend.model.layout, U)
end

# Cross-backend coordinate transport (src/coordinate_transport.jl).
Base.@nospecializeinfer BRM._rk_layout_parameters(@nospecialize(backend::BRM.RKBRMI)) =
    parameter_metadata(backend.model.layout)
# The assertion keeps callers' loops typed: RKPPL's `coordinate_names` returns
# a `Vector{Symbol}`, which inference no longer sees through the backend.
Base.@nospecializeinfer BRM._rk_layout_coordinate_names(@nospecialize(backend::BRM.RKBRMI)) =
    coordinate_names(backend.model.layout)::Vector{Symbol}
# The declarations the layout holds at zero length, which name no coordinate:
# a single-level treatment-coded factor's coefficient block, for one. A
# parameter is held under its entry's name, and named, in its coordinates and
# in BRM's coordinate records, by its authored path, which can differ: a `@plate`
# cell latent `z` is the entry `_rkppl_latent_z` with coordinates `z.<cell>…`,
# and every cell empty leaves it no coordinate (snag brm-start-rkbrmi-7ae680c8).
Base.@nospecializeinfer function BRM._rk_layout_empty_declarations(
        @nospecialize(backend::BRM.RKBRMI))
    layout = backend.model.layout
    empty = Set{Symbol}(entry.name for entry in layout.entries if entry.size == 0)
    isempty(empty) && return empty
    for parameter in parameter_metadata(layout)
        parameter.ncoordinates == 0 && push!(empty, Symbol(join(parameter.path, ".")))
    end
    empty
end
# Each packed coordinate's layout transform, in coordinate order.
Base.@nospecializeinfer function BRM._rk_layout_coordinate_transforms(
        @nospecialize(backend::BRM.RKBRMI); centering=false)
    layout = backend.model.layout
    transforms = fill(:unassigned, layout.total)
    for entry in layout.entries
        transform = centering ? _rk_centering_transform(layout, entry) : entry.transform
        transforms[entry.offset:(entry.offset + entry.size - 1)] .= transform
    end
    any(==(:unassigned), transforms) && error(
        "brm_coordinate_transport: internal: the RK layout leaves coordinates " *
        "without an entry")
    transforms
end
Base.@nospecializeinfer BRM._rk_bound_coordinate_names(@nospecialize(backend::BRM.RKBRMI)) =
    coordinate_names(assign_layout(_rk_translated(backend)))::Vector{Symbol}
BRM._rk_plan_coordinate_names(plan) = coordinate_names(assign_layout(plan))
# Geometry arguments belong to this binding. A replay shares the executable
# graph, but its bounds and totals may differ from the original layout's data.
Base.@nospecializeinfer _rk_bound_layout(@nospecialize(backend::BRM.RKBRMI)) =
    assign_layout(_rk_translated(backend))
# A forecast replay (`reprocess(...; resample_covariates)`) has coordinates of
# its own, so it builds the kernel of its own binding.
BRM._rk_rebuild_model(backend::BRM.RKBRMI) = build_kernel(_rk_translated(backend))
# RKPPL's own comparison, the one every query preparation makes.
Base.@nospecializeinfer BRM._rk_generates_program(@nospecialize(backend::BRM.RKBRMI),
    @nospecialize(model)) = _rk_plan_generates_program(_rk_translated(backend), model)
Base.@nospecializeinfer function _rk_plan_generates_program(@nospecialize(plan), @nospecialize(model))
    try
        ReactiveKernelsPPL._check_built_program(model, plan)
    catch err
        err isa ContractValidationError || rethrow()
        # Another program, or a binding that generates none: building its
        # kernel then raises RKPPL's own error.
        return false
    end
    true
end
# Each packed coordinate's constrained lower bound under a `:floored`
# transform (`lo + exp(u)`); `NaN` for other transforms or an unresolved bound.
function BRM._rk_layout_coordinate_floors(backend::BRM.RKBRMI)
    layout = _rk_bound_layout(backend)
    floors = fill(NaN, layout.total)
    for entry in layout.entries
        entry.transform === :floored && entry.lo isa Real &&
            (floors[entry.offset:(entry.offset + entry.size - 1)] .= entry.lo)
    end
    floors
end
# Each packed coordinate's constrained bounds `(lower, upper)` under a bounded
# transform (`:interval`, `:floored`, `:upper`, `:bounded`), as two vectors;
# `NaN` where the transform states none or the bound is not one number.
Base.@nospecializeinfer function BRM._rk_layout_coordinate_bounds(@nospecialize(backend::BRM.RKBRMI))
    layout = _rk_bound_layout(backend)
    lower, upper = fill(NaN, layout.total), fill(NaN, layout.total)
    at(b, k) = b isa AbstractArray{<:Real} ? Float64(b[k]) :
        b isa Real ? Float64(b) : NaN
    for entry in layout.entries
        entry.transform in (:interval, :floored, :upper, :bounded) || continue
        for k in 1:entry.size
            lower[entry.offset + k - 1] = at(entry.lo, k)
            upper[entry.offset + k - 1] = at(entry.hi, k)
        end
    end
    lower, upper
end
BRM._rk_constrained_values(backend::BRM.RKBRMI, u::AbstractVector) =
    constrain(_rk_bound_layout(backend), u)
BRM._rk_unconstrained_point(backend::BRM.RKBRMI, values::NamedTuple) =
    unconstrain(_rk_bound_layout(backend), values)

# NLME evaluation (src/nlme_view.jl): the prepared `:pointwise` query and its
# evaluation at a packed unconstrained point, and the sampler query whose
# reverse sweep also retains those pointwise densities (reverse-mode Enzyme
# only; RK refuses other backends when preparing it).
function BRM._rk_pointwise_query(backend::BRM.RKBRMI)
    prepare_query(backend.model, _rk_translated(backend), :pointwise)
end
BRM._rk_pointwise_values(query, u::AbstractVector) = query(u)
# Sparse Laplace passes RK's cell-query keywords through (its own locality,
# shared-prefix `partitioned` and `u0`); NLME units and connected units name
# their partition and unit point and always run strict.
BRM._rk_nlme_cell_query(backend::BRM.RKBRMI, observations::Tuple; kwargs...) =
    prepare_cell_query(backend.model, _rk_translated(backend), observations; kwargs...)
BRM._rk_nlme_cell_query(backend::BRM.RKBRMI, observations::Tuple, partitioned, unit) =
    BRM._rk_nlme_cell_query(backend, observations; locality=:error, partitioned, u0=unit)
BRM._rk_spl_cell_whole(query::CellQuery) =
    any(entry -> entry.status === :whole, ReactiveKernels.partition_locality(query))
BRM._rk_nlme_cell_value(query::CellQuery, point, row::Int) =
    query(point, row)
BRM._rk_spl_cell_batch(f, query, u) = with_cell_batch(f, query, u)
# RK partitions whole layout entries by the name it gives them, which a cell
# latent's entry does not share with its coordinates. Read that from the layout.
function BRM._rk_spl_partitioned(backend::BRM.RKBRMI, integrated)
    layout = backend.model.layout
    marked = falses(layout.total)
    marked[integrated] .= true
    entries = [e for e in layout.entries if any(view(marked, e.offset:(e.offset + e.size - 1)))]
    for e in entries
        all(view(marked, e.offset:(e.offset + e.size - 1))) || BRM._brm_nlme_error(
            "brm_laplace_problem: internal: layout entry `$(e.name)` is only partly integrated")
    end
    Tuple(e.name => collect(1:(isempty(e.dims) ? e.size : first(e.dims))) for e in entries)
end
BRM._rk_spl_cell_footprint(query::CellQuery; shared=true) =
    shared ? partition_footprint_kernel(query.kernel) :
        partition_footprint_kernel(query; shared=false)
function BRM._rk_spl_cell_reads(footprint, u, row; context=u)
    reads = footprint(context, row).unconstrained
    reads === :whole ? collect(eachindex(u)) : reads
end
function BRM._rk_spl_factor_queries(backend::BRM.RKBRMI, observation::Symbol;
        partitioned=nothing, u0=nothing)
    cache_options = partitioned === nothing ? (;) : (; partitioned, u0)
    factors = prepare_cell_factors(backend.model, _rk_translated(backend), observation;
        locality=:error, cache_options...)
    function query(part)
        value = prepare_cell_factor_query(factors, part)
        footprint = partitioned === nothing ? partition_footprint_kernel(value.kernel) :
            partition_footprint_kernel(value; shared=false)
        (; value, footprint)
    end
    (; factors, cached=partitioned !== nothing, outer=query(:outer),
        terms=[query(j) for j in eachindex(cell_reductions(factors))])
end
BRM._rk_spl_factor_rows(q, j, i) = reduction_rows(q.factors, j, i)
function BRM._rk_spl_factor_reads(q, u, args...)
    reads = q.footprint(u, args...).unconstrained
    reads === :whole ? collect(eachindex(u)) : reads
end
# Supplied key columns extend the input program, so this binding needs its own
# build. Lower the backend's existing emitted program and preserve frozen fit
# values. Derived columns must not be rebound as supplied inputs.
function BRM._rk_nlme_partition_context(backend::BRM.RKBRMI, cells, keys, partitioned)
    unbound, columns = _rk_lower_program(_rk_program(backend), backend.plan;
        frozen=_rk_frozen(backend), keep=backend.keep)
    taken = Set(Symbol.(Base.keys(BRM.rk_bound_data(backend))))
    key_columns = Dict{Symbol,Any}()
    by = Pair{Symbol,Symbol}[]
    observations = Symbol[]
    for (g, cell) in enumerate(cells)
        key = Symbol("brm_nlme_unit_", g)
        while key in taken
            key = Symbol(key, "_")
        end
        push!(taken, key)
        key_columns[key] = keys[g]
        append!(observations, cell.names)
        append!(by, (name => key for name in cell.names))
    end
    bound = bind_data(unbound, merge(columns, key_columns))
    built = build_kernel(bound)
    coordinate_names(built.layout) == coordinate_names(backend.model.layout) ||
        BRM._brm_nlme_error("brm_nlme_model: adding observation partition keys " *
            "changed the packed parameter layout")
    (; built, bound, observations=Tuple(observations), by=(; by...), partitioned)
end

# BRM supplies semantic ownership; the public RKPPL declaration assigns each
# parameter's constrained first axis to those same integer unit keys. The
# labels repeat cyclically over packed coordinates, including compressed
# transforms with fewer packed coordinates than first-axis entries. Entirely
# shared entries stay undeclared; shared positions in mixed entries use `missing`.
BRM._rk_nlme_partitioned(backend::BRM.RKBRMI, view::BRM.BRMNLMEView) =
    BRM._rk_nlme_partitioned(backend, view.subject)

function BRM._rk_nlme_partitioned(backend::BRM.RKBRMI, owner::Vector{Int})
    declarations = Pair{Symbol,Vector{Union{Missing,Int}}}[]
    for entry in backend.model.layout.entries
        positions = entry.offset:(entry.offset + entry.size - 1)
        owners = @view owner[positions]
        any(!iszero, owners) || continue
        n = isempty(entry.dims) ? entry.size : first(entry.dims)
        uniform = all(==(first(owners)), owners)
        n > 0 && (uniform || (n <= length(owners) &&
            all(j -> owners[j] == owners[mod1(j, n)], eachindex(owners)))) ||
            BRM._brm_nlme_error("brm_nlme_model: parameter `$(entry.name)` " *
                "cannot represent its subject ownership on its first axis")
        axis_owners = n > length(owners) ? fill(first(owners), n) : view(owners, 1:n)
        labels = Union{Missing,Int}[iszero(owner) ? missing : owner
            for owner in axis_owners]
        push!(declarations, entry.name => labels)
    end
    # Units that own no coordinate (a model whose `subject_group` names units
    # with no draws of their own) are RKPPL's `partitioned = :none`: every
    # coordinate is shared, and shared values with no row form, such as a
    # multigroup HSGP's weights, are computed once for all cells. An empty
    # declaration leaves them undeclared, and the strict locality check then
    # refuses them (snag brm-svi-fit-refu-d79b878a).
    isempty(declarations) ? :none : declarations
end

BRM._rk_nlme_partition_query(context, unit) =
    prepare_partition(context.built, context.bound, context.observations;
        by=context.by, locality=:error, partitioned=context.partitioned, u0=unit)
BRM._rk_nlme_is_partition_separability_error(error) =
    error isa ReactiveKernels.PartitionSeparabilityError
BRM._rk_nlme_is_partition_locality_error(error) =
    error isa ReactiveKernels.PartitionLocalityError
BRM._rk_nlme_is_numerical_failure(error) = error isa ReactiveKernels.NumericalFailure
BRM._rk_nlme_partition_labels(query) = partition_labels(query)
BRM._rk_nlme_partition_value(query, point, label) = query(point, label)

_rk_nlme_footprint_indices(read, point) =
    read === :whole ? collect(eachindex(point)) : read

# Public value-query footprint contract (rkppl-use §14). The last argument
# fills the planned partition's plan port; footprint lowering does its own
# bookkeeping. It is not an inspection of the query's private plans.
BRM._rk_nlme_partition_query_footprint(query, point, label) =
    _rk_nlme_footprint_indices(
        partition_footprint(query.kernel, point, label, nothing).unconstrained, point)
BRM._rk_nlme_cell_footprint_query(query::CellQuery) =
    partition_footprint_kernel(query.kernel)
BRM._rk_nlme_cell_footprint(query, point, row) =
    _rk_nlme_footprint_indices(query(point, row).unconstrained, point)
BRM._rk_nlme_raw_cell_footprint(query, point, row) =
    query(point, row).unconstrained

# The whole-model sampler is prepared on first use. Only the lockstep gradients
# (`brm_nlme_loglikelihoods_and_gradients`) and the per-unit Laplace read it, so a
# model that SVI, SAEM's per-subject route or the unit problems fit never compiles
# it: on a 33-unit, 890-coordinate model its preparation was 75 s of the model's
# cold preparation, 70 s of it compilation. Without `u0` it is prepared at
# `BRM._rk_preparation_point`, computed then too.
function BRM._rk_retained_pointwise_sampler(backend::BRM.RKBRMI; ad_backend, u0=nothing)
    (; backend, ad_backend, u0, cached=Ref{Any}(nothing), lock=ReentrantLock())
end

function _rk_retained_pointwise_prepared(state)
    lock(state.lock) do
        state.cached[] === nothing || return state.cached[]
        u0 = @something state.u0 BRM._rk_preparation_point(state.backend)
        state.cached[] = prepare_sampler(state.backend.model,
            _rk_translated(state.backend), u0; backend=state.ad_backend,
            retain=(:pointwise,))
    end
end

BRM._rk_value_gradient_and_pointwise!(state::NamedTuple, gradient::Vector{Float64},
        u::Vector{Float64}) =
    BRM._rk_value_gradient_and_pointwise!(_rk_retained_pointwise_prepared(state),
        gradient, u)
function BRM._rk_value_gradient_and_pointwise!(query::SamplerQuery,
        gradient::Vector{Float64}, u::Vector{Float64})
    value, gradient, retained = sampler_value_gradient_and_retained!(query, gradient, u)
    value, gradient, retained.pointwise
end

# The prior and its coordinate Jacobian are separate RK graph nodes. Preparing
# them independently of the likelihood lets NLME evaluate the population prior
# once per objective, without running any subject observation cells. Prepare
# them on first use so a conditional-only NLME fit keeps its construction cost.
function BRM._rk_nlme_population_prior(backend::BRM.RKBRMI,
        unit::Vector{Float64}, ad_backend)
    (; backend, unit, ad_backend, cached=Ref{Any}(nothing), lock=ReentrantLock())
end

function _nlme_population_prior_bundle(state)
    lock(state.lock) do
        state.cached[] === nothing || return state.cached[]
        backend, unit, ad_backend = state.backend, state.unit, state.ad_backend
        plan = _rk_translated(backend)
        built = backend.model
        value = prepare_query(built, plan, :prior)
        jacobian = prepare_query(built, plan, :log_jacobian)
        gradient = prepare_query_ad(prepare_ad, built, plan, :prior, ad_backend, unit)
        jacobian_gradient = prepare_query_ad(prepare_ad, built, plan,
            :log_jacobian, ad_backend, unit)
        state.cached[] = (; value, jacobian, gradient, jacobian_gradient)
    end
end

function BRM._rk_nlme_population_prior_value(state, u::Vector{Float64})
    bundle = _nlme_population_prior_bundle(state)
    bundle.value(u) + bundle.jacobian(u)
end

function BRM._rk_nlme_population_prior_value_gradient(state, u::Vector{Float64})
    bundle = _nlme_population_prior_bundle(state)
    value, gradient = ad_value_and_gradient(bundle.gradient, u)
    jacobian, jacobian_gradient = ad_value_and_gradient(bundle.jacobian_gradient, u)
    value + jacobian, gradient + jacobian_gradient
end

function BRM._rk_spl_remaining_prior(state, fields)
    backend = state.backend
    catalogue = try
        _rk_density_catalogue(backend)
    catch err
        # Some plans, including finite integer marginalization, only expose
        # the complete prior. Keep using that prior when it cannot be split.
        err isa ReactiveKernelsPPL.ContractValidationError || rethrow()
        return false
    end
    expected = Dict(first(indices) => indices for indices in fields)
    events = collect(catalogue)
    selected = empty(events)
    removed = Set{Int}()
    for event in events
        if event.kind === :prior
            owned = factor_coordinates(catalogue, event)
            if !isempty(owned) && get(expected, first(owned), nothing) == owned
                first(owned) in removed && return false
                push!(removed, first(owned))
                continue
            end
        end
        push!(selected, event)
    end
    length(removed) == length(fields) || return false
    rest = select_factors(catalogue, selected)
    model, plan = backend.model, _rk_translated(backend)
    query = prepare_query(model, plan, rest; u0=state.unit)
    ad = Ref{Any}(nothing)
    function gradient(point)
        if ad[] === nothing
            ad[] = prepare_query_ad(prepare_ad, model, plan, rest, state.ad_backend, state.unit)
        end
        ad_value_and_gradient(ad[], point)
    end
    (; value=point -> query(point), gradient)
end

# SVI's authored prior split (`_BRMSVIAuthoredPrior`, src/nlme_svi.jl): every
# authored prior and coordinate-Jacobian event of the catalogue goes to the
# bucket of the one unit whose coordinates it owns or structurally reads
# (`owner`, 0 for none; reads include hyperparents and both branch arms), or to
# the global bucket 1. Each nonempty bucket is one compact native query over
# its own support.
include("rk_svi_ownership.jl")
include("rk_svi_kernels.jl")
BRM._rk_svi_factor_queries(backend::BRM.RKBRMI, unit::Vector{Float64},
        ad_backend, owner::Vector{Int}, n::Int) = BRM._rk_svi_factor_queries(
    backend, unit, ad_backend, owner, n, BRM._rk_svi_factors(backend, unit))

BRM._rk_svi_factor_coordinates(query) = query.coordinates
BRM._rk_svi_factor_value_gradient(query, base::Vector{Float64},
    active::Vector{Float64}) = ad_value_and_gradient(query, base, active)

# The Gaussian NLME view uses one primal observations query and one set of
# colored η directions. Direction k moves margin k for every subject; their
# responses are conditionally independent, so each output sees only its own
# subject's component of that direction.
BRM._rk_observation_query(backend::BRM.RKBRMI) =
    prepare_query(backend.model, _rk_translated(backend), :observations)
BRM._rk_observation_values(query, u::AbstractVector) = query(u)

struct _LazyObservationPushforward{F}
    prepare::F
    cached::BRM._RKOnce
end

function BRM._rk_observation_pushforward(backend::BRM.RKBRMI,
        view::BRM.BRMNLMEView, unit::Vector{Float64}, ad_backend)
    _LazyObservationPushforward(BRM._RKOnce()) do
        _prepare_observation_pushforward(backend, view, unit, ad_backend)
    end
end

function _prepare_observation_pushforward(backend, view, unit, ad_backend)
    neta = maximum(length, view.subject_coordinates)
    directions = ntuple(neta) do k
        direction = zeros(Float64, length(unit))
        for block in view.subject_coordinates
            k <= length(block) && (direction[block[k]] = 1.0)
        end
        direction
    end
    query = prepare_query_ad(prepare_ad_pushforward, backend.model,
        _rk_translated(backend), :observations, ad_backend,
        directions, unit)
    (; query, directions)
end
BRM._rk_observation_value_and_pushforward(bundle, u::AbstractVector) =
    ad_value_and_pushforward(bundle.query, bundle.directions, u)
function BRM._rk_observation_value_and_pushforward(lazy::_LazyObservationPushforward, u::AbstractVector)
    bundle = BRM._rk_once!(lazy.prepare, lazy.cached)
    BRM._rk_observation_value_and_pushforward(bundle, u)
end

# Cut posteriors (`src/cut.jl`). The coordinate cut lowers the joint program
# with its upstream declarations pinned (RKPPL `merge`, scoped names such as
# `b_p_subject.tau`) once, and binds each draw's pins as data.
function BRM._rk_cut_lowering(joint::BRM.RKBRMI, pins::NamedTuple)
    program = _rk_program(joint)
    columns = BRM._rk_source_data_columns(joint.plan, program.emitted)
    lowered = lower_rkppl(Base.merge(_rk_target_model(program), pins), columns;
        conditioned=BRM._rk_conditioned_names(joint.plan), keep=joint.keep)
    (; lowered, columns)
end
BRM._rk_cut_bind(lowering, pins::NamedTuple) = bind_data(lowering.lowered,
    merge(Dict{Symbol,Any}(lowering.columns), Dict{Symbol,Any}(pairs(pins))))
BRM._rk_build_plan(plan) = build_kernel(plan)
BRM._rk_built_coordinate_names(built) = collect(Symbol, coordinate_names(built.layout))
BRM._rk_cut_target(built, plan; ad_backend, u0) = RKLogDensityProblem(
    prepare_sampler(built, plan, u0; backend=ad_backend))

function BRM._rk_reporting_queries(rk::BRM.RKBRMI)
    plan = _rk_translated(rk)
    prepare_query(rk.model, plan, :prior), prepare_query(rk.model, plan, :likelihood)
end

function BRM._rk_grid_predictive(rk::BRM.RKBRMI)
    plan = _rk_translated(rk)
    keys(predictive_targets(rk.model, plan)), prepare_predictive(rk.model, plan)
end

# A backend's summed observation log density at an unconstrained point.
function BRM._rk_likelihood_reader(rk::BRM.RKBRMI)
    query = prepare_query(rk.model, _rk_translated(rk), :likelihood)
    u -> query(Vector{Float64}(u))
end

# A mixture response's `n x K` component-membership probabilities at an
# unconstrained point (`src/rk_membership.jl`): RKPPL's discrete-latent
# posterior of the component each row of the response sums out, computed in
# the graph (rkppl-use §14, "Discrete latents").
function BRM._rk_membership_reader(rk::BRM.RKBRMI, response::Symbol)
    query = prepare_discrete_latents(rk.model, _rk_translated(rk))
    function read(u)
        latents = query(Vector{Float64}(u))
        getproperty(latents, response).probabilities
    end
end

# One row of the emitted Vecchia law, read through RKPPL's indexed plate query
# (0.1.244). The row depends on the field's lengths and channel parameters
# alone, so those packed positions are the query's only active coordinates and
# no field-length vector passes through a row's pullback. The last coefficient
# is the conditional SD; the variational map uses its logarithm.
function BRM._rk_svi_conditional_reader(rk::BRM.RKBRMI, record, base, positions, ad_backend)
    bound = BRM.rk_bound_data(rk)
    name(key) = Symbol(record.declaration, ".", getproperty(record.locals, key))
    layout_query = ReactiveKernels.prepare(rk.model.spec; have=Tuple(keys(bound)),
        want=name(:conditional_layout), bound)
    layout = layout_query()
    factor = name(:conditional_factor)
    if isempty(positions)
        # With every hyperparameter fixed the rows read data alone. RKPPL then
        # binds the whole value frozen, and the graph has no plate left to index.
        # Each pattern and channel has one immutable row.
        table = haskey(bound, factor) ? bound[factor] :
            only(values(BRM._rk_value_reader(rk, (factor,))(base)))
        constant_rows = Dict{Tuple{Int,Int},Matrix{Float64}}()
        rows = map(eachindex(layout.inputs)) do k
            get!(constant_rows, (layout.pattern[k], layout.channel[k])) do
                values = reshape(collect(Float64, table[k]), :, 1)
                values[end, 1] = log(values[end, 1])
                values
            end
        end
        return (; layout, rows,
            coefficients=(hyper, k, derivatives; scale_only=false) -> rows[k])
    end

    built, plan = rk.model, _rk_translated(rk)
    target = indexed_value(factor)
    selection = (; base, coordinates=positions, locality=:error)
    row = prepare_query(built, plan, target; selection...)
    sample = base[positions]
    # Prepare on a long row; one preparation serves rows of every length.
    k = argmax(length.(layout.inputs))
    pullback = prepare_query_ad(prepare_ad_pullback, built, plan, target, ad_backend,
        zero(row(sample, k)), sample, k; selection...)
    # A collapsed curvature probe or a non-finite diagnostic may read a row from
    # another worker. The prepared query and its differentiation storage belong
    # to one caller at a time, so a whole read holds the lock.
    guard = ReentrantLock()
    # `scale_only` takes the conditional SD's derivatives alone, in one
    # pullback. The coefficients' derivatives are then NaN, so a caller that
    # read them could not mistake them for zeros.
    function coefficients(hyper, k, derivatives; scale_only=false)
        lock(guard) do
            values = row(hyper, k)
            n = length(values)
            J = zeros(n, derivatives ? 1 + length(hyper) : 1)
            J[:, 1] .= values
            scale = J[n, 1]
            if derivatives
                scale_only && (J[1:n-1, 2:end] .= NaN)
                bar = zeros(n)
                for j in (scale_only ? n : 1):n
                    bar[j] = 1.0
                    J[j, 2:end] .= ad_pullback(pullback, bar, hyper, k)
                    bar[j] = 0.0
                end
            end
            logsd, slopes = BRM._svi_sweep_logsd(scale, view(J, n, 2:size(J,2)))
            J[n, 1] = logsd
            J[n, 2:end] .= slopes
            J
        end
    end
    (; layout, coefficients, rows=nothing)
end

# Use the program's own fitted group and step positions for the level map.
function BRM._rk_cdar_fitted_rows(rk::BRM.RKBRMI, rows)
    bound = BRM.rk_bound_data(rk)
    read = ReactiveKernels.prepare(rk.model.spec; have=keys(bound), want=rows, bound)
    read()
end

# A data-only graph shared by the public frame and the native sampler. Bind
# the fitted design once. Only the sparse columns and spatially transformed
# weights cross into the chain accessors, never the observations.
@kernel _brm_cdar_projection(groups, n_groups, numeric, categorical, walks, n_common, factor) = begin
    means = BRM._adaptive_cdar_group_means(groups, n_groups, numeric, categorical, walks)
    columns, weights = BRM._adaptive_cdar_projection_weights(means)
    projected, common = BRM._adaptive_cdar_spatial_weights(weights, n_common, factor)
    return columns, projected, common
end

function BRM._adaptive_cdar_project(::BRM.RKBRMI, inputs)
    read = ReactiveKernels.prepare(_brm_cdar_projection; bound=inputs)
    read()
end

# Graph values of a backend at an unconstrained point, from one prepared query.
function _rk_value_query(rk, names)
    bound = BRM.rk_bound_data(rk)
    ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=names, bound)
end

function BRM._rk_graph_value_type(rk::BRM.RKBRMI, name::Symbol)
    ports = rk.model.spec.ports
    haskey(ports, name) ? ReactiveKernels.valtype(ports[name]) : Any
end

function _rk_query_values(query, names, args...)
    values = query(args...)
    length(names) == 1 && return NamedTuple{names}((values,))
    values isa NamedTuple ? NamedTuple{names}(Tuple(values[n] for n in names)) :
        NamedTuple{names}(Tuple(values))
end

function BRM._rk_value_reader(rk::BRM.RKBRMI, names::Tuple{Vararg{Symbol}})
    query = _rk_value_query(rk, names)
    u -> _rk_query_values(query, names, Vector{Float64}(u))
end

function BRM._rk_spl_value_reads(rk::BRM.RKBRMI, names::Tuple, u0)
    query = _rk_value_query(rk, names)
    reads = partition_footprint_kernel(query)(u0).unconstrained
    reads === :whole ? collect(eachindex(u0)) : reads
end

# Last, when every method above exists.
include("rk_workload.jl")
BRM._WORKLOADS && @compile_workload _RKWorkload.build()

end
