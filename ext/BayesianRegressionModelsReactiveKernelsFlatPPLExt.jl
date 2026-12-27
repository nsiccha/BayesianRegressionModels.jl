module BayesianRegressionModelsReactiveKernelsFlatPPLExt

# FlatPPL programs (`ReactiveKernels.flatppl_source`, `ReactiveKernelsPPL.flatppl_model`)
# of BRM terms, response families, state emissions and keyed member collections.
# Some native helpers mutate arrays, throw exceptions or dispatch on the data shape. Each gets a form
# that FlatPPL alone reads, by a method of `translate_call`. A source registered with
# `ReactiveKernels.register_source_provider!` would go to JAX and C++ too.

using BayesianRegressionModels
using LinearAlgebra: LowerTriangular, diag
import LogExpFunctions, SpecialFunctions
using ReactiveKernels
import ReactiveKernelsFlatPPL

const BRM = BayesianRegressionModels
const Prep = BRM.StatisticalPreparation

# Reject an invalid mean or dispersion only when the row selects NB2.
# In an unselected arm RK supplies 1, where this check and its derivative
# are finite. A selected invalid argument must reach the score as NaN.
ReactiveKernels.@kernel function _nb2_parameter_graph(x)
    return BRM._valid_nb2_parameter(x) ? x : NaN
end
const _nb2_parameter_flat = ReactiveKernels.prepare(_nb2_parameter_graph)
const _NB2Check = Union{typeof(BRM._rk_nb2_mu),typeof(BRM._rk_nb2_phi)}
ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::_NB2Check) = true
ReactiveKernelsFlatPPL.translate_call(ctx, ::_NB2Check, args) =
    ReactiveKernelsFlatPPL.call(ctx, _nb2_parameter_flat, args)

# A footprint field. The native density is one in-place pass over
# the footprint (`_brm_vecchia_logdensity`), which has no translation. A program
# reads the same footprint as plain padded tables, and its density is the graph
# below, built from the scalar definitions the native code uses
# (`src/gmrf_vecchia_kernels.jl`). `test/gmrf_vecchia_flatppl.jl` compares the two.

# The footprint's conditioning systems as tables of one width, padded as the SVI
# buckets are (`_brm_svi_field_pattern`). Distances and lags are listed once each.
function _gmrf_vecchia_tables(f)
    P, C, n = length(f.pattern_ptr) - 1, f.nchannels, length(f.position)
    m = max(f.max_items, 1)
    distance, gap = Float64[], Float64[]
    distances, gaps = Dict{Float64,Int}(), Dict{Float64,Int}()
    entry(table, slots, x) = get!(() -> (push!(table, x); length(table)), slots, x)
    system = (; space=ones(Int, P, m, m), gap=ones(Int, P, m, m), active=fill(false, P, m, m),
        diagonal=[i == j for _ in 1:P, i in 1:m, j in 1:m])
    cross = (; space=ones(Int, P, m), gap=ones(Int, P, m), active=fill(false, P, m))
    pattern = zeros(Int, n)
    for p in 1:P
        h = BRM._brm_svi_field_pattern(f, p; parents=m)
        space(i, j) = entry(distance, distances, BRM._svi_field_distance(h.east, h.north, i, j))
        lag(i, j) = entry(gap, gaps, BRM._svi_field_gap(h.lag, i, j))
        # The target is point 1 of a pattern, its parents the points after it.
        for j in 1:m
            cross.active[p, j] = h.active[j + 1]
            cross.space[p, j], cross.gap[p, j] = space(1, j + 1), lag(1, j + 1)
            for i in 1:m
                system.active[p, i, j] = h.active[i + 1] && h.active[j + 1]
                system.space[p, i, j], system.gap[p, i, j] = space(i + 1, j + 1), lag(i + 1, j + 1)
            end
        end
        for slot in f.pattern_ptr[p]:(f.pattern_ptr[p + 1] - 1)
            pattern[f.pattern_states[slot]] = p
        end
    end
    # A padded parent has weight zero. It reads the coordinate itself.
    parents = [Int[C * ((a <= length(items) ? f.neighbor[items[a]] : s) - 1) + c for a in 1:m]
        for (s, items) in ((s, f.neighbor_ptr[s]:(f.neighbor_ptr[s + 1] - 1)) for s in 1:n) for c in 1:C]
    (; distance, gap, system_space=vec(system.space), system_gap=vec(system.gap),
        system_active=vec(system.active), system_diagonal=vec(system.diagonal),
        cross_space=vec(cross.space), cross_gap=vec(cross.gap), cross_active=vec(cross.active),
        pattern=repeat(pattern; inner=C), parents,
        patterns=P, width=m, channels=C, states=n, ncoordinates=f.ncoordinates)
end

ReactiveKernels.@kernel function _gmrf_vecchia_table_graph(field, spatial_length,
        temporal_length, L, footprint)
    tables = _gmrf_vecchia_tables(footprint)
    P = tables.patterns
    m = tables.width
    kappa = BRM._svi_field_kappa(spatial_length)[1]
    space = plate(tables.distance) do distance
        return BRM._brm_vecchia_matern(kappa * distance)
    end
    correlation = plate(tables.gap) do gap
        return BRM._svi_field_time(gap, temporal_length)[1]
    end
    system = plate(tables.system_space, tables.system_gap, tables.system_active,
            tables.system_diagonal) do s, g, active, diagonal
        return BRM._svi_field_correlation(space[s], correlation[g], active, diagonal)
    end
    cross = plate(tables.cross_space, tables.cross_gap, tables.cross_active) do s, g, active
        return BRM._svi_field_correlation(space[s], correlation[g], active, false)
    end
    systems = reshape(system, P, m * m)
    crosses = reshape(cross, P, m)
    # Each pattern's conditional weights, then its variance. -1 marks a system
    # that has no factor.
    factors = plate(1:P) do p
        (R, factored) = ReactiveKernels.rk_try_cholesky_lower(reshape(systems[p, :], m, m))
        half = first(ReactiveKernels.rk_try_triangular_solve(R, crosses[p, :]))
        weights = first(ReactiveKernels.rk_try_triangular_solve(R', half))
        variance = 1.0 - sum(abs2.(half))
        return vcat(weights, factored ? variance : -1.0)
    end
    z = vec(first(ReactiveKernels.rk_try_triangular_solve(LowerTriangular(L),
        reshape(field, tables.channels, tables.states))))
    terms = plate(z, tables.pattern, tables.parents) do own, p, parents
        factor = factors[p]
        variance = factor[m + 1]
        residual = own - sum(factor[1:m] .* z[parents])
        return BRM._svi_field_density(residual^2, 1, variance > 0.0 ? variance : 1.0)[1]
    end
    outside = plate(1:P) do p
        variance = factors[p][m + 1]
        return (variance > 0.0) & (variance < Inf) ? 0.0 : 1.0
    end
    value = BRM._svi_field_normalizer(tables.states, tables.channels, sum(log.(diag(L)))) + sum(terms)
    inside = (spatial_length > 0.0) & (spatial_length < Inf) &
        (temporal_length > 0.0) & (temporal_length < Inf) & (sum(outside) == 0.0)
    return inside ? value : -Inf
end

# A program's data hold a footprint as its tables, so the graph's first step is done.
ReactiveKernelsFlatPPL.translate_input(f::BRM._BRMGMRFFootprint) = _gmrf_vecchia_tables(f)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_gmrf_vecchia_tables), args) = only(args)
const _gmrf_vecchia_table_density = ReactiveKernels.prepare(_gmrf_vecchia_table_graph)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(BRM._brm_vecchia_logdensity), args) =
    ReactiveKernelsFlatPPL.call(ctx, _gmrf_vecchia_table_density, args)

# x K₁(x). FlatPPL differentiates the product, and the two parts of that derivative
# cancel as x goes to zero: at 1e-12 its error exceeds the slope. Below 0.1 the
# program uses the series 1 + 2q Σ qᵏ (log(x/2) - dₖ) / (k! (k + 1)!), q = x²/4,
# whose first five terms are exact to rounding there. FlatPPL evaluates both forms,
# so each reads an x of its own range.
function ReactiveKernelsFlatPPL.elementwise(ctx, ::typeof(BRM._brm_vecchia_matern))
    special = ReactiveKernelsFlatPPL.helper!(ctx, :special) do id
        "$id = standard_module(\"special-functions\", \"0.1\")"
    end
    ReactiveKernelsFlatPPL.helper!(ctx, :brm_matern) do id
        digamma(n) = sum(1 / k for k in 1:(n - 1); init=0.0) - Float64(MathConstants.eulergamma)
        series = foldr(0:4; init="0.0") do k, tail
            c, d = 2 / (factorial(k) * factorial(k + 1)), (digamma(k + 1) + digamma(k + 2)) / 2
            "($c * (l - ($d)) + q * $tail)"
        end
        push!(ctx.definitions, "$(id)_series(q, l) = 1.0 + q * $series",
            "$(id)_small(x) = $(id)_series(x * x / 4.0, log(x / 2.0))",
            "$(id)_large(x) = x * $special.bessel_k(1.0, x)")
        "$id(x) = ifelse(x > 0.0, ifelse(x < 0.1, $(id)_small(ifelse((x > 0.0) && (x < 0.1), x, 0.05)), " *
            "$(id)_large(ifelse(x < 0.1, 1.0, x))), 1.0)"
    end
end

# Both exact GP latents use the same product. Julia distinguishes a failed
# trial from an invalid fixed covariance. A FlatPPL program has no exceptions
# and the failed factor contains NaNs.
ReactiveKernels.@kernel function _gp_latent_graph(K, z)
    (L, factored) = ReactiveKernels.rk_try_cholesky_lower(K)
    return L * z
end
const _gp_latent_flat = ReactiveKernels.prepare(_gp_latent_graph)
const _GPLatent = Union{typeof(Prep.gp_chol_latent),typeof(Prep.gp_known_chol_latent)}
ReactiveKernelsFlatPPL.translate_call(ctx, ::_GPLatent, args) =
    ReactiveKernelsFlatPPL.call(ctx, _gp_latent_flat, args)

# The daily masses of a lognormal delay (`censored_pmf`). `_cd_pmf_lognormal` fills
# arrays in a loop, which FlatPPL has no form for. The loop is not a recurrence: a lag
# only reuses a partial integral that an earlier lag computed. So a program computes
# each lag's two integrals itself, from the same scalar definitions
# (`src/censored_delays.jl`). FlatPPL has no incomplete gamma function, which the
# gamma and Weibull delays need. `test/flatppl_forms.jl` compares the two.

# The loops of these definitions run over literal ranges. RK's FlatPPL writer
# translates no loop, so it reads them written out.
_flat_statement(x, counter, i) = x === counter ? i : x isa Expr ?
    Expr(x.head, (_flat_statement(a, counter, i) for a in x.args)...) : x
function _flat_loops(x)
    x isa Expr || return x
    if x.head === :for
        counter, range = x.args[1].args
        body = _flat_loops(x.args[2])
        return Expr(:block, (_flat_statement(body, counter, i) for
            i in range.args[2]:range.args[3])...)
    end
    Expr(x.head, map(_flat_loops, x.args)...)
end
# `LogExpFunctions.logaddexp` for arguments that are not equal infinities. RK refuses
# its body inside a branch.
_flat_logaddexp(x, y) = x > y ? x + log1p(exp(y - x)) : y + log1p(exp(x - y))
const _FLAT_DELAY_NAMES = (:_cd_valid_lognormal, :_cd_logprob, :_cd_logsubexp, :_cd_erfcx_c2,
    :_cd_erfcx, :_cd_neg_erfcx_deriv, :_cd_log_erfcx_diff, :_cd_log_normcdf,
    :_cd_log_G_lognormal, :_cd_log_H_lognormal, :_cd_above_median_lognormal)
_flat_names(x) = x == :(LogExpFunctions.logaddexp) ? :_flat_logaddexp :
    x isa Symbol && x in _FLAT_DELAY_NAMES ? Symbol(:_flat, x) :
    x isa Expr ? Expr(x.head, map(_flat_names, x.args)...) : x
for (def, _, _) in BRM._BRM_SOURCE_DEFINITIONS
    def.args[1].args[1] in _FLAT_DELAY_NAMES || continue
    @eval ReactiveKernels.@traceable $(_flat_names(_flat_loops(def)))
end

ReactiveKernels.@kernel function _cd_pmf_lognormal_graph(D, w, drop_zero, normalise, shift, mu, sigma)
    before = (drop_zero ? 1 : 0) - 1 - shift
    n = D - (drop_zero ? 1 : 0)
    logw = log(w)
    lags = plate(1:(n + 1)) do j
        return 1.0 * (j + before)
    end
    m = n + 1
    # The partial integrals at each lag, then a window's width before it. One plate per
    # integral keeps its long text in the program once.
    ends = vcat(lags, lags .- w)
    # Whether a lag's probability is computed from the upper tail.
    from_above = plate(vcat(lags, lags)) do d
        return d >= w && _flat_cd_above_median_lognormal(d, mu, sigma)
    end
    below = plate(ends, from_above) do q, above
        return above ? 0.0 : _flat_cd_log_G_lognormal(q, mu, sigma)
    end
    beyond = plate(ends, from_above) do q, above
        return above ? _flat_cd_log_H_lognormal(q, mu, sigma) : 0.0
    end
    upper = from_above[1:m]
    # The log probability of that tail: above the lag, or up to it.
    tail = plate(lags, upper, below[1:m], below[(m + 1):(2 * m)], beyond[1:m],
            beyond[(m + 1):(2 * m)]) do d, above, below_lag, below_start, beyond_lag, beyond_start
        larger = above ? beyond_start : below_lag
        smaller = above ? beyond_lag : below_start
        return d <= 0.0 ? -Inf : _flat_cd_logprob(_flat_cd_logsubexp(larger, smaller) - logw)
    end
    # A mass lies between two lags. The second lag's probability is read on the side of
    # the first.
    log_masses = plate(tail[1:n], tail[2:(n + 1)], upper[1:n], upper[2:(n + 1)]) do here, second, above, next_above
        return above ?
            _flat_cd_logsubexp(here, next_above ? second : LogExpFunctions.log1mexp(second)) :
            _flat_cd_logsubexp(next_above ? LogExpFunctions.log1mexp(second) : second, here)
    end
    # The native code divides by the largest mass first, which cancels here.
    return normalise ? exp.(log_masses .- LogExpFunctions.logsumexp(log_masses)) : exp.(log_masses)
end
const _cd_pmf_lognormal_flat = ReactiveKernels.prepare(_cd_pmf_lognormal_graph)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(BRM._cd_pmf_lognormal), args) =
    ReactiveKernelsFlatPPL.call(ctx, _cd_pmf_lognormal_flat, args)

# Select the index before reading. Reading the other branch first would
# go out of bounds on a singleton. Ask RK for the length in the program,
# since even vectors in the same column can have different lengths.
function _flat_axis_index(ctx, n, i)
    F = ReactiveKernelsFlatPPL
    one = F.input_operand("1", 1)
    singleton = F.call(ctx, ==, (n, one))
    F.call(ctx, ifelse, (singleton, one, i))
end

function _flat_subject_value(ctx, x, i)
    F = ReactiveKernelsFlatPPL
    if x isa F.Operand
        x.element === Float64 || return nothing
        (x.n === nothing || x.mapped) && return x
    elseif !(x isa F.CellOperand)
        return nothing
    end
    index = _flat_axis_index(ctx, F.call(ctx, length, (x,)), i)
    F.call(ctx, getindex, (x, index))
end
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(BRM.brm_subject_value), args) =
    _flat_subject_value(ctx, args...)

function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(BRM._brm_hmm_at), args)
    F = ReactiveKernelsFlatPPL
    x, k, t = args
    x isa F.MatrixOperand || return _flat_subject_value(ctx, x, k)
    # An emission matrix is states × steps. Inside a plate the two indices
    # are paired, so a rectangular two-axis gather would be wrong. Check
    # each axis before linearizing to avoid crossing into another column.
    for (n, i) in ((x.rows, k), (x.cols, t))
        n == 1 && continue
        i isa F.Operand && i.bounds !== nothing && 1 <= first(i.bounds) <= last(i.bounds) <= n ||
            F.refuse("unverified state or step in a hidden Markov emission matrix")
    end
    one = F.input_operand("1", 1)
    rows = F.call(ctx, size, (x, one))
    cols = F.call(ctx, size, (x, F.input_operand("2", 2)))
    row = _flat_axis_index(ctx, rows, k)
    col = _flat_axis_index(ctx, cols, t)
    offset = F.call(ctx, *, (rows, F.call(ctx, -, (col, one))))
    F.call(ctx, getindex, (F.call(ctx, vec, (x,)), F.call(ctx, +, (offset, row))))
end

# Mirror _brm_concat_member_vectors. Promote scalar members only if a
# vector column is present. A column of just scalars stays a real vector.
ReactiveKernels.@kernel function _singleton_members(x)
    return vcat.(x)
end
const _singletons = ReactiveKernels.prepare(_singleton_members)
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(BRM._brm_concat_members), args)
    F = ReactiveKernelsFlatPPL
    scalar(x) = x isa F.Operand && x.element === Float64 && x.n !== nothing && !x.mapped
    column(x) = x isa F.CellOperand || (x isa F.Operand && x.element === Vector{Float64})
    all(a -> scalar(a) || column(a), args) || return nothing
    if any(column, args)
        args = map(a -> scalar(a) ? F.call(ctx, _singletons, (a,)) : a, args)
    end
    F.call(ctx, vcat, args)
end

end
