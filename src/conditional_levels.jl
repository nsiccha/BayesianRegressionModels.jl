# src/conditional_levels.jl — exact draws of a forecast's new group levels given
# readings of them (`condition_groups`), in plain Julia: the RKBRMI replay calls
# these inside its graph, and they are the reference for SBBRMI's Stan functions
# (ext/BayesianRegressionModelsStanBlocksExt/condition_groups.jl).
#
# Row `i` reads level `index[i]` of the conditioned grouping at location
# `shift[i] + scale * x[index[i]]`, where `x` are the levels' standardized
# intercepts (standard normal a priori) and `scale` is the grouping's fitted SD.
# `family` codes the reading as `_SB_CONDITION_COUNT_FAMILIES` does: 0 Normal
# (`aux[i]` its SD), 1 Poisson with a log link, 3 NegativeBinomial2 with a log
# link (`aux[i]` its log shape). A joint draw adds a redrawn grouping read by the
# same rows: inner level `j` lies in its level `outer[j]`, whose standardized
# intercept `ξ` enters every row of `j` as `outer_scale * ξ[outer[j]]`.

# The level-dependent part of one count reading's log likelihood at log mean
# `eta` (constants in `eta` dropped), and its first two derivatives in `eta`.
function _brm_count_reading_terms(y::Real, eta::Real, logphi::Real, family::Integer)
    if family == 1
        mu = exp(eta)
        return (y * eta - mu, y - mu, -mu)
    end
    phi = exp(logphi)
    p = LogExpFunctions.logistic(eta - logphi)
    (y * eta - (y + phi) * LogExpFunctions.logaddexp(logphi, eta),
     y - (y + phi) * p, -(y + phi) * p * (1 - p))
end

# The rows of each level `1:groups`, in row order.
function _brm_level_rows(index::AbstractVector{<:Integer}, groups::Integer)
    rows = [Int[] for _ in 1:groups]
    for (i, g) in pairs(index)
        1 <= g <= groups || throw(ArgumentError("condition_groups: row $i reads level $g of $groups"))
        push!(rows[g], i)
    end
    rows
end

# The rows' summed reading terms at locations `shift[i] + offset`, with their
# first two derivatives in `offset`.
function _brm_count_rows(rows, family, y, shift, aux, offset)
    lp, d1, d2 = 0.0, 0.0, 0.0
    for i in rows
        t = _brm_count_reading_terms(y[i], shift[i] + offset, aux[i], family)
        lp += t[1]
        d1 += t[2]
        d2 += t[3]
    end
    (lp, d1, d2)
end

# Log density (up to a constant), slope and curvature of one level's conditional
# at its standardized point `x`, its rows shifted further by `r`.
function _brm_count_level_state(x, rows, family, y, shift, aux, scale, r=0.0)
    lp, d1, d2 = _brm_count_rows(rows, family, y, shift, aux, r + scale * x)
    (lp - x * x / 2, scale * d1 - x, scale * scale * d2 - 1)
end

# The mode of a concave log density `f` (log, slope, curvature) by Newton steps,
# halved until the log density does not fall; returns the mode and `f` there.
function _brm_concave_mode(f; tol=1e-10)
    m = 0.0
    s = f(m)
    for _ in 1:200
        delta = -s[2] / s[3]
        abs(delta) < tol && break
        trial = m + delta
        st = f(trial)
        for _ in 1:60
            st[1] >= s[1] - 1e-12 * (1 + abs(s[1])) && break
            delta /= 2
            trial = m + delta
            st = f(trial)
        end
        m, s = trial, st
    end
    m, s
end

# One exact draw from the log-concave density whose log, slope and curvature
# `f(x)` returns: Newton mode, tangents where the log density has dropped by
# about 1 on either side and at the mode, then rejection from the
# piecewise-exponential hull. The hull bounds a concave log density for any
# tangent points, so the draw is exact however accurately they were located.
function _brm_log_concave_draw(rng::AbstractRNG, f, label)
    m, s = _brm_concave_mode(f)
    width = 1 / sqrt(-s[3])
    lo, hi = m - 1.5width, m + 1.5width
    for _ in 1:12
        sl, sh = f(lo), f(hi)
        lo = sl[2] > 0 ? max(lo - (sl[1] - s[1] + 1) / sl[2], lo - 4width) : lo - width
        hi = sh[2] < 0 ? min(hi - (sh[1] - s[1] + 1) / sh[2], hi + 4width) : hi + width
    end
    sl, sh = f(lo), f(hi)
    sl[2] > 0 && sh[2] < 0 && isfinite(sl[1]) && isfinite(sh[1]) || throw(ArgumentError(
        "condition_groups: could not bracket the conditional mode of $label"))
    z1 = (s[1] - s[2] * m - sl[1] + sl[2] * lo) / (sl[2] - s[2])
    z2 = (sh[1] - sh[2] * hi - s[1] + s[2] * m) / (s[2] - sh[2])
    u1, u2 = s[1] + s[2] * (z1 - m), s[1] + s[2] * (z2 - m)
    c = max(u1, u2)
    d = z2 - z1
    flat = abs(s[2] * d) < 1e-8
    w1 = exp(u1 - c) / sl[2]
    w2 = flat ? exp(u1 - c) * d : (exp(u2 - c) - exp(u1 - c)) / s[2]
    w3 = exp(u2 - c) / -sh[2]
    hull(x) = min(sl[1] + sl[2] * (x - lo), s[1] + s[2] * (x - m), sh[1] + sh[2] * (x - hi))
    for _ in 1:1000
        v = rand(rng) * (w1 + w2 + w3)
        x = if v < w1
            z1 + log(rand(rng)) / sl[2]
        elseif v < w1 + w2
            flat ? z1 + rand(rng) * d : z1 + log1p(rand(rng) * expm1(s[2] * d)) / s[2]
        else
            z2 + log(rand(rng)) / sh[2]
        end
        log(rand(rng)) <= f(x)[1] - hull(x) && return x
    end
    throw(ArgumentError("condition_groups: no draw of $label accepted after 1000 proposals"))
end

_brm_check_reading_sd(sd) = sd > 0 || throw(ArgumentError(
    "condition_groups requires a positive Normal measurement SD"))

"""
    _brm_conditional_levels(rng, family, y, shift, aux, index, scale, groups) -> x

One exact draw of each level's standardized intercept `x[g]`, `g in 1:groups`,
from its conditional given that level's readings (the file header defines the
arguments). A level without readings is drawn from its prior.
"""
function _brm_conditional_levels(rng::AbstractRNG, family::Integer, y, shift, aux,
        index, scale::Real, groups::Integer)
    rows = _brm_level_rows(index, groups)
    x = Vector{Float64}(undef, groups)
    for g in 1:groups
        if family == 0
            # Each reading is a Gaussian measurement of `scale * x`.
            precision, num = 1.0, 0.0
            for i in rows[g]
                _brm_check_reading_sd(aux[i])
                p = inv(aux[i])^2
                precision += scale * scale * p
                num += scale * p * (y[i] - shift[i])
            end
            x[g] = num / precision + randn(rng) / sqrt(precision)
        else
            x[g] = _brm_log_concave_draw(rng,
                z -> _brm_count_level_state(z, rows[g], family, y, shift, aux, scale), "level $g")
        end
    end
    x
end

# Gauss–Hermite nodes and log weights for `∫ e^{-t²} f(t) dt` (Golub–Welsch).
function _brm_gauss_hermite(n::Integer)
    J = SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:n-1])
    nodes, vectors = eigen(J)
    nodes, log(sqrt(pi)) .+ 2 .* log.(abs.(vectors[1, :]))
end
const _BRM_GAUSS_HERMITE = _brm_gauss_hermite(24)

# Log of one inner level's integrated likelihood `L(r) = ∫ φ(x) Π_i f(y_i |
# shift_i + r + scale·x) dx` (constants dropped as in the reading terms), with
# its first two derivatives in `r`, by Gauss–Hermite quadrature about the
# integrand's mode. The derivatives are the posterior mean of the score and the
# posterior variance of the score plus the mean curvature, over the same nodes.
function _brm_count_integrated(r, rows, family, y, shift, aux, scale)
    nodes, logweights = _BRM_GAUSS_HERMITE
    m, s = _brm_concave_mode(x -> _brm_count_level_state(x, rows, family, y, shift, aux, scale, r);
        tol=1e-12)
    width = sqrt(2 / -s[3])
    terms = similar(nodes)
    score = similar(nodes)
    curvature = similar(nodes)
    for (q, t) in pairs(nodes)
        x = m + width * t
        lp, d1, d2 = _brm_count_rows(rows, family, y, shift, aux, r + scale * x)
        terms[q] = logweights[q] + t * t - x * x / 2 + lp
        score[q], curvature[q] = d1, d2
    end
    total = LogExpFunctions.logsumexp(terms)
    w = exp.(terms .- total)
    mean_score = sum(w .* score)
    (total + log(width) - log(2pi) / 2, mean_score,
     sum(w .* curvature) + sum(w .* score .* score) - mean_score^2)
end

"""
    _brm_joint_conditional_levels(rng, family, y, shift, aux, index, scale, groups,
                                  outer, outer_scale, outer_groups) -> (ξ, x)

One exact draw of a redrawn grouping's new levels `ξ` (standardized) jointly
with the conditioned levels `x` inside them, given every reading (the file
header defines the arguments). Each outer level is drawn from its marginal: its
prior times, for each inner level in it, that level's likelihood integrated over
its own intercept, in closed form for Normal readings and by Gauss–Hermite
quadrature for counts (exact up to quadrature error). That marginal is
log-concave, so a count's draw is the same rejection as a single level's. Each
inner level is then drawn given its outer level.
"""
function _brm_joint_conditional_levels(rng::AbstractRNG, family::Integer, y, shift, aux,
        index, scale::Real, groups::Integer, outer::AbstractVector{<:Integer},
        outer_scale::Real, outer_groups::Integer)
    length(outer) == groups || throw(DimensionMismatch(
        "condition_groups: $(length(outer)) outer levels for $groups conditioned levels"))
    rows = _brm_level_rows(index, groups)
    members = _brm_level_rows(outer, outer_groups)
    ξ = Vector{Float64}(undef, outer_groups)
    for k in 1:outer_groups
        if family == 0
            # An inner level's readings summarize to one Gaussian measurement of
            # `outer_scale * ξ` with variance 1/P + scale².
            precision, num = 1.0, 0.0
            for j in members[k]
                P, Y = 0.0, 0.0
                for i in rows[j]
                    _brm_check_reading_sd(aux[i])
                    p = inv(aux[i])^2
                    P += p
                    Y += p * (y[i] - shift[i])
                end
                P > 0 || continue
                v = inv(P) + scale * scale
                precision += outer_scale * outer_scale / v
                num += outer_scale * (Y / P) / v
            end
            ξ[k] = num / precision + randn(rng) / sqrt(precision)
        else
            state = function (z)
                lp, d1, d2 = -z * z / 2, -z, -1.0
                for j in members[k]
                    isempty(rows[j]) && continue
                    l, g1, g2 = _brm_count_integrated(outer_scale * z, rows[j], family, y,
                        shift, aux, scale)
                    lp += l
                    d1 += outer_scale * g1
                    d2 += outer_scale * outer_scale * g2
                end
                (lp, d1, d2)
            end
            ξ[k] = _brm_log_concave_draw(rng, state, "redrawn level $k")
        end
    end
    given = [shift[i] + outer_scale * ξ[outer[index[i]]] for i in eachindex(shift)]
    ξ, _brm_conditional_levels(rng, family, y, given, aux, index, scale, groups)
end

# One reading's log likelihood at location `eta` with a further independent
# Normal effect of scale `R` integrated out (constants in `eta` dropped), and
# its first two derivatives in `eta`.
function _brm_reading_integrated(eta, i, R, family, y, aux)
    if family == 0
        _brm_check_reading_sd(aux[i])
        v = aux[i]^2 + R^2
        e = y[i] - eta
        return (-e * e / (2v), e / v, -1 / v)
    end
    R == 0 && return _brm_count_reading_terms(y[i], eta, aux[i], family)
    _brm_count_integrated(0.0, (1,), family, (y[i],), (eta,), (aux[i],), R)
end

# One draw of a standardized effect `z`, standard normal a priori, given the
# readings `rows`: reading `i` sits at `base[i] + a[i] * z` plus a further
# independent Normal effect of scale `R[i]`, integrated out. Closed form for
# Normal readings; for counts the integrated likelihood is log-concave in `z`
# (Prékopa), so the draw is the hull rejection.
function _brm_stage_draw(rng::AbstractRNG, family, y, aux, rows, base, a, R, label)
    if family == 0
        precision, num = 1.0, 0.0
        for i in rows
            _brm_check_reading_sd(aux[i])
            v = aux[i]^2 + R[i]^2
            precision += a[i]^2 / v
            num += a[i] * (y[i] - base[i]) / v
        end
        return num / precision + randn(rng) / sqrt(precision)
    end
    state = function (z)
        lp, d1, d2 = -z * z / 2, -z, -1.0
        for i in rows
            a[i] == 0 && continue
            l, g1, g2 = _brm_reading_integrated(base[i] + a[i] * z, i, R[i], family, y, aux)
            lp += l
            d1 += a[i] * g1
            d2 += a[i] * a[i] * g2
        end
        (lp, d1, d2)
    end
    _brm_log_concave_draw(rng, state, label)
end

"""
    _brm_deviated_conditional_levels(rng, family, y, shift, aux, index, scale, groups,
        Z, tau, deviation, deviation_groups; outer=nothing, outer_scale=0.0,
        outer_groups=0) -> (ξ, x, z)

One exact draw of the conditioned levels `x` when readings carry deviations:
row `i` reads at `shift[i] + scale * x[index[i]] + Σ_k Z[i, k] * tau[k] * z[k,
deviation[i]]`, where `z[:, l]` (`K = size(Z, 2)` independent standard normal
blocks, as `(0 + near | reading) + (0 + coarse | reading)` emits) is the
standardized deviation of level `l in 1:deviation_groups` of the deviations'
grouping. Each deviation level is read by at most one row; one without a row
is drawn from its prior.

Each nested level is drawn from its marginal given the levels drawn before it,
the levels inside it integrated out:

- with a redrawn grouping (`outer`, `outer_scale`, `outer_groups`, as for
  `_brm_joint_conditional_levels`), each of its new levels `ξ` first, every
  conditioned level in it integrated out;
- each conditioned level `x[g]`, every deviation of its readings integrated out
  (reading `i`'s deviation is Normal with SD `c_i = sqrt(Σ_k (Z[i, k] tau[k])²)`);
- each reading's deviation blocks in turn, `z[k, l]` given the blocks before it,
  the later ones integrated out.

Normal readings are drawn in closed form. For counts, integrating a level out
of its outer level's marginal uses 24-node Gauss–Hermite quadrature; a
conditioned level with a deviated count reading among several readings cannot
be integrated that way and is refused when a redrawn grouping is read.
"""
function _brm_deviated_conditional_levels(rng::AbstractRNG, family::Integer, y, shift, aux,
        index, scale::Real, groups::Integer, Z::AbstractMatrix, tau::AbstractVector,
        deviation::AbstractVector{<:Integer}, deviation_groups::Integer;
        outer=nothing, outer_scale::Real=0.0, outer_groups::Integer=0)
    n, K = size(Z)
    length(tau) == K && length(deviation) == n || throw(DimensionMismatch(
        "condition_groups: $K deviation blocks with $(length(tau)) scales, $n readings with $(length(deviation)) deviation levels"))
    readers = _brm_level_rows(deviation, deviation_groups)
    for (l, r) in pairs(readers)
        length(r) <= 1 || throw(ArgumentError(
            "condition_groups: deviation level $l is read by rows $(join(r, ", ")); each deviation must belong to one reading"))
    end
    rows = _brm_level_rows(index, groups)
    loading = [Z[i, k] * tau[k] for i in 1:n, k in 1:K]
    c = [sqrt(sum(abs2, view(loading, i, :); init=0.0)) for i in 1:n]
    base = collect(Float64, shift)
    ξ = Float64[]
    if outer !== nothing
        length(outer) == groups || throw(DimensionMismatch(
            "condition_groups: $(length(outer)) outer levels for $groups conditioned levels"))
        members = _brm_level_rows(outer, outer_groups)
        if family != 0
            for j in 1:groups
                length(rows[j]) > 1 && any(i -> c[i] > 0, rows[j]) && throw(ArgumentError(
                    "condition_groups: level $j has a deviated count reading among $(length(rows[j])) readings, so it cannot be drawn jointly with a redrawn grouping"))
            end
        end
        ξ = Vector{Float64}(undef, outer_groups)
        for k in 1:outer_groups
            # A level with one reading, or only Normal or undeviated readings,
            # integrates to independent per-reading effects; otherwise its
            # readings share its intercept and it is integrated as a whole.
            shared = family == 0 ? Int[] : [j for j in members[k] if length(rows[j]) > 1]
            alone = [i for j in members[k] if length(rows[j]) == 1 for i in rows[j]]
            if family == 0
                # Each conditioned level's readings summarize to one Gaussian
                # measurement of `outer_scale * ξ` with variance 1/P + scale².
                precision, num = 1.0, 0.0
                for j in members[k]
                    P, Y = 0.0, 0.0
                    for i in rows[j]
                        _brm_check_reading_sd(aux[i])
                        p = inv(aux[i]^2 + c[i]^2)
                        P += p
                        Y += p * (y[i] - shift[i])
                    end
                    P > 0 || continue
                    v = inv(P) + scale * scale
                    precision += outer_scale^2 / v
                    num += outer_scale * (Y / P) / v
                end
                ξ[k] = num / precision + randn(rng) / sqrt(precision)
            else
                state = function (z)
                    lp, d1, d2 = -z * z / 2, -z, -1.0
                    for i in alone
                        l, g1, g2 = _brm_reading_integrated(shift[i] + outer_scale * z, i,
                            sqrt(scale^2 + c[i]^2), family, y, aux)
                        lp += l
                        d1 += outer_scale * g1
                        d2 += outer_scale^2 * g2
                    end
                    for j in shared
                        l, g1, g2 = _brm_count_integrated(outer_scale * z, rows[j], family, y,
                            shift, aux, scale)
                        lp += l
                        d1 += outer_scale * g1
                        d2 += outer_scale^2 * g2
                    end
                    (lp, d1, d2)
                end
                ξ[k] = _brm_log_concave_draw(rng, state, "redrawn level $k")
            end
        end
        for i in 1:n
            base[i] += outer_scale * ξ[outer[index[i]]]
        end
    end
    a = fill(Float64(scale), n)
    x = [_brm_stage_draw(rng, family, y, aux, rows[g], base, a, c, "level $g") for g in 1:groups]
    for i in 1:n
        base[i] += scale * x[index[i]]
    end
    z = randn(rng, K, deviation_groups)
    for (l, r) in pairs(readers)
        isempty(r) && continue
        i = only(r)
        rest = c[i]^2
        for k in 1:K
            rest = max(rest - loading[i, k]^2, 0.0)
            loading[i, k] == 0 && continue
            z[k, l] = _brm_stage_draw(rng, family, y, aux, (i,), base, view(loading, :, k),
                fill(sqrt(rest), n), "deviation $k of level $l")
            base[i] += loading[i, k] * z[k, l]
        end
    end
    ξ, x, z
end
