# Element-returning counterpart to `Base.findfirst(pred, coll)` (which returns an
# index or `nothing`). Does the index-then-lookup dance once so callers don't.
findfirstelement(pred, coll) = begin
    i = findfirst(pred, coll)
    isnothing(i) ? nothing : coll[i]
end

# Stan draws → DataFrames plumbing, shared between prior-predictive generation
# and posterior fits (pathfinder / warmup). Keep these as plain module-level
# helpers so callsites inside `@include stan = …` don't accidentally become IPs.

# The normal distribution Pathfinder fits to `problem`, with `n_draws` draws around
# its mean (`draws`, dim × n_draws). `position` is one random draw from it, the
# start of a chain: points around `position` would all be shifted by its error.
# `problem` goes in as a vector because the other form copies it, Stan model included.
pathfinder_start(problem, init; rng, n_draws=200, kwargs...) =
    only(WarmupHMC.pathfinder_starts([rng], [problem]; init, n_draws, parallel=false, kwargs...))

# Param-constrain each column of `unc_draws` (dim × n) with `include_tp=true,
# include_gq=true`, returning an (m × n) matrix where `m = length(param_names(instance; include_tp=true, include_gq=true))`.
constrain_draws(unc_draws, instance; rng_seed) = begin
    rng = BridgeStan.StanRNG(instance, rng_seed)
    m = length(BridgeStan.param_names(instance; include_tp=true, include_gq=true))
    n = size(unc_draws, 2)
    mat = Matrix{Float64}(undef, m, n)
    for i in 1:n
        mat[:, i] = BridgeStan.param_constrain(
            instance, collect(view(unc_draws, :, i));
            include_tp=true, include_gq=true, rng=rng,
        )
    end
    mat
end

# Split each Stan name at its first `.` into its parameter and its position
# there: 0 for a scalar, `i` for `v.i`, and the running position in Stan's
# column-major order for a matrix element `L.i.j`, so every element has its own.
function split_param_names(names)
    params = [String(first(split(nm, '.'; limit=2))) for nm in names]
    seen = Dict{String,Int}()
    index = [occursin('.', nm) ? (seen[p] = get(seen, p, 0) + 1) : 0
             for (nm, p) in zip(names, params)]
    (; params, index)
end

# Build the (long, wide, summary) DataFrame triple from a constrained draws
# matrix `constrained` (m × n) and its matching parameter `names` (length m).
# `split_param_names` gives (:param, :index); summary groups by the two, with the
# bands columns expected by `pointinterval(bands=…)` / `lineribbon(bands=…)`.
dfs_from_constrained(constrained, names) = begin
    n = size(constrained, 2)
    base_names, indices = split_param_names(names)
    long = DataFrame(
        param = repeat(base_names, inner=n),
        index = repeat(indices, inner=n),
        draw  = repeat(1:n, outer=length(base_names)),
        value = vec(constrained'),
    )
    wide = DataFrame(
        [Symbol(names[i]) => constrained[i, :] for i in eachindex(names)]
    )
    summary = combine(
        groupby(long, [:param, :index]),
        :value => (v -> quantile(v, 0.025)) => :q025,
        :value => (v -> quantile(v, 0.10))  => :q10,
        :value => (v -> quantile(v, 0.25))  => :q25,
        :value => median                    => :median,
        :value => (v -> quantile(v, 0.75))  => :q75,
        :value => (v -> quantile(v, 0.90))  => :q90,
        :value => (v -> quantile(v, 0.975)) => :q975,
    )
    (; long, wide, summary)
end
