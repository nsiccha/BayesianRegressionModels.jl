# test/rk_cpp_cells.jl — C++ entries of RKBRMI models: joint cell latents,
# factor columns and new-group draws.
# `@plate` cells, the factor columns their data binds, the row partitions of
# their grouped reads, and a second-order random walk.
#
# Models:
#   * one simplex per cell, `theta ~ Dirichlet(K, a)` or `theta ~ Dirichlet(alpha)`
#     (src/cell_total_coordinates.jl), which RKBRMI declares as
#     `theta[i] ~ _BRMCellDirichlet(K, 1.0, args…)`, and `theta ~ Dirichlet(K, a)`
#     with a sampled `a`, whose stick-breaking map (`_BRMCellStickDirichlet`)
#     takes `similar` and `logbeta`, translated from ReactiveKernels 0.2.141 on;
#   * a `T::shares(total[i])` latent per cell read by one response per cell,
#     with a law of one or two arguments, and its lower-bounded form
#     `truncated.(…, lo[i], nothing)` with a bound per entry or one per cell, in
#     both completion modes (src/lower_bounded_shares.jl);
#   * a `factor(f)` column of text, categorical or integer labels, whose data
#     entry codes the rows against the level table (`findfirst(isequal(label),
#     levels)`, which ReactiveKernels 0.2.135 translates), and the data-free
#     replay of such a fit (`brm_fitted_state`) and its data-bound replay
#     (`reprocess`), which code new rows against the fit's levels alike;
#   * grouped reads `x[rows[i]]` with `rows = groups(group => cells)`, whose
#     data entry computes each join's row partition (src/ragged_rows.jl, snag
#     `translating-web-10c74a8e`): two joins read by two columns each, and a
#     join with `order=`. Labels are integers: text labels stop in
#     ReactiveKernels' C++, which returns no vector of strings, at the fitted
#     levels of the `(1 | subject)` column;
#   * `rw(t; order = 2, sum_to_zero = true)`, whose sampler calls
#     `brm_rw2_transform` (src/rw2_walk.jl);
#   * a shares cell with one bound per cell, whose data entry's cell extent
#     takes `length` of the bound, a number (translated from ReactiveKernels
#     0.2.145 on);
#   * the completions `mi(x) .~ …` and `mi(x)::shares(total, rows) .~ …`, with
#     and without a lower bound per row, in both completion modes. Their data
#     entries find the missing rows (`findall`, translated from ReactiveKernels
#     0.2.149 on) and lay out the groups (`_brm_totals_layout`'s recorded
#     translation), and refuse totals that do not fit their groups, as native
#     binding does.
#
# The latents' geometries (BRM's ReactiveKernels extension) give their maps and
# log-Jacobians as `@kernel` graphs over BRM's `@_brm_source` maps, which RKPPL
# 0.2.78 composes into the program. Closures as endpoints refused the model.
#
# Checked, for each model and data set: one C++ source serves every data set;
# the cut the entries translate is the sampler; compiled with a C++17 compiler,
# the data entry computes the tables native binding computes and the sampler,
# called on them, gives the native log density. A shares cell whose law
# argument's length differs from the latent's throws native `DimensionMismatch`
# and is the compiled sampler's status 1. Without a compiler the compiled checks
# skip; without Boost.Math headers (`RK_CPP_BOOST_INCLUDE`, for `loggamma` and
# the special functions of the laws' normalizers) the sampler's do. Eigen's
# headers, which a design matrix's product includes, come from `Eigen_jll`.
#
# Run: julia --startup-file=no --project=test test/rk_cpp_cells.jl

using Test, Libdl, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsCpp
import CategoricalArrays as CA
import Eigen_jll
include(joinpath(@__DIR__, "testset_filter.jl"))

symmetric_cell(data) = @brm data begin
    @plate for i in eachindex(y)
        theta ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[1], 0.2)
    end
end
sampled_concentration_cell(data) = @brm data begin
    a ~ LogNormal(0, 0.5)
    @plate for i in eachindex(y)
        theta ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[1], 0.2)
    end
end
asymmetric_cell(data) = @brm data begin
    @plate for i in eachindex(y)
        theta ~ Dirichlet(alpha)
        y[i] ~ Normal(theta[1], 0.2)
    end
end
shares_cell(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)
        y[i] ~ Normal(T[1], sigma)
    end
end
ragged_shares(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(y)
        T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)
        y[i] .~ Normal.(T[obs[i]], sigma)
    end
end
shares_two(data) = @brm data begin
    sigma ~ Exponential(1.0)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ LogNormal.(log.(mu[i]), s[i])
        y[i] ~ Normal(T[1], sigma)
    end
end
lower_cells(data) = @brm data begin
    sigma ~ LogNormal(0, 0.3)
    @plate for i in eachindex(total)
        T::shares(total[i]) .~ truncated.(LogNormal.(loc[i], sigma), lo[i], nothing)
        y[i] ~ Normal(T[1], 0.7)
    end
end
partly_missing(data) = @brm data begin
    mu ~ Normal(0, 1)
    mi(x) .~ Normal.(mu, 1.0)
    y .~ Normal.(x, 0.7)
end
lower_completion(data) = @brm data begin
    mu ~ Normal(0, 1)
    mi(x) .~ truncated.(LogNormal(mu, 1.0), lo, nothing)
    y .~ Normal.(x, 0.7)
end
grouped_shares(data) = @brm data begin
    mu ~ Normal(0, 1)
    sigma ~ LogNormal(0, 0.3)
    rows = groups(g => cells)
    mi(x)::shares(total, rows) .~ LogNormal.(mu, sigma)
    y .~ Normal.(x, 0.7)
end
lower_grouped_shares(data) = @brm data begin
    mu ~ Normal(0, 1)
    sigma ~ LogNormal(0, 0.3)
    rows = groups(g => cells)
    mi(x)::shares(total, rows) .~ truncated.(LogNormal(mu, sigma), lo, nothing)
    y .~ Normal.(x, 0.7)
end
const factor_model = @brm begin
    sigma ~ Exponential(1.0)
    mu ~ 1 + x + factor(f)
    y .~ Normal.(mu, sigma)
end
grouped_reads(data) = @brm data begin
    sigma ~ Exponential(1.0)
    log_CL ~ 1 + (1 | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    doses = groups(dose_subject => subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        dose = sum(dose_amount[doses[i]] .* exp.(log_F[doses[i]]))
        loc[i] = dose .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]]) .* obs_scale[obs[i]]
        y[obs[i]] .~ Normal.(loc[i], sigma)
    end
end
ordered_read(data) = @brm data begin
    sigma ~ Exponential(1.0)
    log_CL ~ 1 + (1 | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    doses = groups(dose_subject => subject; order = dose_rank)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        first_dose = exp(first(log_F[doses[i]]))
        loc[i] = first_dose .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]])
        y[obs[i]] .~ Normal.(loc[i], sigma)
    end
end
second_order_walk(data) = @brm data begin
    sigma ~ Exponential(1.0)
    mu ~ 1 + rw(t; order = 2, sum_to_zero = true)
    y .~ Normal.(mu, sigma)
end

# Data sets of each model: other numbers of cells, rows and levels, other
# simplex lengths, a simplex of length 1 (no coordinates), a singleton cell.
ys(m) = collect(range(0.1, 0.6; length = m))
function factor_data(n, labels)
    codes = [mod1(3k, length(labels)) for k in 1:n]
    x = [sin(1.7k) for k in 1:n]
    (; y = [0.3x[k] + 0.1codes[k] + 0.05k / n for k in 1:n], x, f = labels[codes])
end
categorical_data(d, levels) = (; d..., f = CA.levels!(CA.categorical(d.f), levels))
const SHARES_TWO = [(; mu = [[10.0, 20.0, 5.0], [7.0, 3.0]], s = [[0.5, 0.4, 0.3], [0.2, 0.6]],
                       y = [11.0, 6.5], total = [36.0, 10.5]),
                    (; mu = [[2.0], [1.0, 4.0, 2.0, 2.0]], s = [[0.3], [0.5, 0.5, 0.4, 0.2]],
                       y = [1.9, 3.4], total = [2.1, 9.5])]
# Grouped reads: rows out of label order; a subject without doses and a dose
# whose label is no subject's, which no cell reads (the first set); labels far
# apart, which the partition hashes instead of indexing a table (the second).
grouped_data(subject, dose_subject, obs_subject) = (; subject, dose_subject, obs_subject,
    log_dose = [0.1 + 0.2 * sin(1.1k) for k in eachindex(dose_subject)],
    dose_amount = [1.0 + 0.3k for k in eachindex(dose_subject)],
    obs_time = [0.25k for k in eachindex(obs_subject)],
    obs_scale = [1.0 + 0.1 * cos(k) for k in eachindex(obs_subject)],
    y = [0.5 + 0.2 * sin(2.3k) for k in eachindex(obs_subject)])
const GROUPED = [
    grouped_data([11, 12, 13, 14], [12, 11, 12, 99, 13, 11, 12], [11, 13, 12, 11, 14, 12, 13, 14, 11]),
    grouped_data([7, 100_000, 3], [100_000, 3, 7, 3], [3, 3, 100_000, 7, 100_000])]
# Ordered: ranks out of row order, with a tie, which keeps row order.
ordered_data(d, dose_rank) = (; d..., dose_rank)
const ORDERED = [
    ordered_data(grouped_data([11, 12, 13], [12, 11, 12, 13, 11, 12], [11, 13, 12, 11, 12]), [3, 2, 1, 1, 1, 1]),
    ordered_data(GROUPED[2], [1, 9, 4, 2])]
walk_data(n) = (; t = collect(1.0:n), y = [sin(k / 2) + 0.1 * cos(3k) for k in 1:n])
# Partly missing columns; the last one is complete, which is the same program.
const MaybeFloat = Union{Missing,Float64}
const PARTLY_MISSING = [(; x = MaybeFloat[1.0, missing, 2.0, missing], y = [1.1, 0.4, 2.2, 0.9]),
    (; x = MaybeFloat[missing, 0.5, missing, missing, 1.5], y = [0.2, 0.6, 1.4, -0.3, 1.2]),
    (; x = MaybeFloat[1.0, 2.0], y = [1.1, 1.8])]
const LOWER_MISSING = [(; x = MaybeFloat[missing, missing, 3.0, missing], lo = [0.5, 1.0, 0.5, 0.2],
        y = [2.0, 4.0, 3.0, 2.0]),
    (; x = MaybeFloat[2.0, missing], lo = [1.0, 0.3], y = [1.8, 0.9])]
# A group with a single missing entry, a complete group and an empty group.
# In the last set the rows interleave two sparse labels, with free rows
# before, between and after the listed labels in sorted order.
const GROUPED_ENTRIES = [(; x = MaybeFloat[missing, missing, 1.5, missing, 2.0, missing, missing, missing, missing],
        lo = [0.5, 1.0, 0.5, 0.4, 1.0, 0.5, 0.2, 1.0, 0.3], g = [1, 1, 1, 2, 2, 3, 3, 3, 4],
        cells = [3, 1, 2], total = [6.0, 5.5, 3.0], y = [2.0, 2.2, 1.4, 1.1, 2.1, 2.5, 1.0, 2.4, 0.8]),
    (; x = MaybeFloat[1.0, 2.5, missing, missing, missing], lo = [0.5, 0.5, 0.5, 1.0, 0.2],
        g = [1, 1, 2, 2, 5], cells = [1, 2], total = [3.5, 4.0], y = [1.2, 2.4, 1.9, 2.2, 0.7]),
    (; x = MaybeFloat[missing, missing, missing, 1.0, missing, missing, missing, missing],
        lo = [0.2, 0.6, 0.1, 0.3, 0.4, 0.5, 0.1, 0.2],
        g = [-8, 100_000, -7, 100_000, 42, -7, 100_000, 200_000],
        cells = [100_000, 11, -7], total = [5.0, 0.0, 3.0], y = [0.5, 1.4, 0.9, 1.0, 0.7, 2.0, 2.5, 0.6])]
group_text(d) = (; d..., g = string.("g", d.g), cells = string.("g", d.cells))
# A factor fit, and the data sets its data-free replay codes against its levels:
# fewer rows, and only some of the fit's labels.
const FACTOR_FIT = RKBRMI(factor_model(factor_data(12, ["a", "b", "c", "d"])))
const FACTOR_STATE = brm_fitted_state(FACTOR_FIT)
const REPLAY_DATA = [factor_data(5, ["d", "b"]), factor_data(8, ["c", "a", "b", "d"])]

# Each case: its label, its model on a data set, its data sets, and whether its
# data entry is compiled (`false` where it stops outside BRM, as named above).
case(label, build, datasets; data = true) = (; label, build, datasets, data)
const CASES = [
    case(:symmetric, d -> RKBRMI(symmetric_cell(d)), [(; y = ys(2), n = 3, a = 1.5),
        (; y = ys(5), n = 4, a = 0.7), (; y = ys(3), n = 1, a = 2.0)]),
    case(:sampled_concentration, d -> RKBRMI(sampled_concentration_cell(d)),
        [(; y = ys(2), n = 3), (; y = ys(5), n = 4), (; y = ys(3), n = 1)]),
    case(:asymmetric, d -> RKBRMI(asymmetric_cell(d)), [(; y = ys(2), alpha = [0.8, 1.5, 2.0]),
        (; y = ys(4), alpha = [2.0, 1.0])]),
    case(:shares, d -> RKBRMI(shares_cell(d)),
        [(; mu = [[10.0, 20.0, 5.0], [7.0, 3.0], [4.0]], y = [11.0, 6.5, 4.2], total = [36.0, 10.5, 4.1]),
         (; mu = [[2.0, 3.0], [1.0, 1.0, 1.0, 2.0]], y = [2.1, 1.4], total = [5.5, 5.2])]),
    case(:ragged_shares, data -> RKBRMI(ragged_shares(data)),
        [(; mu = [[10.0, 20.0, 5.0], [7.0, 3.0], [4.0]], total = [36.0, 10.5, 4.1],
            obs = [[2, 1], [2], [1, 1, 1]], y = [[19.0, 11.0], [3.2], [4.2, 4.0, 4.3]]),
         (; mu = [[2.0, 3.0], [1.0, 1.0, 1.0, 2.0]], total = [5.5, 5.2],
            obs = [[1], [4, 2]], y = [[2.1], [1.9, 1.1]])]),
    case(:shares_two, d -> RKBRMI(shares_two(d)), SHARES_TWO),
    [case(Symbol(:lower_cells_, mode), d -> RKBRMI(lower_cells(d); completions = mode),
        [(; loc = [[1.0, 1.5], [1.0]], lo = [[1.0, 2.0], [2.0]], total = [8.0, 2.0], y = [2.5, 2.1]),
         (; loc = [[0.5, 1.0, 1.2], [1.0, 0.8]], lo = [[0.5, 0.5, 1.0], [1.0, 1.0]],
            total = [6.0, 4.0], y = [1.5, 2.0])]) for mode in (:centered, :noncentered)]...,
    # One bound per cell, which the law broadcasts over the cell's entries.
    case(:lower_cells_scalar_bound, d -> RKBRMI(lower_cells(d)),
        [(; loc = [[1.0, 1.5], [1.0]], lo = [1.0, 2.0], total = [8.0, 2.5], y = [2.5, 2.1]),
         (; loc = [[0.5, 1.0, 1.2]], lo = [0.5], total = [6.0], y = [1.5])]),
    [case(Symbol(label, :_, mode), d -> RKBRMI(model(d); completions = mode), datasets)
        for (label, model, datasets) in ((:partly_missing, partly_missing, PARTLY_MISSING),
            (:lower_completion, lower_completion, LOWER_MISSING),
            (:grouped_shares, grouped_shares, GROUPED_ENTRIES),
            (:lower_grouped_shares, lower_grouped_shares, GROUPED_ENTRIES))
        for mode in (:centered, :noncentered)]...,
    case(:grouped_shares_text, d -> RKBRMI(grouped_shares(d)), group_text.(GROUPED_ENTRIES)),
    case(:factor_text, d -> RKBRMI(factor_model(d)),
        [factor_data(12, ["a", "b", "c", "d"]), factor_data(7, ["low", "high"])]),
    case(:factor_categorical, d -> RKBRMI(factor_model(d)),
        [categorical_data(factor_data(12, ["a", "b", "c"]), ["c", "a", "b"]),
         categorical_data(factor_data(9, ["x", "y"]), ["x", "y", "unused"])]),
    case(:factor_integer, d -> RKBRMI(factor_model(d)),
        [factor_data(12, [10, 20, 30]), factor_data(9, [3, 1, 2, 5])]),
    case(:factor_replay, d -> RKBRMI(factor_model(d), FACTOR_STATE), REPLAY_DATA),
    case(:factor_reprocess, d -> reprocess(FACTOR_FIT, d), REPLAY_DATA),
]
const GROUPED_CASES = [
    case(:grouped_reads, d -> RKBRMI(grouped_reads(d)), GROUPED),
    case(:ordered_read, d -> RKBRMI(ordered_read(d)), ORDERED),
    case(:second_order_walk, d -> RKBRMI(second_order_walk(d)), [walk_data(12), walk_data(7)]),
]
point(total) = [0.4 * sin(1.3k) for k in 1:total]

# Every field of these entries' records is 8-byte words (as in RKPPL's
# test/test_cpp_cell_latents.jl): a number is one, an input array its data
# pointer and length (a matrix its rows and columns; a vector of vectors points
# to its entries' records), an output array its pointer, capacity and length. A
# categorical column crosses as its labels; text as one byte span per label
# (ReactiveKernels docs `cpp-aggregate`).
address(x) = isempty(x) ? UInt64(0) : UInt64(UInt(pointer(x)))
words!(w, keep, x::AbstractFloat) = push!(w, reinterpret(UInt64, Float64(x)))
words!(w, keep, x::Integer) = push!(w, reinterpret(UInt64, Int64(x)))
function words!(w, keep, x::AbstractVector{<:AbstractVector})
    inner = UInt64[]
    foreach(v -> words!(inner, keep, v), x)
    push!(keep, inner)
    push!(w, address(inner), UInt64(length(x)))
end
function words!(w, keep, x::Vector{<:Union{Number,Tuple}})
    push!(keep, x)
    push!(w, address(x), UInt64(length(x)))
end
function words!(w, keep, x::Matrix{<:Number})
    push!(keep, x)
    push!(w, address(x), UInt64(size(x, 1)), UInt64(size(x, 2)))
end
function words!(w, keep, x::AbstractVector{<:AbstractString})
    labels = UInt64[]
    for label in x
        bytes = Vector{UInt8}(codeunits(label))
        push!(keep, bytes)
        push!(labels, address(bytes), UInt64(length(bytes)))
    end
    push!(keep, labels)
    push!(w, address(labels), UInt64(length(x)))
end
words!(w, keep, x::CA.CategoricalVector) = words!(w, keep, map(CA.unwrap, x))
words!(w, keep, x::NamedTuple) = foreach(v -> words!(w, keep, v), values(x))
function record(values)
    w, keep = UInt64[], Any[]
    foreach(v -> words!(w, keep, v), values)
    w, keep
end
const CAPACITY = 64
const UNSET = reinterpret(UInt64, Int64(-1))
# Output buffers shaped like the values native binding prepares. A vector of
# vectors is an array of `{data, length}` element records, then one flat
# buffer of their values, which the elements point into.
struct Nested{T}
    elements::Vector{UInt64}
    values::Vector{T}
end
buffer(x) = throw(ArgumentError("no output record for a prepared `$(typeof(x))` in this test"))
buffer(x::Number) = nothing
buffer(x::AbstractVector) = similar(collect(x), CAPACITY)
buffer(x::AbstractVector{<:AbstractVector{T}}) where {T<:Number} =
    Nested(zeros(UInt64, 2CAPACITY), Vector{T}(undef, 4CAPACITY))
output_words(b::Nothing) = (UInt64(0),)
output_words(b::Vector) = (address(b), UInt64(CAPACITY), UNSET)
output_words(b::Nested) = (address(b.elements), UInt64(CAPACITY), UNSET,
    address(b.values), UInt64(4CAPACITY), UNSET)
function outputs(prepared)
    w, buffers = UInt64[], map(buffer, prepared)
    foreach(b -> append!(w, output_words(b)), buffers)
    w, buffers
end
function value(w, k, b::Nothing, x)
    x isa AbstractFloat ? reinterpret(Float64, w[k]) : reinterpret(Int64, w[k])
end
value(w, k, b::Vector, x) = b[1:reinterpret(Int64, w[k + 2])]
function value(w, k, b::Nested{T}, x) where {T}
    base = address(b.values)
    map(1:reinterpret(Int64, w[k + 2])) do j
        n = Int(b.elements[2j])
        n == 0 ? T[] : b.values[(Int(b.elements[2j - 1] - base) ÷ sizeof(T)) .+ (1:n)]
    end
end
function readback(w, buffers, prepared)
    k, out = 1, Any[]
    for (b, x) in zip(buffers, prepared)
        push!(out, value(w, k, b, x))
        k += length(output_words(b))
    end
    out
end

const COMPILER = Sys.which("c++")
# A design matrix's product includes Eigen (ReactiveKernels docs
# `cpp-linear-algebra`, "Building with Eigen").
const EIGEN = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")
const BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
boost_flags() = isempty(BOOST) ? String[] : ["-isystem", BOOST]
function has_boost(dir)
    COMPILER === nothing && return false
    probe = joinpath(dir, "boost.cpp")
    write(probe, "#include <boost/math/special_functions/gamma.hpp>\n")
    success(pipeline(`$COMPILER -std=c++17 -fsyntax-only $(boost_flags()) $probe`; stderr = devnull))
end
function compile(dir, label, source; flags = String[])
    file, library = joinpath(dir, "$label.cpp"), joinpath(dir, "$label." * Libdl.dlext)
    write(file, source)
    run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions -isystem $EIGEN $flags $file -o $library`)
    Libdl.dlopen(library)
end
call(f, inputs, outs) = ccall(f, Cint, (Ptr{UInt64}, Ptr{UInt64}), inputs, outs)
dimension(rk) = length(coordinate_names(rk.model.layout))
# The values native binding prepares from the raw inputs, in the entries' order.
function tables(plan)
    raw, full = entry_data(plan; derived = false), entry_data(plan)
    raw, Tuple(full[k] for k in keys(full) if !haskey(raw, k))
end
# An entry whose inputs are only numbers and vectors of numbers takes them as C
# arguments, a vector as its data pointer and length, instead of one record
# (`entry.record === nothing`); the result's pointer comes last.
arguments(x::AbstractFloat) = (Float64(x),)
arguments(x::Integer) = (Int64(x),)
arguments(x::Vector{<:Number}) = (pointer(x), Int64(length(x)))
function call_arguments(f, inputs, value)
    args = (Iterators.flatten(map(arguments, inputs))..., pointer(value))
    types = Expr(:tuple, map(typeof, args)...)
    GC.@preserve inputs value Core.eval(@__MODULE__, :(ccall($f, Cint, $types, $(args...))))
end
# The compiled sampler's status and log density at `u`.
function sampler_value(entry, f, u, raw, computed)
    values_in = (u, values(raw)..., computed...)
    value = [NaN]
    if entry.record === nothing
        status = call_arguments(f, values_in, value)
    else
        inputs, keep = record(values_in)
        status = GC.@preserve(keep, value, call(f, inputs, Ptr{UInt64}(pointer(value))))
    end
    status, only(value)
end

function check_case(c)
    rks = [c.build(d) for d in c.datasets]
    plans = map(rk_bound_plan, rks)
    names = (data = Symbol(c.label, :_data), sampler = Symbol(c.label, :_lp))
    entries = map(zip(rks, plans)) do (rk, plan)
        (data = c.data ? cpp_entry(rk.model, plan; want = :data, name = names.data) : nothing,
         sampler = cpp_entry(rk.model, plan; want = :sampler, name = names.sampler))
    end
    # One source serves every data set of the model.
    c.data && @test allequal(e.data.source for e in entries)
    @test allequal(e.sampler.source for e in entries)
    for (rk, plan, dataset) in zip(rks, plans, c.datasets)
        if c.label == :ragged_shares
            @test !haskey(entry_data(plan; derived = false), :_rkppl_range_y_resp)
            @test entry_data(plan)._rkppl_range_y_resp == collect(eachindex(dataset.y))
        end
        u = point(dimension(rk))
        # The cut the entries translate is the sampler.
        @test Base.invokelatest(prepare(entry_kernel(rk.model, plan; want = :sampler)),
            u, entry_data(plan)) ≈
            Base.invokelatest(prepare_query(rk.model, plan, :sampler), u) rtol = 1e-13
    end
    COMPILER === nothing && return @test_skip "a C++17 compiler is needed to call the entries"
    mktempdir() do dir
        data_handle = c.data ? compile(dir, "$(c.label)_data", first(entries).data.source) : nothing
        sampler = has_boost(dir) ? compile(dir, "$(c.label)_lp", first(entries).sampler.source;
            flags = boost_flags()) : nothing
        sampler === nothing && @test_skip "Boost.Math headers (RK_CPP_BOOST_INCLUDE) are needed to call the sampler"
        try
            for (rk, plan) in zip(rks, plans)
                raw, prepared = tables(plan)
                computed = collect(prepared)
                if data_handle !== nothing
                    # The data entry computes the tables binding computes.
                    inputs, keep = record(values(raw))
                    outs, buffers = outputs(prepared)
                    @test GC.@preserve(keep, buffers, outs,
                        call(Libdl.dlsym(data_handle, names.data), inputs, outs)) == 0
                    computed = readback(outs, buffers, prepared)
                    @test all(computed .== collect(prepared))
                end
                sampler === nothing && continue
                # The sampler on those tables.
                f = Libdl.dlsym(sampler, names.sampler)
                native = prepare_query(rk.model, plan, :sampler)
                for u in (point(dimension(rk)), zeros(dimension(rk)))
                    status, value = sampler_value(first(entries).sampler, f, u, raw, computed)
                    @test status == 0
                    @test value ≈ Base.invokelatest(native, u) rtol = 1e-12
                end
            end
        finally
            data_handle === nothing || Libdl.dlclose(data_handle)
            sampler === nothing || Libdl.dlclose(sampler)
        end
    end
end

@stestset "C++ keyed new-group draws" begin
    model = @brm begin
        mu ~ 1 + x + (1 + x | q | g)
        y .~ Normal.(mu, 1)
    end
    rows = (; g=[1, 2, 1, 3], x=[0.1, 0.3, 0.5, 0.7], y=[0.1, 0.2, 0.3, 0.4])
    fit = RKBRMI(model(rows))
    binder = rk_design_binder(fit; resample_groups=:g)
    q = rk_new_population_query(binder, (; g=[4, 4]))
    data = entry_data(q)
    site = Symbol("b_q_g.z")
    @test keys(q.sites) == (site,)
    @test q.sites[site] == (; columns=(:g,), count=:b_q_g, block=:b_q_g)
    @test data.counts == (; b_q_g=1)
    @test data.widths == (; b_q_g=2)
    # This cut needs only the original level table to size fitted coordinates.
    @test issubset(keys(get(data, :fitted, (;))), (:g_fit_levels,))
    @test rk_new_population_keys(binder, 19)[site] === reinterpret(Int64, 0x8b2e64f90b1374e8)
    positions = UInt64[9, 1, typemax(UInt64)]
    U = hcat((fill(a, dimension(fit)) for a in (0.35, -0.5, 0.12))...)
    params = constrain(fit.model.layout, U[:, 1]).b_q_g
    @test params.L[2, 1] != 0 && !isone(first(params.tau))

    # Prepare the same kernel on a data-free fit reopened with fewer levels.
    saved = RKBRMI(model(map(x -> x[1:2], rows)), brm_fitted_state(fit))
    other = rk_design_binder(saved; resample_groups=:g)
    replay = rk_new_population_query(other, (; g=[7]))
    draw = prepare(entry_kernel(replay))
    entry = cpp_entry(q; name=:new_groups)
    wasm = cpp_wasm_bindings(entry)
    @test occursin("new_groups", wasm.c)
    @test occursin("new_groups", wasm.js)
    COMPILER === nothing && @test_skip "a C++17 compiler is needed to call the entry"
    mktempdir() do dir
        handle = COMPILER === nothing ? nothing :
            compile(dir, "new_groups", entry.source; flags=["-ffp-contract=off"])
        try
            f = handle === nothing ? nothing : Libdl.dlsym(handle, :new_groups)
            for n in (1, 5), seed in (19, 20)
                effects = rk_new_population_effects(binder, (; g=collect(11:10+n)), U;
                    seed, draw_positions=positions)
                streams = rk_new_population_keys(binder, seed)
                counts = (; b_q_g=n)
                for (j, position) in enumerate(positions)
                    u = U[:, j]
                    word = reinterpret(Int64, position)
                    expected = effects.b_q_g[:, :, j]
                    value = draw(u, merge(entry_data(replay), (; counts)), streams, word)
                    @test keys(value) == keys(effects)
                    @test value.b_q_g ≈ expected atol=1e-12 rtol=0
                    f === nothing && continue
                    inputs, keep = record((u, merge(data, (; counts)), streams, word))
                    result = fill(NaN, n, 2)
                    outs = UInt64[address(result), length(result), UNSET, UNSET]
                    @test GC.@preserve(keep, result, call(f, inputs, outs)) == 0
                    @test outs[3:4] == [n, 2]
                    @test result ≈ expected atol=1e-12 rtol=0
                end
            end
        finally
            handle === nothing || Libdl.dlclose(handle)
        end
    end
end

@stestset "C++ entries of RKBRMI cell latents and factor columns" begin
    for c in CASES
        @testset "$(c.label)" begin
            check_case(c)
        end
    end
    # The data-free replay and the data-bound one (`reprocess`) code a design's
    # rows against the fit's levels alike: one log density.
    for d in REPLAY_DATA
        free, bound = RKBRMI(factor_model(d), FACTOR_STATE), reprocess(FACTOR_FIT, d)
        @test dimension(free) == dimension(bound) == dimension(FACTOR_FIT)
        u = point(dimension(free))
        @test Base.invokelatest(prepare_query(free.model, rk_bound_plan(free), :sampler), u) ≈
            Base.invokelatest(prepare_query(bound.model, rk_bound_plan(bound), :sampler), u) rtol = 1e-13
    end
end

# A point at which the multigroup coherence has no Cholesky factor: -Inf natively
# (test/rk_rejected_factorization.jl), status 11 from the compiled sampler, which
# then evaluates the next point.
@stestset "C++ status of a point without a Cholesky factor" begin
    rk = RKBRMI(@brm (; t = collect(-1.0:0.25:1.0), g = repeat(1:3, 3), y = sin.(1:9)) begin
        Omega ~ LKJCholesky(3, 2.0)
        tau ~ LogNormal(0.0, 1.0)
        mu ~ 1 + hsgp(t; k = 3, by = g, cor = multigroup(Omega, tau))
        y .~ Normal.(mu, 1.0)
    end)
    plan = rk_bound_plan(rk)
    names = string.(coordinate_names(rk.model.layout))
    good = point(dimension(rk))
    bad = copy(good)
    # An infinite squared length scale times a zero Gram scale is NaN.
    bad[only(findall(occursin("rho"), names))] = 800.0
    bad[only(findall(==("tau"), names))] = -800.0
    entry = cpp_entry(rk.model, plan; want = :sampler, name = :coherence_lp)
    if COMPILER === nothing
        @test_skip "a C++17 compiler is needed to call the entry"
    else
        mktempdir() do dir
            handle = compile(dir, "coherence_lp", entry.source; flags = BOOST_FLAGS)
            try
                f = Libdl.dlsym(handle, :coherence_lp)
                raw, prepared = tables(plan)
                call_at(u) = sampler_value(entry, f, u, raw, collect(prepared))
                expected = Base.invokelatest(prepare_query(rk.model, plan, :sampler), good)
                for _ in 1:2
                    status, value = call_at(good)
                    @test status == 0
                    @test value ≈ expected rtol = 1e-12
                    @test first(call_at(bad)) == 11
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@stestset "C++ entries of grouped reads and a second-order walk" begin
    # The partitions the data entry must return, by hand.
    rows(d) = [findall(==(s), d.dose_subject) for s in d.subject]
    @test rows(GROUPED[1]) == [[2, 6], [1, 3, 7], [5], Int[]]
    for (build, d, doses) in ((grouped_reads, GROUPED[1], rows(GROUPED[1])),
            (grouped_reads, GROUPED[2], rows(GROUPED[2])),
            (ordered_read, ORDERED[1], [[5, 2], [3, 6, 1], [4]]),
            (ordered_read, ORDERED[2], [[3], [1], [4, 2]]))
        _, prepared = tables(rk_bound_plan(RKBRMI(build(d))))
        @test any(isequal(doses), prepared)
    end
    for c in GROUPED_CASES
        @testset "$(c.label)" begin
            check_case(c)
        end
    end
    # A column whose length differs from its grouping column's: native refuses
    # it, and the compiled data entry returns a nonzero status.
    rk = RKBRMI(grouped_reads(GROUPED[1]))
    plan = rk_bound_plan(rk)
    raw, prepared = tables(plan)
    short = merge(raw, (; obs_time = raw.obs_time[1:(end - 1)]))
    native = prepare(entry_kernel(rk.model, plan; want = :data))
    @test_throws "`obs_time` has 8 entries" Base.invokelatest(native, short)
    COMPILER === nothing && @test_skip "a C++17 compiler is needed to call the entries"
    COMPILER === nothing || mktempdir() do dir
        entry = cpp_entry(rk.model, plan; want = :data, name = :short_data)
        library = compile(dir, "short_data", entry.source)
        try
            f = Libdl.dlsym(library, :short_data)
            for (inputs, accepted) in ((raw, true), (short, false))
                words, keep = record(values(inputs))
                outs, buffers = outputs(prepared)
                @test (GC.@preserve(keep, buffers, outs, call(f, words, outs)) == 0) == accepted
            end
        finally
            Libdl.dlclose(library)
        end
    end
end

@stestset "a shares cell whose law argument's length differs from the latent's" begin
    good, bad = SHARES_TWO[1], (; SHARES_TWO[1]..., s = [[0.5, 0.4, 0.3], [0.2, 0.6, 0.1]])
    rk, rk_bad = RKBRMI(shares_two(good)), RKBRMI(shares_two(bad))
    plan = rk_bound_plan(rk_bad)
    u = point(dimension(rk_bad))
    # Native evaluation keeps its error and its message.
    native = prepare_query(rk_bad.model, plan, :sampler)
    failure = try
        Base.invokelatest(native, u)
        nothing
    catch e
        e
    end
    @test failure isa DimensionMismatch
    @test occursin("has 3 entries in this cell; its law has an argument of length 2",
        sprint(showerror, failure))
    entry = cpp_entry(rk_bad.model, plan; want = :sampler, name = :mismatch_lp)
    @test entry.source == cpp_entry(rk.model, rk_bound_plan(rk); want = :sampler, name = :mismatch_lp).source
    COMPILER === nothing && @test_skip "a C++17 compiler is needed to call the entries"
    COMPILER === nothing || mktempdir() do dir
        has_boost(dir) || return @test_skip "Boost.Math headers (RK_CPP_BOOST_INCLUDE) are needed to call the sampler"
        sampler = compile(dir, "mismatch_lp", entry.source; flags = boost_flags())
        try
            raw, prepared = tables(plan)
            # The compiled sampler rejects the misaligned cell: status 1, a
            # `DimensionMismatch` in ReactiveKernels' portable runtime.
            status, _ = sampler_value(entry, Libdl.dlsym(sampler, :mismatch_lp), u, raw, collect(prepared))
            @test status == 1
        finally
            Libdl.dlclose(sampler)
        end
    end
end

# Native binding refuses totals that do not fit their groups when the model is
# built; the compiled data entry returns an error status for the same inputs.
@stestset "a completion whose totals do not fit its groups" begin
    good = GROUPED_ENTRIES[2]
    refused = ["sum to 3.5, not to its total 3.6" => (; total = [3.6, 4.0]),
        "must hold finite numbers" => (; total = [3.5, Inf]),
        "is listed twice" => (; cells = [1, 1])]
    for (message, change) in refused
        @test_throws message RKBRMI(grouped_shares((; good..., change...)))
    end
    rk = RKBRMI(grouped_shares(good))
    plan = rk_bound_plan(rk)
    entry = cpp_entry(rk.model, plan; want = :data, name = :totals_data)
    COMPILER === nothing && @test_skip "a C++17 compiler is needed to call the entries"
    COMPILER === nothing || mktempdir() do dir
        library = compile(dir, "totals_data", entry.source)
        try
            raw, prepared = tables(plan)
            status(raw) = begin
                inputs, keep = record(values(raw))
                outs, buffers = outputs(prepared)
                GC.@preserve keep buffers outs call(Libdl.dlsym(library, :totals_data), inputs, outs)
            end
            @test status(raw) == 0
            for (_, change) in refused
                column, replacement = only(pairs(change))
                name = only(k for k in keys(raw) if startswith(string(k), "x_shares_$column"))
                @test status(merge(raw, NamedTuple{(name,)}((replacement,)))) != 0
            end
        finally
            Libdl.dlclose(library)
        end
    end
end
