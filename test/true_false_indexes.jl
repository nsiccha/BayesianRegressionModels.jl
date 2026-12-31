# test/true_false_indexes.jl — an index of true/false values selects the true entries
# on SBBRMI, however the model writes it and wherever it stands, or is refused.
#
# Stan stores such values as the numbers 0 and 1 and would read entries 0 and 1. With
# every value true, that is a density without an error, which only a comparison shows.
# `index_and_count_reads.jl` has the plain forms on both backends.
#
# One model holds every case that BRM takes. Each case has an offset of its own, and the
# density is quadratic in it, so moving one offset by one gives the sum of that case.
#
# Run: julia --startup-file=no --project=test test/true_false_indexes.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra, Statistics

@brm function chosen_sum(v, m, a)
    out = a * sum(v[m])
    return out
end
@brm function named_sum(v, m, a)
    q = m
    out = a * sum(v[q])
    return out
end
@brm function nested_sum(v, m, a)
    w ~ chosen_sum(v, m, a)
    return w
end
@brm function plate_sum(v, m, a)
    @plate for j in eachindex(v)
        r[j] = a * v[j] + sum(v[m])
    end
    out = sum(r)
    return out
end
@brm function member_sum(entry, m, a)
    @plate for j in eachindex(entry.v)
        r[j] = a * entry.v[j]
    end
    out = sum(r) + a * sum(entry.v[m])
    return out
end
@brm function member_cells(entry, keep, a)
    @plate for j in eachindex(entry.v)
        r[j] = a * sum(entry.v[keep[j]])
    end
    out = sum(r)
    return out
end
@brm function flag_beside(v, flags, keep, a)
    out = a * sum(v)
    kind = flags[2, 1]
    first_kept = keep[1]
    column = flags[:, 1]
    return (; out, kind, first_kept, column)
end
chosen_value(v, m, a) = a * sum(v[m])
plate_value(v, m, a) = a * sum(v) + length(v) * sum(v[m])

all_true(x::AbstractArray{Bool}) = fill(true, size(x))
all_true(x) = map(all_true, x)
const SOME = (; mask=[true, false, true], flags=Bool[1 0; 0 1; 1 1], keep=[Bool[1, 0, 1], Bool[0, 1, 1], Bool[1, 1, 0]],
    W=[Bool[1 0; 0 1; 1 1], Bool[0 1; 1 1; 1 0], Bool[1 1; 1 1; 0 1]])
const FLAGS = (every=map(all_true, SOME), some=SOME)
const NUMBERS = (; eta=[1.0, 2.0, 0.5], x=[10.0, 20.0, 0.5], D=[1.0 2.0; 3.0 4.0; 5.0 6.0],
    t=[[1.0, 3.0, 2.0], [4.0, 1.0, 0.5], [2.0, 2.5, 6.0]], k=[1, 2, 1], idx=[3, 1, 2], kint=[1, 0, 1],
    obs=[[3, 1, 2], [1, 2, 3], [2, 3, 1]], records=[(; id=:p, v=[1.0, 3.0, 2.0]), (; id=:q, v=[4.0, -1.0, 0.5])])

plate_of(name, statements, value) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test),
    Expr(:for, :(i = eachindex(eta)), Expr(:block, statements..., :($name[i] = $value))))
in_julia(statements, value) = :([begin $(statements...); $value end for i in eachindex(eta)])
# A place for an index: the statements that give `name`, and what Julia makes of it.
cell(value) = (name, m) -> ([plate_of(name, [], value(m))], in_julia([], value(m)))
named(value, names...) = (name, m) -> begin
    statements = [:($(names[1]) = $m); [:($(names[j]) = $(names[j-1])) for j in 2:length(names)]]
    ([plate_of(name, statements, value(last(names)))], in_julia(statements, value(last(names))))
end
called(component, julia) = (name, m) -> ([plate_of(name, [:(w ~ $component(x, $m, a * eta[i]))], :w)],
    in_julia([], :($julia(x, $m, a * eta[i]))))
const PLACES = (
    cell=cell(m -> :(a * sum(x[$m]) + eta[i])),
    ragged=cell(m -> :(a * sum(t[i][$m]))),
    axis=cell(m -> :(a * sum(D[$m, 2]) + eta[i])),
    count=cell(m -> :(a * length(x[$m]) + eta[i])),
    repeated=cell(m -> :(a * sum([sum(x[$m]) + r for r in 1:2]) + eta[i])),
    named=named(m -> :(a * sum(x[$m]) + eta[i]), :q),
    renamed=named(m -> :(a * sum(x[$m]) + eta[i]), :q, :p),
    called=called(:chosen_sum, :chosen_value),
    called_named=called(:named_sum, :chosen_value),
    called_nested=called(:nested_sum, :chosen_value),
    called_plate=called(:plate_sum, :plate_value),
    model=(name, m) -> ([:($name = a * sum(x[$m]) .+ eta)], :(a * sum(x[$m]) .+ eta)),
    model_named=(name, m) -> ([:($(Symbol(name, :q)) = $m), :($name = a * sum(x[$(Symbol(name, :q))]) .+ eta)],
        :(a * sum(x[$m]) .+ eta)),
    model_called=(name, m) -> ([:($(Symbol(name, :w)) ~ plate_sum(x, $m, a)), :($name = $(Symbol(name, :w)) .+ eta)],
        :(plate_value(x, $m, a) .+ eta)),
    member=(name, m) -> ([:(for entry in records
            $(Symbol(name, :c))[entry.id] ~ member_sum(entry, $m, a)
        end), :($name = 1.0 .* $(Symbol(name, :c)))], :([a * sum(r.v) + a * sum(r.v[$m]) for r in records])),
)
struct IndexCase
    title::String
    name::Symbol
    statements::Vector{Any}
    julia::Any
end
julia_value(value) = Core.eval(@__MODULE__, :((d, a) -> begin
    (; $(keys(NUMBERS)..., keys(SOME)...)) = d
    $value
end))
function index_case(place, m, j)
    name = Symbol(:o, j)
    statements, value = PLACES[place](name, m)
    IndexCase("$place $m", name, statements, julia_value(value))
end
observed_of(c) = 0.1 .* (1:length(Base.invokelatest(c.julia, (; NUMBERS..., SOME...), 1.0)))
offset_of(c) = Symbol(:b_, c.name)
function index_model(cases, d)
    body = Any[:(a ~ Normal(0.0, 1.0))]
    for c in cases
        push!(body, :($(offset_of(c)) ~ Normal(0.0, 1.0)))
        append!(body, deepcopy(c.statements))
        push!(body, :($(Symbol(:y_, c.name)) .~ Normal.($(c.name) .+ $(offset_of(c)), 1.0)))
    end
    brm(Expr(:block, body...); mod=@__MODULE__)((; d..., (Symbol(:y_, c.name) => observed_of(c) for c in cases)...))
end
stan_of(cases, d) = SBBRMI(index_model(cases, d); mod=@__MODULE__, total_groups=())
# The cases whose sum differs from Julia's at `a`.
function differing(stan, cases, d, a)
    names = BridgeStan.param_unc_names(stan.model)
    density(moved) = BridgeStan.log_density(stan.model,
        [n == "a" ? a : n == moved ? 1.0 : 0.0 for n in names]; propto=false)
    base = density("")
    found = String[]
    for c in cases
        y = observed_of(c)
        got = base - density(string(offset_of(c))) - (1 + length(y)) / 2 + sum(y)
        want = sum(Base.invokelatest(c.julia, d, a))
        isapprox(got, want; rtol=1e-8, atol=1e-8) || push!(found, "$(c.title): $got, Julia $want")
    end
    found
end

# Indexes that read the same data in every cell, and indexes of one cell.
const SHARED = [:mask, :(flags[:, 1]), :(flags[1:3, 1]), :(flags[idx, 1]), :(W[2][:, 2]), :(mask[idx]), :(keep[2]),
    :(keep[2][idx]), :idx, :(findall(mask)), :(idx[mask])]
const OF_CELL = [:(keep[i]), :(flags[:, k[i]]), :(W[i][:, 1]), :(W[i][:, k[i]]), :(W[i][idx, 1]), :(keep[i][idx]),
    :(mask[obs[i]]), :(obs[i][keep[i]]), :(obs[i][mask[obs[i]]]), :(findall(keep[i])), :(keep[k[i]]), :(W[k[i]][:, 1])]
# Forms that only a cell has: SBBRMI has no code for them elsewhere.
const CELL_ONLY = [:(mask[:]), :(mask .== 1), :(kint .== 1), :(reverse(mask)), :(x[1] > 0 ? mask : flags[:, 1]),
    :(reverse(keep[i])), :(k[i] > 1 ? keep[i] : mask)]
const IN_CELLS = (:cell, :ragged, :axis, :count, :repeated, :named, :renamed, :called, :called_named, :called_nested, :called_plate)
const TAKEN = [
    [(place, m) for place in IN_CELLS for m in [SHARED; OF_CELL]];
    [(place, m) for place in (:cell, :ragged, :count, :named) for m in CELL_ONLY];
    [(place, m) for place in (:model, :model_named, :model_called, :member) for m in SHARED]]
# Lines of another shape: the statements before `name[i] = value`, and Julia's cells.
const OTHERS = [
    (:list_of_masks, [], :(a * sum([sum(x[m]) for m in keep]) + eta[i]), :([a * sum(sum(x[m]) for m in keep) + e for e in eta])),
    (:returned_flags, [:(r ~ flag_beside(t[i], flags, keep[i], a))], :(r.out + r.kind + 2.0 * r.first_kept),
        :([a * sum(t[i]) + flags[2, 1] + 2.0 * keep[i][1] for i in 1:3])),
    (:returned_column, [:(r ~ flag_beside(t[i], flags, keep[i], a))], :(r.out + sum(x[r.column])),
        :([a * sum(t[i]) + sum(x[flags[:, 1]]) for i in 1:3])),
    (:as_numbers, [:(q = keep[i])], :(sum(a .* q .* t[i]) + sum(q) + mask[i]),
        :([sum(a .* keep[i] .* t[i]) + sum(keep[i]) + mask[i] for i in 1:3])),
]
member_lists(name) = IndexCase("member lists", name, Any[:(for entry in records
        $(Symbol(name, :c))[entry.id] ~ member_cells(entry, keep, a)
    end), :($name = 1.0 .* $(Symbol(name, :c)))],
    julia_value(:([a * sum(sum(r.v[m]) for m in keep) for r in records])))
function other_case((title, statements, value, julia), j)
    name = Symbol(:p, j)
    IndexCase(string(title), name, Any[plate_of(name, statements, value)], julia_value(julia))
end

@stestset "an index of true/false values selects the true entries" begin
    cases = [[index_case(place, m, j) for (j, (place, m)) in enumerate(TAKEN)];
        [other_case(line, j) for (j, line) in enumerate(OTHERS)]; member_lists(:members)]
    for set in keys(FLAGS)
        d = (; NUMBERS..., FLAGS[set]...)
        stan = build_stan(stan_of(cases, d), "true_false_indexes_$set")
        for a in (0.7, -0.4)
            @test differing(stan, cases, d, a) == String[]
        end
    end
end

refusal(f) = try f(); "" catch err; sprint(showerror, err) end
@stestset "an index that BRM cannot tell from positions is refused" begin
    d = (; NUMBERS..., FLAGS.every...)
    for place in (:cell, :named, :called), m in (:(k[i] > 1 ? keep[i] : obs[i]), :([keep[i][j] for j in 1:3]), :(W[i]))
        @test occursin("true/false values", refusal(() -> stan_of([index_case(place, m, 1)], d)))
    end
end

# What a call makes of true/false values, as Julia's inference sees it.
true_positions(m) = [i for i in eachindex(m) if m[i]]
unknown_entry(m, v) = Any[m, v][1]
@stestset "what a call holds of true/false values" begin
    held(f, dotted, flags...) = BayesianRegressionModels._sb_call_flags(f, dotted, Any[flags...])
    mask = Vector{Bool}
    @test held(findall, false, mask) === held(sum, false, Matrix{Bool}) === held(true_positions, false, mask) === nothing
    @test held(*, true, mask, nothing) === held(exp, true, mask) === held(+, false, nothing, Bool) === nothing
    @test held(reverse, false, mask) === held(vcat, false, mask, mask) === held(first, false, Vector{mask}) === mask
    @test held(*, true, mask, mask) === held(>, true, nothing, nothing) === Union{Bool,mask}
    @test held(unknown_entry, false, mask, nothing) === held(nothing, false, mask) === Any
    @test held(nothing, false, nothing) === nothing
end

# The rows of an observation that true/false values select.
@stestset "true/false values select the rows of an observation" begin
    d = (; eta=[1.0, 2.0], y=[0.1, 0.9, 0.4, -0.7], obs=[[2, 1], [3, 4]], keep=[[true, true], [true, true]], mask=trues(4) |> collect)
    law(a) = logpdf(Normal(), a) + sum(sum(logpdf.(Normal(a * d.eta[i], 1.0), d.y[d.obs[i]])) for i in 1:2)
    for rows in (:(obs[i][keep[i]]), :(obs[i][mask[obs[i]]]), :(obs[i][findall(keep[i])]))
        model = brm(quote
            a ~ Normal(0.0, 1.0)
            @plate for i in eachindex(eta)
                mu[i] = a * eta[i]
                y[$rows] ~ Normal(mu[i], 1.0)
            end
        end; mod=@__MODULE__)(d)
        stan = build_stan(SBBRMI(model; mod=@__MODULE__, total_groups=()), "true_false_rows")
        @test all(a -> isapprox(BridgeStan.log_density(stan.model, [a]; propto=false), law(a); rtol=1e-10), (0.7, -0.4))
    end
end

# `M[i]` of a matrix in the plate of a component that a cell calls. BRM knows a matrix
# that the call names; StanBlocks' types show the others.
@brm function entry_sums(M, x, b)
    @plate for i in eachindex(x)
        r[i] = b * sum(M[i]) + x[i]
    end
    out = sum(r)
    return out
end
@brm function default_sums(D, x, b; M=2.0 .* D)
    @plate for i in eachindex(x)
        r[i] = b * sum(M[i]) + x[i]
    end
    out = sum(r)
    return out
end
@stestset "one index on a matrix that a call computes is refused" begin
    d = (; NUMBERS..., Ms=[NUMBERS.D, NUMBERS.D, NUMBERS.D], y=[0.1, 0.2, 0.3])
    for call in (:(entry_sums(2.0 .* D, x, a * eta[i])), :(entry_sums(D[:, 1:2], x, a * eta[i])), :(entry_sums(D .* eta[i], x, a)),
            :(entry_sums(Ms[i], x, a * eta[i])), :(default_sums(D, x, a * eta[i])))
        model = brm(Expr(:block, :(a ~ Normal(0.0, 1.0)), plate_of(:out, [:(w ~ $call)], :w), :(y .~ Normal.(out, 1.0)));
            mod=@__MODULE__)(d)
        @test occursin("for a row", refusal(() -> StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__, total_groups=()))))
    end
end
