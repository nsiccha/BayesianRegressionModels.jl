# test/true_false_indexes.jl — an index of true/false values selects the true entries
# on SBBRMI, however the model writes it and wherever it stands, or is refused.
#
# Stan stores such values as the numbers 0 and 1 and would read entries 0 and 1. With
# every value true, that is a density without an error, which only a comparison shows.
# `index_and_count_reads.jl` has the plain forms on both backends.
#
# One model holds many cases. Each has an offset of its own, and the density is quadratic
# in it, so moving one offset by one gives the sum of that case.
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
        r[j] = a * sum(v[m]) + v[j]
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
@brm function member_column(entry, flags, a)
    @plate for j in eachindex(entry.v)
        r[j] = a * sum(entry.v[flags[:, 1]])
    end
    out = sum(r)
    return out
end
@brm function matrix_total(M, b)
    out = b * sum(M[:, 1]) + sum(M[2, :])
    return out
end
StanBlocks.@deffun begin
    @inline picked_sum(v::vector[n], m::int[k]) = sum(v[m])
    above(v::vector[n], c::real)::int[n] = begin
        r::int[n]
        for i in 1:n
            r[i] = v[i] > c
        end
        return r
    end
    or_first(v::vector[n], i::int)::int = v[i] > 0 ? i : 1
    above_by(v::vector[n]; c::real)::int[n] = begin
        r::int[n]
        for i in 1:n
            r[i] = v[i] > c
        end
        return r
    end
    first_above(v::vector[n], c::real)::int = begin
        for i in 1:n
            if v[i] > c
                return i
            end
        end
        return 0
    end
    first_true(m::int[n])::int = begin
        for i in 1:n
            if m[i] == 1
                return i
            end
        end
        return n
    end
    by_type(v::vector[n], i::int)::int[n] = begin
        r::int[n]
        for j in 1:n
            r[j] = v[j] > i
        end
        return r
    end
    by_type(v::int[n], i::int)::int[2] = begin
        r::int[2]
        r[1] = 1
        r[2] = 2
        return r
    end
    by_type_named(v::vector[n]; i::int)::int[n] = begin
        r::int[n]
        for j in 1:n
            r[j] = v[j] > i
        end
        return r
    end
    above_six(v::vector[n], i::int, j::int, k::int, l::int, m::int)::int[n] = begin
        r::int[n]
        for z in 1:n
            r[z] = v[z] > i + j + k + l + m
        end
        return r
    end
end
# In Julia the first two give true/false values, and the others a position.
above_by(v; c=0.0) = v .> c
first_above(v, c) = findfirst(>(c), v)
# Positions of a vector, and true/false values of a list.
by_kind(v::Vector{Float64}) = [1, 2]
by_kind(v::Vector{Vector{Float64}}) = [true, true, false]
entry_of(v::Vector{Float64}, i::Integer) = v[i] > 0 ? i : one(i)
# Positions, also for a list, a text and a call that always throws.
first_of(v::Vector{Float64}) = 1
first_of(v::Vector{<:Vector}) = length(first(v))
first_of(name::String) = length(name)
first_of(_) = error("no first entry")
of_five(v, i, j, k, l) = min(i + j + k + l, length(v))
has_large(v::Vector{Float64}) = any(>(1.5), v)
true_only(v::Vector{Float64}) = [entry > 0 for entry in v]
# One method that gives true/false values for a vector of `Float64` beside an integer, and
# positions for any other arguments.
by_type(v, i) = v isa Vector{Float64} && i isa Integer ? v .> i : [1, 2]
by_type_named(v; i) = by_type(v, i)
above_six(v, i, j, k, l, m) = v .> i + j + k + l + m
above_first(vs...) = vs[1] .> vs[2]
above(v, c) = v .> c
or_first(v, i) = v[i] > 0 ? i : 1
@brm function above_sum(v, a)
    out = a * sum(v[above(v, 0.1)])
    return out
end
@brm function by_type_sum(v, a)
    out = a * sum(v[by_type(v, 1)])
    return out
end
@brm function by_type_cells(v, a)
    @plate for j in eachindex(v)
        r[j] = a * sum(v[by_type(v, 1)]) + v[j]
    end
    out = sum(r)
    return out
end
@brm function by_type_member(entry, a)
    @plate for j in eachindex(entry.v)
        r[j] = a * sum(entry.v[by_type(entry.v, 1)]) + entry.v[j]
    end
    out = sum(r) + a * sum(entry.v[by_type(entry.v, 1)])
    return out
end
@brm function one_flag(m)
    out = m
    return out
end
@brm function chosen_by_name(v; m, a)
    out = a * sum(v[m])
    return out
end
@brm function passes_on(v, m, a)
    out = a * sum(v)
    return (; out, m)
end
# Arrays of true/false values that a plate or a `@scan` of the component fills.
@brm function kept_inside(v, m, a)
    @plate for j in eachindex(v)
        on[j] = m[j]
    end
    out = a * sum(v[on])
    return out
end
@brm function copied_flags(m)
    @plate for j in eachindex(m)
        on[j] = m[j]
    end
    return on
end
@brm function equal_to(v, k, a)
    chosen = k .== 1
    return chosen
end
# Components that observe a true/false response and then select by it.
@brm function observed_sum(v, y, a)
    y .~ BernoulliLogit.(a .* v)
    out = a * sum(v[y])
    return out
end
@brm function observed_given(v, y, a)
    y .~ BernoulliLogit.(a .* v)
    w ~ chosen_sum(v, y, a)
    out = 1.0 * w
    return out
end
@brm function observed_returned(v, y)
    y .~ BernoulliLogit.(v)
    m = y
    return m
end
@brm function observed_by_plate(v, y, a)
    @plate for j in eachindex(v)
        y[j] ~ BernoulliLogit(a * v[j])
    end
    out = a * sum(v[y])
    return out
end
@brm function observed_member(entry, a)
    entry.seen .~ BernoulliLogit.(a .* entry.v)
    out = a * sum(entry.v[entry.seen])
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
plate_value(v, m, a) = length(v) * a * sum(v[m]) + sum(v)

all_true(x::AbstractArray{Bool}) = fill(true, size(x))
all_true(x::Union{Number,AbstractArray{<:Real}}) = x
all_true(x::Symbol) = x
all_true(x) = map(all_true, x)
const SOME = (; mask=[true, false, true], seen=[true, false, true], watched=[false, true, true], flags=Bool[1 0; 0 1; 1 1], keep=[Bool[1, 0, 1], Bool[0, 1, 1], Bool[1, 1, 0]],
    W=[Bool[1 0; 0 1; 1 1], Bool[0 1; 1 1; 1 0], Bool[1 1; 1 1; 0 1]], nt=(; m=Bool[0, 1, 1], F=Bool[1 0; 0 1; 1 1]),
    mixed=(; m=Bool[1, 1, 0], z=2.0),
    pairs=[[Bool[1, 0, 1], Bool[0, 1, 1]], [Bool[1, 1, 0], Bool[1, 0, 0]], [Bool[0, 0, 1], Bool[1, 1, 1]]],
    # A response of its own for each component that observes one.
    (Symbol(:heard, j) => [Bool[1, 0, 1], Bool[0, 1, 1], Bool[1, 1, 0]] for j in 1:4)...,
    answers=[(; id=:p, v=[1.0, 3.0, 2.0], seen=Bool[0, 1, 1]), (; id=:q, v=[4.0, -1.0, 0.5], seen=Bool[1, 0, 1])])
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
const COLUMNS = (keys(NUMBERS)..., keys(SOME)...)
julia_value(value) = Core.eval(@__MODULE__, :((d, a) -> begin
    (; $(COLUMNS...)) = d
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
# Every form in a plain cell, and one of each kind in the other places.
const KINDS = [:mask, :(flags[:, 1]), :(W[2][:, 2]), :(keep[i]), :(W[i][:, 1]), :(keep[i][idx]), :(obs[i][keep[i]])]
const TAKEN = (
    cell=[(:cell, m) for m in [SHARED; OF_CELL; CELL_ONLY]],
    in_cells=[(place, m) for place in (:ragged, :axis, :count, :repeated, :named, :renamed) for m in KINDS],
    components=[(place, m) for place in (:called, :called_named, :called_nested, :called_plate) for m in KINDS],
    arrays=[], sources=[], types=[],
    model=[(place, m) for place in (:model, :model_named, :model_called, :member) for m in SHARED[1:8]])
# Lines of another shape: the statements before `name[i] = value`, and Julia's cells.
const OTHERS = [
    (:getindex, [:(m = getindex(W, i))], :(a * sum(getindex(t[i], keep[i])) + a * sum(x[m[:, 1]]) + getindex(D, 5)),
        :([a * sum(t[i][keep[i]]) + a * sum(x[W[i][:, 1]]) + D[5] for i in 1:3])),
    (:returned_flags, [:(r ~ flag_beside(t[i], flags, keep[i], a))], :(r.out + r.kind + 2.0 * r.first_kept),
        :([a * sum(t[i]) + flags[2, 1] + 2.0 * keep[i][1] for i in 1:3])),
    (:returned_column, [:(r ~ flag_beside(t[i], flags, keep[i], a))], :(r.out + sum(x[r.column])),
        :([a * sum(t[i]) + sum(x[flags[:, 1]]) for i in 1:3])),
    (:in_scan, [:(@scan begin
            s[1] = a * sum(x[keep[1]])
            for j in 2:3
                s[j] = s[j-1] + a * sum(x[keep[j]])
            end
        end)], :(s[3] + eta[i]), :([a * sum(sum(x[m]) for m in keep) + e for e in eta])),
    # A list over the vectors, as a value of the cell and inside another list.
    (:listed, [], :(a * sum([sum(x[m]) for m in keep]) + eta[i]),
        :([a * sum(sum(x[m]) for m in keep) + e for e in eta])),
    (:listed_of_cell, [:(found = [sum(t[i][m]) for m in pairs[i]])], :(a * found[1] + 2.0 * found[2]),
        :([a * sum(t[i][pairs[i][1]]) + 2.0 * sum(t[i][pairs[i][2]]) for i in 1:3])),
    # A function that the model's author wrote for Stan.
    (:own_function, [], :(a * picked_sum(t[i], keep[i]) + picked_sum(x, mask)),
        :([a * sum(t[i][keep[i]]) + sum(x[mask]) for i in 1:3])),
    (:columns, [:(w ~ matrix_total(D[:, 1:2], a * eta[i]))], :w, :([a * e * sum(D[:, 1]) + sum(D[2, :]) for e in eta])),
    # A returned field that goes on to another component.
    (:returned_mask, [:(r ~ passes_on(t[i], keep[i], a)), :(w ~ chosen_sum(t[i], r.m, a))], :(w + r.out),
        :([a * sum(t[i][keep[i]]) + a * sum(t[i]) for i in 1:3])),
    (:returned_keyword, [:(r ~ passes_on(t[i], keep[i], a)), :(w ~ chosen_by_name(t[i]; m=r.m[idx], a))], :(w + r.out),
        :([a * sum(t[i][keep[i][idx]]) + a * sum(t[i]) for i in 1:3])),
    (:returned_matrix_column, [:(r ~ flag_beside(t[i], flags, keep[i], a)), :(w ~ chosen_sum(x, r.column, a))], :(w + r.out),
        :([a * sum(x[flags[:, 1]]) + a * sum(t[i]) for i in 1:3])),
    (:record_column, [], :(a * sum(x[nt.F[:, 1]]) + sum(x[nt.m])), :([a * sum(x[nt.F[:, 1]]) + sum(x[nt.m]) for i in 1:3])),
    (:list_of_lists, [], :(a * sum(x[pairs[i][2]])), :([a * sum(x[pairs[i][2]]) for i in 1:3])),
    # Positions that a call finds in true/false values.
    (:masked_rows, [:(q = x[mask])], :(a * sum(q[flags[mask, 1]])), :([a * sum(x[mask][flags[mask, 1]]) for i in 1:3])),
    (:own_position, [:(p = first_true(mask))], :(a * t[i][first_true(keep[i])] + x[p]),
        :([a * t[i][findfirst(keep[i])] + x[findfirst(mask)] for i in 1:3])),
    (:counted, [], :(a * sum([m * x[j] for (j, m) in enumerate(mask)])), :(fill(a * sum(x[mask]), 3))),
    (:as_numbers, [:(q = keep[i])], :(sum(a .* q .* t[i]) + sum(q) + mask[i]),
        :([sum(a .* keep[i] .* t[i]) + sum(keep[i]) + mask[i] for i in 1:3])),
]
# Components called for each record, with all the masks.
of_records(name, call, julia) = IndexCase(string(call), name, Any[:(for entry in records
        $(Symbol(name, :c))[entry.id] ~ $call
    end), :($name = 1.0 .* $(Symbol(name, :c)))], julia_value(:([$julia for r in records])))
const OF_RECORDS = [of_records(:members, :(member_cells(entry, keep, a)), :(a * sum(sum(r.v[m]) for m in keep))),
    of_records(:member_columns, :(member_column(entry, flags, a)), :(3a * sum(r.v[flags[:, 1]])))]
# Statements of the model that fill an array of true/false values, which is an index then.
filled(array, over, value) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test),
    Expr(:for, :(i = eachindex($over)), Expr(:block, :($array[i] = $value))))
const OF_ARRAYS = [
    (:plate, [filled(:on1, :x, :(mask[i]))], :(a * sum(x[on1]) .+ eta), :(a * sum(x[mask]) .+ eta)),
    (:plate_column, [filled(:on2, :x, :(flags[i, 1]))], :(a * sum(D[on2, 2]) .+ eta), :(a * sum(D[flags[:, 1], 2]) .+ eta)),
    (:plate_in_cell, [filled(:on4, :x, :(mask[i])), filled(:in4, :eta, :(a * sum(x[on4]) + eta[i]))], :(1.0 .* in4),
        :(a * sum(x[mask]) .+ eta)),
    (:plate_given, [filled(:on5, :x, :(mask[i])), :(in5 ~ chosen_sum(x, on5, a))], :(in5 .+ eta), :(a * sum(x[mask]) .+ eta)),
    (:plate_inside, [:(in6 ~ kept_inside(x, mask, a))], :(in6 .+ eta), :(a * sum(x[mask]) .+ eta)),
    (:plate_returned, [:(on7 ~ copied_flags(mask))], :(a * sum(x[on7]) .+ eta), :(a * sum(x[mask]) .+ eta)),
    (:test_returned, [:(on8 ~ equal_to(x, kint, a))], :(a * sum(x[on8]) .+ eta), :(a * sum(x[kint .== 1]) .+ eta)),
    (:scan, [:(@scan begin
            on9[1] = mask[1]
            for j in 2:3
                on9[j] = mask[j]
            end
        end)], :(a * sum(x[on9]) .+ eta), :(a * sum(x[mask]) .+ eta)),
    (:scan_of_itself, [:(@scan begin
            on10[1] = mask[1]
            for j in 2:3
                on10[j] = on10[j-1] && mask[j]
            end
        end)], :(a * sum(x[on10]) .+ eta), :(a * sum(x[accumulate(&, mask)]) .+ eta)),
    (:record, [], :(a * sum(x[nt.F[:, 1]]) + sum(x[nt.m]) .+ eta), :(a * sum(x[nt.F[:, 1]]) + sum(x[nt.m]) .+ eta)),
    (:mixed_record, [], :(a * sum(x[mixed.m]) .+ mixed.z .+ eta), :(a * sum(x[mixed.m]) .+ mixed.z .+ eta)),
    (:list_of_lists, [], :(a * sum(x[pairs[1][2]]) .+ eta), :(a * sum(x[pairs[1][2]]) .+ eta)),
]
in_a_cell(name, call, value) = plate_of(name, [:(w ~ $call)], value)
# Values that a response, a statement further down or a function of the author gives.
of_response(name, value) = [:(seen .~ BernoulliLogit.(a .* x)), filled(name, :eta, value)]
const OF_SOURCES = [
    (:response, of_response(:s1, :(a * sum(x[seen]) + sum(D[seen, 1]) + a * sum(t[i][seen]) + sum(x[seen[idx]]))), :(1.0 .* s1),
        :([a * sum(x[seen]) + sum(D[seen, 1]) + a * sum(t[i][seen]) + sum(x[seen[idx]]) for i in 1:3])),
    (:response_given, [Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(eta)
            w ~ chosen_sum(x, seen, a * eta[i])
            s2[i] = w
        end))], :(1.0 .* s2), :([a * e * sum(x[seen]) for e in eta])),
    (:response_copied, [Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(watched)
            watched[i] ~ BernoulliLogit(a)
            on20[i] = watched[i]
        end))], :(a * sum(x[on20]) .+ eta), :(a * sum(x[watched]) .+ eta)),
    (:given_below, [Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(mask)
            on21[i] = q
            s3[i] = a * sum(t[i][p])
            q ~ one_flag(mask[i])
            p ~ one_flag(keep[i])
        end))], :(a * sum(x[on21]) .+ s3), :([a * sum(x[mask]) + a * sum(t[i][keep[i]]) for i in 1:3])),
    (:own_test, [filled(:s4, :eta, :(a * sum(x[above(x, 0.1)]) + a * sum(x[above(t[i], 1.5)]) + eta[i]))],
        :(a * sum(x[above(x, 0.6)]) .+ s4), :([a * sum(x) + a * sum(x[t[i] .> 1.5]) + eta[i] + 30a for i in 1:3])),
    (:own_keyword, [filled(:s10, :eta, :(a * sum(x[above_by(x; c=0.6)]) + a * sum(t[i][above_by(t[i], c=1.5)]) + eta[i]))],
        :(1.0 .* s10), :([30a + a * sum(t[i][t[i] .> 1.5]) + eta[i] for i in 1:3])),
    (:own_first, [filled(:s11, :eta, :(a * x[first_above(x, 15.0)] + eta[i]))], :(1.0 .* s11), :(20a .+ eta)),
    (:own_test_given, [:(s5 ~ above_sum(x, a))], :(s5 .+ eta), :(a * sum(x) .+ eta)),
    (:own_position, [filled(:s6, :eta, :(a * x[or_first(x, i)] + eta[i]))], :(1.0 .* s6), :(a .* x .+ eta)),
    # A component that a cell calls observes the response.
    (:response_inside, [in_a_cell(:s12, :(observed_sum(t[i], heard1[i], a)), :(w + eta[i]))], :(1.0 .* s12),
        :([a * sum(t[i][heard1[i]]) + eta[i] for i in 1:3])),
    (:response_inside_given, [in_a_cell(:s13, :(observed_given(t[i], heard2[i], a)), :(w + eta[i]))], :(1.0 .* s13),
        :([a * sum(t[i][heard2[i]]) + eta[i] for i in 1:3])),
    (:response_inside_returned, [in_a_cell(:s14, :(observed_returned(t[i], heard3[i])), :(a * sum(t[i][w]) + eta[i]))],
        :(1.0 .* s14), :([a * sum(t[i][heard3[i]]) + eta[i] for i in 1:3])),
    (:response_inside_plate, [in_a_cell(:s15, :(observed_by_plate(t[i], heard4[i], a)), :(w + eta[i]))], :(1.0 .* s15),
        :([a * sum(t[i][heard4[i]]) + eta[i] for i in 1:3])),
    (:response_of_member, [:(for entry in answers
            s16[entry.id] ~ observed_member(entry, a)
        end)], :(1.0 .* s16), :([a * sum(r.v[r.seen]) for r in answers])),
]
# A function of the author whose arguments' types decide whether it gives true/false values
# or positions, in each place.
const OF_TYPES = [
    (:own_by_type, [], :(a * sum(x[by_type(x, 15)]) + a * sum(x[by_type(kint, 15)]) + sum(D[by_type(D[:, 2], 4), 1]) .+ eta),
        :(a * 20 + a * (x[1] + x[2]) + D[3, 1] .+ eta)),
    (:own_by_type_keyword, [], :(a * sum(x[by_type_named(x; i=15)]) .+ eta), :(20a .+ eta)),
    (:own_by_type_computed, [:(z17 = 2.0 .* x)], :(a * sum(x[by_type(z17, 3)]) .+ eta), :(30a .+ eta)),
    (:own_by_type_cells, [filled(:s18, :eta, :(a * sum(x[by_type(x, 15)]) + a * sum(t[i][by_type(t[i], k[i])]) +
            a * sum(x[by_type(kint, k[i])]) + eta[i]))], :(1.0 .* s18),
        :([20a + a * sum(t[i][t[i] .> k[i]]) + a * (x[1] + x[2]) + eta[i] for i in 1:3])),
    (:own_by_type_named_in_cell, [Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(eta)
            z = 2.0 .* t[i]
            m = by_type(z, 3)
            s19[i] = a * sum(x[m]) + a * sum([sum(x[by_type(x, j)]) for j in 1:2])
        end))], :(1.0 .* s19), :([a * sum(x[t[i] .> 1.5]) + 60a for i in 1:3])),
    (:own_by_type_given, [:(s20 ~ by_type_sum(x, a)), :(s21 ~ by_type_cells(x, a))], :(s20 + s21 .+ eta),
        :(4 * 30a + sum(x) .+ eta)),
    (:own_by_type_inside, [in_a_cell(:s22, :(by_type_sum(t[i], a)), :(w + eta[i])),
            in_a_cell(:s23, :(by_type_cells(t[i], a)), :(w + eta[i]))], :(s22 .+ s23),
        :([4a * sum(t[i][t[i] .> 1]) + sum(t[i]) + 2eta[i] for i in 1:3])),
    (:own_by_type_of_member, [:(for entry in records
            s24[entry.id] ~ by_type_member(entry, a)
        end)], :(1.0 .* s24), :([4a * sum(r.v[r.v .> 1]) + sum(r.v) for r in records])),
    (:own_of_six, [filled(:s25, :eta, :(a * sum(x[above_six(x, 1, 1, 1, 1, i)]) + eta[i]))],
        :(a * sum(x[above_six(x, 1, 2, 3, 4, 5)]) .+ s25), :(50a .+ eta)),
]
array_case((title, statements, value, julia), j) =
    IndexCase(string(title), Symbol(:r, j), Any[statements..., :($(Symbol(:r, j)) = $value)], julia_value(julia))
function other_case((title, statements, value, julia), j)
    name = Symbol(:p, j)
    IndexCase(string(title), name, Any[plate_of(name, statements, value)], julia_value(julia))
end

for group in keys(TAKEN)
    @stestset "an index of true/false values selects the true entries: $group" begin
        cases = [index_case(place, m, j) for (j, (place, m)) in enumerate(TAKEN[group])]
        group === :model && append!(cases, [[other_case(line, j) for (j, line) in enumerate(OTHERS)]; OF_RECORDS])
        group === :sources && append!(cases, [array_case(line, 100 + j) for (j, line) in enumerate(OF_SOURCES)])
        group === :types && append!(cases, [array_case(line, 200 + j) for (j, line) in enumerate(OF_TYPES)])
        group === :arrays && append!(cases, [array_case(line, j) for (j, line) in enumerate(OF_ARRAYS)])
        for set in keys(FLAGS)
            d = (; NUMBERS..., FLAGS[set]...)
            stan = build_stan(stan_of(cases, d), "true_false_indexes_$(group)_$set")
            for a in (0.7, -0.4)
                @test differing(stan, cases, d, a) == String[]
            end
        end
    end
end

refusal(f) = try f(); "" catch err; sprint(showerror, err) end
@stestset "an index that BRM cannot tell from positions is refused" begin
    d = (; NUMBERS..., FLAGS.every...)
    # Julia has no value for some of them.
    message(c) = refusal(() -> stan_of([IndexCase(c.title, c.name, c.statements, julia_value(:(eta)))], d))
    for place in (:cell, :named), m in (:(k[i] > 1 ? keep[i] : obs[i]), :([keep[i][j] for j in 1:3]), :(W[i]))
        @test occursin("true/false values", message(index_case(place, m, 1)))
    end
    @test occursin("true/false values", message(index_case(:called, :(W[i]), 1)))
    # A number of either kind, which gives true/false values or positions.
    for place in (:cell, :named), m in (:(by_type(x, eta[i] > 1 ? 1 : 2.5)), :(by_type(a .* x, a)))
        @test occursin("true/false values", message(index_case(place, m, 1)))
    end
    @test occursin("true/false values", message(index_case(:model, :(by_type(x, a)), 1)))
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
    @test held(above, false, nothing, nothing) === held(ifelse, true, mask, Bool, Bool) === Union{Bool,mask}
    @test held(or_first, false, nothing, nothing) === held(first_true, false, nothing) === held(first_above, false, nothing, nothing) ===
        held(entry_of, false, nothing, nothing) === nothing
    named(f, names, flags...) = BayesianRegressionModels._sb_call_flags(f, false, Any[flags...], names)
    @test named(above_by, (:c,), nothing, nothing) === held(above_by, false, nothing) === Union{Bool,mask}
    # It depends on the argument, so BRM cannot tell.
    @test held(by_kind, false, nothing) === Any
    @test held(first_of, false, nothing) === nothing
    # The types of its arguments tell. Where they are open, one argument beside another
    # decides, and a method that one trial reached is not one that they all agree on.
    typed(f, types...; dotted=false, names=()) = BayesianRegressionModels._sb_call_flags(f, dotted,
        Any[nothing for _ in types], names, Any[T isa Type ? Any[T] : T for T in types])
    open, numbers = BayesianRegressionModels._SB_KINDS, BayesianRegressionModels._SB_NUMBER_KINDS
    vector = Vector{Float64}
    @test typed(by_type, vector, Int) === typed(by_type_named, vector, Int; names=(:i,)) === mask
    @test typed(by_type, vector, Float64) === typed(by_type, Vector{Int}, Int) === typed(by_type, Vector{Int}, open) === nothing
    @test held(by_type, false, nothing, nothing) === named(by_type_named, (:i,), nothing, nothing) ===
        typed(by_type, vector, numbers) === typed(by_type, open, Int) === Any
    # A call for each entry takes entries, and the whole of a `Ref`.
    @test typed(by_type, Vector{vector}, Int; dotted=true) === typed(by_type, Ref{vector}, Vector{Int}; dotted=true) === Any
    @test typed(by_type, vector, Int; dotted=true) === nothing
    @test typed(has_large, Vector{vector}; dotted=true) === Union{Bool,mask}
    # Stan takes whole numbers for real ones, where this Julia function has no method.
    @test typed(has_large, Vector{Int}) === Bool
    # Any number of arguments of known types, and no more trials than the limit otherwise.
    @test typed(of_five, vector, Int, Int, Int, Int) === typed(of_five, open, Int, Int, Int, numbers) === nothing
    @test typed(above_six, vector, fill(Int, 5)...) === typed(above_first, fill(vector, 40)...) === mask
    @test held(of_five, false, fill(nothing, 5)...) === held(above_six, false, fill(nothing, 6)...) ===
        held(above_first, false, fill(nothing, 40)...) === Any
    @test BayesianRegressionModels._sb_count_trials(fill([1, 2, 3, 4], 32), 256) == 257
    # A tuple holds the model's columns. A response that new data leaves out is a vector.
    kinds(x) = BayesianRegressionModels._sb_kinds(x)
    column(x) = BayesianRegressionModels.NamedColumn(:c, BayesianRegressionModels.DataColumn(x))
    @test kinds((column([1.0]), 1)) == kinds(Any[column([1.0])]) == [Any] && typed(by_type, Any, Int) === Any
    @test kinds(column(BayesianRegressionModels._BRMAbsentResponse{Float64}(:c))) == kinds(column([1.0])) == [vector]
    # A plate takes the rows of a matrix, and a loop its entries.
    scope = BayesianRegressionModels._SBCellScope(@__MODULE__, Dict{Symbol,Any}(:D => [1.0 2.0]), (:D,), (:row,), :i, :(D[1]))
    @test BayesianRegressionModels._sb_kinds(:row, scope) == [vector]
    BayesianRegressionModels._sb_name_items!(scope, :(entry = D), scope)
    BayesianRegressionModels._sb_name_items!(scope, :(j = 1:3), scope)
    @test BayesianRegressionModels._sb_kinds.([:entry, :j, :(D[:, j]), :(D[1, :] .+ j)], Ref(scope)) ==
        [[Float64], [Int], [vector], [vector]]
    # A name that gets values of two types.
    BayesianRegressionModels._sb_name_flags!(scope, :j, nothing, Any[Float64])
    @test BayesianRegressionModels._sb_kinds(:j, scope) === open
    @test open == [Float64, Int, vector, Vector{Int}, Matrix{Float64}, Matrix{Int}, Vector{vector}]
    # One value for each vector of a list; and a list of true/false vectors.
    @test held(has_large, true, nothing) === Union{Bool,mask}
    @test held(true_only, true, nothing) === Any
    cell = BayesianRegressionModels._SBCellScope(@__MODULE__, Set{Symbol}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), :i,
        Set{Symbol}(), Set{Symbol}(), Set{Symbol}(), Set([:keep]), Dict{Symbol,Any}(:keep => mask), Dict{Symbol,Bool}(),
        Dict{Symbol,Any}(), Set{Symbol}())
    @test all(call -> BayesianRegressionModels._sb_flags(call, cell) === mask, (:(sort(keep; rev=true)), :(sort(keep, rev=true))))
    # Only StanBlocks knows what it gives.
    @test held(first_true, false, mask) === BayesianRegressionModels._SBStanResult
    data = BayesianRegressionModels._sb_data_flags
    @test data([[mask(), mask()]]) === data([[[true]], [[false], [true]]]) === Vector{Vector{mask}}
    @test data((; m=[true], n=1.0)) === NamedTuple{(:m, :n),Tuple{mask,Nothing}}
    @test data([1.0, 2.0]) === data(["a"]) === data((; n=1.0)) === data(Vector{Float64}[]) === nothing
    @test data(Any[true, [true]]) === data((true, 1)) === Any
end

# A default of a component that computes from cells holding vectors.
@brm function counts_default(v, a; m=length(2.0 .* v))
    out = a * m
    return out
end
@brm function product_default(s, v, a; w=s .* v)
    out = a * sum(w[1])
    return out
end
@brm function scaled_defaults(u, v, a; n=length(v) .* v, s=v ./ sum(u), f=u[1] .* v)
    out = a * sum(n[1]) + 10.0 * sum(s[1]) + 100.0 * sum(f[1])
    return out
end
@brm function plain_defaults(v, a; n=length(v), w=2.0 .* v)
    out = a * n + sum(w[1])
    return out
end
@stestset "a default that computes from cells holding vectors has Julia's value or is refused" begin
    d = (; NUMBERS..., FLAGS.every...)
    cells = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(eta)
        pw[i] = [a * eta[i], 2.0]
        ps[i] = a * eta[i]
    end))
    case(call, julia) = IndexCase(string(call), :s1, Any[cells, plate_of(:s1, [:(w ~ $call)], :w)], julia_value(julia))
    for call in (:(counts_default(pw, a)), :(product_default(ps, pw, a)), :(product_default(pw, ps, a)))
        @test occursin("default of the component input", refusal(() -> stan_of([case(call, :eta)], d)))
    end
    # An entry of a computed list of vectors is a vector.
    listed = IndexCase("entry of a list", :s12, Any[cells, :(tt = a .* t), plate_of(:s12, [:(w ~ product_default(tt[i], pw, a))], :w)], julia_value(:eta))
    @test occursin("default of the component input", refusal(() -> stan_of([listed], d)))
    # Vectors with names of the cell, one of them drawn.
    for (name, given) in ((:s8, :(q = t[i])), (:s9, :(q ~ Dirichlet(2, 1.0))))
        line = IndexCase(string(given), name, Any[cells, plate_of(name, [given, :(w ~ product_default(q, pw, a))], :w)], julia_value(:eta))
        @test occursin("default of the component input", refusal(() -> stan_of([line], d)))
    end
    right = [case(:(plain_defaults(pw, a)), :([3a + 2 * (a * eta[1] + 2.0) for e in eta]))]
    # One number that the inputs give scales them too.
    cells2 = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :test), :(for i in eachindex(eta)
        qw[i] = [a * eta[i], 2.0]
        qs[i] = a * eta[i] + 3.0
    end))
    push!(right, IndexCase("scaled by a number of the inputs", :s7,
        Any[cells2, plate_of(:s7, [:(w ~ scaled_defaults(qs, qw, a))], :w)],
        julia_value(:(begin
            qw = [[a * e, 2.0] for e in eta]; qs = a .* eta .+ 3.0
            fill(a * sum(length(qw) .* qw[1]) + 10.0 * sum(qw[1] ./ sum(qs)) + 100.0 * sum(qs[1] .* qw[1]), 3)
        end))))
    # One number of the cell scales the vectors, as one of the model does.
    for (j, scale) in enumerate((:(eta[i]), :(a * eta[i]), :q))
        name = Symbol(:s, 1 + j)
        push!(right, IndexCase("scaled by $scale", name,
            Any[plate_of(name, [:(q = exp(eta[i])), :(w ~ product_default($scale, pw, a))], :w)],
            julia_value(:([(q = exp(eta[i]); a * sum($scale .* [a * eta[1], 2.0])) for i in 1:3]))))
    end
    @test differing(build_stan(stan_of(right, d), "true_false_defaults"), right, d, 0.7) == String[]
end

@stestset "a default scaled by a number of the data follows new data" begin
    model = brm(quote
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(eta)
            pw[i] = [a * eta[i], 2.0]
        end
        @plate for i in eachindex(eta)
            w ~ product_default(scale, pw, a)
            out[i] = w
        end
        y .~ Normal.(out, 1.0)
    end; mod=@__MODULE__)
    old, new = (; eta=[1.0, 2.0], scale=1.5, y=[0.1, 0.2]), (; eta=[1.0, 2.0], scale=2.5, y=[0.3, 0.2])
    law(d, a) = logpdf(Normal(), a) + sum(logpdf.(Normal(a * d.scale * (a * d.eta[1] + 2.0), 1.0), d.y))
    fit = SBBRMI(model(old); mod=@__MODULE__, total_groups=())
    for (sb, d) in ((fit, old), (reprocess(fit, new; freeze_constants=false), new))
        stan = build_stan(sb, "true_false_default_refit")
        @test BridgeStan.log_density(stan.model, [0.7]; propto=false) ≈ law(d, 0.7)
    end
end

# A component that a cell calls keeps the types of its arguments for new data.
@stestset "an index that its arguments' types decide follows new data" begin
    model = brm(quote
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(eta)
            w ~ by_type_sum(t[i], a)
            out[i] = w + eta[i]
        end
        y .~ Normal.(out .+ a * sum(x[by_type(x, 1)]), 1.0)
    end; mod=@__MODULE__)
    old = (; eta=[1.0, 2.0], t=[[1.0, 3.0, 2.0], [4.0, 1.0]], x=[2.0, 0.5], y=[0.1, 0.2])
    new = (; eta=[0.5, 1.0], t=[[5.0, 0.5], [2.0, 1.0, 3.0, 0.1]], x=[0.5, 3.0, 4.0], y=[0.3, 0.2])
    above_one(v) = sum(v[v .> 1])
    law(d, a) = logpdf(Normal(), a) + sum(logpdf.(Normal.(a .* above_one.(d.t) .+ d.eta .+ a * above_one(d.x), 1.0), d.y))
    fit = SBBRMI(model(old); mod=@__MODULE__, total_groups=())
    for (sb, d) in ((fit, old), (reprocess(fit, new; freeze_constants=false), new))
        stan = build_stan(sb, "true_false_types_refit")
        @test BridgeStan.log_density(stan.model, [0.7]; propto=false) ≈ law(d, 0.7)
    end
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
