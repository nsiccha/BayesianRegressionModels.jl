# test/record_data_in_cells.jl — a `@plate` cell reads a field of a record in the data.
#
# A record, `num = (; z=2.0, v=[1.0, 2.0])`, can mix numbers, vectors, other records and
# tuples. SBBRMI keeps its fields, so every line below has Julia's density, and refuses a
# `missing` in one of them. RKBRMI reads tuples, but no records, and says so.
#
# Run: julia --startup-file=no --project=test test/record_data_in_cells.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@brm function scaled_sum(v, z, a)
    out = a * z * sum(v)
    return out
end

@brm function of_record(r, a)
    out = a * r.z * sum(r.v)
    return out
end

const RECORDS = (; eta=[1.0, 2.0, 0.5], y=[0.3, -0.1, 0.2],
    vectors=(; v=[1.0, 2.0], m=[true, false]), num=(; z=2.0, v=[1.0, 2.0]),
    flat=(; m=[true, false, true], z=2.0), deep=(; r=(; id=[1, 2]), z=2.0),
    deeper=(; r=(; m=[true, false, true]), v=[1.0, 2.0]), count=(; k=2, v=[1.0, 2.0]),
    numbers=(; z=2.0, k=3), pair=(2.0, [1.0, 2.0]), limits=(2.0, 3.0),
    vector_pair=([1.0, 2.0], [3.0]), text_pair=("a", [1.0, 2.0]),
    ragged=(; z=2.0, t=[[1.0], [2.0, 3.0], [4.0]]),
    named=(; id=:p, label="first", none=nothing, names=["a", "b"], groups=[["a"], ["b", "c"]],
        gap=[1.0, missing], v=[1.0, 2.0]),
    exact=(; angle=π, half=1 // 2, v=[1.0, 2.0]),
    inner=(; r=(; id=:p, v=[1.0, 2.0]), z=2.0), unread=(; id=:p, v=[1.0, 2.0]))
# The value of a cell, what Julia gives for it with the data `d`, statements of the cell
# before it, and those of the model.
field(cell, julia, before...; model=[]) = (; cell, julia, before, model)
const FIELDS = [
    field(:(a * sum(vectors.v)), (d, a, i) -> a * sum(d.vectors.v)),
    field(:(a * num.z * sum(num.v)), (d, a, i) -> a * d.num.z * sum(d.num.v)),
    field(:(a * num.z), (d, a, i) -> a * d.num.z),
    field(:(a * flat.z * sum(eta[flat.m])), (d, a, i) -> a * d.flat.z * sum(d.eta[d.flat.m])),
    field(:(a * deep.z * sum(eta[deep.r.id])), (d, a, i) -> a * d.deep.z * sum(d.eta[d.deep.r.id])),
    field(:(a * sum(eta[deeper.r.m]) * sum(deeper.v)),
        (d, a, i) -> a * sum(d.eta[d.deeper.r.m]) * sum(d.deeper.v)),
    field(:(a * count.k * sum(count.v)), (d, a, i) -> a * d.count.k * sum(d.count.v)),
    field(:(a * numbers.z * numbers.k), (d, a, i) -> a * d.numbers.z * d.numbers.k),
    field(:(a * pair[1] * sum(pair[2])), (d, a, i) -> a * d.pair[1] * sum(d.pair[2])),
    # A cell slices names, so the list of vectors is bound first.
    field(:(a * limits[1] * limits[2]), (d, a, i) -> a * d.limits[1] * d.limits[2]),
    field(:(a * sum(vector_pair[1]) * sum(vector_pair[2])),
        (d, a, i) -> a * sum(d.vector_pair[1]) * sum(d.vector_pair[2])),
    field(:(a * ragged.z * sum(parts[i])), (d, a, i) -> a * d.ragged.z * sum(d.ragged.t[i]);
        model=[:(parts = ragged.t)]),
    # Stan cannot hold a name or a text, and one field has a `missing`. The others are read.
    field(:(a * sum(named.v)), (d, a, i) -> a * sum(d.named.v)),
    field(:(a * exact.angle * exact.half), (d, a, i) -> a * d.exact.angle * d.exact.half),
    field(:(w + 0.0), (d, a, i) -> a * d.num.z * sum(d.num.v), :(w ~ of_record(num, a))),
    field(:(a * inner.z * sum(inner.r.v)), (d, a, i) -> a * d.inner.z * sum(d.inner.r.v)),
    field(:(a * total), (d, a, i) -> a * sum(d.unread.v); model=[:(total = sum(unread.v))]),
    field(:(w + 0.0), (d, a, i) -> a * d.num.z * sum(d.num.v), :(w ~ scaled_sum(num.v, num.z, a))),
]
function model_of(fields, data)
    body = Any[:(a ~ Normal(0.0, 1.0)), (s for f in fields for s in f.model)...]
    for (j, f) in enumerate(fields)
        out, y = Symbol(:out_, j), Symbol(:y_, j)
        plate = :(@plate for i in eachindex(eta)
            $(f.before...)
            $out[i] = $(f.cell) + eta[i]
        end)
        push!(body, plate, :($y .~ Normal.($out, 1.0)))
    end
    brm(Expr(:block, body...); mod=@__MODULE__)((; data...,
        (Symbol(:y_, j) => data.y for j in eachindex(fields))...))
end
julia_density(fields, d, a) = logpdf(Normal(), a) + sum(fields) do f
    sum(logpdf(Normal(f.julia(d, a, i) + d.eta[i], 1.0), d.y[i]) for i in eachindex(d.eta))
end
function difference(fields)
    stan = build_stan(SBBRMI(model_of(fields, RECORDS); mod=@__MODULE__, total_groups=()),
        "record_data_in_cells_$(length(fields))").model
    maximum(abs(BridgeStan.log_density(stan, [a]; propto=false) - julia_density(fields, RECORDS, a))
        for a in (0.7, -0.4))
end

@stestset "a cell reads the fields of a record" begin
    # All lines in one model. Only when it differs, each one by itself.
    wrong = difference(FIELDS) < 1e-9 ? [] : [f.cell for f in FIELDS if !(difference([f]) < 1e-9)]
    @test wrong == []
end

@stestset "new data replaces the fields of a record" begin
    line, a = [only(f for f in FIELDS if f.cell == :(a * sum(named.v)))], 0.7
    fit = SBBRMI(model_of(line, RECORDS); mod=@__MODULE__, total_groups=())
    data = (; RECORDS..., named=(; RECORDS.named..., id=:q, v=[4.0, -1.0, 2.0]))
    replay = reprocess(fit, (; data..., y_1=data.y))
    stan = build_stan(replay, "record_data_in_cells_replay").model
    @test isapprox(BridgeStan.log_density(stan, [a]; propto=false), julia_density(line, data, a))
    missing_entry = (; data..., y_1=data.y, named=(; data.named..., v=[1.0, missing]))
    @test_throws "data column `named.v` contains `missing` values" reprocess(fit, missing_entry)
    without = (; data..., y_1=data.y, named=(; id=:q))
    @test_throws "the record `named` of the new data lacks `v`" reprocess(fit, without)
end

@stestset "a replay needs no record that only Julia read" begin
    for (settings, n) in (((3, [0.5, 1.0]), :(settings[1])), ((; n=3, scale=[0.5, 1.0]), :(settings[1])),
            ((; n=3, scale=[0.5, 1.0]), :(settings.n)), ((; id=:q, sizes=(; n=2)), :(settings.sizes.n + 1)))
        model = brm(quote
            a ~ Normal(0.0, 1.0)
            z[1:$n] .~ Normal.(0.0, 1.0)
            y .~ Normal.(a + sum(z) .+ eta, 1.0)
        end; mod=@__MODULE__)
        data = (; RECORDS.eta, RECORDS.y)
        fit = SBBRMI(model((; data..., settings)); mod=@__MODULE__, total_groups=())
        stan = build_stan(reprocess(fit, data), "record_data_in_cells_settings").model
        point = [0.7, 0.1, -0.2, 0.3]
        expected = sum(logpdf.(Normal(), point)) +
            sum(logpdf.(Normal.(0.7 + 0.2 .+ data.eta, 1.0), data.y))
        @test isapprox(BridgeStan.log_density(stan, point; propto=false), expected)
        rk = rk_logdensity_problem(RKBRMI(model((; data..., settings))); ad_backend=nothing)
        @test isapprox(LogDensityProblems.logdensity(rk, point), expected)
    end
end

@stestset "RKBRMI names a record that it does not read" begin
    for (line, name) in ((1, "vectors"), (2, "num"))
        err = try
            RKBRMI(model_of(FIELDS[line:line], RECORDS))
        catch caught
            caught
        end
        @test occursin("data field `$name`, a record", sprint(showerror, err))
    end
end

@stestset "RKBRMI reads a tuple" begin
    tuples = [f for f in FIELDS if occursin(r"pair|limits", string(f.cell))]
    @test length(tuples) == 3
    # RKBRMI also takes one that holds a text, which Stan cannot hold.
    push!(tuples, field(:(a * sum(text_pair[2])), (d, a, i) -> a * sum(d.text_pair[2])))
    rk = rk_logdensity_problem(RKBRMI(model_of(tuples, RECORDS)); ad_backend=nothing)
    for a in (0.7, -0.4)
        @test isapprox(LogDensityProblems.logdensity(rk, [a]), julia_density(tuples, RECORDS, a))
    end
end

@stestset "a record with a missing value is refused" begin
    for (num, name) in (((; z=missing, v=[1.0, 2.0]), "num"), ((; z=2.0, v=[1.0, missing]), "num.v"))
        err = try
            SBBRMI(model_of(FIELDS[2:2], (; RECORDS..., num)); mod=@__MODULE__, total_groups=())
        catch caught
            caught
        end
        @test occursin("data column `$name` contains `missing` values", sprint(showerror, err))
    end
end
