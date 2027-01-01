# test/last_index_of_columns.jl — `end` and `begin` in an index of a model column.
#
# `x[end]` and `M[end, 1]` at model level and in a component's body have Julia's value on
# both backends. In a `@plate` cell itself they did before (`index_and_count_reads.jl`).
#
# Run: julia --startup-file=no --project=test test/last_index_of_columns.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "model_line_support.jl"))

@brm function last_of(v, a)
    out = a * v[end]
    return out
end
@brm function inner_of(v, a)
    out = a * (v[end - 1] + v[begin])
    return out
end
@brm function tail_of(v, a)
    out = a * sum(v[2:end])
    return out
end
@brm function corner_of(M, a)
    out = a * (M[end, 1] + 2 * M[2, end] + 3 * M[begin, 2])
    return out
end

const COLUMNS = (; eta=[1.0, 2.0, 0.5], y=[0.3, -0.1, 0.2], x=[1.0, 3.0, 2.0],
    M=[1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0], t=[[1.0, 3.0], [4.0, 1.0, 0.5], [2.0, 2.5]], k=[2, 1, 3], j=2)
const CELLS = Ref(0)
function cell(call, julia)
    name = Symbol(:cell_, CELLS[] += 1)
    plate = :(@plate for i in eachindex(eta)
        w ~ $call
        $name[i] = w
    end)
    line(name, julia, plate)
end
const OUTPUT = :(@plate for i in eachindex(x)
    pred[i] = a * x[i]
end)
corner(M) = M[end, 1] + 2 * M[2, end] + 3 * M[begin, 2]
const COLUMN_LINES = [
    line(:(a * x[end]), (d, a) -> a * d.x[end]),
    line(:(a * (x[end - 1] + x[begin])), (d, a) -> a * (d.x[end-1] + d.x[begin])),
    line(:(a * sum(x[2:end])), (d, a) -> a * sum(d.x[2:end])),
    line(:chosen, (d, a) -> a * d.x[d.k[end]], :(chosen = a * x[k[end]])),
    line(:(a * sum(M[2:end, end])), (d, a) -> a * sum(d.M[2:end, end])),
    line(:(a * sum(M[2, 1:2]) + b_2), (d, a) -> a * sum(d.M[2, 1:2]) + d.x[2], :(b_2 = x[2])),
    line(:(a * sum(M[2:3, j])), (d, a) -> a * sum(d.M[2:3, d.j])),
    line(:(a * sum(M[k[2]:3, 1])), (d, a) -> a * sum(d.M[d.k[2]:3, 1])),
    line(:(a * x[k[3]]), (d, a) -> a * d.x[d.k[3]]),
    line(:(a .* x[length(x) - 1]), (d, a) -> a * d.x[end-1]),
    line(:(a * sum(x .* (x .> 1.5))), (d, a) -> a * sum(d.x[d.x .> 1.5])),
    line(:(a * sum(x[[1, end]])), (d, a) -> a * (d.x[1] + d.x[end])),
    line(:before, (d, a) -> a * d.x[end-1], :(before = a * x[length(x) - 1])),
    line(:(a * (M[end, 1] + M[2, end])), (d, a) -> a * (d.M[end, 1] + d.M[2, end])),
    line(:(a * z[end]), (d, a) -> a * (a * d.x[end]), :(z = a .* x)),
    line(:(pred[end] + pred[end - 1]), (d, a) -> a * (d.x[end] + d.x[end-1]), OUTPUT),
    line(:one, (d, a) -> a * d.x[end], :(one ~ last_of(x, a))),
    line(:two, (d, a) -> a * (d.x[end-1] + d.x[begin]), :(two ~ inner_of(x, a))),
    line(:three, (d, a) -> a * sum(d.x[2:end]), :(three ~ tail_of(x, a))),
    line(:four, (d, a) -> a * corner(d.M), :(four ~ corner_of(M, a))),
    cell(:(last_of(x, a)), (d, a) -> a * d.x[end]),
    cell(:(inner_of(x, a)), (d, a) -> a * (d.x[end-1] + d.x[begin])),
    cell(:(corner_of(M, a)), (d, a) -> a * corner(d.M)),
    cell(:(last_of(t[i], a)), (d, a) -> a .* last.(d.t)),
    cell(:(tail_of(t[i], a)), (d, a) -> [a * sum(t[2:end]) for t in d.t]),
]

@stestset "SBBRMI has Julia's value at the end of a column" begin
    # RKBRMI refuses the sum of selected entries inside a longer formula.
    selected = line(:(a * sum(x[x .> 1.5])), (d, a) -> a * sum(d.x[d.x .> 1.5]))
    @test wrong_lines(stan_density, [COLUMN_LINES; selected], COLUMNS, "last_index_of_columns") == []
end

@stestset "RKBRMI has Julia's value at the end of a column" begin
    @test wrong_lines(rk_density, COLUMN_LINES, COLUMNS, "last_index_of_columns") == []
end

@stestset "the end follows new data" begin
    longer = (; COLUMNS..., x=[1.0, 3.0, 2.0, -5.0], eta=[1.0, 2.0, 0.5, 0.0], y=[0.3, -0.1, 0.2, 0.4])
    lines = filter(l -> l.value in (:(a * x[end]), :(a * sum(x[2:end])), :before, :one), COLUMN_LINES)
    data = (; longer..., (Symbol(:y_, j) => longer.y for j in eachindex(lines))...)
    stan = build_stan(reprocess(SBBRMI(model_of(lines, COLUMNS); mod=@__MODULE__, total_groups=()), data),
        "last_index_of_columns_replay").model
    rk = rk_logdensity_problem(reprocess(RKBRMI(model_of(lines, COLUMNS)), data); ad_backend=nothing)
    want = julia_density(lines, longer, 0.7)
    @test isapprox(BridgeStan.log_density(stan, [0.7]; propto=false), want)
    @test isapprox(LogDensityProblems.logdensity(rk, [0.7]), want)
end

# Through 0.3.213 the program of a fit held the length in an index, and a call of `:` for a
# matrix's range.
@stestset "a fit saved with a computed position replays" begin
    lines = [line(:before, (d, a) -> a * d.x[end-1], :(before = a * x[length(x) - 1]))]
    earlier = task_local_storage(BayesianRegressionModels._RK_COMPUTED_POSITIONS, true) do
        brm_fitted_state(RKBRMI(model_of(lines, COLUMNS)))
    end
    @test any(contains("length(x)"), earlier.program)
    replay = RKBRMI(model_of(lines, COLUMNS), earlier)
    problem = rk_logdensity_problem(replay; ad_backend=nothing)
    @test isapprox(LogDensityProblems.logdensity(problem, [0.7]), julia_density(lines, COLUMNS, 0.7))
end
