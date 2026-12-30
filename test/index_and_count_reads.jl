# test/index_and_count_reads.jl — one index on a matrix, and Julia functions of a
# `@plate` output, mean in Stan what they mean in Julia (decision `0qvzfus`).
#
# `D[2]` of a matrix is its second entry by column in Julia and its second row in
# Stan (StanBlocks 0.2.135). After `@plate for i in …; pred[i] = v; end`, `pred`
# holds one value per cell, so `length(pred)` counts cells and `mean(pred)`
# averages them, where Stan stores the numbers of all cells as one matrix or one
# ragged value. A model has the density of the Julia line or is refused.
#
# The lines of a set are one model with a response for each. When it differs from
# Julia, the set names the lines that do.
#
# Run: julia --startup-file=no --project=test test/index_and_count_reads.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra, Statistics

const POINTS = ([0.0], [0.7], [-0.4])
gauss(loc, y) = sum(logpdf.(Normal.(loc, 1.0), y))
# A line: the location of a response, its value in Julia for the data and `a`, and
# the statements it needs first.
line(location, julia, before...) = (; location, julia, before)
# One that reads the output `name` of a plate with this cell.
cell_line(name, cell, over, julia) = line(name, julia, plate(name, cell, over))
plate(name, cell, over) = :(@plate for i in eachindex($over)
    $name[i] = $cell
end)
response(value) = 0.1 .* (1:(value isa Number ? 2 : length(value)))
function model_of(lines, setup, d)
    names = [Symbol(:y_, j) for j in eachindex(lines)]
    body = Any[:(a ~ Normal(0.0, 1.0)), setup...]
    for (y, l) in zip(names, lines)
        append!(body, l.before)
        push!(body, :($y .~ Normal.($(l.location), 1.0)))
    end
    brm(Expr(:block, body...); mod=@__MODULE__)((; d...,
        (y => response(l.julia(d, 1.0)) for (y, l) in zip(names, lines))...))
end
oracle(lines, d) = u -> logpdf(Normal(), only(u)) +
    sum(l -> (loc = l.julia(d, only(u)); gauss(loc, response(loc))), lines)

stan_backend(model) = SBBRMI(model; mod=@__MODULE__, total_groups=())
const BACKENDS = (
    RKBRMI=model -> let p = rk_logdensity_problem(RKBRMI(model); ad_backend=nothing)
        u -> LogDensityProblems.logdensity(p, u)
    end,
    SBBRMI=model -> let stan = build_stan(stan_backend(model), "index_and_count_reads")
        u -> BridgeStan.log_density(stan.model, u; propto=false)
    end)
# `true`, or what is wrong.
function agreement(backend, lines, setup, d)
    try
        density, julia = backend(model_of(lines, setup, d)), oracle(lines, d)
        all(u -> isapprox(density(u), julia(u); rtol=1e-10), POINTS) ||
            "DIFFERENT: $(density(POINTS[2])), Julia $(julia(POINTS[2]))"
    catch err
        "refused: " * first(sprint(showerror, err), 300)
    end
end
function differences(backend, lines, setup, d)
    agreement(backend, lines, setup, d) === true && return String[]
    found = String[]
    for l in lines
        result = agreement(backend, [l], setup, d)
        result === true || push!(found, "$(l.location): $result")
    end
    isempty(found) ? ["only together: $(agreement(backend, lines, setup, d))"] : found
end

@brm function second_of(v, a)
    out = a .* v[2]
    return out
end
@brm function entries_in_cells(v, a, x)
    @plate for i in eachindex(x)
        out[i] = a * v[i] + x[i]
    end
    return out
end
@brm function count_in(v, a)
    out = length(v) .* a
    return out
end
@brm function mean_in(v)
    out = 1.0 .* mean(v)
    return out
end

const MATRIX = (; x=[10.0, 20.0, 0.5], D=[1.0 2.0; 3.0 4.0; 5.0 6.0], K=[1 2; 3 4; 5 6],
    k=2, idx=[3, 1, 5])
const MATRIX_LINES = [
    line(:(a .* D[2]), (d, a) -> a * d.D[2]),
    line(:(a .* D[5]), (d, a) -> a * d.D[5]),
    line(:(a .* D[k]), (d, a) -> a * d.D[d.k]),
    line(:(a .* K[5]), (d, a) -> a * d.K[5]),
    line(:(a .* D[idx]), (d, a) -> a .* d.D[d.idx]),
    line(:(a .* K[idx]), (d, a) -> a .* d.K[d.idx]),
    line(:(a .* D[:]), (d, a) -> a .* d.D[:]),
    line(:(a .* D[2:5]), (d, a) -> a .* d.D[2:5]),
    line(:(a .* D[2, 1]), (d, a) -> a * d.D[2, 1]),
    line(:(a .* D[2, :]), (d, a) -> a .* d.D[2, :]),
    line(:(B[5]), (d, a) -> a * d.D[5], :(B = a .* D)),
    line(:(second), (d, a) -> a * d.D[2], :(second ~ second_of(D, a))),
    line(:(cells), (d, a) -> a .* d.D[1:3] .+ d.x, :(cells ~ entries_in_cells(D, a, x))),
    cell_line(:own, :(a * D[i]), :x, (d, a) -> a .* d.D[1:3]),
    cell_line(:whole, :(a * D[5] + x[i]), :x, (d, a) -> a * d.D[5] .+ d.x),
    cell_line(:integer, :(a * K[i]), :x, (d, a) -> a .* d.K[1:3]),
    cell_line(:final, :(a * D[end] + x[i]), :x, (d, a) -> a * d.D[end] .+ d.x),
]
@stestset "one index on a matrix counts entries by column" begin
    for (name, backend) in pairs(BACKENDS)
        @testset "$name" begin
            @test differences(backend, MATRIX_LINES, (), MATRIX) == String[]
        end
    end
end

@stestset "one index on a matrix in a prior" begin
    model = brm(quote
        a ~ Normal(D[2], 1.0)
        b ~ Normal(D[k] + D[5], 1.0)
        c ~ truncated(Normal(0.0, 1.0), nothing, D[5])
        y .~ Normal.(a + b + c, 1.0)
    end; mod=@__MODULE__)((; MATRIX..., y=[0.1, 0.2]))
    a, b, c = 0.3, -0.2, MATRIX.D[5] - exp(0.4)
    expected = logpdf(Normal(MATRIX.D[2], 1), a) + logpdf(Normal(MATRIX.D[2] + MATRIX.D[5], 1), b) +
        logpdf(truncated(Normal(), nothing, MATRIX.D[5]), c) + gauss(a + b + c, [0.1, 0.2])
    values = (; a=0.3, b=-0.2, c=0.4)
    stan = build_stan(stan_backend(model), "index_and_count_priors")
    u = [values[Symbol(name)] for name in BridgeStan.param_unc_names(stan.model)]
    @test BridgeStan.log_density(stan.model, u; propto=false, jacobian=false) ≈ expected
end

# The cells of an output in each shape, with the numbers in them for a given `a`.
const PLATE = (; eta=[1.0, 2.0, 0.5], t=[[1.0, 3.0, 2.0], [2.0, 5.0], [4.0, 1.0]],
    M=[[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], [2.0 0.5; 1.0 3.0]], idx=[3, 1], j=2)
const SHAPES = (
    numbers=(:(2.0 * a + eta[i]), (d, a) -> [2.0a + e for e in d.eta]),
    equal_width=(:([a * eta[i], 2.0 * a + eta[i]]), (d, a) -> [[a * e, 2.0a + e] for e in d.eta]),
    varying_width=(:((a * eta[i]) .* t[i]), (d, a) -> [(a * d.eta[i]) .* d.t[i] for i in 1:3]),
    matrices=(:((a * eta[i]) .* M[i]), (d, a) -> [(a * d.eta[i]) .* d.M[i] for i in 1:3]))
plate(cell) = (plate(:pred, cell, :eta),)
of_cells(cells, f) = (d, a) -> f(cells(d, a), d, a)
reads(cells) = [
    line(:(length(pred) .* a), of_cells(cells, (p, _, a) -> length(p) * a)),
    line(:(length(pred[idx]) .* a), of_cells(cells, (p, d, a) -> length(p[d.idx]) * a)),
    line(:(length(pred[2]) .* a), of_cells(cells, (p, _, a) -> length(p[2]) * a)),
    line(:(length(pred[j]) .* a), of_cells(cells, (p, d, a) -> length(p[d.j]) * a)),
    line(:(mean(pred[2])), of_cells(cells, (p, _, _a) -> mean(p[2]))),
    line(:(mean(pred[j])), of_cells(cells, (p, d, _) -> mean(p[d.j]))),
    line(:(counted), of_cells(cells, (p, _, a) -> length(p) * a), :(counted ~ count_in(pred, a))),
    cell_line(:shares, :(length(pred) * a + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [length(p) * a + e for e in d.eta])),
]
# These add the cells, which have to agree in size.
averages(cells) = [
    line(:(mean(pred)), of_cells(cells, (p, _, _a) -> mean(p))),
    line(:(mean(pred[idx])), of_cells(cells, (p, d, _) -> mean(p[d.idx]))),
    line(:(averaged), of_cells(cells, (p, _, _a) -> mean(p)), :(averaged ~ mean_in(pred))),
]
for shape in (:numbers, :equal_width, :varying_width)
    cell, cells = SHAPES[shape]
    lines = shape === :varying_width ? reads(cells) : [reads(cells); averages(cells)]
    @stestset "length and mean read cells: $shape" begin
        for (name, backend) in pairs(BACKENDS)
            @testset "$name" begin
                @test differences(backend, lines, plate(cell), PLATE) == String[]
            end
        end
    end
end

# What a backend has no code for it refuses. It never gives another number.
others(cells) = [
    line(:(maximum(pred)), of_cells(cells, (p, _, _a) -> maximum(p))),
    line(:(minimum(pred)), of_cells(cells, (p, _, _a) -> minimum(p))),
    line(:(maximum(pred[idx])), of_cells(cells, (p, d, _) -> maximum(p[d.idx]))),
    line(:(prod(pred)), of_cells(cells, (p, _, _a) -> prod(p))),
    line(:(std(pred)), of_cells(cells, (p, _, _a) -> std(p))),
    line(:(var(pred)), of_cells(cells, (p, _, _a) -> var(p))),
    line(:(first(pred)), of_cells(cells, (p, _, _a) -> first(p))),
    line(:(last(pred)), of_cells(cells, (p, _, _a) -> last(p))),
    line(:(pred[end]), of_cells(cells, (p, _, _a) -> p[end])),
    line(:(vec(pred)[2]), of_cells(cells, (p, _, _a) -> vec(p)[2])),
    line(:(reverse(pred)[1]), of_cells(cells, (p, _, _a) -> reverse(p)[1])),
    line(:(cumsum(pred)[2]), of_cells(cells, (p, _, _a) -> cumsum(p)[2])),
    line(:(size(pred, 1) .* a), of_cells(cells, (p, _, a) -> size(p, 1) * a)),
    line(:(lastindex(pred) .* a), of_cells(cells, (p, _, a) -> lastindex(p) * a)),
    line(:(dot(pred, pred)), of_cells(cells, (p, _, _a) -> dot(p, p))),
    line(:(norm(pred)), of_cells(cells, (p, _, _a) -> norm(p))),
    line(:(sum(abs2, pred[2])), of_cells(cells, (p, _, _a) -> sum(abs2, p[2]))),
]
for shape in (:numbers, :equal_width, :varying_width, :matrices)
    cell, cells = SHAPES[shape]
    @stestset "another function is Julia's or refused: $shape" begin
        lines = shape === :matrices ? [others(cells)[4:7]; reads(cells)] : others(cells)
        for (name, backend) in pairs(BACKENDS), l in lines
            # Where Julia gives no location, any density is wrong: the stand-in is
            # never reached, so the line has to be refused.
            value = try l.julia(PLATE, 1.0) catch; nothing end
            value isa Number || value isa AbstractVector{<:Number} ||
                (l = (; l..., julia=(_, _) -> [1e3, 1e3]))
            result = agreement(backend, [l], plate(cell), PLATE)
            println(rpad("OTHER $name $shape $(l.location)", 60), result === true ? "same" : replace(result, '\n' => ' '))
            @test result === true || startswith(result, "refused: ")
        end
    end
end

@stestset "the refusal names what to write" begin
    cell, cells = SHAPES.equal_width
    message = try
        stan_backend(model_of([line(:(maximum(pred)), of_cells(cells, (p, _, _a) -> maximum(p)))],
            plate(cell), PLATE)); ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("maximum(reduce(vcat, pred))", message)
    @test occursin("maximum(pred[i])", message)
end
