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
@brm function count_in_cells(v, a, x)
    @plate for i in eachindex(x)
        out[i] = length(v) * a + x[i]
    end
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
    line(:(a .* K[:]), (d, a) -> a .* d.K[:]),
    cell_line(:whole, :(a * D[5] + x[i]), :x, (d, a) -> a * d.D[5] .+ d.x),
    cell_line(:final, :(a * D[end] + x[i]), :x, (d, a) -> a * d.D[end] .+ d.x),
]
# A matrix that the model computes, a cell's own matrix, and vectors, which keep
# their meaning. `B` is `a .* D`.
const COMPUTED_LINES = [
    cell_line(:second, :(B[2] + x[i]), :x, (d, a) -> a * d.D[2] .+ d.x),
    cell_line(:named, :(B[k] + x[i]), :x, (d, a) -> a * d.D[d.k] .+ d.x),
    cell_line(:final, :(B[end] + x[i]), :x, (d, a) -> a * d.D[end] .+ d.x),
    cell_line(:before, :(B[end - 1] + x[i]), :x, (d, a) -> a * d.D[end-1] .+ d.x),
    cell_line(:between, :(sum(B[2:3]) + x[i]), :x, (d, a) -> a * sum(d.D[2:3]) .+ d.x),
    cell_line(:both, :(B[2, 1] + x[i]), :x, (d, a) -> a * d.D[2, 1] .+ d.x),
    cell_line(:inline, :((a .* D)[2] + x[i]), :x, (d, a) -> a * d.D[2] .+ d.x),
    cell_line(:sliced, :(a * M[i][3]), :x, (d, a) -> [a * m[3] for m in d.M]),
    cell_line(:vectors, :(v[i] + v[2] + v[end]), :x, (d, a) -> a .* (d.x .+ d.x[2] .+ d.x[end])),
    cell_line(:ragged, :(a * t[i][end] + t[2][1]), :x, (d, a) -> [a * t[end] + d.t[2][1] for t in d.t]),
]
const COMPUTED = (; MATRIX..., M=[[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], [2.0 0.5; 1.0 3.0]],
    t=[[1.0, 3.0, 2.0], [2.0, 5.0], [4.0, 1.0]])
@stestset "one index on a matrix counts entries by column" begin
    for (name, backend) in pairs(BACKENDS)
        @testset "$name" begin
            @test differences(backend, MATRIX_LINES, (), MATRIX) == String[]
            @test differences(backend, COMPUTED_LINES, (:(B = a .* D), :(v = a .* x)), COMPUTED) == String[]
        end
    end
end

# The plate's own index on a matrix names no axis. Neither backend reads a cell's
# input by column, and neither may give the cell a row.
@stestset "a matrix with only the plate's index is refused" begin
    for (key, before) in (:D => (), :K => (), :B => (:(B = a .* D),)), cell in (:(a * $key[i]), :(sum($key[i])))
        model = () -> model_of([cell_line(:own, cell, :x, (d, a) -> a .* d.x)], before, MATRIX)
        for (name, backend) in pairs(BACKENDS)
            message = try backend(model()); "" catch err; sprint(showerror, err) end
            @test occursin("`$key[i, 1]` for a number or `$key[i, :]` for a row", message)
        end
    end
end

# Also where every plate only observes, so the model has no output.
observing(law) = :(@plate for i in eachindex(y)
    y[i] ~ $law
end)
@stestset "a matrix with only the index of an observing plate is refused" begin
    for (key, before) in (:D => (), :B => (:(B = a .* D),)), law in (:(Normal(sum($key[i]), 1.0)), :(Normal(a * $key[i], 1.0)))
        model = () -> brm(Expr(:block, :(a ~ Normal(0.0, 1.0)), before..., observing(law));
            mod=@__MODULE__)((; MATRIX..., y=[0.1, 0.2, 0.3]))
        for backend in BACKENDS
            message = try backend(model()); "" catch err; sprint(showerror, err) end
            @test occursin("`$key[i, 1]` for a number or `$key[i, :]` for a row", message)
        end
    end
end

# Also in a component's own plate, for a matrix that the model passes.
@brm function rows_of(M, x, b)
    @plate for i in eachindex(x)
        out[i] = b * sum(M[i]) + x[i]
    end
    return out
end
@stestset "a component's matrix with only its plate's index is refused" begin
    for (key, before) in (:D => (), :B => (:(B = a .* D),)), backend in BACKENDS
        message = try
            backend(model_of([line(:r, (d, a) -> d.x)], (before..., :(r ~ rows_of($key, x, a))), MATRIX)); ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("`M[i, 1]` for a number or `M[i, :]` for a row", message)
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
    varying_width=(:((a * eta[i]) .* t[i]), (d, a) -> [(a * d.eta[i]) .* d.t[i] for i in eachindex(d.eta)]),
    matrices=(:((a * eta[i]) .* M[i]), (d, a) -> [(a * d.eta[i]) .* d.M[i] for i in eachindex(d.eta)]))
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
    line(:(in_cells), of_cells(cells, (p, d, a) -> [length(p) * a + e for e in d.eta]),
        :(in_cells ~ count_in_cells(pred, a, eta))),
    # Another plate's cell reads the output by name.
    cell_line(:shares, :(length(pred) * a + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [length(p) * a + e for e in d.eta])),
    cell_line(:chosen, :(length(pred[idx]) * a + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [length(p[d.idx]) * a + e for e in d.eta])),
    cell_line(:one, :(sum(pred[j]) + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [sum(p[d.j]) + e for e in d.eta])),
    cell_line(:final, :(sum(pred[end]) + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [sum(p[end]) + e for e in d.eta])),
]
# These add the cells, which have to agree in size.
averages(cells) = [
    line(:(mean(pred)), of_cells(cells, (p, _, _a) -> mean(p))),
    line(:(mean(pred[idx])), of_cells(cells, (p, d, _) -> mean(p[d.idx]))),
    line(:(averaged), of_cells(cells, (p, _, _a) -> mean(p)), :(averaged ~ mean_in(pred))),
    cell_line(:added, :(sum(sum(pred)) + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [sum(sum(p)) + e for e in d.eta])),
    cell_line(:first_mean, :(mean(pred)[1] + eta[i]), :eta,
        of_cells(cells, (p, d, a) -> [mean(p)[1] + e for e in d.eta])),
]
# Cells of one size that hold matrices or integers are stored as a Stan array.
@stestset "length counts the cells of a Stan array" begin
    lines(cells) = [reads(cells)[1:1]; reads(cells)[8:9]]
    for (cell, cells) in ((:((a * eta[i]) .* S), (d, a) -> [(a * e) .* d.S for e in d.eta]),
            (:([i, 2]), (d, a) -> [[i, 2] for i in 1:3])), (name, backend) in pairs(BACKENDS)
        @testset "$name $cell" begin
            @test differences(backend, lines(cells), plate(cell), (; PLATE..., S=[1.0 2.0; 3.0 4.0])) == String[]
        end
    end
end
for shape in (:numbers, :equal_width, :varying_width)
    cell, cells = SHAPES[shape]
    # The last one indexes a mean, which is a number where the cells are.
    lines = shape === :varying_width ? reads(cells) :
        [reads(cells); shape === :numbers ? averages(cells)[1:end-1] : averages(cells)]
    @stestset "length and mean read cells: $shape" begin
        for (name, backend) in pairs(BACKENDS)
            @testset "$name" begin
                @test differences(backend, lines, plate(cell), PLATE) == String[]
            end
        end
    end
end

# A component that a cell calls gets what Julia passes: a cell for `pred[2]`, the cells
# for `pred` and `pred[idx]`, and a number for `length(pred)`.
@brm function scaled(v, b)
    out = b .* v
    return out
end
@brm function sum_in(v, a)
    out = a .* sum(v)
    return out
end
@brm function times_in(n, a; plus)
    out = n * a + plus
    return out
end
calling(name, call, value) = :(@plate for i in eachindex(eta)
    $value ~ $call
    $name[i] = $value
end)
called_line(name, call, julia; location=name) = line(location, julia, calling(name, call, Symbol(:w_, name)))
# The other factor reads `a`, so that every line depends on it.
called(cells) = [
    called_line(:counts, :(count_in(pred, a * eta[i])), of_cells(cells, (p, d, a) -> length(p) * a .* d.eta)),
    called_line(:some, :(count_in(pred[idx], a * eta[i])), of_cells(cells, (p, d, a) -> length(p[d.idx]) * a .* d.eta)),
    called_line(:range, :(count_in(pred[2:3], a * eta[i])), of_cells(cells, (p, d, a) -> length(p[2:3]) * a .* d.eta)),
    called_line(:number, :(times_in(length(pred), a * eta[i]; plus=length(pred[idx]))),
        of_cells(cells, (p, d, a) -> length(p) * a .* d.eta .+ length(p[d.idx]))),
    called_line(:entries, :(sum_in(reduce(vcat, pred), eta[i])), of_cells(cells, (p, d, _) -> sum(reduce(vcat, p)) .* d.eta)),
    called_line(:fixed, :(scaled(pred[2], eta[i])), of_cells(cells, (p, d, _) -> reduce(vcat, [e .* p[2] for e in d.eta]));
        location=:(reduce(vcat, fixed))),
    called_line(:chosen, :(scaled(pred[which[i]], eta[i])),
        of_cells(cells, (p, d, _) -> reduce(vcat, [d.eta[i] .* p[d.which[i]] for i in 1:3])); location=:(reduce(vcat, chosen))),
    called_line(:second, :(second_of(pred, eta[i])), of_cells(cells, (p, d, _) -> reduce(vcat, [e .* p[2] for e in d.eta]));
        location=:(reduce(vcat, second))),
]
# Stan has no length of one number.
called_cells(cells) = [
    called_line(:inner, :(count_in(pred[2], a * eta[i])), of_cells(cells, (p, d, a) -> length(p[2]) * a .* d.eta)),
    called_line(:own, :(count_in(pred[i], a * eta[i])), of_cells(cells, (p, d, a) -> length.(p) .* a .* d.eta)),
]
called_sums(cells) = [
    called_line(:total, :(sum_in(pred, eta[i])), of_cells(cells, (p, d, _) -> reduce(vcat, [e .* sum(p) for e in d.eta]));
        location=:(reduce(vcat, total))),
    called_line(:average, :(mean_in(pred[idx])), of_cells(cells, (p, d, _) -> reduce(vcat, [mean(p[d.idx]) for _ in d.eta]));
        location=:(reduce(vcat, average))),
]
for shape in (:numbers, :equal_width, :varying_width)
    cell, cells = SHAPES[shape]
    @stestset "a component called in a cell reads cells: $shape" begin
        lines = [called(cells); shape === :numbers ? [] : called_cells(cells); shape === :varying_width ? [] : called_sums(cells)]
        for (name, backend) in pairs(BACKENDS)
            @testset "$name" begin
                @test differences(backend, lines, plate(cell), (; PLATE..., which=[2, 3, 1])) == String[]
            end
        end
    end
end

# `pred` is the first of two arrays that one plate fills.
for shape in (:equal_width, :varying_width)
    cell, cells = SHAPES[shape]
    both = (:(@plate for i in eachindex(eta)
        pred[i] = $cell
        after[i] = a * eta[i]
    end),)
    sets = (reads=[reads(cells); shape === :varying_width ? [] : averages(cells)],
        calls=[called(cells); called_cells(cells); shape === :varying_width ? [] : called_sums(cells)])
    for (set, lines) in pairs(sets)
        @stestset "the first of two arrays of a plate reads by cell: $shape, $set" begin
            for (name, backend) in pairs(BACKENDS)
                @testset "$name" begin
                    @test differences(backend, lines, both, (; PLATE..., which=[2, 3, 1])) == String[]
                end
            end
        end
    end
end

# Each backend respells such reads for itself. Both keep the model they were built from,
# which a coordinate transport compares, and a replay reads the cells of its own data.
@brm function scaled_count(v, s, b)
    doubled = 2.0 * s
    out = b * doubled * length(v)
    return out
end
@stestset "both backends keep the same model, and replays count their own cells" begin
    replayed = (RKBRMI=(fit, d; kw...) -> let p = rk_logdensity_problem(reprocess(fit, d; kw...); ad_backend=nothing)
            u -> LogDensityProblems.logdensity(p, u)
        end,
        SBBRMI=(fit, d; kw...) -> let stan = build_stan(reprocess(fit, d; kw...), "index_and_count_reads")
            u -> BridgeStan.log_density(stan.model, u; propto=false)
        end)
    for shape in (:equal_width, :varying_width)
        cell, cells = SHAPES[shape]
        lines = [called_line(:counts, :(count_in(pred, a * eta[i])), of_cells(cells, (p, d, a) -> length(p) * a .* d.eta)),
            cell_line(:own_count, :(length(pred) * a + eta[i]), :eta, of_cells(cells, (p, d, a) -> length(p) * a .+ d.eta))]
        model = model_of(lines, plate(cell), PLATE)
        rk, sb = RKBRMI(model), stan_backend(model)
        @test parent(rk) === parent(sb)
        @test brm_source(rk) === brm_source(sb) === model
        more = map(v -> v isa AbstractVector && length(v) == 3 ? [v; v[1:1]] : v, PLATE)
        observed = (; more..., (Symbol(:y_, j) => response(l.julia(more, 1.0)) for (j, l) in enumerate(lines))...)
        for (name, fit) in pairs((RKBRMI=rk, SBBRMI=sb))
            density = replayed[name](fit, observed)
            @test all(u -> isapprox(density(u), oracle(lines, more)(u); rtol=1e-10), POINTS)
        end
        # A called component that computes a number of its own from scalar data.
        own = called_line(:own, :(scaled_count(pred, j, a * eta[i])),
            of_cells(cells, (p, d, a) -> 2.0 * d.j * length(p) * a .* d.eta))
        wider = (; more..., j=3)
        refit = (; wider..., y_1=response(own.julia(wider, 1.0)))
        for name in keys(BACKENDS)
            fit = (RKBRMI=RKBRMI, SBBRMI=stan_backend)[name](model_of([own], plate(cell), PLATE))
            density = replayed[name](fit, refit; freeze_constants=false)
            @test all(u -> isapprox(density(u), oracle([own], wider)(u); rtol=1e-10), POINTS)
        end
    end
end

# `M[i]` in the own plate of a component that a cell calls: RKBRMI runs it in Julia.
@brm function sum_of_rows(M, x, b)
    r ~ rows_of(M, x, b)
    out = sum(r)
    return out
end
@stestset "a matrix with only the index of a plate in a called component" begin
    data = (; MATRIX..., eta=[1.0, 2.0, 0.5])
    for (key, before, value) in ((:D, (), (d, _) -> d.D), (:B, (:(B = a .* D),), (d, a) -> a .* d.D))
        lines = [called_line(:nested, :(sum_of_rows($key, x, a * eta[i])),
            (d, a) -> [sum(a * e .* value(d, a)[1:3] .+ d.x) for e in d.eta])]
        for backend in BACKENDS
            result = agreement(backend, lines, before, data)
            @test result === true || startswith(result, "refused: ")
        end
    end
end

# A default of a called component is what the call gives another input.
@brm function counts_twice(v, a; w=v)
    out = a * length(v) + length(w)
    return out
end
@brm function counts_scaled(v, a; w=2.0 .* v, u=w)
    out = a * length(w) + length(u)
    return out
end
@stestset "a default of a component called in a cell reads cells" begin
    for shape in (:numbers, :equal_width, :varying_width)
        cell, cells = SHAPES[shape]
        lines = [called_line(:both, :(counts_twice(pred, a * eta[i])), of_cells(cells, (p, d, a) -> length(p) .* (a .* d.eta .+ 1))),
            called_line(:listed, :(counts_twice(pred[idx], a * eta[i])), of_cells(cells, (p, d, a) -> 2 .* (a .* d.eta .+ 1))),
            called_line(:computed, :(counts_scaled(pred, a * eta[i])), of_cells(cells, (p, d, a) -> length(p) .* (a .* d.eta .+ 1)))]
        for backend in BACKENDS
            @test differences(backend, lines, plate(cell), PLATE) == String[]
        end
    end
end

# A component called for each record reads the output by cell too.
@brm function member_count(entry, v, a)
    @plate for j in eachindex(entry.w)
        r[j] = a * entry.w[j]
    end
    out = sum(r) + a * length(v)
    return out
end
@stestset "a component called for each record counts the cells" begin
    d = (; PLATE..., records=[(; id=:p, w=[1.0, 3.0]), (; id=:q, w=[4.0, -1.0])])
    for shape in (:numbers, :equal_width, :varying_width)
        cell, cells = SHAPES[shape]
        member = line(:(1.0 .* members), of_cells(cells, (p, d, a) -> [a * (sum(r.w) + length(p)) for r in d.records]),
            :(for entry in records
                members[entry.id] ~ member_count(entry, pred, a)
            end))
        for backend in BACKENDS
            @test differences(backend, [member], plate(cell), d) == String[]
        end
    end
end

# RKBRMI stores the entries of a matrix cell by column, and `reduce(vcat, pred)` stacks
# the matrices.
@brm function third_of(v, a)
    out = a * v[3]
    return out
end
@stestset "matrix cells end to end are the stacked matrices" begin
    cell, cells = SHAPES.matrices
    twice(f) = of_cells(cells, (p, _, a) -> f(reduce(vcat, 2 .* p), a) .* [1.0, 1.0])
    lines = [
        line(:(reduce(vcat, pred)[3] .* [1.0, 1.0]), of_cells(cells, (p, _, _a) -> reduce(vcat, p)[3] .* [1.0, 1.0])),
        line(:(reduce(vcat, 2 .* pred)[3] .* [1.0, 1.0]), twice((v, _) -> v[3])),
        line(:(stacked[3] .* [1.0, 1.0]), twice((v, _) -> v[3]), :(double = 2 .* pred), :(stacked = reduce(vcat, double))),
        line(:(third .* [1.0, 1.0]), twice((v, a) -> a * v[3]), :(third ~ third_of(reduce(vcat, 2 .* pred), a))),
        called_line(:in_cell, :(third_of(reduce(vcat, pred), eta[i])), of_cells(cells, (p, d, _) -> reduce(vcat, p)[3] .* d.eta)),
    ]
    @test differences(BACKENDS.RKBRMI, lines, plate(cell), PLATE) == String[]
    for l in lines
        result = agreement(BACKENDS.SBBRMI, [l], plate(cell), PLATE)
        @test result === true || startswith(result, "refused: ")
    end
end

# Names that a cell binds itself, and the entries of matrix cells in Julia's order.
half_sum(x; pred) = x + sum(sum, pred) / 2
@stestset "a cell's own names, keywords and matrix cells" begin
    cell, cells = SHAPES.equal_width
    lines = [
        cell_line(:shadowed, :(sum(pred * eta[i] for pred in eta)), :eta, (d, _) -> [sum(d.eta) * e for e in d.eta]),
        cell_line(:keyword, :(half_sum(eta[i]; pred)), :eta,
            of_cells(cells, (p, d, _) -> [half_sum(e; pred=p) for e in d.eta])),
    ]
    matrix_cell, matrices = SHAPES.matrices
    third = cell_line(:third, :(reduce(vcat, pred)[3] + eta[i]), :eta,
        of_cells(matrices, (p, d, _) -> reduce(vcat, p)[3] .+ d.eta))
    @test differences(BACKENDS.RKBRMI, lines, plate(cell), PLATE) == String[]
    @test agreement(BACKENDS.RKBRMI, [third], plate(matrix_cell), PLATE) === true
    for (l, c) in ((lines[1], cell), (lines[2], cell), (third, matrix_cell))
        result = agreement(BACKENDS.SBBRMI, [l], plate(c), PLATE)
        @test result === true || startswith(result, "refused: ")
    end
end

# A cell that gives the output another name.
const NAMED_OUTPUT = :(@plate for i in eachindex(eta)
    q = pred
    whole[i] = length(q) * a + eta[i]
end)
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
    (cell_line(name, :($call + eta[i]), :eta, of_cells(cells, (p, d, a) -> f(p, a) .+ d.eta))
        for (name, call, f) in (
            (:most, :(maximum(pred)[1]), (p, _) -> maximum(p)[1]), (:sizes, :(size(pred, 1) * a), (p, a) -> size(p, 1) * a),
            (:norms, :(norm(pred)), (p, _) -> norm(p)), (:products, :(prod(pred)[1]), (p, _) -> prod(p)[1]),
            (:spread, :(std(pred)[1]), (p, _) -> std(p)[1]), (:doubled, :((2.0 .* pred)[1][1]), (p, _) -> 2p[1][1]),
            (:totals, :(sum(2.0 .* pred)[1]), (p, _) -> sum(2.0 .* p)[1]),
            (:largest, :(maximum(maximum.(pred))), (p, _) -> maximum(maximum.(p))),
            (:through, :(sum(first(pred[j]) for j in eachindex(pred))), (p, _) -> sum(first, p))))...,
    line(:whole, of_cells(cells, (p, d, a) -> [length(p) * a + e for e in d.eta]), NAMED_OUTPUT),
]
for shape in (:numbers, :equal_width, :varying_width, :matrices)
    cell, cells = SHAPES[shape]
    @stestset "another function is Julia's or refused: $shape" begin
        lines = shape === :matrices ? [others(cells)[4:7]; others(cells)[18:end]; reads(cells)] : others(cells)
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

# A true/false data vector as an index selects its true entries (StanBlocks 0.2.168).
# Stan has no such index and reads the values as the positions 1 and 0: with every
# entry true, a model silently repeats the first item. RKBRMI refuses the index and
# asks for `findall(mask)`, which both backends read.
@brm function chosen_of(v, keep, a)
    out = a .* v[keep]
    return out
end
const MASKED = (; eta=[1.0, 2.0, 0.5], x=[10.0, 20.0, 0.5], D=[1.0 2.0; 3.0 4.0; 5.0 6.0], n=[3, 1, 2],
    t=[[1.0, 3.0, 2.0], [2.0, 5.0], [4.0, 1.0]])
const MASKS = (
    every=(; mask=[true, true, true], entries=trues(6), other=[true, true, true], drop=[false, false, false]),
    some=(; mask=[true, false, true], entries=[true, false, true, true, false, true],
        other=[true, true, true], drop=[false, true, false]))
const MASKED_PLATES = (plate(:level, :(a * eta[i] + 1.0), :eta), plate(:pred, :([a * eta[i], 2.0 * a + eta[i]]), :eta))
levels(d, a) = [a * e + 1.0 for e in d.eta]
preds(d, a) = [[a * e, 2.0a + e] for e in d.eta]
# The lines with the index written as `at`, `mask` or `findall(mask)`.
masked_lines(at) = [
    line(:(a .* x[$at]), (d, a) -> a .* d.x[d.mask]),
    line(:(a .* n[$at]), (d, a) -> a .* d.n[d.mask]),
    line(:(sum(x[$at]) .* a), (d, a) -> sum(d.x[d.mask]) * a),
    line(:(level[$at]), (d, a) -> levels(d, a)[d.mask]),
    line(:(sum(pred[$at])), (d, a) -> sum(preds(d, a)[d.mask])),
    line(:(length(pred[$at]) .* a), (d, a) -> count(d.mask) * a),
    line(:(a .* D[$at, 2]), (d, a) -> a .* d.D[d.mask, 2]),
    cell_line(:inside, :(sum(x[$at]) * a + eta[i]), :eta, (d, a) -> sum(d.x[d.mask]) * a .+ d.eta),
]
const MASK_LINES = [
    masked_lines(:mask);
    line(:(u[mask]), (d, a) -> a .* d.x[d.mask], :(u = a .* x));
    line(:(a .* t[mask][2]), (d, a) -> a .* d.t[d.mask][2]);
    line(:(chosen), (d, a) -> a .* d.x[d.mask], :(chosen ~ chosen_of(x, mask, a)));
    line(:(length(level[mask]) .* a), (d, a) -> count(d.mask) * a);
    line(:(mean(level[mask])), (d, a) -> mean(levels(d, a)[d.mask]));
    line(:(pred[mask][2]), (d, a) -> preds(d, a)[d.mask][2]);
    line(:(mean(pred[mask])), (d, a) -> mean(preds(d, a)[d.mask]));
    line(:(reduce(vcat, pred[mask])), (d, a) -> reduce(vcat, preds(d, a)[d.mask]));
    line(:(a .* D[entries]), (d, a) -> a .* d.D[d.entries]);
    line(:(D[mask, :] * [a, 1.0]), (d, a) -> d.D[d.mask, :] * [a, 1.0]);
    line(:(a .* x[both]), (d, a) -> a .* d.x[d.mask .& d.other], :(both = mask .& other));
    line(:(a .* x[kept]), (d, a) -> a .* d.x[.!d.drop], :(kept = .!drop));
    line(:(a .* x .* mask), (d, a) -> a .* d.x .* d.mask);
    cell_line(:counted, :(length(pred[mask]) * a + eta[i]), :eta, (d, a) -> count(d.mask) * a .+ d.eta);
    cell_line(:column, :(sum(D[mask, 2]) * a + eta[i]), :eta, (d, a) -> sum(d.D[d.mask, 2]) * a .+ d.eta)
]
for set in keys(MASKS)
    @stestset "a true/false index selects the true entries: $set" begin
        data = (; MASKED..., MASKS[set]...)
        @test differences(BACKENDS.SBBRMI, MASK_LINES, MASKED_PLATES, data) == String[]
        @test !any(occursin("DIFFERENT"), differences(BACKENDS.RKBRMI, MASK_LINES, MASKED_PLATES, data))
        # `findall(mask)` is read by both, on one axis of a matrix by SBBRMI.
        found = masked_lines(:(findall(mask)))
        @test differences(BACKENDS.SBBRMI, found, MASKED_PLATES, data) == String[]
        @test differences(BACKENDS.RKBRMI, found[[1:6; 8]], MASKED_PLATES, data) == String[]
        # Combined inside the index, a mask is Julia's or refused.
        for backend in BACKENDS, l in (line(:(a .* x[mask .& other]), (d, a) -> a .* d.x[d.mask .& d.other]),
                line(:(a .* x[.!drop]), (d, a) -> a .* d.x[.!d.drop]),
                line(:(a .* x[mask .== 1]), (d, a) -> a .* d.x[d.mask .== 1]), found[7],
                line(:(a .* D[mask .== 1, 2]), (d, a) -> a .* d.D[d.mask .== 1, 2]))
            result = agreement(backend, [l], (), data)
            @test result === true || startswith(result, "refused: ")
        end
    end
end

# A column or a row of a true/false matrix, and a cell's part of a ragged column, also
# under a name, as an argument of a component, and by a list of positions.
@brm function sum_chosen(v, keep, a)
    m = keep
    out = a * sum(v[m])
    return out
end
@brm function passes_mask(v, keep, a)
    w ~ sum_chosen(v, keep, a)
    out = 1.0 * w
    return out
end
@brm function first_column(keep)
    out = keep[:, 1]
    return out
end
@brm function by_column(v, keep, a)
    out = a * sum(v[keep[:, 1]])
    return out
end
named_mask(name, mask, cell) = :(@plate for i in eachindex(eta)
    m = $mask
    $name[i] = $cell
end)
returned_mask(name, call, cell) = :(@plate for i in eachindex(eta)
    r ~ $call
    $name[i] = $cell
end)
const FLAG_LINES = [
    line(:(a .* x[flags[:, 1]]), (d, a) -> a .* d.x[d.flags[:, 1]]),
    line(:(sum(pred[flags[:, 2]])), (d, a) -> sum(preds(d, a)[d.flags[:, 2]])),
    line(:(a .* D[flags[:, 1], 2]), (d, a) -> a .* d.D[d.flags[:, 1], 2]),
    cell_line(:columns, :(sum(x[flags[:, k[i]]]) * a + eta[i]), :eta,
        (d, a) -> [sum(d.x[d.flags[:, d.k[i]]]) * a + d.eta[i] for i in 1:3]),
    cell_line(:rows, :(sum(z[flags[i, :]]) * a), :eta, (d, a) -> [sum(d.z[d.flags[i, :]]) * a for i in 1:3]),
    cell_line(:kept, :(sum(t[i][keep[i]]) * a), :eta, (d, a) -> [sum(d.t[i][d.keep[i]]) * a for i in 1:3]),
    line(:passed, (d, a) -> a .* d.x[d.flags[:, 1]], :(passed ~ chosen_of(x, flags[:, 1], a))),
    line(:(total .* [1.0, 1.0]), (d, a) -> a * sum(d.x[d.flags[:, 1]]) .* [1.0, 1.0],
        :(total ~ passes_mask(x, flags[:, 1], a))),
    line(:(whole .* [1.0, 1.0]), (d, a) -> a * sum(d.x[d.flags[:, 1]]) .* [1.0, 1.0],
        :(whole ~ by_column(x, flags, a))),
    called_line(:part, :(passes_mask(t[i], keep[i], a)), (d, a) -> [a * sum(d.t[i][d.keep[i]]) for i in 1:3]),
    called_line(:side, :(sum_chosen(x, flags[:, k[i]], a)), (d, a) -> [a * sum(d.x[d.flags[:, d.k[i]]]) for i in 1:3]),
    line(:named, (d, a) -> [sum(d.t[i][d.keep[i]]) * a for i in 1:3], named_mask(:named, :(keep[i]), :(sum(t[i][m]) * a))),
    line(:of_two, (d, a) -> [sum(d.z[d.keep[i][1:2]]) * a for i in 1:3], named_mask(:of_two, :(keep[i]), :(sum(z[m[1:2]]) * a))),
    line(:(a .* z[mask[pair]]), (d, a) -> a .* d.z[d.mask[d.pair]]),
    line(:(a .* z[flags[pair, 1]]), (d, a) -> a .* d.z[d.flags[d.pair, 1]]),
    line(:(a .* x[flags[1:3, 1]]), (d, a) -> a .* d.x[d.flags[1:3, 1]]),
    cell_line(:listed, :(sum(x[picks[i]][mask[picks[i]]]) * a), :eta, (d, a) -> [sum(d.x[r][d.mask[r]]) * a for r in d.picks]),
    line(:(a .* x[chosen]), (d, a) -> a .* d.x[d.flags[:, 1]], :(chosen ~ first_column(flags))),
    line(:whole_mask, (d, a) -> [sum(d.x[d.mask]) * a for i in 1:3], named_mask(:whole_mask, :mask, :(sum(x[m]) * a))),
    called_line(:whole_side, :(sum_chosen(x, mask, a)), (d, a) -> [a * sum(d.x[d.mask]) for i in 1:3]),
    line(:returned, (d, a) -> [sum(d.x[d.flags[:, 1]]) * a for i in 1:3],
        returned_mask(:returned, :(first_column(flags)), :(sum(x[r]) * a))),
    cell_line(:numbers, :(sum(t[i] .* keep[i]) * a + mask[i] * flags[i, 2]), :eta,
        (d, a) -> [sum(d.t[i] .* d.keep[i]) * a + d.mask[i] * d.flags[i, 2] for i in 1:3]),
]
for (set, flags, keep) in ((:every, trues(3, 2), [trues(3), trues(2), trues(2)]),
        (:some, Bool[1 0; 0 1; 1 1], [Bool[1, 0, 1], Bool[0, 1], Bool[1, 1]]))
    @stestset "a true/false matrix or ragged column selects the true entries: $set" begin
        data = (; MASKED..., flags=Matrix(flags), keep=Vector{Bool}.(keep), k=[1, 2, 1], z=[3.0, -1.0],
            mask=flags[:, 2] .| (set === :every), pair=[3, 1], picks=[[1, 2], [2, 3], [1, 3]])
        for l in FLAG_LINES
            result = agreement(BACKENDS.RKBRMI, [l], MASKED_PLATES, data)
            @test result === true || startswith(result, "refused: ")
        end
        @test differences(BACKENDS.SBBRMI, FLAG_LINES, MASKED_PLATES, data) == String[]
    end
end

# RKBRMI has no code for a cell's true/false rows of a response either.
@stestset "true/false rows of an observation are refused" begin
    model = brm(quote
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(eta)
            y[rows[i]] ~ Normal(a * eta[i], 1.0)
        end
    end; mod=@__MODULE__)((; eta=[1.0, 2.0], y=[0.1, 0.9, 0.4], rows=[[true, true, true], [true, true, true]]))
    @test_throws "`findall.(rows)`" BACKENDS.SBBRMI(model)
    @test_throws Exception BACKENDS.RKBRMI(model)
end

@stestset "a true/false index of a fit takes the mask of new data" begin
    lines = masked_lines(:mask)
    observed(mask) = (d = (; MASKED..., mask); (; d..., (Symbol(:y_, j) => response(l.julia(d, 1.0))
        for (j, l) in enumerate(lines))...))
    data = (; MASKED..., mask=MASKS.every.mask)
    fitted = stan_backend(model_of(lines, MASKED_PLATES, data))
    new = (; MASKED..., mask=[false, true, true])
    stan = build_stan(reprocess(fitted, observed(new.mask)), "index_and_count_reads")
    @test all(u -> isapprox(BridgeStan.log_density(stan.model, u; propto=false), oracle(lines, new)(u); rtol=1e-10), POINTS)
    # A mask that does not fit what it indexes, also one whose extra entry selects nothing.
    for l in lines, mask in ([true, true], [true, true, true, false])
        kept = observed([true, true, length(mask) > 3])
        one = stan_backend(model_of([l], MASKED_PLATES, data))
        y = kept[Symbol(:y_, findfirst(==(l), lines))]
        @test_throws Exception BridgeStan.log_density(
            build_stan(reprocess(one, (; MASKED..., mask, y_1=y)), "index_and_count_reads").model, POINTS[2])
    end
end
