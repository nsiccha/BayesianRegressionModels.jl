# test/plate_dotted_axes.jl — a dot over a plate output whose cells hold vectors
# runs over the cells, as in Julia, inline or under a name.
#
# After `@plate for i in …; pred[i] = v; end`, `pred` holds one value per cell
# (decision `09e0gc5`) and model code means what Julia makes of it (decision
# `0qvzfus`). So `pred .* x` multiplies cell `i` by `x[i]`, `pred .+ x` has no
# method when a cell is a vector and `x` holds one number per cell, and only
# `reduce(vcat, pred)` gives the entries end to end. A model has the density of
# the Julia line, or is refused; it never reads the entries end to end unasked.
# The number of entries can equal the number of cells, so no length decides the
# axis.
#
# SBBRMI has no code for some lines Julia defines. It refuses those by name, and
# the spelling its message gives, in the cell, is tested here on both backends.
#
# Run: julia --startup-file=no --project=test test/plate_dotted_axes.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# Four cells with 2, 0, 1 and 1 entries: as many entries as cells.
const EMPTY = (; t=[[1.0, 1.5], Float64[], [0.5], [2.0]], eta=[1.0, 2.0, 3.0, 4.0],
    x=[10.0, 20.0, 30.0, 40.0], w=[1.0, 2.0])
# The same cells with the empty one first.
const EMPTY_FIRST = (; EMPTY..., t=[Float64[], [1.0, 1.5], [0.5], [2.0]])
# One entry in every cell, which is still a vector.
const SINGLE = (; EMPTY..., t=[[1.0], [1.5], [0.5], [2.0]])
const EQUAL = (; t=[[1.0, 3.0], [2.0, 5.0]], eta=[1.0, 2.0], x=[10.0, 20.0], w=[1.0, 2.0])
# A data column with a vector for each cell.
const COLUMN = (; t=[[2.0], [3.0, 5.0], Float64[]], s=[[7.0], [11.0, 13.0], Float64[]],
    eta=ones(3), x=ones(3), w=[1.0, 2.0])
# One cell that broadcasting repeats over three numbers.
const ONE_CELL = (; t=[[2.0, 3.0, 4.0]], eta=[1.0], x=[10.0, 20.0, 30.0], w=[1.0, 2.0])
const POINTS = ([0.0], [0.7], [-0.4])

const VECTOR = :((a * eta[i]) .* t[i])
const NUMBER = :(a * eta[i])
vectors(a, d) = [(a * d.eta[i]) .* d.t[i] for i in eachindex(d.eta)]
numbers(a, d) = [a * d.eta[i] for i in eachindex(d.eta)]
observed(loc) = :(y .~ Normal.($loc, 1.0))
output_plate(cells...) = :(@plate for i in eachindex(eta)
    $(cells...)
end)
second_plate(cell) = output_plate(:(r[i] = $cell))

# `loc(a)` is Julia's location; the response has one value per entry of it.
function with_response(d, loc)
    location = loc(1.0)
    (; d..., y=location isa Number ? [0.3, -0.2] : 0.1 .* eachindex(location))
end
density(loc, d) = u -> logpdf(Normal(), only(u)) + sum(logpdf.(Normal.(loc(only(u)), 1.0), d.y))
dotted_model(cell, statements, d) = brm(quote
    a ~ Normal(0.0, 1.0)
    @plate for i in eachindex(eta)
        pred[i] = $cell
    end
    $(statements...)
end; mod=@__MODULE__)(d)
stan_backend(model) = SBBRMI(model; mod=@__MODULE__, total_groups=())
const BACKENDS = (("RKBRMI", RKBRMI), ("SBBRMI", stan_backend))

rk_density(model) = let p = rk_logdensity_problem(RKBRMI(model); ad_backend=nothing)
    u -> LogDensityProblems.logdensity(p, u)
end
stan_density(model, name) = let stan = build_stan(stan_backend(model), name)
    u -> BridgeStan.log_density(stan.model, u; propto=false)
end
refusal(f) = try f(); "" catch err; sprint(showerror, err) end

@stestset "the references: what Julia makes of each line" begin
    pred, x = vectors(1.0, EMPTY), EMPTY.x
    @test reduce(vcat, pred .* x) == [10.0, 15.0, 45.0, 320.0]
    @test reduce(vcat, pred) .* x == [10.0, 30.0, 45.0, 320.0]
    @test_throws MethodError pred .+ x
    @test_throws MethodError exp.(pred)
    @test_throws MethodError Normal.(pred .* x, 1.0)
    @test_throws MethodError vectors(1.0, SINGLE) .+ x
end

@stestset "a line Julia rejects is refused, inline and under a name" begin
    for (cells, d) in (("an empty cell", EMPTY), ("the empty cell first", EMPTY_FIRST),
                ("one entry each", SINGLE)),
            location in (:(pred .+ x), :(x .+ pred), :(exp.(pred)), :(pred + x)),
            (spelling, statements) in (("inline", [observed(location)]),
                ("named", [:(loc = $location), observed(:loc)])),
            (backend, build) in BACKENDS
        @testset "$backend $location $spelling, $cells" begin
            message = refusal(() -> build(dotted_model(VECTOR, statements, with_response(d, _ -> d.x))))
            @test occursin("holds one array per `@plate` cell, and Julia does not define", message)
            @test occursin("reduce(vcat, pred)", message)
        end
    end
end

# Each line, its location in Julia and what SBBRMI does: `true` has the density,
# `false` refuses the line. RKBRMI has every density.
const LINES = (
    ("one cell over three numbers", ONE_CELL, [:(q = pred .* x), observed(:(reduce(vcat, q)))],
        (p, d) -> reduce(vcat, p .* d.x), false),
    ("a name taken", EMPTY, [:(q_cells = 2.0 * a), :(q = pred .* x),
        observed(:(reduce(vcat, q) .+ q_cells))], nothing, true),
    ("the sum of scaled cells", EQUAL, [:(q = 2.0 .* pred), observed(:(sum(q)))],
        (p, d) -> sum(2.0 .* p), true),
    ("the sum of inline scaled cells", EQUAL, [observed(:(sum(2.0 .* pred)))],
        (p, d) -> sum(2.0 .* p), true),
    ("one negated cell", EMPTY, [:(q = -pred), observed(:(q[1]))], (p, d) -> (-p)[1], true),
    ("one inline negated cell", EMPTY, [observed(:((-pred)[1]))], (p, d) -> (-p)[1], true),
    ("the total of one scaled cell", EMPTY, [:(p = 2.0 .* pred), :(q = p .* 3.0),
        observed(:(sum(q[4])))], (p, d) -> sum((2.0 .* p .* 3.0)[4]), true),
    ("explicit entries", EMPTY, [:(loc = reduce(vcat, pred) .+ x), observed(:loc)],
        (p, d) -> reduce(vcat, p) .+ d.x, true),
    ("totals in a cell", EMPTY, [second_plate(:(sum(pred[i]))), observed(:r)],
        (p, d) -> sum.(p), true),
    ("added cells", EMPTY, [observed(:(reduce(vcat, pred .+ pred)))],
        (p, d) -> reduce(vcat, p .+ p), true),
    ("an alias in a second plate", EMPTY, [:(q = pred), second_plate(:(sum(q[i]))), observed(:r)],
        (p, d) -> sum.(p), true),
    ("a scaled alias in a second plate", EMPTY, [:(p = pred), :(q = 2.0 .* p),
        second_plate(:(sum(q[i]))), observed(:r)], (p, d) -> sum.(2.0 .* p), true),
)
@stestset "a line Julia defines has its density, or SBBRMI refuses it" begin
    for (k, (name, d, statements, location, on_stan)) in enumerate(LINES)
        loc = location === nothing ?
            (a -> reduce(vcat, vectors(a, d) .* d.x) .+ 2.0 * a) : (a -> location(vectors(a, d), d))
        data = with_response(d, loc)
        model, oracle = dotted_model(VECTOR, statements, data), density(loc, data)
        @testset "$name" begin
            value = rk_density(model)
            @test all(u -> isapprox(value(u), oracle(u); atol=1e-10, rtol=1e-12), POINTS)
            if on_stan
                value = stan_density(model, "plate_dotted_$k")
                @test all(u -> isapprox(value(u), oracle(u); atol=1e-10, rtol=1e-12), POINTS)
            else
                @test occursin("in a cell with an index", refusal(() -> stan_backend(model)))
            end
        end
    end
end

# Another output with a number in each cell has as many cells as `pred`, and one
# number where `pred` has a vector. The number of entries equals the number of
# cells here, so arithmetic on the entries end to end would run too. SBBRMI's
# density of such lines is measured below, with `level`.
@stestset "a product with another output's numbers" begin
    level = second_plate(:(2.0 * a + eta[i]))
    levels(a, d) = [2.0 * a + e for e in d.eta]
    for (shape, d) in (("an empty cell", EMPTY), ("the empty cell first", EMPTY_FIRST),
                ("one entry each", SINGLE)),
            (statements, location) in (
                ([:(q = pred .* r), observed(:(reduce(vcat, q)))], (p, l) -> reduce(vcat, p .* l)),
                ([:(q = reduce(vcat, r .* pred)), observed(:q)], (p, l) -> reduce(vcat, l .* p)),
                ([:(h = 2.0 .* r), :(q = pred ./ h), observed(:(q[4]))], (p, l) -> (p ./ (2.0 .* l))[4]),
                ([observed(:(reduce(vcat, pred ./ r)))], (p, l) -> reduce(vcat, p ./ l)))
        loc(a) = location(vectors(a, d), levels(a, d))
        data = with_response(d, loc)
        model = dotted_model(VECTOR, [level, statements...], data)
        @testset "$(last(statements)), $shape" begin
            value = rk_density(model)
            @test all(u -> isapprox(value(u), density(loc, data)(u); atol=1e-10, rtol=1e-12), POINTS)
        end
    end
end

# A number for each cell, and a sum or a length of each cell. One model holds every
# line, inline and under a name, each with a response of its own.
const BY_CELL = (
    (:(reduce(vcat, pred .* x)), (p, d, a) -> reduce(vcat, p .* d.x)),
    (:(reduce(vcat, x .* pred)), (p, d, a) -> reduce(vcat, d.x .* p)),
    (:(reduce(vcat, pred ./ x)), (p, d, a) -> reduce(vcat, p ./ d.x)),
    (:(reduce(vcat, pred .* k)), (p, d, a) -> reduce(vcat, p .* d.k)),
    (:((pred ./ x)[3]), (p, d, a) -> (p ./ d.x)[3]),
    (:(reduce(vcat, (2.0 .* pred) .* x ./ k)), (p, d, a) -> reduce(vcat, (2.0 .* p) .* d.x ./ d.k)),
    (:(reduce(vcat, pred .* x .+ pred)), (p, d, a) -> reduce(vcat, p .* d.x .+ p)),
    (:(reduce(vcat, pred[[1, 3]] .* w)), (p, d, a) -> reduce(vcat, p[[1, 3]] .* d.w)),
    (:(reduce(vcat, pred .* level)), (p, d, a) -> reduce(vcat, p .* levels(a, d))),
    (:(reduce(vcat, level .* pred)), (p, d, a) -> reduce(vcat, levels(a, d) .* p)),
    (:((pred ./ (2.0 .* level))[3]), (p, d, a) -> (p ./ (2.0 .* levels(a, d)))[3]),
    (:(reduce(vcat, pred .* exp.(-a .* eta))), (p, d, a) -> reduce(vcat, p .* exp.(-a .* d.eta))),
    (:(sum.(pred)), (p, d, a) -> sum.(p)),
    (:(sum.(pred .* x)), (p, d, a) -> sum.(p .* d.x)),
    (:(sum.(pred) .* x), (p, d, a) -> sum.(p) .* d.x),
    (:(a .* length.(pred)), (p, d, a) -> a .* length.(p)),
    (:(reduce(vcat, cumsum.(pred))), (p, d, a) -> reduce(vcat, cumsum.(p))),
    (:((cumsum.(2.0 .* pred) .* x)[3]), (p, d, a) -> (cumsum.(2.0 .* p) .* d.x)[3]),
    (:(sum.(cumsum.(pred) .+ pred)), (p, d, a) -> sum.(cumsum.(p) .+ p)),
    # A list of integers as an index, on numbers too.
    (:(level[[1, 3]]), (p, d, a) -> levels(a, d)[[1, 3]]),
)
levels(a, d) = [2.0 * a + e for e in d.eta]
# One model with every line of `lines`, inline and under a name, on both backends.
function check_lines(lines, shape, cell, d, cells, label)
    locations = [line[2] for line in lines]
    loc(i, a) = locations[i](cells(a, d), d, a)
    y = [0.1i .* eachindex(loc(i, 1.0)) for i in eachindex(lines)]
    statements = Any[]
    for (i, (written, _)) in enumerate(lines)
        named, inline, own = Symbol(:named, i), Symbol(:inline, i), Symbol(:loc, i)
        push!(statements, :($own = $written), :($named .~ Normal.($own, 1.0)),
            :($inline .~ Normal.($written, 2.0)))
    end
    model = brm(quote
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(eta)
            level[i] = 2.0 * a + eta[i]
            pred[i] = $cell
        end
        $(statements...)
    end; mod=@__MODULE__)((; d..., (Symbol(:named, i) => y[i] for i in eachindex(lines))...,
        (Symbol(:inline, i) => y[i] for i in eachindex(lines))...))
    expected(u) = logpdf(Normal(), only(u)) + sum(eachindex(lines)) do i
        sum(logpdf.(Normal.(loc(i, only(u)), 1.0), y[i])) + sum(logpdf.(Normal.(loc(i, only(u)), 2.0), y[i]))
    end
    for (backend, value) in (("RKBRMI", rk_density(model)), ("SBBRMI", stan_density(model, label)))
        @testset "$backend, $shape" begin
            @test all(u -> isapprox(value(u), expected(u); rtol=1e-11), POINTS)
        end
    end
end
@stestset "a number for each cell, and a sum of each cell" begin
    for (shape, cell, d, cells) in (("an empty cell", VECTOR, EMPTY, vectors),
            ("the empty cell first", VECTOR, EMPTY_FIRST, vectors),
            ("one entry each", VECTOR, SINGLE, vectors),
            ("equal width", :([a * eta[i], 2.0 * a + eta[i], a]), (; EMPTY.eta, EMPTY.x),
                (a, d) -> [[a * e, 2.0 * a + e, a] for e in d.eta]))
        check_lines(BY_CELL, shape, cell, (; d..., k=[3, 1, 2, 5], w=[1.5, 2.5]), cells,
            "plate_dotted_by_cell")
    end
end

# Functions that give one number for each cell and that StanBlocks calls with its
# entries.
const BY_GROUP = (
    (:(maximum.(pred)), (p, d, a) -> maximum.(p)),
    (:(minimum.(pred) .* x), (p, d, a) -> minimum.(p) .* d.x),
    (:(mean.(pred)), (p, d, a) -> mean.(p)),
    (:(std.(2.0 .* pred) .+ level), (p, d, a) -> std.(2.0 .* p) .+ levels(a, d)),
    (:(var.(pred)), (p, d, a) -> var.(p)),
    (:(maximum.(pred[[1, 3]]) .* w), (p, d, a) -> maximum.(p[[1, 3]]) .* d.w),
    (:(maximum.(pred .* x)), (p, d, a) -> maximum.(p .* d.x)),
)
@stestset "a function that gives one number for each cell" begin
    d = (; t=[[1.0, 3.0], [2.5, 0.5, 1.0], [2.0, -1.0, 4.0], [5.0, 4.0]], EMPTY.eta, EMPTY.x, w=[1.5, 2.5])
    square = [[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], [0.5 1.0; 1.5 3.0], [1.0 1.5; 2.0 0.5]]
    scaled(a, d) = [(a * d.eta[i]) .* d.M[i] for i in eachindex(d.eta)]
    for (shape, cell, cells) in (("varying width", VECTOR, vectors),
            ("equal width", :([a * eta[i], 2.0 * a + eta[i], a]), (a, d) -> [[a * e, 2.0 * a + e, a] for e in d.eta]),
            ("matrices", :((a * eta[i]) .* M[i]), scaled))
        check_lines(BY_GROUP, shape, cell, (; d..., M=square), cells, "plate_dotted_by_group")
    end
end
# Stan gives -Inf for the maximum of no entries, where Julia has none, and 0 for the
# spread of one entry, where Julia has NaN.
@stestset "SBBRMI refuses a function whose value for a short cell is not Julia's" begin
    for (d, line, entries) in ((EMPTY, :(maximum.(pred)), "1 entry"), (EMPTY_FIRST, :(mean.(pred)), "1 entry"),
            (SINGLE, :(std.(pred)), "2 entries"), (SINGLE, :(var.(2.0 .* pred)), "2 entries")),
            statements in ([observed(line)], [:(q = $line), observed(:q)])
        message = refusal(() -> stan_backend(dotted_model(VECTOR, statements, with_response(d, _ -> d.x))))
        @test occursin("a cell has fewer than $entries", message)
    end
    message = refusal(() -> stan_backend(dotted_model(VECTOR,
        [observed(:(reduce(vcat, sort.(pred))))], with_response(EMPTY, _ -> EMPTY.x))))
    @test occursin("BRM writes no Stan code that calls `sort` with each cell", message)
end
# A data column with a vector for each row, inside a likelihood.
@stestset "a function with a dot on a data column of vectors" begin
    functions = (sum, mean, minimum, maximum, length, prod, std, var)
    line(f) = :($(Expr(:., nameof(f), Expr(:tuple, :t))) .* a)
    for (shape, t) in (("varying width", [[1.0, 3.0], [2.5, 0.5, 1.0]]), ("equal width", [[1.0, 3.0], [2.5, 0.5]]))
        ys = [Symbol(:y, i) for i in eachindex(functions)]
        model = dotted_model(VECTOR, [:($y .~ Normal.($(line(f)), 1.0)) for (y, f) in zip(ys, functions)],
            (; t, eta=[1.0, 2.0], (y => [0.1i, 0.2] for (i, y) in enumerate(ys))...))
        expected(u) = logpdf(Normal(), only(u)) + sum(enumerate(functions)) do (i, f)
            sum(logpdf.(Normal.(f.(t) .* only(u), 1.0), [0.1i, 0.2]))
        end
        for (backend, value) in (("RKBRMI", rk_density(model)), ("SBBRMI", stan_density(model, "plate_dotted_of_data")))
            @testset "$backend, $shape" begin
                @test all(u -> isapprox(value(u), expected(u); rtol=1e-11), POINTS)
            end
        end
    end
    # An entry for which Stan's function has another value than Julia's.
    for (f, t, reason) in ((std, [[1.0], [2.5, 0.5]], "fewer than 2 numbers"), (var, [[1.0], [2.5, 0.5]], "fewer than 2 numbers"),
            (maximum, [Float64[], [2.5, 0.5]], "fewer than 1 number"), (mean, [Float64[], [2.5, 0.5]], "fewer than 1 number"),
            (length, [1.0, 2.0], "an entry is one number"))
        message = refusal(() -> stan_backend(brm(quote
            a ~ Normal(0.0, 1.0)
            $(observed(line(f)))
        end; mod=@__MODULE__)((; t, y=[0.1, 0.2]))))
        @test occursin(reason, message) && occursin("on a line of its own", message)
    end
end

# The same for cells that hold matrices, which Stan stores as entries with sizes.
const BY_MATRIX = (
    (:(vec(pred[2])), (p, d, a) -> vec(p[2])),
    (:(sum(pred[2]) .* x), (p, d, a) -> sum(p[2]) .* d.x),
    (:(vec((2.0 .* pred .+ pred)[2])), (p, d, a) -> vec(3.0 .* p[2])),
    (:(vec((-pred)[1])), (p, d, a) -> vec(-p[1])),
    (:(vec((pred .* x)[2])), (p, d, a) -> vec(p[2] .* d.x[2])),
    (:(vec((level .* pred ./ x)[3])), (p, d, a) -> vec(levels(a, d)[3] .* p[3] ./ d.x[3])),
    (:(vec((pred[[3, 1]] .* w)[2])), (p, d, a) -> vec(p[1] .* d.w[2])),
    (:(sum.(pred .* x)), (p, d, a) -> sum.(p) .* d.x),
    (:(a .* length.(pred)), (p, d, a) -> a .* length.(p)),
    (:(reduce(vcat, vec.(pred))), (p, d, a) -> reduce(vcat, vec.(p))),
    (:(reduce(vcat, vec.(pred) .* x)), (p, d, a) -> reduce(vcat, vec.(p) .* d.x)),
    (:((cumsum.(vec.(pred)))[2]), (p, d, a) -> cumsum(vec(p[2]))),
)
@stestset "arithmetic and sums of matrix cells" begin
    scaled(a, d) = [(a * d.eta[i]) .* d.M[i] for i in eachindex(d.eta)]
    square = [[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], [0.5 1.0; 1.5 3.0]]
    for (shape, M) in (("one size", square),
            ("several sizes", [square[1], [5.0 1.0; 2.0 7.0; 3.0 1.5], fill(2.0, 1, 1)]))
        d = (; M, eta=[1.0, 2.0, 0.5], x=[10.0, 20.0, 0.5], w=[3.0, 4.0])
        check_lines(BY_MATRIX, shape, :((a * eta[i]) .* M[i]), d, scaled, "plate_dotted_matrix")
    end
    # Julia's matrix products of two cells, which SBBRMI has inside a cell only.
    d = (; M=square, eta=[1.0, 2.0, 0.5], y=zeros(4))
    for line in (:(pred .* pred), :(pred .^ 2))
        model = dotted_model(:((a * eta[i]) .* M[i]), [observed(:(vec($line[1])))], d)
        @test occursin("acts there on the whole array of a cell", refusal(() -> stan_backend(model)))
        loc(a) = vec(scaled(a, d)[1]^2)
        @test all(u -> isapprox(rk_density(model)(u), density(loc, d)(u); atol=1e-10, rtol=1e-12), POINTS)
    end
end

# One cell chosen by a number from the data is the cell, also for a component, and a
# selection of cells under a name is a list of cells.
@brm function whole_total(v, a)
    out = sum(v) .* a
    return out
end
@brm function numbers_out(x, a)
    out = a .* x
    return out
end
@stestset "one cell by a data index, and named selections" begin
    scaled(a, d) = [(a * d.eta[i]) .* d.M[i] for i in eachindex(d.eta)]
    square = [[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], [0.5 1.0; 1.5 3.0]]
    d = (; M=square, eta=[1.0, 2.0, 0.5], x=[10.0, 20.0, 0.5], w=[3.0, 4.0], k=2, idx=[3, 1])
    of_matrices = (
        (:(chosen), (p, d, a) -> sum(p[d.k]) * a), (:(following), (p, d, a) -> sum(p[d.k+1]) * a),
        (:(vec(pred[k])), (p, d, a) -> vec(p[d.k])))
    of_vectors = (
        (:(chosen), (p, d, a) -> sum(p[d.k]) * a), (:(sum(picked)), (p, d, a) -> sum(p[d.idx])),
        (:(reduce(vcat, picked)), (p, d, a) -> reduce(vcat, p[d.idx])),
        (:(length(picked) .* a), (p, d, a) -> length(p[d.idx]) * a),
        (:((2.0 .* picked)[1]), (p, d, a) -> 2.0 .* p[d.idx][1]),
        (:((picked .* w)[2]), (p, d, a) -> p[d.idx][2] .* d.w[2]),
        (:(maximum.(picked)), (p, d, a) -> maximum.(p[d.idx])),
        (:(whole[:]), (p, d, a) -> a .* d.x))
    first_lines = (:(chosen ~ whole_total(pred[k], a)), :(following ~ whole_total(pred[k + 1], a)),
        :(whole ~ numbers_out(x, a)), :(picked = pred[idx]))
    for (shape, cell, cells, lines, before) in (
            ("matrices", :((a * eta[i]) .* M[i]), scaled, of_matrices, first_lines[1:2]),
            ("equal width", :([a * eta[i], 2.0 * a + eta[i], a]),
                (a, d) -> [[a * e, 2.0 * a + e, a] for e in d.eta], of_vectors, first_lines))
        locs = [a -> f(cells(a, d), d, a) for (_, f) in lines]
        ys = [with_response((;), loc).y for loc in locs]
        model = dotted_model(cell, [before..., (:($(Symbol(:y, i)) .~ Normal.($(line[1]), 1.0))
            for (i, line) in enumerate(lines))...], (; d..., (Symbol(:y, i) => y for (i, y) in enumerate(ys))...))
        expected(u) = logpdf(Normal(), only(u)) +
            sum(sum(logpdf.(Normal.(loc(only(u)), 1.0), y)) for (loc, y) in zip(locs, ys))
        for (backend, value) in (("RKBRMI", rk_density(model)), ("SBBRMI", stan_density(model, "plate_dotted_chosen")))
            @testset "$backend, $shape" begin
                @test all(u -> isapprox(value(u), expected(u); rtol=1e-11), POINTS)
            end
        end
    end
end

# A cell whose function only Stan has: BRM does not know what it holds.
StanBlocks.@deffun stan_pair(a::real, e::real)::vector[2] = [a * e, 2.0 * a + e]
@stestset "SBBRMI refuses a function of each cell when it does not know the cells" begin
    for f in (:maximum, :sum, :prod, :length, :std)
        line = Expr(:., f, Expr(:tuple, :pred))
        message = refusal(() -> StanBlocks.stan_model(stan_backend(dotted_model(:(stan_pair(a, eta[i])),
            [observed(line)], (; eta=[1.0, 2.0], y=[0.1, 0.2])))))
        @test occursin("does not know what each entry", message)
    end
end

# The program checks sizes that new data can change.
@stestset "new data with cells of the wrong size is rejected, not computed" begin
    square = [[1.0 2.0; 3.0 4.0], [5.0 1.0; 2.0 7.0], fill(2.0, 1, 1)]
    good = (; M=square, S=2.0 .* square, t=[[1.0, 3.0], [2.0, 5.0, 1.0], [4.0]], x=[1.0, 2.0, 3.0],
        eta=[1.0, 2.0, 0.5], y=zeros(4), z=zeros(3), v=zeros(2))
    model = brm(quote
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(eta)
            blocks[i] = (a * eta[i]) .* M[i]
        end
        @plate for i in eachindex(eta)
            pred[i] = (a * eta[i]) .* t[i]
        end
        y .~ Normal.(vec((blocks .+ S)[1]), 1.0)
        z .~ Normal.(maximum.(pred) .+ minimum.(t), 1.0)
        v .~ Normal.(std.(pred[[1, 2]]), 1.0)
    end; mod=@__MODULE__)(good)
    backend = stan_backend(model)
    value(sb) = BridgeStan.log_density(build_stan(sb, "plate_dotted_new_data").model, [0.7]; propto=false)
    function julia(d)
        blocks = [(0.7 * d.eta[i]) .* d.M[i] for i in 1:3]
        pred = [(0.7 * d.eta[i]) .* d.t[i] for i in 1:3]
        logpdf(Normal(), 0.7) + sum(logpdf.(Normal.(vec((blocks .+ d.S)[1]), 1.0), d.y)) +
            sum(logpdf.(Normal.(maximum.(pred) .+ minimum.(d.t), 1.0), d.z)) +
            sum(logpdf.(Normal.(std.(pred[[1, 2]]), 1.0), d.v))
    end
    @test value(backend) ≈ julia(good) rtol=1e-11
    longer = (; good..., t=[[1.0, 3.0, 2.0], [2.0, 5.0], [4.0, 1.0]])
    @test value(reprocess(backend, longer)) ≈ julia(longer) rtol=1e-11
    # As many entries in all, or a cell too short for Stan's value to be Julia's.
    for change in ((; S=2.0 .* square[[3, 1, 2]]), (; S=[permutedims(ones(4)), square[2], square[3]]),
            (; t=[[1.0, 3.0], [2.0, 5.0, 1.0], Float64[]]), (; t=[[1.0], [2.0, 5.0, 1.0], [4.0]]))
        @test_throws Exception value(reprocess(backend, (; good..., change...)))
    end
end

# A data column that holds a vector for each cell.
@stestset "a data column of vectors adds to the cells" begin
    loc(a) = (vectors(a, COLUMN) .+ COLUMN.s)[2]
    data = with_response(COLUMN, loc)
    for (spelling, statements) in (("inline", [observed(:((pred .+ s)[2]))]),
            ("named", [:(q = pred .+ s), observed(:(q[2]))]))
        model = dotted_model(VECTOR, statements, data)
        value = stan_density(model, "plate_dotted_column_$spelling")
        @test all(u -> isapprox(value(u), density(loc, data)(u); atol=1e-10, rtol=1e-12), POINTS)
        _, problem = consumer_problem(model)
        foreach(u -> check_consumer_point(problem, u, density(loc, data)), POINTS)
    end
    # RKBRMI also subtracts and compares whole cells.
    for (statements, location) in (
            ([:(q = 2.0 .* pred .- s), observed(:(reduce(vcat, q)))], a -> reduce(vcat, 2.0 .* vectors(a, COLUMN) .- COLUMN.s)),
            ([:(pick = s .== pred), observed(:(1.0 .* pick .+ a))], a -> (COLUMN.s .== vectors(a, COLUMN)) .+ a),
            ([observed(:(1.0 .* (pred .< s) .+ a))], a -> (vectors(a, COLUMN) .< COLUMN.s) .+ a))
        data = with_response(COLUMN, location)
        value = rk_density(dotted_model(VECTOR, statements, data))
        @test all(u -> isapprox(value(u), density(location, data)(u); atol=1e-10, rtol=1e-12), POINTS)
    end
end

# Value and gradient on both backends.
function check_density(cell, statements, d, loc, name)
    data = with_response(d, loc)
    model, oracle = dotted_model(cell, statements, data), density(loc, data)
    _, problem = consumer_problem(model)
    stan = consumer_stan(model, name)
    for u in POINTS
        value, gradient = check_consumer_point(problem, u, oracle)
        sv, sg = BridgeStan.log_density_gradient(stan.model, u; propto=false)
        @test sv ≈ value atol=1e-10
        @test sg ≈ gradient atol=2e-8
    end
end

@stestset "numbers in the cells and in-cell arithmetic keep both backends" begin
    d = EMPTY
    check_density(NUMBER, [:(q = pred .* x), observed(:(q .+ x))], d,
        a -> numbers(a, d) .* d.x .+ d.x, "plate_dotted_numbers")
    # The spelling SBBRMI's refusals give.
    check_density(VECTOR, [second_plate(:(pred[i] .* x[i])), observed(:(reduce(vcat, r)))], d,
        a -> reduce(vcat, vectors(a, d) .* d.x), "plate_dotted_in_cell")
end

# A prior and a likelihood write a call on cells alike.
@stestset "calls on cells in a prior" begin
    lines = (
        (:(sum(sum.(pred .* x))), (p, d) -> sum(sum.(p .* d.x))),
        (:(maximum.(pred)[2]), (p, d) -> maximum.(p)[2]),
        (:(sum(mean.(2 .* pred))), (p, d) -> sum(mean.(2 .* p))),
        (:(sum(length.(pred) .* x) * a), (p, d) -> sum(length.(p) .* d.x)),
        (:(sum(pred[[1, 2]][2])), (p, d) -> sum(p[[1, 2]][2])),
        (:(length(pred[keep]) * sum(pred[2])), (p, d) -> length(p[d.keep]) * sum(p[2])),
        (:(sum(reduce(vcat, (pred ./ x)[keep]))), (p, d) -> sum(reduce(vcat, (p ./ d.x)[d.keep]))))
    names = [Symbol(:b_, j) for j in eachindex(lines)]
    priors = [:($b ~ Normal($(first(l)), 1.0)) for (b, l) in zip(names, lines)]
    for (shape, d) in (("equal", EQUAL), ("ragged", (; EQUAL..., t=[[1.0], [2.0, 5.0, -1.0]])))
        data = (; d..., x=[0.5, 2.0], keep=[false, true], y=[0.1, -0.3])
        total = foldl((l, r) -> :($l + $r), names)
        model = dotted_model(VECTOR, [priors..., :(y .~ Normal.($total, 1.0))], data)
        density = stan_density(model, "plate_dotted_priors_$shape")
        for a in (0.4, -0.7)
            b = 0.1 .* (1:length(lines))
            # `length.(pred)` does not depend on `a`, so that line multiplies by it.
            located = [last(l)(vectors(a, data), data) * (j == 4 ? a : 1) for (j, l) in enumerate(lines)]
            julia = logpdf(Normal(), a) + sum(logpdf.(Normal.(located, 1.0), b)) +
                sum(logpdf.(Normal(sum(b), 1.0), data.y))
            @test density([a; b]) ≈ julia rtol=1e-10
        end
    end
end

@stestset "RKBRMI differentiates arithmetic on cells" begin
    for (statements, location) in (
            ([:(q = pred .* x), observed(:(reduce(vcat, q)))], (p, d) -> reduce(vcat, p .* d.x)),
            ([observed(:((pred ./ x)[1]))], (p, d) -> (p ./ d.x)[1]))
        loc(a) = location(vectors(a, EMPTY), EMPTY)
        data = with_response(EMPTY, loc)
        _, problem = consumer_problem(dotted_model(VECTOR, statements, data))
        foreach(u -> check_consumer_point(problem, u, density(loc, data)), POINTS)
    end
end

# `offset` takes one number per row, so a sum over vector cells is no offset.
@stestset "an offset does not add every entry of vector cells" begin
    d = (; EQUAL..., y=[0.1, 0.2])
    for sums in ([:(mu ~ 0 + offset(sum(2.0 .* pred)))],
            [:(q = 2.0 .* pred), :(mu ~ 0 + offset(sum(q)))])
        model = dotted_model(VECTOR, [sums..., observed(:mu)], d)
        @test_throws "offset reduction must return one real scalar" rk_density(model)([0.7])
    end
end

# A component reads the value it is given: `v[1]` is the first cell.
@brm function first_cell_shifted(v)
    b ~ Normal(0, 1)
    level = v[1] .+ b
    return level
end
@brm function sum_of_cells(v)
    b ~ Normal(0.0, 1.0)
    out = sum(v) .+ b
    return out
end
@brm function passes_on(v)
    out ~ first_cell_shifted(v)
    return out
end
@brm function doubles_by_default(v, w=2.0 .* v)
    b ~ Normal(0.0, 1.0)
    out = w[1] .+ b
    return out
end
@brm function scales_by_default(v, x, w=v .* x)
    b ~ Normal(0.0, 1.0)
    out = w[1] .+ b
    return out
end
@brm function first_scaled_cell(v, w)
    b ~ Normal(0.0, 1.0)
    q = v .* w
    out = q[1] .+ b
    return out
end
@brm function adds_to_cells(v)
    b ~ Normal(0.0, 1.0)
    q = v .+ b
    out = q[1] .+ b
    return out
end
# Where the arrays of two cells compare as wholes and their entries do not agree:
# `[1, -2] < [-1, -1]` is `false`, `-2 < -1` is `true`.
const ORDERED = (; t=[[1.0, -2.0], Float64[], [3.0], [4.0]], s=[[-1.0, -1.0], Float64[], [3.0], [4.0]],
    eta=[1.0, 5.0, 3.0, 4.0], x=ones(4), y=[0.1, 0.7, 0.3, 0.4])
@stestset "a comparison of vector cells gives one number per cell" begin
    d = ORDERED
    twin = second_plate(:(a .* s[i]))
    p(a) = vectors(a, d); q(a) = [a .* s for s in d.s]
    model(statements...) = dotted_model(VECTOR, [twin, statements...], d)
    u = [0.7]
    for op in (:<, :(==), :(!=))
        call = Expr(:call, Symbol(:., op), :pred, :r); f = getfield(Base, op)
        loc(a) = 1.0 .* f.(p(a), q(a))
        @test loc(0.7) != 1.0 .* f.(reduce(vcat, p(0.7)), reduce(vcat, q(0.7)))
        for statements in ([:(pick = $call), observed(:(1.0 .* pick))], [observed(:(1.0 .* $call))])
            @test rk_density(model(statements...))(u) ≈ density(loc, d)(u) atol=1e-10
            # The Stan code BRM writes compares no stored cells.
            message = refusal(() -> stan_backend(model(statements...)))
            @test occursin("reads the whole array of a cell", message)
        end
    end
    # What a comparison gives is a vector of numbers, not a list of cells.
    picked = model(:(pick = pred .== r), :(second = pick[2]), observed(:(sum(pick) .* a .+ second)))
    @test rk_density(picked)(u) ≈
        density(a -> fill(sum(p(a) .== q(a)) * a + (p(a) .== q(a))[2], 4), d)(u) atol=1e-10
    program = brm_fitted_state(RKBRMI(picked)).program
    @test "statement: pick = pred_cells .== r_cells" in program
    # A comparison chooses one of two values for each cell, inline and under a name.
    chosen(a) = ifelse.(p(a) .< q(a), a, d.eta)
    @test chosen(0.7) != ifelse.(reduce(vcat, p(0.7)) .< reduce(vcat, q(0.7)), 0.7, d.eta)
    pick = :(pick = pred .< r)
    for (statements, loc) in (
            ([observed(:(ifelse.(pred .< r, a, eta)))], chosen),
            ([pick, observed(:(ifelse.(pick, a, eta)))], chosen),
            ([pick, :(l = ifelse.(pick, a, eta)), observed(:l)], chosen),
            ([pick, observed(:(2.0 .* ifelse.(pick, a, eta) .+ x))], a -> 2.0 .* chosen(a) .+ d.x),
            ([pick, :(l = ifelse.(pick, pred, r)), observed(:(reduce(vcat, l)))],
                a -> reduce(vcat, ifelse.(p(a) .< q(a), p(a), q(a)))))
        @testset "$(join(statements, "; "))" begin
            @test rk_density(model(statements...))(u) ≈ density(loc, d)(u) atol=1e-10
        end
    end
    # Entries compare under their own name, and numbers in the cells as before.
    entries = model(:(f = reduce(vcat, pred)), :(g = reduce(vcat, r)), observed(:(1.0 .* (f .< g))))
    @test rk_density(entries)(u) ≈
        density(a -> 1.0 .* (reduce(vcat, p(a)) .< reduce(vcat, q(a))), d)(u) atol=1e-10
    scalars = dotted_model(NUMBER, [second_plate(:(2.0 * a)), :(pick = pred .< r),
        observed(:(1.0 .* pick))], d)
    @test rk_density(scalars)(u) ≈ density(a -> 1.0 .* (numbers(a, d) .< 2.0 * a), d)(u) atol=1e-10
    @test "statement: pick = pred .< r" in brm_fitted_state(RKBRMI(scalars)).program
end

@stestset "a component takes the cells of a plate output" begin
    d = (; EMPTY..., y=[0.3, -0.2])
    model(statements; cell=VECTOR, data=d) = dotted_model(cell, [statements..., observed(:l)], data)
    oracle(loc; data=d) = u -> sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(loc(u[1]) .+ u[2], 1.0), data.y))
    u = [0.7, 0.2]
    cells(a) = vectors(a, d)
    one_entry = (; SINGLE..., y=[0.3])
    # The argument is what Julia hands a function. RKBRMI runs each call alone,
    # and SBBRMI all of them in one model, each with its response.
    calls = (
        ("direct", :(first_cell_shifted(pred)), a -> cells(a)[1]),
        ("alias", :(first_cell_shifted(q)), a -> cells(a)[1]),
        ("alias named as the input", :(first_cell_shifted(v)), a -> cells(a)[1]),
        ("scaled", :(first_cell_shifted(z)), a -> 2.0 .* cells(a)[1]),
        ("scaled inline", :(first_cell_shifted(2.0 .* pred)), a -> 2.0 .* cells(a)[1]),
        ("the entries", :(first_cell_shifted(f)), a -> reduce(vcat, cells(a))[1]),
        ("the entries inline", :(first_cell_shifted(reduce(vcat, pred))), a -> reduce(vcat, cells(a))[1]),
        ("the scaled entries inline", :(first_cell_shifted(reduce(vcat, 2.0 .* pred))),
            a -> 2.0 * reduce(vcat, cells(a))[1]),
        ("a component inside", :(passes_on(pred)), a -> cells(a)[1]),
        ("a default", :(doubles_by_default(pred)), a -> 2.0 .* cells(a)[1]))
    named = [:(q = pred), :(v = pred), :(z = 2.0 .* pred), :(f = reduce(vcat, pred))]
    for (name, call, loc) in calls
        @testset "$name" begin
            @test rk_density(model([named..., :(l ~ $call)]))(u) ≈ oracle(loc)(u) atol=1e-10
        end
    end
    together(calls, cell, data; named=()) = brm(quote
        a ~ Normal(0.0, 1.0)
        $cell
        $(named...)
        $((:($(Symbol(:l, i)) ~ $(call[2])) for (i, call) in enumerate(calls))...)
        $((:($(Symbol(:y, i)) .~ Normal.($(Symbol(:l, i)), 1.0)) for i in eachindex(calls))...)
    end; mod=@__MODULE__)((; data..., (Symbol(:y, i) => 0.1i .+ data.y for i in eachindex(calls))...))
    function all_agree(calls, cell, data; named=())
        points = [0.7; fill(0.2, length(calls))]
        expected = logpdf(Normal(), 0.7) + length(calls) * logpdf(Normal(), 0.2) +
            sum(sum(logpdf.(Normal.(loc(0.7) .+ 0.2, 1.0), 0.1i .+ data.y))
                for (i, (_, _, loc)) in enumerate(calls))
        combined = together(calls, cell, data; named)
        @test rk_density(combined)(points) ≈ expected atol=1e-10
        @test stan_density(combined, "plate_dotted_component")(points) ≈ expected atol=1e-10
    end
    all_agree(calls, output_plate(:(pred[i] = $VECTOR)), d; named)
    # Two cells of two numbers are a square matrix in Stan, whose rows are not
    # the cells. An output before the last one is found by its name alone.
    square = (; eta=[1.0, 2.0], x=[10.0, 20.0], y=[0.3, -0.2])
    pairs_(a) = [[a * e, 2.0 * a + e] for e in square.eta]
    squared = (("direct", :(first_cell_shifted(pred)), a -> pairs_(a)[1]),
        ("a sum over cells", :(sum_of_cells(pred)), a -> sum(pairs_(a))),
        ("a component inside", :(passes_on(pred)), a -> pairs_(a)[1]),
        ("an earlier output", :(first_cell_shifted(early)), a -> 3.0 .* pairs_(a)[1]))
    all_agree(squared, output_plate(
        :(early[i] = [3.0 * a * eta[i], 3.0 * (2.0 * a + eta[i])]),
        :(pred[i] = [a * eta[i], 2.0 * a + eta[i]])), square)
    # A vector of one entry is a cell, and a number is not.
    @test rk_density(model([:(l ~ first_cell_shifted(pred))]; data=one_entry))(u) ≈
        oracle(a -> vectors(a, one_entry)[1]; data=one_entry)(u) atol=1e-10
    @test rk_density(model([:(l ~ first_cell_shifted(pred))]; cell=NUMBER))(u) ≈
        oracle(a -> numbers(a, d)[1])(u) atol=1e-10
    # One number per cell, before the call, in it and in the component. A default
    # stands in the component, where SBBRMI cannot respell it.
    for (k, line) in enumerate(([:(q = pred .* x), :(l ~ first_cell_shifted(q))],
            [:(l ~ first_cell_shifted(pred .* x))], [:(l ~ first_scaled_cell(pred, x))],
            [:(l ~ scales_by_default(pred, x))]))
        loc = oracle(a -> d.x[1] .* cells(a)[1])
        @test rk_density(model(line))(u) ≈ loc(u) atol=1e-10
        if k < 4
            @test stan_density(model(line), "plate_dotted_factor_$k")(u) ≈ loc(u) atol=1e-10
        else
            @test occursin("Pass `w` in the call", refusal(() -> stan_backend(model(line))))
        end
    end
    # The second entry of the product belongs to the first cell.
    line = [:(l ~ sum_of_cells(reduce(vcat, pred .* x)))]
    @test rk_density(model(line))(u) ≈ oracle(a -> sum(reduce(vcat, cells(a) .* d.x)))(u) atol=1e-10
    # Julia adds no number to a vector, in the component either.
    for backend in (RKBRMI, stan_backend), line in (:(l ~ adds_to_cells(pred)),
            :(l ~ first_cell_shifted(pred .+ 1.0)))
        @test occursin("Julia does not define", refusal(() -> backend(model([line]))))
    end
end

# What a component returns is what its last line holds, computed or not.
@brm function returns_scaled(eta, t, a)
    @plate for i in eachindex(eta)
        p[i] = (a * eta[i]) .* t[i]
    end
    q = 2.0 .* p
    return q
end
@brm function returns_product(eta, t, a, x)
    @plate for i in eachindex(eta)
        p[i] = (a * eta[i]) .* t[i]
    end
    return p .* x
end
@brm function returns_fields(eta, t, a)
    @plate for i in eachindex(eta)
        p[i] = (a * eta[i]) .* t[i]
    end
    return (; scaled=2.0 .* p, p)
end
@brm function returns_square(eta, a)
    @plate for i in eachindex(eta)
        p[i] = [a * eta[i], 2.0 * a + eta[i]]
    end
    return (; scaled=2.0 .* p, p)
end
@brm function returns_product_field(v, w)
    q = v .* w
    return (; q)
end
@brm function scales_input(v)
    return 2.0 .* v
end
@brm function multiplies_input(v, w)
    q = v .* w
    return q
end
@brm function returns_scaled_numbers(eta, a)
    @plate for i in eachindex(eta)
        p[i] = a * eta[i]
    end
    q = 2.0 .* p
    return (; q, p)
end
@stestset "a component returns the cells it computes" begin
    d = (; EMPTY..., y=[0.3, -0.2])
    cells(a) = vectors(a, d)
    u = [0.7]
    # The caller reads the first cell, whose two entries differ.
    for (call, read, loc) in (
            (:(returns_scaled(eta, t, a)), :(r[1]), a -> 2.0 .* cells(a)[1]),
            (:(returns_product(eta, t, a, x)), :(r[1]), a -> d.x[1] .* cells(a)[1]),
            (:(returns_fields(eta, t, a)), :(r.scaled[1]), a -> 2.0 .* cells(a)[1]),
            (:(returns_fields(eta, t, a)), :(r.p[1]), a -> cells(a)[1]),
            (:(returns_product_field(pred, x)), :(r.q[1]), a -> d.x[1] .* cells(a)[1]),
            (:(scales_input(pred)), :(r[1]), a -> 2.0 .* cells(a)[1]),
            (:(multiplies_input(pred, x)), :(r[1]), a -> d.x[1] .* cells(a)[1]),
            # The entries in sequence are asked for by name, as everywhere.
            (:(returns_product(eta, t, a, x)), :(reduce(vcat, r)[1]),
                a -> reduce(vcat, cells(a) .* d.x)[1]))
        @testset "$read of $call" begin
            model = dotted_model(VECTOR, [:(r ~ $call), observed(read)], d)
            @test rk_density(model)(u) ≈ density(loc, d)(u) atol=1e-10
        end
    end
    # SBBRMI, each call with a response of its own in one model. Two cells of two
    # numbers are the columns of a square matrix, whose rows are not the cells.
    square = (; t=[[1.0, 3.0], [2.0, 5.0]], eta=[1.0, 2.0])
    products = (
        (:(returns_product_field(pred, x)), r -> :($r.q[1]), p -> d.x[1] .* p[1]),
        (:(multiplies_input(pred, x)), r -> :($r[1]), p -> d.x[1] .* p[1]),
        # The entries of all cells, of a value and of a named field.
        (:(scales_input(pred)), r -> :(reduce(vcat, $r)[1:2]), p -> 2.0 .* reduce(vcat, p)[1:2]),
        (:(returns_product_field(pred, x)), r -> :(reduce(vcat, $r.q)[1:2]),
            p -> reduce(vcat, p .* d.x[eachindex(p)])[1:2]),
        # The other input is an output with a number in each cell.
        (:(multiplies_input(pred, r)), r -> :($r[1]), p -> 2.4 .* p[1]),
        (:(multiplies_input(r, pred)), r -> :(reduce(vcat, $r)[1:2]), p -> 2.4 .* p[1]))
    returned = (products...,
        (:(returns_product(eta, t, a, x)), r -> :($r[1]), p -> d.x[1] .* p[1]),
        (:(returns_scaled(eta, t, a)), r -> :($r[1]), p -> 2.0 .* p[1]),
        (:(returns_fields(eta, t, a)), r -> :($r.scaled[1]), p -> 2.0 .* p[1]),
        (:(returns_fields(eta, t, a)), r -> :($r.p[1]), p -> p[1]),
        (:(scales_input(pred)), r -> :($r[1]), p -> 2.0 .* p[1]))
    for (cells, cell, data, value) in (
            ("ragged", VECTOR, (; d.t, d.eta, d.x), a -> vectors(a, d)),
            ("equal width", :([a * eta[i], 2.0 * a + eta[i]]), (; square.eta, x=d.x[1:2]),
                a -> [[a * e, 2.0 * a + e] for e in square.eta]))
        calls = cells == "ragged" ? returned : (products...,
            (:(returns_square(eta, a)), r -> :($r.scaled[1]), p -> 2.0 .* p[1]),
            (:(returns_square(eta, a)), r -> :($r.p[1]), p -> p[1]),
            (:(scales_input(pred)), r -> :($r[1]), p -> 2.0 .* p[1]))
        y(i) = [0.1i, -0.2i]
        model = dotted_model(cell, [second_plate(:(2.0 * a + eta[i])),
            (:($(Symbol(:r, i)) ~ $(call[1])) for (i, call) in enumerate(calls))...,
            (:($(Symbol(:y, i)) .~ Normal.($(call[2](Symbol(:r, i))), 1.0))
                for (i, call) in enumerate(calls))...],
            (; data..., (Symbol(:y, i) => y(i) for i in eachindex(calls))...))
        expected = logpdf(Normal(), only(u)) + sum(
            sum(logpdf.(Normal.(call[3](value(only(u))), 1.0), y(i))) for (i, call) in enumerate(calls))
        @testset "$cells" begin
            @test rk_density(model)(u) ≈ expected atol=1e-10
            @test stan_density(model, "plate_dotted_returns")(u) ≈ expected atol=1e-10
        end
    end
    # Two cells of two numbers: a sum across the cells has a length that fits too.
    totals = (; t=[[1.0, 3.0], [2.0, 5.0]], eta=[1.0, 2.0], x=[10.0, 20.0], y=[0.3, -0.2])
    # The caller computes with the cells it was given. Both shapes are stored apart.
    reads = (
        (:(sum.(r)), p -> sum.(p)), (:(1.0 .* length.(r)), p -> 1.0 .* length.(p)),
        (:(r .* x), p -> (p .* totals.x)[2]), (:(x .* r), p -> (p .* totals.x)[2]),
        (:(r ./ x), p -> (p ./ totals.x)[2]), (:(3.0 .* r), p -> 3.0 .* p[2]),
        (:(r .+ r), p -> 2.0 .* p[2]), (:(sum.(r .* x)), p -> sum.(p .* totals.x)),
        (:(r[[2, 1]]), p -> p[1]), (:(r[[2, 1]] .* x), p -> p[1] .* 20.0),
        (:(sum(r)), p -> sum(p)), (:(sum(r[[2, 1]])), p -> sum(p)),
        (:(cumsum.(r)), p -> cumsum(p[2])), (:(maximum.(r)), p -> maximum.(p)))
    for (cells, call, value) in (
            ("ragged", :(returns_scaled(eta, t, a)), a -> 2.0 .* vectors(a, totals)),
            ("equal width", :(returns_square(eta, a).p), a -> [[a * e, 2.0 * a + e] for e in totals.eta]))
        call.head === :. && (call = call.args[1])
        r = cells == "ragged" ? :r : :(r.p)
        put(ex) = ex === :r ? r : ex isa Expr ? Expr(ex.head, map(put, ex.args)...) : ex
        statements = Any[:(r ~ $call)]
        for (i, (line, _)) in enumerate(reads)
            q = Symbol(:q, i)
            push!(statements, :($q = $(put(line))), :($(Symbol(:y, i)) .~
                Normal.($(occursin(r"\b(sum|length|maximum)\b", string(line)) ? q : :($q[2])), 1.0)))
        end
        model = dotted_model(VECTOR, statements,
            (; totals..., (Symbol(:y, i) => totals.y for i in eachindex(reads))...))
        expected = logpdf(Normal(), only(u)) +
            sum(sum(logpdf.(Normal.(loc(value(only(u))), 1.0), totals.y)) for (_, loc) in reads)
        @testset "the caller's arithmetic, $cells" begin
            @test rk_density(model)(u) ≈ expected atol=1e-10
            @test stan_density(model, "plate_dotted_caller")(u) ≈ expected atol=1e-10
        end
        # Julia adds no number to a vector, and multiplies no two vectors.
        for line in (:(r .+ a), :(r .* r), :(exp.(r)))
            rejected = dotted_model(VECTOR, [:(r ~ $call), :(q = $(put(line))), observed(:(q[1]))], totals)
            for (_, backend) in BACKENDS
                @test occursin("Julia does not define", refusal(() -> backend(rejected)))
            end
        end
    end
    # One cell, and a selection of cells, of a field that a component returned.
    for (cells, call, value) in (
            ("varying width", :(returns_fields(eta, t, a)), a -> vectors(a, (; totals..., t=[[1.0, 3.0, 4.0], [2.0, 5.0]]))),
            ("equal width", :(returns_square(eta, a)), a -> [[a * e, 2.0 * a + e] for e in totals.eta]))
        data = (; totals..., t=[[1.0, 3.0, 4.0], [2.0, 5.0]])
        model = dotted_model(VECTOR, [:(r ~ $call), :(q = r.p[2]), :(s = r.p[[2, 1]]),
            observed(:q), :(z .~ Normal.(s[1], 1.0)), :(joined .~ Normal.(reduce(vcat, s), 1.0)),
            :(totals .~ Normal.(sum.(s), 1.0))],
            (; data..., z=[0.4, 0.9], joined=0.1 .* eachindex(reduce(vcat, value(1.0))), totals=[0.3, 0.6]))
        cells_at = value(only(u))
        p = cells_at[2]
        joined = reduce(vcat, cells_at[[2, 1]])
        expected = logpdf(Normal(), only(u)) + sum(logpdf.(Normal.(p, 1.0), data.y)) +
            sum(logpdf.(Normal.(p, 1.0), [0.4, 0.9])) + sum(logpdf.(Normal.(joined, 1.0), 0.1 .* eachindex(joined))) +
            sum(logpdf.(Normal.(sum.(cells_at[[2, 1]]), 1.0), [0.3, 0.6]))
        @testset "one cell of a returned field, $cells" begin
            @test rk_density(model)(u) ≈ expected atol=1e-10
            @test stan_density(model, "plate_dotted_field")(u) ≈ expected atol=1e-10
        end
    end
    # Numbers in the cells are returned as 0.3.193 did.
    numbered = dotted_model(NUMBER, [:(r ~ returns_scaled_numbers(eta, a)),
        :(loc = r.q .+ r.p), observed(:loc)], (; d..., y=[0.1, 0.2, 0.3, 0.4]))
    @test rk_density(numbered)(u) ≈
        density(a -> 3.0 .* numbers(a, d), (; y=[0.1, 0.2, 0.3, 0.4]))(u) atol=1e-10
    @test !any(line -> occursin("q_cells", line), brm_fitted_state(RKBRMI(numbered)).program)
end

@stestset "a fit that passed a component the entries is refused" begin
    d = (; EMPTY..., y=[0.3, -0.2])
    stored(state, program) = BRM.BRMFittedState(map(f -> f === :program ? program :
        getfield(state, f), fieldnames(BRM.BRMFittedState))...)
    call = :(l ~ first_cell_shifted(pred))
    vector = dotted_model(VECTOR, [call, observed(:l)], d)
    state = brm_fitted_state(RKBRMI(vector))
    old = map(line -> replace(line, "(pred_cells)" => "(pred)"), state.program)
    @test old != state.program
    @test occursin("asks to refit this model", refusal(() -> RKBRMI(vector, stored(state, old))))
    @test brm_fitted_state(RKBRMI(vector, state)).program == state.program
    # Numbers in the cells keep the program of 0.3.193, and so do the entries.
    for (cell, statements, argument) in ((NUMBER, [call], "pred"),
            (VECTOR, [:(f = reduce(vcat, pred)), :(l ~ first_cell_shifted(f))], "f"),
            (VECTOR, [:(l ~ first_cell_shifted(reduce(vcat, pred)))], "reduce_(vcat, pred)"),
            (VECTOR, [:(l ~ first_cell_shifted(reduce(vcat, 2.0 .* pred)))], "reduce_(vcat, 2.0 .* pred)"))
        model = dotted_model(cell, [statements..., observed(:l)], d)
        state = brm_fitted_state(RKBRMI(model))
        @test "statement: l ~ l_component($argument)" in state.program
        @test brm_fitted_state(RKBRMI(model, state)).program == state.program
    end
end

const EVALUATED = Ref(0)
counted(value) = (EVALUATED[] += 1; value)
@stestset "the kind of a cell is asked where a reader needs it, and cheaply" begin
    # Reading `pred` evaluates no other plate, also for a plate without cells.
    d = (; EMPTY..., y=[0.3, -0.2])
    for data in (d, (; d..., t=Vector{Float64}[], eta=Float64[], x=Float64[]))
        model = dotted_model(VECTOR, [second_plate(:(counted(a * eta[i]))),
            :(q = 2.0 .* pred), :(total = reduce(vcat, q)), :(y .~ Normal.(a, 1.0))], data)
        entries = BRM._brm_operation_entries(model)
        probe = BRM._brm_model_shape_probe(entries)
        for stan in (false, true)
            EVALUATED[] = 0
            BRM._brm_mark_cells(entries, BRM._brm_cell_sources(entries), probe, stan)
            @test EVALUATED[] == 0
        end
    end
    meaning(f, values...) = first(BRM._brm_cell_meaning(f, Any[values...]))
    cells = [[1.0, 2.0] for _ in 1:256]
    @test meaning(*, cells, ones(1, 256)) === :entrywise
    # 65536 calls of one kind, listed nowhere.
    @test (@allocated meaning(*, cells, ones(1, 256))) < 200_000
    @test meaning(+, Vector{Float64}[], Float64[]) === :entrywise
    @test meaning(+, cells, [[1.0, 2.0]]) === :entrywise
    @test meaning(+, cells, [i < 256 ? [1.0, 2.0] : [1.0] for i in 1:256]) isa DimensionMismatch
    @test meaning(+, cells, ones(3)) isa DimensionMismatch
    @test meaning(+, cells, 1.0) isa MethodError
    @test meaning(<, cells, cells) === :whole
end

@stestset "the program of a stored fit" begin
    statements(line) = [line, :(loc = reduce(vcat, q)), observed(:loc)]
    loc(a) = reduce(vcat, vectors(a, EMPTY))
    data = with_response(EMPTY, loc)
    no_cells = (; t=Vector{Float64}[], eta=Float64[], x=Float64[], w=data.w, y=Float64[])
    stored(state, program) = BRM.BRMFittedState(map(f -> f === :program ? program :
        getfield(state, f), fieldnames(BRM.BRMFittedState))...)

    # The entries of scaled cells were always Julia's: the program is the one
    # 0.3.193 wrote, so its fits replay.
    scaled = dotted_model(VECTOR, statements(:(q = 2.0 .* pred)), data)
    state = brm_fitted_state(RKBRMI(scaled))
    @test "statement: q = 2.0 .* pred" in state.program
    @test brm_fitted_state(RKBRMI(scaled, state)).program == state.program

    # A product by cell read the entries end to end through 0.3.193. A fit
    # stored then is of another model, and is refused.
    product = dotted_model(VECTOR, statements(:(q = pred .* x)), data)
    rk = RKBRMI(product)
    state = brm_fitted_state(rk)
    @test "statement: q_cells = pred_cells .* x" in state.program
    old = String[]
    for line in state.program
        line == "statement: q_cells = pred_cells .* x" && continue
        push!(old, line == "statement: q = flatten_cells(q_cells)" ? "statement: q = pred .* x" :
            replace(line, "reduce_(vcat, q_cells)" => "reduce_(vcat, q)"))
    end
    @test old != state.program
    message = refusal(() -> RKBRMI(product, stored(state, old)))
    @test occursin("q = pred .* x", message)
    @test occursin("asks to refit this model", message)
    @test brm_fitted_state(RKBRMI(product, state)).program == state.program

    # Data that leave the plate without cells keep the program, and back.
    replayed = reprocess(rk, no_cells)
    @test brm_fitted_state(reprocess(replayed, data)).program == state.program
end
