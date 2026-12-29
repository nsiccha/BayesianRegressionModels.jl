# test/plate_dotted_axes.jl — a dot over a plate output whose cells hold vectors
# runs over the cells, as in Julia, inline or under a name.
#
# After `@plate for i in …; pred[i] = v; end`, `pred` holds one value per cell
# (decision `09e0gc5`) and model code means what Julia makes of it (decision
# `0qvzfus`). So `pred .* x` multiplies cell `i` by `x[i]`, `pred .+ x` has no
# method when a cell is a vector and `x` holds one number per cell, and only
# `reduce(vcat, pred)` gives the entries end to end. A model has the density of the Julia line, or is refused; it never
# reads the entries end to end unasked. The number of entries can equal the
# number of cells, so no length decides the axis.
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
    ("entries of a product", EMPTY, [:(q = pred .* x), observed(:(reduce(vcat, q)))],
        (p, d) -> reduce(vcat, p .* d.x), false),
    ("entries of an inline product", EMPTY, [observed(:(reduce(vcat, pred .* x)))],
        (p, d) -> reduce(vcat, p .* d.x), false),
    ("entries of a product, empty cell first", EMPTY_FIRST,
        [:(q = pred .* x), observed(:(reduce(vcat, q)))], (p, d) -> reduce(vcat, p .* d.x), false),
    ("one cell of a quotient", EMPTY, [:(q = pred ./ x), observed(:(q[1]))],
        (p, d) -> (p ./ d.x)[1], false),
    ("one cell of an inline quotient", EMPTY, [observed(:((pred ./ x)[1]))],
        (p, d) -> (p ./ d.x)[1], false),
    ("totals of a product", EMPTY, [:(q = pred .* x), :(loc = sum.(q)), observed(:loc)],
        (p, d) -> sum.(p .* d.x), false),
    ("one cell over three numbers", ONE_CELL, [:(q = pred .* x), observed(:(reduce(vcat, q)))],
        (p, d) -> reduce(vcat, p .* d.x), false),
    ("selected cells", EMPTY, [:(q = pred[[1, 3]] .* w), observed(:(reduce(vcat, q)))],
        (p, d) -> reduce(vcat, p[[1, 3]] .* d.w), false),
    ("a name taken", EMPTY, [:(q_cells = 2.0 * a), :(q = pred .* x),
        observed(:(reduce(vcat, q) .+ q_cells))], nothing, false),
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
# cells here, so arithmetic on the entries end to end would run too.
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
            @test occursin("a value that differs by cell", refusal(() -> stan_backend(model)))
        end
    end
end

# Adding a data column that holds a vector for each cell. RKBRMI has no
# whole-column arithmetic on such a column, and says so when the model is built.
@stestset "a data column of vectors adds to the cells on SBBRMI" begin
    loc(a) = (vectors(a, COLUMN) .+ COLUMN.s)[2]
    data = with_response(COLUMN, loc)
    for (spelling, statements) in (("inline", [observed(:((pred .+ s)[2]))]),
            ("named", [:(q = pred .+ s), observed(:(q[2]))]))
        model = dotted_model(VECTOR, statements, data)
        value = stan_density(model, "plate_dotted_column_$spelling")
        @test all(u -> isapprox(value(u), density(loc, data)(u); atol=1e-10, rtol=1e-12), POINTS)
        @test occursin("column s holds one array per entry", refusal(() -> RKBRMI(model)))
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
    # One number per cell, before the call, in it and in the component.
    for line in ([:(q = pred .* x), :(l ~ first_cell_shifted(q))],
            [:(l ~ first_cell_shifted(pred .* x))], [:(l ~ first_scaled_cell(pred, x))])
        @test rk_density(model(line))(u) ≈ oracle(a -> d.x[1] .* cells(a)[1])(u) atol=1e-10
        @test occursin("SBBRMI", refusal(() -> stan_backend(model(line))))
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
    # The caller reads the first cell, whose two entries differ. `false`: SBBRMI
    # refuses the line in the component; `true`: its density is measured below.
    for (call, read, loc, stan) in (
            (:(returns_scaled(eta, t, a)), :(r[1]), a -> 2.0 .* cells(a)[1], true),
            (:(returns_product(eta, t, a, x)), :(r[1]), a -> d.x[1] .* cells(a)[1], false),
            (:(returns_fields(eta, t, a)), :(r.scaled[1]), a -> 2.0 .* cells(a)[1], true),
            (:(returns_fields(eta, t, a)), :(r.p[1]), a -> cells(a)[1], true),
            (:(returns_product_field(pred, x)), :(r.q[1]), a -> d.x[1] .* cells(a)[1], false),
            (:(scales_input(pred)), :(r[1]), a -> 2.0 .* cells(a)[1], true),
            (:(multiplies_input(pred, x)), :(r[1]), a -> d.x[1] .* cells(a)[1], false),
            # The entries in sequence are asked for by name, as everywhere.
            (:(returns_product(eta, t, a, x)), :(reduce(vcat, r)[1]),
                a -> reduce(vcat, cells(a) .* d.x)[1], false))
        @testset "$read of $call" begin
            model = dotted_model(VECTOR, [:(r ~ $call), observed(read)], d)
            @test rk_density(model)(u) ≈ density(loc, d)(u) atol=1e-10
            stan || @test occursin("SBBRMI", refusal(() -> stan_backend(model)))
        end
    end
    # SBBRMI, each call with a response of its own in one model. Two cells of two
    # numbers are the columns of a square matrix, whose rows are not the cells.
    square = (; t=[[1.0, 3.0], [2.0, 5.0]], eta=[1.0, 2.0])
    returned = (
        (:(returns_scaled(eta, t, a)), r -> :($r[1]), p -> 2.0 .* p[1]),
        (:(returns_fields(eta, t, a)), r -> :($r.scaled[1]), p -> 2.0 .* p[1]),
        (:(returns_fields(eta, t, a)), r -> :($r.p[1]), p -> p[1]),
        (:(scales_input(pred)), r -> :($r[1]), p -> 2.0 .* p[1]))
    for (cells, cell, data, value) in (
            ("ragged", VECTOR, (; d.t, d.eta), a -> vectors(a, d)),
            ("equal width", :([a * eta[i], 2.0 * a + eta[i]]), (; square.eta),
                a -> [[a * e, 2.0 * a + e] for e in square.eta]))
        calls = cells == "ragged" ? returned : (
            (:(returns_square(eta, a)), r -> :($r.scaled[1]), p -> 2.0 .* p[1]),
            (:(returns_square(eta, a)), r -> :($r.p[1]), p -> p[1]),
            (:(scales_input(pred)), r -> :($r[1]), p -> 2.0 .* p[1]))
        y(i) = [0.1i, -0.2i]
        model = dotted_model(cell, [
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
    totals = (; t=[[1.0, 3.0], [2.0, 5.0]], eta=[1.0, 2.0], y=[0.3, -0.2])
    for (statements, loc) in (
            ([:(r ~ returns_scaled(eta, t, a)), :(s = sum.(r)), observed(:s)], a -> 2.0 .* sum.(vectors(a, totals))),
            ([:(r ~ returns_scaled(eta, t, a)), :(s = length.(r)), observed(:(s .* a))], a -> 2.0 .* a .* ones(2)),
            ([:(s = sum.(t)), observed(:(s .* a))], a -> sum.(totals.t) .* a))
        model = dotted_model(VECTOR, statements, totals)
        @testset "$(statements[end-1])" begin
            @test rk_density(model)(u) ≈ density(loc, totals)(u) atol=1e-10
            length(statements) == 3 &&
                @test occursin("to all of `v` together", refusal(() -> stan_backend(model)))
        end
    end
    of_data = dotted_model(VECTOR, [observed(:(sum.(t) .* a))], totals)
    @test occursin("to all of `v` together", refusal(() -> stan_backend(of_data)))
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
