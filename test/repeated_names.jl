# test/repeated_names.jl — a name has one declaration in a model.
#
# Run: julia --project=test test/repeated_names.jl   (no sampling)
#
# Statements may stand in any order and a read refers to its name's declaration
# wherever that stands (test/forward_reads.jl), so a second declaration of a
# name leaves its readers without a meaning. The builder used to run both and
# keep the last: the first statement left the model without a message, with
# every parameter only it read, and the statements reading it read the second
# (snag repeated-name-in-2755931b: 43 of 838 parameters of a model assembled
# from parts were gone). Every such pair is refused when the block is parsed,
# with both statements and their lines.
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
import StanBlocks

const rows = (; y=[0.3, -0.2, 0.5, 0.1], yp=[1.2, 0.7, 2.1, 1.4],
    x=[0.1, 0.4, -0.2, 0.7], w=[0.5, 0.2, 0.9, 0.3], g=[1, 1, 2, 2], lab=[1, 2])

const other_rows = (; rows..., y=[0.6, 0.1, -0.3, 0.2], yp=[0.8, 1.9, 1.1, 0.6])

# The message a block is refused with, or `nothing` when it parses.
function refusal(build)
    try
        build()
        nothing
    catch err
        err isa ErrorException || rethrow()
        err.msg
    end
end
refusal(source::Expr) = refusal(() -> brm(source; mod=@__MODULE__))
coordinates(model) = String.(ReactiveKernelsPPL.coordinate_names(RKBRMI(model).model.layout))

@testset "the reported model: two assignments of one name" begin
    line = @__LINE__
    message = refusal(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        m = 2 * a
        total = m + 1
        m = 3 * b
        y .~ Normal.(total + m, 1.0)
    end)
    @test occursin("two statements declare `m`", message)
    @test occursin("`m = 2 * a` (repeated_names.jl:$(line + 4))", message)
    @test occursin("`m = 3 * b` (repeated_names.jl:$(line + 6))", message)
    # Under two names the model keeps both parameters.
    apart = @brm rows begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        m1 = 2 * a
        total = m1 + 1
        m2 = 3 * b
        y .~ Normal.(total + m2, 1.0)
    end
    @test sort(coordinates(apart)) == ["a", "b"]
end

@testset "`@brm` refuses where it is written" begin
    @test_throws "two statements declare `m`" macroexpand(@__MODULE__, :(@brm begin
        a ~ Normal(0, 1)
        m = 2 * a
        m = 3 * a
        y .~ Normal.(m, 1.0)
    end))
end

@testset "every pair of declarations: $label" for (label, name, source) in [
    ("a parameter twice", :s, quote
        s ~ Exponential(1)
        s ~ Exponential(5)
        y .~ Normal.(0.0, s)
    end),
    ("a predictor twice", :mu, quote
        mu ~ 1 + x
        mu ~ 1 + x + w
        y .~ Normal.(mu, 1.0)
    end),
    ("a linked and a bare predictor", :CL, quote
        log(CL) ~ 1 + x
        CL ~ 1 + w
        y .~ Normal.(CL, 1.0)
    end),
    ("a response twice", :y, quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.0)
        y .~ Normal.(a, 2.0)
    end),
    ("a parameter, then an assignment", :m, quote
        a ~ Normal(0, 1)
        m ~ Normal(0, 1)
        m = 3 * a
        y .~ Normal.(m, 1.0)
    end),
    ("an assignment, then a declared vector", :dev, quote
        s ~ Exponential(1)
        z[1:4] .~ Normal.(0, 1)
        dev = s .* z
        dev[1:4] .~ Normal.(0, 1)
        y .~ Normal.(dev, 1.0)
    end),
    ("an assignment, then a linked predictor", :CL, quote
        a ~ Normal(0, 1)
        CL = exp(a)
        log(CL) ~ 1 + x
        y .~ Normal.(CL, 1.0)
    end),
    ("two assignments before an observation", :ly, quote
        a ~ Normal(0, 1)
        ly = log.(yp)
        ly = ly .- 1
        ly .~ Normal.(a, 1.0)
    end),
    ("an observed assignment, then another law", :ly, quote
        a ~ Normal(0, 1)
        ly = log.(yp)
        ly .~ Normal.(a, 1.0)
        ly .~ Normal.(a, 2.0)
    end),
    ("a constant and an assignment", :c, quote
        a ~ Normal(0, 1)
        c = constant(sum(x))
        c = 2 * a
        y .~ Normal.(c, 1.0)
    end),
    ("a plate's output and an assignment", :loc, quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            loc[i] = a + x[i]
        end
        loc = 2 * a
        y .~ Normal.(loc, 1.0)
    end),
    ("a scan's array and an assignment", :h, quote
        a ~ Normal(0, 1)
        @scan begin
            h[1] = a
            for t in 2:4
                h[t] = 0.5 * h[t - 1]
            end
        end
        h = a .+ x
        y .~ Normal.(h, 1.0)
    end),
    ("a grouping and a parameter", :rows, quote
        a ~ Normal(0, 1)
        rows = groups(g => lab)
        rows ~ Normal(0, 1)
        @plate for i in eachindex(lab)
            m[i] = a + sum(x[rows[i]])
        end
        y .~ Normal.(a, 1.0)
    end),
    ("a documented statement", :m, quote
        a ~ Normal(0, 1)
        "The first."
        m = 2 * a
        "The second."
        m = 3 * a
        y .~ Normal.(m, 1.0)
    end),
]
    message = refusal(source)
    @test message !== nothing && occursin("two statements declare `$name`", message)
    @test message !== nothing && count("(repeated_names.jl:", message) == 2
end

@testset "one statement naming a response twice" begin
    message = refusal(quote
        a ~ Normal(0, 1)
        (y, y) .~ Normal.(a, 1.0)
    end)
    @test occursin("declares `y` twice", message)
end

@testset "what the message advises" begin
    twice = refusal(quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.0)
        y .~ Normal.(a, 2.0)
    end)
    @test occursin("`y_copy = copy(y)`", twice)
    below = refusal(quote
        a ~ Normal(0, 1)
        ly .~ Normal.(a, 1.0)
        ly = log.(yp)
    end)
    @test occursin("write its assignment above the `~` statement", below)
    cells = refusal(quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a, 1.0)
        end
        @plate for i in eachindex(x)
            y[i] ~ Normal(a, 2.0)
        end
    end)
    # The cells' own name `y_cell` is the compiler's, so the message names `y`.
    @test occursin("two `@plate` cells observe `y`", cells) && !occursin("y_cell", cells)
    @test occursin("`@plate for i in eachindex(y)`", cells)
    @test occursin("`@plate for i in eachindex(x)`", cells)
end

@testset "a model assembled from parts" begin
    travel = @brm begin
        a ~ Normal(0, 1)
        flow_dev = 2 * a
        total = flow_dev + 1
    end
    dispersion = @brm begin
        b ~ Normal(0, 1)
        flow_dev = 3 * b
        y .~ Normal.(total + flow_dev, 1.0)
    end
    message = refusal(() -> merge(travel, dispersion))
    @test occursin("two statements declare `flow_dev`", message)
    @test occursin("`flow_dev = 2 * a`", message) && occursin("`flow_dev = 3 * b`", message)
    # `merge` of the built models replaces a statement by name.
    built = merge((@brm rows begin
            s ~ Exponential(1)
            y .~ Normal.(0.0, s)
        end), (@brm rows begin
            s ~ Exponential(5)
        end))
    @test coordinates(built) == ["s"]
    # A component's body is a block of its own.
    component = refusal(() -> Core.eval(@__MODULE__, :(@brm function part(x)
        a ~ Normal(0, 1)
        v = a .* x
        v = a .+ x
        return v
    end)))
    @test occursin("two statements declare `v`", component)
end

# `name = f(data)` followed by `name ~ Law` gives the model that has the value
# as a data column: the same coordinates and density on both backends.
logdensity(backend) = LogDensityProblems.logdensity(
    rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), [0.3, -0.4])
stan_model(model) = last(split(StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__)), "\nmodel {"))
@testset "observing a value computed from data: $label" for (label, value, computed, given) in [
    ("a column", d -> log.(d.yp), quote
        mu ~ 1 + x
        v = log.(yp)
        v .~ Normal.(mu, 1.0)
    end, quote
        mu ~ 1 + x
        v .~ Normal.(mu, 1.0)
    end),
    ("a scalar", d -> sum(d.y), quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = sum(y)
        v ~ Normal(a + b, 0.5)
    end, quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v ~ Normal(a + b, 0.5)
    end),
    ("a literal", _ -> 0.0, quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = 0.0
        v ~ Normal(a + b, 0.1)
        y .~ Normal.(a, 1.0)
    end, quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v ~ Normal(a + b, 0.1)
        y .~ Normal.(a, 1.0)
    end),
    ("a column computed from one assigned below", d -> log.(d.yp) .+ 1, quote
        mu ~ 1 + x
        v = c .+ 1
        v .~ Normal.(mu, 1.0)
        c = log.(yp)
    end, quote
        mu ~ 1 + x
        v .~ Normal.(mu, 1.0)
    end),
    ("a column computed from a response", d -> log.(d.yp), quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        yp .~ LogNormal.(a, 1.0)
        v = log.(yp)
        v .~ Normal.(b, 1.0)
    end, quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        yp .~ LogNormal.(a, 1.0)
        v .~ Normal.(b, 1.0)
    end),
]
    model = brm(computed; mod=@__MODULE__)(rows)
    with_value(data) = merge(data, (; v=value(data)))
    twin = brm(given; mod=@__MODULE__)(with_value(rows))
    @test length(coordinates(model)) == 2
    @test coordinates(model) == coordinates(twin)
    @test logdensity(RKBRMI(model)) ≈ logdensity(RKBRMI(twin))
    @test stan_model(model) == stan_model(twin)
    # A replay on other rows computes the value from those rows.
    @test logdensity(reprocess(RKBRMI(model), other_rows)) ≈
        logdensity(reprocess(RKBRMI(twin), with_value(other_rows)))
    replayed(m, data) = reprocess(SBBRMI(m; mod=@__MODULE__), data).data[:v]
    @test replayed(model, other_rows) == replayed(twin, with_value(other_rows))
end

@testset "observing a value computed from parameters: $label" for (label, name, read, source) in [
    ("a parameter", :total, "`a`", quote
        a ~ Normal(0, 1)
        total = 2 * a
        total ~ Normal(0, 0.1)
        y .~ Normal.(total, 1.0)
    end),
    ("a predictor, through another assignment", :dev, "`mu`", quote
        mu ~ 1 + x
        half = mu ./ 2
        dev = half .- w
        dev .~ Normal.(0, 1)
        y .~ Normal.(mu, 1.0)
    end),
    ("a completion", :lx, "`x`", quote
        mi(x) .~ Normal.(0, 1)
        lx = 2 .* x
        lx .~ Normal.(0, 1)
        y .~ Normal.(x, 1.0)
    end),
    ("a parameter declared below", :total, "`a`", quote
        total = 2 * a
        total ~ Normal(0, 0.1)
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.0)
    end),
]
    # Parsing knows no data, so the model is refused when it is built.
    builder = brm(source; mod=@__MODULE__)
    message = refusal(() -> builder(rows))
    @test message !== nothing && occursin("the `~` statement of `$name`", message)
    @test message !== nothing && occursin("reads $read, which the model samples", message)
    @test message !== nothing && count("(repeated_names.jl:", message) == 2
end

@testset "built models merged into an observation of a parameter" begin
    # Each part alone is valid: the first reads `a` as a name it does not declare.
    observed = @brm rows begin
        total = 2 * a
        total ~ Normal(0, 0.1)
    end
    prior = @brm rows begin
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.0)
    end
    for parts in ((observed, prior), (prior, observed))
        message = refusal(() -> merge(parts...))
        @test message !== nothing && occursin("the `~` statement of `total`", message)
        @test message !== nothing && occursin("reads `a`, which the model samples", message)
    end
end
