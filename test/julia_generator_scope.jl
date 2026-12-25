# How a generator's or comprehension's names are bound when a model is lowered. A
# change there needs `model_comprehensions.jl` too, and the second file of a process
# takes a third of the time of the first:
#
#     julia --project=test test/run.jl model_comprehensions julia_generator_scope
#
# "only bodies and filters" builds no model.
using Test, BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))
const BRM = BayesianRegressionModels

# Weights for lags 0, 1, …, D - 1, and the sum of the table's diagonal that
# ends at row `t`, each entry weighted by its lag.
lag_weights(rate, D) = exp.(-rate .* (0:(D - 1)))
lagged_sum(present, w, t, D) = sum(present[t - l + 1, l] * w[l] for l in 1:min(t, D))

function lag_density(data, θ)
    decay, a = θ
    w = lag_weights(exp(a - 1), data.D)
    present = data.arrivals .* exp.(-exp(decay) .* data.lagrow)
    m = [lagged_sum(present, w, t, data.D) for t in eachindex(data.days)]
    logpdf(Normal(-1, 1), decay) + logpdf(Normal(0, 1), a) +
        sum(logpdf.(Normal.(m, 1.0), data.sold))
end

central_gradient(f, x; h=1e-6) = map(eachindex(x)) do k
    e = zeros(length(x))
    e[k] = h
    (f(x + e) - f(x - e)) / 2h
end

# A model's pointwise and likelihood queries, prepared once for all points.
queries(rk) = map(preset -> prepare_query(rk.model, rk_bound_plan(rk), preset), (:pointwise, :likelihood))
function check_terms((pointwise, likelihood), u, means, y)
    terms = logpdf.(Normal.(means, 1), y)
    values = Base.invokelatest(pointwise, u).y
    @test size(values) == size(y)
    @test values ≈ terms
    @test Base.invokelatest(likelihood, u) ≈ sum(terms)
end

# Comma-separated ranges see the enclosing scope.
@stestset "only bodies and filters see the new bindings" begin
    expr = :([i+j+a for i in 1:2, j in 1:i if i < j])
    @test BRM._brm_comprehension_reads(expr) == [:a, :i]
    @test BRM._brm_constant_inputs(expr) == [:i, :a]
    renamed = Dict(:i => :n, :j => :m, :a => :offset)
    @test BRM._brm_substitute_free(expr, renamed) ==
        :([i+j+offset for i in 1:2, j in 1:n if i < j])
    nested = :([i+j+a for i in 1:2 for j in 1:i])
    @test BRM._brm_comprehension_reads(nested) == [:a]
    @test BRM._brm_substitute_free(nested, renamed) ==
        :([i+j+offset for i in 1:2 for j in 1:i])
    select(name, index) = Expr(:call, :cell, name, index)
    @test BRM._brm_plate_cell_refs(select, :(sum(t for v in 1:1, t in v[k])), (:v,)) ==
        :(sum(t for v in 1:1, t in cell(v, k)))
    # A second range can read the outer plate index even if the first
    # iterator shadows it in the body.
    plate = :(@plate for i in eachindex(v)
        out[i] = sum(i+t for i in 1:2, t in v[i])
    end)
    cell = BRM._brm_plate_kernel(plate).args[3].args[2]
    @test only(x for x in cell.args[2].args if !(x isa LineNumberNode)) ==
        :(sum(i+t for i in 1:2, t in v))
end

@stestset "model columns and the executable program agree" begin
    observations(width) = (; i=width, y=collect(1:(2 * width)) ./ 3)
    function check_matrix(prepared, data, a)
        expected = [k+j+a for k in 1:2, j in 1:data.i]
        check_terms(prepared, [a], vec(expected), data.y)
    end
    data = observations(3)
    for builder in (
        @brm(begin
            a ~ Normal(0, 1)
            M = [i+j+a for i in 1:2, j in 1:i]
            y .~ Normal.(vec(M), 1)
        end),
        @brm(begin
            a ~ Normal(0, 1)
            M = [k+j+a for k in 1:2, j in 1:i]
            y .~ Normal.(vec(M), 1)
        end))
        @test brm_columns(builder) == (:i, :y)
        model = builder(data)
        artifact = BRM.emit_rk_artifact(model; case_id="generator-scope")
        @test BRM.rk_artifact_inputs(artifact)[:i] == data.i
        original = RKBRMI(model)
        before = queries(original)
        check_matrix(before, data, 0.25)
        # Only the body sees the iterator i. The second range reads the
        # input on every replay, including when its new width is one.
        for width in (4, 1)
            moved = observations(width)
            replay = queries(reprocess(original, moved))
            for a in (0.25, -0.5)
                check_matrix(replay, moved, a)
                check_matrix(before, data, a)
            end
        end
        # The replays left the fitted model as it was, also for a new query.
        check_matrix(queries(original), data, -0.5)
    end
end

@stestset "an unused iterator named like a column leaves the plate likelihood unchanged" begin
    data = (; v=[1.0, 2.0, 4.0], y=[0.1, 0.5, 1.0])
    # The first range's iterator has the column's name. Under another name the
    # same density is checked in model_comprehensions.jl ("a generator in an
    # @plate cell stays in the cell").
    builder = @brm begin
        @plate for i in eachindex(y)
            y[i] ~ Normal(v[i] + sum(t for v in 1:1, t in v), 1.0)
        end
    end
    @test brm_columns(builder) == (:v, :y)
    rk = check_rk_source_roundtrip(RKBRMI(builder(data)))
    check_terms(queries(rk), Float64[], data.v .+ sum(data.v), data.y)
    new = (; v=[0.35, -0.75], y=[0.1, 0.2])
    check_terms(queries(reprocess(rk, new)), Float64[], new.v .+ sum(new.v), new.y)
end

@stestset "a later range reads the entire sampled vector" begin
    data = (; n=3, y=[1., 2., 3.])
    model = @brm data begin
        v[1:n] .~ Normal.(0., 1.)
        @plate for i in eachindex(y)
            y[i] ~ Normal(v[i] + sum(t for v in 1:1, t in v), 1.)
        end
    end
    rk = queries(RKBRMI(model))
    for v in ([1., 2., 4.], [-0.5, 0.2, 1.7])
        check_terms(rk, v, v .+ sum(v), data.y)
    end
end

@stestset "a generator reads a local, a parameter and the plate index" begin
    data = (; v=[1.0, 2.0, 4.0], y=[0.1, 0.5, 1.0])
    model = @brm data begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            z = v[i] + a
            y[i] ~ Normal(sum(z + a + t for t in 1:i), 1.0)
        end
    end
    a = 0.2
    means = [sum(data.v[i] + 2a + t for t in 1:i) for i in eachindex(data.v)]
    check_terms(queries(check_rk_source_roundtrip(RKBRMI(model))), [a], means, data.y)
end

@stestset "a plate generator over model values has the comprehension's density and reverse gradient" begin
    # Each cell reads a model matrix and a model vector whole, at positions its
    # index computes. With more rows than lags, a cell lowered to a broadcast
    # over those arrays does not evaluate at all (snag plate-cell-gener-15b45d2b).
    n, D = 9, 4
    data = (; arrivals=collect(range(20.0, 44.0; length=n)),
        lagrow=reshape(collect(0.0:(D - 1)), 1, D), days=collect(1:n), D,
        sold=[5.2, 4.1, 6.3, 5.0, 4.4, 5.9, 6.1, 4.8, 5.5])
    model = @brm data begin
        decay ~ Normal(-1, 1)
        a ~ Normal(0, 1)
        w = lag_weights(exp(a - 1), D)
        present = arrivals .* exp.(-exp(decay) .* lagrow)
        @plate for t in eachindex(days)
            m[t] = sum(present[t - l + 1, l] * w[l] for l in 1:min(t, D))
        end
        sold .~ Normal.(m, 1.0)
    end
    rk, problem = ReactiveKernels._with_type_stability(:error, :all) do
        rk = check_rk_source_roundtrip(RKBRMI(model))
        rk, rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    end
    @test coordinate_names(rk.model.layout) == [:decay, :a]
    for θ in ([0.0, 0.0], [0.3, -0.2], [-0.5, 0.7])
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, θ)
        @test value ≈ lag_density(data, θ) rtol=1e-12
        @test gradient ≈ central_gradient(x -> lag_density(data, x), θ) rtol=1e-6
    end
end
