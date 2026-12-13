# julia --project=test test/run.jl julia_generator_scope
using Test, BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))
const BRM = BayesianRegressionModels

function check_terms(rk, u, means, y)
    plan = rk_bound_plan(rk)
    terms = logpdf.(Normal.(means, 1), y)
    pointwise = Base.invokelatest(prepare_query(rk.model, plan, :pointwise), u)
    @test size(pointwise.y) == size(y)
    @test pointwise.y ≈ terms
    @test Base.invokelatest(prepare_query(rk.model, plan, :likelihood), u) ≈ sum(terms)
end

@testset "comma-separated generator ranges see the enclosing scope" begin
    @testset "only bodies and filters see the new bindings" begin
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

    @testset "model columns and the executable program agree" begin
        observations(width) = (; i=width, y=collect(1:(2 * width)) ./ 3)
        function check_matrix(rk, data, a)
            expected = [k+j+a for k in 1:2, j in 1:data.i]
            check_terms(rk, [a], vec(expected), data.y)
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
            check_matrix(original, data, 0.25)
            # Only the body sees the iterator i. The second range reads the
            # input on every replay, including when its new width is one.
            for width in (4, 1)
                moved = observations(width)
                replay = reprocess(original, moved)
                for a in (0.25, -0.5)
                    check_matrix(replay, moved, a)
                    check_matrix(original, data, a)
                end
            end
        end
    end

    @testset "renaming an unused iterator leaves the plate likelihood unchanged" begin
        data = (; v=[1.0, 2.0, 4.0], y=[0.1, 0.5, 1.0])
        for builder in (
            @brm(begin
                @plate for i in eachindex(y)
                    y[i] ~ Normal(v[i] + sum(t for v in 1:1, t in v), 1.0)
                end
            end),
            @brm(begin
                @plate for i in eachindex(y)
                    y[i] ~ Normal(v[i] + sum(t for k in 1:1, t in v), 1.0)
                end
            end))
            @test brm_columns(builder) == (:v, :y)
            rk = check_rk_source_roundtrip(RKBRMI(builder(data)))
            check_terms(rk, Float64[], data.v .+ sum(data.v), data.y)
            new = (; v=[0.35, -0.75], y=[0.1, 0.2])
            check_terms(reprocess(rk, new), Float64[], new.v .+ sum(new.v), new.y)
        end
    end

    @testset "a later range reads the entire sampled vector" begin
        data = (; n=3, y=[1., 2., 3.])
        model = @brm data begin
            v[1:n] .~ Normal.(0., 1.)
            @plate for i in eachindex(y)
                y[i] ~ Normal(v[i] + sum(t for v in 1:1, t in v), 1.)
            end
        end
        rk = RKBRMI(model)
        for v in ([1., 2., 4.], [-0.5, 0.2, 1.7])
            check_terms(rk, v, v .+ sum(v), data.y)
        end
    end

    @testset "a generator reads a local, a parameter and the plate index" begin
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
        check_terms(check_rk_source_roundtrip(RKBRMI(model)), [a], means, data.y)
    end
end
