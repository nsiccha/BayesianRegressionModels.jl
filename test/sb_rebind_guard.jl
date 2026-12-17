# julia --project=test test/run.jl sb_rebind_guard sbbrmi_cv_stan_data
using BayesianRegressionModels, StanBlocks, BridgeStan, Statistics, Test
import LogDensityProblems
const BRM = BayesianRegressionModels
const train = (; age=[21., 32., 44., 59.], y=[1., 0., 0., 1.])
const future = merge(train, (; age=train.age .+ 10))
const stale_age = r"(?s)(?=.*\bage\b)(?=.*\bzscale_age\b)"

# Re-fitting the scale on translated rows would cancel the whole change.
# Hold the coordinates fixed and read the actual transformed parameter.
function evaluate(model, q)
    problem = StanBlocks.stan_instantiate(model)
    # The normal_id_glm implementation emits loc in generated quantities.
    names = string.(BridgeStan.param_names(problem.model; include_tp=true, include_gq=true))
    values = BridgeStan.param_constrain(problem.model, q; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(problem.model, 107))
    loc = [values[only(findall(==("loc.$i"), names))] for i in eachindex(train.age)]
    lp, gradient = LogDensityProblems.logdensity_and_gradient(problem, q)
    (; loc, lp, gradient)
end

@brm function scaled_predictor(x)
    value ~ 1 + zscale(x)
    return value
end

@testset "Stan preprocessing dependencies" begin
    @testset "a length read cannot make a stale predictor safe" begin
        builder = @brm begin
            loc ~ 1 + zscale(age)
            y .~ Normal.(loc, 1)
        end
        sb = SBBRMI(builder(train))
        @test sb.model.derived == (; zscale_age=(:age,))
        traced = StanBlocks.stan_model(sb)
        @test occursin(r"num_elements\(\s*age\s*\)", StanBlocks.stan_code(sb))
        @test StanBlocks.stan_data(traced)[:age] == train.age
        @test_throws stale_age sb.model(; age=future.age)
        @test_throws stale_age traced(; age=future.age)
        @test_throws stale_age merge(sb.model, (; age=future.age))
        @test_throws stale_age brm_execute(brm_descriptor(sb), :instantiate; age=future.age)
        @test_throws stale_age StanBlocks.stan_execute(
            StanBlocks.stan_descriptor(sb.model), :fit; age=future.age)

        replay = reprocess(sb, future)
        data = restan_data(sb, future)
        fit = brm_transform_constants(sb, :zscale_age)
        @test fit.center ≈ mean(train.age)
        @test fit.scale ≈ std(train.age)
        expected = (future.age .- fit.center) ./ fit.scale
        @test replay.data[:zscale_age] ≈ expected
        @test data == StanBlocks.stan_data(replay.model)
        @test data[:zscale_age] ≈ expected
        @test data[:age] == future.age
        @test_throws stale_age replay.model(; age=train.age)
        @test_throws stale_age BRM._sb_plan_copy(sb.model)(; age=future.age)
        @test_throws stale_age generative_plan(sb).model(; age=future.age)
        @test_throws stale_age reprocess(generative_plan(sb), future).model(; age=train.age)
        @test_throws stale_age reprocess(sb, future; held_out=:y).model(; age=train.age)

        replacements = (; age=data[:age], zscale_age=data[:zscale_age])
        @test StanBlocks.stan_data(sb.model(; replacements...)) == data
        @test StanBlocks.stan_data(traced(; zscale_age=expected))[:zscale_age] ≈ expected
        @test StanBlocks.stan_data(traced(; y=future.y .+ 1))[:y] == future.y .+ 1
        q = [0.35, 1.25]
        before = evaluate(sb, q)
        after = evaluate(replay, q)
        @test before.loc ≈ q[1] .+ q[2] .* sb.data[:zscale_age]
        @test after.loc ≈ q[1] .+ q[2] .* expected
        @test after.loc - before.loc ≈ fill(q[2] * 10 / fit.scale, length(expected))
        @test evaluate(traced(; replacements...), q).loc ≈ after.loc

        # The priors cancel. Check the Normal likelihood and score differences.
        r0, r1 = train.y - before.loc, future.y - after.loc
        @test after.lp - before.lp ≈ (sum(abs2, r0) - sum(abs2, r1)) / 2
        @test after.gradient - before.gradient ≈
            [sum(r1 - r0), sum(r1 .* expected - r0 .* sb.data[:zscale_age])]
    end

    @testset "group-index replacements and model rewrites" begin
        builder = @brm begin
            loc ~ 1 + zscale(age) + (1 | subject)
            sd(loc, subject) ~ Exponential(1.)
            y .~ Normal.(loc, 1.)
        end
        df = merge(train, (; subject=[1, 1, 2, 2]))
        rows = merge(future, (; subject=[3, 3, 4, 4]))
        sb = SBBRMI(builder(df); total_groups=())
        @test !haskey(sb.model.derived, :n_subject)
        @test !haskey(sb.model.derived, :y)
        @test sb.model.derived.subject_idx == (:subject,)
        idx = reverse(sb.data[:subject_idx])
        @test StanBlocks.stan_data(sb.model(; subject_idx=idx))[:subject_idx] == idx
        @test StanBlocks.stan_data(StanBlocks.stan_model(sb)(; subject_idx=idx))[:subject_idx] == idx
        for copy in (population_model(sb; groups=:subject),
                     reprocess(sb, rows; resample_groups=:subject),
                     reprocess(sb, rows; condition_groups=(; subject=:y)))
            @test_throws stale_age copy.model(; age=2 .* train.age)
        end
    end

    @testset "each tensor matrix depends on both axes" begin
        x = collect(range(-1., 1.; length=12))
        z = x .^ 2 .+ 0.2 .* x
        builder = @brm begin
            mu ~ 1 + x + z + t2(x, z; k=(5, 5), basis=(:cr, :cr), full=false)
            y .~ Normal.(mu, 1)
        end
        sb = SBBRMI(builder((; x, z, y=zeros(12))))
        key, entry = only(p for p in sb.preproc if last(p).kind === :tensor_spline)
        c = entry.const_
        outputs = (key, c.zrr_key, c.zrn_key, c.znr_key)
        for axis in (:x, :z), missing in outputs
            replacements = Dict(k => reverse(sb.data[k]; dims=1) for k in (axis, outputs...)
                                if k !== missing)
            @test_throws string(missing) sb.model(; replacements...)
        end
    end

    @testset "a transformed operand also feeds its interaction" begin
        builder = @brm begin
            loc ~ 1 + x + zscale(age) + zscale(age) & x
            y .~ Normal.(loc, 1.)
        end
        sb = SBBRMI(builder(merge(train, (; x=[1., 2., 4., 8.]))))
        key = only(k for (k, e) in sb.preproc if e.kind === :interaction)
        @test Set(sb.model.derived[key]) == Set((:x, :age, :zscale_age))
        @test_throws string(key) sb.model(; x=reverse(sb.data[:x]))
        @test_throws string(key) sb.model(; zscale_age=reverse(sb.data[:zscale_age]))
        @test_throws string(key) sb.model(; age=future.age, zscale_age=reverse(sb.data[:zscale_age]))
    end

    @testset "membership and weight sources stay separate" begin
        builder = @brm begin
            loc ~ 1 + w1 + (1 | mm(g1, g2; weights=(w1, w2)))
            y .~ Normal.(loc, 1.)
        end
        df = (; g1=["a","b","a"], g2=["b","c","c"], w1=[2.,1.,0.], w2=[1.,1.,3.], y=zeros(3))
        sb = SBBRMI(builder(df))
        key, entry = only(p for p in sb.preproc if last(p).kind === :multi_membership)
        weights = entry.const_.weight_key
        @test sb.model.derived[key] == (:g1, :g2)
        @test sb.model.derived[weights] == (:w1, :w2)
        @test_throws string(weights) sb.model(; w1=reverse(df.w1))
        new = merge(df, (; w1=reverse(df.w1)))
        replay = reprocess(sb, new)
        changes = Dict(:w1 => new.w1, weights => replay.data[weights])
        rebound = StanBlocks.stan_data(sb.model(; changes...))
        @test rebound[:w1] == new.w1
        @test rebound[weights] == replay.data[weights]
        @test rebound[key] == sb.data[key]
    end

    @testset "indexed transforms read the field and the positions" begin
        builder = @brm begin
            loc ~ 1 + x + standardize(age)[subject]
            y .~ Normal.(loc, 1.)
        end
        df = (; x=[1., 4., 7., 8.], age=[21., 32., 44.], subject=[1, 1, 2, 3], y=train.y)
        sb = SBBRMI(builder(df))
        @test_throws "standardize_age_subject" sb.model(; subject=reverse(df.subject))
        @test_throws "standardize_age_subject" sb.model(; age=reverse(df.age))
    end

    @testset "component columns use the parent input names" begin
        builder = @brm begin
            loc ~ scaled_predictor(age)
            y .~ Normal.(loc, 1.)
        end
        sb = SBBRMI(builder(train); mod=@__MODULE__, total_groups=())
        call = only(e.const_ for e in values(sb.preproc) if e.kind === :brm_component)
        key = call.columns[:zscale_x]
        @test sb.model.derived[key] == (:age,)
        @test !haskey(sb.model.derived, :zscale_x)
        @test_throws string(key) sb.model(; age=future.age)
        @test_throws string(key) reprocess(sb, future).model(; age=train.age)
    end

    @testset "data-only assignments include inputs read through a scalar" begin
        builder = @brm begin
            avg = mean(age)
            delta = x .- avg
            loc ~ 1 + age + delta
            y .~ Normal.(loc, 1.)
        end
        sb = SBBRMI(builder(merge(train, (; x=[1., 3., 5., 7.]))))
        @test sb.data[:delta] ≈ [1., 3., 5., 7.] .- mean(train.age)
        @test_throws "delta" sb.model(; age=future.age)
    end
end
