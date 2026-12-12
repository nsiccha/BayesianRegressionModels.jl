# Draw APIs reuse one trace per model, or the descriptor's existing trace.
# Count actual descriptor construction instead of asserting wall-clock limits.
using Test, Random
using BayesianRegressionModels, StanBlocks
using Distributions: Uniform
import BridgeStan

const BRM = BayesianRegressionModels

# Keep the emitted body readable by grouped-HSGP metadata, while observing
# every attempt to trace it. No method on a production model is replaced.
struct CountedProgram{M,B}
    original::M
    model::B
    mod::Module
    calls::Base.RefValue{Int}
end
function StanBlocks.stan_descriptor(p::CountedProgram)
    p.calls[] += 1
    StanBlocks.stan_descriptor(p.original)
end
function counted(d)
    p = d.plan
    model = CountedProgram(p.model, p.model.model, p.model.mod, Ref(0))
    plan = GenerativePlan(p.parent, model, p.data, p.preproc, p.declarations,
                         p.builder, p.cv_groups, p.held_out, p.bindings)
    descriptor = BRMDescriptor(d.id, d.name, d.formula, plan, d.stan,
        d.highlights, d.inputs, d.outputs, d.operations, d.columns,
        d.unpredictable, d.submodels, d.highlight_specs)
    (; plan, descriptor, calls=model.calls)
end

const DATA = (; x=repeat([-0.8, -0.2, 0.3, 0.9], 3),
    g=repeat([:a, :b, :c]; inner=4), h=repeat([1, 2], 6),
    y=[0.1, 0.2, -0.3, 0.5, 0.7, -0.2, 0.4, 0.1, -0.1, 0.8, 0.3, -0.4])
const BUILDER = @brm begin
    base ~ 1 + (1 | g)
    other ~ 0 + (1 | h)
    curve ~ 0 + hsgp(x; by=g, k=3, c=1.5)
    log(sd(curve, hsgp(x))) ~ 1 + (1 | g)
    location = base + curve + other
    y .~ Normal.(location, 1)
end

function compiled_names(sb)
    model = stan_instantiate(sb).model
    BridgeStan.param_unc_num(model) == 0 ? String[] : BridgeStan.param_unc_names(model)
end
fresh_rng() = MersenneTwister(83)

@testset "shared placement metadata: ordinary, grouped smooth and totals" begin
    for total_groups in ((), (:g,))
        fit = SBBRMI(BUILDER(DATA); mod=@__MODULE__, total_groups)
        target = reprocess(fit, merge(DATA, (; x=DATA.x .* 0.9)))
        df, dt = brm_descriptor(fit), brm_descriptor(target)
        names, target_names = compiled_names(fit), compiled_names(target)
        draws = randn(MersenneTwister(19), 4, length(names)) .* 0.2
        saved = copy(draws)
        f, t = counted(df), counted(dt)
        @test !isempty(ranef_blocks(df))
        @test !isempty(BRM._grouped_hsgp_blocks(df))
        @test isempty(total_effect_blocks(fit)) == isempty(total_groups)

        # Positive control: tracing the instrumented model is observable.
        @test BRM._traced_output_kinds(f.plan) == BRM._output_kinds(df.stan)
        @test f.calls[] == 1
        f.calls[] = 0
        moved = transport_draws(f.plan, t.plan, draws, names, target_names;
                                rng=fresh_rng())
        @test (f.calls[], t.calls[]) == (1, 1)
        @test moved == draws[:, indexin(target_names, names)]
        f.calls[] = t.calls[] = 0
        @test transport_draws(f.plan, f.plan, draws, names, names) == draws
        @test f.calls[] == 1

        # Every public input combination uses the same coordinate operation.
        for source in (fit, generative_plan(fit), f.descriptor),
            dest in (target, generative_plan(target), t.descriptor)
            f.calls[] = t.calls[] = 0
            @test transport_draws(source, dest, draws, names, target_names;
                                  rng=fresh_rng()) == moved
            @test (f.calls[], t.calls[]) == (0, 0)
        end
        f.calls[] = 0
        pop = population_draws(f.plan, draws, names; groups=:g, rng=fresh_rng())
        @test f.calls[] == 1
        f.calls[] = 0
        @test population_draws(f.descriptor, draws, names; groups=:g,
                               rng=fresh_rng()) == pop
        @test f.calls[] == 0
        @test pop != draws
        @test all(iszero, pop[:, BRM._grouped_hsgp_population_coordinates(
            BRM._grouped_hsgp_blocks(df), names)])
        if isempty(total_groups)
            zeroed = vec(ranef_coordinates(only(filter(b -> b.group === :g,
                ranef_blocks(df))), names))
            @test all(iszero, pop[:, zeroed])
        end
        @test draws == saved
        @test_throws "no random-effect block" population_draws(f.descriptor,
            draws, names; groups=:missing_group)
        @test_throws Exception transport_draws(f.descriptor, t.descriptor,
            draws[:, 1:end-1], names[1:end-1], target_names)
    end
end

@testset "generated targets and seeded centered resampling" begin
    builder = @brm begin
        mu ~ 1 + (1 | g)
        y .~ Normal.(mu, 1)
    end
    for total_groups in ((), (:g,))
        fit = SBBRMI(builder(DATA); mod=@__MODULE__, total_groups)
        target = isempty(total_groups) ? reprocess(fit, DATA; resample_groups=[:g]) :
            SBBRMI(builder(Base.structdiff(DATA, (; y=nothing))); mod=@__MODULE__,
                   total_groups)
        df, dt = brm_descriptor(fit), brm_descriptor(target)
        names, target_names = compiled_names(fit), compiled_names(target)
        draws = randn(MersenneTwister(7), 3, length(names)) .* 0.2
        f, t = counted(df), counted(dt)
        expected = transport_draws(fit, target, draws, names, target_names;
                                   rng=fresh_rng())
        @test transport_draws(f.descriptor, t.descriptor, draws, names,
                              target_names; rng=fresh_rng()) == expected
        @test (f.calls[], t.calls[]) == (0, 0)
        @test_throws "every random-effect block" population_draws(t.descriptor,
            expected, target_names; groups=:g)
    end

    bounded_builder = @brm begin
        mu ~ 1 + (1 | g)
        sd(mu, g) ~ Uniform(0.3, 4.7)
        y .~ Normal.(mu, 1)
    end
    for (replay_builder, options) in (
            (builder, (; centered_groups=[:g], total_groups=())),
            (builder, (; total_groups=(:g,))),
            (bounded_builder, (; centered_groups=[:g], total_groups=())))
        fit = SBBRMI(replay_builder(DATA); mod=@__MODULE__, options...)
        d = brm_descriptor(fit)
        names = compiled_names(fit)
        draws = randn(MersenneTwister(7), 3, length(names)) .* 0.2
        probe = counted(d)
        r1, r2 = fresh_rng(), fresh_rng()
        expected = transport_draws(fit, fit, draws, names, names; resample=:g, rng=r1)
        @test transport_draws(probe.plan, probe.plan, draws, names,
                              names; resample=:g, rng=fresh_rng()) == expected
        @test probe.calls[] == 1
        probe.calls[] = 0
        @test transport_draws(probe.descriptor, probe.descriptor, draws, names,
                              names; resample=:g, rng=r2) == expected
        @test rand(r1) == rand(r2)
        @test expected != draws
        @test probe.calls[] == 0
    end
end

@brm function member_curve(entry)
    shift ~ 0 + (1 | q | entry.g)
    smooth ~ 0 + hsgp(entry.x; by=entry.g, k=3, c=1.5)
    return sum(shift) + sum(smooth)
end

@testset "record-member ordinary and smooth effects share placement metadata" begin
    builder = @brm begin
        for entry in blocks
            readings[entry.id] ~ member_curve(entry)
        end
        y .~ Normal.(readings, 1)
    end
    data = (; blocks=[(; id=:a, DATA.x, DATA.g),
                       (; id=:b, x=DATA.x[1:8], g=DATA.g[1:8])], y=[0.1, -0.2])
    fit = SBBRMI(builder(data); mod=@__MODULE__)
    probe = counted(brm_descriptor(fit))
    names = compiled_names(fit)
    draws = randn(MersenneTwister(17), 3, length(names)) .* 0.2
    expected = population_draws(probe.plan, draws, names; groups=:g)
    @test probe.calls[] == 1
    probe.calls[] = 0
    @test population_draws(probe.descriptor, draws, names; groups=:g) == expected
    @test expected != draws
    @test probe.calls[] == 0
end

@testset "no grouped blocks need no trace" begin
    builder = @brm begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    fit = SBBRMI(builder((; y=[0.1, -0.3])); mod=@__MODULE__)
    probe = counted(brm_descriptor(fit))
    draws = reshape([0.3, -0.2], 2, 1)
    @test transport_draws(probe.plan, probe.plan, draws, ["mu"], ["mu"]) == draws
    @test probe.calls[] == 0
end
