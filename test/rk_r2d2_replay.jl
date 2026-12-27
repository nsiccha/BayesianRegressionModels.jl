# A frozen replay of an R2D2 budget keeps the fit's column variances, so the
# fit's draws keep their prior density and mean the same thing on other rows.
using Test, Random, Statistics, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL

include("testset_filter.jl")

const BRM = BayesianRegressionModels

const n = 24
const fit_rows = (; a=repeat(["s1", "s2", "s3", "s4"], 6), h=repeat([1, 2, 3], 8),
    c=repeat(["p", "q", "r", "q"], inner=6), x=[sin(1.3i) + 0.1i for i in 1:n],
    z=[cos(0.7i) for i in 1:n], y=[0.4sin(2.1i) for i in 1:n], w=[0.3cos(1.1i) for i in 1:n])
take(d, I) = map(v -> v[I], d)

# The group scales alone share the budget: it reads no column variance.
const group_scales = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | a)
    sd(:, p) ~ r2d2(reference_scale=sigma)
    y .~ Normal.(mu, sigma)
end
const factor_slopes = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 + factor(h) | p | a)
    sd(:, p) ~ r2d2(reference_scale=sigma)
    y .~ Normal.(mu, sigma)
end
# The budget also covers population coefficients, by their columns' variances.
const population = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + standardize(z) + x & z + factor(h) + c + (1 | p | a)
    sd(:, p) ~ r2d2(R2=Beta(1, 1), reference_scale=sigma, include=(:population, :contrasts))
    y .~ Normal.(mu, sigma)
end
# A changed reference codes a block of its own, `h__ref_3` for the column `h`.
const releveled = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + factor(h; ref=3) + factor(c; ref="q") + (1 | p | a)
    sd(:, p) ~ r2d2(R2=Beta(1, 1), reference_scale=sigma, include=(:population, :contrasts))
    y .~ Normal.(mu, sigma)
end
const two_predictors = @brm begin
    s1 ~ Exponential(1)
    s2 ~ Exponential(1)
    mu ~ 1 + x + (1 | p | a)
    nu ~ 1 + x + z + (1 | p | a)
    sd(:, p) ~ r2d2(R2=Beta(1, 1), include=(:population,))
    y .~ Normal.(mu, s1)
    w .~ Normal.(nu, s2)
end

layout(rk) = BRM._rk_layout_coordinate_names(rk)
point(rk) = randn(Xoshiro(3), length(layout(rk))) ./ 3
function value(rk, want, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    result = Base.invokelatest(query, u)
    result isa Tuple ? only(result) : result
end
replays(model, fit, state, rows) = (reprocess(fit, rows), RKBRMI(model(rows), state))

@stestset "a budget's replay has the fit's prior and predictions" begin
    # Rows 2:9 have other variances. The last three hold one row, or every
    # numeric column constant, or not every level of `h` and `c`.
    constant = merge(take(fit_rows, 1:6), (; x=fill(0.5, 6), z=fill(0.2, 6)))
    designs = [(1:n, fit_rows), (2:9, take(fit_rows, 2:9)), (3:3, take(fit_rows, 3:3)),
        (nothing, constant), ([1, 2, 4, 5, 7], take(fit_rows, [1, 2, 4, 5, 7]))]
    for (model, lost_levels) in ((group_scales, true), (population, true),
            (releveled, true), (two_predictors, true), (factor_slopes, false))
        fit = RKBRMI(model(fit_rows))
        state = brm_fitted_state(fit)
        u = point(fit)
        prior, mu = value(fit, :prior, u), value(fit, :mu, u)
        for (rows, design) in designs
            # A random factor slope needs every fitted level of its factor.
            lost_levels || rows === nothing || length(rows) in (n, 8) || continue
            for replay in replays(model, fit, state, design)
                @test layout(replay) == layout(fit)
                @test value(replay, :prior, u) == prior
                rows === nothing || @test value(replay, :mu, u) ≈ mu[rows] rtol = 1e-12
            end
        end
    end
end

@stestset "a budget's fitted variances" begin
    fit = RKBRMI(population(fit_rows))
    scaled = (fit_rows.z .- mean(fit_rows.z)) ./ std(fit_rows.z)
    expected = Dict(:x_fit_var => var(fit_rows.x), :standardize_z_fit_var => var(scaled))
    replay = reprocess(fit, take(fit_rows, 2:9))
    for rk in (fit, replay), (name, variance) in expected
        @test rk_bound_data(rk)[name] ≈ variance
    end
    state = brm_fitted_state(fit)
    @test keys(expected) ⊆ keys(state.fitted_reads)
    # The state holds the variances, and no column they were computed from.
    @test !any(name -> name in (:x_fit, :z_fit, :c_fit, :h_fit), keys(state.fitted_reads))
end

@stestset "a budget's replay redraws groups" begin
    for model in (group_scales, population)
        fit = RKBRMI(model(fit_rows))
        u = point(fit)
        design = merge(take(fit_rows, 2:5), (; a=["new", "s2", "new", "s1"]))
        binder = rk_design_binder(fit; resample_groups=[:a])
        bound = binder(design)
        effects = rk_new_population_effects(binder, design, reshape(u, :, 1); seed=5)
        block = only(keys(effects))
        read = ReactiveKernels.prepare(fit.model.spec;
            have=(:unconstrained, block, keys(bound)...), want=(:mu,), bound)
        mu(b) = (r = Base.invokelatest(read, u, b); r isa Tuple ? only(r) : r)
        drawn = effects[block][:, :, 1]
        # Without group effects the design's rows read the fit's coefficients.
        without = value(fit, :mu, u) .-
            [sum(value(fit, block, u)[parse(Int, a[2:end]), :] .* ((1, x)[1:size(drawn, 2)]))
             for (a, x) in zip(fit_rows.a, fit_rows.x)]
        codes = indexin(design.a, sort(unique(design.a)))
        @test mu(zero(drawn)) ≈ without[2:5] rtol = 1e-10
        @test mu(drawn) ≈ without[2:5] .+
            [sum(drawn[k, :] .* ((1, x)[1:size(drawn, 2)])) for (k, x) in zip(codes, design.x)]
    end
end

# Both budgets twin the columns they allocate by. A transformed column reads a
# fitted anchor, whose input is the fit-role copy already.
@stestset "a budget over a transformed column" begin
    d = take(fit_rows, 1:12)
    moments = (; m=mean(d.x), s=std(d.x))
    transformed = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + standardize(x) + center(z)
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5)
        y .~ Normal.(mu, sigma)
    end
    supplied = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + xs + zs
        effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5)
        y .~ Normal.(mu, sigma)
    end
    by_hand(d) = merge(d, (; xs=(d.x .- moments.m) ./ moments.s, zs=d.z .- mean(fit_rows.z[1:12])))
    fit, plain = RKBRMI(transformed(d)), RKBRMI(supplied(by_hand(d)))
    u = point(fit)
    @test length(layout(fit)) == length(layout(plain))
    for want in (:prior, :log_jacobian, :mu)
        @test value(fit, want, u) ≈ value(plain, want, u) rtol = 1e-12
    end
    design = take(fit_rows, 14:18)
    for replay in replays(transformed, fit, brm_fitted_state(fit), design)
        @test value(replay, :prior, u) == value(fit, :prior, u)
        @test value(replay, :mu, u) ≈ value(reprocess(plain, by_hand(design)), :mu, u) rtol = 1e-12
    end
end

# The name of a scaled random slope needs no scale of the replay's rows.
@stestset "a scaled random slope on one row" begin
    model = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + (1 + standardize(z) | a)
        y .~ Normal.(mu, sigma)
    end
    fit = RKBRMI(model(fit_rows))
    u = point(fit)
    for replay in replays(model, fit, brm_fitted_state(fit), take(fit_rows, 3:3))
        @test value(replay, :mu, u) ≈ value(fit, :mu, u)[3:3] rtol = 1e-12
    end
end

# Through 0.3.180 a joint budget computed its variances from the bound rows, so
# a state of such a fit holds none.
@stestset "a state without the budget's variances is refused" begin
    for model in (two_predictors, population)
        state = brm_fitted_state(RKBRMI(model(fit_rows)))
        program = mapreduce(vcat, state.program) do line
            line == "statement: x_fit_var = brm_covariate_var(x_fit)" || return [line]
            ["statement: mu_x_r2d2_centered = x .- sum(x) / length(x)",
                "statement: mu_x_r2d2_variance = " *
                "sum(mu_x_r2d2_centered .* mu_x_r2d2_centered) / (length(x) - 1)"]
        end
        @test program != state.program
        values, inputs = state.fitted.values, state.fitted.inputs
        kept = filter(name -> !endswith(string(name), "_var"), keys(values))
        read = filter(in(union((state.fitted_reads[name] for name in kept)...)), keys(inputs))
        fitted = ReactiveKernelsPPL.FrozenValues(NamedTuple{kept}(values),
            NamedTuple{read}(inputs))
        older = BRMFittedState((name === :program ? program : name === :fitted ? fitted :
            getfield(state, name) for name in fieldnames(BRMFittedState))...)
        @test_throws "export the state again" RKBRMI(model(fit_rows), older)
    end
end
