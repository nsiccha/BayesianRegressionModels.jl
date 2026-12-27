# Run before loading StanBlocks to exercise the stand-alone RK path.
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using CategoricalArrays: categorical
using Distributions: Normal, Exponential, logpdf
using Statistics: mean, std
import TreeArrays
const BRM = BayesianRegressionModels
const origin_calls = Ref(0)
function counted_origin(x)
    origin_calls[] += 1
    first(x)
end
@test !isnothing(Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt))
@test isnothing(Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt))

data = (; x=[-1.0, 0.0, 2.0, 3.0], y=[1.0, 1.4, 1.9, 2.1])
regression = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x
    effect(mu, x) ~ Normal(0, 2)
    y .~ Normal.(mu, sigma)
end
rk = RKBRMI(regression(data))
points = [(; mu=(; Intercept=0.25, x=1.5), sigma=0.5),
          (; mu=(; Intercept=2.0, x=-0.2), sigma=1.8)]
U = stack(p -> brm_start(rk, p), points)
draws = permutedims(U)
names_rk = coordinate_names(rk.model.layout)
perm = reverse(eachindex(names_rk))
ordered = draws[:, perm]
reversed_names = names_rk[perm]

@testset "RK reporting without Stan" begin
    @testset "joint densities on named unconstrained RK draws" begin
        inputs = brm_powerscale_inputs(rk, ordered, reversed_names)
        @test inputs.variables == Symbol.(reversed_names)
        @test inputs.descriptor.id == brm_descriptor(rk).id
        for (i, p) in enumerate(points)
            @test inputs.log_prior[i] ≈ logpdf(Normal(), p.mu.Intercept) +
                logpdf(Normal(0, 2), p.mu.x) + logpdf(Exponential(), p.sigma)
            @test inputs.log_lik[i] ≈ sum(logpdf(Normal(p.mu.Intercept + x*p.mu.x, p.sigma), y)
                for (x,y) in zip(data.x, data.y))
        end
        # A matrix with a foreign layout cannot establish the model's density.
        @test_throws ArgumentError brm_powerscale_inputs(rk, draws, [:wrong, :names, :here])
    end

    @testset "conditional predictions and interventions" begin
        grid = brm_prediction_grid(rk; focal=Dict(:x => [-1.0, 2.0, 3.0]))
        result = brm_conditional_draws(rk, draws, grid)
        @test result.draws ≈ [p.mu.Intercept + x*p.mu.x for p in points, x in grid.x]
        @test result.response === :y && result.logical === :mu
        @test result.problem === nothing
        labelled = brm_conditional_tree(rk, draws, grid; focal=:x)
        @test parent(labelled.draws) == result.draws
        @test brm_contrast_draws(result; by=:x, pairs=:sequential).draws ≈ diff(result.draws; dims=2)
        @test brm_slope_draws(rk, draws, grid; wrt=:x).draws ≈
            [p.mu.x for p in points, x in grid.x]
        predictive(seed) = brm_conditional_draws(rk, draws, grid; target=:predictive, seed).draws
        @test predictive(31) == predictive(31) != predictive(18)
        @test size(predictive(31)) == size(result.draws)
        omitted = term_draws(rk, ordered, reversed_names; predictor=:mu, term=:x)
        @test brm_conditional_draws(rk, omitted[:, perm], grid).draws ≈
            [p.mu.Intercept for p in points, x in grid.x]
        fixed = parameter_draws(rk, ordered, reversed_names; parameter=:sigma, to=1.4)
        @test rk_restore_draws(rk, permutedims(fixed[:, perm])).sigma ≈ fill(1.4, 2)
        @test brm_conditional_draws(rk, fixed[:,perm], grid; target=:predictive, seed=31).draws != predictive(31)
        @test draws[:, perm] == ordered
        # Only sampled terms and parameters can be changed. A truncated row
        # cannot represent a draw on the fitted grid.
        @test_throws ArgumentError term_draws(rk, draws, names_rk; predictor=:mu, term=:unknown)
        @test_throws ArgumentError parameter_draws(rk, draws, names_rk; parameter=:mu, to=0)
        @test_throws DimensionMismatch brm_conditional_draws(rk, draws[:, 2:end], grid)
    end

    @testset "a vector intervention reaches every element" begin
        vector = @brm begin
            beta[1:n] .~ Normal.(0, 1)
            y .~ Normal.(sum(beta), 1)
        end
        model = RKBRMI(vector((; n=2, y=data.y)))
        labels = coordinate_names(model.model.layout)
        @test parameter_draws(model, zeros(3,2), labels; parameter=:beta, to=2.0) == fill(2.0,3,2)
    end

    @testset "new rows use the fitted transform" begin
        scaled = @brm begin
            mu ~ 0 + zscale(x)
            y .~ Normal.(mu, 1)
        end
        model = RKBRMI(scaled(data))
        grid = brm_prediction_grid(model; focal=Dict(:x => [5.0, 8.0]))
        got = brm_conditional_draws(model, ones(1,1), grid)
        @test vec(got.draws) ≈ (grid.x .- mean(data.x)) ./ std(data.x)
    end

    @testset "grouped draws retain the fit's level and margin order" begin
        grouped = @brm begin
            mu ~ 1 + x + (1 + x | p | g)
            y .~ Normal.(mu, 1)
        end
        model = RKBRMI(grouped(merge(data, (; g=["b", "a", "a", "b"]))))
        labels = coordinate_names(model.model.layout)
        u = reshape(collect(1.0:2 * length(labels)), :, 2) ./ 20
        a = only(brm_ranef_draws(model, permutedims(u), labels; id=:p))
        b = only(brm_ranef_draws(model, rk_restore_draws(model, u); group=:g))
        @test a.effects == b.effects
        tree = brm_ranef_tree(model, permutedims(u), labels; id=:p)
        @test parent(only(parent(tree)).effects) == a.effects
        @test size(a.effects) == (2,2,2)
        @test Set(a.levels) == Set(["a", "b"])
        @test [m.coefficient for m in a.margins] == [:Intercept, :x]
        # Missing block filters must not return an apparently valid empty result.
        @test_throws ArgumentError brm_ranef_draws(model, permutedims(u), labels; id=:missing)
    end

    @testset "population coefficients by name" begin
        a = brm_population_effect_draws(rk, ordered, reversed_names, :mu)
        @test a.coefficients == [:Intercept, :x]
        @test a.draws ≈ [p.mu[c] for p in points, c in a.coefficients]
        @test brm_population_effect_draws(rk, rk_restore_draws(rk, U), :mu;
            coefficient=:x).draws ≈ a.draws[:, 2:2]
        # A link, an intercept alone, a factor and a predictor without
        # coefficients.
        rows = merge(data, (; g=["a", "c", "b", "a"], z=[1.0, 2.0, 0.0, 1.0],
            c=[1, 3, 2, 1], t=[1.0, 2.0, 3.0, 4.0]))
        model = RKBRMI((@brm begin
            log(sigma) ~ 1
            mu ~ 1 + x + g
            log(tau) ~ 0 + (1 | g)
            y .~ Normal.(mu, sigma .+ tau)
        end)(rows))
        start = brm_start(model, (; sigma=(; Intercept=-0.7), mu=(; Intercept=0.25, x=1.5)))
        restored = rk_restore_draws(model, reshape(start, :, 1))
        s = brm_population_effect_draws(model, restored, :sigma)
        @test s.coefficients == [:Intercept] && s.draws ≈ [-0.7;;]
        @test s.link === log && s.inverse_link === exp
        m = brm_population_effect_draws(model, restored, :mu)
        @test m.coefficients[1:2] == [:Intercept, :x] && m.draws[1, 1:2] ≈ [0.25, 1.5]
        @test length(m.coefficients) == 4
        @test m.columns[1:2] == [(; coefficient=c, term=c, level=nothing,
                                    reference_level=nothing) for c in (:Intercept, :x)]
        @test [c.level for c in m.columns] == [nothing, nothing, "b", "c"]
        @test [c.reference_level for c in m.columns] == [nothing, nothing, "a", "a"]
        @test brm_population_effect_draws(model, restored, :mu; coefficient=:g).coefficients ==
            m.coefficients[3:4]
        @test isempty(brm_population_effect_draws(model, restored, :tau).coefficients)
        @test isempty(brm_population_effect_draws(model, restored, :tau).columns)
        @test_throws "`z` is no population coefficient of `mu`" brm_population_effect_draws(
            model, restored, :mu; coefficient=:z)
        @test_throws "no linear predictor `nu`" brm_population_effect_draws(model, restored, :nu)
        # Coefficients the program computes: a horseshoe's are products of its
        # scales, with a ratio of the two global ones. They give `mu` back.
        shrunk = RKBRMI((@brm begin
            mu ~ 1 + x + z
            effect(mu, x) ~ Horseshoe(; global_scale=0.5)
            effect(mu, z) ~ Horseshoe(; global_scale=2.0)
            y .~ Normal.(mu, 1)
        end)(rows))
        u = reshape(collect(0.1:0.1:0.1 * shrunk.model.layout.total), :, 1)
        b = brm_population_effect_draws(shrunk, rk_restore_draws(shrunk, u), :mu)
        @test b.coefficients == [:Intercept, :x, :z]
        @test vec(b.draws * [ones(4) rows.x rows.z]') ≈ only(rk_draw_values(shrunk, u, (:mu,)).mu)
        # Terms with a coefficient of their own, and columns made from the data:
        # the draws have the names of `popcoefnames`, read without StanBlocks.
        for (builder, names) in (
                (@brm(begin mu ~ 1 + x + mo(c); y .~ Normal.(mu, 1) end), [:Intercept, :x, :mo_c]),
                (@brm(begin
                    diet = c .+ 0
                    kind = copy(g)
                    mu ~ 1 + mo(diet) + x + kind
                    y .~ Normal.(mu, 1)
                end), [:Intercept, :mo_diet, :x, :kind_lvl_2, :kind_lvl_3]),
                (@brm(begin mu ~ 1 + ar(t); y .~ Normal.(mu, 1) end), [:Intercept, :ar_t]),
                (@brm(begin mu ~ 1 + me(x, 0.5); y .~ Normal.(mu, 1) end), [:Intercept, :me_x]),
                (@brm(begin mu ~ 1 + zscale(x) + log(t) + x & z + g; y .~ Normal.(mu, 1) end),
                 [:Intercept, :zscale_x, :log_t, :int_x_x_z, :g_lvl_2, :g_lvl_3]))
            fit = RKBRMI(builder(rows))
            u = reshape(collect(0.1:0.1:0.1 * fit.model.layout.total), :, 1)
            @test popcoefnames(brm_source(fit), :mu) == names
            @test brm_population_effect_draws(fit, rk_restore_draws(fit, u), :mu).coefficients == names
        end

        calibrated = RKBRMI((@brm begin
            origin = constant(counted_origin(x))
            adjusted = x .- origin
            mu ~ 1 + adjusted
            y .~ Normal.(mu, 1)
        end)(rows))
        restored = rk_restore_draws(calibrated, zeros(calibrated.model.layout.total, 1))
        calls = origin_calls[]
        @test brm_population_effect_draws(calibrated, restored, :mu).coefficients ==
            [:Intercept, :adjusted]
        @test origin_calls[] == calls
    end

    @testset "fitted categories of population draw columns" begin
        g = ["z", "a", "b", "a"]
        cells = @brm begin
            mu ~ 0 + g
            log(sigma) ~ 0 + g
            y .~ Normal.(mu, sigma)
        end
        contrasts = @brm begin
            mu ~ 1 + factor(g; ref="z")
            log(sigma) ~ 1 + factor(g; ref="z")
            y .~ Normal.(mu, sigma)
        end
        # The same ordinal names identify different categories in the two fits.
        names = [:g_lvl_1, :g_lvl_2, :g_lvl_3]
        for (build, values, levels, reference, expected) in (
                (cells, g, ["a", "b", "z"], nothing, names),
                (cells, categorical(g; levels=["z", "b", "a"]), ["z", "b", "a"], nothing, names),
                (cells, categorical([3, 1, 2, 1]; levels=[2, 3, 1]), [2, 3, 1], nothing, names),
                (contrasts, g, ["b", "a"], "z", [:g__ref_z_lvl_2, :g__ref_z_lvl_3]))
            fit = RKBRMI(build((; g=values, data.y)))
            labels = coordinate_names(fit.model.layout)
            u = reshape(collect(1.0:2 * length(labels)), :, 2) ./ 20
            restored = rk_restore_draws(fit, u)
            predictions = rk_draw_values(fit, u, (:mu, :sigma))
            for key in (:mu, :sigma)
                r = brm_population_effect_draws(fit, restored, key; coefficient=:g)
                @test r == brm_population_effect_draws(fit, permutedims(u[end:-1:1, :]),
                    reverse(labels), key; coefficient=:g)
                @test r.coefficients == expected
                @test r.columns == [(; coefficient=c, term=:g, level=l, reference_level=reference)
                                    for (c, l) in zip(expected, levels)]
                @test all(c -> c.level isa eltype(levels), r.columns)
                @test r.link === (key === :mu ? identity : log)
                @test r.inverse_link === (key === :mu ? identity : exp)
                for (i, c) in enumerate(r.columns)
                    single = brm_population_effect_draws(fit, restored, key; coefficient=c.coefficient)
                    @test only(single.columns) == c
                    @test single.draws == r.draws[:, i:i]
                end
                # Check the join against the model's row predictions independently
                # of the ordering or spelling of its coefficient names.
                for (d, prediction) in enumerate(predictions[key])
                    rows = r.link.(prediction)
                    baseline = isnothing(reference) ? 0.0 : rows[findfirst(==(reference), values)]
                    for j in eachindex(values)
                        values[j] == reference && continue
                        i = only(findall(c -> c.level == values[j], r.columns))
                        @test r.draws[d, i] ≈ rows[j] - baseline
                    end
                end
            end
        end
    end

    # A name needs no prior, so it needs no StanBlocks: every other term that can
    # stand alone in a formula, also the ones RKBRMI does not build.
    @testset "coefficient names of every term without Stan" begin
        rows = (; x=[-1.0, 0.0, 2.0, 3.0], z=[1.0, 2.0, 0.0, 1.0], t=[1.0, 2.0, 3.0, 4.0],
            y=[1.0, 1.4, 1.9, 2.1], c=[1, 3, 2, 1], g=["a", "c", "b", "a"], site=["p", "q", "p", "q"],
            X=[1.0 2.0; 0.0 1.0; 3.0 1.0; 1.0 1.0], at=[1, 2, 2, 1], w=[1.0, missing, 0.5, 2.0],
            conc=[0.7, 0.25, 1.2, 0.4], lloq=[0.25, 0.25, 0.4, 0.4], from=[1, 2], to=[2, 3])
        for (builder, names) in (
                (@brm(begin mu ~ 1 + interval_censored(conc; upper=lloq); y .~ Normal.(mu, 1) end),
                 [:Intercept, :conc]),
                (@brm(begin mu ~ 0 + standardize(x) + center(z) + x^2 + protect(x * z) + x[at]
                            y .~ Normal.(mu, 1) end),
                 [:standardize_x, :center_z, :x_pow_2, :protect_x_times_z, :x_at]),
                (@brm(begin mu ~ 1 + X + factor(c) + x * z; y .~ Normal.(mu, 1) end),
                 [:Intercept, :X_col_1, :X_col_2, :x, :z, :int_x_x_z]),
                (@brm(begin mi(w) .~ Normal.(0, 1); mu ~ 1 + w + center(w) + w & z
                            y .~ Normal.(mu, 1) end),
                 [:Intercept, :w, :center_w, :int_w_x_z]),
                # These have no population coefficient.
                (@brm(begin mu ~ 1 + offset(z) + mo1(c) + s(x) + t2(x, z) + gp(x) +
                                 hsgp(x; k=3) + hsgp(z; k=3, by=site)
                            y .~ Normal.(mu, 1) end), [:Intercept]),
                (@brm(begin mu ~ 1 + dar(t) + rw(t) + cdar(t; by=site) + car(c; edges=(from, to))
                            y .~ Normal.(mu, 1) end), [:Intercept]))
            @test popcoefnames(builder(rows), :mu) == names
        end
        block = @brm begin
            mu ~ 1 + (1 + x + mo(c) + me(z, 0.5) + ar(t) | p | site)
            y .~ Normal.(mu, 1)
        end
        @test [m.coefficient for m in ranefcoefnames(block(rows), :p)] ==
            [:Intercept, :x, :mo_c, :me_z, :ar_t]
        # The refusal is the formula's own, not a missing method.
        product = @brm begin
            mu ~ 1 + mo(c) & z
            y .~ Normal.(mu, 1)
        end
        @test_throws "`mo(...)` is parameter-owning" popcoefnames(product(rows), :mu)
    end

    @testset "whole categorical block and HSGP basis weights" begin
        factor_model = @brm begin
            mu ~ 1 + g
            y .~ Normal.(mu, 1)
        end
        model = RKBRMI(factor_model(merge(data, (; g=["a","c","b","a"]))))
        labels = coordinate_names(model.model.layout)
        changed = term_draws(model, ones(2,length(labels)), labels; predictor=:mu, term=:g)
        @test vec(sum(changed; dims=2)) == [1,1]
        description = brm_description(model)
        @test Set(p.source.level for p in description.priors if haskey(p.source, :level)) == Set(["b","c"])

        smooth = @brm begin
            mu ~ 1 + hsgp(x; k=3)
            y .~ Normal.(mu, 1)
        end
        model = RKBRMI(smooth(data))
        labels = coordinate_names(model.model.layout)
        changed = term_draws(model, ones(2,length(labels)), labels; predictor=:mu, term=:hsgp_x)
        @test count(iszero, changed[1,:]) == 3
        @test all(v -> v ≈ ones(length(data.x)), rk_draw_values(model, permutedims(changed), (:mu,)).mu)
        # The report lists the HSGP's own parameters beside the intercept.
        description = brm_description(model)
        @test description.complete
        @test [p.id for p in description.priors] == [(:population, :mu, :Intercept),
            ((:parameter, :hsgp_x, name) for name in (:rho_iso, :sigma, :beta_raw))...]
        @test !occursin("_BRMD", brm_description_markdown(description))
    end

    @testset "scientific description without Stan" begin
        description = brm_description(rk; labels=Dict(:x => "dose"),
            prior_anchors=Dict((:population,:mu,:x) => "dose-prior"))
        @test description.complete
        @test !isempty(brm_description_markdown(description))
        seen = Ref(false)
        hook(c) = (seen[] = true; nothing)
        @test brm_description(rk; hooks=(Normal=>hook,)).complete
        @test seen[]
        @test description.model_id == brm_descriptor(rk).id
        @test any(n -> n.name === :x && n.meaning == "dose", description.notation)
        @test only(p for p in description.priors if p.id == (:population,:mu,:x)).anchor == "dose-prior"
        @test brm_description(rk; texts=description_texts(:de)).prose != description.prose
    end
    @test isnothing(Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt))
end
