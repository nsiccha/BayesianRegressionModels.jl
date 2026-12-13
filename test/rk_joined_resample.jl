using Test, Statistics, Serialization
using BayesianRegressionModels, Distributions, ReactiveKernelsPPL
import ReactiveKernels as RK
Base.include(@__MODULE__, joinpath(@__DIR__, "testset_filter.jl"))

const gaussian_join = @brm begin
    a ~ 0 + (1 | p | left)
    b ~ 0 + (1 | p | right)
    sd(a, p) = 1.0
    sd(b, p) = 2.0
    cor(:, p) = [1.0 0.6; 0.6 1.0]
    @plate for i in eachindex(ya)
        ya[i] ~ Normal(a[i], 1)
    end
    @plate for i in eachindex(yb)
        yb[i] ~ Normal(b[i], 1)
    end
end
const student_join = @brm begin
    a ~ 0 + (1 | p | left)
    b ~ 0 + (1 | p | right)
    sd(a, p) = 1.0
    sd(b, p) = 2.0
    cor(:, p) = [1.0 0.6; 0.6 1.0]
    ranef(:, p) ~ TDist(8.0)
    @plate for i in eachindex(ya)
        ya[i] ~ Normal(a[i], 1)
    end
    @plate for i in eachindex(yb)
        yb[i] ~ Normal(b[i], 1)
    end
end
const sampled_join = @brm begin
    a ~ 0 + (1 | p | left)
    b ~ 0 + (1 | p | right)
    sd(a, p) = 1.0
    sd(b, p) = 2.0
    cor(:, p) ~ LKJCholesky(2, 2.0)
    ya .~ Normal.(a, 1)
    yb .~ Normal.(b, 1)
end
const join_train = (; left=["A", "B"], right=["B", "C"], ya=[0.1, 0.2], yb=[0.3, 0.4])
const join_design = (; left=["B", "A"], right=["B", "D", "D"], ya=zeros(2), yb=zeros(3))

unwrap_one(x) = x isa Tuple ? only(x) : x
function joined_values(fit, binder, data, U, effects)
    bound = binder(data)
    have = (:unconstrained, keys(effects)..., keys(bound)...)
    read = RK.vectorize(RK.prepare(fit.model.spec; have, want=(:a, :b), bound);
        batched=(:unconstrained, keys(effects)...))
    Base.invokelatest(read, U, values(effects)...)
end

@stestset "Partial joined redraws use the posterior correlation" begin
    fit = RKBRMI(sampled_join(join_train))
    binder = rk_design_binder(fit; resample_groups=[:right])
    block = only(keys(binder.level_inputs))
    u = fill(0.35, fit.model.layout.total)
    L = constrain(fit.model.layout, u)[block].L
    rho = (L * L')[1, 2]
    bound = rk_bound_data(fit)
    old = unwrap_one(Base.invokelatest(RK.prepare(fit.model.spec;
        have=(:unconstrained, keys(bound)...), want=block, bound), u))
    U = repeat(reshape(u, :, 1), 1, 3000)
    effects = rk_new_population_effects(binder, join_design, U; seed=91)[block]
    @test effects[1, 1, :] == fill(old[1, 1], 3000)
    @test effects[2, 1, :] == fill(old[2, 1], 3000)
    @test abs(mean(effects[2, 2, :]) - 2rho * old[2, 1]) < 0.1
    @test var(effects[2, 2, :]) ≈ 4 * (1-rho^2) rtol=0.1
end

@stestset "Joined RK population draws condition on retained margins" begin
    for builder in (gaussian_join, student_join)
        fit = RKBRMI(builder(join_train))
        binder = rk_design_binder(fit; resample_groups=[:right])
        block = only(keys(binder.level_inputs))
        u = zeros(fit.model.layout.total)
        # Nonzero fitted effects make the conditional mean observable too.
        names = coordinate_names(fit.model.layout)
        for (i, name) in enumerate(names)
            occursin(".z.", string(name)) && (u[i] = 0.3)
        end
        bound = rk_bound_data(fit)
        old = unwrap_one(Base.invokelatest(RK.prepare(fit.model.spec;
            have=(:unconstrained, keys(bound)...), want=block, bound), u))
        U = repeat(reshape(u, :, 1), 1, 3000)
        effects = rk_new_population_effects(binder, join_design, U; seed=27)
        fresh = effects[block] # level order A, B, D
        @test size(fresh) == (3, 2, 3000)
        @test fresh[1, 1, :] == fill(old[1, 1], 3000)
        @test fresh[2, 1, :] == fill(old[2, 1], 3000)
        @test abs(mean(fresh[2, 2, :]) - 1.2 * old[2, 1]) < 0.10
        @test var(fresh[2, 2, :]) ≈ 2.56 rtol=0.10
        multiplier = builder === student_join ? 8 / 6 : 1.0
        @test abs(mean(fresh[3, 1, :])) < 0.08
        @test var(fresh[3, 1, :]) ≈ multiplier rtol=0.12
        @test var(fresh[3, 2, :]) ≈ 4 * multiplier rtol=0.12
        @test cov(fresh[3, 1, :], fresh[3, 2, :]) ≈ 1.2 * multiplier rtol=0.15
        a, b = joined_values(fit, binder, join_design, U, effects)
        @test a == fresh[[2, 1], 1, :]
        @test b == fresh[[2, 3, 3], 2, :]
        positions = [9, 2, 1]
        repeated = rk_new_population_effects(binder, join_design, U[:, positions];
            seed=27, draw_positions=positions)
        @test repeated[block] == fresh[:, :, positions]
        @test_throws "freeze_constants=true" reprocess(fit, join_design;
            freeze_constants=false, resample_groups=[:right])

        io = IOBuffer()
        serialize(io, brm_fitted_state(fit)); seekstart(io)
        subset = (; left=["B"], right=["B"], ya=zeros(1), yb=zeros(1))
        saved = RKBRMI(builder(subset), deserialize(io))
        saved_binder = rk_design_binder(saved; resample_groups=[:right])
        saved_effects = rk_new_population_effects(saved_binder, join_design, U[:, 1:3]; seed=27)
        @test saved_effects[block] == fresh[:, :, 1:3]
        @test joined_values(saved, saved_binder, join_design, U[:, 1:3], saved_effects) ==
            (a[:, 1:3], b[:, 1:3])
        fewer = (; left=["B"], right=["B", "D"], ya=zeros(1), yb=zeros(2))
        fewer_effects = rk_new_population_effects(binder, fewer, U[:, 1:3]; seed=27)
        @test fewer_effects == saved_effects
        @test rk_new_population_effects(saved_binder, fewer, U[:, 1:3]; seed=27) == fewer_effects
        @test joined_values(saved, saved_binder, fewer, U[:, 1:3], fewer_effects) ==
            joined_values(fit, binder, fewer, U[:, 1:3], fewer_effects)
        empty_draws = rk_new_population_effects(binder, fewer, U[:, 1:0]; seed=27)
        @test size(empty_draws[block]) == (3, 2, 0)
        @test_throws "Z" binder((; left=["Z"], right=["Z"], ya=zeros(1), yb=zeros(1)))
    end
end

@stestset "Every joined column redraws jointly on disjoint new labels" begin
    fit = RKBRMI(gaussian_join(join_train))
    binder = rk_design_binder(fit; resample_groups=[:left, :right])
    design = (; left=["X"], right=["Y", "Y"], ya=zeros(1), yb=zeros(2))
    U = zeros(fit.model.layout.total, 3)
    effects = rk_new_population_effects(binder, design, U; seed=42)
    block = only(keys(effects))
    @test size(effects[block]) == (2, 2, 3)
    a, b = joined_values(fit, binder, design, U, effects)
    @test a == effects[block][[1], 1, :]
    @test b == effects[block][[2, 2], 2, :]
    @test_throws "shares no label" RKBRMI(gaussian_join(design))
end
