using Test, Statistics, Serialization, Random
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
        @test_throws string(block) rk_new_population_query(binder, join_design)
        @test_throws "retained margins" rk_new_population_keys(binder, 27)
        u = zeros(fit.model.layout.total)
        # Nonzero fitted effects make the conditional mean observable too.
        names = coordinate_names(fit.model.layout)
        for (i, name) in enumerate(names)
            occursin(".z.", string(name)) && (u[i] = 0.3)
        end
        # A nonunit fitted variance multiplier must scale the conditional
        # draw as well as the retained physical effect in a Student-t row.
        if builder === student_join
            u[only(findall(n -> endswith(string(n), ".w.2"), names))] = log(2.5)
        end
        variance = builder === student_join ? constrain(fit.model.layout, u)[block].w[2] : 1.0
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
        @test var(fresh[2, 2, :]) ≈ 2.56 * variance rtol=0.10
        multiplier = builder === student_join ? 8 / 6 : 1.0
        @test abs(mean(fresh[3, 1, :])) < 0.08
        @test var(fresh[3, 1, :]) ≈ multiplier rtol=0.12
        @test var(fresh[3, 2, :]) ≈ 4 * multiplier rtol=0.12
        @test cov(fresh[3, 1, :], fresh[3, 2, :]) ≈ 1.2 * multiplier rtol=0.15
        if builder === gaussian_join
            ext = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
            key = ext._rk_population_key(27, binder.level_inputs[block].columns, Symbol(block, ".b"))
            stream(i) = RK.random_fold(reinterpret(Int64, ext._rk_population_key(key, (i,), :row)), 1)
            @test fresh[2, 2, 1] ≈ 1.2 * old[2, 1] + 1.6 * RK.random_normal(stream(2), 0)
            @test fresh[3, :, 1] ≈ [1.0 0.0; 1.2 1.6] * RK.random_normals(stream(3), 0, 2)
        end
        a, b = joined_values(fit, binder, join_design, U, effects)
        @test a == fresh[[2, 1], 1, :]
        @test b == fresh[[2, 3, 3], 2, :]
        positions = [9, 2, 1]
        repeated = rk_new_population_effects(binder, join_design, U[:, positions];
            seed=27, draw_positions=positions)
        @test repeated[block] == fresh[:, :, positions]
        # A, B, C has the same size as A, B, D. The third label now
        # matches a fitted row, so its retained column must come from C.
        cached = binder.population.value.cache[]
        matched = (; left=join_design.left, right=["C", "B", "C"])
        again = rk_new_population_effects(binder, matched, U[:, positions];
            seed=27, draw_positions=positions)
        @test binder.population.value.cache[] === cached
        @test again[block][:, 1, :] == repeat(old[:, 1], 1, length(positions))
        @test again == rk_new_population_effects(
            rk_design_binder(fit; resample_groups=:right), matched, U[:, positions];
            seed=27, draw_positions=positions)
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

# The second physical margin mixes both standardized coordinates. Retaining
# z[:, 2] alone would change this margin when the first one is redrawn.
@stestset "Redrawing the first joined column preserves a correlated second margin" begin
    fit = RKBRMI(gaussian_join(join_train))
    binder = rk_design_binder(fit; resample_groups=:left)
    block = only(keys(binder.level_inputs))
    # Fitted levels A,B,C become B,C,D. B occurs in both design columns.
    design = (; left=["B", "D", "D"], right=["C", "B"], ya=zeros(3), yb=zeros(2))
    bound = rk_bound_data(fit)
    u = collect(range(-0.4, 0.8; length=fit.model.layout.total))
    read = RK.prepare(fit.model.spec; have=(:unconstrained, keys(bound)...), want=block, bound)
    old = unwrap_one(Base.invokelatest(read, u))
    U = repeat(reshape(u, :, 1), 1, 3000)
    effects = rk_new_population_effects(binder, design, U; seed=53)
    a, b = joined_values(fit, binder, design, U, effects)
    @test b == repeat(old[[3, 2], 2], 1, size(U, 2))
    @test a[2, :] == a[3, :]
    # sd(a)=1, sd(b)=2 and correlation 0.6 give a|b mean 0.3b and variance 0.64.
    @test abs(mean(a[1, :]) - 0.3 * old[2, 2]) < 0.08
    @test var(a[1, :]) ≈ 0.64 rtol=0.1
    @test abs(mean(a[2, :])) < 0.10
    @test var(a[2, :]) ≈ 1.0 rtol=0.1
end

@stestset "A saved Student-t block can retain its second physical column" begin
    fit = RKBRMI(student_join(join_train))
    binder = rk_design_binder(fit; resample_groups=:left)
    block = only(keys(binder.level_inputs))
    design = (; left=["D", "B", "D"], right=["B", "C"])
    U = randn(Xoshiro(4), fit.model.layout.total, 3) ./ 3
    read = prepare_query(fit.model, rk_bound_plan(fit), (block,))
    actual = rk_new_population_effects(binder, design, U; seed=28)[block]
    @test size(actual) == (3, 2, 3)
    # Fitted B,C become rows 1 and 2. Holding a standardized coordinate
    # would change the second physical effect when the first is redrawn.
    for j in axes(U, 2)
        old = unwrap_one(Base.invokelatest(read, U[:, j]))
        @test actual[1:2, 2, j] == old[[2, 3], 2]
    end
    # The right margin contributes its fitted B,C even if this schedule
    # only observes B. Changing the left margin from D to A changes the
    # joined levels from B,C,D to A,B,C without changing the query shape.
    shorter = (; left=design.left, right=["B"])
    @test rk_new_population_effects(binder, shorter, U; seed=28)[block] == actual
    @test rk_new_population_effects(binder, (; design.left), U; seed=28)[block] == actual
    changed = (; left=["A", "B", "A"], right=["B"])
    result = rk_new_population_effects(binder, changed, U; seed=28)[block]
    for j in axes(U, 2)
        old = unwrap_one(Base.invokelatest(read, U[:, j]))
        @test result[:, 2, j] == old[:, 2]
    end
    fresh = rk_design_binder(fit; resample_groups=:left)
    @test result == rk_new_population_effects(fresh, changed, U; seed=28)[block]
    subset = (; left=["B"], right=["B"], ya=zeros(1), yb=zeros(1))
    saved = RKBRMI(student_join(subset), brm_fitted_state(fit))
    other = rk_design_binder(saved; resample_groups=:left)
    J = [2, 1, 2]
    @test rk_new_population_effects(other, design, U[:, J]; seed=28,
        draw_positions=J)[block] == actual[:, :, J]
    @test rk_new_population_effects(other, (; design.left), U; seed=28)[block] == actual
end

@stestset "New sites and a partially retained Student-t block draw independently" begin
    mixed = @brm begin
        a ~ 0 + (1 | p | left) + (1 | site)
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
    train = merge(join_train, (; site=[1, 2]))
    fit = RKBRMI(mixed(train))
    design = (; left=["D","B","D"], right=["B","C"], site=[7,7,7])
    U = randn(Xoshiro(4), fit.model.layout.total, 3) ./ 3
    combined = rk_design_binder(fit; resample_groups=(:left, :site))
    partial = rk_design_binder(fit; resample_groups=:left)
    fresh = rk_design_binder(fit; resample_groups=:site)
    p = only(keys(partial.level_inputs))
    s = only(keys(fresh.level_inputs))
    actual = rk_new_population_effects(combined, design, U; seed=28)
    @test size(actual[p]) == (3, 2, 3)
    @test size(actual[s]) == (1, 1, 3)
    # Requesting both blocks at once leaves each stream unchanged.
    @test actual[p] == rk_new_population_effects(partial, design, U; seed=28)[p]
    @test actual[s] == rk_new_population_effects(fresh, design, U; seed=28)[s]
    read = prepare_query(fit.model, rk_bound_plan(fit), (p,))
    for j in axes(U, 2)
        old = unwrap_one(Base.invokelatest(read, U[:, j]))
        @test actual[p][1:2, 2, j] == old[[2, 3], 2]
    end
    changed = merge(design, (; site=[7,8,9]))
    resized = rk_new_population_effects(combined, changed, U; seed=28)
    @test size(resized[s]) == (3, 1, 3)
    @test resized[p] == actual[p]
    J = [2,1,2]
    @test rk_new_population_effects(combined, design, U[:,J]; seed=28, draw_positions=J) ==
        map(x -> x[:,:,J], actual)
end

# The group-only helper can be called without binding the whole design.
# It must still respect the other column when the scales come from R2D2M2.
@stestset "A partial redraw keeps the other effect with a shared R2D2M2 budget" begin
    budget = @brm begin
        a ~ 0 + (1 | p | left)
        b ~ 0 + (1 | p | right)
        sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=1.5)
        @plate for i in eachindex(ya)
            ya[i] ~ Normal(a[i], 1)
        end
        @plate for i in eachindex(yb)
            yb[i] ~ Normal(b[i], 1)
        end
    end
    fit = RKBRMI(budget(join_train))
    U = randn(Xoshiro(4), fit.model.layout.total, 3) ./ 3
    for (group, retained, old_rows, design) in (
            (:left, 2, [2,3], (; left=["D","B","D"], right=["B","C"], ya=zeros(3), yb=zeros(2))),
            (:right, 1, [1,2], (; left=["A","B"], right=["D","A","D"], ya=zeros(2), yb=zeros(3))))
        binder = rk_design_binder(fit; resample_groups=group)
        block = only(keys(binder.level_inputs))
        read = prepare_query(fit.model, rk_bound_plan(fit), (block,))
        effects = rk_new_population_effects(binder, design, U; seed=28)
        actual = effects[block]
        # The whole design binds too: each row reads its label's effect.
        a, b = joined_values(fit, binder, design, U, effects)
        labels = sort(unique([design.left; design.right]))
        rows(column) = indexin(column, labels)
        @test a ≈ actual[rows(design.left), 1, :]
        @test b ≈ actual[rows(design.right), 2, :]
        for j in axes(U, 2)
            old = unwrap_one(Base.invokelatest(read, U[:, j]))
            @test actual[1:2, retained, j] == old[old_rows, retained]
            @test actual[1:2, 3-retained, j] != old[old_rows, 3-retained]
        end
    end
end
