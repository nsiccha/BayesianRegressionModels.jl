# Whole-array assignments over completed predictors. Run with
# julia --project=test test/rk_completed_vector_terms.jl [filter ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics: mean, std

module VectorTerms
using BayesianRegressionModels, Distributions
plain(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = cumsum(lx)
    mu ~ 1 + x
    y .~ Normal.(mu, 1.0)
end
scaled(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = cumsum(lx)
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
joined(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = vcat(lx[1:3], w[4:6])
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
short(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = vcat(lx[1:3], w[4:5])
    mu ~ 1 + center(x)
    y .~ Normal.(mu, 1.0)
end
mixed(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    u = log.(0.9 .- lx)
    v = cumsum(u)
    z = cumprod(lx) .+ lx_present
    mu ~ 1 + center(u) + standardize(v) + center(z)
    y .~ Normal.(mu, 1.0)
end
unaligned(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = vcat(lx[1:3], w[4:5])
    mu ~ 1 + x + w
    y .~ Normal.(mu, 1.0)
end
backwards(v) = reverse(cumsum(v))
cells(v) = [[x] for x in v]
nested(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    a = cells(lx)
    x = a[pos]
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
unordered(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = backwards(lx)
    mu ~ 1 + x
    y .~ Normal.(mu, 1.0)
end
ordered(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    a = backwards(lx)
    x = a[pos]
    mu ~ 1 + zscale(x)
    y .~ Normal.(mu, 1.0)
end
grouped(d) = @brm d begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = cumsum(lx)
    mu ~ 1 + center(x) & w + (0 + standardize(x) | g)
    sd(:, g) ~ Exponential(1)
    y .~ Normal.(mu, 1.0)
end
end
const VT = VectorTerms
const TRAIN = (; lx=[-0.4,0.6,0.3,missing,0.7,-0.1], y=[0.1,0.2,0.5,0.9,0.3,0.4])
const JOIN = (; TRAIN..., w=[0.3,0.9,1.4,0.8,1.9,0.6])
const FIVE = (; JOIN..., y=TRAIN.y[1:5], pos=[4,6,6,2,5])

function graph_value(rk, want, u=zeros(rk.model.layout.total))
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    value = Base.invokelatest(query, u)
    value isa Tuple ? only(value) : value
end
known(v) = Float64.(collect(skipmissing(v)))
scaled(x, fit) = (x .- mean(fit)) ./ std(fit)
prefix(d) = known(cumsum(d.lx))
at(names, key) = coordinate(names, Symbol(key))
concrete_inputs(rk) = all(v -> !(v isa AbstractArray) || isconcretetype(eltype(v)), rk_bound_data(rk))

@stestset "a cumulative predictor keeps the completion active" begin
    # The last two observed inputs do not give observed cumulative sums.
    fit = [-0.4, 0.2, 0.5]
    for builder in (VT.plain, VT.scaled)
        brmi = builder(TRAIN)
        rk, problem = consumer_problem(brmi)
        names = coordinate_names(rk.model.layout)
        @test length(names) == 3
        imis = at(names, "lx.y_mis.1")
        coef = [at(names, "pop_mu.beta_pop.$j") for j in 1:2]
        if builder === VT.scaled
            record = only(brm_transform_constants(rk))
            @test record.observed_only
            @test record.center ≈ 0.1
            @test record.scale ≈ 0.458257569495584
            sb = only(brm_transform_constants(SBBRMI(brmi; mod=@__MODULE__)))
            @test record.center ≈ sb.center && record.scale ≈ sb.scale
        end
        function oracle(u)
            lx = coalesce.(TRAIN.lx, u[imis])
            x = cumsum(lx)
            a, b = u[coef]
            mu = a .+ b .* (builder === VT.scaled ? scaled(x, fit) : x)
            sum(logpdf.(Normal(), lx)) + sum(logpdf.(Normal(), u[coef])) +
                sum(logpdf.(Normal.(mu, 1), TRAIN.y))
        end
        for entry in (0.15, 1.25)
            u = fill(0.35, length(names))
            u[imis] = entry
            check_consumer_point(problem, u, oracle)
            x = cumsum(coalesce.(TRAIN.lx, entry))
            @test graph_value(rk, :x, u) ≈ x
            if builder === VT.scaled
                @test graph_value(rk, :standardize_x, u) ≈ scaled(x, fit)
            end
        end
    end
end

@stestset "joined slices define a new sequence" begin
    @test_throws "mixes row axes of lengths 5 and 6" RKBRMI(VT.unaligned(JOIN))
    @test_throws "DimensionMismatch" begin
        rk = RKBRMI(VT.short(JOIN))
        likelihood = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :likelihood)
        likelihood(zeros(rk.model.layout.total))
    end
    # All selected entries are known, even though the source has a gap.
    for (builder, d) in ((VT.joined, JOIN), (VT.short, FIVE))
        brmi = builder(d)
        rk = check_rk_source_roundtrip(RKBRMI(brmi))
        expected = vcat(known(d.lx[1:3]), d.w[4:length(d.y)])
        @test graph_value(rk, :x) ≈ expected
        record = only(brm_transform_constants(rk))
        @test record.observed_only && record.center ≈ mean(expected)
        if builder === VT.joined
            @test record.center ≈ 0.6333333333 && record.scale ≈ 0.7501111029
            @test record.scale ≈ std(expected)
            @test graph_value(rk, :standardize_x) ≈ scaled(expected, expected)
        else
            @test graph_value(rk, :center_x) ≈ expected .- mean(expected)
        end
    end
    # Moving the gap inside the first slice omits just that output at fit.
    d = (; JOIN..., lx=[-0.4,missing,0.3,0.6,0.7,-0.1])
    rk = RKBRMI(VT.joined(d))
    fit = vcat([-0.4, 0.3], d.w[4:6])
    names = coordinate_names(rk.model.layout)
    for entry in (-0.5, 0.75)
        u = zeros(length(names))
        u[at(names, "lx.y_mis.1")] = entry
        x = vcat([-0.4, entry, 0.3], d.w[4:6])
        @test graph_value(rk, :standardize_x, u) ≈ scaled(x, fit)
    end
end

@stestset "a custom function takes the rows of its explicit index" begin
    # The helper and response happen to have the same length.
    @test_throws "explicit index" RKBRMI(VT.unordered(TRAIN))
    @test_throws "one real value per predictor row" RKBRMI(VT.nested(FIVE))
    @test_throws "BoundsError" RKBRMI(VT.ordered((; FIVE..., pos=[6,7,3,4,5])))
    rk = RKBRMI(VT.ordered(FIVE))
    expected = reverse(cumsum(coalesce.(FIVE.lx, 0.0)))[FIVE.pos]
    # The index repeats the first sum twice and reads one unknown sum.
    fit = [0.5, -0.4, -0.4, 0.2]
    record = only(brm_transform_constants(rk))
    @test record.center ≈ mean(fit) && record.scale ≈ std(fit)
    @test graph_value(rk, :zscale_x) ≈ scaled(expected, fit)
    new = (; FIVE..., pos=[4,5,4,6,2])
    replay = RKBRMI(VT.ordered(new), brm_fitted_state(rk))
    @test graph_value(replay, :zscale_x) ≈ scaled(reverse(cumsum(coalesce.(new.lx, 0.0)))[new.pos], fit)
end

@stestset "a pointwise and a whole-array term share a typed training input" begin
    # A user column and the generated presence mask would share a name.
    d = (; TRAIN..., lx_present=JOIN.w)
    rk = RKBRMI(VT.mixed(d))
    @test concrete_inputs(rk)
    lx = coalesce.(d.lx, 0.0)
    u = log.(0.9 .- lx)
    z = cumprod(lx) .+ d.lx_present
    @test graph_value(rk, :center_u) ≈ u .- mean(u[[1,2,3,5,6]])
    @test graph_value(rk, :standardize_v) ≈ scaled(cumsum(u), cumsum(u[1:3]))
    @test graph_value(rk, :center_z) ≈ z .- mean(z[1:3])
end

@stestset "fit and replay of completed vectors" begin
    rk = RKBRMI(VT.scaled(TRAIN))
    # A replay keeps the fit's missing rows, here row 4.
    new = (; lx=[0.6, -0.1, 0.5, missing, 0.2], y=TRAIN.y[1:5])
    x = cumsum(coalesce.(new.lx, 0.0))
    refit = reprocess(rk, new; freeze_constants=false)
    @test concrete_inputs(rk) && concrete_inputs(refit)
    @test graph_value(refit, :standardize_x) ≈ scaled(x, prefix(new))
    program(model) = BRM._rk_program_statements(BRM._rk_emit_ast(model.plan))
    @test program(rk) == program(refit)
    for replay in (reprocess(rk, new), RKBRMI(VT.scaled(new), brm_fitted_state(rk)))
        @test concrete_inputs(replay)
        @test graph_value(replay, :standardize_x) ≈ scaled(x, prefix(TRAIN))
        @test brm_transform_constants(replay) == brm_transform_constants(rk)
    end
    for lx in ([0.2, missing, 0.3, 0.5, 0.7, -0.1], [missing, 0.2, 0.3, 0.5, 0.7, -0.1])
        @test_throws "requires at least two training values" RKBRMI(VT.scaled((; TRAIN..., lx)))
    end
end

@stestset "a cumulative term in an interaction and a group slope" begin
    d = (; JOIN..., g=[1, 2, 1, 2, 1, 2])
    rk, problem = consumer_problem(VT.grouped(d))
    names = coordinate_names(rk.model.layout)
    imis, itau = at(names, "lx.y_mis.1"), at(names, "b_mu__g_g.tau.1")
    iz = [at(names, "b_mu__g_g.z.$j.1") for j in 1:2]
    coef = [at(names, "pop_mu.beta_pop.$j") for j in 1:2]
    function oracle(u)
        lx = coalesce.(d.lx, u[imis])
        x, fit = cumsum(lx), prefix(d)
        a, b = u[coef]
        tau = exp(u[itau])
        mu = a .+ b .* (x .- mean(fit)) .* d.w .+ tau .* u[iz][d.g] .* scaled(x, fit)
        sum(logpdf.(Normal(), lx)) + sum(logpdf.(Normal(), u[coef])) +
            sum(logpdf.(Normal(), u[iz])) + logpdf(Exponential(), tau) + u[itau] +
            sum(logpdf.(Normal.(mu, 1), d.y))
    end
    check_consumer_point(problem, collect(range(-0.3, 0.4; length=length(names))), oracle)
end
