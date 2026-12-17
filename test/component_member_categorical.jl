module MemberCategoricalTest

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@brm function panel(settings)
    shade = settings.shade
    height ~ 1 + shade
    width ~ 1 + shade
    effect(height, Intercept) ~ Normal(0.0, 1.0)
    effect(width, Intercept) ~ Normal(0.0, 1.0)
    return sum(height .+ settings.x .* width)
end

const panels = @brm begin
    for entry in records
        sizes[entry.id] ~ panel(entry)
    end
    y .~ Normal.(sizes, 1)
end

function check_panels(records, label)
    m = panels((; records, y=fill(0.2, length(records))))
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "member-categorical-" * label; mod=@__MODULE__).model
    names = BridgeStan.param_unc_names(stan)
    rk, problem = consumer_problem(m)
    t = brm_coordinate_transport(rk, sb, names)
    @test sort(t.permutation) == collect(eachindex(names))
    reversed = brm_coordinate_transport(rk, sb, reverse(names))
    @test Dict(p.rk => p.stan for p in reversed.pairs) ==
        Dict(p.rk => p.stan for p in t.pairs)
    for u in (collect(range(-0.4, 0.35; length=length(names))),
              [0.3sin(i) for i in eachindex(names)])
        v = brm_rk_point_to_stan(t, u)
        @test brm_stan_point_to_rk(t, v) ≈ u
        @test brm_check_coordinate_transport(t, rk, stan, u).max_error < 2e-10
        value, gradient = BridgeStan.log_density_gradient(stan, v; propto=false, jacobian=true)
        rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test rk_value ≈ brm_stan_logdensity_to_rk(t, u, value) atol=2e-10 rtol=2e-10
        @test rk_gradient ≈ brm_stan_gradient_to_rk(t, u, gradient) atol=2e-9 rtol=2e-9
        # All coefficients are unconstrained, so the inverse gradient map
        # is the same permutation as the forward point map.
        @test brm_rk_to_stan(t, rk_gradient) ≈ gradient atol=2e-9 rtol=2e-9
    end
    t.pairs
end

function check_contrasts(records, label)
    contrasts = filter(p -> p.address.kind === :categorical, check_panels(records, label))
    expected = Set(((:sizes, r.id), predictor, level) for r in records
        for predictor in (:height, :width) for level in levels(r.shade)[2:end])
    @test Set((p.address.scope, p.address.predictor, p.address.level)
        for p in contrasts) == expected
    @test length(contrasts) == length(expected)
    contrasts
end

const binary = (id=:b, shade=categorical(["red", "blue", "red"]), x=[0.1, 0.3, -0.5])

@stestset "One record member with one free contrast on each predictor" begin
    contrasts = check_contrasts([binary], "binary")
    @test all(p -> p.rk_index == (1, 1), contrasts)
    @test all(p -> endswith(p.stan, "_beta.1"), contrasts)
end

@stestset "Record members use their own fitted contrast levels" begin
    # Key order differs from input order. The first member in key order
    # has two contrasts, the other only one, in each stacked Stan vector.
    other = (id=:a, shade=categorical(["tan", "gold", "pink", "tan"]), x=[0.4, -0.1, 0.6, 0.2])
    check_contrasts([binary, other], "segmented")
end

@stestset "A member's string indicators pair by shared design label" begin
    plain = merge(binary, (; shade=["red", "blue", "red"]))
    pairs = check_panels([plain], "indicators")
    @test all(p -> p.address.kind === :population && p.address.scope == (:sizes, :b), pairs)
    @test Set((p.address.predictor, p.address.coefficient) for p in pairs) ==
        Set((p, c) for p in (:height, :width) for c in (:Intercept, :shade_lvl_2))
end

end
