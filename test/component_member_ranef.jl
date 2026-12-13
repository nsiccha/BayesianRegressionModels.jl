module MemberRanefTest

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@brm function grouped(settings)
    unit = settings.unit
    shift ~ 0 + (1 | unit)
    sd(shift, unit) ~ Normal(0.0, settings.width)
    return sum(shift)
end

@brm function known_correlation(settings)
    unit = settings.unit
    shift ~ 1 + (1 | local_pair | unit)
    slope ~ 0 + (1 | local_pair | unit)
    effect(shift, Intercept) ~ Normal(0.0, 0.9)
    sd(shift, local_pair) ~ Normal(0.0, settings.width)
    sd(slope, local_pair) ~ Exponential(0.7)
    cor(:, local_pair) = [1.0 0.3; 0.3 1.0]
    return sum(shift .+ settings.x .* slope)
end

@brm function heavy_tailed(settings)
    unit = settings.unit
    shift ~ 0 + (1 | local_pair | unit)
    sd(shift, local_pair) = 0.8
    ranef(:, local_pair) ~ TDist(5)
    return sum(shift)
end

@brm function shared_and_local(settings)
    unit = settings.unit
    base ~ 1 + (1 | parentblock(:p) | settings.site)
    effect(base, Intercept) ~ Normal(0.0, 0.9)
    shift ~ 0 + (1 | unit)
    sd(shift, unit) ~ Normal(0.0, settings.width)
    return sum(base + shift)
end

const grouped_panels = @brm begin
    for entry in records
        panels[entry.id] ~ grouped(entry)
    end
    y .~ Normal.(panels, 1)
end

const correlated_panels = @brm begin
    for entry in records
        panels[entry.id] ~ known_correlation(entry)
    end
    y .~ Normal.(panels, 1)
end

const heavy_panels = @brm begin
    for entry in records
        panels[entry.id] ~ heavy_tailed(entry)
    end
    y .~ Normal.(panels, 1)
end

const shared_panels = @brm begin
    root ~ 0 + (1 | p | site)
    for entry in records
        panels[entry.id] ~ shared_and_local(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(panels, 1)
end

# Unequal level counts force segmented carriers. Reversed input keys and
# non-sorted labels distinguish member identity from row and storage order.
const records = [(id=:b, unit=["r", "s", "t", "r"],
                  site=["c", "d", "d", "c"], width=0.8, x=[0.1, 0.3, -0.5, 0.7]),
                 (id=:a, unit=["v", "u", "v"],
                  site=["d", "c", "d"], width=1.3, x=[-0.2, 0.4, 0.8])]

function check_members(builder, label, expected; extra=(;))
    m = builder((; records, y=[0.1, -0.2], extra...))
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "member-ranef-" * label; mod=@__MODULE__).model
    names = BridgeStan.param_unc_names(stan)
    rk, problem = consumer_problem(m)
    transport = brm_coordinate_transport(rk, sb, names)
    @test length(names) == length(transport.pairs) == expected
    @test sort(transport.permutation) == collect(1:expected)
    blocks = filter(p -> startswith(string(p.address.kind), "ranef_") &&
        haskey(p.address, :scope), transport.pairs)
    @test Set(p.address.scope for p in blocks) == Set(((:panels, :a), (:panels, :b)))
    for (key, levels) in ((:a, Set(["u", "v"])), (:b, Set(["r", "s", "t"])))
        @test Set(p.address.level for p in blocks if p.address.kind === :ranef_z &&
            p.address.scope == (:panels, key)) == levels
    end
    # Supplied names are addresses, not a required sorting order.
    reversed = brm_coordinate_transport(rk, sb, reverse(names))
    @test Dict(p.rk => p.stan for p in reversed.pairs) ==
        Dict(p.rk => p.stan for p in transport.pairs)
    for u in (zeros(expected), collect(range(-0.4, 0.35; length=expected)),
              [0.3sin(i) for i in 1:expected])
        v = brm_rk_point_to_stan(transport, u)
        @test brm_stan_point_to_rk(transport, v) ≈ u
        value, gradient = BridgeStan.log_density_gradient(stan, v; propto=false)
        rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test isfinite(rk_value) && all(isfinite, rk_gradient)
        @test rk_value ≈ brm_stan_logdensity_to_rk(transport, u, value) atol=2e-10 rtol=2e-10
        @test rk_gradient ≈ brm_stan_gradient_to_rk(transport, u, gradient) atol=2e-9 rtol=2e-9
        @test brm_check_coordinate_transport(transport, rk, stan, u).max_error < 2e-10
    end
    transport
end

@stestset "Record members pair their own random intercepts by key and level" begin
    check_members(grouped_panels, "plain", 7)
end

@stestset "Record members pair known-correlated margins and population coefficients" begin
    check_members(correlated_panels, "known-correlation", 16)
end

@stestset "Record members pair Student-t mixing weights with known scales" begin
    check_members(heavy_panels, "student", 10)
end

@stestset "Record members keep local effects beside their shared parent margins" begin
    check_members(shared_panels, "shared-and-local", 21;
        extra=(; site=["c", "d"], primary=[0.2, -0.3]))
end

end
