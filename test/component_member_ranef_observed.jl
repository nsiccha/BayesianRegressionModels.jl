module ObservedMemberRanefTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# A returned vector is read by an observation clause in another plate.
# Its local grouping is over readings, independently of the outer subjects.
@brm function reading(settings)
    unit = settings.unit
    reading_shift ~ 0 + (1 | unit)
    sd(reading_shift, unit) ~ Normal(0.0, settings.width)
    curve = settings.weight .* reading_shift
    @observe i prediction member begin
        settings.values[i] ~ Normal(member[settings.rows[i]] .+ prediction, 0.8)
    end
    return curve
end

const observed_panels = @brm begin
    shift ~ Normal(0, 1)
    for entry in records
        panels[entry.id] ~ reading(entry)
    end
    @plate for i in eachindex(anchor)
        prediction[i] = shift * anchor[i]
        observe(panels, i, prediction[i])
    end
end

# The explicit spelling that replaces the deprecated `@observe` clause.
@brm function explicit_reading(settings, prediction)
    unit = settings.unit
    reading_shift ~ 0 + (1 | unit)
    sd(reading_shift, unit) ~ Normal(0.0, settings.width)
    curve = settings.weight .* reading_shift
    @plate for i in eachindex(settings.values)
        settings.values[i] .~ Normal.(curve[settings.rows[i]] .+ prediction[i], 0.8)
    end
    return curve
end

const explicit_panels = @brm begin
    shift ~ Normal(0, 1)
    @plate for i in eachindex(anchor)
        prediction[i] = shift * anchor[i]
    end
    for entry in records
        panels[entry.id] ~ explicit_reading(entry, prediction)
    end
end

@stestset "Record members pair local effects returned to observation clauses" begin
    records = [(id=:b, unit=["r", "s", "t", "r"], width=0.8,
                weight=[0.1, 0.3, -0.5, 0.7], rows=[[1, 3], [2, 4]],
                values=[[0.2, -0.3], [0.1, 0.4]]),
               (id=:a, unit=["v", "u", "v"], width=1.3,
                weight=[-0.2, 0.4, 0.8], rows=[[2], [1, 3]],
                values=[[-0.1], [0.3, 0.5]])]
    @testset "$spelling" for (spelling, builder) in (("legacy", observed_panels), ("explicit", explicit_panels))
    m = builder((; records, anchor=[-0.4, 0.6]))
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "member-ranef-observed-" * spelling; mod=@__MODULE__).model
    rk, problem = consumer_problem(m)
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan))
    @test length(transport) == 8
    for u in (zeros(8), collect(range(-0.4, 0.35; length=8)), [0.3sin(i) for i in 1:8])
        v = brm_rk_point_to_stan(transport, u)
        @test brm_stan_point_to_rk(transport, v) ≈ u
        value, gradient = BridgeStan.log_density_gradient(stan, v; propto=false)
        rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test rk_value ≈ brm_stan_logdensity_to_rk(transport, u, value) atol=2e-10 rtol=2e-10
        @test rk_gradient ≈ brm_stan_gradient_to_rk(transport, u, gradient) atol=2e-9 rtol=2e-9
        @test brm_check_coordinate_transport(transport, rk, stan, u).max_error < 2e-10
    end
    end
end
end
