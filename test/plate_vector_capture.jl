# Run: julia --project=test test/run.jl plate_vector_capture
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@testset "a cell reads its entry and the sum of the same vector" begin
    data = (; n4=4, y=[0.5, 1.0, 2.0, 3.0])
    model = @brm data begin
        v[1:n4] .~ Normal.(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(v[i] + sum(v), 1.0)
        end
    end
    rk, problem = consumer_problem(model)
    sb = SBBRMI(model; mod=@__MODULE__)
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(), "plate_vector_capture.stan"))
    transport = brm_coordinate_transport(rk, sb, String.(BridgeStan.param_unc_names(stan.model)))
    for v in (collect(range(-0.3, 0.4; length=4)), [1.0, -0.5, 0.25, -0.75])
        loc = v .+ sum(v)
        expected = sum(logpdf.(Normal(), v)) + sum(logpdf.(Normal.(loc, 1.0), data.y))
        residual = data.y .- loc
        # Every coordinate shifts its own mean once and all means once more.
        gradient = residual .+ sum(residual) .- v
        value, grad = LogDensityProblems.logdensity_and_gradient(problem, v)
        @test value ≈ expected atol=1e-12
        @test grad ≈ gradient atol=1e-12
        sv, sg = BridgeStan.log_density_gradient(stan.model, brm_rk_to_stan(transport, v);
            propto=false, jacobian=true)
        @test sv ≈ expected atol=1e-12
        @test brm_stan_to_rk(transport, sg) ≈ gradient atol=1e-12
    end
end

@testset "a cell reads its own predictor and another subject's predictor" begin
    data = (; subject=["a", "b", "c"], other=[2, 3, 1], y=[0.1, 0.2, 0.3])
    model = @brm data begin
        mu ~ 1 + (1 | subject)
        @plate for i in eachindex(y)
            y[i] ~ Normal(ifelse(mu[other[i]] > 10, mu[other[i]], mu[i]), 1)
        end
    end
    rk = check_rk_source_roundtrip(RKBRMI(model))
    source = sprint(Base.show_unquoted, BRM._rk_emit_ast(rk.plan).main)
    @test occursin(r"mu\[other\[\w+\]\]", source)
    plan = rk_bound_plan(rk)
    likelihood = prepare_query(rk.model, plan, :likelihood)
    predictor = prepare_query(rk.model, plan, (:mu,))
    names = coordinate_names(rk.model.layout)
    u = collect(range(-0.4, 0.4; length=length(names)))
    for intercept in (0.0, 11.0)
        u[coordinate(names, :mu_Intercept)] = intercept
        mu = predictor(u)
        @test all((mu .> 10) .== (intercept > 10))
        @test mu != mu[data.other]
        loc = [ifelse(mu[j] > 10, mu[j], mu[i]) for (i, j) in pairs(data.other)]
        @test likelihood(u) ≈ sum(logpdf.(Normal.(loc, 1), data.y)) atol=1e-12
    end
end

@testset "plate formals respect nested scopes and the range input" begin
    function lower(rhs)
        plate = :(@plate for i in eachindex(v)
            out[i] = $rhs
        end)
        cell = BRM._brm_plate_kernel(plate).args[3].args[2]
        only(first(cell.args).args), only(x for x in cell.args[2].args if !(x isa LineNumberNode))
    end
    # The generator's i indexes the whole v. Its other variable could
    # accidentally bind the name generated for the outer cell's slice.
    param, expr = lower(:(sum(v[i] for i in inds) + sum(v[i] + v_1 for v_1 in xs)))
    @test param ∉ (:v, :v_1)
    @test expr == :(sum(v[i] for i in inds) + sum($param + v_1 for v_1 in xs))
    # The lambda's v belongs to it. Only the slice outside reads the input.
    param, expr = lower(:(sum(v -> v[i], xs) + v[i]))
    @test param === :v
    @test BRM._brm_cell_value_refs!(Set{Symbol}(), expr, Set([param])) == Set([:xs])
end

# Snag `gmrf-cell-field-0112d4b3`: the slice `time[p]` was bound as `time_3`
# because the component selector `time` counted as a read of the whole column,
# and the cell field took that name: `gmrf_field_east_north_time_3_channel`.
@testset "a prior address names its slots and reads no value" begin
    formals(plate) = first(BRM._brm_plate_kernel(plate).args[3].args[2].args).args
    # A quoted `@plate` block cannot be a call argument, so each is bound first.
    selector = :(@plate for p in groups(unit)
        field ~ 0 + gmrf((east[p], north[p]), time[p], channel[p];
            mesh=(vertices=xy, cells=triangles))
        sd(field, gmrf((east[p], north[p]), time[p], channel[p])) ~ Exponential(1.0)
        length_scale(field, gmrf((east[p], north[p]), time[p], channel[p]), space) = 0.4
        length_scale(field, gmrf((east[p], north[p]), time[p], channel[p]), time) ~ LogNormal(0.7, 0.6)
        y[p] .~ Normal.(field, 0.2)
    end)
    @test issubset((:east, :north, :time, :channel, :y), formals(selector))
    # The law is a read: a slice beside a whole-vector read keeps them apart.
    whole = :(@plate for p in groups(unit)
        field ~ 0 + gmrf((east[p], north[p]), time[p]; mesh=(vertices=xy, cells=triangles))
        length_scale(field, gmrf((east[p], north[p]), time[p]), time) ~
            LogNormal(log(maximum(time)), 0.6)
        y[p] .~ Normal.(field, 0.2)
    end)
    params = formals(whole)
    @test issubset((:east, :north, :y), params) && :time ∉ params
end
