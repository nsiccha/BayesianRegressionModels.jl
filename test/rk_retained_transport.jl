# Public controls for attaching transport to the artifact route's exact build.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@stestset "parameterization metadata before Stan compilation" begin
    brmi = @brm (; subject=[1,2,1,2], y=[0.2,-0.1,0.4,0.3]) begin
        mu ~ 1 + (1 | subject)
        y .~ Normal.(mu,1)
    end
    ordinary = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    centered = SBBRMI(brmi; mod=@__MODULE__, total_groups=(),
        centered_groups=[:subject])
    total = SBBRMI(brmi; mod=@__MODULE__, total_groups=:auto)
    @test isempty(total_effect_blocks(ordinary))
    @test isempty(total_effect_blocks(centered))
    @test !isempty(total_effect_blocks(total))
    ordinary_blocks = ranef_blocks(ordinary)
    centered_blocks = ranef_blocks(centered)
    @test !isempty(ordinary_blocks)
    @test all(b -> b.noncentered && !b.generated, ordinary_blocks)
    @test length(centered_blocks) == 1
    @test only(centered_blocks).group === :subject
    @test !only(centered_blocks).noncentered
    @test !only(centered_blocks).generated
end

@stestset "fit artifact pairs a shared subject block with Stan when a response is absent" begin
    data = (; subject=repeat(1:4; inner=3), x=Float64.(1:12) ./ 6, y=sin.(1:12))
    model = @brm begin
        sigma ~ Exponential(1)
        sigma2 ~ Exponential(1)
        mu ~ 1 + x + (1 | p | subject)
        nu ~ 1 + (1 | p | subject)
        @plate for i in eachindex(mu)
            y[i] ~ Normal(mu[i], sigma)
            z[i] ~ Normal(nu[i], sigma2)
        end
    end
    for (case_id, rows) in (("absent", data), ("observed", merge(data, (; z=cos.(1:12)))))
        brmi = model(rows)
        fit = RKBRMI(brmi)
        artifact = BRM.emit_rk_artifact(fit; case_id)
        @test artifact.plan === fit.plan
        saved = mktempdir() do dir
            BRM.read_rk_artifact(BRM.write_rk_artifact(joinpath(dir, "fit.jls"), artifact))
        end
        bound = rk_translate_artifact(saved)
        built = build_kernel(bound)
        replay = RKBRMI(brmi, saved.plan, built)
        @test coordinate_names(built.layout) == coordinate_names(fit.model.layout)
        @test built.layout.total == (case_id == "absent" ? 8 : 16)
        direct = prepare_query(fit.model, rk_bound_plan(fit), :sampler)
        restored = prepare_query(built, bound, :sampler)
        for u in (zeros(built.layout.total), collect(range(-0.43, 0.51; length=built.layout.total)))
            @test isfinite(restored(u))
            @test restored(u) == direct(u)
        end
        case_id == "absent" || continue
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
        stan = build_stan(sb, "artifact-absent-response")
        names = BridgeStan.param_unc_names(stan.model)
        t = brm_coordinate_transport(replay, sb, names)
        @test length(t) == length(names) == 8
        for u in (zeros(8), collect(range(-0.43, 0.51; length=8)))
            @test brm_check_coordinate_transport(t, replay, stan.model, u).max_error <= 1e-12
            value = BridgeStan.log_density(stan.model, brm_rk_point_to_stan(t, u);
                propto=false, jacobian=true)
            @test restored(u) ≈ brm_stan_logdensity_to_rk(t, u, value) atol=2e-11 rtol=2e-11
        end

        # Source capture still precedes activity analysis with RK loaded.
        source = BRM.emit_rk_artifact(brmi; case_id)
        whole = build_kernel(rk_translate_artifact(source))
        @test whole.layout.total == 14
        err = try
            brm_coordinate_transport(RKBRMI(brmi, source.plan, whole), sb, names)
            nothing
        catch e
            e
        end
        @test err isa BRMCoordinateTransportError
        @test err.reason === :parameterization_mismatch
        @test occursin("2 RK and 1 SB margins", sprint(showerror, err))
    end
end

@stestset "retained build coordinate transport, with and without a held-out response" begin
    data = (; subject=[2,1,3,2,1,3], x=[-0.7,0.2,0.6,-0.1,0.9,0.4],
        y=[0.2,-0.1,0.4,0.5,-0.3,0.1], y2=[-0.2,0.3,0.1,-0.4,0.6,0.2])
    brmi = @brm data begin
        mu ~ 1 + x + (1 + x | effect | subject)
        eta ~ 1 + (1 | subject)
        sigma ~ Exponential(0.7)
        y .~ Normal.(mu, sigma)
        y2 .~ Normal.(eta, sigma)
    end
    saved_data = deepcopy(data)
    artifact = BRM.emit_rk_artifact(brmi; case_id="retained-transport")
    bound = rk_translate_artifact(artifact)
    built = build_kernel(bound)
    fit = RKBRMI(brmi, artifact.plan, built)
    @test parent(fit) === brmi
    @test fit.plan === artifact.plan
    @test fit.model === built
    for held_out in ((), :y2)
        println("Retained transport, Stan held_out=", repr(held_out)); flush(stdout)
        scored = held_out === ()
        # A design without y2 still uses the retained kernel and the fit's
        # coordinates. Compare values with the corresponding Stan CV program.
        rk = scored ? fit : reprocess(fit, (; data.subject, data.x, data.y))
        native = scored ? prepare_query(built, bound, :sampler) : nothing
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=(), held_out)
        stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(),
            "brm-coordinate-transport", "retained-$(held_out === () ? "all" : "y2").stan"))
        println("Retained RK and compiled Stan ready"); flush(stdout)
        transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
        @test sort(transport.permutation) == collect(1:built.layout.total)
        @test length(transport.correlations) == 1
        u0 = zeros(built.layout.total)
        query = scored ? prepare_sampler(built, bound, u0;
            backend=AutoEnzyme(; mode=Enzyme.Reverse)) : nothing
        for u in (u0, collect(range(-0.43,0.51; length=length(u0))),
                [0.37sin(i) for i in eachindex(u0)])
            saved = copy(u)
            checked = brm_check_coordinate_transport(transport, rk, stan.model, u)
            @test keys(checked) == (:pairs, :factors, :simplexes, :centered, :completions, :fields, :max_error)
            @test checked.pairs == count(p -> p.relation !== :cholesky, transport.pairs)
            @test checked.factors == 1
            @test checked.max_error <= 1e-12
            if scored
                before = Base.invokelatest(native, u)
                gradient = similar(u)
                value, _ = sampler_value_and_gradient!(query, gradient, u)
                stan_u = brm_rk_to_stan(transport, u)
                sv, sg = BridgeStan.log_density_gradient(stan.model, stan_u;
                    propto=false, jacobian=true)
                @test value == before == Base.invokelatest(native, u)
                @test value ≈ sv atol=2e-11 rtol=2e-11
                @test gradient ≈ brm_stan_to_rk(transport, sg) atol=2e-10 rtol=2e-10
            else
                @test_throws ReactiveKernelsPPL.ContractValidationError LogDensityProblems.logdensity(
                    rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u)
            end
            @test isequal(u, saved)
            @test rk.model === built
        end
        # A centered Stan program maps exactly onto the retained build, but
        # never by a permutation: a permutation-only comparison stays refused
        # (reporter's explicit permutation-only comparison requirement).
        centered = SBBRMI(brmi; mod=@__MODULE__, total_groups=(),
            centered_groups=[:subject], held_out)
        centered_stan = StanBlocks.stan_instantiate(centered; path=joinpath(tempdir(),
            "brm-coordinate-transport", "retained-centered-$(held_out === () ? "all" : "y2").stan"))
        mapped = brm_coordinate_transport(rk, centered,
            BridgeStan.param_unc_names(centered_stan.model))
        @test length(mapped.centered) == 2
        u = collect(range(-0.43,0.51; length=built.layout.total))
        checked = brm_check_coordinate_transport(mapped, rk, centered_stan.model, u)
        @test checked.centered == 2
        @test checked.max_error <= 1e-12
        if scored
            gradient = similar(u)
            value, _ = sampler_value_and_gradient!(query, gradient, u)
            sv, sg = BridgeStan.log_density_gradient(centered_stan.model,
                brm_rk_point_to_stan(mapped, u); propto=false, jacobian=true)
            @test value ≈ brm_stan_logdensity_to_rk(mapped, u, sv) atol=2e-11 rtol=2e-11
            @test gradient ≈ brm_stan_gradient_to_rk(mapped, u, sg) atol=2e-10 rtol=2e-10
        end
        @test_throws "do not move by one permutation" brm_rk_to_stan(mapped, u)

        # Input errors must not masquerade as unsupported model coverage.
        invalid = try
            brm_coordinate_transport(rk, sb, vcat(transport.stan_names,
                first(transport.stan_names)))
        catch e
            e
        end
        @test invalid isa ErrorException
        @test !(invalid isa BRMCoordinateTransportError)
        @test occursin("not unique", sprint(showerror, invalid))

        # A wrong permutation can retain valid lengths and names. The physical
        # check must detect it instead of returning a successful receipt.
        wrong = copy(transport.permutation)
        wrong[1], wrong[end] = wrong[end], wrong[1]
        corrupted = BRMCoordinateTransport(transport.rk_names, transport.stan_names,
            transport.pairs, wrong, transport.correlations)
        @test_throws "disagrees" brm_check_coordinate_transport(corrupted, rk,
            stan.model, collect(range(-0.43,0.51; length=built.layout.total)))
    end
    @test isequal(data, saved_data)
end

@stestset "exact-total coordinates require more than a permutation" begin
    brmi = @brm (; subject=[1,2,1,2], y=[0.2,-0.1,0.4,0.3]) begin
        mu ~ 1 + (1 | subject)
        y .~ Normal.(mu,1)
    end
    artifact = BRM.emit_rk_artifact(brmi; case_id="retained-exact-total")
    built = build_kernel(rk_translate_artifact(artifact))
    rk = RKBRMI(brmi, artifact.plan, built)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=:auto)
    @test !isempty(total_effect_blocks(sb))
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(),
        "brm-coordinate-transport", "retained-total.stan"))
    # Exact-total Stan and non-centered RK points are not a permutation
    # (reporter's explicit permutation-only comparison requirement).
    err = try
        brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    catch e
        e
    end
    @test err isa BRMCoordinateTransportError
    @test err.reason === :parameterization_mismatch
    @test occursin("exact total-effect block", sprint(showerror, err))
end

@stestset "retained build pairs implicit OrderedLogistic cutpoints" begin
    # An authored location, as in a downstream retained artifact: the value
    # route and Stan both have three cutpoints for these gappy codes (maximum 4).
    data = (; subject=[1,2,3,1,2,3,1,2], x=[-1.2,-0.4,0.1,0.5,0.9,1.4,-0.8,0.3],
        y=[1,2,2,4,4,4,1,2])
    brmi = @brm data begin
        slope ~ 0 + x + (1 | subject)
        bias ~ Normal(0, 1)
        loc = slope .+ bias
        y .~ OrderedLogistic.(loc)
    end
    saved_data = deepcopy(data)
    artifact = BRM.emit_rk_artifact(brmi; case_id="retained-cutpoints")
    bound = rk_translate_artifact(artifact)
    built = build_kernel(bound)
    rk = RKBRMI(brmi, artifact.plan, built)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(tempdir(),
        "brm-coordinate-transport", "retained-cutpoints.stan"))
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    @test sort(transport.permutation) == collect(1:built.layout.total)
    @test [p.stan for p in transport.pairs if p.address.kind === :vector] ==
        ["y_cutpoints.$j" for j in 1:3]
    u0 = zeros(built.layout.total)
    query = prepare_sampler(built, bound, u0; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in (u0, collect(range(-0.43,0.51; length=length(u0))),
            [0.37sin(i) for i in eachindex(u0)])
        saved = copy(u)
        checked = brm_check_coordinate_transport(transport, rk, stan.model, u)
        @test checked.pairs == length(transport)
        @test checked.max_error <= 1e-12
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(query, gradient, u)
        sv, sg = BridgeStan.log_density_gradient(stan.model, brm_rk_to_stan(transport, u);
            propto=false, jacobian=true)
        @test value ≈ sv atol=2e-11 rtol=2e-11
        @test gradient ≈ brm_stan_to_rk(transport, sg) atol=2e-10 rtol=2e-10
        @test isequal(u, saved)
    end
    @test isequal(data, saved_data)
end
