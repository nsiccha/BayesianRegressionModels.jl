# Structural eligibility and a value-only dense conditional-Gaussian oracle.
# No derivative preparation, fitting, or posterior sampling.
module GaussianCollectionCertificateTest
include("nlme_svi_laplace_collection_fixture.jl")

@testset "an unread collection owns no fitted NLME coordinates" begin
    f = fixture(mean=:mu)
    @test any(name -> startswith(string(name), "blocks_member_"),
        authored_roles(rk_bound_plan(f.backend)).generated)
    @test !any(name -> startswith(string(name), "blocks_member_"), f.view.coordinates)
    @test all(!=(:unclaimed), f.view.role)
    @test length(certificate(f).latent) == 4
end

@testset "a model assignment shadows a same-named data column" begin
    # The predictor must stay a model value. An observed column called mu
    # would instead turn its declaration into a response.
    f = fixture(assignments=[:(eta = mu)], mean=:(opaque_mean(eta)),
        data=(; DATA..., eta=zeros(3)))
    obs = prepare_query(f.backend.model, EXT._rk_translated(f.backend), :observations)
    u = zeros(length(f.view.coordinates))
    intercept = only(findall(==(:mu_Intercept), f.view.coordinates))
    for value in (-0.5, 0.75)
        u[intercept] = value
        @test Base.invokelatest(obs, u).y.location ≈ fill(value, length(f.data.y))
    end
    # An opaque function of a model value has no affine certificate.
    refusal = try
        certificate(f)
        nothing
    catch err
        err
    end
    @test refusal isa ArgumentError
    @test occursin("UncertifiedMean", sprint(showerror, refusal))
end

@testset "Gaussian outer blocks condition on collection members" begin
    for member in (:scalar_member, :student_member, :nonlinear_member)
        f = fixture(; member)
        c = certificate(f)
        @test isempty(c.field)
        @test length(c.latent) == 4
        @test c.unit_blocks == f.view.subject_coordinates
        @test all(i -> i in c.latent, reduce(vcat, c.unit_blocks))
        members = findall(n -> startswith(string(n), "blocks_member_"), f.view.coordinates)
        @test !isempty(members)
        @test all(i -> i in c.globals, members)
        @test isempty(intersect(c.latent, c.globals))
        @test sort(vcat(c.latent, c.globals)) == collect(eachindex(f.view.coordinates))
        dense_oracle(f)
    end

    f = fixture(assignments=[:(combined = 2 * mu + exp.(blocks))], mean=:combined)
    @test length(certificate(f).latent) == 4
    dense_oracle(f)

    # A conditional member may set the outer scale or multiply its design.
    for f in (fixture(scale=:(exp.(blocks))), fixture(mean=:(mu .* blocks)),
            fixture(mean=:(mu ./ exp.(blocks) - blocks)))
        @test length(certificate(f).latent) == 4
        dense_oracle(f)
    end

    reordered = (; subject=DATA.subject[[3, 1, 2]], y=[-.15, .05, .25],
        records=DATA.records[[2, 3, 1]])
    dense_oracle(fixture(member=:student_member, data=reordered))

    for options in ((; mean=:(exp.(mu) + blocks)),
                    (; mean=:(mu .* mu + blocks)),
                    (; mean=:(blocks ./ mu)),
                    (; mean=:(opaque_mean(mu) + blocks)),
                    (; scale=:(exp.(mu))),
                    (; assignments=[:(nonlinear = exp.(mu))], mean=:(nonlinear + blocks)))
        @test_throws ArgumentError certificate(fixture(; options...))
    end
    @test !BRM._brm_svi_gaussian_scale(0, Set{Symbol}())
    @test !BRM._brm_svi_gaussian_scale(-1, Set{Symbol}())

    # Give each member's Normal prior a scalar mean that depends on
    # every unit. The NLME view must reject that shared prior before
    # the certificate can treat the member as an independent offset.
    refusal = try
        fixture(member=:coupled_member, arguments=Any[:record, :(sum(mu))])
        nothing
    catch err
        err
    end
    @test refusal isa BRM.BRMNLMEViewError
    @test occursin("reads the units' draws without owning any", sprint(showerror, refusal))

    # Member-law dependence is carried by the cell's prepared input/global
    # edges, even if the collection's returned value looks like an offset.
    f = fixture()
    kernel = first(f.backend.plan.assignments)
    values = BRM._brm_svi_gaussian_values(f.backend.plan, Set([:mu]), Set{Symbol}())
    @test BRM._brm_svi_gaussian_conditional(kernel, values)
    coupled = BRM._RKPreparedKernelAssignment((name === :globals ? [:mu] :
        getfield(kernel, name) for name in fieldnames(typeof(kernel)))...)
    @test !BRM._brm_svi_gaussian_conditional(coupled, values)
    context = (; predictors=Set([:mu]), parameters=Set{Symbol}(),
        outputs=BRM._rk_kernel_output_names(f.backend.plan), observed=Set([:y]))
    refusal = try
        BRM._brm_svi_gaussian_assignment!(values, Set{Symbol}(),
            Dict{Symbol,NamedTuple}(), coupled, context)
        nothing
    catch err
        err
    end
    @test refusal isa ArgumentError
    @test occursin("GaussianBlockLaplace: UncertifiedPlateBody", sprint(showerror, refusal))
end
end
