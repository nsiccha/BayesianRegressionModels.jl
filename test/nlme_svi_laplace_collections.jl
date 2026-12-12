# Structural eligibility and a value-only dense conditional-Gaussian oracle.
# No derivative preparation, fitting, or posterior sampling.
module GaussianCollectionCertificateTest
include("nlme_svi_laplace_collection_fixture.jl")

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
    for f in (fixture(scale=:(exp.(blocks))), fixture(mean=:(mu .* blocks)))
        @test length(certificate(f).latent) == 4
        dense_oracle(f)
    end

    reordered = (; subject=DATA.subject[[3, 1, 2]], y=[-.15, .05, .25],
        records=DATA.records[[2, 3, 1]])
    dense_oracle(fixture(member=:student_member, data=reordered))

    for options in ((; mean=:(exp.(mu) + blocks)),
                    (; mean=:(mu .* mu + blocks)),
                    (; mean=:(opaque_mean(mu) + blocks)),
                    (; scale=:(exp.(mu))),
                    (; assignments=[:(nonlinear = exp.(mu))], mean=:(nonlinear + blocks)))
        @test_throws ArgumentError certificate(fixture(; options...))
    end
    @test !BRM._brm_svi_gaussian_scale(0, Set{Symbol}())
    @test !BRM._brm_svi_gaussian_scale(-1, Set{Symbol}())

    # The prepared graph uses model bindings ahead of a same-named data column.
    @test_throws ArgumentError certificate(fixture(mean=:(opaque_mean(mu)),
        data=(; DATA..., mu=zeros(3))))

    # The return is just a conditional scalar, but its prior reads the
    # parent predictor. The NLME view rejects its prior ownership before
    # the Gaussian certificate can treat it as an independent offset.
    @test_throws BRM.BRMNLMEViewError certificate(fixture(member=:coupled_member,
        arguments=Any[:record, :mu]))

    # Member-law dependence is carried by the cell's prepared input/global
    # edges, even if the collection's returned value looks like an offset.
    f = fixture()
    kernel = first(f.backend.plan.assignments)
    values = BRM._brm_svi_gaussian_values(f.backend.plan, Set([:mu]), Set{Symbol}())
    @test BRM._brm_svi_gaussian_conditional(kernel, values)
    coupled = BRM._RKPreparedKernelAssignment((name === :globals ? [:mu] :
        getfield(kernel, name) for name in fieldnames(typeof(kernel)))...)
    @test !BRM._brm_svi_gaussian_conditional(coupled, values)
    @test_throws ArgumentError BRM._brm_svi_gaussian_assignment!(values, Set{Symbol}(),
        Dict{Symbol,NamedTuple}(), coupled, Set([:mu]), Set{Symbol}(),
        BRM._rk_kernel_output_names(f.backend.plan))
end
end
