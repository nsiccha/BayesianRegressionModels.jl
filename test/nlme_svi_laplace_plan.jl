# Eligibility only: no AD preparation, optimization, or posterior sampling.
# Run independently with --project=test.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
isdefined(BRM, :_brm_svi_gaussian_certificate) ||
    Base.include(BRM, joinpath(@__DIR__, "../src/nlme_svi_laplace_plan.jl"))

function gaussian_certificate_fixture(; observation=:(y[p] .~ Normal.(mu[p], 0.7)),
        population=:(effect(mu, Intercept) ~ Normal(0, 1)),
        extra=Any[], body=Any[], after=Any[], linked=false, direct=false, extra_data=(;))
    data = (; arm=repeat([1,1,2]; inner=3), probe=repeat(1:3; inner=3), time=repeat([.1, .8, 1.6], 3),
        sx=[-.7,.2,1.1], sy=[.3,-.8,.6], y=collect(range(-1.,1.;length=9)), extra_data...)
    predictor = linked ? :(log(mu) ~ 1 + (1 | probe) +
        hsgp(time; k=2, by=probe, cor=multigroup((sx,sy), 2.; k=2))) :
        :(mu ~ 1 + (1 | probe) + hsgp(time; k=2, by=probe, cor=multigroup((sx,sy), 2.; k=2)))
    # Construct a real statement list: interpolating `nothing` creates an
    # executable plate statement and tests a different model.
    plate = :(@plate for p in groups(probe)
        $observation
    end)
    loop = plate.args[end]
    loop.args[2] = Expr(:block, body..., observation)
    response = direct ? :(y .~ Normal.(mu, .7)) : plate
    source = Expr(:block, extra..., predictor, population, response, after...)
    backend = RKBRMI(BRM.brm(source; mod=@__MODULE__)(data))
    (; backend, view=brm_nlme_view(backend))
end

@testset "generated vector and its scale leave the Gaussian block unchanged" begin
    base = gaussian_certificate_fixture()
    extra = [:(tau ~ Exponential(1)), :(width ~ Exponential(tau)),
        :(future[1:3] .~ Normal.(0, width))]
    f = gaussian_certificate_fixture(; extra)
    @test issubset((:tau, :width, :future), authored_roles(rk_bound_plan(f.backend)).generated)
    @test f.view.coordinates == base.view.coordinates
    @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) ==
        BRM._brm_svi_gaussian_certificate(base.backend, base.view)
    # Once the observation uses the scale, the nonliteral prior matters.
    used = gaussian_certificate_fixture(extra=extra[1:2],
        observation=:(y[p] .~ Normal.(mu[p], width)))
    @test :width in used.view.coordinates
    @test_throws "UncertifiedPrior" BRM._brm_svi_gaussian_certificate(used.backend, used.view)
end

@testset "postprocessing assignments do not change Gaussian eligibility" begin
    base = gaussian_certificate_fixture()
    expected = BRM._brm_svi_gaussian_certificate(base.backend, base.view)
    @testset "generated path direct=$direct" for direct in (false, true)
        f = gaussian_certificate_fixture(; direct, extra=[:(tau ~ Exponential(1)),
            :(twice = 2 * tau)])
        @test issubset((:tau, :twice), authored_roles(rk_bound_plan(f.backend)).generated)
        @test f.view.coordinates == base.view.coordinates
        @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) == expected
    end
    @testset "unread transform of a fitted scale" begin
        scale = gaussian_certificate_fixture(extra=[:(noise ~ Exponential(1)),
            :(twice = 2 * noise)], observation=:(y[p] .~ Normal.(mu[p], noise)))
        roles = authored_roles(rk_bound_plan(scale.backend))
        @test :noise in roles.fitted
        @test :twice in roles.unreached
        @test length(BRM._brm_svi_gaussian_certificate(scale.backend, scale.view).globals) == 4
    end
    @testset "a fitted vector still needs its own certificate" begin
        f = gaussian_certificate_fixture(extra=[:(delta[1:9] .~ Normal.(0, 1))],
            observation=:(y[p] .~ Normal.(mu[p] .+ delta[p], 0.7)))
        @test :delta in authored_roles(rk_bound_plan(f.backend)).fitted
        @test_throws "UncertifiedRegression" BRM._brm_svi_gaussian_certificate(f.backend, f.view)
    end
end

@testset "a log link matters only on a fitted predictor" begin
    base = gaussian_certificate_fixture()
    expected = BRM._brm_svi_gaussian_certificate(base.backend, base.view)
    @testset "generated predictor direct=$direct" for direct in (false, true)
        f = gaussian_certificate_fixture(; direct, extra=[:(log(rate) ~ 1 + time)])
        @test :rate in authored_roles(rk_bound_plan(f.backend)).generated
        @test f.view.coordinates == base.view.coordinates
        @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) == expected
    end
    fitted = gaussian_certificate_fixture(; linked=true)
    @test_throws "NonAffinePredictor" BRM._brm_svi_gaussian_certificate(fitted.backend, fitted.view)
end

@testset "only an observed Poisson response rules out Gaussian integration" begin
    predictor = :(log(rate) ~ 1 + time)
    extra = [predictor, :(future .~ Poisson.(rate))]
    @testset "route=$route" for route in (:direct, :beside_plate, :in_plate)
        direct = route === :direct
        options = route === :in_plate ?
            (; extra=[predictor], body=[:(future[p] .~ Poisson.(rate[p]))]) : (; extra)
        base = gaussian_certificate_fixture(; direct)
        f = gaussian_certificate_fixture(; direct, options...)
        @test :future in authored_roles(rk_bound_plan(f.backend)).generated
        @test f.view.coordinates == base.view.coordinates
        @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) ==
            BRM._brm_svi_gaussian_certificate(base.backend, base.view)
        observed = gaussian_certificate_fixture(; direct, options..., extra_data=(; future=ones(Int, 9)))
        @test :future in authored_roles(rk_bound_plan(observed.backend)).observed
        @test_throws "NonAffinePredictor" BRM._brm_svi_gaussian_certificate(observed.backend, observed.view)
    end
end

@testset "an omitted series leaves the Gaussian block unchanged" begin
    base = gaussian_certificate_fixture()
    expected = BRM._brm_svi_gaussian_certificate(base.backend, base.view)
    # The mean reads the integrated predictor, so a measured series is refused.
    called = [:(z[p] ~ AR1Normal(mu[p], 0.5, phi))]
    scanned = [:(m = mu[p]), :(@scan begin
        z[p][1] ~ Normal(m[1], 0.5 / sqrt(1 - phi^2))
        for k in 2:length(m)
            z[p][k] ~ Normal(m[k] + phi * (z[p][k - 1] - m[k - 1]), 0.5)
        end
    end)]
    beside(cell) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(@__LINE__, @__FILE__),
        Expr(:for, :(p = groups(probe)), Expr(:block, cell...)))
    @testset "$form, in the plate of y=$shared" for (form, cell) in pairs((; called, scanned)),
            shared in (false, true)
        placed = shared ? (; body=cell) : (; after=[beside(cell)])
        extra = [:(phi ~ Uniform(-1, 1))]
        f = gaussian_certificate_fixture(; extra, placed...)
        @test :phi in authored_roles(rk_bound_plan(f.backend)).generated
        @test f.view.coordinates == base.view.coordinates
        @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) == expected
        measured = gaussian_certificate_fixture(; extra, placed...,
            extra_data=(; z=collect(range(0.5, -0.5; length=9))))
        @test :phi in measured.view.coordinates
        @test_throws "UncertifiedPlateBody" BRM._brm_svi_gaussian_certificate(
            measured.backend, measured.view)
    end
    # A value the cell computes is no obstacle until the measured response reads it.
    unread = gaussian_certificate_fixture(body=[:(v = exp.(mu[p]))])
    @test BRM._brm_svi_gaussian_certificate(unread.backend, unread.view) == expected
    read = gaussian_certificate_fixture(body=[:(v = mu[p])], observation=:(y[p] .~ Normal.(v, 0.7)))
    @test_throws "UncertifiedPlateBody" BRM._brm_svi_gaussian_certificate(read.backend, read.view)
end

@testset "an unrelated stratified group contributes no fitted term" begin
    base = gaussian_certificate_fixture()
    expected = BRM._brm_svi_gaussian_certificate(base.backend, base.view)
    @testset "stratified effects direct=$direct" for direct in (false,true)
        f = gaussian_certificate_fixture(;direct, extra=[:(preview ~ 1 + (1 | gr(probe, by=arm)))])
        roles = authored_roles(rk_bound_plan(f.backend))
        reg = BRM._rk_regression(f.backend.plan)
        @test :preview in roles.generated
        @test :preview in reg.inactive
        b = only(filter(b -> b.grouping.form === :gr, reg.ranef_buckets))
        @test only(b.margins).predictor === :preview
        @test f.view.coordinates == base.view.coordinates
        @test BRM._brm_svi_gaussian_certificate(f.backend, f.view) == expected
    end
end

@testset "GaussianBlockLaplace structural certificate" begin
    fixture = gaussian_certificate_fixture()
    c = BRM._brm_svi_gaussian_certificate(fixture.backend, fixture.view)
    @test length(c.globals) == 3
    @test length(c.field) == 8
    @test length(c.latent) == 12
    @test sort(vcat(c.globals, c.latent)) == collect(eachindex(fixture.view.coordinates))
    @test isempty(intersect(c.globals, c.latent))
    @test c.unit_blocks == fixture.view.subject_coordinates
    @test all(iszero, c.prior_mean)
    @test all(==(1.), c.prior_precision)
    @test c.scope.integration === :joint_conditional_gaussian
    @test !c.scope.streaming

    direct = gaussian_certificate_fixture(direct=true)
    cd = BRM._brm_svi_gaussian_certificate(direct.backend,direct.view)
    @test length(cd.globals)==3 && length(cd.latent)==12
    @test all(==(1.),cd.prior_precision)

    custom = gaussian_certificate_fixture(population=:(effect(mu, Intercept) ~ Normal(.4, 1.5)))
    cc = BRM._brm_svi_gaussian_certificate(custom.backend, custom.view)
    population = only(findall(==(:population), custom.view.role))
    k = only(findall(==(population), cc.latent))
    @test cc.prior_mean[k] == .4
    @test cc.prior_precision[k] ≈ inv(1.5^2)

    sampled_scale = gaussian_certificate_fixture(extra=[:(noise ~ Exponential(1))],
        observation=:(y[p] .~ Normal.(mu[p], noise)))
    cs = BRM._brm_svi_gaussian_certificate(sampled_scale.backend, sampled_scale.view)
    @test length(cs.globals) == 4

    # A plate-local input takes precedence over a same-named scalar global.
    # Bind that input to the latent predictor: treating it as the global
    # noise parameter would incorrectly certify a latent-dependent scale.
    kernel = only(sampled_scale.backend.plan.assignments)
    local_scale = only(kernel.observations).arguments[2]
    @test local_scale === :noise && !(local_scale in kernel.params)
    shadowed = BRM._RKPreparedKernelAssignment((
        name === :params ? vcat(kernel.params, [local_scale]) :
        name === :inputs ? (kernel.inputs..., first(kernel.inputs)) :
        name === :globals ? filter(!=(local_scale), kernel.globals) :
        getfield(kernel, name) for name in fieldnames(typeof(kernel)))...)
    @test_throws ArgumentError BRM._brm_svi_gaussian_kernel(shadowed, Set([:mu]),
        Set([:noise]), Set([:y]))

    # These are valid general BRM models, but fail the declared Gaussian
    # certificate: nonlinear means/scales or non-Gaussian collapsed priors
    # invalidate exact conditional integration and its prior spectral bound.
    variants = [
        (; observation=:(y[p] .~ Normal.(exp.(mu[p]), .7))),
        (; observation=:(y[p] .~ Normal.(mu[p].^2, .7))),
        (; observation=:(y[p] .~ Normal.(mu[p], exp.(mu[p])))),
        (; population=:(effect(mu, Intercept) ~ Cauchy(0, 1))),
        (; linked=true),
    ]
    for options in variants
        f = gaussian_certificate_fixture(; options...)
        @test_throws ArgumentError BRM._brm_svi_gaussian_certificate(f.backend, f.view)
    end

    # An arbitrary cell assignment has no certificate, even if a numerical
    # spot check would happen to agree with an affine function.
    f = gaussian_certificate_fixture(body=[:(v = mu[p])], observation=:(y[p] .~ Normal.(v, .7)))
    @test_throws ArgumentError BRM._brm_svi_gaussian_certificate(f.backend, f.view)
end
