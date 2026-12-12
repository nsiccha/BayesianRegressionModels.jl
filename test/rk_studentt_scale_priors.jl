using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Distributions, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))
include(joinpath(@__DIR__, "testset_filter.jl"))

const DATA = (; y=[-0.7, 0.2, 0.6, -0.1, 0.4, 0.9],
    x=collect(range(-1.0, 1.0; length=6)), g=[1, 2, 3, 1, 2, 3],
    prior_location=0.0, prior_scale=2.0, prior_df=3.0, lo=0.0, hi=Inf)

const HSGP = @brm begin
    mu ~ 1 + hsgp(x; k=5, domain=(-1.5, 1.5))
    y .~ Normal.(mu, 1)
end
const GROUP = @brm begin
    mu ~ 1 + x + (1 | g)
    y .~ Normal.(mu, 1)
end
const HSGP_PRIORS = (
    truncated=@brm(begin
        sd(mu, hsgp(x)) ~ truncated(LocationScale(prior_location, prior_scale, TDist(prior_df)); lower=lo, upper=hi)
    end),
    positional=@brm(begin
        sd(mu, hsgp(x)) ~ truncated(LocationScale(prior_location, prior_scale, TDist(prior_df)), lo, hi)
    end),
    restricted=@brm(begin
        sd(mu, hsgp(x)) ~ restricted(LocationScale(prior_location, prior_scale, TDist(prior_df)); lower=lo, upper=hi)
    end),
    normal=@brm(begin
        sd(mu, hsgp(x)) ~ truncated(Normal(prior_location, prior_scale); lower=lo, upper=hi)
    end),
    unbounded=@brm(begin
        sd(mu, hsgp(x)) ~ LocationScale(prior_location, prior_scale, TDist(prior_df))
    end))
const GROUP_PRIORS = (
    truncated=@brm(begin
        sd(mu, g) ~ truncated(LocationScale(prior_location, prior_scale, TDist(prior_df)); lower=lo, upper=hi)
    end),
    positional=@brm(begin
        sd(mu, g) ~ truncated(LocationScale(prior_location, prior_scale, TDist(prior_df)), lo, hi)
    end),
    restricted=@brm(begin
        sd(mu, g) ~ restricted(LocationScale(prior_location, prior_scale, TDist(prior_df)); lower=lo, upper=hi)
    end),
    normal=@brm(begin
        sd(mu, g) ~ truncated(Normal(prior_location, prior_scale); lower=lo, upper=hi)
    end),
    unbounded=@brm(begin
        sd(mu, g) ~ LocationScale(prior_location, prior_scale, TDist(prior_df))
    end))

function check_scale_prior(structure, priors, scale_suffix, data)
    original = deepcopy(data)
    backends = map(prior -> RKBRMI(merge(structure, prior)(data)), priors)
    reference = backends.truncated
    names = coordinate_names(reference.model.layout)
    @test all(rk -> coordinate_names(rk.model.layout) == names, backends)
    index = only(findall(name -> endswith(string(name), scale_suffix), names))
    problems = map(rk -> rk_logdensity_problem(rk;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), backends)
    student = LocationScale(data.prior_location, data.prior_scale, TDist(data.prior_df))
    normal = Normal(data.prior_location, data.prior_scale)
    mass = cdf(student, data.hi) - cdf(student, data.lo)
    differences = Float64[]
    for q in (-0.4, 0.0, 0.5)
        u = fill(q, length(names))
        scale = isfinite(data.hi) ? data.lo + (data.hi-data.lo)/(1+exp(-q)) :
            data.lo + exp(q)
        values = map(p -> LogDensityProblems.logdensity(p, u), problems)
        @test all(isfinite, values)
        @test values.truncated ≈ values.positional atol=2e-10 rtol=2e-12
        @test values.truncated - values.restricted ≈ -log(mass) atol=2e-10 rtol=2e-12
        expected = logpdf(truncated(student, data.lo, data.hi), scale) -
            logpdf(truncated(normal, data.lo, data.hi), scale)
        @test values.truncated - values.normal ≈ expected atol=2e-10 rtol=2e-12
        push!(differences, values.truncated - values.normal)
        if data.lo == 0.0 && isinf(data.hi)
            @test values.unbounded ≈ values.restricted atol=2e-10 rtol=2e-12
        end
        _, gradient = LogDensityProblems.logdensity_and_gradient(problems.truncated, u)
        _, control_gradient = LogDensityProblems.logdensity_and_gradient(problems.normal, u)
        # All other factors and their Jacobians cancel, leaving the authored
        # scale prior's derivative in this one unconstrained coordinate.
        dscale = isfinite(data.hi) ? (data.hi-data.lo)*exp(-q)/(1+exp(-q))^2 : exp(q)
        z = (scale-data.prior_location)/data.prior_scale
        expected_gradient = (-(data.prior_df+1)*z/(data.prior_df+z^2) + z) /
            data.prior_scale * dscale
        delta = gradient - control_gradient
        @test delta[index] ≈ expected_gradient atol=2e-9 rtol=2e-9
        @test all(j -> j == index || abs(delta[j]) < 2e-9, eachindex(delta))
        @test all(isfinite, gradient)
    end
    # A half-normal substitution changes the target by more than a constant.
    @test maximum(differences) - minimum(differences) > 1e-4
    check_rk_source_roundtrip(reference)
    @test isequal(data, original)
    reference
end

# Noncentral, finite-window laws exercise argument order and the normalized
# mass, beyond the symmetric half-law's log(2).
const WINDOW_DATA = merge(DATA, (; prior_location=0.3, prior_scale=1.2,
    prior_df=5.0, lo=0.2, hi=2.7))

@stestset "HSGP Student-t scale priors preserve their law and bounds" begin
    check_scale_prior(HSGP, HSGP_PRIORS, ".sigma", DATA)
    check_scale_prior(HSGP, Base.structdiff(HSGP_PRIORS, (; unbounded=nothing)),
        ".sigma", WINDOW_DATA)
end

@stestset "group Student-t scale priors preserve their law and bounds" begin
    check_scale_prior(GROUP, GROUP_PRIORS, ".tau.1", DATA)
    check_scale_prior(GROUP, Base.structdiff(GROUP_PRIORS, (; unbounded=nothing)),
        ".tau.1", WINDOW_DATA)
end

# A group scale's data-bound restriction is the broadcast
# `restricted.(D, max(0.0, lo), hi)`: the bounds are read from the data at
# binding, and the lower bound is intersected with the positive support. Each
# data case must agree, in density and gradient at every coordinate, with the
# same law written with the literal bounds it should resolve to.
const RESTRICTED_LAWS = (
    normal=:(Normal(prior_location, prior_scale)),
    student=:(LocationScale(prior_location, prior_scale, TDist(prior_df))))

restricted_scale_prior(law, lower, upper) =
    @eval @brm(begin
        sd(mu, g) ~ restricted($law; lower=$lower, upper=$upper)
    end)

function restricted_data_bound_density(law, data, literal_lower)
    original = deepcopy(data)
    literal_upper = isfinite(data.hi) ? data.hi : :Inf
    bound = RKBRMI(merge(GROUP, restricted_scale_prior(law, :lo, :hi))(data))
    literal = RKBRMI(merge(GROUP,
        restricted_scale_prior(law, literal_lower, literal_upper))(data))
    names = coordinate_names(bound.model.layout)
    @test coordinate_names(literal.model.layout) == names
    problems = map(rk -> rk_logdensity_problem(rk;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), (bound, literal))
    probes = (fill(-0.4, length(names)), zeros(length(names)),
        collect(range(-0.3, 0.5; length=length(names))))
    values = map(probes) do u
        before = copy(u)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problems[1], u)
        literal_value, literal_gradient =
            LogDensityProblems.logdensity_and_gradient(problems[2], u)
        @test isfinite(value)
        @test all(isfinite, gradient)
        @test value ≈ literal_value atol=2e-12 rtol=2e-12
        @test gradient ≈ literal_gradient atol=2e-10 rtol=2e-10
        @test isequal(u, before)
        value
    end
    check_rk_source_roundtrip(bound)
    @test isequal(data, original)
    values
end

@stestset "group restricted scale priors read data bounds" begin
    for law in RESTRICTED_LAWS
        # A negative `lo` resolves to the positive floor, a positive one to
        # itself; a finite and an infinite `hi` select their own transforms.
        floored = restricted_data_bound_density(law,
            merge(WINDOW_DATA, (; lo=-0.5)), 0.0)
        window = restricted_data_bound_density(law, WINDOW_DATA, 0.2)
        half = restricted_data_bound_density(law,
            merge(DATA, (; lo=-0.5)), 0.0)
        shifted = restricted_data_bound_density(law,
            merge(DATA, (; lo=0.3)), 0.3)
        # A changed `lo` reaches the density: the comparison above is not
        # satisfied by a bound that ignores its data.
        @test all(map((a, b) -> abs(a - b) > 1e-6, floored, window))
        @test all(map((a, b) -> abs(a - b) > 1e-6, half, shifted))
    end
end
