# A trial point at which a matrix the model computes has no Cholesky factor is
# rejected: the sampler's density is -Inf there, as for `MvNormal(mu, K)` and as
# compiled Stan rejects it, and the next point is evaluated as before. The three
# places are the exact `gp(x)` covariance, the coherence of
# `multigroup(Omega, tau)` and the inducing-point kernels of
# `multigroup((x, y), lambda; method=:inducing)`. A failed factorization
# still raises if the covariance depends only on known values.
#
# A scale or shape that underflows to zero is rejected in the same way for the laws
# whose parameters ReactiveKernelsPPL checks.
#
# Run: julia --startup-file=no --project=test test/rk_rejected_factorization.jl [filter]
include("rk_consumer_support.jl")
using LinearAlgebra

# The one coordinate whose name holds `part`.
coordinate_with(names, part) = only(findall(name -> occursin(part, string(name)), names))

# `bad!(u, names)` moves an ordinary point to one at which `quantity` has no value.
function check_rejected_point(brmi, bad!; quantity=(:mu,),
        failure=ReactiveKernels.FactorizationFailure)
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    good = [0.3sin(i) for i in eachindex(names)]
    bad = copy(good)
    bad!(bad, names)
    lp, g = LogDensityProblems.logdensity_and_gradient(problem, good)
    @test isfinite(lp)
    @test all(isfinite, g)
    expected = (lp, copy(g))

    # The quantity itself has no value there, for this reason and no other.
    query = prepare_query(backend.model, rk_bound_plan(backend), quantity)
    @test_throws failure Base.invokelatest(query, bad)

    before = copy(bad)
    @test LogDensityProblems.logdensity(problem, bad) == -Inf
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, bad)
    @test value == -Inf
    @test all(isnan, gradient)
    @test isequal(bad, before)
    @test isequal(LogDensityProblems.logdensity_and_gradient(problem, good), expected)
    backend
end

const GP_DATA = (; x=[-0.7, 0.2, 0.2, 0.2, 1.1], y=[0.1, -0.2, 0.3, -0.1, 0.4])

@stestset "an exact gp covariance that loses its factor" begin
    # Three readings at one `x`: with a marginal scale of exp(10) the jitter 1e-9 is
    # lost to rounding.
    K = [exp(10.0)^2 * exp(-0.5 * (a - b)^2) for a in GP_DATA.x, b in GP_DATA.x] + 1e-9I
    @test !issuccess(cholesky(Symmetric(K, :L); check=false))
    model = @brm GP_DATA begin
        mu ~ 1 + gp(x)
        y .~ Normal.(mu, 1.0)
    end
    check_rejected_point(model, (u, names) -> begin
        u[coordinate_with(names, "sigma")] = 10.0
        u[coordinate_with(names, "rho")] = 0.0
    end)
end

@stestset "a gp covariance of known values without a factor raises" begin
    model = @brm GP_DATA begin
        mu ~ 1 + gp(x)
        length_scale(mu, gp(x)) = 1.0
        sd(mu, gp(x)) = exp(10.0)
        y .~ Normal.(mu, 1.0)
    end
    failure = try
        # consumer_problem compares densities at several points. This fixed
        # covariance has no factor at any of them.
        backend = RKBRMI(model)
        problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        LogDensityProblems.logdensity(problem, zeros(length(coordinate_names(backend.model.layout))))
    catch err
        err
    end
    @test failure isa ArgumentError
    @test occursin("increase jitter", sprint(showerror, failure))
end

const LEVEL_DATA = (; t=collect(range(-1.0, 1.0; length=9)), g=repeat(1:3, 3),
    y=sin.(1:9), sx=[-1.0, 0.0, 1.0], sy=[0.0, 1.0, -0.5],
    C=[1.0 0.5 0.2; 0.5 1.0 0.3; 0.2 0.3 1.0])
const COHERENCE = @brm begin
    Omega ~ LKJCholesky(3, 2.0)
    tau ~ LogNormal(0.0, 1.0)
    mu ~ 1 + hsgp(t; k=3, by=g, cor=multigroup(Omega, tau))
    y .~ Normal.(mu, 1.0)
end
const KNOWN_COHERENCE = @brm begin
    mu ~ 1 + hsgp(t; k=3, by=g, cor=multigroup(C, 0.7))
    length_scale(mu, hsgp(t)) = 0.8
    y .~ Normal.(mu, 1.0)
end

@stestset "a multigroup coherence that loses its factor" begin
    # An infinite squared length scale times a zero Gram scale is NaN.
    check_rejected_point(COHERENCE(LEVEL_DATA), (u, names) -> begin
        u[coordinate_with(names, "rho")] = 800.0
        u[coordinate(names, :tau)] = -800.0
    end)
end

@stestset "inducing-point kernels that lose their factor" begin
    grid = @brm LEVEL_DATA begin
        lambda ~ LogNormal(0.0, 1.0)
        mu ~ 1 + hsgp(t; k=3, by=g, cor=multigroup((sx, sy), lambda; k=3, method=:inducing))
        y .~ Normal.(mu, 1.0)
    end
    # An infinite range over an infinite grid spacing is NaN.
    check_rejected_point(grid, (u, names) -> (u[coordinate(names, :lambda)] = 800.0))

    free = @brm LEVEL_DATA begin
        lambda ~ LogNormal(0.0, 1.0)
        px[1:3] .~ Normal.(0.0, 1.0)
        py[1:3] .~ Normal.(0.0, 1.0)
        mu ~ 1 + hsgp(t; k=3, by=g,
            cor=multigroup((sx, sy), lambda; method=:inducing, inducing=(px, py)))
        y .~ Normal.(mu, 1.0)
    end
    # Coinciding positions at a range of zero: 0 / 0.
    check_rejected_point(free, (u, names) -> begin
        u[coordinate(names, :lambda)] = -800.0
        for (i, name) in enumerate(names)
            startswith(string(name), r"p[xy]") && (u[i] = 0.0)
        end
    end)
end

@stestset "a distribution parameter that underflows to zero" begin
    data = (; k=[0, 1, 3, 2], N=fill(6, 4), y=[0.3, 1.2, 0.8, 0.5], code=[1, 2, 1, 2])
    zero_scale(u, names) = (u[coordinate(names, :s)] = -800.0)
    for brmi in (
            (@brm data begin
                s ~ Exponential(1)
                k .~ BetaBinomial.(N, 2.0, s)
            end),
            (@brm data begin
                s ~ Exponential(1)
                y .~ Gumbel.(0.5, s)
            end),
            (@brm data begin
                s ~ Exponential(1)
                y .~ family_by.(code, Normal(0.5, 1.0), Gamma(2.0, s))
            end))
        check_rejected_point(brmi, zero_scale; quantity=:sampler,
            failure=ReactiveKernels.DistributionParameterFailure)
    end
end

# The program text names the failure only where the coherence is sampled. A state
# and an identity written before it did are the same model.
@stestset "a state saved before the failure was named still opens" begin
    text(backend) = join(BRM._rk_program_statements(BRM._rk_retained_program(backend)), '\n')
    former = "factor = ReactiveKernels.rk_cholesky_lower(coherence)\n"
    known = RKBRMI(KNOWN_COHERENCE(LEVEL_DATA))
    @test occursin(former, text(known))
    @test !occursin("FactorizationFailure", text(known))

    fit = RKBRMI(COHERENCE(LEVEL_DATA))
    @test occursin("FactorizationFailure", text(fit))
    @test !occursin(former, text(fit))
    identity = join(BRM._rk_identity_program(BRM._rk_retained_program(fit), fit.plan), '\n')
    @test occursin(former, identity)
    @test !occursin("FactorizationFailure", identity)

    state = brm_fitted_state(fit)
    saved = BRM._rk_with_fitted_program(state, map(BRM._rk_unnamed_failures, state.program))
    @test saved.program != state.program
    replay = RKBRMI(COHERENCE(LEVEL_DATA), saved)
    @test replay.fitted.state.program == state.program
    u = [0.3sin(i) for i in eachindex(coordinate_names(fit.model.layout))]
    mu(backend) = Base.invokelatest(
        prepare_query(backend.model, rk_bound_plan(backend), (:mu,)), u)
    @test mu(replay) == mu(fit)

    # A state of another model is still refused.
    other = replace.(saved.program, "rk_cholesky_lower(coherence)" => "rk_cholesky_lower(distance)")
    @test_throws Exception RKBRMI(COHERENCE(LEVEL_DATA), BRM._rk_with_fitted_program(state, other))
end
