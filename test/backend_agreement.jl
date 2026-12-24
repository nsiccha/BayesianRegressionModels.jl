# test/backend_agreement.jl — `brm_backend_agreement`, the report on whether
# RKBRMI and SBBRMI give the same log density and gradient, and the coordinate
# maps over whole matrices of draws.
#
# Two models: one with a centered random-effect block on Stan, one with a
# standardized completion on RK, so in both the densities differ by a
# log-Jacobian that depends on the point. The failing cases wrap RK's problem
# and alter its answers.
#
# Run: julia --startup-file=no --project=test test/backend_agreement.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random

centered_block() = @brm (; g=[1, 1, 2, 2, 3, 3, 4, 4],
        x=[0.1, 0.4, -0.2, 0.3, 0.7, 0.5, 0.2, -0.1],
        y=[0.4, 1.1, -0.3, 0.6, 1.7, 1.2, 0.2, -0.5]) begin
    mu ~ 1 + x + (1 + x | g)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# The assignment reads the completion, so RK samples it as standard-normal draws.
standardized_completion() = @brm (; w=[0.2, -0.5, 1.1, 0.4, -0.9, 0.6],
        x=[0.7, missing, 1.3, 0.9, missing, 1.0],
        y=[1.4, 0.3, 2.2, 1.6, 0.1, 1.9]) begin
    sigma_x ~ Exponential(1)
    mu_x ~ 1 + w
    mi(x) .~ Normal.(mu_x, sigma_x)
    cx = x .- 0.5
    m ~ 1 + cx
    y .~ Normal.(m, 0.5)
end

function agreement_fixture(brmi, name; centered_groups=(), kwargs...)
    rk = RKBRMI(brmi; kwargs...)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=(), centered_groups)
    folder = joinpath(tempdir(), "brm-backend-agreement")
    mkpath(folder)
    stan = StanBlocks.stan_instantiate(sb; path=joinpath(folder, name * ".stan")).model
    t = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan))
    rng = Xoshiro(11)
    # The zero point too: scaling it leaves it where it is.
    points = [zeros(length(t)), (0.4 .* randn(rng, length(t)) for _ in 1:2)...]
    (; problem, stan, t, points)
end

# RK's problem with every answer replaced by `answer(value, gradient, u)`.
struct Altered{P,F}
    problem::P
    answer::F
end
LogDensityProblems.logdensity_and_gradient(p::Altered, u) =
    p.answer(LogDensityProblems.logdensity_and_gradient(p.problem, u)..., u)

# Every gradient in one buffer, as an allocation-free problem returns it.
function one_buffer(problem)
    buffer = zeros(LogDensityProblems.dimension(problem))
    Altered(problem, (value, gradient, u) -> (value, copyto!(buffer, gradient)))
end

const CENTERED = agreement_fixture(centered_block(), "centered_block"; centered_groups=[:g])
const COMPLETION = agreement_fixture(standardized_completion(), "standardized_completion";
    completions=:noncentered)
report(f; problem=f.problem, points=f.points, kwargs...) =
    brm_backend_agreement(f.t, problem, f.stan, points; kwargs...)

@testset "the two models exercise both point-dependent maps" begin
    @test length(CENTERED.t.centered) == 1 && isempty(CENTERED.t.completions)
    @test length(COMPLETION.t.completions) == 1 && isempty(COMPLETION.t.centered)
end

@testset "both backends agree" begin
    for f in (CENTERED, COMPLETION)
        saved = deepcopy(f.points)
        r = report(f)
        @test keys(r) == (:agree, :value_error, :gradient_error, :state_error,
            :n_points, :n_compared, :detail)
        @test r.agree
        @test r.detail == ""
        @test r.n_points == r.n_compared == 3
        @test r.value_error <= 1e-10 && r.gradient_error <= 1e-10
        @test r.state_error == 0
        @test f.points == saved
        @test report(f; problem=one_buffer(f.problem)).agree
    end
    # Any iterable of points, a matrix's columns included.
    @test report(CENTERED; points=eachcol(reduce(hcat, CENTERED.points))).agree
end

@testset "a disagreement is reported, not thrown" begin
    # At one point of three.
    third = CENTERED.points[3]
    shifted(by) = Altered(CENTERED.problem, (value, gradient, u) ->
        (value + (u == third ? by : 0.0), gradient))
    r = report(CENTERED; problem=shifted(0.5))
    @test !r.agree
    @test r.n_compared == 3
    @test r.value_error > 1e-3 && r.gradient_error <= 1e-10
    @test occursin("log densities differ", r.detail)
    @test !occursin("gradients differ", r.detail)
    # The gradient alone.
    tilted = Altered(CENTERED.problem, (value, gradient, u) ->
        (value, gradient .+ 1e-3 .* (eachindex(gradient) .== 2)))
    r = report(CENTERED; problem=tilted)
    @test !r.agree
    @test r.value_error <= 1e-10 && r.gradient_error > 1e-6
    @test occursin("gradients differ", r.detail)
    # The tolerances decide.
    @test !report(CENTERED; problem=shifted(1e-5)).agree
    @test report(CENTERED; problem=shifted(1e-5), value_rtol=1e-4).agree
    @test report(CENTERED; problem=tilted, gradient_rtol=1e-2).agree
end

@testset "a point where one backend alone is finite is a disagreement" begin
    second = CENTERED.points[2]
    lost = Altered(CENTERED.problem, (value, gradient, u) ->
        u == second ? (-Inf, gradient) : (value, gradient))
    r = report(CENTERED; problem=lost)
    @test !r.agree
    @test r.n_points == 3 && r.n_compared == 2
    @test occursin("point 2: only Stan is finite", r.detail)
    # A finite log density with a gradient that is not.
    broken = Altered(CENTERED.problem, (value, gradient, u) ->
        (value, u == second ? fill(NaN, length(u)) : gradient))
    @test occursin("point 2: only Stan is finite", report(CENTERED; problem=broken).detail)
    # An error on RK, with its message.
    raising = Altered(CENTERED.problem, (value, gradient, u) ->
        u == second ? error("no solution here") : (value, gradient))
    r = report(CENTERED; problem=raising)
    @test !r.agree
    @test occursin("point 2: only Stan is finite", r.detail)
    @test occursin("no solution here", r.detail)
    # Stan raises at a point with a NaN; RK claims a density there.
    invented = Altered(CENTERED.problem, (value, gradient, u) ->
        any(isnan, u) ? (0.0, zero(gradient)) : (value, gradient))
    nowhere = fill(NaN, length(CENTERED.t))
    r = report(CENTERED; problem=invented, points=[CENTERED.points..., nowhere])
    @test !r.agree
    @test r.n_compared == 3
    @test occursin("point 4: only RK is finite", r.detail)
end

@testset "nothing compared is a disagreement" begin
    nowhere = fill(NaN, length(CENTERED.t))
    for (points, n) in (([nowhere], 1), (Vector{Float64}[], 0))
        r = report(CENTERED; points)
        @test !r.agree
        @test r.n_points == n && r.n_compared == 0
        @test isnan(r.value_error) && isnan(r.gradient_error) && isnan(r.state_error)
        @test occursin("no point has a finite log density and gradient", r.detail)
    end
    # A point neither backend can evaluate does not count against the others.
    r = report(CENTERED; points=[nowhere, CENTERED.points...])
    @test r.agree
    @test r.n_points == 4 && r.n_compared == 3
end

@testset "RK must answer as before after a far point" begin
    # After one evaluation far out, every gradient is off: in its own array, and
    # in one buffer, where a kept reference would change along with it.
    function leaking(problem)
        spoiled = Ref(false)
        Altered(problem, function (value, gradient, u)
            spoiled[] |= any(x -> abs(x) > 100, u)
            spoiled[] && (gradient[1] += 0.25)
            value, gradient
        end)
    end
    for problem in (leaking(CENTERED.problem), leaking(one_buffer(CENTERED.problem)))
        # The first compared point is the zero point, which scaling alone does
        # not move.
        r = report(CENTERED; problem)
        @test !r.agree
        @test r.value_error <= 1e-10 && r.gradient_error <= 1e-10
        @test r.state_error > 1e-3
        @test occursin("after an evaluation at a far point", r.detail)
    end
    @test report(CENTERED; problem=leaking(CENTERED.problem), extreme=10.0).agree
end

@testset "a matrix of draws moves as its columns do" begin
    for (; t, points) in (CENTERED, COMPLETION)
        U = reduce(hcat, points[2:3])
        saved = copy(U)
        S = brm_rk_point_to_stan(t, U)
        @test S isa Matrix{Float64}
        @test S == [brm_rk_point_to_stan(t, U[:, 1]) brm_rk_point_to_stan(t, U[:, 2])]
        # Not a permutation of the same numbers.
        @test sort(vec(S)) != sort(vec(U))
        back = brm_stan_point_to_rk(t, S)
        @test back == [brm_stan_point_to_rk(t, S[:, 1]) brm_stan_point_to_rk(t, S[:, 2])]
        @test back ≈ U atol=1e-12 rtol=1e-12
        @test brm_rk_point_to_stan(t, view(U, :, 2:2)) == S[:, 2:2]
        @test U == saved
        for move in (brm_rk_point_to_stan, brm_stan_point_to_rk)
            none = move(t, zeros(length(t), 0))
            @test none isa Matrix{Float64} && size(none) == (length(t), 0)
            @test_throws "one draw per column" move(t, permutedims(U))
            @test_throws "one draw per column" move(t, zeros(0, 0))
        end
    end
end
