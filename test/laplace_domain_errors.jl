# RUN: julia --project=test test/laplace_domain_errors.jl
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, Random, SparseArrays, Statistics, LogDensityProblems

# A genuine support boundary, plus a programming-error control on the same
# trial. Preparation's probes at zero and one are inside the domain.
domain_trial_log(x, faulty) = faulty && x < 0 ? error("trial programming error") : log(x)

function domain_fixture(sumcell; faulty=false)
    data = (; n=2, idx=[1, 2], rows=[[1], [2]], y=[-2.0, 0.5], faulty)
    model = if sumcell
        @brm data begin
            shift ~ Normal(0, 1)
            field[1:n] .~ Normal.(0, 1)
            @plate for k in eachindex(rows)
                x = shift + sum(field[rows[k]])
                y[k] ~ Normal(domain_trial_log(2 - x, faulty), 1)
            end
        end
    else
        @brm data begin
            shift ~ Normal(0, 1)
            field[1:n] .~ Normal.(0, 1)
            @plate for k in eachindex(idx)
                x = shift + field[idx[k]]
                y[k] ~ Normal(domain_trial_log(2 - x, faulty), 1)
            end
        end
    end
    RKBRMI(model)
end

domain_problem(rk, solver) = brm_laplace_problem(rk; ad_backend=NLME_AD,
    integrate=(:field,), solver,
    matrixfree=MatrixFreeLaplace(; probes=2, preconditioner_memory=nothing))

function domain_assemble(p, pop, z; derivatives=true)
    fc = zeros(length(p.components)); g = zeros(length(z))
    h = BRM._brm_spl_precision(p); fb = zeros(length(p.sblocks))
    BRM._brm_spl_assemble!(fc, g, h, p, pop.A, pop.C, z;
        derivatives, fb, uA=pop.uA)
    (; fc, g, h, fb)
end
domain_dense(h::SparseMatrixCSC) = Matrix(h)
domain_dense(h::BRM._BRMSumPrecision) = Matrix(h.D + h.B' * h.W * h.B)

@stestset "sparse Laplace backtracks domain errors independently" begin
    for sumcell in (false, true)
        rk = domain_fixture(sumcell)
        full = rk_logdensity_problem(rk; ad_backend=NLME_AD)
        @testset "sumcell=$sumcell solver=$solver" for solver in (:exact, :matrixfree)
            p = domain_problem(rk, solver)
            @test (only(p.cells) isa BRM._BRMSumCellGroup) == sumcell
            @test length(p.components) == length(p.sblocks) == 2
            phi = zeros(length(p.population))
            pop = BRM._brm_spl_population(p, phi)
            z = zeros(length(p.integrated))
            initial = domain_assemble(p, pop, z)
            delta = BRM._brm_spl_direction(p, initial.h, initial.g)
            @test delta[1] > 2
            @test 0 < delta[2] < 2
            u = copy(pop.uA); u[p.integrated] .= delta
            @test_throws DomainError LogDensityProblems.logdensity(full, u)

            trial = domain_assemble(p, pop, delta)
            @test !isfinite(trial.fc[1]) && isfinite(trial.fc[2])
            @test BRM._brm_spl_finite_blocks(p, trial.g, trial.h) == [false, true]
            values = domain_assemble(p, pop, delta; derivatives=false)
            @test !isfinite(values.fb[1]) && isfinite(values.fb[2])

            search = BRM._brm_spl_search(2, (1.0,))
            @test BRM._brm_spl_step!(p, pop, z, delta, initial.g, initial.h,
                initial.fc, falses(2); search)
            @test search.backtracks == [1, 0]
            @test 0 < z[1] < 2
            @test z[2] == delta[2]
            accepted = domain_assemble(p, pop, z)
            @test all(isfinite, accepted.g) && BRM._brm_spl_finite(accepted.h)
            @test initial.fc ≈ accepted.fc
            @test initial.g ≈ accepted.g
            @test domain_dense(initial.h) ≈ domain_dense(accepted.h)
            if solver === :exact
                # Only the first block starts outside the domain. Record its
                # component in this sweep, leaving the other one unmarked.
                @test !BRM._brm_spl_sweep!(p, pop, copy(delta), 1:2; stop=search.stop)
                @test search.stop == [:failed, :none]
                sweep = zeros(length(z))
                @test BRM._brm_spl_sweep!(p, pop, sweep, 1:2)
                @test 0 < sweep[1] < 2
                # The block solve and the joint solve can round differently.
                @test sweep[2] ≈ delta[2] rtol=4eps(Float64)
            end

            # The continuation search and its saved derivatives still define
            # the ordinary Laplace marginal at the mode.
            value, gradient = LogDensityProblems.logdensity_and_gradient(p, phi)
            @test isfinite(value) && all(isfinite, gradient)
            state = BRM._brm_spl_mode!(p, phi)
            joint, score = LogDensityProblems.logdensity_and_gradient(full, state.u)
            @test norm(score[p.integrated], Inf) < 1e-5
            @test value ≈ joint + length(z)/2 * log(2pi) -
                logdet(Symmetric(domain_dense(state.h)))/2 atol=1e-8
            fd_step = 1e-4
            fd = (LogDensityProblems.logdensity(p, phi .+ fd_step) -
                  LogDensityProblems.logdensity(p, phi .- fd_step))/(2fd_step)
            @test only(gradient) ≈ fd rtol=2e-5 atol=2e-5
            @test p.nonfinite == p.unconverged == 0

            # Invalid starts follow the existing start-halving/nonfinite
            # policy; one bad point cannot poison a later valid evaluation.
            start = [3.0, 0.0]
            status = BRM._brm_spl_follow!(p, pop, start, BRM._brm_spl_search(2, (1.0,)))
            @test status.status === :converged
            @test all(<(2), start)
            @test LogDensityProblems.logdensity(p, [3.0]) == -Inf
            @test p.nonfinite == 1
            @test LogDensityProblems.logdensity_and_gradient(p, phi) == (value, gradient)
        end
    end
end

@stestset "sparse Laplace preserves programming errors" begin
    for sumcell in (false, true)
        rk = domain_fixture(sumcell; faulty=true)
        p = domain_problem(rk, :exact)
        pop = BRM._brm_spl_population(p, [0.0])
        z = zeros(length(p.integrated))
        initial = domain_assemble(p, pop, z)
        delta = BRM._brm_spl_direction(p, initial.h, initial.g)
        @test_throws ErrorException BRM._brm_spl_step!(p, pop, z, delta,
            initial.g, initial.h, initial.fc, falses(2))
        @test z == zeros(length(z))
    end
end

@stestset "a proposal outside the domain has weight zero" begin
    # `field[1]` enters two cells of one component, so a proposal past the boundary at
    # 2 fails in a cell with another after it. The observation SD of 2 keeps the exact
    # conditional within the Gaussian's reach: at 1 its long left tail is not, and 64
    # proposals miss its mean whatever happens at the boundary.
    data = (; n=2, idx=[1, 1, 2], y=[-2.0, -1.5, 0.5])
    rk = RKBRMI(@brm data begin
        shift ~ Normal(0, 1)
        field[1:n] .~ Normal.(0, 1)
        @plate for k in eachindex(idx)
            x = shift + field[idx[k]]
            y[k] ~ Normal(domain_trial_log(2 - x, false), 2)
        end
    end)
    p = domain_problem(rk, :exact)
    out = brm_laplace_draws(p, zeros(1, 4000); conditional=64, rng=Xoshiro(3))
    ess = out.diagnostics.importance_ess
    @test all(e -> 1 <= e <= 64, ess)
    # Control: the Gaussian proposals do cross the boundary.
    gaussian = brm_laplace_draws(p, zeros(1, 4000); rng=Xoshiro(3)).draws[p.integrated, :]
    crossing = findfirst(>(0.01), vec(mean(gaussian .> 2; dims=2)))
    @test crossing !== nothing
    draws = out.draws[p.integrated, :]
    @test all(<(2), draws)
    # The resampled mean against quadrature of the exact conditional.
    grid = range(-6, 2; length=20_001)[1:end-1]
    w = [exp(-x^2 / 2 - ((-2.0 - log(2 - x))^2 + (-1.5 - log(2 - x))^2) / 8) for x in grid]
    exact = sum(w .* grid) / sum(w)
    @test mean(draws[crossing, :]) ≈ exact atol=0.06
end

@stestset "resampling one proposal by its weight" begin
    pick(logw, seed) = BRM._brm_importance_pick(logw, Xoshiro(seed))
    for seed in 1:50
        # Finite weights resample as they always did.
        logw = randn(Xoshiro(seed), 6)
        w = exp.(logw .- maximum(logw))
        @test pick(logw, seed) == (min(searchsortedfirst(cumsum(w),
            rand(Xoshiro(seed)) * sum(w)), 6), sum(w)^2 / sum(abs2, w))
        # A failed one is never taken, at either end or between.
        k, ess = pick([-Inf, -1.0, NaN, 0.5, -Inf], seed)
        @test k in (2, 4) && 1 <= ess <= 2
    end
    @test pick([-Inf, 3.0], 1) == (2, 1.0)
    @test_throws "none of the 2 proposals" pick([-Inf, NaN], 1)
end

@stestset "a failed joint solve and a nonfinite density leave no usable weight" begin
    blocks = [[1], [2]]
    state = (; u=zeros(2), factors=fill((; U=ones(1, 1)), 2))
    rng = Xoshiro(42)
    a, b = randn(rng, 1, 2), randn(rng, 1, 2)
    for bad in (NaN, Inf, -Inf)
        # Unit 2 fails the first joint solve. Unit 1's second proposal has
        # zero weight, but its first can be recovered with unit 2 at its mode.
        calls = Vector{Float64}[]
        picks = BRM._brm_laplace_resample(blocks, state, 2, Xoshiro(42)) do u
            push!(calls, copy(u))
            u[2] == b[1] && return nothing
            [u[1] == a[2] ? bad : 0.0, 0.0]
        end
        @test calls == [[a[1], b[1]], [a[2], b[2]], [a[1], 0.0], [a[2], 0.0]]
        @test picks.z == [[a[1]], [b[2]]]
        @test picks.ess == [1.0, 1.0]
    end
end
