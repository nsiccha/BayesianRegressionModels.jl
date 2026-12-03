# RUN: julia --project=test test/laplace_domain_errors.jl
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LinearAlgebra, SparseArrays, LogDensityProblems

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
            status = BRM._brm_spl_stage!(p, pop, start, 1.0, p.tol,
                BRM._brm_spl_search(2, (1.0,)), 1; start=true)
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
