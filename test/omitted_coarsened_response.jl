# test/omitted_coarsened_response.jl — prior draws from a coarsened explicit-threshold
# `Ordinal` whose response is omitted (snag build-an-rkbrmi-caf6d77f):
#
#     lo .~ coarsened.(Ordinal.(Cumulative(), LogitLink(), eta[pos], Ref(cuts)), hi)
#
# With `lo` omitted, this is an omitted response, just as the base `Ordinal`
# is, not a formula predictor. It draws single categories from the base law and
# is conditioned on no endpoint, so `hi` is never read and may be omitted too.
# When `lo` is bound, each row still contributes the log of the base law's mass
# over its code range `lo[i]:hi[i]`.
#
# Oracle: the priors written out with Distributions.jl, plus the executable
# `Ordinal`'s `probs` at the same point. Every prior is on an unbounded support,
# so the unconstrained point is the constrained one and no Jacobian enters.
#
# Run: julia --startup-file=no --project=test test/omitted_coarsened_response.jl [filter...]
using Test
using BayesianRegressionModels, Distributions, LogDensityProblems
using StanBlocks
using Statistics: mean, var
const BridgeStan = StanBlocks.BridgeStan
# `import`, not `using`: an older ReactiveKernelsPPL exported its own link tags.
import ReactiveKernels, ReactiveKernelsPPL
import Enzyme
using DifferentiationInterface: AutoEnzyme

include(joinpath(@__DIR__, "testset_filter.jl"))

const BRM = BayesianRegressionModels

builder(d) = @brm d begin
    eta ~ 0 + x
    effect(eta, x) ~ Normal(0, 1)
    c1 ~ Normal(0, 1)
    cuts = [c1, c1 + 1.0]
    lo .~ coarsened.(Ordinal.(Cumulative(), LogitLink(), eta[pos], Ref(cuts)), hi)
end

const X, POS = [1.0, 2.0, 3.0, 4.0], [1, 3, 4]
const OBSERVED = (; x = X, pos = POS, lo = [1, 2, 3], hi = [1, 3, 3])
const OMIT_LO = (; x = X, pos = POS, hi = [1, 3, 3])
const OMIT_LO_WIDE = (; x = X, pos = POS, hi = [3, 3, 3])   # other bounds, same model
const OMIT_BOTH = (; x = X, pos = POS)
const PRIOR_DATA = (OMIT_LO, OMIT_LO_WIDE, OMIT_BOTH)

roles(brmi) = Dict(k => BRM._brm_operation_role(parent(v))
                   for (k, v) in BRM._brm_operation_entries(brmi))

function observed_oracle(b, c1)
    lp = logpdf(Normal(0, 1), b) + logpdf(Normal(0, 1), c1)
    for i in eachindex(OBSERVED.lo)
        p = probs(Ordinal(Cumulative(), LogitLink(), b * X[POS[i]], [c1, c1 + 1.0]))
        lp += log(sum(p[OBSERVED.lo[i]:OBSERVED.hi[i]]))
    end
    lp
end

@stestset "an omitted coarsened response is a sampled declaration, not a predictor" begin
    @test roles(builder(OBSERVED))[:lo] === :observation
    for d in (OMIT_LO, OMIT_BOTH)
        r = roles(builder(d))
        @test r[:lo] === :parameter
        @test r[:eta] === :predictor
    end
end

@stestset "the observed declaration still contributes each row's interval mass" begin
    sb = SBBRMI(builder(OBSERVED); mod = @__MODULE__)
    problem = StanBlocks.stan_instantiate(sb)
    @test BridgeStan.param_unc_names(problem.model) == ["pop_eta_beta_pop.1", "c1"]
    rk = RKBRMI(builder(OBSERVED))
    rk_problem = rk_logdensity_problem(rk; ad_backend = AutoEnzyme(; mode = Enzyme.Reverse))
    @test LogDensityProblems.dimension(rk_problem) == 2
    for (b, c1) in ((0.3, -0.4), (-0.7, 0.9))
        expected = observed_oracle(b, c1)
        @test BridgeStan.log_density(problem.model, [b, c1]; propto = false,
            jacobian = true) ≈ expected rtol = 1e-10
        u = [c1, b]
        restored = rk_restore_draws(rk, reshape(u, :, 1))
        @test vec(restored.c1) == [c1] && vec(restored.pop_eta.beta_pop) == [b]
        @test LogDensityProblems.logdensity(rk_problem, u) ≈ expected rtol = 1e-10
    end
end

@stestset "SBBRMI: prior draws from the base Ordinal, whatever the bounds" begin
    programs = [StanBlocks.stan_code(SBBRMI(builder(d); mod = @__MODULE__))
                for d in PRIOR_DATA]
    # No endpoint is read: the bounds, and whether they are bound, leave the
    # program unchanged.
    @test allequal(programs)
    @test !occursin(r"\bhi\b", first(programs))
    @test StanBlocks.stanc_check(first(programs); warn_pedantic = false).ok
    for d in (OMIT_LO, OMIT_BOTH)
        sb = SBBRMI(builder(d); mod = @__MODULE__)
        declaration = only(x for x in generative_plan(sb).declarations if x.target === :lo)
        @test declaration.role === :observation
        @test declaration.family === BRM.brm_ordinal_explicit
        @test isnothing(declaration.data_source)
        @test brm_output(brm_descriptor(sb), :lo; role = :posterior_predictive).name === :lo_gen
    end
    runs = map(PRIOR_DATA) do d
        problem = StanBlocks.stan_instantiate(SBBRMI(builder(d); mod = @__MODULE__))
        @test LogDensityProblems.dimension(problem) == 0
        names = BridgeStan.param_names(problem.model; include_tp = true, include_gq = true)
        rng = BridgeStan.StanRNG(problem.model, 20261221)
        draws = [BridgeStan.param_constrain(problem.model, Float64[];
                     include_tp = true, include_gq = true, rng) for _ in 1:3000]
        (; names, draws)
    end
    # The same seed draws the same parameters and categories, whatever `hi` was.
    @test allequal(r.names for r in runs)
    @test allequal(r.draws for r in runs)
    (; names, draws) = first(runs)
    column(n) = [d[findfirst(==(n), names)] for d in draws]
    c1 = column("c1")
    @test mean(c1) ≈ 0.0 atol = 0.1
    @test var(c1) ≈ 1.0 atol = 0.1
    for i in eachindex(POS)
        drawn = column("lo_gen.$i")
        @test drawn == column("lo.$i")
        @test all(in(1:3), drawn)
        # Single categories from the uncoarsened law: each category's frequency
        # against its probability averaged over the same draws' parameters.
        eta = column("eta.$(POS[i])")
        expected = mean(probs(Ordinal(Cumulative(), LogitLink(), eta[j], [c1[j], c1[j] + 1.0]))
                        for j in eachindex(drawn))
        @test maximum(abs.([mean(==(k), drawn) for k in 1:3] .- expected)) < 0.04
    end
    # Unconditioned: row 1's bound `hi = 1` does not cap its draws.
    @test any(>(OMIT_LO.hi[1]), column("lo_gen.1"))
end

@stestset "RKBRMI: prior draws from the base Ordinal, whatever the bounds" begin
    mains = [BRM._rk_emit_ast(BRM._brm_rk_plan(builder(d))).main for d in PRIOR_DATA]
    @test allequal(mains)
    source = string(first(mains))
    @test occursin("lo .~ Ordinal.(Cumulative(), LogitLink(), eta[pos], Ref(cuts), 1.0)", source)
    @test !occursin("coarsened", source)
    @test !occursin(r"\bhi\b", source)
    # RKPPL draws an unconditioned `Ordinal`, reading its tags as spelling, from
    # 0.2.123 (its snag `unconditioned-or-922e9bc8`).
    draws = map(PRIOR_DATA) do d
        rk = RKBRMI(builder(d))
        @test rk.model.layout.total == 0
        rk_draw_values(rk, rk_prior_draws(rk, 3000; seed = 20261221), (:eta, :cuts))
    end
    # The same seed draws the same parameters, whatever `hi` was.
    @test allequal(v.eta for v in draws)
    @test allequal(v.cuts for v in draws)
    c1 = first.(first(draws).cuts)
    @test mean(c1) ≈ 0.0 atol = 0.1
    @test var(c1) ≈ 1.0 atol = 0.1
    @test all(c -> c[2] == c[1] + 1.0, first(draws).cuts)
end

# In a `@plate` cell the response may be omitted too; `hi` stays bound there,
# since it is a cell argument.
cell_builder(d) = @brm d begin
    c[1:2] .~ Normal.(0.0, 1.0)
    rows = groups(examiner => exids)
    @plate for e in eachindex(exids)
        lo[rows[e]] .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta_data[rows[e]],
            Ref(c), 1.5), hi[rows[e]])
    end
end
const CELL_PRIOR = (; examiner = [1, 1, 2], exids = [1, 2], eta_data = [0.2, -0.1, 0.4],
    hi = [2, 2, 3])

@stestset "a @plate cell's omitted coarsened response draws the joint prior" begin
    sb = SBBRMI(cell_builder(CELL_PRIOR); mod = @__MODULE__)
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic = false).ok
    @test LogDensityProblems.dimension(StanBlocks.stan_instantiate(sb)) == 0
    rk = RKBRMI(cell_builder(CELL_PRIOR))
    @test rk.model.layout.total == 0
    c = rk_draw_values(rk, rk_prior_draws(rk, 3000; seed = 3), (:c,)).c
    @test mean(first.(c)) ≈ 0.0 atol = 0.1
    @test var(first.(c)) ≈ 1.0 atol = 0.1
end
