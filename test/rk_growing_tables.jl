# test/rk_growing_tables.jl: outcome tables that grow keep one density type.
#
# A cumulative analysis replays its fit on tables that start empty and gain a
# few rows at a time (`brm_smc_update`). Under ReactiveKernels'
# `branch_arms = "all"` every such replay prepares the same density type, so the
# density compiles once: with no row, exactly one row (ReactiveKernels 0.2.218)
# or several, with equal or unequal row counts (ReactiveKernelsPPL 0.2.127), and
# whichever categories and censoring the rows reach (0.2.219: an ordinal range
# from the lowest category looks up no lower cutpoint). The Enzyme gradient's
# type still follows which tables and arms have rows, the `@test_broken` below
# (snag `ReactiveKernels/snags/branch-arms-all-ad1e2d74`). Snag
# `time-full-histor-84dce609`. Oracle for the values: the laws written out by
# hand. Synthetic data only.
#
# Run: julia --startup-file=no --project=test test/rk_growing_tables.jl
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
import LogExpFunctions

growing_model = @brm begin
    z[1:4] .~ Normal.(0, 1)
    reta = rbase .+ z[ri]
    rating .~ coarsened.(Ordinal.(Cumulative(), LogitLink(), reta, Ref(cuts)), high)
    eeta = ebase .+ z[ei]
    event .~ BernoulliLogit.(eeta)
    deta = dbase .+ z[di]
    duration .~ censored.(LogNormal.(deta, 0.8), 0.0, cap)
end
# Each table is a list of its observed rows: `(category, highest category)`,
# `outcome` and `(duration, cap)`.
function tables(ratings, events, durations)
    days(rows) = Int[mod1(i, 4) for i in eachindex(rows)]
    base(rows) = Float64[0.1 * i for i in eachindex(rows)]
    (; cuts=[-0.8, 0.6],
        rbase=base(ratings), ri=days(ratings),
        rating=Int[first(r) for r in ratings], high=Int[last(r) for r in ratings],
        ebase=base(events), ei=days(events), event=collect(Int, events),
        dbase=base(durations), di=days(durations),
        duration=Float64[first(d) for d in durations], cap=Float64[last(d) for d in durations])
end

function oracle(d, u)
    # `P(low <= Y <= high)` of a cumulative logit with three categories.
    below(k, eta) = k == 0 ? 0.0 : k == 3 ? 1.0 : LogExpFunctions.logistic(d.cuts[k] - eta)
    rated = sum(eachindex(d.rating); init=0.0) do i
        eta = d.rbase[i] + u[d.ri[i]]
        log(below(d.high[i], eta) - below(d.rating[i] - 1, eta))
    end
    happened = sum(eachindex(d.event); init=0.0) do i
        eta = d.ebase[i] + u[d.ei[i]]
        -LogExpFunctions.log1pexp(d.event[i] == 1 ? -eta : eta)
    end
    lasted = sum(eachindex(d.duration); init=0.0) do i
        law = LogNormal(d.dbase[i] + u[d.di[i]], 0.8)
        d.duration[i] < d.cap[i] ? logpdf(law, d.duration[i]) : logccdf(law, d.cap[i])
    end
    sum(x -> logpdf(Normal(0, 1), x), u) + rated + happened + lasted
end

const NONE = Int[]
growth = [
    "empty tables" => tables(NONE, NONE, NONE),
    "one row in one table" => tables([(1, 1)], NONE, NONE),
    "one row in each table" => tables([(2, 3)], [1], [(1.4, Inf)]),
    "unequal rows, the highest category" => tables([(1, 1), (3, 3)], [0], NONE),
    "ranges from the lowest category" => tables([(1, 2), (1, 3), (2, 2)], [1, 0], [(0.7, 2.0)]),
    "every category and a censored row" =>
        tables([(1, 1), (2, 2), (3, 3), (1, 2), (2, 3)], [1, 0, 1], [(0.7, 2.0), (2.0, 2.0)]),
    "equal rows" => tables([(3, 3), (3, 3)], [0, 0], [(1.0, 1.0), (3.0, Inf)]),
]

@testset "growing tables keep one density type" begin
    ad = AutoEnzyme(; mode=Enzyme.Reverse)
    u = [0.3, -0.4, 0.7, -0.1]
    # The `[ReactiveKernels] branch_arms = "all"` preference, scoped to this set.
    ReactiveKernels._with_branch_arms(:all) do
        fit = RKBRMI(growing_model(last(first(growth))))
        prepared = map(growth) do (name, data)
            name => (data, rk_logdensity_problem(reprocess(fit, data); ad_backend=ad))
        end
        reference = last(last(first(prepared)))
        @testset "$name" for (name, (data, problem)) in prepared
            @test typeof(problem.query.kernel) === typeof(reference.query.kernel)
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            @test value ≈ oracle(data, u) rtol=1e-11
            step = 1e-5
            slopes = map(eachindex(u)) do j
                shifted(s) = oracle(data, [i == j ? x + s : x for (i, x) in pairs(u)])
                (shifted(step) - shifted(-step)) / 2step
            end
            @test gradient ≈ slopes atol=1e-7 rtol=1e-7
        end
        # Once this passes, compare whole types above and drop this line.
        @test_broken allequal(typeof(problem) for (_, (_, problem)) in prepared)
    end
end
