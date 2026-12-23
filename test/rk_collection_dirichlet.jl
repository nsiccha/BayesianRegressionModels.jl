module CollectionDirichletTest
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions
using ReactiveKernelsJAX
using Enzyme, ADTypes, LogDensityProblems
include("jax_module_driver.jl")

# Each keyed record draws its own Dirichlet simplex, sized by its own data
# (snag rkbrmi-keyed-col-3f624f6a).

# The reported form: the total of each simplex is one.
@brm function total(entry)
    w ~ Dirichlet(entry.n, 1.0)
    return sum(w)
end
const totals = @brm begin
    for entry in records
        a[entry.id] ~ total(entry)
    end
    y .~ Normal.(a, 1.0)
end

# The first share, unlike sum(w), distinguishes two independent draws.
@brm function first_share(entry)
    w ~ Dirichlet(entry.n, 1.0)
    return w[1]
end
const collection = @brm begin
    for entry in records
        a[entry.id] ~ first_share(entry)
    end
    y .~ Normal.(a, 1.0)
end

const single = @brm begin
    w ~ Dirichlet(n, 1.0)
    first_weight = w[1]
    y .~ Normal.(first_weight, 1.0)
end

function sampler(rk, u)
    query = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
    Base.invokelatest(query, u)
end

function reference(u, obs)
    rk = RKBRMI(single((; n=length(u) + 1, y=[obs])))
    draws = reshape(u, length(u), 1)
    value = only(rk_draw_values(rk, draws, (:first_weight,)).first_weight)
    (; value, lp=sampler(rk, u))
end

const widths = ((2, 2), (1, 1), (1, 7))
coordinates(na, nb) = [(-1)^i * i / 5 for i in 1:(na - 1) + (nb - 1)]

@testset "Independent Dirichlet draws in keyed components" begin
    @testset "widths $na and $nb" for (na, nb) in widths
        records = [(; id=:a, n=na), (; id=:b, n=nb)]
        y = [0.2, 0.6]
        u = coordinates(na, nb)
        d = length(u)
        draws = reshape(u, d, 1)

        reported = RKBRMI(totals((; records, y)))
        @test reported.model.layout.total == d
        @test only(rk_draw_values(reported, draws, (:a,)).a) ≈ [1.0, 1.0]

        a = reference(u[1:na-1], y[1])
        b = reference(u[na:end], y[2])
        rk = RKBRMI(collection((; records, y)))
        @test rk.model.layout.total == d
        @test sampler(rk, u) ≈ a.lp + b.lp
        @test only(rk_draw_values(rk, draws, (:a,)).a) ≈ [a.value, b.value]

        # A new row order leaves the packed coordinates attached to the same keys.
        reordered = reprocess(rk, (; records=reverse(records), y=reverse(y)))
        @test only(rk_draw_values(reordered, draws, (:a,)).a) ≈ [b.value, a.value]
    end
end

@testset "JAX keyed Dirichlet components match the native target" begin
    for (na, nb) in widths
        brm_jax_require_python() || break
        records = [(; id=:a, n=na), (; id=:b, n=nb)]
        rk = RKBRMI(collection((; records, y=[0.2, 0.6])))
        src = jax_source(rk.model, rk_bound_plan(rk))
        u = coordinates(na, nb)
        run = brm_jax_run(src, [rk_bound_data(rk, src)], [[u]])
        @test isempty(run.module_constants["UNTRANSLATED"])
        p = only(only(run.datasets)["points"])
        lp = sampler(rk, u)
        @test p["log_density"]["eager"] ≈ lp atol=1e-12
        @test p["log_density"]["jit"] ≈ lp atol=1e-12
        isempty(u) && continue
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ lp atol=1e-12
        @test vec(p["grad_eager"]) ≈ gradient atol=1e-10
        @test vec(p["grad"]) ≈ gradient atol=1e-10
    end
end
end
