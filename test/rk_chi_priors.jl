# test/rk_chi_priors.jl — `Chi(nu)` and `Chisq(nu)` as sampled-parameter priors
# on RKBRMI (snag rkbrmi-chi-and-c-9bbc158b): a declared vector whose elements
# take one degree of freedom each from a data vector (the diagonal of a Bartlett
# factor of a Wishart(k, I) shape, `A[j, j] ~ Chi(k - j + 1)`), a scalar whose
# `nu` is scalar data, and a normalized `truncated` Chi. Both families take the
# log transform of the other positive families.
#
# Checks: an independent Distributions.jl oracle (value, and the native Enzyme
# Reverse gradient against its finite differences), complete printed-source
# replay, one program for two values of `nu` (user principle `0ikeidi`: numeric
# values are runtime inputs), prior draws, and, for `Chisq`, the compiled Stan
# program of the same BRMI (Stan's `chi_square`; Stan has no Chi density).
#
# Run: julia --startup-file=no --project=test test/rk_chi_priors.jl [testset substring ...]

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "rk_program_text.jl"))
using Random

const BARTLETT = @brm begin
    bd[1:n3] .~ Chi.(df)
    y .~ Normal.(bd, 1.0)
end

const CHISQ_SCALE = @brm begin
    s ~ Chisq(nu)
    y .~ Normal.(0.0, s)
end

const TRUNCATED_CHI = @brm begin
    t ~ truncated(Chi(3.0), 0.5, 2.5)
    y .~ Normal.(t, 1.0)
end

const BARTLETT_DATA = (; df=[3.0, 2.0, 1.0], n3=3, y=[0.5, 1.0, 2.0])
const CHISQ_DATA = (; nu=3.5, y=[0.5, -1.0, 2.0])
const PROBES = (zeros(3), fill(0.13, 3), [-0.4, 0.2, 0.5])

bartlett_oracle(data) = u -> sum(logpdf.(Chi.(data.df), exp.(u))) + sum(u) +
    sum(logpdf.(Normal.(exp.(u), 1.0), data.y))

@testset "RKBRMI Chi and Chisq priors" begin

@stestset "a declared vector takes one Chi law per element" begin
    original = deepcopy(BARTLETT_DATA)
    rk, problem = consumer_problem(BARTLETT(BARTLETT_DATA))
    names = coordinate_names(rk.model.layout)
    @test names == [Symbol("bd.$i") for i in 1:3]
    oracle = bartlett_oracle(BARTLETT_DATA)
    for u in PROBES
        check_consumer_point(problem, u, oracle)
    end
    @test BARTLETT_DATA == original
end

@stestset "a scalar Chisq reads its degrees of freedom at run time" begin
    rk, problem = consumer_problem(CHISQ_SCALE(CHISQ_DATA))
    @test coordinate_names(rk.model.layout) == [:s]
    oracle = u -> logpdf(Chisq(CHISQ_DATA.nu), exp(only(u))) + only(u) +
        sum(logpdf.(Normal(0.0, exp(only(u))), CHISQ_DATA.y))
    for u in ([0.0], [0.4], [-0.7])
        check_consumer_point(problem, u, oracle)
    end
end

# The degrees of freedom are inputs: another value emits the same program and
# binds the new value.
@stestset "another nu emits the same program" begin
    for (builder, data, changed) in (
            (BARTLETT, BARTLETT_DATA, merge(BARTLETT_DATA, (; df=[5.0, 4.0, 3.0]))),
            (CHISQ_SCALE, CHISQ_DATA, merge(CHISQ_DATA, (; nu=6.0))))
        a, b = RKBRMI(builder(data)), RKBRMI(builder(changed))
        ea, eb = BRM._rk_emit_ast(a.plan), BRM._rk_emit_ast(b.plan)
        @test ea.main == eb.main
        @test ea.defs == eb.defs
        @test rk_program_text(a.model) == rk_program_text(b.model)
        @test coordinate_names(a.model.layout) == coordinate_names(b.model.layout)
        source = sprint(Base.show_unquoted, ea.main)
        @test occursin(builder === BARTLETT ? "Chi" : "Chisq", source)
        builder === CHISQ_SCALE && @test !occursin("3.5", source)
    end
    problem = rk_logdensity_problem(RKBRMI(BARTLETT(merge(BARTLETT_DATA,
        (; df=[5.0, 4.0, 3.0])))); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    oracle = bartlett_oracle(merge(BARTLETT_DATA, (; df=[5.0, 4.0, 3.0])))
    for u in PROBES
        @test LogDensityProblems.logdensity(problem, u) ≈ oracle(u) atol=2e-11 rtol=2e-11
    end
end

@stestset "truncated Chi is the normalized truncated density" begin
    rk, problem = consumer_problem(TRUNCATED_CHI((; y=[0.4, 1.9])))
    @test coordinate_names(rk.model.layout) == [:t]
    law = truncated(Chi(3.0), 0.5, 2.5)
    oracle = function (u)
        t = uniform_value(only(u), 0.5, 2.5)
        logpdf(law, t) + uniform_logjac(only(u), 0.5, 2.5) +
            sum(logpdf.(Normal(t, 1.0), [0.4, 1.9]))
    end
    for u in ([0.0], [0.6], [-1.1])
        check_consumer_point(problem, u, oracle)
    end
end

@stestset "prior draws follow the Chi laws" begin
    prior = RKBRMI(BARTLETT((; df=[3.0, 2.0, 1.0], n3=3)))
    draws = rk_prior_draws(prior, 4096; seed=611)
    values = rk_draw_values(prior, draws, (:bd,)).bd
    @test length(values) == 4096
    @test all(v -> length(v) == 3 && all(>(0), v), values)
    for (j, k) in enumerate((3.0, 2.0, 1.0))
        column = [v[j] for v in values]
        @test mean(column) ≈ mean(Chi(k)) atol=0.04
        @test var(column) ≈ var(Chi(k)) atol=0.04
    end
end

@stestset "Chisq agrees with the compiled Stan program" begin
    brmi = CHISQ_SCALE(CHISQ_DATA)
    rk, problem = consumer_problem(brmi)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(brmi, "rk-chisq-scale")
    @test occursin("chi_square", StanBlocks.stan_code(sb))
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    for u in ([0.0], [0.4], [-0.7])
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            brm_rk_to_stan(transport, u); propto=false, jacobian=true)
        @test value ≈ stan_value atol=1e-10 rtol=1e-11
        @test gradient ≈ brm_stan_to_rk(transport, stan_gradient) atol=1e-9 rtol=1e-10
    end
end

# A random-effect scale takes the law as written (no `restricted` wrapper):
# against the same model with an Exponential(1) scale, every other term is
# shared, so the densities differ by exactly the two scale laws.
@stestset "a group scale takes a Chi law as written" begin
    data = (; g=[1, 1, 2, 2, 3, 3], y=[0.3, -0.2, 1.1, 0.8, -0.5, 0.1])
    chi = @brm begin
        mu ~ 1 + (1 | g)
        sd(mu, g) ~ Chi(2.0)
        y .~ Normal.(mu, 1.0)
    end
    expo = @brm begin
        mu ~ 1 + (1 | g)
        sd(mu, g) ~ Exponential(1.0)
        y .~ Normal.(mu, 1.0)
    end
    a, b = RKBRMI(chi(data)), RKBRMI(expo(data))
    source = sprint(Base.show_unquoted, BRM._rk_emit_ast(a.plan).main) *
        join(string.(values(BRM._rk_emit_ast(a.plan).defs)))
    @test occursin("Chi", source)
    @test !occursin(r"restricted\.?\(\s*Chi", source)
    names = coordinate_names(a.model.layout)
    @test names == coordinate_names(b.model.layout)
    println("RK_NAMES=", names); flush(stdout)
    scale = findall(n -> occursin(r"sd|tau", string(n)), names)
    @test length(scale) == 1
    pa = rk_logdensity_problem(check_rk_source_roundtrip(a);
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    pb = rk_logdensity_problem(b; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in (zeros(length(names)), collect(range(-0.3, 0.4; length=length(names))))
        tau = exp(u[only(scale)])
        @test LogDensityProblems.logdensity(pa, u) - LogDensityProblems.logdensity(pb, u) ≈
            logpdf(Chi(2.0), tau) - logpdf(Exponential(1.0), tau) atol=1e-10 rtol=1e-11
    end
end

@stestset "Chi and Chisq take one argument" begin
    @test_throws "prior `Chi` needs 1 argument(s), got 2" BRM._brm_rk_plan(@brm(begin
        c ~ Chi(3.0, 1.0)
        y .~ Normal.(c, 1.0)
    end)((; y=[0.1])))
end

end
