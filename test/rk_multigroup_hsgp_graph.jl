# BRM_JAX_REQUIRE=1 RK_JAX_PYTHON=<python with jax> julia --project=test test/rk_multigroup_hsgp_graph.jl
using Test, ADTypes, Enzyme, LogDensityProblems
using BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
include("jax_module_driver.jl")

const isotropic = @brm begin
    Omega ~ LKJCholesky(G, 2.0)
    tau ~ LogNormal(0.0, 1.0)
    mu ~ 1 + hsgp(t; k=K, by=g, cor=multigroup(Omega, tau))
    y .~ Normal.(mu, 1.0)
end

const anisotropic = @brm begin
    Omega ~ LKJCholesky(G, 2.0)
    tau ~ LogNormal(0.0, 1.0)
    mu ~ 1 + hsgp(t, x; k=(2, 3), by=g, iso=false, cor=multigroup(Omega, tau))
    y .~ Normal.(mu, 1.0)
end

function multigroup_data(G, K, n)
    t = collect(range(-1.0, 1.0; length=n))
    (; G, K, t, x=cos.(2 .* t), g=mod1.(1:n, G), y=sin.(3 .* t))
end

function check_multigroup_jax(builder, datasets)
    backends = [RKBRMI(builder(data)) for data in datasets]
    rk = first(backends)
    src = jax_source(rk.model, rk_bound_plan(rk); values=(:mu,))
    @test src isa JAXSource
    brm_jax_require_python() || return
    us = [[zeros(rk.model.layout.total), [0.37sin(i) for i in 1:rk.model.layout.total]]
          for rk in backends]
    inputs = [brm_jax_inputs(rk, src) for rk in backends]
    run = brm_jax_run(src, inputs, us)
    @test isempty(run.module_constants["UNTRANSLATED"])
    for (rk, dataset, locations) in zip(backends, run.datasets, us)
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        mu = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
        for (u, p) in zip(locations, dataset["points"])
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            @test p["constrain_jit"]["mu"] ≈ Base.invokelatest(mu, u) atol=1e-11
            @test p["log_density"]["jit"] ≈ value atol=1e-11
            @test p["grad_eager"] ≈ gradient atol=1e-10 rtol=1e-10
            @test p["grad_args"]["ok"]
            @test p["grad_args"]["value"] ≈ gradient atol=1e-10 rtol=1e-10
        end
    end
end

@testset "multigroup HSGP JAX density and reverse gradient" begin
    check_multigroup_jax(isotropic, [multigroup_data(2, 3, 8), multigroup_data(3, 5, 12)])
    check_multigroup_jax(anisotropic, [multigroup_data(3, 2, 15)])
end

# Where the coherence has no factor, `log_density` is -inf, as the native sampler's
# -Inf (test/rk_rejected_factorization.jl), and the next call is evaluated as before.
@testset "multigroup HSGP JAX density at a point without a Cholesky factor" begin
    rk = RKBRMI(isotropic(multigroup_data(3, 3, 8)))
    names = string.(coordinate_names(rk.model.layout))
    good = [0.37sin(i) for i in eachindex(names)]
    bad = copy(good)
    # An infinite squared length scale times a zero Gram scale is NaN.
    bad[only(findall(name -> occursin("rho", name), names))] = 800.0
    bad[only(findall(==("tau"), names))] = -800.0
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.logdensity(problem, bad) == -Inf
    src = jax_source(rk.model, rk_bound_plan(rk))
    if brm_jax_require_python()
        run = brm_jax_run(src, [brm_jax_inputs(rk, src)], [[bad, good]];
            forms=("log_density.eager", "log_density.jit"))
        rejected, accepted = only(run.datasets)["points"]
        expected = LogDensityProblems.logdensity(problem, good)
        for form in ("eager", "jit")
            @test rejected["log_density"][form] == -Inf
            @test accepted["log_density"][form] ≈ expected atol=1e-11
        end
    end
end

# With its checks only on request, the same model's module needs no fork of JAX.
@testset "multigroup HSGP JAX module for a released JAX" begin
    rk = RKBRMI(isotropic(multigroup_data(3, 3, 8)))
    u = [0.37sin(i) for i in 1:rk.model.layout.total]
    src = jax_source(rk.model, rk_bound_plan(rk); runtime_checks=:debug_check)
    @test "jax" in jax_requirements(src)
    @test !occursin("has_error", src.text)
    @test !("jax" in jax_requirements(jax_source(rk.model, rk_bound_plan(rk))))
    if brm_jax_require_python()
        run = brm_jax_run(src, [brm_jax_inputs(rk, src)], [[u]];
            forms=("log_density.eager", "log_density.jit"))
        density = only(only(run.datasets)["points"])["log_density"]
        expected = LogDensityProblems.logdensity(rk_logdensity_problem(rk; ad_backend=nothing), u)
        @test density["eager"] ≈ expected atol=1e-11
        @test density["jit"] ≈ expected atol=1e-11
    end
end
