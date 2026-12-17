# test/hsgp_uniform_rk.jl — automatic O((n + M) log(n + M)) / O(n + M)
# uniform-grid HSGP evaluation in RKBRMI formulas (snag
# `hsgp-uniform-gri-bcc91a71`, decision `2026-12-10T16-44-07-066-1u1bt0k`).
#
# Run:
#   BRM_JAX_REQUIRE=1 julia --startup-file=no --project=test test/hsgp_uniform_rk.jl [filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, Random, LinearAlgebra
using BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, ADTypes, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels

include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "jax_module_driver.jl"))

Enzyme.require_dogfood_repairs(:fftw_complex_transforms, :complex_power_derivatives)

# A small grid stores its matrix (`brm_hsgp_transform_pays`). These testsets
# build their models with the transform on every uniform grid, so that small
# models compare it with the stored matrix.
macro transform_testset(label, body)
    esc(:(@stestset $label begin
        BRM._rk_with_hsgp_transform() do
            $body
        end
    end))
end

const _U_N = 24
const _U_XU = collect(range(-1.5, 2.5; length=_U_N))
const _U_XI = sort(collect(range(-1.5, 2.5; length=_U_N)) .+ 0.03 .* sin.(1:_U_N))
const _U_YU = 0.5 .* sin.(_U_XU) .+ 0.1 .* cos.(2 .* _U_XU)
const _U_YI = 0.5 .* sin.(_U_XI) .+ 0.1 .* cos.(2 .* _U_XI)
const _U_MASK = [i % 4 != 0 for i in 1:_U_N]
const _U_G = repeat(["a", "b", "c"]; inner=8)
const _U_XU_PANEL = repeat(collect(range(-1.0, 1.8; length=8)), 3)
const _U_XI_PANEL = _U_XU_PANEL .+ 0.04 .* sin.(1:_U_N)
const _U_IDX = [mod1(3 * i, _U_N) for i in 1:_U_N]
const _U_MULT = [0.5 + 0.05 * i for i in 1:_U_N]
const _U_PG1 = repeat(["p1", "p2", "p3"], 8)
const _U_PG2 = repeat(["q1", "q2"]; inner=12)
const _U_OMEGA = [1.0 0.4 0.2; 0.4 1.0 0.3; 0.2 0.3 1.0]

const _U_BASE_U = (; x=_U_XU, y=_U_YU, mask=_U_MASK, g=_U_G, idx=_U_IDX, mult=_U_MULT,
    pg1=_U_PG1, pg2=_U_PG2, K=8, P=3.0, A=0.2, kern_code=1, Omega=_U_OMEGA)
const _U_BASE_I = (; x=_U_XI, y=_U_YI, mask=_U_MASK, g=_U_G, idx=_U_IDX, mult=_U_MULT,
    pg1=_U_PG1, pg2=_U_PG2, K=8, P=3.0, A=0.2, kern_code=1, Omega=_U_OMEGA)
const _U_PANEL_U = merge(_U_BASE_U, (; x=_U_XU_PANEL))
const _U_PANEL_I = merge(_U_BASE_I, (; x=_U_XI_PANEL))

function _check_uniform_variant(builder, data_uni, data_irr;
        check_jax::Bool=true, check_fs::Bool=true, check_enzyme::Bool=false)
    rk_uni = RKBRMI(builder(data_uni))
    rk_uni_dense = BRM._rk_with_dense_hsgp(() -> RKBRMI(builder(data_uni)))
    rep_irr = reprocess(rk_uni, data_irr)
    rep_irr_dense = BRM._rk_with_dense_hsgp(() -> reprocess(rk_uni_dense, data_irr))

    # Uniform and irregular bindings share one program text.
    @test BRM._rk_program_statements(BRM._rk_retained_program(rk_uni)) ==
        BRM._rk_program_statements(BRM._rk_retained_program(rep_irr))

    u = 0.25 .* randn(Xoshiro(17), rk_uni.model.layout.total)
    lps = Float64[]
    grads = Vector{Float64}[]
    for (case_idx, (rk_new, rk_ref)) in enumerate(((rk_uni, rk_uni_dense), (rep_irr, rep_irr_dense)))
        lp_new = Base.invokelatest(prepare_query(rk_new.model, rk_bound_plan(rk_new), :sampler), u)
        lp_ref = Base.invokelatest(prepare_query(rk_ref.model, rk_bound_plan(rk_ref), :sampler), u)
        @test lp_new ≈ lp_ref rtol=1e-11 atol=1e-11
        mu_new = Base.invokelatest(prepare_query(rk_new.model, rk_bound_plan(rk_new), (:mu,)), u)
        mu_ref = Base.invokelatest(prepare_query(rk_ref.model, rk_bound_plan(rk_ref), (:mu,)), u)
        @test mu_new ≈ mu_ref rtol=1e-11 atol=1e-11
        push!(lps, lp_new)
        if check_enzyme && case_idx == 1
            p_new = rk_logdensity_problem(rk_new; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            lp_e, g_e = LogDensityProblems.logdensity_and_gradient(p_new, u)
            @test lp_e ≈ lp_ref rtol=1e-11 atol=1e-11
            @test all(isfinite, g_e)
            q_ref = prepare_query(rk_ref.model, rk_bound_plan(rk_ref), :sampler)
            h = 1e-6
            for j in unique((1, min(2, length(u)), length(u)))
                up = copy(u); up[j] += h
                um = copy(u); um[j] -= h
                fd = (Base.invokelatest(q_ref, up) - Base.invokelatest(q_ref, um)) / (2h)
                @test g_e[j] ≈ fd rtol=1e-5 atol=1e-5
            end
            push!(grads, g_e)
        end
    end

    if check_fs
        st_uni = brm_fitted_state(rk_uni)
        st_dense = BRM._rk_with_dense_hsgp(() -> brm_fitted_state(rk_uni_dense))
        rk_from_dense = RKBRMI(builder(data_irr), st_dense)
        @test brm_fitted_state(rk_from_dense).program == st_uni.program
        lp_fs = Base.invokelatest(
            prepare_query(rk_from_dense.model, rk_bound_plan(rk_from_dense), :sampler), u)
        @test lp_fs ≈ lps[2] rtol=1e-11 atol=1e-11
    end

    if check_jax && brm_jax_require_python()
        src = jax_source(rk_uni.model, rk_bound_plan(rk_uni); values=(:mu,))
        inputs = [brm_jax_inputs(rk_uni, src), brm_jax_inputs(rep_irr, src)]
        run = brm_jax_run(src, inputs, [[u], [u]])
        @test isempty(run.module_constants["UNTRANSLATED"])
        for idx in 1:2
            p = run.datasets[idx]["points"][1]
            @test p["log_density"]["eager"] ≈ lps[idx] rtol=1e-10 atol=1e-10
            @test p["log_density"]["jit"] ≈ lps[idx] rtol=1e-10 atol=1e-10
            g_jax = vec(p["grad"])
            @test all(isfinite, g_jax)
            if check_enzyme && idx == 1
                @test g_jax ≈ grads[1] rtol=1e-9 atol=1e-9
            elseif !isempty(u)
                rk_ref_i = idx == 1 ? rk_uni_dense : rep_irr_dense
                q_ref = prepare_query(rk_ref_i.model, rk_bound_plan(rk_ref_i), :sampler)
                h = 1e-6
                for j in unique((1, min(2, length(u)), length(u)))
                    up = copy(u); up[j] += h
                    um = copy(u); um[j] -= h
                    fd = (Base.invokelatest(q_ref, up) - Base.invokelatest(q_ref, um)) / (2h)
                    @test g_jax[j] ≈ fd rtol=1e-5 atol=1e-5
                end
            end
        end
    end
end

@transform_testset "1D uniform-grid ungrouped sine kernels, Enzyme Reverse and JAX" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=8); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I; check_enzyme=true)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=8, cov=:matern12, domain=(-3.0, 4.0)); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=8, cov=:matern32, domain=(-3.0, 4.0)); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=8, cov=:matern52, domain=(-3.0, 4.0)); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
end

@transform_testset "1D uniform-grid periodic kernel, Enzyme Reverse and JAX" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 0 + hsgp(x; k=K, cov=:periodic, period=P); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I; check_enzyme=true)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 0 + hsgp(x; k=K, cov=:periodic, period=P, anchor=A, rows=mask); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
end

@transform_testset "1D uniform-grid ungrouped clamp, anchor, mask and projections" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=7, extrapolate=:clamp, anchor=A, rows=mask); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=7, orthogonal_to=:intercept); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=7, rows=mask, orthogonal_to=:intercept); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + x + hsgp(x; k=7, orthogonal_to=:linear); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=6, orthogonal_to=(pg1, pg2)); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I; check_jax=false)
end

@transform_testset "1D uniform-grid ungrouped at/multiply and k=0" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=7, at=idx, multiply=mult); y .~ Normal.(mu, 0.5) end),
        _U_BASE_U, _U_BASE_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=K); y .~ Normal.(mu, 0.5) end),
        merge(_U_BASE_U, (; K=0)), merge(_U_BASE_I, (; K=0)))
end

@transform_testset "1D uniform-grid ungrouped cov_by" begin
    # One cov_by program and one JAX module serve both sine (code=1) and
    # periodic (code=3) kernels across uniform and irregular grids.
    cov_builder(d) = @brm d begin
        mu ~ 1 + hsgp(x; k=6, cov=cov_by(kern_code, :exp_quad, :matern32, :periodic), period=P)
        y .~ Normal.(mu, 0.5)
    end
    rk_c1_u = RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=1))))
    rk_c1_i = reprocess(rk_c1_u, merge(_U_BASE_I, (; kern_code=1)))
    rk_c3_u = RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=3))))
    rk_c3_i = reprocess(rk_c3_u, merge(_U_BASE_I, (; kern_code=3)))
    @test BRM._rk_program_statements(BRM._rk_retained_program(rk_c1_u)) ==
        BRM._rk_program_statements(BRM._rk_retained_program(rk_c3_u))
    cov_cases = (
        (rk_c1_u, BRM._rk_with_dense_hsgp(() -> RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=1)))))),
        (rk_c1_i, BRM._rk_with_dense_hsgp(() -> reprocess(RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=1)))), merge(_U_BASE_I, (; kern_code=1))))),
        (rk_c3_u, BRM._rk_with_dense_hsgp(() -> RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=3)))))),
        (rk_c3_i, BRM._rk_with_dense_hsgp(() -> reprocess(RKBRMI(cov_builder(merge(_U_BASE_U, (; kern_code=3)))), merge(_U_BASE_I, (; kern_code=3))))),
    )
    cov_us = [0.25 .* randn(Xoshiro(17 + i), rk_n.model.layout.total) for (i, (rk_n, _)) in enumerate(cov_cases)]
    cov_lps = Float64[]
    for ((rk_n, rk_r), u) in zip(cov_cases, cov_us)
        lp_n = Base.invokelatest(prepare_query(rk_n.model, rk_bound_plan(rk_n), :sampler), u)
        lp_r = Base.invokelatest(prepare_query(rk_r.model, rk_bound_plan(rk_r), :sampler), u)
        @test lp_n ≈ lp_r rtol=1e-11 atol=1e-11
        mu_n = Base.invokelatest(prepare_query(rk_n.model, rk_bound_plan(rk_n), (:mu,)), u)
        mu_r = Base.invokelatest(prepare_query(rk_r.model, rk_bound_plan(rk_r), (:mu,)), u)
        @test mu_n ≈ mu_r rtol=1e-11 atol=1e-11
        push!(cov_lps, lp_n)
    end
    if brm_jax_require_python()
        src = jax_source(rk_c1_u.model, rk_bound_plan(rk_c1_u); values=(:mu,))
        inputs = [brm_jax_inputs(rk_n, src) for (rk_n, _) in cov_cases]
        run = brm_jax_run(src, inputs, [[u] for u in cov_us])
        @test isempty(run.module_constants["UNTRANSLATED"])
        for i in eachindex(cov_cases)
            p = run.datasets[i]["points"][1]
            @test p["log_density"]["eager"] ≈ cov_lps[i] rtol=1e-10 atol=1e-10
            @test p["log_density"]["jit"] ≈ cov_lps[i] rtol=1e-10 atol=1e-10
            @test all(isfinite, vec(p["grad"]))
        end
    end
end

@transform_testset "1D uniform-grid grouped by= panel and interleaved" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=6, by=g); y .~ Normal.(mu, 0.5) end),
        _U_PANEL_U, _U_PANEL_I; check_enzyme=true)
    # Shuffled / interleaved shared uniform grid (not contiguous by group).
    perm = [mod1(7 * i, _U_N) for i in 1:_U_N]
    inter_u = merge(_U_PANEL_U, (; x=_U_XU_PANEL[perm], g=_U_G[perm], y=_U_YU[perm]))
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=6, by=g); y .~ Normal.(mu, 0.5) end),
        inter_u, _U_PANEL_I; check_fs=false)
end

@transform_testset "1D uniform-grid grouped by= projections" begin
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=6, by=g, orthogonal_to=:intercept); y .~ Normal.(mu, 0.5) end),
        _U_PANEL_U, _U_PANEL_I)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + x + hsgp(x; k=6, by=g, orthogonal_to=:linear); y .~ Normal.(mu, 0.5) end),
        _U_PANEL_U, _U_PANEL_I)
end

@transform_testset "1D uniform-grid grouped by= hyper-predictors and multigroup" begin
    _check_uniform_variant(
        d -> @brm(d, begin
            mu ~ 1 + hsgp(x; k=5, by=g)
            log(length_scale(hsgp(x))) ~ 1 + (1 | g)
            log(sd(hsgp(x))) ~ 1 + (1 | g)
            y .~ Normal.(mu, 0.5)
        end), _U_PANEL_U, _U_PANEL_I; check_fs=false)
    _check_uniform_variant(
        d -> @brm(d, begin mu ~ 1 + hsgp(x; k=5, by=g, cor=multigroup(Omega, 0.5)); y .~ Normal.(mu, 0.5) end),
        _U_PANEL_U, _U_PANEL_I; check_fs=false)
end

@transform_testset "1D uniform-grid edge prediction grids and non-snapping replay" begin
    builder(d) = @brm d begin
        mu ~ 1 + hsgp(x; k=9, domain=(-3.0, 4.0))
        y .~ Normal.(mu, 0.5)
    end
    rk = RKBRMI(builder(_U_BASE_U))
    rk_dense = BRM._rk_with_dense_hsgp(() -> RKBRMI(builder(_U_BASE_U)))
    u = 0.2 .* randn(Xoshiro(31), rk.model.layout.total)
    for (label, x_pred) in (
        ("singleton", [0.4]),
        ("reversed", collect(range(2.2, -1.3; length=19))),
        ("zero-step", fill(0.6, 13)),
        ("n < M", collect(range(-1.0, 1.5; length=5))),
        ("near-uniform non-snapped",
            collect(range(-1.0, 1.5; length=15)) .+ [i == 7 ? 1e-6 : 0.0 for i in 1:15]),
    )
        design = (; x=x_pred, y=zeros(length(x_pred)))
        rep = reprocess(rk, design)
        rep_ref = BRM._rk_with_dense_hsgp(() -> reprocess(rk_dense, design))
        mu_new = Base.invokelatest(prepare_query(rep.model, rk_bound_plan(rep), (:mu,)), u)
        mu_ref = Base.invokelatest(prepare_query(rep_ref.model, rk_bound_plan(rep_ref), (:mu,)), u)
        @test mu_new ≈ mu_ref rtol=1e-11 atol=1e-11
    end
    # Empty-axis HSGP (separate axis length 0, reduced into the likelihood).
    builder_empty(d) = @brm d begin
        f ~ 0 + hsgp(t; k=6, domain=(-3.0, 4.0))
        mu ~ 1 + x
        y .~ Normal.(mu .+ sum(f), 0.5)
    end
    rk_emp = RKBRMI(builder_empty((; t=collect(range(-1.0, 1.0; length=10)), x=_U_XU, y=_U_YU)))
    rk_emp_ref = BRM._rk_with_dense_hsgp(() -> RKBRMI(builder_empty((; t=collect(range(-1.0, 1.0; length=10)), x=_U_XU, y=_U_YU))))
    rep_emp = reprocess(rk_emp, (; t=Float64[], x=_U_XU, y=_U_YU))
    rep_emp_ref = BRM._rk_with_dense_hsgp(() -> reprocess(rk_emp_ref, (; t=Float64[], x=_U_XU, y=_U_YU)))
    u_emp = 0.2 .* randn(Xoshiro(37), rk_emp.model.layout.total)
    lp_emp = Base.invokelatest(prepare_query(rep_emp.model, rk_bound_plan(rep_emp), :sampler), u_emp)
    lp_emp_ref = Base.invokelatest(prepare_query(rep_emp_ref.model, rk_bound_plan(rep_emp_ref), :sampler), u_emp)
    @test lp_emp ≈ lp_emp_ref rtol=1e-11 atol=1e-11
    f_emp = Base.invokelatest(prepare_query(rep_emp.model, rk_bound_plan(rep_emp), (:f,)), u_emp)
    f_emp_ref = Base.invokelatest(prepare_query(rep_emp_ref.model, rk_bound_plan(rep_emp_ref), (:f,)), u_emp)
    @test isempty(f_emp) && isempty(f_emp_ref)
end

@stestset "latent and multi-axis HSGP stay on direct/dense paths" begin
    rk_lat = RKBRMI(@brm _U_BASE_U begin
        eta ~ 1 + x
        mu ~ 1 + hsgp(eta; k=5, domain=(-5.0, 5.0))
        y .~ Normal.(mu, 0.5)
    end)
    prog_lat = join(BRM._rk_program_statements(BRM._rk_retained_program(rk_lat)), "\n")
    @test !occursin("brm_hsgp_uniform_grid", prog_lat)
    @test occursin("brm_hsgp_latent_eigenfunctions", prog_lat)

    rk_2d = RKBRMI(@brm _U_BASE_U begin
        mu ~ 1 + hsgp(x, mult; k=(3, 3))
        y .~ Normal.(mu, 0.5)
    end)
    prog_2d = join(BRM._rk_program_statements(BRM._rk_retained_program(rk_2d)), "\n")
    @test !occursin("brm_hsgp_uniform_grid", prog_2d)
end

@stestset "RKBRMI uses the transform where it costs less, and its storage then grows with n + M" begin
    for (label, columns, builder) in (
        ("exp_quad", 1, d -> @brm(d, begin mu ~ 1 + hsgp(x; k=K, domain=(-3.0, 3.0)); y .~ Normal.(mu, 0.5) end)),
        ("periodic", 2, d -> @brm(d, begin mu ~ 0 + hsgp(x; k=K, cov=:periodic, period=5.0); y .~ Normal.(mu, 0.5) end)),
        ("orthogonal_to=:intercept", 1, d -> @brm(d, begin mu ~ 1 + hsgp(x; k=K, domain=(-3.0, 3.0), orthogonal_to=:intercept); y .~ Normal.(mu, 0.5) end)),
    )
        # The bytes of the prepared log density, and its value against the dense program.
        function prepared(n, K; build=f -> f())
            x = collect(range(-2.0, 2.0; length=n))
            d = (; x, y=0.3 .* sin.(x), K)
            rk = build(() -> RKBRMI(builder(d)))
            q = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
            u = 0.05 .* randn(Xoshiro(11), rk.model.layout.total)
            Base.summarysize(q), Base.invokelatest(q, u)
        end
        # Few basis functions, or a small grid: the matrix is stored.
        for (n, K) in ((200, 20), (800, 50), (200, 200))
            stored, lp = prepared(n, K)
            small, lp_transform = prepared(n, K; build=BRM._rk_with_hsgp_transform)
            @test stored > 8 * columns * n * K
            n * K > 2000 && @test small < stored
            @test lp ≈ lp_transform rtol=1e-10
        end
        # One basis function per row: the transform takes over, with no switch.
        # The matrix alone is 81.9 MB (sine) or 163.8 MB (periodic) at 3200.
        @test first(prepared(3200, 3200)) < 15_000_000
        sizes = [first(prepared(n, n; build=BRM._rk_with_hsgp_transform)) for n in (800, 3200)]
        @test sizes[2] < 6.0 * sizes[1]
    end
end
