# test/hsgp_matern.jl — `hsgp(...; cov=:matern12 | :matern32 | :matern52)` on
# SBBRMI and RKBRMI (decision 0l5dowx; snag hsgp-term-matern-92c0b5d7).
#
# Run: julia --project=test test/hsgp_matern.jl
# Set BRM_GP_RUNTIME=0 to skip the BridgeStan gate.
#
# A Matérn term keeps the squared-exponential sine basis and weights basis
# function `b` by the square root of the Matérn spectral density at its
# frequencies `omega2[b, :]`. Every reference below is rebuilt here: the
# d-dimensional density from Rasmussen & Williams (2006, eq. 4.15), the
# one-dimensional `diagSPD_Matern12/32/52` transcribed from EpiNow2
# (inst/stan/functions/gaussian_process.stan, MIT), the closed-form kernels,
# and the length-scale floor's constants from Riutort-Mayol et al. (2023),
# so the tests cannot agree with the implementation by construction.

using Test
using BayesianRegressionModels
using StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
using LinearAlgebra, Random
using LogDensityProblems
using Enzyme, WarmupHMC
using DifferentiationInterface: AutoEnzyme
using SpecialFunctions: gamma
using Distributions: Normal, LogNormal, LKJCholesky
include(joinpath(@__DIR__, "rk_program_text.jl"))

const BRM = BayesianRegressionModels
const MATERN_RUNTIME = get(ENV, "BRM_GP_RUNTIME", "1") != "0"
const MATERN_CACHE = joinpath(tempdir(), "brm-hsgp-matern")
const KERNELS = (matern12=0.5, matern32=1.5, matern52=2.5)

# ---------------------------------------------------------------- references

# Rasmussen & Williams (2006) eq. 4.15 in angular frequency, one length scale
# per axis (an anisotropic kernel is the isotropic one on `x ./ rho`).
ref_spd(omega2, sigma, rho, nu) = begin
    d = length(omega2)
    rhos = rho isa Number ? fill(rho, d) : rho
    sigma^2 * 2^d * pi^(d / 2) * gamma(nu + d / 2) * (2nu)^nu / gamma(nu) *
        prod(rhos) * (2nu + sum(rhos .^ 2 .* omega2))^(-(nu + d / 2))
end
ref_weights(omega2::AbstractMatrix, sigma, rho, nu) =
    [sqrt(ref_spd(omega2[b, :], sigma, rho, nu)) for b in axes(omega2, 1)]

# EpiNow2's one-dimensional Matérn weights, `alpha` the marginal SD, `L` the
# half-width and `M` the number of basis functions.
diagSPD_Matern12(alpha, rho, L, M) = begin
    lambda = [(pi / (2L) * j)^2 for j in 1:M]
    alpha .* sqrt.(2 ./ (1 / rho .+ rho .* lambda))
end
diagSPD_Matern32(alpha, rho, L, M) = begin
    lambda = [(pi / (2L) * j)^2 for j in 1:M]
    2 * alpha * (sqrt(3) / rho)^1.5 ./ (3 / rho^2 .+ lambda)
end
diagSPD_Matern52(alpha, rho, L, M) = begin
    lambda = [(pi / (2L) * j)^2 for j in 1:M]
    alpha .* sqrt.(16 * (sqrt(5) / rho)^5 ./ (3 .* (5 / rho^2 .+ lambda) .^ 3))
end
const DIAGSPD = (matern12=diagSPD_Matern12, matern32=diagSPD_Matern32,
                 matern52=diagSPD_Matern52)

# The closed-form kernels at distance `r`.
ref_kernel(nu, r, sigma, rho) = begin
    s = abs(r) / rho
    sigma^2 * (nu == 0.5 ? exp(-s) :
        nu == 1.5 ? (1 + sqrt(3) * s) * exp(-sqrt(3) * s) :
        (1 + sqrt(5) * s + 5s^2 / 3) * exp(-sqrt(5) * s))
end

# The one-dimensional sine basis on the interval `center ± L`: BRM's interval
# law is the axis mean, widened to `c` times the largest deviation from it.
ref_fit(x, c) = (m = sum(x) / length(x); (m, c * maximum(abs.(x .- m))))
ref_basis(x, (center, L), M) =
    [sin(j * pi * (xi - center + L) / (2L)) / sqrt(L) for xi in x, j in 1:M]
ref_omega2((_, L), M) = reshape([(j * pi / (2L))^2 for j in 1:M], M, 1)

# The squared-exponential floor of one axis, `(4L/pi) sqrt(log(100) / (m^2 - 1))`.
ref_exp_quad_floor(L, m) = m == 1 ? 0.0 : (4L / pi) * sqrt(log(100) / (m^2 - 1))

# ------------------------------------------------- the floor's constants

# Riutort-Mayol et al. (2023, eq. 21): the fewest basis functions `m` whose
# covariance misses the kernel's by less than 1% in total variation over the
# lags within the half-range `S`, with `L = c S`. Its eqs. 22, 24 and 26 fit
# `m = const * c / (rho / S)` with const 1.75 (squared exponential), 3.42
# (Matérn 3/2) and 2.65 (Matérn 5/2). `rm_constant` is the median of
# `m * rho / (c S)` over the grid on which the paper fits them.
rm_spd(nu, w, l) = isinf(nu) ? sqrt(2pi) * l * exp(-l^2 * w^2 / 2) :
    2sqrt(pi) * gamma(nu + 0.5) / gamma(nu) * (2nu)^nu * l * (2nu + w^2 * l^2)^(-(nu + 0.5))
rm_kernel(nu, t, l) = isinf(nu) ? exp(-(t / l)^2 / 2) : ref_kernel(nu, t, 1.0, l)
function rm_min_m(nu, l, c; S=1.0, mmax=3000, nt=4001)
    L = c * S
    lags = range(-S, S; length=nt)
    exact = rm_kernel.(nu, lags, l)
    total = sum(exact)
    approx = zeros(nt)
    for j in 1:mmax
        w = j * pi / (2L)
        s0 = sin(w * L)
        abs(s0) > 1e-12 && (approx .+= (rm_spd(nu, w, l) * s0 / L) .* sin.(w .* (lags .+ L)))
        sum(abs.(exact .- approx)) < 0.01 * total && return j
    end
    error("no m below $mmax")
end
median_of(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)
# `cmin` is the smallest boundary factor, in units of `rho / S`, the paper
# admits for each kernel (3.2, 4.1, 4.5; 6.0 for Matérn 1/2, whose short
# lags need the widest margin).
function rm_constant(nu, cmin)
    found = Float64[]
    for c in (1.2, 1.5, 2.0, 2.5, 3.0, 4.0), fraction in (0.25, 0.35, 0.5, 0.7, 1.0)
        l = fraction * c / cmin
        m = rm_min_m(nu, l, c)
        m >= 8 && push!(found, m * l / c)
    end
    median_of(found)
end

@testset "the floor's kernel constants re-derive from the paper's criterion" begin
    published = (exp_quad=1.75, matern52=2.65, matern32=3.42)
    derived = (exp_quad=rm_constant(Inf, 3.2), matern52=rm_constant(2.5, 4.1),
               matern32=rm_constant(1.5, 4.5))
    ratios = [published[k] / derived[k] for k in keys(published)]
    # The evaluation reproduces the three published constants to within a
    # common few percent, ...
    @test all(r -> 1.0 < r < 1.05, ratios)
    @test maximum(ratios) - minimum(ratios) < 0.01
    # ... and the Matérn 1/2 constant is its evaluation on that scale.
    matern12 = rm_constant(0.5, 6.0) * sum(ratios) / length(ratios)
    @test round(matern12; digits=2) == 8.88
    for (cov, value) in pairs(merge(published, (; matern12=8.88)))
        @test BRM._BRM_HSGP_FLOOR_CONSTANTS[cov] == value
    end
    @test BRM._brm_hsgp_floor_factor(:exp_quad) === 1.0
end

# ------------------------------------------------------------- mathematics

@testset "Matérn weights: the d-dimensional density and EpiNow2's diagSPD" begin
    L, M = 3.7, 12
    omega2 = ref_omega2((0.0, L), M)
    for (cov, nu) in pairs(KERNELS), (sigma, rho) in ((0.7, 0.4), (1.3, 2.1))
        helper = BRM.StatisticalPreparation.hsgp_matern_sqrt_spd(omega2, sigma, rho, nu)
        @test helper ≈ ref_weights(omega2, sigma, rho, nu) rtol=1e-12
        @test helper ≈ DIAGSPD[cov](sigma, rho, L, M) rtol=1e-9
    end
    # Two axes, isotropic and anisotropic.
    state = BRM._brm_hsgp_basis_state(([0.1, 0.5, 1.4, 2.0], [-1.0, 0.3, 0.2, 0.9]),
        (4, 3), :matern32, false, nothing;
        fits=BRM._brm_fit_hsgp(([0.1, 0.5, 1.4, 2.0], [-1.0, 0.3, 0.2, 0.9]), (4, 3), (1.5, 1.5)))
    for nu in values(KERNELS), rho in (0.8, [0.6, 1.7])
        @test BRM.StatisticalPreparation.hsgp_matern_sqrt_spd(state.omega2, 1.1, rho, nu) ≈
            ref_weights(state.omega2, 1.1, rho, nu) rtol=1e-12
    end
end

@testset "the weighted sine basis reproduces each Matérn kernel" begin
    x = collect(range(-1.0, 1.0; length=9))
    sigma, rho = 0.9, 0.5
    fit = (0.0, 3.0)
    for (cov, nu) in pairs(KERNELS)
        M = 600
        PHI = ref_basis(x, fit, M)
        q = ref_weights(ref_omega2(fit, M), sigma, rho, nu)
        K = (PHI .* transpose(q)) * transpose(PHI .* transpose(q))
        exact = [ref_kernel(nu, xi - xj, sigma, rho) for xi in x, xj in x]
        # The boundary factor 3 leaves the reflection's error; the rough
        # Matérn 1/2 also converges slowly in `M`.
        @test maximum(abs, K .- exact) < (nu == 0.5 ? 0.03 : 0.01) * sigma^2
    end
end

# ------------------------------------------------- public contract

matern_df(; n=14, shift=0.0) = begin
    x = collect(range(0.0, 6.0; length=n)) .+ shift
    (; x, z=cos.(x) .+ 0.1 .* x, y=sin.(x), g=repeat(["a", "b"]; inner=n ÷ 2))
end
sbb(brmi) = SBBRMI(brmi; mod=@__MODULE__)
code_of(sb) = StanBlocks.stan_code(sb.model)

const MATERN_BUILDERS = (
    exp_quad=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7)
    end),
    matern12=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:matern12)
    end),
    matern32=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:matern32)
    end),
    matern52=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:matern52)
    end),
    exponential=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:exponential)
    end),
)
matern_builder(cov) = MATERN_BUILDERS[cov]

@testset "kernel names, aliases and refusals" begin
    @test BRM._brm_gp_cov((; cov=:matern12), :hsgp) === :matern12
    @test BRM._brm_gp_cov((; cov=:exponential), :hsgp) === :matern12
    @test BRM._brm_gp_cov((;), :hsgp) === :exp_quad
    # Refusals cite decision 0l5dowx: the exact GP keeps its two kernels and
    # names the Hilbert-space term; partial centering and the multigroup
    # coherence are squared-exponential constructions.
    # Both refusals are raised where the formula meets its data, before either
    # backend builds.
    exact = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 1 + gp(x; cov=:matern32)
    end
    @test_throws "hsgp(...; cov=:matern32)" exact(matern_df())
    @test_throws "supports" BRM._brm_gp_cov((; cov=:matern42), :hsgp)
    @test_throws "meaningful only with" BRM._brm_gp_period((; period=3.0), :hsgp, :matern32)
    coherent = @brm begin
        Omega ~ LKJCholesky(2, 2.0)
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; by=g, cov=:matern52, cor=multigroup(Omega, 0.5))
    end
    @test_throws "with `cor=multigroup(...)` is not supported" coherent(matern_df())
    partial = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:matern32, centeredness=0.5)
    end
    @test_throws "partial centering" sbb(partial(matern_df()))
    @test_throws "partial centering" RKBRMI(partial(matern_df()))
end

@testset "SBBRMI: data, Matérn floor, one Stan program for the three kernels" begin
    df = matern_df()
    fit = ref_fit(df.x, 1.5)
    codes = String[]
    for (cov, nu) in pairs(KERNELS)
        sb = sbb(matern_builder(cov)(df))
        @test sb.data[:nu_hsgp_x] == nu
        @test sb.data[:PHI_hsgp_x] ≈ ref_basis(df.x, fit, 7) rtol=1e-12
        @test sb.data[:rho_lower_hsgp_x] ≈
            BRM._BRM_HSGP_FLOOR_CONSTANTS[cov] / 1.75 * ref_exp_quad_floor(fit[2], 7) rtol=1e-12
        push!(codes, code_of(sb))
        @test occursin("brm_hsgp_matern_sqrt_spd", last(codes))
    end
    @test allequal(codes)
    @test code_of(sbb(matern_builder(:exponential)(df))) == first(codes)
    exp_quad = sbb(matern_builder(:exp_quad)(df))
    @test !haskey(exp_quad.data, :nu_hsgp_x)
    @test !occursin("matern", code_of(exp_quad))
    @test exp_quad.data[:rho_lower_hsgp_x] ≈ ref_exp_quad_floor(fit[2], 7) rtol=1e-12
    # A replay re-derives the basis on its rows and keeps the Matérn floor.
    sb = sbb(matern_builder(:matern32)(df))
    replay = reprocess(sb, matern_df(; shift=0.3); freeze_constants=false)
    shifted = ref_fit(matern_df(; shift=0.3).x, 1.5)
    @test replay.data[:rho_lower_hsgp_x] ≈
        3.42 / 1.75 * ref_exp_quad_floor(shifted[2], 7) rtol=1e-12
    @test replay.data[:nu_hsgp_x] == 1.5
end

@testset "the model description writes the Matérn spectral weight" begin
    for (cov, nu) in ((:matern12, "1/2"), (:matern32, "3/2"), (:matern52, "5/2"))
        r = brm_description(sbb(matern_builder(cov)(matern_df())))
        @test r.complete
        @test isempty(r.diagnostics)
        @test any(e -> occursin("\\Gamma(\\nu+d/2)", e) && endswith(e, "\\nu=" * nu), r.equations)
        @test any(p -> occursin("`$(cov)`", p), r.prose)
    end
    r = brm_description(sbb(matern_builder(:exp_quad)(matern_df())))
    @test !any(e -> occursin("\\Gamma", e), r.equations)
end

# ------------------------------------------------- RKBRMI

rk_draw(rk, u) = ReactiveKernelsPPL.constrain(rk.model.layout, u).mu

@testset "RKBRMI: Matérn weights, floor and one program for the three kernels" begin
    df = matern_df()
    fit = ref_fit(df.x, 1.5)
    PHI = ref_basis(df.x, fit, 7)
    omega2 = ref_omega2(fit, 7)
    programs = String[]
    for (cov, nu) in pairs(KERNELS)
        rk = RKBRMI(matern_builder(cov)(df))
        q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
        for u in (zeros(rk.model.layout.total),
                  0.3 .* randn(Xoshiro(11), rk.model.layout.total))
            draw = rk_draw(rk, u)
            weights = ref_weights(omega2, draw.sigma, draw.rho_iso, nu)
            @test q(u) ≈ PHI * (weights .* draw.beta_raw) rtol=1e-11 atol=1e-12
        end
        # The floor bounds the length scale: the Matérn factor times the
        # squared-exponential floor.
        block = only(BRM._rk_adaptive_hsgp_blocks(rk))
        @test only(block.length_scale_lower) ≈
            BRM._BRM_HSGP_FLOOR_CONSTANTS[cov] / 1.75 * ref_exp_quad_floor(fit[2], 7) rtol=1e-12
        push!(programs, rk_program_text(rk.model))
    end
    @test allequal(programs)
    @test !occursin("matern", string(RKBRMI(matern_builder(:exp_quad)(df)).model.program))
end

@testset "RKBRMI: anisotropic and grouped Matérn weights" begin
    df = matern_df()
    aniso = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x, z; k=(4, 3), iso=false, cov=:matern52)
    end
    rk = RKBRMI(aniso(df))
    state = BRM._brm_hsgp_basis_state((df.x, df.z), (4, 3), :matern52, false, nothing;
        fits=BRM._brm_fit_hsgp((df.x, df.z), (4, 3), (1.5, 1.5)))
    q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
    u = 0.2 .* randn(Xoshiro(3), rk.model.layout.total)
    draw = ReactiveKernelsPPL.constrain(rk.model.layout, u).mu
    weights = ref_weights(state.omega2, draw.sigma, [draw.rho_1, draw.rho_2], 2.5)
    @test q(u) ≈ state.PHI * (weights .* draw.beta_raw) rtol=1e-11 atol=1e-12

    grouped = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, by=g, cov=:matern12)
    end
    rk = RKBRMI(grouped(df))
    q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
    u = 0.2 .* randn(Xoshiro(5), rk.model.layout.total)
    fit = ref_fit(df.x, 1.5)
    PHI = ref_basis(df.x, fit, 5)
    term = ReactiveKernelsPPL.constrain(rk.model.layout, u).mu
    weights = ref_weights(ref_omega2(fit, 5), term.sigma, term.rho, 0.5)
    @test size(term.z) == (2, 5)   # one row of standardized weights per level
    levels = [findfirst(==(gi), ["a", "b"]) for gi in df.g]
    expected = [dot(PHI[i, :], weights .* term.z[levels[i], :]) for i in eachindex(df.x)]
    @test q(u) ≈ expected rtol=1e-11 atol=1e-12
end

# ------------------------------------------------- the exp-quad options

# A Matérn term takes every option of the exp-quad term (decision 0l5dowx):
# each shape compiles on SBBRMI through the Matérn spectral helper and has a
# finite RKBRMI density and gradient.
const MATERN_SHAPES = (
    levelcor=@brm(begin
        Omega ~ LKJCholesky(2, 2.0)
        mu ~ 1 + hsgp(x, z; k=(3, 3), iso=false, by=g, cor=Omega, cov=:matern32)
        y .~ Normal.(mu, 0.5)
    end),
    hyper=@brm(begin
        mu ~ 1 + hsgp(x; k=5, by=g, cov=:matern52)
        log(sd(hsgp(x))) ~ 1 + (1 | g)
        log(length_scale(hsgp(x))) ~ 1 + (1 | g)
        y .~ Normal.(mu, 0.5)
    end),
    projected=@brm(begin
        mu ~ 1 + hsgp(x; k=6, cov=:matern12, orthogonal_to=:intercept, at=pos, multiply=w)
        y .~ Normal.(mu, 0.5)
    end),
    anchored=@brm(begin
        mu ~ 1 + hsgp(x; k=6, by=g, anchor=0.0, cov=:matern52)
        y .~ Normal.(mu, 0.5)
    end),
    masked=@brm(begin
        mu ~ 1 + hsgp(x; k=5, rows=keep, cov=:matern12)
        y .~ Normal.(mu, 0.5)
    end),
    latent=@brm(begin
        log(xl) ~ 1 + (1 | g)
        xl_obs .~ LogNormal.(log.(xl), 0.2)
        mu ~ 1 + xl + hsgp(xl; k=6, domain=(0.02, 6.0), orthogonal_to=:linear, cov=:matern32)
        y .~ Normal.(mu, 0.5)
    end),
)

@testset "Matérn terms take the exp-quad options: $name" for (name, builder) in pairs(MATERN_SHAPES)
    df = merge(matern_df(), (; pos=[1, 3, 5, 7, 9, 11, 13, 2, 4, 6, 8, 10, 12, 14],
        w=collect(range(0.5, 1.5; length=14)), xl_obs=exp.(0.2 .* (1:14) ./ 14),
        keep=collect(range(0.0, 6.0; length=14)) .<= 4.0))
    sb = sbb(builder(df))
    code = code_of(sb)
    @test occursin("brm_hsgp_matern", code)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    rk = RKBRMI(builder(df))
    p = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    u = 0.1 .* randn(Xoshiro(17), LogDensityProblems.dimension(p))
    lp, gradient = LogDensityProblems.logdensity_and_gradient(p, u)
    @test isfinite(lp) && all(isfinite, gradient)
end

# ------------------------------------------------- adaptive centering

@testset "adaptive centering reads the Matérn spectrum" begin
    df = matern_df()
    fit = ref_fit(df.x, 1.5)
    omega2 = ref_omega2(fit, 7)
    rk = RKBRMI(matern_builder(:matern32)(df))
    block = only(BRM._rk_adaptive_hsgp_blocks(rk))
    @test block.nu == 1.5
    u = 0.3 .* randn(Xoshiro(2), rk.model.layout.total)
    draw = rk_draw(rk, u)
    @test [BRM._adaptive_hsgp_log_scale(u, block, b) for b in 1:7] ≈
        log.(ref_weights(omega2, draw.sigma, draw.rho_iso, 1.5)) rtol=1e-12
    rows = adaptive_centering_cells(rk)
    hsgp_cells = filter(c -> c.family === :hsgp, rows.cells)
    @test all(c -> c.scale.spectrum === :matern && c.scale.nu == 1.5, hsgp_cells)
    @test all(c -> c.scale.matern_log_constant ≈ BRM._brm_hsgp_matern_log_constant(1.5, 1),
              hsgp_cells)
end

# ------------------------------------------------- BridgeStan

@testset "BridgeStan: Stan-side Matérn weights and adaptive blocks" begin
    if MATERN_RUNTIME
        isdir(MATERN_CACHE) || mkpath(MATERN_CACHE)
        df = matern_df()
        fit = ref_fit(df.x, 1.5)
        PHI = ref_basis(df.x, fit, 7)
        omega2 = ref_omega2(fit, 7)
        for (cov, nu) in pairs(KERNELS)
            d = brm_descriptor(matern_builder(cov), df; mod=@__MODULE__)
            prob = brm_execute(d, :fit)
            dimension = LogDensityProblems.dimension(prob)
            q = [0.05 * ((i % 7) - 3) for i in 1:dimension]
            lp, gradient = LogDensityProblems.logdensity_and_gradient(prob, q)
            @test isfinite(lp) && all(isfinite, gradient)
            names = StanBlocks.BridgeStan.param_names(
                prob.model; include_tp=true, include_gq=false)
            constrained = StanBlocks.BridgeStan.param_constrain(
                prob.model, q; include_tp=true, include_gq=false)
            rho = constrained[only(brm_term_coordinates(d, :mu, names;
                term=:hsgp_x, parameter=:length_scale).coordinates)]
            sigma = constrained[only(brm_term_coordinates(d, :mu, names;
                term=:hsgp_x, parameter=:sd).coordinates)]
            beta = constrained[brm_term_coordinates(d, :mu, names;
                term=:hsgp_x, parameter=:basis_weights).coordinates]
            term = constrained[brm_output_coordinates(d, :hsgp_x, names)]
            @test term ≈ PHI * (ref_weights(omega2, sigma, rho, nu) .* beta) rtol=1e-10 atol=1e-12
            @test term ≈ PHI * (DIAGSPD[cov](sigma, rho, fit[2], 7) .* beta) rtol=1e-9 atol=1e-12

            unc = StanBlocks.BridgeStan.param_unc_names(prob.model)
            sb = sbb(matern_builder(cov)(df))
            block = only(BRM._adaptive_hsgp_centering_blocks(sb, unc))
            @test block.nu == nu
            @test [BRM._adaptive_hsgp_log_scale(q, block, b) for b in 1:7] ≈
                log.(ref_weights(omega2, sigma, rho, nu)) rtol=1e-10
            # The documented fit path: at its compiled controls the centring
            # wrapper is the plain problem, and Enzyme differentiates it.
            adaptive = adaptive_centering_problem(sb, prob, AutoEnzyme())
            lpa, ga = LogDensityProblems.logdensity_and_gradient(adaptive, q)
            @test lpa ≈ lp rtol=1e-12
            @test all(isfinite, ga)
        end
    else
        @info "Skipping BridgeStan Matérn HSGP runtime gate (BRM_GP_RUNTIME=0)"
        @test true
    end
end
