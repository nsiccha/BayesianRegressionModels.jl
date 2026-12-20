# test/hsgp_runtime_kernel.jl — `hsgp(...; cov = cov_by(code, K1, K2, …))` and
# `k = 0` on RKBRMI and SBBRMI (decision 0a7g2lw; snag hsgp-runtime-cov-2c2f6299).
#
# Run: julia --project=test test/hsgp_runtime_kernel.jl
# Set BRM_GP_RUNTIME=0 to skip the BridgeStan gate.
#
# A term whose kernel a data code selects emits one program for every code, and
# at each code its density and gradient are the literal kernel's. A data `k`
# emits one program for every basis size, `k = 0` included, where the term adds
# zero and keeps its scales, prior-only.

using Test
using BayesianRegressionModels
using StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
using LinearAlgebra, Random
using LogDensityProblems
using Enzyme, WarmupHMC
using DifferentiationInterface: AutoEnzyme
using Distributions: Normal, LogNormal
include(joinpath(@__DIR__, "rk_program_text.jl"))

const BRM = BayesianRegressionModels
const RUNTIME = get(ENV, "BRM_GP_RUNTIME", "1") != "0"
const CACHE = joinpath(tempdir(), "brm-hsgp-runtime-kernel")

kernel_df(; n=14, kernel=1, kk=7, shift=0.0) = begin
    x = collect(range(0.0, 6.0; length=n)) .+ shift
    (; x, y=sin.(x), kernel, kk)
end
sbb(brmi) = SBBRMI(brmi; mod=@__MODULE__)
code_of(sb) = StanBlocks.stan_code(sb.model)
rk_program(rk) = rk_program_text(rk.model)
enzyme_problem(rk) = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))

# The sine kernels in code order, and the literal terms they must reproduce.
const SINE = (:exp_quad, :matern12, :matern32, :matern52)
const CHOSEN = @brm begin
    y .~ Normal.(mu, 1.)
    mu ~ 0 + hsgp(x; k=7, cov=cov_by(kernel, :exp_quad, :matern12, :matern32, :matern52))
end
const LITERAL = (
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
    periodic=@brm(begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:periodic, period=6.0)
    end),
)
# With the periodic kernel listed, the period is the term's, whatever the code.
const CYCLIC_KERNELS = (:exp_quad, :periodic, :matern32)
const CYCLIC = @brm begin
    y .~ Normal.(mu, 1.)
    mu ~ 0 + hsgp(x; k=7, period=6.0, cov=cov_by(kernel, :exp_quad, :periodic, :matern32))
end
const DATA_K = @brm begin
    y .~ Normal.(mu, 1.)
    mu ~ 0 + hsgp(x; k=kk, cov=cov_by(kernel, :exp_quad, :matern32))
end

# The density and its gradient at a few points of the unconstrained space.
function same_density(p, q; seed=7)
    @test LogDensityProblems.dimension(p) == LogDensityProblems.dimension(q)
    n = LogDensityProblems.dimension(p)
    for u in (zeros(n), 0.3 .* randn(Xoshiro(seed), n), 0.6 .* randn(Xoshiro(seed + 1), n))
        lp, gp = LogDensityProblems.logdensity_and_gradient(p, u)
        lq, gq = LogDensityProblems.logdensity_and_gradient(q, u)
        @test isfinite(lp) && all(isfinite, gp)
        @test lp ≈ lq rtol=1e-12 atol=1e-12
        @test gp ≈ gq rtol=1e-10 atol=1e-12
    end
end

@testset "cov_by: names, codes and refusals" begin
    # The code selects a listed kernel by position; a term is prepared as that
    # kernel's, whose family and smoothness are the term's data.
    nu_of(code) = sbb(CHOSEN(kernel_df(; kernel=code))).data[:nu_hsgp_x]
    @test sbb(CHOSEN(kernel_df(; kernel=1))).data[:kernel_hsgp_x] == 1
    @test nu_of(2) == 0.5 && nu_of(3) == 1.5 && nu_of(4) == 2.5
    # A whole-number float (a code passed from R) is that integer.
    @test nu_of(3.0) == 1.5
    @test_throws "outside 1:4" sbb(CHOSEN(kernel_df(; kernel=5)))
    @test_throws "must be one integer" sbb(CHOSEN(kernel_df(; kernel=1.5)))
    # `:exponential` is brms's name for `:matern12`, so it is listed once.
    aliased = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, cov=cov_by(kernel, :exponential, :matern52))
    end
    @test sbb(aliased(kernel_df(; kernel=1))).data[:nu_hsgp_x] == 0.5
    twice = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, cov=cov_by(kernel, :matern12, :exponential))
    end
    @test_throws "each kernel once" sbb(twice(kernel_df()))
    unknown = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, cov=cov_by(kernel, :exp_quad, :matern42))
    end
    @test_throws "lists literal kernels" sbb(unknown(kernel_df()))
    @test_throws "cannot be called directly" cov_by(1, :exp_quad)
    df = kernel_df()
    # The exact GP has no data-chosen kernel; the Hilbert-space term does.
    exact = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 1 + gp(x; cov=cov_by(kernel, :exp_quad, :periodic), period=6.0)
    end
    @test_throws "hsgp(...; cov=cov_by(…))" sbb(exact(df))
    # The period belongs to the periodic kernel: required when it is listed,
    # refused when it is not.
    no_period = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, cov=cov_by(kernel, :exp_quad, :periodic))
    end
    @test_throws "requires a numeric `period=`" sbb(no_period(df))
    stray_period = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, period=6.0, cov=cov_by(kernel, :exp_quad, :matern32))
    end
    @test_throws "meaningful only with" sbb(stray_period(df))
    # Decision 0a7g2lw: partial centering and the multigroup coherence stay
    # literal-kernel constructions; a list with the periodic kernel takes that
    # kernel's one-axis surface.
    partial = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, centeredness=0.5, cov=cov_by(kernel, :exp_quad, :matern32))
    end
    @test_throws "centeredness" sbb(partial(df))
    extrapolated = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=5, period=6.0, extrapolate=:clamp,
            cov=cov_by(kernel, :exp_quad, :periodic))
    end
    @test_throws "extrapolate" sbb(extrapolated(df))
end

# ------------------------------------------------- RKBRMI

@testset "RKBRMI: one program for every sine code, each the literal kernel's density" begin
    programs = String[]
    for (code, kernel) in enumerate(SINE)
        rk = RKBRMI(CHOSEN(kernel_df(; kernel=code)))
        push!(programs, rk_program(rk))
        same_density(enzyme_problem(rk), enzyme_problem(RKBRMI(LITERAL[kernel](kernel_df()))))
    end
    @test allequal(programs)
end

@testset "RKBRMI: a list with the periodic kernel, one program for every code" begin
    programs = String[]
    for (code, kernel) in enumerate(CYCLIC_KERNELS)
        rk = RKBRMI(CYCLIC(kernel_df(; kernel=code)))
        push!(programs, rk_program(rk))
        same_density(enzyme_problem(rk), enzyme_problem(RKBRMI(LITERAL[kernel](kernel_df()))))
    end
    @test allequal(programs)
end

@testset "RKBRMI: adaptive centering reads the bound code's kernel" begin
    rk = RKBRMI(CHOSEN(kernel_df(; kernel=3)))
    block = only(BRM._rk_adaptive_hsgp_blocks(rk))
    @test block.nu == 1.5
    literal = only(BRM._rk_adaptive_hsgp_blocks(RKBRMI(LITERAL.matern32(kernel_df()))))
    @test block.length_scale_lower == literal.length_scale_lower
end

@testset "RKBRMI: k from data, k = 0 switches the term off" begin
    programs = String[]
    for kk in (0, 1, 7)
        rk = RKBRMI(DATA_K(kernel_df(; kernel=2, kk)))
        push!(programs, rk_program(rk))
        p = enzyme_problem(rk)
        # The term's scales stay; its weights number k.
        @test LogDensityProblems.dimension(p) == 2 + kk
        u = 0.3 .* randn(Xoshiro(kk + 1), LogDensityProblems.dimension(p))
        lp, gradient = LogDensityProblems.logdensity_and_gradient(p, u)
        @test isfinite(lp) && all(isfinite, gradient)
        q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
        kk == 0 && @test q(u) == zeros(length(kernel_df().x))
    end
    @test allequal(programs)
    # At k >= 2 the data-k program has the literal term's density.
    literal = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=7, cov=:matern32)
    end
    same_density(enzyme_problem(RKBRMI(DATA_K(kernel_df(; kernel=2, kk=7)))),
        enzyme_problem(RKBRMI(literal(kernel_df()))))
    # A literal `k = 0` is the same empty term.
    off = @brm begin
        y .~ Normal.(mu, 1.)
        mu ~ 0 + hsgp(x; k=0)
    end
    rk = RKBRMI(off(kernel_df()))
    p = enzyme_problem(rk)
    @test LogDensityProblems.dimension(p) == 2
    lp, gradient = LogDensityProblems.logdensity_and_gradient(p, [0.1, -0.2])
    @test isfinite(lp) && all(isfinite, gradient)
end

@testset "RKBRMI: literal-k programs keep their graphs" begin
    # The builder splices kernel values into the graph. Their names belong to
    # the definitions retained with the model.
    kernel_names(rk) = [def.name for def in
        BRM._rk_source_definition.(BRM._rk_retained_program(rk).defs) if def.kind === :kernel]
    literal = kernel_names(RKBRMI(LITERAL.exp_quad(kernel_df())))
    from_data = kernel_names(RKBRMI(DATA_K(kernel_df())))
    @test :brm_hsgp_frequencies in literal
    @test !any(name -> occursin("possibly_empty", String(name)), literal)
    @test :brm_hsgp_possibly_empty_frequencies in from_data
    @test :brm_hsgp_frequencies ∉ from_data
end

# ------------------------------------------------- SBBRMI

@testset "SBBRMI: one Stan program for every code, data per code" begin
    df = kernel_df()
    codes = String[]
    for (code, kernel) in enumerate(SINE)
        sb = sbb(CHOSEN(kernel_df(; kernel=code)))
        literal = sbb(LITERAL[kernel](df))
        @test sb.data[:kernel_hsgp_x] == (kernel === :exp_quad ? 1 : 2)
        @test sb.data[:PHI_hsgp_x] == literal.data[:PHI_hsgp_x]
        @test sb.data[:rho_lower_hsgp_x] == literal.data[:rho_lower_hsgp_x]
        push!(codes, code_of(sb))
    end
    for (code, kernel) in enumerate(CYCLIC_KERNELS)
        sb = sbb(CYCLIC(kernel_df(; kernel=code)))
        literal = sbb(LITERAL[kernel](df))
        @test sb.data[:PHI_hsgp_x] == literal.data[:PHI_hsgp_x]
        @test sb.data[:rho_lower_hsgp_x] == literal.data[:rho_lower_hsgp_x]
        kernel === :periodic &&
            @test vec(sb.data[:omega2_hsgp_x]) == literal.data[:harmonics_hsgp_x]
        push!(codes, code_of(sb))
    end
    @test allequal(codes)
    @test occursin("brm_hsgp_kernel_sqrt_spd", first(codes))
    @test StanBlocks.stanc_check(first(codes); warn_pedantic=false).ok
    # A data `k` is data too, `k = 0` included.
    ks = [code_of(sbb(DATA_K(kernel_df(; kk)))) for kk in (0, 1, 7)]
    @test allequal(ks)
    @test size(sbb(DATA_K(kernel_df(; kk=0))).data[:PHI_hsgp_x]) == (14, 0)
end

@testset "SBBRMI: a replay keeps the fitted code" begin
    sb = sbb(CYCLIC(kernel_df(; kernel=2)))
    replay = reprocess(sb, kernel_df(; kernel=2, shift=0.5))
    @test replay.data[:kernel_hsgp_x] == 3
    @test size(replay.data[:omega2_hsgp_x]) == (14, 1)
    @test_throws "the fit used kernel = 2" reprocess(sb, kernel_df(; kernel=1))
end

@testset "the model description of a data-chosen kernel" begin
    r = brm_description(sbb(CHOSEN(kernel_df(; kernel=3))))
    @test isempty(r.diagnostics)
end

# ------------------------------------------------- BridgeStan

@testset "BridgeStan: each code is the literal kernel's density" begin
    if RUNTIME
        isdir(CACHE) || mkpath(CACHE)
        df = kernel_df()
        stan_problem(builder, data) =
            brm_execute(brm_descriptor(builder, data; mod=@__MODULE__), :fit)
        for (code, kernel) in enumerate(CYCLIC_KERNELS)
            same_density(stan_problem(CYCLIC, kernel_df(; kernel=code)),
                stan_problem(LITERAL[kernel], df))
        end
        p = stan_problem(DATA_K, kernel_df(; kk=0))
        @test LogDensityProblems.dimension(p) == 2
        lp, gradient = LogDensityProblems.logdensity_and_gradient(p, [0.1, -0.2])
        @test isfinite(lp) && all(isfinite, gradient)
    else
        @info "Skipping BridgeStan runtime-kernel gate (BRM_GP_RUNTIME=0)"
        @test true
    end
end
