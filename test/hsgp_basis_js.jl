# `StatisticalPreparation.hsgp_basis` is type-stable on every path and
# translates through `ReactiveKernels.js_source` (RK 0.2.34+ for CZT), so a browser
# picture can recompute an HSGP basis when a slider moves its domain (todo
# 0ggll1f, from ReactiveKernels snag js-source-all-pr-b15faf4f).
#
#     julia --project=test test/hsgp_basis_js.jl [filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, ReactiveKernels, Random, Enzyme
import SpecialFunctions
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const Prep = BRM.StatisticalPreparation

# The independent oracle: SB's per-axis preparation (`_brm_apply_hsgp`) at the
# same center and half-width, tensored in `CartesianIndices(k)` order by the same
# axis-by-axis products, so the comparison is exact.
function tensor_oracle(axes_, K, fits)
    per = [BRM._brm_apply_hsgp(fits[j], axes_[j], K[j]) for j in eachindex(axes_)]
    idx = vec(collect(CartesianIndices(Tuple(K))))
    PHI = Matrix{Float64}(undef, length(first(axes_)), length(idx))
    lambda = Matrix{Float64}(undef, length(idx), length(axes_))
    for (b, I) in enumerate(idx)
        col = copy(per[1][1][:, I[1]])
        for j in 2:length(axes_)
            col .*= per[j][1][:, I[j]]
        end
        PHI[:, b] = col
        for j in eachindex(axes_)
            lambda[b, j] = per[j][2][I[j]]
        end
    end
    PHI, lambda
end

domain_fit(lo, hi) = ((lo + hi) / 2, (hi - lo) / 2)

rng = Xoshiro(17)
x = 4 .* rand(rng, 30) .- 2
y = 3 .* rand(rng, 30) .- 1
z = randn(rng, 30)
xi = rand(rng, -5:5, 30)
# One case per argument shape: axes, keywords, the oracle's `K` and fits.
const SHAPES = [
    ("one axis, fixed domain", (x,), (; k = 4, domain = (-2.5, 2.5)), [4], [domain_fit(-2.5, 2.5)]),
    ("one axis, data domain", (x,), (; k = 5, c = 1.5), [5], [BRM._brm_fit_hsgp(x, 1, 1.5)]),
    ("integer axis, data domain", (xi,), (; k = 3), [3], [BRM._brm_fit_hsgp(xi, 1, 1.5)]),
    ("two axes, k vector, fixed domain", (x, y), (; k = [3, 4], domain = ((-2.0, 2.0), (-1.0, 2.0))),
     [3, 4], [domain_fit(-2.0, 2.0), domain_fit(-1.0, 2.0)]),
    ("two axes, k tuple, c per axis", (x, y), (; k = (3, 4), c = (1.5, 2.0)),
     [3, 4], [BRM._brm_fit_hsgp(x, 1, 1.5), BRM._brm_fit_hsgp(y, 1, 2.0)]),
    ("three axes, one k, fixed domain", (x, y, z), (; k = 2, domain = [(-2.0, 2.0), (-1.0, 2.0), (-5.0, 5.0)]),
     [2, 2, 2], [domain_fit(-2.0, 2.0), domain_fit(-1.0, 2.0), domain_fit(-5.0, 5.0)]),
]

@stestset "hsgp_basis equals the per-axis oracle bit for bit, every shape" begin
    for (label, axes_, kw, K, fits) in SHAPES
        PHI, lambda = Prep.hsgp_basis(axes_...; kw...)
        oPHI, olambda = tensor_oracle(axes_, K, fits)
        @test size(PHI) == (length(x), prod(K))
        @test PHI == oPHI
        @test lambda == olambda
    end
end

# Arguments, local storage and the return type must be concrete. Unoptimized
# SSA includes control-flow nodes and unused call results annotated `Any`;
# those annotations do not describe values stored by the computation.
function stable_type(t)
    t = Core.Compiler.widenconst(t)
    t === Union{} || isconcretetype(t) || t <: Type ||
        (t isa Union && all(isconcretetype, Base.uniontypes(t)))
end
function unstable_local_types(f, args)
    ci, result = only(code_typed(f, args; optimize = false))
    [t for t in vcat(ci.slottypes, [result]) if !stable_type(t)]
end
# The keyword body of `f`'s method for these axes, with `kw` over `defaults`
# (every keyword, in declaration order).
function unstable_kw_types(f, defaults, axes_, kw)
    m = which(f, Tuple{map(typeof, axes_)...})
    body = Base.bodyfunction(m)
    full = merge(defaults, kw)
    args = Tuple{map(typeof, values(full))..., typeof(f), map(typeof, axes_)...}
    unstable_local_types(body, args)
end
unstable_types(axes_, kw) = unstable_kw_types(Prep.hsgp_basis,
    (; k = 20, c = 1.5, domain = nothing, by = nothing), axes_, kw)

# This is the removed runtime-rank construction. The local-storage check must
# still detect its abstract index array even though the returned count is Int.
function dynamic_cartesian_count(k::Vector{Int})
    idx = vec(collect(CartesianIndices(Tuple(k))))
    length(idx)
end

@stestset "hsgp_basis is type-stable on the domain, data and by paths" begin
    @test !isempty(unstable_local_types(dynamic_cartesian_count, Tuple{Vector{Int}}))
    g = repeat(["a", "b", "c"], 10)
    for (label, axes_, kw, _, _) in SHAPES
        @test (@inferred Prep.hsgp_basis(axes_...; kw...)) isa Tuple{AbstractMatrix{Float64},Matrix{Float64}}
        @test isempty(unstable_types(axes_, kw))
        bykw = merge(kw, (; by = g))
        @test (@inferred Prep.hsgp_basis(axes_...; bykw...)) isa Tuple{AbstractMatrix{Float64},Matrix{Float64}}
        @test isempty(unstable_types(axes_, bykw))
    end
    # The grouped layout: column (m - 1) * G + g is basis function m on level g.
    PHI, _ = Prep.hsgp_basis(x, y; k = [2, 3], domain = ((-2.0, 2.0), (-1.0, 2.0)))
    GPHI, _ = Prep.hsgp_basis(x, y; k = [2, 3], domain = ((-2.0, 2.0), (-1.0, 2.0)), by = g)
    codes = [findfirst(==(v), ["a", "b", "c"]) for v in g]
    @test size(GPHI) == (length(x), 3 * 6)
    @test all(GPHI[i, (m - 1) * 3 + codes[i]] == PHI[i, m] for i in eachindex(x), m in 1:6)
    @test count(!iszero, GPHI) == count(!iszero, PHI)
end

@stestset "hsgp_basis argument errors name the axis and the count" begin
    @test_throws r"axis 1 has 30 values, axis 2 has 29" Prep.hsgp_basis(x, y[1:29]; k = 3)
    @test_throws r"`k` takes one value or one per axis \(2\), got 3 values" Prep.hsgp_basis(x, y; k = [3, 3, 3])
    @test_throws r"`k` must be positive, got 0 for axis 2" Prep.hsgp_basis(x, y; k = (3, 0))
    @test_throws r"`c` must exceed 1, got 0.5 for axis 1" Prep.hsgp_basis(x; c = 0.5)
    @test_throws r"axis 1 has values outside its domain \(-1.0, 1.0\)" Prep.hsgp_basis(x; domain = (-1.0, 1.0))
    @test_throws r"domain 2 must be finite with lo < hi, got \(2.0, 1.0\)" Prep.hsgp_basis(x, y;
        domain = ((-2.0, 2.0), (2.0, 1.0)))
    # A bare (lo, hi) is one axis's domain; two axes need two pairs.
    @test_throws r"one \(lo, hi\) pair per axis \(2\), got one pair" Prep.hsgp_basis(x, y; domain = (-2.0, 2.0))
    @test_throws r"one \(lo, hi\) pair per axis \(2\), got 3" Prep.hsgp_basis(x, y;
        domain = ((-2.0, 2.0), (-1.0, 2.0), (0.0, 1.0)))
    @test_throws ArgumentError Prep.hsgp_basis(; k = 3)
end

# --- hsgp_periodic_basis and the spectral weights in a strict kernel --------
# A consumer's kernel calling `hsgp_periodic_basis` warned that its entry call
# was not type stable: the basis was `hcat` over splatted generators, which
# infers `Any` (snag hsgp-periodic-ba-5f35f108).

# The independent oracle: each column's law entry by entry, and the several-axis
# products in `CartesianIndices(2 .* k .+ 1)` order, multiplied axis by axis.
function periodic_oracle(x, K, period)
    w0 = 2.0 * pi / Float64(period)
    PHI = [j <= K ? cos((w0 * j) * Float64(v)) : sin((w0 * (j - K)) * Float64(v))
           for v in x, j in 1:2K]
    PHI, vcat(1:K, 1:K)
end
function periodic_tensor_oracle(axes_, K, periods)
    margins = map(axes_, K, periods) do a, kk, p
        P, h = periodic_oracle(a, kk, p)
        (hcat(ones(length(a)), P), vcat(0, h))
    end
    idx = vec(collect(CartesianIndices(Tuple(2 .* K .+ 1))))[2:end]
    PHI = Matrix{Float64}(undef, length(first(axes_)), length(idx))
    harmonics = Matrix{Int}(undef, length(idx), length(axes_))
    for (m, I) in enumerate(idx)
        col = copy(margins[1][1][:, I[1]])
        for j in 2:length(axes_)
            col .*= margins[j][1][:, I[j]]
        end
        PHI[:, m] = col
        harmonics[m, :] = [margins[j][2][I[j]] for j in eachindex(axes_)]
    end
    PHI, harmonics
end
fbits(A::AbstractArray) = reinterpret(UInt64, Float64.(vec(A)))

xr = repeat(x[1:10], 3)   # repeated values: each evaluated once, same bits
const PERIODIC_SHAPES = [
    ("one axis", (x,), (; k = 5, period = 7.0), [5], [7.0]),
    ("one axis, k = 1, integer period", (x,), (; k = 1, period = 2), [1], [2]),
    ("integer axis", (xi,), (; k = 4, period = 7), [4], [7]),
    ("repeated values", (xr,), (; k = 6, period = 3.3), [6], [3.3]),
    # Harmonic indices alone, as a weights-only kernel asks for them.
    ("empty axis", (Float64[],), (; k = 3, period = 7.0), [3], [7.0]),
    ("two axes, one k and period", (x, y), (; k = 2, period = 7.0), [2, 2], [7.0, 7.0]),
    # A mixed tuple collects to a `Vector{Real}`; `periods` must still infer.
    ("two axes, k vector, mixed period tuple", (x, y), (; k = [2, 3], period = (7.0, 3)), [2, 3], [7.0, 3]),
    ("axes of different element types", (x, xi), (; k = 2, period = 5.0), [2, 2], [5.0, 5.0]),
    ("three axes, mixed k tuple", (x, y, z), (; k = (1, Int32(2), 1), period = [7.0, 3.0, 1.0]),
     [1, 2, 1], [7.0, 3.0, 1.0]),
]
const PERIODIC_DEFAULTS = (; k = 20, period = 1.0, by = nothing)

@stestset "hsgp_periodic_basis equals the per-entry oracle bit for bit, every shape" begin
    for (label, axes_, kw, K, periods) in PERIODIC_SHAPES
        PHI, harmonics = Prep.hsgp_periodic_basis(axes_...; kw...)
        oPHI, oharmonics = length(axes_) == 1 ?
            periodic_oracle(only(axes_), only(K), only(periods)) :
            periodic_tensor_oracle(axes_, K, periods)
        @test size(PHI) == size(oPHI)
        @test fbits(PHI) == fbits(oPHI)
        @test harmonics == oharmonics
        @test eltype(harmonics) == Int
    end
    # `by`: `hsgp_basis`'s grouped layout, the harmonics unchanged.
    g = repeat(["a", "b", "c"], 10)
    codes = [findfirst(==(v), ["a", "b", "c"]) for v in g]
    for (axes_, kw) in (((x,), (; k = 3, period = 7.0)), ((x, y), (; k = 1, period = 7.0)))
        PHI, h = Prep.hsgp_periodic_basis(axes_...; kw...)
        GPHI, gh = Prep.hsgp_periodic_basis(axes_...; kw..., by = g)
        M = size(PHI, 2)
        @test size(GPHI) == (length(x), 3M)
        @test gh == h
        @test all(GPHI[i, (m - 1) * 3 + codes[i]] == PHI[i, m] for i in eachindex(x), m in 1:M)
        @test count(!iszero, GPHI) == count(!iszero, PHI)
    end
end

@stestset "hsgp_periodic_basis is type-stable on every shape, with and without by" begin
    g = repeat(["a", "b", "c"], 10)
    for (label, axes_, kw, _, _) in PERIODIC_SHAPES
        H = length(axes_) == 1 ? Vector{Int} : Matrix{Int}
        bys = isempty(first(axes_)) ? (kw,) : (kw, merge(kw, (; by = g)))
        @testset "$label" for kw in bys
            @test (@inferred Prep.hsgp_periodic_basis(axes_...; kw...)) isa Tuple{AbstractMatrix{Float64},H}
            @test isempty(unstable_kw_types(Prep.hsgp_periodic_basis, PERIODIC_DEFAULTS, axes_, kw))
        end
    end
end

# Native Enzyme reverse mode. The removed splat reached Enzyme's run-time
# `iterate` rule, which failed with `MethodError: no method matching
# getindex(::Base.Generator, ::Int64)` (co-report 0f06b391 of the snag above).
@stestset "native Enzyme reverse mode differentiates through hsgp_periodic_basis" begin
    t = collect(range(-1.0, 1.0; length = 21))
    weights_only(rho) = sum(Prep.hsgp_periodic_sqrt_spd(
        Prep.hsgp_periodic_basis(zeros(0); k = 6, period = 2pi / 0.9)[2], 1.3, rho))
    field(rho) = let (PHI, h) = Prep.hsgp_periodic_basis(t; k = 6, period = 2pi / 0.9)
        sum(abs2, PHI * Prep.hsgp_periodic_sqrt_spd(h, 1.3, rho))
    end
    for f in (weights_only, field)
        d = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Active(0.8))[1][1]
        @test isapprox(d, (f(0.8 + 1e-6) - f(0.8 - 1e-6)) / 2e-6; rtol = 1e-6)
    end
end

# `log(besselix(nu, x))` and its x-derivative `nu/x + I_(nu+1)(x)/I_nu(x) - 1`,
# independently, by the power series in 512-bit arithmetic (DLMF 10.25.2).
function log_besselix_oracle(nu, x)
    setprecision(BigFloat, 512) do
        X = big(x)
        q = X^2 / 4
        series(order) = let term = big(1.0), total = big(1.0), m = 0
            while m < 3 || term > total * big(2.0)^-500
                m += 1
                term *= q / (m * (order + m))
                total += term
            end
            total
        end
        s0, s1 = series(nu), series(nu + 1)
        value = nu * log(X / 2) - SpecialFunctions.loggamma(big(nu) + 1) + log(s0) - X
        Float64(value), Float64(nu / X + (X / 2) / (nu + 1) * s1 / s0 - 1)
    end
end

# Snag hsgp-periodic-sq-692127c8: `besselix(j, 1/rho^2)` underflows to zero at
# a high harmonic and a long length scale (from harmonic 71 at rho = 20 and 59
# at rho = 58), and the plain `log(besselix)` then has the derivative 0/0.
@stestset "_brm_log_besselix is finite and exact where besselix underflows" begin
    for (nu, x) in ((71, 1 / 20^2), (59, 1 / 58^2), (127, 1 / 20^2), (128, 0.3),
            (500, 50.0), (2000, 2700.0), (3, 1e-120))
        @test SpecialFunctions.besselix(nu, x) == 0
        value, slope = log_besselix_oracle(nu, x)
        @test BRM._brm_log_besselix(nu, x) ≈ value rtol = 1e-13
        d = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(x -> BRM._brm_log_besselix(nu, x)),
            Enzyme.Active, Enzyme.Active(x))[1][1]
        @test d ≈ slope rtol = 1e-10
    end
    # Where `besselix` is a normal float the helper is exactly `log(besselix)`.
    for (nu, x) in ((0, 1e-3), (1, 0.5), (20, 3.0), (70, 1 / 20^2), (5, 800.0))
        @test SpecialFunctions.besselix(nu, x) >= floatmin(Float64)
        @test BRM._brm_log_besselix(nu, x) === log(SpecialFunctions.besselix(nu, x))
    end
    # Continuous across the switch: bracket where `besselix` reaches zero.
    for nu in (59, 128, 500)
        lo, hi = -12.0, 4.0
        for _ in 1:100
            mid = (lo + hi) / 2
            SpecialFunctions.besselix(nu, 10.0^mid) >= floatmin(Float64) ? (hi = mid) : (lo = mid)
        end
        @test BRM._brm_log_besselix(nu, 10.0^lo) ≈ BRM._brm_log_besselix(nu, 10.0^hi) rtol = 1e-12
    end
end

@stestset "periodic spectral weights keep a finite gradient where besselix underflows" begin
    h = collect(0.0:127.0)                 # the reporter's 128 harmonics
    H = hcat(h, reverse(h))                # two axes
    central(f, r) = (f(r * (1 + 1e-6)) - f(r * (1 - 1e-6))) / (2e-6 * r)
    cases = (
        ("vector", r -> Prep.hsgp_periodic_sqrt_spd(h, 1.0, r)),
        ("matrix", r -> Prep.hsgp_periodic_sqrt_spd(H, 1.0, r)),
        ("matrix, rho per axis", r -> Prep.hsgp_periodic_sqrt_spd(H, 1.0, [r, 2r])),
        ("grouped vector", r -> Prep.hsgp_periodic_grouped_sqrt_spd(h, [1.0, 1.3], [r, 2r])),
        ("grouped matrix", r -> Prep.hsgp_periodic_grouped_sqrt_spd(H, [1.0, 1.3], [r, 2r])),
        ("log scale", r -> [BRM._brm_hsgp_periodic_log_scale(j, 1.0, r) for j in h]),
        ("brm_hsgp_periodic_sqrt_spd", r -> BRM.brm_hsgp_periodic_sqrt_spd(h, 1.0, r)),
    )
    @testset "$label" for (label, weights) in cases, rho in (20.0, 58.0)
        w = weights(rho)
        @test all(isfinite, w)
        # A weight below the smallest double (`exp(-805)` for harmonic 127 at
        # rho = 58) is 0; its derivative is still 0, not NaN.
        label == "log scale" || @test all(>=(0), w)
        f(r) = sum(weights(r))
        d = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Active(rho))[1][1]
        @test isfinite(d)
        @test d ≈ central(f, rho) rtol = 1e-6
    end
    # The weights the plain form gave are unchanged where `besselix` is normal.
    w = Prep.hsgp_periodic_sqrt_spd(h, 1.0, 20.0)
    normal = SpecialFunctions.besselix.(h, 1 / 20^2) .>= floatmin(Float64)
    @test count(!, normal) == 57
    @test w[normal] ≈ sqrt.(2 .* SpecialFunctions.besselix.(h[normal], 1 / 20^2)) rtol = 1e-13
    # The underflowed harmonics keep their tiny weights (the smallest, harmonic
    # 127, is about 1e-291), where the plain form gave 0.
    @test all(<(1e-150), w[.!normal])
    @test all(>(0), w)
end

# The check the consumer's kernel met, at its strictest: RK refuses a value or
# callee that infers non-concretely or dispatches at run time. `prepare` checks
# a kernel's code against its inputs' declared types, so every input is typed:
# an untyped input is `Any`, and the check then refuses nothing.
strict_prepare(k, have, want) =
    prepare(k; have, want, type_stability = :error, type_stability_level = :all)

@kernel strict_basis_family(x::Vector{Float64}, periodic::Bool, beta::Vector{Float64}) = begin
    PHI = if periodic
        Prep.hsgp_periodic_basis(x; k = 3, period = 7.0)[1]
    else
        Prep.hsgp_basis(x; k = 3, domain = (-2.0, 2.0))[1]
    end
    field = PHI * beta
    return field
end

@kernel strict_periodic(x::Vector{Float64}, period::Float64, sigma::Float64, rho::Float64) = begin
    basis = Prep.hsgp_periodic_basis(x; k = 5, period = period)
    PHI = basis[1]
    harmonics = basis[2]
    rho_floor = Prep.hsgp_periodic_rho_floor(harmonics)
    field = PHI * Prep.hsgp_periodic_sqrt_spd(harmonics, sigma, rho)
    return field
end
@kernel strict_periodic_by(x::Vector{Float64}, period::Float64, g::Vector{String}, sigma::Vector{Float64}, rho::Vector{Float64}) = begin
    basis = Prep.hsgp_periodic_basis(x; k = 3, period = period, by = g)
    PHI = basis[1]
    harmonics = basis[2]
    field = PHI * Prep.hsgp_periodic_grouped_sqrt_spd(harmonics, sigma, rho)
    return field
end
@kernel strict_periodic_2(x::Vector{Float64}, y::Vector{Float64}, period::Float64, sigma::Float64, rho::Float64) = begin
    basis = Prep.hsgp_periodic_basis(x, y; k = 2, period = period)
    PHI = basis[1]
    harmonics = basis[2]
    rho_floor = Prep.hsgp_periodic_rho_floor(harmonics)
    field = PHI * Prep.hsgp_periodic_sqrt_spd(harmonics, sigma, rho)
    return field
end
@kernel strict_periodic_2_by(x::Vector{Float64}, y::Vector{Float64}, period::Float64, g::Vector{String}, sigma::Vector{Float64}, rho::Vector{Float64}) = begin
    basis = Prep.hsgp_periodic_basis(x, y; k = 1, period = period, by = g)
    PHI = basis[1]
    harmonics = basis[2]
    field = PHI * Prep.hsgp_periodic_grouped_sqrt_spd(harmonics, sigma, rho)
    return field
end
@kernel strict_exp_quad(x::Vector{Float64}, y::Vector{Float64}, sigma::Float64, rho::Float64, nu::Float64) = begin
    basis = Prep.hsgp_basis(x, y; k = [3, 4])
    PHI = basis[1]
    lambda = basis[2]
    floors = Prep.hsgp_rho_floors(lambda)
    field = PHI * Prep.hsgp_sqrt_spd(lambda, sigma, rho)
    matern = PHI * Prep.hsgp_matern_sqrt_spd(lambda, sigma, rho, nu)
    return field
end
@kernel strict_exp_quad_by(x::Vector{Float64}, g::Vector{String}, sigma::Vector{Float64}, rho::Vector{Float64}) = begin
    basis = Prep.hsgp_basis(x; k = 4, by = g)
    PHI = basis[1]
    lambda = basis[2]
    field = PHI * Prep.hsgp_grouped_sqrt_spd(lambda, sigma, rho)
    return field
end
# One length scale per axis.
@kernel strict_periodic_2_rho(x::Vector{Float64}, y::Vector{Float64}, period::Float64, sigma::Float64, rho::Vector{Float64}) = begin
    basis = Prep.hsgp_periodic_basis(x, y; k = (2, 1), period = (period, 2.5))
    PHI = basis[1]
    harmonics = basis[2]
    field = PHI * Prep.hsgp_periodic_sqrt_spd(harmonics, sigma, rho)
    return field
end
@kernel strict_exp_quad_rho(x::Vector{Float64}, y::Vector{Float64}, sigma::Float64, rho::Vector{Float64}, nu::Float64) = begin
    basis = Prep.hsgp_basis(x, y; k = [3, 4])
    PHI = basis[1]
    lambda = basis[2]
    field = PHI * Prep.hsgp_sqrt_spd(lambda, sigma, rho)
    matern = PHI * Prep.hsgp_matern_sqrt_spd(lambda, sigma, rho, nu)
    return field
end
# Negative control: the removed splat, which the check must still refuse.
splat_basis(x, k) = Matrix{Float64}(hcat((cos.(j .* x) for j in 1:k)...))
@kernel strict_splat(x::Vector{Float64}) = begin
    PHI = splat_basis(x, 3)
    return PHI
end

@stestset "a kernel calling the HSGP helpers prepares under RK's strictest type-stability check" begin
    g = repeat(["a", "b", "c"], 10)
    s3, r3 = [1.0, 0.5, 2.0], [0.8, 0.4, 1.2]
    P1, h1 = Prep.hsgp_periodic_basis(x; k = 5, period = 7.0)
    G1, gh1 = Prep.hsgp_periodic_basis(x; k = 3, period = 7.0, by = g)
    P2, h2 = Prep.hsgp_periodic_basis(x, y; k = 2, period = 7.0)
    Pr, hr = Prep.hsgp_periodic_basis(x, y; k = (2, 1), period = (7.0, 2.5))
    G2, gh2 = Prep.hsgp_periodic_basis(x, y; k = 1, period = 7.0, by = g)
    E, lam = Prep.hsgp_basis(x, y; k = [3, 4])
    GE, glam = Prep.hsgp_basis(x; k = 4, by = g)
    cases = [
        (strict_periodic, (:x, :period, :sigma, :rho), (:rho_floor, :field), (x, 7.0, 1.2, 0.8),
         (Prep.hsgp_periodic_rho_floor(h1), P1 * Prep.hsgp_periodic_sqrt_spd(h1, 1.2, 0.8))),
        (strict_periodic_by, (:x, :period, :g, :sigma, :rho), (:field,), (x, 7.0, g, s3, r3),
         (G1 * Prep.hsgp_periodic_grouped_sqrt_spd(gh1, s3, r3),)),
        (strict_periodic_2, (:x, :y, :period, :sigma, :rho), (:rho_floor, :field), (x, y, 7.0, 1.2, 0.8),
         (Prep.hsgp_periodic_rho_floor(h2), P2 * Prep.hsgp_periodic_sqrt_spd(h2, 1.2, 0.8))),
        (strict_periodic_2_rho, (:x, :y, :period, :sigma, :rho), (:field,), (x, y, 7.0, 1.2, [0.8, 0.5]),
         (Pr * Prep.hsgp_periodic_sqrt_spd(hr, 1.2, [0.8, 0.5]),)),
        (strict_periodic_2_by, (:x, :y, :period, :g, :sigma, :rho), (:field,), (x, y, 7.0, g, s3, r3),
         (G2 * Prep.hsgp_periodic_grouped_sqrt_spd(gh2, s3, r3),)),
        (strict_exp_quad, (:x, :y, :sigma, :rho, :nu), (:floors, :field, :matern), (x, y, 1.2, 0.7, 1.5),
         (Prep.hsgp_rho_floors(lam), E * Prep.hsgp_sqrt_spd(lam, 1.2, 0.7),
          E * Prep.hsgp_matern_sqrt_spd(lam, 1.2, 0.7, 1.5))),
        (strict_exp_quad_rho, (:x, :y, :sigma, :rho, :nu), (:field, :matern), (x, y, 1.2, [0.7, 0.4], 2.5),
         (E * Prep.hsgp_sqrt_spd(lam, 1.2, [0.7, 0.4]), E * Prep.hsgp_matern_sqrt_spd(lam, 1.2, [0.7, 0.4], 2.5))),
        (strict_exp_quad_by, (:x, :g, :sigma, :rho), (:field,), (x, g, s3, r3),
         (GE * Prep.hsgp_grouped_sqrt_spd(glam, s3, r3),)),
    ]
    for (k, have, want, args, expected) in cases
        got = Base.invokelatest(strict_prepare(k, have, want), args...)
        got = got isa Union{Tuple,NamedTuple} ? Tuple(got) : (got,)
        @test length(got) == length(expected)
        @test all(isapprox(a, b; rtol = 1e-13) for (a, b) in zip(got, expected))
    end
    family = strict_prepare(strict_basis_family, (:x, :periodic, :beta), (field = :field,))
    for periodic in (false, true)
        beta = collect(range(-0.2, 0.3; length = periodic ? 6 : 3))
        reference = periodic ? first(periodic_oracle(x, 3, 7.0)) :
            first(tensor_oracle((x,), [3], [(0.0, 2.0)]))
        @test family(x, periodic, beta).field ≈ reference * beta rtol = 1e-13
    end
    @test_throws ReactiveKernels.TypeInstabilityError Base.invokelatest(
        strict_prepare(strict_splat, (:x,), (:PHI,)), x)
end

# --- js_source: the browser picture's kernels, against native `prepare` ------

js_basis_2d(x, y, lo1, hi1, lo2, hi2) =
    Prep.hsgp_basis(x, y; k = [3, 4], domain = ((lo1, hi1), (lo2, hi2)))
js_basis_1d(x, lo, hi) = Prep.hsgp_basis(x; k = 5, domain = (lo, hi))

@kernel js_hsgp_field(x, y, lo1, hi1, lo2, hi2, sigma, rho) = begin
    basis = js_basis_2d(x, y, lo1, hi1, lo2, hi2)
    PHI = basis[1]
    lambda = basis[2]
    w = Prep.hsgp_sqrt_spd(lambda, sigma, rho)
    floors = Prep.hsgp_rho_floors(lambda)
    field = PHI * w
    return field
end

@kernel js_hsgp_curve(x, lo, hi, sigma, rho) = begin
    basis = js_basis_1d(x, lo, hi)
    PHI = basis[1]
    lambda = basis[2]
    w = Prep.hsgp_sqrt_spd(lambda, sigma, rho)
    curve = PHI * w
    return curve
end

const NODE = ReactiveKernels._js_default_node() !== nothing
const V = Vector{Float64}
# Exercise increasing, decreasing and constant grids in the same JS
# module as the irregular inputs. The five modes stay fixed as row counts vary.
const JS_UNIFORM_CURVES = [
    (collect(range(-1.8, 1.4; length = 17)), -2.5, 2.5, 1.0, 1.3),
    (collect(range(1.3, -1.4; length = 4)), -2.0, 2.5, 0.9, 0.7),
    (fill(0.35, 7), -2.5, 2.5, 1.2, 0.8),
]
const JS_CASES = [
    (:js_hsgp_field, js_hsgp_field, (:x, :y, :lo1, :hi1, :lo2, :hi2, :sigma, :rho),
     (:PHI, :lambda, :w, :floors, :field),
     (; x = V, y = V, lo1 = Float64, hi1 = Float64, lo2 = Float64, hi2 = Float64,
        sigma = Float64, rho = Float64),
     [(x, y, -2.0, 2.0, -1.0, 2.0, 0.8, 0.6),
      (x[1:7], y[1:7], -3.0, 3.0, -2.0, 2.5, 1.3, 1.1),   # a slider's other slice
      (x, y, -1.0, 1.0, -1.0, 2.0, 0.8, 0.6),             # x outside its domain
      (x, y[1:29], -2.0, 2.0, -1.0, 2.0, 0.8, 0.6),       # axes of different lengths
      (x, y, -2.0, 2.0, 2.0, -1.0, 0.8, 0.6)]),           # lo > hi
    (:js_hsgp_curve, js_hsgp_curve, (:x, :lo, :hi, :sigma, :rho), (:PHI, :lambda, :w, :curve),
     (; x = V, lo = Float64, hi = Float64, sigma = Float64, rho = Float64),
     [(x, -2.5, 2.5, 1.0, 0.5), JS_UNIFORM_CURVES...,
      (x, -2.5, NaN, 1.0, 0.5), (x, -1.0, 1.0, 1.0, 0.5)]),
]

agree(a::Real, b::Real) = (isnan(a) && isnan(b)) ||
    (iszero(a) ? iszero(b) : isapprox(a, b; rtol = 1e-12, atol = 1e-15))
agree(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(agree.(a, b))
agree(a, b) = false

@stestset "js_source of a kernel computing an HSGP basis agrees with native" begin
    @test pkgversion(ReactiveKernels) >= v"0.2.34"
    for (name, k, have, want, types, cases) in JS_CASES, vectors in (:array, :float64array)
        source = ReactiveKernels.js_source(k; have, want, types, name)
        @test occursin("export function $name(", source)
        if !NODE
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(k; have, want)
        outcomes = ReactiveKernels.js_run(source, name, cases; vectors)
        @test length(outcomes) == length(cases)
        for (c, r) in zip(cases, outcomes)
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            uniform_curve = name === :js_hsgp_curve && c in JS_UNIFORM_CURVES
            if expected isa Exception
                @test !uniform_curve
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
                # The page shows the same message native raises.
                @test r.message == sprint(showerror, expected; context = :limit => true) ||
                      r.message == expected.msg
            else
                @test r.error === nothing
                r.error === nothing || continue
                @test all(agree(expected[j], r.value[j]) for j in eachindex(want))
                if uniform_curve
                    t, lo, hi, sigma, rho = c
                    @test first(js_basis_1d(t, lo, hi)).uniform
                    dense, lambda = tensor_oracle((t,), [5], [domain_fit(lo, hi)])
                    field = dense * Prep.hsgp_sqrt_spd(lambda, sigma, rho)
                    @test r.value[4] ≈ field rtol = 1e-12 atol = 1e-13
                end
            end
        end
    end
end
