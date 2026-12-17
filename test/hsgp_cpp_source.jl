# `StatisticalPreparation`'s one-axis HSGP helpers through ReactiveKernels'
# `cpp_source` and `jax_source` (snag `emitted-portable-3220bdb9`, todo
# `1xw5qpr`): `hsgp_basis(x; k, c, domain)`, `hsgp_periodic_basis(x; k,
# period)`, `hsgp_sqrt_spd`, `hsgp_matern_sqrt_spd` and
# `hsgp_periodic_sqrt_spd`, called from hand-written `@kernel`s as an
# `@rkppl` program calls them. The emitted C++ is compiled and called against
# native evaluation, its error statuses included; the program's JAX module runs
# in Python when `RK_JAX_PYTHON` names one. The rewritten native helpers keep
# their values bit for bit.
#
#     julia --startup-file=no --project=test test/hsgp_cpp_source.jl [filter...]
using Test
include(joinpath(@__DIR__, "jax_module_driver.jl"))
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions, Random
using ReactiveKernels: JAXSource
using BayesianRegressionModels.StatisticalPreparation: hsgp_basis, hsgp_periodic_basis,
    hsgp_uniform_basis, hsgp_uniform_periodic_basis,
    hsgp_sqrt_spd, hsgp_periodic_sqrt_spd, hsgp_matern_sqrt_spd
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const _Libdl = BRM.Libdl
const COMPILER = Sys.which("c++")

# Compile C++ sources into one shared library and call `f(handle)`.
function with_cpp_library(f, sources, stem)
    mktempdir() do dir
        src = joinpath(dir, stem * ".cpp")
        lib = joinpath(dir, stem * "." * _Libdl.dlext)
        write(src, join(sources, "\n"))
        # RK's matrix-vector products use Eigen's headers unless this is defined.
        run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions -DRK_CPP_MATVEC_LOOP $src -o $lib`)
        handle = _Libdl.dlopen(lib)
        try
            f(handle)
        finally
            _Libdl.dlclose(handle)
        end
    end
end

# The portable status a native exception maps to (RK `cpp.md`, "Portable
# status interface"): `ArgumentError`/`DimensionMismatch` 1, `error(...)` 10.
expected_status(e::Union{ArgumentError,DimensionMismatch}) = 1
expected_status(e::ErrorException) = 10
expected_status(e::Exception) = -1
expected_status(_) = 0

@stestset "native: the rewritten helpers keep their values" begin
    rng = Xoshiro(29)
    # `_brm_hsgp_all_isequal` is `allequal`, NaNs and signed zeros included.
    for v in (Float64[], [1.0], [0.0, -0.0], [-0.0, -0.0], [NaN, NaN], [NaN, 1.0],
              [1.0, NaN], [2, 2, 2], [2, 3], fill(0.3, 5), rand(rng, 7))
        @test BRM._brm_hsgp_all_isequal(v) == allequal(v)
    end
    # `_brm_hsgp_center_deviation` is the mean and `maximum(abs, v .- mean)`.
    for v in (rand(rng, 9), 3 .* randn(rng, 40), [1, 4, 9], [0.5, NaN, 1.0],
              [1e300, -1e300], [2.0])
        mu = sum(v) / length(v)
        @test isequal(BRM._brm_hsgp_center_deviation(v), (mu, maximum(abs, v .- mu)))
    end
    # The fitted-axis checks keep their errors and messages.
    @test_throws r"no rows to fit the basis interval" hsgp_basis(Float64[]; k = 3)
    @test_throws r"degenerate input \(all x equal\)" hsgp_basis(fill(0.3, 4); k = 3)
    @test_throws ErrorException hsgp_basis([NaN, NaN]; k = 3)
    # Signed zeros are distinct values, as `allequal` has them: no error.
    @test size(hsgp_basis([0.0, -0.0]; k = 3)[1]) == (2, 3)
    # The weights equal the expressions they replace, bit for bit.
    x1 = 4 .* rand(rng, 25) .- 2
    x2 = 3 .* rand(rng, 25) .- 1
    for lambda in (hsgp_basis(x1; k = 7, domain = (-2.0, 2.0))[2],
                   hsgp_basis(x1, x2; k = [3, 4])[2])
        d = size(lambda, 2)
        for (s, r) in ((1.3, 0.7), (0.2, 4.0))
            @test hsgp_sqrt_spd(lambda, s, r) == s * sqrt(r * sqrt(2pi))^d .*
                exp.(-0.25 .* (r * r) .* vec(sum(lambda; dims = 2)))
            rv = collect(range(r; step = 0.3, length = d))
            @test hsgp_sqrt_spd(lambda, s, rv) == s * prod(sqrt.(rv .* sqrt(2pi))) .*
                exp.(-0.25 .* (lambda * (rv .* rv)))
        end
    end
    H = hsgp_periodic_basis(x1, x2; k = (3, 2), period = (7.0, 2.5))[2]
    @test any(iszero, H)
    for rho in (0.8, [0.8, 0.5], 20.0, [58.0, 20.0])
        r = rho isa Number ? fill(rho, 2) : rho
        a = permutedims(1.0 ./ (r .* r))
        @test hsgp_periodic_sqrt_spd(H, 1.3, rho) == 1.3 .* exp.(0.5 .* vec(sum(
            BRM._brm_log_besselix.(H, a) .+ log(2.0) .* (H .!= 0); dims = 2)))
    end
    # The one-axis periodic basis, deduplicated natively, and its harmonics.
    xr = [0.5, 1.5, 0.5, -2.0, 1.5]
    P, h = hsgp_periodic_basis(xr; k = 4, period = 3.0)
    @test P == BRM._brm_hsgp_periodic_columns(xr, 4, 2pi / 3.0)
    @test h == repeat(1:4, 2) && eltype(h) == Int
end

# --- the helpers' C++ entries, against native `prepare` ----------------------

# Each binds the helper's result before using it, as the consumer's kernels do:
# an element of a returned tuple of arrays used in place (`hsgp_basis(...)[1] *
# beta`) gives status 1 in RK's portable C++ (ReactiveKernels snag
# `portable-c-eleme-62626b3e`).
@kernel cpp_basis(x::Vector{Float64}, beta::Vector{Float64}, M::Int64, lo::Float64,
        hi::Float64) = begin
    PHI = hsgp_basis(x; k = M, domain = (lo, hi))[1]
    f = PHI * beta
end
@kernel cpp_basis_symmetric(x::Vector{Float64}, beta::Vector{Float64}, M::Int64,
        L::Float64) = begin
    PHI = hsgp_basis(x; k = M, domain = (-L, L))[1]
    f = PHI * beta
end
@kernel cpp_basis_fitted(x::Vector{Float64}, beta::Vector{Float64}, M::Int64,
        c::Float64) = begin
    PHI = hsgp_basis(x; k = M, c = c)[1]
    f = PHI * beta
end
@kernel cpp_exp_quad(M::Int64, L::Float64, alpha::Float64, rho::Float64) = begin
    lambda = hsgp_basis(zeros(0); k = M, domain = (-L, L))[2]
    w = hsgp_sqrt_spd(lambda, alpha, rho)
end
@kernel cpp_exp_quad_axes(M::Int64, L::Float64, alpha::Float64,
        rho::Vector{Float64}) = begin
    lambda = hsgp_basis(zeros(0); k = M, domain = (-L, L))[2]
    w = hsgp_sqrt_spd(lambda, alpha, rho)
end
@kernel cpp_matern(M::Int64, L::Float64, alpha::Float64, rho::Float64,
        nu::Float64) = begin
    lambda = hsgp_basis(zeros(0); k = M, domain = (-L, L))[2]
    w = hsgp_matern_sqrt_spd(lambda, alpha, rho, nu)
end
@kernel cpp_matern_axes(M::Int64, L::Float64, alpha::Float64, rho::Vector{Float64},
        nu::Float64) = begin
    lambda = hsgp_basis(zeros(0); k = M, domain = (-L, L))[2]
    w = hsgp_matern_sqrt_spd(lambda, alpha, rho, nu)
end
@kernel cpp_periodic(x::Vector{Float64}, beta::Vector{Float64}, M::Int64,
        period::Float64) = begin
    PHI = hsgp_periodic_basis(x; k = M, period = period)[1]
    f = PHI * beta
end
@kernel cpp_harmonics(M::Int64, period::Float64) = begin
    h = hsgp_periodic_basis(zeros(0); k = M, period = period)[2]
end
@kernel cpp_periodic_weights(M::Int64, period::Float64, alpha::Float64,
        rho::Float64) = begin
    harmonics = hsgp_periodic_basis(zeros(0); k = M, period = period)[2]
    w = hsgp_periodic_sqrt_spd(harmonics, alpha, rho)
end

# The large even-grid bases. `gp_type` chooses the family by data: one
# expression, since C++ gives a local one type, and both bases have the same.
@kernel cpp_uniform(gp_type::Int64, x::Vector{Float64}, beta::Vector{Float64}, M::Int64,
        L::Float64, period::Float64) = begin
    PHI = gp_type == 1 ? hsgp_uniform_periodic_basis(x; k = M, period = period)[1] :
        hsgp_uniform_basis(x; k = M, domain = (-L, L))[1]
    f = PHI * beta
    y = sum(abs2, f)
end

# Its value by the dense helpers. The C++ transform is compared with this: it
# agrees to 1e-13, where the native transform rounds to about 1e-11.
function uniform_by_matrix(gp_type, x, beta, M, L, period)
    PHI = gp_type == 1 ? hsgp_periodic_basis(x; k = M, period)[1] :
        hsgp_basis(x; k = M, domain = (-L, L))[1]
    PHI * beta
end

# A flat portable entry (RK `cpp.md`): a vector input is a pointer and a length,
# the vector result a buffer, its capacity and a length pointer; it returns a
# status, and the result only on success.
function call_flat(handle, name, ::Type{T}, args...) where {T}
    out = Vector{T}(undef, 4096)
    len = Ref{Int64}(-1)
    types, values = Any[], Any[]
    for a in args
        if a isa AbstractVector
            push!(types, Ptr{eltype(a)}, Int64)
            push!(values, a, Int64(length(a)))
        else
            push!(types, typeof(a))
            push!(values, a)
        end
    end
    push!(types, Ptr{T}, Int64, Ptr{Int64})
    push!(values, out, Int64(length(out)), len)
    status = Core.eval(@__MODULE__, Expr(:call, :ccall, _Libdl.dlsym(handle, name), Cint,
        Expr(:tuple, types...), values...))
    status, status == 0 ? out[1:len[]] : nothing
end

rng = Xoshiro(41)
const X = sort(4 .* rand(rng, 30) .- 2)
const XR = [X; X[3:9]; X[3]]                       # repeated values
const B7 = randn(rng, 7)
const B10 = randn(rng, 10)
# Evenly spaced points, as many as basis functions, where the uniform bases
# transform; and grids and uneven points where they store their entries.
const XU = collect(range(-1.9, 1.7; length = 1500))
const BU = randn(rng, 2 * length(XU)) ./ (1:2 * length(XU))
const CPP_ENTRIES = [
    (:cpp_uniform, cpp_uniform, (:gp_type, :x, :beta, :M, :L, :period), :f, Float64, [
        (0, XU, BU[1:1500], 1500, 2.0, 3.0), (1, XU, BU, 1500, 2.0, 3.0),
        (0, reverse(XU), BU[1:1500], 1500, 2.5, 3.0), (0, XU[1:40], B7, 7, 2.0, 3.0),
        (0, X, B7, 7, 2.0, 3.0), (1, X, B10, 5, 2.0, 1.7), (0, [0.3], B7, 7, 2.0, 3.0),
        (0, Float64[], B7, 7, 2.0, 3.0), (1, Float64[], B10, 5, 2.0, 3.0),
        (0, X, B7, 7, 1.0, 3.0),                   # values outside the domain
        (0, X, B7, 0, 2.0, 3.0), (1, X, B10, 5, 2.0, 0.0)]),
    (:cpp_basis, cpp_basis, (:x, :beta, :M, :lo, :hi), :f, Float64, [
        (X, B7, 7, -2.0, 2.0), (X, B7, 7, -2.5, 3.0), (Float64[], B7, 7, -1.0, 1.0),
        (X, B7, 7, -1.0, 1.0),                     # values outside the domain
        (X, B7, 7, 2.0, -2.0), (X, B7, 7, -2.0, NaN), (X, B7, 0, -2.0, 2.0),
        ([X; NaN], B7, 7, -2.0, 2.0)]),
    (:cpp_basis_symmetric, cpp_basis_symmetric, (:x, :beta, :M, :L), :f, Float64, [
        (X, B7, 7, 2.0), (X ./ 2, B7, 7, 1.0), (X, B7, 7, 1.0)]),
    (:cpp_basis_fitted, cpp_basis_fitted, (:x, :beta, :M, :c), :f, Float64, [
        (X, B7, 7, 1.5), (XR, B7, 7, 2.0), (X, B7, 7, 1.0),  # `c` must exceed 1
        (fill(0.3, 6), B7, 7, 1.5), (Float64[], B7, 7, 1.5), ([NaN, NaN], B7, 7, 1.5),
        ([0.0, -0.0], B7, 7, 1.5)]),               # signed zeros: not degenerate
    (:cpp_exp_quad, cpp_exp_quad, (:M, :L, :alpha, :rho), :w, Float64, [
        (12, 1.5, 0.8, 0.4), (40, 2.0, 1.3, 0.05), (1, 1.0, 1.0, 3.0), (0, 1.0, 1.0, 1.0)]),
    (:cpp_exp_quad_axes, cpp_exp_quad_axes, (:M, :L, :alpha, :rho), :w, Float64, [
        (12, 1.5, 0.8, [0.4]), (12, 1.5, 0.8, [0.4, 0.3])]),  # one length scale per axis
    (:cpp_matern, cpp_matern, (:M, :L, :alpha, :rho, :nu), :w, Float64, [
        (12, 1.5, 0.8, 0.4, 0.5), (12, 1.5, 0.8, 0.4, 1.5), (30, 1.5, 1.2, 0.1, 2.5),
        (12, 1.5, 0.8, 0.4, 3.7), (12, 1.5, 0.8, 0.4, -1.0), (12, 1.5, 0.8, 0.4, Inf)]),
    (:cpp_matern_axes, cpp_matern_axes, (:M, :L, :alpha, :rho, :nu), :w, Float64, [
        (12, 1.5, 0.8, [0.4], 1.5), (12, 1.5, 0.8, [0.4, 0.2], 1.5)]),
    (:cpp_periodic, cpp_periodic, (:x, :beta, :M, :period), :f, Float64, [
        (X, B10, 5, 3.0), (XR, B10, 5, 1.7), (Float64[], B10, 5, 3.0),
        (X, B10, 5, 0.0), (X, B10, 5, Inf), (X, B10, 0, 3.0), ([X; Inf], B10, 5, 3.0)]),
    (:cpp_harmonics, cpp_harmonics, (:M, :period), :h, Int64, [
        (5, 3.0), (127, 1.0), (0, 1.0), (5, -1.0)]),
    # `besselix(j, 1 / rho^2)` underflows from harmonic 71 at `rho = 20`: the
    # translation is RK's `rk_logbesselix`, native BRM's series.
    (:cpp_periodic_weights, cpp_periodic_weights, (:M, :period, :alpha, :rho), :w,
     Float64, [(10, 3.0, 1.1, 0.5), (127, 3.0, 1.0, 20.0), (127, 3.0, 1.0, 58.0),
               (40, 3.0, 0.7, 2.0)]),
]

@stestset "C++ entries of the helpers agree with native" begin
    @test pkgversion(ReactiveKernels) >= v"0.1.605"
    sources = [string(cpp_source(k; have, want, name, runtime = :portable))
               for (name, k, have, want, _, _) in CPP_ENTRIES]
    if COMPILER === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        with_cpp_library(sources, "hsgp_helpers") do handle
            for (name, k, have, want, T, cases) in CPP_ENTRIES
                native = prepare(k; have, want = (want,))
                for args in cases
                    expected = try
                        got = native(args...)
                        got isa Union{Tuple,NamedTuple} ? only(Tuple(got)) : got
                    catch e
                        e
                    end
                    status, got = call_flat(handle, name, T, args...)
                    @test status == expected_status(expected)
                    expected isa Exception && continue
                    if name === :cpp_uniform
                        @test expected ≈ uniform_by_matrix(args...) rtol = 1e-10
                        expected = uniform_by_matrix(args...)
                    end
                    @test length(got) == length(expected)
                    if T <: Integer
                        @test got == expected
                    elseif any(isnan, expected)
                        @test isequal(isnan.(got), isnan.(expected))
                    else
                        @test got ≈ expected rtol = 1e-12
                    end
                end
            end
        end
    end
end

@stestset "the uniform bases agree with the dense ones, gradients in JAX included" begin
    for x in (XU, reverse(XU), XU[1:40]), gp_type in (0, 1)
        M = length(x)
        beta = BU[1:(gp_type == 1 ? 2M : M)]
        dense = gp_type == 1 ? hsgp_periodic_basis(x; k = M, period = 3.0)[1] :
            hsgp_basis(x; k = M, domain = (-2.0, 2.0))[1]
        # The public functions switch to the transform at 1500 points, not at 40.
        basis = gp_type == 1 ? hsgp_uniform_periodic_basis(x; k = M, period = 3.0)[1] :
            hsgp_uniform_basis(x; k = M, domain = (-2.0, 2.0))[1]
        @test basis.uniform == (M == 1500)
        f = dense * beta
        @test basis * beta ≈ f rtol = 1e-10
        src = jax_source(cpp_uniform; want = :y, data = (:gp_type, :x, :M, :L, :period))
        rk_jax_python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(rk_jax_python)
            @test_skip "JAX execution requires RK_JAX_PYTHON"
            continue
        end
        mktempdir() do dir
            write(joinpath(dir, "uniform_basis.py"), string(src))
            write(joinpath(dir, "x.txt"), join(x, "\n"))
            write(joinpath(dir, "beta.txt"), join(beta, "\n"))
            write(joinpath(dir, "run.py"), """
import jax, numpy as np
jax.config.update("jax_enable_x64", True)
import uniform_basis as m
x, beta = np.loadtxt("x.txt"), np.loadtxt("beta.txt")
data = m.prepare_data(gp_type=$gp_type, x=x, M=$M, L=2.0, period=3.0)
value, slope = jax.jit(jax.value_and_grad(lambda b: m.kernel(beta=b, **data)))(beta)
np.savetxt("out.txt", np.concatenate([[value], slope]), fmt="%.17g")
""")
            run(Cmd(`$rk_jax_python run.py`; dir))
            out = parse.(Float64, readlines(joinpath(dir, "out.txt")))
            @test out[1] ≈ sum(abs2, f) rtol = 1e-10
            @test out[2:end] ≈ 2 .* (dense' * f) rtol = 1e-9
        end
    end
end

# --- the consumer's shape: data-only basis, parameter-dependent weights -------

# As an `@rkppl` program calls them: the basis table from the data alone and
# the spectral weights of one GP type (0 squared exponential, 1 periodic, 2
# Matérn of order `nu`) from the length scale and magnitude.
@kernel toy_gp_basis(gp_type::Int64, M::Int64, L::Float64, w0::Float64,
        x::Vector{Float64}) = begin
    table = begin
        out = zeros(0, 0)
        if gp_type == 1
            out = hsgp_periodic_basis(x; k = M, period = 2 * pi / w0)[1]
        else
            out = hsgp_basis(x; k = M, domain = (-L, L))[1]
        end
        out
    end
    return table
end
@kernel toy_gp_weights(gp_type::Int64, nu::Float64, M::Int64, L::Float64, w0::Float64,
        alpha::Float64, rho::Float64) = begin
    weights = begin
        out = zeros(0)
        if gp_type == 1
            harmonics = hsgp_periodic_basis(zeros(0); k = M, period = 2 * pi / w0)[2]
            out = hsgp_periodic_sqrt_spd(harmonics, alpha, rho)
        else
            lambda = hsgp_basis(zeros(0); k = M, domain = (-L, L))[2]
            if gp_type == 0
                out = hsgp_sqrt_spd(lambda, alpha, rho)
            else
                out = hsgp_matern_sqrt_spd(lambda, alpha, rho, nu)
            end
        end
        out
    end
    return weights
end
const toy_gp = @rkppl begin
    alpha ~ LogNormal(0.0, 0.5)
    rho ~ LogNormal(-1.0, 0.5)
    eta[1:n_eta] .~ Normal.(0, 1)
    PHI = toy_gp_basis(gp_type, M, L, w0, x)
    w = toy_gp_weights(gp_type, nu, M, L, w0, alpha, rho)
    f = PHI * (w .* eta)
    y .~ Normal.(f, 0.2)
end

# The entries' C records, as `cpp_header` declares them (checked below).
struct CVector
    data::Ptr{Float64}
    length::Int64
end
struct CMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct COutMatrix
    data::Ptr{Float64}
    capacity::Int64
    rows::Int64
    cols::Int64
end
struct ToyDataInputs
    L::Float64
    M::Int64
    gp_type::Int64
    n_eta::Int64
    nu::Float64
    w0::Float64
    x::CVector
    y::CVector
end
struct ToyLogDensityInputs
    u::CVector
    L::Float64
    M::Int64
    gp_type::Int64
    n_eta::Int64
    nu::Float64
    w0::Float64
    x::CVector
    y::CVector
    PHI::CMatrix
end

const TX = collect(range(-1.0, 1.0; length = 14))
const TY = sin.(3 .* TX) .+ 0.1 .* cos.(7 .* TX)
toy_binding(gp_type, M, nu) = toy_gp(; gp_type, M, L = 1.5, w0 = 2.0, x = TX, nu,
    n_eta = gp_type == 1 ? 2M : M) | (; y = TY)
toy_point(gp_type, M, rho) = vcat(log(0.8), log(rho),
    0.3 .* sin.(1:(gp_type == 1 ? 2M : M)))
# The density by hand, from the helpers' native methods.
function toy_reference(gp_type, M, nu, u)
    alpha, rho, eta = exp(u[1]), exp(u[2]), u[3:end]
    if gp_type == 1
        PHI, h = hsgp_periodic_basis(TX; k = M, period = 2pi / 2.0)
        w = hsgp_periodic_sqrt_spd(h, alpha, rho)
    else
        PHI, lambda = hsgp_basis(TX; k = M, domain = (-1.5, 1.5))
        w = gp_type == 0 ? hsgp_sqrt_spd(lambda, alpha, rho) :
            hsgp_matern_sqrt_spd(lambda, alpha, rho, nu)
    end
    PHI, logpdf(Normal(0.0, 0.5), u[1]) + logpdf(Normal(-1.0, 0.5), u[2]) +
        sum(logpdf.(Normal(0, 1), eta)) + sum(logpdf.(Normal.(PHI * (w .* eta), 0.2), TY))
end
# (gp_type, M, nu, rho): each type, each Matérn order, and periodic weights
# whose `besselix` underflows (harmonics 71 to 100 at `rho = 20`).
const TOY_CASES = [(0, 8, 1.5, 0.4), (2, 8, 0.5, 0.4), (2, 8, 1.5, 0.3), (2, 8, 2.5, 0.6),
                   (1, 5, 1.5, 0.7), (1, 100, 1.5, 20.0)]

@stestset "a program's C++ and JAX through the helpers agree with native" begin
    # One data entry and one density entry serve every GP type: the type, the
    # number of basis functions and the data are the entries' inputs.
    bound = toy_binding(0, 8, 1.5)
    built = build_kernel(bound)
    lp_source = cpp_source(built, bound; name = :toy_lp)
    data_source = cpp_source(built, bound; want = :data, name = :toy_data)
    @test occursin(r"double rk_L;\s*int64_t rk_M;\s*int64_t rk_gp_type;\s*int64_t rk_n_eta;\s*double rk_nu;\s*double rk_w0;\s*toy_data_inputs_rk_x rk_x;\s*toy_data_inputs_rk_y rk_y;\s*}",
        cpp_header(data_source))
    @test occursin(r"toy_lp_inputs_rk_unconstrained rk_unconstrained;\s*double rk_L;\s*int64_t rk_M;\s*int64_t rk_gp_type;\s*int64_t rk_n_eta;\s*double rk_nu;\s*double rk_w0;\s*toy_lp_inputs_rk_x rk_x;\s*toy_lp_inputs_rk_y rk_y;\s*toy_lp_inputs_rk_PHI rk_PHI;\s*}",
        cpp_header(lp_source))
    natives = map(TOY_CASES) do (gp_type, M, nu, rho)
        b = toy_binding(gp_type, M, nu)
        k = build_kernel(b)
        u = toy_point(gp_type, M, rho)
        PHI, reference = toy_reference(gp_type, M, nu, u)
        lp = prepare_query(k, b, :sampler)(u)
        @test lp ≈ reference rtol = 1e-12
        @test entry_data(b).PHI == PHI
        (; b, k, u, PHI, lp)
    end
    if COMPILER === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        with_cpp_library([string(lp_source), string(data_source)], "toy_gp") do handle
            for ((gp_type, M, nu, _), n) in zip(TOY_CASES, natives)
                n_eta = length(n.u) - 2
                buffer = fill(NaN, length(TX) * 2M)
                out = Ref(COutMatrix(pointer(buffer), length(buffer), -1, -1))
                status = GC.@preserve buffer begin
                    inputs = ToyDataInputs(1.5, M, gp_type, n_eta, nu, 2.0,
                        CVector(pointer(TX), length(TX)), CVector(pointer(TY), length(TY)))
                    ccall(_Libdl.dlsym(handle, :toy_data), Cint,
                        (Ref{ToyDataInputs}, Ref{COutMatrix}), inputs, out)
                end
                @test status == 0
                rows, cols = out[].rows, out[].cols
                @test (rows, cols) == size(n.PHI)
                PHI = reshape(buffer[1:rows*cols], rows, cols)
                @test PHI ≈ n.PHI rtol = 1e-12
                value = Ref(NaN)
                status = GC.@preserve buffer begin
                    inputs = ToyLogDensityInputs(CVector(pointer(n.u), length(n.u)),
                        1.5, M, gp_type, n_eta, nu, 2.0,
                        CVector(pointer(TX), length(TX)), CVector(pointer(TY), length(TY)),
                        CMatrix(pointer(buffer), rows, cols))
                    ccall(_Libdl.dlsym(handle, :toy_lp), Cint,
                        (Ref{ToyLogDensityInputs}, Ref{Cdouble}), inputs, value)
                end
                @test status == 0
                @test value[] ≈ n.lp rtol = 1e-12
            end
        end
    end
    for n in natives
        src = jax_source(n.k, n.b)
        @test src isa JAXSource
        brm_jax_require_python() || continue
        run = brm_jax_run(src, [entry_data(n.b; derived = false)], [[n.u]])
        res = run.datasets[1]["points"][1]
        @test res["log_density"]["eager"] ≈ n.lp rtol = 1e-12
        @test res["log_density"]["jit"] ≈ n.lp rtol = 1e-12
        central(i; h = 1e-6) = (prepare_query(n.k, n.b, :sampler)(setindex!(copy(n.u), n.u[i] + h, i)) -
                                prepare_query(n.k, n.b, :sampler)(setindex!(copy(n.u), n.u[i] - h, i))) / 2h
        @test vec(collect(res["grad"]))[1:2] ≈ [central(1), central(2)] rtol = 1e-6
    end
end
