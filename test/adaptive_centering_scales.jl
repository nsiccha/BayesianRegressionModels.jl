# `adaptive_centering_scale_table` and `adaptive_centering_log_scale`: an HSGP
# cell's floored log scale from its exported record, as a function that
# ReactiveKernels' `cpp_source` and `jax_source` translate. The table form is
# compared with the maps' own scale (`_adaptive_hsgp_log_scale`) and the emitted
# C++ and JAX with the native function, the JAX gradient included. That the
# records describe the maps is `test/adaptive_centering_cells.jl`, which reads
# them with an oracle of its own.
#
#     julia --startup-file=no --project=test test/adaptive_centering_scales.jl [filter...]
using Test
include(joinpath(@__DIR__, "jax_module_driver.jl"))
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions, Random
using ReactiveKernelsCpp, ReactiveKernelsJAX
import Enzyme
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels
const _Libdl = BRM.Libdl
const COMPILER = Sys.which("c++")

# One bounded hyperparameter, a known one, and predicted ones.
sampled(i; lower=0.0, upper=Inf) = (; coordinate=i, lower, upper)
known(v) = (; coordinate=0, lower=v, upper=v)
no_sd = (; coordinate=0, lower=0.0, upper=0.0)
log_predictor(intercept, sd, z) = (; kind=:log_predictor, intercept, sd, z)
log_linear(intercept, sd, z, slopes) =
    (; kind=:log_linear_predictor, intercept, sd, z, slopes)
matern_constant(nu, d) = BRM._brm_hsgp_matern_log_constant(nu, d)

const SCALES = [
    # squared exponential: one shared length scale, one per axis, a known SD
    (; spectrum=:exp_quad, sigma=sampled(1), length_scales=[sampled(2)], omega2=[2.0, 5.0]),
    (; spectrum=:exp_quad, sigma=sampled(1), length_scales=[sampled(2; lower=0.1), sampled(3; lower=0.2, upper=4.0)],
       omega2=[2.0, 5.0]),
    (; spectrum=:exp_quad, sigma=known(0.7), length_scales=[sampled(2)], omega2=[1.5]),
    # far below the floor
    (; spectrum=:exp_quad, sigma=sampled(1), length_scales=[known(12.0)], omega2=[90.0]),
    (; spectrum=:matern, sigma=sampled(1), length_scales=[sampled(2), sampled(3)], omega2=[2.0, 5.0],
       nu=1.5, matern_log_constant=matern_constant(1.5, 2)),
    # `besselix` of harmonic 71 at length scale 20 underflows; its log does not
    (; spectrum=:periodic, sigma=sampled(1), length_scales=[sampled(3)], omega2=Float64[], harmonic=2),
    (; spectrum=:periodic, sigma=sampled(1), length_scales=[known(20.0)], omega2=Float64[], harmonic=71),
    (; spectrum=:space_periodic, sigma=sampled(1), length_scales=[sampled(2), sampled(3)],
       omega2=[2.0, 5.0], harmonic=3),
    # a level's own scales: predicted with and without a covariate, floored
    (; spectrum=:exp_quad, sigma=log_predictor(4, sampled(5), 6),
       length_scales=[log_linear(4, no_sd, 0, [(; coordinate=7, lower=-Inf, upper=Inf, value=0.4),
                                               (; coordinate=5, lower=0.0, upper=Inf, value=-1.2)])],
       omega2=[2.0], rho_floor=0.05),
    (; spectrum=:exp_quad, sigma=sampled(1), length_scales=[log_predictor(4, no_sd, 0)],
       omega2=[2.0], rho_floor=3.0)]
const POINTS = [[0.3, -0.4, 0.2, -0.6, 0.1, 0.8, -0.5], zeros(7), [-1.2, 1.1, -0.9, 0.5, -0.3, -1.4, 0.6]]

# `exp(-x) I_j(x)` for an integer order from its power series (DLMF 10.25.2).
function scaled_bessel(j, x)
    term = total = (x / 2)^j / factorial(big(j))
    m = 0
    while term > eps(total)
        m += 1
        term *= x^2 / (4 * m * (m + j))
        total += term
    end
    exp(-x) * total
end

# The same number from the record's fields, written out.
function written_out(s, x)
    value(h) = h.coordinate == 0 ? h.lower : isfinite(h.upper) ?
        h.lower + (h.upper - h.lower) / (1 + exp(-x[h.coordinate])) : h.lower + exp(x[h.coordinate])
    function log_value(h)
        haskey(h, :kind) || return log(value(h))
        out = x[h.intercept] + sum(t.value * (isfinite(t.lower) ? value(t) : x[t.coordinate])
            for t in get(h, :slopes, ()); init=0.0)
        h.sd.coordinate == 0 ? out : out + value(h.sd) * x[h.z]
    end
    rho(h) = haskey(h, :kind) ? max(exp(log_value(h)), get(s, :rho_floor, 0.0)) : value(h)
    r = map(rho, s.length_scales)
    waves(j, r) = (log(2) + log(scaled_bessel(Int(j), 1 / big(r)^2))) / 2
    l = log_value(s.sigma)
    d = length(s.omega2)
    if s.spectrum === :matern
        l += (s.matern_log_constant + sum(log, r) -
            (s.nu + d / 2) * log(2s.nu + sum(r .^ 2 .* s.omega2))) / 2
    else
        axis(a) = r[length(r) == 1 || s.spectrum === :space_periodic ? 1 : a]
        l += sum(log(axis(a) * sqrt(2pi)) / 2 - axis(a)^2 * s.omega2[a] / 4 for a in 1:d; init=0.0)
        s.spectrum in (:periodic, :space_periodic) && (l += waves(s.harmonic, last(r)))
    end
    Float64(l > -110 ? l : -150 + log1p(exp(l + 150)))
end

@stestset "native: the table form is each record's log scale" begin
    table = adaptive_centering_scale_table(SCALES)
    for x in POINTS, (p, s) in enumerate(SCALES)
        expected = written_out(s, x)
        @test adaptive_centering_log_scale(x, table, p) ≈ expected rtol=1e-12
        @test adaptive_centering_log_scale(x, s) == adaptive_centering_log_scale(x, table, p)
    end
    # A hyperparameter several cells read is one column.
    @test length(table.predicted) == length(unique(h for s in SCALES
        for h in (s.sigma, s.length_scales...)))
    single = adaptive_centering_scale_table(SCALES; float_type=Float32)
    @test eltype(single.omega2) === Float32
    x = first(POINTS)
    @test all(p -> isapprox(adaptive_centering_log_scale(Float32.(x), single, p),
        adaptive_centering_log_scale(x, table, p); rtol=1e-4, atol=1e-4), eachindex(SCALES))
end

@stestset "native: the maps' own scales" begin
    n = 24
    data = (; x=collect(range(-1.0, 1.0; length=n)), x2=sinpi.(range(0, 1.7; length=n)),
        t=collect(1.0:n), g=repeat(["a", "b", "c"], 8), dose=repeat([-0.5, 0.4, 1.5], 8),
        y=randn(Xoshiro(5), n))
    rk = RKBRMI(@brm data begin
        mu ~ 1 + hsgp(x, x2; k=(2, 3), iso=false) + hsgp(x2; k=3, cov=:matern52)
        nu ~ 0 + hsgp(x; k=2, by=g)
        log(sd(hsgp(x))) ~ 1 + dose + (1 | g)
        m = mu .+ nu
        y .~ Normal.(m, 1.0)
    end)
    names = coordinate_names(rk.model.layout)
    plan = adaptive_centering_cells(rk; hsgp_levels=true)
    cells = [c for c in plan.cells if c.family === :hsgp]
    table = adaptive_centering_scale_table([c.scale for c in cells])
    x = randn(Xoshiro(6), length(names))
    blocks = BRM._rk_adaptive_hsgp_blocks(rk, names)
    natives = [BRM._adaptive_hsgp_log_scale(x, block, b) for block in blocks
        for b in axes(block.omega2, 1)]
    basis = [p for (p, c) in enumerate(cells) if plan.blocks[c.block].kind === :basis]
    @test !isempty(natives) && length(basis) == length(natives)
    @test [adaptive_centering_log_scale(x, table, p) for p in basis] == natives
end

@stestset "refusals name the unknown record" begin
    s = first(SCALES)
    @test_throws "unknown spectrum :rational" adaptive_centering_scale_table([merge(s, (; spectrum=:rational))])
    @test_throws "unknown hyperparameter kind :spline" adaptive_centering_scale_table(
        [merge(s, (; sigma=(; kind=:spline, coordinate=1)))])
    @test_throws "names no spectrum" adaptive_centering_scale_table([(; sigma=sampled(1))])
    @test_throws "length scales" adaptive_centering_scale_table(
        [merge(s, (; length_scales=[sampled(1), sampled(2), sampled(3)]))])
end

# As a consumer calls it: every cell's log scale, and one number to differentiate.
@kernel function cell_log_scales(x, table, weights)
    scales = [adaptive_centering_log_scale(x, table, p) for p in eachindex(weights)]
    total = sum(weights .* scales)
    return total
end

const WEIGHTS = collect(range(0.5, 1.5; length=length(SCALES)))

# The entry takes one record of its inputs and one of its outputs, each field in
# 8-byte words: a vector is its data pointer and length, a matrix its rows and
# columns (ReactiveKernels docs, `cpp-aggregate`).
words(a::Vector) = UInt64[UInt(pointer(a)), length(a)]
words(a::Matrix) = UInt64[UInt(pointer(a)), size(a)...]

@stestset "emitted C++: values" begin
    table = adaptive_centering_scale_table(SCALES)
    @test all(a -> eltype(a) in (Float64, Int64), table)
    source = string(cpp_source(cell_log_scales; have=(:x, :table, :weights), want=(:scales, :total),
        types=(; x=Vector{Float64}, table=typeof(table), weights=Vector{Float64}),
        name=:cell_log_scales, runtime=:portable))
    if COMPILER === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "scales.cpp"), joinpath(dir, "scales." * _Libdl.dlext)
            write(file, source)
            run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions -DRK_CPP_MATVEC_LOOP $file -o $library`)
            handle = _Libdl.dlopen(library)
            try
                f = _Libdl.dlsym(handle, :cell_log_scales)
                for x in POINTS
                    scales = fill(NaN, length(SCALES))
                    GC.@preserve x table scales begin
                        inputs = reduce(vcat, map(words, (x, table..., WEIGHTS)))
                        outputs = [words(scales); UInt64(0); UInt64(0)]
                        status = ccall(f, Cint, (Ptr{UInt64}, Ptr{UInt64}), inputs, outputs)
                    end
                    @test status == 0 && outputs[3] == length(SCALES)
                    @test scales ≈ [adaptive_centering_log_scale(x, table, p)
                        for p in eachindex(SCALES)] rtol=1e-12
                    @test reinterpret(Float64, outputs[4]) ≈ sum(WEIGHTS .* scales) rtol=1e-12
                end
            finally
                _Libdl.dlclose(handle)
            end
        end
    end
end

@stestset "emitted JAX: values and gradients" begin
    table = adaptive_centering_scale_table(SCALES)
    ports = (:x, :table, :weights)
    source = jax_source(cell_log_scales; have=ports, functions=(evaluate=:total, scales=:scales),
        types=NamedTuple{ports}(typeof.((first(POINTS), table, WEIGHTS))))
    checks = IOBuffer()
    for x in POINTS
        f(x) = sum(WEIGHTS[p] * adaptive_centering_log_scale(x, table, p) for p in eachindex(WEIGHTS))
        gradient = only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x))
        @test all(isfinite, gradient)
        println(checks, "check(", _py(x), ", ", _py([adaptive_centering_log_scale(x, table, p)
            for p in eachindex(WEIGHTS)]), ", ", _py(gradient), ")")
    end
    brm_jax_require_python() && mktempdir() do dir
        write(joinpath(dir, "scales.py"), source)
        script = joinpath(dir, "check.py")
        write(script, """
            import importlib, jax, numpy as np
            jax.config.update("jax_enable_x64", True)
            m = importlib.import_module("scales")
            table, weights = $(_py(Tuple(table))), $(_py(WEIGHTS))
            def check(x, scales, slope):
                np.testing.assert_allclose(jax.jit(m.scales)(x, table, weights), scales, rtol=1e-12)
                gradient = jax.jit(jax.grad(m.evaluate))(x, table, weights)
                np.testing.assert_allclose(gradient, slope, rtol=1e-9, atol=1e-12)
            """ * String(take!(checks)))
        @test success(pipeline(`$BRM_JAX_PYTHON $script`; stdout, stderr))
    end
end
