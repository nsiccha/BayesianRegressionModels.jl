# The two kernels of the SVI device table that carry written slopes:
# `centering_control` and `carried_density`. A kernel that calls them is
# differentiated natively with Enzyme and in emitted JAX, and its slopes are
# compared with the ones BRM's native fit adds. RK_JAX_PYTHON selects the
# interpreter, as in nlme_svi_device_kernels.jl.
using Test, LinearAlgebra, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
include("jax_module_driver.jl")
using Enzyme
const BRM = BayesianRegressionModels

const centering_control = BRM._rk_svi_kernels().centering_control
const carried_density = BRM._rk_svi_kernels().carried_density

@kernel function svi_slope_caller(point, globals, logits, weights, columns, prior)
    coupled = isnothing(prior.coupling) ? nothing : globals[columns]
    # A dotted call would prepare the kernel at run time, which Enzyme refuses.
    controls = [centering_control(x) for x in logits]
    result = sum(weights .* controls) + 2.0 * carried_density(point, coupled, prior)
    return result
end

# Records are tuples in an emitted module.
svi_slope_record(x::NamedTuple) = map(svi_slope_record, Tuple(x))
svi_slope_record(x) = x

@testset "written slopes of the SVI device kernels" begin
    logits, weights = [-Inf, -900.0, -2.0, 0.25, Inf], [1.5, -0.7, 0.4, 2.0, -3.0]
    controls = BRM._brm_svi_control.(logits)
    @test controls[[1, end]] == [0.0, 1.0]
    control_slopes = weights .* controls .* (1 .- controls)
    @test iszero(control_slopes[[1, end]])

    Λ = [2.4 -0.7 0.2; -0.7 1.2 0.1; 0.2 0.1 0.9]
    U = Matrix(cholesky(Λ).L)
    ρ, Β = [-0.7, 0.2, 0.1], reshape([0.4, -0.2, 0.3], 3, 1)
    factor = BRM._BRMSVILowRankUnit(ρ, Β)
    M = [0.1, 0.3, -0.2]
    c = (; rows=[3, 1], columns=[3, 1], W=[0.3 -0.5; 1.2 0.7], center=[0.6, -0.1])
    point, globals = [0.7, 0.2, -1.1], [0.2, 0.4, -0.5]
    dense = (; precision=Λ, root=U, log_scale=nothing, loading=nothing)
    structured = (; precision=nothing, root=nothing, log_scale=ρ, loading=Β)
    dense_units = (; M=[M], Λ=[Λ], U=[U])
    structured_units = (; M=[M], Λ=[BRM._BRMSVIUnitPrecision(factor)], U=[BRM._BRMSVIUnitRoot(factor)])
    coupling = (; c.rows, weights=c.W, c.center)
    caller = prepare(svi_slope_caller)
    modules = Pair{String,Any}[]
    checks = IOBuffer()
    @testset "$precision precision, $(isnothing(carried) ? "no coupling" : "coupled")" for
            (precision, arrays, units) in (("dense", dense, dense_units),
                ("structured", structured, structured_units)), carried in (c, nothing)
        prior = (; mean=M, arrays..., coupling=isnothing(carried) ? nothing : coupling)
        global_slope = zeros(3)
        density, point_slope = BRM._brm_svi_carried_term!(global_slope, units, 1, globals, point, carried)
        value = sum(weights .* controls) + 2density
        slopes = (2 .* point_slope, 2 .* global_slope, control_slopes)
        @test iszero(global_slope) == isnothing(carried)

        inputs = (point, globals, logits)
        shadows = map(zero, inputs)
        data = (weights, c.columns, prior)
        @test caller(inputs..., data...) ≈ value rtol=1e-14
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(caller), Enzyme.Active,
            map(Enzyme.Duplicated, inputs, shadows)..., map(Enzyme.Const, data)...)
        # Native Julia and RK may factorize a structured precision differently.
        @test all(isapprox.(shadows, slopes; rtol=1e-14))
        precision == "dense" && @test shadows[1:2] == slopes[1:2]
        @test iszero(shadows[3][[1, end]])

        name = "slopes_$(length(modules) + 1)"
        ports = (:point, :globals, :logits, :weights, :columns, :prior)
        push!(modules, name => jax_source(svi_slope_caller; have=ports,
            functions=(evaluate=:result,), types=NamedTuple{ports}(typeof.((inputs..., data...)))))
        println(checks, "check(", repr(name), ", ", _py(map(svi_slope_record, (inputs..., data...))),
            ", ", _py(value), ", ", _py(slopes), ")")
    end
    brm_jax_require_python() && mktempdir() do dir
        foreach(((name, source),) -> write(joinpath(dir, name * ".py"), source), modules)
        script = joinpath(dir, "check.py")
        write(script, """
            import importlib, jax, numpy as np
            jax.config.update("jax_enable_x64", True)
            def check(name, args, value, slopes):
                evaluate = importlib.import_module(name).evaluate
                actual, gradient = jax.jit(jax.value_and_grad(evaluate, (0, 1, 2)))(*args)
                np.testing.assert_allclose(actual, value, rtol=1e-14)
                for x, reference in zip(gradient, slopes, strict=True):
                    np.testing.assert_allclose(x, reference, rtol=1e-14, atol=1e-15)
                assert gradient[2][0] == 0 and gradient[2][-1] == 0
            """ * String(take!(checks)))
        @test success(pipeline(`$BRM_JAX_PYTHON $script`; stdout, stderr))
    end
end
