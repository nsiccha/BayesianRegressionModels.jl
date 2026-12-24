# RK_JAX_PYTHON selects a provisioned interpreter. On an allocated GPU
# lane, BRM_SVI_TEST_GPU=1 also checks the placement of every result.
using Test, LinearAlgebra, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
include("jax_module_driver.jl")
using Enzyme, DifferentiationInterface
const BRM = BayesianRegressionModels

@testset "SVI kernels agree in Julia and compiled JAX" begin
    kernels = BRM._rk_svi_kernels()
    μ, ρ, ε = [0.1, -0.4], [-0.7, 0.2], [1.2, -0.5]
    B = reshape([0.4, -0.2], 2, 1)
    for loading in (zeros(2, 0), B, [1.0 0.4 -0.3; -0.2 0.7 0.1])
        covariance = Diagonal(exp.(2 .* ρ)) + loading * loading'
        diagonal, gradient = prepare(kernels.global_entropy)(ρ, loading)
        @test diagonal ≈ exp.(2 .* ρ) .* diag(inv(covariance))
        @test gradient ≈ covariance \ loading
        @test prepare(kernels.global_logdet)(ρ, loading) ≈ logdet(covariance)
    end
    precision = [2.0 0.4; 0.4 1.6]
    reference = inv(Symmetric(precision))
    root = Matrix(cholesky(Symmetric(precision)).L)
    @test prepare(kernels.unit_covariance)(precision) ≈ reference
    @test prepare(kernels.dense_logsd)(precision) ≈ log.(diag(reference)) / 2
    @test prepare(kernels.unit_entropy)(root) ≈ logdet(reference) / 2
    @test prepare(kernels.marginal_logsd)(ρ[1], ε) ≈ log(exp(2ρ[1]) + sum(abs2, ε))/2
    @test prepare(kernels.weighted_average)(μ, ε, 0.6) ≈ 0.4μ + 0.6ε
    @test prepare(kernels.running_average)(μ, ε, 4) ≈ (3μ + ε)/4
    @test prepare(kernels.centering_control)(-2.0) ≈ 1/(1+exp(2.0))
    lambda, axis = prepare(kernels.curvature_axis)([1.0, 0.0], [-1.0, 1e-8])
    @test lambda ≈ 2.5e-17
    @test norm(axis) ≈ 1.0
    # Bound the coefficients together, before mapping them to the mean.
    # The original loadings need not be orthogonal or have unit norm.
    columns = [2.0 2.0; -1.0 0.5]
    project = prepare(kernels.global_mean_projection)
    displace = prepare(kernels.global_mean_displacement)
    @test project(columns, [1.0, 2.0]) == [0.0, 3.0]
    @test displace(columns, [3.0, 4.0], 0.5) ≈ columns * [0.3, 0.4]
    @test displace(B, [0.1], 0.5) ≈ B[:, 1] .* 0.1
    @test displace(columns, zeros(2), 0.5) == zeros(2)
    # Independent triangular solve and parent order for a third channel.
    # Three neighbor slots are available, only two are real.
    L = [1.0 0.0 0.0; 0.6 0.8 0.0; 0.3 -0.5 sqrt(0.66)]
    w = [0.2, -0.4]
    a = L[1:2,1:2]' \ L[3,1:2]
    expected_row = [w; a[1]; -a[1] .* w; a[2]; -a[2] .* w; 0.7 * L[3,3]]
    native_row = BRM.brm_gmrf_conditional_factor([w; 0.7], BRM._brm_vecchia_channel_factor(L, 3))
    @test native_row ≈ expected_row
    packed = prepare(kernels.sweep_row)([w; 0.0], 0.49, 2, L, 3)
    @test [packed[1:8]; packed[end]] ≈ expected_row
    @test all(iszero, packed[9:end-1])
    # The slopes of a carried prior are checked in nlme_svi_device_slopes.jl.
    carried = (; mean=μ, precision, root, log_scale=nothing, loading=nothing,
        coupling=(; rows=[2, 1], weights=B, center=[-0.5]))
    cases = [
        :sweep_row => ([w; 0.0], 0.49, 2, L, 3),
        :global_draw => (μ, ρ, B, ε, [0.3]),
        :global_draw => (μ, ρ, zeros(2, 0), ε, Float64[]),
        :antithetic_pair => (μ, ε),
        :unit_offset => ([2.0 9.0; 0.5 1.0], ε),
        :whitened_difference => ([2.0 9.0; 0.5 1.0], ε),
        :work_weight => ([1, 2], 3, [0.2, 0.3]),
        :global_gradient => (μ, ε, [0.3], exp.(ρ), [0.4, 0.9], B),
        :site_visit => (0.0, 0.0, false, 1.0, 0.0, 1.5, 0.5, -12.0, 0.1, 0.25),
        :site_visit => (1.5, -3.75, true, 1.0, 0.0, 1.5, 0.5, 40.0, 0.1, 0.25),
        :site_visit => (0.3, 0.9, true, -0.5, 0.2, 0.8, -0.7, 4.0, 0.05, 0.5),
        :site_gradient => (0.1, -0.7, 2.4, 0.3, -0.5, 0.4),
        :site_loading_gradient => (0.4, 2.4, 0.3),
        :site_loading_gradient => (ε, 2.4, μ),
        :sparse_entropy => (),
        :sweep_row => ([0.3, -0.5, 0.0], 0.7, 2, root, 2),
        :sweep_row => (zeros(2), 1.0, 0, root, 1),
        :sweep_row => (zeros(2), 1.0, 0, root, 2),
        :sweep_row => ([0.2], 0.7, 1, [1.0;;], 1),
        :sweep_correlation => (μ, ρ, ε, [true, true], 1, 2, 0.9, 0.2),
        :sweep_correlation => (μ, ρ, ε, [true, true], 2, 2, 0.9, 0.2),
        :sweep_correlation => ([1e-10, 0.0], zeros(2), zeros(2), [true, true], 2, 1, 0.9, 0.2),
        :sweep_correlation => (μ, ρ, ε, [true, false], 2, 2, 0.9, 0.2),
        :sweep_correlation => (μ, ρ, ε, [true, false], 1, 2, 0.9, 0.2),
        :sweep_logsd => (0.7, [0.2, -0.3]),
        :sweep_logsd => (1.0, Float64[]),
        :sweep_map => (0.4, -0.3),
        :sweep_map => (1.0, -0.3),
        :sweep_location => (-0.3, 0.8, 1.7, true),
        :sweep_location => (-0.3, 0.8, 1.7, false),
        :sweep_value => (0.8, 0.6, -0.4, 1.1),
        :sweep_value => (1.0, 0.0, 0.4, 4.1),
        :sweep_parent => (-0.2, 0.6, 1.4, 0.8, 0.7, -0.1, true),
        :sweep_parent => (-0.2, 0.6, 1.4, 0.8, 0.7, -0.1, false),
        :sweep_hyper => (0.5, 0.3, -0.2, 0.8, 0.7, 0.6, 0.2, true),
        :sweep_hyper => (0.5, 0.3, -0.2, 0.8, 0.7, 0.6, 0.2, false),
        :sweep_hyper => (0.5, 0.3, -0.2, NaN, 0.7, 0.6, NaN, false),
        :sweep_control => (0.3, 0.5, -0.2, 0.3, 0.6, 0.2, 0.0),
        :sweep_control => (0.3, 0.5, -0.2, 0.3, 0.6, 0.2, 1.7),
        :sweep_prior => (0.6, -0.3, 0.5, true),
        :sweep_prior => (0.6, -0.3, 0.5, false),
        :sweep_prior_gradient => (0.5, -0.1, 0.2, 0.3),
        :sweep_slope => (-0.5, 0.3, true),
        :sweep_slope => (-0.5, 0.3, false),
        :sweep_objective => (-3.0, 2.5, true, true),
        :sweep_objective => (-3.0, 2.5, false, true),
        :sweep_objective => (-3.0, 2.5, false, false),
        :field_reader => (μ, ε),
        :field_length => (2.5, 0.0, 0.0, false),
        :field_length => (0.0, 1.5, -0.3, true),
        :field_lkj => ([0.2], [1, 2]),
        :field_lkj => ([-2.0, 0.0, 0.7], [1, 2, 3]),
        :field_lkj => ([22.0], [1, 2]),
        :field_law_gradient => (reshape(collect(0.1:0.1:0.4), 4, 1), root),
        :field_residual => (0.2, 0.8, 1.3, true),
        :field_residual => (0.2, 1.0, -8.0, false),
        :field_kappa => (2.5,),
        :field_matern => (0.0,),
        :field_matern => (1e-10,),
        :field_matern => (1.0,),
        :field_matern => (80.0,),
        :field_matern_slope => (0.0,),
        :field_matern_slope => (1e-10,),
        :field_matern_slope => (1.0,),
        :field_matern_slope => (80.0,),
        :field_system => ([1.0 0.3 0.0; 0.3 1.0 0.0; 0.0 0.0 1.0], [0.1, 0.4, 0.0]),
        :field_system => (ones(2, 2), [0.1, 0.1]),
        :field_solve => (Matrix(root), [0.2, -0.5]),
        :field_time => (0.2, 1.5),
        :field_correlation => (0.2, 0.3, true, false),
        :field_correlation => (0.2, 0.3, false, false),
        :field_correlation => (0.2, 0.3, false, true),
        :field_slope => (0.5, 0.2, 0.1, 0.6, -0.4, true),
        :field_slope => (0.5, 0.2, 0.1, 0.6, -0.4, false),
        :field_score => (-0.8, 0.6, true, true),
        :field_score => (-0.8, 0.6, true, false),
        :field_score => (-0.8, 0.0, false, false),
        :field_parent => (0.2, -0.8, 1.3, 0.4, true, true),
        :field_parent => (0.2, -0.8, 1.3, 0.4, true, false),
        :field_parent => (0.2, -0.8, 1.3, 0.4, false, false),
        :field_density => (1.3, 4, 0.7),
        :field_density => (4.1, 0, 0.0),
        :field_normalizer => (3, 2, -0.1),
        :field_cross_bar => (0.1, 0.8, 0.3, 0.7),
        :field_matrix_bar => (-0.2, 0.6, -0.4, 0.7, 0.2),
        :field_channel_bar => (-0.2, 0.6, -0.4),
        :streaming_dense => (ε, precision, root),
        :gram_solve => (root, ε),
        :streaming_dense => (Float64[], zeros(0, 0), zeros(0, 0)),
        :streaming_unit => (ε, precision * ε, logdet(precision) / 2),
        :streaming_global => (Float64[], Float64[], 0.0),
        :carried_shift => (B, [0.8], [-0.5]),
        :carried_gradient => (B, ε),
        :carried_term => (ε, [0.8], carried),
        :carried_term => (ε, nothing, merge(carried, (; coupling=nothing))),
        :carried_density => (ε, [0.8], carried),
        :carried_density => (ε, nothing, merge(carried, (; coupling=nothing))),
        :narrow_geometry => (ρ, B),
        :narrow_geometry => (ρ, zeros(2, 0)),
        :narrow_geometry => ([0.0, log(1e-10)], B),
        :global_entropy => (ρ, B),
        :global_entropy => (ρ, zeros(2, 0)),
        :global_logdet => (ρ, B),
        :global_logdet => (ρ, zeros(2, 0)),
        :global_logdet => (Float64[], zeros(0, 0)),
        :unit_entropy => (root,),
        :unit_entropy => (zeros(0, 0),),
        :unit_covariance => (precision,),
        :unit_covariance => (zeros(0, 0),),
        :weighted_average => (precision, reference, 0.3),
        :running_average => (μ, ε, 4),
        :dense_logsd => (precision,),
        :dense_logsd => (zeros(0, 0),),
        :marginal_logsd => (ρ[1], ε),
        :marginal_logsd => (ρ[2], Float64[]),
        :centering_control => (0.25,),
        :centering_control => (-900.0,),
        :global_step_scale => (ρ, B, exp.(ρ), 0.5),
        :global_mean_projection => (columns, [1.0, 2.0]),
        :global_mean_projection => (zeros(2, 0), ε),
        :global_mean_displacement => (columns, [3.0, 4.0], 0.5),
        :global_mean_displacement => (B, [0.1], 0.5),
        :global_mean_displacement => (columns, zeros(2), 0.5),
        :global_mean_displacement => (zeros(2, 0), Float64[], 0.5),
        :batch_clip => ([4.0, 9.0], 10.0),
        :clip_gradient => ([-1e4, 5.0], [4.0, 0.0], 0.9, 2.0),
        :sd_shrink => ([9.0, 4.0, 1.0], [2.0, Inf, 0.0]),
        :bound_sd => (ρ, B, [0.3, Inf]),
        :bound_sd => (ρ, zeros(2, 0), [0.3, Inf]),
        :precision_root => ([2.0 -0.2; 0.0 -3.0], sqrt(2.0)),
        :mean_trust => ([1.0 0.0; -0.2 3.0], [1.0, 2.0], 1.0),
        :curvature_axis => (ε, μ),
        :curvature_axis => (ε, -ε),
        :curvature_axis => ([1.0, 0.0], [-1.0, 1e-8]),
        :curvature_axis => (zero(ε), ε),
        :unit_design => ([0.2 -0.8; -0.7 1.1],),
        :unit_design => (zeros(2, 2),),
        :design_curvature => ([0.6 -1.0; 0.4 2.0], [0.9 -0.4; 0.4 0.9]),
        :positive_curvature => ([1.0 -0.4; -0.4 1.0],),
        :positive_curvature => ([-1.0 0.7; 0.7 2.0],),
        :newton_factor => (root, ε, [1.4 0.3; -0.5 0.4], true),
        :newton_factor => ([1.0 8.0; 0.0 1.0], [100.0, -0.5], [-2.0 0.0; 0.0 200.0], false),
        :newton_factor => (ones(1, 1), [0.0], zeros(1, 1), true),
        :unit_objective => (-3.0, 0.2, root),
        :newton_accept => (true, root, ε, 0.7, 0.7),
        :newton_accept => (true, root, ε, 0.7, 0.8),
        :newton_accept => (false, root, ε, 0.9, 0.7),
        :newton_accept => (true, root, [Inf, 0.0], 0.9, 0.7),
        :newton_accept => (true, [0.0 NaN; 0.0 0.0], ε, 0.9, 0.7),
        :newton_accept => (true, root, ε, 0.9, 0.7),
        :orthogonal_gap => ([-0.5 0.3; 0.1 1.0], true),
        :orthogonal_gap => ([-0.5 0.3; 0.1 1.0], false),
        :pair_stack => ([1.0 0.0; 0.2 1.1], [1.0 0.2; 0.2 1.25],
            2.0, [1.0, 0.0], 0.75, 1.0),
        :orthogonal_stack => (Matrix{Float64}(I, 2, 2), [1.0 0.2; 0.2 1.25],
            1.4, 0.75, 1.0),
        :dense_update => (μ, Matrix{Float64}(I, 2, 2),
            [1.0 0.0; 0.1 1.0; 1.1 -0.2; 0.3 0.9], ε, 0.75, 1.0),
        :coupling_noise => (ε, [2, 1], [0.25]),
        :coupled_mean => (μ, B, [0.2]),
        :coupling_baseline => (1.0, ε),
        :coupling_baseline => (1.0, [1.0, NaN]),
        :coupling_baseline => (-Inf, ε),
        :coupling_direction => ([2.0 9.0; 0.5 1.0], ε),
        :coupling_variances => ([2.0 9.0; 0.5 1.0],),
        :coupling_row_update => ([0.3, 2.5], 7, ε, [3.0, 2.0]),
        :coupling_metric => ([2.0 0.5; 0.5 1.0], ε),
        :coupling_step => (B, ε, [0.4], 1.4, 0.5, 0.25),
        :coupling_step => (B, ε, [0.0], 1.4, 0.5, 0.25),
        :coupling_step => (B, ε, [0.4], 1.4, 0.0, 0.25),
        :adam => (μ, [0.2, -0.1], [0.3, 0.9], ε, 0.9, 0.999, 0.19, 0.001999, 0.1),
    ]
    @testset "global Adam grows once and clips the next projected gradient" begin
        # Replay every input of the composed update through emitted JAX below.
        function recorded(name, args...)
            push!(cases, name => args)
            prepare(kernels[name])(args...)
        end
        q = (; μ, ρ, Β=B)
        x = BRM._brm_svi_global_vector(q)
        opt = BRM._BRMSVIAdam(length(x), 0.05)
        scale = recorded(:global_step_scale, ρ, B, exp.(ρ), 0.2)
        m, v = zeros(7), zeros(7)
        # A near cancellation on the first step makes the second projection
        # large relative to its history, while both mean gradients stay small.
        for (t, g) in enumerate(([1.0, 1.9], [1.0, -1.9]))
            grad = vcat(g, zeros(4))
            projected = vcat(grad .* scale, recorded(:global_mean_projection, B, g))
            bounded = t == 1 ? projected :
                recorded(:clip_gradient, projected, v, 1 - opt.β2^(t - 1), 2.0)
            step, m, v = recorded(:adam, zeros(7), m, v, bounded,
                opt.β1, opt.β2, 1 - opt.β1^t, 1 - opt.β2^t, opt.lr)
            expected = x + scale .* step[1:6]
            expected[1:2] .+= recorded(:global_mean_displacement, B, step[7:7], opt.lr)
            BRM._brm_svi_polish_global_step!(opt, q, x, grad, opt.lr; clip=2.0, rank=0.2)
            @test x ≈ expected
            @test opt.m ≈ m
            @test opt.v ≈ v
            @test (opt.t, opt.clipped) == (t, t - 1)
        end
    end
    for loading in (zeros(2, 0), zeros(2, 2), B, [0.4 -0.3; 0.2 0.7])
        eta = fill(0.25, size(loading, 2))
        covariance = Diagonal(exp.(2 .* ρ)) + loading * loading'
        offset = exp.(ρ) .* ε + loading * eta
        score = μ + covariance \ offset
        x = vcat(μ, ρ, vec(loading))
        gradient = vcat(ε, score .* exp.(ρ) .* ε, vec(score * eta'))
        @test prepare(kernels.structured_offset)(ρ, loading, ε, eta) ≈ offset
        @test prepare(kernels.structured_precision)(ρ, loading, μ) ≈ covariance \ μ
        @test prepare(kernels.structured_gradient)(ρ, loading, ε, μ, ε, eta) ≈ gradient
        @test prepare(kernels.structured_direction)(ρ, loading, ε) ≈ covariance * ε
        @test prepare(kernels.structured_variances)(ρ, loading) ≈ diag(covariance)
        @test prepare(kernels.structured_metric)(ρ, loading, ε) ≈ dot(ε, covariance \ ε)
        step = 4 .* ones(length(x))
        fraction = min(1, inv(sqrt(dot(step[1:2], covariance \ step[1:2]))), 0.5/4)
        size(loading, 2) > 0 && (fraction = min(fraction, 0.5 * minimum(exp.(ρ)) / 4))
        @test prepare(kernels.structured_trust)(ρ, loading, x, x + step) ≈ x + fraction * step
        # An independent dense preconditioner for the complete Adam move.
        # Its mean block is a square root of the covariance, in native order.
        scale = exp.(ρ)
        V = loading ./ scale
        lower = Matrix(cholesky(Symmetric(I + V' * V)).L)
        weight = prepare(kernels.factor_precision)(scale, V, lower, ε)
        @test weight ≈ covariance \ ε
        value, grad = prepare(kernels.streaming_global)(ε, weight, logdet(covariance))
        @test grad ≈ -(covariance \ ε)
        @test value ≈ -(dot(ε, covariance \ ε) + logdet(2π * covariance)) / 2
        unit = prepare(kernels.streaming_unit)(ε, weight, -logdet(covariance) / 2)
        @test unit[1] ≈ value
        @test unit[2] ≈ grad
        transform = Matrix(Diagonal(vcat(ones(4), 0.7 .* repeat(scale, length(eta)))))
        transform[1:2, 1:2] .= Diagonal(scale) * sqrt(Symmetric(I + V * V'))
        for count in (0, 3)
            m, v = count == 0 ? (zero(x), zero(x)) : (copy(x), fill(0.2, length(x)))
            g = transform' * (100 .* gradient)
            bound = count == 0 ? g : clamp.(g, -sqrt.(v ./ (1 - 0.999^count)), sqrt.(v ./ (1 - 0.999^count)))
            next_m = 0.9 .* m + 0.1 .* bound
            next_v = 0.999 .* v + 0.001 .* bound.^2
            t = count + 1
            step = 0.2 .* (next_m ./ (1 - 0.9^t)) ./ (sqrt.(next_v ./ (1 - 0.999^t)) .+ 1e-8)
            actual = prepare(kernels.structured_adam)(ρ, loading, x, 100 .* gradient, m, v,
                count, 0.9, 0.999, 0.2, 0.7, 1.0)
            @test actual[1] ≈ x + transform * step
            @test actual[2] ≈ next_m
            @test actual[3] ≈ next_v
            @test actual[4:5] == (t, bound != g)
        end
        append!(cases, [
            :factor_precision => (scale, V, lower, ε),
            :streaming_global => (ε, weight, logdet(covariance)),
            :structured_offset => (ρ, loading, ε, eta),
            :structured_precision => (ρ, loading, μ),
            :structured_gradient => (ρ, loading, ε, μ, ε, eta),
            :structured_trust => (ρ, loading, x, x),
            :structured_trust => (ρ, loading, x, x + step),
            :structured_direction => (ρ, loading, ε),
            :structured_variances => (ρ, loading),
            :structured_metric => (ρ, loading, ε),
            :structured_adam => (ρ, loading, x, gradient, zero(x), zero(x), 0, 0.9, 0.999, 0.2, 0.7, 10.0),
            :structured_adam => (ρ, loading, x, 100 .* gradient, x, fill(0.2, length(x)), 3, 0.9, 0.999, 0.2, 0.7, 1.0),
        ])
    end
    # An initially zero loading has a unique zero basis. With other loadings,
    # compare the invariant Adam move above because eigenvector signs may differ.
    push!(cases, :structured_trust => (Float64[], zeros(0, 0), Float64[], Float64[]),
        :structured_sqrt_basis => (zeros(2, 1),),
        :structured_sqrt_action => (exp.(ρ), B, [0.2], ε, true),
        :structured_sqrt_action => (exp.(ρ), B, [0.2], ε, false))
    @test Set(first.(cases)) == Set(keys(kernels))
    record(x) = x isa NamedTuple ? map(record, Tuple(x)) : x
    run_jax = brm_jax_require_python()
    mktempdir() do dir
        script = joinpath(dir, "check.py")
        open(script, "w") do io
            println(io, """
                import os, importlib, jax, numpy as np
                jax.config.update("jax_enable_x64", True)
                max_error = 0.0
                def check(name, args, expected):
                    global max_error
                    kernel = importlib.import_module(name)
                    actual = jax.tree.leaves(jax.jit(kernel.evaluate)(*args))
                    for value, ref in zip(actual, jax.tree.leaves(expected), strict=True):
                        np.testing.assert_equal(value.shape, np.shape(ref))
                        np.testing.assert_allclose(value, ref, atol=1e-12, rtol=1e-12)
                        if np.issubdtype(value.dtype, np.floating):
                            x, y = np.asarray(value), np.asarray(ref)
                            finite = np.isfinite(x) & np.isfinite(y)
                            max_error = max(max_error, np.max(np.abs(x[finite] - y[finite]), initial=0.0))
                        if os.environ.get("BRM_SVI_TEST_GPU") == "1":
                            assert value.device.platform == "gpu"
                """)
            @testset "$(case.first), case $i" for (i, case) in enumerate(cases)
                name, args = case
                signature = BRM._BRM_SVI_KERNEL_DEFINITIONS[name].args[1]
                native = getproperty(BRM, first(signature.args))
                expected = native(args...)
                actual = prepare(kernels[name])(args...)
                if name in (:global_entropy, :global_logdet, :unit_covariance, :dense_logsd, :factor_precision,
                        :newton_factor, :structured_precision, :structured_gradient, :structured_metric,
                        :structured_trust, :structured_adam)
                    # Native Julia and RK may use different matrix factorizations.
                    @test all(isapprox.(actual, expected; rtol=1e-12, atol=1e-12))
                else
                    @test actual == expected
                end
                if run_jax
                    ports = Tuple(signature.args[2:end])
                    source = jax_source(kernels[name]; have=ports, functions=(evaluate=:result,),
                        types=NamedTuple{ports}(typeof.(args)))
                    mod = "kernel_$i"
                    write(joinpath(dir, mod * ".py"), source)
                    # Records are tuples in an emitted module.
                    inputs = map(record, args)
                    println(io, "check(", repr(mod), ", ", _py(inputs), ", ", _py(expected), ")")
                    if name === :field_lkj
                        L, J = BRM._rk_svi_lkj_value_jacobian(args[1], length(args[2]))
                        @test L == expected
                        println(io, "factor = importlib.import_module(", repr(mod), ").evaluate")
                        println(io, "jac = jax.jit(jax.jacfwd(lambda x, c: factor(x, c).T.reshape(-1)))")
                        println(io, "np.testing.assert_allclose(jac(*", _py(args), "), ",
                            _py(J), ", rtol=1e-12, atol=1e-14)")
                    end
                end
            end
            println(io, "print('SVI JAX', jax.default_backend(), 'Float64 max absolute error', max_error)")
        end
        run_jax && @test success(pipeline(`$BRM_JAX_PYTHON $script`; stdout, stderr))
    end
end

include("svi_device_fields.jl")
