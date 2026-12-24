using Test, Random, LinearAlgebra
using BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, LogDensityProblems, StanBlocks
using DifferentiationInterface: AutoEnzyme
using SpecialFunctions: besselix

const BRM = BayesianRegressionModels

const space_periodic = @brm begin
    mu ~ 0 + hsgp(east, north, month; periodic=:month, period=12.0,
                  k=(2, 3, 2), domain=((-2.0, 2.0), (-2.0, 2.0)),
                  orthogonal_to=:intercept, at=cell_pos)
    y .~ Normal.(mu, 1.0)
end

@testset "separable spatial × periodic HSGP" begin
    cell_pos = [1, 2, 3, 1, 2, 3, 2]
    data = (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7],
        month=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], cell_pos,
        y=zeros(length(cell_pos)))
    space = BRM._brm_hsgp_basis_state(
        (data.east, data.north), (2, 3), :exp_quad, true, nothing;
        fits=((0.0, 2.0), (0.0, 2.0)), orthogonal=:intercept)
    periodic = BRM._brm_hsgp_basis_state(
        (data.month,), (2,), :periodic, true, 12.0)
    rk = RKBRMI(space_periodic(data))
    @test rk.model.layout.total == 27
    q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
    p = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in (zeros(rk.model.layout.total),
              0.1 .* randn(Xoshiro(7), rk.model.layout.total))
        @test length(q(u)) == length(cell_pos)
        lp, grad = LogDensityProblems.logdensity_and_gradient(p, u)
        @test isfinite(lp) && all(isfinite, grad)
        draw = ReactiveKernelsPPL.constrain(rk.model.layout, u).hsgp_east_north_month
        frequency = vec(sum(space.omega2; dims=2))
        space_scale = draw.sigma *
            (draw.rho_1 * sqrt(2pi))^(size(space.omega2, 2) / 2) .*
            exp.(-0.25 .* draw.rho_1^2 .* frequency)
        period_scale = sqrt.(2 .* besselix.(periodic.harmonics,
            inv(draw.rho_2^2)))
        scales = vec(space_scale .* transpose(period_scale))
        fields = space.PHI * reshape(scales .* draw.beta_raw,
            size(space.PHI, 2), size(periodic.PHI, 2))
        expected = vec(sum(fields[cell_pos, :] .* periodic.PHI; dims=2))
        @test q(u) ≈ expected rtol=1e-12 atol=1e-12
        block = only(BRM._rk_adaptive_hsgp_blocks(rk))
        @test length(block.effects) == length(scales)
        @test [BRM._adaptive_hsgp_log_scale(u, block, b)
               for b in eachindex(scales)] ≈ log.(scales) rtol=1e-12 atol=1e-10
        Kspace = space.PHI * Diagonal(space_scale .^ 2) * space.PHI'
        Kperiod = periodic.PHI * Diagonal(period_scale .^ 2) * periodic.PHI'
        expanded = hcat([space.PHI[cell_pos, b] .* periodic.PHI[:, j]
            for j in 1:size(periodic.PHI, 2) for b in 1:size(space.PHI, 2)]...)
        Kexpanded = (expanded .* transpose(scales)) *
            transpose(expanded .* transpose(scales))
        @test Kexpanded ≈ Kspace[cell_pos, cell_pos] .* Kperiod rtol=1e-12
    end
    sb = SBBRMI(space_periodic(data); mod=@__MODULE__)
    @test size(sb.data[:PHI_space_hsgp_east_north_month]) == (3, 6)
    @test size(sb.data[:PHI_period_hsgp_east_north_month]) == (7, 4)
    unc_names = vcat(
        ["hsgp_east_north_month_rho.1", "hsgp_east_north_month_rho.2",
         "hsgp_east_north_month_sigma"],
        ["hsgp_east_north_month_beta_raw.$b" for b in 1:24])
    block = only(BRM._adaptive_hsgp_centering_blocks(sb, unc_names))
    @test length(block.effects) == 24
    @test length(block.length_scales) == 2
    @test block.omega2 == repeat(space.omega2, 4, 1)
    @test block.harmonics == repeat(periodic.harmonics; inner=6)
    x = zeros(length(unc_names))
    rho_space = 1 + block.length_scale_lower[1]
    rho_period = 1 + block.length_scale_lower[2]
    expected_log_scales = [
        log((rho_space * sqrt(2pi))^(size(space.omega2, 2) / 2)) -
        0.25 * rho_space^2 * sum(space.omega2[b, :]) +
        0.5 * log(2 * besselix(periodic.harmonics[j], inv(rho_period^2)))
        for j in 1:size(periodic.PHI, 2) for b in 1:size(space.PHI, 2)]
    @test [BRM._adaptive_hsgp_log_scale(x, block, b) for b in 1:24] ≈
        expected_log_scales atol=1e-10
    @test StanBlocks.stanc_check(StanBlocks.stan_code(sb.model);
        warn_pedantic=false).ok
    replay_data = merge(data, (; month=data.month .+ 0.5,
        cell_pos=reverse(data.cell_pos)))
    replay = reprocess(sb, replay_data)
    @test replay.data[:PHI_space_hsgp_east_north_month] ==
        sb.data[:PHI_space_hsgp_east_north_month]
    @test replay.data[:PHI_period_hsgp_east_north_month] !=
        sb.data[:PHI_period_hsgp_east_north_month]
    @test replay.data[:cell_pos] == replay_data.cell_pos
end

const space_periodic_data = (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7],
    month=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], cell_pos=[1, 2, 3, 1, 2, 3, 2], y=zeros(7))

@testset "a space × periodic field keeps its fitted centring at new locations" begin
    data = space_periodic_data
    model = space_periodic(data)
    sb, rk = SBBRMI(model; mod=@__MODULE__), RKBRMI(model)
    u = 0.2 .* sin.(1:rk.model.layout.total)
    value(backend) = prepare_query(backend.model, rk_bound_plan(backend), (:mu,))(u)
    fitted = value(rk)
    PHI = sb.data[:PHI_space_hsgp_east_north_month]
    # Location 3 and 1 in another order, and one location alone: a basis centred
    # over the request itself would be another function, and zero for one location.
    for locations in ([3, 1], [2])
        rows = findall(in(locations), data.cell_pos)
        design = (; east=data.east[locations], north=data.north[locations],
            month=data.month[rows], y=zeros(length(rows)),
            cell_pos=[findfirst(==(p), locations) for p in data.cell_pos[rows]])
        @test value(reprocess(rk, design)) ≈ fitted[rows] atol=1e-12 rtol=1e-12
        @test reprocess(sb, design).data[:PHI_space_hsgp_east_north_month] ≈
            PHI[locations, :] atol=1e-12
        free = RKBRMI(space_periodic(design), brm_fitted_state(rk))
        @test value(free) ≈ fitted[rows] atol=1e-12 rtol=1e-12
    end
end

@testset "a space × periodic field refuses locations outside its domain" begin
    data = space_periodic_data
    outside = merge(data, (; east=[-0.8, 0.1, 2.5]))
    refused = "axis 1 contains values outside its fixed domain (-2.0, 2.0)"
    @test_throws refused SBBRMI(space_periodic(outside); mod=@__MODULE__)
    @test_throws refused RKBRMI(space_periodic(outside))
    @test_throws refused reprocess(SBBRMI(space_periodic(data); mod=@__MODULE__), outside)
    rk = RKBRMI(space_periodic(data))
    @test_throws refused reprocess(rk, outside)
    @test_throws refused RKBRMI(space_periodic(outside), brm_fitted_state(rk))
    # The edge belongs to the domain.
    @test reprocess(rk, merge(data, (; east=[-2.0, 0.1, 2.0]))) isa RKBRMI
end

@testset "separable spatial × periodic HSGP stays differentiable where besselix underflows" begin
    space_periodic_128 = @brm begin
        mu ~ 0 + hsgp(east, north, month; periodic=:month, period=12.0,
                      k=(2, 2, 128), domain=((-2.0, 2.0), (-2.0, 2.0)),
                      orthogonal_to=:intercept, at=cell_pos)
        y .~ Normal.(mu, 1.0)
    end
    cell_pos = [1, 2, 3, 1, 2, 3, 2]
    data = (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7],
        month=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], cell_pos,
        y=0.2 .* sin.(1:length(cell_pos)))
    space = BRM._brm_hsgp_basis_state(
        (data.east, data.north), (2, 2), :exp_quad, true, nothing;
        fits=((0.0, 2.0), (0.0, 2.0)), orthogonal=:intercept)
    periodic = BRM._brm_hsgp_basis_state(
        (data.month,), (128,), :periodic, true, 12.0)
    rk = RKBRMI(space_periodic_128(data))
    q = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
    p = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    names = string.(coordinate_names(rk.model.layout))
    rho2_idx = findfirst(n -> endswith(n, "rho_2"), names)
    @test rho2_idx !== nothing
    u_base = 0.1 .* randn(Xoshiro(13), rk.model.layout.total)
    u_floor = copy(u_base); u_floor[rho2_idx] = -50.0
    rho2_floor = ReactiveKernelsPPL.constrain(rk.model.layout, u_floor).hsgp_east_north_month.rho_2
    # Where besselix itself underflows to 0 (harmonic 71 at rho = 20),
    # sqrt(2 * besselix) underflows prematurely to 0 while exp((log 2 + rk_logbesselix)/2) stays positive.
    @test besselix(71, inv(20.0^2)) == 0.0
    @test exp(0.5 * (log(2.0) + rk_logbesselix(71, inv(20.0^2)))) > 0.0
    for target_rho in (1.0, 20.0, 58.0)
        u = copy(u_base)
        u[rho2_idx] = log(target_rho - rho2_floor)
        draw = ReactiveKernelsPPL.constrain(rk.model.layout, u).hsgp_east_north_month
        @test draw.rho_2 ≈ target_rho rtol=1e-10
        lp, grad = LogDensityProblems.logdensity_and_gradient(p, u)
        @test isfinite(lp) && all(isfinite, grad)
        h = 1e-6
        up, um = copy(u), copy(u); up[rho2_idx] += h; um[rho2_idx] -= h
        fd = (LogDensityProblems.logdensity(p, up) -
              LogDensityProblems.logdensity(p, um)) / (2h)
        @test grad[rho2_idx] ≈ fd rtol=1e-5 atol=1e-8
        frequency = vec(sum(space.omega2; dims=2))
        space_scale = draw.sigma *
            (draw.rho_1 * sqrt(2pi))^(size(space.omega2, 2) / 2) .*
            exp.(-0.25 .* draw.rho_1^2 .* frequency)
        period_scale = exp.(0.5 .* (log(2.0) .+ rk_logbesselix.(periodic.harmonics,
            inv(draw.rho_2^2))))
        scales = vec(space_scale .* transpose(period_scale))
        fields = space.PHI * reshape(scales .* draw.beta_raw,
            size(space.PHI, 2), size(periodic.PHI, 2))
        expected = vec(sum(fields[cell_pos, :] .* periodic.PHI; dims=2))
        @test q(u) ≈ expected rtol=1e-12 atol=1e-12
    end
end
