using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelsCpp

@testset "HSGP data and draw entries preserve repeated observations" begin
    curves = @brm begin
        shared ~ 0 + hsgp(x; k=k_shared, domain=(lo, hi))
        varying ~ 0 + hsgp(x; k=k_group, domain=(lo, hi), by=g)
        eta = shared .+ varying
        y .~ Normal.(eta, obs_sd)
    end
    # The fixed domains let us look up each (time, group) prediction in
    # one of two runs with distinct times and the same parameter layout.
    x = [-1.0, 0.5, -0.5, 1.0, 0.0, 0.25]
    g = [6, 1, 6, 1, 6, 1]
    settings = (; k_shared=5, k_group=7, lo=-2.0, hi=2.0, obs_sd=1.0)
    first_grid = (; settings..., x, g, y=zeros(length(x)))
    other_grid = (; first_grid..., g=reverse(g))
    rk = RKBRMI(curves(first_grid))
    prep = prepare(entry_kernel(rk; want=:data))
    predict = prepare(entry_kernel(rk; want=:eta))
    sampler = prepare(entry_kernel(rk; want=:sampler))
    u = collect(range(-0.3, 0.4; length=rk.model.layout.total))
    function query(backend, want)
        f = prepare_query(backend.model, rk_bound_plan(backend), want)
        Base.invokelatest(f, u)
    end
    first_eta = query(rk, (:eta,))
    other_eta = query(RKBRMI(curves(other_grid)), (:eta,))
    @test !isapprox(first_eta, other_eta)
    prior_and_jacobian = query(rk, :prior) + query(rk, :log_jacobian)

    # Reuse the entries for nonadjacent repetitions, including a time
    # appearing in both groups. Each observation has its own response.
    rows = [3, 1, 9, 2, 3, 7, 5, 8, 1, 3, 9, 5, 2]
    repeated = (; settings..., x=[x; x][rows], g=[g; reverse(g)][rows], y=sin.(eachindex(rows)))
    repeated_eta = [first_eta; other_eta][rows]
    @test query(RKBRMI(curves(repeated)), (:eta,)) ≈ repeated_eta rtol=1e-12 atol=1e-12
    compact = pkgversion(ReactiveKernels) >= v"0.2.407"
    for (data, expected) in ((first_grid, first_eta), (repeated, repeated_eta))
        derived = Base.invokelatest(prep, data)
        # RK 0.2.407 compacts both products, even when only some (x, g)
        # pairs occur. Check storage independently of generated field names.
        n = compact ? length(unique(data.x)) : length(data.x)
        widths = (data.k_shared, data.k_group)
        bases = [size(a) for a in values(derived) if a isa AbstractMatrix && size(a, 2) in widths]
        @test sort(bases) == [(n, k) for k in widths]
        if compact && data === repeated
            # One row index and one group index per observed pair.
            npairs = length(unique(zip(data.x, data.g)))
            @test count(a -> a isa Vector{Int} && length(a) == npairs, values(derived)) == 2
        end
        inputs = merge(data, derived)
        @test Base.invokelatest(predict, u, inputs) ≈ expected rtol=1e-12 atol=1e-12
        lp = prior_and_jacobian + sum(logpdf.(Normal.(expected, data.obs_sd), data.y))
        @test Base.invokelatest(sampler, u, inputs) ≈ lp rtol=1e-12 atol=1e-12
    end
end

@testset "Shifted, masked and projected HSGP bases keep one row per distinct input" begin
    # Each basis takes steps between its rows and the product with the weights.
    # RK 0.2.522 keeps equal rows together through them (snag anchored-hsgp-ba-a0d4dff0).
    joined = pkgversion(ReactiveKernels) >= v"0.2.522"
    data = (; x=[0.5, -1.0, 0.0, 0.5, 2.0, -1.0, 0.5, 0.0, 2.0, 0.5],
        g=[1, 2, 1, 2, 1, 1, 1, 2, 2, 1], used=[1.0, 1, 1, 0, 1, 1, 1, 0, 1, 0],
        y=sin.(1:10), k=5)
    # The columns that decide whether two rows of the basis are equal.
    cases = [
        ("anchor", (:x,), @brm begin
            eta ~ 0 + hsgp(x; k=k, anchor=0.0)
            y .~ Normal.(eta, 1.0)
        end),
        ("anchor, clamped, by group", (:x,), @brm begin
            eta ~ 0 + hsgp(x; k=k, anchor=0.0, extrapolate=:clamp, by=g)
            y .~ Normal.(eta, 1.0)
        end),
        ("mask and anchor", (:x, :used), @brm begin
            eta ~ 0 + hsgp(x; k=k, rows=used, anchor=0.0)
            y .~ Normal.(eta, 1.0)
        end),
        ("without the mean", (:x,), @brm begin
            eta ~ 0 + hsgp(x; k=k, orthogonal_to=:intercept)
            y .~ Normal.(eta, 1.0)
        end),
        ("without the line", (:x,), @brm begin
            eta ~ 0 + hsgp(x; k=k, orthogonal_to=:linear)
            y .~ Normal.(eta, 1.0)
        end),
    ]
    @testset "$name" for (name, columns, model) in cases
        rk = RKBRMI(model(data))
        derived = Base.invokelatest(prepare(entry_kernel(rk; want=:data)), data)
        n = joined ? length(unique(zip(getproperty.(Ref(data), columns)...))) : length(data.x)
        @test [size(a) for a in values(derived) if a isa AbstractMatrix && size(a, 2) == data.k] == [(n, data.k)]
        u = collect(range(-0.3, 0.4; length=rk.model.layout.total))
        inputs = merge(data, derived)
        for want in ((:eta,), :sampler)
            expected = Base.invokelatest(prepare_query(rk.model, rk_bound_plan(rk), want), u)
            entry = prepare(entry_kernel(rk; want=want isa Tuple ? only(want) : want))
            @test Base.invokelatest(entry, u, inputs) ≈ expected rtol=1e-12 atol=1e-12
        end
    end
end

@testset "Grouped HSGP projections count repeated training rows" begin
    centered = @brm begin
        mu ~ 0 + hsgp(x, z; k=(kx, kz), by=g, orthogonal_to=:intercept)
        y .~ Normal.(mu, obs_sd)
    end
    # Both groups see the same three points with different frequencies.
    point = [1, 2, 1, 3, 2, 3, 1, 3]
    x = [-0.5, -0.5, 0.2][point]
    z = [0.0, 0.5, 0.0][point]
    g = repeat([1, 2]; inner=4)
    design(i) = (; x=x[i], z=z[i], g=g[i], y=zeros(length(i)), kx=3, kz=2, obs_sd=1.0)
    fit = RKBRMI(centered(design(eachindex(x))))
    u = collect(range(-0.3, 0.4; length=fit.model.layout.total))
    mu(rk) = Base.invokelatest(prepare_query(rk.model, rk_bound_plan(rk), (:mu,)), u)
    fitted = mu(fit)
    for level in unique(g)
        values = fitted[g .== level]
        @test maximum(abs, values) > 1e-8
        @test sum(values) ≈ 0.0 atol=1e-12
    end
    # Changing the frequencies at prediction time keeps the fitted means.
    rows = [3, 7, 2, 7]
    replay = RKBRMI(centered(design(rows)), brm_fitted_state(fit))
    @test mu(replay) ≈ fitted[rows] rtol=1e-12 atol=1e-12
end
