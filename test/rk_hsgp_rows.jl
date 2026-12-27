using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelsCpp

@testset "HSGP data and draw entries preserve repeated observations" begin
    curves = @brm begin
        shared ~ 0 + hsgp(x; k=5, domain=(-2.0, 2.0))
        varying ~ 0 + hsgp(x; k=7, domain=(-2.0, 2.0), by=g)
        eta = shared .+ varying
        y .~ Normal.(eta, 1.0)
    end
    # The fixed domains let us look up each (time, group) prediction in
    # one of two runs with distinct times and the same parameter layout.
    x = [-1.0, 0.5, -0.5, 1.0, 0.0, 0.25]
    g = [6, 1, 6, 1, 6, 1]
    first_grid = (; x, g, y=zeros(length(x)))
    other_grid = (; x, g=reverse(g), y=zeros(length(x)))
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
    repeated = (; x=[x; x][rows], g=[g; reverse(g)][rows], y=sin.(eachindex(rows)))
    for (data, expected) in ((first_grid, first_eta), (repeated, [first_eta; other_eta][rows]))
        derived = Base.invokelatest(prep, data)
        inputs = merge(data, derived)
        @test Base.invokelatest(predict, u, inputs) ≈ expected rtol=1e-12 atol=1e-12
        lp = prior_and_jacobian + sum(logpdf.(Normal.(expected, 1.0), data.y))
        @test Base.invokelatest(sampler, u, inputs) ≈ lp rtol=1e-12 atol=1e-12
    end
end

@testset "Grouped HSGP projections count repeated training rows" begin
    centered = @brm begin
        mu ~ 0 + hsgp(x, z; k=(3, 2), by=g, orthogonal_to=:intercept)
        y .~ Normal.(mu, 1.0)
    end
    # Both groups see the same three points with different frequencies.
    point = [1, 2, 1, 3, 2, 3, 1, 3]
    x = [-0.5, -0.5, 0.2][point]
    z = [0.0, 0.5, 0.0][point]
    g = repeat([1, 2]; inner=4)
    design(i) = (; x=x[i], z=z[i], g=g[i], y=zeros(length(i)))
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
