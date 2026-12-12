# A `@plate` cell reads a model-valued vector at an index computed from its
# loop variable and data — an offset (`mu[k + 1]`), a clamp (`mu[min(k + 1, n)]`),
# a range (`mu[k:(k + 3)]`), a broadcast over data offsets (`mu[min.(k .+ lags, n)]`),
# and inside `@scan` an index combining the cell index with the step variable
# (`h[min(t + d - 2, n)]`) — on RKBRMI (ReactiveKernelsPPL >= 0.1.398; snag
# rkbrmi-cell-read-c9d5fd4b). Also covers nested (`Vector{Vector}`) in-cell
# observations whose arguments read the loop index directly and model-scope
# matrix products over outputs of plates that read the loop index.
# Run: julia --project=test test/rk_plate_computed_reads.jl [testset substring ...]
using Test, BayesianRegressionModels, Distributions, Enzyme, LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
include(joinpath(@__DIR__, "testset_filter.jl"))

const AD = AutoEnzyme(; mode=Enzyme.Reverse)

const BASE_DATA = (;
    n = 12,
    pmf = [0.4, 0.3, 0.2, 0.1],
    lags = collect(0:3),
    yk = [2, 3, 1, 4, 2],
    k5 = collect(1:5),
    win = [collect(k:(k + 3)) for k in 1:5],
    win12 = [[min(t + j - 2, 12) for j in 2:4] for t in 1:12],
    L = 4,
    step_idx = collect(1:12),
    rho = 0.05,
    y = [1, 0, 2, 3, 1, 4, 2, 5, 3, 6, 4, 7],
    ynested = [[2, 3, 1, 4], [3, 1, 4, 2], [1, 4, 2, 5], [4, 2, 5, 3], [2, 5, 3, 6]],
    X48 = [((r + c) % 5 == 0 ? 0.25 : 0.0) for r in 1:12, c in 1:48],
    X5 = [((r + c) % 3 == 0 ? 0.5 : 0.1) for r in 1:4, c in 1:5],
    y4 = [3, 1, 4, 2],
)

_logistic(x) = inv(1 + exp(-x))

function _check_against_oracle(brmi, oracle; points=nothing)
    rk = RKBRMI(brmi)
    problem = Base.invokelatest(rk_logdensity_problem, rk; ad_backend=AD)
    names = String.(coordinate_names(rk.model.layout))
    pts = something(points, (
        [0.3 * sin(1.7 * i + 1) for i in eachindex(names)],
        [0.3 * sin(1.7 * i + 2) for i in eachindex(names)],
    ))
    h = cbrt(eps(Float64))
    for u in pts
        val, grad = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, problem, u)
        @test all(isfinite, grad)
        ref = oracle(Dict(zip(names, u)))
        @test val ≈ ref rtol=1e-12
        fd = map(eachindex(u)) do j
            up, dn = copy(u), copy(u)
            up[j] += h
            dn[j] -= h
            (oracle(Dict(zip(names, up))) - oracle(Dict(zip(names, dn)))) / (2h)
        end
        @test grad ≈ fd rtol=1e-6 atol=1e-8
    end
    rk, problem
end

function _scan_table(v, data)
    h = [_logistic(v["a.$i"]) * 0.5 for i in 1:data.n]
    P = zeros(data.L, data.n)
    for t in 1:data.n
        u = 1.0
        s = 1.0
        P[1, t] = 1.0
        for d in 2:data.L
            u *= 1 - h[min(t + d - 2, data.n)]
            s *= 1 - data.rho * u
            P[d, t] = s
        end
    end
    P
end

@stestset "offset and clamped cell reads" begin
    saved = deepcopy(BASE_DATA)
    m_shift = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            yk[k] ~ Poisson(mu[k + 1])
        end
    end
    m_clamp = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            yk[k] ~ Poisson(mu[min(k + 1, n)])
        end
    end
    mu_of(v, n) = exp.([v["a.$i"] for i in 1:n])
    prior_of(v, n) = sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:n)
    _check_against_oracle(m_shift(BASE_DATA), v -> begin
        m = mu_of(v, BASE_DATA.n)
        prior_of(v, BASE_DATA.n) + sum(logpdf(Poisson(m[k + 1]), BASE_DATA.yk[k]) for k in eachindex(BASE_DATA.yk))
    end)
    rk_clamp, _ = _check_against_oracle(m_clamp(BASE_DATA), v -> begin
        m = mu_of(v, BASE_DATA.n)
        prior_of(v, BASE_DATA.n) + sum(logpdf(Poisson(m[min(k + 1, BASE_DATA.n)]), BASE_DATA.yk[k]) for k in eachindex(BASE_DATA.yk))
    end)
    # Clamping exercises the upper boundary when yk has length n.
    full = merge(BASE_DATA, (; yk = BASE_DATA.y))
    rebound = reprocess(rk_clamp, full)
    prob = Base.invokelatest(rk_logdensity_problem, rebound; ad_backend=AD)
    u = [0.2 * sin(i) for i in 1:full.n]
    names = String.(coordinate_names(rebound.model.layout))
    val, grad = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, prob, u)
    m = mu_of(Dict(zip(names, u)), full.n)
    ref = prior_of(Dict(zip(names, u)), full.n) +
        sum(logpdf(Poisson(m[min(k + 1, full.n)]), full.yk[k]) for k in eachindex(full.yk))
    @test val ≈ ref rtol=1e-12
    @test all(isfinite, grad)
    @test isequal(BASE_DATA, saved)
end

@stestset "range and broadcast window cell reads match precomputed index column" begin
    m_win = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            yk[k] ~ Poisson(sum(pmf .* mu[win[k]]))
        end
    end
    m_range = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            yk[k] ~ Poisson(sum(pmf .* mu[k:(k + 3)]))
        end
    end
    m_bcast = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(yk)
            yk[k] ~ Poisson(sum(pmf .* mu[min.(k .+ lags, n)]))
        end
    end
    oracle(v) = begin
        m = exp.([v["a.$i"] for i in 1:BASE_DATA.n])
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(logpdf(Poisson(sum(BASE_DATA.pmf .* m[k:(k + 3)])), BASE_DATA.yk[k]) for k in eachindex(BASE_DATA.yk))
    end
    _, p_win = _check_against_oracle(m_win(BASE_DATA), oracle)
    _, p_rng = _check_against_oracle(m_range(BASE_DATA), oracle)
    _, p_bcast = _check_against_oracle(m_bcast(BASE_DATA), oracle)
    u = [0.3 * sin(1.7 * i) for i in 1:BASE_DATA.n]
    lw, gw = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_win, u)
    lr, gr = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_rng, u)
    lb, gb = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_bcast, u)
    @test lr ≈ lw rtol=1e-14
    @test gr ≈ gw rtol=1e-13
    @test lb ≈ lw rtol=1e-14
    @test gb ≈ gw rtol=1e-13
end

@stestset "cell @scan reading a model vector at cell + step index" begin
    m_plate = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        b[1:n] .~ Normal.(0.0, 1.0)
        h = 0.5 .* logistic.(a)
        scale = exp.(b)
        @plate for t in eachindex(step_idx)
            @scan begin
                u_state[1] = 1.0
                w_state[1] = 1.0
                for d in 2:L
                    u_state[d] = u_state[d - 1] * (1 - h[min(t + d - 2, n)])
                    w_state[d] = w_state[d - 1] * (1 - rho * u_state[d])
                end
            end
            traj[t] = w_state
        end
        @plate for t in eachindex(y)
            y[t] ~ Poisson(scale[t] * sum(pmf .* traj[t]))
        end
    end
    m_hcat = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        b[1:n] .~ Normal.(0.0, 1.0)
        h = 0.5 .* logistic.(a)
        scale = exp.(b)
        @plate for t in eachindex(step_idx)
            @scan begin
                u_state[1] = 1.0
                w_state[1] = 1.0
                for d in 2:L
                    u_state[d] = u_state[d - 1] * (1 - h[min(t + d - 2, n)])
                    w_state[d] = w_state[d - 1] * (1 - rho * u_state[d])
                end
            end
            traj[t] = w_state
        end
        table = reduce(hcat, traj)
        y .~ Poisson.(scale .* vec(sum(pmf .* table; dims = 1)))
    end
    m_pre = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        b[1:n] .~ Normal.(0.0, 1.0)
        h = 0.5 .* logistic.(a)
        scale = exp.(b)
        @plate for t in eachindex(step_idx)
            hz = h[win12[t]]
            @scan begin
                u_state[1] = 1.0
                w_state[1] = 1.0
                for d in 2:L
                    u_state[d] = u_state[d - 1] * (1 - hz[d - 1])
                    w_state[d] = w_state[d - 1] * (1 - rho * u_state[d])
                end
            end
            traj[t] = w_state
        end
        @plate for t in eachindex(y)
            y[t] ~ Poisson(scale[t] * sum(pmf .* traj[t]))
        end
    end
    oracle(v) = begin
        P = _scan_table(v, BASE_DATA)
        scale = exp.([v["b.$i"] for i in 1:BASE_DATA.n])
        lp = sum(logpdf(Normal(0, 1), v["a.$i"]) + logpdf(Normal(0, 1), v["b.$i"]) for i in 1:BASE_DATA.n)
        lp + sum(logpdf(Poisson(scale[t] * sum(BASE_DATA.pmf .* P[:, t])), BASE_DATA.y[t]) for t in 1:BASE_DATA.n)
    end
    _, p_plate = _check_against_oracle(m_plate(BASE_DATA), oracle)
    _, p_hcat = _check_against_oracle(m_hcat(BASE_DATA), oracle)
    _, p_pre = _check_against_oracle(m_pre(BASE_DATA), oracle)
    u = [0.3 * sin(1.7 * i) for i in 1:(2 * BASE_DATA.n)]
    lp1, gp1 = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_plate, u)
    lp2, gp2 = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_hcat, u)
    lp0, gp0 = Base.invokelatest(LogDensityProblems.logdensity_and_gradient, p_pre, u)
    @test lp1 ≈ lp0 rtol=1e-14
    @test gp1 ≈ gp0 rtol=1e-13
    @test lp2 ≈ lp0 rtol=1e-14
    @test gp2 ≈ gp0 rtol=1e-13
end

@stestset "nested vector in-cell observations reading loop index directly" begin
    m_nested_range = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(ynested)
            ynested[k] .~ Poisson.(mu[k:(k + 3)])
        end
    end
    m_nested_bcast = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(ynested)
            ynested[k] .~ Poisson.(mu[min.(k .+ lags, n)])
        end
    end
    m_nested_scalar = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(ynested)
            ynested[k] .~ Poisson.(mu[k + 1])
        end
    end
    _check_against_oracle(m_nested_range(BASE_DATA), v -> begin
        m = exp.([v["a.$i"] for i in 1:BASE_DATA.n])
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(sum(logpdf.(Poisson.(m[k:(k + 3)]), BASE_DATA.ynested[k])) for k in eachindex(BASE_DATA.ynested))
    end)
    _check_against_oracle(m_nested_bcast(BASE_DATA), v -> begin
        m = exp.([v["a.$i"] for i in 1:BASE_DATA.n])
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(sum(logpdf.(Poisson.(m[min.(k .+ BASE_DATA.lags, BASE_DATA.n)]), BASE_DATA.ynested[k])) for k in eachindex(BASE_DATA.ynested))
    end)
    _check_against_oracle(m_nested_scalar(BASE_DATA), v -> begin
        m = exp.([v["a.$i"] for i in 1:BASE_DATA.n])
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(sum(logpdf.(Poisson.(m[k + 1]), BASE_DATA.ynested[k])) for k in eachindex(BASE_DATA.ynested))
    end)
end

@stestset "data-matrix contraction with outputs of plates reading the loop index" begin
    m_mat_scan = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        h = 0.5 .* logistic.(a)
        @plate for t in eachindex(step_idx)
            @scan begin
                u_state[1] = 1.0
                w_state[1] = 1.0
                for d in 2:L
                    u_state[d] = u_state[d - 1] * (1 - h[min(t + d - 2, n)])
                    w_state[d] = w_state[d - 1] * (1 - rho * u_state[d])
                end
            end
            traj[t] = w_state
        end
        y .~ Poisson.(X48 * reduce(vcat, traj) .+ 0.1)
    end
    m_mat_scalar = @brm begin
        a[1:n] .~ Normal.(0.0, 1.0)
        mu = exp.(a)
        @plate for k in eachindex(k5)
            out[k] = sum(pmf .* mu[k:(k + 3)])
        end
        y4 .~ Poisson.(X5 * out)
    end
    brmi_scan = @test_logs m_mat_scan(BASE_DATA)
    _check_against_oracle(brmi_scan, v -> begin
        P = _scan_table(v, BASE_DATA)
        rate = BASE_DATA.X48 * vec(P) .+ 0.1
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(logpdf.(Poisson.(rate), BASE_DATA.y))
    end)
    brmi_scalar = @test_logs m_mat_scalar(BASE_DATA)
    _check_against_oracle(brmi_scalar, v -> begin
        m = exp.([v["a.$i"] for i in 1:BASE_DATA.n])
        out = [sum(BASE_DATA.pmf .* m[k:(k + 3)]) for k in eachindex(BASE_DATA.k5)]
        sum(logpdf(Normal(0, 1), v["a.$i"]) for i in 1:BASE_DATA.n) +
            sum(logpdf.(Poisson.(BASE_DATA.X5 * out), BASE_DATA.y4))
    end)
end
