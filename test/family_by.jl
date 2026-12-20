# `family_by(code, D1, …, DK)`: a law chosen by integer data, read by the
# program, so one compiled program serves every assignment of codes (snag
# prior-family-cho-6d86788a, user pick 0isrc0g). Each model is checked at two
# code assignments: RKBRMI against Distributions.jl densities (with its printed
# source replayed), SBBRMI against RKBRMI through `brm_coordinate_transport`,
# and each backend's program for both assignments is the same program.
# julia --project=test test/family_by.jl [testset substring ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random, Statistics

family_by_rk_probes(n) = (fill(0.13, n), [0.07 * i - 0.31 for i in 1:n])

rk_family_by_source(backend) = sprint(Base.show_unquoted, BRM._rk_emit_ast(backend.plan).main)

# RKBRMI's density and gradient against `oracle` of the constrained values,
# with the layout's log Jacobian; returns the backend and its printed source.
function check_family_by_rk(brmi, oracle)
    backend, problem = consumer_problem(brmi)
    layout = backend.model.layout
    f(u) = oracle(constrain(layout, u)) + logjac(layout, u)
    for u in family_by_rk_probes(layout.total)
        check_consumer_point(problem, u, f)
    end
    backend, rk_family_by_source(backend)
end

# SBBRMI's density and gradient against RKBRMI's at three points; returns the
# Stan program.
function check_family_by_stan(backend, brmi, label)
    stan = consumer_stan(brmi, "family_by_" * label)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    transport = brm_coordinate_transport(backend, sb, BridgeStan.param_unc_names(stan.model))
    problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    n = backend.model.layout.total
    for u in (zeros(n), [0.15 * sin(i) for i in 1:n], [-0.1 * cos(i) for i in 1:n])
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_u = brm_rk_point_to_stan(transport, u)
        stan_gradient = similar(stan_u)
        stan_value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, stan_gradient;
            propto=false, jacobian=true)
        @test value ≈ stan_value + transport.logdensity_offset atol=2e-10 rtol=2e-10
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient) atol=2e-8 rtol=2e-8
    end
    StanBlocks.stan_code(sb)
end

# Both backends at two code assignments of one model.
function check_family_by(model, assignments, oracle; label)
    rk_sources, stan_sources = String[], String[]
    for (i, data) in enumerate(assignments)
        brmi = model(data)
        backend, source = check_family_by_rk(brmi, oracle(data))
        push!(rk_sources, source)
        push!(stan_sources, check_family_by_stan(backend, brmi, "$(label)_$i"))
    end
    @test allequal(rk_sources)
    @test allequal(stan_sources)
end

refusal(f) = try
    f(); nothing
catch err
    sprint(showerror, err)
end

@stestset "family_by in plain Julia" begin
    d = family_by(2, Normal(0, 1), Gamma(2.0, 1.0))
    @test d isa FamilyBy
    @test logpdf(d, 1.3) == logpdf(Gamma(2.0, 1.0), 1.3)
    @test logcdf(d, 1.3) == logcdf(Gamma(2.0, 1.0), 1.3)
    @test (minimum(d), maximum(d), mean(d)) == (0.0, Inf, 2.0)
    @test !insupport(d, -1.0)
    @test all(>(0), rand(MersenneTwister(1), d, 20))
    @test logpdf(family_by(1, Normal(0, 1), Gamma(2.0, 1.0)), -1.0) == logpdf(Normal(0, 1), -1.0)
    @test_throws ArgumentError family_by(3, Normal(), Gamma())
    @test_throws ArgumentError family_by(1, Normal(), Poisson())
    @test_throws ArgumentError family_by(1.0, Normal(), Gamma())
end

@stestset "declared vector priors, per element" begin
    model = @brm begin
        p[1:n] .~ family_by.(code, LogNormal.(mu, sd), Gamma.(mu, sd), Normal.(mu, sd))
        z .~ Normal.(p, 1.0)
    end
    base = (; n=4, mu=[0.5, 0.2, 2.0, 1.5], sd=[1.0, 0.7, 1.3, 0.9], z=[0.4, 1.0, -0.5, 2.0])
    laws = (LogNormal, Gamma, Normal)
    oracle(d) = nt -> sum(logpdf(laws[c](m, s), x) for (c, m, s, x) in zip(d.code, d.mu, d.sd, nt.p)) +
        sum(logpdf.(Normal.(nt.p, 1.0), d.z))
    check_family_by(model, (merge(base, (; code=[1, 2, 3, 1])), merge(base, (; code=[3, 3, 2, 2]))),
        oracle; label="vector")
    # One integer for every element.
    check_family_by(model, (merge(base, (; code=1)), merge(base, (; code=3))), d ->
        oracle(merge(d, (; code=fill(d.code, d.n)))); label="vector_one")
end

@stestset "bounded declared vectors" begin
    model = @brm begin
        p[1:n] .~ restricted.(family_by.(code, LogNormal.(0.3, 0.8), Normal.(1.0, 2.0)), lo, Inf)
        r[1:n] .~ truncated.(family_by.(code, Normal.(0.0, 1.0), Gamma.(2.0, 1.0)), 0.1, 5.0)
        # One law bounded by its own data vector, normalized there.
        w[1:n] .~ family_by.(code, truncated.(Normal.(0.0, 1.0), lo, 5.0), Gamma.(2.0, 1.0))
        # Or restricted by it: the law's density on its own bounds.
        v[1:n] .~ family_by.(code, restricted.(Normal.(1.0, 2.0), lo, Inf), Gamma.(2.0, 1.0))
        z .~ Normal.(p .+ r .+ w .+ v, 1.0)
    end
    base = (; n=3, lo=[0.5, -1.0, 0.2], z=[1.2, 0.4, 2.0])
    oracle(d) = nt -> sum(logpdf((c == 1 ? LogNormal(0.3, 0.8) : Normal(1.0, 2.0)), x)
                          for (c, x) in zip(d.code, nt.p)) +
        sum(logpdf(truncated((c == 1 ? Normal(0.0, 1.0) : Gamma(2.0, 1.0)), 0.1, 5.0), x)
            for (c, x) in zip(d.code, nt.r)) +
        sum(logpdf(c == 1 ? truncated(Normal(0.0, 1.0), lo, 5.0) : Gamma(2.0, 1.0), x)
            for (c, lo, x) in zip(d.code, d.lo, nt.w)) +
        sum(logpdf(c == 1 ? Normal(1.0, 2.0) : Gamma(2.0, 1.0), x) for (c, x) in zip(d.code, nt.v)) +
        sum(logpdf.(Normal.(nt.p .+ nt.r .+ nt.w .+ nt.v, 1.0), d.z))
    check_family_by(model, (merge(base, (; code=[1, 2, 2])), merge(base, (; code=[2, 1, 1]))),
        oracle; label="bounded")
    # Each coordinate lies in its law's support met with its own bound.
    brmi = model(merge(base, (; code=[1, 2, 2])))
    backend = RKBRMI(brmi)
    values = constrain(backend.model.layout, fill(-30.0, backend.model.layout.total))
    @test values.p[1] > 0.5 && values.p[2] > -1.0 && values.p[3] > 0.2
    @test all(>(0.1), values.r)
    @test values.w[1] > 0.5 && values.w[2] > 0 && values.w[3] > 0
    @test values.v[1] > 0.5 && values.v[2] > 0 && values.v[3] > 0
end

@stestset "scalar priors" begin
    model = @brm begin
        q ~ family_by(k, LogNormal(0.2, 0.5), Gamma(2.0, 1.0))
        s ~ truncated(family_by(k, Normal(0.0, 1.0), Gamma(2.0, 1.0)), 0.1, 5.0)
        u ~ family_by(k, Normal(0.0, 1.0), Laplace(0.3, 0.8))
        # A law restricted to its bounds: its density there, not renormalized.
        v ~ family_by(k, restricted(Normal(0.5, 1.0), 0.0, Inf), Gamma(2.0, 1.0))
        z .~ Normal.(q + s + u + v, 1.0)
    end
    pick(d, a, b) = d.k == 1 ? a : b
    oracle(d) = nt -> logpdf(pick(d, LogNormal(0.2, 0.5), Gamma(2.0, 1.0)), nt.q) +
        logpdf(truncated(pick(d, Normal(0.0, 1.0), Gamma(2.0, 1.0)), 0.1, 5.0), nt.s) +
        logpdf(pick(d, Normal(0.0, 1.0), Laplace(0.3, 0.8)), nt.u) +
        logpdf(pick(d, Normal(0.5, 1.0), Gamma(2.0, 1.0)), nt.v) +
        sum(logpdf.(Normal(nt.q + nt.s + nt.u + nt.v, 1.0), d.z))
    base = (; z=[0.4, 1.0, -0.5, 2.0])
    check_family_by(model, (merge(base, (; k=1)), merge(base, (; k=2))), oracle; label="scalar")
end

@stestset "scalar priors with a code-selected lower bound" begin
    # One program covers both q > 0 and unbounded q.
    chosen = @brm begin
        q ~ family_by(k, LogNormal(0.2, 0.5), Normal(0.1, 1.0))
        z .~ Normal.(q, 1.0)
    end
    base = (; z=[0.4, 1.0, -0.5, 2.0])
    laws = (LogNormal(0.2, 0.5), Normal(0.1, 1.0))
    oracle(d) = nt -> logpdf(laws[d.k], nt.q) + sum(logpdf.(Normal(nt.q, 1.0), d.z))
    check_family_by(chosen, (merge(base, (; k=1)), merge(base, (; k=2))), oracle;
        label="chosen_bound")
end

@stestset "responses" begin
    mixed = @brm begin
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        y .~ family_by.(ycode, Normal.(mu .+ x, sigma), LocationScale.(mu .+ x, sigma, TDist(4.0)))
    end
    md = (; y=[0.3, -0.2, 1.1, 0.8, 0.1], x=[0.1, 0.2, 0.3, 0.5, -0.2])
    mixed_oracle(d) = nt -> logpdf(Normal(0, 1), nt.mu) + logpdf(Exponential(1), nt.sigma) +
        sum(logpdf(c == 1 ? Normal(nt.mu + x, nt.sigma) :
                LocationScale(nt.mu + x, nt.sigma, TDist(4.0)), y)
            for (y, x, c) in zip(d.y, d.x, d.ycode))
    check_family_by(mixed, (merge(md, (; ycode=[1, 2, 2, 1, 1])), merge(md, (; ycode=[2, 2, 1, 2, 1]))),
        mixed_oracle; label="mixed")

    counts = @brm begin
        lambda ~ LogNormal(1.0, 0.5)
        phi ~ Exponential(0.2)
        y .~ weighted.(family_by(model_type, Poisson(lambda), NegativeBinomial2(lambda, phi)),
                     weights(w))
    end
    cd = (; y=[2, 5, 3, 0, 7], w=[1.0, 0.5, 1.0, 1.0, 0.25])
    nb2(m, p) = NegativeBinomial(p, p / (p + m))
    counts_oracle(d) = nt -> logpdf(LogNormal(1.0, 0.5), nt.lambda) +
        logpdf(Exponential(0.2), nt.phi) +
        sum(w * logpdf(d.model_type == 1 ? Poisson(nt.lambda) : nb2(nt.lambda, nt.phi), y)
            for (y, w) in zip(d.y, d.w))
    check_family_by(counts, (merge(cd, (; model_type=1)), merge(cd, (; model_type=2))),
        counts_oracle; label="counts")

    bounded = @brm begin
        mu ~ LogNormal(0, 0.5)
        y .~ truncated.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), 0.0, 5.0)
    end
    td = (; y=[0.3, 1.2, 4.1, 0.8])
    bounded_oracle(d) = nt -> logpdf(LogNormal(0, 0.5), nt.mu) +
        sum(logpdf(truncated((c == 1 ? Normal(nt.mu, 1.0) : Gamma(2.0, nt.mu)), 0.0, 5.0), y)
            for (y, c) in zip(d.y, d.ycode))
    check_family_by(bounded, (merge(td, (; ycode=[1, 2, 2, 1])), merge(td, (; ycode=[2, 1, 1, 2]))),
        bounded_oracle; label="truncated")

    # The mass of each kind of window, for either selected law: inside the
    # Gamma's support, and open above from its support's minimum or from inside.
    windows = (
        (0.1, 5.0, @brm begin
            mu ~ LogNormal(0, 0.5)
            y .~ truncated.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), 0.1, 5.0)
        end),
        (0.0, nothing, @brm begin
            mu ~ LogNormal(0, 0.5)
            y .~ truncated.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), 0.0, nothing)
        end),
        (0.1, nothing, @brm begin
            mu ~ LogNormal(0, 0.5)
            y .~ truncated.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), 0.1, nothing)
        end),
    )
    for (lower, upper, model) in windows
        oracle(d) = nt -> logpdf(LogNormal(0, 0.5), nt.mu) +
            sum(logpdf(truncated((c == 1 ? Normal(nt.mu, 1.0) : Gamma(2.0, nt.mu)), lower, upper), y)
                for (y, c) in zip(d.y, d.ycode))
        for ycode in ([1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 2, 1])
            data = merge(td, (; ycode))
            check_family_by_rk(model(data), oracle(data))
        end
    end

    # An upper bound read from data: `Inf` on some rows. One `Inf` for all rows
    # has the right density and, with Enzyme Reverse, a NaN gradient; strong
    # zero gives the right one.
    open_rows = @brm begin
        mu ~ LogNormal(0, 0.5)
        y .~ truncated.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), 0.1, hi)
    end
    open_oracle(d) = nt -> logpdf(LogNormal(0, 0.5), nt.mu) +
        sum(logpdf(truncated((c == 1 ? Normal(nt.mu, 1.0) : Gamma(2.0, nt.mu)), 0.1, hi), y)
            for (y, hi, c) in zip(d.y, d.hi isa Real ? fill(d.hi, length(d.y)) : d.hi, d.ycode))
    for ycode in ([2, 2, 2, 2], [1, 2, 2, 1])
        rows = merge(td, (; hi=[5.0, Inf, 6.0, Inf], ycode))
        check_family_by_rk(open_rows(rows), open_oracle(rows))
        shared = merge(td, (; hi=Inf, ycode))
        backend = RKBRMI(open_rows(shared))
        gradient(mode) = LogDensityProblems.logdensity_and_gradient(
            rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode)), [0.13])
        value, strong = gradient(Enzyme.set_strong_zero(Enzyme.Reverse))
        f(x) = open_oracle(shared)((; mu=exp(x))) + x
        @test value ≈ f(0.13)
        @test only(strong) ≈ (f(0.13 + 1e-6) - f(0.13 - 1e-6)) / 2e-6 rtol=1e-6
        @test_broken all(isfinite, last(gradient(Enzyme.Reverse)))
    end

    # Censored responses, with entries at a bound: at both, then at the upper
    # one with the lower at the Gamma's support minimum.
    clamped = @brm begin
        mu ~ LogNormal(0, 0.5)
        y .~ censored.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), lo, hi)
    end
    clamped_oracle(d) = nt -> logpdf(LogNormal(0, 0.5), nt.mu) +
        sum(logpdf(censored((c == 1 ? Normal(nt.mu, 1.0) : Gamma(2.0, nt.mu)), d.lo, d.hi), y)
            for (y, c) in zip(d.y, d.ycode))
    # Interval-censored ones: from the support's minimum, and open above.
    binned = @brm begin
        mu ~ LogNormal(0, 0.5)
        y .~ interval_censored.(family_by.(ycode, Normal(mu, 1.0), Gamma(2.0, mu)), hi)
    end
    binned_oracle(d) = nt -> logpdf(LogNormal(0, 0.5), nt.mu) +
        sum(Distributions.logdiffcdf((c == 1 ? Normal(nt.mu, 1.0) : Gamma(2.0, nt.mu)), hi, y)
            for (y, hi, c) in zip(d.y, d.hi, d.ycode))
    for ycode in ([1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 2, 1], [2, 1, 1, 2])
        for bounds in ((; lo=0.3, hi=4.1), (; lo=0.0, hi=4.1))
            data = merge(td, bounds, (; ycode))
            check_family_by_rk(clamped(data), clamped_oracle(data))
        end
        data = (; y=[0.0, 1.2, 4.1, 0.8], hi=[0.5, 2.0, Inf, 0.9], ycode)
        check_family_by_rk(binned(data), binned_oracle(data))
    end
end

@stestset "plate cells" begin
    cell = @brm begin
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        nu ~ Gamma(2, 5)
        @plate for i in eachindex(y)
            m = mu .+ x[i]
            y[i] ~ family_by(code[i], Normal(m, sigma), LocationScale(m, sigma, TDist(nu)))
        end
    end
    cd = (; y=[[0.3, -0.2, 1.1], [0.8], [0.1, 0.4]], x=[[0.1, 0.2, 0.3], [0.5], [-0.2, 0.0]])
    cell_oracle(d) = nt -> logpdf(Normal(0, 1), nt.mu) + logpdf(Exponential(1), nt.sigma) +
        logpdf(Gamma(2, 5), nt.nu) +
        sum(logpdf(c == 1 ? Normal(nt.mu + x, nt.sigma) :
                LocationScale(nt.mu + x, nt.sigma, TDist(nt.nu)), y)
            for (ys, xs, cs) in zip(d.y, d.x, d.code) for (y, x, c) in zip(ys, xs, cs))
    check_family_by(cell, (merge(cd, (; code=[[1, 2, 2], [2], [1, 1]])),
                           merge(cd, (; code=[[2, 2, 2], [1], [2, 1]]))), cell_oracle; label="cell")

    # One code per subject, weighted counts.
    counts = @brm begin
        lambda ~ LogNormal(1.0, 0.5)
        phi ~ Exponential(0.2)
        @plate for i in eachindex(y)
            y[i] ~ weighted(family_by(kind[i], Poisson(lambda), NegativeBinomial2(lambda, phi)), w[i])
        end
    end
    kd = (; y=[[2, 5], [3, 0, 7]], w=[[1.0, 0.5], [1.0, 1.0, 0.25]])
    nb2(m, p) = NegativeBinomial(p, p / (p + m))
    kind_oracle(d) = nt -> logpdf(LogNormal(1.0, 0.5), nt.lambda) + logpdf(Exponential(0.2), nt.phi) +
        sum(w * logpdf(k == 1 ? Poisson(nt.lambda) : nb2(nt.lambda, nt.phi), y)
            for (ys, ws, k) in zip(d.y, d.w, d.kind) for (y, w) in zip(ys, ws))
    check_family_by(counts, (merge(kd, (; kind=[2, 1])), merge(kd, (; kind=[1, 1]))), kind_oracle;
        label="cell_counts")

    # A cell latent's law is one family per cell, so `family_by` does not
    # choose it (`_brm_cell_latent_family_by_error`): the latents are one
    # vector outside the cell, whose entries `family_by` chooses, read per cell.
    route = @brm begin
        a[1:n] .~ family_by.(cc, Normal.(0.0, 1.0), Gamma.(2.0, 1.0))
        @plate for j in eachindex(w)
            w[j] ~ Normal(a[j], 0.5)
        end
    end
    rd = (; w=[0.2, 1.4, 0.7], n=3)
    route_oracle(d) = nt -> sum(logpdf(c == 1 ? Normal(0.0, 1.0) : Gamma(2.0, 1.0), a)
            for (a, c) in zip(nt.a, d.cc)) +
        sum(logpdf(Normal(a, 0.5), w) for (a, w) in zip(nt.a, d.w))
    check_family_by(route, (merge(rd, (; cc=[1, 2, 2])), merge(rd, (; cc=[2, 1, 2]))),
        route_oracle; label="cell_route")
    latent = @brm begin
        @plate for j in eachindex(w)
            a ~ family_by(cc[j], Normal(0.0, 1.0), Gamma(2.0, 1.0))
            w[j] ~ Normal(a, 0.5)
        end
    end
    for backend in (RKBRMI, brmi -> StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__)))
        @test occursin("not a cell latent's",
            refusal(() -> backend(latent(merge(rd, (; cc=[1, 2, 2]))))))
    end
end

@stestset "descriptions" begin
    # A family_by prior is described by its authored law, not by the slices
    # or the generated family SBBRMI emits for it (`_brmd_family_by_law`).
    model = @brm begin
        p[1:n] .~ family_by.(code, LogNormal.(mu, sd), Gamma.(mu, sd))
        q ~ family_by(k, LogNormal(0.2, 0.5), Gamma(2.0, 1.0))
        z .~ Normal.(p .+ q, 1.0)
        y .~ family_by.(ycode, Normal(q, 1.0), Normal(q, 2.0))
    end
    data = (; n=3, mu=[0.5, 0.2, 2.0], sd=[1.0, 0.7, 1.3], code=[1, 2, 1], k=2,
        z=[0.4, 1.0, -0.5], y=[0.3, -0.2], ycode=[2, 1])
    sbm = SBBRMI(model(data); mod=@__MODULE__)
    for (language, complete) in ((:en, "Complete model description."),
                                 (:de, "Vollständige Modellbeschreibung."))
        page = brm_description_markdown(brm_description(sbm;
            texts=BayesianRegressionModels.description_texts(language)))
        @test startswith(page, complete)
        @test !occursin("brm_family_by", page)
        @test occursin(raw"\mathrm{family\_by}\left(\mathrm{code}, \mathrm{LogNormal}" *
            raw"\left(\mathrm{mu}, \mathrm{sd}\right), \mathrm{Gamma}", page)
        @test occursin(raw"\mathrm{family\_by}\left(\mathrm{k}, \mathrm{LogNormal}" *
            raw"\left(0.2, 0.5\right)", page)
    end
end

@stestset "RK prior draws" begin
    # The response omitted: each element is drawn from the law its code
    # selects, on that law's support met with its own bound.
    model = @brm begin
        p[1:n] .~ restricted.(family_by.(code, LogNormal.(mu, sd), Gamma.(mu, sd), Normal.(mu, sd)),
                              lo, Inf)
        q ~ family_by(k, LogNormal(0.2, 0.5), Gamma(2.0, 1.0))
        z .~ Normal.(p .+ q, 1.0)
    end
    data = (; n=4, mu=[0.5, 0.2, 2.0, 1.5], sd=[1.0, 0.7, 1.3, 0.9], code=[1, 2, 3, 1], k=2,
        lo=[0.1, 0.2, -1.0, 0.3])
    prior = RKBRMI(model(data))
    draws = rk_prior_draws(prior, 20_000; seed=7)
    values = rk_draw_values(prior, draws, (:p, :q))
    P = reduce(hcat, values.p)
    laws = (truncated(LogNormal(0.5, 1.0), 0.1, Inf), truncated(Gamma(0.2, 0.7), 0.2, Inf),
        truncated(Normal(2.0, 1.3), -1.0, Inf), truncated(LogNormal(1.5, 0.9), 0.3, Inf))
    # Empirical CDFs at the law's quantiles; 0.02 is over five standard errors.
    ecdf_error(x, law) = maximum(abs(mean(x .<= quantile(law, u)) - u) for u in (0.1, 0.25, 0.5, 0.75, 0.9))
    for (j, law) in enumerate(laws)
        @test all(>=(minimum(law)), P[j, :])
        @test ecdf_error(P[j, :], law) < 0.02
    end
    @test ecdf_error(values.q, Gamma(2.0, 1.0)) < 0.02

    # A law restricted to bounds whose mass moves with a sampled argument would
    # change the joint law if drawn forward (brm-use, "Prior draws").
    moving = @brm begin
        m ~ Normal(1.0, 0.5)
        q ~ family_by(k, restricted(Normal(m, 1.0), 0.5, Inf), Gamma(2.0, 1.0))
        z ~ Normal(q, 1.0)
    end
    # The fit keeps the restricted declaration and what its law reads.
    @test occursin("keeps sampled parameters: m, q",
        refusal(() -> rk_prior_draws(RKBRMI(moving((; k=1))), 10; seed=1)))
end

@stestset "codes are checked when the model is bound" begin
    prior = @brm begin
        p[1:n] .~ family_by.(code, LogNormal.(0.0, 1.0), Gamma.(2.0, 1.0), Normal.(0.0, 1.0))
        q ~ family_by(k, LogNormal(0.2, 0.5), Gamma(2.0, 1.0))
        z .~ Normal.(p .+ q, 1.0)
    end
    base = (; n=4, z=[0.4, 1.0, -0.5, 2.0], k=1, code=[1, 2, 3, 1])
    response = @brm begin
        mu ~ Normal(0, 1)
        y .~ family_by.(ycode, Normal(mu, 1.0), Laplace(mu, 1.0))
    end
    rbase = (; y=[0.3, -0.2, 1.1, 0.8, 0.1])
    for backend in (RKBRMI, brmi -> StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__)))
        @test occursin("is 4 at entry 3, outside 1:3",
            refusal(() -> backend(prior(merge(base, (; code=[1, 2, 4, 1]))))))
        @test occursin("is 0, outside 1:2", refusal(() -> backend(prior(merge(base, (; k=0))))))
        @test occursin("must be integer data",
            refusal(() -> backend(prior(merge(base, (; code=[1.0, 2.0, 3.0, 1.0]))))))
        @test occursin("the declared size is 4 and the laws have 3 entries",
            refusal(() -> backend(prior(merge(base, (; code=[1, 2, 3]))))))
        @test occursin("is 3 at entry 3, outside 1:2",
            refusal(() -> backend(response(merge(rbase, (; ycode=[1, 2, 3, 1, 1]))))))
        @test occursin("`y` has 5 entries and the laws have 2",
            refusal(() -> backend(response(merge(rbase, (; ycode=[1, 2]))))))
    end
    # In a cell too: the generated Stan family would score a code past K by
    # its last law, so binding refuses it.
    cell = @brm begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ family_by(code[i], Normal(mu, 1.0), Laplace(mu, 1.0))
        end
    end
    cbase = (; y=[[0.3, -0.2], [1.1]])
    for backend in (RKBRMI, brmi -> StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__)))
        @test occursin("is 3 at entry 2, outside 1:2",
            refusal(() -> backend(cell(merge(cbase, (; code=[[1, 3], [2]]))))))
    end
    # A code must be data: a parameter is refused.
    sampled = @brm begin
        c ~ Normal(1.0, 0.1)
        y .~ family_by.(c, Normal(0.0, 1.0), Laplace(0.0, 1.0))
    end
    @test occursin("must be", refusal(() -> RKBRMI(sampled(rbase))))
end
