# test/plate_scan.jl — `@scan` recurrences inside `@brm` `@plate for` cells.
#
# Run: julia --startup-file=no --project=test test/plate_scan.jl
#
# A `@scan begin … end` block in a cell is one recurrence per cell, passed to
# StanBlocks and RKPPL unchanged apart from the cell's slice reads. Checked
# here: the printed source, the emitted Stan program, its density against an
# independent per-subject AR(1) reference, a random-effect panel, the
# omitted-response program that forward-simulates the trajectories, and the
# RK log density and gradient of the latent and the observed recurrence
# against independent oracles.

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra: Symmetric
using Random: Xoshiro

const SCAN_PANEL = (;
    y=[[0.12, 0.31, 0.2], [-0.05, 0.1, 0.42], [0.3, -0.2, 0.05]],
    T=3,
)

# A per-subject latent AR(1) state added to a shared level.
latent_ar(data) = @brm data begin
    phi ~ Uniform(-1, 1)
    s ~ Exponential(1)
    sigma ~ Exponential(1)
    mu0 ~ Normal(0, 1)
    @plate for i in eachindex(y)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(phi * h[t - 1], s)
            end
        end
        y[i] .~ Normal.(mu0 .+ h, sigma)
    end
end

# The same state over a random-effect level: the cells are its subjects.
latent_ar_ranef(data) = @brm data begin
    phi ~ Uniform(-1, 1)
    s ~ Exponential(1)
    sigma ~ Exponential(1)
    level ~ 1 + (1 | subject)
    @plate for i in eachindex(level)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(phi * h[t - 1], s)
            end
        end
        y[i] .~ Normal.(level[i] .+ h, sigma)
    end
end

# The observed series as the scan's carried array: AR(1) errors around each
# subject's level.
ar_errors_cell(data) = @brm data begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    level ~ 1 + (1 | subject)
    @plate for i in eachindex(level)
        @scan begin
            y[i][1] ~ Normal(level[i], sigma / sqrt(1 - phi^2))
            for t in 2:T
                y[i][t] ~ Normal(level[i] + phi * (y[i][t - 1] - level[i]), sigma)
            end
        end
    end
end

# Independent reference: the model's full log density at constrained values,
# without Jacobian.
function latent_ar_logdensity(v, data)
    lp = logpdf(Uniform(-1, 1), v.phi) + logpdf(Exponential(1), v.s) +
         logpdf(Exponential(1), v.sigma) + logpdf(Normal(0, 1), v.mu0)
    for (j, y) in enumerate(data.y)
        h = v.h[:, j]
        lp += logpdf(Normal(0, 1), h[1])
        for t in 2:data.T
            lp += logpdf(Normal(v.phi * h[t - 1], v.s), h[t])
        end
        lp += sum(logpdf.(Normal.(v.mu0 .+ h, v.sigma), y))
    end
    lp
end

stanc_ok(code) = StanBlocks.stanc_check(code; warn_pedantic=false).ok

@stestset "plate scan" begin
    brmi = latent_ar(SCAN_PANEL)

    @testset "source" begin
        @test occursin("""
            @plate for i in eachindex(y)
                @scan begin
                    h[1] ~ Normal(0, 1)
                    for t in 2:T
                        h[t] ~ Normal(phi * h[t - 1], s)
                    end
                end
                y[i] .~ Normal.(mu0 .+ h, sigma)
            end""", sprint(show, brmi))
    end

    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)

    @testset "emitted Stan" begin
        @test occursin(r"matrix\[T, \w+\] h;", code)
        @test occursin(r"for\(t in 2:T\) \{\s+h\[t, \w+\] ~ normal\(\(phi \* h\[\(t - 1\), \w+\]\), s\);", code)
        @test stanc_ok(code)
    end

    @testset "density against the reference" begin
        folder = joinpath(tempdir(), "brm-plate-scan")
        mkpath(folder)
        model = StanBlocks.stan_instantiate(sb; path=joinpath(folder, "latent_ar.stan")).model
        n = BridgeStan.param_unc_num(model)
        names = BridgeStan.param_names(model)
        nsub = length(SCAN_PANEL.y)
        for u in (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
            values = Dict(zip(names, BridgeStan.param_constrain(model, u)))
            h = [values["h.$t.$j"] for t in 1:SCAN_PANEL.T, j in 1:nsub]
            v = (; phi=values["phi"], s=values["s"], sigma=values["sigma"],
                   mu0=values["mu0"], h)
            @test BridgeStan.log_density(model, u; propto=false, jacobian=false) ≈
                latent_ar_logdensity(v, SCAN_PANEL) atol=1e-10
        end
    end

    @testset "random-effect cells" begin
        data = (; SCAN_PANEL..., subject=["b", "a", "c"])
        ranef_code = StanBlocks.stan_code(SBBRMI(latent_ar_ranef(data); mod=@__MODULE__))
        @test occursin(r"matrix\[T, \w+\] h;", ranef_code)
        @test stanc_ok(ranef_code)
    end

    # The observed series itself is the scan's carried array: AR(1) errors
    # around the subject's level, stationary at the first entry.
    @testset "observed AR(1) errors" begin
        data = (; SCAN_PANEL..., subject=["b", "a", "c"])
        # Omitted: the cell forward-simulates each subject's whole series.
        prior_code = StanBlocks.stan_code(SBBRMI(
            ar_errors_cell((; subject=data.subject, T=data.T)); mod=@__MODULE__))
        @test occursin(r"y\[1, \w+\] = normal_rng\(level\[\w+\], \(sigma / sqrt\(\(1 - \(phi \^ 2\)\)\)\)\);", prior_code)
        @test occursin(r"y\[t, \w+\] = normal_rng\(\s*\(level\[\w+\] \+ \(phi \* \(y\[\(t - 1\), \w+\] - level\[\w+\]\)\)\),\s*sigma\s*\);", prior_code)
        @test stanc_ok(prior_code)
        # Bound: each entry's conditional density, observed in the cell.
        bound_code = StanBlocks.stan_code(SBBRMI(ar_errors_cell(data); mod=@__MODULE__))
        @test occursin(r"for\(t in 2:T\) \{\s+y\.1\[[^\n]*\] ~ normal\(", bound_code)
        @test occursin("y_likelihood", bound_code)
        @test stanc_ok(bound_code)
    end

    # A scan writes each carried array through its seeds and steps; the plan and
    # the descriptor know it as one declaration, the recurrence.
    @testset "one declaration per carried array" begin
        plan = generative_plan(sb)
        hs = [d for d in plan.declarations if d.target === :h]
        @test length(hs) == 1
        @test only(hs).family === :scan && only(hs).role === :prior
        @test BRM._is_brm_scan(only(hs).expression)
        @test brm_descriptor(sb) isa BRMDescriptor
        observed = SBBRMI(ar_errors_cell((; SCAN_PANEL..., subject=["b", "a", "c"]));
            mod=@__MODULE__)
        ys = [d for d in generative_plan(observed).declarations
            if d.target === :y && !isempty(d.context)]
        @test length(ys) == 1 && only(ys).role === :observation
        @test brm_descriptor(observed) isa BRMDescriptor
    end

    # Without `y` the random-effect level still counts the cells.
    @testset "omitted response simulates the trajectories" begin
        prior_code = StanBlocks.stan_code(SBBRMI(
            latent_ar_ranef((; subject=["b", "a", "c"], T=SCAN_PANEL.T)); mod=@__MODULE__))
        @test occursin(r"h\[t, \w+\] = normal_rng\(", prior_code)
        @test stanc_ok(prior_code)
    end
end


@stestset "plate scan on RK" begin
    # BRM names the sum before using it as a response location. It is a
    # model-level vector, even when the seed depends on a sampled scale.
    @testset "sum of trajectories with scale in the $location" for location in (:prior, :seed)
        data = (; cells=[1, 2], T=3, y=[0.2, -0.5, 0.7])
        prior_sd, seed = location === :prior ? (:s, :level) : (1.0, :(s * level))
        model = brm(quote
            s ~ Exponential(1.0)
            @plate for i in eachindex(cells)
                level ~ Normal(0.0, $prior_sd)
                z[1:T] .~ Normal.(0.0, 1.0)
                @scan begin
                    h[1] = $seed
                    for t in 2:T
                        h[t] = 0.5 * h[t - 1] + z[t]
                    end
                end
                series[i] = h
            end
            y .~ Normal.(sum(series), 1.0)
        end; mod=@__MODULE__)(data)
        backend, problem = consumer_problem(model)
        inventory = recipe_inventory(kernel_graph(backend.model.spec))
        @test any(entry -> entry.kind === :scan && entry.depth >= 1, inventory)
        names = coordinate_names(backend.model.layout)
        scale = coordinate(names, :s)
        levels = [coordinate(names, Symbol("level.", i)) for i in data.cells]
        steps = [coordinate(names, Symbol("z.", i, ".", t)) for t in 1:data.T, i in data.cells]
        @test length(names) == 1 + length(levels) + length(steps)

        # Sum the innovations first and evolve a single aggregate trajectory.
        function oracle(u)
            s = exp(u[scale])
            lp = logpdf(Exponential(), s) + u[scale] + sum(logpdf.(Normal(), u[steps]))
            lp += sum(logpdf.(Normal(0, location === :prior ? s : 1.0), u[levels]))
            total = sum(u[levels]) * (location === :seed ? s : 1.0)
            lp += logpdf(Normal(total, 1), data.y[1])
            for t in 2:data.T
                total = 0.5 * total + sum(u[steps[t, :]])
                lp += logpdf(Normal(total, 1), data.y[t])
            end
            lp
        end
        n = length(names)
        for u in (zeros(n), collect(range(-0.4, 0.6; length=n)), fill(0.2, n))
            check_consumer_point(problem, u, oracle)
        end
    end

    @testset "latent recurrence: density and gradient" begin
        brmi = latent_ar(SCAN_PANEL)
        backend, problem = consumer_problem(brmi)
        names = coordinate_names(backend.model.layout)
        T, nsub = SCAN_PANEL.T, length(SCAN_PANEL.y)
        at(name) = coordinate(names, Symbol(name))
        # One seed per subject, then each subject's `T - 1` steps in plate order.
        seeds = [at("_rkppl_scan_h_seed_h_1.$j") for j in 1:nsub]
        steps = [at("_rkppl_scan_h_draw_h.$((j - 1) * (T - 1) + t - 1)")
            for t in 2:T, j in 1:nsub]
        @test length(names) == 4 + nsub * T
        oracle(u) = begin
            phi = uniform_value(u[at(:phi)], -1, 1)
            s, sigma = exp(u[at(:s)]), exp(u[at(:sigma)])
            h = [t == 1 ? u[seeds[j]] : u[steps[t - 1, j]] for t in 1:T, j in 1:nsub]
            latent_ar_logdensity((; phi, s, sigma, mu0=u[at(:mu0)], h), SCAN_PANEL) +
                uniform_logjac(u[at(:phi)], -1, 1) + u[at(:s)] + u[at(:sigma)]
        end
        n = length(names)
        for u in (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
            check_consumer_point(problem, u, oracle)
        end
    end

    # The observed series is the scan's carried array: RKPPL observes it in
    # place, one series per subject. Its density is each subject's stationary
    # AR(1) law, a multivariate normal with covariance `sigma^2 / (1 - phi^2) *
    # phi^|s - t|` around the subject's level.
    @testset "observed AR(1) errors: density and gradient" begin
        data = (; SCAN_PANEL..., subject=["b", "a", "c"])
        saved = deepcopy(data)
        backend, problem = consumer_problem(ar_errors_cell(data))
        names = coordinate_names(backend.model.layout)
        at(name) = coordinate(names, Symbol(name))
        tau = findfirst(n -> occursin(".tau.", string(n)), names)
        z = findall(n -> occursin(".z.", string(n)), names)
        @test length(names) == 4 + length(z)
        levels = sort(unique(data.subject))
        order = [findfirst(==(label), levels) for label in data.subject]
        oracle(u) = begin
            phi = uniform_value(u[at(:phi)], -1, 1)
            sigma, scale = exp(u[at(:sigma)]), exp(u[tau])
            level = u[at(:level_Intercept)] .+ scale .* u[z][order]
            lags = abs.((1:data.T) .- (1:data.T)')
            cov = Symmetric(sigma^2 / (1 - phi^2) .* phi .^ lags)
            logpdf(Normal(), u[at(:level_Intercept)]) + sum(logpdf.(Normal(), u[z])) +
                logpdf(LogNormal(0, 1), scale) + u[tau] +
                logpdf(Exponential(), sigma) + u[at(:sigma)] +
                logpdf(Uniform(-1, 1), phi) + uniform_logjac(u[at(:phi)], -1, 1) +
                sum(logpdf(MvNormal(fill(level[j], data.T), cov), data.y[j])
                    for j in eachindex(data.y))
        end
        # The Stan program has the same density and gradient under the same
        # parameterisation.
        stan = consumer_stan(ar_errors_cell(data), "plate-scan-ar-errors")
        # Stan's unnamed intercept block samples its log scale and
        # standardized effects directly: the same coordinates.
        mapping = [names[at(:level_Intercept)] => "pop_level_beta_pop.1";
            names[at(:phi)] => "phi"; names[at(:sigma)] => "sigma";
            names[tau] => "r_level_subject_log_scale";
            [names[z[j]] => "r_level_subject_xi.$j" for j in eachindex(z)]]
        n = length(names)
        for u in (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
            check_consumer_point(problem, u, oracle)
            check_consumer_stan(problem, stan, mapping, backend, u)
        end
        @test isequal(data, saved)
    end
end

# A response the data leave out is drawn after the fit, also when a cell
# observes it step by step. Only the generated `total` reads `z`, so `z` and
# `phi` stay out of the fit for both `AR1Normal` and the inline scan.
module OmittedSeries
using BayesianRegressionModels, Distributions
const timed = @brm begin
    mu ~ 1 + x
    phi ~ Uniform(-1, 1)
    ya .~ Normal.(mu, 0.5)
    @plate for p in groups(subject; order=t)
        z[p] ~ AR1Normal(mu[p], 0.5, phi; time=t[p])
    end
    total = sum.(z)
end
const stepped = @brm begin
    mu ~ 1 + x
    phi ~ Uniform(-1, 1)
    ya .~ Normal.(mu, 0.5)
    @plate for p in groups(subject; order=t)
        z[p] ~ AR1Normal(mu[p], 0.5, phi)
    end
    total = sum.(z)
end
const scanned = @brm begin
    mu ~ 1 + x
    phi ~ Uniform(-1, 1)
    ya .~ Normal.(mu, 0.5)
    @plate for p in groups(subject; order=t)
        m = mu[p]
        @scan begin
            z[p][1] ~ Normal(m[1], 0.5 / sqrt(1 - phi^2))
            for k in 2:length(m)
                z[p][k] ~ Normal(m[k] + phi * (z[p][k - 1] - m[k - 1]), 0.5)
            end
        end
    end
    total = sum.(z)
end
# Subjects of three and two rows, one time step apart.
const ROWS = (; subject=[1, 1, 1, 2, 2], t=[1, 2, 3, 1, 2], x=[-1.0, 0.5, -0.5, 1.0, 0.0],
    ya=[0.3, 0.9, -0.2, 0.4, 0.1])
const Z = [1.1, 0.7, 0.2, 0.5, -0.3]
end

@stestset "a timed AR1Normal reuses the supplied series across unequal gaps" begin
    rows = merge(OmittedSeries.ROWS, (; t=[1, 2, 4, 1, 3]))
    fit = RKBRMI(OmittedSeries.timed(rows))
    bound = rk_bound_plan(fit)
    roles = authored_roles(bound)
    site = Symbol("z.y")
    @test roles.observed == [:ya]
    @test site in roles.generated
    @test site in ReactiveKernelsPPL.generated_sampled_sites(bound)
    @test :total in generated_dependents(bound, site)

    draw = prepare_generated(bound)
    u = [0.2, -0.1]
    phi = draw(u, Xoshiro(5)).phi
    supplied = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    given = merge(ReactiveKernelsPPL.constrain(fit.model.layout, u), (; phi, z=(; y=supplied)))
    repeated = draw(given, Xoshiro(8))
    @test repeated.z.y == supplied
    @test repeated.total == [6.0, 9.0]
end

for label in (:timed, :stepped, :scanned)
    @stestset "an omitted series is drawn, one per subject ($label)" begin
        model = getfield(OmittedSeries, label)
        rows, Z = OmittedSeries.ROWS, OmittedSeries.Z
        subjects = [findall(==(s), rows.subject) for s in unique(rows.subject)]
        # Each entry less its mean given the entry before it, in units of its scale.
        innovations(mean, phi, z) = mapreduce(vcat, subjects) do at
            r = z[at] .- mean[at]
            [r[1] * sqrt(1 - phi^2); r[2:end] .- phi .* r[1:end-1]] ./ 0.5
        end
        mean_at(u) = u[1] .+ u[2] .* rows.x
        fit = RKBRMI(model(rows))
        names = coordinate_names(fit.model.layout)
        roles = authored_roles(rk_bound_plan(fit))
        @test roles.observed == [:ya]
        @test :phi in roles.generated
        @test length(names) == 2 && :phi ∉ names
        pointwise(rk, u) = BRM._rk_pointwise_values(BRM._rk_pointwise_query(rk), u)
        u = [0.2, -0.1]
        @test keys(pointwise(fit, u)) == (:ya,)
        @test reduce(vcat, pointwise(fit, u).ya) ≈ logpdf.(Normal.(mean_at(u), 0.5), rows.ya)

        # The innovations of the drawn series are standard normal at the drawn `phi`.
        # RKPPL draws it: `rk_draw_values` answers any omitted response, a flat one
        # too, with the stand-in for its missing column.
        # Each call draws from a copy of its generator, so each draw gets its own.
        draw = prepare_generated(rk_bound_plan(fit))
        series(d) = label === :scanned ? d.z : d.z.y
        draws = [draw(u, Xoshiro(seed)) for seed in 1:400]
        @test all(d -> length.(series(d)) == length.(subjects), draws)
        drawn = mapreduce(d -> innovations(mean_at(u), d.phi, reduce(vcat, series(d))), vcat, draws)
        @test length(drawn) == 400 * length(Z)
        @test abs(sum(drawn) / length(drawn)) < 5 / sqrt(length(drawn))
        @test abs(sum(abs2, drawn) / length(drawn) - 1) < 5 * sqrt(2 / length(drawn))

        # What reads the series shares its draw. New rows draw the series again, at
        # the parameters the batch holds: `phi` too, though the fit does not sample it.
        U = [0.2 0.7; -0.1 0.4]
        batch = rk_generated_draws(fit, U; seed=5)
        rng = Xoshiro(5)
        seeds = [rand(rng, UInt64) for _ in axes(U, 2)]
        own = [draw(U[:, k], Xoshiro(seeds[k])) for k in axes(U, 2)]
        @test rk_draw_values(fit, batch, (:total,)).total == [sum.(series(d)) for d in own]
        new = (; subject=[1, 1, 2, 2, 2, 3], t=[1, 2, 1, 2, 3, 1],
            x=[0.1, 0.2, 0.3, -0.4, 0.5, 0.6], ya=zeros(6))
        totals = rk_draw_values(reprocess(fit, new), batch, (:total,)).total
        for k in axes(U, 2)
            stream = Xoshiro(~seeds[k])
            phi, mean = own[k].phi, U[1, k] .+ U[2, k] .* new.x
            expected = map([1:2, 3:5, 6:6]) do at
                z = [rand(stream, Normal(mean[at[1]], 0.5 / sqrt(1 - phi^2)))]
                for i in at[2:end]
                    push!(z, rand(stream, Normal(mean[i] + phi * (z[end] - mean[i - 1]), 0.5)))
                end
                sum(z)
            end
            @test totals[k] ≈ expected
        end

        # Measured, the same series is in the fit under its AR(1) density.
        measured = RKBRMI(model(merge(rows, (; z=Z))))
        names = coordinate_names(measured.model.layout)
        @test length(names) == 3 && :phi in names
        v = insert!(copy(u), findfirst(==(:phi), names), 0.3)
        phi = uniform_value(0.3, -1, 1)
        scales = mapreduce(at -> [0.5 / sqrt(1 - phi^2); fill(0.5, length(at) - 1)], vcat, subjects)
        @test reduce(vcat, pointwise(measured, v).z) ≈
            logpdf.(Normal(), innovations(mean_at(u), phi, Z)) .- log.(scales)
    end
end
