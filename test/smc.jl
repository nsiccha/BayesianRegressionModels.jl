# Synthetic consumer integration: no Stan compilation or application data.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, ADTypes, DifferentiationInterface, SequentialMonteCarlo, WarmupHMC
using Random, Statistics, Serialization, LogDensityProblems, Treebars
const BRM = BayesianRegressionModels
const PPL = ReactiveKernelsPPL

normal_model(d) = @brm d begin
    mu ~ Normal(0, 1)
    y .~ Normal.(mu, 1)
end

scaled_model(d) = @brm d begin
    mu ~ 1 + zscale(x)
    y .~ Normal.(mu, 1)
end
grouped_model(d) = @brm d begin
    mu ~ 1 + (1 | subject)
    y .~ Normal.(mu, 1)
end

completed_model(d) = @brm d begin
    mi(x) .~ Normal.(0, 1)
    mu ~ 1 + x
    y .~ Normal.(mu, 1)
end

function accumulated_input(x, gain)
    carry = 0.0
    map(x) do value
        carry = 0.7carry + gain * value
    end
end
function BRM._rk_callable_source!(definitions, bindings, entry, ::typeof(accumulated_input))
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, gain) = begin
        values = ReactiveKernels.scan(x; init=0.0) do carry, value
            next = 0.7carry + gain * value
            (next, next)
        end
        return values
    end))
    :done
end
scan_model(d) = @brm d begin
    gain ~ Normal(0, 1)
    loc = accumulated_input(x, gain)
    y .~ Normal.(loc, 1)
end

options = SMCOptions(; moves=2, stepsize=0.35, max_tree_depth=4, history_limit=8)
function roundtrip(x)
    io = IOBuffer()
    serialize(io, x)
    seekstart(io)
    deserialize(io)
end
weighted_mean(s) = vec(s.positions * s.weights)
weighted_variance(s) = vec((s.positions .- weighted_mean(s)).^2 * s.weights)

@testset "BRM SMC batch, data update and continuation" begin
    data = (; y=[0.9, 1.6, 0.2, 1.3, 0.6, 1.1])
    first_data = (; y=data.y[1:2])
    rk = RKBRMI(normal_model(first_data))
    rng = Xoshiro(201)
    untouched = copy(rng)
    initial = brm_smc_fit(rk; rng, particles=512, options, stages=0)
    @test rand(rng) == rand(untouched)
    @test initial.state.temperature == 0
    @test initial.state.positions isa Matrix{Float64}
    @test_throws ArgumentError brm_smc_update(initial, data)
    @test_throws ArgumentError brm_smc_fit(initial; stages=-1)
    fit = brm_smc_fit(initial; progress=:state)
    @test fit.state.temperature == 1
    @test initial.state.temperature == 0
    @test weighted_mean(fit.state)[1] ≈ sum(first_data.y)/3 atol=0.09
    @test weighted_variance(fit.state)[1] ≈ 1/3 atol=0.09
    cp = roundtrip(brm_smc_checkpoint(initial))
    resumed = brm_smc_fit(brm_smc_resume(RKBRMI(normal_model(first_data)), cp))
    @test resumed.state.positions == fit.state.positions
    @test resumed.state.log_normalizer == fit.state.log_normalizer
    stopped = Treebars.with_progress(:state; description="SMC interruption") do node
        Treebars.request_interrupt!(node)
        brm_smc_fit(initial; progress=node)
    end
    @test stopped.state.temperature == 0
    @test stopped.state.positions == initial.state.positions
    @test brm_smc_fit(stopped).state.positions == fit.state.positions

    partial = brm_smc_update(fit, data; stages=0)
    updated = brm_smc_fit(partial)
    restored = brm_smc_fit(brm_smc_resume(rk,
        roundtrip(brm_smc_checkpoint(partial)); data))
    @test restored.state.positions == updated.state.positions
    @test restored.state.log_normalizer == updated.state.log_normalizer
    @test updated.state.temperature == 1
    @test fit.state.temperature == 1
    @test sum(updated.state.weights) ≈ 1
    @test weighted_mean(updated.state)[1] ≈ sum(data.y)/7 atol=0.07
    @test weighted_variance(updated.state)[1] ≈ 1/7 atol=0.05
    batch = brm_smc_fit(normal_model(data); rng=Xoshiro(303), particles=512, options)
    @test weighted_mean(batch.state)[1] ≈ sum(data.y)/7 atol=0.07
    @test weighted_variance(batch.state)[1] ≈ 1/7 atol=0.05
    exact_logz = -length(data.y)*log(2pi)/2 - log(7)/2 -
        (sum(abs2, data.y) - sum(data.y)^2/7)/2
    @test updated.state.log_normalizer ≈ exact_logz atol=0.2
    @test batch.state.log_normalizer ≈ exact_logz atol=0.2
    @test length(updated.state.history) <= options.history_limit
    bad = (; y=data.y .+ 1)
    @test_throws ArgumentError brm_smc_resume(rk, brm_smc_checkpoint(partial); data=bad)

    later = (; y=vcat(data.y, 0.7))
    next = brm_smc_update(updated, later; stages=0)
    next_cp = roundtrip(brm_smc_checkpoint(next))
    @test_throws ArgumentError brm_smc_resume(rk, next_cp; data=later)
    replay = brm_smc_resume(rk, next_cp; data=later, previous_data=data)
    @test brm_smc_fit(replay).state.positions == brm_smc_fit(next).state.positions
    # The model holds its own copy of the data, so a change to the caller's array
    # reaches no fit, and the fit continues.
    first_data.y[1] += 1
    @test brm_smc_fit(initial).state.positions == fit.state.positions
    # A change to the model's own data is refused.
    rk_bound_data(initial.template).y[1] += 1
    @test_throws ArgumentError brm_smc_fit(initial)
end

@testset "a data update may move the missing entries of a covariate" begin
    # Cumulative data sorted by unit: a new reading before the missing one moves it
    # from row 2 to row 3. The bridge weighs by the new model's own density.
    training = (; x=[0.4, missing, -0.2], y=[0.5, 0.1, -0.3])
    cumulative = (; x=[0.4, 1.1, missing, -0.2], y=[0.5, 0.9, 0.1, -0.3])
    fit = brm_smc_fit(completed_model(training); rng=Xoshiro(23), particles=64, options)
    @test_throws "needs its missing entries in the fit's rows" reprocess(fit.template, cumulative)
    partial = brm_smc_update(fit, cumulative; stages=0)
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    density(rk, u) = LogDensityProblems.logdensity(rk_logdensity_problem(rk; ad_backend=backend), u)
    fresh = RKBRMI(completed_model(cumulative))
    @test PPL.coordinate_names(partial.backend.model.layout) == PPL.coordinate_names(fresh.model.layout)
    for u in ([0.3, -0.4, 0.8], [-1.2, 0.5, 0.1])
        @test density(partial.backend, u) ≈ density(fresh, u)
    end
    updated = brm_smc_fit(partial)
    restored = brm_smc_fit(brm_smc_resume(fit.template,
        roundtrip(brm_smc_checkpoint(partial)); data=cumulative))
    @test restored.state.positions == updated.state.positions
    # A window after this one is compared with the rows the posterior belongs to.
    rows(carried) = carried.preprocessing.fits[(:missing_rows, :x)].rows
    @test rows(brm_smc_carry(fit)) == [2]
    @test rows(brm_smc_carry(updated)) == [3]
    @test brm_fitted_state(fit.template).fits[(:missing_rows, :x)].rows == [2]
end

@testset "BRM SMC freezes training preprocessing and group coordinates" begin
    training = (; x=[-2.0, 0.0, 2.0], y=[-0.3, 0.4, 0.9])
    cumulative = (; x=[-2.0, 0.0, 2.0, 10.0], y=[-0.3, 0.4, 0.9, 1.1])
    fit = brm_smc_fit(scaled_model(training); rng=Xoshiro(7), particles=128, options)
    update = brm_smc_update(fit, cumulative; stages=0)
    expected = reprocess(fit.template, cumulative)
    fresh = RKBRMI(scaled_model(cumulative))
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    u = fill(0.3, size(update.state.positions, 1))
    density(rk) = LogDensityProblems.logdensity(rk_logdensity_problem(rk; ad_backend=backend), u)
    @test density(update.backend) ≈ density(expected)
    @test !isapprox(density(update.backend), density(fresh); atol=1e-6)
    g = (; subject=["a", "b", "a", "b"], y=[0.2, 0.3, 0.1, 0.5])
    gf = brm_smc_fit(grouped_model(g); rng=Xoshiro(17), particles=64, options)
    error = try
        brm_smc_update(gf, (; subject=["a", "b", "c"], y=[0.2, 0.3, 0.1]); stages=0)
        nothing
    catch exception
        exception
    end
    @test error !== nothing
    @test occursin(r"level|group|subject", sprint(showerror, error))
end

# Evidence revealed in order on a known `cdar` calendar: every day and person is
# in the first fit, and an update turns day 2's interval rating into its exact
# value. The walk keeps its fitted days (snag `reveal-one-more-b3409c1d`).
walk_rating_model(d) = @brm d begin
    latent ~ 0 + cdar(day; by=id)
    sd(latent, cdar(day)) = 0.6
    ar(latent, cdar(day)) = 0.7
    y .~ coarsened.(Ordinal.(Cumulative(), LogitLink(), latent, Ref(cuts)), hi)
end

@testset "BRM SMC update reveals a rating on a fixed walk calendar" begin
    first_data = (; day=collect(1.0:4.0), id=fill("A", 4), y=[1, 1, 1, 1],
        hi=[1, 3, 3, 3], cuts=[-0.8, 0.6])
    revealed = merge(first_data, (; y=[1, 2, 1, 1], hi=[1, 2, 3, 3]))
    fit = brm_smc_fit(walk_rating_model(first_data); rng=Xoshiro(23), particles=128, options)
    update = brm_smc_fit(brm_smc_update(fit, revealed; stages=0))
    @test update.state.temperature == 1
    @test sum(update.state.weights) ≈ 1
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    u = fill(0.3, size(update.state.positions, 1))
    density(rk) = LogDensityProblems.logdensity(rk_logdensity_problem(rk; ad_backend=backend), u)
    # The same calendar, so a fit to the revealed data has the update's target.
    @test density(update.backend) ≈ density(RKBRMI(walk_rating_model(revealed))) rtol=1e-12
    @test !isapprox(density(update.backend), density(fit.backend); atol=1e-6)
    # A day the first fit did not have is refused, not appended.
    later = (; day=collect(1.0:5.0), id=fill("A", 5), y=[1, 2, 1, 1, 1],
        hi=[1, 2, 3, 3, 3], cuts=[-0.8, 0.6])
    @test_throws "Forecasting steps after the fitted grid" brm_smc_update(update, later; stages=0)
end

# Outcomes arrive one table at a time, so the tables have unequal row counts
# where the empty fit's were equal (snag `prepare-the-firs-2a9a383d`).
arriving_outcomes_model(d) = @brm d begin
    u[1:2] .~ Normal.(0, 1)
    b = A * u
    xloc = xbase .+ b[1]
    x .~ Normal.(xloc, 1)
    zloc = zbase .+ b[2]
    z .~ Normal.(zloc, 1)
end

@testset "BRM SMC update brings the first rows of empty tables" begin
    arrived(m, n) = (; A=[1.0 0.0; 0.0 1.0], xbase=fill(0.1, m), x=[1.1, 0.4, 0.9][1:m],
        zbase=fill(-0.2, n), z=[-0.7, 0.5][1:n])
    empty_fit = brm_smc_fit(arriving_outcomes_model(arrived(0, 0)); rng=Xoshiro(61),
        particles=512, options)
    @test weighted_mean(empty_fit.state) ≈ zeros(2) atol=0.15
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    density(rk) = LogDensityProblems.logdensity_and_gradient(
        rk_logdensity_problem(rk; ad_backend=backend), [0.3, -0.4])
    fit = empty_fit
    for (m, n) in ((1, 0), (3, 2))
        fit = brm_smc_update(fit, arrived(m, n))
        value, gradient = density(fit.backend)
        fresh, slope = density(RKBRMI(arriving_outcomes_model(arrived(m, n))))
        @test value ≈ fresh rtol=1e-12
        @test gradient ≈ slope rtol=1e-10
        # Conjugate: each effect sees its own table's rows.
        d = arrived(m, n)
        @test weighted_mean(fit.state) ≈
            [sum(d.x .- 0.1) / (1 + m), sum(d.z .+ 0.2) / (1 + n)] atol=0.15
        @test weighted_variance(fit.state) ≈ [1 / (1 + m), 1 / (1 + n)] atol=0.15
    end
    # A stored update resumes from the empty template.
    partial = brm_smc_update(empty_fit, arrived(1, 0); stages=0)
    resumed = brm_smc_resume(RKBRMI(arriving_outcomes_model(arrived(0, 0))),
        roundtrip(brm_smc_checkpoint(partial)); data=arrived(1, 0))
    @test brm_smc_fit(resumed).state.positions == brm_smc_fit(partial).state.positions
end

# Rows that reach new categories give the density another type. The bridge and
# the moves must not be typed on it, or every such update compiles the sampler
# again (snag `time-full-histor-84dce609`).
rating_model(d) = @brm d begin
    mu ~ Normal(0, 1)
    eta = base .+ mu
    y .~ Ordinal.(Cumulative(), LogitLink(), eta, Ref(cuts))
end

@testset "BRM SMC updates on other density types share one sampler type" begin
    cuts = [-0.8, 0.6]
    rows(y) = (; base=fill(0.2, length(y)), y, cuts)
    # Posterior mean and variance by a sum over a fine grid.
    function exact(y)
        logistic(v) = 1 / (1 + exp(-v))
        grid = -8:0.001:8
        weight = map(grid) do mu
            below = (0.0, logistic(cuts[1] - 0.2 - mu), logistic(cuts[2] - 0.2 - mu), 1.0)
            exp(-mu^2 / 2) * prod(k -> below[k+1] - below[k], y)
        end
        center = sum(grid .* weight) / sum(weight)
        center, sum((grid .- center) .^ 2 .* weight) / sum(weight)
    end
    fit = brm_smc_fit(rating_model(rows([1])); rng=Xoshiro(71), particles=512, options)
    states = [fit.state]
    for y in ([1, 3], [1, 3, 3, 2])
        fit = brm_smc_update(fit, rows(y))
        push!(states, fit.state)
        center, spread = exact(y)
        @test weighted_mean(fit.state)[1] ≈ center atol=0.12
        @test weighted_variance(fit.state)[1] ≈ spread atol=0.12
    end
    @test allunique(typeof(state.target) for state in states)
    @test allequal(typeof(state) for state in states)
end

@testset "BRM SMC deterministic scan history" begin
    data = (; x=[1.0, 0.2, -0.3, 0.9], y=[0.7, 0.5, 0.2, 0.8])
    first_data = (; x=data.x[1:2], y=data.y[1:2])
    fit = brm_smc_fit(scan_model(first_data); rng=Xoshiro(41), particles=512, options)
    update = brm_smc_update(fit, data)
    design = accumulated_input(data.x, 1.0)
    precision = 1 + sum(abs2, design)
    @test weighted_mean(update.state)[1] ≈ sum(design .* data.y)/precision atol=0.08
    @test weighted_variance(update.state)[1] ≈ 1/precision atol=0.06
    fresh = brm_smc_fit(scan_model(data); rng=Xoshiro(42), particles=512, options)
    @test weighted_mean(fresh.state)[1] ≈ sum(design .* data.y)/precision atol=0.08
    @test weighted_variance(fresh.state)[1] ≈ 1/precision atol=0.06
end

@testset "BRM SMC checkpoint across fresh processes" begin
    mktempdir() do directory
        path = joinpath(directory, "checkpoint.jls")
        script = joinpath(@__DIR__, "smc_checkpoint_process.jl")
        project = @__DIR__
        for mode in ("write", "read")
            @test success(`$(Base.julia_cmd()) --startup-file=no --project=$project $script $mode $path`)
        end
    end
end
