# test/scan_vector_steps.jl — an observed `@scan` in a `@plate for` cell whose
# response holds a vector at each time, observed one law per margin.
#
# Run: julia --startup-file=no --project=test test/scan_vector_steps.jl
#
# `y::Vector{Vector{Vector{Float64}}}`: subjects, times, margins. The seed
# `y[i][1] .~ Normal.(mu .+ shift[i], 1)` and the steps
# `y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)` observe every margin of
# every entry under its own law. Both backends must give the analytic density
# and gradient at nonzero points with `mu` the only coordinate, the pointwise
# terms in (subject, time, margin) order, and the same density as each other.
# SBBRMI needs StanBlocks 0.2.91 (snag observed-scan-wi-31b56d0f). RKBRMI needs
# RKPPL 0.1.389 (snag rkppl-dotted-vec-b3dd4f99), which observes a vector entry
# per margin only when every seed and step is dotted; BRM's cell draws keep the
# law undotted, so the RK emitter dots them when the bound entries are vectors.
# A cell may also observe one indexed entry outside a scan (`y[i][1] .~ …`),
# which RKBRMI used to misread as a cell latent: SBBRMI needs StanBlocks 0.2.92
# for its pointwise terms (snag pointwise-likeli-481f9d83), RKBRMI needs RKPPL
# 0.1.391 (snag rkppl-plate-cell-d2ab1e85). Controls: the same scan over number
# entries, and the first entry of number entries.

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro

# Two subjects with three and two times; two margins at each time.
const PANEL = (;
    y=[[[0.1, 0.8], [-0.3, -0.2], [0.7, 1.1]], [[0.4, -0.5], [1.2, 0.1]]],
    shift=[[0.2, -0.1], [0.3, 0.6]],
)
const SCALAR_PANEL = (; y=[[0.1, -0.3, 0.7], [0.4, 1.2]])

vector_scan(data) = @brm data begin
    mu ~ Normal(0, 1)
    @plate for i in eachindex(y)
        @scan begin
            y[i][1] .~ Normal.(mu .+ shift[i], 1)
            for t in 2:length(y[i])
                y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
            end
        end
    end
end

scalar_scan(data) = @brm data begin
    mu ~ Normal(0, 1)
    @plate for i in eachindex(y)
        @scan begin
            y[i][1] ~ Normal(mu, 1)
            for t in 2:length(y[i])
                y[i][t] ~ Normal(mu + 0.2 * y[i][t - 1], 1)
            end
        end
    end
end

# The first entry alone, outside a scan.
first_entry(data) = @brm data begin
    mu ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i][1] .~ Normal.(mu .+ shift[i], 1)
    end
end

first_scalar(data) = @brm data begin
    mu ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i][1] ~ Normal(mu, 1)
    end
end

# Each observed entry minus its location at `mu = 0`, nested like the
# pointwise output: subject, time, margin.
innovations(::typeof(vector_scan), data) = [[t == 1 ? y[1] .- data.shift[i] : y[t] .- 0.2 .* y[t - 1]
    for t in eachindex(y)] for (i, y) in pairs(data.y)]
innovations(::typeof(scalar_scan), data) = [[t == 1 ? y[1] : y[t] - 0.2 * y[t - 1]
    for t in eachindex(y)] for y in data.y]
innovations(::typeof(first_entry), data) = [y[1] .- data.shift[i] for (i, y) in pairs(data.y)]
innovations(::typeof(first_scalar), data) = [[y[1]] for y in data.y]

flat(x) = x isa AbstractArray ? reduce(vcat, map(flat, x); init=Float64[]) : [x]
terms(x, mu) = x isa AbstractArray ? map(e -> terms(e, mu), x) : logpdf(Normal(), x - mu)
oracle(model, data, mu) = logpdf(Normal(), mu) + sum(flat(terms(innovations(model, data), mu)))
oracle_gradient(model, data, mu) = sum(flat(innovations(model, data)) .- mu) - mu

rk_main(brmi) = sprint(Base.show_unquoted, BRM._rk_emit_ast(BRM._brm_rk_plan(brmi)).main)

const POINTS = ([0.35], [-0.25], [0.0])

@stestset "SBBRMI: the analytic density and gradient" begin
    for (model, data) in ((vector_scan, PANEL), (first_entry, PANEL),
            (scalar_scan, SCALAR_PANEL), (first_scalar, SCALAR_PANEL))
        stan = consumer_stan(model(data), "scan-vector-steps-$(nameof(model))")
        @test BridgeStan.param_unc_names(stan.model) == ["mu"]
        for u in POINTS
            lp, gradient = BridgeStan.log_density_gradient(stan.model, u; propto=false)
            @test lp ≈ oracle(model, data, only(u)) atol=1e-12
            @test only(gradient) ≈ oracle_gradient(model, data, only(u)) atol=1e-12
        end
    end
end

@stestset "RKBRMI: the analytic density and gradient, and the same density as Stan" begin
    for (model, data) in ((vector_scan, PANEL), (first_entry, PANEL),
            (scalar_scan, SCALAR_PANEL), (first_scalar, SCALAR_PANEL))
        saved = deepcopy(data)
        backend, problem = consumer_problem(model(data))
        @test coordinate_names(backend.model.layout) == [:mu]
        stan = consumer_stan(model(data), "scan-vector-steps-rk-$(nameof(model))")
        for u in POINTS
            check_consumer_point(problem, u, v -> oracle(model, data, only(v)))
            check_consumer_stan(problem, stan, [:mu => "mu"], backend, u)
        end
        @test isequal(data, saved)
    end
end

# Vector entries are observed one law per margin: every seed and step dotted.
# Number entries keep the undotted law.
@stestset "RKBRMI: vector entries are observed per margin, number entries as written" begin
    main = rk_main(vector_scan(PANEL))
    @test occursin("(y[i])[1] .~ Normal.(mu .+ shift[i], 1)", main)
    @test occursin("(y[i])[t] .~ Normal.(mu .+ 0.2 .* (y[i])[t - 1], 1)", main)
    @test occursin("(y[i])[1] .~ Normal.(mu .+ shift[i], 1)", rk_main(first_entry(PANEL)))
    scalar = rk_main(scalar_scan(SCALAR_PANEL))
    @test occursin("(y[i])[1] ~ Normal(mu, 1)", scalar)
    @test !occursin(".~", scalar)
    entry = rk_main(first_scalar(SCALAR_PANEL))
    @test occursin("(y[i])[1] ~ Normal(mu, 1)", entry)
    @test !occursin(".~", entry)
end

# One entry observed on its own is an observation, not a cell latent. RKPPL's
# `:pointwise.y` holds one entry per subject: its margins for vector entries,
# one term for number entries (rkppl-use §13 "Some entries").
@stestset "RKBRMI: an entry observed outside a scan, one pointwise entry per subject" begin
    for (model, data) in ((first_entry, PANEL), (first_scalar, SCALAR_PANEL))
        backend = RKBRMI(model(data))
        query = prepare_query(backend.model, BRM.rk_bound_plan(backend), :pointwise)
        for u in POINTS
            expected = terms(innovations(model, data), only(u))
            pointwise = Base.invokelatest(query, u).y
            @test length(pointwise) == length(data.y)
            @test all(cell -> length(cell) == 1, pointwise)
            @test flat(pointwise) ≈ flat(expected) atol=1e-12
        end
    end
end

# RKPPL's `:pointwise.y` nests subject, time and margin; Stan's `y_likelihood`
# holds one term per subject and time, its margins summed.
@stestset "pointwise terms in subject, time, margin order" begin
    model, data = vector_scan, PANEL
    backend = RKBRMI(model(data))
    query = prepare_query(backend.model, BRM.rk_bound_plan(backend), :pointwise)
    stan = consumer_stan(model(data), "scan-vector-steps-pointwise")
    names = BridgeStan.param_names(stan.model; include_tp=true, include_gq=true)
    for u in POINTS
        expected = terms(innovations(model, data), only(u))
        pointwise = Base.invokelatest(query, u).y
        @test length(pointwise) == length(data.y)
        @test all(map((a, b) -> length(a) == length(b) && all(isapprox.(a, b; atol=1e-12)),
            pointwise, expected))
        draws = BridgeStan.param_constrain(stan.model, u; include_tp=true, include_gq=true,
            rng=BridgeStan.StanRNG(stan.model, 1))
        likelihood = [v for (n, v) in zip(names, draws) if startswith(n, "y_likelihood.")]
        @test likelihood ≈ [sum(step) for cell in expected for step in cell] atol=1e-12
        # One replayed draw per observed value, laid out like the data.
        generated = [v for (n, v) in zip(names, draws) if startswith(n, "y_gen.")]
        @test length(generated) == length(flat(data.y))
        @test all(isfinite, generated)
    end
    descriptor = brm_descriptor(SBBRMI(model(data); mod=@__MODULE__))
    @test brm_output(descriptor, :y; role=:pointwise_loglik).name === :y_likelihood
end

@stestset "RKBRMI: a joint law over vector entries is refused, naming the per-margin form" begin
    joint = @brm PANEL begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal.(mu .+ shift[i], 1)
                for t in 2:length(y[i])
                    y[i][t] ~ MvNormal(mu .+ 0.2 .* y[i][t - 1], [1.0 0.0; 0.0 1.0])
                end
            end
        end
    end
    @test_throws r"joint law `MvNormal`.*its own law, `\.~ Family\.\(…\)`" RKBRMI(joint)
end

# One entry observed on its own has one pointwise term per subject, its
# margins summed (StanBlocks 0.2.92, snag pointwise-likeli-481f9d83).
@stestset "SBBRMI: one entry observed outside a scan, one pointwise term per subject" begin
    for (model, data) in ((first_entry, PANEL), (first_scalar, SCALAR_PANEL))
        stan = consumer_stan(model(data), "scan-vector-steps-first-$(nameof(model))")
        names = BridgeStan.param_names(stan.model; include_tp=true, include_gq=true)
        for u in POINTS
            draws = BridgeStan.param_constrain(stan.model, u; include_tp=true,
                include_gq=true, rng=BridgeStan.StanRNG(stan.model, 1))
            likelihood = [v for (n, v) in zip(names, draws) if startswith(n, "y_likelihood.")]
            @test likelihood ≈ [sum(flat(cell)) for cell in terms(innovations(model, data), only(u))] atol=1e-12
        end
    end
end

# With `y` omitted the same block draws whole trajectories, each entry a
# vector sized like its law's arguments (StanBlocks 0.2.93, snag
# observed-scan-wi-fdb54a0b). Nothing is observed, so the program may have no
# unconstrained coordinate at all.
@stestset "SBBRMI: an omitted response with vector entries draws whole trajectories" begin
    omitted = (; shift=PANEL.shift, T=3)
    prior = @brm omitted begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[i][1] .~ Normal.(mu .+ shift[i], 1)
                for t in 2:T
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
    end
    stan = consumer_stan(prior, "scan-vector-steps-omitted")
    names = BridgeStan.param_names(stan.model; include_tp=true, include_gq=true)
    draws = BridgeStan.param_constrain(stan.model, zeros(BridgeStan.param_unc_num(stan.model));
        include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(stan.model, 1))
    # `mu`, then two subjects, three times, two margins, each a separate draw.
    @test names == ["mu"; ["y.$k" for k in 1:2 * 3 * 2]]
    @test all(isfinite, draws)
    @test allunique(draws[2:end])
end

# RKBRMI draws the omitted response too (RKPPL 0.2.171, snag
# leave-out-a-seri-3f610057). The data show no entry of `y`, so the program
# keeps the dots the cell was written with, and each entry takes its shape from
# its laws: one number, or one value per margin.
@stestset "RKBRMI: an omitted response is drawn with the entries its dotted laws give" begin
    series(data) = @brm data begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[i][1] .~ Normal.(mu .+ shift[i], 1)
                for t in 2:steps[i]
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
        ya .~ Normal.(mu, 1)
    end
    mu = 0.35
    for (shift, steps) in (([0.2, 0.3], [3, 2]), (PANEL.shift, [3, 2]),
            ([[0.2], [0.3, 0.6, -0.4]], [1, 4]))
        omitted = RKBRMI(series((; shift, steps, ya=[0.4, 0.1])))
        @test coordinate_names(omitted.model.layout) == [:mu]
        plan = BRM.rk_bound_plan(omitted)
        roles = authored_roles(plan)
        @test roles.observed == [:ya]
        @test roles.generated == [:y]
        # One stream in subject, time, margin order; each step reads the entry
        # just drawn.
        rng = Xoshiro(1)
        expected = map(shift, steps) do x, n
            entries = Any[rand.(Ref(rng), Normal.(mu .+ x, 1))]
            for t in 2:n
                push!(entries, rand.(Ref(rng), Normal.(mu .+ 0.2 .* last(entries), 1)))
            end
            entries
        end
        @test prepare_generated(plan)([mu], Xoshiro(1)).y == expected
    end
    # Completing the batch conditions on y, but still has no y values
    # from which to infer that each entry holds multiple margins.
    fit = RKBRMI(series((; shift=PANEL.shift, steps=[3, 2], ya=[0.4, 0.1])))
    batch = rk_generated_draws(fit, reshape([mu], 1, 1); seed=1)
    target = rk_generated_replay(fit, batch).backend
    completed = sprint(Base.show_unquoted, BRM._rk_emit_ast(target.plan).main)
    @test occursin("(y[i])[1] .~ Normal.(mu .+ shift[i], 1)", completed)
    @test occursin("(y[i])[t] .~ Normal.(mu .+ 0.2 .* (y[i])[t - 1], 1)", completed)

    # One entry of its own, outside a `@scan`: each cell holds that entry alone
    # (RKPPL 0.2.180, snag omitted-dotted-v-4a71c883).
    single(data) = @brm data begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            y[i][1] .~ Normal.(mu .+ shift[i], 1)
        end
        ya .~ Normal.(mu, 1)
    end
    for shift in ([0.2, 0.3], PANEL.shift, [[0.2], [0.3, 0.6, -0.4]])
        omitted = RKBRMI(single((; shift, ya=[0.4, 0.1])))
        plan = BRM.rk_bound_plan(omitted)
        roles = authored_roles(plan)
        @test roles.observed == [:ya]
        @test roles.generated == [:y]
        rng = Xoshiro(1)
        expected = [[rand.(Ref(rng), Normal.(mu .+ x, 1))] for x in shift]
        @test prepare_generated(plan)([mu], Xoshiro(1)).y == expected
    end
    # A series written without dots is emitted as written.
    numbers = @brm (; shift=[0.2, 0.3], T=3, ya=[0.4, 0.1]) begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[i][1] ~ Normal(mu + shift[i], 1)
                for t in 2:T
                    y[i][t] ~ Normal(mu + 0.2 * y[i][t - 1], 1)
                end
            end
        end
        ya .~ Normal.(mu, 1)
    end
    main = rk_main(numbers)
    @test occursin("(y[i])[1] ~ Normal(", main)
    @test occursin("(y[i])[t] ~ Normal(", main)
end
