# test/rk_mi_roles.jl — every `mi()` response states its completion, whether or
# not another statement reads the completed column, and ReactiveKernelsPPL's
# activity analysis (`authored_roles`) decides what the fit samples of it:
#
# - missing entries under a normalized law that no likelihood term reads are a
#   generated quantity, which `rk_generated_draws` draws from their law;
# - missing entries a likelihood term reads are sampler coordinates;
# - a non-centered completion (`RKBRMI(brmi; completions = :noncentered)`)
#   whose free entries would observe their density remainder keeps their law
#   when no likelihood term reads them, since that remainder is a likelihood
#   term and would make them parameters.
#
# The fit of an unread completion samples what the model on the observed rows
# alone samples: same coordinates, density and gradient, and the same Stan
# program through `brm_coordinate_transport`. Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_mi_roles.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro
using Serialization: serialize, deserialize

module RKMiRoles
using BayesianRegressionModels, Distributions

const X = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
const Z = [0.3, -0.2, 0.9, -0.7, 0.1, 0.5]
const OBSERVED = [1, 3, 4, 6]
const DF = (; x=X, z=Z, y=Union{Missing,Float64}[0.2, missing, -0.4, 0.9, missing, 0.7],
    v=Union{Missing,Float64}[1.2, missing, 0.4, 2.1, missing, 0.9])
const OBSERVED_DF = (; x=X[OBSERVED], z=Z[OBSERVED], y=Float64[0.2, -0.4, 0.9, 0.7],
    v=Float64[1.2, 0.4, 2.1, 0.9])

# Nothing reads the completed `y`.
unread(data) = @brm data begin
    sigma ~ Exponential(2)
    mu ~ 1 + x
    mi(y) .~ Normal.(mu, sigma)
end
# The same model on the observed rows.
observed(data) = @brm data begin
    sigma ~ Exponential(2)
    mu ~ 1 + x
    y .~ Normal.(mu, sigma)
end
# The location of `z` reads the completed `y`.
read(data) = @brm data begin
    sigma ~ Exponential(2)
    mu ~ 1 + x
    mi(y) .~ Normal.(mu, sigma)
    nu ~ 1 + y
    z .~ Normal.(nu, 0.5)
end
# A law that is no location-scale family: non-centered, its entries would
# observe their density remainder.
positive(data) = @brm data begin
    log(m) ~ 1 + x
    mi(v) .~ Gamma.(2.0, m ./ 2.0)
end
positive_observed(data) = @brm data begin
    log(m) ~ 1 + x
    v .~ Gamma.(2.0, m ./ 2.0)
end
positive_read(data) = @brm data begin
    log(m) ~ 1 + x
    mi(v) .~ Gamma.(2.0, m ./ 2.0)
    lv = log.(v)
    nu ~ 1 + lv
    z .~ Normal.(nu, 0.5)
end
paired(data) = @brm data begin
    mu ~ 1 + x
    mi(y) .~ Normal.(mu, 0.5)
    z .~ Normal.(mu, 0.5)
end
chained(data) = @brm data begin
    mu ~ 1 + x
    mi(v) .~ LogNormal.(mu, 0.5)
    lv = log.(v)
    mi(w) .~ Normal.(lv, 0.5)
end
end

const RMR = RKMiRoles
reverse_problem(rk) = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
completion_roots(names) = [n for n in names if startswith(string(n), "y.") || startswith(string(n), "v.")]

# The density and gradient of `rk` at points given by coordinate name equal
# those of `reference`, whose coordinates are the same names in any order.
function check_same_fit(rk, reference)
    names = coordinate_names(rk.model.layout)
    reference_names = coordinate_names(reference.model.layout)
    @test sort(names) == sort(reference_names)
    problem, expected = reverse_problem(rk), reverse_problem(reference)
    for scale in (0.0, 0.1, -0.25)
        byname = Dict(n => scale * i for (i, n) in enumerate(sort(names)))
        u = Float64[byname[n] for n in names]
        v = Float64[byname[n] for n in reference_names]
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        reference_value, reference_gradient =
            LogDensityProblems.logdensity_and_gradient(expected, v)
        @test value ≈ reference_value
        for (n, g) in zip(names, gradient)
            @test g ≈ reference_gradient[findfirst(==(n), reference_names)]
        end
    end
end

@stestset "an unread mi() response states its completion; RKPPL calls it generated" begin
    rk = RKBRMI(RMR.unread(RMR.DF))
    source = rkppl_source(rk)
    @test !occursin("@generate", source)
    @test occursin("y ~ brm_missing_covariate", source)
    roles = authored_roles(rk_bound_plan(rk))
    @test !isempty(completion_roots(roles.generated))
    @test isempty(completion_roots(roles.fitted))
    @test !any(n -> startswith(string(n), "y."), coordinate_names(rk.model.layout))
    # The fit is the model on the observed rows.
    check_same_fit(rk, RKBRMI(RMR.observed(RMR.OBSERVED_DF)))
    # The generated query draws the missing entries from their law.
    U = 0.3 .* randn(Xoshiro(4), rk.model.layout.total, 4)
    @test_throws "is a generated quantity" rk_draw_values(rk, U, (:y,))
    batch = rk_generated_draws(rk, U; seed=3)
    # RKPPL returns a generated call that samples as the record of its draws:
    # the missing entries, one per missing row in row order.
    y = rk_draw_values(rk, batch, (:y,)).y
    missing_rows = setdiff(eachindex(RMR.X), RMR.OBSERVED)
    for k in axes(U, 2)
        @test keys(y[k]) == (:y_mis,)
        @test length(y[k].y_mis) == length(missing_rows)
        @test all(isfinite, y[k].y_mis)
    end
    @test allunique(first(y[k].y_mis) for k in axes(U, 2))
    @test rk_draw_values(rk, rk_generated_draws(rk, U; seed=3), (:y,)).y == y
    @test rk_draw_values(rk, rk_generated_draws(rk, U; seed=5), (:y,)).y != y
    expected = copy(y[1].y_mis)
    y[1].y_mis[1] = NaN
    @test rk_draw_values(rk, batch, (:y,)).y[1].y_mis == expected
end

@stestset "a completion a likelihood term reads is sampled" begin
    rk = RKBRMI(RMR.read(RMR.DF))
    roles = authored_roles(rk_bound_plan(rk))
    @test !isempty(completion_roots(roles.fitted))
    @test isempty(completion_roots(roles.generated))
    @test count(n -> startswith(string(n), "y."), coordinate_names(rk.model.layout)) == 2
end

@stestset "a non-centered completion no likelihood term reads keeps its law" begin
    centred = RKBRMI(RMR.positive(RMR.DF))
    rk = RKBRMI(RMR.positive(RMR.DF); completions=:noncentered)
    @test rkppl_source(rk) == rkppl_source(centred)
    @test BRM._rk_completion_mode(rk.plan) === :centered
    roles = authored_roles(rk_bound_plan(rk))
    @test !isempty(completion_roots(roles.generated))
    @test isempty(completion_roots(roles.fitted))
    check_same_fit(rk, RKBRMI(RMR.positive_observed(RMR.OBSERVED_DF)))
    U = 0.3 .* randn(Xoshiro(6), rk.model.layout.total, 3)
    v = rk_draw_values(rk, rk_generated_draws(rk, U; seed=2), (:v,)).v
    @test all(k -> all(>(0), v[k].y_mis), axes(U, 2))
    # Read by a likelihood term, the same completion is sampled non-centered.
    fitted = RKBRMI(RMR.positive_read(RMR.DF); completions=:noncentered)
    @test BRM._rk_completion_mode(fitted.plan) === :noncentered
    @test !isempty(completion_roots(authored_roles(rk_bound_plan(fitted)).fitted))
    # A replay keeps the fit's parametrization.
    replay = reprocess(rk, RMR.DF)
    @test coordinate_names(replay.model.layout) == coordinate_names(rk.model.layout)
    @test rkppl_source(replay) == rkppl_source(rk)
end

@stestset "a predictor split keeps the chosen non-centered completion" begin
    # The likelihood uses the completed v. The omitted ynew requires a
    # separate population block for future. Splitting the block must not
    # read the caller's selection of completion names a second time.
    brmi = @brm RMR.DF begin
        log(m) ~ 1 + x
        mi(v) .~ Gamma.(2.0, m ./ 2.0)
        lv = log.(v)
        nu ~ 1 + lv
        future ~ 1 + x
        z .~ Normal.(nu, 0.5)
        ynew .~ Normal.(future, 1.0)
    end
    fit = RKBRMI(brmi; completions=Iterators.Stateful([:v]))
    reference = RKBRMI(brmi; completions=(:v,))
    @test BRM._rk_regression(fit.plan).inactive == Set([:future])
    @test rkppl_source(fit) == rkppl_source(reference)
    for model in (fit, RKBRMI(brmi, brm_fitted_state(fit)))
        roles = authored_roles(rk_bound_plan(model))
        @test Symbol("v.z_mis") in roles.fitted
        @test :ynew in roles.generated
        @test coordinate_names(model.model.layout) == coordinate_names(reference.model.layout)
    end
end

const RMR_FOLDER = joinpath(tempdir(), "brm-rk-mi-roles")
@stestset "an unread completion's fit is Stan's through the coordinate transport" begin
    brmi = RMR.unread(RMR.DF)
    rk = RKBRMI(brmi)
    problem = reverse_problem(rk)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    mkpath(RMR_FOLDER)
    code = StanBlocks.stan_code(sb)
    stan = StanBlocks.stan_instantiate(sb;
        path=joinpath(RMR_FOLDER, "unread_" * string(hash(code); base=16) * ".stan"))
    names = String.(BridgeStan.param_unc_names(stan.model))
    t = brm_coordinate_transport(rk, sb, names)
    @test LogDensityProblems.dimension(problem) == length(names) == length(t)
    rng = Xoshiro(29)
    for _ in 1:3
        u = 0.3 .* randn(rng, length(names))
        stan_u = brm_rk_point_to_stan(t, u)
        @test brm_stan_point_to_rk(t, stan_u) ≈ u atol=1e-12 rtol=1e-12
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model, stan_u;
            propto=false, jacobian=true)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test value ≈ brm_stan_logdensity_to_rk(t, u, stan_value) atol=1e-10 rtol=1e-11
        @test gradient ≈ brm_stan_gradient_to_rk(t, u, stan_gradient) atol=1e-9 rtol=1e-10
    end
end

# Through 0.3.15 an `mi()` response that nothing read was stated as its observed
# rows under the response's own name. A state stored then is this fit's: its
# program is this one without the unfitted completion, the rows named `y` where
# this one names them `y_obs`. The statements are those 0.3.15 stored for
# `RMR.unread(RMR.DF)`.
@stestset "a state stored before the completion was stated is the same fit" begin
    model = RMR.unread(RMR.DF)
    state = brm_fitted_state(RKBRMI(model))
    earlier_statements = [
        "statement: y = brm_covariate_observed(y_raw, y_present)",
        "statement: Jobs_y = brm_covariate_observed_rows(y_present)",
        "statement: X_mu = hcat(ones(length(x)), x)",
        "statement: pop_mu ~ brm_population_effects(X_mu, 2, 0.0, 1.0)",
        "statement: mu = pop_mu",
        "statement: sigma ~ Exponential(2.0)",
        "statement: y .~ Normal.(mu[Jobs_y], sigma)",
    ]
    later = ("brm_covariate_missing_rows", "brm_covariate_geometry",
        "brm_completed_covariate", "brm_missing_covariate")
    definitions = filter(line -> startswith(line, "definition: ") &&
        !any(name -> occursin(name * "(", line), later), state.program)
    @test length(definitions) == 3
    earlier = vcat(definitions, earlier_statements)
    @test length(earlier) < length(state.program)
    restored = RKBRMI(model, BRM._rk_with_fitted_program(state, earlier))
    @test coordinate_names(restored.model.layout) == state.coordinates
    @test brm_fitted_state(restored).program == state.program
    # The same lines with another prior are another fit.
    other = replace.(earlier, "Exponential(2.0)" => "Exponential(3.0)")
    @test other != earlier
    @test_throws "program" RKBRMI(model, BRM._rk_with_fitted_program(state, other))
    # A completion the fit samples keeps its rows' name: no program of it read `y`.
    sampled = RMR.read(RMR.DF)
    sampled_state = brm_fitted_state(RKBRMI(sampled))
    renamed = replace.(sampled_state.program, r"\by_obs\b" => "y")
    @test renamed != sampled_state.program
    @test_throws "program" RKBRMI(sampled, BRM._rk_with_fitted_program(sampled_state, renamed))
end

@stestset "a saved fit keeps z omitted beside mi(y)" begin
    function stored(rk)
        io = IOBuffer()
        serialize(io, brm_fitted_state(rk))
        deserialize(seekstart(io))
    end
    data = (; x=RMR.X, y=RMR.DF.y)
    dense = merge(data, (; z=[0.1, 0.4, -0.3, 0.9, 0.6, 1.1]))
    full = RKBRMI(RMR.paired(dense))
    fit = RKBRMI(RMR.paired(data))
    names = coordinate_names(fit.model.layout)
    @test length(names) == 2
    measured = sum(logpdf(Normal(0.0, 0.5), y) for y in skipmissing(data.y))
    total = measured + sum(logpdf.(Normal(0.0, 0.5), dense.z))
    # Both likelihoods share the same coordinates. A layout check alone
    # cannot tell whether the new z values were added to the likelihood.
    function check(rk, expected, omitted)
        roles = authored_roles(rk_bound_plan(rk))
        @test coordinate_names(rk.model.layout) == names
        @test (:z in roles.generated) == omitted
        @test haskey(rk_bound_data(rk), :z) == !omitted
        @test :y in roles.generated
        score = BRM._rk_likelihood_reader(rk)(zeros(length(names)))
        @test score ≈ expected atol=1e-12 rtol=1e-12
    end
    state = stored(fit)
    check(fit, measured, true)
    check(reprocess(fit, dense), measured, true)
    check(full, total, false)
    saved = RKBRMI(RMR.paired(dense), state)
    check(saved, measured, true)
    again = stored(saved)
    @test again.columns == state.columns
    @test again.fits == state.fits
    changed = merge(dense, (; z=fill(4.0, length(data.x))))
    check(RKBRMI(RMR.paired(changed), again), measured, true)
    @test !haskey(rk_design_binder(saved)(changed), :z)
    prediction = RKBRMI(RMR.paired(data), stored(full))
    check(RKBRMI(RMR.paired(dense), stored(prediction)), total, false)
end

@stestset "two completed responses use their own observed and missing rows" begin
    data = (; x=[-1.0, -0.5, 0.0, 0.5, 1.0],
        v=Union{Missing,Float64}[exp(1.0), missing, exp(-0.4), exp(-0.8), 2.0],
        w=Union{Missing,Float64}[missing, 1.0, 0.4, missing, 1.1])
    fit = RKBRMI(RMR.chained(data))
    roles = authored_roles(rk_bound_plan(fit))
    @test Symbol("v.y_mis") in roles.fitted
    @test Symbol("w.y_mis") in roles.generated
    @test fit.model.layout.total == 3
    # At zero the missing v is exp(0). Only rows 2, 3 and 5 of w are observed.
    U = zeros(3, 2)
    target = sum(logpdf(LogNormal(0.0, 0.5), v) for v in skipmissing(data.v)) +
        sum(logpdf(Normal(log(coalesce(data.v[j], 1.0)), 0.5), data.w[j]) for j in (2, 3, 5))
    @test BRM._rk_likelihood_reader(fit)(U[:, 1]) ≈ target
    function missing_draws(rk)
        batch = rk_generated_draws(rk, U; seed=82)
        [d.y_mis for d in rk_draw_values(rk, batch, (:w,)).w]
    end
    # Move only the means of the missing w rows. At a fixed seed the
    # draws must follow both changes in their original row order.
    changed = copy(data.v)
    changed[1] = exp(1.3)
    changed[4] = exp(-1.5)
    a = missing_draws(fit)
    b = missing_draws(RKBRMI(RMR.chained(merge(data, (; v=changed)))))
    @test length(a) == length(b) == size(U, 2)
    for i in eachindex(a)
        @test b[i] - a[i] ≈ [0.3, -0.7]
    end
end
