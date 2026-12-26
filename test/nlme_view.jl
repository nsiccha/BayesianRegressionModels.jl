# brm_nlme_view: the θ / Ω / σ / η_i partition of an RK-lowered population model.
#
# The partition is checked against the executable model, not only against its
# own bookkeeping: perturbing one subject's block must change the pointwise
# densities of exactly that subject's rows, and nothing else.
#
# RUN: julia --project=test test/nlme_view.jl [testset-filter...]
#
# Give every filter you need to one process: a set takes seconds after another has
# compiled its model, and 4 to 9 minutes as the first of a process. Groups:
#   the view alone             "partition of" "within-subject covariate" "full RK point"
#                              "refused by name" "named in the refusal" "parent labels"
#   subject values, gradients  "match an oracle" "zero unconstrained point"
#                              "one subject value" "three-margin" "flat-row"
#   which responses count      "only observed responses" "does not observe"
#                              "generated cell response" "inline gather"
#   joined and imputed rows    "ragged-join" "grouped observation" "completed covariate"
#   single-level factors       "single-level"
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))

@stestset "partition of a correlated two-parameter population model" begin
    backend = RKBRMI(nlme_pk(NLME_DATA))
    view = brm_nlme_view(backend)
    n = length(view.levels)
    @test view.group === :subject
    @test n == 4
    @test sort(string.(view.levels)) == ["s1", "s2", "s3", "s4"]
    @test length(view.coordinates) == length(view.role) == length(view.subject)
    @test all(!=(:unclaimed), view.role)
    @test count(==(:population), view.role) == 3
    @test count(==(:scalar), view.role) == 1
    @test count(==(:subject_scale), view.role) == 2
    @test count(==(:subject_correlation), view.role) == 1
    @test count(==(:subject_effect), view.role) == 2n
    @test all(length.(view.subject_coordinates) .== 2)
    # Each subject coordinate is claimed by exactly one subject, in its block.
    for (i, block) in enumerate(view.subject_coordinates), c in block
        @test view.subject[c] == i
    end
    @test sort(reduce(vcat, view.subject_coordinates)) ==
        findall(r -> r === :subject_effect, view.role)
    @test [(m.predictor, m.coefficient) for m in view.block_margins] ==
        [(:CL, :Intercept), (:V, :Intercept)]
    # The subject-constant weight column also shifts through CL's random
    # intercept, even without a random weight slope.
    @test Set((r.predictor, r.coefficient) for r in view.mu_references) ==
        Set([(:CL, :Intercept), (:CL, :wt), (:V, :Intercept)])
    @test only(r.design for r in view.mu_references if r.coefficient === :wt) ==
        [0.1, -0.3, 0.6, -0.8]
    for ref in view.mu_references
        @test ref.link === :log
        @test view.role[ref.population] === :population
        @test view.block_margins[ref.subject].predictor === ref.predictor
    end
    # Rows partition the observation axis by subject label.
    @test sort(reduce(vcat, view.rows)) == collect(eachindex(NLME_DATA.y))
    for (i, rows) in enumerate(view.rows)
        @test all(r -> NLME_DATA.subject[r] == string(view.levels[i]), rows)
    end
end

@stestset "a within-subject covariate cannot shift through a random intercept" begin
    data = merge(NLME_DATA, (; wt=[i == 4 ? 0.25 : w for (i, w) in enumerate(NLME_DATA.wt)]))
    view = brm_nlme_view(RKBRMI(nlme_pk(data)))
    @test Set((r.predictor, r.coefficient) for r in view.mu_references) ==
        Set([(:CL, :Intercept), (:V, :Intercept)])

    brmi = @brm data begin
        sigma ~ Exponential(1)
        log(CL) ~ 1 + wt + (1 + wt | pk | subject)
        log(V) ~ 1 + (1 | pk | subject)
        m = dose ./ V .* exp.(-CL ./ V .* t)
        y .~ Normal.(m, sigma)
    end
    slope_view = brm_nlme_view(RKBRMI(brmi))
    slope = only(r for r in slope_view.mu_references if r.coefficient === :wt)
    @test slope_view.block_margins[slope.subject].coefficient === :wt
    @test all(==(1.0), slope.design)
    model = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    θ = fill(0.1, length(model.theta))
    σ = fill(-1.0, length(model.sigma))
    H = zeros(length(model.view.block_margins), length(model.view.levels))
    shifted_θ = copy(θ)
    shifted_θ[findfirst(==(slope.population), model.theta)] += 0.3
    shifted_H = copy(H)
    shifted_H[slope.subject, :] .-= 0.3
    @test brm_nlme_loglikelihoods(model, shifted_θ, σ, shifted_H) ≈
        brm_nlme_loglikelihoods(model, θ, σ, H) rtol=1e-12
end

@stestset "a subject block moves exactly that subject's densities" begin
    backend = RKBRMI(nlme_pk(NLME_DATA))
    view = brm_nlme_view(backend)
    query = pointwise_query(backend)
    u0 = fill(0.05, length(view.coordinates))
    base = Base.invokelatest(query, u0).y
    @test length(base) == length(NLME_DATA.y)
    for (i, block) in enumerate(view.subject_coordinates)
        u = copy(u0)
        u[block] .+= [0.4, -0.3]
        moved = Base.invokelatest(query, u).y
        changed = findall(.!isapprox.(moved, base; atol=0, rtol=1e-12))
        @test sort(changed) == sort(view.rows[i])
    end
    # A population coordinate reaches every row.
    pop = first(r.population for r in view.mu_references)
    u = copy(u0); u[pop] += 0.3
    moved = Base.invokelatest(query, u).y
    @test all(.!isapprox.(moved, base; atol=0, rtol=1e-12))
end

@stestset "an @plate population-PK cell has the same NLME reading" begin
    backend = RKBRMI(nlme_plate_pk(NLME_PLATE_DATA))
    view = brm_nlme_view(backend)
    @test length(view.levels) == 3
    @test count(==(:population), view.role) == 3
    @test count(==(:scalar), view.role) == 1
    @test count(r -> r === :subject_scale || r === :subject_correlation, view.role) == 3
    @test all(length.(view.subject_coordinates) .== 2)
    @test Set((r.predictor, r.coefficient) for r in view.mu_references) ==
        Set([(:log_CL, :Intercept), (:log_CL, :weight), (:log_V, :Intercept)])
    @test only(r.design for r in view.mu_references if r.coefficient === :weight) ==
        NLME_PLATE_DATA.weight
    # The in-cell observation keeps one density array per subject; a subject
    # block moves exactly its own array.
    query = pointwise_query(backend)
    u0 = fill(0.05, length(view.coordinates))
    base = Base.invokelatest(query, u0).dv
    @test length.(base) == length.(NLME_PLATE_DATA.dv)
    for (i, block) in enumerate(view.subject_coordinates)
        u = copy(u0)
        u[block] .+= [0.4, -0.3]
        moved = Base.invokelatest(query, u).dv
        changed = findall(k -> !isapprox(moved[k], base[k]; atol=0, rtol=1e-12),
            eachindex(base))
        @test changed == view.rows[i]
    end
end

@stestset "legacy closure kernel cells retain the NLME subject reading" begin
    legacy = RKBRMI(nlme_kernel_pk(NLME_PLATE_DATA))
    plate = RKBRMI(nlme_plate_pk(NLME_PLATE_DATA))
    @test legacy.plan isa BRM._RKValuePlan
    @test plate.plan isa BRM._RKValuePlan
    old_view = brm_nlme_view(legacy)
    new_view = brm_nlme_view(plate)
    @test old_view.coordinates == new_view.coordinates
    @test old_view.role == new_view.role
    @test old_view.subject_coordinates == new_view.subject_coordinates
    @test old_view.rows == new_view.rows

    old_model = brm_nlme_model(legacy; ad_backend=NLME_AD)
    new_model = brm_nlme_model(plate; ad_backend=NLME_AD)
    named = Dict(Symbol("pop_log_CL.beta_pop.1") => 0.2,
        Symbol("pop_log_CL.beta_pop.2") => 0.1, :log_V_Intercept => 1.6)
    θ = [named[c] for c in old_view.coordinates[old_model.theta]]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    # The next set compares the closure's gradient with the written-out one.
    @test brm_nlme_loglikelihoods(old_model, θ, σ, H) ≈
        brm_nlme_loglikelihoods(new_model, θ, σ, H) rtol=1e-12
    for i in eachindex(old_view.levels)
        @test brm_nlme_loglikelihood(old_model, i, θ, σ, H[:, i]) ≈
            brm_nlme_loglikelihood(new_model, i, θ, σ, H[:, i]) rtol=1e-12
    end
end

@stestset "a prior only a generated cell response reads owns no NLME coordinate" begin
    # `c` reaches only `z`, which binds no data column. The Stan route
    # forward-simulates both. RKPPL keeps the prior as a generated draw.
    # The fitted partition, records and subject likelihoods therefore match
    # the model without those declarations.
    plate = @brm NLME_PLATE_DATA begin
        sigma ~ Exponential(1)
        c ~ Normal(-1.0, 1.0; upper=0.0)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        @plate for i in eachindex(log_CL)
            CL = exp(log_CL[i])
            Vc = exp(log_V[i])
            pred[i] = dose[i] / Vc .* exp.(-(CL / Vc) .* t[i])
            dv[i] ~ normal(pred[i], sigma)
            z[i] ~ normal(log.(pred[i]) .+ c, 1.0)
        end
    end
    closure = @brm NLME_PLATE_DATA begin
        sigma ~ Exponential(1)
        c ~ Normal(-1.0, 1.0; upper=0.0)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        pred ~ kernel(t, dose, dv, z, log_CL, log_V) do ts, d, y, zz, lCL, lV
            CL = exp(lCL)
            Vc = exp(lV)
            p = d / Vc .* exp.(-(CL / Vc) .* ts)
            y ~ normal(p, sigma)
            zz ~ normal(log.(p) .+ c, 1.0)
            p
        end
    end
    twin = RKBRMI(nlme_plate_pk(NLME_PLATE_DATA))
    twin_view = brm_nlme_view(twin)
    named = Dict(Symbol("pop_log_CL.beta_pop.1") => 0.2,
        Symbol("pop_log_CL.beta_pop.2") => 0.1, :log_V_Intercept => 1.6)
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    for brmi in (plate, closure)
        backend = RKBRMI(brmi)
        @test coordinate_names(backend.model.layout) == coordinate_names(twin.model.layout)
        @test :c in authored_roles(rk_bound_plan(backend)).generated
        @test isequal(BRM._rk_coordinate_records(backend),
            BRM._rk_coordinate_records(twin))
        view = brm_nlme_view(backend)
        @test view.coordinates == twin_view.coordinates
        @test view.role == twin_view.role
        @test view.subject_coordinates == twin_view.subject_coordinates
        @test view.rows == twin_view.rows
        m = brm_nlme_model(backend; ad_backend=NLME_AD)
        θ = [named[c] for c in view.coordinates[m.theta]]
        values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
        @test values ≈ plate_pk_oracle(m, θ, σ, H) rtol=1e-12
        @test G ≈ plate_pk_oracle_gradients(m, θ, σ, H) rtol=1e-10
    end
end

@stestset "shared HSGP and imputed coordinates can be estimated or fixed" begin
    data = (;
        subject=["a", "b", "c", "d"],
        t=[-0.8, -0.3, 0.25, 0.9],
        w=Union{Missing,Float64}[0.2, missing, -0.4, missing],
        y=[0.1, -0.25, 0.4, 0.8])
    brmi = @brm data begin
        mi(w) .~ Normal.(0, 1)
        sigma ~ Exponential(1)
        mu ~ 1 + w + hsgp(t; k=3, domain=(-1.0, 1.0)) + (1 | subject)
        y .~ Normal.(mu, sigma)
    end
    backend = RKBRMI(brmi)
    view = brm_nlme_view(backend)
    smooth = findall(n -> occursin(".beta_raw.", String(n)) ||
        occursin(".rho_iso", String(n)) || occursin(".sigma", String(n)),
        view.coordinates)
    completed = findall(n -> startswith(String(n), "w.y_mis."), view.coordinates)
    @test !isempty(smooth) && !isempty(completed)
    @test all(i -> view.role[i] === :shared_latent, vcat(smooth, completed))
    @test all(length.(view.subject_coordinates) .== 1)

    fixed = zeros(length(view.coordinates))
    fixed[first(completed)] = 0.7
    beta = first(filter(n -> occursin(".beta_raw.", String(n)), view.coordinates))
    fixed[findfirst(==(beta), view.coordinates)] = 0.6
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    shared = findall(==(:shared_latent), view.role)
    @test all(i -> i in m.theta, shared)
    @test length(m.theta) == count(==(:population), view.role) + length(shared)
    θ = fill(0.3, length(m.theta))
    for i in shared
        θ[findfirst(==(i), m.theta)] = fixed[i]
    end
    σ = zeros(length(m.sigma))
    H = zeros(1, length(view.levels))
    u = BRM._brm_nlme_point(m, θ, σ, H)
    @test u[completed] == fixed[completed]
    values = brm_nlme_loglikelihoods(m, θ, σ, H)
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
    @test all(isfinite, values)
    no_smooth = copy(u)
    no_smooth[findfirst(==(beta), view.coordinates)] = 0.0
    @test Base.invokelatest(likelihood_query(backend), no_smooth) != sum(values)
    changed = copy(u)
    changed[first(completed)] = -0.5
    @test Base.invokelatest(likelihood_query(backend), changed) != sum(values)
    for i in (first(completed), findfirst(==(beta), view.coordinates))
        moved = copy(θ)
        moved[findfirst(==(i), m.theta)] += 0.2
        @test sum(brm_nlme_loglikelihoods(m, moved, σ, H)) != sum(values)
    end
    fixed_model = brm_nlme_model(backend; ad_backend=NLME_AD, shared_point=fixed)
    @test isempty(intersect(shared, fixed_model.theta))
    fixed_θ = [θ[findfirst(==(i), m.theta)] for i in fixed_model.theta]
    @test brm_nlme_loglikelihoods(fixed_model, fixed_θ, σ, H) ≈ values rtol=1e-12
end

@stestset "an event-axis HSGP is an estimable shared population term" begin
    data = (; subject=["a", "b", "c"],
        event_subject=["a", "a", "b", "c", "c"],
        event_x=[-0.8, -0.2, 0.1, 0.5, 0.9],
        y=[[0.2, 0.4], [-0.1], [0.1, 0.5]])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + (1 | subject)
        event_effect ~ 0 + hsgp(event_x; k=3, domain=(-1.0, 1.0))
        length_scale(:, hsgp(event_x)) ~ LogNormal(0, 1)
        sd(:, hsgp(event_x)) ~ LogNormal(0, 1)
        events = groups(event_subject => subject)
        @plate for i in eachindex(mu)
            loc[i] = mu[i] .+ event_effect[events[i]]
            y[i] ~ normal(loc[i], sigma)
        end
    end
    backend = RKBRMI(brmi)
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    shared = findall(==(:shared_latent), m.view.role)
    @test !isempty(shared)
    @test all(i -> i in m.theta, shared)
    θ = zeros(length(m.theta))
    σ = zeros(length(m.sigma))
    H = zeros(length(m.view.block_margins), length(m.view.levels))
    values = brm_nlme_loglikelihoods(m, θ, σ, H)
    @test all(isfinite, values)
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend),
        BRM._brm_nlme_point(m, θ, σ, H)) rtol=1e-12
    beta = only(i for i in shared if occursin(".beta_raw.1", String(m.view.coordinates[i])))
    moved = copy(θ)
    moved[findfirst(==(beta), m.theta)] = 0.5
    changed = brm_nlme_loglikelihoods(m, moved, σ, H)
    @test changed != values
    @test sum(changed) ≈ Base.invokelatest(likelihood_query(backend),
        BRM._brm_nlme_point(m, moved, σ, H)) rtol=1e-12
end

module NLMEPublicSharedProvider
using BayesianRegressionModels, Distributions
import BayesianRegressionModels: _rk_submodel_rhs!

function shifted end
function _rk_submodel_rhs!(definitions, statements, data, bindings,
        target::Symbol, ::typeof(shifted), rhs)
    x = only(getargs(rhs))
    key = Symbol(target, :_source_x)
    data[key] = copy(parent(parent(x)))
    source = Symbol(target, :_source)
    push!(definitions, :($source(x) = begin
        offset ~ Normal(0, 1)
        return x .+ offset
    end))
    push!(statements, :($target ~ $source($key)))
    :done
end

build(data) = @brm data begin
    loc ~ shifted(x)
    mu ~ 1 + (1 | subject)
    y .~ Normal.(mu + loc, 1)
end
end

@stestset "submodel coordinates stay fixed at a full RK point" begin
    data = (; subject=["a", "b", "c"], x=[-0.3, 0.2, 0.7],
        y=[0.1, -0.2, 0.4])
    backend = RKBRMI(NLMEPublicSharedProvider.build(data))
    view = brm_nlme_view(backend)
    provider = findall(n -> startswith(String(n), "loc."), view.coordinates)
    @test length(provider) == 1
    @test all(i -> view.role[i] === :shared_latent, provider)
    fixed = zeros(length(view.coordinates))
    fixed[only(provider)] = 0.4
    m = brm_nlme_model(backend; ad_backend=NLME_AD, shared_point=fixed)
    u = BRM._brm_nlme_point(m, zeros(length(m.theta)), zeros(length(m.sigma)),
        zeros(1, length(view.levels)))
    @test u[only(provider)] == 0.4
    @test sum(brm_nlme_loglikelihoods(m, zeros(length(m.theta)),
        zeros(length(m.sigma)), zeros(1, length(view.levels)))) ≈
        Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
end

@stestset "a subject plate cell differentiates estimated HSGP coordinates" begin
    data = (; subject=["a", "b", "c"], t=[-0.8, 0.1, 0.7],
        y=[0.2, -0.1, 0.5])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + hsgp(t; k=3, domain=(-1.0, 1.0)) + (1 | subject)
        @plate for i in eachindex(mu)
            loc[i] = mu[i]
            y[i] ~ normal(loc[i], sigma)
        end
    end
    backend = RKBRMI(brmi)
    view = brm_nlme_view(backend)
    fixed = zeros(length(view.coordinates))
    beta = first(findall(n -> occursin(".beta_raw.", String(n)), view.coordinates))
    fixed[beta] = 0.4
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test m.cell_query !== nothing
    θ = fill(0.25, length(m.theta))
    θ[findfirst(==(beta), m.theta)] = fixed[beta]
    σ = fill(log(0.8), length(m.sigma))
    H = reshape([0.1, -0.2, 0.3], 1, :)
    values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    value, gradient = brm_nlme_loglikelihood_and_gradient(m, 2, θ, σ, H[:, 2])
    @test value ≈ values[2] rtol=1e-12
    @test gradient ≈ G[:, 2] rtol=1e-10
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend),
        BRM._brm_nlme_point(m, θ, σ, H)) rtol=1e-12
end

@stestset "models without an NLME reading are refused by name" begin
    no_ranef = @brm NLME_DATA begin
        sigma ~ Exponential(1)
        mu ~ 1 + wt
        y .~ Normal.(mu, sigma)
    end
    err = try brm_nlme_view(RKBRMI(no_ranef)); nothing catch e; e end
    @test err isa BRMNLMEViewError
    @test occursin("no subject-level random effects", err.message)
    # It names the way to give the units, a grouping column (cell latents and
    # grouped terms with no block: test/nlme_cell_latents.jl, nlme_grouped_hsgp.jl).
    @test occursin("`subject_group = :g`", err.message)
    # The column must be one the model reads: this model never reads `subject`.
    @test_throws "subject_group `subject` is not a grouping column" brm_nlme_view(
        RKBRMI(no_ranef); subject_group=:subject)

    crossed_data = (; NLME_DATA..., site=repeat(["a", "b"], 7)[1:13])
    crossed = @brm crossed_data begin
        sigma ~ Exponential(1)
        mu ~ 1 + wt + (1 | subject) + (1 | site)
        y .~ Normal.(mu, sigma)
    end
    err = try brm_nlme_view(RKBRMI(crossed)); nothing catch e; e end
    @test err isa BRMNLMEViewError
    @test occursin("2 grouping columns", err.message)
end

@stestset "an uncovered declaration is named in the refusal" begin
    # The refusal used to blame `mm(...)` for any coordinate without a record
    # (snag brm-svi-fit-refu-be4efadf); it names the owning declarations.
    data = (; subject=repeat(["a", "b", "c"], 4), x=collect(range(-0.9, 0.9; length=12)),
        y=[0.1, -0.25, 0.4, 0.8, 0.3, -0.1, 0.2, 0.5, -0.4, 0.0, 0.6, -0.2])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + s(x) + (1 | subject)
        y .~ Normal.(mu, sigma)
    end
    err = try brm_nlme_view(RKBRMI(brmi)); nothing catch e; e end
    @test err isa BRMNLMEViewError
    msg = err.message
    roots = strip.(split(match(r"coordinate\(s\) of (.*?) are not covered", msg)[1], ", "), '`')
    coordinates = split(match(r"inventory: (.*?)\. The view reads", msg)[1], ", ")
    @test !isempty(coordinates)
    @test Set(first.(split.(coordinates, '.'))) == Set(roots)
    @test !occursin("must use a plain", msg)
end

@stestset "lockstep per-subject log-likelihoods and gradients match an oracle" begin
    backend = RKBRMI(nlme_plate_pk(NLME_PLATE_DATA))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    n = length(m.view.levels)
    @test m.eta_blocks == [2]
    @test length(m.theta) == 3 && length(m.sigma) == 1
    θ = [0.4, -0.7, 0.2][sortperm(m.view.coordinates[m.theta])]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    # σ is the unconstrained residual scale: exp(σ) is the constrained sigma.
    u = BRM._brm_nlme_point(m, θ, σ, H)
    @test constrain(backend.model.layout, u).sigma ≈ exp(only(σ))
    values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test values ≈ plate_pk_oracle(m, θ, σ, H) rtol=1e-12
    @test brm_nlme_loglikelihoods(m, θ, σ, H) == values
    # Attribution is complete: subjects sum to the model's whole likelihood.
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
    # The η gradients against the oracle's analytic gradients.
    @test size(G) == size(H)
    @test G ≈ plate_pk_oracle_gradients(m, θ, σ, H) rtol=1e-10
    # Moving one subject's η moves only that subject's value.
    H2 = copy(H); H2[:, 2] .+= [0.3, -0.2]
    moved = brm_nlme_loglikelihoods(m, θ, σ, H2)
    @test moved[[1, 3]] == values[[1, 3]]
    @test moved[2] != values[2]
end

# A closed form with no value where its two rates are equal. At the zero
# unconstrained point every subject has log_ka == log_ke == 0; at the prior
# medians the two differ.
function two_rate_curve(t::AbstractVector, dose::Real, log_ka::Real, log_ke::Real)
    log_ka == log_ke && error("two_rate_curve has no value where its rates are equal")
    ka, ke = exp(log_ka), exp(log_ke)
    dose * ka / (ka - ke) .* (exp.(-ke .* t) .- exp.(-ka .* t))
end

function nlme_two_rate(data)
    @brm data begin
        sigma ~ Exponential(1)
        log_ka ~ 1 + (1 | pk | subject)
        log_ke ~ 1 + (1 | pk | subject)
        effect(log_ka, Intercept) ~ Normal(0.5, 1)
        effect(log_ke, Intercept) ~ Normal(-2, 1)
        @plate for i in eachindex(log_ka)
            pred[i] = two_rate_curve(t[i], dose[i], log_ka[i], log_ke[i])
            dv[i] ~ normal(pred[i], sigma)
        end
    end
end

@stestset "a model with no density at the zero unconstrained point is prepared at its prior medians" begin
    backend = RKBRMI(nlme_two_rate(NLME_PLATE_DATA))
    zero_point = zeros(length(coordinate_names(backend.model.layout)))
    @test_throws "no value where its rates are equal" Base.invokelatest(
        pointwise_query(backend), zero_point)
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test m.unit == zero_point
    # The preparation point: θ and σ at their prior medians (an Exponential(1)
    # scale has median log 2, on the log scale), every scale and η as at the
    # unit point.
    medians = Dict(:log_ka_Intercept => 0.5, :log_ke_Intercept => -2.0)
    expected = copy(zero_point)
    expected[m.theta] = [medians[c] for c in m.view.coordinates[m.theta]]
    expected[m.sigma] = [log(log(2))]
    @test m.prepared ≈ expected atol=1e-12
    @test m.prepared[setdiff(eachindex(zero_point), m.theta, m.sigma)] ==
        zero_point[setdiff(eachindex(zero_point), m.theta, m.sigma)]
    margin(predictor) = findfirst(b -> b.predictor === predictor, m.view.block_margins)
    d = NLME_PLATE_DATA
    # One subject's conditional log-likelihood, written out from the equations.
    function subject_oracle(i, values, σ, η)
        r = only(m.view.rows[i])
        ka = exp(values[:log_ka_Intercept] + η[margin(:log_ka)])
        ke = exp(values[:log_ke_Intercept] + η[margin(:log_ke)])
        pred = d.dose[r] * ka / (ka - ke) .* (exp.(-ke .* d.t[r]) .- exp.(-ka .* d.t[r]))
        sum(logpdf.(Normal.(pred, exp(only(σ))), d.dv[r]))
    end
    central_differences(f, x; h=1e-6) =
        [(f(x .+ h .* (eachindex(x) .== k)) - f(x .- h .* (eachindex(x) .== k))) / 2h
            for k in eachindex(x)]
    # SVI can either reuse this partition or build another one with its own
    # unit IDs. Both prepare at the medians and keep a separate unit workspace.
    connected = brm_nlme_model(backend; ad_backend=NLME_AD, unit_partition=:connected)
    for model in (m, connected)
        target = BRM._brm_svi_target(model)
        @test target.partition.prepared ≈ expected atol=1e-12
        @test target.plan.point == zero_point
        globals = expected[target.globals]
        for (i, block) in enumerate(target.units)
            unit_term(gg, gz, globals) =
                BRM._brm_svi_unit_term!(gg, gz, target, i, globals, expected[block])
            gg, gz = zero(globals), zeros(length(block))
            logp = unit_term(gg, gz, globals)
            # The block holds the subject's standard-normal draws. They are zero here,
            # where every scale is one and nothing is correlated, so an effect's
            # derivative is its draw's and the prior's is zero.
            subject = only(unique(model.view.subject[block]))
            effects = [findfirst(==(c), model.view.subject_coordinates[subject]) for c in block]
            η = zeros(length(block))
            likelihood(η) = subject_oracle(subject, medians, expected[m.sigma], η)
            @test logp ≈ likelihood(η) + length(block) * logpdf(Normal(), 0.0) rtol=1e-12
            @test gz ≈ central_differences(likelihood, η)[effects] rtol=1e-7 atol=1e-7
            @test gg ≈ central_differences(globals) do shifted
                unit_term(zero(gg), zero(gz), shifted)
            end rtol=1e-7 atol=1e-7
        end
    end
    # The two Laplace constructors used by the start from the data. The
    # sparse route evaluates every cell while screening the integrated block.
    ordinary = brm_laplace_problem(backend; ad_backend=NLME_AD)
    sparse = brm_laplace_problem(backend; ad_backend=NLME_AD, integrate=(:subject,))
    @test ordinary.model.prepared ≈ expected atol=1e-12
    @test sparse.population == ordinary.population
    @test sparse.φ0 ≈ expected[sparse.population] atol=1e-12
    named = Dict(:log_ka_Intercept => 0.3, :log_ke_Intercept => -1.9)
    θ = [named[c] for c in m.view.coordinates[m.theta]]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    oracle = [subject_oracle(i, named, σ, H[:, i]) for i in eachindex(m.view.levels)]
    values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test values ≈ oracle rtol=1e-12
    @test G ≈ reduce(hcat, [central_differences(η -> subject_oracle(i, named, σ, η), H[:, i])
        for i in eachindex(m.view.levels)]) rtol=1e-7 atol=1e-7
    for i in eachindex(m.view.levels)
        @test brm_nlme_loglikelihood(m, i, θ, σ, H[:, i]) ≈ oracle[i] rtol=1e-12
    end
end

@stestset "a subject plate cell gives one subject value and η gradient" begin
    m = brm_nlme_model(RKBRMI(nlme_plate_pk(NLME_PLATE_DATA)); ad_backend=NLME_AD)
    named = Dict(Symbol("pop_log_CL.beta_pop.1") => 0.2,
        Symbol("pop_log_CL.beta_pop.2") => 0.1, :log_V_Intercept => 1.6)
    θ = [named[c] for c in m.view.coordinates[m.theta]]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    oracle = plate_pk_oracle(m, θ, σ, H)
    gradients = plate_pk_oracle_gradients(m, θ, σ, H)
    for i in eachindex(m.view.levels)
        η = H[:, i]
        @test brm_nlme_loglikelihood(m, i, θ, σ, η) ≈ oracle[i] rtol=1e-12
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η)
        @test value ≈ oracle[i] rtol=1e-12
        @test gradient ≈ gradients[:, i] rtol=1e-10
    end
    @test_throws BoundsError brm_nlme_loglikelihood(m, 4, θ, σ, H[:, 1])
    @test_throws DimensionMismatch brm_nlme_loglikelihood(m, 1, θ, σ, [0.1])
end

@stestset "flat-row attribution sums to the whole likelihood" begin
    backend = RKBRMI(nlme_pk(NLME_DATA))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    n = length(m.view.levels)
    θ = fill(0.1, length(m.theta)); σ = [log(2.0)]
    H = 0.1 .* reshape(collect(1:2n), 2, n) ./ n
    u = BRM._brm_nlme_point(m, θ, σ, H)
    values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
    pointwise = Base.invokelatest(pointwise_query(backend), u).y
    for i in 1:n
        @test values[i] ≈ sum(pointwise[m.view.rows[i]]) rtol=1e-13
    end
    # Decision 110evqv requires O(n_i) single-subject calls: each flat row is a
    # cell of its subject, so a subject is evaluated on its own rows.
    @test only(m.cell_query).positions == m.view.rows
    for i in 1:n
        @test brm_nlme_loglikelihood(m, i, θ, σ, H[:, i]) ≈ values[i] rtol=1e-12
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, H[:, i])
        @test value ≈ values[i] rtol=1e-12
        @test gradient ≈ G[:, i] rtol=1e-10 atol=1e-12
    end
end

# `brm_nlme_model` prepares the observation model FOCE(I) linearizes when the
# responses are unmodified Normals. A plan also lists the responses the data
# omit. RKPPL draws those after the fit, so they must not decide it.
nlme_gaussian_flat(data; extra...) = nlme_gaussian_model(data, quote
    mu ~ 1 + t + (1 | subject)
    y .~ Normal.(mu, sigma)
end; extra...)
nlme_gaussian_derived(data; extra...) = nlme_gaussian_model(data, quote
    log(CL) ~ 1 + wt + (1 | pk | subject)
    log(V) ~ 1 + (1 | pk | subject)
    mu = dose ./ V .* exp.(-CL ./ V .* t)
    y .~ Normal.(mu, sigma)
end; extra...)
nlme_gaussian_plate(data; extra...) = nlme_gaussian_model(data, quote
    mu ~ 1 + t + (1 | subject)
    @plate for p in groups(subject)
        y[p] .~ Normal.(mu[p], sigma)
    end
end; extra...)
function nlme_gaussian_model(data, model; statements=[], cell=[], last=[])
    isempty(cell) || append!(model.args[end].args[end].args[2].args, cell)
    body = Any[:(sigma ~ Exponential(1)), statements..., model.args..., last...]
    # Without NLMEEstimation loaded, the Jacobians need their backend named.
    brm_nlme_model(RKBRMI(BRM.brm(Expr(:block, body...); mod=@__MODULE__)(data));
        ad_backend=NLME_AD, observation_ad_backend=AutoEnzyme(; mode=Enzyme.Forward))
end

# Each subject's means and variances, and their η Jacobians if asked.
function nlme_gaussian_moments(m; jacobians)
    d, n = length(first(m.view.subject_coordinates)), length(m.view.levels)
    u = BRM._brm_nlme_point(m, fill(0.1, length(m.theta)), [log(2.0)],
        0.1 .* reshape(collect(1:(d * n)), d, n) ./ n)
    jacobians || return BRM._brm_nlme_moments(m, BRM._rk_observation_values(m.observations_query, u))
    BRM._brm_nlme_moments(m,
        BRM._rk_observation_value_and_pushforward(m.observations_pushforward, u)...)
end

@stestset "only observed responses decide on the Gaussian observation model" begin
    rate = :(log(rate) ~ 1 + wt)
    poisson = :(future .~ Poisson.(rate))
    normal = :(future .~ Normal.(mu, sigma))
    cases = (
        (nlme_gaussian_flat, (; statements=[rate, poisson]), (; last=[normal])),
        (nlme_gaussian_derived, (; statements=[rate, poisson]), (; last=[normal])),
        (nlme_gaussian_plate,
            (; statements=[rate], cell=[:(future[p] .~ Poisson.(rate[p]))]),
            (; cell=[:(future[p] .~ Normal.(mu[p], sigma))])),
    )
    counts, values = collect(1:13), reverse(NLME_DATA.y)
    @testset "$build" for (build, with_poisson, with_normal) in cases
        base = build(NLME_DATA)
        @test base.observations_query !== nothing
        # Compiling the Jacobians is most of this set's time. They are derivatives of
        # the values compared for every form; one form compares them too, the one
        # with two effects per subject.
        jacobians = build === nlme_gaussian_derived
        reference = nlme_gaussian_moments(base; jacobians)
        @testset "omitted $law response" for (law, extra) in
                (("Poisson", with_poisson), ("Normal", with_normal))
            m = build(NLME_DATA; extra...)
            @test :future in authored_roles(rk_bound_plan(m.backend)).generated
            @test m.view.coordinates == base.view.coordinates
            @test m.observations_query !== nothing
            m.observations_query === nothing && continue
            @test m.observed == base.observed
            @test all(zip(nlme_gaussian_moments(m; jacobians), reference)) do (a, b)
                all(isapprox.(a, b; rtol=1e-12))
            end
        end
        counted = build((; NLME_DATA..., future=counts); with_poisson...)
        @test :future in authored_roles(rk_bound_plan(counted.backend)).observed
        @test counted.observations_query === nothing
        both = build((; NLME_DATA..., future=values); with_normal...)
        @test both.observations_query !== nothing
        @test sort(reduce(vcat, both.observed)) == sort(vcat(NLME_DATA.y, values))
    end
end

@stestset "a response the fit does not observe does not tie subjects together" begin
    # Rows 1-3 belong to s1, s2, s3 and rows 5, 1, 2 to s4, s1, s2: each
    # contrast compares two subjects.
    rows = (; first_row=[1, 2, 3], second_row=[5, 1, 2])
    law = :(contrast .~ Normal.(mu[first_row] .- mu[second_row], sigma))
    completion = :(mi(contrast) .~ Normal.(mu[first_row] .- mu[second_row], sigma))
    model(data, extra...) = RKBRMI(BRM.brm(Expr(:block, :(sigma ~ Exponential(1)),
        :(mu ~ 1 + t + (1 | subject)), :(y .~ Normal.(mu, sigma)), extra...);
        mod=@__MODULE__)(data))
    # Without NLMEEstimation loaded, the Jacobians need their backend named.
    prepare(backend) = brm_nlme_model(backend; ad_backend=NLME_AD,
        observation_ad_backend=AutoEnzyme(; mode=Enzyme.Forward))
    base = prepare(model(NLME_DATA))
    d, n = length(first(base.view.subject_coordinates)), length(base.view.levels)
    θ = collect(range(0.2, 0.6; length=length(base.theta)))
    σ = fill(-0.3, length(base.sigma))
    H = 0.1 .* reshape(collect(1:(d * n)), d, n) ./ n
    reference = brm_nlme_loglikelihoods(base, θ, σ, H)
    # Left out of the data, or completed but read by nothing, the contrast is
    # drawn after the fit and the model is the one without it.
    unread = (
        ("omitted response", model((; NLME_DATA..., rows...), law)),
        ("unread completion", model((; NLME_DATA..., rows...,
            contrast=Union{Missing,Float64}[missing, missing, missing]), completion)),
    )
    @testset "$label" for (label, backend) in unread
        @test :contrast in BRM._rk_unfitted_names(BRM._rk_bound_roles(backend))
        m = prepare(backend)
        @test m.view.coordinates == base.view.coordinates
        m.view.coordinates == base.view.coordinates || continue
        @test m.view.subject_coordinates == base.view.subject_coordinates
        @test brm_nlme_loglikelihoods(m, θ, σ, H) ≈ reference rtol=1e-12
        for i in 1:n
            value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, H[:, i])
            expected, expected_gradient =
                brm_nlme_loglikelihood_and_gradient(base, i, θ, σ, H[:, i])
            @test value ≈ expected rtol=1e-12
            @test gradient ≈ expected_gradient rtol=1e-10 atol=1e-12
        end
    end
    # Measured, even in part, the contrast compares subjects in the fit.
    message = "the law of `contrast` combines rows of different subjects"
    measured = model((; NLME_DATA..., rows..., contrast=[0.1, -0.2, 0.3]), law)
    @test :contrast in BRM._rk_bound_roles(measured).observed
    @test_throws message brm_nlme_view(measured)
    partly = model((; NLME_DATA..., rows...,
        contrast=Union{Missing,Float64}[0.1, missing, missing]), completion)
    @test_throws message brm_nlme_view(partly)
end

@stestset "a measured inline gather within one subject belongs to that subject" begin
    # Rows 1-3 belong to s1, s2, s3 and rows 4, 6, 7 to s1, s2, s3: each
    # contrast stays within one subject. Only the contrast of row 2 (s2) is
    # measured. Written inline, its law once gathered `mu` itself at that row
    # and failed past `mu[[2]]`.
    rows = (; first_row=[1, 2, 3], second_row=[4, 6, 7])
    data = (; NLME_DATA..., rows..., contrast=Union{Missing,Float64}[missing, 0.4, missing])
    model(data, statements...) = RKBRMI(BRM.brm(Expr(:block, :(sigma ~ Exponential(1)),
        :(mu ~ 1 + t + (1 | subject)), :(y .~ Normal.(mu, sigma)), statements...);
        mod=@__MODULE__)(data))
    # Without NLMEEstimation loaded, the Jacobians need their backend named.
    prepare(backend) = brm_nlme_model(backend; ad_backend=NLME_AD,
        observation_ad_backend=AutoEnzyme(; mode=Enzyme.Forward))
    base = prepare(model(NLME_DATA))
    inline = prepare(model(data,
        :(mi(contrast) .~ Normal.(mu[first_row] .- mu[second_row], sigma))))
    named = prepare(model(data, :(mu_first = mu[first_row]),
        :(mu_second = mu[second_row]), :(mi(contrast) .~ Normal.(mu_first .- mu_second, sigma))))
    @test inline.view.coordinates == named.view.coordinates == base.view.coordinates
    @test inline.view.subject_coordinates == named.view.subject_coordinates
    d, n = length(first(base.view.subject_coordinates)), length(base.view.levels)
    θ = collect(range(0.2, 0.6; length=length(base.theta)))
    σ = fill(-0.3, length(base.sigma))
    H = 0.1 .* reshape(collect(1:(d * n)), d, n) ./ n
    ll = brm_nlme_loglikelihoods(inline, θ, σ, H)
    @test ll ≈ brm_nlme_loglikelihoods(named, θ, σ, H) rtol=1e-12
    # The measured contrast adds to its subject's likelihood alone.
    changed = .!isapprox.(ll, brm_nlme_loglikelihoods(base, θ, σ, H); rtol=1e-12)
    @test count(changed) == 1
    @test string(base.view.levels[findfirst(changed)]) == "s2"
    for i in 1:n
        value, gradient = brm_nlme_loglikelihood_and_gradient(inline, i, θ, σ, H[:, i])
        expected, expected_gradient =
            brm_nlme_loglikelihood_and_gradient(named, i, θ, σ, H[:, i])
        @test value ≈ expected rtol=1e-12
        @test gradient ≈ expected_gradient rtol=1e-10 atol=1e-12
    end
end

@stestset "one subject's flat-row work stays flat as other subjects are added" begin
    # The interleaved rows of 4 subjects, then `k - 1` relabelled copies of
    # them as further subjects: subject `s1` keeps exactly its rows.
    measured = map((3, 9, 27)) do k
        d = NLME_DATA
        data = (; subject=[j == 1 ? s : "$s.$j" for j in 1:k for s in d.subject],
            t=repeat(d.t, k), dose=repeat(d.dose, k), wt=repeat(d.wt, k),
            y=repeat(d.y, k))
        m = brm_nlme_model(RKBRMI(nlme_pk(data)); ad_backend=NLME_AD)
        θ = fill(0.1, length(m.theta))
        σ = [log(2.0)]
        η = [0.05, -0.1]
        i = findfirst(==("s1"), m.view.levels)
        value() = brm_nlme_loglikelihood(m, i, θ, σ, η)
        gradient() = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η)
        value(); gradient()
        primal_bytes = minimum(@allocated(value()) for _ in 1:3)
        gradient_bytes = minimum(@allocated(gradient()) for _ in 1:3)
        (; result=gradient(), primal_bytes, gradient_bytes)
    end
    @test all(x -> isapprox(x.result[1], measured[1].result[1]; rtol=1e-12), measured)
    @test all(x -> isapprox(x.result[2], measured[1].result[2]; rtol=1e-10), measured)
    # A row's RK cell computes the predictor at that row only.
    @test maximum(x.primal_bytes for x in measured) <=
        1.2minimum(x.primal_bytes for x in measured)
    @test maximum(x.gradient_bytes for x in measured) <=
        1.2minimum(x.gradient_bytes for x in measured)
end

@stestset "a grouped observation over interleaved rows is attributed by subject" begin
    backend = RKBRMI(nlme_ragged_pk(NLME_RAGGED_DATA))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    n = length(m.view.levels)
    @test n == 3
    @test m.eta_blocks == [2]
    θ = [0.4, 2.1]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    u = BRM._brm_nlme_point(m, θ, σ, H)
    values = brm_nlme_loglikelihoods(m, θ, σ, H)
    @test values ≈ ragged_pk_oracle(m, θ, σ, H, NLME_RAGGED_DATA) rtol=1e-12
    gradient_values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test gradient_values ≈ values rtol=1e-14
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
    @test G ≈ ragged_pk_oracle_gradients(m, θ, σ, H, NLME_RAGGED_DATA) rtol=1e-10
    # Against the executable model: a subject block moves exactly the joined
    # densities attributed to that subject, and every subject's value but its own
    # stays put. The join is observed per subject: one density array per
    # subject cell, all joined rows together.
    subjects = Dict(m.attribution)[:y]
    base = Base.invokelatest(pointwise_query(backend), u).y
    @test length(base) == length(subjects) == n
    @test sum(length, base) == length(NLME_RAGGED_DATA.y)
    for (i, block) in enumerate(m.view.subject_coordinates)
        moved_u = copy(u)
        moved_u[block] .+= [0.4, -0.3]
        moved = Base.invokelatest(pointwise_query(backend), moved_u).y
        @test findall(.!isapprox.(moved, base; atol=0, rtol=1e-12)) == findall(==(i), subjects)
        H2 = copy(H); H2[:, i] .+= [0.3, -0.2]
        moved_values = brm_nlme_loglikelihoods(m, θ, σ, H2)
        @test moved_values[setdiff(1:n, i)] == values[setdiff(1:n, i)]
        @test moved_values[i] != values[i]
    end
end

@stestset "a grouped observation gives one subject's value and η gradient" begin
    # A population-PK response with one entry per observation is observed in
    # the cell through `obs = groups(obs_subject => subject)`, so the model has
    # a subject cell.
    backend = RKBRMI(nlme_ragged_pk(NLME_RAGGED_DATA))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test m.cell_query !== nothing && m.cell_gradient !== nothing
    θ = [0.4, 2.1]
    σ = [log(0.8)]
    H = [0.15 -0.2 0.05; -0.1 0.25 0.3]
    oracle = ragged_pk_oracle(m, θ, σ, H, NLME_RAGGED_DATA)
    gradients = ragged_pk_oracle_gradients(m, θ, σ, H, NLME_RAGGED_DATA)
    for i in eachindex(m.view.levels)
        @test brm_nlme_loglikelihood(m, i, θ, σ, H[:, i]) ≈ oracle[i] rtol=1e-12
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, H[:, i])
        @test value ≈ oracle[i] rtol=1e-12
        @test gradient ≈ gradients[:, i] rtol=1e-10
    end

    # Left-censored concentrations with a per-row limit and an additive plus
    # proportional scale, beside the cell's own marker observation.
    d = NLME_CENSORED_JOIN_DATA
    backend = RKBRMI(nlme_censored_join(d))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test Set(first.(m.attribution)) == Set([:conc, :marker])
    @test m.cell_query !== nothing && m.cell_gradient !== nothing
    θ = [0.3, 2.0]
    σ = [-0.4, -1.0, -0.7]
    H = [0.15 -0.2 0.05 0.1; -0.1 0.25 0.3 -0.2]
    oracle = censored_join_oracle(m, backend, θ, σ, H, d)
    values, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test values ≈ oracle rtol=1e-12
    for i in eachindex(m.view.levels)
        @test brm_nlme_loglikelihood(m, i, θ, σ, H[:, i]) ≈ oracle[i] rtol=1e-12
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, H[:, i])
        @test value ≈ oracle[i] rtol=1e-12
        @test gradient ≈ G[:, i] rtol=1e-10 atol=1e-12
    end
end

@stestset "a completed covariate's observed values join their subject's cell" begin
    # The covariate's observed values are attributed to the subject rows they
    # were observed on, so a subject's cell adds its own observed entries (one
    # or none here) to its plate cell.
    d = NLME_IMPUTED_JOIN_DATA
    backend = RKBRMI(nlme_imputed_join(d))
    m = brm_nlme_model(backend; ad_backend=NLME_AD)
    @test m.cell_query !== nothing && m.cell_gradient !== nothing
    # Groups of different sizes: the plate's two observations, and the
    # covariate's observed values, in the program's pointwise order.
    @test Set(Set(c.names) for c in m.cell_query) == Set([Set([:conc, :marker]), Set([:w_obs])])
    order = collect(keys(Base.invokelatest(pointwise_query(backend), m.unit)))
    @test reduce(vcat, collect.(c.names for c in m.cell_query)) == order
    observed = only(c for c in m.cell_query if c.names == (:w_obs,))
    n = length(m.view.levels)
    levels = string.(m.view.levels)
    @test [length(observed.positions[i]) for i in 1:n] ==
        [ismissing(d.w[findfirst(==(l), d.subject)]) ? 0 : 1 for l in levels]
    θ = collect(range(0.2, 0.6; length=length(m.theta)))
    σ = fill(-0.3, length(m.sigma))
    H = 0.1 .* reshape(collect(1:2n), 2, n) ./ n
    values = brm_nlme_loglikelihoods(m, θ, σ, H)
    u = BRM._brm_nlme_point(m, θ, σ, H)
    @test sum(values) ≈ Base.invokelatest(likelihood_query(backend), u) rtol=1e-12
    # The lockstep sweep over all subjects and the one-subject gradient agree, and
    # central differences of the value, compared with the model's above, check both.
    together, G = brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)
    @test together ≈ values rtol=1e-12
    h = 1e-6
    for i in 1:n
        likelihood(η) = brm_nlme_loglikelihood(m, i, θ, σ, η)
        @test likelihood(H[:, i]) ≈ values[i] rtol=1e-12
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, H[:, i])
        @test value ≈ values[i] rtol=1e-12
        @test gradient ≈ G[:, i] rtol=1e-10 atol=1e-12
        @test gradient ≈ [(likelihood(H[:, i] .+ h .* (1:2 .== k)) -
            likelihood(H[:, i] .- h .* (1:2 .== k))) / 2h for k in 1:2] rtol=1e-7 atol=1e-8
    end
    # A subject whose covariate is observed reads no drawn entry, and one whose
    # covariate is missing reads its own drawn entry only: its row gathers its
    # observed value or its entry (`vcat(observed_component, missing)[order]`,
    # BRM 0.2.74). Before, every observed row looked a drawn entry up and
    # masked it out, so its cell computed that entry and what it reads; and
    # the gather read whole, so every cell read every drawn entry.
    drawn = findall(c -> occursin("y_mis", String(c)),
        BRM._rk_layout_coordinate_names(backend))
    @test length(drawn) == count(ismissing, d.w)
    plate = only(c for c in m.cell_query if :conc in c.names)
    footprint = BRM._rk_nlme_cell_footprint_query(plate.query)
    own_drawn(i) = intersect(drawn, reduce(vcat,
        [BRM._rk_nlme_cell_footprint(footprint, u, k) for k in plate.positions[i]]))
    # The drawn entries are shared coordinates: the view gives them to no subject.
    # The model's own query declares the subjects' effects `partitioned`, so RK
    # caches what shared coordinates produce and compares each of them by value on
    # every call (`prepare_cell_query`). A recording point cannot tell that
    # comparison from a read by the cell, so the cell's reads are measured twice.
    shared = findall(iszero, m.view.subject)
    @test drawn ⊆ shared
    # Without the declaration there is no cache: every recorded read is the cell's.
    uncached = BRM._rk_nlme_cell_query(backend, plate.names, (), u)
    for i in 1:n
        point = BRM._BRMNLMERecordingPoint(u, Int[])
        foreach(k -> BRM._rk_nlme_cell_value(uncached, point, k), plate.positions[i])
        observed_here = !ismissing(d.w[findfirst(==(levels[i]), d.subject)])
        @test length(unique(intersect(point.seen, drawn))) == (observed_here ? 0 : 1)
        @test Set(intersect(point.seen, drawn)) == Set(own_drawn(i))
    end
    # The model's own query at a filled cache: the comparison reads each shared
    # coordinate once per call, and what is left is the cell's. It reads its
    # subject's effects and no drawn entry, whose value comes from the cache.
    for i in 1:n
        rows = plate.positions[i]
        foreach(k -> BRM._rk_nlme_cell_value(plate.query, u, k), rows)
        point = BRM._BRMNLMERecordingPoint(u, Int[])
        foreach(k -> BRM._rk_nlme_cell_value(plate.query, point, k), rows)
        cell_reads = [j for j in unique(point.seen)
            if count(==(j), point.seen) > (j in shared ? length(rows) : 0)]
        @test Set(cell_reads) == Set(m.view.subject_coordinates[i])
    end
    # The cache never changes a value: moving an effect keeps it, moving a drawn
    # entry refreshes it.
    moved_effect = copy(u)
    moved_effect[m.view.subject_coordinates[1]] .+= 0.25
    moved_drawn = copy(moved_effect)
    moved_drawn[drawn] .+= 0.5
    for point in (moved_effect, moved_drawn), rows in plate.positions, k in rows
        @test BRM._rk_nlme_cell_value(plate.query, point, k) ≈
            BRM._rk_nlme_cell_value(uncached, point, k) rtol=1e-12
    end
end

# A fixture's subjects repeated to `n`, each copy with its source subject's
# per-subject values and rows.
function replicated_cohort(d, n)
    k = length(d.subject)
    rows = [findall(==(s), d.obs_subject) for s in d.subject]
    obs = [(j, r) for j in 1:n for r in rows[mod1(j, k)]]
    NamedTuple{keys(d)}(Tuple(
        key === :subject ? ["s$j" for j in 1:n] :
        key === :obs_subject ? ["s$(first(o))" for o in obs] :
        length(v) == length(d.obs_subject) ? [v[last(o)] for o in obs] :
        [v[mod1(j, k)] for j in 1:n]
        for (key, v) in pairs(d)))
end

# Two joins: a plain law, and a censored law whose scale is computed from the
# kernel's cells (`addprop`) beside an in-cell observation. The kernel's plate
# computes that scale; computed in its own plate, it would make RK run the
# kernel for every subject, so the primal bytes would grow with the cohort.
@stestset "one subject's ragged-join work stays flat as other subjects are added" begin
    for (data, build) in ((NLME_RAGGED_DATA, nlme_ragged_pk),
            (NLME_CENSORED_JOIN_DATA, nlme_censored_join))
        # This measures bytes, not time. Gradient bytes take one fixed ~33 KB step at a
        # cohort size that differs between processes (seen between 12 and 243
        # subjects) and grow ~16 B per subject from whole-vector predictor
        # reads, as the in-cell plate's do; allocating work over the whole cohort
        # would triple them from 81 to 243.
        measured = map((81, 243)) do n
            m = brm_nlme_model(RKBRMI(build(replicated_cohort(data, n))); ad_backend=NLME_AD)
            θ = fill(0.3, length(m.theta))
            σ = fill(-0.5, length(m.sigma))
            η = [0.05, -0.1]
            i = findfirst(==("s2"), m.view.levels)
            value() = brm_nlme_loglikelihood(m, i, θ, σ, η)
            gradient() = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η)
            value(); gradient()
            primal_bytes = minimum(@allocated(value()) for _ in 1:3)
            gradient_bytes = minimum(@allocated(gradient()) for _ in 1:3)
            (; result=gradient(), primal_bytes, gradient_bytes)
        end
        @test all(x -> isapprox(x.result[1], measured[1].result[1]; rtol=1e-12), measured)
        @test all(x -> isapprox(x.result[2], measured[1].result[2]; rtol=1e-10), measured)
        @test maximum(x.primal_bytes for x in measured) <=
            1.2minimum(x.primal_bytes for x in measured)
        @test maximum(x.gradient_bytes for x in measured) <=
            1.5minimum(x.gradient_bytes for x in measured)
    end
end

@stestset "a Student-t subject block with a declared df lists its mixing weights" begin
    # The df is read only by the block law. The plate route used to prune it,
    # so RKBRMI failed to bind (snag rk-student-t-ran-1fcee8f7).
    brmi = @brm NLME_PLATE_DATA begin
        nu ~ Gamma(2, 10; lower=1.0)
        sigma ~ Exponential(1)
        log_CL ~ 1 + weight + (1 | pk | subject)
        log_V ~ 1 + (1 | pk | subject)
        ranef(:, pk) ~ TDist(nu)
        @plate for i in eachindex(log_CL)
            CL = exp(log_CL[i])
            Vc = exp(log_V[i])
            pred[i] = dose[i] / Vc .* exp.(-(CL / Vc) .* t[i])
            dv[i] ~ normal(pred[i], sigma)
        end
    end
    view = brm_nlme_view(RKBRMI(brmi))
    n = length(view.levels)
    @test n == 3
    @test all(!=(:unclaimed), view.role)
    @test count(==(:subject_mixing), view.role) == n
    @test count(==(:subject_effect), view.role) == 2n
    @test view.role[only(findall(==(:nu), view.coordinates))] === :scalar
    for (i, block) in enumerate(view.subject_coordinates)
        @test count(c -> view.role[c] === :subject_mixing, block) == 1
        @test all(c -> view.subject[c] == i, block)
    end
end

@stestset "a nested grouping's parent labels need not be a column the model reads" begin
    # `g_region` holds the labels of `region`, but no formula reads it, so the
    # backend does not keep it: it is passed as labels, not by name (snag
    # brm-nlme-view-ne-9971da9c).
    g = repeat(["a", "b", "c", "d", "e", "f"], 3)
    region_of = Dict("a" => "r1", "b" => "r1", "c" => "r2", "d" => "r2",
        "e" => "r3", "f" => "r3")
    data = (; y=collect(range(-1, 1; length=length(g))), g,
        region=[region_of[x] for x in g], g_region=[region_of[x] for x in g])
    backend = RKBRMI(@brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + (1 | region) + (1 | g)
        y .~ Normal.(mu, sigma)
    end)
    by_name = brm_nlme_view(backend; subject_group=:region, nested_groups=(g=:region,))
    by_labels = brm_nlme_view(backend; subject_group=:region,
        nested_groups=(g=data.g_region,))
    @test by_labels.levels == ["r1", "r2", "r3"]
    for field in (:levels, :coordinates, :role, :subject, :subject_coordinates,
            :rows, :family_sizes, :subject_families, :subject_margins)
        @test getfield(by_labels, field) == getfield(by_name, field)
    end
    # Every NLME entry point passes `nested_groups` to the view unchanged.
    m_name = brm_nlme_model(backend; ad_backend=NLME_AD, subject_group=:region,
        nested_groups=(g=:region,))
    m_labels = brm_nlme_model(backend; ad_backend=NLME_AD, subject_group=:region,
        nested_groups=(g=data.g_region,))
    θ = fill(0.1, length(m_name.theta))
    σ = fill(-0.5, length(m_name.sigma))
    H = [collect(range(-0.3, 0.4; length=length(block))) .* i
        for (i, block) in enumerate(m_name.view.subject_coordinates)]
    values, gradients = brm_nlme_loglikelihoods_and_gradients(m_name, θ, σ, H)
    @test brm_nlme_loglikelihoods_and_gradients(m_labels, θ, σ, H) ==
        (values, gradients)
    @test all(isfinite, values)
    # refused: by name, the unread column resolves to nothing, because a model
    # holds only the values it reads, not a data frame (user principle: BRM
    # does not assume tabular data). The refusal says so and shows the labels
    # spelling.
    unread() = brm_nlme_view(backend; subject_group=:region,
        nested_groups=(g=:g_region,))
    @test_throws "`g_region` of `g` is not a column the model reads" unread()
    @test_throws "nested_groups = (g = data.g_region,)" unread()
    # Labels are checked as a column is. Refused: labels misaligned with `g`'s
    # rows, naming no subject, or placing one level in two subjects are no
    # ownership of `g`'s levels by the subjects.
    nested_view(labels) = brm_nlme_view(backend; subject_group=:region,
        nested_groups=(g=labels,))
    @test_throws BRMNLMEViewError nested_view(data.g_region[2:end])
    @test_throws BRMNLMEViewError nested_view(replace(data.g_region, "r3" => "r9"))
    split = copy(data.g_region)
    split[7] = "r2" # row 7 is level "a" of region "r1"
    @test_throws BRMNLMEViewError nested_view(split)
    # Refused: a String is neither a column name nor labels.
    @test_throws BRMNLMEViewError nested_view("region")
end

@stestset "a three-margin block's cell gradient equals central differences" begin
    # On ReactiveKernelsPPL 0.1.12 this compact cell gradient raised
    # Enzyme's EnzymeRuntimeException ("could not determine how to keep a
    # pointer phi … rooted"); BRM's compat floor is 0.1.14.
    data = (; subject=["a", "b", "c"],
        ya=[0.2, -0.1, 0.5], yb=[-0.3, 0.4, 0.1], yc=[0.1, 0.0, -0.2])
    brmi = @brm data begin
        sigma ~ Exponential(1)
        a ~ 1 + (1 | pk | subject)
        b ~ 1 + (1 | pk | subject)
        c ~ 1 + (1 | pk | subject)
        sd(:, pk) ~ Exponential(0.7)
        cor(:, pk) ~ LKJCholesky(3, 2)
        ya .~ Normal.(a, sigma)
        yb .~ Normal.(b, sigma)
        yc .~ Normal.(c, sigma)
    end
    m = brm_nlme_model(RKBRMI(brmi); ad_backend=NLME_AD)
    θ = fill(0.1, length(m.theta))
    σ = fill(-0.5, length(m.sigma))
    for i in 1:3, η in ([0.05, -0.04, 0.03], [0.1, 0.2, -0.3])
        value, gradient = brm_nlme_loglikelihood_and_gradient(m, i, θ, σ, η)
        @test value ≈ brm_nlme_loglikelihood(m, i, θ, σ, η) rtol=1e-12
        h = 1e-6
        @test gradient ≈ [(brm_nlme_loglikelihood(m, i, θ, σ, η .+ h .* (1:3 .== k)) -
            brm_nlme_loglikelihood(m, i, θ, σ, η .- h .* (1:3 .== k))) / 2h
            for k in 1:3] atol=1e-8
    end
end

@stestset "the NLME point overlay reads its blocks in any order" begin
    # A nested subject's η positions are in block order, not packed order; a
    # read is a binary search over them (todo 2026-10-29T19-05-07-346-1q2q2ka).
    unit = collect(1.0:10.0)
    p = BRM._BRMNLMEPoint(unit, [2, 5], [20.0, 50.0], [7], [70.0], [9, 3, 6],
        [90.0, 30.0, 60.0])
    @test collect(p) == [1.0, 20.0, 30.0, 4.0, 50.0, 60.0, 70.0, 8.0, 90.0, 10.0]
    @test BRM._brm_nlme_point_values(p, [3, 6, 9]) == [30.0, 60.0, 90.0]
end

# The conditional log-likelihoods and η gradients of `flat_no_level` and
# `plate_no_level`, written out from the equations.
function level_oracle(::typeof(flat_no_level), m, θ, σ, H)
    named = Dict(zip(m.view.coordinates[m.theta], θ))
    s = exp(named[:s_Intercept])
    residuals = [NLME_LEVEL_DATA.y[rows] .- named[:mu_Intercept] .- H[1, i]
        for (i, rows) in enumerate(m.view.rows)]
    [sum(logpdf.(Normal(0, s), r)) for r in residuals], [sum(r) / s^2 for r in permutedims(residuals)]
end
level_oracle(::typeof(plate_no_level), m, θ, σ, H) =
    plate_pk_oracle(m, θ, σ, H), plate_pk_oracle_gradients(m, θ, σ, H)

@stestset "a single-level categorical owns no coordinate" begin
    for (with, without, data, empty) in NLME_LEVEL_MODELS
        rk = RKBRMI(with(data))
        view = brm_nlme_view(rk)
        twin = brm_nlme_view(RKBRMI(without(data)))
        @test BRM._rk_layout_empty_declarations(rk) == empty
        # A fitted block with no contrasts still names a term in the estimates.
        @test Set(r.declaration for r in BRM._brm_nlme_records(rk)
            if r.kind === :population_block) == empty
        # The same partition as the model without the factor.
        @test view.coordinates == twin.coordinates
        @test view.role == twin.role
        @test view.subject == twin.subject
        @test view.subject_coordinates == twin.subject_coordinates
        @test view.block_margins == twin.block_margins
        @test view.mu_references == twin.mu_references
        # The likelihoods and η gradients of the model without the factor, since the
        # block adds zero.
        m = brm_nlme_model(rk; ad_backend=NLME_AD)
        θ = 0.1 .* (1:length(m.theta)) .- 0.2
        σ = fill(-0.4, length(m.sigma))
        H = [0.1 * sin(1.3i + j) for i in eachindex(view.block_margins), j in eachindex(view.levels)]
        expected, expected_gradients = level_oracle(without, m, θ, σ, H)
        @test brm_nlme_loglikelihoods(m, θ, σ, H) ≈ expected rtol=1e-12
        @test brm_nlme_loglikelihoods_and_gradients(m, θ, σ, H)[2] ≈ expected_gradients rtol=1e-10
    end
    # The rule is the layout's, not the factor's: one observed category of an
    # ordinal response has no cutpoint.
    ordinal = RKBRMI(@brm (; subject=NLME_DATA.subject, y=fill(1, 13)) begin
        eta ~ 0 + (1 | subject)
        y .~ OrderedLogistic.(eta)
    end)
    @test BRM._rk_layout_empty_declarations(ordinal) == Set([:y_cutpoints])
    @test count(==(:subject_effect), brm_nlme_view(ordinal).role) == 4
    # Two levels are an ordinary coefficient block: the layout holds nothing at
    # zero length and the coefficient is a population coordinate.
    two = RKBRMI(flat_level(merge(NLME_LEVEL_DATA, (; g=[isodd(i) ? 1 : 2 for i in 1:13]))))
    @test isempty(BRM._rk_layout_empty_declarations(two))
    view = brm_nlme_view(two)
    @test view.role[only(findall(==(Symbol("s_g.1")), view.coordinates))] === :population
    # Only the layout's own word excuses a declaration: a coordinate record
    # naming one it does not hold is an inventory defect the view must not read
    # as an empty block, since a misnamed declaration would then lose its
    # coordinates without a word.
    names = view.coordinates
    @test BRM._brm_nlme_declaration_coordinates(names, :s_g, Set([:s_g])) ==
        findall(==(Symbol("s_g.1")), names)
    @test BRM._brm_nlme_declaration_coordinates(names, :no_such, Set([:no_such])) == Int[]
    @test_throws "`no_such` owns no packed coordinate" BRM._brm_nlme_declaration_coordinates(
        names, :no_such, BRM._rk_layout_empty_declarations(two))
end
