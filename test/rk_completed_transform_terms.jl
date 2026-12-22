# Formula terms computed from completed `mi()` covariates: `standardize(x)` with
# `x = exp.(lx)`, inline expressions, random slopes, `&` operands and offsets
# (snag `bind-a-brm-model-1e6d466f`). A transform's anchors are fitted to the
# rows where every completed covariate it reads is observed, and never to an
# imputed value. Synthetic data.
# Run: julia --project=test test/rk_completed_transform_terms.jl [filter ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics: mean, std
using LinearAlgebra: dot

module CompletedTransforms
using BayesianRegressionModels, Distributions
using LinearAlgebra: dot
softly(x) = x / (1 + abs(x))
derived(data) = @brm data begin
    lx_loc ~ Normal(0.0, 0.5)
    mi(lx) .~ Normal.(lx_loc, 1.0)
    x = exp.(lx)
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
# `log.(0.9 .- lx)` is undefined at 1, the placeholder a missing entry is bound
# as, so an anchor that read one would throw.
every_shape(data) = @brm data begin
    lx_loc ~ Normal(0.0, 0.5)
    mi(lx) .~ Normal.(lx_loc, 1.0)
    mi(w) .~ LogNormal.(1.0, 0.5)
    x = exp.(lx)
    share = z ./ maximum(z)
    v = x .* share ./ k
    u = log.(0.9 .- lx) .+ w[r]
    mu ~ 1 + standardize(x) + center(v) + zscale(u) + standardize(log(x) * w) +
        exp(w) + center(x) & z + (0 + standardize(x) | g)
    sd(:, g) ~ Exponential(1)
    y .~ Normal.(mu, 1.0)
end
# Terms SBBRMI binds and cannot compile (`standardize(lx)[r]`), or whose
# callable has no Stan twin.
graph_only(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    turn = sin.(2 .* pi .* lx)
    mu ~ 1 + standardize(lx)[r] + standardize(softly(lx)) + softly(lx) +
        standardize(turn) + offset(standardize(lx))
    y .~ Normal.(mu, 1.0)
end
beside_cross(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    mu ~ 1 + lx + z & g
    y .~ Normal.(mu, 1.0)
end
replayed(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = exp.(lx)
    share = z ./ maximum(z)
    v = x .* share ./ k
    mu ~ 1 + standardize(x) + center(v) + standardize(lx)
    y .~ Normal.(mu, 1.0)
end
sampled_inner(data) = @brm data begin
    b ~ Normal(0, 1)
    mi(lx) .~ Normal.(0.0, 1.0)
    x = b .* lx
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
# Calls that read data alone have their own meaning in an assignment: `dot(z, z)`
# is one number, `M * z` a value per row, `z[2]` one entry.
weighted(z; by=1.0) = by * sum(abs2, z)
data_calls(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    a = (M * z) .* lx
    level = dot(z, M[:, 2]) + z[2]
    b = lx .* level .+ single
    c = lx .+ weighted(z; by=0.5)
    mu ~ 1 + standardize(a) + center(exp(b)) + zscale(c) + b
    y .~ Normal.(mu, 1.0)
end
named_vector(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    total = cumsum(z)
    x = lx .+ total
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
inline_vectors(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = lx .+ (cumsum(z) .* 2) .* z
    v = M[:, 1] .* lx
    q = lx .* (z' * z)
    mu ~ 1 + standardize(x) + center(v) + zscale(q) + x
    y .~ Normal.(mu, 1.0)
end
# `cumsum(z)` alone declares no rows, and a matrix is no vector of them.
beside_matrix(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = lx .+ M .* 2
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
# A row of a matrix product reads every entry.
contracted_inner(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = M * lx
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
nested_transform(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    mu ~ 1 + standardize(exp(standardize(lx)))
    y .~ Normal.(mu, 1.0)
end
reduced_inner(data) = @brm data begin
    mi(lx) .~ Normal.(0.0, 1.0)
    x = lx .- sum(lx)
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, 1.0)
end
same_words(data) = @brm data begin
    mi(w) .~ LogNormal.(1.0, 0.5)
    mu ~ 1 + standardize(log(w / 10 + 1)) + standardize(log(w) / 10 + 1)
    y .~ Normal.(mu, 1.0)
end
end
const CT = CompletedTransforms

const TRAIN = (; lx=[-0.4, missing, 0.3, 0.2, 0.7, -0.1], z=[0.6, 1.1, 0.9, 1.7, 1.2, 0.4],
    w=Union{Missing,Float64}[2.5, 2.7, missing, 1.4, 3.1, 1.8], g=[1, 2, 1, 2, 1, 2], k=2.0,
    r=[3, 2, 1, 4, 6, 5], y=[0.1, 0.2, 0.5, 0.9, 0.3, 0.4])
const NEW = (; TRAIN..., lx=[0.9, missing, -1.3, 0.2, 0.1, 0.5], z=[1.6, 0.1, 0.8, 0.7, 2.2, 0.3])

# An authored value of `rk`'s graph on its own bound data, at the origin, where
# a standard normal covariate's missing entries are 0.
function graph_value(rk, want)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    value = Base.invokelatest(query, zeros(rk.model.layout.total))
    value isa Tuple ? only(value) : value
end
at(names, name) = coordinate(names, Symbol(name))
population(names, u, K) = [u[at(names, "pop_mu.beta_pop.$k")] for k in 1:K]
anchored(values, fit) = (values .- mean(fit)) ./ std(fit)

@stestset "anchors of a derived covariate are fixed on its observed entries" begin
    data = (; lx=[-0.4, missing, 0.3, 0.2], y=[0.1, 0.2, 0.5, 0.9])
    brmi = CT.derived(data)
    backend, problem = consumer_problem(brmi)
    observed = exp.([-0.4, 0.3, 0.2])
    record = brm_transform_constants(backend, :standardize_x)
    @test (record.center, record.scale) == (1.0805272039239373, 0.361009242880258)
    @test record.center ≈ mean(observed) && record.scale ≈ std(observed)
    @test record.observed_only
    reference = brm_transform_constants(SBBRMI(brmi; mod=@__MODULE__), :standardize_x)
    @test record.center ≈ reference.center rtol=1e-15
    @test record.scale ≈ reference.scale rtol=1e-15

    names = coordinate_names(backend.model.layout)
    @test length(names) == 4
    imis, iloc = at(names, "lx.y_mis.1"), at(names, "lx_loc")
    function oracle(u)
        lx = [-0.4, u[imis], 0.3, 0.2]
        a, b = population(names, u, 2)
        logpdf(Normal(0, 0.5), u[iloc]) + sum(logpdf.(Normal(u[iloc], 1), lx)) +
            logpdf(Normal(), a) + logpdf(Normal(), b) +
            sum(logpdf.(Normal.(a .+ b .* anchored(exp.(lx), observed), 1), data.y))
    end
    gradients = map((0.8, -1.1)) do entry
        u = fill(0.35, 4)
        u[imis] = entry
        last(check_consumer_point(problem, u, oracle))
    end
    # The imputed entry is active in the term.
    @test abs(gradients[1][imis] - gradients[2][imis]) > 1e-2
end

@stestset "every term shape matches the hand-written density and Stan" begin
    brmi = CT.every_shape(TRAIN)
    backend, problem = consumer_problem(brmi)
    names = coordinate_names(backend.model.layout)
    @test length(names) == 13
    lxo, wo = collect(skipmissing(TRAIN.lx)), collect(skipmissing(TRAIN.w))
    share = TRAIN.z ./ maximum(TRAIN.z)
    observed_lx = [1, 3, 4, 5, 6]
    known(values) = Float64.(collect(skipmissing(values)))
    fits = (; x=exp.(lxo), v=exp.(lxo) .* share[observed_lx] ./ TRAIN.k,
        # Each row needs its own `lx` and the `w` it indexes.
        u=known(log.(0.9 .- TRAIN.lx) .+ TRAIN.w[TRAIN.r]), p=known(TRAIN.lx .* TRAIN.w))
    @test length(fits.u) == length(fits.p) == 4
    expected = Dict(:standardize_x => (mean(fits.x), std(fits.x)), :center_v => (mean(fits.v), 1.0),
        :zscale_u => (mean(fits.u), std(fits.u)),
        :standardize_log_x_times_w => (mean(fits.p), std(fits.p)), :center_x => (mean(fits.x), 1.0))
    records = brm_transform_constants(backend)
    @test Set(r.name for r in records) == Set(keys(expected))
    @test all(r -> r.observed_only && r.center ≈ expected[r.name][1] &&
        r.scale ≈ expected[r.name][2], records)

    ilx, iw, iloc = at(names, "lx.y_mis.1"), at(names, "w.y_mis.1"), at(names, "lx_loc")
    itau = at(names, "b_mu__g_g.tau.1")
    iz = [at(names, "b_mu__g_g.z.$j.1") for j in 1:2]
    function oracle(u)
        lx = [i == 2 ? u[ilx] : TRAIN.lx[i] for i in 1:6]
        w = [i == 3 ? exp(u[iw]) : TRAIN.w[i] for i in 1:6]
        x, beta, tau = exp.(lx), population(names, u, 7), exp(u[itau])
        standard = anchored(x, fits.x)
        mu = beta[1] .+ beta[2] .* standard .+
            beta[3] .* (x .* share ./ TRAIN.k .- mean(fits.v)) .+
            beta[4] .* anchored(log.(0.9 .- lx) .+ w[TRAIN.r], fits.u) .+
            beta[5] .* anchored(lx .* w, fits.p) .+ beta[6] .* exp.(w) .+
            beta[7] .* (x .- mean(fits.x)) .* TRAIN.z .+ tau .* u[iz][TRAIN.g] .* standard
        logpdf(Normal(0, 0.5), u[iloc]) + sum(logpdf.(Normal(u[iloc], 1), lx)) +
            sum(logpdf.(LogNormal(1, 0.5), w)) + u[iw] +
            sum(logpdf.(Normal(), beta)) + sum(logpdf.(Normal(), u[iz])) +
            logpdf(Exponential(1), tau) + u[itau] + sum(logpdf.(Normal.(mu, 1), TRAIN.y))
    end
    u = collect(range(-0.3, 0.4; length=length(names)))
    u[iw], u[at(names, "pop_mu.beta_pop.6")] = 0.9, 0.05
    check_consumer_point(problem, u, oracle)

    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    for record in records
        reference = brm_transform_constants(sb, record.name)
        @test record.center ≈ reference.center rtol=1e-14
        @test record.scale ≈ reference.scale rtol=1e-14
    end
    stan = consumer_stan(brmi, "completed-transform-terms")
    stan_names = String.(BridgeStan.param_unc_names(stan.model))
    transport = brm_coordinate_transport(backend, sb, stan_names)
    value, gradient = BridgeStan.log_density_gradient(stan.model,
        brm_rk_point_to_stan(transport, u); propto=false, jacobian=true)
    rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test rk_value ≈ value rtol=2e-11
    @test rk_gradient ≈ brm_stan_gradient_to_rk(transport, u, gradient) rtol=2e-10
end

@stestset "indexed, custom-call and offset forms keep the observed anchors" begin
    backend, problem = consumer_problem(CT.graph_only(TRAIN))
    names = coordinate_names(backend.model.layout)
    @test length(names) == 6
    lxo = collect(skipmissing(TRAIN.lx))
    turn(x) = sin.(2pi .* x)
    imis = at(names, "lx.y_mis.1")
    function oracle(u)
        lx = [i == 2 ? u[imis] : TRAIN.lx[i] for i in 1:6]
        beta = population(names, u, 5)
        mu = beta[1] .+ beta[2] .* anchored(lx, lxo)[TRAIN.r] .+
            beta[3] .* anchored(CT.softly.(lx), CT.softly.(lxo)) .+ beta[4] .* CT.softly.(lx) .+
            beta[5] .* anchored(turn(lx), turn(lxo)) .+ anchored(lx, lxo)
        sum(logpdf.(Normal(), lx)) + sum(logpdf.(Normal(), beta)) +
            sum(logpdf.(Normal.(mu, 1), TRAIN.y))
    end
    check_consumer_point(problem, collect(range(-0.3, 0.4; length=6)), oracle)
    # A completed covariate beside a categorical interaction over data.
    @test rk_bound_plan(RKBRMI(CT.beside_cross(TRAIN))) !== nothing
end

@stestset "replays keep, refit or restore the observed-only anchors" begin
    rk = RKBRMI(CT.replayed(TRAIN))
    program(x) = BRM._rk_program_statements(BRM._rk_emit_ast(x.plan))
    # One program serves any missing mask.
    @test program(rk) == program(RKBRMI(CT.replayed((; TRAIN...,
        lx=[missing, 0.1, 0.3, missing, 0.7, -0.1]))))
    observed(data) = exp.(collect(skipmissing(data.lx)))
    x(data) = exp.(coalesce.(data.lx, 0.0))
    v(data) = x(data) .* (data.z ./ maximum(data.z)) ./ data.k
    @test graph_value(rk, :standardize_x) ≈ anchored(x(TRAIN), observed(TRAIN))
    frozen = reprocess(rk, NEW)
    free = RKBRMI(CT.replayed(NEW), brm_fitted_state(rk))
    for replay in (frozen, free)
        @test graph_value(replay, :standardize_x) ≈ anchored(x(NEW), observed(TRAIN))
        @test graph_value(replay, :center_v) ≈ v(NEW) .- mean(v(TRAIN)[[1, 3, 4, 5, 6]])
        @test brm_transform_constants(replay) == brm_transform_constants(rk)
    end
    refit = reprocess(rk, NEW; freeze_constants=false)
    @test graph_value(refit, :standardize_x) ≈ anchored(x(NEW), observed(NEW))
end

@stestset "calls that read data alone are evaluated as an assignment does" begin
    with_matrix(data, scale) = (; data..., single=[scale],
        M=[(i == j ? 1.0 : 0.1 * i) * scale for i in 1:6, j in 1:6])
    train, new = with_matrix(TRAIN, 1.0), with_matrix(NEW, 0.5)
    terms(d, lx) = let level = dot(d.z, d.M[:, 2]) + d.z[2]
        (; a=(d.M * d.z) .* lx, b=lx .* level .+ only(d.single), c=lx .+ 0.5 * sum(abs2, d.z))
    end
    observed(d) = (i = findall(!ismissing, d.lx); map(v -> Float64.(v[i]), terms(d, d.lx)))
    fits = observed(train)
    backend, problem = consumer_problem(CT.data_calls(train))
    names = coordinate_names(backend.model.layout)
    @test length(names) == 6
    imis = at(names, "lx.y_mis.1")
    function oracle(u)
        lx = [i == 2 ? u[imis] : TRAIN.lx[i] for i in 1:6]
        v, beta = terms(train, lx), population(names, u, 5)
        mu = beta[1] .+ beta[2] .* anchored(v.a, fits.a) .+
            beta[3] .* (exp.(v.b) .- mean(exp.(fits.b))) .+
            beta[4] .* anchored(v.c, fits.c) .+ beta[5] .* v.b
        sum(logpdf.(Normal(), lx)) + sum(logpdf.(Normal(), beta)) +
            sum(logpdf.(Normal.(mu, 1), TRAIN.y))
    end
    check_consumer_point(problem, collect(range(-0.3, 0.4; length=6)), oracle)
    at_origin(d) = terms(d, coalesce.(d.lx, 0.0))
    free = RKBRMI(CT.data_calls(new), brm_fitted_state(backend))
    for (replay, fit) in ((reprocess(backend, new), fits), (free, fits),
            (reprocess(backend, new; freeze_constants=false), observed(new)))
        @test graph_value(replay, :standardize_a) ≈ anchored(at_origin(new).a, fit.a)
        @test graph_value(replay, :zscale_c) ≈ anchored(at_origin(new).c, fit.c)
        @test graph_value(replay, :center_exp_b) ≈ exp.(at_origin(new).b) .- mean(exp.(fit.b))
    end
    total = cumsum(TRAIN.z)
    rows = findall(!ismissing, TRAIN.lx)
    @test graph_value(RKBRMI(CT.named_vector(TRAIN)), :standardize_x) ≈
        anchored(coalesce.(TRAIN.lx, 0.0) .+ total, TRAIN.lx[rows] .+ total[rows])
end

@stestset "a vector computed from data alone takes the covariate's rows" begin
    with_matrix(data, scale) = (; data..., M=[(i == j ? 1.0 : 0.1 * i) * scale for i in 1:6, j in 1:6])
    train, new = with_matrix(TRAIN, 1.0), with_matrix(NEW, 0.5)
    terms(d) = (; x=d.lx .+ 2 .* cumsum(d.z) .* d.z, v=d.M[:, 1] .* d.lx, q=d.lx .* sum(abs2, d.z))
    observed(d) = map(v -> Float64.(collect(skipmissing(v))), terms(d))
    at_origin(d) = terms((; d..., lx=coalesce.(d.lx, 0.0)))
    fitted = RKBRMI(CT.inline_vectors(train))
    @test rk_bound_plan(fitted) !== nothing
    for (rk, d, fit) in ((fitted, train, observed(train)), (reprocess(fitted, new), new, observed(train)),
            (reprocess(fitted, new; freeze_constants=false), new, observed(new)))
        @test graph_value(rk, :x) ≈ at_origin(d).x
        @test graph_value(rk, :standardize_x) ≈ anchored(at_origin(d).x, fit.x)
        @test graph_value(rk, :center_v) ≈ at_origin(d).v .- mean(fit.v)
        @test graph_value(rk, :zscale_q) ≈ anchored(at_origin(d).q, fit.q)
    end
    @test_throws "not computed row by row" RKBRMI(CT.beside_matrix(train))
end

@stestset "a transform without observed-only anchors is refused" begin
    # Anchors are fixed numbers, so they cannot depend on a sampled value.
    @test_throws "it reads `b`, which the model samples" RKBRMI(CT.sampled_inner(TRAIN))
    # Every entry of `M * lx`, of a nested transform and of `lx .- sum(lx)`
    # depends on the missing one.
    @test_throws "not computed row by row" RKBRMI(CT.contracted_inner(
        (; TRAIN..., M=[i == j ? 1.0 : 0.1 for i in 1:6, j in 1:6])))
    @test_throws "not computed row by row" RKBRMI(CT.nested_transform(TRAIN))
    @test_throws "requires at least two training values" RKBRMI(CT.reduced_inner(TRAIN))
    # Two expressions spelled by the same words are one column name.
    @test_throws "standardize_log_w_div_10_plus_1" RKBRMI(CT.same_words(TRAIN))
end
