# test/mm_ranef_priors.jl — `sd` and `cor` priors on multi-membership
# `mm(...)` random-effect blocks (snag `no-public-addres-fb5f2f19`, user
# decision `0v9yjl3`).
#
# An `mm(...)` block is addressed by an `|ID|` alone. `(… | ID | mm(...))` is
# one shared block: its `sd(..., ID)` statements put a prior on each margin's
# scale and `cor(:, ID) ~ LKJCholesky(K, eta)` on its correlation, and every
# predictor naming the ID reads it as the weighted sum over its rows' members.
#
# Run: julia --project=test test/mm_ranef_priors.jl [filter...]
# Set BRM_MM_PRIORS_RUNTIME=0 to skip the BridgeStan and RK densities.
#
# The densities are checked against the block written without statements: the
# two programs share every coordinate and transform, so their log densities
# differ by exactly the configured minus the default prior of the block's
# scales and correlation factor, evaluated at the constrained values.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra
using Distributions: Exponential, LKJCholesky, LogNormal, Normal, TDist, logpdf

const MM_RUNTIME = get(ENV, "BRM_MM_PRIORS_RUNTIME", "1") != "0"
const MM_CACHE = joinpath(tempdir(), "brm-mm-ranef-priors")

# Five levels shared by two membership columns; some rows have one member's
# weight zero, two rows have both (raw weights only).
const DF = (;
    g1 = ["a","b","c","a","b","c","d","a","d","b","c","d","e","a","e","b"],
    g2 = ["b","c","d","d","a","e","a","c","e","e","a","b","a","d","c","c"],
    w1 = [1.0,0.5,0.0,2.0,1.0,0.3,0.0,1.0,0.5,1.5,0.0,1.0,0.2,1.0,0.0,0.7],
    w2 = [0.0,0.5,1.0,0.0,1.0,0.7,0.0,1.0,0.5,0.5,1.0,0.0,0.8,1.0,0.0,0.3],
    z  = [1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0],
    x  = round.(sin.(1:16); digits=3),
    y  = round.(cos.(3 .* (1:16)); digits=3),
)
const LEVELS = ["a", "b", "c", "d", "e"]

code(sb) = StanBlocks.stan_code(sb)
build(b; kwargs...) = SBBRMI(b; mod=@__MODULE__, total_groups=(), kwargs...)
stanc_ok(sb) = StanBlocks.stanc_check(code(sb); warn_pedantic=false).ok
# Whether program `c` samples `name` (or an element slice of it) from `law`.
samples(c, name, law) = occursin(Regex(name * raw"(\[[^\]]*\])?\s*~ " * law), c)
# Printed relative to this file's module, so a law reads `Normal` both when the
# file runs alone and in `test/run.jl`'s fresh module, where `Main` holds no
# `Normal` and `show` would print `Distributions.Normal`.
described(sb) = sprint(show, brm_description(sb).priors; context=:module => @__MODULE__)
error_message(f) = try
    f()
    nothing
catch e
    sprint(showerror, e)
end

function instantiate(sb)
    mkpath(MM_CACHE)
    StanBlocks.stan_instantiate(sb; path=joinpath(MM_CACHE, string(hash(code(sb))) * ".stan"))
end

# The reporter's shape: a lone slope over exposure weights, used as given.
reporter = @brm DF begin
    mu ~ 1 + x + (0 + z | ch | mm(g1, g2; weights=(w1, w2), normalize=false))
    sd(mu, ch) ~ Normal(0.0, 0.2)
    y .~ Normal.(mu, 1.0)
end
reporter_default = @brm DF begin
    mu ~ 1 + x + (0 + z | ch | mm(g1, g2; weights=(w1, w2), normalize=false))
    y .~ Normal.(mu, 1.0)
end

# Per-margin scale priors (a block-wide one and a more specific one) and a
# correlation prior: the brm-use terms page's example.
slope = @brm DF begin
    mu ~ 1 + x + (1 + z | p | mm(g1, g2; weights=(w1, w2), normalize=false))
    sd(mu, p) ~ Exponential(2.0)
    sd(mu, p, z) ~ Normal(0.0, 0.2)
    cor(:, p) ~ LKJCholesky(2, 3.0)
    y .~ Normal.(mu, 1.0)
end
slope_default = @brm DF begin
    mu ~ 1 + x + (1 + z | p | mm(g1, g2; weights=(w1, w2), normalize=false))
    y .~ Normal.(mu, 1.0)
end
slope_idless = @brm DF begin
    mu ~ 1 + x + (1 + z | mm(g1, g2; weights=(w1, w2), normalize=false))
    y .~ Normal.(mu, 1.0)
end

# One block shared by two predictors, equal weights.
shared = @brm DF begin
    mu ~ 1 + x + (1 | p | mm(g1, g2))
    log(sigma) ~ 1 + (1 | p | mm(g1, g2))
    sd(:, p) ~ Exponential(1.5)
    cor(:, p) ~ LKJCholesky(2, 2.0)
    y .~ Normal.(mu, sigma)
end
shared_default = @brm DF begin
    mu ~ 1 + x + (1 | p | mm(g1, g2))
    log(sigma) ~ 1 + (1 | p | mm(g1, g2))
    y .~ Normal.(mu, sigma)
end

@stestset "an `|ID|` addresses a multi-membership block" begin
    sb = build(reporter)
    @test [(s.class, s.id, s.predictor) for s in ranef_effect_priors(parent(sb))] ==
          [(:sd, :ch, :mu)]
    @test ranefcoefnames(parent(sb), :ch) == [(; predictor=:mu, coefficient=:z, level=nothing)]
    c = code(sb)
    @test occursin("r_mu_ch_mm__g1__g2__w__w1__w2__raw = multi_membership_correlated(", c)
    @test samples(c, "b_ch_mm__g1__g2__w__w1__w2__raw_tau", raw"normal\(0\.0, 0\.2\);")
    block = only(ranef_blocks(sb))
    @test block.id === :ch
    @test block.group == (:g1, :g2)
    @test block.levels == LEVELS
    @test (block.n_terms, block.n_groups) == (1, 5)
    @test block.family === :ranef_correlated_draws_generic
    @test stanc_ok(sb)
    # The unconfigured block keeps the default emission.
    default_sb = build(reporter_default)
    @test only(ranef_blocks(default_sb)).family === :ranef_correlated_draws
    @test !samples(code(default_sb), "b_ch_mm__g1__g2__w__w1__w2__raw_tau", raw"normal\(0\.0, 0\.2\)")
    # A statement that sets no scale keeps the default emission byte for byte.
    law_only = @brm DF begin
        mu ~ 1 + x + (0 + z | ch | mm(g1, g2; weights=(w1, w2), normalize=false))
        ranef(:, ch) ~ Normal()
        y .~ Normal.(mu, 1.0)
    end
    @test code(build(law_only)) == code(default_sb)
    # The scientific description names the configured law.
    @test occursin("(:prior, :random_effect, :ch, (:g1, :g2), :sd, 1), :call, Normal, (0.0, 0.2)",
                   described(sb))
    @test !occursin("Normal, (0.0, 0.2)", described(default_sb))
end

@stestset "a membership column is not an address" begin
    # The reporter's spelling: `ch1` is one of the block's members, which the
    # block spans all of; the error says how to give the block an ID.
    by_member = @brm DF begin
        mu ~ 1 + x + (0 + z | mm(g1, g2; weights=(w1, w2), normalize=false))
        sd(mu, g1) ~ Normal(0.0, 0.2)
        y .~ Normal.(mu, 1.0)
    end
    for make in (() -> build(by_member), () -> RKBRMI(by_member))
        msg = error_message(make)
        @test msg isa String
        @test occursin("`g1`, a membership column of predictor `mu`'s " *
                       "`mm(g1, g2; weights=(w1, w2), normalize=false)` block", msg)
        @test occursin("(… | ID | mm(g1, g2; weights=(w1, w2), normalize=false))", msg)
    end
    # A column that also groups an ordinary block is that block's address.
    both = @brm DF begin
        mu ~ 1 + x + (1 | g1) + (0 + z | mm(g1, g2))
        sd(mu, g1) ~ Exponential(2.0)
        y .~ Normal.(mu, 1.0)
    end
    @test stanc_ok(build(both))
end

@stestset "per-margin scales and the correlation" begin
    sb = build(slope)
    @test ranefcoefnames(parent(sb), :p) == [(; predictor=:mu, coefficient=:Intercept, level=nothing),
                                             (; predictor=:mu, coefficient=:z, level=nothing)]
    c = code(sb)
    @test samples(c, "b_p_mm__g1__g2__w__w1__w2__raw_L", raw"lkj_corr_cholesky\(b_p_mm__g1__g2__w__w1__w2__raw_lkj_eta\);")
    @test BRM.stan_data(sb)[:b_p_mm__g1__g2__w__w1__w2__raw_lkj_eta] == 3.0
    # The block-wide scale prior, the more specific one for `z`, and the LKJ.
    for (address, law) in ((":sd, 1", "Exponential, (2.0,)"), (":sd, 2", "Normal, (0.0, 0.2)"),
                           (":correlation", "LKJCholesky, (2, 3.0)"))
        @test occursin("(:prior, :random_effect, :p, (:g1, :g2), $address), :call, $law",
                       described(sb))
    end
    @test only(ranef_blocks(sb)).family === :ranef_correlated_draws_generic
    @test stanc_ok(sb)
end

@stestset "one block shared by two predictors" begin
    sb = build(shared)
    @test ranefcoefnames(parent(sb), :p) == [(; predictor=:mu, coefficient=:Intercept, level=nothing),
                                             (; predictor=:sigma, coefficient=:Intercept, level=nothing)]
    block = only(ranef_blocks(sb))
    @test (block.id, block.group, block.n_terms) == (:p, (:g1, :g2), 2)
    c = code(sb)
    # Each predictor gathers its own column of the one block.
    @test count("= multi_membership_intercept(", c) == 2
    @test occursin("b_p_mm__g1__g2[:, 1]", c) && occursin("b_p_mm__g1__g2[:, 2]", c)
    @test samples(c, "b_p_mm__g1__g2_tau", raw"exponential\(\(1\.0 \./ 1\.5\)\);")
    @test BRM.stan_data(sb)[:b_p_mm__g1__g2_lkj_eta] == 2.0
    @test stanc_ok(sb)
    # A frozen replay re-codes the members through the fitted levels.
    @test reprocess(sb, DF).data == sb.data
end

@stestset "one `|ID|` names one `mm(...)` call" begin
    # Other weights are another block, as another grouping column would be.
    conflict = @brm DF begin
        mu ~ 1 + x + (1 | p | mm(g1, g2))
        log(sigma) ~ 1 + (1 | p | mm(g1, g2; weights=(w1, w2)))
        y .~ Normal.(mu, sigma)
    end
    with_column = @brm DF begin
        mu ~ 1 + x + (1 | p | mm(g1, g2))
        log(sigma) ~ 1 + (1 | p | g1)
        y .~ Normal.(mu, sigma)
    end
    for model in (conflict, with_column), make in (build, RKBRMI)
        msg = error_message(() -> make(model))
        @test msg isa String && occursin("conflicting grouping factors", msg)
    end
end

@stestset "statements an `|ID|` mm block cannot take yet" begin
    # Capability gaps, not wrong shapes: known values, Student-t laws and R2D2
    # decompositions have no multi-membership form yet, so each fails closed
    # in the statement's own spelling until it is built.
    known = @brm DF begin
        mu ~ 1 + x + (1 | p | mm(g1, g2))
        sd(:, p) = 0.5
        y .~ Normal.(mu, 1.0)
    end
    student = @brm DF begin
        mu ~ 1 + x + (1 | p | mm(g1, g2))
        ranef(:, p) ~ TDist(4.0)
        y .~ Normal.(mu, 1.0)
    end
    decomposed = @brm DF begin
        mu ~ 1 + x + (1 | p | mm(g1, g2))
        sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, reference_scale=1.0)
        y .~ Normal.(mu, 1.0)
    end
    for model in (known, student, decomposed)
        @test_broken (build(model); true)
        @test_broken (RKBRMI(model); true)
    end
end

# Constrained BridgeStan values of one parameter, keyed by index tuple (a
# scalar parameter's by `()`).
function stan_values(model, u, name)
    names = BridgeStan.param_names(model)
    values = BridgeStan.param_constrain(model, u)
    Dict((n == name ? () : Tuple(parse.(Int, split(n[ncodeunits(name)+2:end], '.')))) => v
         for (n, v) in zip(names, values) if n == name || startswith(n, name * "."))
end

lkj_delta(L, K, eta) = logpdf(LKJCholesky(K, eta), Cholesky(L, 'L', 0)) -
                       logpdf(LKJCholesky(K, 1.0), Cholesky(L, 'L', 0))

# Configured minus default prior of a block: `tau[k]` and `L`.
function prior_delta(tau, L, priors, eta)
    out = sum(logpdf(priors[k], tau[k]) - logpdf(Normal(), tau[k]) for k in eachindex(priors))
    isnothing(L) ? out : out + lkj_delta(L, size(L, 1), eta)
end

const CASES = (
    (; name="reporter", brmi=reporter, default=reporter_default,
       block=:b_ch_mm__g1__g2__w__w1__w2__raw, priors=(Normal(0.0, 0.2),), eta=1.0),
    (; name="slope", brmi=slope, default=slope_default,
       block=:b_p_mm__g1__g2__w__w1__w2__raw, priors=(Exponential(2.0), Normal(0.0, 0.2)), eta=3.0),
    (; name="shared", brmi=shared, default=shared_default,
       block=:b_p_mm__g1__g2, priors=(Exponential(1.5), Exponential(1.5)), eta=2.0),
)

MM_RUNTIME && @stestset "BridgeStan: the block takes the configured prior" begin
    for case in CASES
        configured = instantiate(build(case.brmi)).model
        default = instantiate(build(case.default)).model
        @test BridgeStan.param_unc_names(configured) == BridgeStan.param_unc_names(default)
        K = length(case.priors)
        for u in (zeros(BridgeStan.param_unc_num(configured)),
                  collect(range(-0.43, 0.51; length=BridgeStan.param_unc_num(configured))))
            block = string(case.block)
            tau_values = stan_values(configured, u, block * "_tau")
            tau = [tau_values[K == 1 && haskey(tau_values, ()) ? () : (k,)] for k in 1:K]
            L = K == 1 ? nothing : let L_values = stan_values(configured, u, block * "_L")
                [L_values[(i, j)] for i in 1:K, j in 1:K]
            end
            lp(m) = BridgeStan.log_density(m, u; propto=false, jacobian=true)
            @test lp(configured) - lp(default) ≈ prior_delta(tau, L, case.priors, case.eta) atol=1e-10 rtol=1e-10
        end
    end
end

# The `|ID|` block without statements is the ID-less block: the same density at
# the same coordinates, which differ only in the block's name.
MM_RUNTIME && @stestset "BridgeStan: an unconfigured `|ID|` block is the ID-less one" begin
    with_id = instantiate(build(slope_default)).model
    without = instantiate(build(slope_idless)).model
    rename(n) = replace(n, "b_p_mm__" => "b_mu_mm__")
    names = rename.(BridgeStan.param_unc_names(with_id))
    other = BridgeStan.param_unc_names(without)
    @test sort(names) == sort(other)
    position = Dict(n => i for (i, n) in enumerate(other))
    to_other = [position[n] for n in names]
    for u in (zeros(length(names)), collect(range(-0.43, 0.51; length=length(names))))
        v = similar(u)
        v[to_other] = u
        @test BridgeStan.log_density(with_id, u; propto=false, jacobian=true) ≈
              BridgeStan.log_density(without, v; propto=false, jacobian=true) atol=1e-10 rtol=1e-10
    end
end

# The default twin's coordinate for a configured one: per-margin scales
# `tau_k` are elements of the default `tau`.
rk_default_name(name) =
    Symbol(replace(string(name), r"\.tau_(\d+)$" => s".tau.\1"))

MM_RUNTIME && @stestset "RKBRMI: the block takes the configured prior" begin
    for case in CASES
        rk, problem = consumer_problem(case.brmi)
        rk_default, problem_default = consumer_problem(case.default)
        names = coordinate_names(rk.model.layout)
        default_names = coordinate_names(rk_default.model.layout)
        @test sort(rk_default_name.(names)) == sort(default_names)
        default_position = Dict(n => i for (i, n) in enumerate(default_names))
        to_default = [default_position[rk_default_name(n)] for n in names]
        K = length(case.priors)
        for u in (zeros(length(names)), collect(range(-0.43, 0.51; length=length(names))))
            u_default = similar(u)
            u_default[to_default] = u
            nt = getproperty(constrain(rk.model.layout, u), case.block)
            tau = hasproperty(nt, :tau) ? collect(nt.tau) :
                [only(getproperty(nt, Symbol(:tau_, k))) for k in 1:K]
            L = K == 1 ? nothing : nt.L
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            @test value - LogDensityProblems.logdensity(problem_default, u_default) ≈
                  prior_delta(tau, L, case.priors, case.eta) atol=1e-10 rtol=1e-10
            h = 1e-6
            numeric = map(eachindex(u)) do i
                up, dn = copy(u), copy(u)
                up[i] += h
                dn[i] -= h
                (LogDensityProblems.logdensity(problem, up) -
                 LogDensityProblems.logdensity(problem, dn)) / 2h
            end
            @test gradient ≈ numeric rtol=1e-5 atol=1e-6
        end
    end
end

# RKBRMI lowers a shared `|ID|` mm block as one component whose draws every
# predictor naming the ID reads through its rows' members, equally weighted.
# Without statements its scales are half-normal (Stan's unnormalized
# `std_normal()` on a positive value) and its correlation `LKJ(1)`, as SBBRMI's
# `ranef_correlated_draws` block is.
MM_RUNTIME && @stestset "RKBRMI: a shared `|ID|` mm block, by hand" begin
    for (model, scale, eta) in ((shared, Exponential(1.5), 2.0), (shared_default, Normal(), 1.0))
        rk, problem = consumer_problem(model)
        layout = rk.model.layout
        level = Dict(l => i for (i, l) in enumerate(LEVELS))
        rows = eachindex(DF.y)
        for u in (zeros(layout.total), collect(range(-0.43, 0.51; length=layout.total)))
            nt = constrain(layout, u)
            block = nt.b_p_mm__g1__g2
            beta, log_sigma = nt.pop_mu.beta_pop, nt.sigma_Intercept
            # diag(tau) * L * z_g for each level g
            b = [(block.tau .* block.L) * block.z[g, :] for g in eachindex(LEVELS)]
            member(i, k) = (b[level[DF.g1[i]]][k] + b[level[DF.g2[i]]][k]) / 2
            mu = [beta[1] + beta[2] * DF.x[i] + member(i, 1) for i in rows]
            sigma = [exp(log_sigma + member(i, 2)) for i in rows]
            likelihood = sum(logpdf(Normal(mu[i], sigma[i]), DF.y[i]) for i in rows)
            prior = sum(logpdf(Normal(), v) for v in beta) + logpdf(Normal(), log_sigma) +
                sum(logpdf(scale, t) for t in block.tau) +
                logpdf(LKJCholesky(2, eta), Cholesky(block.L, 'L', 0)) +
                sum(logpdf(Normal(), v) for v in block.z)
            @test LogDensityProblems.logdensity(problem, u) ≈
                  likelihood + prior + ReactiveKernelsPPL.logjac(layout, u) atol=1e-10 rtol=1e-10
        end
    end
end
