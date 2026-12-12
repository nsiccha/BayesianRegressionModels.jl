# Repeated plain terms are independent; only a shared explicit ID joins them.
# Decision: BayesianRegressionModels:snag.two-unlabelled-r-acd05a7c/decisions/2026-11-30T12-35-31-043-1nuuqvm
# Run: julia --project=test test/ranef_repeated_blocks.jl [filter...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random

const REPEATED_DF = (; g=repeat(1:4; inner=6),
    stratum=repeat(1:2; inner=12),
    x=repeat(collect(range(-0.8, 0.9; length=6)), 4),
    a=repeat([0., 0., 0., 1., 1., 0.], 4),
    b=repeat([0., 1., 1., 0., 0., 0.], 4),
    c=categorical(repeat(["a", "b", "c"], 8)), y=sin.(1.:24.))
repeat_sb(b; kwargs...) = SBBRMI(b; mod=@__MODULE__, total_groups=(), kwargs...)
repeat_code(b; kwargs...) = StanBlocks.stan_code(repeat_sb(b; kwargs...))

const repeated_plain = @brm REPEATED_DF begin
    mu ~ 1 + (1 + x | g) + (0 + a + b | g)
    y .~ Normal.(mu, 1.)
end
const repeated_prior = @brm REPEATED_DF begin
    mu ~ 1 + (1 + x | g) + (0 + a + b | g)
    sd(mu, g) ~ Normal(0, 1)
    sd(mu, g, x) = 0.7
    y .~ Normal.(mu, 1.)
end
const repeated_twin = @brm REPEATED_DF begin
    mu ~ 1 + (1 + x | mu__g | g) + (0 + a + b | mu__g__block__2 | g)
    sd(:, mu__g) ~ Normal(0, 1)
    sd(mu, mu__g, x) = 0.7
    sd(:, mu__g__block__2) ~ Normal(0, 1)
    y .~ Normal.(mu, 1.)
end
const repeated_shared = @brm REPEATED_DF begin
    mu ~ 1 + (1 + x | joint | g) + (0 + a + b | joint | g)
    y .~ Normal.(mu, 1.)
end
const repeated_merged = @brm REPEATED_DF begin
    mu ~ 1 + (1 + x + a + b | joint | g)
    y .~ Normal.(mu, 1.)
end

@stestset "repeated plain blocks: independent covariance and sd fanout" begin
    for brmi in (repeated_plain, repeated_prior)
        sb = repeat_sb(brmi)
        data = BRM.stan_data(sb)
        @test data[:n_terms_mu__g_g] == 2
        @test data[:n_terms_mu__g__block__2_g] == 2
        @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
        rk = RKBRMI(brmi)
        @test length.(getproperty.(rk.plan.ranef_buckets, :margins)) == [2, 2]
        @test getproperty.(rk.plan.ranef_buckets, :id) == [:mu__g, :mu__g__block__2]
        resolved = parent(sb)
        @test BRM._brm_resolve_prior_addresses(resolved) === resolved
        @test StanBlocks.stan_code(reprocess(sb, REPEATED_DF)) == StanBlocks.stan_code(sb)
    end
    @test repeat_code(repeated_prior) == repeat_code(repeated_twin)
    # Other supported parameterizations keep the same block separation.
    for kwargs in ((; centered_groups=(:g,)), (; total_groups=:auto))
        a = SBBRMI(repeated_prior; mod=@__MODULE__, kwargs...)
        b = SBBRMI(repeated_twin; mod=@__MODULE__, kwargs...)
        @test StanBlocks.stan_code(a) == StanBlocks.stan_code(b)
    end
    # The reporter also has a two-margin block beside a scalar slope.
    two_one = @brm REPEATED_DF begin
        mu ~ 1 + (1 + x | g) + (0 + a | g)
        sd(mu, g) ~ Normal(0, 1)
        y .~ Normal.(mu, 1.)
    end
    @test length.(getproperty.(RKBRMI(two_one).plan.ranef_buckets, :margins)) == [2, 1]
    @test BRM.stan_data(repeat_sb(two_one))[:n_terms_mu__g__block__2_g] == 1
    # A repeated scalar intercept retains its ordinary lognormal scale even
    # though separation uses the shared-ID implementation.
    scalar = @brm REPEATED_DF begin
        mu ~ 1 + (1 | g) + (0 + x | g)
        y .~ Normal.(mu, 1.)
    end
    @test occursin("b_mu__g_g_tau ~ lognormal(0.0, 1.0);", repeat_code(scalar))
    # Two intercepts have identical public margin names in different blocks;
    # a grouping-column scale still reaches both.
    duplicates = @brm REPEATED_DF begin
        mu ~ 1 + (1 + x | g) + (1 + a | g)
        sd(mu, g, Intercept) = 0.4
        y .~ Normal.(mu, 1.)
    end
    @test length(RKBRMI(duplicates).plan.ranef_buckets) == 2
    @test StanBlocks.stanc_check(repeat_code(duplicates); warn_pedantic=false).ok
end

@stestset "repeated explicit ID: one joint block and one gather" begin
    @test repeat_code(repeated_shared) == repeat_code(repeated_merged)
    for brmi in (repeated_shared, repeated_merged)
        rk = RKBRMI(brmi)
        @test length(rk.plan.ranef_buckets) == 1
        @test length(only(rk.plan.ranef_buckets).margins) == 4
    end
    # A sibling intercept determines categorical coding for the whole shared
    # block. Separate plain terms instead keep each term's own coding.
    split = @brm REPEATED_DF begin
        mu ~ 1 + (1 | joint | g) + (0 + c | joint | g)
        y .~ Normal.(mu, 1.)
    end
    merged = @brm REPEATED_DF begin
        mu ~ 1 + (1 + c | joint | g)
        y .~ Normal.(mu, 1.)
    end
    plain = @brm REPEATED_DF begin
        mu ~ 1 + (1 | g) + (0 + c | g)
        y .~ Normal.(mu, 1.)
    end
    @test repeat_code(split) == repeat_code(merged)
    @test length(only(RKBRMI(split).plan.ranef_buckets).margins) == 3
    @test length.(getproperty.(RKBRMI(plain).plan.ranef_buckets, :margins)) == [1, 3]
    sb = repeat_sb(plain)
    subset = (; (k => v[[1, 4, 7, 10]] for (k, v) in pairs(REPEATED_DF))...)
    replay = reprocess(sb, subset; resample_groups=(:g,))
    @test BRM.stan_data(replay)[:n_terms_mu__g__block__2_g] == 3
    @test StanBlocks.stanc_check(StanBlocks.stan_code(replay); warn_pedantic=false).ok
end

@stestset "shared-ID columns retain interleaved predictor order" begin
    brmi = @brm REPEATED_DF begin
        mu ~ 1 + (1 | joint | g) + (0 + c | joint | g)
        aux ~ 1 + (0 + x | joint | g)
        y .~ Normal.(mu + aux, 1.)
    end
    context = BRM._brm_backend_context(brmi)
    ds = context.group_declarations
    # Exercise the collector's declaration-order contract independently of
    # the macro currently keeping each formula's declarations adjacent.
    interleaved = [ds[1], ds[3], ds[2]]
    buckets = BRM._sb_collect_id_buckets(interleaved)
    @test [(m.predictor, m.coefficient) for m in
        BRM._sb_id_bucket_margins(only(values(buckets)))] ==
        [(:mu, :Intercept), (:aux, :x), (:mu, :c_dummy_2), (:mu, :c_dummy_3)]
    data = Dict{Symbol,Any}(BRM._SB_GROUP_COLUMNS_KEY => Dict{Symbol,Union{Nothing,Some}}())
    lookup = BRM._sb_emit_id_buckets!(Any[], data, buckets)
    @test lookup[(:mu, (:joint, :g))].cols == [1, 3, 4]
    @test lookup[(:aux, (:joint, :g))].cols == [2]
    margins = BRM._RKRanefMargin[]
    slices = Tuple{Symbol,Vector{Int}}[]
    BRM._rk_bucket_margins!(margins, slices, context,
        Any[(d.predictor, d) for d in interleaved], :joint,
        Dict{Symbol,AbstractVector}(), Set{Symbol}(), BRM._RKDerivedSpec[], "random effect")
    @test [(m.predictor, m.coefficient) for m in margins] ==
        [(:mu, :Intercept), (:aux, :x), (:mu, :c_dummy_b), (:mu, :c_dummy_c)]
    @test slices == [(:mu, [1, 3, 4]), (:aux, [2])]
end

@stestset "repeated stratified blocks and correlation ambiguity" begin
    plain = @brm REPEATED_DF begin
        mu ~ 1 + (1 + x | gr(g; by=stratum)) + (0 + a + b | gr(g; by=stratum))
        sd(mu, g) ~ Normal(0, 1)
        y .~ Normal.(mu, 1.)
    end
    shared = @brm REPEATED_DF begin
        mu ~ 1 + (1 + x | joint | gr(g; by=stratum)) + (0 + a + b | joint | gr(g; by=stratum))
        y .~ Normal.(mu, 1.)
    end
    @test length.(getproperty.(RKBRMI(plain).plan.ranef_buckets, :margins)) == [2, 2]
    @test length(only(RKBRMI(shared).plan.ranef_buckets).margins) == 4
    @test StanBlocks.stanc_check(repeat_code(plain); warn_pedantic=false).ok
    @test StanBlocks.stanc_check(repeat_code(shared); warn_pedantic=false).ok
    ambiguous = @brm REPEATED_DF begin
        mu ~ 1 + (1 + x | g) + (0 + a + b | g)
        cor(mu, g) ~ LKJCholesky(2, 1.)
        y .~ Normal.(mu, 1.)
    end
    # Refused: cor must identify exactly one covariance block (06ntfvg and
    # this snag's independent-block design choice 1nuuqvm).
    for backend in (repeat_sb, RKBRMI)
        @test_throws "distinct `|ID|`" backend(ambiguous)
    end
end

@stestset "repeated blocks: RK/Stan density and gradient agreement" begin
    for (label, brmi) in (("independent", repeated_prior), ("shared", repeated_shared))
        rk, problem = consumer_problem(brmi)
        sb = repeat_sb(brmi)
        stan = consumer_stan(brmi, "repeated_blocks_" * label)
        transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
        n = length(transport)
        # This detects duplicated RK gathers as well as wrong covariance or
        # scale selection, beyond successful construction and matching counts.
        for u in (zeros(n), collect(range(-0.27, 0.31; length=n)))
            stan_u = brm_rk_point_to_stan(transport, u)
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            sg = similar(stan_u)
            sv, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, sg;
                propto=false, jacobian=true)
            @test value ≈ sv + transport.logdensity_offset atol=2e-10 rtol=2e-11
            @test gradient ≈ brm_stan_gradient_to_rk(transport, u, sg) atol=3e-9 rtol=2e-9
        end
    end
end
