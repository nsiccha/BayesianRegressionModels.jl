# test/interval_censored_predictor.jl — predictor-side interval evidence.

using Test
using BayesianRegressionModels
using StanBlocks
using LogDensityProblems

const ICP_CACHE = joinpath(tempdir(), "brm-interval-censored-predictor")
const ICP_RUNTIME = get(ENV, "BRM_INTERVAL_PREDICTOR_RUNTIME", "1") != "0"

const ICP_DF = (;
    y=[401.0, 408.0, 415.0, 411.0, 419.0, 423.0],
    conc=[0.7, 0.25, 1.2, 0.4, 1.8, 0.15],
    lloq=[0.25, 0.25, 0.4, 0.4, 0.15, 0.15],
    subject=[1, 1, 2, 2, 3, 3],
)

icp_model(df=ICP_DF) = @brm df begin
    y .~ Normal.(mu, 1.)
    mu ~ 1 + interval_censored(conc; upper=lloq) +
          (1 + interval_censored(conc; upper=lloq) | subject)
    effect(mu, conc) ~ Normal(0., 3.)
    latent(mu, interval_censored(conc)) ~ Normal(0.5, 2.)
end

@testset "interval-censored predictor lowering and replay" begin
    brmi = icp_model()
    spec = only(term_priors(brmi))
    @test spec.class === :term_latent
    @test spec.term === Symbol("interval_censored(conc)")
    @test popcoefnames(brmi, :mu) == [:Intercept, :conc]
    @test [(p.predictor, p.coefficient) for p in effect_priors(brmi)] ==
          [(:mu, :conc)]

    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb.model)
    @test StanBlocks.stan.transpiles(sb.model)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok

    suffix = :conc_lloq
    exact_key = Symbol(:icp_exact_, suffix)
    lower_key = Symbol(:icp_lower_, suffix)
    upper_key = Symbol(:icp_upper_, suffix)
    exact_index_key = Symbol(:Jexact_, suffix)
    interval_index_key = Symbol(:Jinterval_, suffix)
    @test sb.data[exact_key] == [0.7, 1.2, 1.8]
    @test sb.data[lower_key] == [0.0, 0.0, 0.0]
    @test sb.data[upper_key] == [0.25, 0.4, 0.15]
    @test sb.data[exact_index_key] == [1, 3, 5]
    @test sb.data[interval_index_key] == [2, 4, 6]

    # The fixed and random slopes reference one merged predictor. There is one
    # bounded parameter vector and one prior, even though the term appears twice.
    latent_name = "interval_censored_conc_lloq_x_interval"
    @test length(findall(latent_name * " ~ conditioning_normal", code)) == 1
    @test length(findall("vector<lower=" * String(lower_key), code)) == 1
    @test !occursin("normal(" * latent_name * ",", code) # no error-in-variable likelihood
    @test length(findall("conc", code)) > 3

    # One hidden value per censored row, between that row's limits: a frozen
    # replay keeps the fitted censored rows and limits, or the first of them.
    first_rows(n) = map(c -> c[1:n], ICP_DF)
    @test reprocess(sb, ICP_DF).data == sb.data
    leading = reprocess(sb, first_rows(4))
    @test leading.data[upper_key] == [0.25, 0.4]
    @test leading.data[interval_index_key] == [2, 4]
    # A measured value belongs to no hidden one.
    measured = reprocess(sb, merge(ICP_DF, (; conc=[0.9, 0.25, 1.1, 0.4, 2.0, 0.15])))
    @test measured.data[exact_key] == [0.9, 1.1, 2.0]
    @test measured.data[upper_key] == sb.data[upper_key]

    changed = merge(ICP_DF, (;
        conc=[0.1, 0.3, 1.4, 0.5, 2.0, 0.2],
        lloq=[0.1, 0.3, 0.4, 0.5, 0.15, 0.2],
    ))
    refused = ["`interval_censored(conc; upper=lloq)` holds one hidden value per censored row",
               "cannot predict them", "freeze_constants=false"]
    for other in (changed, map(reverse, ICP_DF),
                  # the same censored rows, one with another limit
                  merge(ICP_DF, (; conc=[0.7, 0.3, 1.2, 0.4, 1.8, 0.15],
                                   lloq=[0.25, 0.3, 0.4, 0.4, 0.15, 0.15])),
                  # one censored row was measured, all of them, or a row more
                  merge(ICP_DF, (; conc=[0.7, 0.5, 1.2, 0.4, 1.8, 0.15])),
                  merge(ICP_DF, (; conc=[0.7, 0.5, 1.2, 0.8, 1.8, 0.5])),
                  map(c -> [c; c[1]], ICP_DF))
        @test_throws refused reprocess(sb, other)
    end
    @test_throws refused reprocess(sb, changed; resample_groups=[:subject])
    @test reprocess(sb, ICP_DF; resample_groups=[:subject]).data[upper_key] == sb.data[upper_key]

    # Stan sees a tie in both cases. The first adds a censored row, the
    # second preserves the fitted rows and limits.
    conc = BigFloat.(ICP_DF.conc)
    conc[1] = nextfloat(BigFloat(ICP_DF.lloq[1]))
    rounded = merge(ICP_DF, (; conc))
    @test_throws refused reprocess(sb, rounded)
    @test reprocess(sb, rounded; freeze_constants=false).data[interval_index_key] == [1, 2, 4, 6]
    lloq = BigFloat.(ICP_DF.lloq)
    lloq[2] = prevfloat(lloq[2])
    @test reprocess(sb, merge(ICP_DF, (; lloq))).data[interval_index_key] == [2, 4, 6]

    refit = reprocess(sb, changed; freeze_constants=false)
    @test refit.data[exact_key] == [1.4, 2.0]
    @test refit.data[lower_key] == [0.0, 0.0, 0.0, 0.0]
    @test refit.data[upper_key] == [0.1, 0.3, 0.5, 0.2]
    @test refit.data[exact_index_key] == [3, 5]
    @test refit.data[interval_index_key] == [1, 2, 4, 6]
    # The rows of the new fit are the ones a later replay is held to.
    @test reprocess(refit, changed).data[upper_key] == refit.data[upper_key]
    @test_throws refused reprocess(refit, ICP_DF)
end

@testset "bounded latent predictor has finite density and gradient" begin
    if ICP_RUNTIME
        sb = SBBRMI(icp_model(); mod=@__MODULE__)
        code = StanBlocks.stan_code(sb.model)
        mkpath(ICP_CACHE)
        problem = StanBlocks.stan_instantiate(
            sb.model; path=joinpath(ICP_CACHE, string(hash(code)) * ".stan"))
        n = LogDensityProblems.dimension(problem)
        q = [0.03 * ((i % 7) - 3) for i in 1:n]
        lp, gradient = LogDensityProblems.logdensity_and_gradient(problem, q)
        @test isfinite(lp)
        @test length(gradient) == n
        @test all(isfinite, gradient)
    else
        @info "Skipping BridgeStan interval-predictor runtime gate"
        @test true
    end
end

@testset "all rows may be interval-censored" begin
    all_interval = merge(ICP_DF, (;
        conc=fill(0.25, 6),
        lloq=fill(0.25, 6),
    ))
    sb = SBBRMI(icp_model(all_interval); mod=@__MODULE__)
    @test isempty(sb.data[:icp_exact_conc_lloq])
    @test StanBlocks.stanc_check(
        StanBlocks.stan_code(sb.model); warn_pedantic=false).ok
end

@testset "invalid interval evidence is refused" begin
    bad_order = merge(ICP_DF, (;
        conc=[0.7, 0.2, 1.2, 0.4, 1.8, 0.15],
    ))
    @test_throws "row 2 has `conc`" SBBRMI(icp_model(bad_order); mod=@__MODULE__)

    all_exact = merge(ICP_DF, (; conc=[0.7, 0.6, 1.2, 0.8, 1.8, 0.5]))
    @test_throws "has no BLOQ rows" SBBRMI(icp_model(all_exact); mod=@__MODULE__)

    missing_upper = @brm ICP_DF begin
        y .~ Normal.(mu, 1.)
        mu ~ 1 + interval_censored(conc)
    end
    @test_throws "requires `upper`" SBBRMI(missing_upper; mod=@__MODULE__)

    invalid_lower = @brm ICP_DF begin
        y .~ Normal.(mu, 1.)
        mu ~ 1 + interval_censored(conc; upper=lloq, lower=0.3)
    end
    @test_throws "requires lower < LLOQ" SBBRMI(invalid_lower; mod=@__MODULE__)
end

@testset "bounded latent model differs from LLOQ/2 substitution" begin
    half_df = merge(ICP_DF, (;
        conc_half=[0.7, 0.125, 1.2, 0.2, 1.8, 0.075],
    ))
    half = @brm half_df begin
        y .~ Normal.(mu, 1.)
        mu ~ 1 + conc_half
    end
    half_code = StanBlocks.stan_code(SBBRMI(half; mod=@__MODULE__).model)
    interval_code = StanBlocks.stan_code(SBBRMI(icp_model(); mod=@__MODULE__).model)
    @test !occursin("conditioning_normal", half_code)
    @test !occursin("icp_lower_conc_lloq", half_code)
    @test occursin("conditioning_normal", interval_code)
    @test occursin("icp_lower_conc_lloq", interval_code)
end
