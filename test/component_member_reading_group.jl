module ComponentMemberReadingGroupTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
import BayesianRegressionModels: _rk_observation_source!
import SpecialFunctions

# A record member with its own reading-level group whose readings are scored
# by a custom censored family, beside an ungrouped member observed by a
# Normal (the shape of a downstream PKPD consumer's joint model, snag
# rk-reading-group-f441f9b9). Members differ in structure, so each has a member
# batch of its own. The grouped batch's per-cell latent `z` gives RKPPL a
# data-only private column, the position of each member cell. No response
# statement reads that batch, because its readings are scored as custom
# log densities. RKPPL 0.1.330 refused the bind ("… has no axis"); 0.1.331
# keeps the column on the plate's own axis.
StanBlocks.@deffun begin
    left_normal_lpdfs(y::vector[n], mu::vector[n], sigma::real,
            censor_hi::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            if censor_hi[i] > 0
                rv[i] = normal_lcdf_stable(log(censor_hi[i]), mu[i], sigma)
            else
                rv[i] = normal_lpdf(y[i], mu[i], sigma)
            end
        end
        rv
    end
    @lhs @lpxf left_normal_lpdf(y::vector[n], mu::vector[n], sigma::real,
            censor_hi::vector[n])::real =
        sum(left_normal_lpdfs(y, mu, sigma, censor_hi))
    left_normal_rng(vector[n], mu::vector[n], sigma::real,
            censor_hi::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = normal_rng(mu[i], sigma)
        end
        rv
    end
end

# The same law as one RK scalar log density: a reading with a positive
# `censor_hi` scores the Normal CDF at `log(censor_hi)`, any other its density.
# Both backends differentiate the CDF exactly (`normal_lcdf_stable` in Stan,
# `logerfc` here); Stan's own `normal_lcdf` derivative is approximate.
function _rk_observation_source!(definitions, bindings, entry, ::typeof(left_normal))
    logerfc = Symbol(entry, :_logerfc)
    push!(bindings, logerfc => SpecialFunctions.logerfc)
    push!(definitions, :(ReactiveKernels.@kernel $entry(value, mu, sigma, censor_hi) = begin
        z = censor_hi > 0 ? (log(censor_hi) - mu) / sigma : (value - mu) / sigma
        lp = censor_hi > 0 ? $logerfc(-z / sqrt(2.0)) - log(2.0) :
            -0.5 * log(2 * pi) - log(sigma) - 0.5 * z * z
        return lp
    end))
    :done
end

@brm function reading_block(entry, trajectory)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    effect(base, Intercept) ~ Normal(0.0, 1.0)
    scale ~ LogNormal(log(0.5), 1.0)
    if entry.grouped
        reading_effect ~ 0 + (1 | entry.reading_group)
        sd(reading_effect, entry.reading_group) ~ Normal(0.0, entry.group_sd)
        curve = entry.reading_weight .* reading_effect
    else
        curve = entry.no_curve
    end
    @plate for s in eachindex(entry.stack)
        loc[s] = base[entry.subject_rows[s]] .+ trajectory[s][entry.stack[s]] .+
            curve[entry.time_rows[s]]
    end
    if entry.censored
        @plate for s in eachindex(entry.y)
            entry.y[s] .~ left_normal.(loc[s], scale, entry.censor_hi[s])
        end
    else
        @plate for s in eachindex(entry.y)
            entry.y[s] .~ Normal.(loc[s], scale)
        end
    end
    return (; base, scale, curve, loc)
end

const blocks = @brm begin
    log_k ~ 1 + (1 | p | subject)
    shift ~ Normal(0, 1)
    z ~ Normal(shift, 1)
    @plate for i in eachindex(read_time)
        conc = exp.(-exp(log_k[i]) .* read_time[i])
        pk[i] .~ Normal.(conc, 0.3)
        endpoint_conc[i] = conc
    end
    for entry in endpoint_entries
        endpoints[entry.id] ~ reading_block(entry, endpoint_conc)
    end
end

# One record per block: per subject, its readings' positions in the subject's
# stacked read vector (`stack`) and on the block's flat reading axis
# (`time_rows`).
function block_entry(id; grouped, censored, stack, y, levels=Int[], censor_hi=nothing)
    n = sum(length, y)
    starts = cumsum([0; length.(y)[1:end-1]])
    (; id, grouped, censored, stack, y, subject=collect(1:3),
       subject_rows=[fill(s, length(y[s])) for s in eachindex(y)],
       time_rows=[collect(starts[s] .+ (1:length(y[s]))) for s in eachindex(y)],
       no_curve=zeros(n), reading_group=grouped ? levels : fill(1, n),
       reading_weight=grouped ? ones(n) : zeros(n), group_sd=grouped ? 0.5 : 1.0,
       censor_hi=censor_hi === nothing ? [zeros(length(v)) for v in y] : censor_hi)
end

@stestset "A grouped record member scored by a custom law binds on RK" begin
    # Readings of two analytical runs on the grouped block, one of them
    # left-censored; subject 3 has no grouped readings and no PK.
    alt = block_entry(:alt; grouped=true, censored=true,
        stack=[[1, 2, 3], [1, 2], Int[]], y=[[0.1, 0.6, 1.2], [-0.3, 0.4], Float64[]],
        levels=[1, 1, 2, 1, 2], censor_hi=[[0.0, 0.0, 0.0], [exp(-0.3), 0.0], Float64[]])
    anc = block_entry(:anc; grouped=false, censored=false,
        stack=[[1, 2], [2, 3], [1]], y=[[0.5, -0.8], [0.2, -0.6], [0.1]])
    data = (; subject=[1, 2, 3], read_time=[[24.0, 96.0, 170.0], [24.0, 60.0, 72.0], [25.0]],
        pk=[[0.8, 0.5, 0.1], [0.7, 0.2, 0.1], [0.0]], z=0.5, endpoint_entries=[alt, anc])
    saved = deepcopy(data)
    m = blocks(data)
    rk, problem = consumer_problem(m)
    names = coordinate_names(rk.model.layout)
    # The grouped member's two run effects are its own coordinates.
    @test count(name -> occursin("reading_effect", string(name)), names) == 3
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "member-reading-group-censored"; mod=@__MODULE__).model
    transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan))
    n = length(transport)
    @test n == length(names)
    for u in (zeros(n), collect(range(-0.4, 0.35; length=n)), [0.3sin(i) for i in 1:n])
        v = brm_rk_point_to_stan(transport, u)
        @test brm_stan_point_to_rk(transport, v) ≈ u
        value, gradient = BridgeStan.log_density_gradient(stan, v; propto=false)
        rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test rk_value ≈ brm_stan_logdensity_to_rk(transport, u, value) atol=1e-8 rtol=1e-10
        @test rk_gradient ≈ brm_stan_gradient_to_rk(transport, u, gradient) atol=1e-8 rtol=1e-9
        @test brm_check_coordinate_transport(transport, rk, stan, u).max_error < 1e-8
    end
    @test isequal(data, saved)
end
end
