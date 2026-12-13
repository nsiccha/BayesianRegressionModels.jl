# Count-reading `condition_groups`: replay draws of one new site's level given
# its count, against the exact posterior by quadrature (zero, small and large
# counts; Poisson and NB2 readings).
# julia --project=test research/condition_groups_count/exp1.jl [poisson] [nb2]
using BayesianRegressionModels, StanBlocks, BridgeStan, Statistics, Printf

const pois = @brm begin
    level ~ 0 + (1 | site)
    log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
    prev_total .~ Poisson.(m_prev)
    log(mu) ~ 0 + offset(level)
    count .~ NegativeBinomial2.(mu, 3.)
end
const nb2 = @brm begin
    level ~ 0 + (1 | site)
    log(m_prev) ~ 0 + offset(level) + offset(log_n_prev)
    prev_total .~ NegativeBinomial2.(m_prev, 2.)
    log(mu) ~ 0 + offset(level)
    count .~ NegativeBinomial2.(mu, 3.)
end
const train = (; site=1:4, log_n_prev=log.([3., 4., 5., 6.]), prev_total=[3, 0, 7, 2], count=[3, 2, 4, 1])

# Exact posterior of the standardized level x (scale 1 at the zero point) by quadrature.
function quadrature(y, logn; phi=Inf)
    grid = -12:1e-3:12
    ll(x) = phi == Inf ? y * (x + logn) - exp(x + logn) :
        y * (x + logn) - (y + phi) * log(phi + exp(x + logn))
    lw = [-x^2 / 2 + ll(x) for x in grid]
    w = exp.(lw .- maximum(lw)); w ./= sum(w)
    m = sum(w .* grid)
    (; mean=m, sd=sqrt(sum(w .* (grid .- m) .^ 2)))
end

dir = mktempdir()
# `julia exp1.jl nb2` runs only the NB2 case (each family compiles one Stan model).
const cases = (poisson=("Poisson", pois, Inf), nb2=("NB2 shape 2", nb2, 2.0))
for (label, builder, phi) in (isempty(ARGS) ? values(cases) : [cases[Symbol(a)] for a in ARGS])
    sb = SBBRMI(builder(train); mod=@__MODULE__, total_groups=())
    for (k, y) in enumerate((0, 3, 40))
        replay = reprocess(sb, (; site=[42], prev_total=[y], log_n_prev=[log(10.)]);
                           condition_groups=(site=:prev_total,))
        if k == 1
            println("==== $label replay Stan program")
            println(StanBlocks.stan_code(replay)); flush(stdout)
        end
        target = StanBlocks.stan_instantiate(replay; path=joinpath(dir, "r_$(label[1])$(k).stan")).model
        v = zeros(length(BridgeStan.param_unc_names(target)))
        names = string.(BridgeStan.param_names(target; include_tp=true, include_gq=true))
        col = only(findall(==("level.1"), names))
        t = @elapsed draws = [BridgeStan.param_constrain(target, v; include_tp=true, include_gq=true,
                              rng=BridgeStan.StanRNG(target, 1000 + i))[col] for i in 1:20000]
        q = quadrature(y, log(10.); phi)
        @printf("%-12s y=%3d  draws mean % .4f sd %.4f | exact mean % .4f sd %.4f | mean z %.2f  (%.2f s)\n",
                label, y, mean(draws), std(draws), q.mean, q.sd,
                (mean(draws) - q.mean) / (q.sd / sqrt(length(draws))), t)
    end
end
