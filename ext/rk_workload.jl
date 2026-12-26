# The opt-in precompile workload: one model, built once while this image is
# written, so that its planning, lowering and kernel construction are native
# code in the image (`BRM._WORKLOADS`, src/precompile.jl).
#
# The model is made up and its numbers mean nothing. Beds of a greenhouse are
# watered weekly; a few sensors, a harvest and a tasting panel look at them. It
# writes each kind of statement of the explicit Julia syntax once or twice:
# scalar and declared-vector laws, random walk, covariate and varying-intercept
# predictors with their priors, delay masses, scalar, vector and matrix values,
# functions of the model's own, `@plate` cells with and without a series,
# `@scan`, and one response of each common family. What compiles depends on the
# kinds of statement and the types they read, so a statement whose kind is
# already here adds build time and saves nothing.
module _RKWorkload
using BayesianRegressionModels
const Distributions = BayesianRegressionModels.Distributions
using .Distributions
using BayesianRegressionModels.LogExpFunctions: logistic, logit

# Functions of the model's own, over one series and over a table of them.
function soaked(w::AbstractVector, x::AbstractVector)
    out = zeros(promote_type(eltype(w), eltype(x)), length(x))
    for t in eachindex(x), d in 1:min(t, length(w))
        out[t] += w[d] * x[t - d + 1]
    end
    out
end
function soaked(w::AbstractVector, x::AbstractMatrix)
    out = zeros(promote_type(eltype(w), eltype(x)), size(x))
    for j in axes(x, 2), t in axes(x, 1), d in 1:min(t, length(w))
        out[t, j] += w[d] * x[t - d + 1, j]
    end
    out
end
end_to_end(cells) = reduce(vcat, cells)

const BEDS, WEEKS = 3, 8
data() = (;
    n_bed=BEDS, n_week=WEEKS, n_jolt=BEDS * (WEEKS - 1), week=1:WEEKS,
    degrees=[4.0, 3.0, 2.0], sun=[0.1, -0.2, 0.4, 0.3, -0.1, 0.0, 0.2, -0.3],
    area=[1.0, 2.0, 1.5], neighbours=[1.0 0.2 0.0; 0.2 1.0 0.2; 0.0 0.2 1.0],
    rows=[0.5 0.5 0.0; 0.0 0.5 0.5], gardener=[1, 2, 3, 4], head=2,
    visits=[3, 1, 4, 2, 5, 2, 6, 3], fruit=[5, 9, 4, 12, 7, 11, 3, 8],
    moist=[0.4, 1.2, 0.7, 2.0], moist_max=fill(3.0, 4), seen=[1, 3, 5, 8],
    green=[0.2, 0.5, 0.4, 0.7], scale_y=[1.1, 0.8], scale_se=[0.2, 0.3],
    back=[0, 1, 2],
    probe=[[0.4, 0.1, 0.3], [0.2, 0.9, 0.5], [1.0, 0.7, 0.2], [0.3, 0.8, 0.6]],
    tasted=[2, 5, 7], cup=[[1, 2, 3], [1, 2, 3], [1, 2, 3]],
    liked=[[4, 2, 1], [3, 3, 2], [5, 1, 1]], tasters=[[9, 5, 3], [10, 7, 4], [8, 3, 2]],
    flavour=[0.4 0.1 0.2 0.3; 0.2 0.3 0.3 0.2; 0.1 0.4 0.2 0.3],
    shelf=[mod1(i * j, WEEKS + 1) for i in 1:WEEKS, j in 1:3])

source() = quote
    # laws
    dose ~ truncated(Normal(1.5, 0.5); lower=1)
    noise ~ truncated(Normal(0.5, 0.5); lower=0)
    leak ~ truncated(Normal(0, 0.5); lower=0, upper=1)
    pace ~ LogNormal(log(2), 0.3)
    keep ~ Beta(2, 3)
    tilt ~ Normal(0, 1)
    vigour[1:n_bed] .~ Chi.(degrees)
    taste[1:n_bed] .~ Normal.(0, 1)
    slope[1:n_bed] .~ Normal.(0, noise + 0.01)
    jolt[1:n_jolt] .~ Normal.(0, 1)
    # predictors
    season ~ 0 + rw(week)
    sd(season, rw(week)) ~ truncated(Normal(0, 0.5); lower=0)
    light ~ 0 + sun
    effect(light, sun) ~ truncated(Normal(0, 1); upper=0)
    hand ~ 1 + (1 | gardener)
    effect(hand, Intercept) ~ Normal(0.1, 0.5)
    sd(hand, gardener) ~ truncated(Normal(0, 0.5); lower=0.01)
    # delays
    drain = censored_pmf(Gamma(pace, dose); D=4, drop_zero=true)
    ripen = censored_pmf(LogNormal(tilt, noise + 0.2); D=5)
    unripe = 1 .- cumsum(ripen)
    # scalars and series
    centre = log(sum(drain .^ 2)) / 2
    warmth = (centre .+ season) .+ light
    growth = exp.(warmth)
    loss = logistic(logit(keep) + tilt)
    # a bed carries its own series
    shake = (noise .* reshape(jolt, n_bed, n_week - 1)) .* 0.5
    @plate for b in axes(shake, 1)
        shock = shake[b, :]
        @scan begin
            wet[1] = taste[b]
            for t in 2:n_week
                wet[t] = keep * wet[t - 1] + shock[t - 1]
            end
        end
        soil[b] = wet
    end
    # tables
    ground = transpose(reshape(end_to_end(soil), n_week, n_bed))
    sizes = (neighbours * vigour) ./ sum(vigour)
    water = max.(exp.(min.(warmth .+ noise * transpose(ground), 3.0)), 0.01) .*
        transpose(area .* exp.(0.1 .* sizes))
    seeped = soaked(drain, water)
    total = vec(sum(seeped; dims=2))
    ratio = clamp.(total ./ (total .+ 1), 0.01, 1 - 0.01)
    used = soaked(ripen, total) .* (1 - loss)
    share = (water ./ sum(water; dims=1)) .* (transpose(area) ./ sum(area))
    first_rows = vcat((centre .* exp.(-keep .* degrees)) * transpose(area), seeped[2:n_week, :])
    mixed = neighbours * reshape(jolt[1:9], n_bed, n_bed)
    bent = neighbours .* exp.(-abs.(leak .* mixed .+ neighbours))
    evened = bent .* (area ./ sum(bent; dims=1))
    glow = min.(keep .* (exp.(tilt .* sun) * transpose(exp.(0.1 .* slope))), 0.9)
    lit = seeped .* transpose(logistic.(logit.(area ./ 3) .+ noise .* taste)) .+ glow
    heaped = cumsum(hcat(neighbours * taste, mixed .* 0.5); dims=2) ./ sum(evened; dims=2)
    piled = (cumsum(lit; dims=1) .+ 0.01) .* transpose(exp.(neighbours * slope))
    spread_out = (growth .* piled) ./ max.(sum(piled; dims=2), 0.01) .+ lit .^ 2
    left = hcat(ones(n_week), cumprod(1 .- 0.1 .* glow; dims=2)) .* used
    shelved = vec(sum(vcat(vec(left), 0.0)[shelf]; dims=2))
    # two tanks: the second takes what the first cannot hold
    @scan begin
        tank[1] = max(total[1], 0.1)
        spill[1] = 0.0
        for t in 2:n_week
            filled = (1 - loss) * tank[t - 1] + used[t]
            over = if filled > 2
                (filled - 2) * leak
            else
                0.0
            end
            tank[t] = max(filled - min(over, filled), 0.1)
            spill[t] = keep * spill[t - 1] + over
        end
    end
    stored = max.(tank .+ spill, 0.01)
    # responses
    visits .~ Poisson.(stored .+ shelved)
    fruit .~ NegativeBinomial2.(max.(growth .* ratio .+ stored, 0.01), 1 / exp(hand[head])^2)
    moist .~ censored.(Normal.(total[seen], leak + noise), nothing, moist_max)
    green .~ Beta.(1 .+ ratio[seen], 2.0)
    scale_y .~ Normal.(vcat(dose, pace), scale_se)
    @plate for i in eachindex(seen)
        recent = growth[min.(seen[i] .+ back, n_week)]
        damp = logistic.(tilt .+ log1p.(recent))
        probe[i] .~ LocationScale.(sum(damp .* recent) .* damp,
            sqrt.(max.(damp, 0.01) .+ noise^2), TDist(4))
    end
    @plate for i in eachindex(tasted)
        sweet = flavour[i, :] .* max.(seeped[tasted[i], 1], 0.01)
        mild = clamp.(1 .- cumsum(sweet ./ sum(sweet))[1:3], 0.01, 1 - 0.01)[cup[i]]
        liked[i] .~ BetaBinomial.(tasters[i], max.(pace .* mild, 0.01),
            max.(pace .* (1 .- mild), 0.01))
    end
    checked = sum(rows * transpose(seeped)) + sum(share) + sum(unripe) + sum(first_rows) +
        sum(heaped) + sum(spread_out)
    scale_se .~ Exponential.(1 + abs(checked))
end

build() = RKBRMI(brm(source(); mod=@__MODULE__)(data()))
end
