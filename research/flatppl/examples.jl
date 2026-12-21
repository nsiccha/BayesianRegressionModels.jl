using BayesianRegressionModels, Distributions
const linear = @brm begin
    location ~ 1 + age
    effect(location, :) ~ Normal(0.35, 1.4)
    effect(location, age) ~ Normal(-0.2, 0.7)
    noise ~ Exponential(1.25)
    amount .~ Normal.(location, noise)
end
const binary = @brm begin
    logit(chance) ~ 1 + dose
    effect(chance, :) ~ Normal(0.1, 0.9)
    outcome .~ Bernoulli.(chance)
end
const mixed = @brm begin
    mu ~ 1 + x + (1 + x | block | g)
    effect(mu, :) ~ Normal(0.0, 1.0)
    sd(:,block) ~ Exponential(0.5)
    cor(:,block) ~ LKJCholesky(2, 2.0)
    sigma ~ Exponential(1.25)
    y .~ Normal.(mu, sigma)
end

function fixtures()
    i = 0:255
    x = @. (mod(37*i,251)-96)/128
    g = @. 10 + 3*mod(29*i+7,64)
    y = @. 0.16 - 0.53*x + 0.22*sin(0.35*g) + 0.15*x*cos(0.65*g) + sin(i*1.5)
    outcome = @. Int(mod(i*71, 127) < 60+21*x)
    perm = @. 1 + mod(47*i+31,256)
    [("gaussian",linear((;age=x,amount=y))),
     ("logistic",binary((;dose=x,outcome))),
     ("grouped",mixed((;x,g,y))),
     ("shuffled",mixed((;x=x[perm],g=g[perm],y=y[perm])))]
end

const count_reg = @brm begin
    log(rate) ~ 1 + x + w
    count .~ Poisson.(rate)
end
const bin_reg = @brm begin
    logit(p) ~ 1 + x
    hits .~ Binomial.(trials, p)
end
const two_outcomes = @brm begin
    mu ~ 1 + x
    log(rate) ~ 1 + w
    noise ~ Exponential(0.7)
    y .~ Normal.(mu, noise)
    count .~ Poisson.(rate)
end
const lognoise = @brm begin
    mu ~ 1 + x + w
    log(s) ~ 1 + w
    y .~ Normal.(mu, s)
end
const varying = @brm begin
    logit(p) ~ 1 + x + (1 | g)
    event .~ Bernoulli.(p)
end
const robust = @brm begin
    mu ~ 1 + x
    y .~ LocationScale.(mu, s, TDist(4.0))
end
const positive = @brm begin
    mu ~ 1 + x
    pos .~ LogNormal.(mu, s)
end
const gamma_reg = @brm begin
    log(mu) ~ 1 + x
    pos .~ Gamma.(alpha, mu / alpha)
end
const correlated_count = @brm begin
    log(rate) ~ 1 + w + (1 + x | block | g)
    sd(:,block) ~ Exponential(0.7)
    cor(:,block) ~ LKJCholesky(2, 1.5)
    count .~ Poisson.(rate)
end

function extra()
    i = 1:15
    x = @. (i - 7) / 10
    w = @. cos(2*i)
    y = @. sin(i) + x
    pos = exp.(y)
    g = @. 17 + 3*mod(2*i, 5)
    count = @. mod(i, 4)
    event = @. mod(i, 2)
    trials = @. 5 + mod(i, 3)
    [("poisson", count_reg((;x,w,count))), ("binomial", bin_reg((;x,trials,hits=count))),
     ("two_outcomes", two_outcomes((;x,w,y,count))),
     ("heterogeneous", lognoise((;x,w,y))), ("varying", varying((;x,g,event))),
     ("student", robust((;x,y,s=0.6))), ("lognormal", positive((;x,pos,s=0.8))),
     ("gamma", gamma_reg((;x,pos,alpha=2.3))),
     ("correlated_count", correlated_count((;x,w,g,count)))]
end

using ReactiveKernels, ReactiveKernelsPPL

# Does not pass through BRM. Use a nonlinear deterministic term and a scalar prior.
function bare_model()
    data = (; x=[-0.8, 0.1, 0.4, 1.0], y=[1.0, -0.5, 0.9, 2.0])
    ast = quote
        a ~ Normal(0.25, 1.3)
        b ~ Normal(-0.2, 0.6)
        mu = a .+ b .* (x .* x)
        y .~ Normal.(mu, 0.75)
    end
    plan = bind_data(lower_rkppl(ast, data; mod=@__MODULE__, conditioned=(:y,)), data)
    build_kernel(plan), plan
end

function cases(f, selected=String[])
    for (name, m) in vcat(fixtures(), extra())
        isempty(selected) || name in selected || continue
        rk = RKBRMI(m)
        f(name, rk.model, rk_bound_plan(rk))
    end
    if isempty(selected) || "bare" in selected
        f("bare", bare_model()...)
    end
end
