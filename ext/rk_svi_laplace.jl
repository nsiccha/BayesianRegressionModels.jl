# Included inside BayesianRegressionModelsReactiveKernelsEnzymeExt.
# Whole-window first derivatives are public RKPPL/RK operations. The
# certified affine Normal likelihood has latent precision J' W J; apply it
# with one observation pushforward and pullback, without differentiating a
# gradient or materializing J.
_rk_svi_laplace_zero(x::Number)=zero(x)
_rk_svi_laplace_zero(x)=map(_rk_svi_laplace_zero,x)

function BRM._rk_svi_laplace_ad(m::BRM.BRMNLMEModel)
    backend=m.backend
    ad_backend=m.eta_hvp.ad_backend
    ad_backend isa AutoEnzyme || throw(ArgumentError(
        "GaussianBlockLaplace: the prepared model must use AutoEnzyme"))
    rkext=Base.get_extension(BRM,:BayesianRegressionModelsReactiveKernelsExt)
    plan=rkext._rk_translated(backend)
    forward=AutoEnzyme(;mode=BRM._brm_enzyme_mode(Enzyme.Forward,ad_backend))
    reverse=AutoEnzyme(;mode=BRM._brm_enzyme_mode(Enzyme.Reverse,ad_backend))
    direction=zeros(length(m.unit))
    full=BRM.rk_logdensity_problem(backend;ad_backend=reverse)
    likelihood=prepare_query_ad(prepare_ad,backend.model,plan,:likelihood,reverse,m.unit)
    observations=prepare_query(backend.model,plan,:observations)
    example=Base.invokelatest(observations,m.unit)
    seed=_rk_svi_laplace_zero(example)
    sizes=NamedTuple{keys(example)}(map(keys(example)) do name
        [v isa AbstractArray ? length(v) : 1 for v in backend.plan.columns[name]]
    end)
    pushforward=prepare_query_ad(prepare_ad_pushforward,backend.model,plan,
        :observations,forward,(direction,),m.unit)
    pullback=prepare_query_ad(prepare_ad_pullback,backend.model,plan,
        :observations,reverse,seed,m.unit)
    (;full,likelihood,pushforward,pullback,sizes)
end

function BRM._rk_svi_laplace_value_gradient(ad,u,part)
    part===:sampler && return BRM.LogDensityProblems.logdensity_and_gradient(ad.full,u)
    part===:likelihood && return ad_value_and_gradient(ad.likelihood,u)
    throw(ArgumentError("GaussianBlockLaplace: unknown density query $part"))
end
function BRM._rk_svi_laplace_likelihood_precision(ad,u,v)
    observations,(tangent,)=ad_value_and_pushforward(ad.pushforward,(v,),u)
    seed=map(observations,tangent,ad.sizes) do o,d,sizes
        scales=BRM._brm_nlme_observation_argument(o.scale,sizes,:normal,:scale)
        all(s->isfinite(s) && s>0,scales) || throw(ArgumentError(
            "GaussianBlockLaplace: observation scales must be positive and finite"))
        direction=BRM._brm_nlme_observation_argument(d.location,sizes,:normal,:location)
        (;location=_rk_svi_laplace_location_seed(o.location,sizes,direction ./ scales.^2),
            scale=_rk_svi_laplace_zero(o.scale))
    end
    ad_pullback(ad.pullback,seed,u)
end

# Transpose of the scalar/per-cell broadcasting used by the public observation
# query. Each observation contributes once, including a scalar location shared
# by a ragged cell. Match the query's original seed shape, never flatten it.
_rk_svi_laplace_location_seed(x::Number,sizes,weights)=sum(weights)
function _rk_svi_laplace_location_seed(x,sizes,weights)
    if x isa AbstractVector && length(x)==length(sizes)
        offset=0
        return map(x,sizes) do part,n
            w=view(weights,offset+1:offset+n);offset+=n
            part isa Number ? sum(w) : reshape(copy(w),size(part))
        end
    end
    reshape(copy(weights),size(x))
end
