using BayesianRegressionModels, StanBlocks
const BRM = BayesianRegressionModels
pois = @brm begin
    theta ~ 0 + factor(day_type) + (1 | prof_g) + (1 | slot)
    log(m_prev) ~ 0 + offset(theta) + offset(log_n_prev)
    prev_total ~ Poisson(m_prev)
    log(mu) ~ 0 + factor(day_type) + offset(theta) + (1 | batch) + offset(log_n)
    total ~ NegativeBinomial2(mu, 4.)
end
nb = @brm begin
    theta ~ 0 + factor(day_type) + (1 | prof_g) + (1 | slot)
    log(m_prev) ~ 0 + offset(theta) + offset(log_n_prev)
    phi_day ~ LogNormal(2.3, 1)
    prev_total ~ NegativeBinomial2(m_prev, n_prev .* phi_day)
    log(mu) ~ 0 + factor(day_type) + offset(theta) + (1 | batch) + offset(log_n)
    total ~ NegativeBinomial2(mu, phi_day)
end
train = (; day_type=["a","b","a","b"], prof_g=[1,2,1,2], slot=1:4, batch=[1,1,2,2],
         log_n_prev=log.([3.,4.,5.,6.]), n_prev=[3.,4.,5.,6.], prev_total=[3,0,7,2],
         log_n=fill(log(3.),4), total=[3,2,4,1])
for (label, b) in (("POISSON", pois), ("NB2", nb))
    sb = SBBRMI(b(train); mod=@__MODULE__, total_groups=())
    println("==== $label SLIC model body")
    for s in sb.model.model.args
        s isa LineNumberNode || println(s)
    end
    println("==== $label declarations")
    for d in BRM._sb_plan_declarations(sb.model.model, sb.data, sb.parent, sb.model.mod)
        d.role === :prior && continue
        println(d.role, " ", d.target, " family=", d.family, " source=", d.data_source,
                " args=", d.arguments, " kw=", d.keywords, " ctx=", d.context)
    end
end
