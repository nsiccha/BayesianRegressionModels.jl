# The population quantities the warfarin page reports, for fit.jl (MCMC) and
# saem.jl: the name and unit a table shows, where the quantity lives in the
# declaration (`kind` and `logical`) and the transform to the reported scale.

const PK_QUANTITIES = [
    (; name="tlag", unit="h", description="population lag time", kind=:intercept, logical=:lag_logit, transform=x -> 1 / (1 + exp(-x))),
    (; name="ka", unit="1/h", description="population absorption rate", kind=:intercept, logical=:log_ka, transform=exp),
    (; name="CL", unit="L/h", description="population clearance at 70 kg", kind=:intercept, logical=:log_cl0, transform=exp),
    (; name="V", unit="L", description="population volume at 70 kg", kind=:intercept, logical=:log_v0, transform=exp),
    (; name="sd(logit tlag)", unit="", description="between-subject SD of the lag logit", kind=:sd, logical=:tlag_bsv, transform=identity),
    (; name="sd(log ka)", unit="", description="between-subject SD of log ka", kind=:sd, logical=:ka_bsv, transform=identity),
    (; name="sd(log CL)", unit="", description="between-subject SD of log CL", kind=:sd, logical=:cl_bsv, transform=identity),
    (; name="sd(log V)", unit="", description="between-subject SD of log V", kind=:sd, logical=:v_bsv, transform=identity),
    (; name="sigma_pk", unit="mg/L", description="additive PK noise scale", kind=:scalar, logical=:sigma_pk, transform=identity),
    (; name="kappa_pk", unit="", description="PK overdispersion (times 25)", kind=:scalar, logical=:kappa_pk, transform=identity),
]
const PD_QUANTITIES = [
    (; name="R0", unit="%", description="population baseline prothrombin complex activity", kind=:intercept, logical=:log_r0, transform=exp),
    (; name="1/kout", unit="h", description="population turnover time", kind=:intercept, logical=:log_inv_kout, transform=exp),
    (; name="EC50", unit="mg/L", description="population concentration of half-maximal inhibition", kind=:intercept, logical=:log_ec50, transform=exp),
    (; name="sd(log R0)", unit="", description="between-subject SD of log R0", kind=:sd, logical=:r0_bsv, transform=identity),
    (; name="sd(log 1/kout)", unit="", description="between-subject SD of log turnover time", kind=:sd, logical=:kout_bsv, transform=identity),
    (; name="sd(log EC50)", unit="", description="between-subject SD of log EC50", kind=:sd, logical=:ec50_bsv, transform=identity),
    (; name="sigma_pd", unit="%", description="additive PD noise scale", kind=:scalar, logical=:sigma_pd, transform=identity),
    (; name="kappa_pd", unit="", description="PD overdispersion (times 625)", kind=:scalar, logical=:kappa_pd, transform=identity),
]
