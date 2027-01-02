# Core RK-facing structural plan and slice-1 admission. This file deliberately
# has no dependency on ReactiveKernels or the thin RK-PPL layer: the BRM-side
# structural plan uses BRM-owned structs, and the package extension translates
# them to the thin-layer contract at the boundary (agreed contract text v1+v2,
# co-designed with ReactiveKernels:brm; the thin layer never imports BRM).
#
# Slice-1 admission (user-resolved D3/D4): population GLMs —
# Gaussian/Bernoulli-logit/Poisson-log + frequency/power weights + response
# evidence on Gaussian/Poisson — density+gradient contract — plus the
# random-effects draws regime (non-centered `(x|g)` / `|ID|` buckets
# mirroring SB, peer Stage-A surface). Distributional responses
# (`log(sigma) ~ ...` + `Normal(mu, sigma)`, NB2/Gamma analogues) plan
# with the second predictor in the scale/shape slot; execution needs
# thin-layer vector-scale support. Predictor terms admit raw columns
# plus derived columns (provisional lowering): `&` interactions,
# `center`/`zscale`/`standardize`, and pure numeric data expressions lower
# to thin-layer dotted definitions computed in-graph from raw columns; only
# raw columns cross the boundary. Everything else fails closed with the
# admitted spelling named.

const _RK_ADMITTED_TRIPLES = Set{Tuple{Symbol,Symbol,Symbol}}([
    (:gaussian, :identity, :identity),
    (:bernoulli_logit, :logit, :identity),
    (:bernoulli_logit, :logit, :logit),
    (:poisson_log, :log, :log),
    (:binomial_logit, :logit, :logit),
    (:nb2_log, :log, :log),
    (:gamma_log, :log, :log),
    (:categorical_logit, :logit, :identity),
    (:ordered_logit, :logit, :identity),
    (:ordinal, :logit, :identity),
    (:ordinal, :probit, :identity),
    (:ordinal, :cloglog, :identity),
    # Slice 2 group A (links + Beta): planner-side triples key the @brm
    # link spelling; the AST moves the link into the response wrapper so
    # the thin layer sees its Identity-predlink triples (Binomial
    # precedent).
    (:bernoulli_probit, :probit, :probit),
    (:bernoulli_cloglog, :cloglog, :cloglog),
    (:binomial_probit, :probit, :probit),
    (:binomial_cloglog, :cloglog, :cloglog),
    (:beta_logit, :logit, :logit),
    # Group D (beta-binomial): BetaBinomial2 over a logit-link mean
    # predictor; trials ride the trials slot (Int column or literal,
    # Binomial rule) and precision rides the scale slot (scalar
    # sampled / assignment / positive literal) or the scale-predictor
    # slot (a `log(precision)` submodel — the VonMises precedent).
    (:beta_binomial_logit, :logit, :logit),
    # Group B (robust): location-scale Student-t over an identity
    # predictor; nu rides its own plan slot (literal / sampled /
    # assignment) or the nu-predictor slot (a `log(nu)` submodel —
    # the hurdle vscale precedent).
    (:student_t, :identity, :identity),
    # Group C (hurdle): hurdle-Poisson over a log-link rate
    # predictor; p_zero rides the scale slot (scalar literal /
    # sampled / assignment) or the scale-predictor slot (a
    # `logit(p_zero)` hu submodel — the vscale precedent).
    (:hurdle_poisson, :log, :log),
    # Group C (counts): zero-inflated Poisson over a log-link rate
    # predictor; zi rides its own scalar plan slot (literal /
    # sampled / assignment — no modeled-zi predictor in v1).
    (:zero_inflated_poisson, :log, :log),
    # Group C (counts): negative-binomial over a log-link shape
    # predictor; p rides the scale slot (literal in [0, 1] /
    # sampled / assignment) or the scale-predictor slot (a
    # `logit(p)` submodel — the hurdle p_zero precedent;
    # column-p still deferred, ZIP precedent).
    (:negative_binomial, :log, :log),
    # Group C (wald): inverse-Gaussian over a log-link mean
    # predictor; lambda rides the scale slot (scalar literal /
    # sampled / assignment) or the scale-predictor slot (a
    # `log(lam)` submodel — the von-Mises vscale precedent).
    (:wald, :log, :log),
    # Group C (circular): von-Mises over an identity-link location
    # predictor; kappa rides the scale slot (scalar literal /
    # sampled / assignment) or the scale-predictor slot (a
    # `log(kappa)` submodel — the hurdle vscale precedent). Exact
    # `VonMises` and `CircularVonMises` share the triple; the
    # principal interval rides the plan's `interval` slot.
    (:von_mises, :identity, :identity),
    # Group C (positive continuous): log-Normal over an
    # identity-link location predictor; sigma rides the scale slot
    # (sampled / positive literal / scalar assignment) or the
    # scale-predictor slot (a `log(sigma)` submodel).
    (:lognormal, :identity, :identity),
    # Group C (survival): Weibull over a log-link scale predictor;
    # shape rides the scale slot (sampled / assignment / positive
    # literal) or the scale-predictor slot (a `log(shape)` submodel).
    # Arguments are Distributions `(shape, scale)` order.
    (:weibull, :log, :log),
    # Group C (exponential): exponential over a log-link mean
    # predictor; the single-argument head takes no scale slot
    # (Poisson-shaped — the location IS the scale).
    (:exponential_log, :log, :log),
])
# Slice-2 families: no weights or evidence (no driving case — the thin
# layer admits neither on the new triples, so the planner fails closed).
const _RK_SLICE2_FAMILIES = Set{Symbol}([
    :bernoulli_probit, :bernoulli_cloglog, :binomial_probit,
    :binomial_cloglog, :beta_logit, :beta_binomial_logit, :student_t,
    :hurdle_poisson, :zero_inflated_poisson, :wald, :von_mises,
    :negative_binomial, :lognormal, :weibull, :exponential_log,
])
const _RK_ORDINAL_LINKS = Dict{Symbol,Symbol}(
    :LogitLink => :logit, :ProbitLink => :probit, :CloglogLink => :cloglog)
const _RK_SLICE1_PRIOR_ARITY = Dict{Symbol,Int}(
    :Normal => 2, :Cauchy => 2, :Exponential => 1, :Gamma => 2,
    :LogNormal => 2, :Beta => 2, :InverseGamma => 2, :Flat => 0,
    :Laplace => 2, :Logistic => 2, :Uniform => 2, :StudentT => 3,
    :Chi => 1, :Chisq => 1)
# `:StudentT` has no bare formula head (no such Distributions.jl type — a
# bare `TDist(nu)` stays rejected); it is produced only by the
# `LocationScale(mu, s, TDist(nu))` unwrap, in Stan `(nu, mu, sigma)` order.
# Sampled families whose args must be static literals (no sampled/
# assignment refs): the thin-layer layout derives support from values.
const _RK_SAMPLED_LITERAL_ARGS = Set{Symbol}([:Uniform])
# Smooth elementwise Base math: a formula column, a model-scope assignment and
# a data-only assignment apply each per element, and its name resolves
# unqualified in emitted source. One list for both tables below, so a cyclic
# covariate (`sinpi(2 * day / period)`) is accepted wherever `log(x)` is.
const _RK_ELEMENTWISE_MATH = (log, log10, log1p, log2, exp, expm1, exp2, sqrt,
    cbrt, hypot, abs, abs2, sin, cos, tan, sinpi, cospi, sinh, cosh, tanh, asin,
    acos, atan)
const _RK_ASSIGNMENT_CALLABLES = Set{Any}([+, -, *, /, ^, _RK_ELEMENTWISE_MATH...,
    _brm_whole_reductions()...])
const _RK_ASSIGNMENT_REDUCTIONS = Set{Any}(_brm_whole_reductions())

# BRM scalar data-expression heads admitted in predictor terms, mapped to the
# dotted spelling RKBRMI emits.
const _RK_DERIVED_BINOPS = Dict{Function,Symbol}(
    (+) => :.+, (-) => :.-, (*) => :.*, (/) => :./, (^) => :.^, (%) => :.%)
const _RK_DERIVED_MATH = Dict{Function,Symbol}(
    (f => nameof(f) for f in _RK_ELEMENTWISE_MATH)..., logistic => :logistic)
const _RK_DERIVED_CMP = Dict{Function,Symbol}(
    (==) => :.==, (!=) => :.!=, (<) => :.<, (>) => :.>,
    (<=) => :.<=, (>=) => :.>=)
const _RK_DERIVED_REDNAME = Dict{Function,Symbol}(
    sum => :sum, mean => :mean, std => :std, var => :var,
    minimum => :minimum, maximum => :maximum, length => :length)

# A data formula call keeps the exact callable and records which positional
# and keyword inputs broadcast. The emitter exposes that call in a submodel.
struct _RKDataCall{F,K<:Tuple,V<:Tuple}
    callable::F
    npos::Int
    keywords::K
    vector_inputs::V
end

struct _RKDerivedSpec
    name::Symbol
    expression::Expr # dotted thin-layer body (VectorAssignmentSpec vocabulary)
    label::Symbol
end

struct _RKResponseEvidence
    # :none | :truncated | :censored | :interval_censored | :coarsened (an
    # Ordinal's inclusive category range; `upper` names its coded upper end and
    # the response its open lower end, emitted as RKPPL `interval_censored`)
    kind::Symbol
    lower::Union{Nothing,Float64,Symbol}
    upper::Union{Nothing,Float64,Symbol}
end

# One mixture component: the per-family classification of a single
# `MixtureModel` distribution call. Locations name a linear predictor, a
# sampled scalar parameter, or a numeric literal (params/literals ride the
# constrained scale — no link inversion); scales reuse the scalar-or-
# predictor scale slot; trials ride the shared response-level field.
struct _RKMixtureComponent
    family::Symbol # :gaussian | :bernoulli_logit | :poisson_log |
                   # :binomial_logit | :nb2_log | :gamma_log | :beta_logit
    link::Symbol   # effective link: :identity | :logit | :log
    location::Union{Symbol,Float64}
    location_kind::Symbol # :predictor | :param | :literal
    scale::Union{Nothing,Symbol,Float64}
    scale_predictor::Union{Nothing,Symbol}
end

# Two complementary mixture weights from one sampled scalar parameter,
# `[1 - w, w]` (`complement_first`) or `[w, 1 - w]`: RKPPL's shared-weight
# form, whose binding checks that the parameter's support lies in [0, 1].
struct _RKMixtureComplement
    parameter::Symbol
    complement_first::Bool
end

# A Normal precision changes the predictive scale. A frequency or power
# weight instead multiplies a log density and leaves the scale alone.
struct _RKPrecisionWeights
    source::Symbol
end
_rk_weight_source(weights::_RKPrecisionWeights) = weights.source
_rk_weight_source(weights::Symbol) = weights

struct _RKLikelihoodSpec
    family::Symbol # :gaussian | :bernoulli_logit | :poisson_log |
                   # :binomial_logit | :nb2_log | :gamma_log |
                   # :categorical_logit | :ordered_logit | :ordinal |
                   # :multinomial | :categorical | slice-2 group A:
                   # :bernoulli_probit | :bernoulli_cloglog |
                   # :binomial_probit | :binomial_cloglog | :beta_logit |
                   # group D: :beta_binomial_logit (trials slot +
                   # precision on the scale / scale-predictor slots) |
                   # group B: :student_t | group C: :hurdle_poisson
                   # (p_zero rides the scale / scale-predictor slots) |
                   # :zero_inflated_poisson (zi rides the scalar
                   # `zero_inflation` slot, or the `scale_predictor`
                   # slot under a logit pin when modeled) |
                   # :negative_binomial (p rides the scale /
                   # scale-predictor slots) |
                   # :wald (lambda rides the scale /
                   # scale-predictor slots) |
                   # :von_mises (kappa rides the
                   # scale / scale-predictor slots, the principal
                   # interval the `interval` slot) |
                   # :lognormal (sigma rides the scale /
                   # scale-predictor slots) |
                   # :weibull (shape rides the scale / scale-predictor
                   # slots; the scale predictor is the location) |
                   # :exponential_log (single-argument head, no scale
                   # slot — Poisson-shaped) |
                   # longtail: :mvnormal_cholesky (joint correlated outcomes)
                   # | :mixture (finite MixtureModel response)
    link::Symbol   # effective link: :identity | :logit | :log |
                   # :probit | :cloglog
    response::Symbol
    predictor::Symbol # leveled simplex responses name their simplex
                      # vector parameter here (no linear predictor)
    scale::Union{Nothing,Symbol,Float64}
    # Distributional scale/shape: a second linear predictor feeding the
    # scale slot (Gaussian sigma, NB2 phi, Gamma alpha). Exactly one of
    # `scale` / `scale_predictor` is non-nothing; the predictor's link
    # inverts at the AST use-site. Execution needs thin-layer
    # vector-scale support (tracked by the vector-scale decision on this
    # lane's queue); the thin-layer lowering fails closed until then.
    scale_predictor::Union{Nothing,Symbol}
    weights::Union{Nothing,Symbol,_RKPrecisionWeights}
    evidence::_RKResponseEvidence
    label::Symbol
    trials::Union{Nothing,Symbol,Int} # binomial/multinomial: data col or literal
    # Leveled trailing fields (thin-layer LikelihoodSpec mirror); every
    # other family leaves them at defaults.
    n_levels::Union{Nothing,Int}
    thresholds::Union{Nothing,Symbol} # ordered/ordinal cutpoint param
    extra_predictors::Vector{Symbol}  # categorical-logit tail (class 3..K)
    count_columns::Vector{Symbol}     # multinomial tail count columns
    ordinal_structure::Union{Nothing,Symbol} # :cumulative | :stopping
    # Reserved for the ordinal-extras surface ask (always defaults until
    # the surface spells discrimination/per-threshold).
    discrimination::Union{Nothing,Float64,Symbol} # ordinal literal or column
    threshold_columns::Vector{Symbol} # ordinal per-threshold design columns
    threshold_coefs::Union{Nothing,Symbol} # per-threshold coef vector param
    # Joint correlated-outcomes trailing fields (thin-layer
    # LikelihoodSpec mirror); every other family leaves them at defaults.
    extra_responses::Vector{Symbol} # joint tail outcome columns (K >= 2)
    factor::Union{Nothing,Symbol} # joint LKJ stem (`L ~ LKJCovarianceFactor`)
    # Finite-mixture trailing fields; every other family leaves them at
    # defaults. Binomial-mixture trials ride the shared `trials` field.
    mixture_components::Vector{_RKMixtureComponent}
    mixture_weights::Union{Nothing,Vector{Float64},Symbol,_RKMixtureComplement}
        # frozen literal, Dirichlet simplex-param name, or the
        # complementary weights of one sampled scalar
    # Student-t trailing fields (thin-layer LikelihoodSpec mirror once
    # the nu slot lands there); every other family leaves them at
    # default. Exactly one of `nu` / `nu_predictor` is non-nothing; a
    # modeled nu inverts its log link at the AST use-site.
    nu::Union{Nothing,Float64,Symbol} # literal or sampled/assignment name
    nu_predictor::Union{Nothing,Symbol}
    # Zero-inflated-Poisson trailing field (thin-layer LikelihoodSpec
    # mirror); every other family leaves it at default.
    zero_inflation::Union{Nothing,Float64,Symbol} # literal or sampled/assignment name
        # (`nothing` when a `logit(zi)` submodel rides `scale_predictor`)
    # Von-Mises trailing field: the `CircularVonMises` principal
    # interval `(lo, hi)` (validated `2pi` pair); exact `VonMises`
    # and every other family leave it `nothing`.
    interval::Union{Nothing,Tuple{Float64,Float64}}
    # Categorical-logit class rows: `predictor` is a class-block predictor,
    # one column per non-reference class (a concise
    # `CategoricalLogit(@brm(formula))`), observed as
    # `CategoricalLogit.(eachrow(predictor))`, so the class count is the bound
    # level table's, not the program's. Every other response leaves it `false`.
    class_rows::Bool
end
# Every construction site but the class-block response leaves `class_rows` off.
_RKLikelihoodSpec(fields::Vararg{Any,26}) = _RKLikelihoodSpec(fields..., false)

struct _RKTermSpec
    kind::Symbol # :intercept | :continuous | :factor | :offset |
                # :ranef_gather | :spline | :gp | :hsgp | :ar |
                # :monotonic | :monotonic_summand | :dar | :me | :car | :cdar | :rw
    columns::Vector{Symbol}
    # factor: (coding=:fullrank, levels=:observed) over every observed level,
    # or (coding=:subset, drop::Int, levels=:observed) over every observed
    # level but the `drop`-th (thin-layer `levels(g)` sort order).
    options::NamedTuple
    addressee::Symbol
    label::Symbol
end

struct _RKPredictorSpec
    name::Symbol
    link::Symbol
    terms::Vector{_RKTermSpec}
    label::Symbol
    row_source::Union{Nothing,Symbol}
    # RK emits structured terms after ordinary terms. Retain the public order
    # while both the formula positions and the emitted columns are known.
    coefficient_order::Vector{Symbol}
end
_RKPredictorSpec(name, link, terms, label, row_source=nothing) =
    _RKPredictorSpec(name, link, terms, label, row_source, Symbol[])

# A wrapped family keeps its base and support semantics; bounds remain ordinary
# arguments, so they can be runtime inputs and vary across coefficient cells.
const _RKPopulationFamily = Union{Symbol,Tuple{Symbol,Symbol}}
const _RKPopulationLaw = Tuple{_RKPopulationFamily,Tuple}

struct _RKPopulationPrior
    predictor::Symbol
    addressee::Symbol
    family::_RKPopulationFamily
    args::Tuple # Numeric values or runtime data expressions; wrapped laws end in (lower, upper).
end

# Flat whole-predictor R2D2 variance decomposition (SB
# `effect(lp, :) ~ r2d2(...)` mirror; the `sd(...) ~ r2d2(...)`
# R2D2M2/ICC grammar belongs to the hierarchical lane, never here).
# One per predictor at most; a predictor carrying one has NO
# `_RKPopulationPrior` rows (coverage moves here, like the thin-layer
# `R2D2Prior`). `r2`/`phi` name the Beta/Dirichlet sampled parameters
# (planned alongside, in `parameters`/`vector_parameters`); `tau` is a
# sampled half-Normal name or the data `tau_bsv` literal; `overrides`
# maps explicit-Normal addressees to (location, scale) — those columns
# keep their own scale and leave the simplex (share 0). `allocation` maps
# each addressee to its columns' share indices. The variances a column's
# scale divides by are emitted with it (`_rk_ast_r2d2_scale`): a data
# column's from its fit-role twin, a model-valued column's per draw.
struct _RKR2D2Prior
    predictor::Symbol
    r2::Symbol
    phi::Symbol
    tau::Union{Symbol,Float64}
    overrides::Dict{Symbol,Tuple{Float64,Float64}}
    allocation::Dict{Symbol,Vector{Int}}
end
_RKR2D2Prior(predictor, r2, phi, tau, overrides) =
    _RKR2D2Prior(predictor, r2, phi, tau, overrides, Dict{Symbol,Vector{Int}}())

# Per-coefficient structured Horseshoe (SB `effect(lp, coef) ~ Horseshoe(...)`
# mirror); a predictor's coefficients share one `tau`. One per horseshoe addressee; an
# addressee carrying one has NO `_RKPopulationPrior` row (its prior mass
# moves here, like the thin-layer `HorseshoePrior`). Scales are validated
# positive-finite literals (the shared `_brm_horseshoe_spec` rule).
struct _RKHorseshoePrior
    predictor::Symbol
    addressee::Symbol
    local_scale::Float64
    global_scale::Float64
    # The data fields the program reads them from, or `nothing` for a literal.
    local_source::Union{Symbol,Nothing}
    global_source::Union{Symbol,Nothing}
end

struct _RKSampledParameter
    name::Symbol
    family::Symbol # scalar prior family, or :LKJCovarianceFactor for a
                   # joint factor stem (args `(K::Int, theta, eta)`; the
                   # thin layer derives `<stem>_scales`/`<stem>_L_corr`)
    args::Tuple # Number literals or Symbol param/assignment refs, positional
    support_override::Union{Nothing,Symbol,Tuple} # `(:truncated, lo, hi)`
        # normalizes the family; `(:restricted, lo, hi)` retains its kernel.
    label::Symbol
    # Shape metadata must not replace a data argument in emitted source.
    dimension::Union{Nothing,Int}
end
_RKSampledParameter(name, family, args, support_override, label; dimension=nothing) =
    _RKSampledParameter(name, family, args, support_override, label, dimension)

struct _RKAssignmentSpec
    name::Symbol
    expression::Any # scalar _BRMPreparedExpr over folded refs
    label::Symbol
end

struct _RKRanefZRecipe
    kind::Symbol # :ones | :column | :dummy
    column::Symbol # :none for :ones
    level::Union{Nothing,Int,String} # dummy only: raw level value
    # The categorical block the dummy codes: its column, or a releveled
    # `factor(x; ref=k)`'s block (`x__ref_k`), as SBBRMI keys its margins.
    block::Symbol
end
_RKRanefZRecipe(kind, column, level) = _RKRanefZRecipe(kind, column, level, column)

struct _RKRanefMargin
    predictor::Symbol
    coefficient::Symbol # :Intercept | column | <column>_dummy_<value>
    z::_RKRanefZRecipe
end

# A dummy's RK label contains a value, its Stan label a column index. Use
# the inputs of the fitted indicators, keeping ordinary coefficients (even
# ones named like dummies) in a separate address space.
_brm_ranef_margin_key(m::_RKRanefMargin) = m.z.kind === :dummy ?
    (m.predictor, m.z.block, m.z.level) : (m.predictor, m.coefficient)
_brm_ranef_margin_key(m::NamedTuple) = isnothing(m.source) ?
    (m.predictor, m.coefficient) : (m.predictor, m.source, m.level)

# The requested margins can be a subset when the block has been marginalized.
function _brm_ranef_positions(requested, fitted, what)
    positions = Dict(key => i for (i, key) in enumerate(fitted))
    length(positions) == length(fitted) || error(
        "$what has duplicate fitted margins $(Tuple(fitted))")
    allunique(requested) || error("$what has duplicate requested margins $(Tuple(requested))")
    map(collect(requested)) do key
        get(positions, key) do
            error("$what has no fitted margin $key among $(Tuple(fitted))")
        end
    end
end

# An R2D2 allocation assigns its shares by position, so RK's margins must be the
# block's (`design`), in its order. RK names a factor slope by its level's value
# and the block by its column number, and one name can mean two levels: compare
# each indicator's factor and fitted level. The allocation keeps no factor, so
# its own margins must first be the block's.
function _rk_check_r2d2_margins(margins, design, allocated; prefix)
    [(; m.predictor, m.coefficient, m.level) for m in design] == allocated || error(
        "$prefix: internal: the R2D2 allocation lists other margins than its block")
    _brm_ranef_margin_key.(margins) == _brm_ranef_margin_key.(design) ||
        error("$prefix: R2D2 margin order differs from the shared allocation")
    nothing
end

struct _RKRanefGrouping
    form::Symbol # :plain | :mm | :gr
    columns::Tuple # mm: membership group columns; gr: (group,); plain: (group,),
        # or every column of a shared `|ID|` whose predictors join them by label
    weights::Union{Nothing,Tuple} # mm weight columns (nothing = default 1/M)
    normalize::Bool # mm only
    by::Union{Nothing,Symbol} # gr stratum column
    # Joined plain `|ID|` only: `target => column` each predictor gathers by.
    targets::Tuple{Vararg{Pair{Symbol,Symbol}}}
end
_RKRanefGrouping(form, columns, weights, normalize, by) =
    _RKRanefGrouping(form, columns, weights, normalize, by, ())

_rk_plain_grouping(group::Symbol) = _RKRanefGrouping(:plain, (group,), nothing, true, nothing)
_rk_joint_grouping(targets) = _RKRanefGrouping(:plain, Tuple(unique(last.(targets))),
    nothing, true, nothing, Tuple(targets))
_rk_joins_columns(grouping::_RKRanefGrouping) = !isempty(grouping.targets)
# What a plain block's level set is keyed by: its column, or a joined block's
# columns (their joint levels differ from any one column's).
_rk_level_source_key(grouping::_RKRanefGrouping) =
    _rk_joins_columns(grouping) ? grouping.columns : first(grouping.columns)
# The column a predictor's rows gather a plain block's effects by.
_rk_target_group(grouping::_RKRanefGrouping, target::Symbol) =
    _rk_joins_columns(grouping) ? Dict(grouping.targets)[target] : first(grouping.columns)

struct _RKRanefBucket
    id::Union{Nothing,Symbol}
    group::Symbol # bound grouping column (raw; crossed strings if categorical),
        # or the synthetic mm/gr block symbol (SB spelling; the AST carries
        # the real column refs in the grouping payload)
    kind::Symbol # :intercept1 | :slope1 | :correlated
    margins::Vector{_RKRanefMargin}
    slices::Vector{Tuple{Symbol,Vector{Int}}}
    lkj_eta::Float64 # correlated only; NaN otherwise
    label::Symbol # :bucket_<suffix>
    grouping::_RKRanefGrouping
    sd_priors::Vector{Any}
    decomposition::Union{Nothing,NamedTuple}
    dist::Union{Nothing,_BRMRanefStudentT} # block law; `nothing` is Gaussian
    # `cor(:, ID) = R`: the known correlation (in margin order), held as a
    # constant Cholesky factor instead of an LKJ draw. Known scales
    # (`sd(...) = value`) ride `sd_priors` as `_BRMKnownScale` entries.
    known_cor::Union{Nothing,Matrix{Float64}}
    # What the program reads for a stated `cor(:, ID) ~ LKJCholesky(K, eta)`: the
    # data field by name (or an expression over it), or a generated input holding
    # a literal `lkj_eta`. `nothing` for the default law, which reads no number
    # of the model.
    eta_input::Any
    # The generated input holding `known_cor`'s lower Cholesky factor.
    known_input::Union{Nothing,Symbol}
    # The remaining margins of a shared `|ID|` block whose other margins are
    # stated apart (`_rk_block_remaining`): `(; active, dimension)`, the number
    # of margins the other bucket states and the block's own. `nothing` for
    # every other bucket.
    completes::Union{Nothing,NamedTuple}
    # `gr(g; cor=Omega)`: the correlation of the block's LEVELS
    # (src/level_correlation.jl); the block's draws are multiplied on the left
    # by its Cholesky factor before the rows gather them. Stays the last field:
    # planning a level-correlated block rebuilds its bucket field by field.
    level_cor::Union{Nothing,_BRMLevelCorrelation}
end
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors,
        decomposition, dist, known_cor, eta_input, known_input, level_cor) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, decomposition, dist, known_cor, eta_input, known_input, nothing, level_cor)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors,
        decomposition, dist, known_cor, level_cor) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, decomposition, dist, known_cor, nothing, nothing, level_cor)
# `bucket` with the named fields replaced.
_rk_bucket_with(bucket::_RKRanefBucket; changes...) = _RKRanefBucket(
    (get(changes, f, getfield(bucket, f)) for f in fieldnames(_RKRanefBucket))...)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors,
        decomposition, dist, known_cor) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, decomposition, dist, known_cor, nothing)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors,
        decomposition, dist) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, decomposition, dist, nothing)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors,
        decomposition) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, decomposition, nothing)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping, sd_priors) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        sd_priors, nothing)
_RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping) =
    _RKRanefBucket(id, group, kind, margins, slices, lkj_eta, label, grouping,
        Any[nothing for _ in margins])

struct _RKVectorParameter
    name::Symbol
    family::Symbol # :ordered_normal | :vector_normal | :simplex_dirichlet |
                   # :elementwise | :mvnormal
    args::Tuple # literals: (location, scale) / (concentration-vector,);
                # :elementwise (element::_RKSampledParameter,); :mvnormal (mean, Σ)
    size::Union{Nothing,Int}
    label::Symbol
    # A data-owned extent is bound as a validated integer shape input.
    # `size` describes this binding for BRM's shape checks.
    extent::Union{Nothing,Symbol}
    # The computed size of implicit ordinal thresholds, or the argument
    # the program reads for a law `args` holds the numbers of:
    # `Dirichlet(K, a)` with a data `a`. `nothing` spells `args`.
    spelled::Any
end
_RKVectorParameter(name, family, args, size, label, extent=nothing) =
    _RKVectorParameter(name, family, args, size, label, extent, nothing)

struct _RKStructuralPlan
    responses::Vector{_RKLikelihoodSpec}
    predictors::Vector{_RKPredictorSpec}
    population_priors::Vector{_RKPopulationPrior}
    parameters::Vector{_RKSampledParameter}
    assignments::Vector{_RKAssignmentSpec}
    derived::Vector{_RKDerivedSpec}
    columns::Dict{Symbol,AbstractVector}
    n_obs::Int
    ranef_buckets::Vector{_RKRanefBucket}
    vector_parameters::Vector{_RKVectorParameter}
    r2d2_priors::Vector{_RKR2D2Prior}
    horseshoe_priors::Vector{_RKHorseshoePrior}
    # Numeric scalars and whole predictor matrices that statements read by
    # name. The binding supplies their current values at runtime.
    inputs::Dict{Symbol,Any}
    # What priors read from the data's arrays (`_rk_prior_read_values!`).
    prior_reads::Dict{Symbol,Any}
    # The predictors no likelihood term reads while it reads others, as RKPPL's
    # activity analysis found them on a first lowering of the same model
    # (`_rk_split_predictors`). Emission states what it would otherwise pool
    # over both kinds once per kind, so the sampler fits the active part only.
    # Empty when every predictor has one role.
    inactive::Set{Symbol}
    # Each categorical column that a random slope or an interaction compares with
    # its levels, and the levels its rows may take. A design's values are checked
    # against them (`_rk_design_checks`), since the program reads any other value
    # as the reference.
    compared_levels::Vector{Pair{Symbol,AbstractVector}}
end
_RKStructuralPlan(responses, predictors, population_priors, parameters, assignments,
        derived, columns, n_obs, ranef_buckets, vector_parameters, r2d2_priors,
        horseshoe_priors, inputs=Dict{Symbol,Any}()) =
    _RKStructuralPlan(responses, predictors, population_priors, parameters, assignments,
        derived, columns, n_obs, ranef_buckets, vector_parameters, r2d2_priors,
        horseshoe_priors, inputs, Dict{Symbol,Any}())
_RKStructuralPlan(responses, predictors, population_priors, parameters, assignments,
        derived, columns, n_obs, ranef_buckets, vector_parameters, r2d2_priors,
        horseshoe_priors, inputs, prior_reads, compared_levels=Pair{Symbol,AbstractVector}[]) =
    _RKStructuralPlan(responses, predictors, population_priors, parameters, assignments,
        derived, columns, n_obs, ranef_buckets, vector_parameters, r2d2_priors,
        horseshoe_priors, inputs, prior_reads, _rk_planned_inactive(), compared_levels)

# The formula part of a plan: a `_RKStructuralPlan` is one, and a `_RKValuePlan`
# holds one beside its assignments and observations. Its predictors, group
# blocks, derived columns and activity decision are read from here in either.
_rk_regression(plan::_RKStructuralPlan) = plan

# The activity decision a planning pass works under (`_brm_rk_plan`'s
# `inactive`). Each pass sets its own, so a model planned inside another never
# inherits one.
const _RK_INACTIVE_PREDICTORS = gensym(:inactive_predictors)
_rk_planned_inactive() =
    get(() -> Set{Symbol}(), task_local_storage(), _RK_INACTIVE_PREDICTORS)::Set{Symbol}

# A callable a prior argument or bound calls that RK source does not spell by
# name (`eps`, a caller's own function), in the head of its lowered call
# (`_rk_lower_assignment_expr`). The emitted program binds it as it binds any
# opaque callable (`_rk_bind_unbound_callees`, `_rk_value_callee!`).
struct _RKUnboundCallee
    callable::Any
end
Base.show(io::IO, callee::_RKUnboundCallee) = print(io, callee.callable)

# The extension constructs helpers, kernels and submodels from `defs` and
# the leaf values in `bindings`. It captures `main` with these local values.
# The same syntax supplies printed source and replay.
#
# `laws` maps each definition BRM states as its law (a group-level block
# `b[…] .~ Normal.(0, tau[1])`, a completion `y_mis[…] .~ Normal.(…)`) to the
# standard reparametrization BRM samples it in (`_RKLawOverlay`). The program
# as written is `defs` and `main`; the backend's target is that program with
# the overlay of every law call applied by RKPPL's `merge`
# (`_rk_law_overlay`), so the parametrization is a post hoc edit of the model.
struct _RKEmittedProgram
    defs::Vector{Expr}
    main::Expr
    bindings::Vector{Pair{Symbol,Any}}
    # Definitions and bindings whose provenance the emitter verified.
    reusable_code::Dict{Symbol,Any}
    laws::Dict{Symbol,Any}
end
_RKEmittedProgram(defs, main, bindings=Pair{Symbol,Any}[]) =
    _RKEmittedProgram(defs, main, bindings, Dict{Symbol,Any}())
_RKEmittedProgram(defs, main, bindings, reusable_code) =
    _RKEmittedProgram(defs, main, bindings, reusable_code, Dict{Symbol,Any}())
_rk_with_main(p::_RKEmittedProgram, main) =
    _RKEmittedProgram(p.defs, main, p.bindings, p.reusable_code, p.laws)

# A value computed once, on first use, under its own lock.
mutable struct _RKOnce
    const lock::ReentrantLock
    value::Any
end
_RKOnce() = _RKOnce(ReentrantLock(), nothing)
_RKOnce(value) = _RKOnce(ReentrantLock(), value)
# `compute` is usually a closure over a backend, whose type spells the model's
# columns, so neither form specializes on it: the value is `Any` either way.
# `_rk_once!(f, x, once)` computes `f(x)`, so a named non-specializing `f`
# compiles once for every model where a closure over `x` would compile per
# model (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer function _rk_once!(@nospecialize(compute), once::_RKOnce)
    lock(once.lock)
    try
        once.value === nothing && (once.value = compute())
        return once.value
    finally
        unlock(once.lock)
    end
end
Base.@nospecializeinfer function _rk_once!(@nospecialize(compute), @nospecialize(arg),
        once::_RKOnce)
    lock(once.lock)
    try
        once.value === nothing && (once.value = compute(arg))
        return once.value
    finally
        unlock(once.lock)
    end
end

# What this process prepared from a backend's program and binding, for the next
# call that would prepare it again. A copy or a serialized backend starts empty
# (its `Serialization` methods sit beside `_BRMSVITargetSlot`'s): these hold AD
# workspaces and compiled programs, which belong to one process.
#
# - `nlme`: the NLME model the minibatch fits prepared from this backend
#   (`brm_svi_fit`, `brm_svi_resume` and their slice and Laplace forms,
#   src/nlme_svi.jl), with the options that decided it: at most one, the last
#   call's. A later call with the same options takes it, and with it the target
#   it holds, instead of preparing both again.
# - `factors`: the backend's authored density-factor catalogue (RKPPL
#   `density_factors`), built on first use. `brm_nlme_view`'s scan of factors
#   that read a unit and every SVI target's ownership read it; each build
#   plans the whole program again (about 5 s warm on a 33-unit model).
# - `coordinates`: the backend's complete coordinate inventory
#   (`_rk_coordinate_records(rk)`), from one emission of its plan. Each
#   inventory emits the whole program, consumer `_rk_callable_source!`
#   providers included, and the start, preparation point, transport and
#   adaptive-centring readers ask for it repeatedly. `reprocess` fills a
#   replay's from the emission that checks its program.
mutable struct _BRMPreparedSlot
    nlme::Any
    const lock::ReentrantLock
    const factors::_RKOnce
    const coordinates::_RKOnce
    # The graph a batch of generated draws is read on: the model conditioned on
    # its omitted responses, or the augmented readout graph of a fit with
    # unobserved collection members.
    const readout::_RKOnce
    # The backend's generated-quantity query (RKPPL's `prepare_generated`).
    const generated::_RKOnce
    # A batch belongs to the fit and replays that keep its sampled units.
    const draw_binding::Base.RefValue{Nothing}
    _BRMPreparedSlot(draw_binding=Ref(nothing)) =
        new(nothing, ReentrantLock(), _RKOnce(), _RKOnce(), _RKOnce(), _RKOnce(), draw_binding)
end
Base.deepcopy_internal(slot::_BRMPreparedSlot, ::IdDict) = _BRMPreparedSlot(slot.draw_binding)

"""
    RKBRMI(brmi; completions=:centered, car_units=nothing)
    RKBRMI(brmi, plan, built)

A [`BRMI`](@ref) lowered to the ReactiveKernels backend. `plan` is the strict,
RK-independent structural plan; `model` is the executable thin-layer program
provided by `BayesianRegressionModelsReactiveKernelsExt` when ReactiveKernels
is loaded. Implemented only by that extension; the generic here lets the core
validate and materialise plans without loading RK.
To fit without a response, omit its column from the fitting data. To redraw
the response at draws of a full fit, use [`reprocess`](@ref)`(rk, design)`
with a design that omits that column, then call
`ReactiveKernelsPPL.prepare_predictive(replay.model, rk_bound_plan(replay))`
on the replay.
`completions` parametrizes the `mi(...)` completions of a model:
`:centered` samples each missing value under its law; `:noncentered`
samples one standard-normal draw `z` per missing value. A
`Normal(location, scale)` value is `location + scale * z` (its `exp` for
`LogNormal`); any other continuous univariate law's value is its support
transform of the draw (`lower + exp(z)` above a lower bound, `upper - exp(z)`
below an upper one, a scaled logistic on an interval, `z` itself on the real
line, the coordinate the centred lowering samples), and each entry observes the
exact density remainder `logpdf(law, x) + log|T'(z)| - log N(z; 0, 1)` in
`:pointwise`. A collection of `mi` sources (`completions = (:x,)`)
non-centers those completions only. All are the same model. A
non-centered completion whose rows lie on the subject grouping axis is a unit
draw of [`brm_nlme_view`](@ref) (two-stage, SVI, Laplace and the NLME
estimators) instead of a shared latent. A centred completion whose law reads
the units' draws is refused there, since its density would then be a prior
term reading them; the fits that take a `@brm` model lower exactly such
completions non-centered themselves. The missing entries of an `mi(y)`
response that no likelihood term reads are a generated quantity, and their
free entries keep their law under every spelling.
[`brm_coordinate_transport`](@ref) pairs the non-centered draws with Stan's
centred entries. [`reprocess`](@ref) keeps the backend's
parametrization. The grouped entries of `mi(x)::shares(total, rows)` take
`:noncentered` under any law: their coordinates (the centred ones, which
the transport pairs with Stan's) are standard-normal draws, and each group
observes the rest of their density, the law at its entries and the shares'
log-Jacobian less the draws' standard-normal density. The density is the
centred one; `:pointwise` holds those group terms as the observation of a
placeholder per group. The entries of no group are non-centered like any
other completion's.
`car_units` samples `car(...)` fields by their unit border separator: unit
labels row-aligned with a field's rows (the name of a column the model reads,
or the labels themselves) give each area the unit of its rows. One such entry
labels every field; fields on different row sets each take their own, keyed by
their area column (`car_units = (area = :units, area_b = :units_b)`), and a
field without an entry keeps the default lowering. The separator
holds the areas of no unit or of several units and, on each border between two
units, the border areas of the side with fewer of them. Given the separator
values and each unit's sum over its interior areas (per connected component),
the units' interiors are independent Gaussians, so the field is sampled as
standard-normal draws: shared ones for those values (`<field>.w`) and, per
unit `k`, ones for its interior (`<field>.z_k`). This is the default
lowering's field and density, up to a constant Jacobian, soft sum-to-zero
included; a component inside one unit is all that unit's draws. [`brm_nlme_view`](@ref) then reads
the interior draws (and a BYM2 field's per-area iid part) as unit draws, so θ
holds the separator values and the sums instead of one coordinate per area.
Each unit's interior, and the shared values, are mapped through sparse
Cholesky factors, linear in the graph's edges. [`reprocess`](@ref) keeps the
fit's separation on a frozen replay and lowers a rebuild with the same
`car_units` columns; [`brm_coordinate_transport`](@ref) maps a separated field
to SBBRMI's field through the separation's exact linear map.

The three-argument constructor wraps an existing artifact build without
planning, translation or kernel construction.
Pass the original `brmi`, `artifact.plan` and that artifact's
`built = build_kernel(rk_translate_artifact(artifact))`. For the fit's
coordinates, save `artifact = BayesianRegressionModels.emit_rk_artifact(rk; case_id)`
from `rk = RKBRMI(brmi)`. The source-only form on `brmi` precedes the
decision to split shared effects between fitted and generated predictors.
The wrapper retains these exact values; the caller must preserve their common
provenance. Retain the bound program separately for
queries. This constructor supports coordinate transport and its physical check
on that existing build.

[`brm_source`](@ref) returns the `brmi` passed to either constructor;
`parent(backend)` is that model after prior-address resolution.

A backend constructs its program's definitions, lowers the model and binds its
data once on first use. Every query reads that binding. The data are the copy
`brmi` holds (see [`@brm`](@ref)), so later changes to the table the model was
built from reach no query, whether it was prepared before or after them.
[`reprocess`](@ref) replays share the fit's translated program and bind only
their own data, a copy of the columns they read from the new data.
"""
struct RKBRMI{P<:BRMI,PL,M,S<:BRMI}
    parent::P
    plan::PL
    model::M
    # Translation is per program, binding per data. `program` (the emitted
    # source and its local definitions) is shared with every `reprocess`
    # replay that emits the same program with the same callables; `bound` is
    # this backend's own binding of it. Both are filled by the ReactiveKernels
    # extension on first use.
    program::_RKOnce
    bound::_RKOnce
    # The BRMI the caller passed (`brm_source`). A replay around the same
    # model forwards it.
    source::S
    # The frozen preprocessing a data-free backend binds in place of the
    # training data (a `BRMFittedState`), or `nothing` for a backend of its own
    # data or a replay of one.
    fitted::Any
    # The BRM plan whose binding produced `model`'s retained layout. Frozen
    # replays can share that build with a different plan. Inspection uses this
    # provenance to avoid presenting the old layout's shapes as current.
    model_plan::Any
    # The training fit and new rows for a compatible frozen generated-draw
    # replay. They are binding provenance and survive clearing prepared caches.
    generated_design::Union{Nothing,NamedTuple}
    # A replay's own rows (`_RKReplayRows`), or `nothing` when `parent` is bound
    # to the rows `plan` holds. A replay's `parent` stays the fitted model.
    replay_rows::Any
    # The generated parameters `model` holds as coordinates, by the names RKPPL's
    # `generated_sampled_sites` lists. Only a backend of `rk_generated_replay`, or
    # a replay of one, has any. Such a graph is read, never sampled.
    keep::Tuple{Vararg{Symbol}}
    # What this process prepared from the backend (`_BRMPreparedSlot`).
    prepared::_BRMPreparedSlot
    # The retained parent is the model the plan lowered: `optional(...)`
    # priors and grouping-column addresses are already resolved
    # (`_brm_resolve_prior_addresses`).
    function RKBRMI(parent::BRMI, plan, model; program::_RKOnce=_RKOnce(),
            bound::_RKOnce=_RKOnce(), source::BRMI=parent, fitted=nothing,
            model_plan=plan, draw_binding=Ref(nothing), generated_design=nothing,
            replay_rows=nothing, keep=())
        parent = _rk_resolved_parent(parent, fitted, replay_rows)
        new{typeof(parent),typeof(plan),typeof(model),typeof(source)}(parent,
            plan, model, program, bound, source, fitted, model_plan, generated_design,
            replay_rows, keep, _BRMPreparedSlot(draw_binding))
    end
end

# A backend's inputs are read-only. A caller that must not clone them (a
# Laplace plan copying its prepared problem) seeds the backend in `stackdict`.
# Julia's generic method never consults `stackdict` for an immutable value, so
# the seed is honoured here, on every path that reaches the backend: a problem
# also holds it through its prior kernel. An unseeded copy (one per chain)
# copies the backend once and shares that copy across those paths. The built
# model's lowered `program` is code, like the shared `_RKProgram`: its rebuilt
# law arguments hold modules (`Core.GlobalRef(Base, :getproperty)` in a `gmrf`
# field's geometry), which Julia refuses to deepcopy, so it is shared.
function Base.deepcopy_internal(rk::RKBRMI, stackdict::IdDict)
    haskey(stackdict, rk) && return stackdict[rk]
    rk.model isa NamedTuple && foreach(values(rk.model)) do value
        value isa Expr && !haskey(stackdict, value) && (stackdict[value] = value)
    end
    stackdict[rk] = invoke(Base.deepcopy_internal, Tuple{Any,IdDict}, rk, stackdict)
end

# Plain `@nospecialize`: one compiled body for every model, while typed
# callers still infer the field's type.
Base.parent(@nospecialize(x::RKBRMI)) = x.parent
brm_source(@nospecialize(x::RKBRMI)) = x.source
structure_of(x::RKBRMI) = structure_of(parent(x))
priors_of(x::RKBRMI) = priors_of(parent(x))

# Julia's declared level order, shared with the emitted `levels(g)` axes.
# Categorical pools retain their order and unobserved declared levels.
function _rk_grouping_levels(col::AbstractVector)
    collect(CA.levels(col))
end

function _rk_num_coefficients(plan::_RKStructuralPlan)
    total = 0
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        if term.kind === :intercept || term.kind === :continuous ||
                term.kind === :ar || term.kind === :monotonic ||
                term.kind === :me
            total += 1
        elseif term.kind === :factor
            if haskey(term.options, :index)
                total += length(term.options.labels)
                continue
            end
            width = length(_rk_grouping_levels(
                plan.columns[only(term.columns)]))
            total += term.options.coding === :fullrank ? width : width - 1
        end
    end
    total
end

_rk_plan_summary(plan::_RKStructuralPlan) = string(
    _rk_num_coefficients(plan), " population coefficients and ",
    plan.n_obs, " observations")
Base.show(io::IO, x::RKBRMI) = print(io, "RKBRMI with ", _rk_plan_summary(x.plan))

# Implemented only by the ReactiveKernels package extension. Keeping the
# generic here lets the core validate and materialise plans without loading RK.
function _brm_rk_model end

"""
    rk_logdensity_problem(backend::RKBRMI; ad_backend, u0) -> problem

A `LogDensityProblems`-compatible density over the backend's packed
unconstrained coordinates (order 1: value + gradient). `ad_backend` is a
`DifferentiationInterface` AD type (e.g. reverse-mode `AutoEnzyme`).

`ad_backend = nothing` prepares the density alone, for a check at a fixed point
or a sampler without gradients: no gradient is compiled and no AD package is
needed. Such a problem reports order 0, and asking it for a gradient throws an
`ArgumentError`. The keyword stays required, so a gradient is never left out by
omission.

`LogDensityProblems.logdensity_and_gradient(problem, u)` returns a fresh
gradient on each call. To supply the output storage, use
`ReactiveKernelsPPL.sampler_value_and_gradient!(problem, g, u)`. It returns
`(value, g)` with the gradient written directly into `g`. Use a writable
gradient destination supported by the backend, disjoint from `u` and from
any gradient still in use. For the packed sampler path, use two
`Vector{Float64}`s of length `LogDensityProblems.dimension(problem)`.
Other position vectors are converted to `Vector{Float64}`.

Use one problem per concurrent caller. See [`rk_sampler_query`](@ref)
to inspect the preparation.

`u0` is the packed point at which the gradient is prepared. Preparation runs
the model once there to set up the gradient's buffers. Choose a point where the
model evaluates: where it throws, preparation warns and goes on, and the
gradient allocates more on every call. The density and the gradient's values do
not depend on `u0`. The default is the prior medians,
`brm_start(backend, (;); base = :prior_median)`, except that a coordinate whose
prior has no finite median keeps the zero point's value instead of being
refused: the zero point, the earlier default, is not a point of every model (an
ODE unstable at unit rates). Implemented only by the
`BayesianRegressionModelsReactiveKernelsExt` package extension.
"""
function rk_logdensity_problem end

"""
    rk_sampler_query(problem) -> ReactiveKernelsPPL.SamplerQuery

Return the sampler already prepared by [`rk_logdensity_problem`](@ref).
For example, `rk_sampler_query(problem).kernel isa ReactiveKernels.NonAllocatingKernel`
checks which density kernel was selected. Measure the gradient separately.

The query shares its workspace with `problem`. Use `deepcopy(problem)` for
an independent caller.
"""
function rk_sampler_query end

"""
    rk_restore_draws(backend::RKBRMI, U::AbstractMatrix) -> NamedTuple

Restore named constrained parameters from an unconstrained draws matrix `U`
(`dimension` rows × draws columns, e.g. sampler output): coefficient
predictors map to `(size × draws)` matrices, sampled parameters to
length-`draws` vectors. Implemented only by the
`BayesianRegressionModelsReactiveKernelsExt` package extension.
"""
function rk_restore_draws end

const _RK_ADMITTED_SPELLINGS =
    "`y ~ Normal(mu, s)` + `mu ~ ...`, `y ~ BernoulliLogit(eta)` (or " *
    "`Bernoulli(logistic(eta))`) + `eta ~ ...`, `y ~ Bernoulli(p)` + " *
    "`logit(p) ~ ...`, `y ~ Poisson(mu)` + `log(mu) ~ ...`, " *
    "`H ~ Binomial(n, p)` + `logit(p) ~ ...` (or `Binomial(n, " *
    "logistic(eta))` + `eta ~ ...`), `y ~ NegativeBinomial2(mu, phi)` + " *
    "`log(mu) ~ ...`, `y ~ Gamma(alpha, mu/alpha)` + `log(mu) ~ ...`, " *
    "`y ~ CategoricalLogit(eta_2, ..., eta_K)` + identity `eta_j ~ ...`, " *
    "`y ~ OrderedLogistic(eta)` + `eta ~ ...`, `y ~ Ordinal(structure, " *
    "link, eta)` + `eta ~ 0 + ...`, `obs ~ Multinomial(N, s)` + " *
    "`s ~ Dirichlet(...)`, `y ~ Categorical(s)` + `s ~ Dirichlet(...)`, " *
    "slice-2 group A: `y ~ Bernoulli(p)` / `H ~ Binomial(n, p)` + " *
    "`probit(p)` / `cloglog(p) ~ ...`, `y ~ Beta(mu*kappa, " *
    "(1-mu)*kappa)` + `logit(mu) ~ ...` (`kappa` a `log(kappa) ~ ...` " *
    "predictor, sampled parameter, scalar assignment, or positive " *
    "literal), group B: `y ~ LocationScale(mu, " *
    "s, TDist(nu))` + `mu ~ ...` (`nu` a `log(nu) ~ ...` predictor, " *
    "sampled parameter, or positive literal), group C: " *
    "`c ~ ZeroInflatedPoisson(lambda, " *
    "zi)` + `log(lambda) ~ ...`, `[y1, y2] ~ " *
    "MvNormalCholesky([mu1, mu2], L)` + `L ~ LKJCovarianceFactor(K; " *
    "...)` + identity `mu_j ~ ...`, `y ~ MixtureModel([D1, ..., " *
    "DK], w)` (K >= 1 same-family Normal/Bernoulli/Poisson/Binomial/" *
    "NegativeBinomial2/Gamma/Beta components + literal/Dirichlet " *
    "weights), or group C: `c ~ HurdlePoisson(lambda, p0)` + " *
    "`log(lambda) ~ ...` (`p0` a `logit(p0) ~ ...` predictor, sampled " *
    "parameter, or (0, 1] literal) or `y ~ InverseGaussian(mu, lam)` + " *
    "`log(mu) ~ ...` (`lam` a `log(lam) ~ ...` predictor, sampled " *
    "parameter, scalar assignment, or positive literal), or group D: " *
    "`c ~ BetaBinomial2(n, " *
    "mu, phi)` + `logit(mu) ~ ...` (`n` an integer column or literal; " *
    "`phi` a `log(phi) ~ ...` predictor, sampled parameter, scalar " *
    "assignment, or positive literal), " *
    "or group C: `y ~ VonMises(mu, kappa)` / `y ~ CircularVonMises(mu, " *
    "kappa; interval=(lo, hi))` + `mu ~ ...` (`kappa` a `log(kappa) ~ ...` " *
    "predictor, sampled parameter, or positive literal), or group C: " *
    "`y ~ LogNormal(mu, sigma)` + `mu ~ ...` (`sigma` a sampled " *
    "parameter, scalar assignment, or positive literal), or group C: " *
    "`y ~ Exponential(mu)` + `log(mu) ~ ...`"

Base.@nospecializeinfer function _rk_predictor_link(@nospecialize(brmi::BRMI), target::Symbol)
    prefix = "RK backend"
    op = linear_predictor_op(brmi, target)
    lhs, _ = getargs(op, 2)
    link_fn, _ = _peel_lp_lhs(lhs)
    link_fn === identity && return :identity
    link_fn isa Function || error(
        "$prefix: predictor `$target` has an uninterpretable link; " *
        "admitted links are identity, logit, log, probit (or norminvcdf), " *
        "cloglog, and atanh")
    name = nameof(link_fn)
    name === :logit && return :logit
    name === :log && return :log
    # Stan's builtin inverse of `Phi`, which BRM exports, is the probit.
    name in (:probit, :norminvcdf) && return :probit
    name === :cloglog && return :cloglog
    # A correlation-like coefficient in (-1, 1), such as an AR(1) `phi`.
    name === :atanh && return :atanh
    error("$prefix: predictor `$target` uses link `$name`; admitted links " *
          "are identity, logit, log, probit (or norminvcdf), cloglog, and atanh")
end

_rk_is_predictor_ref(arg, candidates::AbstractVector{Symbol}) =
    arg isa NamedColumn && name(arg) in candidates
_rk_is_predictor_ref(arg, predictor::Symbol) =
    arg isa NamedColumn && name(arg) === predictor

# How location-slot messages spell the admitted predictor(s): one candidate
# reads exactly as before; two name the choice.
_rk_lp_phrase(candidates::AbstractVector{Symbol}) =
    length(candidates) == 1 ? "the linear predictor `$(only(candidates))`" :
    "one of the referenced linear predictors ($(join(candidates, ", ")))"

# Same, for the Bernoulli/Binomial probability slot (bare or `logistic` wrap).
_rk_probability_phrase(candidates::AbstractVector{Symbol}) =
    length(candidates) == 1 ?
    "the linear predictor `$(only(candidates))` or " *
    "`logistic($(only(candidates)))`" :
    "one of the referenced linear predictors " *
    "($(join(candidates, ", "))) or the `logistic` wrap of one of them"

# The location predictor: the candidate the location slot names.
function _rk_location_arg(arg, candidates::Vector{Symbol}, response::Symbol,
        slot::String, tail::String)
    prefix = "RK backend"
    arg isa NamedColumn && name(arg) in candidates && return name(arg)
    error("$prefix: response `$response` $slot must be " *
          "$(_rk_lp_phrase(candidates)) $tail")
end

function _rk_strip_logistic(arg, candidates::AbstractVector{Symbol})
    # `Bernoulli(logistic(eta))` lowers identically to `BernoulliLogit(eta)`;
    # the emitter strips the wrapper so the contract sees one spelling.
    # Returns the wrapped candidate's name (the location predictor).
    arg isa ExprColumn && getf(arg) === logistic || return nothing
    args = getargs(arg)
    length(args) == 1 && _rk_is_predictor_ref(only(args), candidates) ||
        return nothing
    isempty(getkwargs(arg)) || return nothing
    name(only(args))
end

# The identity-link predictor a `Bernoulli`/`Binomial` probability wraps in
# `logistic`; any other probability is an error.
function _rk_logistic_location(arg, candidates::AbstractVector{Symbol},
        predictor_link, response)
    prefix = "RK backend"
    location = _rk_strip_logistic(arg, candidates)
    location === nothing && error(
        "$prefix: response `$response` probability must be " *
        "$(_rk_probability_phrase(candidates)); admitted " *
        "spellings: $_RK_ADMITTED_SPELLINGS")
    predictor_link[location] === :identity || error(
        "$prefix: response `$response` applies `logistic` on top of a " *
        "$(predictor_link[location])-link predictor (double link); use an " *
        "identity-link predictor")
    location
end

# Returns `(scale, scale_predictor)` with exactly one side non-nothing: a
# scalar (parameter/assignment/literal) or a distributional bare-predictor
# reference. A predictor shadows a same-named data column here, matching
# the location slot (a data scale takes the value route,
# `_rk_data_law_argument`, so the LP reading is the only one left here).
function _rk_scale_argument(arg, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol, what::String,
        candidates::Vector{Symbol})
    prefix = "RK backend"
    arg isa NamedColumn && name(arg) in candidates &&
        return (nothing, name(arg))
    arg isa Number && return (_rk_positive_literal(arg, response, what), nothing)
    if arg isa NamedColumn
        parent(arg) isa DataColumn && error(
            "$prefix: response `$response` $what cannot be a data column; " *
            "slice 1 admits a sampled parameter, a scalar assignment, or " *
            "a positive numeric literal")
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments, "response `$response` $what")
        kind === :number &&
            return (_rk_positive_literal(value, response, what), nothing)
        return (value, nothing)
    end
    error("$prefix: response `$response` $what must be a sampled parameter, " *
          "a positive numeric literal, or the second linear predictor " *
          "(`log(sigma) ~ ...` + bare `sigma`; deterministic wrappers " *
          "such as `exp(...)` spell as an LP link instead)")
end

# A positive scale or shape read from a linear predictor must invert a `log`
# link, so every row's value is positive by construction.
function _rk_log_scale_predictor(predictor, predictor_link, response, what, spelling)
    predictor === nothing || predictor_link[predictor] === :log || error(
        "RK backend: response `$response` $what predictor `$predictor` " *
        "must be log-link; write a `$spelling ~ ...` submodel")
    nothing
end

# Binomial trials: an integer data column (values validated once columns
# cross) or a non-negative integer literal. Folded constants ride the
# literal path; sampled parameters, live assignments, and expressions
# cannot — the thin layer takes `ColumnRef | Int` only.
function _rk_trials_argument(arg, response::Symbol,
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol})
    prefix = "RK backend"
    arg isa Number && return _rk_trials_literal(arg, response)
    if arg isa NamedColumn
        parent(arg) isa DataColumn && return name(arg)
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments, "response `$response` trials")
        kind === :number && return _rk_trials_literal(value, response)
        error("$prefix: response `$response` trials must be an integer " *
              "data column or a non-negative integer literal, not a " *
              "sampled parameter or assignment")
    end
    error("$prefix: response `$response` trials must be an integer data " *
          "column or a non-negative integer literal")
end

function _rk_trials_literal(x::Number, response::Symbol)
    prefix = "RK backend"
    isfinite(Float64(x)) && x == round(x) && x >= 0 || error(
        "$prefix: response `$response` trials literal must be a " *
        "non-negative integer")
    Int(x)
end

# Student-t degrees of freedom: the `LocationScale` base must be a
# `TDist(nu)` call whose nu is a positive literal, a sampled parameter,
# numeric scalar data, a scalar assignment, or a bare-predictor reference (a
# `log(nu) ~ ...` submodel — the hurdle vscale precedent; a predictor
# shadows a same-named data column here, matching the scale slot). A
# fixed data value follows the literal's positive-finite normalization.
# Returns `(nu, nu_predictor)` with exactly one side non-nothing.
function _rk_nu_argument(base, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol,
        candidates::Vector{Symbol})
    prefix = "RK backend"
    base isa ExprColumn && getf(base) === TDist || error(
        "$prefix: response `$response` `LocationScale` base must be " *
        "`TDist(nu)`; write `LocationScale(mu, s, TDist(nu))` with a " *
        "`mu ~ ...` predictor")
    bargs = getargs(base)
    length(bargs) == 1 || error(
        "$prefix: response `$response` `LocationScale` base `TDist` " *
        "needs one argument; write `TDist(nu)`")
    isempty(getkwargs(base)) || error(
        "$prefix: response `$response` `LocationScale` base `TDist` " *
        "takes no keywords")
    arg = only(bargs)
    arg isa NamedColumn && name(arg) in candidates &&
        return (nothing, name(arg))
    arg isa Number && return (_rk_positive_literal(arg, response,
        "degrees of freedom"), nothing)
    if arg isa NamedColumn
        parent(arg) isa DataColumn &&
            return (_rk_nu_data(parent(arg), response), nothing)
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments, "response `$response` degrees of freedom")
        kind === :number && return (_rk_positive_literal(value, response,
            "degrees of freedom"), nothing)
        return (value, nothing)
    end
    error("$prefix: response `$response` degrees of freedom must be a " *
          "sampled parameter, positive numeric scalar data or literal, " *
          "a scalar " *
          "assignment, or the second linear predictor (`log(nu) ~ ...` " *
          "+ bare `nu`; deterministic wrappers such as `exp(...)` " *
          "spell as an LP link instead)")
end

_rk_nu_data(column::DataColumn{<:Real}, response::Symbol) =
    _rk_positive_literal(parent(column), response, "degrees of freedom")

_rk_nu_data(::DataColumn, response::Symbol) = error(
    "RK backend: response `$response` degrees of freedom data must be " *
    "a numeric scalar; per-observation degrees of freedom data are not yet supported")

# Zero-inflated-Poisson zero probability. Returns `(zi, zi_predictor)`
# with exactly one side non-nothing: a scalar (parameter/assignment /
# literal in [0, 1]) or a distributional bare-predictor reference (a
# modeled-zi response — the hurdle p_zero precedent; the call site pins
# the logit link). A predictor shadows a same-named data column here,
# matching the location slot; a data column can never be a scalar.
function _rk_zero_inflation_argument(arg, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol,
        candidates::Vector{Symbol})
    prefix = "RK backend"
    arg isa NamedColumn && name(arg) in candidates &&
        return (nothing, name(arg))
    arg isa Number && return (_rk_probability_literal(arg, response,
        "zero-inflation probability"), nothing)
    if arg isa NamedColumn
        parent(arg) isa DataColumn && error(
            "$prefix: response `$response` zero-inflation probability " *
            "cannot be a data column; slice 1 admits a sampled " *
            "parameter, a scalar assignment, or a literal in [0, 1]")
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments,
            "response `$response` zero-inflation probability")
        kind === :number && return (_rk_probability_literal(value, response,
            "zero-inflation probability"), nothing)
        return (value, nothing)
    end
    error("$prefix: response `$response` zero-inflation probability must " *
          "be a sampled parameter, a literal in [0, 1], a scalar " *
          "assignment, or the second linear predictor " *
          "(`logit(zi) ~ ...` + bare `zi`)")
end

# Negative-binomial success probability: a literal in [0, 1], a sampled
# parameter, a scalar assignment (the ZIP zero-inflation precedent —
# same gates, `success probability` nouns), or a distributional
# bare-predictor reference (a `logit(p)` submodel — the hurdle p_zero
# precedent; the caller gates the logit link). A data column can never
# be a scalar. Returns `(prob, prob_predictor)` with exactly one side
# non-nothing.
function _rk_nb_probability_argument(arg, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol,
        candidates::Vector{Symbol})
    prefix = "RK backend"
    arg isa NamedColumn && name(arg) in candidates &&
        return (nothing, name(arg))
    arg isa Number && return (_rk_probability_literal(arg, response,
        "success probability"), nothing)
    if arg isa NamedColumn
        parent(arg) isa DataColumn && error(
            "$prefix: response `$response` success probability " *
            "cannot be a data column; slice 2 admits a sampled " *
            "parameter, a scalar assignment, or a literal in [0, 1]")
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments,
            "response `$response` success probability")
        kind === :number && return (_rk_probability_literal(value, response,
            "success probability"), nothing)
        return (value, nothing)
    end
    error("$prefix: response `$response` success probability must " *
          "be a sampled parameter, a literal in [0, 1], a scalar " *
          "assignment, or the second linear predictor")
end

# Gamma mean-shape form: `Gamma(alpha, mu/alpha)` with the SAME alpha in
# both positions (same name, or equal literals) — mirrors the thin
# layer's double-alpha identity rule. The shape may be a scalar or a
# distributional bare-predictor reference; the numerator names the location
# predictor. Returns `(shape, shape_predictor, location)`.
function _rk_gamma_shape_args(args, candidates::Vector{Symbol},
        response::Symbol, parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol})
    prefix = "RK backend"
    # One candidate renders exactly the old messages; two spell the location
    # as a metavariable (it is identified by the numerator check below).
    loc = length(candidates) == 1 ? string(only(candidates)) : "<location>"
    length(args) == 2 || error(
        "$prefix: response `$response` `Gamma` needs `(shape, scale)`; " *
        "write `Gamma(alpha, $loc/alpha)` with a `log($loc)` " *
        "predictor")
    shape, shape_predictor = _rk_scale_argument(args[1], parameters,
        assignments, consts, aliases, response, "shape", candidates)
    scale = args[2]
    scale isa ExprColumn && getf(scale) === (/) || error(
        "$prefix: response `$response` `Gamma` scale must be " *
        "`$loc/alpha` with the same shape in both positions")
    isempty(getkwargs(scale)) || error(
        "$prefix: response `$response` `Gamma` scale takes no keywords")
    sargs = getargs(scale)
    length(sargs) == 2 && _rk_is_predictor_ref(sargs[1], candidates) || error(
        "$prefix: response `$response` `Gamma` scale must be " *
        "`$loc/alpha` with $(_rk_lp_phrase(candidates)) itself")
    _rk_gamma_same_alpha(args[1], sargs[2]) || error(
        "$prefix: response `$response` `Gamma` shape and scale divisor " *
        "must be identical (`Gamma(alpha, $loc/alpha)`); distinct " *
        "shapes are out of slice 1")
    shape, shape_predictor, name(sargs[1])
end

function _rk_gamma_same_alpha(shape_arg, divisor_arg)
    shape_arg isa Number && divisor_arg isa Number &&
        return shape_arg == divisor_arg
    shape_arg isa NamedColumn && divisor_arg isa NamedColumn &&
        return name(shape_arg) == name(divisor_arg) &&
            typeof(parent(shape_arg)) === typeof(parent(divisor_arg))
    false
end

# Beta mean-concentration form: `Beta(mu*kappa, (1-mu)*kappa)` with the
# SAME mu (the linear predictor itself) and the SAME kappa in both
# positions — mirrors the thin layer's structural-match rule. Either
# multiplication order admits; anything else fails closed. The
# concentration is a scalar (sampled parameter / scalar assignment /
# positive literal) or a `log(kappa)` scale predictor (the VonMises
# precedent). Returns `(concentration, concentration_predictor,
# location)`.
function _rk_beta_shape_args(args, candidates::Vector{Symbol},
        response::Symbol, parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol})
    prefix = "RK backend"
    length(candidates) == 1 || length(candidates) == 2 || error(
        "$prefix: response `$response` `Beta` takes one location " *
        "predictor plus an optional concentration predictor")
    # One candidate renders exactly the old messages; two spell the location
    # as a metavariable (it is identified by the complement check below).
    loc = length(candidates) == 1 ? string(only(candidates)) : "<location>"
    length(args) == 2 || error(
        "$prefix: response `$response` `Beta` needs `(a, b)`; write " *
        "`Beta($loc*kappa, (1-$loc)*kappa)` with a " *
        "`logit($loc)` predictor")
    main_factors = _rk_beta_split_product(
        args[1], loc, response, "first")
    comp_factors = _rk_beta_split_product(
        args[2], loc, response, "second")
    location = length(candidates) == 1 ? only(candidates) :
        _rk_beta_location_candidate(main_factors, comp_factors,
            candidates, response)
    main_mu, main_kappa = _rk_beta_orient_factors(main_factors,
        f -> _rk_is_predictor_ref(f, location), location, response,
        "first", "`$location*kappa`")
    comp_mu, comp_kappa = _rk_beta_orient_factors(comp_factors,
        f -> _rk_beta_is_complement(f, location), location, response,
        "second", "`(1-$location)*kappa`")
    _rk_gamma_same_alpha(main_kappa, comp_kappa) || error(
        "$prefix: response `$response` `Beta` concentration must be " *
        "identical in both positions (`Beta($location*kappa, " *
        "(1-$location)*kappa)`); distinct concentrations are out of " *
        "slice 2")
    concentration, concentration_predictor = _rk_scale_argument(
        main_kappa, parameters, assignments, consts,
        aliases, response, "concentration", candidates)
    concentration, concentration_predictor, location
end

# A broadcast observation preserves Julia's distinction between a scalar
# concentration multiplying a predictor (*) and two predictors combined
# row by row (.*). Both spell the two factors of a Beta shape.
_rk_beta_product(x) = x isa ExprColumn &&
    getf(x) in (*, _brm_julia_product, _brm_dotted_product)

# Split one `Beta` position into its two factors: a bare product, no
# keywords. Orientation (which factor is mu-side) happens in
# `_rk_beta_orient_factors`, so either multiplication order admits. The
# spelling takes a metavariable when two candidates leave the location
# unidentified (the Gamma `<location>` precedent).
function _rk_beta_split_product(position, predictor::Union{Symbol,AbstractString},
        response::Symbol, which::String)
    _rk_beta_product(position) ||
        error("RK backend: response `$response` `Beta` $which argument " *
              "must be a product (`$predictor*kappa` / " *
              "`(1-$predictor)*kappa`)")
    isempty(getkwargs(position)) ||
        error("RK backend: response `$response` `Beta` $which argument " *
              "takes no keywords")
    pargs = getargs(position)
    length(pargs) == 2 ||
        error("RK backend: response `$response` `Beta` $which argument " *
              "must be a two-factor product")
    return pargs[1], pargs[2]
end

# Orient `(mu-side, kappa-side)`: the factor passing `mu_test` is mu.
function _rk_beta_orient_factors(factors, mu_test, predictor::Symbol,
        response::Symbol, which::String, form::String)
    f1, f2 = factors
    mu_test(f1) && return f1, f2
    mu_test(f2) && return f2, f1
    error("RK backend: response `$response` `Beta` $which argument must " *
          "be $form")
end

_rk_beta_is_complement(factor, predictor::Symbol) =
    factor isa ExprColumn && getf(factor) === (-) &&
    let cargs = getargs(factor)
        length(cargs) == 2 && cargs[1] isa Number && cargs[1] == 1 &&
            _rk_is_predictor_ref(cargs[2], predictor)
    end

# Two-candidate Beta: the location is the candidate appearing bare in the
# first position with its `(1-.)` complement in the second (the kappa
# predictor rides the other factor in both). Anything else fails closed
# naming the admitted form.
function _rk_beta_location_candidate(main_factors, comp_factors,
        candidates::Vector{Symbol}, response::Symbol)
    found = Symbol[c for c in candidates
        if any(f -> _rk_is_predictor_ref(f, c), main_factors) &&
            any(f -> _rk_beta_is_complement(f, c), comp_factors)]
    length(found) == 1 || error(
        "RK backend: response `$response` `Beta` arguments must be " *
        "`<location>*kappa` / `(1-<location>)*kappa` with the same " *
        "location and identical kappa")
    only(found)
end

function _rk_positive_literal(x::Number, response::Symbol, what::String)
    prefix = "RK backend"
    value = Float64(x)
    isfinite(value) && value > 0 || error(
        "$prefix: response `$response` $what must be finite and positive")
    value
end

function _rk_probability_literal(x::Number, response::Symbol, what::String)
    prefix = "RK backend"
    value = Float64(x)
    isfinite(value) && 0 <= value <= 1 || error(
        "$prefix: response `$response` $what must lie in [0, 1]")
    value
end

# `CircularVonMises` principal interval: only the `interval` keyword is
# admitted (macro validation already enforces the shape, so this is
# RK-attributed defense plus the parse). The pair rule itself is the
# shared `_brm_circular_interval` (finite endpoints, `lo < hi`, width
# `2pi` within `8eps`).
function _rk_circular_interval(kwargs, response::Symbol)
    prefix = "RK backend"
    for key in keys(kwargs)
        key === :interval || error(
            "$prefix: response `$response` `CircularVonMises` takes only " *
            "the `interval` keyword, got `$key`")
    end
    _brm_circular_interval(kwargs)
end

# Classifies the peeled distribution call against the response's
# referenced predictors (one, or two for a distributional response). The
# location predictor is identified positionally per family; a second
# candidate in the scale/shape slot becomes `scale_predictor`. Leveled
# families return the same shape (location is the lead predictor; the
# categorical-logit tail arrives via `extra`). Returns
# `(; family, link, scale, scale_predictor, trials, location)` plus a
# `nu`/`nu_predictor` pair on the Student-t arm, a `zero_inflation`
# key on the zero-inflated-Poisson arm, and an `interval` key on the
# von-Mises arm only; the caller rejects unclaimed candidates and a
# scale/nu slot naming the location.
function _rk_classify_response(rhs::ExprColumn, candidates::Vector{Symbol},
        predictor_link::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol,
        extra::Vector{Symbol} = Symbol[],
        extra_links::Vector{Symbol} = Symbol[])
    prefix = "RK backend"
    head = getf(rhs)
    args = getargs(rhs)
    # Ordinal carries its SB keywords (`discrimination`, `per_threshold`);
    # the arm below admits exactly those two. `CircularVonMises`
    # carries its SB `interval` keyword the same way.
    head !== Ordinal && head !== CircularVonMises &&
        (isempty(getkwargs(rhs)) || error(
            "$prefix: response `$response` distribution keywords are out of " *
            "slice 1; admitted spellings: $_RK_ADMITTED_SPELLINGS"))
    if head === Normal
        length(args) == 2 || error(
            "$prefix: response `$response` `Normal` needs `(location, scale)`")
        location = _rk_location_arg(args[1], candidates, response, "location",
            "itself, not a deterministic transform; write the transform " *
            "into the predictor formula")
        plink = predictor_link[location]
        scale, scale_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "scale", candidates)
        triple = (:gaussian, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Normal` with a " *
            "$plink-link predictor; slice 1 admits " *
            "$_RK_ADMITTED_SPELLINGS")
        return (; family=:gaussian, link=plink, scale, scale_predictor,
            trials=nothing, location)
    elseif head === BernoulliLogit
        length(args) == 1 || error(
            "$prefix: response `$response` `BernoulliLogit` needs one argument")
        location = _rk_location_arg(only(args), candidates, response,
            "argument", "itself")
        # NOTE: triple (:bernoulli_logit, :logit, :logit) exists for the
        # plain-`Bernoulli` head only; a `BernoulliLogit` head on a
        # logit-link predictor would apply the link twice.
        plink = predictor_link[location]
        plink === :identity || error(
            "$prefix: response `$response` applies `BernoulliLogit` on top " *
            "of a $plink-link predictor (double link); use an " *
            "identity-link predictor")
        return (; family=:bernoulli_logit, link=:logit, scale=nothing,
            scale_predictor=nothing, trials=nothing, location)
    elseif head === Bernoulli
        length(args) == 1 || error(
            "$prefix: response `$response` `Bernoulli` needs one argument")
        arg = only(args)
        if _rk_is_predictor_ref(arg, candidates)
            location = name(arg)
            plink = predictor_link[location]
            # The triple table is the admission key: plain `Bernoulli(p)`
            # over a logit/probit/cloglog predictor (slice-2 group A adds
            # the latter two). Identity stays closed — the identity
            # spelling wraps `logistic` (stripped below).
            for family in (:bernoulli_logit, :bernoulli_probit,
                    :bernoulli_cloglog)
                (family, plink, plink) in
                    _RK_ADMITTED_TRIPLES || continue
                return (; family, link=plink, scale=nothing,
                    scale_predictor=nothing, trials=nothing, location)
            end
            error(
                "$prefix: response `$response` pairs plain `Bernoulli` with " *
                "a $plink-link predictor; write `BernoulliLogit` " *
                "with an identity predictor or `Bernoulli(p)` with a " *
                "`logit(p)`/`probit(p)`/`cloglog(p)` predictor")
        end
        stripped = _rk_logistic_location(arg, candidates, predictor_link, response)
        return (; family=:bernoulli_logit, link=:logit, scale=nothing,
            scale_predictor=nothing, trials=nothing, location=stripped)
    elseif head === Poisson
        length(args) == 1 || error(
            "$prefix: response `$response` `Poisson` needs one argument")
        location = _rk_location_arg(only(args), candidates, response, "rate",
            "itself; write `Poisson(mu)` with a `log(mu)` predictor " *
            "(slice 1 has no `Poisson(exp(..))` spelling)")
        plink = predictor_link[location]
        triple = (:poisson_log, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Poisson` with a " *
            "$plink-link predictor; write `Poisson(mu)` with a " *
            "`log(mu)` predictor")
        return (; family=:poisson_log, link=plink, scale=nothing,
            scale_predictor=nothing, trials=nothing, location)
    elseif head === Exponential
        length(args) == 1 || error(
            "$prefix: response `$response` `Exponential` needs one argument")
        location = _rk_location_arg(only(args), candidates, response, "scale",
            "itself; write `Exponential(mu)` with a `log(mu)` predictor " *
            "(slice 2 has no `Exponential(exp(..))` spelling)")
        plink = predictor_link[location]
        triple = (:exponential_log, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Exponential` with a " *
            "$plink-link predictor; write `Exponential(mu)` with a " *
            "`log(mu)` predictor")
        return (; family=:exponential_log, link=plink, scale=nothing,
            scale_predictor=nothing, trials=nothing, location)
    elseif head === HurdlePoisson
        length(args) == 2 || error(
            "$prefix: response `$response` `HurdlePoisson` needs " *
            "`(rate, p_zero)`; write `HurdlePoisson(lambda, p_zero)` " *
            "with a `log(lambda)` predictor")
        location = _rk_location_arg(args[1], candidates, response, "rate",
            "itself; write `HurdlePoisson(lambda, p_zero)` with a " *
            "`log(lambda)` predictor (slice 2 has no " *
            "`HurdlePoisson(exp(..))` spelling)")
        plink = predictor_link[location]
        # p_zero rides the scale slot (scalar sampled parameter /
        # assignment / literal) or the scale-predictor slot (a
        # `logit(p_zero)` hu submodel — the vscale precedent).
        p_zero, p_zero_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "p_zero", candidates)
        p_zero isa Number && p_zero > 1 && error(
            "$prefix: response `$response` `HurdlePoisson` p_zero " *
            "literal must lie in (0, 1], got $p_zero")
        p_zero_predictor !== nothing &&
            predictor_link[p_zero_predictor] !== :logit && error(
                "$prefix: response `$response` `HurdlePoisson` p_zero " *
                "predictor `$(p_zero_predictor)` must be logit-link; " *
                "write a `logit(p_zero) ~ ...` hu submodel")
        triple = (:hurdle_poisson, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `HurdlePoisson` with " *
            "a $plink-link predictor; write " *
            "`HurdlePoisson(lambda, p_zero)` with a `log(lambda)` " *
            "predictor")
        return (; family=:hurdle_poisson, link=plink, scale=p_zero,
            scale_predictor=p_zero_predictor, trials=nothing, location)
    elseif head === InverseGaussian
        length(args) == 2 || error(
            "$prefix: response `$response` `InverseGaussian` needs " *
            "`(mean, shape)`; write `InverseGaussian(mu, lam)` " *
            "with a `log(mu)` predictor")
        location = _rk_location_arg(args[1], candidates, response, "mean",
            "itself; write `InverseGaussian(mu, lam)` with a `log(mu)` " *
            "predictor (slice 2 has no `InverseGaussian(exp(..))` spelling)")
        plink = predictor_link[location]
        # lam rides the scale slot (scalar sampled parameter /
        # assignment / positive literal) or the scale-predictor slot (a
        # `log(lam)` submodel — the von-Mises vscale precedent).
        lam, lam_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "shape", candidates)
        lam_predictor !== nothing &&
            predictor_link[lam_predictor] !== :log && error(
                "$prefix: response `$response` `InverseGaussian` shape " *
                "predictor `$(lam_predictor)` must be log-link; " *
                "write a `log(lam) ~ ...` submodel")
        triple = (:wald, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `InverseGaussian` with " *
            "a $plink-link predictor; write " *
            "`InverseGaussian(mu, lam)` with a `log(mu)` predictor")
        return (; family=:wald, link=plink, scale=lam,
            scale_predictor=lam_predictor, trials=nothing, location)
    elseif head === Binomial
        length(args) == 2 || error(
            "$prefix: response `$response` `Binomial` needs `(trials, " *
            "probability)`")
        trials = _rk_trials_argument(args[1], response, parameters,
            assignments, consts, aliases)
        arg = args[2]
        if _rk_is_predictor_ref(arg, candidates)
            location = name(arg)
            plink = predictor_link[location]
            # Triple-table admission like `Bernoulli` above (slice-2
            # group A adds probit/cloglog).
            for family in (:binomial_logit, :binomial_probit,
                    :binomial_cloglog)
                (family, plink, plink) in
                    _RK_ADMITTED_TRIPLES || continue
                return (; family, link=plink, scale=nothing,
                    scale_predictor=nothing, trials, location)
            end
            error(
                "$prefix: response `$response` pairs `Binomial` with a " *
                "$plink-link predictor; write `Binomial(n, p)` " *
                "with a `logit(p)`/`probit(p)`/`cloglog(p)` predictor or " *
                "`Binomial(n, logistic(eta))` with an identity predictor")
        end
        stripped = _rk_logistic_location(arg, candidates, predictor_link, response)
        return (; family=:binomial_logit, link=:logit, scale=nothing,
            scale_predictor=nothing, trials, location=stripped)
    elseif head === BetaBinomial2
        length(args) == 3 || error(
            "$prefix: response `$response` `BetaBinomial2` needs " *
            "`(trials, mean, precision)`; write `BetaBinomial2(n, mu, " *
            "phi)` with a `logit(mu)` predictor")
        trials = _rk_trials_argument(args[1], response, parameters,
            assignments, consts, aliases)
        location = _rk_location_arg(args[2], candidates, response, "mean",
            "itself; write `BetaBinomial2(n, mu, phi)` with a " *
            "`logit(mu)` predictor (group D has no " *
            "`BetaBinomial2(n, logistic(..), phi)` spelling)")
        plink = predictor_link[location]
        # Precision rides the scale slot (scalar sampled parameter /
        # assignment / positive literal) or the scale-predictor slot (a
        # `log(precision)` submodel — the VonMises precedent).
        precision, precision_predictor = _rk_scale_argument(args[3],
            parameters, assignments, consts, aliases, response,
            "precision", candidates)
        # Log-only precision predictor (the VonMises precedent): a
        # precision is positive, so only the `log` link inverts.
        precision_predictor !== nothing &&
            predictor_link[precision_predictor] !== :log && error(
                "$prefix: response `$response` `BetaBinomial2` precision " *
                "predictor `$(precision_predictor)` must be log-link; " *
                "write a `log(precision) ~ ...` submodel")
        triple = (:beta_binomial_logit, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `BetaBinomial2` with " *
            "a $plink-link predictor; write " *
            "`BetaBinomial2(n, mu, phi)` with a `logit(mu)` predictor " *
            "(group D admits a logit mu link only)")
        return (; family=:beta_binomial_logit, link=plink, scale=precision,
            scale_predictor=precision_predictor, trials, location)
    elseif head === NegativeBinomial2
        length(args) == 2 || error(
            "$prefix: response `$response` `NegativeBinomial2` needs " *
            "`(mean, dispersion)`; write `NegativeBinomial2(mu, phi)` " *
            "with a `log(mu)` predictor")
        location = _rk_location_arg(args[1], candidates, response, "mean",
            "itself; write `NegativeBinomial2(mu, phi)` with a `log(mu)` " *
            "predictor (slice 1 has no `NegativeBinomial2(exp(..))` spelling)")
        plink = predictor_link[location]
        dispersion, dispersion_predictor = _rk_scale_argument(args[2],
            parameters, assignments, consts, aliases, response, "dispersion",
            candidates)
        triple = (:nb2_log, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `NegativeBinomial2` with " *
            "a $plink-link predictor; write " *
            "`NegativeBinomial2(mu, phi)` with a `log(mu)` predictor")
        return (; family=:nb2_log, link=plink, scale=dispersion,
            scale_predictor=dispersion_predictor, trials=nothing, location)
    elseif head === NegativeBinomial
        length(args) == 2 || error(
            "$prefix: response `$response` `NegativeBinomial` needs " *
            "`(shape, probability)`; write `NegativeBinomial(r, p)` " *
            "with a `log(r)` predictor")
        location = _rk_location_arg(args[1], candidates, response, "shape",
            "itself; write `NegativeBinomial(r, p)` with a `log(r)` " *
            "predictor (slice 2 has no `NegativeBinomial(exp(..))` spelling)")
        plink = predictor_link[location]
        # p rides the scale slot (scalar sampled parameter /
        # assignment / literal) or the scale-predictor slot (a
        # `logit(p)` submodel — the hurdle p_zero precedent).
        prob, prob_predictor = _rk_nb_probability_argument(args[2],
            parameters, assignments, consts, aliases, response, candidates)
        prob_predictor !== nothing &&
            predictor_link[prob_predictor] !== :logit && error(
                "$prefix: response `$response` `NegativeBinomial` success " *
                "probability predictor `$(prob_predictor)` must be " *
                "logit-link; write a `logit(p) ~ ...` submodel")
        triple = (:negative_binomial, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `NegativeBinomial` with " *
            "a $plink-link predictor; write " *
            "`NegativeBinomial(r, p)` with a `log(r)` predictor")
        return (; family=:negative_binomial, link=plink, scale=prob,
            scale_predictor=prob_predictor, trials=nothing, location)
    elseif head === BinomialLogit
        error("$prefix: response `$response` `BinomialLogit` is out of " *
              "slice 1; write `Binomial(n, p)` with a `logit(p)` " *
              "predictor or `Binomial(n, logistic(eta))` with an " *
              "identity predictor")
    elseif head === Gamma
        shape, shape_predictor, location =
            _rk_gamma_shape_args(args, candidates, response, parameters,
                assignments, consts, aliases)
        plink = predictor_link[location]
        triple = (:gamma_log, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Gamma` with a " *
            "$plink-link predictor; write `Gamma(alpha, " *
            "mu/alpha)` with a `log(mu)` predictor")
        return (; family=:gamma_log, link=plink, scale=shape,
            scale_predictor=shape_predictor, trials=nothing, location)
    elseif head === Weibull
        length(args) == 2 || error(
            "$prefix: response `$response` `Weibull` needs " *
            "`(shape, scale)`; write `Weibull(k, theta)` " *
            "with a `log(theta)` predictor")
        # Distributions `(shape, scale)` order: the scale is the location
        # predictor, and the shape rides the scale slot (scalar sampled
        # parameter / assignment / positive literal) or the
        # scale-predictor slot (a `log(shape)` submodel — the VonMises
        # kappa precedent), as SBBRMI reads it.
        location = _rk_location_arg(args[2], candidates, response, "scale",
            "itself; write `Weibull(k, theta)` with a `log(theta)` " *
            "predictor (slice 2 has no `Weibull(k, exp(..))` spelling)")
        shape, shape_predictor = _rk_scale_argument(args[1], parameters,
            assignments, consts, aliases, response, "shape", candidates)
        _rk_log_scale_predictor(shape_predictor, predictor_link, response,
            "`Weibull` shape", "log(shape)")
        plink = predictor_link[location]
        triple = (:weibull, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Weibull` with " *
            "a $plink-link predictor; write " *
            "`Weibull(k, theta)` with a `log(theta)` predictor")
        return (; family=:weibull, link=plink, scale=shape,
            scale_predictor=shape_predictor, trials=nothing, location)
    elseif head === OrderedLogistic
        length(args) == 1 || error(
            "$prefix: response `$response` `OrderedLogistic` needs one " *
            "argument; write `OrderedLogistic(eta)` with an `eta ~ ...` " *
            "predictor")
        predictor = only(candidates)
        _rk_is_predictor_ref(only(args), predictor) || error(
            "$prefix: response `$response` location must be the linear " *
            "predictor `$predictor` itself")
        plink = predictor_link[predictor]
        triple = (:ordered_logit, :logit, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `OrderedLogistic` with " *
            "a $plink-link predictor; write `OrderedLogistic(eta)` " *
            "with an identity-link predictor")
        return (; family=:ordered_logit, link=:logit, scale=nothing,
            scale_predictor=nothing, trials=nothing, location=predictor)
    elseif head === Ordinal
        length(args) == 3 || error(
            "$prefix: response `$response` `Ordinal` needs `(structure, " *
            "link, eta)`; write `Ordinal(Cumulative(), LogitLink(), eta)` " *
            "with an `eta ~ 0 + ...` predictor")
        structure = _brm_ordinal_tag(args[1], OrdinalStructure; prefix)
        link_tag = _brm_ordinal_tag(args[2], OrdinalLink; prefix)
        link = _RK_ORDINAL_LINKS[nameof(typeof(link_tag))]
        # The location is whichever candidate the eta slot names (a
        # modeled discrimination adds a second candidate).
        loc = args[3]
        loc isa NamedColumn && name(loc) in candidates || error(
            "$prefix: response `$response` `Ordinal` location must be " *
            "$(_rk_lp_phrase(candidates)) itself")
        location = name(loc)
        _brm_ordinal_has_fixed_intercept(args[3]) && error(
            "$prefix: `Ordinal($response)` cannot include a fixed intercept " *
            "in `eta`; the estimated thresholds already supply the location. " *
            "Use `eta ~ 0 + ...`.")
        plink = predictor_link[location]
        triple = (:ordinal, link, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Ordinal` with a " *
            "$plink-link predictor; write `Ordinal(structure, " *
            "link, eta)` with an identity-link predictor")
        return (; family=:ordinal, link, scale=nothing,
            scale_predictor=nothing, trials=nothing, location)
    elseif head === CategoricalLogit
        lead = only(candidates)
        preds = [lead; extra...]
        length(args) == length(preds) || error(
            "$prefix: response `$response` `CategoricalLogit` arguments " *
            "must be its resolved non-reference predictors " *
            "($(join(preds, ", ")))")
        # A class block's marker wraps its one predictor.
        _brm_class_block_ref(rhs) === nothing ||
            (args = map(arg -> only(getargs(arg)), args))
        for (arg, owned) in zip(args, preds)
            _rk_is_predictor_ref(arg, owned) || error(
                "$prefix: response `$response` `CategoricalLogit` argument " *
                "must be the linear predictor `$owned` itself (class order " *
                "follows argument order)")
        end
        for (owned, plink) in
                zip(preds, [predictor_link[lead]; extra_links...])
            triple = (:categorical_logit, :logit, plink)
            triple in _RK_ADMITTED_TRIPLES || error(
                "$prefix: response `$response` pairs `CategoricalLogit` " *
                "with a $plink-link predictor `$owned`; write identity-link " *
                "predictors (`eta_j ~ ...`)")
        end
        return (; family=:categorical_logit, link=:logit, scale=nothing,
            scale_predictor=nothing, trials=nothing, location=lead)
    elseif head === Beta
        concentration, concentration_predictor, predictor =
            _rk_beta_shape_args(args, candidates, response,
                parameters, assignments, consts, aliases)
        # Log-only concentration predictor (the VonMises precedent): a
        # concentration is positive, so only the `log` link inverts.
        concentration_predictor !== nothing &&
            predictor_link[concentration_predictor] !== :log && error(
                "$prefix: response `$response` `Beta` concentration " *
                "predictor `$(concentration_predictor)` must be log-link; " *
                "write a `log(kappa) ~ ...` submodel")
        plink = predictor_link[predictor]
        triple = (:beta_logit, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `Beta` with a " *
            "$plink-link predictor; write `Beta(mu*kappa, " *
            "(1-mu)*kappa)` with a `logit(mu)` predictor (slice 2 " *
            "admits a logit mu link only)")
        return (; family=:beta_logit, link=plink, scale=concentration,
            scale_predictor=concentration_predictor, trials=nothing,
            location=predictor)
    elseif head === LocationScale
        length(args) == 3 || error(
            "$prefix: response `$response` `LocationScale` needs " *
            "`(location, scale, base)`; write `LocationScale(mu, s, " *
            "TDist(nu))` with a `mu ~ ...` predictor")
        location = _rk_location_arg(args[1], candidates, response, "location",
            "itself, not a deterministic transform; write the transform " *
            "into the predictor formula")
        plink = predictor_link[location]
        scale, scale_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "scale", candidates)
        nu, nu_predictor = _rk_nu_argument(args[3], parameters, assignments,
            consts, aliases, response, candidates)
        nu_predictor !== nothing &&
            predictor_link[nu_predictor] !== :log && error(
                "$prefix: response `$response` `LocationScale` degrees " *
                "of freedom predictor `$(nu_predictor)` must be " *
                "log-link; write a `log(nu) ~ ...` submodel")
        triple = (:student_t, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `LocationScale` with a " *
            "$plink-link predictor; write `LocationScale(mu, s, " *
            "TDist(nu))` with an identity-link predictor")
        return (; family=:student_t, link=plink, scale, scale_predictor,
            trials=nothing, location, nu, nu_predictor)
    elseif head === ZeroInflatedPoisson
        length(args) == 2 || error(
            "$prefix: response `$response` `ZeroInflatedPoisson` needs " *
            "`(rate, zi)`; write `ZeroInflatedPoisson(lambda, zi)` with " *
            "a `log(lambda)` predictor")
        location = _rk_location_arg(args[1], candidates, response, "rate",
            "itself, not a deterministic transform; write the transform " *
            "into the predictor formula")
        plink = predictor_link[location]
        # zi rides the scalar slot (sampled parameter / assignment /
        # literal) or the scale-predictor slot (a `logit(zi)`
        # submodel — the hurdle p_zero precedent).
        zi, zi_predictor = _rk_zero_inflation_argument(args[2], parameters,
            assignments, consts, aliases, response, candidates)
        zi_predictor !== nothing &&
            predictor_link[zi_predictor] !== :logit && error(
                "$prefix: response `$response` `ZeroInflatedPoisson` zi " *
                "predictor `$(zi_predictor)` must be logit-link; " *
                "write a `logit(zi) ~ ...` submodel")
        triple = (:zero_inflated_poisson, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `ZeroInflatedPoisson` " *
            "with a $plink-link predictor; write " *
            "`ZeroInflatedPoisson(lambda, zi)` with a `log(lambda)` " *
            "predictor")
        return (; family=:zero_inflated_poisson, link=plink, scale=nothing,
            scale_predictor=zi_predictor, trials=nothing, location,
            zero_inflation=zi)
    elseif head === VonMises || head === CircularVonMises
        circular = head === CircularVonMises
        headname = circular ? "CircularVonMises" : "VonMises"
        length(args) == 2 || error(
            "$prefix: response `$response` `$headname` needs " *
            "`(location, concentration)`; write `$headname(mu, kappa)` " *
            "with a `mu ~ ...` predictor")
        location = _rk_location_arg(args[1], candidates, response, "location",
            "itself, not a deterministic transform; write the transform " *
            "into the predictor formula")
        plink = predictor_link[location]
        # kappa rides the scale slot (scalar sampled parameter /
        # assignment / positive literal) or the scale-predictor slot (a
        # `log(kappa)` submodel — the hurdle vscale precedent).
        kappa, kappa_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "concentration",
            candidates)
        kappa_predictor !== nothing &&
            predictor_link[kappa_predictor] !== :log && error(
                "$prefix: response `$response` `$headname` concentration " *
                "predictor `$(kappa_predictor)` must be log-link; " *
                "write a `log(kappa) ~ ...` submodel")
        interval = circular ? _rk_circular_interval(getkwargs(rhs), response) :
            nothing
        triple = (:von_mises, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `$headname` with a " *
            "$plink-link predictor; write `$headname(mu, kappa)` " *
            "with an identity-link predictor")
        return (; family=:von_mises, link=plink, scale=kappa,
            scale_predictor=kappa_predictor, trials=nothing, location,
            interval)
    elseif head === LogNormal
        length(args) == 2 || error(
            "$prefix: response `$response` `LogNormal` needs " *
            "`(location, scale)`; write `LogNormal(mu, sigma)` " *
            "with a `mu ~ ...` predictor")
        location = _rk_location_arg(args[1], candidates, response, "location",
            "itself, not a deterministic transform; write the transform " *
            "into the predictor formula")
        plink = predictor_link[location]
        # sigma rides the scale slot (scalar sampled parameter /
        # assignment / positive literal) or the scale-predictor slot (a
        # `log(sigma)` submodel — the VonMises kappa precedent), as
        # SBBRMI reads it.
        sigma, sigma_predictor = _rk_scale_argument(args[2], parameters,
            assignments, consts, aliases, response, "scale", candidates)
        _rk_log_scale_predictor(sigma_predictor, predictor_link, response,
            "`LogNormal` scale", "log(sigma)")
        triple = (:lognormal, plink, plink)
        triple in _RK_ADMITTED_TRIPLES || error(
            "$prefix: response `$response` pairs `LogNormal` with a " *
            "$plink-link predictor; write `LogNormal(mu, sigma)` " *
            "with an identity-link predictor")
        return (; family=:lognormal, link=plink, scale=sigma,
            scale_predictor=sigma_predictor, trials=nothing, location)
    elseif head === MvNormalCholesky
        # Joint correlated-outcomes response (SB
        # `[y1..yK] ~ MvNormalCholesky([mu1..muK], L)`): Phase 4 resolved
        # the means positionally (`candidates` holds the lead, `extra`
        # the tail), so only the factor stem and the identity links are
        # left here. The stem's LKJ shape and width gate in Phase 6
        # (linkage needs the planned parameters).
        length(args) == 2 || error(
            "$prefix: response `$response` `MvNormalCholesky(means, " *
            "factor)` needs exactly two arguments")
        means, factor = args
        means isa AbstractVector || error(
            "$prefix: response `$response` `MvNormalCholesky` means must " *
            "use vector syntax `[mu1, mu2, ...]`, got $(typeof(means))")
        factor isa NamedColumn || error(
            "$prefix: response `$response` `MvNormalCholesky` factor must " *
            "name an `LKJCovarianceFactor` declaration, got " *
            "$(typeof(factor))")
        stem = name(factor)
        stem in parameters || error(
            "$prefix: response `$response` joint factor `$stem` must be " *
            "a sampled parameter, not observed data; declare it with " *
            "`$stem ~ LKJCovarianceFactor(K; ...)`")
        location = first(candidates)
        linked = Tuple{Symbol,Symbol}[(location, predictor_link[location]);
            ((p, l) for (p, l) in zip(extra, extra_links))...]
        bad = [p for (p, l) in linked if l !== :identity]
        isempty(bad) || error(
            "$prefix: response `$response` joint mean predictor(s) " *
            "$(join(bad, ", ")) must be identity-link (joint means " *
            "enter the MvNormal directly)")
        return (; family=:mvnormal_cholesky, link=:identity, scale=nothing,
            scale_predictor=nothing, trials=nothing, location, factor=stem)
    end
    head_name = head isa Function ? nameof(head) :
        head isa Type ? nameof(head) : string(head)
    error("$prefix: response `$response` family `$head_name` is not " *
          "admitted; admitted spellings: $_RK_ADMITTED_SPELLINGS")
end

# ---- finite mixtures (MixtureModel responses) ----
#
# Each component classifies like a single-family response of its family
# (same arg shapes, same predictor-link rules), generalized only in the
# location slot: a linear predictor, a sampled scalar parameter, or a
# numeric literal. Params/literals ride the constrained scale — no link
# inversion — so the AST wraps predictor locations and inlines the rest
# bare. Components share one Julia head (SB's `allequal(Ts)` rule: a
# `BernoulliLogit`/`Bernoulli` mix is two RK spellings of one RK family
# but SB rejects it, so RK rejects it too — everything admitted here
# has an SB number).

# Component args are numeric-or-names all the way down (SB rejects
# Booleans post-lowering; the planner rejects them pre-lowering).
function _rk_mixture_no_bool!(node, k::Int, response::Symbol)
    prefix = "RK backend"
    node isa Bool && error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "arguments must be numeric, got a Boolean")
    node isa ExprColumn &&
        foreach(a -> _rk_mixture_no_bool!(a, k, response), getargs(node))
    (node isa AbstractVector || node isa Tuple) &&
        foreach(a -> _rk_mixture_no_bool!(a, k, response), node)
    nothing
end

# A mixture location: a referenced linear predictor, a sampled scalar
# parameter, or a numeric literal. Assignments are scale-only (the
# surface location slot takes predictor | param | literal). Returns
# `(kind, value)` with `value::Union{Symbol,Float64}`.
function _rk_mixture_location_arg(arg, candidates::Vector{Symbol},
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol, what::String)
    prefix = "RK backend"
    arg isa NamedColumn && name(arg) in candidates &&
        return (:predictor, name(arg))
    arg isa Bool && error(
        "$prefix: response `$response` $what must be numeric, got a Boolean")
    arg isa Number && return (:literal, Float64(arg))
    arg isa NamedColumn && parent(arg) isa DataColumn && error(
        "$prefix: response `$response` $what cannot be a data column; " *
        "write a linear predictor, a sampled parameter, or a numeric literal")
    if arg isa NamedColumn
        kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
            parameters, assignments, "response `$response` $what")
        kind === :param && return (:param, value)
        kind === :number && return (:literal, value)
        error("$prefix: response `$response` $what must be a linear " *
              "predictor, a sampled parameter, or a numeric literal " *
              "(assignments are scale-only)")
    end
    error("$prefix: response `$response` $what must be a linear " *
          "predictor, a sampled parameter, or a numeric literal")
end

# A mixture scalar slot (Bernoulli/Binomial probability once the
# predictor spellings are excluded): a sampled scalar parameter or a
# numeric literal. A bare predictor reaching here names a misused
# predictor (the predictor arms ran first), never a valid spelling.
function _rk_mixture_scalar_slot(arg, candidates::Vector{Symbol},
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol, what::String, tail::String)
    prefix = "RK backend"
    message = "$prefix: response `$response` $what must be $tail"
    arg isa Bool && error(
        "$prefix: response `$response` $what must be numeric, got a Boolean")
    arg isa Number && return (:literal, Float64(arg))
    arg isa NamedColumn && name(arg) in candidates && error(message)
    arg isa NamedColumn && parent(arg) isa DataColumn && error(message)
    arg isa NamedColumn || error(message)
    kind, value = _rk_resolve_use_ref(name(arg), consts, aliases,
        parameters, assignments, "response `$response` $what")
    kind === :param && return (:param, value)
    kind === :number && return (:literal, value)
    error(message)
end

function _rk_mixture_unit_literal(x::Number, response::Symbol, what::String)
    prefix = "RK backend"
    value = Float64(x)
    isfinite(value) && 0 <= value <= 1 || error(
        "$prefix: response `$response` $what must be a probability in [0, 1]")
    value
end

_rk_mixture_head_name(head) =
    head isa Function ? nameof(head) :
    head isa Type ? nameof(head) : string(head)

# First-referenced predictor order over the component args (deduped,
# possibly empty — all-scalar mixtures reference no predictor). Total:
# malformed shapes collect nothing and fail specifically in Phase 5.
# This structural route has only shared literal/simplex/scalar weights.
# Computed weights use the value route and its full dependency reachability.
function _rk_mixture_refs(program, rhs::ExprColumn, response::Symbol)
    declared = Set{Symbol}(node.name for node in program.operations
        if node.role === :predictor)
    names = Symbol[]
    args = getargs(rhs)
    isempty(args) || _rk_mixture_walk_refs!(
        names, Set{Symbol}(), args[1], declared)
    names
end

function _rk_mixture_walk_refs!(names::Vector{Symbol}, seen::Set{Symbol},
        node, declared::Set{Symbol})
    if node isa NamedColumn
        name(node) in declared && name(node) ∉ seen &&
            (push!(names, name(node)); push!(seen, name(node)))
        return nothing
    elseif node isa ExprColumn
        for arg in getargs(node)
            _rk_mixture_walk_refs!(names, seen, arg, declared)
        end
        return nothing
    elseif node isa AbstractVector || node isa Tuple
        for el in node
            _rk_mixture_walk_refs!(names, seen, el, declared)
        end
        return nothing
    end
    nothing
end

function _rk_classify_mixture(rhs::ExprColumn, candidates::Vector{Symbol},
        predictor_link::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol},
        vectors::Dict{Symbol,_RKVectorParameter}, response::Symbol)
    prefix = "RK backend"
    args = getargs(rhs)
    length(args) == 2 || error(
        "$prefix: response `$response` `MixtureModel` expects " *
        "`(components, weights)`, got $(length(args)) arguments")
    isempty(getkwargs(rhs)) || error(
        "$prefix: response `$response` `MixtureModel` takes no keywords")
    components, weights_arg = args
    components isa AbstractVector || error(
        "$prefix: response `$response` `MixtureModel` components must be " *
        "a vector of distribution calls, got $(typeof(components))")
    K = length(components)
    K >= 1 || error(
        "$prefix: response `$response` `MixtureModel` needs at least one " *
        "component")
    for (k, comp) in enumerate(components)
        comp isa ExprColumn || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "must be a distribution call, got $(typeof(comp))")
    end
    heads = map(getf, components)
    allequal(heads) || error(
        "$prefix: response `$response` `MixtureModel` components must " *
        "share one family (found " *
        "$(join(unique!(map(string, heads)), ", "))); heterogeneous " *
        "mixtures are not supported here)")
    classified = map(enumerate(components)) do (k, comp)
        _rk_classify_mixture_component(comp, k, candidates, predictor_link,
            parameters, assignments, consts, aliases, response)
    end
    trials = _rk_mixture_shared_trials(
        components, first(classified).family, parameters, assignments,
        consts, aliases, response)
    weights = _rk_mixture_weights(weights_arg, K, response, vectors,
        parameters)
    anchor = _rk_mixture_anchor(classified, weights, response)
    (; family=:mixture, link=first(classified).link,
        components=classified, weights, trials, anchor,
        component_family=first(classified).family)
end

function _rk_classify_mixture_component(comp::ExprColumn, k::Int,
        candidates::Vector{Symbol}, predictor_link::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol)
    prefix = "RK backend"
    head = getf(comp)
    cargs = getargs(comp)
    isempty(getkwargs(comp)) || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "(`$(_rk_mixture_head_name(head))`) takes no constructor keywords")
    _rk_mixture_no_bool!(comp, k, response)
    # A predictor location's link, checked per family (params/literals
    # ride the constrained scale — no link applies).
    link_of(kind, loc) =
        kind === :predictor ? predictor_link[loc] : nothing
    if head === Normal
        length(cargs) == 2 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`Normal` needs `(location, scale)`")
        lkind, loc = _rk_mixture_location_arg(cargs[1], candidates,
            parameters, assignments, consts, aliases, response,
            "component $k location")
        plink = link_of(lkind, loc)
        plink === nothing || plink === :identity || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "pairs `Normal` with a $plink-link predictor `$loc`; write " *
            "an identity-link predictor, a sampled parameter, or a literal")
        scale, scale_predictor = _rk_scale_argument(cargs[2], parameters,
            assignments, consts, aliases, response, "component $k scale",
            candidates)
        return _RKMixtureComponent(
            :gaussian, :identity, loc, lkind, scale, scale_predictor)
    elseif head === BernoulliLogit
        length(cargs) == 1 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`BernoulliLogit` needs one argument")
        lkind, loc = _rk_mixture_location_arg(only(cargs), candidates,
            parameters, assignments, consts, aliases, response,
            "component $k location")
        # Logit-scale positions never ride bare: a bare parameter or
        # literal under `BernoulliLogit` is logit-scale, but the
        # decomposed twin reads its argument as a probability (SB
        # computes `bernoulli_logit_lpmf` — logistic inside). Only
        # identity predictors admit (their linear value wraps).
        lkind === :predictor || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`BernoulliLogit` needs an identity-link predictor " *
            "location (a bare parameter or literal is logit-scale, " *
            "not a probability); write `Bernoulli(p)` with a sampled " *
            "parameter or literal probability, or `BernoulliLogit(eta)` " *
            "with an identity predictor")
        plink = predictor_link[loc]
        plink === :identity || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "applies `BernoulliLogit` on top of a $plink-link predictor " *
            "`$loc` (double link); use an identity-link predictor")
        return _RKMixtureComponent(
            :bernoulli_logit, :logit, loc, lkind, nothing, nothing)
    elseif head === Bernoulli
        length(cargs) == 1 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`Bernoulli` needs one argument")
        arg = only(cargs)
        prob_tail = "a `logit(p)` predictor, `logistic(eta)` over an " *
            "identity-link predictor, a sampled parameter, or a " *
            "probability literal in [0, 1]"
        if _rk_is_predictor_ref(arg, candidates)
            loc = name(arg)
            plink = predictor_link[loc]
            plink === :logit || error(
                "$prefix: response `$response` `MixtureModel` component " *
                "$k pairs `Bernoulli` with a $plink-link predictor " *
                "`$loc`; mixture v1 admits $prob_tail")
            return _RKMixtureComponent(
                :bernoulli_logit, :logit, loc, :predictor, nothing, nothing)
        end
        stripped = _rk_strip_logistic(arg, candidates)
        if stripped !== nothing
            predictor_link[stripped] === :identity || error(
                "$prefix: response `$response` `MixtureModel` component " *
                "$k applies `logistic` on top of a " *
                "$(predictor_link[stripped])-link predictor `$stripped` " *
                "(double link); mixture v1 admits $prob_tail")
            return _RKMixtureComponent(:bernoulli_logit, :logit,
                stripped, :predictor, nothing, nothing)
        end
        lkind, loc = _rk_mixture_scalar_slot(arg, candidates, parameters,
            assignments, consts, aliases, response,
            "component $k probability", prob_tail)
        lkind === :literal &&
            _rk_mixture_unit_literal(loc, response, "component $k probability")
        return _RKMixtureComponent(
            :bernoulli_logit, :logit, loc, lkind, nothing, nothing)
    elseif head === Poisson
        length(cargs) == 1 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`Poisson` needs one argument")
        lkind, loc = _rk_mixture_location_arg(only(cargs), candidates,
            parameters, assignments, consts, aliases, response,
            "component $k rate")
        plink = link_of(lkind, loc)
        if plink !== nothing && plink !== :log
            error("$prefix: response `$response` `MixtureModel` component " *
                  "$k pairs `Poisson` with a $plink-link predictor " *
                  "`$loc`; write `Poisson(mu)` with a `log(mu)` " *
                  "predictor, a sampled parameter, or a positive literal")
        end
        lkind === :literal &&
            _rk_positive_literal(loc, response, "component $k rate")
        return _RKMixtureComponent(
            :poisson_log, :log, loc, lkind, nothing, nothing)
    elseif head === Binomial
        length(cargs) == 2 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`Binomial` needs `(trials, probability)`")
        arg = cargs[2]
        prob_tail = "a `logit(p)` predictor, `logistic(eta)` over an " *
            "identity-link predictor, a sampled parameter, or a " *
            "probability literal in [0, 1]"
        if _rk_is_predictor_ref(arg, candidates)
            loc = name(arg)
            plink = predictor_link[loc]
            plink === :logit || error(
                "$prefix: response `$response` `MixtureModel` component " *
                "$k pairs `Binomial` with a $plink-link predictor " *
                "`$loc`; mixture v1 admits $prob_tail")
            return _RKMixtureComponent(
                :binomial_logit, :logit, loc, :predictor, nothing, nothing)
        end
        stripped = _rk_strip_logistic(arg, candidates)
        if stripped !== nothing
            predictor_link[stripped] === :identity || error(
                "$prefix: response `$response` `MixtureModel` component " *
                "$k applies `logistic` on top of a " *
                "$(predictor_link[stripped])-link predictor `$stripped` " *
                "(double link); mixture v1 admits $prob_tail")
            return _RKMixtureComponent(:binomial_logit, :logit,
                stripped, :predictor, nothing, nothing)
        end
        lkind, loc = _rk_mixture_scalar_slot(arg, candidates, parameters,
            assignments, consts, aliases, response,
            "component $k probability", prob_tail)
        lkind === :literal &&
            _rk_mixture_unit_literal(loc, response, "component $k probability")
        return _RKMixtureComponent(
            :binomial_logit, :logit, loc, lkind, nothing, nothing)
    elseif head === BinomialLogit
        error("$prefix: response `$response` `MixtureModel` component $k " *
              "`BinomialLogit` is out of mixture v1; write `Binomial(n, " *
              "p)` with a `logit(p)` predictor, `Binomial(n, " *
              "logistic(eta))` with an identity predictor, or a sampled " *
              "parameter / literal probability")
    elseif head === NegativeBinomial2
        length(cargs) == 2 || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "`NegativeBinomial2` needs `(mean, dispersion)`; write " *
            "`NegativeBinomial2(mu, phi)` with a `log(mu)` predictor, a " *
            "sampled parameter, or a positive literal mean")
        lkind, loc = _rk_mixture_location_arg(cargs[1], candidates,
            parameters, assignments, consts, aliases, response,
            "component $k mean")
        plink = link_of(lkind, loc)
        plink === nothing || plink === :log || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "pairs `NegativeBinomial2` with a $plink-link predictor " *
            "`$loc`; write a `log(mu)` predictor, a sampled parameter, " *
            "or a positive literal mean")
        lkind === :literal &&
            _rk_positive_literal(loc, response, "component $k mean")
        dispersion, dispersion_predictor = _rk_scale_argument(cargs[2],
            parameters, assignments, consts, aliases, response,
            "component $k dispersion", candidates)
        return _RKMixtureComponent(:nb2_log, :log, loc, lkind,
            dispersion, dispersion_predictor)
    elseif head === Gamma
        shape, shape_predictor, lkind, loc =
            _rk_mixture_gamma_args(cargs, k, candidates, predictor_link,
                parameters, assignments, consts, aliases, response)
        return _RKMixtureComponent(
            :gamma_log, :log, loc, lkind, shape, shape_predictor)
    elseif head === Beta
        mu_kind, mu_value, concentration = _rk_mixture_beta_args(cargs, k,
            candidates, predictor_link, parameters, assignments, consts,
            aliases, response)
        return _RKMixtureComponent(:beta_logit, :logit, mu_value,
            mu_kind, concentration, nothing)
    end
    error("$prefix: response `$response` `MixtureModel` component $k " *
          "family `$(_rk_mixture_head_name(head))` is not admitted; " *
          "mixture v1 admits Normal, Bernoulli/BernoulliLogit, Poisson, " *
          "Binomial, NegativeBinomial2, Gamma, Beta, LogNormal, Exponential, " *
          "Weibull, Cauchy, and TDist components")
end

# Gamma mean-shape form per mixture component: `Gamma(alpha, mu/alpha)`
# with the SAME alpha in both positions (mirrors the single-family
# double-alpha rule); the mean is a `log(mu)` predictor, a sampled
# parameter, or a positive literal.
function _rk_mixture_gamma_args(cargs, k::Int, candidates::Vector{Symbol},
        predictor_link::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol)
    prefix = "RK backend"
    length(cargs) == 2 || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Gamma` needs `(shape, scale)`; write `Gamma(alpha, " *
        "mu/alpha)` with a `log(mu)` predictor, a sampled parameter, " *
        "or a positive literal mean")
    shape, shape_predictor = _rk_scale_argument(cargs[1], parameters,
        assignments, consts, aliases, response, "component $k shape",
        candidates)
    scale = cargs[2]
    scale isa ExprColumn && getf(scale) === (/) || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Gamma` scale must be `mu/alpha` with the same shape in both " *
        "positions")
    isempty(getkwargs(scale)) || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Gamma` scale takes no keywords")
    sargs = getargs(scale)
    length(sargs) == 2 || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Gamma` scale must be `mu/alpha` with the same shape in both " *
        "positions")
    lkind, loc = _rk_mixture_location_arg(sargs[1], candidates,
        parameters, assignments, consts, aliases, response,
        "component $k mean")
    if lkind === :predictor
        plink = predictor_link[loc]
        plink === :log || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "pairs `Gamma` with a $plink-link predictor `$loc`; write a " *
            "`log(mu)` predictor, a sampled parameter, or a positive " *
            "literal mean")
    elseif lkind === :literal
        _rk_positive_literal(loc, response, "component $k mean")
    end
    _rk_gamma_same_alpha(cargs[1], sargs[2]) || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Gamma` shape and scale divisor must be identical " *
        "(`Gamma(alpha, mu/alpha)`); distinct shapes are out of " *
        "mixture v1")
    shape, shape_predictor, lkind, loc
end

# Beta mean-concentration form per mixture component:
# `Beta(mu*kappa, (1-mu)*kappa)` with the SAME mu and the SAME kappa in
# both positions (mirrors the single-family structural-match rule); mu
# is a `logit(mu)` predictor, a sampled parameter, or a [0, 1] literal.
# The concentration stays scalar-only in mixture v1 (predictor-fed
# mixture concentration is out of scope; single-family `Beta` admits a
# `log(kappa)` predictor). Returns `(mu_kind, mu_value, concentration)`.
function _rk_mixture_beta_args(cargs, k::Int, candidates::Vector{Symbol},
        predictor_link::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assignments::Set{Symbol}, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, response::Symbol)
    prefix = "RK backend"
    form = "`Beta(mu*kappa, (1-mu)*kappa)` with a `logit(mu)` " *
        "predictor, a sampled parameter, or a [0, 1] literal mean"
    length(cargs) == 2 || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Beta` needs `(a, b)`; write $form")
    found = _rk_mixture_beta_split(cargs, k, candidates, parameters,
        assignments, consts, aliases, response, form)
    found === nothing && error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Beta` arguments must be `mu*kappa` / `(1-mu)*kappa` with " *
        "the same mu and identical kappa; write $form")
    mu_kind, mu_value, kappa_raw = found
    concentration, concentration_predictor = _rk_scale_argument(
        kappa_raw, parameters, assignments, consts, aliases, response,
        "component $k concentration", Symbol[])
    concentration_predictor === nothing || error(
        "$prefix: response `$response` `MixtureModel` component $k " *
        "`Beta` concentration cannot be a linear predictor " *
        "(predictor-fed concentration is not admitted)")
    if mu_kind === :predictor
        plink = predictor_link[mu_value]
        plink === :logit || error(
            "$prefix: response `$response` `MixtureModel` component $k " *
            "pairs `Beta` with a $plink-link predictor `$mu_value`; " *
            "write $form (mixture v1 admits a logit mu link only)")
    elseif mu_kind === :literal
        _rk_mixture_unit_literal(mu_value, response, "component $k mean")
    end
    mu_kind, mu_value, concentration
end

# One consistent `(mu, kappa)` split of the two Beta positions (either
# multiplication order admits): each first-position factor is tried as
# mu, the second position must carry its `(1-mu)` complement with an
# identical kappa. Returns `(kind, value, kappa_raw)` or `nothing`.
function _rk_mixture_beta_split(cargs, k::Int, candidates::Vector{Symbol},
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol, form::String)
    factors = _rk_mixture_beta_factors(cargs[1])
    factors === nothing && return nothing
    f1, f2 = factors
    for (mu_raw, kappa_raw) in ((f1, f2), (f2, f1))
        key = _rk_mixture_mu_key(mu_raw, candidates, parameters,
            assignments, consts, aliases, response)
        key === nothing && continue
        other = _rk_mixture_beta_factors(cargs[2])
        other === nothing && continue
        g1, g2 = other
        kappa2 = if _rk_mixture_beta_complement(g1, key)
            g2
        elseif _rk_mixture_beta_complement(g2, key)
            g1
        else
            continue
        end
        _rk_gamma_same_alpha(kappa_raw, kappa2) || continue
        return (key[1], key[2], kappa_raw)
    end
    nothing
end

# A bare two-factor product, or `nothing` (the caller reports the form).
function _rk_mixture_beta_factors(position)
    _rk_beta_product(position) || return nothing
    isempty(getkwargs(position)) || return nothing
    pargs = getargs(position)
    length(pargs) == 2 || return nothing
    (pargs[1], pargs[2])
end

# A Beta mu candidate: a referenced predictor, a sampled parameter, or
# a numeric literal — `(kind, value)` or `nothing` (data columns and
# assignments never match; unknown names throw with attribution, as in
# the location slot).
function _rk_mixture_mu_key(f, candidates::Vector{Symbol},
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol)
    f isa NamedColumn && name(f) in candidates && return (:predictor, name(f))
    f isa Bool && return nothing
    f isa Number && return (:literal, Float64(f))
    f isa NamedColumn || return nothing
    parent(f) isa DataColumn && return nothing
    kind, value = _rk_resolve_use_ref(name(f), consts, aliases,
        parameters, assignments, "response `$response` mixture mean")
    kind === :param && return (:param, value)
    kind === :number && return (:literal, value)
    nothing
end

_rk_mixture_beta_complement(g, key) = begin
    g isa ExprColumn && getf(g) === (-) || return false
    cargs = getargs(g)
    length(cargs) == 2 || return false
    cargs[1] isa Number && cargs[1] == 1 || return false
    _rk_mixture_mu_equals(cargs[2], key)
end

function _rk_mixture_mu_equals(f, key)
    kind, value = key
    kind === :predictor && return _rk_is_predictor_ref(f, value)
    kind === :param && return f isa NamedColumn && name(f) === value
    kind === :literal && return f isa Number && !(f isa Bool) &&
        Float64(f) == value
    false
end

# Binomial-mixture trials: each component resolves independently (an
# integer data column or a non-negative integer literal), then all
# components must share one structurally identical expression (SB's
# rule: value-equal but structurally different counts could diverge on
# `reprocess` — share one column). Returns the shared trials.
function _rk_mixture_shared_trials(components, family::Symbol,
        parameters::Set{Symbol}, assignments::Set{Symbol},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        response::Symbol)
    family === :binomial_logit || return nothing
    prefix = "RK backend"
    raws = map(comp -> getargs(comp)[1], components)
    resolved = map(raws) do raw
        _rk_trials_argument(raw, response, parameters, assignments,
            consts, aliases)
    end
    for raw in Iterators.drop(raws, 1)
        _rk_mixture_same_trials(first(raws), raw) || error(
            "$prefix: response `$response` `MixtureModel` `Binomial` " *
            "components must share one identical trial-count expression; " *
            "value-equal but structurally different counts could " *
            "diverge on `reprocess` — share one column")
    end
    first(resolved)
end

function _rk_mixture_same_trials(a, b)
    a isa Number && b isa Number && return isequal(a, b)
    a isa NamedColumn && b isa NamedColumn &&
        parent(a) isa DataColumn && parent(b) isa DataColumn &&
        return name(a) == name(b)
    false
end

# Mixture weights: a numeric vector/tuple summing to 1 (frozen), a
# Dirichlet-backed simplex parameter of matching width, or two
# complementary weights `[1 - w, w]` from one sampled scalar. Computed
# probabilities and data vectors use `_RKValuePlan`, which preserves their
# ordinary expression dependencies and distinguishes shared vectors from rows.
function _rk_mixture_weights(arg, K::Int, response::Symbol,
        vectors::Dict{Symbol,_RKVectorParameter}, parameters::Set{Symbol})
    prefix = "RK backend"
    if arg isa Union{AbstractVector,Tuple} &&
            !all(w -> w isa Real && !(w isa Bool), arg)
        complement = K == 2 && length(arg) == 2 ?
            _rk_mixture_complement(arg[1], arg[2], parameters) : nothing
        isnothing(complement) || return complement
        error("$prefix: response `$response` `MixtureModel` expression " *
              "weights must be two complementary weights of one sampled " *
              "scalar, `[1 - w, w]` or `[w, 1 - w]`; computed weights " *
              "must use the ordinary value plan")
    end
    if arg isa Union{AbstractVector,Tuple} &&
            all(w -> w isa Real && !(w isa Bool), arg)
        length(arg) == K || error(
            "$prefix: response `$response` `MixtureModel` has $K " *
            "components but $(length(arg)) weights")
        weights = Float64.(collect(arg))
        all(isfinite, weights) || error(
            "$prefix: response `$response` `MixtureModel` weights must " *
            "be finite")
        all(>=(0), weights) || error(
            "$prefix: response `$response` `MixtureModel` weights must " *
            "be nonnegative")
        total = sum(weights)
        isapprox(total, 1.0; atol=1e-8) || error(
            "$prefix: response `$response` `MixtureModel` weights must " *
            "sum to 1 (got $total)")
        return weights
    end
    arg isa NamedColumn && parent(arg) isa DataColumn && error(
        "$prefix: response `$response` `MixtureModel` data-column " *
        "weights need the ordinary value plan")
    if arg isa NamedColumn
        wname = name(arg)
        haskey(vectors, wname) && vectors[wname].family ===
                :simplex_dirichlet || error(
            "$prefix: response `$response` `MixtureModel` weights " *
            "`$wname` must be a numeric vector or a `~ Dirichlet(...)` " *
            "simplex parameter")
        size = vectors[wname].size
        size == K || error(
            "$prefix: response `$response` has $K mixture components " *
            "but simplex `$wname` has $size categories; sizes must agree")
        return wname
    end
    error("$prefix: response `$response` `MixtureModel` weights must be " *
          "a numeric vector of length $K or a Dirichlet-backed simplex " *
          "parameter, got $(typeof(arg))")
end

_rk_mixture_scalar_parameter(node, parameters::Set{Symbol}) =
    node isa NamedColumn && name(node) in parameters ? name(node) : nothing

function _rk_mixture_is_complement(node, parameter::Symbol)
    node isa ExprColumn && getf(node) === (-) || return false
    args = getargs(node)
    length(args) == 2 && args[1] isa Real && !(args[1] isa Bool) &&
        isone(args[1]) && args[2] isa NamedColumn && name(args[2]) === parameter
end

function _rk_mixture_complement(first, second, parameters::Set{Symbol})
    w = _rk_mixture_scalar_parameter(second, parameters)
    !isnothing(w) && _rk_mixture_is_complement(first, w) &&
        return _RKMixtureComplement(w, true)
    w = _rk_mixture_scalar_parameter(first, parameters)
    !isnothing(w) && _rk_mixture_is_complement(second, w) &&
        return _RKMixtureComplement(w, false)
    nothing
end

# The struct predictor anchor for a mixture response: the anchor is
# never resolved as a predictor (component slots ride dedicated
# fields), but the struct field is non-nullable, so predictor-less
# mixtures still anchor it. Order (mirrored thin-side, verbatim):
# first location predictor, else first scale predictor, else the
# Dirichlet weights name (or the complementary weights' scalar), else the
# first location/scale param (a scale
# assignment anchors only when nothing else names a free value). A
# fully-fixed mixture (zero free names) has no RK plan.
function _rk_mixture_anchor(classified::Vector{_RKMixtureComponent},
        weights::Union{Vector{Float64},Symbol,_RKMixtureComplement},
        response::Symbol)
    prefix = "RK backend"
    for comp in classified
        comp.location_kind === :predictor && return comp.location::Symbol
    end
    for comp in classified
        comp.scale_predictor !== nothing && return comp.scale_predictor
    end
    weights isa Symbol && return weights
    weights isa _RKMixtureComplement && return weights.parameter
    for comp in classified
        comp.location_kind === :param && return comp.location::Symbol
    end
    for comp in classified
        comp.scale isa Symbol && return comp.scale
    end
    error("$prefix: response `$response` `MixtureModel` is fully fixed " *
          "(every component argument and the weights are literals); a " *
          "mixture with no free parameters has no RK plan")
end

function _rk_evidence_bound(bound, data::AbstractDict, response::Symbol,
        side::String, columns::Dict{Symbol,AbstractVector},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol})
    prefix = "RK backend"
    isnothing(bound) && return nothing
    # A formula holds `Inf` as a name and `-Inf` as a call on it.
    for endpoint in (-Inf, Inf)
        _brm_open_endpoint(bound, endpoint) &&
            return _rk_evidence_literal(endpoint, response, side)
    end
    bound isa Number && return _rk_evidence_literal(
        Float64(bound), response, side)
    bound isa NamedColumn || error(
        "RK backend: response `$response` $side bound must be a numeric " *
        "literal or a raw data column")
    parent(bound) isa DataColumn || return _rk_evidence_name_bound(
        name(bound), response, side, consts, aliases, parameters, assign_names)
    key = name(bound)
    raw = get(data, key, nothing)
    raw isa AbstractVector{<:Real} || error(
        "$prefix: response `$response` $side bound column `$key` must be a " *
        "real vector")
    columns[key] = raw
    key
end

function _rk_evidence_literal(value::Float64, response::Symbol, side::String)
    prefix = "RK backend"
    isnan(value) && error(
        "$prefix: response `$response` $side bound is NaN")
    isfinite(value) && return value
    # An infinite bound on its own side is an omitted side (the thin layer
    # accepts finite literals only). The other infinity is no open side.
    value == (side == "lower" ? -Inf : Inf) && return nothing
    error("$prefix: response `$response` $side bound is `$value`, which leaves " *
          "no values; write `nothing` for an open side")
end

function _rk_evidence_name_bound(name::Symbol, response::Symbol, side::String,
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol})
    prefix = "RK backend"
    # `NaN` arrives as a name (a Julia global, not a literal); resolve it before
    # the use-ref walk so it fails with its own error.
    name === :NaN && return _rk_evidence_literal(NaN, response, side)
    kind, value = _rk_resolve_use_ref(name, consts, aliases, parameters,
        assign_names, "response `$response` $side bound")
    kind === :number && return _rk_evidence_literal(value, response, side)
    error("$prefix: response `$response` $side bound must be a numeric " *
          "literal or a raw data column (parameter/assignment bounds are " *
          "out of slice 1)")
end

# A mixture's bounded evidence is the evidence of its component family: the
# wrapper sees one same-family mixture (`censored(MixtureModel(...), lo, hi)`).
_rk_evidence_family(family::Symbol, components) =
    family === :mixture ? only(unique!(map(c -> c.family, components))) : family

function _rk_plan_evidence(modifier, family::Symbol, data::AbstractDict,
        response::Symbol, columns::Dict{Symbol,AbstractVector},
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol})
    prefix = "RK backend"
    isnothing(modifier) && return _RKResponseEvidence(:none, nothing, nothing)
    family in (:gaussian, :poisson_log, :student_t) || error(
        "$prefix: response `$response` evidence ($(modifier.kind)) is out " *
        "of slice 1 (evidence is admitted on Gaussian, Poisson and Student-t " *
        "responses only)")
    lower = _rk_evidence_bound(modifier.lower, data, response, "lower",
        columns, consts, aliases, parameters, assign_names)
    upper = _rk_evidence_bound(modifier.upper, data, response, "upper",
        columns, consts, aliases, parameters, assign_names)
    if modifier.kind === :interval_censored
        lower === nothing || error(
            "$prefix: response `$response` interval evidence takes no " *
            "lower bound (the response itself is the lower endpoint)")
        upper === nothing && error(
            "$prefix: response `$response` interval evidence requires an " *
            "upper bound")
    end
    _RKResponseEvidence(modifier.kind, lower, upper)
end

function _rk_bound_values(bound, columns::Dict{Symbol,AbstractVector},
        n_obs::Int)
    isnothing(bound) && return nothing
    bound isa Float64 && return fill(bound, n_obs)
    columns[bound]
end

# An interval response is each row's lower endpoint: finite, or `-Inf` on a row
# open below (the event `(-Inf, upper]`), and below its upper end. An absent
# replay response has no endpoints to compare.
_rk_gate_interval_endpoints(response::Symbol, ::_BRMAbsentResponse, upper) = nothing
function _rk_gate_interval_endpoints(response::Symbol, values, upper)
    prefix = "RK backend"
    all(y -> isfinite(y) || y == -Inf, values) || error(
        "$prefix: response `$response` interval evidence " *
        "requires finite response values, or `-Inf` on a row open below")
    all(values .< upper) || error(
        "$prefix: response `$response` interval evidence " *
        "requires response < upper every row")
    nothing
end

function _rk_gate_evidence_values!(specs::AbstractVector,
        columns::Dict{Symbol,AbstractVector}, n_obs::Int)
    prefix = "RK backend"
    for spec in specs
        evidence = spec.evidence
        # Coarsened endpoints are coded in the graph and checked when planned.
        evidence.kind in (:none, :coarsened) && continue
        lower = _rk_bound_values(evidence.lower, columns, n_obs)
        upper = _rk_bound_values(evidence.upper, columns, n_obs)
        if evidence.kind === :interval_censored
            _rk_gate_interval_endpoints(spec.response, columns[spec.response], upper)
        else
            (isnothing(lower) || isnothing(upper)) && continue
            all(lower .< upper) || error(
                "$prefix: response `$(spec.response)` evidence requires " *
                "strict lower < upper every row")
        end
        # Mirrors the thin layer: the poisson.cdf(::Int) endpoint needs
        # integer-valued bounds (literals and columns alike).
        if _rk_evidence_family(spec.family, spec.mixture_components) === :poisson_log
            for (side, bound) in (("lower", lower), ("upper", upper))
                bound === nothing && continue
                all(v -> v == round(v), bound) || error(
                    "$prefix: response `$(spec.response)` Poisson evidence " *
                    "$side bound must be integer-valued")
            end
        end
    end
    nothing
end

# Factor columns cross as plain value vectors; a `CategoricalVector`
# crosses string-normalized (the thin layer's `levels(g)` is observed-only
# sort order, so declared-but-unobserved levels cannot cross). The
# normalization is load-bearing, not deletable preprocessing: the
# thin-layer `_declared_codes` encoder compares bound rows against
# stringified levels, and a non-string-leveled categorical compares
# all-false there (`categorical([1,2]) .== "1"` is `Bool[0,0]` —
# verified empirically 2026-09-20, todo 14pgdwz), which would silently
# zero dummy indicators and group codes alike. The substantive
# level/code computation already happens in-graph thin-side (bind
# derivation + the `_ppl_gidx` encoder); only this row/level type
# agreement stays Julia-side. (A `string()` surface word would move
# even this; no such word exists — a possible peer follow-up, not
# requested.)
function _rk_factor_crossed(raw::AbstractVector)
    raw isa CA.CategoricalVector ? string.(collect(raw)) : raw
end

# The thin-layer `levels(g)` position of `ref_value`, or a fail-closed
# error naming the observed levels.
function _rk_factor_ref_position(source::Symbol, crossed::AbstractVector,
        ref_value::Union{Integer,AbstractString}, target::Symbol)
    prefix = "RK backend"
    levels = _rk_grouping_levels(crossed)
    pos = findfirst(==(ref_value), levels)
    isnothing(pos) && error(
        "$prefix: predictor `$target` factor `$source` ref `$ref_value` " *
        "is not an observed level (levels: $(join(levels, ", ")))")
    pos, length(levels)
end

# ---- provisional derived lowering (interactions, zscale-family, data exprs) ----
#
# A derived column is a thin-layer dotted definition computed in-graph from
# raw columns (`int_x_z = x .* z`); only raw columns cross the boundary.
# Every derived definition is verified against the shared lowering's
# materialized values before the plan accepts it, so a mirror bug fails
# loudly here instead of silently wrong densities.

const _RK_DERIVED_BINOP_FN = Dict{Symbol,Function}(
    v => k for (k, v) in _RK_DERIVED_BINOPS)
const _RK_DERIVED_MATH_FN = Dict{Symbol,Function}(
    v => k for (k, v) in _RK_DERIVED_MATH)
const _RK_DERIVED_CMP_FN = Dict{Symbol,Function}(
    v => k for (k, v) in _RK_DERIVED_CMP)
const _RK_DERIVED_RED_FN = Dict{Symbol,Function}(
    v => k for (k, v) in _RK_DERIVED_REDNAME)

function _rk_derived_hint(value)
    value isa Symbol && return string(value)
    value isa Number && return replace(string(value), "." => "_", "-" => "m")
    value isa Expr || return "expr"
    head = value.head
    if head === :call && !isempty(value.args) && value.args[1] isa Symbol
        fn = string(value.args[1])
        fn = startswith(fn, ".") ? fn[2:end] : fn
        args = value.args[2:end]
        isempty(args) && return fn
        return fn * "_" * join(_rk_derived_hint.(args), "_")
    elseif head === :.
        length(value.args) == 2 && value.args[1] isa Symbol || return "dotted"
        tup = value.args[2]
        tup isa Expr && tup.head === :tuple || return string(value.args[1])
        return string(value.args[1]) * "_" *
            join(_rk_derived_hint.(tup.args), "_")
    end
    return "expr"
end

function _rk_mint_derived!(derived::Vector{_RKDerivedSpec},
        taken::Set{Symbol}, columns::Dict{Symbol,AbstractVector}, hint::String)
    base = "rkd_" * join(filter(!isempty, split(
        replace(lowercase(hint), r"[^a-z0-9]+" => "_"), "_")), "_")
    base == "rkd_" && (base = "rkd_expr")
    length(base) > 40 && (base = base[1:40])
    name = Symbol(base)
    counter = 1
    while name in taken || haskey(columns, name) ||
            any(d -> d.name === name, derived)
        counter += 1
        name = Symbol(base * "_" * string(counter))
    end
    push!(taken, name)
    name
end

# Push a derived definition, deduping by (name, expression). Same name with
# a different expression is an internal error: shared labels are a function
# of term structure, so a collision means the mirror drifted.
function _rk_push_derived!(derived::Vector{_RKDerivedSpec}, name::Symbol,
        expression::Expr, label::Symbol, target::Symbol)
    prefix = "RK backend"
    for existing in derived
        existing.name === name || continue
        existing.expression == expression && return name
        error("$prefix: internal: derived column `$name` in `$target` has " *
              "conflicting definitions")
    end
    push!(derived, _RKDerivedSpec(name, expression, label))
    name
end

# The staging name of an intermediate value of a term. Equal definitions share
# one name, so a term written in two predictors lowers to one definition.
# `label` is the coefficient label of an `&` operand, which is kept apart.
function _rk_staged_name!(derived::Vector{_RKDerivedSpec}, taken::Set{Symbol},
        columns::Dict{Symbol,AbstractVector}, expression::Expr, hint::String,
        label=nothing)
    for spec in derived
        startswith(String(spec.name), "rkd_") && spec.expression == expression &&
            spec.label === something(label, spec.name) && return spec.name
    end
    _rk_mint_derived!(derived, taken, columns, hint)
end

function _rk_stage_derived!(derived::Vector{_RKDerivedSpec}, taken::Set{Symbol},
        columns::Dict{Symbol,AbstractVector}, data::AbstractDict,
        expression::Expr, target::Symbol, hint::String=_rk_derived_hint(expression))
    staged = _rk_staged_name!(derived, taken, columns, expression, hint)
    _rk_push_derived!(derived, staged, expression, staged, target)
    _rk_cross_derived_refs!(expression, data, columns)
    staged
end

# Cross every raw data column a dotted definition touches (bind needs them). A
# numeric scalar is no column: it binds as an input (`_RKStructuralPlan.inputs`).
function _rk_cross_derived_refs!(expression, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector})
    if expression isa Symbol
        if haskey(data, expression) && !haskey(columns, expression)
            raw = data[expression]
            _rk_scalar_value(raw) && return nothing
            columns[expression] =
                raw isa CA.CategoricalVector ? collect(raw) : raw
        end
        return nothing
    end
    expression isa Expr || return nothing
    for arg in expression.args
        _rk_cross_derived_refs!(arg, data, columns)
    end
    nothing
end

# The value a data preparation's only argument twins, when that argument is a
# fit-role input or twin (`_rk_fit_twin!`).
function _rk_fit_twin_source(arguments, derived)
    length(arguments) == 1 && only(arguments) isa Symbol || return nothing
    for spec in derived
        spec.name === only(arguments) && return _rk_fit_twinned(spec.label)
    end
    nothing
end

# Evaluate a dotted definition BRM-side for verification against shared
# values. Resolves staged names through the derived registry.
function _rk_eval_dotted(value, data::AbstractDict,
        derived::Vector{_RKDerivedSpec}, memo::Dict{Symbol,Any})
    value isa Number && return value
    if value isa Symbol
        haskey(data, value) && return data[value]
        haskey(memo, value) && return memo[value]
        for spec in derived
            spec.name === value || continue
            # A fit-role input is bound data: its values are recorded.
            spec.expression.head === :_rk_fit_input &&
                return only(spec.expression.args)
            result = _rk_eval_dotted(
                spec.expression, data, derived, memo)
            memo[value] = result
            return result
        end
        error("RK backend: internal: derived verification references " *
              "unknown name `$value`")
    end
    value isa Expr || error("RK backend: internal: cannot evaluate " *
                            "derived value `$(repr(value))`")
    if value.head === :_rk_data_preparation
        recipe = first(value.args)
        evaluate() = _rk_eval_data_preparation(Val(recipe),
            map(a -> _rk_eval_dotted(a, data, derived, memo), value.args[2:end])...)
        # A fitted value (an anchor of a fit-role input) is a fit of the
        # training data: a data-free replay reads it from the exported fits.
        source = _rk_fit_twin_source(value.args[2:end], derived)
        return source === nothing ? evaluate() :
            _brm_fitted_value(evaluate, recipe, source)
    end
    # A data-only assignment (`_rk_lower_data_assignment`).
    value.head === :_rk_data_assignment && return _rk_eval_dotted(
        only(value.args), data, derived, memo)
    value.head === :vect && return Base.vect(map(
        a -> _rk_eval_dotted(a, data, derived, memo), value.args)...)
    if value.head === :ref
        values, index... = map(a -> a === :(:) ? Colon() :
            _rk_eval_dotted(a, data, derived, memo), value.args)
        length(index) == 1 && only(index) isa AbstractVector && values isa AbstractVector ||
            return values[index...]
        return _brm_gather(values, only(index); prefix="RK backend")
    end
    if value.head === :call && !isempty(value.args)
        fn = value.args[1]
        if fn isa _RKDataCall
            args = map(a -> _rk_eval_dotted(a, data, derived, memo),
                value.args[2:end])
            positional = Tuple(args[1:fn.npos])
            keywords = NamedTuple{fn.keywords}(Tuple(args[fn.npos+1:end]))
            # Without an input to broadcast over it is a call on whole values.
            any(fn.vector_inputs) || return fn.callable(positional...; keywords...)
            return _brm_broadcast_data_call(fn.callable, positional, keywords)
        end
        fn isa Symbol || error("RK backend: internal: cannot evaluate " *
                               "derived call `$(repr(value))`")
        args = map(a -> _rk_eval_dotted(a, data, derived, memo),
            value.args[2:end])
        haskey(_RK_DERIVED_BINOP_FN, fn) &&
            return broadcast(_RK_DERIVED_BINOP_FN[fn], args...)
        haskey(_RK_DERIVED_CMP_FN, fn) &&
            return broadcast(_RK_DERIVED_CMP_FN[fn], args...)
        haskey(_RK_DERIVED_RED_FN, fn) && length(args) == 1 &&
            return _RK_DERIVED_RED_FN[fn](args[1])
        fn === :- && length(args) == 1 && return -args[1]
        error("RK backend: internal: cannot evaluate derived call `$fn`")
    end
    if value.head === :. && length(value.args) == 2 &&
            value.args[1] isa Symbol
        fname = value.args[1]
        tup = value.args[2]
        haskey(_RK_DERIVED_MATH_FN, fname) && tup isa Expr &&
            tup.head === :tuple || error(
                "RK backend: internal: cannot evaluate derived call `$fname.`")
        args = map(a -> _rk_eval_dotted(a, data, derived, memo), tup.args)
        return broadcast(_RK_DERIVED_MATH_FN[fname], args...)
    end
    error("RK backend: internal: cannot evaluate derived " *
          "expression `$(repr(value))`")
end

function _rk_verify_derived_values!(expression, expected::AbstractVector,
        name::Symbol, target::Symbol, data::AbstractDict,
        derived::Vector{_RKDerivedSpec}; origin="shared lowering")
    prefix = "RK backend"
    got = _rk_eval_dotted(expression, data, derived, Dict{Symbol,Any}())
    got isa AbstractVector && length(got) == length(expected) &&
        all(isapprox.(Float64.(got), Float64.(expected);
            rtol=1e-9, atol=1e-12)) && return nothing
    error("$prefix: internal: derived column `$name` in `$target` " *
          "disagrees with $origin values")
end

# Lower a BRM scalar data-expression node to thin-layer dotted AST. Returns
# (value, is_vector): a column is vector-valued, a literal, a reduction and a
# numeric scalar data field are scalar, and a form is vector-valued when an
# input is. A scalar field stays a name, a runtime input of the program (user
# principle `0ikeidi`). Nested non-name reduction arguments are staged as their
# own derived definitions automatically.
function _rk_lower_data_expr(node, target::Symbol, origin::String,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol})
    prefix = "RK backend"
    node isa Number && return node, false
    if node isa NamedColumn
        source = name(node)
        parent(node) isa DataColumn && haskey(data, source) || error(
            "$prefix: predictor `$target` $origin references `$source`, " *
            "which is not a raw data column; slice 1 data expressions " *
            "take raw data columns only")
        raw = data[source]
        _rk_scalar_value(raw) && return source, false
        raw isa AbstractVector && eltype(raw) <: Real &&
            !(eltype(raw) <: Bool) &&
            !(raw isa CA.CategoricalVector) || error(
            "$prefix: predictor `$target` $origin column `$source` must " *
            "be a plain numeric vector or a numeric scalar for arithmetic; " *
            "categorical columns enter data expressions through `factor()` " *
            "comparisons in `&` interactions")
        return source, true
    end
    node isa ExprColumn || error(
        "$prefix: predictor `$target` $origin is not supported in slice 1")
    f = getf(node)
    kwargs = getkwargs(node)
    args = getargs(node)
    # A call on whole arrays that reads data alone is lowered already.
    f isa _RKDataValue && return f.expression, !_rk_is_scalar_data_call(node)
    f === getindex && length(args) == 2 && isempty(kwargs) && return _rk_lower_indexed(
        args..., target, origin, data, columns, derived, taken), true
    if _brm_is_term_head(f) || f === (&) || f === (|) || f === factor ||
            f === offset || f === (~) || f === zscale || f === center ||
            f === standardize
        head = f isa Function ? nameof(f) : string(f)
        error("$prefix: predictor `$target` $origin nests `$head`, which " *
              "is not admittable inside a data expression in slice 1")
    end
    if isempty(kwargs) && f isa Function && f in _RK_ASSIGNMENT_REDUCTIONS
        length(args) == 1 || error(
            "$prefix: predictor `$target` $origin reduction " *
            "`$(nameof(f))` takes exactly one argument")
        lowered, _ = _rk_lower_data_expr(only(args), target, origin,
            data, columns, derived, taken)
        lowered isa Symbol &&
            return Expr(:call, _RK_DERIVED_REDNAME[f], lowered), false
        staged = _rk_stage_derived!(
            derived, taken, columns, data, lowered, target)
        return Expr(:call, _RK_DERIVED_REDNAME[f], staged), false
    end
    if isempty(kwargs) && f isa Function && haskey(_RK_DERIVED_MATH, f)
        lowered = map(arg -> _rk_lower_data_expr(arg, target, origin,
            data, columns, derived, taken), args)
        return _rk_ast_dotted(_RK_DERIVED_MATH[f], map(first, lowered)...),
            any(last, lowered)
    end
    if isempty(kwargs) && f isa Function && haskey(_RK_DERIVED_BINOPS, f)
        if length(args) == 1
            f === (-) || error(
                "$prefix: predictor `$target` $origin unary " *
                "`$(nameof(f))` is out of slice 1 (write `-1 * x`)")
            lowered, isvec = _rk_lower_data_expr(only(args), target,
                origin, data, columns, derived, taken)
            return Expr(:call, :.*, -1, lowered), isvec
        end
        # Julia parses `a * b * c` and `a + b + c` as one call.
        length(args) == 2 || f === (*) || f === (+) || error(
            "$prefix: predictor `$target` $origin `$(nameof(f))` takes " *
            "exactly two arguments")
        lowered = map(arg -> _rk_lower_data_expr(arg, target, origin,
            data, columns, derived, taken), args)
        return foldl((left, right) -> Expr(:call, _RK_DERIVED_BINOPS[f], left, right),
            map(first, lowered)), any(last, lowered)
    end
    if isempty(kwargs) && f isa Function && haskey(_RK_DERIVED_CMP, f)
        length(args) == 2 || error(
            "$prefix: predictor `$target` $origin `$(nameof(f))` takes " *
            "exactly two arguments")
        left, lvec = _rk_lower_data_expr(args[1], target, origin,
            data, columns, derived, taken)
        right, rvec = _rk_lower_data_expr(args[2], target, origin,
            data, columns, derived, taken)
        return Expr(:call, _RK_DERIVED_CMP[f], left, right), lvec || rvec
    end
    inputs = (args..., values(kwargs)...)
    lowered = map(value -> _rk_lower_data_expr(value, target, origin,
        data, columns, derived, taken), inputs)
    vector_inputs = Tuple(last(value) for value in lowered)
    call = _RKDataCall(f, length(args), keys(kwargs), vector_inputs)
    Expr(:call, call, (first(value) for value in lowered)...), any(vector_inputs)
end

# `x[i]` / `f(x)[i]`: `x` stays on its own axis (a fitted transform `f` is
# staged there with its fit-role anchors, `_rk_staged_transform`) and the graph
# reads it at each row's integer position `i` (`_brm_data_call`).
function _rk_lower_indexed(source, index, target::Symbol, origin::String,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol})
    prefix = "RK backend"
    f = source isa ExprColumn ? getf(source) : nothing
    value = if isnothing(_brm_transform_kind(f))
        first(_rk_lower_data_expr(source, target, origin,
            data, columns, derived, taken))
    else
        inner = _brm_transform_input(source; prefix)
        isnothing(inner) && error(
            "$prefix: predictor `$target` $origin `$(nameof(f))()` needs " *
            "exactly one argument")
        _rk_staged_transform(f, inner, target, origin,
            data, columns, derived, taken)
    end
    position, isvec = _rk_lower_data_expr(index, target, origin,
        data, columns, derived, taken)
    isvec || error(
        "$prefix: predictor `$target` $origin indexes by a scalar; `x[i]` " *
        "reads `x` at a vector of row positions")
    Expr(:ref, value, position)
end

# The raw columns indexed reads (`_rk_lower_indexed`) read on their own axis:
# every column an indexed source depends on through staged definitions. A
# fit-role input is exempt by its own rule.
function _rk_indexed_axis_inputs(derived::AbstractVector, columns::AbstractDict)
    inputs = Set{Symbol}()
    function source!(value)
        value isa Expr && return foreach(source!, value.args)
        value isa Symbol || return
        haskey(columns, value) && return push!(inputs, value)
        for spec in derived
            spec.name === value && spec.expression.head !== :_rk_fit_input &&
                source!(spec.expression)
        end
    end
    function visit(value)
        value isa Expr || return
        value.head === :ref && source!(first(value.args))
        foreach(visit, value.args)
    end
    foreach(spec -> visit(spec.expression), derived)
    inputs
end

# Comparison atoms for one categorical operand: `(group .== value)` per
# level from `first_level` on, with its 0/1 values and `<source>_lvl_<k>` label
# (`k` the level's position). An unobserved declared level compares against its
# own level value (an all-zero column, not a crash).
function _rk_interaction_dummies(source::Symbol, values::AbstractVector,
        levels::AbstractVector; first_level::Int, checked)
    codes = _rk_check_compared_levels!(checked, source, levels, values, "BRM replay")
    map(first_level:length(levels)) do i
        lvl = levels[i]
        atom = Expr(:call, :.==, source, lvl)
        atom, Float64.(codes .== i), Symbol(source, :_lvl_, i), true
    end
end

# Lower one `&` operand to a list of (atom, values, label, categorical):
# bare continuous columns lower to their name, categorical operands to
# per-level comparisons, nested forms to staged derived names (defs emitted
# as a side effect). No terms or priors: operands feed the cross product.
function _rk_interaction_side_atoms(side, target::Symbol, origin::String,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol}; coding,
        context)
    prefix = "RK backend"
    # A completed covariate, or a term computed from one. A sampled coefficient
    # is no operand of a formula interaction.
    if _sb_term_refs_mi(side) && !_sb_term_refs_param(side)
        column = _rk_model_population_column(side, context)
        if column !== nothing
            atom = _rk_model_column_value!(column, target, data, columns, derived, taken;
                staged=true)
            return Any[(atom, column.values, column.label, false)], (Any[(:expr, atom)], 0)
        end
    end
    if side isa NamedColumn
        source = name(side)
        parent(side) isa DataColumn && haskey(data, source) || error(
            "$prefix: predictor `$target` $origin operand `$source` is " *
            "not a raw data column")
        raw = data[source]
        raw isa AbstractVector || error(
            "$prefix: predictor `$target` $origin operand `$source` is " *
            "not a vector")
        if _brm_is_categorical_data(raw)
            _brm_is_string_categorical_data(raw) && error(
                "$prefix: predictor `$target` $origin over string " *
                "grouping column `$source` is out of slice 1 (mixed " *
                "interactions need in-graph level codes)")
            # A factor term on the same column binds it as strings
            # (`_rk_factor_crossed`), which equal no integer level.
            raw isa CA.CategoricalVector && error(
                "$prefix: predictor `$target` $origin does not take the " *
                "`CategoricalVector` `$source`; pass its integer codes as a " *
                "plain vector")
            levels = collect(_brm_predictor_levels(source, raw))
            atoms = _rk_interaction_dummies(source, raw, levels;
                first_level=_brm_codes_every_level(coding, side) ? 1 : 2,
                checked=_rk_compared_levels(context))
            return atoms, (Any[], length(levels))
        end
        raw isa AbstractVector{<:Real} && !(eltype(raw) <: Integer) ||
            error("$prefix: predictor `$target` $origin operand " *
                  "`$source` is neither continuous nor categorical")
        return Any[(source, raw, source, false)],
            (Any[(:col, source)], 0)
    end
    side isa ExprColumn || error(
        "$prefix: predictor `$target` $origin operand is not supported " *
        "in slice 1")
    f = getf(side)
    f === factor && error(
        "$prefix: predictor `$target` $origin `factor()` is not " *
        "admitted inside `&` operands; use the bare grouping column")
    if f === (&)
        nested, isp = _rk_interaction_columns(side, target, origin, data,
            columns, derived, taken; coding, context)
        atoms = Any[(name, values, label, false)
                    for (name, values, label) in nested]
        return atoms, isp
    end
    # Priors and coordinate transport address the shared population label, not
    # an internal staging name. Use the same verified in-graph lowering as a
    # standalone derived term, including fitted transforms and indexed reads.
    dname, label = _rk_derived_column(side, target,
        data, columns, derived, taken; staged=true)
    Any[(dname, _rk_eval_dotted(
        dname, data, derived, Dict{Symbol,Any}()), label, false)],
        (Any[(:expr, _rk_gate_derived_expr(dname, derived, target))], 0)
end

# Shared `&` column builder used by top-level interaction terms and nested
# `&` operands alike. Returns (name, values, label) per crossed pair.
# Labels are the shared design's, `int_<left>_x_<right>` (continuous operand
# first), and every pair verifies against its own sides' values. `coding` is the
# whole term's, which a product inside it shares.
function _rk_interaction_columns(term, target::Symbol, origin::String,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol};
        coding=_brm_product_coding(term), context)
    prefix = "RK backend"
    args = getargs(term)
    length(args) == 2 || error(
        "$prefix: predictor `$target` $origin `&` takes exactly two operands")
    left, lspine = _rk_interaction_side_atoms(args[1], target, origin,
        data, columns, derived, taken; coding, context)
    right, rspine = _rk_interaction_side_atoms(args[2], target, origin,
        data, columns, derived, taken; coding, context)
    # A completed operand has its values only in the graph.
    completed = _sb_term_refs_mi(term)
    spine = (vcat(lspine[1], rspine[1]), lspine[2] + rspine[2])
    specs = map([(l, r) for l in left for r in right]) do (
            (latom, lvalues, llabel, lcat),
            (ratom, rvalues, rlabel, rcat))
        defexpr = Expr(:call, :.*, latom, ratom)
        label = lcat && !rcat ? Symbol(:int_, rlabel, :_x_, llabel) :
            Symbol(:int_, llabel, :_x_, rlabel)
        completed || _rk_verify_derived_values!(defexpr, lvalues .* rvalues, label,
            target, data, derived; origin="interaction side values")
        name = _rk_push_derived!(
            derived, label, defexpr, label, target)
        _rk_cross_derived_refs!(defexpr, data, columns)
        got = completed ? lvalues .* rvalues : _rk_eval_dotted(
            defexpr, data, derived, Dict{Symbol,Any}())
        name, got, label
    end
    specs, spine
end

# Lower a `center`/`zscale`/`standardize` inner form to the bare name of
# its vector value (raw column or staged derived definition). Nested
# specials fail closed here, before shared materialization runs.
function _rk_transform_inner_name(f::Function, inner, target::Symbol,
        origin::String, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol})
    prefix = "RK backend"
    head = nameof(f)
    if inner isa NamedColumn
        source = name(inner)
        parent(inner) isa DataColumn && haskey(data, source) || error(
            "$prefix: predictor `$target` $origin `$head()` needs a raw " *
            "data column or data expression")
        raw = data[source]
        raw isa AbstractVector{<:Real} || error(
            "$prefix: predictor `$target` $origin `$head()` needs a " *
            "numeric vector")
        return source
    end
    inner isa ExprColumn || error(
        "$prefix: predictor `$target` $origin `$head()` needs a raw " *
        "data column or data expression")
    lowered, isvec = _rk_lower_data_expr(inner, target, origin,
        data, columns, derived, taken)
    isvec || error(
        "$prefix: predictor `$target` $origin `$head()` needs a " *
        "vector-valued inner form")
    lowered isa Symbol && return lowered
    lowered isa Expr || error(
        "$prefix: internal: `$head()` inner form lowered to " *
        "`$(repr(lowered))`")
    _rk_stage_derived!(derived, taken, columns, data, lowered, target)
end

# The anchors read `fit`, the fit-role twin of `value` (`_rk_fit_twin!`): the
# same values when the model is built, the training values on a frozen replay.
function _rk_transform_defexpr(f::Function, value::Union{Symbol,Expr}, fit::Symbol)
    centered = Expr(:call, :.-, value,
        Expr(:_rk_data_preparation, :brm_covariate_mean, fit))
    f === center ? centered : Expr(:call, :./, centered,
        Expr(:_rk_data_preparation, :brm_covariate_sd, fit))
end

# The data-preparation recipes derived verification evaluates; the emitted
# recipes (`_BRM_STATISTICAL_MODELS`) call the same fits.
_rk_eval_data_preparation(::Val{:brm_covariate_mean}, values) =
    _brm_fit_mean_numeric(values, :predictor, :center, ArgumentError)
_rk_eval_data_preparation(::Val{:brm_covariate_sd}, values) =
    _brm_fit_zscale_numeric(values, :predictor, ArgumentError).scale
_rk_eval_data_preparation(::Val{recipe}, _args...) where {recipe} = error(
    "RK backend: internal: derived verification cannot evaluate `$recipe`")

# A fitted anchor reads a fit-role input: a bound copy of the column it fits,
# holding the column's own values when the model is built and the TRAINING
# column on a frozen `reprocess` replay (`_brm_fit_source`). So RKPPL's
# bind-time evaluation computes the training anchor while the per-row
# transform reads the new rows, in one program (user principle 077lr1b). The
# input is recorded in `derived` (expression `:_rk_fit_input` holding its
# values) only so derived verification can read it; it is never emitted as a
# definition. A staged derived value gets a twin definition over the fit-role
# inputs of the columns it reads.
function _rk_fit_twin!(derived::Vector{_RKDerivedSpec},
        columns::AbstractDict{Symbol}, taken::Set{Symbol},
        data::AbstractDict, vname::Symbol)
    _rk_data_scalar(vname, data) && return _rk_fit_scalar!(derived, columns, taken,
        vname, data[vname])
    label = _rk_fit_label(vname)
    for spec in derived
        spec.label === label && return spec.name
        # A fitted anchor's input (`standardize(x)` reads one) is its own twin.
        spec.name === vname && _rk_fit_twinned(spec.label) !== nothing && return vname
    end
    haskey(data, vname) && return _rk_fit_input!(derived, columns, taken, vname,
        _brm_fit_input_source(vname, data[vname]))
    index = findfirst(spec -> spec.name === vname, derived)
    index === nothing && error(
        "RK backend: internal: fitted value `$vname` reads no data column")
    expression = _rk_fit_twin_expression!(derived[index].expression, derived, columns, taken, data)
    name = _rk_fit_name!(derived, columns, taken, vname)
    push!(derived, _RKDerivedSpec(name, expression, label))
    name
end

# A definition's expression over the fit-role twin of every value it reads.
_rk_fit_twin_expression!(x, _derived, _columns, _taken, _data) = x
_rk_fit_twin_expression!(x::Symbol, derived, columns, taken, data) =
    haskey(data, x) || any(spec -> spec.name === x, derived) ?
        _rk_fit_twin!(derived, columns, taken, data, x) : x
_rk_fit_twin_expression!(x::Expr, derived, columns, taken, data) = Expr(x.head,
    map(arg -> _rk_fit_twin_expression!(arg, derived, columns, taken, data), x.args)...)

# The fit-role input of `vname`, bound to `values` (already the training
# values on a frozen replay). A whole matrix binds alongside the other
# named inputs. Only vectors belong in the regression column dictionary.
function _rk_fit_input!(derived::Vector{_RKDerivedSpec},
        columns::AbstractDict{Symbol}, taken::Set{Symbol},
        vname::Symbol, values::AbstractArray; hint::Symbol=vname)
    label = _rk_fit_label(vname)
    for spec in derived
        spec.label === label && return spec.name
    end
    name = _rk_fit_name!(derived, columns, taken, hint)
    values isa valtype(columns) && (columns[name] = values)
    push!(derived, _RKDerivedSpec(name, Expr(:_rk_fit_input, values), label))
    name
end

# The fit-role read of a numeric scalar: a one-element fit-role column, as a
# term's fitted settings are (`_rk_ast_hsgp_settings!`), so it binds, freezes and
# exports like any fit-role input and one program serves every value.
_rk_fit_scalar!(derived, columns, taken, vname::Symbol, value) = Expr(:ref,
    _rk_fit_input!(derived, columns, taken, vname, [_brm_fit_input_source(vname, value)]), 1)

# A fit-role twin is labelled after the value it twins; the label is never a
# design column.
_rk_fit_label(vname::Symbol) = Symbol(vname, "#fit")

function _rk_fit_name!(derived, columns, taken, vname::Symbol)
    name = Symbol(vname, :_fit)
    serial = 2
    while name in taken || haskey(columns, name) || any(d -> d.name === name, derived)
        name = Symbol(vname, :_fit_, serial)
        serial += 1
    end
    push!(taken, name)
    name
end

# Stage a `center`/`zscale`/`standardize` value as a derived definition and
# return its name (nested uses, e.g. `&` operands, mint their names).
function _rk_staged_transform(f::Function, inner, target::Symbol,
        origin::String, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol})
    vname = _rk_transform_inner_name(f, inner, target, origin,
        data, columns, derived, taken)
    defexpr = _rk_transform_defexpr(f, vname,
        _rk_fit_twin!(derived, columns, taken, data, vname))
    _rk_stage_derived!(derived, taken, columns, data, defexpr, target,
        string(nameof(f)) * "_" * _rk_derived_hint(vname))
end

# `offset(x)` whose `x` reads a model value (`_brm_reads_model_value`: a
# sampled scalar, an authored assignment, another predictor), alone or composed
# with raw data, is graph math rather than a bound column: the same forms
# SBBRMI's offset admits. Its expression reads model values by name, binds raw
# data columns by name, and dots elementwise arithmetic as authored
# assignments do.
function _rk_model_offset_expr(node::ExprColumn{typeof(_brm_matvec)}, target::Symbol,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector})
    matrix, vector = getargs(node)
    # Whole matrices are bound through `_rk_predictor_inputs`, not flattened
    # into the vector-valued design columns.
    Expr(:call, :*, name(matrix), _rk_model_offset_expr(vector, target, data, columns))
end
function _rk_model_offset_expr(node, target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector})
    prefix = "RK backend"
    node isa Real && !(node isa Bool) && return node
    if node isa NamedColumn
        source = name(node)
        parent(node) isa DataColumn || return source
        raw = get(data, source, nothing)
        _rk_scalar_value(raw) && return source
        raw isa AbstractVector{<:Real} && !(eltype(raw) <: Bool) &&
            !(raw isa CA.CategoricalVector) || error(
            "$prefix: predictor `$target` `offset()` reads data `$source`, " *
            "which must be a numeric data column (a vector of reals) or a " *
            "numeric scalar")
        columns[source] = raw
        return source
    end
    # One returned field of a component call, `kin.decay`: a native read of the
    # call's local result (`_rk_component_return`).
    if node isa ExprColumn{typeof(getproperty)}
        read = _brm_component_field_read(node)
        read === nothing || return Expr(:.,
            _rk_model_offset_expr(first(getargs(node)), target, data, columns),
            QuoteNode(read.result))
    end
    if node isa ExprColumn && getf(node) in _RK_ASSIGNMENT_REDUCTIONS &&
            length(getargs(node)) == 1 && isempty(getkwargs(node))
        # Whole-value calls inside a reduction use the assignment emitter,
        # including its callable bindings and keyword/operator semantics.
        return Expr(:brm_offset_value, _brm_prepare_expr(node))
    end
    node isa ExprColumn && isempty(getkwargs(node)) || error(
        "$prefix: predictor `$target` `offset()` argument " *
        "`$(repr(node))` is not elementwise arithmetic over data and model values")
    f = getf(node)
    args = map(arg -> _rk_model_offset_expr(arg, target, data, columns), getargs(node))
    if f isa _BRMBroadcastCall && haskey(_RK_DERIVED_MATH, f.f)
        return _rk_ast_dotted(_RK_DERIVED_MATH[f.f], args...)
    end
    # A gather `x[rows]` has one value per row of its index
    # (`_rk_model_value_axis`).
    f === getindex && length(args) == 2 && return Expr(:ref, args...)
    # Match assignment emission: unary negation is the broadcast `(-).(x)`,
    # which fuses with the dotted calls around it and prints as it parses.
    f === (-) && length(args) == 1 && return _rk_ast_dotted(:-, only(args))
    haskey(_RK_DERIVED_BINOPS, f) && return Expr(:call, _RK_DERIVED_BINOPS[f], args...)
    haskey(_RK_DERIVED_CMP, f) && return Expr(:call, _RK_DERIVED_CMP[f], args...)
    haskey(_RK_DERIVED_MATH, f) &&
        return _rk_ast_dotted(_RK_DERIVED_MATH[f], args...)
    error("$prefix: predictor `$target` `offset()` calls `$(repr(f))`; an " *
        "offset of a model value takes elementwise `+ - * / ^ %`, comparisons " *
        "and `$(join(sort!(string.(nameof.(collect(keys(_RK_DERIVED_MATH))))), "`, `"))`")
end

# The summand is the lowered expression with coefficient one. `axis` is scalar
# (possibly carrying scalar-result checks) or the row axis `(; source, nrows)`
# the predictor must share (`_rk_check_model_offset_rows`).
# `value` is `inner` with the transforms of completed covariates it reads named
# (`_rk_named_transforms!`).
function _rk_model_offset_spec(inner, target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, context; value=inner)
    axis = _rk_model_value_axis(inner, context)
    axis === nothing && error(
        "RK backend: predictor `$target` `offset($(repr(inner)))` reads a " *
        "model value that is neither a scalar nor a value on data rows; an " *
        "offset adds a scalar or a row-aligned value")
    expression = _rk_model_offset_expr(value, target, data, columns)
    hint = Symbol(_rk_derived_hint(expression))
    _RKTermSpec(:offset, unique!(_brm_data_expression_sources(inner)),
        (; expression, axis), hint, Symbol(:offset_, hint))
end

_rk_model_offset(term::_RKTermSpec) =
    term.kind === :offset && haskey(term.options, :expression)

# An offset of scalar data fields alone has no rows of its own. Like a sampled
# scalar it is one value on every row of its predictor, so it is the same
# coefficient-free graph summand (`_rk_model_offset_spec`).
_rk_reads_scalar_field(_x) = false
_rk_reads_scalar_field(x::NamedColumn) =
    parent(x) isa DataColumn && _rk_scalar_value(parent(parent(x)))
_rk_reads_scalar_field(x::ExprColumn) = any(_rk_reads_scalar_field, getargs(x)) ||
    any(_rk_reads_scalar_field, values(getkwargs(x)))
_rk_offset_is_summand(inner) = _brm_reads_model_value(inner) ||
    (_rk_reads_scalar_field(inner) && isempty(_brm_data_expression_sources(inner)))
_rk_scalar_model_offset(term::_RKTermSpec) =
    _rk_model_offset(term) && _rk_scalar_axis(term.options.axis)

function _rk_check_model_offset_rows(terms, nrows::Integer, target::Symbol)
    for term in terms
        _rk_model_offset(term) && !_rk_scalar_model_offset(term) || continue
        term.options.axis.nrows == nrows || error(
            "RK backend: predictor `$target` `offset()` reads " *
            "`$(term.options.axis.source)`-aligned values with " *
            "$(term.options.axis.nrows) rows, but the predictor has $nrows rows")
    end
    nothing
end

function _rk_term_specs(term, target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol},
        has_intercept::Bool, spines::Dict{Symbol,Any}; context=nothing)
    prefix = "RK backend"
    term isa Integer && term == 1 && return _RKTermSpec[_RKTermSpec(
        :intercept, Symbol[], (;), :Intercept, :Intercept)]
    model_column = _rk_model_population_column(term, context)
    if model_column !== nothing
        column_name = _rk_model_column_value!(model_column, target, data, columns, derived, taken)
        return _RKTermSpec[_RKTermSpec(:continuous, [column_name], (;),
            model_column.label, model_column.label)]
    end
    if term isa ExprColumn && getf(term) === offset
        args = getargs(term)
        length(args) == 1 || error(
            "$prefix: predictor `$target` `offset()` needs exactly one argument")
        isempty(getkwargs(term)) || error(
            "$prefix: predictor `$target` `offset()` takes no keywords")
        inner = only(args)
        _rk_offset_is_summand(inner) && return _RKTermSpec[
            _rk_model_offset_spec(inner, target, data, columns, context;
                value=_rk_named_transforms!(inner, target, data, columns, derived, taken, context))]
        if inner isa NamedColumn
            sources = _brm_data_expression_sources(inner)
            length(sources) == 1 || error(
                "$prefix: predictor `$target` slice 1 supports `offset()` " *
                "of a single raw data column or data expression")
            source = only(sources)
            raw = get(data, source, nothing)
            raw isa AbstractVector{<:Real} || error(
                "$prefix: predictor `$target` offset column `$source` must " *
                "be a real vector")
            columns[source] = raw
            axis = _rk_model_value_axis(inner, context)
            return _RKTermSpec[_RKTermSpec(:offset, [source], (; axis), source,
                Symbol(:offset_, source))]
        end
        inner isa ExprColumn || error(
            "$prefix: predictor `$target` slice 1 supports `offset()` of " *
            "a single raw data column or data expression")
        lowered, isvec = _rk_lower_data_expr(inner, target,
            "`offset()` inner form", data, columns, derived, taken)
        isvec || error(
            "$prefix: predictor `$target` `offset()` inner form is " *
            "scalar; slice 1 offsets take vector forms")
        lowered isa Expr || error(
            "$prefix: internal: `offset()` inner form lowered to " *
            "`$(repr(lowered))`")
        fixed = _brm_population_fixed_term(term)
        fixedvalues = fixed.values
        staged = _rk_mint_derived!(
            derived, taken, columns, "offset_" * _rk_derived_hint(lowered))
        _rk_verify_derived_values!(lowered, fixedvalues, staged,
            target, data, derived)
        _rk_push_derived!(derived, staged, lowered, staged, target)
        _rk_cross_derived_refs!(lowered, data, columns)
        axis = something(_rk_model_value_axis(inner, context),
            (; source=fixed.source, nrows=length(fixedvalues)))
        return _RKTermSpec[_RKTermSpec(:offset, [staged], (; axis), staged,
            Symbol(:offset_, staged))]
    end
    if term isa ExprColumn && getf(term) === factor
        args = getargs(term)
        length(args) == 1 || error(
            "$prefix: predictor `$target` `factor()` needs exactly one argument")
        inner = only(args)
        inner isa NamedColumn && parent(inner) isa DataColumn || error(
            "$prefix: predictor `$target` `factor()` needs a raw data column")
        kwargs = getkwargs(term)
        all(k -> k === :ref || k === :cmc, keys(kwargs)) || error(
            "$prefix: predictor `$target` `factor()` takes only `ref`/`cmc`")
        source = name(inner)
        raw = get(data, source, nothing)
        raw isa AbstractVector && _brm_is_categorical_data(raw) || error(
            "$prefix: predictor `$target` factor column `$source` must be " *
            "categorical (integer codes, strings, or a CategoricalVector)")
        cmc = get(kwargs, :cmc, true)
        cmc isa Bool || error(
            "$prefix: predictor `$target` `factor($source; cmc=...)` " *
            "expects `true` or `false`, got `$(repr(cmc))`")
        crossed = _rk_factor_crossed(raw)
        if has_intercept || !cmc
            # A subset of the observed levels: under an intercept this is
            # identified reference coding; with `cmc=false` and no
            # intercept it pins the reference level at zero (unmapped
            # rows contribute 0). `cmc` only switches intercept-free
            # coding, so it is inert under an intercept.
            ref_value = get(
                kwargs, :ref, first(_rk_grouping_levels(crossed)))
            ref_value isa Integer || ref_value isa AbstractString || error(
                "$prefix: predictor `$target` " *
                "`factor($source; ref=...)` ref must be an integer or " *
                "string level value")
            pos, K = _rk_factor_ref_position(
                source, crossed, ref_value, target)
            K == 1 && error(
                "$prefix: predictor `$target` factor `$source` has a " *
                "single observed level, so a reference subset is empty; " *
                "drop the term" * (has_intercept ? " or the intercept" :
                    " or use the bare column for its one cell mean"))
            options = (coding=:subset, drop=pos, levels=:observed)
        else
            haskey(kwargs, :ref) && error(
                "$prefix: predictor `$target` `factor($source; ref=...)` " *
                "under `0 +` is full-rank over every observed level, so " *
                "an explicit `ref` is meaningless (drop it, or set " *
                "`cmc=false` to pin the level at zero)")
            options = (coding=:fullrank, levels=:observed)
        end
        columns[source] = crossed
        return _RKTermSpec[_RKTermSpec(
            :factor, [source], options, source, source)]
    end
    if term isa NamedColumn
        backing = parent(term)
        backing isa ExprColumn{typeof(assign)} && _sb_term_refs_mi(term) && throw(ArgumentError(
            "$prefix: predictor `$target` has no declared rows for `$(name(term))`. " *
            "For a vector returned by a helper, use an explicit index, e.g. " *
            "`a = f(lx)` followed by `x = a[pos]`"))
        backing isa DataColumn || error(
            "$prefix: predictor `$target` term `$(name(term))` is not a " *
            "data column; slice 1 admits raw data columns only")
        source = name(term)
        raw = get(data, source, nothing)
        if _brm_numeric_matrix_term(term)
            return map(_brm_design_columns(term)) do c
                key = _rk_mint_generated!(taken, columns, string(c.label))
                columns[key] = c.values
                _RKTermSpec(:continuous, [key], (; matrix_column=c.preprocess.const_),
                    c.label, c.label)
            end
        end
        raw isa AbstractVector || error(
            "$prefix: predictor `$target` column `$source` is not a vector")
        if _brm_is_categorical_data(raw)
            has_intercept && error(
                "$prefix: predictor `$target` bare factor `$source` " *
                "under an intercept is unidentified (full-rank covers " *
                "every row); name an explicit reference " *
                "(`factor($source; ref=...)`) or drop the intercept " *
                "(`0 + ...`)")
            crossed = _rk_factor_crossed(raw)
            columns[source] = crossed
            return _RKTermSpec[_RKTermSpec(
                :factor, [source],
                (coding=:fullrank, levels=:observed), source, source)]
        end
        raw isa AbstractVector{<:Real} && !(eltype(raw) <: Integer) || error(
            "$prefix: predictor `$target` column `$source` is neither a " *
            "continuous (real non-integer) nor a categorical column")
        columns[source] = raw
        return _RKTermSpec[_RKTermSpec(
            :continuous, [source], (;), source, source)]
    end
    if term isa ExprColumn && getf(term) === (&)
        specs, spine = _rk_interaction_columns(term, target,
            "`&` interaction", data, columns, derived, taken; context)
        # Only a product with a column per combination adds up to its spine.
        coding = _brm_product_coding(term)
        all(o -> isnothing(_brm_categorical_source(o)) || _brm_codes_every_level(coding, o),
            _brm_term_factors(term)) || (spine = (first(spine), 0))
        for (dname, _, _) in specs
            spines[dname] = spine
        end
        return _RKTermSpec[_RKTermSpec(
            :continuous, [dname], (;), dlabel, dlabel)
            for (dname, _, dlabel) in specs]
    end
    if term isa ExprColumn
        dname, label = _rk_derived_column(term, target,
            data, columns, derived, taken)
        return _RKTermSpec[_RKTermSpec(:continuous, [dname], (;), label, label)]
    end
    error("$prefix: predictor `$target` term `$term` is not supported in " *
          "slice 1 (admitted: `1`, continuous columns, integer/string/" *
          "categorical columns, `factor()`, `offset()`, `&` interactions, " *
          "`center`/`zscale`/`standardize`, pure numeric data expressions)")
end

# A fitted transform (`center`/`zscale`/`standardize`), an indexed read
# (`x[g]`, `standardize(x)[g]`) or a pure numeric data expression as one derived
# row column: its in-graph definition, verified against the shared column. The
# population design and random-effect slopes read it alike. Returns the derived
# name and the column label. Interaction operands keep a separate staging
# name under the same semantic label.
function _rk_derived_column(term::ExprColumn, target::Symbol,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol}; staged::Bool=false)
    prefix = "RK backend"
    f = getf(term)
    definition = if isnothing(_brm_transform_kind(f))
        _brm_is_term_head(f) && error(
            "$prefix: predictor `$target` term `$(nameof(f))` is out of slice 1")
        # Lower before consulting shared: nested specials fail closed
        # here, where shared materialization would crash undecorated.
        lowered, isvec = _rk_lower_data_expr(term, target,
            "term `$term`", data, columns, derived, taken)
        isvec || error(
            "$prefix: predictor `$target` term `$term` is scalar; " *
            "slice 1 predictors take vector terms")
        lowered isa Expr || error(
            "$prefix: internal: term `$term` lowered to " *
            "`$(repr(lowered))`")
        lowered
    else
        inner = _brm_transform_input(term; prefix)
        isnothing(inner) && error(
            "$prefix: predictor `$target` `$(nameof(f))()` needs exactly " *
            "one argument")
        # Validate the inner form before consulting shared: nested
        # specials fail closed here, where shared would crash undecorated.
        vname = _rk_transform_inner_name(f, inner, target,
            "`$(nameof(f))()` term", data, columns, derived, taken)
        _rk_transform_defexpr(f, vname,
            _rk_fit_twin!(derived, columns, taken, data, vname))
    end
    shared = _brm_population_columns(term; cellmeans=false)
    (!isnothing(shared) && length(shared) == 1) || error(
        "$prefix: predictor `$target` term `$term` cannot be coded " *
        "by shared lowering")
    scol = only(shared)
    _rk_verify_derived_values!(definition, scol.values, scol.label,
        target, data, derived)
    name = staged ? _rk_staged_name!(derived, taken, columns, definition,
        _rk_derived_hint(definition), scol.label) : scol.label
    # `taken` holds the model's own declarations. A raw column of that name is
    # refused where the plan knows which columns the model reads.
    !staged && name in taken && !haskey(data, name) &&
        _brm_generated_name_taken(prefix, name, term)
    any(spec -> spec.name === name && spec.expression != definition, derived) &&
        _brm_generated_name_shared(prefix, name, term)
    dname = _rk_push_derived!(derived, name, definition, scol.label, target)
    _rk_cross_derived_refs!(definition, data, columns)
    dname, scol.label
end

# Design columns grouped by prior addressee (derived columns by label —
# each is its own coefficient; factor dummies by source — one prior
# per block), in first-seen order. Shared by the PopulationPrior path
# and the R2D2 override composition (same addressees both ways).
function _rk_design_addressee_groups(design, target::Symbol;
        prefix="RK backend")
    groups = Dict{Symbol,Vector{Int}}()
    order = Symbol[]
    for (i, column) in enumerate(design.columns)
        kind = isnothing(column.preprocess) ? nothing :
            column.preprocess.kind
        addressee = if kind in (:interaction, :zscale, :standardize,
                :center, :protect, :model_value, :matrix_column)
            column.label
        elseif kind === :population_factor_dummy || isnothing(kind)
            isnothing(column.source) ? column.label : column.source
        else
            error("$prefix: internal: design column `$(column.label)` in " *
                  "`$target` has unknown preprocess kind `$kind`")
        end
        if isnothing(column.source) && addressee !== :Intercept
            error("$prefix: internal: sourceless non-intercept column " *
                  "`$(column.label)` in `$target`")
        end
        haskey(groups, addressee) || push!(order, addressee)
        push!(get!(groups, addressee, Int[]), i)
    end
    groups, order
end

# Per-addressee population-effect families, including Uniform and explicit
# bounds on the real-line families. Every argument is numeric data
# (`_brm_effect_number`). StudentT unwraps from `LocationScale(mu, s, TDist(nu))`
# into Stan `(nu, mu, sigma)` order (a bare `TDist` stays rejected);
# `Flat()` takes no args. `Normal`/`Cauchy` keep the historical (0, 1)
# defaulting (SB mirrors it); Laplace/Logistic need both args (SB has no
# defaults there either). Design cells and the mo/ar/me latent cells share
# this one rewrite; anything else fails closed naming the admitted set.
function _rk_materialize_effect_prior(expression, target::Symbol, label::Symbol;
        prefix="RK backend", spell=_rk_effect_spelling)
    expression isa ExprColumn || error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` must be a callable prior expression")
    head = getf(expression)
    head === restricted && return _rk_materialize_effect_prior(
        _brm_restricted_law(expression), target, label; prefix, spell)
    if head === truncated || any(in((:lower, :upper)), keys(getkwargs(expression)))
        return _rk_bounded_effect_prior(expression, target, label; prefix, spell)
    end
    head === Uniform && return _rk_uniform_effect_prior(expression, target, label; prefix, spell)
    head === Flat && return _rk_effect_flat_args(
        expression, target, label; prefix)
    head === LocationScale && return _rk_effect_studentt_args(
        expression, target, label; prefix, spell)
    head in (Normal, Cauchy, Laplace, Logistic) || error(
        "$prefix: predictor `$target` population-effect priors must be " *
        "`Normal`/`Cauchy`/`Laplace`/`Logistic(location, scale)`, " *
        "`LocationScale(mu, s, TDist(nu))`, `Flat()`, or `Uniform(lower, upper)`; " *
        "the real-line families also accept `restricted` or `truncated` bounds")
    isempty(getkwargs(expression)) || error(
        "$prefix: predictor `$target` population-effect `$head` prior " *
        "cannot have keywords in slice 1")
    args = getargs(expression)
    raw = if head === Normal || head === Cauchy
        length(args) <= 2 || error(
            "$prefix: predictor `$target` population-effect prior for " *
            "`$label` must lower to exactly location and scale " *
            "arguments, got $(length(args))")
        isempty(args) ? (0.0, 1.0) :
            length(args) == 1 ? (only(args), 1.0) : args
    else
        length(args) == 2 || error(
            "$prefix: predictor `$target` population-effect `$head` " *
            "prior for `$label` needs exactly `(location, scale)` " *
            "in slice 1")
        args
    end
    any(_brm_is_array_value, raw) && error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` needs scalar location and scale; index or reduce an " *
        "array-valued argument explicitly, or read one value per " *
        "coefficient with `effect(lp, block) .~ $(nameof(head)).(...)`")
    location = _brm_effect_number(raw[1])
    scale = _brm_effect_number(raw[2])
    isnothing(location) && error(
        "$prefix: predictor `$target` population-effect `$head` " *
        "location for `$label` must be a numeric constant or a scalar data field")
    isnothing(scale) && error(
        "$prefix: predictor `$target` population-effect `$head` scale " *
        "for `$label` must be a numeric constant or a scalar data field")
    isfinite(location) || error(
        "$prefix: predictor `$target` population-effect `$head` " *
        "location for `$label` must be finite")
    isfinite(scale) && scale > 0 || error(
        "$prefix: predictor `$target` population-effect `$head` scale " *
        "for `$label` must be finite and positive")
    (nameof(head), (spell(raw[1], location), spell(raw[2], scale)))
end

function _rk_effect_bound(raw, target, label, side; prefix, spell)
    open = side === :lower ? -Inf : Inf
    raw === nothing && return (open, open)
    _brm_open_endpoint(raw, open) && return (open, open)
    value = _brm_effect_number(raw)
    value !== nothing && !isnan(value) && value != -open || error(
        "$prefix: predictor `$target` population-effect `$label` $side bound " *
        "must be a numeric constant or scalar data field, without NaN or the wrong infinity")
    value, spell(raw, value)
end

function _rk_bounded_effect_prior(expression, target, label; prefix, spell)
    args, kwargs = getargs(expression), getkwargs(expression)
    normalized = getf(expression) === truncated
    base, lower, upper = if normalized
        if length(args) == 3 && isempty(kwargs)
            args[1], args[2], args[3]
        elseif length(args) == 1 && all(in((:lower, :upper)), keys(kwargs))
            only(args), get(kwargs, :lower, nothing), get(kwargs, :upper, nothing)
        else
            error("$prefix: predictor `$target` population-effect `$label` needs " *
                  "`truncated(D, lower, upper)` or `truncated(D; lower, upper)`")
        end
    else
        _brm_respelled(expression, args...;
            (k => v for (k, v) in pairs(kwargs) if !(k in (:lower, :upper)))...),
            get(kwargs, :lower, nothing), get(kwargs, :upper, nothing)
    end
    family, parameters = _rk_materialize_effect_prior(base, target, label; prefix, spell)
    family isa Symbol || error("$prefix: population-effect `$label` has nested bounds")
    normalized && family === :Flat && error(
        "$prefix: population-effect `$label` cannot normalize an improper Flat prior")
    lo, lo_expr = _rk_effect_bound(lower, target, label, :lower; prefix, spell)
    hi, hi_expr = _rk_effect_bound(upper, target, label, :upper; prefix, spell)
    lo < hi || error("$prefix: population-effect `$label` bounds require lower < upper")
    ((normalized ? :truncated : :restricted, family), (parameters..., lo_expr, hi_expr))
end

function _rk_uniform_effect_prior(expression, target, label; prefix, spell)
    args = getargs(expression)
    length(args) == 2 && isempty(getkwargs(expression)) || error(
        "$prefix: population-effect `$label` Uniform prior needs `(lower, upper)`")
    lo, lo_expr = _rk_effect_bound(args[1], target, label, :lower; prefix, spell)
    hi, hi_expr = _rk_effect_bound(args[2], target, label, :upper; prefix, spell)
    isfinite(lo) && isfinite(hi) && lo < hi || error(
        "$prefix: population-effect `$label` Uniform prior needs finite lower < upper")
    (:Uniform, (lo_expr, hi_expr))
end

function _rk_effect_studentt_args(expression::ExprColumn, target::Symbol,
        label::Symbol; prefix="RK backend", spell=_rk_effect_spelling)
    isempty(getkwargs(expression)) || error(
        "$prefix: predictor `$target` population-effect `LocationScale` " *
        "prior cannot have keywords in slice 1")
    args = getargs(expression)
    length(args) == 3 || error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` must be `LocationScale(mu, s, TDist(nu))`; a bare " *
        "`TDist` stays rejected in slice 1")
    mu_raw, s_raw, base = args
    base isa ExprColumn && getf(base) === TDist || error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` `LocationScale` base must be `TDist(nu)` in slice 1")
    isempty(getkwargs(base)) || error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` `TDist` base takes no keywords in slice 1")
    bargs = getargs(base)
    length(bargs) == 1 || error(
        "$prefix: predictor `$target` population-effect prior for " *
        "`$label` `TDist` base needs one argument; write `TDist(nu)`")
    nu = _brm_effect_number(only(bargs))
    mu = _brm_effect_number(mu_raw)
    s = _brm_effect_number(s_raw)
    (isnothing(nu) || isnothing(mu) || isnothing(s)) && error(
        "$prefix: predictor `$target` population-effect StudentT " *
        "arguments for `$label` must be numeric constants or scalar data fields")
    isfinite(nu) && nu > 0 || error(
        "$prefix: predictor `$target` population-effect StudentT " *
        "degrees of freedom for `$label` must be finite and positive")
    isfinite(mu) || error(
        "$prefix: predictor `$target` population-effect StudentT " *
        "location for `$label` must be finite")
    isfinite(s) && s > 0 || error(
        "$prefix: predictor `$target` population-effect StudentT " *
        "scale for `$label` must be finite and positive")
    (:StudentT, (spell(only(bargs), nu), spell(mu_raw, mu), spell(s_raw, s)))
end

function _rk_effect_flat_args(expression::ExprColumn, target::Symbol,
        label::Symbol; prefix="RK backend")
    isempty(getargs(expression)) && isempty(getkwargs(expression)) || error(
        "$prefix: predictor `$target` population-effect `Flat()` prior " *
        "for `$label` takes no arguments in slice 1")
    (:Flat, ())
end

function _rk_matrix_prior_arg(arg, value)
    if arg isa ExprColumn{typeof(getindex)}
        args = getargs(arg)
        if length(args) == 2 && first(args) isa NamedColumn && last(args) isa Int &&
                _brm_data_value(first(args)) isa AbstractVector
            return Expr(:ref, _rk_prior_array_name(name(first(args))), last(args))
        end
    end
    _rk_effect_spelling(arg, value)
end

# One rewrite for a whole design column vector: stated cells materialize
# to `(family, args)`, unstated cells take the Normal(0, 1) default.
function _rk_materialize_effect_prior_cells(overrides, n::Integer,
        target::Symbol, labels::Vector{Symbol}, columns; prefix="RK backend")
    cells = _RKPopulationLaw[(:Normal, (0.0, 1.0)) for _ in 1:n]
    isnothing(overrides) && return cells
    length(overrides) == n || error(
        "$prefix: internal effect-prior alignment error: " *
        "$(length(overrides)) priors for $n population columns")
    for i in eachindex(overrides)
        isnothing(overrides[i]) && continue
        p = columns[i].preprocess
        spell = p !== nothing && p.kind === :matrix_column ? _rk_matrix_prior_arg : _rk_effect_spelling
        cells[i] = _rk_materialize_effect_prior(overrides[i], target, labels[i]; prefix, spell)
    end
    cells
end

# One `(family, args)` for an addressee's design columns. A factor block's
# columns may carry per-level priors of one family (an elementwise
# `effect(lp, g) .~ ...` or per-level statements): an argument that differs
# across them is the literal vector of its values in the block's level order,
# which its broadcast prior statement reads elementwise.
function _rk_addressee_prior(cells, idxs, design, terms, target::Symbol,
        addressee::Symbol; prefix="RK backend")
    agreed = cells[first(idxs)]
    all(i -> cells[i] == agreed, idxs) && return agreed
    term = findfirst(t -> t.kind === :factor && t.addressee === addressee, terms)
    !isnothing(term) &&
        all(i -> first(cells[i]) === first(agreed) &&
                 length(last(cells[i])) == length(last(agreed)), idxs) || error(
        "$prefix: predictor `$target` addressee `$addressee` has " *
        "disagreeing population priors across its columns; its columns " *
        "need one shared prior, or per-level priors of one family on a " *
        "factor block")
    labels = terms[term].options.labels
    position = Dict(design.columns[i].label => i for i in idxs)
    length(labels) == length(idxs) && all(l -> haskey(position, l), labels) || error(
        "$prefix: internal: factor addressee `$addressee` of `$target` has " *
        "columns $(join((design.columns[i].label for i in idxs), ", ")) for " *
        "levels $(join(labels, ", "))")
    args = map(eachindex(last(agreed))) do j
        values = [last(cells[position[label]])[j] for label in labels]
        allequal(values) ? first(values) : Expr(:vect, values...)
    end
    (first(agreed), Tuple(args))
end

Base.@nospecializeinfer function _rk_population_priors(@nospecialize(brmi::BRMI), design, target::Symbol,
        available, factor_addressees::Set{Symbol},
        terms::Vector{_RKTermSpec}, derived::Vector{_RKDerivedSpec},
        r2d2::Union{Nothing,_BRMR2D2Plan}, hs_addressees::Set{Symbol};
        tolerant_default::Bool=false)
    prefix = "RK backend"
    overrides = _brm_simple_population_effect_overrides(
        brmi, design; prefix, available_predictors=available,
        tolerant_default)
    # An R2D2 predictor carries its prior mass in the R2D2Prior
    # (explicit Normals ride the overrides map) — no PopulationPrior
    # rows. Family validation still applies (it runs in the R2D2
    # composition, which additionally requires Normal-only).
    isnothing(r2d2) || return _RKPopulationPrior[]
    n = length(design.columns)
    stated = isnothing(overrides) ? fill(false, n) :
        Bool[!isnothing(cell) for cell in overrides]
    # Horseshoe cells carry no (family, args) — the materializer would
    # reject the `Horseshoe` head — so neutralize them before
    # materializing (their rows are skipped below; the values are never
    # read). Horseshoe ownership lives in `_rk_horseshoe_priors`, which
    # runs before this function.
    mat_overrides = isnothing(overrides) ? nothing :
        Any[cell isa ExprColumn && getf(cell) === Horseshoe ? nothing :
            cell for cell in overrides]
    labels = Symbol[c.label for c in design.columns]
    cells = _rk_materialize_effect_prior_cells(
        mat_overrides, n, target, labels, design.columns; prefix)
    groups, order = _rk_design_addressee_groups(design, target; prefix)
    priors = _RKPopulationPrior[]
    for addressee in order
        # A Horseshoe addressee carries its prior mass in the
        # HorseshoePrior — no PopulationPrior row (R2D2 precedent).
        addressee in hs_addressees && continue
        idxs = groups[addressee]
        family, args = _rk_addressee_prior(cells, idxs, design, terms, target,
            addressee; prefix)
        push!(priors, _RKPopulationPrior(target, addressee, family, args))
    end
    known = Set(order)
    # A zero-width factor block has no design cell, and its prior reaches
    # no coefficient: the default keeps the declaration uniform.
    for term in terms
        _rk_zero_width_factor(term) || continue
        term.addressee in known && continue
        push!(known, term.addressee)
        push!(priors, _RKPopulationPrior(
            target, term.addressee, :Normal, (0.0, 1.0)))
    end
    for term in terms
        term.kind === :continuous || continue
        term.addressee in known && continue
        error("$prefix: internal: addressee `$(term.addressee)` in " *
            "`$target` has no shared design column")
    end
    for term in terms
        term.kind === :monotonic || continue
        # A design column already claimed this addressee: the raw data
        # holds a `<c>_idx` column the monotonic codes clobbered (mirrored
        # SB overwrite). Sharing one prior across the continuous column
        # and the mo beta would silently misprice one of them — fail loud.
        term.addressee in known && error(
            "$prefix: predictor `$target` monotonic index " *
            "`$(term.addressee)` collides with a population column; " *
            "rename the raw `<c>_idx` column")
        push!(known, term.addressee)
        push!(priors, _rk_mo_beta_prior(brmi, target, term.addressee))
    end
    # Latent `ar` columns are not design columns, so their betas resolve
    # through the dedicated cell (default Normal(0, 1), `:`-wide claims
    # via the shared claim engine); one prior per addressee.
    seen_ar = Set{Symbol}()
    for term in terms
        term.kind === :ar || continue
        term.addressee in seen_ar && continue
        push!(seen_ar, term.addressee)
        family, args = _rk_ar_beta_prior(brmi, target, term.addressee)
        push!(priors, _RKPopulationPrior(target, term.addressee, family, args))
    end
    # Latent `me` columns are not design columns, so their betas resolve
    # through the dedicated cell (default Normal(0, 1), `:`-wide claims
    # via the shared claim engine); one prior per addressee.
    seen_me = Set{Symbol}()
    for term in terms
        term.kind === :me || continue
        term.addressee in seen_me && continue
        push!(seen_me, term.addressee)
        push!(priors, _rk_me_beta_prior(brmi, target, term.addressee))
    end
    priors
end

# Categorical preparation shares fitted level metadata with the other
# backends. The effect gathers its coefficients by each row's level
# position, computed from the raw column in emitted source.
#
# `index_levels` is the declared level order: the reference first, then one
# level per coefficient (cell means code the reference too). Every predictor
# coding the same factor the same way shares one index column; a caller data
# column of the same name is never mistaken for it.
function _rk_shared_factor_spec(term, target, data, columns, taken; cellmeans)
    shared = _brm_population_columns(term; cellmeans)
    shared === nothing && error(
        "RK backend: predictor `$target` categorical term `$term` has unsupported geometry")
    # A single-level treatment-coded factor has no contrast column. Its
    # full-rank coding still names the source, block and lone (reference)
    # level, so the factor keeps the ordinary K-1 emission with zero
    # coefficients, as SB declares `vector[0]`: one emission at every K
    # (decision 1j8lxwi).
    named = isempty(shared) ? _brm_population_columns(term; cellmeans=true) : shared
    isempty(named) && error(
        "RK backend: predictor `$target` categorical term `$term` observes no level")
    source = first(named).source
    backing = term isa NamedColumn ? parent(term) : parent(only(getargs(term)))
    columns[source] = parent(backing)
    level_values = Tuple(_brm_population_level_value(c) for c in shared)
    index_levels = cellmeans ? level_values :
        (_brm_population_level_value(first(named), 1), level_values...)
    level_position(value) = something(findfirst(isequal(value), index_levels), 0)
    positions = Int[level_position(value) for value in columns[source]]
    0 in positions && error(
        "RK backend: predictor `$target` categorical column `$source` holds a " *
        "value outside its fitted levels $(repr(index_levels))")
    base = string(first(named).effect_block, "_level")
    index = Symbol(base)
    serial = 2
    while index in taken || haskey(columns, index)
        !haskey(data, index) && isequal(get(columns, index, nothing), positions) && break
        index = Symbol(base, "_", serial)
        serial += 1
    end
    push!(taken, index)
    columns[index] = positions
    block = source
    # `level_values` names the fitted level of each coefficient, in order,
    # for the cross-backend coordinate transport (src/coordinate_transport.jl).
    # The program reads the fitted levels and the coefficient count as inputs
    # (`_rk_generated_inputs`), so it spells neither.
    options = (; coding=cellmeans ? :fullrank : :subset, levels=:shared,
        index, index_levels, labels=Tuple(c.label for c in shared), level_values,
        level_input=_rk_mint_generated!(taken, columns, string(base, "s")),
        extent_input=_rk_mint_generated!(taken, columns,
            string(first(named).effect_block, "_n")))
    [_RKTermSpec(:factor, [source], options, block, block)]
end

# A shared-level factor whose block spans no coefficient: single-level
# treatment coding. It emits like any factor, but no design column carries
# its prior and it is no coefficient for the gates that require one.
_rk_zero_width_factor(term::_RKTermSpec) = term.kind === :factor &&
    haskey(term.options, :labels) && isempty(term.options.labels)

# Structural identifiability over full-cover groups: a bare (full-rank)
# factor structurally spans the intercept, so an intercept admits none, and an
# intercept-free predictor at most one. Subsets never span. A product of factors
# has the coefficients the other terms leave open (`_brm_code_products`).
function _rk_gate_cover_identified!(terms::Vector{_RKTermSpec}, target::Symbol,
        has_intercept::Bool)
    prefix = "RK backend"
    fullrank = Symbol[only(t.columns) for t in terms
        if t.kind === :factor && t.options.coding === :fullrank]
    isempty(fullrank) && return nothing
    who = join(["`$s`" for s in fullrank], ", ")
    has_intercept && error(
        "$prefix: predictor `$target` combines an intercept with " *
        "full-cover group(s) $who — unidentified (each covers every row); " *
        "name an explicit reference (`factor(g; ref=...)`) or drop the " *
        "intercept (`0 + ...`)")
    length(fullrank) >= 2 || return nothing
    error("$prefix: predictor `$target` has full-cover groups $who " *
          "without an intercept — mutually collinear (each covers every " *
          "row); keep one full-cover group and subset the rest " *
          "(`factor(...; ref=..., cmc=false)` pins a level at zero)")
end

# Co-occurrence gate canonical forms. A lowered dotted expression
# normalizes two ways: scaling-normalized (scalar multiplications and
# divisions stripped — equal forms denote the same vector up to a
# nonzero scalar factor) and affine-normalized (scalar additions
# stripped too — equal forms are affine cousins over the same base).
# Only a factor or a summand of the whole value is free; a number further
# inside keeps its place (`_rk_gate_form`).
# Staged names resolve through the derived registry; predictor terms
# never reference assignments (NamedColumn needs DataColumn backing),
# so anything neither data nor staged is an internal error.
# Scalar-valued forms (numbers, reductions, all-scalar calls) collapse
# to `_RK_GATE_CONST`; unrecognized operators keep their structure, so
# normalization is total but never strips what it cannot prove scalar.
const _RK_GATE_CONST = :__rk_gate_const__

function _rk_gate_derived_expr(name::Symbol,
        derived::AbstractVector, target::Symbol)
    for spec in derived
        spec.name === name || continue
        spec.expression isa Expr && return spec.expression
        error("RK backend: internal: derived `$name` in `$target` " *
            "has no expression to compare")
    end
    error("RK backend: internal: derived `$name` in `$target` " *
        "is not staged")
end

# Whether a lowered expression has one value for every row: a number, a
# reduction, a fitted anchor (`_rk_transform_defexpr`), or a call on such values.
# `path` holds the staged names being read.
_rk_gate_constant(_node, _data, _derived, _path=()) = false
_rk_gate_constant(::Number, _data, _derived, _path=()) = true
function _rk_gate_constant(node::Symbol, data, derived, path=())
    haskey(data, node) && return false
    node in path && error("RK backend: internal: staged cycle at `$node`")
    i = findfirst(spec -> spec.name === node, derived)
    # A model value the graph computes, such as a completed covariate, varies.
    i !== nothing && _rk_gate_constant(derived[i].expression, data, derived, (path..., node))
end
function _rk_gate_constant(node::Expr, data, derived, path=())
    constant(a) = _rk_gate_constant(a, data, derived, path)
    _rk_gate_anchor(node) && return true
    node.head === :. && length(node.args) == 2 && Meta.isexpr(node.args[2], :tuple) &&
        return all(constant, node.args[2].args)
    node.head === :call && first(node.args) isa Symbol || return false
    fn, args = node.args[1], node.args[2:end]
    haskey(_RK_DERIVED_RED_FN, fn) || fn === :.^ && last(args) == 0 || all(constant, args)
end
_rk_gate_anchor(node) = Meta.isexpr(node, :_rk_data_preparation) &&
    first(node.args) in (:brm_covariate_mean, :brm_covariate_sd)

# `free` says which changes of the value the form ignores:
#   :affine  a scalar factor and a scalar added
#   :scale   a scalar factor
#   :shift   a scalar added (inside a sum, whose terms keep their factors)
#   :none    nothing: inside a power, a function or a comparison a number tells
#            columns apart, as `x^2` from `x^3` and `log(x + 1)` from `log(x + 2)`
_rk_gate_norm(node, data::AbstractDict, derived::AbstractVector, affine::Bool) =
    _rk_gate_form(node, data, derived, affine ? :affine : :scale, ())

function _rk_gate_form(node, data, derived, free::Symbol, path)
    prefix = "RK backend"
    form(a, free) = _rk_gate_form(a, data, derived, free, path)
    constant(a) = _rk_gate_constant(a, data, derived, path)
    free === :none || !constant(node) || return _RK_GATE_CONST
    node isa Number && return (:number, node)
    if node isa Symbol
        haskey(data, node) && return node
        i = findfirst(spec -> spec.name === node, derived)
        # A model value the graph computes, such as a completed covariate.
        i === nothing && return node
        node in path && error("$prefix: internal: staged cycle at `$node`")
        return _rk_gate_form(derived[i].expression, data, derived, free, (path..., node))
    end
    node isa Expr || error("$prefix: internal: cannot normalize `$(repr(node))`")
    _rk_gate_anchor(node) && return node
    if node.head === :.
        # Dotted math `log.(x)`.
        length(node.args) == 2 && node.args[1] isa Symbol &&
            Meta.isexpr(node.args[2], :tuple) ||
            error("$prefix: internal: cannot normalize `$(repr(node))`")
        return (:math, node.args[1], (form(a, :none) for a in node.args[2].args)...)
    end
    # An indexed read (`_rk_lower_indexed`) has no affine simplification.
    node.head === :ref && return (:ref, (form(a, :none) for a in node.args)...)
    node.head === :call || error(
        "$prefix: internal: cannot normalize `$(repr(node))`")
    fn, args = node.args[1], node.args[2:end]
    # An opaque callable has no proven affine simplification. Compare its
    # complete recipe, including literals and keyword arguments, conservatively.
    fn isa _RKDataCall && return (:data_call, fn.callable, fn.keywords, args...)
    fn isa Symbol || error(
        "$prefix: internal: cannot normalize `$(repr(node))`")
    scaled = free in (:affine, :scale)
    fn in (:./, :.+, :.-, :.^) && length(args) != 2 && error(
        "$prefix: internal: cannot normalize `$(repr(node))`")
    if fn === :.*
        rest = scaled ? filter(!constant, args) : args
        length(rest) == 1 && return form(only(rest), free)
        return (:prod, sort!(Any[form(a, scaled ? :scale : :none) for a in rest]; by=repr)...)
    elseif fn === :./
        num, den = args
        scaled || return (:div, form(num, :none), form(den, :none))
        constant(den) && return form(num, free)
        constant(num) && return (:inv, form(den, :scale))
        return (:div, form(num, :scale), form(den, :scale))
    elseif fn === :.+ || fn === :.-
        left, right = args
        shifted = free in (:affine, :shift)
        shifted && constant(right) && return form(left, free)
        shifted && fn === :.+ && constant(left) && return form(right, free)
        free === :affine && constant(left) && return form(right, free)
        inner = shifted ? :shift : :none
        return (fn, form(left, inner), form(right, inner))
    elseif fn === :.^
        base, exponent = args
        exponent == 1 && return form(base, free)
        return (:pow, form(base, scaled && constant(exponent) ? :scale : :none),
            form(exponent, :none))
    end
    (fn, (form(a, :none) for a in args)...)
end

# A continuous-cat cross over levels that partition the rows sums
# exactly to its continuous spine: Σ_dummies = 1 rowwise (bit-exact),
# and nested crosses splice partial sums level by level, so the fold
# below holds for arbitrarily nested `&` terms. Single-leaf spines
# project to the leaf; multi-leaf spines fold left-deep over `.*`
# (normalization sorts products, so association order is free).
function _rk_gate_sumfold(spine::Vector{Any})
    exprs = Any[id[2] for id in spine]
    foldl((a, b) -> Expr(:call, :.*, a, b), exprs)
end

# Mains-plus-crosses co-occurrence: a continuous `&` cross whose
# spine sums exactly to a main effect (up to a scalar factor) is
# structurally singular — the full cross already spans the main.
# Same for two crosses sharing a spine sum, and (under an intercept)
# for affine-cousin spine sums, where the intercept closes the rank
# gap. Non-affine distinct spines and intercept-free affine cousins
# stay admitted. Zero-column and nesting-residual designs are out of
# this gate's scope.
function _rk_gate_cross_identified!(terms::Vector{_RKTermSpec},
        spines::Dict{Symbol,Any}, derived::Vector{_RKDerivedSpec},
        data::AbstractDict, target::Symbol, has_intercept::Bool)
    prefix = "RK backend"
    crosses = Tuple{Symbol,Any}[] # (representative column, spine)
    for spec in terms
        spec.kind === :continuous || continue
        dname = only(spec.columns)
        haskey(spines, dname) || continue
        any(c -> c[2] == spines[dname], crosses) && continue
        push!(crosses, (dname, spines[dname]))
    end
    usable = filter(
        c -> !isempty(c[2][1]) && c[2][2] >= 1, crosses)
    isempty(usable) && return nothing
    mains = Tuple{Symbol,Any}[] # (addressee, identity expression)
    for spec in terms
        spec.kind === :continuous || continue
        dname = only(spec.columns)
        haskey(spines, dname) && continue
        # A matrix column reads a slice of its named input. The raw matrix
        # cannot be a categorical interaction operand.
        haskey(spec.options, :matrix_column) && continue
        identity = haskey(data, dname) || !any(d -> d.name === dname, derived) ? dname :
            _rk_gate_derived_expr(dname, derived, target)
        push!(mains, (spec.addressee, identity))
    end
    sums = [(dname, _rk_gate_sumfold(spine[1]))
            for (dname, spine) in usable]
    for (dname, sumfold) in sums
        for (addressee, main) in mains
            _rk_gate_norm(main, data, derived, false) ==
                _rk_gate_norm(sumfold, data, derived, false) && error(
                "$prefix: predictor `$target` interaction `$dname` sums " *
                "exactly to main effect `$addressee` — structurally " *
                "singular (drop the main effect — the full cross already " *
                "spans it — or the interaction)")
            has_intercept &&
                _rk_gate_norm(main, data, derived, true) ==
                _rk_gate_norm(sumfold, data, derived, true) && error(
                "$prefix: predictor `$target` interaction `$dname` is an " *
                "affine cousin of main effect `$addressee` — singular " *
                "with an intercept (drop the intercept, the main effect, " *
                "or the interaction)")
        end
    end
    for i in 1:length(sums), j in (i + 1):length(sums)
        first, second = sums[i], sums[j]
        _rk_gate_norm(first[2], data, derived, false) ==
            _rk_gate_norm(second[2], data, derived, false) && error(
            "$prefix: predictor `$target` interactions `$(first[1])` and " *
            "`$(second[1])` sum to the same vector — structurally " *
            "singular (drop one of the interactions)")
        has_intercept &&
            _rk_gate_norm(first[2], data, derived, true) ==
            _rk_gate_norm(second[2], data, derived, true) && error(
            "$prefix: predictor `$target` interactions `$(first[1])` " *
            "and `$(second[1])` are affine cousins — singular with an " *
            "intercept (drop the intercept or one of the interactions)")
    end
    nothing
end

# ---- random effects (draws regime; peer Stage-A surface) ----
#
# Buckets mirror SB's draws path (`_sb_collect_id_buckets`,
# `_sb_emit_id_buckets!`, `ranefcoefnames`): one shared non-centered block
# per (id, group), sliced per target predictor. Plain `(x|g)` blocks are
# degenerate single-slice buckets. Totals-matchable models emit draws too,
# per decision 0yl36fh (draws-always, interim — the user notes RK-side
# marginalization may supersede it later, which would be additive).

_rk_ranef_suffix(id::Nothing, group::Symbol) = group
_rk_ranef_suffix(id::Symbol, group::Symbol) = Symbol(id, :_, group)
_rk_ranef_bucket_label(id, group) = Symbol(:bucket_, _rk_ranef_suffix(id, group))
_rk_ranef_gather_label(target, id, group) =
    Symbol(:r_, target, :_, _rk_ranef_suffix(id, group))

function _rk_ranef_group_column!(columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}, gname::Symbol, raw::AbstractVector, what::String)
    columns[gname] = raw
    gname
end

function _rk_ranef_dummies!(margins::Vector{_RKRanefMargin}, target::Symbol,
        term::NamedColumn, columns::Dict{Symbol,AbstractVector},
        what::String, first_level::Int, data::AbstractDict, checked)
    prefix = "RK backend"
    backing = parent(term)
    backing isa DataColumn || error(
        "$prefix: $what slope `$(name(term))` is not a raw data column")
    source = name(term)
    raw = parent(backing)
    raw isa _SBReleveledFactor && return _rk_releveled_dummies!(margins,
        target, raw, columns, what, first_level, data, checked)
    eltype(raw) === Bool && error(
        "$prefix: $what slope `$source` is a Bool column; the draws " *
        "regime needs integer codes (recodify true/false as 1/0)")
    fitted = collect(_brm_fit_levels(raw))
    first_level == 2 && length(fitted) < 2 && error(
        "$prefix: $what slope `$source` has a single observed level, so " *
        "a treatment contrast is empty (SB drops such slopes silently; " *
        "the RK path needs an explicit slope — drop it or code it " *
        "intercept-free for its one cell mean)")
    # A replay's bare categorical column comes with the fit's declared levels.
    raw isa _SBFittedLevels && (raw = raw.values)
    keep = if raw isa CA.CategoricalVector
        # The thin layer derives levels from bound data, so only observed
        # levels cross (SB keeps unobserved declared levels as prior-only
        # coefficients; those columns contribute nothing observable).
        # `factor(x)` over text codes the levels it observed.
        column = get(data, source, raw)
        observed = column isa CA.CategoricalVector ? _brm_predictor_levels(
            _rk_observed_levels, :observed_levels, source, column; optional=true) :
            map(_sb_level_value, fitted)
        present = Set(observed)
        [p for p in first_level:length(fitted) if _sb_level_value(fitted[p]) in present]
    else
        collect(first_level:length(fitted))
    end
    kept_values = map(_sb_level_value, fitted[keep])
    # The reference has no coefficient. Any other level needs one of the fit's,
    # also where the fit observed the reference alone and has no such slope.
    _rk_check_compared_levels!(checked, source, first_level == 2 ?
        [_sb_level_value(first(fitted)); kept_values] : kept_values,
        raw, "$prefix: $what slope `$source`")
    isempty(keep) && return 0
    if raw isa CA.CategoricalVector
        length(unique(string.(kept_values))) == length(kept_values) || error(
            "$prefix: $what slope `$source` has distinct levels with the " *
            "same string form; the draws regime needs unambiguous levels")
    end
    columns[source] = raw
    raw isa _BRMMemberCodes && (columns[raw.extent] = collect(eachindex(raw.keys)))
    for k in kept_values
        push!(margins, _RKRanefMargin(target,
            Symbol(string(source) * "_dummy_" * string(k)),
            _RKRanefZRecipe(:dummy, source, k)))
    end
    length(kept_values)
end

# The declared levels a categorical column's rows hold, in declared order.
function _rk_observed_levels(values)
    present = Set{Any}(_brm_factor_values(values))
    [level for level in map(_sb_level_value, _brm_fit_levels(values)) if level in present]
end

# Refuse rows outside `levels`, and keep the levels for the plan. A member's codes
# are its positions among the fitted members, which no design changes.
function _rk_check_compared_levels!(checked, source::Symbol, levels::AbstractVector, raw, prefix)
    codes = _brm_apply_fitted_levels(levels, raw; prefix)
    entry = Pair{Symbol,AbstractVector}(source, levels)
    raw isa _BRMMemberCodes || any(isequal(entry), checked) || push!(checked, entry)
    codes
end

# A `factor(x; ref=k)` slope, which SBBRMI lowers to its coded block `x__ref_k`
# (`_SBReleveledFactor`), reads `x` itself: one indicator per level that block's
# treatment (or cell-means) coding keeps, in its level order (reference first),
# each named by `x`'s own value (`_sb_factor_source_level`) and keyed by the
# block, as SBBRMI keys the margin (`_sb_ranef_design_margin`). The program binds
# the raw column, so a replay design reads it as written. (`coded` is an
# `_SBReleveledFactor`, which src/sbimpl.jl defines after this file.)
function _rk_releveled_dummies!(margins::Vector{_RKRanefMargin}, target::Symbol,
        coded, columns::Dict{Symbol,AbstractVector},
        what::String, first_level::Int, data::AbstractDict, checked)
    prefix = "RK backend"
    origin = coded.source
    raw = get(data, origin.source, nothing)
    raw isa AbstractVector || error(
        "$prefix: $what slope `factor($(origin.source); ref=$(repr(origin.ref)))` " *
        "reads no data column `$(origin.source)`")
    levels = [_sb_factor_source_level(origin, level) for level in _brm_fit_levels(coded)]
    first_level == 2 && length(levels) < 2 && error(
        "$prefix: $what slope `factor($(origin.source); ...)` has a single " *
        "observed level, so a treatment contrast is empty")
    _rk_check_compared_levels!(checked, origin.source, levels, raw,
        "$prefix: $what slope `$(origin.source)`")
    columns[origin.source] = raw
    for level in levels[first_level:end]
        push!(margins, _RKRanefMargin(target,
            Symbol(string(origin.block), "_dummy_", string(level)),
            _RKRanefZRecipe(:dummy, origin.source, level, origin.block)))
    end
    length(levels) - first_level + 1
end

# The levels a planning pass compared categorical columns with
# (`_RKStructuralPlan.compared_levels`).
_rk_compared_levels(context) = get!(() -> Pair{Symbol,AbstractVector}[],
    context.prepass, :compared_levels)::Vector{Pair{Symbol,AbstractVector}}

function _rk_ranef_recipes!(margins::Vector{_RKRanefMargin}, lowered::Vector{Any},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, derived::Vector{_RKDerivedSpec},
        taken::Set{Symbol}, what::String; context)
    prefix = "RK backend"
    admitted = "`1`, continuous columns, integer/string/categorical " *
        "columns, `&` interactions"
    checked = _rk_compared_levels(context)
    for t in lowered
        if t isa Integer
            t == 1 || error(
                "$prefix: $what has unsupported integer random-effect " *
                "term `$t` (admitted: `1`)")
            push!(margins, _RKRanefMargin(target, :Intercept,
                _RKRanefZRecipe(:ones, :none, nothing)))
        elseif t isa _SBCellMeansTerm
            _rk_ranef_dummies!(margins, target, t.term, columns, what, 1, data, checked)
        elseif t isa ExprColumn && getf(t) === (&)
            # Same `&` recipe as the population path (D5a in-graph), with
            # the coding the block's effects leave it: each crossed pair is a
            # derived `.*` definition the thin layer computes from raw
            # columns, and the margin gathers it like any continuous Z column.
            specs, _ = _rk_interaction_columns(t, target,
                "random-effect `&` interaction", data, columns,
                derived, taken; context)
            for (dname, _, dlabel) in specs
                push!(margins, _RKRanefMargin(target, dlabel,
                    _RKRanefZRecipe(:column, dname, nothing)))
            end
        elseif (model_column = _rk_model_population_column(t, context)) !== nothing
            push!(margins, _RKRanefMargin(target, model_column.label,
                _RKRanefZRecipe(:column, _rk_model_column_value!(
                    model_column, target, data, columns, derived, taken), nothing)))
        elseif t isa NamedColumn
            backing = parent(t)
            backing isa DataColumn || error(
                "$prefix: $what slope `$(name(t))` is not a raw data " *
                "column (admitted: $admitted)")
            source = name(t)
            raw = parent(backing)
            # SB's ranef rule admits integer/categorical Z columns; string
            # columns ride along via the thin layer's exact-match dummies
            # (SB itself chokes materializing them).
            if !isnothing(_sb_cat_levels(t)) ||
                    (raw isa AbstractVector && eltype(raw) <: AbstractString)
                _rk_ranef_dummies!(margins, target, t, columns, what, 2, data, checked)
            else
                raw isa AbstractVector{<:Real} &&
                    !(eltype(raw) <: Integer) || error(
                    "$prefix: $what slope `$source` must be a real " *
                    "non-integer vector (admitted: $admitted)")
                columns[source] = raw
                push!(margins, _RKRanefMargin(target, source,
                    _RKRanefZRecipe(:column, source, nothing)))
            end
        elseif t isa ExprColumn && !_brm_is_term_head(getf(t)) &&
                getf(t) !== offset && getf(t) !== factor
            # A transformed, indexed or computed slope gathers the population
            # design's derived row column.
            dname, label = _rk_derived_column(t, target,
                data, columns, derived, taken)
            push!(margins, _RKRanefMargin(target, label,
                _RKRanefZRecipe(:column, dname, nothing)))
        else
            head = t isa ExprColumn ? "`$(nameof(getf(t)))`" : "`$t`"
            error("$prefix: $what term $head is not in the draws regime " *
                "(admitted: $admitted, `center`/`zscale`/`standardize`, " *
                "indexed reads, numeric data expressions; `offset()` is deferred)")
        end
    end
    margins
end

# Shared margin loop for every draws-regime grouping form (plain, mm,
# gr): lower each target's effects to Z recipes, slice per target.
# `form` names the block in errors ("random effect" / "`mm(...)` random
# effect" / "`gr(...; by=...)` random effect").
function _rk_bucket_margins!(margins::Vector{_RKRanefMargin},
        slices::Vector{Tuple{Symbol,Vector{Int}}}, context,
        targets::Vector{Any}, id::Union{Nothing,Symbol},
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol},
        derived::Vector{_RKDerivedSpec}, form::String)
    prefix = "RK backend"
    data = context.data
    cursor = 0
    # Share SB's per-predictor coding decision across repeated declarations,
    # while retaining their order within the joint block.
    raw = (; per_target=[target => collect(Any, d.effects) for (target, d) in targets])
    lowered_targets = _sb_bucket_target_terms(raw)
    selections = OrderedCollections.OrderedDict{Symbol,Vector{Int}}()
    for ((target, d), (_, lowered)) in zip(targets, lowered_targets)
        what = id === nothing ? "predictor `$target` $form" :
            "`|$id|` $form block for predictor `$target`"
        before = length(margins)
        _rk_ranef_recipes!(margins, lowered, target, data, columns,
            derived, taken, what; context)
        ncols = length(margins) - before
        if ncols == 0
            # Degenerate blocks span no coefficients: plain ones are a
            # no-op, ID targets error (both mirror SB).
            id === nothing && continue
            error("$prefix: $what spans no coefficients (every slope " *
                "degenerated; mirrors SB: an ID bucket target needs at " *
                "least one column)")
        end
        append!(get!(selections, target, Int[]), (cursor+1):(cursor+ncols))
        cursor += ncols
    end
    append!(slices, ((target, cols) for (target, cols) in selections))
    margins, slices
end

function _rk_lower_ranef_bucket(context, id::Union{Nothing,Symbol},
        gname::Symbol, targets::Vector{Any},
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol},
        derived::Vector{_RKDerivedSpec})
    prefix = "RK backend"
    data = context.data
    what = id === nothing ? "predictor `$(first(targets)[1])` random effect" :
        "`|$id|` random-effect block"
    # A shared `|ID|` whose predictors group their rows by different columns
    # is one block over the columns' joint levels (`_brm_joint_levels`).
    group_of = Pair{Symbol,Symbol}[target => name(d.descriptor) for (target, d) in targets]
    joined = unique(last.(group_of))
    if length(joined) > 1
        frozen = _brm_frozen_replay()
        # The fitted declaration already established that these columns name
        # one factor. New cohorts, or empty member schedules, need not overlap
        # the retained levels of another margin in a replay.
        if frozen === nothing || isdisjoint(joined, frozen.resample)
            _brm_joint_levels([g => _brm_fit_input_source(g, data[g]) for g in joined];
                              id, prefix)
        end
        isnothing(_brm_block_level_cor([d for (_, d) in targets], what; prefix)) || error(
            "$prefix: `|$id|` joins the grouping columns " *
            join(("`$g`" for g in joined), ", ") * " by label and correlates its " *
            "levels (`gr(...; cor=...)`); a level correlation over joined columns " *
            "is not implemented")
    end
    for g in joined
        _rk_ranef_group_column!(columns, taken, g, get(data, g, nothing), what)
        # The block's levels are read from a fit-role copy of each grouping
        # column: the training groups on a frozen `reprocess`, so a replay
        # keeps the fitted effects of the groups it holds (the column itself
        # under `resample_groups`).
        _rk_fit_twin!(derived, columns, taken, data, g)
    end
    bound = gname
    margins = _RKRanefMargin[]
    slices = Tuple{Symbol,Vector{Int}}[]
    _rk_bucket_margins!(margins, slices, context, targets, id, columns,
        taken, derived, "random effect")
    isempty(margins) && return nothing
    kind = if id !== nothing || length(margins) > 1
        :correlated
    elseif margins[1].z.kind === :ones
        :intercept1
    else
        :slope1
    end
    eta = kind === :correlated ? 1.0 : NaN
    bucket = _RKRanefBucket(id, bound, kind, margins, slices, eta,
        _rk_ranef_bucket_label(id, bound),
        length(joined) > 1 ? _rk_joint_grouping(group_of) : _rk_plain_grouping(bound))
    level_cor = _rk_bucket_level_correlation(context, id, gname,
        [d for (_, d) in targets])
    isnothing(level_cor) && return bucket
    _RKRanefBucket((getfield(bucket, f) for f in fieldnames(_RKRanefBucket)
                    if f !== :level_cor)..., level_cor)
end

# The resolved level correlation of one `|ID|` block (`gr(g; cor=...)`), checked
# against the training levels of `g`: the grouping-address rewrite lowers every
# ID-less level-correlated block onto a generated `|ID|`.
function _rk_bucket_level_correlation(context, id, gname, declarations)
    label = "the `|$id|` random-effect block"
    value = _brm_block_level_cor(declarations, label; prefix="RK backend")
    isnothing(value) && return nothing
    what = "gr($gname; cor=$(_brm_level_cor_label(value)))"
    lc = _brm_level_correlation(value; what, prefix="RK backend")
    training = _brm_fit_input_source(gname, context.data[gname])
    _brm_check_level_correlation(lc, first(_brm_level_index(training));
                                 what, group=gname, prefix="RK backend")
end

# Synthetic block symbols mirror the SB spellings exactly (shared
# `_brm_mm_suffix`; the `__by__` join SB inlines): the thin layer derives
# the same symbol from the emitted `mm(...)`/`gr(...)` call.
_rk_mm_block_symbol(term::MultiMembershipTerm) = _brm_mm_suffix(term)
_rk_gr_block_symbol(gname::Symbol, byname::Symbol) =
    Symbol(gname, :__by__, byname)

# A shared `|ID|` bucket's key among `_sb_collect_id_buckets`' (`_sb_group_key`):
# the grouping column, or `(group, by)` for a stratified block.
_rk_sb_bucket_key(bucket::_RKRanefBucket) = _rk_sb_bucket_key(bucket, Val(bucket.grouping.form))
_rk_sb_bucket_key(bucket, ::Val) = (bucket.id, bucket.group)
_rk_sb_bucket_key(bucket, ::Val{:gr}) =
    (bucket.id, (first(bucket.grouping.columns), bucket.grouping.by))
_rk_sb_bucket_key(bucket, ::Val{:mm}) =
    (bucket.id, (:mm, Tuple(bucket.grouping.columns), bucket.grouping.weights,
                 bucket.grouping.normalize))

# Lookup name shared by bucket planning and gather attach: the bound
# column for plain blocks, the synthetic block symbol for mm/gr.
function _rk_bucket_lookup_name(decl)
    desc = decl.descriptor
    desc isa NamedColumn && return name(desc)
    desc isa MultiMembershipTerm && return _rk_mm_block_symbol(desc)
    if desc isa Tuple
        length(desc) == 2 || error(
            "RK backend: internal: unexpected `gr(...)` descriptor " *
            "arity `$(length(desc))`")
        return _rk_gr_block_symbol(name(desc[1]), name(desc[2]))
    end
    error("RK backend: internal: unexpected group descriptor " *
        "`$(typeof(desc))`")
end

# Whole-predictor `r2d2` makes every ranef of that predictor the residual
# (SB threads the derived scale into each block); SB rejects that over
# mm/gr blocks, so the draws regime fails it closed here.
Base.@nospecializeinfer function _rk_gate_ranef_r2d2!(@nospecialize(brmi::BRMI), target::Symbol, what::String)
    prefix = "RK backend"
    for spec in r2d2_priors(brmi)
        if isnothing(spec.predictor) || spec.predictor === target
            error("$prefix: $what under an `r2d2` decomposition is not " *
                "in the draws regime (mirrors SB: the residual scale " *
                "over `mm(...)`/`gr(...; by=...)` blocks is not " *
                "supported); drop the `r2d2` statement")
        end
    end
    nothing
end

function _rk_lower_ranef_mm_bucket(context, term::MultiMembershipTerm,
        targets::Vector{Any}, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}, derived::Vector{_RKDerivedSpec};
        id::Union{Nothing,Symbol}=nothing)
    prefix = "RK backend"
    data = context.data
    sym = _rk_mm_block_symbol(term)
    group_names = _brm_mm_group_names(term)
    weight_names = _brm_mm_weight_names(term)
    what = id === nothing ?
        "predictor `$(first(targets)[1])` `mm(...)` random effect" :
        "`|$id|` `mm(...)` random-effect block"
    for gname in group_names
        raw = get(data, gname, nothing)
        raw isa AbstractVector || error(
            "$prefix: $what grouping `$gname` must be a vector")
        raw isa CA.CategoricalVector && error(
            "$prefix: $what grouping `$gname` is a `CategoricalVector`, " *
            "which is not in the draws regime (SB pools categorical " *
            "memberships' DECLARED levels while the thin layer fits " *
            "observed levels — recode to plain values or await " *
            "declared-pooling support)")
        # A `missing` label marks an absent member (`_brm_prepare_mm`).
        _rk_ranef_group_column!(columns, taken, gname, raw, what)
    end
    if !isnothing(weight_names)
        for wname in weight_names
            raw = get(data, wname, nothing)
            raw isa AbstractVector || error(
                "$prefix: $what weight `$wname` must be a vector")
            columns[wname] = raw
        end
    end
    # Full SB-identical validation (row counts, weight magnitudes, row
    # totals, normalization): the SHAPE the thin layer re-derives from
    # the same raw columns. The prepared payload itself stays SB-side;
    # the thin layer fits the union from the bound raw columns.
    raw_groups = Tuple(columns[gname] for gname in group_names)
    raw_weights = isnothing(weight_names) ? nothing :
        Tuple(columns[wname] for wname in weight_names)
    _brm_prepare_mm(raw_groups, raw_weights, getfield(term, :normalize);
        group_names, weight_names, prefix)
    margins = _RKRanefMargin[]
    slices = Tuple{Symbol,Vector{Int}}[]
    _rk_bucket_margins!(margins, slices, context, targets, id, columns,
        taken, derived, "`mm(...)` random effect")
    isempty(margins) && return nothing
    # SB asymmetry mirror: intercept-only takes the scalar geometry;
    # EVERYTHING else (including a lone slope) takes the correlated path
    # with the vacuous 1x1 LKJ at K = 1 — never the plain slope geometry.
    # An `|ID|` block is the shared correlated block at any K, as SB's
    # `ranef_correlated_draws` bucket is.
    kind = if id === nothing && length(margins) == 1 && margins[1].z.kind === :ones
        :intercept1
    else
        :correlated
    end
    eta = kind === :correlated ? 1.0 : NaN
    grouping = _RKRanefGrouping(:mm, group_names, weight_names,
        getfield(term, :normalize), nothing)
    _RKRanefBucket(id, sym, kind, margins, slices, eta,
        _rk_ranef_bucket_label(id, sym), grouping)
end

function _rk_level_codes(col::AbstractVector)
    levels = _rk_grouping_levels(col)
    table = Dict{Any,Int}(level => i for (i, level) in enumerate(levels))
    [table[v] for v in col], length(levels)
end

function _rk_lower_ranef_gr_bucket(context, gcol::NamedColumn, bcol::NamedColumn,
        targets::Vector{Any}, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}, derived::Vector{_RKDerivedSpec};
        id::Union{Nothing,Symbol}=nothing)
    prefix = "RK backend"
    data = context.data
    parent(gcol) isa DataColumn || error(
        "$prefix: predictor `$(first(targets)[1])` group `$(name(gcol))` " *
        "must be a raw data column")
    parent(bcol) isa DataColumn || error(
        "$prefix: predictor `$(first(targets)[1])` `by=$(name(bcol))` " *
        "must be a raw data column")
    gname, byname = name(gcol), name(bcol)
    what = id === nothing ?
        "predictor `$(first(targets)[1])` `gr(...; by=...)` random effect" :
        "`|$id|` `gr(...; by=...)` random-effect block"
    for (cname, raw) in ((gname, get(data, gname, nothing)),
            (byname, get(data, byname, nothing)))
        raw isa AbstractVector || error(
            "$prefix: $what column `$cname` must be a vector")
        any(ismissing, raw) && error(
            "$prefix: $what column `$cname` has missing values")
        _rk_ranef_group_column!(columns, taken, cname, raw, what)
    end
    # No-straddle validation on thin-layer-order codes (the straddle
    # PROPERTY is order-independent; shared SB helper).
    g_codes, n_groups = _rk_level_codes(columns[gname])
    b_codes, _ = _rk_level_codes(columns[byname])
    _brm_group_strata(g_codes, b_codes, n_groups, gname, byname)
    margins = _RKRanefMargin[]
    slices = Tuple{Symbol,Vector{Int}}[]
    _rk_bucket_margins!(margins, slices, context, targets, id, columns,
        taken, derived, "`gr(...; by=...)` random effect")
    isempty(margins) && return nothing
    # SB mirror: stratified blocks are ALWAYS correlated (K = 1 takes the
    # vacuous per-stratum 1x1-LKJ route — never the scalar geometries).
    sym = _rk_gr_block_symbol(gname, byname)
    grouping = _RKRanefGrouping(:gr, (gname,), nothing, true, byname)
    _RKRanefBucket(id, sym, :correlated, margins, slices, 1.0,
        _rk_ranef_bucket_label(id, sym), grouping)
end

Base.@nospecializeinfer function _rk_plan_ranef_buckets(@nospecialize(brmi::BRMI), context,
        predictor_order::Vector{Symbol},
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol},
        derived::Vector{_RKDerivedSpec})
    prefix = "RK backend"
    buckets = _RKRanefBucket[]
    lookup = Dict{Tuple{Symbol,Symbol,Union{Nothing,Symbol}},
        Union{_RKRanefBucket,Nothing}}()
    declarations = _rk_block_declarations(brmi, context, predictor_order)
    specs = ranef_effect_priors(brmi)
    isempty(declarations) && isempty(specs) && return buckets, lookup
    for d in declarations
        what = "predictor `$(d.predictor)` random effect"
        d.uncorrelated && error(
            "$prefix: $what with `||` is not in the draws regime " *
            "(admitted: `(effects | group)`, `(effects | ID | group)`, " *
            "`(effects | mm(...))`, `(effects | gr(...; by=...))`)")
        if d.descriptor isa MultiMembershipTerm
            what_mm = "predictor `$(d.predictor)` `mm(...)` random effect"
            _rk_gate_ranef_r2d2!(brmi, d.predictor, what_mm)
        elseif d.descriptor isa Tuple
            what_gr = "predictor `$(d.predictor)` `gr(...; by=...)` " *
                "random effect"
            _rk_gate_ranef_r2d2!(brmi, d.predictor, what_gr)
        end
        isempty(d.effects) && error(
            "$prefix: $what has no terms after dropping `0` (mirrors SB)")
    end
    plain_keys = Tuple{Symbol,Symbol}[]
    plain_decls = Dict{Tuple{Symbol,Symbol},Any}()
    id_keys = Tuple{Symbol,Symbol}[]
    id_decls = Dict{Tuple{Symbol,Symbol},Vector{Any}}()
    id_groups = Dict{Symbol,Symbol}()
    plain_ids = Set{Symbol}()
    mm_keys = Tuple{Symbol,Symbol}[]
    mm_decls = Dict{Tuple{Symbol,Symbol},Any}()
    gr_keys = Tuple{Symbol,Symbol}[]
    gr_decls = Dict{Tuple{Symbol,Symbol},Any}()
    gr_id_keys = Tuple{Symbol,Symbol}[]
    gr_id_decls = Dict{Tuple{Symbol,Symbol},Vector{Any}}()
    mm_id_keys = Tuple{Symbol,Symbol}[]
    mm_id_decls = Dict{Tuple{Symbol,Symbol},Vector{Any}}()
    for d in declarations
        desc = d.descriptor
        if desc isa MultiMembershipTerm
            # r2d2-gated above; one bucket per (target, block), or one per
            # `|ID|` shared by every predictor naming it over the same call.
            sym = _rk_mm_block_symbol(desc)
            if d.id !== nothing
                haskey(id_groups, d.id) && (d.id in plain_ids || id_groups[d.id] != sym) && error(
                    "$prefix: `|$(d.id)|` sees conflicting grouping factors " *
                    "(`$(id_groups[d.id])` vs `$sym`) (mirrors SB)")
                id_groups[d.id] = sym
                key = (d.id, sym)
                haskey(mm_id_decls, key) || push!(mm_id_keys, key)
                push!(get!(mm_id_decls, key, Any[]), d)
                continue
            end
            key = (d.predictor, sym)
            haskey(mm_decls, key) && error(
                "$prefix: predictor `$(d.predictor)` repeats " *
                "multi-membership block `mm($(join(_brm_mm_group_names(desc), ", ")))` " *
                "(mirrors SB: merge the declarations into one block)")
            push!(mm_keys, key)
            mm_decls[key] = d
            continue
        elseif desc isa Tuple
            # r2d2-gated above; one bucket per (target, block), or one per
            # `|ID|` shared by every predictor naming it.
            length(desc) == 2 || error(
                "$prefix: internal: unexpected `gr(...)` descriptor " *
                "arity `$(length(desc))`")
            gcol, bcol = desc
            sym = _rk_gr_block_symbol(name(gcol), name(bcol))
            if d.id !== nothing
                haskey(id_groups, d.id) && (d.id in plain_ids || id_groups[d.id] != sym) && error(
                    "$prefix: `|$(d.id)|` sees conflicting grouping factors " *
                    "(`$(id_groups[d.id])` vs `$sym`) (mirrors SB)")
                id_groups[d.id] = sym
                key = (d.id, sym)
                haskey(gr_id_decls, key) || push!(gr_id_keys, key)
                push!(get!(gr_id_decls, key, Any[]), d)
                continue
            end
            key = (d.predictor, sym)
            haskey(gr_decls, key) && error(
                "$prefix: predictor `$(d.predictor)` repeats " *
                "stratified block `gr($(name(gcol)), by=$(name(bcol)))` " *
                "(mirrors SB: merge the declarations into one block)")
            push!(gr_keys, key)
            gr_decls[key] = d
            continue
        end
        desc isa NamedColumn || error(
            "$prefix: internal: unexpected group descriptor " *
            "`$(typeof(desc))`")
        gcol = desc
        parent(gcol) isa DataColumn || error(
            "$prefix: predictor `$(d.predictor)` group `$(name(gcol))` " *
            "must be a raw data column")
        gname = name(gcol)
        get(context.data, gname, nothing) isa AbstractVector || error(
            "$prefix: predictor `$(d.predictor)` grouping column " *
            "`$gname` must be a vector")
        if isnothing(d.id)
            key = (d.predictor, gname)
            haskey(plain_decls, key) && error(
                "$prefix: predictor `$(d.predictor)` repeats " *
                "random-effect block group `$gname` (mirrors SB: merge " *
                "the declarations into one `(effects | $gname)`)")
            push!(plain_keys, key)
            plain_decls[key] = d
        else
            # One plain `|ID|` over several columns is one block: predictors
            # on different row sets join its levels by label (as SB,
            # `_sb_collect_id_buckets`); a stratified block under the same ID
            # is a different grouping factor.
            haskey(id_groups, d.id) && !(d.id in plain_ids) && error(
                "$prefix: `|$(d.id)|` sees conflicting grouping factors " *
                "(`$(id_groups[d.id])` vs `$gname`) (mirrors SB)")
            push!(plain_ids, d.id)
            key = (d.id, get!(id_groups, d.id, gname))
            prior = get(id_decls, key, Any[])
            for p in prior
                p.predictor === d.predictor && name(p.descriptor) !== gname && error(
                    "$prefix: predictor `$(d.predictor)` groups its `|$(d.id)|` " *
                    "terms by both `$(name(p.descriptor))` and `$gname`; a " *
                    "predictor reads its margins of one block through one " *
                    "grouping column (mirrors SB)")
            end
            haskey(id_decls, key) || push!(id_keys, key)
            push!(get!(id_decls, key, Any[]), d)
        end
    end
    for key in plain_keys
        target, gname = key
        bucket = _rk_lower_ranef_bucket(context, nothing, gname,
            Any[(target, plain_decls[key])], columns, taken, derived)
        # A `nothing` bucket is a fully degenerate plain block: record it
        # so the predictor attaches no gather (vs a missing key, which is
        # an internal error).
        lookup[(target, gname, nothing)] = bucket
        isnothing(bucket) || push!(buckets, bucket)
    end
    inactive = _rk_planned_inactive()
    for key in id_keys
        id, gname = key
        decls = id_decls[key]
        rest = _rk_block_remaining(brmi, context, id, decls, inactive)
        stated = isempty(rest) ? decls : Any[d for d in decls if !(d.predictor in inactive)]
        bucket = _rk_lower_ranef_bucket(context, id, gname,
            Any[(d.predictor, d) for d in stated], columns, taken, derived)
        for d in stated
            lookup[(d.predictor, name(d.descriptor), id)] = bucket
        end
        isnothing(bucket) || push!(buckets, bucket)
        isempty(rest) && continue
        completion = _rk_lower_ranef_bucket(context, id, gname,
            Any[(d.predictor, d) for d in rest], columns, taken, derived)
        (isnothing(bucket) || isnothing(completion)) && error(
            "$prefix: internal: `|$id|` states no margins for one of its roles")
        completion = _rk_bucket_with(completion; label=Symbol(completion.label, :_rest),
            completes=(; active=length(bucket.margins),
                dimension=length(bucket.margins) + length(completion.margins)))
        for d in rest
            lookup[(d.predictor, name(d.descriptor), id)] = completion
        end
        push!(buckets, completion)
    end
    for key in mm_keys
        target, sym = key
        d = mm_decls[key]
        bucket = _rk_lower_ranef_mm_bucket(context, d.descriptor,
            Any[(target, d)], columns, taken, derived)
        # Degenerate blocks record `nothing` like plain ones (no gather).
        lookup[(target, sym, nothing)] = bucket
        isnothing(bucket) || push!(buckets, bucket)
    end
    for key in gr_keys
        target, sym = key
        d = gr_decls[key]
        gcol, bcol = d.descriptor
        bucket = _rk_lower_ranef_gr_bucket(context, gcol, bcol,
            Any[(target, d)], columns, taken, derived)
        lookup[(target, sym, nothing)] = bucket
        isnothing(bucket) || push!(buckets, bucket)
    end
    for key in mm_id_keys
        id, sym = key
        decls = mm_id_decls[key]
        bucket = _rk_lower_ranef_mm_bucket(context, first(decls).descriptor,
            Any[(d.predictor, d) for d in decls], columns, taken, derived; id)
        for d in decls
            lookup[(d.predictor, sym, id)] = bucket
        end
        isnothing(bucket) || push!(buckets, bucket)
    end
    for key in gr_id_keys
        id, sym = key
        decls = gr_id_decls[key]
        gcol, bcol = first(decls).descriptor
        bucket = _rk_lower_ranef_gr_bucket(context, gcol, bcol,
            Any[(d.predictor, d) for d in decls], columns, taken, derived; id)
        for d in decls
            lookup[(d.predictor, sym, id)] = bucket
        end
        isnothing(bucket) || push!(buckets, bucket)
    end
    declared = _sb_collect_id_buckets(context)
    # R2D2 is a variance allocation, never a distribution on an SD. Reuse
    # the allocation/address resolver also used by Stan emission.
    decompositions = if any(s -> s.class === :sd && s.family === r2d2, specs)
        _sb_ranef_r2d2_overrides(brmi, declared,
            _sb_prior_overrides(brmi; term_priors=context.term_priors))
    else
        Dict{Tuple{Symbol,Any},NamedTuple}()
    end
    direct = [s for s in specs if !(s.class === :sd && s.family === r2d2)]
    # Validate addresses against every declared block, including generated IDs
    # for grouping-column addresses. Only fitted buckets consume the overrides.
    # A partially reached block uses its full width K for the exact marginal
    # LKJ(a, eta + (K - a) / 2) and its own scale priors (src/sb_marginal_ranef.jl).
    full = Dict{Tuple{Symbol,Any},Vector{NamedTuple}}(
        key => _sb_id_bucket_margins(b; margin=_sb_ranef_design_margin)
        for (key, b) in declared)
    overrides = _brm_resolve_ranef_effect_overrides(direct, full; prefix)
    whole = isempty(decompositions) ? Set{Symbol}() :
        Set(s.predictor for s in r2d2_priors(brmi))
    for i in eachindex(buckets)
        bucket = buckets[i]
        block_key = bucket.id === nothing ? nothing :
            _sb_matching_id_bucket_key(full, _rk_sb_bucket_key(bucket))
        override = get(overrides, block_key, nothing)
        decomposition = get(decompositions, block_key, nothing)
        all_margins = get(full, block_key, nothing)
        reduced = !isnothing(all_margins) && length(all_margins) > length(bucket.margins)
        override === nothing && decomposition === nothing && !reduced && continue
        positions = reduced ? _brm_ranef_positions(
            _brm_ranef_margin_key.(bucket.margins), _brm_ranef_margin_key.(all_margins),
            "$prefix: shared block `|$(bucket.id)|`") : Int[]
        dist = override === nothing ? nothing : override.dist
        if dist !== nothing
            decomposition === nothing || error(
                "$prefix: `|$(bucket.id)|` is Student-t and also carries an " *
                "`r2d2` decomposition; a derived scale for a Student-t block " *
                "is not implemented")
            bucket.grouping.form === :plain || error(
                "$prefix: `|$(bucket.id)|` is a Student-t random-effect block " *
                "over a `$(bucket.grouping.form)` grouping; only ordinary " *
                "grouping factors have a Student-t emission")
        end
        if decomposition !== nothing
            any(m -> m.predictor in whole, bucket.margins) && error(
                "$prefix: `|$(bucket.id)|` carries both whole-predictor " *
                "`effect(..., :) ~ r2d2(...)` and random-effect " *
                "`sd(...) ~ r2d2(...)` decompositions; choose one " *
                "variance allocation for the block")
            _rk_check_r2d2_margins(bucket.margins, all_margins, decomposition.margins;
                prefix="$prefix: `|$(bucket.id)|`")
        end
        eta = override === nothing ? bucket.lkj_eta : override.lkj_eta
        sd_priors = override === nothing ? bucket.sd_priors : override.sd_prior
        marginal = 0.0
        if reduced
            if bucket.completes === nothing
                marginal = (length(all_margins) - length(bucket.margins)) / 2
                eta += marginal
            else
                # A completion states its margins under the block's own `eta`
                # (`_rk_ast_group_completion!`).
                bucket.completes.dimension == length(all_margins) || error(
                    "$prefix: internal: `|$(bucket.id)|` completes a block of " *
                    "$(bucket.completes.dimension) margins, and declares $(length(all_margins))")
            end
            override === nothing || (sd_priors = sd_priors[positions])
        end
        known_cor = override === nothing ? nothing : override.known_cor
        if _brm_ranef_has_known(override)
            decomposition === nothing || error(
                "$prefix: `|$(bucket.id)|` holds a known scale or correlation " *
                "(`sd(...) = value` / `cor(:, $(bucket.id)) = R`) and also carries " *
                "an `r2d2` decomposition; choose one scale definition for the block")
            bucket.grouping.form === :plain || error(
                "$prefix: `|$(bucket.id)|` holds a known scale or correlation over " *
                "a `$(bucket.grouping.form)` grouping; known values are " *
                "implemented for ordinary grouping factors only")
            # A known scale reaches the program as an input, as a known
            # correlation's factor does (user principle `0ikeidi`): the program
            # stays the same across its values.
            sd_priors = Any[p isa _BRMKnownScale ? _BRMKnownScale(p.value,
                    _rk_mint_generated!(taken, columns,
                        string(bucket.label, "_known_sd_", k))) : p
                for (k, p) in enumerate(sd_priors)]
        end
        bucket.level_cor !== nothing && (dist !== nothing || decomposition !== nothing) &&
            error("$prefix: `|$(bucket.id)|` correlates the levels of " *
                  "`$(bucket.group)` (`gr(...; cor=...)`), and its block is " *
                  (dist !== nothing ? "Student-t" : "an `r2d2` decomposition") *
                  "; that combination is not implemented")
        known = known_cor !== nothing && size(known_cor, 1) >= 2 ? known_cor : nothing
        replacement = _RKRanefBucket(bucket.id, bucket.group, bucket.kind,
            bucket.margins, bucket.slices, eta, bucket.label,
            bucket.grouping, sd_priors, decomposition, dist, known,
            _rk_ranef_eta_input(bucket, override, known_cor, marginal, columns, taken),
            known === nothing ? nothing : _rk_mint_generated!(taken, columns,
                string(bucket.label, "_known_L")),
            bucket.completes, bucket.level_cor)
        buckets[i] = replacement
        for (key, value) in lookup
            value === bucket && (lookup[key] = replacement)
        end
    end
    buckets, lookup
end

# What the program reads for a stated `cor(:, ID) ~ LKJCholesky(K, eta)` (user
# principle `0ikeidi`): the data field by name, plus an omitted response's
# marginal shift, or a generated input holding a literal's number. The default
# law and a known correlation read none.
function _rk_ranef_eta_input(bucket, override, known_cor, marginal, columns, taken)
    # One margin has no correlation to draw, unless it completes a block.
    (override === nothing || known_cor !== nothing || !override.has_cor ||
        (length(bucket.margins) < 2 && bucket.completes === nothing)) && return nothing
    source = override.lkj_eta_source
    source === nothing && return _rk_mint_generated!(taken, columns,
        string(bucket.label, "_lkj_eta"))
    marginal == 0 ? source : Expr(:call, :+, source, marginal)
end

# Offset-only predictors (SB-admitted) carry no coefficient columns,
# so the shared geometry — which requires at least one — cannot build
# them. The empty-column design builds directly instead: the
# fixed-offset vector still materializes and validates its row axis,
# and the prior/r2d2 seam runs unchanged over zero columns (a stated
# effect or r2d2 prior keeps its fail-closed error). A zero-width
# (single-level treatment-coded) factor is coefficient-free too; its
# raw column supplies the row axis.
Base.@nospecializeinfer function _rk_plan_offset_only_predictor(@nospecialize(brmi::BRMI), context, target::Symbol,
        ordinary::Tuple, available, link::Symbol,
        terms::Vector{_RKTermSpec}, derived::Vector{_RKDerivedSpec},
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol})
    prefix = "RK backend"
    isempty(terms) && error(
        "$prefix: internal: predictor `$target` has no term specs")
    raw_sources = [column for term in terms if !_rk_scalar_model_offset(term)
        for column in term.columns
        if haskey(context.data, column)]
    # A lowered expression's operands are dependencies, not its row axis:
    # a plate output has its producer's rows, a gather has its index's rows,
    # and a staged fixed expression is not itself a raw data column.
    axes = [term.options.axis for term in terms
        if haskey(term.options, :axis) && term.options.axis !== nothing &&
            !_rk_scalar_axis(term.options.axis)]
    row_source = !isempty(axes) ? first(axes).source :
        isempty(raw_sources) ? get(context.target_obs, target, nothing) : first(raw_sources)
    isnothing(row_source) && error(
        "$prefix: predictor `$target` has no data column from which to " *
        "determine its row axis")
    data = copy(context.data)
    # A declared model axis can be absent from materialized data. As in the
    # ordinary predictor planner, retain only its extent as geometry metadata.
    isempty(axes) || haskey(data, row_source) ||
        (data[row_source] = Base.OneTo(first(axes).nrows))
    design = _brm_population_design(target, ordinary, data,
        get(context.target_obs, target, nothing);
        required=true, row_source,
        implicit_intercept=target in _brm_threshold_located_predictors(brmi),
        population_columns=(term; cellmeans=false) ->
            _rk_model_population_columns(term; cellmeans, context))
    _rk_check_model_offset_rows(terms, size(design.matrix, 1), target)
    hs_priors = _rk_horseshoe_priors(brmi, design, target, available,
        terms, nothing)
    priors = _rk_population_priors(brmi, design, target, available,
        Set{Symbol}(), terms, derived, nothing,
        Set{Symbol}(p.addressee for p in hs_priors))
    r2d2 = _brm_whole_predictor_r2d2(brmi, design, (); prefix,
        available_predictors=available)
    isnothing(r2d2) || error(
        "$prefix: predictor `$target` `r2d2` decomposes nothing (no " *
        "coefficient columns); drop the `r2d2` statement")
    row_source = _rk_predictor_row_source!(design, context, columns, taken, target)
    _RKPredictorSpec(target, link, terms, target, row_source), priors, nothing, hs_priors
end

# ---- spline smooth terms (s/t2; mirrors `_sb_s_generic`/`_sb_t2_generic`) ----
#
# A `:spline` term carries its thin-layer declaration in `options`:
# `(; id, kind, k)` with `kind in (:tps, :t2)` and `k` an `Int` (`s`)
# or an `(Int, Int)` tuple (`t2`). The thin layer owns every parameter
# (`b_<id>_fixed`, `b_<id>_raw`/`_<block>_raw`, `sd_<id>`) plus the
# materialized `<id>_<block>_<j>` columns: BRM ships raw axes + the
# declaration, and the basis fit stays in-graph host-side (user-GO'd
# in-graph contract, decision `1cj6p76`). One id per smooth occurrence
# (exactly-one-use linkage), minted below with numeric stems on collision.
# One smooth-id domain for every basis-declaring smooth (`s`/`t2`/`hsgp`):
# ids must not collide with each other, user names (`taken`), or raw
# columns — numeric stems on collision.
function _rk_mint_generated!(taken::Set{Symbol},
        columns::Dict{Symbol,AbstractVector}, base::String)
    name = Symbol(base)
    serial = 2
    while name in taken || haskey(columns, name)
        name = Symbol(base * "_" * string(serial))
        serial += 1
    end
    push!(taken, name)
    name
end

function _rk_mint_smooth_id!(taken::Set{Symbol},
        columns::Dict{Symbol,AbstractVector}, base::String)
    _rk_mint_generated!(taken, columns, base)
end

# The smooth-term program as BRM emitted it through 0.2.440: a term named for
# its axes, with a serial on a repeat, and an `hsgp` term's sizes, settings,
# basis fit and length-scale floor as main-block statements of their own. A
# fitted state or checkpoint exported by such a BRM stores that program. A
# replay recognises it by planning and emitting under this switch
# (`_rk_checked_fitted_state`) and then reads its fitted values in the current
# program's form. Nothing else emits that spelling. Every program of it was
# also written in the non-centred bodies, before BRM stated group-level blocks
# and completions as their law (0.2.451), so the switch implies those.
const _RK_LEGACY_SMOOTH_PROGRAM = gensym(:legacy_smooth_program)
_rk_legacy_smooth() = get(task_local_storage(), _RK_LEGACY_SMOOTH_PROGRAM, false)::Bool
_rk_with_legacy_smooth(f) = task_local_storage(_RK_LEGACY_SMOOTH_PROGRAM, true) do
    _rk_with_noncentred_bodies(f)
end

# A stored model can have clamped the reference row as well as the data.
# Keep that choice on the planned term, including inside component calls,
# so later emissions of the same plan still evaluate the fitted model.
const _RK_LEGACY_CLAMPED_ANCHOR = gensym(:legacy_clamped_anchor)

# A member of a component repeated over records names every smooth term as
# SBBRMI names its carrier: for its axes, and for its predictor as well where
# the axes repeat, also where the predictor is that one term. The member's
# coordinates pair with their Stan twin by that spelling
# (`_brm_transport_scoped_pairs!`, src/coordinate_transport.jl).
const _RK_MEMBER_SMOOTH_NAMES = gensym(:member_smooth_names)
_rk_member_smooth_names() = get(task_local_storage(), _RK_MEMBER_SMOOTH_NAMES, false)::Bool
_rk_with_member_smooth_names(f) = task_local_storage(f, _RK_MEMBER_SMOOTH_NAMES, true)

# The name a smooth term (`hsgp`, `s`, `t2`) is drawn under, which prefixes its
# sampled coordinates and its generated inputs.
# - A predictor that is exactly this term draws it under the predictor's own
#   link-scale name `sole` (`season_cos ~ 0 + hsgp(east, north)` is
#   `season_cos ~ brm_hsgp_effect(…)`; `log(err) ~ 0 + s(x)` draws `log_err`),
#   so the program binds the name the declaration binds and needs no
#   `season_cos = …` statement. The name is the predictor's, so only another
#   model value or data column of the link-scale name takes it away. A member
#   of a component repeated over records does not take this branch
#   (`_rk_member_smooth_names`).
# - A term in a sum is named for its axes, `hsgp_east_north`; a repeat over the
#   same axes is named for its predictor as well, `hsgp_<scope>_east_north`,
#   as SBBRMI names its carriers (`_sb_unique_structured_term_names`) and as
#   `mo` terms are named here (`_rk_ast_monotonic_name`). `scope` is the
#   predictor's link-scale name.
function _rk_smooth_term_id!(taken::Set{Symbol}, columns::Dict{Symbol,AbstractVector},
        family::String, axes::String, target::Symbol, sole, scope::String)
    base = string(family, "_", axes)
    _rk_legacy_smooth() && return _rk_note_smooth_id!(_rk_mint_smooth_id!(taken, columns, base))
    if !_rk_member_smooth_names() && sole !== nothing && !haskey(columns, sole) &&
            (sole === target || !(sole in taken))
        push!(taken, sole)
        return _rk_note_smooth_id!(sole)
    end
    name = Symbol(base)
    name in taken || haskey(columns, name) ||
        return _rk_note_smooth_id!(_rk_mint_smooth_id!(taken, columns, base))
    _rk_note_smooth_id!(_rk_mint_smooth_id!(taken, columns, string(family, "_", scope, "_", axes)))
end

# A fitted state of the spelling through 0.2.440 keys the fits the planner
# computes for a smooth term (a coordinate field's level map) by the id that
# spelling gave the term. `_rk_recording_smooth_ids` collects the ids one
# planning mints, in order; `_rk_with_older_smooth_ids` plans with those as the
# terms' older ids, under which a frozen replay then reads the state's fits
# (`_brm_frozen_fit`). Both spellings mint one id per smooth term in the same
# order.
const _RK_SMOOTH_ID_RECORD = gensym(:smooth_id_record)
const _RK_OLDER_SMOOTH_IDS = gensym(:older_smooth_ids)
function _rk_note_smooth_id!(id::Symbol)
    record = get(task_local_storage(), _RK_SMOOTH_ID_RECORD, nothing)
    record === nothing || push!(record, id)
    older = get(task_local_storage(), _RK_OLDER_SMOOTH_IDS, nothing)
    if older !== nothing
        isempty(older.queue) && error("RK data-free replay: internal: the older and " *
            "the current plan mint different numbers of smooth-term ids")
        older.names[id] = popfirst!(older.queue)
    end
    id
end
function _rk_recording_smooth_ids(plan)
    minted = Symbol[]
    result = task_local_storage(plan, _RK_SMOOTH_ID_RECORD, minted)
    result, minted
end
function _rk_with_older_smooth_ids(plan, ids)
    older = (; queue=copy(ids), names=Dict{Symbol,Symbol}())
    result = task_local_storage(plan, _RK_OLDER_SMOOTH_IDS, older)
    isempty(older.queue) || error("RK data-free replay: internal: the older and the " *
        "current plan mint different numbers of smooth-term ids")
    result, older.names
end
# The key a fit is stored under in the state a replay reads.
function _rk_older_fit_key(key)
    older = get(task_local_storage(), _RK_OLDER_SMOOTH_IDS, nothing)
    older === nothing ? key : (key[1], get(older.names, key[2], key[2]))
end

# `sd(...)` smoothing-scale overrides are sequenced: the thin-layer
# spline surface takes default half-normal scales and fails overrides
# closed, so BRM rejects them here with RK attribution instead of
# emitting a default the formula did not ask for.
Base.@nospecializeinfer function _rk_gate_spline_term_priors!(@nospecialize(brmi::BRMI), target::Symbol,
        spline_raw::AbstractVector)
    prefix = "RK backend"
    isempty(spline_raw) && return nothing
    per_target = get(_brm_resolve_term_priors(brmi), target, Dict())
    for t in spline_raw
        key = _brm_prepared_term_key(t)
        isempty(something(_brm_term_override(per_target, t), Dict())) || error(
            "$prefix: predictor `$target` smoothing-scale priors on " *
            "`$key` are out of slice 1 (the thin-layer spline surface " *
            "takes default half-normal scales; `sd(...)` overrides are " *
            "sequenced)")
    end
    nothing
end

function _rk_plan_spline_axis!(axis::Symbol, target::Symbol, head::String,
        data::AbstractDict, columns::Dict{Symbol,AbstractVector})
    prefix = "RK backend"
    raw = get(data, axis, nothing)
    raw isa AbstractVector && eltype(raw) <: Real &&
        !(eltype(raw) <: Bool) &&
        !(raw isa CA.CategoricalVector) || error(
        "$prefix: predictor `$target` `$head` axis `$axis` must be a " *
        "plain numeric vector")
    columns[axis] = raw
    nothing
end

# An axis only `rows=`-masked HSGP terms read is bound as the design holds it,
# `missing` in uncarried rows included, and read through its in-graph values
# (`brm_hsgp_masked_axis`), which every masked term over it shares.
function _rk_plan_masked_axis!(axis::Symbol, raw, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}, derived::Vector{_RKDerivedSpec})
    any(spec -> spec.name === axis, derived) && return nothing
    source = _rk_mint_generated!(taken, columns, string(axis, "_raw"))
    columns[source] = raw
    push!(derived, _RKDerivedSpec(axis,
        Expr(:_rk_data_preparation, :brm_hsgp_masked_axis, source), axis))
    nothing
end

# A spline basis is fitted in-graph to fit-role copies of its axes, so a
# frozen `reprocess` keeps the training basis (`_rk_fit_twin!`).
function _rk_plan_spline_term!(prepared::_BRMPreparedTerm{typeof(s)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol};
        derived::Vector{_RKDerivedSpec}, sole=nothing, scope::String=string(target))
    axis = prepared.source
    _rk_plan_spline_axis!(axis, target, "s", data, columns)
    id = _rk_smooth_term_id!(taken, columns, "s", string(axis), target, sole, scope)
    fit_columns = (_rk_fit_twin!(derived, columns, taken, data, axis),)
    _RKTermSpec(:spline, [axis],
        (; id, kind=:tps, k=prepared.state.fit.k, fit_columns), id, id)
end

function _rk_plan_spline_term!(prepared::_BRMPreparedTerm{typeof(t2)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol};
        derived::Vector{_RKDerivedSpec}, sole=nothing, scope::String=string(target))
    first_axis, second_axis = prepared.source
    _rk_plan_spline_axis!(first_axis, target, "t2", data, columns)
    _rk_plan_spline_axis!(second_axis, target, "t2", data, columns)
    id = _rk_smooth_term_id!(taken, columns, "t2",
        string(first_axis, "_", second_axis), target, sole, scope)
    fit_columns = Tuple(_rk_fit_twin!(derived, columns, taken, data, axis)
        for axis in (first_axis, second_axis))
    # The basis sizes are a fit-role input, so the program spells neither.
    k = prepared.state.fit.k
    k_fit = _rk_fit_input!(derived, columns, taken, Symbol(id, :_k), collect(Int, k))
    _RKTermSpec(:spline, [first_axis, second_axis],
        (; id, kind=:t2, k, k_fit, k_source=get(prepared.state, :k_source, nothing),
         fit_columns), id, id)
end

# ---- exact-GP latent terms (mirrors `_sb_gp`/`_sb_gp_aniso`) ----
#
# A `:gp` term carries its thin-layer names + hyper priors in `options`:
# `(; rho, sigma, z, f, cov, iso, period, jitter, rho_param, sigma_param)`.
# `cov` is `:exp_quad` or `:periodic` (1d-iso, Stan `gp_periodic_cov`
# verbatim); `period` is the positive formula constant for `:periodic`
# and `nothing` otherwise. The hypers are
# `_RKSampledParameter`s emitted by the AST preamble (before the predictor
# affine that uses `f`), NOT entries of `plan.parameters` — the parameters
# loop emits after predictors, which would violate topo order. The AST is
# the sole emission path; overlap alpha-renames and GP composes with it
# (preamble names never collide with the affine).

function _rk_mint_gp_stem!(taken::Set{Symbol},
        columns::Dict{Symbol,AbstractVector})
    stem = ""
    names(stem) = (Symbol(:rho_gp, stem), Symbol(:sigma_gp, stem),
                   Symbol(:z_gp, stem), Symbol(:f_gp, stem))
    while any(nm -> nm in taken || haskey(columns, nm), names(stem))
        stem = stem == "" ? "2" : string(parse(Int, stem) + 1)
    end
    for nm in names(stem)
        push!(taken, nm)
    end
    stem
end

const _RK_GP_HYPER_ADMITTED = "LogNormal, InverseGamma, Gamma, Exponential, " *
    "or zero-location Normal"

# A term hyperparameter's RK declaration: `sampled(prior)`'s sampled
# parameter, or the known value itself when `=` on its address holds it there
# (`length_scale(lp, gp(x)) = value`); the term block then binds it as a
# constant (`_rk_ast_hyper_statement`).
_rk_term_parameter(sampled, prior) = sampled(prior)
_rk_term_parameter(_sampled, known::_BRMKnownTermValue) = known
# Set to an expression over model values: the block assigns it (`_rk_ast_param_law`).
_rk_term_parameter(_sampled, derived::_BRMDerivedTermValue) = derived

# A literal-only term prior takes a numeric data scalar at its number, for its
# support checks, as a population prior does: `sd(:, gp(x)) ~ Exponential(scale)`.
_rk_literal_prior_args(prior) = map(arg -> something(_brm_effect_number(arg), arg), getargs(prior))

# How the program spells such an argument, once its number passed those checks:
# a data scalar by name, so one program serves every value (user principle
# `0ikeidi`); anything else at its number.
_rk_effect_spelling(arg, value) = _rk_effect_spelling(arg, value, _brm_effect_number(arg))
_rk_effect_spelling(arg, value, ::Nothing) = value
_rk_effect_spelling(arg::NamedColumn, value, ::Real) =
    parent(arg) isa DataColumn ? name(arg) : value
_rk_effect_spelling(_arg, value, ::Real) = value
_rk_effect_spellings(prior, values) = map(_rk_effect_spelling, Tuple(getargs(prior)), values)

function _rk_gp_hyper_prior(prior, role::String, target::Symbol, axis::Symbol;
                            term::String="gp")
    prefix = "RK backend"
    where = "predictor `$target` `$term($axis)` $role"
    prior isa ExprColumn || error(
        "$prefix: $where prior is not a distribution call")
    f = getf(prior)
    f isa Type || error(
        "$prefix: $where prior is out of slice 1 (admitted: " *
        "$_RK_GP_HYPER_ADMITTED)")
    name = nameof(f)
    isempty(getkwargs(prior)) || error(
        "$prefix: $where prior cannot have keywords in slice 1")
    args = _rk_literal_prior_args(prior)
    if name === :Normal
        length(args) == 2 || error(
            "$prefix: $where prior `Normal` needs 2 " *
            "arguments, got $(length(args))")
        location, scale = args
        location isa Number && location == 0 || error(
            "$prefix: $where `Normal` prior must have " *
            "location 0 in slice 1 (a positive scale takes a half-Normal)")
        scale isa Number && isfinite(Float64(scale)) || error(
            "$prefix: $where prior hyperparameters must be " *
            "finite literals")
        return (:Normal, (0.0, _rk_effect_spelling(getargs(prior)[2], Float64(scale))),
            :positive)
    end
    (name === :LogNormal || name === :InverseGamma || name === :Gamma ||
        name === :Exponential) || error(
        "$prefix: $where prior `$name` is out of slice 1 " *
        "(admitted: $_RK_GP_HYPER_ADMITTED)")
    expected = _RK_SLICE1_PRIOR_ARITY[name]
    length(args) == expected || error(
        "$prefix: $where prior `$name` needs $expected " *
        "argument(s), got $(length(args))")
    resolved = map(args) do arg
        arg isa Number && isfinite(Float64(arg)) || error(
            "$prefix: $where prior hyperparameters must be " *
            "finite literals")
        Float64(arg)
    end
    (name, _rk_effect_spellings(prior, Tuple(resolved)), nothing)
end

# ---- areal fields (car; mirrors `_sb_car_icar` / `_sb_car_bym2`) ----
#
# A `:car` term carries the fitted graph as generated data columns (edge ends
# over the structured areas, each area's `phi` position or an island's padding
# slot, the start and size of each connected component's `phi` segment, its
# BYM2 weight), so every graph of one declaration is one program, and the
# area labels, which the program maps to graph positions in-graph, so a frozen
# replay of new rows reuses the graph unchanged. The block's scale (and BYM2 mixing
# share) priors follow the SB defaults: `sigma ~ restricted(Normal(0, 1), 0, Inf)`
# (the kernel SB's `lower=0` declaration keeps), `rho ~ Beta(0.5, 0.5)`.
function _rk_car_mixing_prior(prior, target::Symbol, area::Symbol)
    prefix = "RK backend"
    where = "predictor `$target` `car($area)` mixing share"
    prior isa ExprColumn && getf(prior) isa Type || error(
        "$prefix: $where prior is not a distribution call")
    name = nameof(getf(prior))
    name in (:Beta, :Uniform) || error(
        "$prefix: $where prior `$name` is out of slice 1 (admitted: Beta, Uniform)")
    isempty(getkwargs(prior)) || error(
        "$prefix: $where prior cannot have keywords in slice 1")
    args = _rk_literal_prior_args(prior)
    length(args) == 2 && all(a -> a isa Number && isfinite(Float64(a)), args) || error(
        "$prefix: $where prior `$name` needs two finite literal arguments")
    lo, hi = Float64.(args)
    name === :Uniform && !(0 <= lo < hi <= 1) && error(
        "$prefix: $where prior `Uniform($lo, $hi)` must stay inside [0, 1]")
    (name, _rk_effect_spellings(prior, (lo, hi)), nothing)
end

function _rk_plan_car_term!(prepared::_BRMPreparedTerm{typeof(car)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol})
    state = prepared.state
    source = prepared.source
    stem = "car_$(target)_$(source)"
    column(field, value) = begin
        name = _rk_mint_generated!(taken, columns, string(stem, "_", field))
        columns[name] = value
        name
    end
    # Rows find their area among the graph's normalised labels (an `Int` area
    # read as `Float64` codes still finds its node): the raw column when its
    # labels already are those, otherwise a normalised copy.
    raw = data[source]
    labels = _brm_car_labels(raw, "area")
    area = if all(isequal.(labels, raw)) && get(columns, source, raw) === raw
        columns[source] = raw
        source
    else
        column(:area_labels, labels)
    end
    # Each row's position is looked up among the node labels, data the graph
    # reads whole (as a literal they would cost a compile per lowering).
    graph = (; node_labels=column(:nodes, collect(state.nodes)),
        node1=column(:node1, state.node1), node2=column(:node2, state.node2),
        # an island reads the padding slot `n_struct + 1`, which holds zero
        struct_pos=column(:struct_pos,
            [k == 0 ? state.n_struct + 1 : k for k in state.struct_idx]),
        # component c is `phi[comp_start[c] .+ (0:comp_size[c]-1)]`; the program
        # reads both as data, so the graph's sizes are inputs (principle `0ikeidi`)
        comp_start=column(:comp_start, collect(Int, state.comp_start)),
        comp_size=column(:comp_size, collect(Int, state.comp_size)),
        inv_scale=column(:inv_scale, state.inv_scale),
        is_struct=column(:is_struct, Float64.(state.struct_idx .> 0)))
    # A scaled ICAR field gives each island its own `theta`: an area reads its
    # island's slot, any other area the zero padding slot `n_island + 1`, and
    # `theta`'s length is the length of a data vector, the islands' positions.
    islands = _brm_car_scaled_icar(state) ? (; island_pos=column(:island_pos,
            [k == 0 ? state.n_island + 1 : k for k in state.island_idx]),
        island_nodes=column(:island_nodes, findall(iszero, state.struct_idx))) : (;)
    value = _rk_mint_generated!(taken, columns, stem)
    sigma_param = state.sd_prior
    rho_param = state.type === :bym2 ?
        _rk_term_parameter(prior -> _RKSampledParameter(:rho,
            _rk_car_mixing_prior(prior, target, source)..., :rho), state.mixing_prior) :
        nothing
    _RKTermSpec(:car, Symbol[],
        (; value, area, source, type=state.type, state.scaled, n_struct=state.n_struct,
         n_island=state.n_island, island_areas=findall(iszero, state.struct_idx),
         nodes=state.nodes,
         components=Tuple(zip(state.comp_start, state.comp_size)),
         graph..., islands..., inputs=(graph.node_labels, graph.node1, graph.node2,
                           graph.struct_pos, graph.comp_start, graph.comp_size,
                           graph.inv_scale, graph.is_struct, values(islands)...),
         sigma_param, rho_param),
        value, value)
end

# ---- grouped stationary AR(1) walks (cdar; mirrors `_sb_cdar`) ----
#
# A `:cdar` term carries the fit-role inputs of its group and step columns,
# whose sorted levels the program computes (`brm_fit_levels`) and looks each
# row's group and step up in, and, unless the levels are independent (no `cor`,
# or `cor = I`), the flattened Cholesky factor of `cor` as a generated column.
# The Julia-side levels and steps stay on the term for the coordinate record.
# The priors follow the SB declarations: the marginal SD `sigma` keeps its
# `lower=0` kernel
# (`restricted(Normal(0, s), 0, Inf)`), the persistence `rho` its
# `lower=0, upper=1` one. A frozen replay keeps the fitted grid: its rows read
# the fitted walk at their own group and step (`_brm_walk_grid`).
function _rk_cdar_rho_prior(prior, target::Symbol, source::Symbol)
    prefix = "RK backend"
    where = "predictor `$target` `cdar($source)` persistence"
    prior isa ExprColumn && getf(prior) isa Type || error(
        "$prefix: $where prior is not a distribution call")
    name = nameof(getf(prior))
    name in (:Normal, :Beta, :Uniform) || error(
        "$prefix: $where prior `$name` is out of slice 1 (admitted: Normal, Beta, Uniform)")
    isempty(getkwargs(prior)) || error(
        "$prefix: $where prior cannot have keywords in slice 1")
    args = _rk_literal_prior_args(prior)
    length(args) == 2 && all(a -> a isa Number && isfinite(Float64(a)), args) || error(
        "$prefix: $where prior `$name` needs two finite literal arguments")
    a, b = Float64.(args)
    # SB declares `rho` on [0, 1] beside the plain kernel
    name === :Normal && return (:Normal, _rk_effect_spellings(prior, (a, b)),
        (:restricted, 0.0, 1.0))
    name === :Uniform && !(0 <= a < b <= 1) && error(
        "$prefix: $where prior `Uniform($a, $b)` must stay inside [0, 1]")
    (name, _rk_effect_spellings(prior, (a, b)), nothing)
end

# P and W are the lengths of the fitted levels, so every dataset of one
# declaration is one program (user principle `0ikeidi`).
function _rk_plan_cdar_term!(prepared::_BRMPreparedTerm{typeof(cdar)},
        target::Symbol, data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}; derived::Vector{_RKDerivedSpec})
    state = prepared.state
    source, group = prepared.source
    for name in (source, group)
        columns[name] = get(columns, name, data[name])
    end
    stem = "cdar_$(target)_$(source)"
    # independent levels (no `cor`, `cor = I`, or a dense identity) couple no
    # groups: the walk reads its innovations as they are
    factor = if isnothing(state.L) || state.L == LinearAlgebra.I
        nothing
    else
        name = _rk_mint_generated!(taken, columns, string(stem, "_L"))
        columns[name] = vec(state.L)
        name
    end
    value = _rk_mint_generated!(taken, columns, stem)
    sigma_param = state.sd_prior
    rho_param = _rk_term_parameter(state.ar_prior) do prior
        _RKSampledParameter(:rho, _rk_cdar_rho_prior(prior, target, source)..., :rho)
    end
    _RKTermSpec(:cdar, Symbol[],
        (; value, source, group, levels=state.groups, steps=state.steps,
         n_groups=state.n_groups, n_steps=state.n_steps,
         group_fit=_rk_fit_twin!(derived, columns, taken, data, group),
         step_fit=_rk_fit_twin!(derived, columns, taken, data, source),
         factor, L=state.L, inputs=Tuple(n for n in (factor,) if n !== nothing),
         sigma_param, rho_param),
        value, value)
end

# ---- single-path random walks (rw; mirrors `_sb_rw1`, `_sb_rw2`, `_sb_rw_sum`) ----
#
# An `:rw` term carries the fit-role input of its time column, whose sorted
# levels the program computes (`brm_fit_levels`) and looks each row's step up in,
# so the number of steps is an input (user principle `0ikeidi`). `order` and
# `sum_to_zero` select the law, as on SB; the scale keeps SB's `lower=0` kernel
# (`restricted(Normal(0, s), 0, Inf)`). A frozen replay keeps the fitted steps, as
# for `cdar` (`_brm_walk_grid`).
function _rk_plan_rw_term!(prepared::_BRMPreparedTerm{typeof(rw)},
        target::Symbol, data::AbstractDict, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}; derived::Vector{_RKDerivedSpec})
    state = prepared.state
    source = prepared.source
    columns[source] = get(columns, source, data[source])
    value = _rk_mint_generated!(taken, columns, "rw_$(target)_$(source)")
    # Keep the authored law for the common positive-scale emitter, which
    # preserves declaration bounds and normalized truncation separately.
    sigma_param = state.sd_prior
    _RKTermSpec(:rw, Symbol[],
        (; value, source, steps=state.steps, n_steps=state.n_steps, order=state.order,
         sum_to_zero=state.sum_to_zero,
         step_fit=_rk_fit_twin!(derived, columns, taken, data, source),
         inputs=(), sigma_param),
        value, value)
end

function _rk_plan_gp_term!(prepared::_BRMPreparedTerm{typeof(gp)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol})
    prefix = "RK backend"
    state = prepared.state
    (state.cov === :exp_quad || state.cov === :periodic) || error(
        "$prefix: predictor `$target` `gp(...; cov=$(repr(state.cov)))` " *
        "is out of slice 1 (the thin-layer surface is exp_quad + " *
        "1d-iso periodic)")
    for axis in prepared.source
        _rk_plan_spline_axis!(axis, target, "gp", data, columns)
    end
    axis = first(prepared.source)
    stem = _rk_mint_gp_stem!(taken, columns)
    rho = Symbol(:rho_gp, stem)
    sigma = Symbol(:sigma_gp, stem)
    z = Symbol(:z_gp, stem)
    f = Symbol(:f_gp, stem)
    rho_param = _rk_term_parameter(state.rho_prior) do prior
        _RKSampledParameter(rho, _rk_gp_hyper_prior(
            prior, "length-scale", target, axis)..., rho)
    end
    sigma_param = _rk_term_parameter(state.sigma_prior) do prior
        _RKSampledParameter(sigma, _rk_gp_hyper_prior(
            prior, "marginal-scale", target, axis)..., sigma)
    end
    _RKTermSpec(:gp, collect(prepared.source),
        (; rho, sigma, z, f, cov=state.cov, iso=state.iso,
         period=state.cov === :periodic ? Float64(state.period) : nothing,
         jitter=Float64(state.jitter), rho_param, sigma_param),
        f, f)
end

# ---- HSGP smooth terms (mirrors `_sb_hsgp`/`_sb_hsgp_aniso`) ----
#
# A `:hsgp` term carries its thin-layer declaration in `options`:
# `(; id, k, c, iso)` with `k`/`c` scalars (one axis) or per-axis
# tuples (variadic axes), normalized from the prepared state's
# per-axis tuples — or `(; id, k, cov=:periodic, period)` for the
# periodic cosine/sine basis (single axis; no `c`/`iso`, mirroring
# SB's `_sb_hsgp_periodic_term!` refusal set). The thin layer owns
# every parameter (`beta_raw_<id>`, `rho_<id>`/`rho_<id>_1..d`,
# `sigma_<id>`) and evaluates the basis in-graph from its axes — raw data
# columns or, with a fixed `domain=`, model-derived values read by name —
# including `orthogonal_to=:linear`: BRM ships the recipe, never
# materialized `PHI`/`omega2` (user-GO'd in-graph contract, decision
# `02e64eo`). One id per smooth occurrence (exactly-one-use linkage),
# minted with numeric stems on collision.

# Periodic HSGP admits exactly the SB spelling
# (`_sb_hsgp_periodic_term!`): `c`/`domain`/`orthogonal_to`/`by` are
# meaningless on the cosine/sine basis and refused here with RK
# attribution. Preparation already refuses `by=` and partial centering
# for periodic, but it silently ignores `c`/`domain`/`orthogonal_to`,
# so the raw-kw gate — which runs before geometry preparation — is the
# only loud site for those three.
function _rk_gate_hsgp_periodic_kw!(target::Symbol, hsgp_raw::AbstractVector)
    prefix = "RK backend"
    for t in hsgp_raw
        kw = getkwargs(t)
        get(kw, :cov, :exp_quad) === :periodic || continue
        for key in (:c, :domain, :orthogonal_to, :by)
            haskey(kw, key) && error(
                "$prefix: predictor `$target` `hsgp(...; cov=:periodic)` " *
                "does not accept `$key=`: the periodic cosine/sine basis " *
                "has no boundary factor and needs no domain, and its " *
                "grouped/projected spellings are not implemented")
        end
    end
    nothing
end

function _rk_hsgp_level_inputs!(plans, by, data, columns, taken, derived, id)
    names = _brm_hyper_columns(plans)
    isempty(names) && return (;)
    levels, group = by.levels, by.source
    fitted = _brm_frozen_replay()
    inputs = Dict{Symbol,Symbol}()
    tables = Dict{Symbol,Vector{Float64}}()
    for column in names
        # A fitted-state replay has no training rows. Export the same
        # level table used by a replay from a live fit.
        prior = if fitted !== nothing
            _brm_frozen_fit(fitted, (Symbol(:hsgp_level_, group), column)) do
                training = fitted.training
                labels = _brm_fit_levels(training[group])
                idx = _brm_apply_levels(labels, training[group])
                values = _brm_hyper_level_values(column, training[column], group, labels, idx)
                (; levels=labels, values)
            end
        end
        values = _brm_hyper_level_values(column, data[column], group, levels, by.idx;
            fitted=prior)
        tables[column] = values
        inputs[column] = _rk_fit_input!(derived, columns, taken,
            Symbol(id, :_level_, column), values)
    end
    (; hyper_inputs=inputs, hyper_tables=tables)
end

function _rk_plan_hsgp_term!(prepared::_BRMPreparedTerm{typeof(hsgp)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol}; hyper_plans=(),
        rho_stated=false, sigma_stated=false, derived::Vector{_RKDerivedSpec},
        masked_axes::AbstractDict=Dict{Symbol,Any}(), sole=nothing,
        scope::String=string(target))
    prefix = "RK backend"
    state = prepared.state
    state.cov === :space_periodic &&
        return _rk_plan_space_periodic_hsgp_term!(
            prepared, target, data, columns, taken; derived,
            hyper_plans, rho_stated, sigma_stated)
    # A model-derived axis (an assignment or predictor value) is read by
    # name from the emitted graph; preparation already requires its fixed
    # `domain=`, one isotropic exp-quad axis and no `by=`/partial centering.
    # Hyper-predictors on it are refused exactly as SB refuses them.
    state.latent && !isempty(hyper_plans) && error(
        "$prefix: hyper-predictors on a model-derived `hsgp(...)` axis " *
        "are not supported")
    state.cov === :exp_quad || state.cov === :periodic || _brm_hsgp_matern(state.cov) ||
        error("$prefix: predictor `$target` `hsgp(...; cov=$(repr(state.cov)))` " *
              "is out of slice 1 (the thin-layer surface is exp_quad, periodic " *
              "and the Matérn kernels)")
    # A Matérn term postdates the smooth-program spelling through 0.2.440, so no
    # stored program of that spelling holds one; nor does a kernel chosen by data.
    choice = get(state, :choice, nothing)
    cyclic = _brm_hsgp_cyclic(choice)
    (_brm_hsgp_matern(state.cov) || choice !== nothing) && _rk_legacy_smooth() && error(
        "$prefix: predictor `$target` `hsgp(...; cov=$(choice === nothing ?
            repr(state.cov) : "cov_by(…)"))` has " *
        "no program in the smooth-term spelling through BRM 0.2.440")
    cyclic && !isempty(hyper_plans) && error(
        "$prefix: predictor `$target` `hsgp(...; cov = cov_by(…))` lists " *
        "`:periodic`, whose term takes no hyper-predictors")
    if state.cov === :periodic && !cyclic
        (state.iso && length(prepared.source) == 1) || error(
            "$prefix: predictor `$target` periodic `hsgp(...)` needs one " *
            "isotropic axis (the thin-layer periodic surface is 1D isotropic)")
    end
    any(!iszero, state.centeredness) && error(
        "$prefix: predictor `$target` partially-centered `hsgp(...)` " *
        "is out of slice 1 (the thin-layer surface is non-centered; " *
        "partial centering is sequenced)")
    # The periodic prepared state carries no `orthogonal` field (the
    # raw-kw gate above refuses `orthogonal_to=` for periodic first).
    orthogonal = get(state, :orthogonal, nothing)
    axes = Tuple(prepared.source)
    at = get(state, :at, nothing)
    multiply = get(state, :multiply, nothing)
    if at !== nothing
        # The field axes stay on their own table; only the finished field is
        # read on the observation table. This preserves per-field centring.
        columns[at.source] = data[at.source]
    end
    multiply === nothing || (columns[multiply.source] = data[multiply.source])
    for axis in axes
        state.latent && continue
        _rk_plan_spline_axis!(axis, target, "hsgp", data, columns)
        haskey(masked_axes, axis) &&
            _rk_plan_masked_axis!(axis, masked_axes[axis], columns, taken, derived)
    end
    id = _rk_smooth_term_id!(taken, columns, "hsgp", join(string.(axes), "_"), target,
        sole, scope)
    # `length_scale_floor` in the length-scale prior reads the floor as a prior
    # argument, so the declaration needs no separate truncation (decision 1fk9b29).
    rho_floor_named = _brm_has_floor_marker(state.rho_prior)
    for (hyper, prior) in ((:length_scale, state.rho_prior), (:sd, state.sigma_prior))
        _brm_is_assigned_term_value(prior) && any(p -> p.hyper === hyper, hyper_plans) && error(
            "$prefix: predictor `$target` sets the `hsgp(...)` $hyper to " *
            "$prior, but a `log($hyper(...)) ~ <formula>` " *
            "hyper-predictor predicts it; keep one of the two statements")
    end
    rho_floor_named && any(p -> p.hyper === :length_scale, hyper_plans) && error(
        "$prefix: predictor `$target` uses `length_scale_floor` in a " *
        "hyper-predicted length scale's prior, which is its log-scale " *
        "intercept; the floor already binds per group")
    # A `rows=` mask is a graph value over its bound column, like a grouped
    # term's level index.
    rows = get(state, :rows, nothing)
    mask = if isnothing(rows)
        nothing
    else
        name = _rk_mint_generated!(taken, columns, string(id, "_rows"))
        columns[name] = Float64.(rows.mask)
        source = rows.source
        raw = data[source]
        if haskey(columns, source) && columns[source] !== raw
            source = _rk_mint_generated!(taken, columns, string(id, "_rows_source"))
        end
        columns[source] = raw
        push!(derived, _RKDerivedSpec(name,
            Expr(:_rk_data_preparation, :brm_hsgp_row_mask, source), name))
        name
    end
    # An automatic exp-quad basis interval, an `orthogonal_to=` projection and
    # the training range `extrapolate=:clamp` holds the curve at are fitted
    # in-graph to fit-role copies of the axes and of the `rows=` mask, so a
    # frozen `reprocess` keeps the training fits while the basis reads the new
    # rows. The spelling through 0.2.440 held no range for a fixed domain; its
    # programs are written as they were stored.
    fit_axes, fit_mask = nothing, nothing
    clamped = get(state, :extrapolate, :error) === :clamp && !_rk_legacy_smooth()
    if !state.latent && (state.cov !== :periodic || cyclic) &&
            (!state.explicit_domain || orthogonal !== nothing || clamped)
        fit_axes = Tuple(_rk_fit_twin!(derived, columns, taken, data, axis)
            for axis in axes)
        if mask !== nothing
            fit_rows = _brm_hsgp_row_mask(
                _brm_fit_input_source(rows.source, data[rows.source]),
                length(columns[first(fit_axes)]), rows.source)
            fit_mask = _rk_fit_input!(derived, columns, taken, mask, Float64.(fit_rows))
        end
    end
    projection_groups = get(state, :projection_groups, ())
    projection_sources = map(projection_groups) do g
        source, raw = g.source, data[g.source]
        if haskey(columns, source) && columns[source] !== raw
            source = _rk_mint_generated!(taken, columns, string(id, "_projection_", source))
        end
        columns[source] = raw
        source
    end
    projection_fit_sources = map(g ->
        _rk_fit_twin!(derived, columns, taken, data, g.source), projection_groups)
    # A default floor the data can move from zero (a data `k`, which may be 0
    # or 1, or a kernel chosen by data) is always emitted, so one program serves
    # every value; a literal single-function basis has none, and a stated
    # length-scale prior replaces the floor.
    floor_moves = (choice !== nothing || get(state, :k_data, false)) &&
        get(state, :rho_floor_default, false)
    # A basis that may have no function (`k = 0`, or `k` from data, which may be
    # 0) is built by graphs that admit one; every other keeps its graphs.
    empty_basis = get(state, :k_data, false) || any(iszero, state.K)
    common = (; rho_prior=state.rho_prior, sigma_prior=state.sigma_prior,
        empty_basis,
        setting_sources=get(state, :setting_sources, nothing),
        rho_truncated=!rho_floor_named && (floor_moves ||
            any(>(0), state.rho_lower isa Real ? (state.rho_lower,) : state.rho_lower)),
        rho_floor_named, anchor=get(state, :anchor, nothing), mask,
        mask_source=isnothing(rows) ? nothing : rows.source,
        hyper_plans, rho_stated, sigma_stated, fit_axes, fit_mask,
        projection_sources, projection_fit_sources,
        extrapolate=get(state, :extrapolate, :error),
        at=at === nothing ? nothing : at.source,
        multiply=multiply === nothing ? nothing : multiply.source)
    if clamped && common.anchor !== nothing &&
            get(task_local_storage(), _RK_LEGACY_CLAMPED_ANCHOR, false)
        common = merge(common, (; clamp_anchor=true))
    end
    # The basis sizes and the numeric settings are inputs of the program, never
    # numbers it spells (user principle `0ikeidi`): `modes` holds each axis's
    # basis count, `settings` each axis's boundary factor `c`, then a fixed
    # domain's center and half-width per axis (`_rk_hsgp_setting_index`), or a
    # periodic term's period. Fit-role inputs: a frozen replay keeps the fit's.
    modes = _rk_fit_input!(derived, columns, taken, Symbol(id, :_modes),
        collect(Int, state.K))
    # The settings are inputs of their own, named for what they hold
    # (`_rk_plan_hsgp_inputs!`). The spelling through 0.2.440 packed them into
    # one `settings` vector, which a replay of it still reads.
    common = merge(common, _rk_legacy_smooth() ?
        (; modes, settings=_rk_fit_input!(derived, columns, taken, Symbol(id, :_settings),
            _rk_hsgp_setting_values(state))) :
        (; modes, inputs=_rk_plan_hsgp_inputs!(derived, columns, taken, id, state)))
    if state.cov === :periodic && !cyclic
        return _RKTermSpec(:hsgp, collect(axes),
            (; id, k=only(state.K), cov=:periodic, period=state.period, common...), id, id)
    end
    k = length(state.K) == 1 ? only(state.K) : state.K
    c = length(state.c) == 1 ? only(state.c) : state.c
    grouped = if state.by === nothing
        (;)
    else
        idx = _rk_mint_generated!(taken, columns, string(id, "_group_index"))
        columns[idx] = state.by.idx
        source = state.by.source
        raw = data[source]
        if haskey(columns, source) && columns[source] !== raw
            source = _rk_mint_generated!(taken, columns, string(id, "_group_source"))
        end
        columns[source] = raw
        level_cor = get(state.by, :level_cor, nothing)
        _brm_check_hyper_level_correlation(level_cor, hyper_plans;
            what="hsgp(...; by=..., cor=...)", prefix="$prefix: predictor `$target`")
        # The term's levels are a fitted value of the grouping's fit-role
        # input (`g_fit_levels = brm_fit_levels(g_fit)`), as a `(… | g)`
        # block's are: the training levels on a frozen replay, the design's
        # when `g` is resampled, so one program serves every design and its
        # weights have one row per level of that set. A coordinate field
        # twins its grouping itself (`_rk_plan_level_coordinates!`).
        level_fit = level_cor isa _BRMMultigroupCoordinates ? (;) :
            (; group_fit_source=_rk_fit_twin!(derived, columns, taken, data, state.by.source))
        # `group_column` is the authored `by` column, which `group_source`
        # renames when that name is taken.
        (; group_index=idx, group_source=source, group_column=state.by.source,
            group_levels=collect(state.by.levels), n_groups=length(state.by.levels),
            _rk_hsgp_level_inputs!(hyper_plans, state.by, data, columns, taken, derived, id)...,
            level_cor, level_fit..., _rk_plan_level_coordinates!(level_cor, data, columns, taken,
                derived; id, source=state.by.source, levels=state.by.levels,
                hyper_plans, orthogonal)...,
            _rk_plan_projection_levels!(orthogonal, state, idx, data, columns, taken,
                                        derived, fit_mask)...)
    end
    # `fits` (each axis's center and half-width) is metadata for design
    # checks (`rk_design_binder`); the emitted basis computes its own.
    _RKTermSpec(:hsgp, collect(axes),
        (; id, k, c, iso=state.iso, fits=state.fits,
            fixed_fits=state.explicit_domain ? state.fits : nothing,
            latent=state.latent, orthogonal, common..., grouped...,
            (choice === nothing ?
                _rk_plan_hsgp_spectrum!(columns, taken, id, state.cov, length(axes)) :
                _rk_plan_hsgp_kernels!(derived, columns, taken, id, choice,
                    length(axes)))...), id, id)
end

# `cov = cov_by(code, K1, …, KK)` (decision 0a7g2lw): one program for every
# code. `kernel_input` is the fit-role input holding the code (a frozen replay
# keeps the fit's) and `spectrum_input` the generated input `kernels`, one column
# per listed kernel: `[nu, c, floor factor, family]` as a Matérn term's
# `spectrum`, then the kernel's family, 1 squared exponential, 2 Matérn and 3
# periodic (`_RK_HSGP_KERNEL_FAMILY`). The program selects the code's column
# (`brm_hsgp_kernel_spectrum`) and weights the basis by that kernel. A
# non-Matérn column holds Matérn 1/2's `nu` and `c`, so each branch the weights
# evaluate is finite; only the selected one enters the term. The listed kernels
# are fixed by the formula, so the table is no fit-role input.
const _RK_HSGP_KERNEL_FAMILY = (; exp_quad=1.0, matern12=2.0, matern32=2.0,
    matern52=2.0, periodic=3.0)
function _rk_plan_hsgp_kernels!(derived, columns, taken, id, choice, d::Integer)
    table = map(choice.kernels) do kernel
        nu = _brm_hsgp_matern(kernel) ? _brm_hsgp_matern_nu(kernel) : 0.5
        Float64[nu, _brm_hsgp_matern_log_constant(nu, d),
            kernel === :periodic ? 1.0 : _brm_hsgp_floor_factor(kernel),
            _RK_HSGP_KERNEL_FAMILY[kernel]]
    end
    (; cov=:cov_by, selection=(; kernels=choice.kernels, code=choice.code,
            selected=_brm_hsgp_selected(choice), cyclic=_brm_hsgp_cyclic(choice)),
       kernel_input=_rk_fit_input!(derived, columns, taken, Symbol(id, :_kernel),
           [choice.code]),
       spectrum_input=_rk_mint_generated!(taken, columns, string(id, "_kernels")),
       spectrum=reduce(hcat, table))
end

# A Matérn term's kernel (decision 0l5dowx): `cov`, and the generated input
# `spectrum_input` holding `spectrum = [nu, c, floor factor]`: its smoothness,
# the log constant of its `d`-dimensional spectral density
# (`_brm_hsgp_matern_log_constant`) and the ratio of its length-scale floor to
# the squared-exponential one (`_brm_hsgp_floor_factor`). They are inputs, so
# the three Matérn kernels share one program (user principle `0ikeidi`); the
# formula fixes them, so they are no fit-role input a replay could refit. A
# squared-exponential term adds nothing, so its spec and program are as before.
function _rk_plan_hsgp_spectrum!(columns, taken, id, cov::Symbol, d::Integer)
    _brm_hsgp_matern(cov) || return (;)
    nu = _brm_hsgp_matern_nu(cov)
    (; cov, spectrum_input=_rk_mint_generated!(taken, columns, string(id, "_spectrum")),
       spectrum=Float64[nu, _brm_hsgp_matern_log_constant(nu, d),
                        _brm_hsgp_floor_factor(cov)])
end

# A term's settings as fit-role inputs, one per kind, each a vector over the
# term's axes: the boundary factors of an automatic domain, the centers and
# half-widths of a fixed one, the anchor of an anchored term; a periodic term's
# period (one element). A kind the term does not have is `nothing`.
function _rk_plan_hsgp_inputs!(derived, columns, taken, id, state)
    input(name, values) = _rk_fit_input!(derived, columns, taken, Symbol(id, :_, name),
        collect(Float64, values))
    anchor = get(state, :anchor, nothing)
    anchor = anchor === nothing ? nothing : input(:anchor, anchor)
    none = (; boundary=nothing, center=nothing, width=nothing, period=nothing, anchor)
    # A `cov_by` that lists `:periodic` reads the period and the sine interval
    # whichever kernel its code selects.
    cyclic = _brm_hsgp_cyclic(get(state, :choice, nothing))
    state.cov === :periodic && !cyclic &&
        return merge(none, (; period=input(:period, (state.period,))))
    cyclic && (none = merge(none, (; period=input(:period, (state.period,)))))
    state.explicit_domain || return merge(none, (; boundary=input(:boundary, state.c)))
    merge(none, (; center=input(:center, first.(state.fits)),
        width=input(:width, last.(state.fits))))
end

# The `settings` input of the spelling through 0.2.440: a periodic term's period, then its anchor;
# otherwise each axis's boundary factor, then each axis's fixed center and
# half-width when its domain is fixed, then each axis's anchor when anchored
# (`_rk_hsgp_boundary`, `_rk_hsgp_fixed_center`, `_rk_hsgp_anchor_value`).
function _rk_hsgp_setting_values(state)
    anchor = something(get(state, :anchor, nothing), ())
    state.cov === :periodic && return Float64[state.period, anchor...]
    Float64[state.c..., (state.explicit_domain ? Iterators.flatten(state.fits) : ())...,
        anchor...]
end

# `orthogonal_to=` on a `by=` term is fitted per level (decision 15hn91t) on
# the level codes of the fit-role rows: a fit-role input holding the training
# rows' codes in the term's fitted levels on a frozen replay, beside the
# group index `index` the term reads. Every level needs a fit row to fit its
# projection on.
_rk_plan_projection_levels!(::Nothing, _state, _index, _data, _columns, _taken,
                            _derived, _fit_mask) = (;)
function _rk_plan_projection_levels!(orthogonal::Symbol, state, index, data, columns,
                                     taken, derived, fit_mask)
    source = state.by.source
    codes = _brm_apply_levels(state.by.levels,
                              _brm_fit_input_source(source, data[source]))
    index_fit = _rk_fit_input!(derived, columns, taken, index, codes)
    frozen = _brm_frozen_replay()
    # A data-free replay binds the exported fit, which no fit-role row computes.
    if frozen === nothing || frozen.fits === nothing
        rows = fit_mask === nothing ? trues(length(codes)) : columns[fit_mask] .> 0
        for (level, label) in enumerate(state.by.levels)
            any(row -> rows[row] && codes[row] == level, eachindex(codes)) || error(
                "RK backend: `hsgp(...; orthogonal_to=$(repr(orthogonal)))` with " *
                "`by=` fits each level's projection on that level's rows, and " *
                "level `$label` has none (every row of it is outside the " *
                "term's `rows=`)")
        end
    end
    (; fit_group_index=index_fit)
end

# A coordinate field reads the window's locations, while its grid is a fitted
# graph value of the training locations. Its shared weights never have a row
# per group. Data-valued free inducing positions are fitted values as well.
_rk_plan_level_coordinates!(_level_cor, data, columns, taken, derived; kwargs...) = (;)
function _rk_plan_level_coordinates!(lc::_BRMMultigroupCoordinates, data, columns,
        taken, derived; id, source, levels, hyper_plans, orthogonal)
    frozen = _brm_frozen_replay()
    if frozen !== nothing && source in frozen.resample
        orthogonal === nothing || error(
            "RK reprocess: resampling `$source` with `orthogonal_to` on a " *
            "coordinate multigroup HSGP needs new per-level projection fits")
        any(p -> !isempty(p.ranefs), hyper_plans) && error(
            "RK reprocess: resampling `$source` with per-level HSGP " *
            "hyperparameter effects has no input for the new levels' effects")
    end
    fit = _rk_multigroup_replay_fit(lc, source, id, data)
    _rk_check_multigroup_replay(fit, levels, lc.coordinates; source)
    for axis in lc.axes
        columns[axis] = data[axis]
    end
    fits_coordinates = isempty(lc.positions) || isnothing(lc.lambda)
    coordinate_fit_columns = fits_coordinates ?
        Tuple(_rk_fit_twin!(derived, columns, taken, data, axis) for axis in lc.axes) : ()
    # Its numbers are inputs, as an hsgp term's `k` and `c` are, so one program
    # serves every setting (user principle `0ikeidi`).
    coordinate_k_fit, coordinate_c_fit = fits_coordinates ?
        (_rk_fit_input!(derived, columns, taken, Symbol(id, :_coordinate_k), [lc.k]),
         _rk_fit_input!(derived, columns, taken, Symbol(id, :_coordinate_c), [lc.c])) :
        (nothing, nothing)
    position_fit_columns = Tuple(isnothing(p.values) ? nothing :
        _rk_fit_twin!(derived, columns, taken, data, p.name) for p in lc.positions)
    position_columns = Tuple(isnothing(input) ? p.name :
        _rk_mint_generated!(taken, columns, string(id, "_position_", j))
        for (j, (p, input)) in enumerate(zip(lc.positions, position_fit_columns)))
    (; coordinate_columns=Tuple(lc.axes), coordinate_fit_columns,
       coordinate_grid=_rk_mint_generated!(taken, columns, string(id, "_coordinate_grid")),
       coordinate_prior=_rk_mint_generated!(taken, columns, string(id, "_coordinate_prior")),
       coordinate_points=_rk_mint_generated!(taken, columns, string(id, "_coordinate_points")),
       coordinate_points_fit=_rk_fit_input!(derived, columns, taken,
           Symbol(id, :_coordinate_points), [lc.n_points]),
       coordinate_k_fit, coordinate_c_fit,
       group_fit_source=_rk_fit_twin!(derived, columns, taken, data, source),
       position_columns, position_fit_columns, multigroup_fit=fit)
end

# ---- AR(1) latent-path terms (mirrors `_sb_ar1`) ----
#
# An `:ar` term carries its thin-layer scan names in `options`:
# `(; state, phi, phi_raw, eps)`. The state is the `@scan` carried
# array, `phi = tanh(phi_raw)` the stationarity map over the sampled
# `phi_raw ~ Normal(0, 1)`, and `eps` the per-step innovation local.
# The thin layer owns the innovations (`_ppl_scan_z_<state>` under a
# `Normal(0, 1)` plate-vector prior) and folds the state through
# RK-core `scan(...)` (`u[1] = eps[1]`,
# `u[t] = phi*u[t-1] + eps[t]` — SB's `ar1_recurse` verbatim); BRM
# ships the time axis (a length probe, as in SB) + the declaration,
# and the path takes a free population beta through the AST's generic
# coef path (`coef .* state`, classified thin-layer-side as a
# `ScanSummandTerm`). Names are SB-deterministic
# (`ar_<predictor>_<time>`): a duplicate `ar` term re-derives the
# names SB's own declarations would collide on, so it fails closed
# exactly as SB does (mo precedent) — never a serialized second
# exchangeable path. The time VALUES never cross (rows are already in
# time order, as in SB); the loop bound is the thin-layer data-length
# name (`T`, which binds `n_obs`).
function _rk_plan_ar_term!(prepared::_BRMPreparedTerm{typeof(ar)},
        target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol})
    prefix = "RK backend"
    source = prepared.source
    raw = get(data, source, nothing)
    raw isa AbstractVector && eltype(raw) <: Real &&
        !(eltype(raw) <: Bool) &&
        !(raw isa CA.CategoricalVector) || error(
        "$prefix: predictor `$target` `ar` time axis `$source` must be a " *
        "plain numeric vector")
    columns[source] = raw
    # SB's emitted Stan column name (`ar_<predictor>_<time>`, `sbimpl.jl`
    # walker): the beta's deterministic address label and scan-state
    # stem. (Explicit `effect(...)` addresses speak SB's `popcoefnames`
    # vocabulary, the un-namespaced `ar_<time>` — see
    # `_rk_gate_ar_effect_priors!`.)
    base = "ar_" * string(target) * "_" * string(source)
    addressee = Symbol(base)
    state, phi, phi_raw, eps = Symbol(base), Symbol(:phi_, base),
        Symbol(:phi_raw_, base), Symbol(:eps_, base)
    for nm in (state, phi, phi_raw, eps)
        (nm in taken || haskey(columns, nm)) && error(
            "$prefix: predictor `$target` `ar` latent name `$nm` is " *
            "already taken — duplicate `ar($source)` terms collide " *
            "exactly as SB's deterministic names do (rename the " *
            "colliding parameter, data column, or term)")
    end
    for nm in (state, phi, phi_raw, eps)
        push!(taken, nm)
    end
    _RKTermSpec(:ar, [source], (; state, phi, phi_raw, eps),
        addressee, addressee)
end

# An `ar` latent path needs a sibling population coefficient: the
# thin-layer surface pairs every scan summand with an intercept or
# coefficient (`mu = a .+ b .* u`) and fails a scan-only predictor
# closed. Gate it here with RK attribution. (Address collisions with
# fellow terms need no separate check: every fellow addressee a
# deterministic `ar_*` name could equal is already in `taken`/bound
# columns when the term plans, so the taken check in
# `_rk_plan_ar_term!` fires first.)
function _rk_gate_ar_sibling!(terms::Vector{_RKTermSpec}, target::Symbol)
    prefix = "RK backend"
    any(t -> t.kind === :ar, terms) || return nothing
    any(t -> t.kind === :intercept || t.kind === :continuous ||
        (t.kind === :factor && !_rk_zero_width_factor(t)), terms) || error(
        "$prefix: predictor `$target` carries an `ar(...)` latent path " *
        "with no sibling population coefficient — the thin-layer scan " *
        "surface pairs every scan summand with an intercept or " *
        "coefficient (`mu = a .+ b .* u`); add an intercept or a " *
        "continuous/factor term")
    nothing
end

# Explicit `effect(...)` addresses on the `ar` latent column are
# sequenced: the shared seam resolves design columns only, so it would
# misreport the (SB-valid) label as "not a population coefficient".
# Reject it here with RK attribution instead. Runs before predictor
# geometry (which invokes the shared seam); labels derive
# syntactically, leniently — malformed terms stay shared prep's error.
# The label is SB's `popcoefnames` vocabulary (`ar_<time>`, WITHOUT
# the predictor namespace the emitted Stan column carries): SB
# resolves `effect(mu, ar_x)` and rejects `effect(mu, ar_mu_x)`
# ("not a population coefficient"), and the RK side matches both —
# the namespaced spelling falls through to the shared seam below.
Base.@nospecializeinfer function _rk_gate_ar_effect_priors!(@nospecialize(brmi::BRMI), target::Symbol,
        ar_raw::AbstractVector)
    prefix = "RK backend"
    isempty(ar_raw) && return nothing
    addresses = Set{Symbol}()
    for t in ar_raw
        t isa ExprColumn || continue
        args = getargs(t)
        length(args) == 1 || continue
        axis = only(args)
        axis isa NamedColumn || continue
        push!(addresses, Symbol(:ar_, name(axis)))
    end
    isempty(addresses) && return nothing
    for spec in effect_priors(brmi)
        spec.coefficient in addresses || continue
        (spec.predictor === _EFFECT_COLON || spec.predictor === target) ||
            continue
        error("$prefix: predictor `$target` explicit priors on the `ar` " *
            "latent column `$(spec.coefficient)` are out of slice 1 " *
            "(address the predictor with `effect($target, :)`, or take " *
            "the Normal(0, 1) default; per-column `effect(...)` " *
            "addresses on latent columns are sequenced)")
    end
    nothing
end

# The `ar` beta's prior: the shared seam resolves design columns only,
# and the latent column is not one — so `:`-wide statements claim this
# cell through the SAME claim engine (tie semantics identical to the
# design cells), defaulting to Normal(0, 1) (SB's `popefs` default).
# Runs after the shared seam (which owns spec validation); explicit
# ar addresses never reach here (gated above).
Base.@nospecializeinfer function _rk_ar_beta_prior(@nospecialize(brmi::BRMI), target::Symbol, addressee::Symbol)
    prefix = "RK backend"
    cell = Ref{Any}(nothing)
    for spec in effect_priors(brmi)
        (spec.predictor === _EFFECT_COLON || spec.predictor === target) ||
            continue
        spec.coefficient === _EFFECT_COLON || continue
        _brm_claim_effect_prior!(() -> cell[], v -> (cell[] = v), spec,
            "`$target`'s `$addressee` column"; prefix)
    end
    held = cell[]
    isnothing(held) && return (:Normal, (0.0, 1.0))
    _rk_materialize_effect_prior(held.expression, target, addressee; prefix)
end

# ---- monotonic terms (mo/mo1; mirrors `_sb_mo`) ----
#
# A `:monotonic` term carries `(; increments, alpha, source)`: the
# increment-simplex vector parameter name (SB's `<mo_c>_simplex_incr`),
# its frozen literal concentration, and the raw ordinal column. A
# `:monotonic_summand` (`mo1`) carries the same and is beta-free
# (self-addressed: no population prior). The thin layer owns the
# simplex geometry + Dirichlet density + level-gather recipe;
# BRM ships the bound `<c>_idx` codes (SB's `<c>_idx`) + the declaration.
# One increments name per monotonic occurrence (exactly-one-use linkage),
# minted with numeric stems on collision. SB suffixes `mo`/`mo1` contrasts
# per occurrence (snag mo-term-in-sever-fe459870), so the same column in two
# predictors plans two independent increments vectors here; only a repeat
# within ONE predictor fails closed in `_rk_gate_monotonic_unique!` (RK mints
# one monotonic label per (predictor, source)). `mo(c)` + `mo1(c)` coexist
# (separate contrasts, separate simplexes — SB-accepted, parity-held).
function _rk_plan_monotonic_core!(head::Symbol,
        prepared::_BRMPreparedTerm, target::Symbol,
        columns::Dict{Symbol,AbstractVector}, taken::Set{Symbol})
    prefix = "RK backend"
    source = prepared.source
    K = length(prepared.state.levels)
    # K=1 degenerates caller-side (`mo` vanishes like SB's dropped column;
    # `mo1` zeros like SB's scalar `0.0` summand), before the simplex prior
    # is even consulted — SB returns before `_sb_mo_prior_plan` too.
    K < 2 && return nothing
    idx_name = Symbol(source, :_idx)
    # SB's unconditional `data[<c>_idx] = idx` overwrite, mirrored: a raw
    # column literally named `<c>_idx` is clobbered in both backends
    # (reproduced garbage, not diverged garbage).
    columns[idx_name] = prepared.state.idx
    alpha = prepared.state.alpha
    if isnothing(alpha)
        constructor = getf(prepared.state.simplex_prior)
        T = _as_distribution_type(constructor)
        if isnothing(T) || !(T <: Dirichlet)
            error("$prefix: predictor `$target` `$head($source)` simplex " *
                "prior is not Dirichlet; slice 1 admits `Dirichlet` " *
                "concentrations only (the thin-layer increments are " *
                "Dirichlet-sampled)")
        end
        error("$prefix: predictor `$target` `$head($source)` Dirichlet " *
            "concentration is not a literal vector; slice 1 admits " *
            "literal concentrations only (sampled/data concentrations " *
            "fail closed thin-layer-side)")
    end
    alpha_vec = collect(Float64, alpha)
    length(alpha_vec) == K - 1 || error(
        "$prefix: internal: `$head($source)` concentration has " *
        "$(length(alpha_vec)) entries for $K levels")
    increments = _rk_mint_generated!(
        taken, columns, string(head, "_", source, "_simplex_incr"))
    # The fitted levels, the concentration and its length are generated inputs, not
    # program text, so one program serves every level count (user principle
    # `0ikeidi`), as a factor's levels are.
    level_input = _rk_mint_generated!(taken, columns, string(head, "_", source, "_levels"))
    alpha_input = _rk_mint_generated!(taken, columns, string(head, "_", source, "_alpha"))
    nincr_input = _rk_mint_generated!(taken, columns, string(head, "_", source, "_nincr"))
    (; source, idx_name, increments, alpha=alpha_vec, level_input, alpha_input,
        nincr_input, levels=collect(prepared.state.levels))
end
_rk_monotonic_options(core) = (; increments=core.increments, alpha=core.alpha,
    level_input=core.level_input, alpha_input=core.alpha_input,
    nincr_input=core.nincr_input, source=core.source, levels=core.levels)

function _rk_plan_mo_term!(prepared::_BRMPreparedTerm{typeof(mo)},
        target::Symbol, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol})
    core = _rk_plan_monotonic_core!(
        :mo, prepared, target, columns, taken)
    # Single-level factor: 0 increments — the free-beta monotonic effect is
    # identically 0, so contribute NO term (SB returns no column: no beta,
    # no `simplex[0]`). A lone `0 + mo(c)` is re-inflated to a zeros offset
    # after the geometry loop (SB's scalar `0.0`, vector-shaped).
    isnothing(core) && return nothing
    _RKTermSpec(:monotonic, [core.idx_name], _rk_monotonic_options(core),
        core.idx_name, Symbol(:mo_, target, :_, core.source))
end

function _rk_plan_mo1_term!(prepared::_BRMPreparedTerm{typeof(mo1)},
        target::Symbol, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol})
    core = _rk_plan_monotonic_core!(
        :mo1, prepared, target, columns, taken)
    label = Symbol(:mo1_, target, :_, prepared.source)
    if isnothing(core)
        # Single-level factor: SB contributes a scalar `0.0` summand. A
        # zeros offset is the vector-shaped twin: it keeps the summand
        # list non-empty with identical values, without a `simplex[0]`.
        zero = _rk_mint_generated!(
            taken, columns, "mo1_$(prepared.source)_zero")
        columns[zero] = zeros(length(prepared.state.idx))
        return _RKTermSpec(:offset, [zero], (; zero_source=prepared.source), zero, Symbol(:offset_, zero))
    end
    _RKTermSpec(:monotonic_summand, [core.idx_name], _rk_monotonic_options(core),
        label, label)
end

# The `mo` free beta is a population coefficient the shared design does not
# materialize (its contrast needs the increment simplex), so the shared seam
# cannot resolve its prior: default Normal(0, 1) (SB's `std_normal()`), with
# whole-predictor `effect(lp, :)` / `effect(:, :)` claims fanning out onto it
# through the shared precedence engine — SB applies `:` to the mo column too
# (verified against emitted Stan). Generated-name `effect(mu, mo_c)` claims
# stay unaddressable (they fail in the shared seam, like generated
# interaction labels): the colon is the mainline spelling.
Base.@nospecializeinfer function _rk_mo_beta_prior(@nospecialize(brmi::BRMI), target::Symbol, addressee::Symbol)
    prefix = "RK backend"
    won = Ref{Any}(nothing)
    for spec in effect_priors(brmi)
        spec.coefficient === _EFFECT_COLON || continue
        spec.predictor === _EFFECT_COLON || spec.predictor === target ||
            continue
        _brm_claim_effect_prior!(() -> won[], v -> (won[] = v), spec,
            "`$target`'s monotonic `$addressee` column"; prefix)
    end
    expression = isnothing(won[]) ? nothing : won[].expression
    family, args = isnothing(expression) ? (:Normal, (0.0, 1.0)) :
        _rk_materialize_effect_prior(expression, target, addressee; prefix)
    _RKPopulationPrior(target, addressee, family, args)
end

# Per-coefficient structured Horseshoe (SB `_sb_horseshoe_overrides`
# mirror): each Horseshoe-addressed population column becomes an
# `_RKHorseshoePrior` with validated literal scales. Runs BEFORE
# `_rk_population_priors` (which skips these addressees) and before
# `_rk_plan_r2d2_prior` (an r2d2 + Horseshoe combination fails closed
# here, ahead of the R2D2 override composition that would otherwise
# misread the Horseshoe cells as Normals).
Base.@nospecializeinfer function _rk_horseshoe_priors(@nospecialize(brmi::BRMI), design, target::Symbol,
        available, terms::Vector{_RKTermSpec},
        r2d2::Union{Nothing,_BRMR2D2Plan}; tolerant_default::Bool=false)
    prefix = "RK backend"
    overrides = _brm_simple_population_effect_overrides(
        brmi, design; prefix, available_predictors=available,
        tolerant_default)
    isnothing(overrides) && return _RKHorseshoePrior[]
    n = length(design.columns)
    length(overrides) == n || error(
        "$prefix: internal effect-prior alignment error: " *
        "$(length(overrides)) priors for $n population columns")
    hs_cells = [i for i in eachindex(overrides)
        if overrides[i] isa ExprColumn &&
            getf(overrides[i]) === Horseshoe]
    isempty(hs_cells) && return _RKHorseshoePrior[]
    isnothing(r2d2) || error(
        "$prefix: predictor `$target` combines " *
        "`effect($target, :) ~ r2d2(...)` with `~ Horseshoe(...)`; one " *
        "predictor takes one structured prior in slice 1 (drop one of them)")
    # The thin flat slice covers intercept/continuous/offset predictors
    # only (every other term kind fails thin-side); gate it here with
    # BRM-side attribution. A zero-width factor block adds no coefficient.
    for term in terms
        term.kind in (:intercept, :continuous, :offset) ||
            _rk_zero_width_factor(term) || error(
            "$prefix: predictor `$target` carries `~ Horseshoe(...)` " *
            "with a `$(term.kind)` term; structured Horseshoe covers " *
            "intercept/continuous/offset predictors in slice 1")
    end
    groups, order = _rk_design_addressee_groups(design, target; prefix)
    labels = Symbol[c.label for c in design.columns]
    priors = _RKHorseshoePrior[]
    for addressee in order
        idxs = groups[addressee]
        hits = [i for i in idxs if i in hs_cells]
        isempty(hits) && continue
        # (Factor addressees are unreachable: the flatness gate above
        # already fails any Horseshoe predictor containing a factor
        # term, and factor addressees derive from factor terms.)
        length(hits) == length(idxs) || error(
            "$prefix: predictor `$target` addressee `$addressee` mixes " *
            "Horseshoe columns with non-Horseshoe columns; slice 1 " *
            "needs one prior per addressee (address the source column, " *
            "not individual levels)")
        specs = map(hits) do i
            spelling = "effect($target, $(labels[i]))"
            spec = _brm_horseshoe_spec(spelling,
                getargs(overrides[i]), getkwargs(overrides[i]); prefix)
            function scale(key)
                value = _brm_horseshoe_structured_scale(spelling, key,
                    getproperty(spec, key); prefix)
                value === nothing && error(
                    "$prefix: `$spelling ~ Horseshoe(...)` `$key` must be a numeric " *
                    "constant or a data field in slice 1")
                value
            end
            (; local_scale=scale(:local_scale), global_scale=scale(:global_scale))
        end
        first_spec = first(specs)
        all(==(first_spec), specs) || error(
            "$prefix: predictor `$target` addressee `$addressee` has " *
            "disagreeing Horseshoe scales across its columns; slice 1 " *
            "needs one shared Horseshoe per addressee (address the source " *
            "column, not individual levels)")
        push!(priors, _RKHorseshoePrior(target, addressee,
            first_spec.local_scale.number, first_spec.global_scale.number,
            first_spec.local_scale.source, first_spec.global_scale.source))
    end
    priors
end

# An R2D2 budget's column variances read fit-role copies of the `terms`' columns,
# so a frozen `reprocess` keeps the training variances (`_rk_fit_twin!`).
function _rk_fit_variance_columns!(derived, columns, taken, data, terms)
    for term in terms, column in term.columns
        if term.kind === :monotonic
            _rk_fit_twin!(derived, columns, taken, data, term.options.source)
            continue
        end
        term.kind in (:continuous, :factor) && column isa Symbol &&
            (haskey(data, column) || any(d -> d.name === column, derived)) &&
            _rk_fit_twin!(derived, columns, taken, data, column)
    end
end

# A monotonic term's data column carries the codes, but its coefficient is
# labelled by the formula term in the shared population allocation.
_rk_r2d2_label(term) = term.kind === :monotonic ?
    _brm_term_label(mo, term.options.start_term) : term.addressee

# The prepared design contains only ordinary columns. Insert each live mo
# coefficient where its column occurs in the formula, keeping zero shares
# (intercept and explicit overrides) out of the count.
function _rk_r2d2_allocation(groups, indices, monotonic, target)
    shares = copy(indices)
    allocation = Dict{Symbol,Vector{Int}}()
    next = 1
    j = 1
    for i in 0:length(indices)
        if i > 0 && !iszero(indices[i])
            shares[i] = next
            next += 1
        end
        while j <= length(monotonic) && last(monotonic[j]) == i
            address = first(monotonic[j])
            haskey(groups, address) && error(
                "RK backend: predictor `$target` monotonic index `$address` collides with a population column")
            allocation[address] = [next]
            next += 1
            j += 1
        end
    end
    j > length(monotonic) || error("RK backend: inconsistent design width for `$target`")
    for (address, positions) in groups
        allocation[address] = shares[positions]
    end
    allocation
end

# Flat whole-predictor R2D2 (SB `_sb_emit_r2d2_params!` /
# `_sb_emit_r2d2_popefs!` mirror): the shared `_BRMR2D2Plan` (R2 prior,
# share indices, alpha, tau literal-or-nothing) becomes an
# `_RKR2D2Prior` plus its Beta-R2 / Dirichlet-phi / optional
# half-Normal-tau sampled parameters. The shares follow Stan's formula order.
Base.@nospecializeinfer function _rk_plan_r2d2_prior(@nospecialize(brmi::BRMI), design, r2plan::_BRMR2D2Plan,
        target::Symbol, available, terms::Vector{_RKTermSpec},
        taken::Set{Symbol}, columns::Dict{Symbol,AbstractVector};
        data::AbstractDict, derived::Vector{_RKDerivedSpec}, monotonic)
    prefix = "RK backend"
    _rk_fit_variance_columns!(derived, columns, taken, data, terms)
    for term in terms
        term.kind === :gp && error(
            "$prefix: predictor `$target` combines `gp` with `r2d2`; " *
            "gp latents have no R2D2 term rule in slice 1")
        # The path and the true covariate are latent too, and have a
        # coefficient that the allocation has no share for.
        term.kind in (:ar, :me) && error(
            "$prefix: predictor `$target` combines `$(term.kind)` with `r2d2`; " *
            "the column of `$(term.kind)(...)` holds latent values, so no data " *
            "variance exists to decompose (drop one of them)")
    end
    n = length(design.columns)
    cell_overrides = _brm_simple_population_effect_overrides(
        brmi, design; prefix, available_predictors=available)
    stated = isnothing(cell_overrides) ? fill(false, n) :
        Bool[!isnothing(cell) for cell in cell_overrides]
    # R2D2 override columns stay Normal-only (thin-layer rule): a
    # non-Normal explicit claim under a decomposition fails closed here
    # rather than silently materializing as Normal below.
    if !isnothing(cell_overrides)
        r2labels = Symbol[c.label for c in design.columns]
        for i in eachindex(cell_overrides)
            isnothing(cell_overrides[i]) && continue
            family, _ = _rk_materialize_effect_prior(
                cell_overrides[i], target, r2labels[i]; prefix)
            family === :Normal || error(
                "$prefix: predictor `$target` combines `r2d2` with an " *
                "explicit `$family` prior on `$(r2labels[i])`; R2D2 " *
                "override columns stay `Normal(location, scale)` in " *
                "slice 1 (thin-layer rule)")
        end
    end
    n_shares = count(!iszero, r2plan.share_indices) + length(monotonic)
    if n_shares == 0
        # SB mirror (`_sb_r2d2_overrides`): zero shares is a legitimate
        # no-op only with no non-intercept columns at all — but SB's
        # tau-only no-op has no thin-layer form (the peer rejects a
        # decomposition over nothing, and a bare tau would be an unused
        # parameter), so both shapes fail closed here.
        labels = Symbol[c.label for c in design.columns]
        if all(l -> l === :Intercept, labels)
            error("$prefix: predictor `$target` `r2d2` decomposes " *
                "nothing (no non-intercept coefficient columns); drop " *
                "the `r2d2` statement")
        end
        excluded = Symbol[labels[i] for i in eachindex(labels)
            if labels[i] !== :Intercept && stated[i]]
        error("$prefix: predictor `$target` `r2d2` has nothing to " *
            "allocate: every non-intercept population column " *
            "($(join(excluded, ", "))) carries its own explicit " *
            "`Normal` prior, and an explicitly prioried column leaves " *
            "the Dirichlet allocation (SB mirror); drop those " *
            "per-column statements or drop the `r2d2` statement")
    end
    prior = r2plan.prior
    ab = if prior isa Beta
        (Float64(prior.α), Float64(prior.β))
    elseif prior isa ExprColumn && getf(prior) === Beta &&
            length(getargs(prior)) == 2
        a = _brm_numeric_constant(getargs(prior)[1])
        b = _brm_numeric_constant(getargs(prior)[2])
        (isnothing(a) || isnothing(b)) && error(
            "$prefix: predictor `$target` R2D2 `R2` Beta shapes must be " *
            "numeric constants in slice 1")
        (Float64(a), Float64(b))
    else
        error("$prefix: predictor `$target` R2D2 `R2` prior must be " *
            "`Beta(a, b)` with numeric shapes in slice 1")
    end
    (all(isfinite, ab) && all(b -> b > 0, ab)) || error(
        "$prefix: predictor `$target` R2D2 `R2` Beta shapes must be " *
        "finite and positive")
    scalars = _RKSampledParameter[]
    r2_name = _rk_mint_generated!(taken, columns, "r2d2_$(target)_R2")
    push!(scalars,
        _RKSampledParameter(r2_name, :Beta, ab, nothing, r2_name))
    tau = if isnothing(r2plan.total_scale)
        # SB's honest default: a sampled half-standard-normal (SB
        # `std_normal(; lower=0.)`), not a fabricated constant.
        tau_name = _rk_mint_generated!(
            taken, columns, "r2d2_$(target)_tau_bsv")
        push!(scalars, _RKSampledParameter(
            tau_name, :Normal, (0.0, 1.0), :positive, tau_name))
        tau_name
    else
        Float64(r2plan.total_scale)
    end
    phi_name = _rk_mint_generated!(taken, columns, "r2d2_$(target)_phi")
    phi = _RKVectorParameter(phi_name, :simplex_dirichlet,
        (fill(r2plan.alpha, n_shares),), n_shares, phi_name)
    location, scale = _brm_materialize_normal_effect_priors(
        cell_overrides, n; prefix)
    groups, order = _rk_design_addressee_groups(design, target; prefix)
    overrides = Dict{Symbol,Tuple{Float64,Float64}}()
    for addressee in order
        idxs = groups[addressee]
        any_stated = any(stated[idxs])
        any_stated || continue
        all(stated[idxs]) || error(
            "$prefix: predictor `$target` addressee `$addressee` mixes " *
            "explicit-Normal columns with simplex columns; the R2D2 " *
            "composition is per-block (state the whole block or none " *
            "of it)")
        first_loc, first_scale = location[first(idxs)], scale[first(idxs)]
        all(i -> location[i] == first_loc && scale[i] == first_scale,
            idxs) || error(
            "$prefix: predictor `$target` addressee `$addressee` has " *
            "disagreeing population priors across its columns; slice 1 " *
            "needs one shared Normal per addressee (address the source " *
            "column, not individual levels)")
        overrides[addressee] = (first_loc, first_scale)
    end
    for term in terms
        # An unstated factor joins the simplex under a FULL-cover
        # LevelMap thin-layer-side — for a subset-coded (treatment /
        # reference) block that changes the coding, so subset blocks
        # must ride share 0 with an explicit Normal (which keeps the
        # subset, like the PopulationPrior path).
        term.kind === :factor || continue
        haskey(term.options, :index) && continue
        term.options.coding === :subset || continue
        haskey(overrides, term.addressee) && continue
        error("$prefix: predictor `$target` factor `$(term.addressee)` " *
            "is subset-coded but carries no explicit Normal prior; an " *
            "unstated factor joins the R2D2 simplex under full cover, " *
            "which changes the coding — state " *
            "`effect($target, $(term.addressee)) ~ Normal(0, s)` " *
            "(share-0 override) or use full-rank coding")
    end
    # A model built on its own data refuses a constant allocated data column; a
    # frozen replay reads the fit's variances. Only the share indices: a
    # model-valued column (a covariate computed from parameters, a gathered
    # latent field) has no values here, so its variance is the program's, per
    # draw, as SBBRMI's `brm_col_variances`, and the check skips it.
    _brm_frozen_replay() === nothing && _brm_check_r2d2_column_variances(prefix,
        target, Symbol[c.label for c in design.columns], r2plan.share_indices,
        Any[c.values for c in design.columns])
    allocation = _rk_r2d2_allocation(groups, r2plan.share_indices, monotonic, target)
    (; prior=_RKR2D2Prior(target, r2_name, phi_name, tau, overrides, allocation),
        scalars, phi)
end

# The joint `sd(:, ID) ~ r2d2(...; include=(:population, ...))` budget
# allocates `target`'s population columns by their sample variances too
# (`_rk_ast_r2d2m2_population!`): `target`'s allocation in each such budget.
function _rk_joint_r2d2_allocations(ranef_buckets, target::Symbol)
    allocations = NamedTuple[]
    seen = Set{UInt}()
    for ((predictor, _, _), bucket) in ranef_buckets
        predictor === target && bucket !== nothing || continue
        decomposition = bucket.decomposition
        decomposition === nothing && continue
        joint = hasproperty(decomposition, :joint) ? decomposition.joint : nothing
        joint === nothing && continue
        allocation = get(joint.predictors, target, nothing)
        allocation === nothing && continue
        objectid(bucket) in seen && continue
        push!(seen, objectid(bucket))
        push!(allocations, allocation)
    end
    allocations
end

# The label of an allocated factor's first contrast. The allocation addresses
# the coded block (`h__ref_2` for `factor(h; ref=2)`), whose name the labels of
# its RK term carry; that term itself is addressed by the source column.
_rk_r2d2_contrast_label(contrast) = _brm_cellmeans_level_address(contrast.address, 2)

# The fit-role copies of the columns a joint budget allocates by.
function _rk_fit_joint_r2d2_columns!(derived, columns, taken, data, terms, ranef_buckets,
        target::Symbol)
    for allocation in _rk_joint_r2d2_allocations(ranef_buckets, target)
        names = Set{Symbol}(label for (label, share) in
            zip(allocation.labels, allocation.share_idx) if share != 0)
        union!(names, (_rk_r2d2_contrast_label(c) for c in allocation.cats))
        _rk_fit_variance_columns!(derived, columns, taken, data,
            filter(t -> _rk_r2d2_label(t) in names ||
                any(in(names), get(t.options, :labels, ())), terms))
    end
end

# A model built on its own data refuses a constant allocated column
# (`_brm_check_r2d2_column_variances`); a frozen replay evaluates the fit's
# draws on other rows and is not checked. The allocation names the predictor's
# coefficient labels; a label without a materialized design column of that name
# is not checked here.
function _rk_check_joint_r2d2_variances(design, ranef_buckets, target::Symbol; prefix)
    _brm_frozen_replay() === nothing || return nothing
    labels = Symbol[c.label for c in design.columns]
    for allocation in _rk_joint_r2d2_allocations(ranef_buckets, target)
        values = Any[let i = findfirst(==(Symbol(label)), labels)
                i === nothing ? nothing : design.columns[i].values
            end for label in allocation.labels]
        _brm_check_r2d2_column_variances(prefix, target, allocation.labels,
            allocation.share_idx, values; joint=true)
    end
    nothing
end

# RK single-label rule (see the section header): a repeat (head, source)
# pair within ONE predictor fails closed, ahead of population priors (which
# would otherwise misattribute the second `mo(c)` as an index collision).
# Cross-predictor repeats plan — SB suffixes contrasts per occurrence and the
# increments mint below is model-wide, so each predictor owns its own vector.
function _rk_gate_monotonic_unique!(prefix::String, where::String,
        terms::AbstractVector)
    seen = Set{Tuple{Symbol,Symbol}}()
    for term in terms
        (term.kind === :monotonic ||
            term.kind === :monotonic_summand) || continue
        key = (term.kind, term.options.source)
        key in seen || (push!(seen, key); continue)
        head = term.kind === :monotonic ? "mo" : "mo1"
        error("$prefix: $where two `$head($(term.options.source))` terms; " *
            "RK addresses one `$head` increments vector per predictor, so " *
            "the second is out of slice 1 (drop it)")
    end
    nothing
end

# ---- differenced-AR terms (dar; mirrors `_sb_dar1`) ----
#
# A `:dar` term carries `(; beta, sigma, source, beta_param, sigma_param)`:
# the persistence/scale sampled-scalar names (SB's `<dar_mu_t>_beta/_sigma`),
# the raw time axis, and their `_RKSampledParameter`s (options-carried like
# gp hypers; the AST preamble emits them). Beta-free direct summand
# (self-addressed: no population prior). The thin layer owns the scan-tier
# trajectory + z[T-1] innovations (sized from n_obs); BRM ships the bound
# time axis (SB binds it too — values never enter the path, only its
# length, which the Phase-6 gate checks) + the declaration. T<2 (n_obs=1:
# SB's path is identically 0, the thin layer fails z[0] at layout) emits a
# zeros offset instead — the mo1-K=1 twin. One dar summand per predictor
# (thin-layer v1 state scoping) and at least one estimated coefficient
# (no coefficient-free dar predictor in v1) fail closed in
# `_rk_gate_dar_admitted!`.
function _rk_dar_beta_prior(prior, target::Symbol, source::Symbol)
    prefix = "RK backend"
    where = "predictor `$target` `dar($source)` persistence"
    prior isa ExprColumn || error(
        "$prefix: $where prior is not a distribution call")
    f = getf(prior)
    f isa Type || error(
        "$prefix: $where prior is out of slice 1 (admitted: Normal)")
    nameof(f) === :Normal || error(
        "$prefix: $where prior `$(nameof(f))` is out of slice 1 (the " *
        "thin-layer persistence is truncated-Normal on [0, 1]; admitted: " *
        "Normal)")
    isempty(getkwargs(prior)) || error(
        "$prefix: $where prior cannot have keywords in slice 1")
    args = _rk_literal_prior_args(prior)
    length(args) == 2 || error(
        "$prefix: $where prior `Normal` needs 2 arguments, got " *
        "$(length(args))")
    resolved = map(args) do arg
        arg isa Number && isfinite(Float64(arg)) || error(
            "$prefix: $where prior hyperparameters must be finite literals")
        Float64(arg)
    end
    (:Normal, _rk_effect_spellings(prior, (resolved[1], resolved[2])), :interval)
end

function _rk_dar_sigma_prior(prior, target::Symbol, source::Symbol)
    prefix = "RK backend"
    where = "predictor `$target` `dar($source)` scale"
    prior isa ExprColumn || error(
        "$prefix: $where prior is not a distribution call")
    f = getf(prior)
    f isa Type || error(
        "$prefix: $where prior is out of slice 1 (admitted: Normal)")
    nameof(f) === :Normal || error(
        "$prefix: $where prior `$(nameof(f))` is out of slice 1 (the " *
        "thin-layer scale is HalfNormal; admitted: Normal)")
    isempty(getkwargs(prior)) || error(
        "$prefix: $where prior cannot have keywords in slice 1")
    args = _rk_literal_prior_args(prior)
    length(args) == 2 || error(
        "$prefix: $where prior `Normal` needs 2 arguments, got " *
        "$(length(args))")
    location, scale = args
    location isa Number && location == 0 || error(
        "$prefix: $where `Normal` prior must have location 0 in " *
        "slice 1 (a positive scale takes a half-Normal)")
    scale isa Number && isfinite(Float64(scale)) || error(
        "$prefix: $where prior hyperparameters must be finite literals")
    (:Normal, (0.0, _rk_effect_spelling(getargs(prior)[2], Float64(scale))), :positive)
end

function _rk_plan_dar_term!(prepared::_BRMPreparedTerm{typeof(dar)},
        target::Symbol, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol})
    source = prepared.source
    # SB binds the axis under its own name; the values never enter the path
    # (only its length, Phase-6-gated), so a second use of the raw column
    # reads Float64-converted time in both backends.
    columns[source] = prepared.state.time
    if length(prepared.state.time) < 2
        # Single observation: SB's path is identically 0 (no innovations),
        # while the thin layer fails z[0] at layout — so emit the zeros
        # offset twin (mo1-K=1 shape) and never touch the surface.
        zero = _rk_mint_generated!(taken, columns, "dar_$(source)_zero")
        columns[zero] = zeros(length(prepared.state.time))
        return _RKTermSpec(:offset, [zero], (; zero_source=source), zero, Symbol(:offset_, zero))
    end
    stem = "dar_$(target)_$(source)"
    beta = _rk_mint_generated!(taken, columns, stem * "_beta")
    sigma = _rk_mint_generated!(taken, columns, stem * "_sigma")
    beta_param = _rk_term_parameter(prepared.state.ar_prior) do prior
        _RKSampledParameter(beta, _rk_dar_beta_prior(prior, target, source)..., beta)
    end
    sigma_param = _rk_term_parameter(prepared.state.sd_prior) do prior
        _RKSampledParameter(sigma, _rk_dar_sigma_prior(prior, target, source)..., sigma)
    end
    label = Symbol(stem)
    _RKTermSpec(:dar, Symbol[], (; beta, sigma, source, beta_param, sigma_param),
        label, label)
end

# Thin-layer v1 admission for dar summands (see the section header): at most
# one per predictor (state scoping), and at least one estimated coefficient
# (the surface fails coefficient-free dar predictors closed — latent-only
# shapes stay out until the peer admits them, spline-only precedent aside).
function _rk_gate_dar_admitted!(prefix::String, target::Symbol,
        terms::Vector{_RKTermSpec})
    dar_count = count(t -> t.kind === :dar, terms)
    dar_count == 0 && return nothing
    dar_count == 1 || error(
        "$prefix: predictor `$target` carries $dar_count `dar()` terms; " *
        "the thin layer splices one dar summand per predictor in v1 " *
        "(multi-trajectory predictors are sequenced)")
    any(t -> t.kind === :intercept || t.kind === :continuous ||
        (t.kind === :factor && !_rk_zero_width_factor(t)) ||
        t.kind === :monotonic, terms) || error(
        "$prefix: predictor `$target` `dar()` has no estimated " *
        "coefficients — add an intercept or coefficient (the thin layer " *
        "admits no coefficient-free dar predictor in v1)")
    nothing
end

# One `:simplex_dirichlet` vector parameter per monotonic term (SB: one
# increment simplex per contrast).
function _rk_plan_monotonic_vectors!(predictor_specs::AbstractVector)
    specs = _RKVectorParameter[]
    for spec in predictor_specs, term in spec.terms
        (term.kind === :monotonic ||
            term.kind === :monotonic_summand) || continue
        push!(specs, _RKVectorParameter(term.options.increments,
            :simplex_dirichlet, (term.options.alpha,),
            length(term.options.alpha), term.options.increments))
    end
    specs
end

# ---- measurement-error terms (me; mirrors `_sb_me`) ----
#
# An `:me` term carries `(; latent, loc, scale, sd)`: the plate-vector
# latent name (SB's un-namespaced `me_<x>` — the beta addressee, the
# `popcoefnames` label, and the thin-layer `PlateParameter` alike), the
# shared-scalar Normal args (default `(0, 1)`, overridable via
# `latent(<lp|:>, me(x)) ~ Normal(...)`), and the scalar observation
# error `sd` (shared prep gates finite `sd > 0`; SB never takes vector
# error sizes either). `columns` holds the observed source column (bound
# as data, so Phase 6 checks its length/missingness/finiteness).
#
# The thin layer owns the plate (`x[i]`-ranged `@plate` with the shared
# args) and lowers `coef .* latent` to a `ContinuousTerm` over the
# plate; the observation likelihood rides a synthetic gaussian-identity
# plan response (`_rk_plan_me_observations!`, emitted bare like the
# main responses). SB shares ONE
# latent per model across collectors, so a second `me(x)` term fails
# closed here (dedup is sequenced with the hierarchical row) — never a
# serialized second exchangeable latent double-counting the evidence.
function _rk_plan_me_term!(prepared::_BRMPreparedTerm{typeof(me)},
        target::Symbol, columns::Dict{Symbol,AbstractVector},
        taken::Set{Symbol}, me_sources::Set{Symbol})
    prefix = "RK backend"
    source = prepared.source
    source in me_sources && error(
        "$prefix: predictor `$target` carries a second `me($source)` " *
        "term; SB shares one latent true covariate per model, so the " *
        "second is out of slice 1 (use one `me($source)` term)")
    latent = Symbol(:me_, source)
    (latent in taken || haskey(columns, latent)) && error(
        "$prefix: predictor `$target` `me` latent name `$latent` is " *
        "already taken — rename the colliding parameter, data column, " *
        "or term")
    push!(me_sources, source)
    push!(taken, latent)
    columns[source] = prepared.state.x_obs
    loc, scale = _rk_me_latent_args(
        prepared.state.latent_prior, target, source)
    _RKTermSpec(:me, [source], (; latent, loc, scale, sd=prepared.state.sd_x),
        latent, latent)
end

# The `me` latent's Normal args: shared prep resolves the
# `latent(<lp|:>, me(x))` override (defaulting to `Normal(0, 1)`) into
# `latent_prior`; slice 1 materializes Normal-only (SB's arbitrary-prior
# merge is sequenced), with numeric-constant args like every other
# slice-1 Normal.
function _rk_me_latent_args(prior, target::Symbol, source::Symbol)
    prefix = "RK backend"
    prior isa ExprColumn && getf(prior) === Normal || error(
        "$prefix: predictor `$target` `me($source)` latent prior must " *
        "be `Normal(location, scale)` in slice 1")
    isempty(getkwargs(prior)) || error(
        "$prefix: predictor `$target` `me($source)` latent `Normal` " *
        "prior cannot have keywords in slice 1")
    raw_location, raw_scale = _brm_normal_effect_args(prior; prefix)
    location = _brm_numeric_constant(raw_location)
    scale = _brm_numeric_constant(raw_scale)
    isnothing(location) && error(
        "$prefix: predictor `$target` `me($source)` latent Normal " *
        "location must be a numeric constant")
    isnothing(scale) && error(
        "$prefix: predictor `$target` `me($source)` latent Normal " *
        "scale must be a numeric constant")
    isfinite(location) || error(
        "$prefix: predictor `$target` `me($source)` latent Normal " *
        "location must be finite")
    isfinite(scale) && scale > 0 || error(
        "$prefix: predictor `$target` `me($source)` latent Normal " *
        "scale must be finite and positive")
    location, scale
end

# Explicit `effect(...)` addresses on the `me` latent column are
# sequenced: the shared seam resolves design columns only, so it would
# misreport the (SB-valid) `me_<x>` label as "not a population
# coefficient". Reject it here with RK attribution instead. Runs before
# predictor geometry (which invokes the shared seam); labels derive
# syntactically, leniently — malformed terms stay shared prep's error.
Base.@nospecializeinfer function _rk_gate_me_effect_priors!(@nospecialize(brmi::BRMI), target::Symbol,
        me_raw::AbstractVector)
    prefix = "RK backend"
    isempty(me_raw) && return nothing
    addresses = Set{Symbol}()
    for t in me_raw
        t isa ExprColumn || continue
        args = getargs(t)
        length(args) == 2 || continue
        axis = first(args)
        axis isa NamedColumn || continue
        push!(addresses, Symbol(:me_, name(axis)))
    end
    isempty(addresses) && return nothing
    for spec in effect_priors(brmi)
        spec.coefficient in addresses || continue
        (spec.predictor === _EFFECT_COLON || spec.predictor === target) ||
            continue
        error("$prefix: predictor `$target` explicit priors on the `me` " *
            "latent column `$(spec.coefficient)` are out of slice 1 " *
            "(address the predictor with `effect($target, :)`, or take " *
            "the Normal(0, 1) default; per-column `effect(...)` " *
            "addresses on latent columns are sequenced)")
    end
    nothing
end

# The `me` beta's prior: the latent column is not a design column, so
# `:`-wide statements claim this cell through the SAME claim engine
# (tie semantics identical to the design cells), defaulting to
# Normal(0, 1) (SB's `popefs` default). Runs after the shared seam
# (which owns spec validation); explicit me addresses never reach here
# (gated above).
Base.@nospecializeinfer function _rk_me_beta_prior(@nospecialize(brmi::BRMI), target::Symbol, addressee::Symbol)
    prefix = "RK backend"
    won = Ref{Any}(nothing)
    for spec in effect_priors(brmi)
        spec.coefficient === _EFFECT_COLON || continue
        spec.predictor === _EFFECT_COLON || spec.predictor === target ||
            continue
        _brm_claim_effect_prior!(() -> won[], v -> (won[] = v), spec,
            "`$target`'s measurement-error `$addressee` column"; prefix)
    end
    expression = isnothing(won[]) ? nothing : won[].expression
    family, args = isnothing(expression) ? (:Normal, (0.0, 1.0)) :
        _rk_materialize_effect_prior(expression, target, addressee; prefix)
    _RKPopulationPrior(target, addressee, family, args)
end

# One synthetic gaussian-identity observation per `:me` term: the SB
# `x_obs ~ Normal(x_true, sd)` likelihood (scalar constant `sd`) the
# thin layer lowers through its plate-mean path. Runs after the formula
# responses (Phase 5) so the observation order is deterministic;
# `_rk_gate_crossed_columns!` already bounds the source column.
function _rk_plan_me_observations!(response_specs::Vector{_RKLikelihoodSpec},
        predictor_specs::AbstractVector)
    for spec in predictor_specs, term in spec.terms
        term.kind === :me || continue
        source = only(term.columns)
        push!(response_specs, _RKLikelihoodSpec(:gaussian, :identity,
            source, term.options.latent, term.options.sd, nothing,
            nothing, _RKResponseEvidence(:none, nothing, nothing),
            source, nothing, nothing, nothing, Symbol[], Symbol[],
            nothing, nothing, Symbol[], nothing, Symbol[], nothing,
            _RKMixtureComponent[], nothing, nothing, nothing, nothing,
            nothing))
    end
    nothing
end

Base.@nospecializeinfer function _rk_plan_predictor(@nospecialize(brmi::BRMI), context, target::Symbol,
        available, columns::Dict{Symbol,AbstractVector},
        derived::Vector{_RKDerivedSpec}, taken::Set{Symbol},
        ranef_buckets::Dict{Tuple{Symbol,Symbol,Union{Nothing,Symbol}},
            Union{_RKRanefBucket,Nothing}},
        me_sources::Set{Symbol}; tolerant_default::Bool=false,
        matched_defaults=nothing)
    prefix = "RK backend"
    op = linear_predictor_op(brmi, target)
    _, rhs = getargs(op, 2)
    link = _rk_predictor_link(brmi, target)
    raw_terms = _brm_additive_terms(rhs)
    structured = filter(t -> _brm_prepares_term(t), raw_terms)
    spline_raw = filter(t -> t isa ExprColumn &&
        (getf(t) === s || getf(t) === t2), structured)
    gp_raw = filter(t -> t isa ExprColumn && getf(t) === gp, structured)
    hsgp_raw = filter(t -> t isa ExprColumn && getf(t) === hsgp, structured)
    mo_raw = filter(t -> t isa ExprColumn &&
        (getf(t) === mo || getf(t) === mo1), structured)
    dar_raw = filter(t -> t isa ExprColumn && getf(t) === dar, structured)
    ar_raw = filter(t -> t isa ExprColumn && getf(t) === ar, structured)
    me_raw = filter(t -> t isa ExprColumn && getf(t) === me, structured)
    other_structured = filter(
        t -> !(t in spline_raw) && !(t in gp_raw) && !(t in hsgp_raw) &&
            !(t in mo_raw) && !(t in dar_raw) && !(t in ar_raw) &&
            !(t in me_raw),
        structured)
    _rk_gate_spline_term_priors!(brmi, target, spline_raw)
    _rk_gate_hsgp_periodic_kw!(target, hsgp_raw)
    _rk_gate_ar_effect_priors!(brmi, target, ar_raw)
    _rk_gate_me_effect_priors!(brmi, target, me_raw)
    grouped = filter(t -> _brm_is_grouped_term(t), raw_terms)
    ordinary = Tuple(t for t in raw_terms if !(t in structured) && !(t in grouped))
    isempty(ordinary) && isempty(spline_raw) && isempty(gp_raw) &&
        isempty(hsgp_raw) && isempty(mo_raw) && isempty(dar_raw) &&
        isempty(ar_raw) && isempty(me_raw) && isempty(grouped) &&
        isempty(other_structured) && error(
        "$prefix: predictor `$target` has no terms")
    has_intercept = any(t -> t isa Integer && t == 1, ordinary)
    # Classify before building geometry: fail fast on unknown terms with RK
    # attribution, before shared machinery can throw undecorated errors.
    # One term can lower to several specs (multi-column interactions).
    terms = _RKTermSpec[]
    spines = Dict{Symbol,Any}()
    cellmeans_block = _brm_predictor_cellmeans_block(brmi, target)
    # A position can expand to several labels or none. The separate integer
    # contrast blocks follow beta_pop in the report, as on StanBlocks.
    labels = [Symbol[] for _ in raw_terms]
    structured_positions = Tuple{Int,Int}[]
    width = 0
    for (i, term) in enumerate(raw_terms)
        if _brm_prepares_term(term)
            push!(structured_positions, (i, width))
            continue
        end
        _brm_is_grouped_term(term) && continue
        block = _brm_categorical_term_block(term)
        if block !== nothing
            cellmeans = block === cellmeans_block && !_brm_requests_treatment_coding(term)
            cellmeans && (cellmeans_block = nothing)
            factor_terms = _rk_shared_factor_spec(term, target, context.data,
                columns, taken; cellmeans)
            append!(terms, factor_terms)
            width += length(only(factor_terms).options.labels)
            if term isa NamedColumn && isnothing(_sb_cat_levels(term))
                append!(labels[i], only(factor_terms).options.labels)
            end
            continue
        end
        specs = _rk_term_specs(term, target, context.data,
            columns, derived, taken, has_intercept, spines; context)
        append!(terms, specs)
        append!(labels[i], (t.addressee for t in specs if t.kind !== :offset))
        width += length(labels[i])
    end
    gathered_buckets = Set{Tuple{Symbol,Symbol,Union{Nothing,Symbol}}}()
    for term in grouped
        decl = _brm_group_declaration(target, term)
        key = (target, _rk_bucket_lookup_name(decl), decl.id)
        key in gathered_buckets && continue
        push!(gathered_buckets, key)
        haskey(ranef_buckets, key) || error(
            "$prefix: internal: no draws-regime bucket for predictor " *
            "`$target` term `$term`")
        bucket = ranef_buckets[key]
        # Degenerate plain block: no gather (mirrors SB's no-op).
        bucket === nothing && continue
        gather = _rk_ranef_gather_label(target, bucket.id, bucket.group)
        push!(terms, _RKTermSpec(:ranef_gather, [bucket.group],
            (bucket_id=bucket.id, bucket_group=bucket.group), gather, gather))
    end
    _rk_gate_cover_identified!(terms, target, has_intercept)
    _rk_gate_cross_identified!(
        terms, spines, derived, context.data, target, has_intercept)
    any(t -> t.kind !== :offset && !_rk_zero_width_factor(t), terms) ||
        !isempty(spline_raw) ||
        !isempty(gp_raw) || !isempty(hsgp_raw) || !isempty(mo_raw) ||
        !isempty(dar_raw) || !isempty(ar_raw) || !isempty(me_raw) ||
        !isempty(other_structured) ||
        return _rk_plan_offset_only_predictor(
        brmi, context, target, ordinary, available, link, terms, derived, columns, taken)
    geometry = _rk_model_predictor_geometry(
        brmi, context, target; available_predictors=available,
        tolerant_default, matched_defaults)
    # The predictor's link-scale name, `log_err` of `log(err) ~ …`
    # (`_rk_ast_linked_target`), and whether one smooth term is all it holds:
    # that term is then drawn under this name (`_rk_smooth_term_id!`).
    scope = link === :identity ? string(target) : string(link, "_", target)
    sole = length(structured) == 1 && isempty(grouped) &&
        all(t -> t isa Integer && iszero(t), ordinary) ? Symbol(scope) : nothing
    monotonic = Pair{Symbol,Int}[]
    for ((pos, preceding), raw, prepared) in zip(structured_positions, structured, geometry.terms)
        before = length(terms)
        if prepared.callable === gp
            push!(terms, _rk_plan_gp_term!(
                prepared, target, context.data, columns, taken))
        elseif prepared.callable === s || prepared.callable === t2
            push!(terms, _rk_plan_spline_term!(
                prepared, target, context.data, columns, taken; derived, sole, scope))
        elseif prepared.callable === hsgp
            push!(terms, _rk_plan_hsgp_term!(
                prepared, target, context.data, columns, taken; derived, sole, scope,
                masked_axes=_brm_masked_axis_columns(brmi),
                hyper_plans=Tuple(p for p in _sb_collect_hyper_plans(brmi; prefix)
                    if p.lp === target && p.term_key === _brm_prepared_term_key(raw)),
                rho_stated=_brm_term_prior_spec(raw, target, context, :term_length_scale) !== nothing,
                sigma_stated=_brm_term_prior_spec(raw, target, context, :term_sd) !== nothing))
        elseif prepared.callable === mo
            spec = _rk_plan_mo_term!(
                prepared, target, columns, taken)
            if spec !== nothing
                push!(terms, spec)
                push!(monotonic, spec.addressee => preceding)
            end
        elseif prepared.callable === mo1
            push!(terms, _rk_plan_mo1_term!(
                prepared, target, columns, taken))
        elseif prepared.callable === dar
            push!(terms, _rk_plan_dar_term!(
                prepared, target, columns, taken))
        elseif prepared.callable === ar
            push!(terms, _rk_plan_ar_term!(
                prepared, target, context.data, columns, taken))
        elseif prepared.callable === me
            push!(terms, _rk_plan_me_term!(
                prepared, target, columns, taken, me_sources))
        elseif prepared.callable === car
            push!(terms, _rk_plan_car_term!(
                prepared, target, context.data, columns, taken))
        elseif prepared.callable === cdar
            push!(terms, _rk_plan_cdar_term!(prepared, target, context.data, columns, taken;
                derived))
        elseif prepared.callable === rw
            push!(terms, _rk_plan_rw_term!(prepared, target, context.data, columns, taken;
                derived))
        elseif prepared.callable === gmrf
            push!(terms, _rk_plan_gmrf_term!(prepared, target, context.data, columns, taken; derived))
        else
            haskey(prepared.state, :fields) || error(
                "$prefix: predictor `$target` structured term `$(nameof(prepared.callable))` " *
                "needs prepared group fields and a native Julia effect")
            id = _rk_mint_smooth_id!(taken, columns,
                string("structured_", target, "_", nameof(prepared.callable)))
            prepared_data = _rk_mint_generated!(taken, columns, string(id, "_inputs"))
            metadata = _rk_mint_generated!(taken, columns, string(id, "_metadata"))
            fields = map(field -> merge(field, (; idx=nothing)), prepared.state.fields)
            columns[metadata] = [_BRMPreparedTerm(prepared.callable, prepared.source,
                merge(prepared.state, (; fields)), prepared.dependencies)]
            field_sources = map(prepared.state.fields) do field
                source = _rk_mint_generated!(taken, columns, string(id, "_", field.name, "_groups"))
                columns[source] = context.data[field.source]
                source
            end
            push!(terms, _RKTermSpec(:structured, Symbol[],
                (; id, prepared, prepared_data, metadata, field_sources), id, id))
        end
        for i in (before + 1):length(terms)
            if terms[i].kind in (:monotonic, :ar, :me)
                push!(labels[pos], _sb_pop_column_label(raw, terms[i].addressee))
            end
            isempty(_brm_term_prior_slots(prepared.callable)) && continue
            t = terms[i]
            terms[i] = _RKTermSpec(t.kind, t.columns,
                merge(t.options, (; start_term=raw, start_prepared=_brm_start_prepared_term(prepared))),
                t.addressee, t.label)
        end
    end
    if isempty(terms)
        # Every term degenerated (K=1 monotonic under `0 +`; SB emits
        # scalar `0.0`): a zeros offset is the vector-shaped twin. Only
        # K=1 `mo` drops terms, so a monotonic prepared term must exist.
        first_mo = nothing
        for prepared in geometry.terms
            if prepared.callable === mo || prepared.callable === mo1
                first_mo = prepared
                break
            end
        end
        isnothing(first_mo) && error(
            "$prefix: internal: predictor `$target` planned no terms")
        zero = _rk_mint_generated!(
            taken, columns, "mo_$(first_mo.source)_zero")
        columns[zero] = zeros(length(first_mo.state.idx))
        push!(terms, _RKTermSpec(:offset, [zero], (; zero_source=first_mo.source), zero,
            Symbol(:offset_, zero)))
    end
    _rk_gate_monotonic_unique!(prefix, "predictor `$target` carries", terms)
    _rk_gate_dar_admitted!(prefix, target, terms)
    _rk_gate_ar_sibling!(terms, target)
    design = geometry.component.design
    _rk_check_joint_r2d2_variances(design, ranef_buckets, target; prefix)
    factor_addressees = Set{Symbol}(t.addressee
        for t in terms if t.kind === :factor)
    r2plan = geometry.r2d2
    hs_priors = _rk_horseshoe_priors(brmi, design, target, available,
        terms, r2plan; tolerant_default)
    priors = _rk_population_priors(brmi, design, target, available,
        factor_addressees, terms, derived, r2plan,
        Set{Symbol}(p.addressee for p in hs_priors);
        tolerant_default)
    r2d2 = isnothing(r2plan) ? nothing :
        _rk_plan_r2d2_prior(brmi, design, r2plan, target, available,
            terms, taken, columns; data=context.data, derived, monotonic)
    _rk_check_model_offset_rows(terms, size(design.matrix, 1), target)
    row_source = _rk_predictor_row_source!(design, context, columns, taken, target)
    order = collect(Symbol, Iterators.flatten(labels))
    _RKPredictorSpec(target, link, terms, target, row_source, order), priors, r2d2, hs_priors
end

function _rk_predictor_row_source!(design, context, columns, taken, target)
    row_source = design.row_source
    if !haskey(columns, row_source)
        raw = get(context.data, row_source, nothing)
        if raw isa AbstractVector
            columns[row_source] = raw
        else
            row_source = _rk_mint_generated!(taken, columns, string(target, "_rows"))
            columns[row_source] = Base.OneTo(size(design.matrix, 1))
        end
    end
    row_source
end

function _rk_resolve_use_ref(name::Symbol, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assign_names::Set{Symbol}, origin::String)
    prefix = "RK backend"
    name in parameters && return (:param, name)
    haskey(consts, name) && return (:number, consts[name])
    visiting = Set{Symbol}()
    current = name
    while haskey(aliases, current)
        current in visiting && error(
            "$prefix: $origin has a cyclic assignment reference through " *
            "`$current`; break the cycle")
        push!(visiting, current)
        current = aliases[current]
        current in parameters && return (:param, current)
        haskey(consts, current) && return (:number, consts[current])
    end
    current in assign_names && return (:assignment, current)
    current in visiting || current == name || error(
        "$prefix: $origin references unknown name `$current`")
    error("$prefix: $origin references unknown name `$name`")
end

function _rk_walk_assignment_expr!(node, name::Symbol,
        data::AbstractDict, parameters::Set{Symbol}, assign_names::Set{Symbol};
        origin::String="assignment `$name`", any_callable::Bool=false,
        elements::Union{Nothing,Dims}=nothing)
    problem = _rk_assignment_expr_problem(node, name, data, parameters,
        assign_names; origin, any_callable, elements)
    problem === nothing || error(problem)
    nothing
end

# Why the structural route cannot lower `node` as a slice-1 scalar assignment
# expression, or `nothing` when it can. With `any_callable` (a prior argument or
# bound, `_rk_prior_argument_expr`) a call may name any callable: the program
# binds one RK source cannot spell (`_RKUnboundCallee`), as the value route does.
# With `elements = dims` the expression is an argument of the element law of a
# declared array of that shape, `name[1:n] .~ Normal.(m .* x, s)` or
# `W[1:m, 1:k] .~ Normal.(m .* X, s)`: a data array applies per element there, as
# Julia's broadcast reads it against the declaration and as a bare data array does
# (`_rk_vector_prior_arg`). The program reads it whole (`prior_x`).
function _rk_assignment_expr_problem(node, name::Symbol,
        data::AbstractDict, parameters::Set{Symbol}, assign_names::Set{Symbol};
        origin::String="assignment `$name`", any_callable::Bool=false,
        elements::Union{Nothing,Dims}=nothing)
    prefix = "RK backend"
    node isa Number && return nothing
    if node isa _BRMPreparedRef
        ref = node.name
        if ref in parameters
            node.axis === :scalar || return (
                "$prefix: $origin references non-scalar " *
                "parameter `$ref`; slice 1 admits scalar parameters only")
            return nothing
        end
        ref in assign_names && return nothing # scalarity by the callee's walk
        _rk_data_scalar(ref, data) && return nothing
        elements === nothing || !_rk_data_array(ref, data) ||
            return _rk_element_data_problem(name, ref, data[ref], elements)
        haskey(data, ref) && return (
            "$prefix: $origin references data column `$ref` " *
            "outside a reduction; assignments are scalar in slice 1 " *
            "(precompute the column)")
        return "$prefix: $origin references unknown name `$ref`"
    end
    node isa _BRMPreparedExpr || return (
        "$prefix: $origin is not a scalar expression; slice 1 " *
        "admits pure scalar calls over parameters, assignments, and " *
        "whole-column reductions")
    callable = node.callable
    # A fixed index also selects one entry of a simulated response. This
    # checks the element type only, without requiring the values to exist.
    if callable === getindex && isempty(node.kwargs) && !isempty(node.args) &&
            first(node.args) isa _BRMPreparedRef &&
            get(data, first(node.args).name, nothing) isa AbstractArray{<:Real}
        all(index -> index isa Integer, Base.tail(Tuple(node.args))) && return nothing
        return "$prefix: $origin reads data array `$(first(node.args).name)` at a " *
            "computed index; slice 1 reads a data array at integer literals"
    end
    any_callable || callable in _RK_ASSIGNMENT_CALLABLES || return (
        "$prefix: $origin calls `$callable`; slice 1 admits {" *
        join(sort!(string.(nameof.(collect(_RK_ASSIGNMENT_CALLABLES)))), ",") * "} only")
    isempty(node.kwargs) || return (
        "$prefix: $origin call keywords are out of slice 1")
    if callable in _RK_ASSIGNMENT_REDUCTIONS
        # Mirrors the thin layer: a reduction takes exactly one bare raw
        # column (no nesting, no scalars) or the plan fails validation.
        length(node.args) == 1 || return (
            "$prefix: $origin reduction `$callable` takes " *
            "exactly one whole column")
        arg = only(node.args)
        arg isa _BRMPreparedRef && haskey(data, arg.name) &&
            data[arg.name] isa AbstractVector || return (
            "$prefix: $origin reduction `$callable` takes " *
            "exactly one whole column")
        return nothing
    end
    for arg in node.args
        problem = _rk_assignment_expr_problem(arg, name, data, parameters,
            assign_names; origin, any_callable, elements)
        problem === nothing || return problem
    end
    nothing
end

function _rk_rewrite_assignment_refs!(node, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assign_names::Set{Symbol}, data::AbstractDict, origin::String)
    node isa Number && return node
    if node isa _BRMPreparedRef
        # Data refs pass through (the walk validates their positions), scalars
        # included: the program reads those by name; params/consts first so a
        # data collision still resolves loudly at the name-hygiene gate rather
        # than silently shadowing.
        haskey(data, node.name) && node.name ∉ parameters &&
            (!haskey(consts, node.name) || _rk_data_scalar(node.name, data)) &&
            !haskey(aliases, node.name) &&
            node.name ∉ assign_names && return node
        kind, value = _rk_resolve_use_ref(
            node.name, consts, aliases, parameters, assign_names, origin)
        kind === :number && return value
        return _BRMPreparedRef(value, :scalar)
    end
    node isa _BRMPreparedExpr || return node
    callable = node.callable
    args = map(node.args) do arg
        _rk_rewrite_assignment_refs!(
            arg, consts, aliases, parameters, assign_names, data, origin)
    end
    kwargs = map(node.kwargs) do value
        _rk_rewrite_assignment_refs!(
            value, consts, aliases, parameters, assign_names, data, origin)
    end
    _BRMPreparedExpr(callable, args, kwargs)
end

function _rk_plan_parameters!(prepared, data::AbstractDict,
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol}; retain_lkj_inputs=true)
    prefix = "RK backend"
    specs = _RKSampledParameter[]
    for parameter in _brm_statements(prepared.parameters)
        prior = parameter.prior
        prior isa _BRMPreparedExpr || error(
            "$prefix: parameter `$(parameter.name)` prior is not a " *
            "distribution call")
        callable = prior.callable
        # Dirichlet simplexes, declared vectors and `MvNormal` vectors plan
        # as vector parameters (`_rk_plan_vector_parameters!`), not here.
        _rk_vector_prior_callable(callable) && continue
        # LKJ covariance-factor stems plan as stem declarations (the
        # thin layer derives `<stem>_scales`/`<stem>_L_corr` itself).
        if callable === LKJCovarianceFactor
            push!(specs, _rk_lkj_factor_parameter(parameter.name, prior,
                consts, aliases, parameters, assign_names))
            continue
        end
        # A level correlation's factor (`Omega ~ LKJCholesky(K, eta)`), read
        # by name by the `gr(g; cor=Omega)` / `hsgp(...; cor=Omega)` it serves.
        if callable === LKJCholesky
            push!(specs, _rk_lkj_cholesky_parameter(parameter.name, prior, data,
                consts, aliases, parameters, assign_names,
                Dict(a.name => a.expression for a in _brm_statements(prepared.assignments));
                retain_inputs=retain_lkj_inputs))
            continue
        end
        if callable === Horseshoe
            push!(specs, _rk_horseshoe_parameter(parameter.name, prior, data,
                consts, aliases, parameters, assign_names))
            continue
        end
        push!(specs, _rk_sampled_parameter(parameter.name, prior, data,
            consts, aliases, parameters, assign_names))
    end
    specs
end

# A scalar `name ~ Horseshoe(; local_scale, global_scale)`, as SBBRMI's
# `_sb_horseshoe[_scaled]`: `name = raw * lambda * tau` with `raw ~ Normal(0, 1)`,
# `lambda ~ HalfCauchy(local_scale)` and the call's own `tau ~
# HalfCauchy(global_scale)` (`_rk_ast_scalar_horseshoe_block!`). Each scale is a
# validated positive number, read by name when a data scalar holds it (user
# principle `0ikeidi`), or a live model value, which the block reads as SBBRMI does.
function _rk_horseshoe_parameter(name::Symbol, prior::_BRMPreparedExpr, data,
        consts, aliases, parameters, assign_names)
    prefix = "RK backend"
    _brm_horseshoe_spec(name, prior.args, prior.kwargs; prefix)
    scales = map((:local_scale, :global_scale)) do key
        value = get(prior.kwargs, key, 1.0)
        value isa Real && return _brm_horseshoe_scale(name, key, value; prefix)
        origin = "parameter `$name` prior `Horseshoe($key=...)`"
        spelled = _rk_prior_argument_expr(value, name, data, consts, aliases,
            parameters, assign_names; origin)
        folded = spelled isa Real ? spelled : _rk_prior_argument_expr(value, name,
            data, consts, aliases, parameters, assign_names; origin, fold=true)
        folded isa Real && _brm_horseshoe_scale(name, key, folded; prefix)
        spelled isa Real ? _brm_horseshoe_scale(name, key, spelled; prefix) : spelled
    end
    _RKSampledParameter(name, :Horseshoe, Tuple(scales), nothing, name)
end
_rk_vector_prior_callable(f) =
    f === Dirichlet || f === _brm_vector_prior || f isa _BRMMatrixMarker ||
    (f isa Type && f <: MvNormal)

# One scalar sampled parameter `name ~ prior`. With `elements = dims` it is the
# element law of a declared array of that shape instead, `name[1:n] .~ prior` or
# `name[1:m, 1:k] .~ prior`: a data-array argument applies elementwise
# (`_rk_vector_prior_arg`); every other argument resolves as in a scalar prior.
function _rk_sampled_parameter(name::Symbol, prior::_BRMPreparedExpr,
        data::AbstractDict, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assign_names::Set{Symbol}; elements::Union{Nothing,Dims}=nothing)
    prefix = "RK backend"
    callable = prior.callable
    # `family_by(code, D1, …)`, bare or in a bounds wrapper (src/rk_family_by.jl).
    _brm_is_family_by(prior) && return _rk_family_by_parameter(name, prior, data,
        consts, aliases, parameters, assign_names; elements)
    declaration_bounds = callable !== truncated &&
        any(key -> key in (:lower, :upper), keys(prior.kwargs))
    family_prior = declaration_bounds ? _BRMPreparedExpr(callable,
        prior.args, (; (key => value for (key, value) in pairs(prior.kwargs)
            if !(key in (:lower, :upper)))...)) : prior
    spell(bound, value) = _rk_bound_spelling(bound, value, data, name)
    family, args, support_override = if callable === truncated
        # Keyword bounds are validated inside the truncated gate.
        _rk_truncated_prior(prior, name, (bound, side) ->
            _rk_truncation_bound(bound, name, side, data,
                consts, aliases, parameters, assign_names; elements), spell)
    elseif callable === LocationScale
        _rk_locationscale_studentt(family_prior, name)
    else
        callable isa Type || error(
            "$prefix: parameter `$name` prior " *
            "`$(string(callable))` is out of slice 1 (admitted: " *
            "$(join(_RK_SLICE1_PRIOR_ARITY_KEYS, ", ")))")
        family_name = nameof(callable)
        haskey(_RK_SLICE1_PRIOR_ARITY, family_name) || error(
            "$prefix: parameter `$name` prior `$family_name` is " *
            "out of slice 1 (admitted: " *
            "$(join(_RK_SLICE1_PRIOR_ARITY_KEYS, ", ")))")
        isempty(family_prior.kwargs) || error(
            "$prefix: parameter `$name` prior keywords " *
            "are out of slice 1")
        (family_name, prior.args, nothing)
    end
    if declaration_bounds
        lower = _rk_parameter_bound(get(prior.kwargs, :lower, -Inf),
            name, :lower, data, consts, aliases, parameters, assign_names; elements)
        upper = _rk_parameter_bound(get(prior.kwargs, :upper, Inf),
            name, :upper, data, consts, aliases, parameters, assign_names; elements)
        _rk_check_bound_order(name, lower, upper, "declaration bounds")
        support_override = (:restricted, spell(get(prior.kwargs, :lower, nothing), lower),
            spell(get(prior.kwargs, :upper, nothing), upper))
    end
    expected = _RK_SLICE1_PRIOR_ARITY[family]
    length(args) == expected || error(
        "$prefix: parameter `$name` prior `$family` needs " *
        "$expected argument(s), got $(length(args))")
    resolved = Any[]
    # Each argument's number where it has one: a family's checks read those,
    # while the program reads a data scalar by name (one program for every value).
    numbers = Any[]
    for arg in args
        vector = isnothing(elements) ? nothing :
            _rk_vector_prior_arg(arg, name, data, elements)
        if !isnothing(vector)
            _rk_gate_literal_args(family, name)
            push!(resolved, vector)
            push!(numbers, vector)
        elseif arg isa Number
            value = Float64(arg)
            isfinite(value) || error(
                "$prefix: parameter `$name` prior " *
                "hyperparameters must be finite")
            push!(resolved, value)
            push!(numbers, value)
        elseif arg isa _BRMPreparedRef
            kind, value = _rk_resolve_use_ref(arg.name, consts, aliases,
                parameters, assign_names,
                "parameter `$name` prior")
            kind === :number || _rk_gate_literal_args(family, name)
            push!(resolved, kind === :number && _rk_data_scalar(arg.name, data) ?
                arg.name : value)
            push!(numbers, value)
        else
            value = _rk_prior_argument_expr(arg, name, data,
                consts, aliases, parameters, assign_names; elements)
            number = family in _RK_SAMPLED_LITERAL_ARGS ? _rk_prior_argument_expr(arg, name,
                data, consts, aliases, parameters, assign_names; fold=true, elements) : value
            number isa Number || _rk_gate_literal_args(family, name)
            push!(resolved, value)
            push!(numbers, number)
        end
    end
    family === :Uniform &&
        _rk_check_uniform_bounds(numbers, name)
    # A zero-location Normal/Cauchy half keeps its `HalfNormal`/
    # `HalfCauchy` spelling; both spellings have the normalized density.
    if (family === :Normal || family === :Cauchy) &&
            support_override == (:truncated, 0.0, Inf) &&
            resolved[1] isa Number && resolved[1] == 0
        support_override = :positive
    end
    _RKSampledParameter(name, family, Tuple(resolved), support_override, name)
end

# A data-array argument of the element law of a declared array of shape `dims`,
# which applies elementwise: a data array (by its name, which the program binds)
# or a data-only expression (as its values, like a Dirichlet concentration).
# `nothing` for a scalar or sampled argument.
_rk_vector_prior_arg(_arg, _name, _data, _dims) = nothing
function _rk_vector_prior_arg(arg::_BRMPreparedRef, name, data, dims)
    value = get(data, arg.name, nothing)
    value isa AbstractArray || return nothing
    _rk_element_data_check(name, arg.name, value, dims)
    arg.name
end
function _rk_vector_prior_arg(arg::_BRMPreparedExpr, name, data, dims)
    value = _rk_data_only_value(arg, data)
    value isa AbstractArray{<:Real} || return nothing
    _rk_element_data_check(name, arg, value, dims)
    _rk_literal_array(value)
end
function _rk_element_data_check(name, arg, value, dims)
    problem = _rk_element_data_problem(name, arg, value, dims)
    problem === nothing || error(problem)
    true
end
# A data array an element law reads applies per element, as Julia broadcasts it
# against the declared array (RKPPL's two-axis declarations read it so): each of
# its axes has one entry per element along that axis, or one for all of them.
_rk_element_data_problem(name, arg, value, dims) =
    _brm_element_shape_problem("RK backend", name, arg, value, dims)
# An array of numbers as the literal the program reads: `[a, b]` or `[a b; c d]`.
_rk_literal_array(value::AbstractVector{<:Real}) = Expr(:vect, Float64.(value)...)
_rk_literal_array(value::AbstractMatrix{<:Real}) =
    Expr(:vcat, (Expr(:row, Float64.(row)...) for row in eachrow(value))...)
# The value of a prepared expression over literals and data only, else `nothing`.
function _rk_data_only_value(arg::_BRMPreparedExpr, data)
    refs = _brm_prepared_references(arg)
    all(ref -> haskey(data, ref), refs) || return nothing
    _brm_eval_prepared_expr(arg, NamedTuple{refs}(map(ref -> data[ref], refs)))
end

_rk_gate_literal_args(family::Symbol, name::Symbol) =
    family in _RK_SAMPLED_LITERAL_ARGS && error(
        "RK backend: parameter `$name` prior `$family` bounds must be numeric " *
        "literals in slice 1 (the thin-layer layout derives support from " *
        "values; sampled or assigned bounds are out of slice 1)")

# A prior hyperparameter written as an expression (`LogNormal(log(0.7), 0.3)`)
# has the value Julia gives it, as on SBBRMI. One reading only literals, or a
# whole data column, is that number. One reading a data scalar, a sampled
# parameter or an assignment is a live scalar expression in the emitted prior,
# which the RK graph evaluates, so one program serves every value of the scalar
# (`fold` asks for the number: a family whose layout reads it). Either may call
# any function, as in Julia (`tau + eps()`, a caller's own function): the live
# expression calls it in the graph as written.
function _rk_prior_argument_expr(arg, name::Symbol, data::AbstractDict,
        consts, aliases, parameters, assign_names;
        origin::String="parameter `$name` prior", fold::Bool=false,
        elements::Union{Nothing,Dims}=nothing)
    rewritten = _rk_rewrite_assignment_refs!(arg, consts, aliases,
        parameters, assign_names, data, origin)
    _rk_walk_assignment_expr!(rewritten, name, data, parameters,
        assign_names; origin, any_callable=true, elements)
    refs = _brm_prepared_references(rewritten)
    if all(ref -> haskey(data, ref) && !(data[ref] isa _BRMAbsentResponse) &&
            !(ref in parameters) && !(ref in assign_names), refs)
        value = Float64(_brm_eval_prepared_expr(rewritten,
            NamedTuple{refs}(map(ref -> data[ref], refs))))
        isfinite(value) || error(
            "RK backend: $origin hyperparameters must be finite; " *
            "`$(_rk_lower_assignment_expr(rewritten, name))` is $value")
        (fold || isempty(refs)) && return value
    end
    _rk_lower_assignment_expr(_rk_prior_read_expr(rewritten, data), name)
end

# How the program spells a support bound, once its number passed the checks: by
# the data scalars it reads, so the emitted program serves every value, and from
# RKPPL 0.1.108 (below BRM's floor) so does the lowered one: the constrain transform
# reads the bound at run time (ReactiveKernels snag `rkppl-sized-vect-69604d32`).
# A declared array's bound with one entry per element is a data array, read
# by its name or its data expression in the same way. One that broadcasts
# against the declaration (a column of a declared matrix) is spelled as the
# repeated entries `value` holds, since RKPPL reads one bound per element; a
# prior's data reads are the fit's values either way.
_rk_bound_spelling(_bound, value, _data, _name) = _rk_literal_bound(value)
_rk_bound_spelling(bound::_BRMPreparedRef, value, data, _name) =
    value isa Real && _rk_data_scalar(bound.name, data) ? bound.name :
    value isa AbstractArray && _rk_data_array(bound.name, data) &&
        size(data[bound.name]) == size(value) ? bound.name :
    _rk_literal_bound(value)
function _rk_bound_spelling(bound::_BRMPreparedExpr, value, data, name)
    value isa Real || value isa AbstractArray || return value
    refs = _brm_prepared_references(bound)
    !isempty(refs) && all(ref -> _rk_data_scalar(ref, data) || _rk_data_array(ref, data), refs) &&
        _rk_same_size(_rk_data_only_value(bound, data), value) ?
        _rk_lower_assignment_expr(_rk_prior_read_expr(bound, data), name) :
        _rk_literal_bound(value)
end
_rk_same_size(written, value) = written !== nothing && size(written) == size(value)
# A bound written with literals only is its value; an array of them is spelled
# as the array literal the model wrote.
_rk_literal_bound(value) = value
_rk_literal_bound(value::AbstractArray{<:Real}) = _rk_literal_array(value)

# `lower < upper`, for numbers and for one bound per element alike; a live
# bound is checked by the program.
function _rk_check_bound_order(name, lower, upper, what)
    lower isa Union{Real,AbstractArray{<:Real}} &&
        upper isa Union{Real,AbstractArray{<:Real}} || return nothing
    all(lower .< upper) || error("RK backend: parameter `$name` $what require " *
        "lower < upper" * (lower isa Real && upper isa Real ? "" :
        " for every element, got lower $(_rk_bound_text(lower)) and upper $(_rk_bound_text(upper))"))
    nothing
end
_rk_bound_text(b) = b isa AbstractArray ? repr(collect(b)) : string(b)

# A `truncated` bound: a frozen number (as a declaration bound), or a live
# scalar expression over sampled values, which RKPPL's normalized truncation
# reads at every evaluation, as SBBRMI's `truncated` does.
function _rk_truncation_bound(bound, name, side, data, consts, aliases,
        parameters, assign_names; elements=nothing)
    frozen = bound === nothing ? nothing : _rk_frozen_bound(bound, name, side,
        data, consts, aliases, parameters, assign_names)
    (bound === nothing || frozen isa Real ||
        (elements !== nothing && frozen isa AbstractArray{<:Real})) &&
        return _rk_parameter_bound(bound, name, side, data, consts, aliases,
            parameters, assign_names; elements)
    _rk_prior_argument_expr(bound, name, data, consts, aliases, parameters,
        assign_names; origin="parameter `$name` truncation $side bound")
end

# Declaration bounds constrain coordinates separately from the family kernel.
# Data scalars and constant assignments keep the existing frozen-bound
# contract. Live coordinate bounds need separate BRM preparation acceptance.
function _rk_parameter_bound(bound, name, side, data, consts, aliases,
        parameters, assign_names; elements=nothing)
    bound === nothing && return side === :lower ? -Inf : Inf
    written = bound
    bound = _rk_frozen_bound(bound, name, side, data, consts, aliases,
        parameters, assign_names)
    elements === nothing && bound isa AbstractArray && error("RK backend: " *
        _brm_vector_bound_message(name, side, _rk_written_bound(written, name)))
    # A declared array `name[1:n]` (or `name[1:m, 1:k]`) takes its bounds from
    # data, as Stan's `vector<lower=L, upper=U>[n]`: one per element, or a column
    # or row Julia's broadcast repeats against the declaration, as it does for
    # `restricted.(D, lo, hi)`. Infinite entries leave that side of their
    # element open.
    if elements !== nothing && bound isa AbstractArray{<:Real}
        declared = _brm_declared_array(name, elements)
        _brm_broadcasts_to(bound, elements) || error(
            "RK backend: `$declared` $side bound has $(_brm_entries_text(bound)) and " *
            "does not broadcast against the declared $(join(elements, " × "))")
        all(x -> !(x isa Bool) && !isnan(x) &&
            (side === :lower ? x < Inf : x > -Inf), bound) || error(
            "RK backend: `$declared` $side bound entries must be numbers, " *
            "with no `$(side === :lower ? "Inf" : "-Inf")` and no NaN, got $(repr(collect(bound)))")
        return Float64.(bound) .+ zeros(elements)
    end
    bound isa Real && !(bound isa Bool) && !isnan(bound) || error(
        "RK backend: parameter `$name` $side bound must be a numeric scalar, " *
        "a frozen scalar reference, or for a declared array `$name[1:n]` a data " *
        "array with one bound per element (sampled or assigned live bounds are unsupported)")
    value = Float64(bound)
    (side === :lower ? value < Inf : value > -Inf) || error(
        "RK backend: parameter `$name` $side bound has the wrong infinity")
    value
end
# A bound as the model wrote it, for a refusal.
_rk_written_bound(bound::_BRMPreparedRef, _name) = bound.name
_rk_written_bound(bound::_BRMPreparedExpr, name) = isempty(bound.kwargs) ?
    sprint(Base.show_unquoted, _rk_lower_assignment_expr(bound, name)) : string(bound)
_rk_written_bound(bound, _name) = string(bound)

# A bound's number: `Inf`, a data scalar or constant, or literal arithmetic over
# them (`-Inf`, `log(2)`). A data-only expression over a data array (`lo .+ 2.0`)
# is its values, a declared array's bound as a data array is. A sampled or
# assigned reference stays a name, which the caller refuses.
function _rk_frozen_bound(bound::_BRMPreparedRef, name, side, data, consts,
        aliases, parameters, assign_names)
    bound.name === :Inf && return Inf
    haskey(data, bound.name) && return data[bound.name]
    last(_rk_resolve_use_ref(bound.name, consts, aliases, parameters,
        assign_names, "parameter `$name` $side bound"))
end
function _rk_frozen_bound(bound::_BRMPreparedExpr, name, side, data, args...)
    isempty(bound.kwargs) || return bound
    values = map(arg -> _rk_frozen_bound(arg, name, side, data, args...), bound.args)
    all(value -> value isa Real, values) && return bound.callable(values...)
    all(value -> value isa Union{Real,AbstractArray{<:Real}}, values) || return bound
    something(_rk_data_only_value(bound, data), bound)
end
_rk_frozen_bound(bound, _args...) = bound

const _RK_SLICE1_PRIOR_ARITY_KEYS =
    Tuple(sort!(collect(keys(_RK_SLICE1_PRIOR_ARITY))))

# Dirichlet simplex parameters (`s ~ Dirichlet(alpha)` /
# `s ~ Dirichlet(K, a)`): the shared-simplex source for multinomial and
# categorical responses. Concentrations are frozen hyperparameters
# (thin-layer literal-only rule): a numeric vector literal, a symmetric
# integer dimension with a numeric (or folded-const) concentration, and
# nothing else.
function _rk_dirichlet_alpha(args, name::Symbol,
        consts::Dict{Symbol,Float64}, data::AbstractDict)
    prefix = "RK backend"
    if length(args) == 1
        arg = only(args)
        if arg isa _BRMPreparedRef && _rk_data_array(arg.name, data)
            alpha = Float64.(data[arg.name])
            isempty(alpha) && error(
                "$prefix: parameter `$name` `Dirichlet` concentration is empty")
            all(isfinite, alpha) && all(>(0), alpha) || error(
                "$prefix: parameter `$name` `Dirichlet` concentration must be " *
                "finite and strictly positive")
            return alpha
        end
        arg isa _BRMPreparedExpr && arg.callable === Base.vect ||
            error("$prefix: parameter `$name` `Dirichlet` needs a numeric " *
                  "concentration vector literal (`Dirichlet([1.0, 2.0])`) " *
                  "or symmetric `Dirichlet(K, a)`")
        isempty(arg.kwargs) || error(
            "$prefix: parameter `$name` `Dirichlet` takes no keywords")
        isempty(arg.args) && error(
            "$prefix: parameter `$name` `Dirichlet` concentration is empty")
        alpha = Float64[]
        for value in arg.args
            value isa Number || error(
                "$prefix: parameter `$name` `Dirichlet` concentration " *
                "must be a numeric literal vector (concentrations are " *
                "frozen hyperparameters)")
            push!(alpha, Float64(value))
        end
        all(isfinite, alpha) && all(>(0), alpha) || error(
            "$prefix: parameter `$name` `Dirichlet` concentration must be " *
            "finite and strictly positive")
        return alpha
    elseif length(args) == 2
        dimension, concentration = args
        # A dimension from the data (`Dirichlet(K, 1)`, `K` a data field).
        dimension isa _BRMPreparedRef && _rk_data_scalar(dimension.name, data) &&
            (dimension = data[dimension.name])
        dimension isa Real && !(dimension isa Integer) && isinteger(dimension) &&
            (dimension = Int(dimension))
        dimension isa Integer && dimension >= 1 || error(
            "$prefix: parameter `$name` symmetric `Dirichlet(K, a)` needs " *
            "a positive integer dimension")
        level = if concentration isa Number
            Float64(concentration)
        elseif concentration isa _BRMPreparedRef &&
                haskey(consts, concentration.name)
            consts[concentration.name]
        else
            error("$prefix: parameter `$name` symmetric `Dirichlet(K, a)` " *
                  "needs a numeric concentration literal")
        end
        isfinite(level) && level > 0 || error(
            "$prefix: parameter `$name` symmetric `Dirichlet(K, a)` needs " *
            "a finite strictly positive concentration")
        return fill(level, Int(dimension))
    end
    error("$prefix: parameter `$name` `Dirichlet` takes a concentration " *
          "vector `Dirichlet(alpha)` or symmetric `Dirichlet(K, a)`, got " *
          "$(length(args)) arguments")
end

# LKJ covariance-factor stem (`L ~ LKJCovarianceFactor(K; scale_prior,
# shape)`): SB's factor-first declaration. The scale prior is
# Exponential-only in this slice (SB's default; sampled-θ
# hyperparameters ride the scalar-prior shape) and the shape is a
# literal hyperparameter (the thin-layer contract); anything else fails
# closed. Width agreement with the joint response gates in Phase 6.
function _rk_lkj_factor_parameter(name::Symbol, prior::_BRMPreparedExpr,
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol})
    prefix = "RK backend"
    length(prior.args) == 1 || error(
        "$prefix: `$name ~ LKJCovarianceFactor(K; ...)` needs exactly " *
        "one dimension argument, got $(length(prior.args))")
    K = only(prior.args)
    K isa Integer && !(K isa Bool) && K >= 1 || error(
        "$prefix: `$name ~ LKJCovarianceFactor(K; ...)` needs an " *
        "integer dimension >= 1, got $(repr(K))")
    unknown = Symbol[k for k in keys(prior.kwargs)
        if !(k in (:scale_prior, :shape))]
    isempty(unknown) || error(
        "$prefix: `$name ~ LKJCovarianceFactor(...)` accepts only " *
        "`scale_prior` and `shape`, got $unknown")
    scale_expr = get(prior.kwargs, :scale_prior, nothing)
    theta = if isnothing(scale_expr)
        1.0
    else
        scale_expr isa _BRMPreparedExpr &&
            scale_expr.callable === Exponential &&
            isempty(scale_expr.kwargs) &&
            length(scale_expr.args) == 1 || error(
            "$prefix: parameter `$name` joint-factor scale prior is " *
            "`Exponential(θ)` in this slice (SB's default)")
        raw = only(scale_expr.args)
        if raw isa Number
            value = Float64(raw)
            isfinite(value) && value > 0 || error(
                "$prefix: parameter `$name` joint-factor `Exponential` " *
                "scale must be finite and positive")
            value
        elseif raw isa _BRMPreparedRef
            _, resolved = _rk_resolve_use_ref(raw.name, consts, aliases,
                parameters, assign_names,
                "parameter `$name` joint-factor scale")
            resolved isa Number &&
                (!isfinite(resolved) || resolved <= 0) && error(
                "$prefix: parameter `$name` joint-factor `Exponential` " *
                "scale must be finite and positive")
            resolved
        else
            error("$prefix: parameter `$name` joint-factor `Exponential` " *
                  "scale must be a literal or a scalar reference, not an " *
                  "expression (precompute into an assignment)")
        end
    end
    shape_raw = get(prior.kwargs, :shape, 1.0)
    shape_raw isa Number && !(shape_raw isa Bool) || error(
        "$prefix: parameter `$name` LKJ `shape` must be a finite " *
        "positive literal (a hyperparameter)")
    shape = Float64(shape_raw)
    isfinite(shape) && shape > 0 || error(
        "$prefix: parameter `$name` LKJ `shape` must be finite and " *
        "strictly positive, got $(repr(shape_raw))")
    _RKSampledParameter(name, :LKJCovarianceFactor, (Int(K), theta, shape),
        nothing, name)
end

# Resolve the same known shape inputs as SBBRMI, while the value route keeps
# their authored expressions in the graph for binding and source replay.
function _rk_lkj_cholesky_parameter(name::Symbol, prior::_BRMPreparedExpr,
        data, consts, aliases, parameters, assign_names, assignments; retain_inputs=false)
    prefix = "RK backend"
    isempty(prior.kwargs) || error(
        "$prefix: `$name ~ LKJCholesky(K, eta)` takes no keywords")
    length(prior.args) == 2 || error(
        "$prefix: `$name ~ LKJCholesky(K, eta)` needs a dimension and a shape, " *
        "got $(length(prior.args)) arguments")
    function resolve(arg)
        if arg isa _BRMPreparedRef
            haskey(data, arg.name) && return data[arg.name]
            haskey(assignments, arg.name) && return resolve(assignments[arg.name])
        elseif arg isa _BRMPreparedExpr
            values = map(resolve, arg.args)
            kwargs = map(resolve, arg.kwargs)
            all(_brm_is_data_value, values) &&
                all(_brm_is_data_value, Base.values(kwargs)) || return arg
            # Shape inputs read whole data values. Arithmetic follows the
            # elementwise semantics of the value emitter; reductions do not.
            return isempty(kwargs) && _brm_is_elementwise_builtin(arg.callable) ?
                broadcast(arg.callable, values...) : arg.callable(values...; kwargs...)
        end
        _rk_frozen_bound(arg, name, :LKJ, data, consts, aliases,
            parameters, assign_names)
    end
    K, eta = map(resolve, prior.args)
    spec = _brm_lkj_cholesky_values(name, K, eta; prefix)
    args = retain_inputs ? prior.args : (spec.K, spec.eta)
    _RKSampledParameter(name, :LKJCholesky, args, nothing, name; dimension=spec.K)
end

function _rk_plan_vector_parameters!(prepared, data::AbstractDict,
        consts::Dict{Symbol,Float64}, aliases::Dict{Symbol,Symbol},
        parameters::Set{Symbol}, assign_names::Set{Symbol})
    prefix = "RK backend"
    specs = _RKVectorParameter[]
    taken = union(Set{Symbol}(keys(data)), Set{Symbol}(keys(prepared.source_operations)),
        parameters, assign_names)
    for parameter in _brm_statements(prepared.parameters)
        prior = parameter.prior
        prior isa _BRMPreparedExpr || continue
        name = parameter.name
        if prior.callable === Dirichlet
            isempty(prior.kwargs) || error(
                "$prefix: parameter `$name` `Dirichlet` takes no keywords")
            alpha = _rk_dirichlet_alpha(prior.args, name, consts, data)
            concentration = last(prior.args)
            dimension = first(prior.args)
            spelled = length(prior.args) == 2 && (concentration isa _BRMPreparedRef &&
                    _rk_data_scalar(concentration.name, data) ||
                    dimension isa _BRMPreparedRef) ?
                Expr(:call, :fill, concentration isa _BRMPreparedRef ? concentration.name :
                    Float64(concentration),
                    dimension isa _BRMPreparedRef ? dimension.name : dimension) :
                length(prior.args) == 1 && concentration isa _BRMPreparedRef ?
                _rk_prior_array_name(concentration.name) : nothing
            push!(specs, _RKVectorParameter(name, :simplex_dirichlet,
                (alpha,), length(alpha), name, nothing, spelled))
        elseif prior.callable === _brm_vector_prior
            # `name[1:n] .~ law` (decision `19ssmud`): `n` elements of `law`.
            len, law = prior.args
            n = _rk_vector_prior_length(name, len, data, consts)
            law isa _BRMPreparedExpr || error(
                "$prefix: `$name[1:n] .~ ...` needs a scalar distribution")
            element = _rk_sampled_parameter(name, law, data, consts, aliases,
                parameters, assign_names; elements=(n,))
            refs = _brm_prepared_references(len)
            extent = !isempty(refs) && all(ref -> haskey(data, ref), refs) ?
                _rk_ast_fresh_name(string(name, "_length"), taken) : nothing
            spelled = extent === nothing ? nothing : (; extent_source=len)
            push!(specs, _RKVectorParameter(name, :elementwise, (element,), n, name, extent, spelled))
        elseif prior.callable isa Type && prior.callable <: MvNormal
            push!(specs, _rk_mvnormal_parameter(name, prior, prepared, data,
                consts, aliases, parameters, assign_names, taken))
        elseif prior.callable isa _BRMMatrixMarker
            push!(specs, _rk_matrix_parameter(name, prior, data, consts, aliases,
                parameters, assign_names, taken))
        end
    end
    specs
end

# A declared matrix (snag `hidden-markov-ob-6b35403a`), RKPPL's two-axis
# declaration (rkppl-use §3): `W[1:m, 1:n] .~ Family.(args...)` elementwise, or
# `eachrow(G[1:m, 1:n]) .~ Dirichlet(...)` / `eachcol(...)` per slice. A literal
# extent is written as itself; one computed from data is a validated integer
# input of the program (`spelled.extents`), as for a declared vector.
function _rk_matrix_parameter(name, prior, data, consts, aliases, parameters,
        assign_names, taken)
    prefix = "RK backend"
    m_arg, n_arg, law = prior.args
    extent(arg, axis) = begin
        value = _rk_vector_prior_length(name, arg, data, consts)
        refs = _brm_prepared_references(arg)
        spelling = !isempty(refs) && all(ref -> haskey(data, ref), refs) ?
            _rk_ast_fresh_name(string(name, "_", axis), taken) : value
        spelling isa Symbol && push!(taken, spelling)
        (; spelling, value, source=arg)
    end
    rows, cols = extent(m_arg, "rows"), extent(n_arg, "cols")
    law isa _BRMPreparedExpr || error(
        "$prefix: the declared matrix `$name` needs a distribution call")
    if prior.callable === _brm_matrix_prior
        element = _rk_sampled_parameter(name, law, data, consts, aliases,
            parameters, assign_names; elements=(rows.value, cols.value))
        return _RKVectorParameter(name, :matrix_elementwise, (element,),
            rows.value * cols.value, name, nothing, (; extents=(rows, cols)))
    end
    byrow = prior.callable === _brm_matrix_rows_prior
    law.callable === Dirichlet && isempty(law.kwargs) || error(
        "$prefix: `$(byrow ? "eachrow" : "eachcol")($name[1:m, 1:n]) .~ ...` draws each " *
        "slice from `Dirichlet(...)`")
    alpha = _rk_dirichlet_alpha(law.args, name, consts, data)
    slice = byrow ? cols : rows
    length(alpha) == slice.value || error(
        "$prefix: `$(byrow ? "eachrow" : "eachcol")($name[1:$(rows.value), " *
        "1:$(cols.value)]) .~ Dirichlet(...)`: each $(byrow ? "row" : "column") has " *
        "$(slice.value) entries, but the concentration has $(length(alpha))")
    concentration = last(law.args)
    dirichlet = if length(law.args) == 2
        level = concentration isa _BRMPreparedRef && _rk_data_scalar(concentration.name, data) ?
            concentration.name : first(alpha)
        # RKPPL's slice `Dirichlet(K, a)` takes a literal K; a data-sized
        # slice spells its concentration vector.
        slice.spelling isa Symbol ? (Expr(:call, :fill, level, slice.spelling),) :
            (slice.spelling, level)
    elseif concentration isa _BRMPreparedRef
        (_rk_prior_array_name(concentration.name),)
    else
        (Expr(:vect, alpha...),)
    end
    _RKVectorParameter(name, byrow ? :matrix_rows_dirichlet : :matrix_cols_dirichlet,
        (alpha,), rows.value * cols.value, name, nothing,
        (; extents=(rows, cols), dirichlet))
end

function _rk_vector_prior_length(name, len, data, consts)
    value = len isa Real ? len :
        len isa _BRMPreparedRef ? get(data, len.name, get(consts, len.name, nothing)) :
        len isa _BRMPreparedExpr ? _rk_data_only_value(len, data) : nothing
    _brm_declared_vector_length(name, value; prefix="RK backend")
end

# A diagonal covariance supplies variances. On replay, the frozen argument
# can already be the vector of standard deviations, so read the expression.
function _rk_variance_source(target, arg, data)
    arg isa _BRMPreparedExpr && arg.callable === Diagonal && length(arg.args) == 1 ||
        return nothing
    v = only(arg.args)
    v isa _BRMPreparedRef && get(data, v.name, nothing) isa AbstractVector{<:Real} ||
        return nothing
    replay = _brm_frozen_replay()
    replay !== nothing && replay.fits !== nothing &&
        haskey(replay.fits, (:literal_prior_scale, target)) && return nothing
    v.name
end

# `name ~ MvNormal(...)` (decision `187g4va`), read by `_brm_mvnormal_parts`
# exactly as SBBRMI reads it: a covariance matrix is RKPPL's one-draw
# `name[1:n] ~ MvNormal(mean, Σ)`; every other scale is independent normals,
# `name[1:n] .~ Normal.(mean, σ)`. A data vector for the mean or scale,
# or a data covariance matrix, supplies its size as a whole array.
function _rk_mvnormal_parameter(target, prior, prepared, data, consts, aliases,
        parameters, assign_names, taken)
    op = _named_op(prepared.source_operations[target])
    (; n, mean, mean_arg, scale) = _brm_mvnormal_parts(target, last(getargs(op, 2));
        prefix="RK backend")
    covariance = scale isa AbstractMatrix && !(scale isa Diagonal)
    literal(x::AbstractVector) = Expr(:vect, Float64.(x)...)
    mean_source = mean_arg isa NamedColumn && parent(mean_arg) isa DataColumn &&
        _rk_data_array(name(mean_arg), data) ? name(mean_arg) : nothing
    scale_arg = last(prior.args)
    variance_source = _rk_variance_source(target, scale_arg, data)
    scale_source = scale_arg isa _BRMPreparedRef && _rk_data_array(scale_arg.name, data) &&
        !(scale isa Diagonal) ? scale_arg.name : variance_source
    # A data array sizes the parameter as it does in the Stan program.
    extent = isnothing(mean_source) && isnothing(scale_source) ? nothing :
        _rk_ast_fresh_name(string(target, "_length"), taken)
    extent_source = !isnothing(mean_source) ?
        _BRMPreparedExpr(length, (_BRMPreparedRef(mean_source, :whole),), (;)) :
        !isnothing(scale_source) ?
            (covariance ?
                _BRMPreparedExpr(size, (_BRMPreparedRef(scale_source, :whole), 1), (;)) :
                _BRMPreparedExpr(length, (_BRMPreparedRef(scale_source, :whole),), (;))) :
        nothing
    extent_spelled = extent_source === nothing ? nothing : (; extent_source)
    mu = mean === :zero ? (covariance ? Expr(:call, :zeros, something(extent, n)) : 0.0) :
        mean isa AbstractVector ? (isnothing(mean_source) ? literal(mean) :
            _rk_prior_array_name(mean_source)) :
        _rk_prior_argument_expr(first(prior.args), target, data, consts, aliases,
            parameters, assign_names)
    if covariance
        rows = [Expr(:row, Float64.(scale[i, :])...) for i in axes(scale, 1)]
        sigma = isnothing(scale_source) ? Expr(:vcat, rows...) : _rk_prior_array_name(scale_source)
        return _RKVectorParameter(target, :mvnormal, (mu, sigma), n, target, extent, extent_spelled)
    end
    sigma = !isnothing(variance_source) ? _rk_ast_dotted(:sqrt, _rk_prior_array_name(variance_source)) :
        scale isa Diagonal ? literal(sqrt.(diag(scale))) :
        scale isa UniformScaling ? sqrt(Float64(scale.λ)) :
        scale isa AbstractVector ? (isnothing(scale_source) ? literal(scale) :
            _rk_prior_array_name(scale_source)) :
        scale isa Real ? _rk_bound_spelling(last(prior.args), Float64(scale), data, target) :
        _rk_resolve_mvnormal_scale(last(prior.args), target, data, consts, aliases,
            parameters, assign_names)
    element = _RKSampledParameter(target, :Normal, (mu, sigma), nothing, target)
    _RKVectorParameter(target, :elementwise, (element,), n, target, extent, extent_spelled)
end
# A sampled scalar standard deviation, `MvNormal(zeros(k), sig)`.
_rk_resolve_mvnormal_scale(arg::_BRMPreparedRef, name, data, consts, aliases,
        parameters, assign_names) = last(_rk_resolve_use_ref(arg.name, consts,
    aliases, parameters, assign_names, "parameter `$name` prior"))
_rk_resolve_mvnormal_scale(arg, name, data, consts, aliases, parameters,
        assign_names) = _rk_prior_argument_expr(arg, name, data, consts,
    aliases, parameters, assign_names)

# `LocationScale(mu, s, TDist(nu))` unwraps to the 3-arg Stan-order
# `:StudentT` plan (`TDist` stays rejected as a bare head). Args stay
# unresolved here (literals or scalar refs); the generic resolution loop
# folds them.
function _rk_locationscale_studentt(prior::_BRMPreparedExpr, name::Symbol)
    prefix = "RK backend"
    spelled = "`LocationScale(mu, s, TDist(nu))`"
    isempty(prior.kwargs) || error(
        "$prefix: parameter `$name` prior must be $spelled; " *
        "keywords are out of slice 1")
    length(prior.args) == 3 || error(
        "$prefix: parameter `$name` prior must be $spelled; a bare " *
        "`TDist` stays rejected in slice 1")
    mu, s, base = prior.args
    base isa _BRMPreparedExpr && base.callable === TDist || error(
        "$prefix: parameter `$name` prior $spelled base must be " *
        "`TDist(nu)` in slice 1")
    isempty(base.kwargs) || error(
        "$prefix: parameter `$name` prior `TDist` base takes no " *
        "keywords in slice 1")
    length(base.args) == 1 || error(
        "$prefix: parameter `$name` prior `TDist` base needs one " *
        "argument; write `TDist(nu)`")
    (:StudentT, (only(base.args), mu, s), nothing)
end

function _rk_check_uniform_bounds(resolved::Vector{Any}, name::Symbol)
    prefix = "RK backend"
    all(v -> v isa Number, resolved) || error(
        "$prefix: parameter `$name` prior `Uniform` bounds must be " *
        "numeric literals in slice 1 (the thin-layer layout derives " *
        "support from values; sampled or assigned bounds are out " *
        "of slice 1)")
    lower, upper = Float64(resolved[1]), Float64(resolved[2])
    all(isfinite, (lower, upper)) && lower < upper || error(
        "$prefix: parameter `$name` prior `Uniform` bounds must be " *
        "finite with `lower < upper` in slice 1")
    nothing
end

# `truncated(Base(args...), lo, hi)` (or its `lower`/`upper` keyword form)
# plans the base family with its unresolved args plus a `(:truncated, lo, hi)`
# support Tuple, which the AST splices back verbatim: RKPPL's normalized
# `truncated` over any scalar prior family, with the interval transform Stan
# uses. A bound is a frozen number (a literal, `Inf`, scalar data, a constant)
# or a live scalar expression (`_rk_truncation_bound`). A zero-location Normal/Cauchy half keeps the
# legacy `:positive` override after its arguments resolve (byte-identical
# `HalfNormal`/`HalfCauchy` emission, `_rk_plan_parameters!`).
function _rk_truncated_prior(prior::_BRMPreparedExpr, name::Symbol, bound,
        spell=(_bound, value) -> value)
    prefix = "RK backend"
    args, kwargs = prior.args, prior.kwargs
    lower, upper = if length(args) == 3 && isempty(kwargs)
        args[2], args[3]
    elseif length(args) == 1 &&
            all(k -> k === :lower || k === :upper, keys(kwargs))
        get(kwargs, :lower, nothing), get(kwargs, :upper, nothing)
    else
        error("$prefix: parameter `$name` truncated prior must be " *
              "`truncated(Base(args...), lower, upper)` or " *
              "`truncated(Base(args...); lower, upper)`")
    end
    inner = args[1]
    inner isa _BRMPreparedExpr || error(
        "$prefix: parameter `$name` truncated prior must wrap a " *
        "distribution call in slice 1")
    admitted = join((k for k in _RK_SLICE1_PRIOR_ARITY_KEYS if k !== :Flat &&
        k !== :StudentT), ", ") * ", or LocationScale StudentT"
    family, base_args = if inner.callable === LocationScale
        fam, unwrapped, _ = _rk_locationscale_studentt(inner, name)
        (fam, unwrapped)
    else
        inner.callable isa Type || error(
            "$prefix: parameter `$name` truncated prior base " *
            "`$(string(inner.callable))` is out of slice 1 (admitted: " *
            "$admitted)")
        base = nameof(inner.callable)
        # An improper Flat base has no mass to renormalize.
        haskey(_RK_SLICE1_PRIOR_ARITY, base) && base !== :Flat || error(
            "$prefix: parameter `$name` truncated prior base `$base` " *
            "is out of slice 1 (admitted: $admitted)")
        isempty(inner.kwargs) || error(
            "$prefix: parameter `$name` prior keywords are out of slice 1")
        expected = _RK_SLICE1_PRIOR_ARITY[base]
        length(inner.args) == expected || error(
            "$prefix: parameter `$name` truncated prior base `$base` " *
            "needs $expected argument(s), got $(length(inner.args))")
        (base, inner.args)
    end
    lo, hi = bound(lower, :lower), bound(upper, :upper)
    !(lo isa Real && hi isa Real) || lo < hi || error(
        "$prefix: parameter `$name` truncated prior bounds require " *
        "lower < upper, got [$lo, $hi]")
    _rk_check_bound_order(name, lo, hi, "truncated prior bounds")
    (family, base_args, (:truncated, spell(lower, lo), spell(upper, hi)))
end

# A scalar field of the data (including a resolved `name = constant(expr)`) is a
# named numeric constant: a prior argument or bound may name it like a literal
# assignment. `consts` holds its number for the planner's checks; the program
# reads it by name (`_rk_data_scalar`, `_rk_scalar_inputs`).
function _rk_data_constants!(consts::Dict{Symbol,Float64}, data::AbstractDict)
    for (key, value) in data
        _rk_scalar_value(value) && (consts[key] = Float64(value))
    end
    consts
end
_rk_scalar_value(value) = value isa Real && !(value isa Bool)
_rk_data_scalar(name::Symbol, data::AbstractDict) = _rk_scalar_value(get(data, name, nothing))
# What `_RKStructuralPlan.inputs` holds.
_rk_scalar_inputs(data::AbstractDict) = Dict{Symbol,Any}(key => value
    for (key, value) in data if _rk_scalar_value(value))

# Whole matrices read by population components, and fit-role copies of matrices,
# travel with the other named inputs.
function _rk_predictor_inputs(data, predictors, derived)
    inputs = _rk_scalar_inputs(data)
    for spec in derived
        Meta.isexpr(spec.expression, :_rk_fit_input, 1) || continue
        values = only(spec.expression.args)
        values isa AbstractVector || (inputs[spec.name] = values)
    end
    for predictor in predictors, term in predictor.terms
        if _rk_model_offset(term)
            for source in term.columns
                haskey(data, source) && (inputs[source] = data[source])
            end
        end
        haskey(term.options, :matrix_column) || continue
        source = term.options.matrix_column.source
        inputs[source] = data[source]
    end
    inputs
end

function _rk_fold_assignment_consts!(kept, data::AbstractDict,
        parameters::Set{Symbol})
    prefix = "RK backend"
    consts = _rk_data_constants!(Dict{Symbol,Float64}(), data)
    aliases = Dict{Symbol,Symbol}()
    exprs = Dict{Symbol,Any}()
    for assignment in kept
        expression = assignment.expression
        name = assignment.name
        if expression isa Number
            consts[name] = Float64(expression)
        elseif expression isa _BRMPreparedRef
            target = expression.name
            target in parameters && (aliases[name] = target; continue)
            haskey(data, target) && error(
                "$prefix: assignment `$name` aliases data column " *
                "`$target`; reference the column directly")
            aliases[name] = target
        elseif expression isa _BRMPreparedExpr
            exprs[name] = expression
        else
            error("$prefix: assignment `$name` is not a scalar " *
                  "expression; slice 1 admits pure scalar calls over " *
                  "parameters, assignments, and whole-column reductions")
        end
    end
    consts, aliases, exprs
end

function _rk_plan_assignments!(kept, exprs::Dict{Symbol,Any},
        data::AbstractDict, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assign_names::Set{Symbol})
    specs = _RKAssignmentSpec[]
    for assignment in kept
        name = assignment.name
        haskey(exprs, name) || continue
        rewritten = _rk_rewrite_assignment_refs!(exprs[name], consts,
            aliases, parameters, assign_names, data, "assignment `$name`")
        _rk_walk_assignment_expr!(rewritten, name, data,
            parameters, assign_names)
        push!(specs, _RKAssignmentSpec(name, rewritten, name))
    end
    specs
end

# The `=` assignments no response reads that this route can lower, each as its
# own statement so a query finds it by its authored name: a literal or an alias
# is not folded away as a read one is. Nothing reads them, so no other
# statement changes. This route cannot lower every assignment
# (`_rk_assignment_expr_problem`), nor one reading data: it writes a data
# column or scalar that a statement reads into the program as a literal
# (`_rk_define_read_scalars!`, constant folding), so keeping it would make the
# program depend on the rows and refuse a `reprocess` of other data. The caller
# sends a program with such an assignment to the value route.
function _rk_plan_unread_assignments(prepared, referenced,
        data::AbstractDict, consts::Dict{Symbol,Float64},
        aliases::Dict{Symbol,Symbol}, parameters::Set{Symbol},
        assign_names::Set{Symbol})
    specs = _RKAssignmentSpec[]
    names = copy(assign_names)
    for assignment in _brm_statements(prepared.assignments)
        name = assignment.name
        name in referenced && continue
        any(ref -> haskey(data, ref), assignment.dependencies) && continue
        all(ref -> ref in names || ref in parameters || haskey(consts, ref) ||
            haskey(aliases, ref), assignment.dependencies) || continue
        origin = "assignment `$name`"
        expression = _rk_rewrite_assignment_refs!(assignment.expression, consts,
            aliases, parameters, names, data, origin)
        _rk_assignment_expr_problem(expression, name, data, parameters, names;
            origin) === nothing || continue
        push!(specs, _RKAssignmentSpec(name, expression, name))
        push!(names, name)
    end
    specs
end

# The names a sampled parameter's prior arguments or truncation bounds read: a
# bare reference or the operands of a live expression (callee heads excluded).
_rk_argument_symbols!(out, arg::Symbol) = push!(out, arg)
_rk_argument_symbols!(out, arg::Expr) =
    (foreach(a -> _rk_argument_symbols!(out, a), arg.args[2:end]); out)
_rk_argument_symbols!(out, args::Tuple) =
    (foreach(a -> _rk_argument_symbols!(out, a), args); out)
_rk_argument_symbols!(out, _arg) = out

function _rk_gate_acyclic!(parameters::AbstractVector,
        assignments::AbstractVector)
    prefix = "RK backend"
    deps = Dict{Symbol,Vector{Symbol}}()
    for parameter in parameters
        deps[parameter.name] = _rk_argument_symbols!(Symbol[], parameter.args)
        override = parameter.support_override
        override isa Tuple &&
            _rk_argument_symbols!(deps[parameter.name], Base.tail(override))
    end
    for assignment in assignments
        deps[assignment.name] = Symbol[
            ref for ref in _brm_prepared_references(assignment.expression)]
    end
    color = Dict{Symbol,Symbol}()
    function visit(node, stack)
        color[node] = :gray
        for dep in get(deps, node, Symbol[])
            haskey(deps, dep) || continue # data and literals are leaves
            get(color, dep, :white) === :gray && error(
                "$prefix: cyclic reference through `$(join(push!(copy(stack), dep), " -> "))`; " *
                "break the cycle")
            get(color, dep, :white) === :white && visit(dep, push!(copy(stack), dep))
        end
        color[node] = :black
        nothing
    end
    for node in keys(deps)
        get(color, node, :white) === :white && visit(node, Symbol[node])
    end
    nothing
end

# An absent replay response has no values to gate; it stays unbound.
# `open_below`: the response is an interval's lower end, which a row open below
# gives as `-Inf` (`_rk_gate_interval_endpoints`).
_rk_gate_response_values!(family::Symbol, values::_BRMAbsentResponse, response::Symbol,
    interval::Union{Nothing,Tuple{Float64,Float64}} = nothing;
    n_levels=nothing, open_below::Bool=false) = values
function _rk_gate_response_values!(family::Symbol, values::AbstractVector,
        response::Symbol,
        interval::Union{Nothing,Tuple{Float64,Float64}} = nothing;
        n_levels::Union{Nothing,Int}=nothing, open_below::Bool=false)
    prefix = "RK backend"
    any(ismissing, values) && error(
        "$prefix: response `$response` has missing values; wrap it in " *
        "`mi()` to model them")
    if family === :gaussian || family === :student_t
        eltype(values) <: Real || error(
            "$prefix: response `$response` must be real-valued")
        all(y -> isfinite(y) || (open_below && y == -Inf), values) || error(
            "$prefix: response `$response` must be finite" *
            (open_below ? ", or `-Inf` on an interval row open below" : ""))
    elseif family === :von_mises
        # Exact `VonMises` support moves with mu (unknowable here), so
        # only finiteness gates; the kernel returns -Inf out of support
        # (SB `brm_von_mises_lpdf` branch structure). Circular adds the
        # half-open principal interval `[lo, hi)`. Bool excluded either
        # way (thin-layer bind rule, pair contract).
        (eltype(values) <: Real && eltype(values) !== Bool) || error(
            "$prefix: response `$response` must be real-valued")
        all(isfinite, values) || error(
            "$prefix: response `$response` must be finite")
        if interval !== nothing
            lo, hi = interval
            all(y -> lo <= y < hi, values) || error(
                "$prefix: response `$response` must hold values in " *
                "[$lo, $hi)")
        end
    elseif family === :bernoulli_logit
        # Mirrors the thin layer: Bool or 0/1 integers (float 0.0/1.0 fails
        # validation there, so it fails here with BRM-side attribution).
        (eltype(values) <: Integer &&
         all(x -> x == 0 || x == 1, values)) || error(
            "$prefix: response `$response` must be Bool or 0/1 integers")
    elseif family === :bernoulli_probit || family === :bernoulli_cloglog
        (eltype(values) <: Integer &&
         all(x -> x == 0 || x == 1, values)) || error(
            "$prefix: response `$response` must be Bool or 0/1 integers")
    elseif family === :poisson_log || family === :zero_inflated_poisson
        (eltype(values) <: Integer && all(>=(0), values)) || error(
            "$prefix: response `$response` must hold non-negative integers")
    elseif family === :hurdle_poisson
        (eltype(values) <: Integer && all(>=(0), values)) || error(
            "$prefix: response `$response` must hold non-negative integers")
    elseif family === :wald
        # Mirrors the thin layer: strictly positive (y = 0 fails
        # validation there, so it fails here with BRM-side attribution).
        (eltype(values) <: Real && all(>(0), values)) || error(
            "$prefix: response `$response` must hold strictly positive values")
    elseif family === :binomial_logit || family === :beta_binomial_logit
        # Rowwise y <= n is checked once trials cross (below): trials may
        # be a column or a literal, and neither is visible here. The
        # beta-binomial shares the Binomial value rule exactly.
        (eltype(values) <: Integer && all(>=(0), values)) || error(
            "$prefix: response `$response` must hold non-negative integers")
    elseif family === :binomial_probit || family === :binomial_cloglog
        (eltype(values) <: Integer && all(>=(0), values)) || error(
            "$prefix: response `$response` must hold non-negative integers")
    elseif family === :nb2_log || family === :negative_binomial
        (eltype(values) <: Integer && all(>=(0), values)) || error(
            "$prefix: response `$response` must hold non-negative integers")
    elseif family === :gamma_log || family === :lognormal
        # Mirrors the thin layer: strictly positive (y = 0 fails
        # validation there, so it fails here with BRM-side attribution).
        (eltype(values) <: Real && all(>(0), values)) || error(
            "$prefix: response `$response` must hold strictly positive values")
    elseif family === :weibull
        # Mirrors the thin layer: strictly positive (y = 0 fails
        # validation there, so it fails here with BRM-side attribution).
        (eltype(values) <: Real && all(>(0), values)) || error(
            "$prefix: response `$response` must hold strictly positive values")
    elseif family === :exponential_log
        # Mirrors the thin layer: non-negative reals, Bool excluded
        # (y = 0 is valid there — the density is finite — so it is
        # valid here; only negatives and Bool fail, with BRM-side
        # attribution).
        (eltype(values) <: Real && eltype(values) !== Bool) || error(
            "$prefix: response `$response` must be real-valued")
        all(>=(0), values) || error(
            "$prefix: response `$response` must hold non-negative values")
    elseif family === :categorical_logit || family === :ordinal ||
            family === :categorical
        # Recoded against the fitted levels (`_rk_leveled_levels`): 1..K,
        # with K the fit's level count. The program states K (K − 1 class
        # locations plus the reference, or the simplex length), so the rows
        # may hold any subset of 1..K (RKPPL 0.1.168): a replay's held-out
        # rows set to one class, a declared level with no rows. Without a
        # stated K, K is the largest code and every level must appear.
        (eltype(values) <: Integer && eltype(values) !== Bool) || error(
            "$prefix: response `$response` must hold integers 1..K " *
            "(recoded levels)")
        if n_levels === nothing
            K = isempty(values) ? 0 : maximum(values)
            all(x -> 1 <= x <= K, values) && length(unique(values)) == K ||
                error("$prefix: response `$response` must hold every one of " *
                      "its $K levels (recoded 1..$K, no gaps)")
        else
            all(x -> 1 <= x <= n_levels, values) ||
                error("$prefix: response `$response` must hold codes in " *
                      "1..$n_levels, its $n_levels fitted levels")
        end
    elseif family === :ordered_logit
        # Raw-integer coding (SB compat); contiguity is planned in
        # `_rk_ordered_levels` — re-assert the eltype half of the bind rule.
        (eltype(values) <: Integer && eltype(values) !== Bool) || error(
            "$prefix: response `$response` `OrderedLogistic` expects " *
            "integer outcome data, got $(eltype(values))")
    elseif family === :beta_logit
        # Mirrors the thin layer: strictly inside (0, 1).
        (eltype(values) <: Real && all(x -> 0 < x < 1, values)) || error(
            "$prefix: response `$response` must hold values strictly " *
            "inside (0, 1)")
    elseif family === :mvnormal_cholesky
        # Mirrors the thin layer: one raw numeric column per outcome
        # (complete aligned rows pack in the peel; the finite check
        # re-asserts the bind rule here with BRM attribution).
        eltype(values) <: Real || error(
            "$prefix: response `$response` must be real-valued")
        all(isfinite, values) || error(
            "$prefix: response `$response` must be finite")
    end
    values
end

# A count response's trials on every row: a literal repeats, and a column must
# hold non-negative integers.
function _rk_trials_rows(spec, columns::Dict{Symbol,AbstractVector}, n_obs::Int)
    prefix, trials = "RK backend", spec.trials
    n = if trials isa Int
        fill(trials, n_obs)
    else
        raw = columns[trials]
        eltype(raw) <: Integer || error(
            "$prefix: response `$(spec.response)` trials column " *
            "`$trials` must hold integers")
        raw
    end
    all(>=(0), n) || error(
        "$prefix: response `$(spec.response)` trials must be " *
        "non-negative every row")
    n
end

# Binomial trials validation once columns cross: integer trials, no
# missing (covered by the crossed-columns gate for columns; literals
# are validated at classification), and y <= n every row.
function _rk_gate_trials_values!(specs::AbstractVector,
        columns::Dict{Symbol,AbstractVector}, n_obs::Int)
    prefix = "RK backend"
    for spec in specs
        spec.family in (:binomial_logit, :binomial_probit,
            :binomial_cloglog, :beta_binomial_logit) ||
            (spec.family === :mixture && spec.trials !== nothing) || continue
        trials = spec.trials
        n = _rk_trials_rows(spec, columns, n_obs)
        y = columns[spec.response]
        # A design that omits the response has no counts to compare.
        y isa _BRMAbsentResponse && continue
        noun = spec.family === :beta_binomial_logit ? "BetaBinomial2" :
            "Binomial"
        all(y .<= n) || error(
            "$prefix: response `$(spec.response)` exceeds its trials " *
            "(`$trials`) on some row; $noun needs y <= n every row")
    end
    nothing
end

# Multinomial trials validation once columns cross: integer trials and
# row sums meeting trials every row.
function _rk_gate_multinomial_trials!(specs::AbstractVector,
        columns::Dict{Symbol,AbstractVector}, n_obs::Int)
    prefix = "RK backend"
    for spec in specs
        spec.family === :multinomial || continue
        trials = spec.trials
        n = _rk_trials_rows(spec, columns, n_obs)
        counts = [columns[c] for c in [spec.response; spec.count_columns...]]
        sums = [sum(row) for row in zip(counts...)]
        bad = findfirst(i -> sums[i] != n[i], 1:length(sums))
        isnothing(bad) || error(
            "$prefix: response `$(spec.response)` count rows must sum to " *
            "their trials (`$trials`) every row; first mismatch at row $bad")
    end
    nothing
end

Base.@nospecializeinfer function _rk_peel_observation(@nospecialize(brmi::BRMI), observation)
    prefix = "RK backend"
    observation.lhs isa JointResponseColumn &&
        return _rk_peel_joint_observation(observation)
    observation.lhs isa NamedColumn || error(
        "$prefix: response `$(observation.key)` is not a plain response " *
        "column (slice 1 admits plain response columns and `[y1, ...]` " *
        "joint responses only)")
    parent(observation.lhs) isa DataColumn || error(
        "$prefix: response `$(observation.key)` carries a response " *
        "decorator or link; slice 1 admits plain response columns only")
    rhs = observation.rhs
    rhs isa ExprColumn || error(
        "$prefix: response `$(observation.key)` likelihood must be a " *
        "distribution call")
    raw_response = _brm_data_vec(
        observation.key, parent(parent(observation.lhs)))
    raw_response = _brm_observation_rows(
        raw_response, _brm_distribution_shape(rhs))
    weight_plan = _brm_observation_weight_plan(
        rhs, observation.key, raw_response; prefix)
    if !isnothing(weight_plan)
        # Analytic weights are a Normal's precision: observed, absent and
        # replayed rows all read `Normal(m, s ./ sqrt.(k))` (`_RKPrecisionWeights`).
        precision = weight_plan.kind === :analytic &&
            getf(weight_plan.distribution) === Normal
        precision || weight_plan.kind in (:frequency, :power) || error(
            "$prefix: response `$(observation.key)` weights are " *
            "$(weight_plan.kind); slice 1 admits frequency/power " *
            "objective weights and Normal precision weights only")
        rhs = weight_plan.distribution
    end
    modifier = _brm_response_modifier_plan(rhs;
        prefix="$prefix: response `$(observation.key)`")
    if !isnothing(modifier)
        modifier.kind in (:truncated, :censored, :interval_censored, :coarsened) || error(
            "$prefix: response `$(observation.key)` modifier " *
            "`$(modifier.kind)` is out of slice 1")
        rhs = modifier.base
        rhs isa ExprColumn || error(
            "$prefix: response `$(observation.key)` bounded base must be " *
            "a distribution call")
    end
    (; key=observation.key, rhs, raw_response, weight_plan, modifier,
        joint_outcomes=Symbol[])
end

# Joint correlated-outcomes peel (SB `[y1..yK] ~ MvNormalCholesky(...)`):
# the vector LHS takes the explicit joint family only (row weights and
# bounded evidence change the head, so they fail here with attribution),
# and the outcomes pack to complete aligned row vectors (missingness
# fails at packing — the joint density never drops or factorizes
# missing outcome patterns). `raw_response` is the row-vector
# collection (its length is the observation axis); Phase 5 unpacks one
# raw numeric column per outcome.
function _rk_peel_joint_observation(observation)
    prefix = "RK backend"
    outcomes = collect(Symbol, joint_response_names(observation.lhs))
    rhs = observation.rhs
    rhs isa ExprColumn || error(
        "$prefix: response `$(observation.key)` likelihood must be a " *
        "distribution call")
    head = getf(rhs)
    head === MvNormalCholesky || error(
        "$prefix: vector response $outcomes supports the explicit " *
        "joint family `MvNormalCholesky(means, factor)`; got " *
        "`$(head isa Function || head isa Type ? nameof(head) : head)`" *
        (head === weighted ?
            " (row weights on a joint density are out of slice)" :
            head === truncated || head === censored ||
                head === interval_censored ?
            " (bounded joint responses are out of slice)" : ""))
    rows = _brm_joint_response_values(observation.lhs; prefix)
    raw_outcomes = Tuple(parent(parent(column)) for column in
        joint_response_columns(observation.lhs))
    (; key=observation.key, rhs, raw_response=rows, raw_outcomes, weight_plan=nothing,
        modifier=nothing, joint_outcomes=outcomes)
end

function _rk_referenced_predictors(program, rhs, response::Symbol)
    prefix = "RK backend"
    referenced = _brm_reachable_operations(
        program, _brm_prepared_references(_brm_prepare_expr(rhs)))
    names = Symbol[node.name for node in program.operations
                   if node.role === :predictor && node.name in referenced]
    isempty(names) && error(
        "$prefix: response `$response` does not reference a linear " *
        "predictor; slice 1 lowers likelihoods of a declared linear " *
        "predictor (`mu ~ 1 + x`)")
    length(names) > 2 && error(
        "$prefix: response `$response` references several linear " *
        "predictors ($(join(names, ", "))); a response feeds at most " *
        "two (location plus a scale/shape predictor)")
    names
end

# CategoricalLogit references K-1 predictors positionally (class order
# 2..K follows argument order). Each argument must name a declared
# linear predictor; returns the names in order (possibly empty — the
# K=1-or-mismatch shape resolves against observed levels in Phase 5).
function _rk_categorical_refs(program, rhs::ExprColumn, response::Symbol)
    prefix = "RK backend"
    declared = Set{Symbol}(node.name for node in program.operations
        if node.role === :predictor)
    # A class-block predictor holds every non-reference class's logit.
    block = _brm_class_block_ref(rhs)
    if block !== nothing
        block in declared || error(
            "RK backend: internal: response `$response` reads the class-block " *
            "predictor `$block`, which is not a declared linear predictor")
        return Symbol[block]
    end
    names = Symbol[]
    for arg in getargs(rhs)
        arg isa NamedColumn && name(arg) in declared || error(
            "$prefix: response `$response` `CategoricalLogit` argument " *
            "`$(arg isa NamedColumn ? name(arg) : arg)` is not a declared " *
            "linear predictor; write one `eta_j ~ ...` predictor per " *
            "non-reference class")
        push!(names, name(arg))
    end
    length(unique(names)) == length(names) || error(
        "$prefix: response `$response` `CategoricalLogit` repeats a " *
        "predictor ($(join(names, ", "))) — one linear predictor per " *
        "non-reference class")
    names
end

# Joint correlated-outcomes means resolve positionally (outcome order):
# one declared linear predictor per outcome. Scalar, data-backed, and
# expression means are SB-only — the thin layer takes one identity-link
# predictor per outcome, so anything else fails closed here.
function _rk_joint_refs(program, rhs::ExprColumn, response::Symbol,
        outcomes::Vector{Symbol})
    prefix = "RK backend"
    isempty(outcomes) && error(
        "$prefix: response `$response` `MvNormalCholesky` is joint-only; " *
        "write `[y1, y2] ~ MvNormalCholesky([mu1, mu2], L)` with a " *
        "vector response")
    args = getargs(rhs)
    length(args) == 2 || error(
        "$prefix: response `$response` `MvNormalCholesky(means, factor)` " *
        "needs exactly two arguments")
    means = args[1]
    means isa AbstractVector || error(
        "$prefix: response `$response` `MvNormalCholesky` means must use " *
        "vector syntax `[mu1, mu2, ...]`, got $(typeof(means))")
    K = length(outcomes)
    length(means) == K || error(
        "$prefix: response `$response` has $K outcomes but " *
        "`MvNormalCholesky` received $(length(means)) means (one mean " *
        "per outcome, in outcome order)")
    declared = Set{Symbol}(node.name for node in program.operations
        if node.role === :predictor)
    names = Symbol[]
    for m in means
        m isa NamedColumn && name(m) in declared || error(
            "$prefix: response `$response` joint mean " *
            "`$(m isa NamedColumn ? name(m) : m)` is not a " *
            "declared linear predictor; the RK slice admits one " *
            "identity-link predictor per outcome (`mu_j ~ ...`)")
        push!(names, name(m))
    end
    length(unique(names)) == length(names) || error(
        "$prefix: response `$response` joint means repeat a predictor " *
        "($(join(names, ", "))) — one linear predictor per outcome)")
    names
end

# ---- leveled responses (categorical / ordinal / multinomial) ----
const _RK_LEVELED_FAMILIES =
    Set{Symbol}([:categorical_logit, :ordered_logit, :ordinal,
        :multinomial, :categorical])

# Recoded 1..K levels for a leveled vector response (SB's
# `_brm_response_levels`: sort(unique) order, reference = level 1). The levels
# are the fit's (`_brm_fitted_levels`): on a replay the rows are coded against
# the training levels, and a label the fit never saw is refused by name, as
# the emitted level table (`_rk_response_level_table!`) codes them.
function _rk_leveled_levels(response::Symbol, raw::AbstractVector)
    prefix = "RK backend"
    raw isa AbstractVector || error(
        "$prefix: response `$response` must be an observed vector")
    prepared = _brm_response_levels(response, raw;
        training=(; levels=_brm_fitted_levels(response, raw)), prefix)
    K = prepared.fit.n_levels
    K >= 1 || error(
        "$prefix: response `$response` has no observed levels")
    (prepared.response, K, prepared.fit.levels)
end

# A coded response's level table is a fitted value of the graph, as a
# grouping's levels are: the levels of a fit-role copy of the response,
# `y_fit_levels = brm_fit_levels(y_fit)`, which `brm_prepared_indices` codes the
# rows against. So one program serves every label set of the response (user
# principle 0ikeidi: data values are runtime inputs; 0pde95i: computed in the
# graph), a frozen replay codes its rows against the training levels, and a
# data-free replay binds the exported fitted levels (`brm_fitted_state`).
function _rk_response_level_table!(derived::Vector{_RKDerivedSpec},
        columns::AbstractDict{Symbol}, taken::Set{Symbol}, key::Symbol,
        raw::AbstractVector)
    fit = _rk_fit_input!(derived, columns, taken, key, _brm_fit_input_source(key, raw))
    Expr(:_rk_data_preparation, :brm_fit_levels, fit)
end

# `y_min ~ coarsened(Ordinal(...); upper = y_max)`: an observed row's range
# of categories. An omitted response (a replay design) has none.
_rk_is_coarsened(entry) = entry.modifier !== nothing &&
    entry.modifier.kind === :coarsened &&
    !(entry.raw_response isa _BRMAbsentResponse)

# Both ends of a coarsened row are coded in the graph against the response's
# level table: the response as its level position minus one, the open lower
# end of RKPPL's `interval_censored` event `(lower, upper]`, and the upper
# labels as their positions. Returns the coded upper column's name. The codes
# are checked here, against the same fitted levels, so a label outside them or
# an upper category before its lower one is refused by row.
function _rk_plan_coarsened!(derived::Vector{_RKDerivedSpec},
        columns::AbstractDict{Symbol}, taken::Set{Symbol}, entry, raw::Symbol,
        levels, data::AbstractDict)
    upper_labels = _brm_coarsened_upper_labels(entry.modifier.upper, data)
    _brm_coarsened_codes(entry.key,
        _brm_fitted_levels(entry.key, entry.raw_response),
        entry.raw_response, upper_labels; prefix="RK backend")
    push!(derived, _RKDerivedSpec(entry.key,
        Expr(:_rk_data_preparation, :brm_prepared_indices_below, raw, levels),
        entry.key))
    upper_raw = _rk_mint_generated!(taken, columns, string(entry.key, "_upper_raw"))
    columns[upper_raw] = upper_labels
    upper = _rk_mint_generated!(taken, columns, string(entry.key, "_upper"))
    push!(derived, _RKDerivedSpec(upper,
        Expr(:_rk_data_preparation, :brm_prepared_indices, upper_raw, levels),
        entry.key))
    upper
end

# OrderedLogistic keeps SB's raw-integer coding (K = max(y)): no recode,
# since recoding would change the cutpoint count and the posterior. Gaps
# fail closed — the thin layer needs exact 1..K coverage. K is the fit's:
# on a frozen replay the training response's levels, so a design's outcomes
# (or an omitted response) bind to the fitted program. The outcomes are bound
# as the data hold them.
function _rk_ordered_levels(response::Symbol, raw::AbstractVector)
    prefix = "RK backend"
    (eltype(raw) <: Integer && eltype(raw) !== Bool) || error(
        "$prefix: response `$response` `OrderedLogistic` expects integer " *
        "outcome data, got $(eltype(raw))")
    levels = _brm_fitted_levels(response, raw)
    any(x -> x < 1, levels) && error(
        "$prefix: response `$response` `OrderedLogistic` expects positive " *
        "integer outcome data")
    K = isempty(levels) ? 0 : Int(maximum(levels))
    K >= 1 || error(
        "$prefix: response `$response` has no observed levels")
    levels == 1:K || error(
        "$prefix: response `$response` holds non-contiguous levels " *
        "($(join(levels, ", "))); SB accepts gappy " *
        "`OrderedLogistic` levels, but RK needs recoded contiguous 1..K — " *
        "recode the response or drop empty levels")
    (_rk_check_ordered_outcomes(response, raw, K), K)
end

# A frozen replay's outcomes lie in the fitted levels 1..K; an omitted
# response has none.
_rk_check_ordered_outcomes(response::Symbol, raw::_BRMAbsentResponse, K::Int) = raw
function _rk_check_ordered_outcomes(response::Symbol, raw::AbstractVector, K::Int)
    for value in raw
        1 <= value <= K || error(
            "RK backend: response `$response` `OrderedLogistic` outcome $value " *
            "lies outside the fitted levels 1..$K")
    end
    raw
end

# The shared-simplex source of a multinomial/categorical response: a
# `Dirichlet`-sampled vector parameter (data columns and other
# parameters fail closed — the thin layer takes a simplex latent only).
function _rk_simplex_source(arg, response::Symbol,
        vectors::Dict{Symbol,_RKVectorParameter})
    prefix = "RK backend"
    arg isa NamedColumn || error(
        "$prefix: response `$response` probabilities must be a " *
        "`Dirichlet`-sampled parameter (`s ~ Dirichlet(...)`)")
    parent(arg) isa DataColumn && error(
        "$prefix: response `$response` probabilities cannot be a data " *
        "column; declare a shared simplex (`s ~ Dirichlet(...)`) — fixed " *
        "probability vectors are out of slice 1")
    sname = name(arg)
    haskey(vectors, sname) || error(
        "$prefix: response `$response` probabilities `$(sname)` must be a " *
        "`Dirichlet`-sampled parameter (`$(sname) ~ Dirichlet(...)`)")
    (sname, vectors[sname].size)
end

# Ordinal extras: `discrimination` (a positive literal, a raw data
# column, or a `log()` linear predictor — the modeled scale, positive by
# construction via `exp`) and `per_threshold` (a tuple of raw numeric
# design columns, StoppingRatio only). These are thin-layer IR fields
# (`LikelihoodSpec` discrimination/threshold_columns/threshold_coefs):
# the AST spells the plain three-positional ordinal and the extension
# carries the extras plan-level (the surface takes no extras).
function _rk_ordinal_discrimination(raw, response::Symbol,
        predictor_specs::AbstractVector)
    prefix = "RK backend"
    raw === nothing && return (nothing, Symbol[])
    if raw isa Number
        value = Float64(raw)
        isfinite(value) && value > 0 || error(
            "$prefix: response `$response` ordinal discrimination must be " *
            "finite and strictly positive, got $(repr(raw))")
        return (value, Symbol[])
    end
    raw isa NamedColumn || error(
        "$prefix: response `$response` ordinal discrimination must be a " *
        "positive literal, a raw data column, or a `log()` linear " *
        "predictor, got $(repr(raw))")
    sname = name(raw)
    known = findfirst(spec -> spec.name === sname, predictor_specs)
    if known !== nothing
        # Predictor-first, mirroring the thin layer (a name that is both
        # a predictor and a data column fails closed at hygiene).
        spec = predictor_specs[known]
        spec.link === :log || error(
            "$prefix: response `$response` discrimination predictor " *
            "`$sname` must be a `log()` linear predictor (a modeled scale " *
            "is positive by construction via `exp`); got a $(spec.link)-link " *
            "predictor — write `log($sname) ~ ...`")
        bad = unique!([term.kind for term in spec.terms if
            !(term.kind in (:intercept, :continuous, :factor, :offset))])
        isempty(bad) || error(
            "$prefix: response `$response` discrimination predictor " *
            "`$sname` uses $(join(bad, ", ")) terms; a modeled scale " *
            "admits population terms only (intercept, continuous, " *
            "factor, offset)")
        return (sname, Symbol[])
    end
    parent(raw) isa DataColumn || error(
        "$prefix: response `$response` ordinal discrimination `$sname` is " *
        "neither a declared `log()` linear predictor nor a raw data " *
        "column (sampled parameters and assignments are not admitted — " *
        "the thin layer takes literals, data columns, and log-link " *
        "predictors only)")
    values = parent(parent(raw))
    values isa AbstractVector{<:Real} &&
        all(x -> isfinite(x) && x > 0, values) || error(
        "$prefix: response `$response` ordinal discrimination data " *
        "`$sname` must contain only finite positive values")
    (sname, [sname])
end

function _rk_ordinal_threshold_columns(raw, response::Symbol, n_obs::Int)
    prefix = "RK backend"
    raw isa Tuple || error(
        "$prefix: response `$response` `per_threshold` expects a tuple " *
        "of raw numeric columns, for example `per_threshold=(treat,)`")
    names = Symbol[]
    for term in raw
        term isa NamedColumn && parent(term) isa DataColumn || error(
            "$prefix: response `$response` `per_threshold` currently " *
            "accepts only raw numeric data columns; got $(typeof(term))")
        key = name(term)
        values = parent(parent(term))
        values isa AbstractVector{<:Real} || error(
            "$prefix: response `$response` threshold predictor `$key` " *
            "must be numeric, got $(typeof(values))")
        length(values) == n_obs || error(
            "$prefix: response `$response` threshold predictor `$key` " *
            "has $(length(values)) rows; outcome `$response` has $n_obs")
        all(isfinite, values) || error(
            "$prefix: response `$response` threshold predictor `$key` " *
            "contains non-finite values")
        push!(names, key)
    end
    length(unique(names)) == length(names) || error(
        "$prefix: response `$response` threshold columns repeat a column " *
        "($(join(names, ", "))); the thin layer takes distinct design " *
        "columns)")
    names
end

function _rk_ordinal_extras(rhs::ExprColumn, response::Symbol,
        structure::Symbol, K::Int, n_obs::Int,
        predictor_specs::AbstractVector)
    prefix = "RK backend"
    kwargs = getkwargs(rhs)
    for key in keys(kwargs)
        key === :discrimination || key === :per_threshold || error(
            "$prefix: response `$response` `Ordinal` takes only " *
            "`discrimination` and `per_threshold` keywords, got `$key`")
    end
    discrimination, crossed = _rk_ordinal_discrimination(
        get(kwargs, :discrimination, nothing), response, predictor_specs)
    threshold_columns = _rk_ordinal_threshold_columns(
        get(kwargs, :per_threshold, ()), response, n_obs)
    structure === :cumulative && !isempty(threshold_columns) && error(
        "$prefix: response `$response` `per_threshold` is currently " *
        "supported for `StoppingRatio()` only; unrestricted cumulative " *
        "category-specific effects can make cumulative probabilities " *
        "non-monotone")
    threshold_coefs = nothing
    coef_implicit = _RKVectorParameter[]
    if !isempty(threshold_columns)
        threshold_coefs = Symbol(response, :_threshold_beta)
        push!(coef_implicit, _RKVectorParameter(threshold_coefs,
            :vector_normal, (0.0, 1.0),
            (K - 1) * length(threshold_columns), threshold_coefs))
    end
    (discrimination, threshold_columns, threshold_coefs,
        [crossed; threshold_columns], coef_implicit)
end

# Defaults for non-leveled families (the thin-layer leaves these at
# defaults too).
function _rk_unleveled(entry, predictor::Symbol)
    (; predictor, n_levels=nothing, thresholds=nothing,
        extra_predictors=Symbol[], count_columns=Symbol[],
        ordinal_structure=nothing, discrimination=nothing,
        threshold_columns=Symbol[], threshold_coefs=nothing,
        response_values=entry.raw_response, cross_columns=Symbol[])
end

# The joint factor stem off a classified `MvNormalCholesky` RHS (the
# classify arm guarantees the two-argument shape with a named factor).
_rk_joint_stem(rhs::ExprColumn) = name(getargs(rhs)[2])

# Joint correlated-outcomes response spec: the lead outcome takes
# `response`, the tail `extra_responses`, the tail means ride the
# reused `extra_predictors`, and the LKJ stem links explicitly. Each
# outcome crosses as its own raw numeric column (the thin layer binds
# K columns, row-aligned by the uniform-`n_obs` rule).
function _rk_plan_joint_response!(entry, link::Symbol, predictor::Symbol,
        extra::Vector{Symbol}, evidence::_RKResponseEvidence,
        columns::Dict{Symbol,AbstractVector})
    prefix = "RK backend"
    outcomes = entry.joint_outcomes
    K = length(outcomes)
    K >= 2 || error(
        "$prefix: internal: joint response `$(entry.key)` has fewer " *
        "than two outcomes")
    length(extra) == K - 1 || error(
        "$prefix: internal: joint response `$(entry.key)` has $K " *
        "outcomes but $(1 + length(extra)) mean predictors")
    stem = _rk_joint_stem(entry.rhs)
    for (outcome, column) in zip(outcomes, entry.raw_outcomes)
        column isa AbstractVector || error(
            "$prefix: joint response outcome `$outcome` has no original data column")
        columns[outcome] = _rk_gate_response_values!(
            :mvnormal_cholesky, column, outcome)
    end
    _RKLikelihoodSpec(:mvnormal_cholesky, link, first(outcomes), predictor,
        nothing, nothing, nothing, evidence, entry.key, nothing, nothing,
        nothing, extra, Symbol[], nothing, nothing, Symbol[], nothing,
        outcomes[2:end], stem, _RKMixtureComponent[], nothing, nothing,
        nothing, nothing, nothing)
end

# Validate the shape at each use. A simplex or factor may have no reader,
# and using it in a legal position does not make it a scalar elsewhere.
function _rk_gate_response_parameters!(response_specs::AbstractVector,
        parameters::AbstractVector, vector_by_name::Dict{Symbol,_RKVectorParameter},
        assignment_names::Set{Symbol})
    prefix = "RK backend"
    stems = Dict{Symbol,Int}()
    for spec in parameters
        spec.family === :LKJCovarianceFactor || continue
        stems[spec.name] = spec.args[1]
        # A sampled scale hyperparameter θ must be scalar: a
        # vector-valued θ sails through the name table and fails
        # thin-side, so it fails here instead.
        theta = spec.args[2]
        theta isa Symbol || continue
        theta in assignment_names && continue
        any(p -> p.name === theta &&
            p.family !== :LKJCovarianceFactor, parameters) || error(
            "$prefix: parameter `$(spec.name)` joint-factor scale " *
            "`$theta` is not a scalar parameter or assignment " *
            "(sampled scales ride the scalar-prior shape)")
    end
    function check_scalar(arg, response)
        arg isa Symbol || return
        family = if haskey(stems, arg)
            :LKJCovarianceFactor
        elseif haskey(vector_by_name, arg) &&
                vector_by_name[arg].family === :simplex_dirichlet
            :Dirichlet
        else
            return
        end
        error("$prefix: parameter `$arg` is declared `$family`-sampled " *
              "but response `$response` uses it as a scalar")
    end
    used = Set{Symbol}()
    for spec in response_specs
        for arg in (spec.scale, spec.nu, spec.zero_inflation, spec.discrimination)
            check_scalar(arg, spec.response)
        end
        for component in spec.mixture_components
            check_scalar(component.location, spec.response)
            check_scalar(component.scale, spec.response)
        end
        spec.mixture_weights isa _RKMixtureComplement &&
            check_scalar(spec.mixture_weights.parameter, spec.response)
        spec.family === :mvnormal_cholesky || continue
        stem = spec.factor
        K = 1 + length(spec.extra_responses)
        haskey(stems, stem) || error(
            "$prefix: response `$(spec.label)` joint factor `$stem` " *
            "must name an `LKJCovarianceFactor` declaration " *
            "(`$stem ~ LKJCovarianceFactor($K; ...)` before the response)")
        stems[stem] == K || error(
            "$prefix: response `$(spec.label)` has $K ordered outcomes " *
            "but factor `$stem` has dimension $(stems[stem])")
        stem in used && error(
            "$prefix: factor `$stem` feeds two joint responses; one " *
            "factor per joint response (declare one stem per " *
            "`[..] ~ MvNormalCholesky(..)` statement)")
        push!(used, stem)
    end
    nothing
end

# Size the implicit thresholds from the fitted response. OrderedLogistic uses
# the largest code (gaps are possible on the value route), while Ordinal codes
# the response against its fitted level table.
function _rk_threshold_vector!(derived, columns, taken, response, raw, name,
        family, size; ordered_logit=false)
    count = if ordered_logit
        fit = _rk_fit_input!(derived, columns, taken, response,
            _brm_fit_input_source(response, raw))
        Expr(:call, :Int, Expr(:call, :maximum, fit))
    else
        levels = _rk_response_level_table!(derived, columns, taken, response, raw)
        Expr(:call, :length, levels)
    end
    extent = _rk_ast_fresh_name(string(name, "_length"), taken)
    push!(derived, _RKDerivedSpec(extent, Expr(:call, :-, count, 1), name))
    _RKVectorParameter(name, family, (0.0, 1.0), size, name, nothing, extent)
end

_rk_threshold_extent(v::_RKVectorParameter) = something(v.spelled, v.size)
_rk_threshold_extent(vectors, thresholds) =
    only(_rk_threshold_extent(v) for v in vectors if v.name === thresholds)

# Leveled spec fields for one response. Appends implicit threshold
# vectors (cutpoints/thresholds/coefs) to `implicit`; multinomial count
# columns split in the caller (`response_values === nothing` marks it).
function _rk_plan_leveled!(entry, family::Symbol,
        predictor::Union{Symbol,Nothing}, extra::Vector{Symbol},
        implicit::Vector{_RKVectorParameter},
        vectors::Dict{Symbol,_RKVectorParameter}, data::AbstractDict,
        predictor_specs::AbstractVector, derived, columns, taken)
    prefix = "RK backend"
    key, rhs, raw = entry.key, entry.rhs, entry.raw_response
    if family === :categorical_logit
        recoded, K, levels = _rk_leveled_levels(key, raw)
        # A class block's one predictor has a column per non-reference class,
        # however many the level table holds.
        if _brm_class_block_ref(rhs) !== nothing
            K >= 2 || error(
                "$prefix: `CategoricalLogit($key)` has $K outcome level; a " *
                "categorical response needs at least two levels")
            return (; predictor, n_levels=K, thresholds=nothing,
                extra_predictors=Symbol[], count_columns=Symbol[],
                ordinal_structure=nothing, discrimination=nothing,
                threshold_columns=Symbol[], threshold_coefs=nothing,
                response_values=recoded, cross_columns=Symbol[], class_rows=true)
        end
        n_nonref = 1 + length(extra)
        K == 1 + n_nonref || error(
            "$prefix: `CategoricalLogit($key)` observed $K outcome levels " *
            "but received $n_nonref non-reference predictors; expected " *
            "$(K - 1). Outcome level order is $(collect(levels)).")
        return (; predictor, n_levels=K, thresholds=nothing,
            extra_predictors=extra, count_columns=Symbol[],
            ordinal_structure=nothing, discrimination=nothing,
            threshold_columns=Symbol[], threshold_coefs=nothing,
            response_values=recoded, cross_columns=Symbol[])
    elseif family === :ordered_logit
        union!(taken, keys(data))
        recoded, K = _rk_ordered_levels(key, raw)
        cut = Symbol(key, :_cutpoints)
        push!(implicit, _rk_threshold_vector!(derived, columns, taken, key, raw,
            cut, :ordered_normal, K - 1; ordered_logit=true))
        return (; predictor, n_levels=K, thresholds=cut,
            extra_predictors=Symbol[], count_columns=Symbol[],
            ordinal_structure=nothing, discrimination=nothing,
            threshold_columns=Symbol[], threshold_coefs=nothing,
            response_values=recoded, cross_columns=Symbol[])
    elseif family === :ordinal
        union!(taken, keys(data))
        recoded, K, _ = _rk_leveled_levels(key, raw)
        structure = _brm_ordinal_tag(getargs(rhs)[1], OrdinalStructure;
            prefix) isa Cumulative ? :cumulative : :stopping
        (discrimination, threshold_columns, threshold_coefs, cross,
            coef_implicit) = _rk_ordinal_extras(rhs, key, structure, K,
            length(raw), predictor_specs)
        append!(implicit, coef_implicit)
        thresh = Symbol(key, :_thresholds)
        vfam = structure === :cumulative ? :ordered_normal : :vector_normal
        push!(implicit, _rk_threshold_vector!(derived, columns, taken, key, raw,
            thresh, vfam, K - 1))
        return (; predictor, n_levels=K, thresholds=thresh,
            extra_predictors=Symbol[], count_columns=Symbol[],
            ordinal_structure=structure, discrimination, threshold_columns,
            threshold_coefs, response_values=recoded,
            cross_columns=cross)
    elseif family === :categorical
        recoded, K, _ = _rk_leveled_levels(key, raw)
        simplex, ssize = _rk_simplex_source(getargs(rhs)[1], key, vectors)
        ssize == K || error(
            "$prefix: response `$key` has $K outcome levels but simplex " *
            "`$simplex` has $ssize categories; sizes must agree")
        return (; predictor=simplex, n_levels=K, thresholds=nothing,
            extra_predictors=Symbol[], count_columns=Symbol[],
            ordinal_structure=nothing, discrimination=nothing,
            threshold_columns=Symbol[], threshold_coefs=nothing,
            response_values=recoded, cross_columns=Symbol[])
    else # :multinomial
        simplex, ssize = _rk_simplex_source(getargs(rhs)[2], key, vectors)
        matrix = get(data, key, nothing)
        matrix isa AbstractMatrix || error(
            "$prefix: response `$key` `Multinomial` needs an n×K integer " *
            "count matrix, got $(typeof(matrix))")
        (eltype(matrix) <: Integer && eltype(matrix) !== Bool &&
            all(>=(0), matrix)) || error(
            "$prefix: response `$key` `Multinomial` count matrix must " *
            "hold non-negative integers")
        K = size(matrix, 2)
        K >= 1 || error(
            "$prefix: response `$key` `Multinomial` needs at least one " *
            "category")
        ssize == K || error(
            "$prefix: response `$key` has $K count columns but simplex " *
            "`$simplex` has $ssize categories; sizes must agree")
        tails = [Symbol(key, :_count_, k) for k in 2:K]
        return (; predictor=simplex, n_levels=K, thresholds=nothing,
            extra_predictors=Symbol[], count_columns=tails,
            ordinal_structure=nothing, discrimination=nothing,
            threshold_columns=Symbol[], threshold_coefs=nothing,
            response_values=nothing, cross_columns=Symbol[])
    end
end

# Split a multinomial n×K count matrix into the lead response column
# (category 1, under the response key) plus K−1 raw tail columns.
function _rk_split_multinomial_counts!(columns::Dict{Symbol,AbstractVector},
        key::Symbol, matrix::AbstractMatrix, tails::Vector{Symbol}, derived, taken)
    prefix = "RK backend"
    size(matrix, 2) == 1 + length(tails) || error(
        "$prefix: internal: multinomial tail names disagree with $key")
    raw = _rk_mint_generated!(taken, columns, string(key, "_matrix"))
    columns[raw] = [matrix]
    columns[key] = Int.(vec(matrix[:, 1]))
    for (k, name) in enumerate(tails)
        columns[name] = Int.(vec(matrix[:, k + 1]))
    end
    for (k, name) in enumerate([key; tails])
        push!(derived, _RKDerivedSpec(name,
            Expr(:_rk_data_preparation, :brm_matrix_column, raw, k), name))
    end
    nothing
end

# A response's rows; `nothing` for an absent replay response.
_rk_response_rows(values) = length(values)
_rk_response_rows(::_BRMAbsentResponse) = nothing

# The observation axis of a replay design whose responses are all absent: its
# row-aligned columns, which `_rk_gate_crossed_columns!` checks against each
# other.
function _rk_design_rows(columns, mi_packed, statistical_inputs)
    for key in sort!(collect(keys(columns)))
        (key in mi_packed || key in statistical_inputs) && continue
        rows = _rk_response_rows(columns[key])
        rows === nothing || return rows
    end
    error("RK reprocess: `new_data` omits every response and holds no row " *
        "data to evaluate the model at")
end

# The names a structural plan component reads: the fields of a plan struct, its
# expressions and containers. Numeric and string data, callables and other
# packages' values name nothing.
_rk_plan_reads!(names::Set{Symbol}, @nospecialize(x)) =
    _rk_plan_struct_reads!(names, x)
_rk_plan_reads!(names::Set{Symbol}, x::Symbol) = push!(names, x)
_rk_plan_reads!(names::Set{Symbol}, x::Expr) =
    (foreach(arg -> _rk_plan_reads!(names, arg), x.args); names)
_rk_plan_reads!(names::Set{Symbol}, x::_BRMPreparedRef) = push!(names, x.name)
_rk_plan_reads!(names::Set{Symbol}, x::_BRMPreparedExpr) =
    (_rk_plan_reads!(names, x.args); _rk_plan_reads!(names, x.kwargs))
_rk_plan_reads!(names::Set{Symbol}, x::Pair) =
    (_rk_plan_reads!(names, first(x)); _rk_plan_reads!(names, last(x)))
# A predictor's `row_source` gives its row count alone (`length` in the emitted
# program), never its values: `mu ~ 1` takes its rows from the response.
function _rk_plan_reads!(names::Set{Symbol}, x::_RKPredictorSpec)
    for field in fieldnames(_RKPredictorSpec)
        field === :row_source || _rk_plan_reads!(names, getfield(x, field))
    end
    names
end
function _rk_plan_reads!(names::Set{Symbol},
        @nospecialize(x::Union{AbstractArray,Tuple,NamedTuple,AbstractSet,AbstractDict}))
    eltype(x) <: Union{Number,AbstractString} && return names
    foreach(value -> _rk_plan_reads!(names, value), x)
    names
end
function _rk_plan_struct_reads!(names::Set{Symbol}, @nospecialize(x))
    T = typeof(x)
    parentmodule(T) === (@__MODULE__) && startswith(string(nameof(T)), "_RK") ||
        return names
    for field in fieldnames(T)
        isdefined(x, field) && _rk_plan_reads!(names, getfield(x, field))
    end
    names
end

# A response bound read from a data column may hold that side's infinity on a
# row without the bound: `-Inf` below, `Inf` above, including an interval's
# upper end (the right-censored event). RKPPL binds those values and drops that
# side of the row's evidence lazily, in the value and in the gradient
# (ReactiveKernelsPPL 0.1.134, rkppl-use §9), as SBBRMI and the value route
# accept. An interval response is its interval's lower end, so a row open below
# gives `-Inf` there (the event `(-Inf, upper]`). A column read anywhere else
# in the plan, or as both a lower and an upper bound, keeps the finite rule: an
# infinity there is no absent bound.
# Returns each bound column's side, its infinity, and whether it is shared.
function _rk_bound_columns(response_specs::AbstractVector, readers::Set{Symbol})
    bounds = Dict{Symbol,@NamedTuple{side::String,open::Float64,shared::Bool}}()
    for spec in response_specs
        evidence = spec.evidence
        evidence.kind === :coarsened && continue
        lower = _rk_interval_response(spec) ? spec.response : evidence.lower
        for (bound, side, open) in ((lower, "lower", -Inf),
                (evidence.upper, "upper", Inf))
            bound isa Symbol || continue
            previous = get(bounds, bound, nothing)
            clash = previous !== nothing && previous.side != side
            bounds[bound] = (; side=clash ? "both" : side, open,
                shared=clash || (previous !== nothing && previous.shared))
        end
    end
    isempty(bounds) && return bounds
    for spec in response_specs, field in fieldnames(typeof(spec))
        field === :evidence && continue
        # An interval response names its own lower-end column (and labels
        # itself with it); any other read of that column still shares it.
        _rk_interval_response(spec) && field in (:response, :label) && continue
        _rk_plan_reads!(readers, getfield(spec, field))
    end
    for key in collect(keys(bounds))
        key in readers && (bounds[key] = (; bounds[key]..., shared=true))
    end
    bounds
end
_rk_interval_response(spec) = spec.evidence.kind === :interval_censored

function _rk_gate_crossed_columns!(columns::Dict{Symbol,AbstractVector},
        n_obs::Int, mi_packed::Set{Symbol}=Set{Symbol}();
        statistical_inputs::Set{Symbol}=Set{Symbol}(),
        masked_axes::Set{Symbol}=Set{Symbol}(),
        member_sources::Set{Symbol}=Set{Symbol}(),
        bound_columns::AbstractDict=Dict{Symbol,Any}())
    prefix = "RK backend"
    for key in sort!(collect(keys(columns)))
        values = columns[key]
        # An absent replay response holds no values to gate.
        _rk_response_rows(values) === nothing && continue
        # Packed `mi()` columns (observed values + `Jobs` indices) are
        # shorter than `n_obs` by construction (the thin-layer managed
        # exemption); everything else keeps the uniform axis. Pair
        # agreement gates at the call site; finiteness below still applies.
        # Fitted term containers are whole statistical inputs, rather than
        # row-aligned observation columns. Their role comes from the term.
        key in mi_packed || key in statistical_inputs || length(values) == n_obs || error(
            "$prefix: column `$key` has $(length(values)) rows, expected " *
            "$n_obs (one observation axis in slice 1)")
        # A masked-only HSGP axis may hold `missing` in the rows no mask
        # carries; preparation refuses it in a carried row.
        # A membership-only source may mark absent members with `missing`;
        # the member preparation checks its labels and weights together.
        (key in mi_packed || key in masked_axes || key in member_sources) &&
            any(ismissing, values) && continue
        any(ismissing, values) && error(
            "$prefix: column `$key` has missing values; v1 models " *
            "missingness for `mi()` responses only")
        eltype(values) <: Real || continue
        bound = get(bound_columns, key, nothing)
        if bound === nothing
            all(isfinite, values) || error(
                "$prefix: column `$key` must be finite")
        elseif bound.shared
            use = bound.side == "both" ? "as both a lower and an upper bound" :
                "as a response's $(bound.side) bound and elsewhere"
            all(isfinite, values) || error(
                "$prefix: column `$key` must be finite: the model reads it " *
                "$use, so an infinite entry cannot mark a row without that " *
                "bound; give the bound its own column")
        else
            all(v -> isfinite(v) || v == bound.open, values) || error(
                "$prefix: column `$key` is a response's $(bound.side) bound: " *
                "each entry must be finite, or `$(bound.open)` on a row " *
                "without that bound")
        end
    end
    nothing
end

function _rk_gate_name_hygiene!(predictor_specs::AbstractVector,
        parameters::AbstractVector, assignments::AbstractVector,
        derived::AbstractVector, columns::Dict{Symbol,AbstractVector},
        response_specs::AbstractVector, vector_parameters::AbstractVector)
    prefix = "RK backend"
    pnames = [spec.name for spec in predictor_specs]
    length(unique(pnames)) == length(pnames) || error(
        "$prefix: internal: duplicate predictor names")
    both = union(Set(spec.name for spec in parameters),
        Set(spec.name for spec in assignments))
    # Leveled names share the one name table (thin-layer rule): vector
    # parameters (Dirichlet simplexes + implicit thresholds/coefs)
    # collide with nothing; threshold references must resolve; generated
    # multinomial tail columns must exist and collide with nothing.
    vnames = [spec.name for spec in vector_parameters]
    length(unique(vnames)) == length(vnames) || error(
        "$prefix: internal: duplicate vector parameter names")
    for name in vnames
        name in both && error(
            "$prefix: vector parameter `$name` collides with a " *
            "parameter/assignment name; rename it")
        name in pnames && error(
            "$prefix: vector parameter `$name` collides with predictor " *
            "`$name`; rename it")
        haskey(columns, name) && error(
            "$prefix: vector parameter `$name` collides with raw column " *
            "`$name`; rename it")
    end
    dnames = [spec.name for spec in derived]
    # Data preparations and fit-role inputs (`_rk_fit_twin!`) bind their
    # column under their own name.
    prepared_names = Set(spec.name for spec in derived
        if spec.expression.head in (:_rk_data_preparation, :_rk_fit_input))
    for spec in response_specs
        for tname in (spec.thresholds, spec.threshold_coefs)
            tname === nothing && continue
            tname in vnames || error(
                "$prefix: internal: response `$(spec.response)` references " *
                "missing vector parameter `$tname`")
        end
        for cname in spec.count_columns
            haskey(columns, cname) || error(
                "$prefix: internal: multinomial tail column `$cname` missing")
            cname in both && error(
                "$prefix: generated count column `$cname` collides with a " *
                "parameter/assignment name; rename it")
            cname in pnames && error(
                "$prefix: generated count column `$cname` collides with " *
                "predictor `$cname`; rename the predictor")
            cname in vnames && error(
                "$prefix: generated count column `$cname` collides with " *
                "vector parameter `$cname`; rename the parameter")
            cname in dnames && !(cname in prepared_names) && error(
                "$prefix: generated count column `$cname` collides with " *
                "derived column `$cname`; rename the raw column")
        end
        for cname in spec.threshold_columns
            haskey(columns, cname) || error(
                "$prefix: internal: threshold column `$cname` missing")
        end
        d = spec.discrimination
        if d isa Symbol && d in pnames && haskey(columns, d)
            error("$prefix: discrimination predictor `$d` collides with " *
                  "raw column `$d`; rename one of them")
        end
    end
    col_overlap = sort!(filter(n -> haskey(columns, n), collect(both)))
    isempty(col_overlap) || error(
        "$prefix: parameter/assignment name(s) " *
        "$(join(col_overlap, ", ")) collide with raw columns; rename them")
    for pn in pnames
        pn in both && error(
            "$prefix: predictor `$pn` collides with a parameter/assignment " *
            "name; rename it")
        block = Symbol(string(pn) * "_coef")
        block in both && error(
            "$prefix: parameter/assignment `$block` collides with " *
            "predictor `$pn` coefficient block name; rename it")
    end
    length(unique(dnames)) == length(dnames) || error(
        "$prefix: internal: duplicate derived column names")
    for dn in dnames
        dn in both && error(
            "$prefix: generated derived column `$dn` collides with a " *
            "parameter/assignment name; rename the parameter/assignment")
        dn in pnames && error(
            "$prefix: generated derived column `$dn` collides with " *
            "predictor `$dn`; rename the predictor")
        dn in vnames && error(
            "$prefix: generated derived column `$dn` collides with " *
            "vector parameter `$dn`; rename the parameter")
        haskey(columns, dn) && !(dn in prepared_names) && error(
            "$prefix: generated derived column `$dn` collides with raw " *
            "column `$dn`; rename the raw column")
    end
    # A predictor that is one smooth term draws it under the predictor's own
    # name (`_rk_smooth_term_id!`), which is then no collision.
    snames = Symbol[]
    own = Set{Symbol}()
    for spec in predictor_specs, term in spec.terms
        term.kind in (:spline, :hsgp) && term.options.id === spec.name && push!(own, spec.name)
        term.kind === :spline || continue
        push!(snames, term.options.id)
    end
    length(unique(snames)) == length(snames) || error(
        "$prefix: internal: duplicate spline smooth ids")
    for sn in snames
        sn in both && error(
            "$prefix: internal: generated spline id `$sn` collides with " *
            "a parameter/assignment name")
        sn in pnames && !(sn in own) && error(
            "$prefix: internal: generated spline id `$sn` collides with " *
            "predictor `$sn`")
        haskey(columns, sn) && error(
            "$prefix: internal: generated spline id `$sn` collides with " *
            "raw column `$sn`")
    end
    gnames = Symbol[]
    for spec in predictor_specs, term in spec.terms
        term.kind === :gp || continue
        append!(gnames, (term.options.rho, term.options.sigma,
            term.options.z, term.options.f))
    end
    length(unique(gnames)) == length(gnames) || error(
        "$prefix: internal: duplicate gp latent names")
    for gn in gnames
        gn in both && error(
            "$prefix: internal: generated gp name `$gn` collides with a " *
            "parameter/assignment name")
        gn in pnames && error(
            "$prefix: internal: generated gp name `$gn` collides with " *
            "predictor `$gn`")
        haskey(columns, gn) && error(
            "$prefix: internal: generated gp name `$gn` collides with " *
            "raw column `$gn`")
    end
    darnames = Symbol[]
    for spec in predictor_specs, term in spec.terms
        term.kind === :dar || continue
        append!(darnames, (term.options.beta, term.options.sigma))
    end
    length(unique(darnames)) == length(darnames) || error(
        "$prefix: internal: duplicate dar trajectory names")
    for dn in darnames
        dn in both && error(
            "$prefix: internal: generated dar name `$dn` collides with a " *
            "parameter/assignment name")
        dn in pnames && error(
            "$prefix: internal: generated dar name `$dn` collides with " *
            "predictor `$dn`")
        haskey(columns, dn) && error(
            "$prefix: internal: generated dar name `$dn` collides with " *
            "raw column `$dn`")
    end
    hnames = Symbol[]
    for spec in predictor_specs, term in spec.terms
        term.kind === :hsgp || continue
        push!(hnames, term.options.id)
    end
    length(unique(hnames)) == length(hnames) || error(
        "$prefix: internal: duplicate hsgp smooth ids")
    for hn in hnames
        hn in both && error(
            "$prefix: internal: generated hsgp id `$hn` collides with " *
            "a parameter/assignment name")
        hn in pnames && !(hn in own) && error(
            "$prefix: internal: generated hsgp id `$hn` collides with " *
            "predictor `$hn`")
        haskey(columns, hn) && error(
            "$prefix: internal: generated hsgp id `$hn` collides with " *
            "raw column `$hn`")
    end
    anames = Symbol[]
    for spec in predictor_specs, term in spec.terms
        term.kind === :ar || continue
        append!(anames, (term.options.state, term.options.phi,
            term.options.phi_raw, term.options.eps))
    end
    length(unique(anames)) == length(anames) || error(
        "$prefix: internal: duplicate ar latent names")
    for an in anames
        an in both && error(
            "$prefix: internal: generated ar name `$an` collides with a " *
            "parameter/assignment name")
        an in pnames && error(
            "$prefix: internal: generated ar name `$an` collides with " *
            "predictor `$an`")
        haskey(columns, an) && error(
            "$prefix: internal: generated ar name `$an` collides with " *
            "raw column `$an`")
    end
    # LKJ factor stems reserve their two derived thin-layer bindings
    # (`<stem>_scales`, `<stem>_L_corr`); a model binding under either
    # spelling would collide at lowering — fail here with BRM
    # attribution instead (SB reserves the same two names).
    for spec in parameters
        spec.family === :LKJCovarianceFactor || continue
        for piece in (Symbol(spec.name, :_scales),
                Symbol(spec.name, :_L_corr))
            piece in both && error(
                "$prefix: `$(spec.name) ~ LKJCovarianceFactor(...)` " *
                "reserves emitted binding `$piece`, but the model also " *
                "declares that parameter/assignment; rename one of them")
            piece in pnames && error(
                "$prefix: `$(spec.name) ~ LKJCovarianceFactor(...)` " *
                "reserves emitted binding `$piece`, but the model also " *
                "declares predictor `$piece`; rename one of them")
            haskey(columns, piece) && error(
                "$prefix: `$(spec.name) ~ LKJCovarianceFactor(...)` " *
                "reserves emitted binding `$piece`, but the data also " *
                "binds raw column `$piece`; rename one of them")
            piece in vnames && error(
                "$prefix: `$(spec.name) ~ LKJCovarianceFactor(...)` " *
                "reserves emitted binding `$piece`, but the model also " *
                "declares vector parameter `$piece`; rename one of them")
            piece in dnames && error(
                "$prefix: `$(spec.name) ~ LKJCovarianceFactor(...)` " *
                "reserves emitted binding `$piece`, but the model also " *
                "declares derived column `$piece`; rename one of them")
        end
    end
    menames = Symbol[]
    for spec in predictor_specs, term in spec.terms
        term.kind === :me || continue
        push!(menames, term.options.latent)
    end
    length(unique(menames)) == length(menames) || error(
        "$prefix: internal: duplicate me latent names")
    for mn in menames
        mn in both && error(
            "$prefix: internal: generated me name `$mn` collides with a " *
            "parameter/assignment name")
        mn in pnames && error(
            "$prefix: internal: generated me name `$mn` collides with " *
            "predictor `$mn`")
        haskey(columns, mn) && error(
            "$prefix: internal: generated me name `$mn` collides with " *
            "raw column `$mn`")
    end
    for n in sort!(collect(Iterators.flatten(
            (pnames, both, dnames, vnames, snames, gnames, hnames, anames,
                darnames, menames,
                keys(columns)))))
        startswith(string(n), "_ppl_") && error(
            "$prefix: name `$n` uses the reserved `_ppl_` prefix; rename it")
    end
    nothing
end

# Every `<result> ~ kernel(...)` operation in the BRMI, as `(result, rhs)` pairs.
# The kernel RHS is an ExprColumn whose head is the `kernel` marker; its first
# positional arg is the do-block cell (a verbatim `:->` lambda), the rest are the
# per-subject positional args.
Base.@nospecializeinfer function _rk_kernel_ops(@nospecialize(brmi::BRMI))
    ops = Tuple{Symbol,Any}[]
    for (key, op_nc) in _brm_operation_entries(brmi)
        op_nc isa NamedColumn || continue
        op = parent(op_nc)
        op isa ExprColumn{typeof(~)} || continue
        _, rhs = getargs(op, 2)
        rhs isa ExprColumn && getf(rhs) === kernel || continue
        push!(ops, (key, rhs))
    end
    ops
end

# A modeled ordinal scale feeds nothing else: a discrimination
# predictor that also fills a location, scale/shape, or categorical-logit
# tail slot would need two links at once (the scale is `log` by
# construction, and the AST skips it — the extension translates it).
function _rk_gate_ordinal_scale_slots!(response_specs::AbstractVector,
        predictor_specs::AbstractVector)
    prefix = "RK backend"
    pnames = Set(spec.name for spec in predictor_specs)
    occupied = Set{Symbol}()
    for spec in response_specs
        spec.family in (:categorical, :multinomial) ||
            push!(occupied, spec.predictor)
        spec.scale_predictor === nothing ||
            push!(occupied, spec.scale_predictor)
        spec.nu_predictor === nothing ||
            push!(occupied, spec.nu_predictor)
        union!(occupied, spec.extra_predictors)
    end
    for spec in response_specs
        d = spec.discrimination
        (d isa Symbol && d in pnames && d in occupied) || continue
        error("$prefix: response `$(spec.response)` discrimination " *
              "predictor `$d` also feeds a location, scale/shape, or " *
              "categorical-logit slot; use a dedicated `log()` predictor " *
              "for the modeled scale")
    end
    nothing
end

# A fitted predictor depends on the resolved priors of its random-effect
# margins, and on a Student-t block's degrees of freedom. Discover those caller
# dependencies before filtering scalar draws; an SD or law declaration is
# metadata rather than a normal formula operand.
Base.@nospecializeinfer function _rk_with_ranef_prior_dependencies(@nospecialize(brmi::BRMI), program, roots)
    # Known values (`sd(...) = value`) resolve to constants and read nothing.
    all_specs = ranef_effect_priors(brmi)
    r2d2_specs = [spec for spec in all_specs if spec.class === :sd && spec.family === r2d2]
    specs = [spec for spec in all_specs
        if !(spec.class === :sd && spec.family === r2d2) && spec.family !== _brm_known]
    (!isempty(r2d2_specs) || any(spec -> spec.class in (:sd, :ranef) &&
        !isempty(_brm_prepared_references(_brm_prepare_expr(spec.expression))), specs)) ||
        return program
    reachable = _brm_reachable_operations(program, roots)
    declarations = _rk_block_declarations(brmi, program.context, reachable)
    ids = Set(first(key) for key in keys(_sb_collect_id_buckets(declarations)))
    active = [spec for spec in specs if spec.id in ids]
    # An R2D2 scale reads every margin's reference scale, reached or not.
    budget = Pair{Symbol,Tuple}[]
    for spec in r2d2_specs
        spec.id in ids || continue
        reader = first(d.predictor for d in declarations
            if d.id === spec.id && d.predictor in reachable)
        push!(budget, reader => (spec.expression,))
    end
    isempty(active) && return isempty(budget) ? program :
        _brm_with_prior_dependencies(program, budget)
    # `sd`/`cor` statements address the whole block's margins, and only the
    # planned ones' priors are read (`_rk_plan_ranef_buckets`).
    margins = Dict(key => _sb_id_bucket_margins(bucket)
        for (key, bucket) in _sb_collect_id_buckets(program.context) if first(key) in ids)
    overrides = _brm_resolve_ranef_effect_overrides(active, margins; prefix="RK backend")
    planned = Set{Symbol}(d.predictor for d in declarations)
    claims = budget
    for override in values(overrides)
        # A margin of a whole block may belong to a predictor no likelihood
        # reaches (`_rk_block_declarations`): a reached predictor of its block
        # carries its prior's reads into the plan.
        reader = first(m.predictor for m in override.margins if m.predictor in reachable)
        for (margin, prior) in zip(override.margins, override.sd_prior)
            margin.predictor in planned || continue
            owner = margin.predictor in reachable ? margin.predictor : reader
            prior === nothing || push!(claims, owner => (prior,))
            override.dist === nothing || push!(claims, owner => (override.dist,))
        end
    end
    isempty(claims) ? program : _brm_with_prior_dependencies(program, claims)
end

"""
    _brm_rk_prepared_plan(brmi::BRMI, known_scalars)

Lower a data-bound [`BRMI`](@ref) to an RK-independent regression, value,
or panel plan. Ordinary callable assignments read formula predictors as
arrays on their own row axes. Regression geometry and priors use the same
preparation on both regression routes. The extension emits and binds the
current RKPPL surface; unsupported formula terms fail with RK attribution.
"""
Base.@nospecializeinfer function _brm_rk_prepared_plan(@nospecialize(brmi::BRMI),
        @nospecialize(known_scalars::Ref{Any}=Ref{Any}(nothing)), @nospecialize(data_assignments=()))
    prefix = "RK backend"
    # A kernel(...) model routes to the panel kernel planner; it has no
    # top-level observation, so it must not enter the GLM flow below.
    isempty(_rk_kernel_ops(brmi)) || return _brm_rk_composed_kernel_plan(brmi, data_assignments)
    observations = _brm_direct_observation_list(brmi; prefix, require_observation=false)
    keys = Symbol[observation.key for observation in observations]
    length(unique(keys)) == length(keys) || error(
        "$prefix: multi-response observation names must be unique")
    program = _rk_prepare_program(brmi, data_assignments)
    submodels = _rk_prepare_submodel_values(program)
    !isempty(submodels) && return _brm_rk_value_plan(brmi, program, observations; submodels)
    # A model consisting of priors and assignments still has a program.
    # Let RKPPL determine its roles even when it conditions on nothing.
    if isempty(observations)
        isempty(program.operations) && error("$prefix: direct execution requires a model declaration")
        return _brm_rk_value_plan(brmi, program, observations)
    end
    _rk_needs_value_plan(program, observations) &&
        return _brm_rk_value_plan(brmi, program, observations)
    context = program.context
    # Phase 1: peel weights/modifiers and materialize responses.
    # A loop, not a closure over `brmi`, so peeling compiles once per corpus.
    peeled = Vector{Any}(undef, length(observations))
    for (index, observation) in enumerate(observations)
        peeled[index] = _rk_peel_observation(brmi, observation)
    end
    # Phase 2: prepared model for parameters and assignments.
    overrides = Dict(entry.key => (;
        distribution=entry.rhs, response=entry.raw_response,
        modifier=entry.modifier, weight=entry.weight_plan,
        missing_response=nothing) for entry in peeled)
    prepared = _brm_prepare_model(brmi; program,
        additional_parameters=(), observation_overrides=overrides)
    roots = Set{Symbol}()
    for entry in peeled
        union!(roots, _brm_prepared_references(_brm_prepare_expr(entry.rhs)))
        # Truncation/censoring bounds reference assignments too; without them
        # a bound-only constant (e.g. `lo` in `truncated(.., lo, 2.0)`) is
        # pruned as dead and fails as "unknown name" at evidence time.
        modifier = entry.modifier
        if !isnothing(modifier)
            for bound in (modifier.lower, modifier.upper)
                isnothing(bound) && continue
                union!(roots,
                    _brm_prepared_references(_brm_prepare_expr(bound)))
            end
        end
    end
    # Plan the assignments read by every parameter's prior. A draw used
    # only in postprocessing still needs the arguments of its law.
    union!(roots, (p.name for p in _brm_statements(prepared.parameters)))
    authored = program
    program = _rk_with_ranef_prior_dependencies(brmi, program, roots)
    referenced = _brm_reachable_operations(program, roots)
    prepared = _BRMPreparedModel(program, prepared.parameters,
        prepared.predictors, prepared.assignments, prepared.observations)
    kept_assignments = Any[node for node in _brm_statements(prepared.assignments)
                           if node.name in referenced]
    # Phase 3: parameters and assignments (folding, cycles, uniqueness).
    parameter_names = Set{Symbol}(p.name for p in _brm_statements(prepared.parameters))
    assignment_names = Set{Symbol}(a.name for a in kept_assignments)
    length(parameter_names) == length(prepared.parameters) || error(
        "$prefix: internal: duplicate parameter names")
    length(assignment_names) == length(kept_assignments) || error(
        "$prefix: internal: duplicate assignment names")
    overlap = intersect(parameter_names, assignment_names)
    isempty(overlap) || error(
        "$prefix: name(s) $(join(sort!(collect(overlap)), ", ")) are both " *
        "a sampled parameter and an assignment; names must be unique")
    consts, aliases, exprs = _rk_fold_assignment_consts!(
        kept_assignments, context.data, parameter_names)
    known_scalars[] = (; consts, aliases, parameters=parameter_names,
        assignments=assignment_names, data=context.data)
    parameters = _rk_plan_parameters!(prepared, context.data, consts,
        aliases, parameter_names, assignment_names)
    vector_specs = _rk_plan_vector_parameters!(prepared, context.data, consts,
        aliases, parameter_names, assignment_names)
    vector_by_name = Dict{Symbol,_RKVectorParameter}(
        spec.name => spec for spec in vector_specs)
    assignments = _rk_plan_assignments!(kept_assignments, exprs,
        context.data, consts, aliases, parameter_names, assignment_names)
    unread = _rk_plan_unread_assignments(prepared, referenced,
        context.data, consts, aliases, parameter_names, assignment_names)
    if length(unread) != count(a -> !(a.name in referenced), _brm_statements(prepared.assignments))
        known_scalars[] = nothing
        return _brm_rk_value_plan(brmi, authored, observations)
    end
    append!(assignments, unread)
    _rk_gate_acyclic!(parameters, assignments)
    # Phase 4: discover and plan predictors (deduped, first-referenced order).
    # A distributional response references two (location + scale/shape;
    # three with a Student-t nu submodel); all plan here so non-location
    # predictors get terms, priors, and validation.
    predictor_order = Symbol[]
    response_predictors = Dict{Symbol,Vector{Symbol}}()
    response_extra_predictors = Dict{Symbol,Vector{Symbol}}()
    for entry in peeled
        head = getf(entry.rhs)
        if head === Categorical || head === Multinomial
            # No linear predictor (the simplex path resolves in Phase 5).
            response_predictors[entry.key] = Symbol[]
            continue
        elseif head === CategoricalLogit
            preds = _rk_categorical_refs(program, entry.rhs, entry.key)
            response_predictors[entry.key] =
                isempty(preds) ? Symbol[] : [first(preds)]
            response_extra_predictors[entry.key] =
                isempty(preds) ? Symbol[] : preds[2:end]
            for target in preds
                target in predictor_order || push!(predictor_order, target)
            end
            continue
        elseif head === MvNormalCholesky
            # Joint means resolve positionally (outcome order); the lead
            # feeds the location slot, the tail the extra predictors.
            preds = _rk_joint_refs(program, entry.rhs, entry.key,
                entry.joint_outcomes)
            response_predictors[entry.key] = [first(preds)]
            response_extra_predictors[entry.key] = preds[2:end]
            for target in preds
                target in predictor_order || push!(predictor_order, target)
            end
            continue
        elseif head === MixtureModel
            # Component args reference predictors positionally per
            # component (possibly none — all-scalar mixtures plan with
            # zero predictors); the claim check in Phase 5 accounts
            # every referenced predictor to a component slot.
            preds = _rk_mixture_refs(program, entry.rhs, entry.key)
            response_predictors[entry.key] = preds
            for target in preds
                target in predictor_order || push!(predictor_order, target)
            end
            continue
        end
        names = _rk_referenced_predictors(program, entry.rhs, entry.key)
        response_predictors[entry.key] = names
        for target in names
            target in predictor_order || push!(predictor_order, target)
        end
    end
    # Resolve each response's positional arguments before adding the other
    # declarations. An extra predictor must neither supply a missing mean nor
    # divert a joint response to scalar lowering. RKPPL assigns the roles.
    n_response_predictors = length(predictor_order)
    union!(predictor_order, (op.name for op in program.operations if _rk_own_predictor(op)))
    columns = Dict{Symbol,AbstractVector}()
    derived = _RKDerivedSpec[]
    taken = union(Set{Symbol}(predictor_order), parameter_names,
        assignment_names, Set{Symbol}(spec.name for spec in vector_specs), Base.keys(context.data))
    components = _rk_predictor_components(brmi, context, predictor_order,
        columns, derived, taken, parameters)
    predictor_specs, prior_specs = components.predictors, components.priors
    r2d2_specs, hs_specs = components.r2d2_priors, components.horseshoe_priors
    ranef_buckets = components.buckets
    predictor_link = Dict(spec.name => spec.link for spec in predictor_specs)
    # Phase 5: response specs (triples need predictor links and name tables).
    response_specs = _RKLikelihoodSpec[]
    implicit_vectors = _RKVectorParameter[]
    for entry in peeled
        head = getf(entry.rhs)
        extra = get(response_extra_predictors, entry.key, Symbol[])
        candidates = response_predictors[entry.key]
        mixture_components = _RKMixtureComponent[]
        mixture_weights::Union{Nothing,Vector{Float64},Symbol,
            _RKMixtureComplement} = nothing
        family, link, scale, scale_predictor, trials, predictor, nu,
        nu_predictor, zero_inflation, interval = if head === Categorical
            length(getargs(entry.rhs)) == 1 || error(
                "$prefix: response `$(entry.key)` `Categorical` needs " *
                "`Categorical(s)` with a `Dirichlet`-sampled `s`")
            (:categorical, :identity, nothing, nothing, nothing, nothing,
                nothing, nothing, nothing, nothing)
        elseif head === Multinomial
            length(getargs(entry.rhs)) == 2 || error(
                "$prefix: response `$(entry.key)` `Multinomial` needs " *
                "`(trials, probs)`; write `Multinomial(N, s)` with a " *
                "`Dirichlet`-sampled `s`")
            mtrials = _rk_trials_argument(getargs(entry.rhs)[1], entry.key,
                parameter_names, assignment_names, consts, aliases)
            (:multinomial, :identity, nothing, nothing, mtrials, nothing,
                nothing, nothing, nothing, nothing)
        elseif head === MixtureModel
            mclassified = _rk_classify_mixture(entry.rhs, candidates,
                predictor_link, parameter_names, assignment_names, consts,
                aliases, vector_by_name, entry.key)
            mixture_components = mclassified.components
            mixture_weights = mclassified.weights
            (mclassified.family, mclassified.link, nothing, nothing,
                mclassified.trials, mclassified.anchor, nothing, nothing,
                nothing, nothing)
        else
            if head === CategoricalLogit && isempty(candidates)
                # Zero-arg shape: K=1 (rejected per 0dteta6) or arity mismatch.
                levels = _brm_fit_levels(entry.raw_response)
                modal = length(levels)
                modal < 1 && error(
                    "$prefix: response `$(entry.key)` has no observed levels")
                modal == 1 && error(
                    "$prefix: response `$(entry.key)` has a single " *
                    "observed level; single-level `CategoricalLogit` is " *
                    "inexpressible (decision 0dteta6) — a categorical " *
                    "response needs at least two levels")
                error("$prefix: `CategoricalLogit($(entry.key))` observed " *
                      "$modal outcome levels but received 0 non-reference " *
                      "predictors; expected $(modal - 1). Outcome level " *
                      "order is $(collect(levels)).")
            end
            extra_links = [predictor_link[p] for p in extra]
            classified = _rk_classify_response(entry.rhs, candidates,
                predictor_link, parameter_names, assignment_names, consts,
                aliases, entry.key, extra, extra_links)
            (classified.family, classified.link, classified.scale,
                classified.scale_predictor, classified.trials,
                classified.location, get(classified, :nu, nothing),
                get(classified, :nu_predictor, nothing),
                get(classified, :zero_inflation, nothing),
                get(classified, :interval, nothing))
        end
        leveled = family in _RK_LEVELED_FAMILIES ?
            _rk_plan_leveled!(entry, family, predictor, extra,
                implicit_vectors, vector_by_name, context.data,
                predictor_specs, derived, columns, taken) :
            _rk_unleveled(entry, predictor)
        coarsened_upper = nothing
        if family in (:categorical_logit, :ordinal, :categorical)
            raw = _rk_mint_generated!(taken, columns, string(entry.key, "_raw"))
            columns[raw] = entry.raw_response
            levels = _rk_response_level_table!(derived, columns, taken,
                entry.key, entry.raw_response)
            if _rk_is_coarsened(entry)
                family === :ordinal || error(
                    "$prefix: response `$(entry.key)` `coarsened` evidence " *
                    "needs an `Ordinal` base")
                coarsened_upper = _rk_plan_coarsened!(derived, columns, taken,
                    entry, raw, levels, context.data)
            else
                push!(derived, _RKDerivedSpec(entry.key,
                    Expr(:_rk_data_preparation, :brm_prepared_indices, raw, levels),
                    entry.key))
            end
        end
        # Mixture v1 admits no response-level weights (no driving case)
        # and no `gp` mixture predictors (the AST plate ranges over one
        # response per predictor). Bounded evidence wraps the whole mixture
        # and is planned against its component family below.
        if family === :mixture
            entry.weight_plan === nothing || error(
                "$prefix: response `$(entry.key)` weights on a " *
                "`MixtureModel` response are out of mixture v1")
            for pname in candidates
                spec = only(s for s in predictor_specs if s.name === pname)
                any(t -> t.kind === :gp, spec.terms) && error(
                    "$prefix: response `$(entry.key)` mixture predictor " *
                    "`$pname` carries a `gp` term; gp mixture predictors " *
                    "are out of mixture v1")
            end
        end
        # Every referenced predictor must feed a slot: the scale or nu
        # slot naming the location is degenerate, and anything else
        # unclaimed is a name shadowed across slots (rename one of
        # them). The categorical-logit tail feeds `extra_predictors`,
        # not a slot; an ordinal discrimination predictor feeds the
        # discrimination slot. Mixture components share slots freely
        # (sharing is unambiguous — every slot is explicit), so
        # anything referenced feeds at least one. Runs after the
        # leveled plan so the ordinal extras are known.
        if family === :mixture
            claimed = Set{Symbol}()
            for comp in mixture_components
                comp.location_kind === :predictor &&
                    push!(claimed, comp.location::Symbol)
                comp.scale_predictor !== nothing &&
                    push!(claimed, comp.scale_predictor)
            end
            unclaimed = filter(name -> name ∉ claimed, candidates)
            isempty(unclaimed) || error(
                "$prefix: response `$(entry.key)` references linear " *
                "predictor(s) $(join(unclaimed, ", ")) outside the " *
                "mixture component slots; every referenced predictor " *
                "must feed one slot (if a name shadows a data column, " *
                "rename one of them)")
        elseif predictor !== nothing
            scale_predictor === nothing || scale_predictor !== predictor ||
                error("$prefix: response `$(entry.key)` feeds the location " *
                      "predictor `$predictor` into the scale/shape " *
                      "slot too; the two slots take distinct predictors")
            nu_predictor === nothing || nu_predictor !== predictor ||
                error("$prefix: response `$(entry.key)` feeds the location " *
                      "predictor `$predictor` into the nu " *
                      "slot too; the two slots take distinct predictors")
            claimed = Set([predictor])
            scale_predictor === nothing ||
                push!(claimed, scale_predictor)
            nu_predictor === nothing || push!(claimed, nu_predictor)
            union!(claimed, extra)
            disc = leveled.discrimination
            disc isa Symbol && haskey(predictor_link, disc) &&
                push!(claimed, disc)
            unclaimed = filter(name -> name ∉ claimed, candidates)
            isempty(unclaimed) || error(
                "$prefix: response `$(entry.key)` references linear " *
                "predictor(s) $(join(unclaimed, ", ")) outside the location, " *
                "scale/shape, and nu slots; every referenced predictor " *
                "must feed one slot (if a name shadows a data column, " *
                "rename one of them)")
        end
        if trials isa Symbol
            raw = get(context.data, trials, nothing)
            raw isa AbstractVector || error(
                "$prefix: response `$(entry.key)` trials column `$trials` " *
                "is not a vector")
            columns[trials] = raw
        end
        weights = if isnothing(entry.weight_plan)
            nothing
        else
            # Slice-2 families carry no weights (no driving case; the
            # thin layer admits none on the new triples).
            family in _RK_SLICE2_FAMILIES && error(
                "$prefix: response `$(entry.key)` weights are out of " *
                "slice 2 for family `$family`; slice 2 admits weights " *
                "on slice-1 families only")
            # The design's own column, as for every other data input: a
            # replay binds its weights without planning them.
            source = entry.weight_plan.source
            columns[source] = entry.weight_plan.column
            entry.weight_plan.kind === :analytic ? _RKPrecisionWeights(source) : source
        end
        evidence = coarsened_upper === nothing ? _rk_plan_evidence(entry.modifier,
            _rk_evidence_family(family, mixture_components),
            context.data, entry.key, columns, consts, aliases, parameter_names,
            assignment_names) :
            _RKResponseEvidence(:coarsened, nothing, coarsened_upper)
        if family === :mvnormal_cholesky
            # Joint responses cross one raw column per outcome (not the
            # packed row vectors) and carry the factor stem explicitly.
            push!(response_specs, _rk_plan_joint_response!(entry, link,
                predictor, extra, evidence, columns))
            continue
        end
        for col in leveled.cross_columns
            raw = get(context.data, col, nothing)
            raw isa AbstractVector || error(
                "$prefix: response `$(entry.key)` leveled column `$col` " *
                "is not a vector")
            columns[col] = raw
        end
        if family === :multinomial
            _rk_split_multinomial_counts!(columns, entry.key,
                context.data[entry.key], leveled.count_columns, derived, taken)
        else
            # Mixture responses gate on the shared component family (the
            # same-family check ran at classification).
            gate_family = family === :mixture ?
                only(unique!(map(c -> c.family, mixture_components))) :
                family
            gated = _rk_gate_response_values!(gate_family,
                leveled.response_values, entry.key, interval;
                n_levels=leveled.n_levels,
                open_below=evidence.kind === :interval_censored)
            columns[entry.key] = gated
        end
        push!(response_specs, _RKLikelihoodSpec(family, link, entry.key,
            leveled.predictor, scale, scale_predictor, weights, evidence,
            entry.key, trials, leveled.n_levels, leveled.thresholds,
            leveled.extra_predictors, leveled.count_columns,
            leveled.ordinal_structure, leveled.discrimination,
            leveled.threshold_columns, leveled.threshold_coefs, Symbol[],
            nothing, mixture_components, mixture_weights, nu,
            nu_predictor, zero_inflation, interval,
            get(leveled, :class_rows, false)))
    end
    # Measurement-error observations ride synthetic responses (SB's
    # `x_obs ~ Normal(x_true, sd)` likelihood per `me` term).
    _rk_plan_me_observations!(response_specs, predictor_specs)
    # A modeled ordinal scale feeds no other response slot (needs the
    # whole response table, so it runs after the loop).
    _rk_gate_ordinal_scale_slots!(response_specs, predictor_specs)
    # Phase 6: one observation axis, no missing, finite data, evidence
    # values, and name hygiene (mirrors thin-side validation, R8). The axis
    # is the bound responses' rows; a replay design without its responses
    # takes it from its row columns once the whole-input columns are known.
    _rk_gate_response_parameters!(response_specs, parameters, vector_by_name,
        assignment_names)
    joint = any(spec -> spec.family === :mvnormal_cholesky, response_specs)
    n_obs = nothing
    for entry in peeled
        rows = _rk_response_rows(entry.raw_response)
        rows === nothing && continue
        n_obs === nothing && (n_obs = rows)
        if rows != n_obs && !joint
            # Ordinary responses can have different row counts. Use the same
            # plan whether or not a third formula shares one of those axes.
            known_scalars[] = nothing
            return _brm_rk_value_plan(brmi, authored, observations)
        end
        rows == n_obs || error(
            "$prefix: response `$(entry.key)` has $rows rows, expected " *
            "$n_obs (one observation axis in slice 1)")
    end
    # The columns of an `mi()` source are exempt from the uniform-axis rule.
    mi_packed = Set{Symbol}()
    # Each `mi()` source: its values and presence mask (`_rk_presence_columns`).
    mi_sources = Symbol[]
    for spec in derived
        spec.expression.head === :_rk_data_preparation &&
            first(spec.expression.args) === :brm_covariate_observed || continue
        source = spec.expression.args[2:3]
        union!(mi_packed, source)
        append!(mi_sources, source)
    end
    statistical_inputs = Set{Symbol}(t.options.metadata for p in predictor_specs
        for t in p.terms if t.kind === :structured)
    # An areal field's graph columns are read whole (edges, areas), and so
    # are a walk's decay grid and correlation factor.
    union!(statistical_inputs, (input for p in predictor_specs
        for t in p.terms if t.kind === :car || t.kind === :cdar
        for input in t.options.inputs))
    union!(statistical_inputs, (input for p in predictor_specs
        for t in p.terms if haskey(t.options, :coordinate_columns)
        for input in t.options.coordinate_columns))
    # `hsgp(...; at=position)` evaluates on a field table and gathers the
    # finished value to observation rows. Its axes are whole field inputs.
    union!(statistical_inputs, (axis for p in predictor_specs
        for t in p.terms if t.kind === :hsgp && get(t.options, :at, nothing) !== nothing
        for axis in t.columns))
    union!(statistical_inputs, (spec.expression.args[2] for spec in derived
        if spec.expression.head === :_rk_data_preparation &&
            first(spec.expression.args) === :brm_matrix_column))
    union!(statistical_inputs, _rk_callable_broadcast_columns(
        predictor_specs, response_specs, derived, columns))
    # A fit-role input is read whole by its anchor; on a replay it holds the
    # training rows.
    union!(statistical_inputs, (spec.name for spec in derived
        if spec.expression.head === :_rk_fit_input))
    # An indexed read (`x[i]`) reads `x` on its own axis, one value per group.
    union!(statistical_inputs, _rk_indexed_axis_inputs(derived, columns))
    n_obs = something(n_obs, _rk_design_rows(columns, mi_packed, statistical_inputs))
    n_obs > 0 || error(
        "$prefix: plan needs at least one observation, got none")
    for raw in mi_sources
        length(columns[raw]) == n_obs || error(
            "$prefix: internal: `mi()` source `$raw` does not retain the full row axis")
    end
    # An independent formula has its own design axis. Only the joint means
    # and columns used by a response must align with the observed outcomes.
    extra_designs = Iterators.drop(predictor_specs, n_response_predictors)
    if any(p -> _rk_response_rows(columns[p.row_source]) != n_obs, extra_designs)
        if !joint
            known_scalars[] = nothing
            return _brm_rk_value_plan(brmi, authored, observations)
        end
        # Only column references constrain the axis. A term kind, link or
        # family can have the same spelling as an unrelated data column.
        aligned = Set{Symbol}()
        for spec in response_specs
            push!(aligned, spec.response)
            union!(aligned, spec.extra_responses, spec.count_columns, spec.threshold_columns)
            spec.weights === nothing || push!(aligned, _rk_weight_source(spec.weights))
            for column in (spec.trials, spec.discrimination, spec.scale,
                    spec.evidence.lower, spec.evidence.upper)
                column isa Symbol && push!(aligned, column)
            end
        end
        for predictor in Iterators.take(predictor_specs, n_response_predictors)
            predictor.row_source === nothing || push!(aligned, predictor.row_source)
            for term in predictor.terms
                union!(aligned, term.columns)
            end
        end
        for predictor in extra_designs
            _rk_response_rows(columns[predictor.row_source]) == n_obs && continue
            predictor.row_source in aligned || push!(statistical_inputs, predictor.row_source)
            for term in predictor.terms, column in term.columns
                column in aligned || push!(statistical_inputs, column)
            end
        end
    end
    masked_axes = Set{Symbol}(spec.expression.args[2] for spec in derived
        if spec.expression.head === :_rk_data_preparation &&
            first(spec.expression.args) === :brm_hsgp_masked_axis)
    # Every name the plan reads outside response evidence: a bound column
    # among them keeps the finite rule (`_rk_bound_columns`).
    readers = union(mi_packed, statistical_inputs, masked_axes)
    for component in (predictor_specs, prior_specs, parameters, assignments,
            derived, ranef_buckets, vector_specs, implicit_vectors,
            components.vectors, r2d2_specs, hs_specs)
        _rk_plan_reads!(readers, component)
    end
    bound_columns = _rk_bound_columns(response_specs, readers)
    member_sources = get(context.prepass, :mm_only, Set{Symbol}())
    _rk_gate_crossed_columns!(columns, n_obs, mi_packed; statistical_inputs,
        masked_axes, member_sources, bound_columns)
    _rk_gate_trials_values!(response_specs, columns, n_obs)
    _rk_gate_multinomial_trials!(response_specs, columns, n_obs)
    _rk_gate_evidence_values!(response_specs, columns, n_obs)
    _rk_gate_name_hygiene!(predictor_specs, parameters, assignments,
        derived, columns, response_specs,
        [vector_specs; implicit_vectors; components.vectors])
    inputs = _rk_predictor_inputs(context.data, predictor_specs, derived)
    prior_reads = _rk_prior_read_values!(derived, columns, inputs, taken, prepared,
        context.data, prior_specs)
    _RKStructuralPlan(response_specs, predictor_specs, prior_specs,
        parameters, assignments, derived, columns, n_obs, ranef_buckets,
        [vector_specs; implicit_vectors; components.vectors],
        r2d2_specs, hs_specs, inputs, prior_reads, _rk_compared_levels(context))
end
