# src/rk_artifact.jl — fusion-append artifacts + SB reference numbers.
#
# The BRM-side library for the parity-closeout append sweep (pair
# closeout-appends; coordinator lock brief 14oeobv + rulings on peer todo
# 1womb1l + the twin's worker-contract reply): v5 RK artifacts
# (`emit_rk_artifact`: BRMI or RKBRMI → source, bindings, laws and plan → `.jls`)
# consumed by the RK append driver, and SBBRMI-side reference numbers
# (`sb_prepare_model` + `sb_probe_numbers`: full-posterior value +
# BridgeStan gradient + FD and oracle cross-checks) for the SB leg.
#
# RK-free: translation of an artifact to the bound thin-layer plan lives in
# `BayesianRegressionModelsReactiveKernelsExt` (`rk_translate_artifact`),
# which shares the emitted-source lowering with `_rk_translated_plan` — the
# single source of truth. The append worker (`test/rk_append_worker.jl`)
# orchestrates emit → translate → SB legs per case.

"""
    rk_artifact_version()

The append-artifact shape version this BRM reads and writes (`5`). The
September `(; ast, data, meta)` triple predates submodel `defs` and the
data crossings; v4 carries the exact emitted callable `bindings` beside
`(; case_id, ast, defs, bindings, plan, meta)`. v5 adds `laws`: `ast` and `defs`
are the model as written, each converted block stated as its law, and `laws`
holds BRM's standard reparametrization of those blocks, which
[`rk_translate_artifact`](@ref) applies with RKPPL's `merge` as the backend
does. `plan.columns` includes fitted geometry;
[`rk_artifact_inputs`](@ref) selects the executable source inputs.
"""
rk_artifact_version() = 5

# The plan kinds an artifact may carry — the one predicate both the core
# read check (`_check_artifact`) and the extension translate check
# (`rk_translate_artifact`) consult. It currently equals the extension's
# `_RK_PLAN_TYPES`; it is kept as its own predicate so a future plan kind
# can join the RK backend without silently becoming an artifact kind.
const _RK_ARTIFACT_PLAN_TYPES = Union{_RKStructuralPlan,_RKValuePlan}

# Neither entry needs to specialize on the complete formula tree.
"""
    emit_rk_artifact(brmi::BRMI; case_id, provenance=nothing, brm_pin=nothing)
    emit_rk_artifact(rk::RKBRMI; case_id, provenance=nothing, brm_pin=nothing)

Pass `rk = RKBRMI(brmi)` to save the fit's program. This reuses the final
plan and emitted source without repeating planning, translation or kernel
construction. Use this form for coordinate comparisons with Stan. For
queries on the original build use `rk.model` and [`rk_bound_plan`](@ref).

Pass `brmi` to capture source without running ReactiveKernelsPPL, even
when the extension is already loaded. This first plan can have more
sampled coordinates than the fit. For example, when two responses share
subject effects and one response is absent, the fit can draw its effects
after sampling. Only the fit has asked which predictors the likelihood reads.

An `RKBRMI(brmi, plan, built)` wrapper has only the plan to emit from on
first use. Keep the original artifact for its exact callable names. Export
the fit before replaying it on another design or opening a fitted state.

Both forms return the v5 artifact
`(; case_id, ast, defs, bindings, laws, plan, meta)`. Treat its contents as
read-only, since a fit shares its program with the artifact. Definitions, main source,
callable bindings and the standard overlay of the blocks stated as their law
come from the same emission. `meta` is
`(; case_id, provenance, brm_pin, generator_version, emitted_at,
julia_version, documentation)`; `documentation` holds the authored records
from [`brm_documentation`](@ref). Ordinary emitted declarations also carry
Julia doc wrappers. The complete records preserve BRM addresses, including
element-specific prior addresses that a fused backend declaration cannot
represent as separate RKPPL declaration paths.
`emitted_at` is a unix-epoch-UTC `Int`
(`Dates` deliberately avoided). `provenance`/`brm_pin` are
caller-supplied (the worker resolves the pin from its checkout; nothing
here shells out). Fails closed on a malformed emission.
"""
Base.@nospecializeinfer function emit_rk_artifact(@nospecialize(model::Union{BRMI,RKBRMI});
        case_id::AbstractString,
        provenance=nothing, brm_pin=nothing, kwargs...)
    _rk_check_keywords(kwargs)
    isempty(case_id) && error(
        "RK artifact: case_id must be non-empty")
    documentation = brm_documentation(model)
    plan, emitted = if model isa RKBRMI
        # v5 binds from plan alone. A replay may also need frozen training
        # values or the original graph plan's response cell ranks.
        isnothing(model.fitted) && model.plan === model.model_plan || throw(ArgumentError(
            "emit_rk_artifact: export the original RKBRMI fit before replay. " *
            "A v5 artifact cannot carry a separate fitted state or graph plan."))
        model.plan, _rk_retained_program(model)
    else
        initial = _brm_rk_plan(model)
        initial, _rk_emit_ast(initial; documentation)
    end
    _check_emitted(emitted, case_id)
    meta = (;
        case_id=String(case_id),
        provenance,
        brm_pin,
        generator_version=rk_artifact_version(),
        emitted_at=Int(floor(time())),
        julia_version=string(VERSION),
        documentation)
    return (;
        case_id=String(case_id),
        ast=emitted.main,
        defs=emitted.defs,
        bindings=emitted.bindings,
        laws=emitted.laws,
        plan,
        meta)
end

function _check_emitted(emitted::_RKEmittedProgram, case_id)
    _rk_validate_source_definitions(emitted)
    main = emitted.main
    main isa Expr && main.head === :block || error(
        "RK artifact: case `$(case_id)` emitted a non-block main " *
        "($(typeof(main))) — refusing to pack an artifact the thin " *
        "layer cannot lower")
    return nothing
end

# Implemented only by the ReactiveKernels package extension
# (`rk_translate_artifact`), which shares the emitted-source lowering with
# `_rk_translated_plan`. Keeping the generic here lets the core emit
# artifacts without loading RK.
function rk_translate_artifact end

"""
    rk_artifact_inputs(artifact) -> Dict

The input columns of a complete emitted RK artifact. Fitted geometry may
retain cached preparation columns in `artifact.plan.columns`; an emitted
assignment owns that value, so its name is excluded from the inputs. Use this
dictionary with public `lower_rkppl` and `bind_data` when replaying printed
source directly; printed source is the model as written, without the
standard overlay in `artifact.laws`. `rk_translate_artifact` selects the same
inputs automatically and applies that overlay.
"""
function rk_artifact_inputs(artifact)
    _check_artifact(artifact, "rk_artifact_inputs")
    _rk_source_data_columns(artifact.plan, _rk_artifact_program(artifact))
end
_rk_artifact_program(artifact) = _RKEmittedProgram(artifact.defs, artifact.ast,
    artifact.bindings, Dict{Symbol,Any}(), artifact.laws)

"""
    write_rk_artifact(path, artifact) -> path

`Serialization.serialize` an `emit_rk_artifact` artifact to `path`
(the `.jls` the RK driver treats as opaque). Filesystem layout is the
worker's job; this only serializes.
"""
function write_rk_artifact(path::AbstractString, artifact)
    open(path, "w") do io
        Serialization.serialize(io, artifact)
    end
    return path
end

"""
    read_rk_artifact(path) -> artifact

Deserialize a v5 artifact, failing closed on shape or version skew (a
`generator_version` other than `rk_artifact_version()` is a loud error,
never a silent read).
"""
function read_rk_artifact(path::AbstractString)
    artifact = open(path, "r") do io
        Serialization.deserialize(io)
    end
    _check_artifact(artifact, path)
    return artifact
end

function _check_artifact(artifact, path)
    keys(artifact) == (:case_id, :ast, :defs, :bindings, :laws, :plan, :meta) || error(
        "RK artifact: `$(path)` does not hold a v5 artifact " *
        "(keys $(keys(artifact)))")
    artifact.meta.generator_version == rk_artifact_version() || error(
        "RK artifact: `$(path)` has generator_version " *
        "$(artifact.meta.generator_version); this BRM reads " *
        "$(rk_artifact_version())")
    artifact.plan isa _RK_ARTIFACT_PLAN_TYPES || error(
        "RK artifact: `$(path)` carries a $(typeof(artifact.plan)), " *
        "not an RK plan")
    _check_emitted(_rk_artifact_program(artifact), artifact.case_id)
    return nothing
end

"""
    show_rk_plan(plan) -> String

Compact multi-line dump of an RK plan (the Layer-2
section body): one `key = value` line per plan component. Pure rendering;
the worker splices it verbatim.
"""
function show_rk_plan(plan::_RKStructuralPlan)
    rs = ["($(r.family) $(r.link), response $(r.response), " *
          "predictor $(r.predictor), scale $(_rk_show_scale(r.scale)))" *
          (r.weights isa _RKPrecisionWeights ? ", precision $(r.weights.source)" :
           r.weights === nothing ? "" : ", weights $(r.weights)") *
          ", evidence ($(r.evidence.kind))" for r in plan.responses]
    ps = ["($(p.name), $(p.link), terms [$(_rk_show_terms(p.terms))])"
        for p in _brm_statements(plan.predictors)]
    prs = ["($(p.predictor), $(p.addressee), $(p.family), " *
          "$(_rk_show_args(p.args)))" for p in plan.population_priors]
    smps = ["($(p.name), $(p.family), $(_rk_show_args(p.args)))"
        for p in _brm_statements(plan.parameters)]
    as = ["($(a.name) = $(_rk_show_expr(a.expression)))" for a in _brm_statements(plan.assignments)]
    ds = [_rk_show_derived(d) for d in plan.derived]
    cols = sort!(string.(collect(keys(plan.columns))))
    lines = [
        "n_obs = $(plan.n_obs)",
        "responses   = [$(join(rs, ", "))]",
        "predictors  = [$(join(ps, ", "))]",
        "priors      = [$(join(prs, ", "))]",
        "parameters  = [$(join(smps, ", "))]",
        "assignments = [$(join(as, ", "))]",
        "derived     = [$(join(ds, ", "))]",
        "columns     = [$(join(cols, ", "))]",
    ]
    isempty(plan.ranef_buckets) || push!(lines,
        "ranef       = [$(join((string(b.label) for b in plan.ranef_buckets), ", "))]")
    isempty(plan.vector_parameters) || push!(lines,
        "vectors     = [$(join((string(v.name) for v in plan.vector_parameters), ", "))]")
    return join(lines, "\n") * "\n"
end

function show_rk_plan(plan::_RKValuePlan)
    "values      = ordinary callable assignments\n" *
        "observations = [$(join((string(o.name) for o in _brm_statements(plan.observations)), ", "))]\n" *
        show_rk_plan(plan.regression)
end

function _rk_show_terms(terms)
    return join([string(t.kind) * " [" *
                 join(string.(t.columns), ", ") * "]" for t in terms], ", ")
end

_rk_show_scale(s::Symbol) = string(s)
_rk_show_scale(s) = repr(s)
_rk_show_args(args::Tuple) = "(" * join(repr.(args), ", ") * ")"
_rk_show_args(args) = repr(args)
# A fit-role input is bound data; name what it copies, not its values.
_rk_show_derived(d) = d.expression.head === :_rk_fit_input ?
    "($(d.name) = fit-role input of $(_rk_fit_twinned(d.label)))" :
    "($(d.name) = $(_rk_show_expr(d.expression)))"
_rk_show_expr(e::Expr) = sprint(Base.show_unquoted, e)
_rk_show_expr(e) = repr(e)

# ---------------------------------------------------------------- SB numbers
#
# The SB leg recipe (sibling SB briefs, e.g. fam-gaussian 1fl6esj):
# SBBRMI → stan_instantiate → direct BridgeStan calls with
# propto=false, jacobian=true (no StanProblem rewrap needed) → value +
# AD gradient, mapped back to the RK u-order via an explicit per-case
# map, cross-checked against central differences of the same compiled
# model and an optional caller oracle. The map is explicit because RK
# layout names and Stan unconstrained names live in different
# namespaces; guessing across them would risk silent wrong values, so
# resolution is mechanical and validated (bijection + full coverage),
# never inferred.

"""
    resolve_sb_map(sb_map, rk_names, stan_names; case_id) -> Vector{Int}

Resolve an explicit per-case SB map
(`sb_map::AbstractVector{<:Pair{Symbol,String}}`, RK coordinate name ⇒
Stan unconstrained name) to the Stan-order permutation
`stan_u[i] == rk_u[perm[i]]`. Fails closed on unknown names, duplicates,
or partial coverage — the map must be a bijection over BOTH name lists.
Pure (no Stan); the worker resolves after compiling.
"""
function resolve_sb_map(sb_map::AbstractVector, rk_names::AbstractVector,
        stan_names::AbstractVector; case_id::AbstractString="?")
    rk_pos = Dict{Symbol,Int}(n => i for (i, n) in enumerate(rk_names))
    stan_pos = Dict{String,Int}(n => i for (i, n) in enumerate(stan_names))
    length(rk_pos) == length(rk_names) || error(
        "SB numbers: case `$(case_id)`: RK coordinate names are not unique")
    length(stan_pos) == length(stan_names) || error(
        "SB numbers: case `$(case_id)`: Stan unconstrained names are not unique")
    length(sb_map) == length(rk_names) == length(stan_names) || error(
        "SB numbers: case `$(case_id)`: map covers $(length(sb_map)) " *
        "entries for $(length(rk_names)) RK coords / " *
        "$(length(stan_names)) Stan params — full bijection required")
    perm = Vector{Int}(undef, length(stan_names))
    seen_rk = Set{Symbol}()
    seen_stan = Set{String}()
    for (rk_name, stan_name) in sb_map
        rk_name isa Symbol || error(
            "SB numbers: case `$(case_id)`: RK name `$(rk_name)` is not a Symbol")
        stan_name isa AbstractString || error(
            "SB numbers: case `$(case_id)`: Stan name `$(rk_name)` " *
            "is not a String")
        rk_name in seen_rk && error(
            "SB numbers: case `$(case_id)`: RK name `$(rk_name)` mapped twice")
        stan_name in seen_stan && error(
            "SB numbers: case `$(case_id)`: Stan name `$(stan_name)` " *
            "mapped twice")
        haskey(rk_pos, rk_name) || error(
            "SB numbers: case `$(case_id)`: RK name `$(rk_name)` " *
            "matches no layout coordinate (have [$(join(rk_names, ", "))])")
        haskey(stan_pos, stan_name) || error(
            "SB numbers: case `$(case_id)`: Stan name `$(stan_name)` " *
            "matches no unconstrained parameter " *
            "(have [$(join(stan_names, ", "))])")
        push!(seen_rk, rk_name)
        push!(seen_stan, stan_name)
        perm[stan_pos[stan_name]] = rk_pos[rk_name]
    end
    return perm
end

"""
    apply_sb_map(u_rk, perm) -> u_stan
    unmap_sb_grad(g_stan, perm) -> g_rk

Apply a `resolve_sb_map` permutation (RK-order ⇒ Stan-order) and map a
Stan-order gradient back to RK u-order. Pure; bounds-checked by indexing.
"""
apply_sb_map(u_rk::AbstractVector, perm::AbstractVector{Int}) = u_rk[perm]

function unmap_sb_grad(g_stan::AbstractVector, perm::AbstractVector{Int})
    length(g_stan) == length(perm) || error(
        "SB numbers: Stan gradient has $(length(g_stan)) entries for " *
        "$(length(perm)) mapped coordinates")
    g_rk = similar(g_stan)
    for (stan_i, rk_i) in enumerate(perm)
        g_rk[rk_i] = g_stan[stan_i]
    end
    return g_rk
end


function _sb_oracle(oracle::Nothing, u_rk, value, case_id)
    return nothing, nothing
end

function _sb_oracle(oracle, u_rk, value, case_id)
    oracle_value = Float64(oracle(u_rk))
    isfinite(oracle_value) || error(
        "SB numbers: case `$(case_id)`: oracle value is not finite")
    return oracle_value, abs(oracle_value - value)
end

function _sb_central_diff(f, u::Vector{Float64}, h::Float64)
    g = Vector{Float64}(undef, length(u))
    up = copy(u)
    um = copy(u)
    for i in eachindex(u)
        up[i] = u[i] + h
        um[i] = u[i] - h
        g[i] = (f(up) - f(um)) / (2h)
        up[i] = u[i]
        um[i] = u[i]
    end
    return g
end
