# Keep the full statistical program and its coordinate declarations when a
# response is withheld. Selection changes ordinary emitted observation source;
# it never edits an already-lowered RKPPL plan or caller-owned data.
struct _RKHeldOutPlan{P}
    parent::P
    held_out::Set{Symbol}
end
_rk_extent_bindings(plan::_RKHeldOutPlan) = _rk_extent_bindings(plan.parent)
_rk_input_bindings(plan::_RKHeldOutPlan) = _rk_input_bindings(plan.parent)
_rk_generated_input_entries(plan::_RKHeldOutPlan) = _rk_generated_input_entries(plan.parent)

# An unconditioned BRM program whose prior mass is constant forward-
# simulates. Its declarations belong to generation, not to an HMC coordinate
# pack: the fitted density is empty, and the parameter and readout graph is
# prepared when requested. `responses` are its omitted top-level responses
# (`_rk_omitted_responses`), `columns` its data.
struct _RKUnconditionedPlan
    responses::Tuple{Vararg{Symbol}}
    columns::Dict{Symbol,Any}
    replay::Union{Nothing,NamedTuple}
end
_rk_plan_summary(plan::_RKUnconditionedPlan) =
    "unconditioned program (zero fitted coordinates; omitted responses: " *
    (isempty(plan.responses) ? "none" : join(plan.responses, ", ")) * ")"
_rk_observed_names(::_RKUnconditionedPlan) = ()
_rk_emit_ast(::_RKUnconditionedPlan; documentation=(), laws=nothing) =
    _RKEmittedProgram(Expr[], Expr(:block), Pair{Symbol,Any}[])

# The same prior fit has a second graph for generation and readouts. Its
# omitted responses are what distinguishes an omitted outcome from an ordinary
# prior with sampled arguments. Cell-local outcomes are handled by the cell
# planner using their original formals and data bindings.
_rk_prior_response_names(plan::_RKUnconditionedPlan) = plan.responses

# The omitted top-level responses of `brmi`: each unbound sampled declaration
# that is an observation rather than a prior. This is the classification the
# Stan backend's declaration plan applies to its emitted body
# (`_sb_plan_observation_keys`), read here from BRM's prepared program, in
# definition order:
# - a declared vector parameter is a prior, whatever data sizes it;
# - a declaration whose law reads a row-varying value (non-scalar data, or a
#   value computed from it) is an observation, and its value is row-varying;
# - so is one whose law is observation-only (`_sb_plan_observation_only`);
# - otherwise one that another declaration reads, or whose law reads only
#   scalar data constants, is a prior, and so is one whose law reads no value.
# A Dirichlet's concentration data counts as a constant.
Base.@nospecializeinfer function _rk_omitted_responses(@nospecialize(brmi::BRMI))
    context = _brm_backend_context(brmi)
    program = _brm_prepare_program(brmi; context)
    data = context.data
    law_refs = Dict{Symbol,Set{Symbol}}(op.name => _rk_law_references(op.expression)
        for op in program.operations)
    constants = Set{Symbol}(k for (k, v) in pairs(data) if v isa Real)
    for op in program.operations
        _rk_dirichlet_law(op.expression) &&
            union!(constants, (k for k in law_refs[op.name] if haskey(data, k)))
    end
    varying = setdiff(Set{Symbol}(keys(data)), constants)
    read = Set{Symbol}(dep for op in program.operations for dep in op.dependencies)
    byname = Dict(op.name => op for op in program.operations)
    responses = Set{Symbol}()
    for key in program.order
        op = byname[key]
        parameter = op.role === :parameter
        parameter && _sb_plan_vector_prior(brmi, key) && continue
        refs = law_refs[key]
        if any(in(varying), refs)
            push!(varying, key)
            parameter && push!(responses, key)
        elseif parameter && !isempty(refs) && (_sb_plan_observation_only(brmi, key) ||
                !(issubset(refs, constants) || key in read))
            push!(responses, key)
        end
    end
    Tuple(op.name for op in program.operations if op.name in responses)
end
_rk_law_references(@nospecialize(expression)) = Set{Symbol}()
_rk_law_references(@nospecialize(expression::ExprColumn)) =
    length(getargs(expression)) == 2 ?
        _brm_operation_references!(Set{Symbol}(), last(getargs(expression))) : Set{Symbol}()
_rk_dirichlet_law(@nospecialize(expression)) = false
function _rk_dirichlet_law(@nospecialize(expression::ExprColumn{typeof(~)}))
    rhs = last(getargs(expression, 2))
    rhs isa ExprColumn && getf(rhs) === Dirichlet
end

# The declarations of `brmi` whose restricted law's mass moves with a sampled
# value: the law's arguments or bounds read a sampled declaration, or a value
# computed from one, and the law is not a zero-centred Normal on `[0, Inf)`,
# whose mass is one half whatever its scale (`_rk_constant_restriction_mass`).
# Forward sampling such a declaration's normalized truncation would change the
# joint law, so prior draws refuse it. `@brm` reads `restricted(D(args...),
# lower, upper)` as the declaration-bound law `D(args...; lower, upper)`
# (`_brm_restricted_law`), so the bounds are the law's keywords.
Base.@nospecializeinfer function _rk_moving_restrictions(@nospecialize(brmi::BRMI))
    program = _brm_prepare_program(brmi)
    byname = Dict(op.name => op for op in program.operations)
    sampled = Set{Symbol}()
    found = Symbol[]
    for key in program.order
        op = byname[key]
        refs = _rk_law_references(op.expression)
        if op.role === :parameter
            law = last(getargs(op.expression, 2))
            _rk_bounded_law(law) && !isdisjoint(refs, sampled) &&
                !_rk_half_normal_restriction(law) && push!(found, key)
            push!(sampled, key)
        elseif !isdisjoint(refs, sampled)
            push!(sampled, key)
        end
    end
    sort!(found)
end
_rk_literal(x, value) = x isa Number && x == value ||
    x isa NamedColumn && value == Inf && name(x) === :Inf
# A measured covariate's true values (`me(x, sd)`, the latent `me_x`) stay
# sampled in a prior-only program too: the measurement `x` is data and
# conditions them, so forward simulation from their prior alone would ignore
# it. The Stan backend's prior-only program keeps `me_x` a parameter.
function _rk_measured_latents!(names, @nospecialize(x))
    x isa NamedColumn && return _rk_measured_latents!(names, parent(x))
    x isa ExprColumn || return names
    if getf(x) === me && !isempty(getargs(x)) && first(getargs(x)) isa NamedColumn
        push!(names, Symbol(:me_, name(first(getargs(x)))))
    end
    _brm_foreach_child((@nospecialize(a)) -> _rk_measured_latents!(names, a), x)
    names
end

# What keeps a prior-only program from forward simulation: its moving
# restrictions and its measured covariates' latent values.
Base.@nospecializeinfer function _rk_prior_kept_sampled(@nospecialize(brmi::BRMI))
    measured = Symbol[]
    foreach(x -> _rk_measured_latents!(measured, x), _brm_operation_values(brmi))
    sort!(unique!(vcat(_rk_moving_restrictions(brmi), measured)))
end

_rk_bounded_law(@nospecialize(law)) =
    law isa ExprColumn && getf(law) !== truncated &&
        any(in((:lower, :upper)), keys(getkwargs(law)))
function _rk_half_normal_restriction(@nospecialize(law::ExprColumn))
    bounds = getkwargs(law)
    getf(law) === Normal && length(getargs(law)) == 2 && _rk_literal(first(getargs(law)), 0) &&
        haskey(bounds, :lower) && _rk_literal(bounds[:lower], 0) &&
        (!haskey(bounds, :upper) || _rk_literal(bounds[:upper], Inf))
end

Base.@nospecializeinfer function _rk_prior_value_plan(@nospecialize(brmi::BRMI),
        response_names; @nospecialize(value_roots=nothing))
    entries = filter(p -> first(p) ∉ response_names, _brm_operation_entries(brmi))
    source = BRMI((; entries...), brmi.documentation)
    program = _brm_prepare_program(source;
        context=_brm_backend_context(source; retain_mm_sources=true))
    kernels = _rk_prepare_kernel_values(program)
    submodels = _rk_prepare_submodel_values(program)
    roots = value_roots === nothing ? Tuple(op.name for op in program.operations
        if op.role in (:parameter, :assignment, :predictor)) : value_roots
    values = _brm_rk_value_plan(source, program, (); kernels, submodels, value_roots=roots)
    isempty(kernels) ? values : _rk_with_kernel_observations(values, kernels, program)
end

# The module authoring the model's cells, where the Stan program reads the
# functions they call; no keyword without a cell.
Base.@nospecializeinfer function _rk_cell_module(@nospecialize(brmi::BRMI))
    operations = _rk_kernel_ops(brmi)
    isempty(operations) && return (;)
    (; mod=_brm_inline_scope(first(getargs(last(first(operations))))))
end

Base.@nospecializeinfer function _rk_has_bound_observation(@nospecialize(brmi::BRMI))
    # Bound formula observations, including kernel-cell inputs, use the
    # ordinary planner. Empty bound arrays still retain this fitted role.
    for node in _brm_operation_values(brmi)
        node isa NamedColumn || continue
        operation = parent(node)
        operation isa ExprColumn{typeof(~)} || continue
        lhs, rhs = getargs(operation, 2)
        _brm_observation_name(lhs) === nothing || return true
        if rhs isa ExprColumn && getf(rhs) isa BRMComponent
            nested = _brm_component_instance(getf(rhs), rhs)
            _rk_has_bound_observation(nested) && return true
        end
        rhs isa ExprColumn && getf(rhs) === kernel || continue
        args = getargs(rhs)
        isempty(args) && continue
        parts = _sb_kernel_lambda_parts(first(args))
        parts === nothing && continue
        params, body = parts
        for (param, column) in zip(params, args[2:end])
            _sb_cell_param_observed(body, param) || continue
            _brm_observation_name(column) === nothing || return true
        end
        _rk_cell_component_observes(body, _brm_inline_scope(first(args))) && return true
    end
    false
end

# A component a cell calls observes each input its body samples. A component
# collection calls one per record and passes the record's fields as inputs
# (`record.y[s] .~ Normal.(loc[s], record.scale)`), and only the fields its
# records carry, so a sampled input is bound data, as the Stan backend's
# triage counts the collection's fits.
function _rk_cell_component_observes(body, scope)
    found = false
    function walk(x)
        (found || !(x isa Expr)) && return
        if _rk_sampling_statement(x)
            component = _brm_component_cell_head(x.args[3], scope)
            component isa BRMComponent && _rk_component_observes_input(component) &&
                return (found = true)
        end
        foreach(walk, x.args)
    end
    # A cell's body is its statements (`_sb_kernel_lambda_parts`).
    foreach(walk, body isa AbstractVector ? body : (body,))
    found
end
function _rk_component_observes_input(component::BRMComponent)
    inputs = Set{Symbol}(component.inputs)
    found = false
    function walk(x)
        (found || !(x isa Expr)) && return
        _rk_sampling_statement(x) && _rk_lhs_root(x.args[2]) in inputs && return (found = true)
        foreach(walk, x.args)
    end
    foreach(walk, _brm_component_parts(component.source).body)
    found
end
_rk_sampling_statement(x) = Meta.isexpr(x, :call, 3) && first(x.args) in (:~, :.~)
_rk_lhs_root(x::Symbol) = x
_rk_lhs_root(x::Expr) = x.head in (:ref, :.) && !isempty(x.args) ? _rk_lhs_root(first(x.args)) : nothing
_rk_lhs_root(_) = nothing
Base.@nospecializeinfer function _rk_unconditioned_plan(@nospecialize(brmi::BRMI))
    _rk_has_bound_observation(brmi) && return nothing
    responses = _rk_omitted_responses(brmi)
    kept = _rk_moving_restrictions(brmi)
    # A moving restriction tilts the joint prior. Keep that declaration and
    # its dependency closure sampled; unrelated normalized priors and omitted
    # responses still contribute no fitted coordinates or density.
    isempty(kept) || return _rk_prior_value_plan(brmi, responses; value_roots=kept)
    _RKUnconditionedPlan(responses, _rk_training_columns(brmi), nothing)
end
function Base.getproperty(plan::_RKHeldOutPlan, field::Symbol)
    field in (:parent, :held_out) ? getfield(plan, field) :
        getproperty(getfield(plan, :parent), field)
end

function _rk_check_prior_drawable(@nospecialize(brmi::BRMI))
    # With moving mass a restricted prior stays sampled, as does a measured
    # covariate's latent. Forward sampling them would change the joint law.
    sampled = _rk_prior_kept_sampled(brmi)
    isempty(sampled) || throw(ArgumentError(
        "RK prior draws require a fully generative prior. The model keeps sampled parameters: " *
        join(sampled, ", ") * "."))
    nothing
end
function _rk_prior_value_backend(rk::RKBRMI)
    brmi = parent(rk)
    _rk_check_prior_drawable(brmi)
    prior_responses = _rk_prior_response_names(rk.model_plan)
    plan = _brm_rk_plan(brmi; prior_responses)
    _rk_backend_from_plan(brmi, plan, brm_source(rk))
end
function _rk_backend_from_plan end

# A restriction whose entire joint prior forward-simulates draws from the
# base law conditional on its bounds. The placement check above is essential:
# dropping the probability of those bounds can otherwise bias ancestors.
# Change only the law of a sampling site in the generator's private source.
function _rk_prior_rng_expr(x::Expr, normalize, in_law=false)
    args = copy(x.args)
    if in_law && x.head in (:call, :.) && !isempty(args) && args[1] === :restricted && normalize(x)
        args[1] = :truncated
    end
    sampled = Meta.isexpr(x, :call, 3) && args[1] in (:~, :.~)
    for i in eachindex(args)
        args[i] isa Expr || continue
        args[i] = _rk_prior_rng_expr(args[i], normalize, in_law || (sampled && i == 3))
    end
    Expr(x.head, args...)
end

function _rk_prior_rng_source(emitted::_RKEmittedProgram, normalize=Returns(true))
    main = _rk_prior_rng_expr(emitted.main, normalize)
    defs = map(def -> _rk_prior_rng_expr(def, normalize), emitted.defs)
    laws = Dict{Symbol,Any}(name => _RKLawOverlay(Any[s isa Expr ? _rk_prior_rng_expr(s, normalize) : s
        for s in overlay.statements]) for (name, overlay) in emitted.laws)
    main == emitted.main && defs == emitted.defs && laws == emitted.laws && return emitted
    _RKEmittedProgram(defs, main, emitted.bindings, emitted.reusable_code, laws)
end

# Slice the augmented program in reverse dependency order. Fitted declarations
# are inputs to generation. Within a collection plate retain the original
# sampling call and the cell locals on which its arguments depend.
function _rk_generation_statements(statements, roots, fitted, block_reads)
    needed = setdiff(Set{Symbol}(roots), fitted)
    kept = Any[]
    for statement in Iterators.reverse(statements)
        outputs = _rk_source_outputs!(Set{Symbol}(), statement)
        isdisjoint(outputs, needed) && continue
        body = _rk_plate_body(statement)
        if body !== nothing
            plate = _brm_undoc(statement)
            loop = last(plate.args)
            cells = _rk_generation_statements(body, intersect(needed, outputs), Set{Symbol}(), block_reads)
            statement = Expr(:macrocall, plate.args[1:2]...,
                Expr(:for, first(loop.args), Expr(:block, cells...)))
        end
        push!(kept, statement)
        setdiff!(needed, outputs)
        reads = _rk_source_references(statement, block_reads)
        union!(needed, setdiff!(reads, fitted))
    end
    reverse!(kept)
end

# Expose the physical sampled declarations under their native parameter paths.
# The returned component value can omit a local needed on a different design.
function _rk_generated_source(fit, full, paths)
    fitted = Set{Symbol}()
    foreach(s -> _rk_source_outputs!(fitted, s), fit.main.args)
    generated = _rk_generation_statements(full.main.args, first.(paths), fitted,
        _rk_block_free_reads(full.defs))
    taken = _rk_source_symbols!(Set{Symbol}(), full.main)
    aliases = map(paths) do path
        length(path) == 1 && return only(path)
        field = foldl((base, name) -> Expr(:., base, QuoteNode(name)), path)
        alias = _rk_ast_fresh_name(join(path, "_"), taken)
        push!(generated, Expr(:(=), alias, field))
        alias
    end
    block = Expr(:macrocall, Symbol("@generate"), LineNumberNode(0), Expr(:block, generated...))
    source = _rk_with_main(full, Expr(:block, fit.main.args..., block))
    (; source, aliases)
end

_rk_plan_summary(plan::_RKHeldOutPlan) =
    _rk_plan_summary(plan.parent) * " (withheld: " *
    join(string.(sort!(collect(plan.held_out))), ", ") * ")"

# Compilation of preparation must not scale with the entire BRMI source type.
# This barrier applies only to planning; emitted numerical kernels retain their
# ordinary specialization and contain exactly the same source and data.
Base.@nospecializeinfer function _brm_rk_plan(@nospecialize(brmi::BRMI); held_out=(),
        fitted_constants=(_name, _source) -> nothing, prior_responses=nothing)
    brmi = _brm_resolve_prior_addresses(brmi)
    # A `constant(...)` becomes a named data constant (a number or an array),
    # which the graph binds: evaluated here, or the fitted value on a frozen
    # `reprocess` replay.
    brmi, constants = _brm_resolve_constants(brmi; fitted=fitted_constants,
        prefix="RK backend")
    # A data-only assignment is planned as a data column and computed in the
    # graph from its own inputs (user decision `1tb1jrg`).
    brmi, assignments = _brm_resolve_data_assignments(brmi; prefix="RK backend")
    selected = _rk_held_out_selection(brmi, held_out)
    known_scalars = Ref{Any}(nothing)
    original = isnothing(prior_responses) ? _brm_rk_unselected_plan(brmi, known_scalars) :
        _rk_prior_value_plan(brmi, prior_responses)
    _rk_attach_data_assignments!(original, assignments, constants)
    _rk_define_read_scalars!(original, known_scalars[])
    isempty(selected) ? original : _RKHeldOutPlan(original, selected)
end

# The completion parametrization a lowering asks for: `:centered` (the default)
# samples each missing value under its law; `:noncentered` samples a standard
# normal draw per missing value, so a completion is a unit draw for the NLME
# paths (`brm_nlme_view`); a collection of `mi` sources non-centers those
# completions only. Location-scale laws (`Normal`/`LogNormal(location, scale)`)
# directly have that form. Every other continuous univariate law keeps its
# support transform on the draw (the coordinates are the centred ones) and its
# free entries observe the exact density remainder (`_rk_mi_free_part`). The
# grouped entries of `mi(x)::shares(total, rows)` take it under any law: their
# coordinates are standard normal draws, and each group observes the rest of
# its density (`_rk_emit_missing_totals!`). The density is the centred one in
# every case; only its split into prior and pointwise terms differs.
function _rk_plan_completions(plan, mode)
    mode === :centered && return plan
    mode === :noncentered && return _rk_noncentered_completions(plan, nothing)
    mode isa Symbol && throw(ArgumentError("completions must be :centered, " *
        ":noncentered or a collection of `mi` sources to non-center, got :$mode"))
    sources = Set{Symbol}()
    for source in mode
        source isa Symbol || throw(ArgumentError("completions: a collection names " *
            "`mi` sources as Symbols, got $(repr(source))"))
        push!(sources, source)
    end
    isempty(sources) && return plan
    _rk_noncentered_completions(plan, sources)
end
# `sources === nothing` non-centers every completion.
function _rk_noncentered_completions(plan::_RKValuePlan, sources)
    _rk_check_completion_sources(sources, _rk_completion_sources(plan))
    _RKValuePlan(plan.regression, plan.assignments, plan.observations, plan.columns,
        map(c -> sources === nothing || c.source in sources ?
            _rk_noncentered_completion(c) : c, plan.completions))
end
_rk_noncentered_completions(plan::_RKHeldOutPlan, sources) =
    _RKHeldOutPlan(_rk_noncentered_completions(plan.parent, sources), plan.held_out)
# The regression plan's `mi(y)` responses feed nothing downstream: their
# missing rows are integrated out of the likelihood, which reads the observed
# rows only, and sample no coordinate. Nothing is left to non-center.
function _rk_noncentered_completions(plan::_RKStructuralPlan, sources)
    _rk_check_completion_sources(sources, _rk_completion_sources(plan))
    plan
end
# The `mi` sources a `completions` collection may name in a plan.
_rk_completion_sources(plan::_RKValuePlan) = (c.source for c in plan.completions)
_rk_completion_sources(plan::_RKHeldOutPlan) = _rk_completion_sources(plan.parent)
_rk_completion_sources(plan::_RKStructuralPlan) =
    (r.response for r in plan.responses if r.mi_jobs !== nothing)
_rk_completion_sources(plan) = ()
function _rk_check_completion_sources(sources, completions)
    sources === nothing && return nothing
    known = Set{Symbol}(completions)
    unknown = sort!(collect(setdiff(sources, known)))
    isempty(unknown) || throw(ArgumentError("completions names " *
        join(("`$s`" for s in unknown), ", ") * ", which " *
        (length(unknown) == 1 ? "is not a completion" : "are not completions") *
        " with sampled missing entries in this model" * (isempty(known) ? "" :
            "; those are " * join(("`$s`" for s in sort!(collect(known))), ", "))))
    nothing
end
const _RK_NONCENTERED_LAWS = (Normal, LogNormal)
_rk_location_scale_law(d) =
    d.callable in _RK_NONCENTERED_LAWS && isempty(d.kwargs) && length(d.args) == 2
function _rk_noncentered_completion(c::_RKMissingValueSpec)
    d = c.distribution
    F = d.callable
    # Free entries (all of a plain completion's; those of no group with a
    # total) keep the law's support transform and observe its density
    # remainder, which need a continuous univariate law of positional
    # arguments. Grouped entries alone take any shares law (their group terms).
    free = c.totals === nothing || c.free_weights !== nothing
    !free || _rk_location_scale_law(d) || _brm_lower_family(F) ||
        (!(F isa Type) || F <: ContinuousUnivariateDistribution) && isempty(d.kwargs) ||
        error("RK backend: completions=:noncentered draws `mi($(c.source))`'s " *
            "missing entries as standard normal draws carried to the law's support, " *
            "which needs a continuous univariate law of positional arguments; " *
            "its law is `$F`" * (isempty(d.kwargs) ? "" :
                " with keywords $(join(keys(d.kwargs), ", "))"))
    _RKMissingValueSpec(c.source, c.observed, c.observed_rows, c.missing_rows,
        c.observed_component, c.order, c.nmissing, d, true,
        c.totals, c.free_weights)
end
# The completion parametrization of an existing plan, which a replay keeps:
# `:centered`, `:noncentered`, or the non-centered sources when only some are.
function _rk_completion_mode(plan::_RKValuePlan)
    noncentered = Symbol[c.source for c in plan.completions if c.noncentered]
    isempty(noncentered) ? :centered :
        length(noncentered) == length(plan.completions) ? :noncentered : Tuple(noncentered)
end
_rk_completion_mode(plan::_RKHeldOutPlan) = _rk_completion_mode(plan.parent)
_rk_completion_mode(plan) = :centered

Base.@nospecializeinfer function _rk_held_out_selection(@nospecialize(brmi::BRMI), held_out)
    request = _brm_held_out_request(held_out; prefix="RK backend")
    isempty(request.names) && return Set{Symbol}()
    aliases = Dict{Symbol,Set{Symbol}}()
    sources = Set{Symbol}()
    unbound = Symbol[]
    function record(target, column)
        source = _brm_observation_name(column)
        if source === nothing
            push!(unbound, target)
            return
        end
        push!(sources, source)
        for alias in (target, source)
            push!(get!(() -> Set{Symbol}(), aliases, alias), source)
        end
    end
    for (key, node) in _brm_operation_entries(brmi)
        node isa NamedColumn || continue
        operation = parent(node)
        operation isa ExprColumn{typeof(~)} || continue
        lhs, rhs = getargs(operation, 2)
        if rhs isa ExprColumn && getf(rhs) === kernel
            args = getargs(rhs)
            isempty(args) && continue
            lam = first(args)
            parts = _sb_kernel_lambda_parts(lam)
            parts === nothing && continue
            params, body = parts
            for (param, column) in zip(params, args[2:end])
                _sb_cell_param_observed(body, param) && record(param, column)
            end
        elseif _brm_observation_name(lhs) !== nothing
            record(key, lhs)
        end
    end
    _brm_resolve_held_out(request, aliases, sources, unbound; prefix="RK backend")
end

_rk_emitted_observation_name(lhs::Symbol) = lhs
function _rk_emitted_observation_name(lhs::Expr)
    # A joint `[y1, y2]` target retains the identity of its lead original
    # response column; it must root the complete fitted joint likelihood.
    lhs.head in (:ref, :vect) && !isempty(lhs.args) &&
        return _rk_emitted_observation_name(first(lhs.args))
    # A matrix declared by its slices, `eachrow(G[1:m, 1:n]) .~ law`.
    Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol) &&
        return _rk_emitted_observation_name(lhs.args[2])
    # Joint response rows concatenate their outcome columns explicitly.
    Meta.isexpr(lhs, :call) && length(lhs.args) > 1 && lhs.args[1] === :hcat &&
        return _rk_emitted_observation_name(lhs.args[2])
    nothing
end
_rk_emitted_observation_name(_) = nothing

function _rk_source_symbols!(names, value)
    value = _brm_undoc(value)
    value isa Symbol && push!(names, value)
    value isa Expr && foreach(arg -> _rk_source_symbols!(names, arg), value.args)
    names
end
_rk_source_symbols!(names, values::AbstractVector) =
    (foreach(value -> _rk_source_symbols!(names, value), values); names)
function _rk_source_lhs!(names, lhs)
    name = _rk_emitted_observation_name(lhs)
    name === nothing || push!(names, name)
    Meta.isexpr(lhs, :tuple) && foreach(arg -> _rk_source_lhs!(names, arg), lhs.args)
    names
end
# A `@plate for` cell's bare locals belong to its plate (rkppl-use §13); its
# model outputs are its indexed writes, declarations and observations.
function _rk_source_outputs!(names, statement)
    statement = _brm_undoc(statement)
    statement isa Expr || return names
    if statement.head === :(=)
        _rk_source_lhs!(names, first(statement.args))
    elseif statement.head === :call && length(statement.args) == 3 &&
            first(statement.args) in (:~, :.~)
        _rk_source_lhs!(names, statement.args[2])
    elseif Meta.isexpr(statement, :macrocall) && first(statement.args) === Symbol("@plate") &&
            Meta.isexpr(last(statement.args), :for)
        for cell in last(last(statement.args).args).args
            cell = _brm_undoc(cell)
            Meta.isexpr(cell, :(=)) && !Meta.isexpr(first(cell.args), :ref) && continue
            _rk_source_outputs!(names, cell)
        end
    elseif statement.head in (:macrocall, :for, :block)
        foreach(arg -> _rk_source_outputs!(names, arg), statement.args)
    end
    names
end
function _rk_source_observes(statement, conditioned)
    statement isa Expr || return false
    statement.head === :call && length(statement.args) == 3 &&
        first(statement.args) in (:~, :.~) &&
        _rk_emitted_observation_name(statement.args[2]) in conditioned && return true
    statement.head in (:macrocall, :for, :block) &&
        return any(arg -> _rk_source_observes(arg, conditioned), statement.args)
    false
end
function _rk_source_samples(statement)
    statement isa Expr || return false
    statement.head === :call && length(statement.args) == 3 &&
        first(statement.args) in (:~, :.~) && return true
    statement.head in (:macrocall, :for, :block) &&
        return any(_rk_source_samples, statement.args)
    false
end

function _rk_source_references(statement, block_reads)
    names = _rk_source_symbols!(Set{Symbol}(), statement)
    pending = collect(names)
    for name in pending, dependency in get(block_reads, name, ())
        dependency in names && continue
        push!(names, dependency)
        push!(pending, dependency)
    end
    names
end

# Fitted density follows the original observation graph. Independent priors
# never used by any response become generated draws on the Stan route. Resolve
# this before withholding, so a parameter used by a held-out response stays.
# A compound plate remains atomic; its declared block geometry is preserved.
#
# An authored value no response reads (`retained`: a `@plate` output, an `=`
# assignment, a formula predictor) stays a named graph value when everything
# it needs is deterministic over what the fitted program already computes. It
# adds no density, coordinate or Jacobian, a query plans it only when asked,
# and a caller can request it by the name it was written under.
#
# The coordinate records the emission filed for a removed declaration leave
# with it (`_rk_drop_unfitted_records!`), so the semantic inventory describes
# the fitted program's packed coordinates and nothing else.
#
# Required outputs and their dependencies stay even when no local observation
# reads them. These include a component's return fields, which its caller
# reads, and terms that contribute their own density (grouped completions
# and observed submodel calls).
function _rk_fitted_source(emitted, conditioned; retained=(), coordinates=nothing,
        required=())
    isempty(conditioned) && return emitted
    statements = emitted.main.args
    outputs = [_rk_source_outputs!(Set{Symbol}(), statement) for statement in statements]
    block_reads = _rk_block_free_reads(emitted.defs)
    references = [_rk_source_references(statement, block_reads) for statement in statements]
    kept = [_rk_source_observes(statement, conditioned) ||
        !isdisjoint(outputs[i], required) for (i, statement) in enumerate(statements)]
    needed = Set{Symbol}()
    for i in eachindex(statements)
        kept[i] && union!(needed, references[i])
    end
    changed = true
    while changed
        changed = false
        for i in eachindex(statements)
            (kept[i] || isempty(intersect(outputs[i], needed))) && continue
            kept[i] = true
            union!(needed, references[i])
            changed = true
        end
    end
    _rk_keep_density_factors!(kept, needed, statements, outputs, references)
    for i in eachindex(statements)
        (kept[i] || isdisjoint(outputs[i], retained)) && continue
        closure, reads = Set([i]), copy(references[i])
        changed = true
        while changed
            changed = false
            for j in eachindex(statements)
                (kept[j] || j in closure || isdisjoint(outputs[j], reads)) && continue
                push!(closure, j)
                union!(reads, references[j])
                changed = true
            end
        end
        any(j -> _rk_source_samples(statements[j]), closure) && continue
        foreach(j -> kept[j] = true, closure)
    end
    _rk_drop_unfitted_records!(coordinates, outputs, kept)
    _rk_with_main(emitted, Expr(:block, statements[kept]...))
end
# A density factor, a `~` on a value an assignment defines (rkppl-use §9),
# has no reader of its own: it is part of the prior of the parameters that
# value reads, such as a `family_by` law scoring the entries its code selects
# (src/rk_family_by.jl). It is kept, with what it reads, whenever one of those
# parameters is.
function _rk_keep_density_factors!(kept, needed, statements, outputs, references)
    sampling = [_rk_observation_source_statement(s) for s in statements]
    assigned = Set{Symbol}()
    foreach(i -> sampling[i] || union!(assigned, outputs[i]), eachindex(statements))
    factor = [sampling[i] && !isempty(outputs[i]) && issubset(outputs[i], assigned)
              for i in eachindex(statements)]
    for i in eachindex(statements)
        (kept[i] || !factor[i]) && continue
        closure, reads = Set([i]), copy(references[i])
        changed = true
        while changed
            changed = false
            for j in eachindex(statements)
                (j in closure || factor[j] || isdisjoint(outputs[j], reads)) && continue
                push!(closure, j)
                union!(reads, references[j])
                changed = true
            end
        end
        any(j -> kept[j] && _rk_source_samples(statements[j]), closure) || continue
        for j in closure
            kept[j] || (kept[j] = true; union!(needed, references[j]))
        end
    end
    kept
end

# Withholding changes the observation likelihood. Authored priors and their
# coordinates stay in the program, including priors used only by that response.
function _rk_active_observation_source(emitted, conditioned, held_out)
    statements = emitted.main.args
    names = Set(name for name in conditioned if name in held_out)
    withheld = [_rk_withheld_observation(statement, names) for statement in statements]
    Expr(:block, statements[.!withheld]...)
end
function _rk_withheld_observation(statement, names)
    statement = _brm_undoc(statement)
    statement isa Expr || return false
    statement.head === :call && length(statement.args) == 3 &&
        first(statement.args) in (:~, :.~) &&
        return _rk_emitted_observation_name(statement.args[2]) in names
    # A per-subject observation is a `@plate` holding only that observation.
    body = _rk_plate_body(statement)
    body !== nothing && !isempty(body) && all(s -> _rk_withheld_observation(s, names), body)
end
function _rk_emit_ast(plan::_RKHeldOutPlan; kwargs...)
    emitted = _rk_emit_ast(plan.parent; kwargs...)
    conditioned = _rk_observed_names(plan.parent)
    main = _rk_active_observation_source(emitted, conditioned, plan.held_out)
    _rk_with_main(emitted, main)
end

_rk_observed_names(plan::_RKStructuralPlan) = (_rk_structural_responses(plan)...,
    _rk_car_term_placeholders(plan)...)
# The responses alone: what the fitted source keeps the statements of
# (`_rk_fitted_source`). A regression inside a value plan has none, and is
# then kept whole for the value plan to prune.
_rk_structural_responses(plan::_RKStructuralPlan) = Tuple(unique(
    [name for response in plan.responses for name in
        (response.response, response.extra_responses...)]))
# With the placeholders whose observation carries a non-centered
# `mi(x)::shares(total, rows)` completion's group terms (`_rk_mi_grouped_arguments!`).
_rk_observed_names(plan::_RKValuePlan) = (Tuple(o.name for o in plan.observations)...,
    (name for assignment in plan.assignments if assignment isa _RKPreparedSubmodelAssignment
        for name in assignment.observed)...,
    (name for kernel in _rk_plan_kernels(plan) for statement in kernel.body
        if _rk_is_cell_component(statement) for name in _rk_cell_component_observations(statement))...,
    (c.totals.weights for c in plan.completions if c.noncentered && c.totals !== nothing)...,
    (_rk_mi_free_weight_name(c) for c in plan.completions if _rk_mi_free_weight_name(c) !== nothing)...,
    _rk_car_term_placeholders(plan)...)

function _rk_mi_free_weight_name(c::_RKMissingValueSpec)
    c.noncentered ? c.free_weights : nothing
end
# The placeholders a `car_units` field's unit terms observe (`_rk_ast_car_separated!`).
_rk_car_term_placeholders(plan) = Tuple(term.options.separation.terms
    for predictor in _rk_replay_predictors(plan) for term in predictor.terms
    if term.kind === :car && get(term.options, :separation, nothing) !== nothing &&
        term.options.separation.terms !== nothing)
_rk_observed_names(plan::_RKHeldOutPlan) = Tuple(
    name for name in _rk_observed_names(plan.parent) if !(name in plan.held_out))
