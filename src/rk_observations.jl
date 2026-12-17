# The full statistical program with a selection of its responses held out: the
# plan of the fit that observes them, and the names whose values stay unbound.
struct _RKHeldOutPlan{P}
    parent::P
    held_out::Set{Symbol}
end
_rk_extent_bindings(plan::_RKHeldOutPlan) = _rk_extent_bindings(plan.parent)
_rk_input_bindings(plan::_RKHeldOutPlan) = _rk_input_bindings(plan.parent)
_rk_generated_input_entries(plan::_RKHeldOutPlan) = _rk_generated_input_entries(plan.parent)

# The omitted top-level responses of `brmi`: each unbound sampled declaration
# that is an observation rather than a prior. This is the classification the
# Stan backend's declaration plan applies to its emitted body
# (`_sb_plan_observation_keys`), read here from BRM's prepared program, in
# definition order:
# - a declared vector parameter is a prior, whatever data sizes it;
# - a declaration whose law varies by row is an observation. A scalar
#   summary or one entry of a data vector carries no row axis, and neither do
#   the declaration bounds of a plain `~` (`_rk_bound_references!`);
# - so is one whose law is observation-only (`_sb_plan_observation_only`);
# - otherwise one that another declaration reads, or whose law reads only
#   scalar data constants, is a prior, and so is one whose law reads no value.
# A Dirichlet's concentration data counts as a constant.
Base.@nospecializeinfer function _rk_omitted_responses(@nospecialize(brmi::BRMI))
    context = _brm_backend_context(brmi)
    program = _brm_prepare_program(brmi; context)
    data = context.data
    constants = Set{Symbol}(k for (k, v) in pairs(data) if v isa Real)
    for op in program.operations
        _rk_dirichlet_law(op.expression) &&
            union!(constants, (k for k in _rk_law_references(op.expression) if haskey(data, k)))
    end
    varying = setdiff(Set{Symbol}(keys(data)), constants)
    read = Set{Symbol}(dep for op in program.operations for dep in op.dependencies)
    byname = Dict(op.name => op for op in program.operations)
    responses = Set{Symbol}()
    for key in program.order
        op = byname[key]
        parameter = op.role === :parameter
        parameter && _sb_plan_vector_prior(brmi, key) && continue
        refs = _rk_law_references(op.expression, parameter ? varying : nothing)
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
_rk_law_references(@nospecialize(expression), varying) = Set{Symbol}()
function _rk_law_references(@nospecialize(expression::ExprColumn), varying=nothing)
    refs = Set{Symbol}()
    length(getargs(expression)) == 2 || return refs
    rhs = last(getargs(expression))
    # One assignment can feed both a scalar prior and an explicit broadcast
    # observation. Keep its inputs intact, and check for scalar reductions
    # only at the ambiguous sampling statement.
    if isnothing(varying) || get(getkwargs(expression), :broadcast_observation, false) ||
            (getf(expression) === (~) && rhs isa ExprColumn && _sb_observation_only_law(getf(rhs), rhs))
        return _brm_operation_references!(refs, rhs)
    end
    bounded = rhs isa ExprColumn && _rk_declares_bounds(rhs)
    bounded || return _rk_row_references!(refs, rhs, varying)
    foreach((@nospecialize(arg)) -> _rk_row_references!(refs, arg, varying), getargs(rhs))
    _rk_bound_references!(refs, rhs, varying)
end

# `x ~ D(args...; lower, upper)`, which `restricted(D, lower, upper)` becomes,
# limits the support of the one draw `x`. A data vector there gives `x` no rows:
# the scalar checks refuse it by the parameter's name (`_rk_parameter_bound`).
# One bound per element is the declared vector's, `x[1:n] .~ D.(args...; lower,
# upper)`. The other names a bound reads stay dependencies of the law.
_rk_declares_bounds(@nospecialize(law::ExprColumn)) =
    getf(law) !== truncated && any(in((:lower, :upper)), keys(getkwargs(law)))
function _rk_bound_references!(refs, @nospecialize(law::ExprColumn), varying)
    for (key, value) in pairs(getkwargs(law))
        reads = _rk_row_references!(Set{Symbol}(), value, varying)
        union!(refs, key in (:lower, :upper) ? setdiff!(reads, varying) : reads)
    end
    refs
end

# The prepared program keeps every dependency. For the response shape,
# use the same axis as a model offset. A scalar mean(x) in a prior does
# not make its draw a vector when a plate reads it. In mean(x) .+ x the
# second read still supplies rows.
function _rk_known_scalar(@nospecialize(node))
    axis = _rk_model_value_axis(node, nothing)
    _rk_scalar_axis(axis) && isempty(_rk_scalar_reductions(axis))
end
_rk_row_references!(refs, @nospecialize(node), varying) = _brm_operation_references!(refs, node)
function _rk_row_references!(refs, @nospecialize(node::NamedColumn), varying)
    name(node) in varying && parent(node) isa ExprColumn{typeof(assign)} &&
        _rk_known_scalar(node) && return refs
    _brm_operation_references!(refs, node)
end
function _rk_row_references!(refs, @nospecialize(node::ExprColumn), varying)
    f = getf(node)
    f === constant && return refs
    (f in _RK_ASSIGNMENT_REDUCTIONS || f === getindex) && _rk_known_scalar(node) && return refs
    _brm_foreach_child((@nospecialize(arg)) -> _rk_row_references!(refs, arg, varying), node)
    refs
end

_rk_dirichlet_law(@nospecialize(expression)) = false
function _rk_dirichlet_law(@nospecialize(expression::ExprColumn{typeof(~)}))
    rhs = last(getargs(expression, 2))
    rhs isa ExprColumn && getf(rhs) === Dirichlet
end

# The module authoring the model's cells, where the Stan program reads the
# functions they call; no keyword without a cell.
Base.@nospecializeinfer function _rk_cell_module(@nospecialize(brmi::BRMI))
    operations = _rk_kernel_ops(brmi)
    isempty(operations) && return (;)
    (; mod=_brm_inline_scope(first(getargs(last(first(operations))))))
end

function Base.getproperty(plan::_RKHeldOutPlan, field::Symbol)
    field in (:parent, :held_out) ? getfield(plan, field) :
        getproperty(getfield(plan, :parent), field)
end

function _rk_backend_from_plan end

# Marking a response changes only its value. Rebinding every column from the
# numerical inputs would replace collection axes with integer positions and
# lose the record fields their component calls need.
struct _RKResponseSubstitution <: _BRMRebindPass
    responses::Dict{Symbol,Any}
    rebuilt::_BRMRebuiltDeclarations
end
_RKResponseSubstitution(responses) =
    _RKResponseSubstitution(responses, _BRMRebuiltDeclarations())
function _brm_rebind_value(x::NamedColumn, pass::_RKResponseSubstitution)
    if parent(x) isa Union{DataColumn,MissingColumn}
        haskey(pass.responses, name(x)) || return x
        return NamedColumn(name(x), DataColumn(pass.responses[name(x)]))
    end
    _brm_rebuild_declaration(x, pass, pass.rebuilt)
end
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_RKResponseSubstitution) = x

# A response the data hold no column for is an ordinary unobserved site of the
# model. Declare it as a response without values, so planning gives it and
# everything it reads their place in the one emitted program. It is not among
# the names a lowering conditions on (`_rk_conditioned_names`): RKPPL's
# activity analysis decides which sites the sampler fits and which are
# generated quantities.
Base.@nospecializeinfer function _rk_declare_omitted_responses(@nospecialize(brmi::BRMI))
    omitted = _rk_omitted_response_columns(brmi)
    isempty(omitted) && return brmi
    _brm_rebind_brmi(brmi, _RKResponseSubstitution(omitted))
end

# The names a lowering conditions on: the plan's responses that the model
# observes. An omitted response is planned and emitted like any response and
# is no observation.
_rk_conditioned_names(plan) = Tuple(name for name in _rk_observed_names(plan)
    if !_rk_omitted_column(get(plan.columns, name, nothing)))

# The names RKPPL assigns to postprocessing, including definitions that
# depend only on fitted values but are never read by the likelihood.
_rk_unfitted_names(roles) = union!(Set{Symbol}(roles.generated), roles.unreached)
function _rk_bound_roles end

# A plan's activity decision.
_rk_plan_inactive(plan::_RKStructuralPlan) = plan.inactive
_rk_plan_inactive(plan::_RKValuePlan) = plan.regression.inactive
_rk_plan_inactive(plan::_RKHeldOutPlan) = _rk_plan_inactive(plan.parent)

# What to plan `plan`'s model with next, given RKPPL's `roles` of its lowered
# program (`authored_roles`): the predictors that are no part of the fit while
# other predictors are. A joint population block and a shared `|ID|` block are
# one sampled site each, which RKPPL fits whole when a likelihood term reads
# any part of it. Stating them once per role leaves the sampler the active part
# and makes the rest a generated quantity. SBBRMI splits its shared blocks the
# same way, from StanBlocks' traced placement (`sb_marginal_ranef.jl`).
# Correctness never depends on the decision: either statement is the same
# prior. Empty when all predictors have one role.
function _rk_split_predictors(plan, roles, emitted)
    unfitted = _rk_unfitted_names(roles)
    fitted = Set{Symbol}(roles.fitted)
    predictors = _rk_replay_predictors(plan)
    # A likelihood can read log_v while leaving v = exp.(log_v) unused.
    linear = _rk_link_scale_names(emitted, predictors)
    inactive = Set{Symbol}(predictor.name for predictor in predictors
        if predictor.name in unfitted &&
            get(linear, predictor.name, predictor.name) ∉ fitted)
    isempty(inactive) || length(inactive) == length(predictors) ? Set{Symbol}() : inactive
end

_rk_omitted_column(column) = column isa _BRMAbsentResponse && column.omitted

_rk_plan_summary(plan::_RKHeldOutPlan) =
    _rk_plan_summary(plan.parent) * " (withheld: " *
    join(string.(sort!(collect(plan.held_out))), ", ") * ")"

# Compilation of preparation must not scale with the entire BRMI source type.
# This barrier applies only to planning; emitted numerical kernels retain their
# ordinary specialization and contain exactly the same source and data.
# `inactive`: the predictors RKPPL's activity analysis found unfitted on a first
# lowering of this model while it fits others (`_rk_split_predictors`).
Base.@nospecializeinfer function _brm_rk_plan(@nospecialize(brmi::BRMI); held_out=(),
        fitted_constants=(_name, _source) -> nothing, inactive=())
    previous = _brm_enter_task_local!(_RK_INACTIVE_PREDICTORS, Set{Symbol}(inactive))
    try
        _brm_rk_role_plan(brmi, held_out, fitted_constants)
    finally
        _brm_leave_task_local!(_RK_INACTIVE_PREDICTORS, previous)
    end
end
Base.@nospecializeinfer function _brm_rk_role_plan(@nospecialize(brmi::BRMI), held_out,
        fitted_constants)
    # A frozen `reprocess` replay reads every `constant(...)` at its fitted value.
    brmi = _brm_evaluate_constants(brmi; fitted=fitted_constants)
    brmi = _rk_hold_out_values(_rk_declare_omitted_responses(brmi), held_out)
    # Model code follows Julia, also in a model no builder finalized.
    brmi = _brm_resolve_prior_addresses(
        _rk_julia_calls_differentiate(_brm_julia_values(brmi; final=true)))
    # A `constant(...)` becomes a named data constant (a number or an array),
    # which the graph binds.
    brmi, constants = _brm_resolve_constants(brmi; prefix="RK backend")
    # A data-only assignment is planned as a data column and computed in the
    # graph from its own inputs (user decision `1tb1jrg`).
    brmi, assignments = _brm_resolve_data_assignments(brmi; prefix="RK backend")
    selected = _rk_held_out_selection(brmi, held_out)
    known_scalars = Ref{Any}(nothing)
    original = _brm_rk_unselected_plan(brmi, known_scalars)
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
#
# `written` names the completions whose completed column no likelihood term
# reads in the model as written (`_rk_written_completions`). Their entries of
# no group are a generated quantity and keep their law: the density remainder a
# non-centered entry observes is a likelihood term, which would make them
# parameters fitted through their own prior. A replay passes the fit's request
# and decision together (`_RKCompletionRequest`).
struct _RKCompletionRequest
    noncentered::Tuple{Vararg{Symbol}}
    written::Tuple{Vararg{Symbol}}
end
_rk_plan_completions(plan, request::_RKCompletionRequest; written=()) =
    _rk_plan_completions(plan, request.noncentered; written=request.written)
function _rk_plan_completions(plan, mode; written=())
    mode === :centered && return plan
    mode === :noncentered && return _rk_noncentered_completions(plan, nothing, written)
    mode isa Symbol && throw(ArgumentError("completions must be :centered, " *
        ":noncentered or a collection of `mi` sources to non-center, got :$mode"))
    sources = Set{Symbol}()
    for source in mode
        source isa Symbol || throw(ArgumentError("completions: a collection names " *
            "`mi` sources as Symbols, got $(repr(source))"))
        push!(sources, source)
    end
    isempty(sources) && return plan
    _rk_noncentered_completions(plan, sources, written)
end
# `sources === nothing` non-centers every completion.
function _rk_noncentered_completions(plan::_RKValuePlan, sources, written)
    _rk_check_completion_sources(sources, _rk_completion_sources(plan))
    _RKValuePlan(plan.regression, plan.assignments, plan.observations, plan.columns,
        map(c -> sources === nothing || c.source in sources ?
            _rk_noncentered_completion(c, c.source in written) : c, plan.completions))
end
_rk_noncentered_completions(plan::_RKHeldOutPlan, sources, written) =
    _RKHeldOutPlan(_rk_noncentered_completions(plan.parent, sources, written), plan.held_out)
# A plan without completions has nothing to non-center.
function _rk_noncentered_completions(plan::_RKStructuralPlan, sources, written)
    _rk_check_completion_sources(sources, _rk_completion_sources(plan))
    plan
end
# The `mi` sources a `completions` collection may name in a plan.
_rk_completion_sources(plan::_RKValuePlan) = (c.source for c in plan.completions)
_rk_completion_sources(plan::_RKHeldOutPlan) = _rk_completion_sources(plan.parent)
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
function _rk_noncentered_completion(c::_RKMissingValueSpec, written::Bool=false)
    # A completion without group totals that no likelihood term reads has free
    # entries only: it stays as written.
    written && c.totals === nothing && return c
    d = c.distribution
    F = d.callable
    # Free entries (all of a plain completion's; those of no group with a
    # total) keep the law's support transform and observe its density
    # remainder, which need a continuous univariate law of positional
    # arguments. Grouped entries alone take any shares law (their group terms).
    free = !written && (c.totals === nothing || c.free_weights !== nothing)
    !free || _rk_location_scale_law(d) || _brm_lower_family(F) ||
        (!(F isa Type) || F <: ContinuousUnivariateDistribution) && isempty(d.kwargs) ||
        error("RK backend: completions=:noncentered draws `mi($(c.source))`'s " *
            "missing entries as standard normal draws carried to the law's support, " *
            "which needs a continuous univariate law of positional arguments; " *
            "its law is `$F`" * (isempty(d.kwargs) ? "" :
                " with keywords $(join(keys(d.kwargs), ", "))"))
    _RKMissingValueSpec(c.source, c.observed, c.observed_rows, c.missing_rows,
        c.observed_component, c.order, c.nmissing, d, true,
        c.totals, c.free_weights, written)
end
# The completion parametrization of an existing plan, as `RKBRMI(brmi;
# completions)` takes it: `:centered`, `:noncentered`, or the non-centered
# sources when only some are.
function _rk_completion_mode(plan::_RKValuePlan)
    noncentered = Symbol[c.source for c in plan.completions if c.noncentered]
    isempty(noncentered) ? :centered :
        length(noncentered) == length(plan.completions) ? :noncentered : Tuple(noncentered)
end
# What a replay plans a fit's completions with: its parametrization, and with
# it the completions whose free entries keep their law as written, when there
# are any (`_RKCompletionRequest`). A replay reads the fit's draws, so it takes
# the fit's decision and reads no roles of its own.
function _rk_completion_request(plan::_RKValuePlan)
    written = Symbol[c.source for c in plan.completions if c.free_written]
    isempty(written) && return _rk_completion_mode(plan)
    _RKCompletionRequest(Tuple(c.source for c in plan.completions if c.noncentered),
        Tuple(written))
end
_rk_completion_request(plan::_RKHeldOutPlan) = _rk_completion_request(plan.parent)
_rk_completion_request(plan) = :centered
# The completions of `plan` that sample a standard normal draw per free entry
# and observe its density remainder. Only they need the roles of the model as
# written: a location-scale completion observes nothing, so its role is the
# same either way.
_rk_weighted_completions(plan::_RKValuePlan) =
    Symbol[c.source for c in plan.completions if _rk_mi_free_weight_name(c) !== nothing]
_rk_weighted_completions(plan::_RKHeldOutPlan) = _rk_weighted_completions(plan.parent)
_rk_weighted_completions(plan) = Symbol[]
# Of `sources`, the completions whose free entries the fit does not sample,
# given the coordinate records and ReactiveKernelsPPL's roles
# (`authored_roles`) of the model with every completion as written. The record
# of a completion's free entries names them by the path the roles do.
function _rk_written_completions(sources, records, roles)
    free = Dict{Symbol,Symbol}(record.target => record.declaration for record in records
        if record.kind === :missing_value && record.bijection === nothing)
    fitted = Set{Symbol}(roles.fitted)
    unfitted = union!(Set{Symbol}(roles.generated), roles.unreached)
    filter(collect(Symbol, sources)) do source
        # A completion without free entries files no record of them.
        entries = get(free, source, nothing)
        entries === nothing && return false
        entries in fitted && return false
        entries in unfitted || error("RK backend: internal: the free entries " *
            "`$entries` of `mi($source)` have no role in the model as written")
        true
    end
end
_rk_completion_mode(plan::_RKHeldOutPlan) = _rk_completion_mode(plan.parent)
_rk_completion_mode(plan) = :centered

Base.@nospecializeinfer function _rk_held_out_selection(@nospecialize(brmi::BRMI), held_out)
    request = _brm_held_out_request(held_out; prefix="RK backend")
    isempty(request.names) && return Set{Symbol}()
    aliases = Dict{Symbol,Set{Symbol}}()
    sources = Set{Symbol}()
    unbound = Symbol[]
    columns = Dict{Symbol,Any}()
    function record(target, column)
        source = _brm_observation_name(column)
        # A declaration for an omitted response has a column for planning,
        # but supplies no observation that can be held out.
        _rk_raw_data_columns!(columns, column)
        if source === nothing || _rk_omitted_column(get(columns, source, nothing))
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

# A held-out response is the model of the fit that observes it, conditioned on
# that response without its values: the program and the coordinates are the
# full fit's, so its draws name them, and the response is planned as a design
# without its column plans it (`_rk_hold_out_values`). RKPPL answers values,
# priors and redraws on such a binding and refuses its density. A fit that
# does not condition on a response omits its column instead.
_rk_emit_ast(plan::_RKHeldOutPlan; kwargs...) = _rk_emit_ast(plan.parent; kwargs...)
_rk_conditioned_names(plan::_RKHeldOutPlan) = _rk_conditioned_names(plan.parent)
Base.@nospecializeinfer function _rk_hold_out_values(@nospecialize(brmi::BRMI), held_out)
    selected = _rk_held_out_selection(brmi, held_out)
    isempty(selected) && return brmi
    columns = _rk_training_columns(brmi)
    absent = Dict{Symbol,Any}(
        name => _BRMAbsentResponse{eltype(columns[name])}(name, false, columns[name])
        for name in selected
        if haskey(columns, name) && !(columns[name] isa _BRMAbsentResponse))
    isempty(absent) ? brmi :
        _brm_rebind_brmi(brmi, _RKResponseSubstitution(absent))
end

_rk_observed_names(plan::_RKStructuralPlan) = (_rk_structural_responses(plan)...,
    _rk_placeholder_names(plan)...)
# The responses alone.
_rk_structural_responses(plan::_RKStructuralPlan) = Tuple(unique(
    [name for response in plan.responses for name in
        (response.response, response.extra_responses...)]))
# With the placeholders (`_rk_placeholder_names`).
_rk_observed_names(plan::_RKValuePlan) = (Tuple(o.name for o in plan.observations)...,
    (name for assignment in plan.assignments if assignment isa _RKPreparedSubmodelAssignment
        for name in assignment.observed)...,
    (name for kernel in _rk_plan_kernels(plan) for statement in kernel.body
        if _rk_is_cell_component(statement) for name in _rk_cell_component_observations(statement))...,
    _rk_placeholder_names(plan)...)

# Bound data that a submodel observes only to carry part of a prior's density,
# because a submodel may observe only an argument bound to data: a non-centered
# `mi(x)::shares(total, rows)` completion's group terms
# (`_rk_mi_grouped_arguments!`), a non-centered completion's free entry
# remainder (`_rk_mi_free_part`) and a `car_units` field's unit terms
# (`_rk_ast_car_separated!`). They are observed like data but are not data.
_rk_placeholder_names(plan) = ()
_rk_placeholder_names(plan::_RKStructuralPlan) = _rk_car_term_placeholders(plan)
_rk_placeholder_names(plan::_RKValuePlan) = (
    (c.totals.weights for c in plan.completions if c.noncentered && c.totals !== nothing)...,
    (_rk_mi_free_weight_name(c) for c in plan.completions if _rk_mi_free_weight_name(c) !== nothing)...,
    _rk_car_term_placeholders(plan)...)
_rk_placeholder_names(plan::_RKHeldOutPlan) = _rk_placeholder_names(plan.parent)

function _rk_mi_free_weight_name(c::_RKMissingValueSpec)
    _rk_mi_free_noncentered(c) ? c.free_weights : nothing
end
# The placeholders a `car_units` field's unit terms observe (`_rk_ast_car_separated!`).
_rk_car_term_placeholders(plan) = Tuple(term.options.separation.terms
    for predictor in _rk_replay_predictors(plan) for term in predictor.terms
    if term.kind === :car && get(term.options, :separation, nothing) !== nothing &&
        term.options.separation.terms !== nothing)
_rk_observed_names(plan::_RKHeldOutPlan) = Tuple(
    name for name in _rk_observed_names(plan.parent) if !(name in plan.held_out))
