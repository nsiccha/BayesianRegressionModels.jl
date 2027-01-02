# Moved from src/component_collection_cells.jl: the definitions that use StanBlocks.

function _sb_collection_cell!(body, data, axis, names, params, scope)
    i = findfirst(st -> isxcall(st, :~) && st.args[2] === last(axis.path), body)
    isnothing(i) && return body
    lhs, call = body[i].args[2:end]
    component = _brm_component_cell_head(call, scope)
    inputs = Dict(param => source for (param, source) in zip(params, names) if haskey(data, source))
    columns = Dict(param => data[source] for (param, source) in inputs)
    read = _brm_cell_value_refs!(Set{Symbol}(), call)
    rhs = _brm_component_cell_ir(component, call, scope, (;), filter(key -> _sb_names_plate_output(key, data), read),
        _sb_cell_flags(read, names, params, data), merge!(Dict{Symbol,Any}(key => _sb_name_kinds(key, data)
            for key in read), _sb_cell_kinds(names, params, data)))
    calls = _brm_collection_cell_calls(component, rhs, columns, length(axis))
    isnothing(calls) && return body
    _sb_check_cell_defaults(component, rhs, _sb_cell_singles(names, params, data))
    _brm_check_member_budgets(axis, component, first(calls))
    # A frozen parent re-emission must also freeze each keyed member's
    # preprocessing. Collection replay has already checked the member layout;
    # the axis identifies the variant, and its fits follow the same key order.
    frozen = _sb_frozen_preproc(data)
    records = isnothing(frozen) ? _BRMCollectionCellReplay[] :
        [e.const_ for e in values(frozen)
            if e.kind === :collection_cells && e.raw_ref === first(axis.path)]
    record = isempty(records) ? nothing : only(records)
    isnothing(record) || length(record.fits) == length(calls) || error(
        "sbimpl: frozen collection `$(first(axis.path))` changed its member count")
    # A resample re-emission sizes a member grouping by its replay levels when
    # `resample_groups` names the record field it groups by, so the levels'
    # effects are drawn in generated quantities (`_sb_reprocess_resample`).
    cv = _sb_member_cv_ports(axis, get(data, _SB_MEMBER_CV_KEY, nothing))
    # The members of a variant share their declarations, so they share the names
    # their arguments go by.
    formals = component.inputs
    fits = SBBRMI[BayesianRegressionModels._brm_collection_member_context(axis, i) do
        instance, formals = _brm_separate_component_inputs(component,
            _brm_component_instance(component, rhs))
        SBBRMI(instance; mod=component.scope,
            total_groups=(), _component_output=_brm_component_results(component),
            cv_groups=cv, _frozen_preproc=isnothing(record) ? nothing : record.fits[i].preproc)
    end for (i, rhs) in enumerate(calls)]
    model = first(fits).model
    syntax = _sb_cell_formula_syntax(model.model)
    all(fit -> _sb_cell_formula_syntax(fit.model.model) == syntax, fits) ||
        throw(ArgumentError("component `$(component.name)` produced different declarations within a collection variant"))
    # The shared body ends in the component's return. A returned field the body
    # does not read is still an input of it: a vector that reads record data alone
    # (`curve = entry.no_curve`) is resolved into a data field of each member,
    # which only that return reads.
    result = _sb_component_return(component, first(fits).parent)
    reads = _sb_component_reads(first(fits), Expr(:block, model.model.args..., result))
    args = _brm_component_arguments(component, rhs)
    arguments = Any[Expr(:kw, formal, _sb_scalar_expr(arg, data))
        for (formal, arg) in zip(formals, args) if formal in reads]
    prepared = Dict{Symbol,Symbol}()
    taken = union(Set{Symbol}(keys(data)), Set(params), Set(names))
    for inner in sort!(collect(intersect(keys(first(fits).data), reads)))
        inner in formals && continue
        outer = _rk_ast_fresh_name(string(lhs, "_", inner), taken)
        data[outer] = [fit.data[inner] for fit in fits]
        push!(names, outer)
        push!(params, outer)
        push!(arguments, Expr(:kw, inner, outer))
        prepared[inner] = outer
    end
    formal_inputs = Dict(formal => inputs[name(arg)] for (formal, arg) in zip(formals, args)
        if arg isa NamedColumn && haskey(inputs, name(arg)))
    key = _rk_ast_fresh_name(string(lhs, "_cell_fits"), taken)
    _sb_record_preproc!(data, key, PreprocEntry(:collection_cells,
        _BRMCollectionCellReplay(fits, formal_inputs, prepared), first(axis.path), true))
    submodel = _sb_slic(Expr(:block, model.model.args..., result),
        Dict{Symbol,Any}(), model)
    rewritten = copy(body)
    rewritten[i] = Expr(:call, :~, lhs, Expr(:call, submodel, Expr(:parameters, arguments...)))
    reads = _brm_cell_value_refs!(Set{Symbol}(), Expr(:block, rewritten...))
    unused = findall(param -> !(param in reads), params)
    for j in unused
        # Record fields belong only to this generated plate. For example,
        # subject labels are already represented by fitted integer indices.
        haskey(inputs, params[j]) && delete!(data, names[j])
    end
    deleteat!(params, unused)
    deleteat!(names, unused)
    rewritten
end
